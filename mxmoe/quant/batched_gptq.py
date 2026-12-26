"""Batched GPTQ for routed and shared experts, with activation and grid helpers.

The upstream single-linear implementation lives in gptq.py. This module
operates on [expert, output feature, input feature] tensors.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Dynamic Activation Fake-Quantization (MxMoE `quant_minmax` exact semantics)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fake_quant_act(
    t: torch.Tensor,
    a_bits: int,
    a_gsize: int,
    a_sym: bool = True,
    clip_ratio: float = 1.0,
) -> torch.Tensor:
    if a_bits >= 16 or t.numel() == 0:
        return t
    orig_shape = t.shape
    last_dim = orig_shape[-1]
    gsize = last_dim if a_gsize == -1 else a_gsize
    if last_dim % gsize != 0:
        full_dim = (last_dim // gsize) * gsize
        parts = []
        if full_dim > 0:
            parts.append(fake_quant_act(t[..., :full_dim], a_bits, gsize, a_sym, clip_ratio=clip_ratio))
        parts.append(fake_quant_act(t[..., full_dim:], a_bits, -1, a_sym, clip_ratio=clip_ratio))
        return torch.cat(parts, dim=-1)

    reshape_t = t.reshape(-1, gsize)
    upper = (1 << (a_bits - 1)) - 1 if a_sym else (1 << a_bits) - 1
    lower = -upper if a_sym else 0

    if a_sym:
        gmax = reshape_t.abs().amax(dim=-1, keepdim=True)
        if clip_ratio < 1.0:
            gmax = gmax * clip_ratio
        scale = gmax / upper
        safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        q = reshape_t.div(safe_scale).clamp(lower, upper).round()
        return q.mul(scale).reshape(orig_shape)
    else:
        gmin, gmax = reshape_t.aminmax(dim=-1, keepdim=True)
        if clip_ratio < 1.0:
            gmin = gmin * clip_ratio
            gmax = gmax * clip_ratio
        scale = (gmax - gmin) / upper
        safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        zp = gmin
        q = reshape_t.sub(zp).div(safe_scale).clamp(lower, upper).round()
        return q.mul(scale).add(zp).reshape(orig_shape)


def make_act_pre_hook(a_bits: int, a_gsize: int, a_sym: bool = True, clip_ratio: float = 1.0):
    def _hook(_mod, inp):
        x = inp[0]
        if x.numel() == 0:
            return inp
        return (fake_quant_act(x, a_bits, a_gsize, a_sym, clip_ratio=clip_ratio),) + inp[1:]

    return _hook


# ---------------------------------------------------------------------------
# Batched GPTQ with the original weight grid
# ---------------------------------------------------------------------------


@torch.no_grad()
def find_params_batched(x: torch.Tensor, w_bits: int, sym: bool) -> Tuple[torch.Tensor, torch.Tensor, float]:
    maxq = float((1 << w_bits) - 1)
    zeros = torch.zeros((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
    xmin = torch.minimum(x.amin(dim=-1), zeros)
    xmax = torch.maximum(x.amax(dim=-1), zeros)
    if sym:
        xmax = torch.maximum(xmin.abs(), xmax)
        xmin = torch.where(xmin < 0, -xmax, xmin)
    all_zero = (xmin == 0) & (xmax == 0)
    xmin = torch.where(all_zero, torch.full_like(xmin, -1.0), xmin)
    xmax = torch.where(all_zero, torch.full_like(xmax, 1.0), xmax)
    scale = (xmax - xmin) / maxq
    if sym:
        zero = torch.full_like(scale, (maxq + 1.0) / 2.0)
    else:
        zero = torch.round(-xmin / scale)
    return scale, zero, maxq


_find_params_batched = find_params_batched


@torch.no_grad()
def prepare_hinv_batched(
    H: torch.Tensor,
    nsamples_vec: torch.Tensor,
    percdamp: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, C, _ = H.shape
    dev = H.device
    H_work = H.clone()
    diag_idx = torch.arange(C, device=dev)
    dead_mask = torch.zeros((B, C), dtype=torch.bool, device=dev)
    Hinv = torch.zeros_like(H_work)

    for b in range(B):
        if int(nsamples_vec[b].item()) == 0:
            Hinv[b] = torch.eye(C, dtype=torch.float32, device=dev)
            continue
        dead = H_work[b, diag_idx, diag_idx] == 0
        dead_mask[b] = dead
        H_work[b, dead, dead] = 1.0

    valid = nsamples_vec > 0
    if valid.any():
        H_sub = H_work[valid]
        mean_diag = H_sub[:, diag_idx, diag_idx].mean(dim=-1)
        H_sub[:, diag_idx, diag_idx] += (percdamp * mean_diag).unsqueeze(-1)
        try:
            L = torch.linalg.cholesky(H_sub)
            Hi = torch.cholesky_inverse(L)
            Hinv[valid] = torch.linalg.cholesky(Hi, upper=True)
        except Exception:
            valid_indices = torch.nonzero(valid, as_tuple=False).squeeze(1).tolist()
            for b in valid_indices:
                Hb = H_work[b].clone()
                md = Hb[diag_idx, diag_idx].mean()
                ok = False
                for mult in (1.0, 5.0, 10.0, 50.0):
                    try:
                        Htry = Hb.clone()
                        Htry[diag_idx, diag_idx] += (percdamp * mult) * md
                        Lb = torch.linalg.cholesky(Htry)
                        Hib = torch.cholesky_inverse(Lb)
                        Hinv[b] = torch.linalg.cholesky(Hib, upper=True)
                        ok = True
                        break
                    except Exception:
                        continue
                if not ok:
                    Hinv[b] = torch.eye(C, dtype=torch.float32, device=dev)

    return Hinv, dead_mask


@torch.no_grad()
def gptq_obs_from_hinv(
    W_orig: torch.Tensor,
    Hinv: torch.Tensor,
    dead_mask: torch.Tensor,
    w_bits: int,
    w_gsize: int,
    w_sym: bool,
    blocksize: int = 128,
) -> torch.Tensor:
    orig_dtype = W_orig.dtype
    W = W_orig.float().clone()
    _, _, C = W.shape
    if dead_mask.any():
        W = W.masked_fill(dead_mask.unsqueeze(1), 0.0)

    if w_gsize == -1:
        scale, zero, maxq = find_params_batched(W, w_bits, w_sym)
    else:
        assert w_gsize == blocksize, f"Expected w_gsize ({w_gsize}) == blocksize ({blocksize})"
        scale = zero = None
        maxq = float((1 << w_bits) - 1)

    Q = torch.empty_like(W)
    for i1 in range(0, C, blocksize):
        i2 = min(i1 + blocksize, C)
        count = i2 - i1
        W1 = W[:, :, i1:i2].clone()
        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)
        Hinv1 = Hinv[:, i1:i2, i1:i2]

        if w_gsize != -1:
            scale, zero, maxq = find_params_batched(W1, w_bits, w_sym)

        for i in range(count):
            w = W1[:, :, i]
            d = Hinv1[:, i, i].unsqueeze(1)
            q = scale * (torch.clamp(torch.round(w / scale) + zero, 0.0, maxq) - zero)
            Q1[:, :, i] = q
            err1 = (w - q) / d
            W1[:, :, i:] -= err1.unsqueeze(2) * Hinv1[:, i, i:].unsqueeze(1)
            Err1[:, :, i] = err1

        Q[:, :, i1:i2] = Q1
        if i2 < C:
            W[:, :, i2:] -= torch.bmm(Err1, Hinv[:, i1:i2, i2:])

    return Q.to(orig_dtype)


@torch.no_grad()
def calibrate_moe_layer_gptq(
    u_in: torch.Tensor,
    gate_fn: Callable[[torch.Tensor], torch.Tensor],
    W_gu_bf16: torch.Tensor,
    W_dn_bf16: torch.Tensor,
    sh_gu_bf16: Optional[torch.Tensor],
    sh_dn_bf16: Optional[torch.Tensor],
    w_bits: int,
    w_gsize: int,
    w_sym: bool = True,
    a_bits_calib: int = 16,
    a_gsize_calib: int = -1,
    a_clip_ratio: float = 1.0,
    percdamp: float = 0.01,
    mini_batch_tokens: int = 65536,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Calibrate one MoE layer's routed (`[E, 2N, K]`, `[E, K, N]`) and optional shared
    (`[2*N_sh, K]`, `[K, N_sh]`) expert weights via standard symmetric Batched GPTQ."""
    device = W_gu_bf16.device
    n_routed, two_N, K = W_gu_bf16.shape
    N = two_N // 2
    T_tot = u_in.shape[0]
    has_sh = (sh_gu_bf16 is not None) and (sh_dn_bf16 is not None)
    N_sh = (sh_gu_bf16.shape[0] // 2) if has_sh else 0
    use_act_q = a_bits_calib < 16

    W_gu_bf16_t = W_gu_bf16.transpose(1, 2).contiguous()
    H_in_r = torch.zeros((n_routed, K, K), dtype=torch.float32, device=device)
    H_dn_r = torch.zeros((n_routed, N, N), dtype=torch.float32, device=device)
    total_counts_r = torch.zeros((n_routed,), dtype=torch.int64, device=device)

    H_in_sh = torch.zeros((1, K, K), dtype=torch.float32, device=device) if has_sh else None
    H_dn_sh = torch.zeros((1, N_sh, N_sh), dtype=torch.float32, device=device) if has_sh else None

    for t0 in range(0, T_tot, mini_batch_tokens):
        t1 = min(t0 + mini_batch_tokens, T_tot)
        u_mb = u_in[t0:t1].to(device=device, dtype=torch.bfloat16)
        topk_idx_mb = gate_fn(u_mb)

        flat_ids = topk_idx_mb.reshape(-1)
        topk = topk_idx_mb.shape[-1]
        order = torch.argsort(flat_ids)
        sorted_exp = flat_ids[order]
        sorted_tok = order // topk
        counts_gpu = torch.bincount(sorted_exp, minlength=n_routed)
        total_counts_r += counts_gpu
        offs_i32 = torch.cumsum(counts_gpu.to(torch.int32), dim=0, dtype=torch.int32)
        counts_list = counts_gpu.cpu().tolist()

        x_perm = u_mb[sorted_tok]
        x_h = (
            fake_quant_act(x_perm, a_bits_calib, a_gsize_calib, a_sym=True, clip_ratio=a_clip_ratio)
            if use_act_q
            else x_perm
        )
        gu_perm = torch._grouped_mm(x_h, W_gu_bf16_t, offs=offs_i32)
        z_perm = F.silu(gu_perm[:, :N]) * gu_perm[:, N:]
        z_h = (
            fake_quant_act(z_perm, a_bits_calib, a_gsize_calib, a_sym=True, clip_ratio=a_clip_ratio)
            if use_act_q
            else z_perm
        )
        del x_perm, gu_perm, z_perm

        st = 0
        for e, cnt_e in enumerate(counts_list):
            if cnt_e == 0:
                continue
            ed = st + cnt_e
            xf = x_h[st:ed].float()
            H_in_r[e].addmm_(xf.T, xf, beta=1.0, alpha=1.0)
            zf = z_h[st:ed].float()
            H_dn_r[e].addmm_(zf.T, zf, beta=1.0, alpha=1.0)
            st = ed
        del x_h, z_h, flat_ids, order, sorted_exp, sorted_tok, topk_idx_mb

        if has_sh:
            assert H_in_sh is not None and H_dn_sh is not None and sh_gu_bf16 is not None
            x_sh = (
                fake_quant_act(u_mb, a_bits_calib, a_gsize_calib, a_sym=True, clip_ratio=a_clip_ratio)
                if use_act_q
                else u_mb
            )
            xf_sh = x_sh.float()
            H_in_sh[0].addmm_(xf_sh.T, xf_sh, beta=1.0, alpha=1.0)
            gu_sh = F.linear(x_sh, sh_gu_bf16)
            z_sh = F.silu(gu_sh[:, :N_sh]) * gu_sh[:, N_sh:]
            if use_act_q:
                z_sh = fake_quant_act(z_sh, a_bits_calib, a_gsize_calib, a_sym=True, clip_ratio=a_clip_ratio)
            zf_sh = z_sh.float()
            H_dn_sh[0].addmm_(zf_sh.T, zf_sh, beta=1.0, alpha=1.0)
            del x_sh, xf_sh, gu_sh, z_sh, zf_sh
        del u_mb

    del W_gu_bf16_t

    nz_mask = total_counts_r > 0
    if nz_mask.any():
        scales_r = (2.0 / total_counts_r[nz_mask].float()).view(-1, 1, 1)
        H_in_r[nz_mask] *= scales_r
        H_dn_r[nz_mask] *= scales_r

    Hinv_in_r, dead_in_r = prepare_hinv_batched(H_in_r, total_counts_r, percdamp=percdamp)
    Hinv_dn_r, dead_dn_r = prepare_hinv_batched(H_dn_r, total_counts_r, percdamp=percdamp)
    del H_in_r, H_dn_r

    Q_gu_r = gptq_obs_from_hinv(W_gu_bf16, Hinv_in_r, dead_in_r, w_bits=w_bits, w_gsize=w_gsize, w_sym=w_sym)
    Q_dn_r = gptq_obs_from_hinv(W_dn_bf16, Hinv_dn_r, dead_dn_r, w_bits=w_bits, w_gsize=w_gsize, w_sym=w_sym)
    del Hinv_in_r, dead_in_r, Hinv_dn_r, dead_dn_r

    Q_sh_gu = Q_sh_dn = None
    if has_sh:
        assert H_in_sh is not None and H_dn_sh is not None and sh_gu_bf16 is not None and sh_dn_bf16 is not None
        scale_sh = 2.0 / float(max(T_tot, 1))
        H_in_sh.mul_(scale_sh)
        H_dn_sh.mul_(scale_sh)
        ns_sh = torch.tensor([T_tot], dtype=torch.int64, device=device)
        Hinv_in_sh, dead_in_sh = prepare_hinv_batched(H_in_sh, ns_sh, percdamp=percdamp)
        Hinv_dn_sh, dead_dn_sh = prepare_hinv_batched(H_dn_sh, ns_sh, percdamp=percdamp)
        del H_in_sh, H_dn_sh
        Q_sh_gu = gptq_obs_from_hinv(
            sh_gu_bf16.unsqueeze(0), Hinv_in_sh, dead_in_sh, w_bits=w_bits, w_gsize=w_gsize, w_sym=w_sym
        )[0]
        Q_sh_dn = gptq_obs_from_hinv(
            sh_dn_bf16.unsqueeze(0), Hinv_dn_sh, dead_dn_sh, w_bits=w_bits, w_gsize=w_gsize, w_sym=w_sym
        )[0]
        del Hinv_in_sh, dead_in_sh, Hinv_dn_sh, dead_dn_sh

    return Q_gu_r, Q_dn_r, Q_sh_gu, Q_sh_dn
