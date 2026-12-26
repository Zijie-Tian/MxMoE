"""GPTAQ single-linear and batched MoE solvers for asymmetric calibration."""

from __future__ import annotations

import copy
import time
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .batched_gptq import fake_quant_act, find_params_batched


# ---------------------------------------------------------------------------
# 3D Batched MoE-GPTAQ (ICML 2025 Theorem 4.2 Matrix Fusion)
# ---------------------------------------------------------------------------


@torch.no_grad()
def prepare_up_batched(
    H: torch.Tensor,
    G: Optional[torch.Tensor],
    nsamples_vec: torch.Tensor,
    percdamp: float = 0.01,
    alpha: float = 0.25,
    actorder: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Batched Cholesky reformulation for 3D MoE-GPTAQ across `B` experts (`[B, C, C]`):
      - `U = chol(chol_inv(chol(H + damp * I)), upper=True)` (`H_damp^{-1} = U^T @ U`)
      - `P = alpha * triu(G @ U^T, 1) @ U` (Theorem 4.2 Matrix Fusion; `None` when `alpha == 0` or `G is None`)

    Supports optional per-expert `actorder=True` with synchronized row/column permutation of `(H, G)`.
    When `alpha == 0.0` (or `G is None`) and `actorder == False`, `U` and `dead_mask` are bit-for-bit
    identical to `prepare_hinv_batched(H, nsamples_vec, percdamp=percdamp)`.
    """
    B, C, _ = H.shape
    dev = H.device
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        H_work = H.float().clone()
        use_p = (G is not None) and (float(alpha) != 0.0)
        G_work = G.float().clone() if use_p else None
        diag_idx = torch.arange(C, device=dev)
        dead_mask = torch.zeros((B, C), dtype=torch.bool, device=dev)
        U = torch.zeros_like(H_work)

        for b in range(B):
            if int(nsamples_vec[b].item()) == 0:
                U[b] = torch.eye(C, dtype=torch.float32, device=dev)
                continue
            dead = H_work[b, diag_idx, diag_idx] <= 0
            dead_mask[b] = dead
            if dead.any():
                H_work[b, dead, :] = 0.0
                H_work[b, :, dead] = 0.0
                H_work[b, dead, dead] = 1.0
                if use_p and G_work is not None:
                    G_work[b, :, dead] = 0.0
                    G_work[b, dead, :] = 0.0

        perm = None
        invperm = None
        if actorder:
            perm = torch.empty((B, C), dtype=torch.int64, device=dev)
            invperm = torch.empty((B, C), dtype=torch.int64, device=dev)
            for b in range(B):
                if int(nsamples_vec[b].item()) == 0:
                    perm[b] = diag_idx
                    invperm[b] = diag_idx
                else:
                    sort_key = H_work[b, diag_idx, diag_idx].masked_fill(dead_mask[b], -1.0)
                    pb = torch.argsort(sort_key, descending=True, stable=True)
                    perm[b] = pb
                    invperm[b] = torch.argsort(pb)
                    H_work[b] = H_work[b][pb][:, pb]
                    if use_p and G_work is not None:
                        G_work[b] = G_work[b][pb][:, pb]

        valid = nsamples_vec > 0
        if valid.any():
            H_sub = H_work[valid]
            mean_diag = H_sub[:, diag_idx, diag_idx].mean(dim=-1)
            H_sub[:, diag_idx, diag_idx] += (percdamp * mean_diag).unsqueeze(-1)
            try:
                L = torch.linalg.cholesky(H_sub)
                Hi = torch.cholesky_inverse(L)
                U[valid] = torch.linalg.cholesky(Hi, upper=True)
            except Exception:
                valid_indices = torch.nonzero(valid, as_tuple=False).squeeze(1).tolist()
                for b in valid_indices:
                    Hb = H_work[b].clone()
                    md = Hb[diag_idx, diag_idx].mean().clamp(min=1e-12)
                    ok = False
                    for mult in (1.0, 5.0, 10.0, 50.0, 250.0):
                        try:
                            Htry = Hb.clone()
                            Htry[diag_idx, diag_idx] += (percdamp * mult) * md
                            Lb = torch.linalg.cholesky(Htry)
                            Hib = torch.cholesky_inverse(Lb)
                            U[b] = torch.linalg.cholesky(Hib, upper=True)
                            ok = True
                            break
                        except Exception:
                            continue
                    if not ok:
                        Hb64 = Hb.to(torch.float64)
                        md64 = Hb64.diagonal().mean().clamp(min=1e-12)
                        for mult in (1.0, 10.0, 100.0):
                            try:
                                Htry64 = Hb64.clone()
                                Htry64[diag_idx, diag_idx] += (percdamp * mult) * md64
                                Lb64 = torch.linalg.cholesky(Htry64)
                                Hib64 = torch.cholesky_inverse(Lb64)
                                U[b] = torch.linalg.cholesky(Hib64, upper=True).to(torch.float32)
                                ok = True
                                break
                            except Exception:
                                continue
                    if not ok:
                        U[b] = torch.eye(C, dtype=torch.float32, device=dev)

        if use_p and G_work is not None:
            P = torch.zeros_like(U)
            if valid.any():
                U_v = U[valid]
                G_v = G_work[valid]
                P[valid] = float(alpha) * torch.bmm(torch.bmm(G_v, U_v.transpose(1, 2)).triu(diagonal=1), U_v)
        else:
            P = None

        return U, P, dead_mask, perm, invperm
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def gptaq_obs_from_up(
    W_orig: torch.Tensor,
    U: torch.Tensor,
    P: Optional[torch.Tensor],
    dead_mask: torch.Tensor,
    w_bits: int,
    w_gsize: int,
    w_sym: bool,
    blocksize: int = 128,
    perm: Optional[torch.Tensor] = None,
    invperm: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched 3D Block-128 GPTAQ solver returning dequantized weights `[B, N, C]` in `W_orig.dtype`.

    Key guarantees:
      1. Strictly updates `W1[:, :, i+1:]` inside the block so `W1[:, :, i]` preserves the pre-quantization
         working weight `w_col` required by the deferred cross-block update `W[:, :, i2:] += bmm(W1, P[:, i1:i2, i2:])`
         without feeding the quantized column back into the residual term.
      2. Dynamically computes group `(scale, zero)` on the `(U, P)`-updated working block `W1` when
         `w_gsize != -1` and `perm is None` (`static_groups=False`).
      3. When `perm is not None` (`actorder=True`), pre-fits natural contiguous group `(scale, zero)` before
         column permutation (`static_groups=True`) and restores natural column order via `invperm`.
      4. When `P is None` (`alpha == 0.0`) and `perm is None`, bit-for-bit identical to `gptq_obs_from_hinv`.
    """
    orig_dtype = W_orig.dtype
    W = W_orig.float().clone()
    _, N, C = W.shape
    if dead_mask is not None and dead_mask.any():
        W = W.masked_fill(dead_mask.unsqueeze(1), 0.0)

    static_scales = None
    static_zeros = None
    if perm is None:
        if w_gsize == -1:
            scale, zero, maxq = find_params_batched(W, w_bits, w_sym)
            eff_blk = blocksize
        else:
            assert w_gsize > 0 and (blocksize % w_gsize == 0 or w_gsize % blocksize == 0)
            scale = zero = None
            maxq = float((1 << w_bits) - 1)
            eff_blk = min(blocksize, w_gsize)
    else:
        maxq = float((1 << w_bits) - 1)
        eff_blk = blocksize
        if w_gsize == -1:
            scale, zero, maxq = find_params_batched(W, w_bits, w_sym)
        else:
            n_grp = (C + w_gsize - 1) // w_gsize
            s_list, z_list = [], []
            for g in range(n_grp):
                g_end = min((g + 1) * w_gsize, C)
                sg, zg, maxq = find_params_batched(W[:, :, g * w_gsize : g_end], w_bits, w_sym)
                s_list.append(sg)
                z_list.append(zg)
            static_scales = torch.stack(s_list, dim=-1)
            static_zeros = torch.stack(z_list, dim=-1)
            scale = zero = None
        W = torch.gather(W, 2, perm.unsqueeze(1).expand(-1, N, -1))

    Q = torch.empty_like(W)
    for i1 in range(0, C, eff_blk):
        i2 = min(i1 + eff_blk, C)
        count = i2 - i1
        W1 = W[:, :, i1:i2].clone()
        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)
        U1 = U[:, i1:i2, i1:i2]
        P1 = P[:, i1:i2, i1:i2] if P is not None else None

        if perm is None and w_gsize != -1 and (i1 % w_gsize == 0):
            g_end = min(i1 + w_gsize, C)
            w_grp = W1 if g_end == i2 else W[:, :, i1:g_end]
            scale, zero, maxq = find_params_batched(w_grp, w_bits, w_sym)

        for i in range(count):
            w = W1[:, :, i]
            d = U1[:, i, i].unsqueeze(1)
            if perm is not None and w_gsize != -1:
                assert static_scales is not None and static_zeros is not None
                g_idx_col = (perm[:, i1 + i] // w_gsize).unsqueeze(1).expand(-1, N).unsqueeze(-1)
                scale = torch.gather(static_scales, 2, g_idx_col).squeeze(-1)
                zero = torch.gather(static_zeros, 2, g_idx_col).squeeze(-1)
            q = scale * (torch.clamp(torch.round(w / scale) + zero, 0.0, maxq) - zero)
            Q1[:, :, i] = q
            err1 = (w - q) / d
            Err1[:, :, i] = err1
            if i + 1 < count:
                W1[:, :, i + 1 :] -= err1.unsqueeze(2) * U1[:, i, i + 1 :].unsqueeze(1)
                if P1 is not None:
                    W1[:, :, i + 1 :] += w.unsqueeze(2) * P1[:, i, i + 1 :].unsqueeze(1)

        Q[:, :, i1:i2] = Q1
        if i2 < C:
            W[:, :, i2:] -= torch.bmm(Err1, U[:, i1:i2, i2:])
            if P is not None:
                W[:, :, i2:] += torch.bmm(W1, P[:, i1:i2, i2:])

    if invperm is not None:
        Q = torch.gather(Q, 2, invperm.unsqueeze(1).expand(-1, N, -1))

    return Q.to(orig_dtype)


# ---------------------------------------------------------------------------
# Single-Linear `GPTAQ` Class (sister to `GPTQ` in `mxmoe/quant/gptq.py`)
# ---------------------------------------------------------------------------


class GPTAQ:
    """Single-linear GPTAQ calibrator compatible with `mxmoe.quant.gptq.GPTQ` interface."""

    def __init__(self, layer: nn.Linear):
        assert isinstance(layer, nn.Linear)
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.shape[0]
        self.columns = layer.weight.shape[1]
        self.H = torch.zeros((self.columns, self.columns), dtype=torch.float32, device=self.dev)
        self.G = torch.zeros((self.columns, self.columns), dtype=torch.float32, device=self.dev)
        self.nsamples = 0
        self.quantizer = None

    @torch.no_grad()
    def add_batch(self, inp: torch.Tensor, out: Optional[torch.Tensor] = None, fp_inp: Optional[torch.Tensor] = None):
        x_q = inp.reshape(-1, inp.shape[-1]).float()
        m_batch = x_q.shape[0]
        if m_batch == 0:
            return
        prev_n = self.nsamples
        new_n = prev_n + m_batch
        decay = float(prev_n) / float(new_n)
        alpha_h = 2.0 / float(new_n)
        self.H.mul_(decay)
        self.H.addmm_(x_q.T, x_q, beta=1.0, alpha=alpha_h)
        self.G.mul_(decay)
        if fp_inp is not None:
            x_fp = fp_inp.reshape(-1, fp_inp.shape[-1]).float()
            assert x_fp.shape == x_q.shape, f"Mismatched fp_inp {x_fp.shape} vs inp {x_q.shape}"
            self.G.addmm_((x_fp - x_q).T, x_q, beta=1.0, alpha=alpha_h)
        self.nsamples = new_n

    @torch.no_grad()
    def fasterquant(
        self,
        blocksize: int = 128,
        percdamp: float = 0.01,
        groupsize: int = -1,
        actorder: bool = False,
        static_groups: bool = False,
        alpha: float = 0.25,
    ):
        from .gptq import quantize as gptq_quantize_fn

        assert self.quantizer is not None
        W = self.layer.weight.data.clone().float()
        tick = time.time()

        if not self.quantizer.ready():
            self.quantizer.find_params(W, weight=True)

        H = self.H
        G = self.G
        self.H = None
        self.G = None

        ns_vec = torch.tensor([self.nsamples], dtype=torch.int64, device=self.dev)
        U_b, P_b, dead_b, perm_b, invperm_b = prepare_up_batched(
            H.unsqueeze(0),
            G.unsqueeze(0) if alpha != 0.0 else None,
            ns_vec,
            percdamp=percdamp,
            alpha=alpha,
            actorder=actorder,
        )
        del H, G
        U = U_b[0]
        P = P_b[0] if P_b is not None else None
        dead = dead_b[0]
        W[:, dead] = 0.0

        use_static = static_groups or (actorder and groupsize != -1)
        groups = []
        if use_static and groupsize != -1:
            for i in range(0, self.columns, groupsize):
                quantizer = copy.deepcopy(self.quantizer)
                quantizer.find_params(W[:, i : min(i + groupsize, self.columns)], weight=True)
                groups.append(quantizer)

        perm = perm_b[0] if perm_b is not None else None
        invperm = invperm_b[0] if invperm_b is not None else None
        if perm is not None:
            W = W[:, perm]

        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1
            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            U1 = U[i1:i2, i1:i2]
            P1 = P[i1:i2, i1:i2] if P is not None else None

            for i in range(count):
                w = W1[:, i]
                d = U1[i, i]

                if groupsize != -1:
                    if not use_static:
                        if (i1 + i) % groupsize == 0:
                            g_end = min(i1 + i + groupsize, self.columns)
                            w_grp = W1[:, i : i + (g_end - (i1 + i))] if g_end <= i2 else W[:, (i1 + i) : g_end]
                            self.quantizer.find_params(w_grp, weight=True)
                    else:
                        idx = i1 + i
                        if perm is not None:
                            idx = int(perm[idx].item())
                        self.quantizer = groups[idx // groupsize]

                q = gptq_quantize_fn(
                    w.unsqueeze(1), self.quantizer.scale, self.quantizer.zero, self.quantizer.maxq
                ).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d**2

                err1 = (w - q) / d
                Err1[:, i] = err1
                if i + 1 < count:
                    W1[:, i + 1 :] -= err1.unsqueeze(1).matmul(U1[i, i + 1 :].unsqueeze(0))
                    if P1 is not None:
                        W1[:, i + 1 :] += w.unsqueeze(1).matmul(P1[i, i + 1 :].unsqueeze(0))

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2.0

            if i2 < self.columns:
                W[:, i2:] -= Err1.matmul(U[i1:i2, i2:])
                if P is not None:
                    W[:, i2:] += W1.matmul(P[i1:i2, i2:])

        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        print(f"GPTAQ time {time.time() - tick:.2f}s, error {torch.sum(Losses).item()}")

        if invperm is not None:
            Q = Q[:, invperm]

        self.layer.weight.data = Q.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)

    def free(self):
        self.H = None
        self.G = None
        torch.cuda.empty_cache()


@torch.no_grad()
def calibrate_moe_layer_gptaq(
    u_fp: torch.Tensor,
    u_q: torch.Tensor,
    gate_fn: Callable[[torch.Tensor], torch.Tensor],
    W_gu_bf16: torch.Tensor,
    W_dn_bf16: torch.Tensor,
    sh_gu_bf16: Optional[torch.Tensor],
    sh_dn_bf16: Optional[torch.Tensor],
    w_bits: int,
    w_gsize: int,
    w_sym: bool = True,
    a_bits_calib: int = 4,
    a_gsize_calib: int = -1,
    a_clip_ratio: float = 1.0,
    percdamp: float = 0.01,
    alpha: float = 0.25,
    actorder: bool = False,
    mini_batch_tokens: int = 65536,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Two-stage (`[gate, up] -> [down]`) Dual-Stream Batched MoE-GPTAQ for one MoE layer.

    Pairs tokens routed to expert `e` on quantized stream `u_q` 1-to-1 against full-precision
    stream `u_fp`, quantizes `[gate, up]` first, and then feeds post-quantized `[gate, up]`
    outputs into `down_proj` calibration so `down_proj` absorbs intra-expert first-half error.
    """
    device = W_gu_bf16.device
    n_routed, two_N, K = W_gu_bf16.shape
    N = two_N // 2
    T_tot = u_q.shape[0]
    assert u_fp.shape == u_q.shape
    has_sh = (sh_gu_bf16 is not None) and (sh_dn_bf16 is not None)
    N_sh = (sh_gu_bf16.shape[0] // 2) if has_sh else 0
    use_act_q = a_bits_calib < 16

    # Stage A: `[gate, up]`
    H_in_r = torch.zeros((n_routed, K, K), dtype=torch.float32, device=device)
    G_in_r = torch.zeros((n_routed, K, K), dtype=torch.float32, device=device) if alpha != 0.0 else None
    total_counts_r = torch.zeros((n_routed,), dtype=torch.int64, device=device)

    H_in_sh = torch.zeros((1, K, K), dtype=torch.float32, device=device) if has_sh else None
    G_in_sh = (
        torch.zeros((1, K, K), dtype=torch.float32, device=device) if (has_sh and alpha != 0.0) else None
    )

    for t0 in range(0, T_tot, mini_batch_tokens):
        t1 = min(t0 + mini_batch_tokens, T_tot)
        uq_mb = u_q[t0:t1].to(device=device, dtype=torch.bfloat16)
        ufp_mb = u_fp[t0:t1].to(device=device, dtype=torch.bfloat16)
        topk_idx_mb = gate_fn(uq_mb)

        flat_ids = topk_idx_mb.reshape(-1)
        topk = topk_idx_mb.shape[-1]
        order = torch.argsort(flat_ids)
        sorted_exp = flat_ids[order]
        sorted_tok = order // topk
        counts_gpu = torch.bincount(sorted_exp, minlength=n_routed)
        total_counts_r += counts_gpu
        counts_list = counts_gpu.cpu().tolist()

        xfp_perm = ufp_mb[sorted_tok]
        xq_perm_raw = uq_mb[sorted_tok]
        xq_perm = (
            fake_quant_act(xq_perm_raw, a_bits_calib, a_gsize_calib, a_sym=True, clip_ratio=a_clip_ratio)
            if use_act_q
            else xq_perm_raw
        )
        del xq_perm_raw

        st = 0
        for e, cnt_e in enumerate(counts_list):
            if cnt_e == 0:
                continue
            ed = st + cnt_e
            xq_f = xq_perm[st:ed].float()
            H_in_r[e].addmm_(xq_f.T, xq_f, beta=1.0, alpha=1.0)
            if G_in_r is not None:
                G_in_r[e].addmm_((xfp_perm[st:ed].float() - xq_f).T, xq_f, beta=1.0, alpha=1.0)
            st = ed
        del xfp_perm, xq_perm, flat_ids, order, sorted_exp, sorted_tok, topk_idx_mb

        if has_sh:
            assert H_in_sh is not None
            xq_sh = (
                fake_quant_act(uq_mb, a_bits_calib, a_gsize_calib, a_sym=True, clip_ratio=a_clip_ratio)
                if use_act_q
                else uq_mb
            )
            xq_sh_f = xq_sh.float()
            H_in_sh[0].addmm_(xq_sh_f.T, xq_sh_f, beta=1.0, alpha=1.0)
            if G_in_sh is not None:
                G_in_sh[0].addmm_((ufp_mb.float() - xq_sh_f).T, xq_sh_f, beta=1.0, alpha=1.0)
            del xq_sh, xq_sh_f
        del uq_mb, ufp_mb

    nz_mask = total_counts_r > 0
    if nz_mask.any():
        scales_r = (2.0 / total_counts_r[nz_mask].float()).view(-1, 1, 1)
        H_in_r[nz_mask] *= scales_r
        if G_in_r is not None:
            G_in_r[nz_mask] *= scales_r

    U_in_r, P_in_r, dead_in_r, perm_in_r, inv_in_r = prepare_up_batched(
        H_in_r, G_in_r, total_counts_r, percdamp=percdamp, alpha=alpha, actorder=actorder
    )
    del H_in_r, G_in_r
    Q_gu_r = gptaq_obs_from_up(
        W_gu_bf16,
        U_in_r,
        P_in_r,
        dead_in_r,
        w_bits=w_bits,
        w_gsize=w_gsize,
        w_sym=w_sym,
        perm=perm_in_r,
        invperm=inv_in_r,
    )
    del U_in_r, P_in_r, dead_in_r, perm_in_r, inv_in_r

    Q_sh_gu = None
    if has_sh:
        assert H_in_sh is not None and sh_gu_bf16 is not None
        scale_sh = 2.0 / float(max(T_tot, 1))
        H_in_sh.mul_(scale_sh)
        if G_in_sh is not None:
            G_in_sh.mul_(scale_sh)
        ns_sh = torch.tensor([T_tot], dtype=torch.int64, device=device)
        U_in_sh, P_in_sh, dead_in_sh, perm_in_sh, inv_in_sh = prepare_up_batched(
            H_in_sh, G_in_sh, ns_sh, percdamp=percdamp, alpha=alpha, actorder=actorder
        )
        del H_in_sh, G_in_sh
        Q_sh_gu = gptaq_obs_from_up(
            sh_gu_bf16.unsqueeze(0),
            U_in_sh,
            P_in_sh,
            dead_in_sh,
            w_bits=w_bits,
            w_gsize=w_gsize,
            w_sym=w_sym,
            perm=perm_in_sh,
            invperm=inv_in_sh,
        )[0]
        del U_in_sh, P_in_sh, dead_in_sh, perm_in_sh, inv_in_sh

    # Stage B: `[down]` using already-quantized `(Q_gu_r, Q_sh_gu)`
    W_gu_bf16_t = W_gu_bf16.transpose(1, 2).contiguous()
    Q_gu_r_t = Q_gu_r.to(torch.bfloat16).transpose(1, 2).contiguous()
    Q_sh_gu_bf16 = Q_sh_gu.to(torch.bfloat16) if Q_sh_gu is not None else None

    H_dn_r = torch.zeros((n_routed, N, N), dtype=torch.float32, device=device)
    G_dn_r = torch.zeros((n_routed, N, N), dtype=torch.float32, device=device) if alpha != 0.0 else None
    H_dn_sh = torch.zeros((1, N_sh, N_sh), dtype=torch.float32, device=device) if has_sh else None
    G_dn_sh = (
        torch.zeros((1, N_sh, N_sh), dtype=torch.float32, device=device) if (has_sh and alpha != 0.0) else None
    )

    for t0 in range(0, T_tot, mini_batch_tokens):
        t1 = min(t0 + mini_batch_tokens, T_tot)
        uq_mb = u_q[t0:t1].to(device=device, dtype=torch.bfloat16)
        ufp_mb = u_fp[t0:t1].to(device=device, dtype=torch.bfloat16)
        topk_idx_mb = gate_fn(uq_mb)

        flat_ids = topk_idx_mb.reshape(-1)
        topk = topk_idx_mb.shape[-1]
        order = torch.argsort(flat_ids)
        sorted_exp = flat_ids[order]
        sorted_tok = order // topk
        counts_gpu = torch.bincount(sorted_exp, minlength=n_routed)
        offs_i32 = torch.cumsum(counts_gpu.to(torch.int32), dim=0, dtype=torch.int32)
        counts_list = counts_gpu.cpu().tolist()

        gu_fp = torch._grouped_mm(ufp_mb[sorted_tok], W_gu_bf16_t, offs=offs_i32)
        zfp_perm = F.silu(gu_fp[:, :N]) * gu_fp[:, N:]
        del gu_fp

        xq_perm = (
            fake_quant_act(uq_mb[sorted_tok], a_bits_calib, a_gsize_calib, a_sym=True, clip_ratio=a_clip_ratio)
            if use_act_q
            else uq_mb[sorted_tok]
        )
        gu_q = torch._grouped_mm(xq_perm, Q_gu_r_t, offs=offs_i32)
        zq_raw = F.silu(gu_q[:, :N]) * gu_q[:, N:]
        del xq_perm, gu_q
        zq_perm = (
            fake_quant_act(zq_raw, a_bits_calib, a_gsize_calib, a_sym=True, clip_ratio=a_clip_ratio)
            if use_act_q
            else zq_raw
        )
        del zq_raw

        st = 0
        for e, cnt_e in enumerate(counts_list):
            if cnt_e == 0:
                continue
            ed = st + cnt_e
            zq_f = zq_perm[st:ed].float()
            H_dn_r[e].addmm_(zq_f.T, zq_f, beta=1.0, alpha=1.0)
            if G_dn_r is not None:
                G_dn_r[e].addmm_((zfp_perm[st:ed].float() - zq_f).T, zq_f, beta=1.0, alpha=1.0)
            st = ed
        del zfp_perm, zq_perm, flat_ids, order, sorted_exp, sorted_tok, topk_idx_mb

        if has_sh:
            assert H_dn_sh is not None and sh_gu_bf16 is not None and Q_sh_gu_bf16 is not None
            gu_sh_fp = F.linear(ufp_mb, sh_gu_bf16)
            zfp_sh = F.silu(gu_sh_fp[:, :N_sh]) * gu_sh_fp[:, N_sh:]
            del gu_sh_fp

            xq_sh = (
                fake_quant_act(uq_mb, a_bits_calib, a_gsize_calib, a_sym=True, clip_ratio=a_clip_ratio)
                if use_act_q
                else uq_mb
            )
            gu_sh_q = F.linear(xq_sh, Q_sh_gu_bf16)
            zq_sh_raw = F.silu(gu_sh_q[:, :N_sh]) * gu_sh_q[:, N_sh:]
            del xq_sh, gu_sh_q
            zq_sh = (
                fake_quant_act(zq_sh_raw, a_bits_calib, a_gsize_calib, a_sym=True, clip_ratio=a_clip_ratio)
                if use_act_q
                else zq_sh_raw
            )
            del zq_sh_raw
            zq_sh_f = zq_sh.float()
            H_dn_sh[0].addmm_(zq_sh_f.T, zq_sh_f, beta=1.0, alpha=1.0)
            if G_dn_sh is not None:
                G_dn_sh[0].addmm_((zfp_sh.float() - zq_sh_f).T, zq_sh_f, beta=1.0, alpha=1.0)
            del zfp_sh, zq_sh, zq_sh_f
        del uq_mb, ufp_mb

    del W_gu_bf16_t, Q_gu_r_t, Q_sh_gu_bf16

    if nz_mask.any():
        scales_r = (2.0 / total_counts_r[nz_mask].float()).view(-1, 1, 1)
        H_dn_r[nz_mask] *= scales_r
        if G_dn_r is not None:
            G_dn_r[nz_mask] *= scales_r

    U_dn_r, P_dn_r, dead_dn_r, perm_dn_r, inv_dn_r = prepare_up_batched(
        H_dn_r, G_dn_r, total_counts_r, percdamp=percdamp, alpha=alpha, actorder=actorder
    )
    del H_dn_r, G_dn_r
    Q_dn_r = gptaq_obs_from_up(
        W_dn_bf16,
        U_dn_r,
        P_dn_r,
        dead_dn_r,
        w_bits=w_bits,
        w_gsize=w_gsize,
        w_sym=w_sym,
        perm=perm_dn_r,
        invperm=inv_dn_r,
    )
    del U_dn_r, P_dn_r, dead_dn_r, perm_dn_r, inv_dn_r

    Q_sh_dn = None
    if has_sh:
        assert H_dn_sh is not None and sh_dn_bf16 is not None
        scale_sh = 2.0 / float(max(T_tot, 1))
        H_dn_sh.mul_(scale_sh)
        if G_dn_sh is not None:
            G_dn_sh.mul_(scale_sh)
        ns_sh = torch.tensor([T_tot], dtype=torch.int64, device=device)
        U_dn_sh, P_dn_sh, dead_dn_sh, perm_dn_sh, inv_dn_sh = prepare_up_batched(
            H_dn_sh, G_dn_sh, ns_sh, percdamp=percdamp, alpha=alpha, actorder=actorder
        )
        del H_dn_sh, G_dn_sh
        Q_sh_dn = gptaq_obs_from_up(
            sh_dn_bf16.unsqueeze(0),
            U_dn_sh,
            P_dn_sh,
            dead_dn_sh,
            w_bits=w_bits,
            w_gsize=w_gsize,
            w_sym=w_sym,
            perm=perm_dn_sh,
            invperm=inv_dn_sh,
        )[0]
        del U_dn_sh, P_dn_sh, dead_dn_sh, perm_dn_sh, inv_dn_sh

    return Q_gu_r, Q_dn_r, Q_sh_gu, Q_sh_dn
