"""MxMoE offline sensitivity profiling, streaming GPTQ/GPTAQ hardware bit-packing,
HuggingFace `.safetensors` checkpoint export, and real CUDA kernel evaluation pipeline.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mxmoe.quant.arch import (
    ALL_SCHEMES,
    BLOCKS,
    MXMOE_ROOT,
    POOL_PERF6,
    POOL_PERF7,
    MoEArchAdapter,
    MxScheme,
    _StopBeforeFFN,
    _patch_dynamic_cache_compat,
    calib_loss_filename,
    capture_layer0_inputs,
    fuse_and_rotate_model,
    load_model_cpu,
    load_wikitext2,
    replay_layer_inplace,
    resolve_cuda_device,
    resolve_model_path,
    resolve_out_root,
)
from mxmoe.quant.batched_gptq import (
    fake_quant_act,
    find_params_batched,
    gptq_obs_from_hinv,
    make_act_pre_hook,
    prepare_hinv_batched,
)
from mxmoe.quant.gptaq import gptaq_obs_from_up, prepare_up_batched
from mxmoe.quant.milp_solver import solve_qconfig_for_r

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# ---------------------------------------------------------------------------
# Per-Layer Input Capture + Multi-Scheme Sensitivity Profiling
# ---------------------------------------------------------------------------


@torch.no_grad()
def capture_layer_moe_dispatch(
    model,
    adapter: MoEArchAdapter,
    layer_idx: int,
    inps: torch.Tensor,
    outs: torch.Tensor,
    layer_kwargs: dict,
    device: torch.device,
):
    layer = model.model.layers[layer_idx].to(device)
    ffn = adapter.get_ffn_module(layer)

    hidden_chunks: List[torch.Tensor] = []
    topk_idx_chunks: List[torch.Tensor] = []
    topk_w_chunks: List[torch.Tensor] = []

    h_pre = ffn.register_forward_pre_hook(lambda _m, args: hidden_chunks.append(args[0].detach()))
    h_gate = None
    if not adapter.is_dense_layer(layer_idx):
        def _gate_hook(_m, _args, out):
            t_idx, t_w = adapter.parse_gate_output(out)
            topk_idx_chunks.append(t_idx)
            topk_w_chunks.append(t_w)

        h_gate = ffn.gate.register_forward_hook(_gate_hook)

    try:
        replay_layer_inplace(layer, inps, outs, layer_kwargs)
    finally:
        h_pre.remove()
        if h_gate is not None:
            h_gate.remove()

    hidden = torch.cat([c.reshape(-1, c.shape[-1]) for c in hidden_chunks], dim=0)
    hidden_chunks.clear()

    if adapter.is_dense_layer(layer_idx):
        return layer, hidden, None, None, None

    n_samples = len(topk_idx_chunks)
    n_routed = adapter.n_routed
    sample_freq = torch.zeros((n_samples, n_routed), dtype=torch.float32)
    sample_wsum = torch.zeros((n_samples, n_routed), dtype=torch.float32)
    for j in range(n_samples):
        ti = topk_idx_chunks[j].reshape(-1).cpu()
        tw = topk_w_chunks[j].reshape(-1).float().cpu()
        sample_freq[j].scatter_add_(0, ti, torch.ones_like(tw))
        sample_wsum[j].scatter_add_(0, ti, tw)
    avg_freq = sample_freq.mean(dim=0).round().int().tolist()
    avg_wsum = sample_wsum.mean(dim=0).tolist()
    total_cnt = max(sum(avg_freq), 1)
    pstats = {}
    freq_t = torch.tensor(avg_freq, dtype=torch.int64)
    for k in adapter.percentile_ks:
        if k > n_routed:
            continue
        ids = freq_t.topk(k).indices.tolist()
        cnts = [avg_freq[idx] for idx in ids]
        pstats[str(k)] = {"topk_ids": ids, "freq": cnts, "percent": sum(cnts) / total_cnt}
    gate_layer_stat = {
        "access_freq": avg_freq,
        "weights_sum": avg_wsum,
        "percentile_stats": pstats,
    }

    topk_idx = torch.cat([t.reshape(-1, t.shape[-1]) for t in topk_idx_chunks], dim=0)
    topk_weight = torch.cat([t.reshape(-1, t.shape[-1]) for t in topk_w_chunks], dim=0)
    topk_idx_chunks.clear()
    topk_w_chunks.clear()

    return layer, hidden, topk_idx, topk_weight, gate_layer_stat


@torch.no_grad()
def profile_moe_layer_all_schemes(
    model,
    adapter: MoEArchAdapter,
    layer: nn.Module,
    layer_idx: int,
    hidden: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    schemes: List[MxScheme],
    percdamp: float = 0.01,
    quant_method: str = "gptq",
    gptaq_alpha: float = 0.25,
    actorder: bool = False,
) -> Dict[str, Dict[str, List[float]]]:
    qm = quant_method.strip().lower()
    assert qm in ("gptq", "gptaq")
    use_gptaq = qm == "gptaq"

    dev = hidden.device
    experts = adapter.get_layer_experts(model, layer_idx)
    n_routed = adapter.n_routed
    has_shared = adapter.has_shared_module
    assert len(experts) == n_routed + (1 if has_shared else 0)

    K = adapter.hidden_size
    N_routed = adapter.moe_inter_size

    flat_idx = topk_idx.reshape(-1)
    flat_w = topk_weight.reshape(-1)
    topk = topk_idx.shape[-1]
    order = torch.argsort(flat_idx)
    sorted_exp = flat_idx[order]
    sorted_tok = order // topk
    sorted_w = flat_w[order]
    counts = torch.bincount(sorted_exp, minlength=n_routed).cpu().tolist()
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)

    ns_r = torch.tensor(counts, dtype=torch.int64, device=dev)
    chunk = 65536
    unique_akeys = sorted({(sc.a_bits, sc.a_gsize, sc.a_sym) for sc in schemes})

    W_gu_r_orig = torch.stack(
        [
            torch.cat(
                [
                    adapter.get_expert_linears_dict(experts[e])["gate"].weight.data,
                    adapter.get_expert_linears_dict(experts[e])["up"].weight.data,
                ],
                dim=0,
            )
            for e in range(n_routed)
        ],
        dim=0,
    )
    W_dn_r_orig = torch.stack(
        [adapter.get_expert_linears_dict(experts[e])["down"].weight.data for e in range(n_routed)],
        dim=0,
    )

    qweights_routed: Dict[Any, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    qweights_shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    if not use_gptaq:
        H_in_r = torch.zeros((n_routed, K, K), dtype=torch.float32, device=dev)
        H_dn_r = torch.zeros((n_routed, N_routed, N_routed), dtype=torch.float32, device=dev)
        for e in range(n_routed):
            st, ed = offsets[e], offsets[e + 1]
            m_e = ed - st
            if m_e == 0:
                continue
            lins = adapter.get_expert_linears_dict(experts[e])
            Wg, Wu = lins["gate"].weight.data, lins["up"].weight.data
            scale_h = 2.0 / float(m_e)
            for s in range(st, ed, chunk):
                e_s = min(s + chunk, ed)
                x_c = hidden[sorted_tok[s:e_s]]
                xf = x_c.float()
                H_in_r[e].addmm_(xf.T, xf, beta=1.0, alpha=scale_h)
                z_c = F.silu(F.linear(x_c, Wg)) * F.linear(x_c, Wu)
                zf = z_c.float()
                H_dn_r[e].addmm_(zf.T, zf, beta=1.0, alpha=scale_h)
                del x_c, xf, z_c, zf

        if not actorder:
            Hinv_in_r, dead_in_r = prepare_hinv_batched(H_in_r, ns_r, percdamp=percdamp)
            Hinv_dn_r, dead_dn_r = prepare_hinv_batched(H_dn_r, ns_r, percdamp=percdamp)
            del H_in_r, H_dn_r
            for wk in sorted({sc.weight_key for sc in schemes}):
                wb, wg, ws = wk
                Q_gu_r = gptq_obs_from_hinv(W_gu_r_orig, Hinv_in_r, dead_in_r, wb, wg, ws)
                Q_dn_r = gptq_obs_from_hinv(W_dn_r_orig, Hinv_dn_r, dead_dn_r, wb, wg, ws)
                qweights_routed[wk] = (Q_gu_r[:, :N_routed, :], Q_gu_r[:, N_routed:, :], Q_dn_r)
            del Hinv_in_r, Hinv_dn_r, dead_in_r, dead_dn_r
        else:
            U_in_r, _, dead_in_r, perm_in_r, inv_in_r = prepare_up_batched(
                H_in_r, None, ns_r, percdamp=percdamp, alpha=0.0, actorder=True
            )
            U_dn_r, _, dead_dn_r, perm_dn_r, inv_dn_r = prepare_up_batched(
                H_dn_r, None, ns_r, percdamp=percdamp, alpha=0.0, actorder=True
            )
            del H_in_r, H_dn_r
            for wk in sorted({sc.weight_key for sc in schemes}):
                wb, wg, ws = wk
                Q_gu_r = gptaq_obs_from_up(W_gu_r_orig, U_in_r, None, dead_in_r, wb, wg, ws, perm=perm_in_r, invperm=inv_in_r)
                Q_dn_r = gptaq_obs_from_up(W_dn_r_orig, U_dn_r, None, dead_dn_r, wb, wg, ws, perm=perm_dn_r, invperm=inv_dn_r)
                qweights_routed[wk] = (Q_gu_r[:, :N_routed, :], Q_gu_r[:, N_routed:, :], Q_dn_r)
            del U_in_r, U_dn_r, dead_in_r, dead_dn_r
    else:
        ak_to_schemes: Dict[Tuple[int, int, bool], List[MxScheme]] = defaultdict(list)
        for sc in schemes:
            ak_to_schemes[(sc.a_bits, sc.a_gsize, sc.a_sym)].append(sc)

        for ak, sc_list in ak_to_schemes.items():
            ab, ag, asym = ak
            need_g = (ab < 16) and (gptaq_alpha != 0.0)
            H_in_r = torch.zeros((n_routed, K, K), dtype=torch.float32, device=dev)
            G_in_r = torch.zeros((n_routed, K, K), dtype=torch.float32, device=dev) if need_g else None
            H_dn_r = torch.zeros((n_routed, N_routed, N_routed), dtype=torch.float32, device=dev)
            G_dn_r = torch.zeros((n_routed, N_routed, N_routed), dtype=torch.float32, device=dev) if need_g else None

            for e in range(n_routed):
                st, ed = offsets[e], offsets[e + 1]
                m_e = ed - st
                if m_e == 0:
                    continue
                lins = adapter.get_expert_linears_dict(experts[e])
                Wg, Wu = lins["gate"].weight.data, lins["up"].weight.data
                scale_h = 2.0 / float(m_e)
                for s in range(st, ed, chunk):
                    e_s = min(s + chunk, ed)
                    x_fp = hidden[sorted_tok[s:e_s]]
                    x_q = fake_quant_act(x_fp, ab, ag, asym) if ab < 16 else x_fp
                    xq_f = x_q.float()
                    H_in_r[e].addmm_(xq_f.T, xq_f, beta=1.0, alpha=scale_h)
                    if G_in_r is not None:
                        G_in_r[e].addmm_((x_fp.float() - xq_f).T, xq_f, beta=1.0, alpha=scale_h)

                    z_fp = F.silu(F.linear(x_fp, Wg)) * F.linear(x_fp, Wu)
                    z_q = fake_quant_act(z_fp, ab, ag, asym) if ab < 16 else z_fp
                    zq_f = z_q.float()
                    H_dn_r[e].addmm_(zq_f.T, zq_f, beta=1.0, alpha=scale_h)
                    if G_dn_r is not None:
                        G_dn_r[e].addmm_((z_fp.float() - zq_f).T, zq_f, beta=1.0, alpha=scale_h)
                    del x_fp, x_q, xq_f, z_fp, z_q, zq_f

            U_in_r, P_in_r, dead_in_r, perm_in_r, inv_in_r = prepare_up_batched(
                H_in_r, G_in_r, ns_r, percdamp=percdamp, alpha=gptaq_alpha, actorder=actorder
            )
            U_dn_r, P_dn_r, dead_dn_r, perm_dn_r, inv_dn_r = prepare_up_batched(
                H_dn_r, G_dn_r, ns_r, percdamp=percdamp, alpha=gptaq_alpha, actorder=actorder
            )
            del H_in_r, G_in_r, H_dn_r, G_dn_r

            for wk in sorted({sc.weight_key for sc in sc_list}):
                wb, wg, ws = wk
                Q_gu_r = gptaq_obs_from_up(
                    W_gu_r_orig, U_in_r, P_in_r, dead_in_r, wb, wg, ws, perm=perm_in_r, invperm=inv_in_r
                )
                Q_dn_r = gptaq_obs_from_up(
                    W_dn_r_orig, U_dn_r, P_dn_r, dead_dn_r, wb, wg, ws, perm=perm_dn_r, invperm=inv_dn_r
                )
                qweights_routed[(wk, ak)] = (Q_gu_r[:, :N_routed, :], Q_gu_r[:, N_routed:, :], Q_dn_r)
            del U_in_r, P_in_r, U_dn_r, P_dn_r, dead_in_r, dead_dn_r

    del W_gu_r_orig, W_dn_r_orig

    if has_shared:
        sh_lins = adapter.get_expert_linears_dict(experts[n_routed])
        N_shared = sh_lins["gate"].weight.shape[0]
        m_sh = hidden.shape[0]
        scale_sh = 2.0 / float(m_sh)
        ns_s = torch.tensor([m_sh], dtype=torch.int64, device=dev)
        W_gu_s_orig = torch.cat([sh_lins["gate"].weight.data, sh_lins["up"].weight.data], dim=0).unsqueeze(0)
        W_dn_s_orig = sh_lins["down"].weight.data.unsqueeze(0)

        if not use_gptaq:
            H_in_s = torch.zeros((1, K, K), dtype=torch.float32, device=dev)
            H_dn_s = torch.zeros((1, N_shared, N_shared), dtype=torch.float32, device=dev)
            for s in range(0, m_sh, chunk):
                x_c = hidden[s : s + chunk]
                xf = x_c.float()
                H_in_s[0].addmm_(xf.T, xf, beta=1.0, alpha=scale_sh)
                z_c = F.silu(F.linear(x_c, sh_lins["gate"].weight.data)) * F.linear(x_c, sh_lins["up"].weight.data)
                zf = z_c.float()
                H_dn_s[0].addmm_(zf.T, zf, beta=1.0, alpha=scale_sh)
                del x_c, xf, z_c, zf
            if not actorder:
                Hinv_in_s, dead_in_s = prepare_hinv_batched(H_in_s, ns_s, percdamp=percdamp)
                Hinv_dn_s, dead_dn_s = prepare_hinv_batched(H_dn_s, ns_s, percdamp=percdamp)
                del H_in_s, H_dn_s
                for wk in sorted({sc.weight_key for sc in schemes}):
                    wb, wg, ws = wk
                    Q_gu_s = gptq_obs_from_hinv(W_gu_s_orig, Hinv_in_s, dead_in_s, wb, wg, ws)
                    Q_dn_s = gptq_obs_from_hinv(W_dn_s_orig, Hinv_dn_s, dead_dn_s, wb, wg, ws)
                    qweights_shared[wk] = (Q_gu_s[0, :N_shared, :], Q_gu_s[0, N_shared:, :], Q_dn_s[0])
                del Hinv_in_s, Hinv_dn_s, dead_in_s, dead_dn_s
            else:
                U_in_s, _, dead_in_s, perm_in_s, inv_in_s = prepare_up_batched(
                    H_in_s, None, ns_s, percdamp=percdamp, alpha=0.0, actorder=True
                )
                U_dn_s, _, dead_dn_s, perm_dn_s, inv_dn_s = prepare_up_batched(
                    H_dn_s, None, ns_s, percdamp=percdamp, alpha=0.0, actorder=True
                )
                del H_in_s, H_dn_s
                for wk in sorted({sc.weight_key for sc in schemes}):
                    wb, wg, ws = wk
                    Q_gu_s = gptaq_obs_from_up(W_gu_s_orig, U_in_s, None, dead_in_s, wb, wg, ws, perm=perm_in_s, invperm=inv_in_s)
                    Q_dn_s = gptaq_obs_from_up(W_dn_s_orig, U_dn_s, None, dead_dn_s, wb, wg, ws, perm=perm_dn_s, invperm=inv_dn_s)
                    qweights_shared[wk] = (Q_gu_s[0, :N_shared, :], Q_gu_s[0, N_shared:, :], Q_dn_s[0])
                del U_in_s, U_dn_s, dead_in_s, dead_dn_s
        else:
            ak_to_schemes_s: Dict[Tuple[int, int, bool], List[MxScheme]] = defaultdict(list)
            for sc in schemes:
                ak_to_schemes_s[(sc.a_bits, sc.a_gsize, sc.a_sym)].append(sc)
            for ak, sc_list in ak_to_schemes_s.items():
                ab, ag, asym = ak
                need_g = (ab < 16) and (gptaq_alpha != 0.0)
                H_in_s = torch.zeros((1, K, K), dtype=torch.float32, device=dev)
                G_in_s = torch.zeros((1, K, K), dtype=torch.float32, device=dev) if need_g else None
                H_dn_s = torch.zeros((1, N_shared, N_shared), dtype=torch.float32, device=dev)
                G_dn_s = torch.zeros((1, N_shared, N_shared), dtype=torch.float32, device=dev) if need_g else None
                for s in range(0, m_sh, chunk):
                    x_fp = hidden[s : s + chunk]
                    x_q = fake_quant_act(x_fp, ab, ag, asym) if ab < 16 else x_fp
                    xq_f = x_q.float()
                    H_in_s[0].addmm_(xq_f.T, xq_f, beta=1.0, alpha=scale_sh)
                    if G_in_s is not None:
                        G_in_s[0].addmm_((x_fp.float() - xq_f).T, xq_f, beta=1.0, alpha=scale_sh)
                    z_fp = F.silu(F.linear(x_fp, sh_lins["gate"].weight.data)) * F.linear(
                        x_fp, sh_lins["up"].weight.data
                    )
                    z_q = fake_quant_act(z_fp, ab, ag, asym) if ab < 16 else z_fp
                    zq_f = z_q.float()
                    H_dn_s[0].addmm_(zq_f.T, zq_f, beta=1.0, alpha=scale_sh)
                    if G_dn_s is not None:
                        G_dn_s[0].addmm_((z_fp.float() - zq_f).T, zq_f, beta=1.0, alpha=scale_sh)
                    del x_fp, x_q, xq_f, z_fp, z_q, zq_f
                U_in_s, P_in_s, dead_in_s, perm_in_s, inv_in_s = prepare_up_batched(
                    H_in_s, G_in_s, ns_s, percdamp=percdamp, alpha=gptaq_alpha, actorder=actorder
                )
                U_dn_s, P_dn_s, dead_dn_s, perm_dn_s, inv_dn_s = prepare_up_batched(
                    H_dn_s, G_dn_s, ns_s, percdamp=percdamp, alpha=gptaq_alpha, actorder=actorder
                )
                del H_in_s, G_in_s, H_dn_s, G_dn_s
                for wk in sorted({sc.weight_key for sc in sc_list}):
                    wb, wg, ws = wk
                    Q_gu_s = gptaq_obs_from_up(
                        W_gu_s_orig, U_in_s, P_in_s, dead_in_s, wb, wg, ws, perm=perm_in_s, invperm=inv_in_s
                    )
                    Q_dn_s = gptaq_obs_from_up(
                        W_dn_s_orig, U_dn_s, P_dn_s, dead_dn_s, wb, wg, ws, perm=perm_dn_s, invperm=inv_dn_s
                    )
                    qweights_shared[(wk, ak)] = (Q_gu_s[0, :N_shared, :], Q_gu_s[0, N_shared:, :], Q_dn_s[0])
                del U_in_s, P_in_s, U_dn_s, P_dn_s, dead_in_s, dead_dn_s
        del W_gu_s_orig, W_dn_s_orig

    n_total_exps = len(experts)
    err_sq = {sc.name: [[0.0, 0.0, 0.0] for _ in range(n_total_exps)] for sc in schemes}

    for e in range(n_total_exps):
        is_shared = has_shared and (e == n_routed)
        if is_shared:
            st, ed = 0, hidden.shape[0]
        else:
            st, ed = offsets[e], offsets[e + 1]
        if ed - st == 0:
            continue

        lins = adapter.get_expert_linears_dict(experts[e])
        Wg_fp, Wu_fp, Wd_fp = lins["gate"].weight.data, lins["up"].weight.data, lins["down"].weight.data

        for s in range(st, ed, chunk):
            e_s = min(s + chunk, ed)
            if is_shared:
                x_c = hidden[s:e_s]
                sh_scale = adapter.compute_shared_gate_scale(layer, x_c)
                g_sq = sh_scale.to(torch.float64).pow(2) if sh_scale is not None else None
            else:
                x_c = hidden[sorted_tok[s:e_s]]
                g_sq = sorted_w[s:e_s].to(torch.float64).pow(2)

            gate_fp = F.linear(x_c, Wg_fp)
            up_fp = F.linear(x_c, Wu_fp)
            silu_gate_fp = F.silu(gate_fp)
            z_fp = silu_gate_fp * up_fp
            y_fp = F.linear(z_fp, Wd_fp).to(torch.float64)

            qx_map = {ak: fake_quant_act(x_c, *ak) for ak in unique_akeys}
            qz_map = {ak: fake_quant_act(z_fp, *ak) for ak in unique_akeys}

            for sc in schemes:
                ak = (sc.a_bits, sc.a_gsize, sc.a_sym)
                wk = sc.weight_key
                q_key = (wk, ak) if use_gptaq else wk
                if is_shared:
                    Qg, Qu, Qd = qweights_shared[q_key]
                else:
                    Qg_all, Qu_all, Qd_all = qweights_routed[q_key]
                    Qg, Qu, Qd = Qg_all[e], Qu_all[e], Qd_all[e]

                y_g = F.linear(F.silu(F.linear(qx_map[ak], Qg)) * up_fp, Wd_fp).to(torch.float64)
                d2_g = (y_g - y_fp).pow_(2).sum(dim=1)
                if g_sq is not None:
                    d2_g.mul_(g_sq)
                err_sq[sc.name][e][0] += float(d2_g.sum().item())

                y_u = F.linear(silu_gate_fp * F.linear(qx_map[ak], Qu), Wd_fp).to(torch.float64)
                d2_u = (y_u - y_fp).pow_(2).sum(dim=1)
                if g_sq is not None:
                    d2_u.mul_(g_sq)
                err_sq[sc.name][e][1] += float(d2_u.sum().item())

                y_d = F.linear(qz_map[ak], Qd).to(torch.float64)
                d2_d = (y_d - y_fp).pow_(2).sum(dim=1)
                if g_sq is not None:
                    d2_d.mul_(g_sq)
                err_sq[sc.name][e][2] += float(d2_d.sum().item())

    return {
        sc_name: {str(e): [math.sqrt(v) for v in vals] for e, vals in enumerate(exp_list)}
        for sc_name, exp_list in err_sq.items()
    }


@torch.no_grad()
def profile_dense_layer_all_schemes(
    adapter: MoEArchAdapter,
    layer: nn.Module,
    hidden: torch.Tensor,
    schemes: List[MxScheme],
    percdamp: float = 0.01,
    quant_method: str = "gptq",
    gptaq_alpha: float = 0.25,
    actorder: bool = False,
) -> Dict[str, Dict[str, List[float]]]:
    qm = quant_method.strip().lower()
    use_gptaq = qm == "gptaq"
    dev = hidden.device
    lins = adapter.get_expert_linears_dict(adapter.get_ffn_module(layer))
    K = adapter.hidden_size
    N_dense = lins["gate"].weight.shape[0]
    m_tot = hidden.shape[0]
    scale_h = 2.0 / float(m_tot)
    chunk = 16384
    ns_vec = torch.tensor([m_tot], dtype=torch.int64, device=dev)
    W_gu_orig = torch.cat([lins["gate"].weight.data, lins["up"].weight.data], dim=0).unsqueeze(0)
    W_dn_orig = lins["down"].weight.data.unsqueeze(0)

    unique_akeys = sorted({(sc.a_bits, sc.a_gsize, sc.a_sym) for sc in schemes})
    qw_map: Dict[Any, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    if not use_gptaq:
        H_in = torch.zeros((1, K, K), dtype=torch.float32, device=dev)
        H_dn = torch.zeros((1, N_dense, N_dense), dtype=torch.float32, device=dev)
        for s in range(0, m_tot, chunk):
            x_c = hidden[s : s + chunk]
            xf = x_c.float()
            H_in[0].addmm_(xf.T, xf, beta=1.0, alpha=scale_h)
            z_c = F.silu(F.linear(x_c, lins["gate"].weight.data)) * F.linear(x_c, lins["up"].weight.data)
            zf = z_c.float()
            H_dn[0].addmm_(zf.T, zf, beta=1.0, alpha=scale_h)
            del x_c, xf, z_c, zf
        if not actorder:
            Hinv_in, dead_in = prepare_hinv_batched(H_in, ns_vec, percdamp=percdamp)
            Hinv_dn, dead_dn = prepare_hinv_batched(H_dn, ns_vec, percdamp=percdamp)
            del H_in, H_dn
            for wk in sorted({sc.weight_key for sc in schemes}):
                wb, wg, ws = wk
                Q_gu = gptq_obs_from_hinv(W_gu_orig, Hinv_in, dead_in, wb, wg, ws)
                Q_dn = gptq_obs_from_hinv(W_dn_orig, Hinv_dn, dead_dn, wb, wg, ws)
                qw_map[wk] = (Q_gu[0, :N_dense, :], Q_gu[0, N_dense:, :], Q_dn[0])
            del Hinv_in, Hinv_dn, dead_in, dead_dn
        else:
            U_in, _, dead_in, perm_in, inv_in = prepare_up_batched(H_in, None, ns_vec, percdamp=percdamp, alpha=0.0, actorder=True)
            U_dn, _, dead_dn, perm_dn, inv_dn = prepare_up_batched(H_dn, None, ns_vec, percdamp=percdamp, alpha=0.0, actorder=True)
            del H_in, H_dn
            for wk in sorted({sc.weight_key for sc in schemes}):
                wb, wg, ws = wk
                Q_gu = gptaq_obs_from_up(W_gu_orig, U_in, None, dead_in, wb, wg, ws, perm=perm_in, invperm=inv_in)
                Q_dn = gptaq_obs_from_up(W_dn_orig, U_dn, None, dead_dn, wb, wg, ws, perm=perm_dn, invperm=inv_dn)
                qw_map[wk] = (Q_gu[0, :N_dense, :], Q_gu[0, N_dense:, :], Q_dn[0])
            del U_in, U_dn, dead_in, dead_dn
    else:
        ak_to_schemes_d: Dict[Tuple[int, int, bool], List[MxScheme]] = defaultdict(list)
        for sc in schemes:
            ak_to_schemes_d[(sc.a_bits, sc.a_gsize, sc.a_sym)].append(sc)
        for ak, sc_list in ak_to_schemes_d.items():
            ab, ag, asym = ak
            need_g = (ab < 16) and (gptaq_alpha != 0.0)
            H_in = torch.zeros((1, K, K), dtype=torch.float32, device=dev)
            G_in = torch.zeros((1, K, K), dtype=torch.float32, device=dev) if need_g else None
            H_dn = torch.zeros((1, N_dense, N_dense), dtype=torch.float32, device=dev)
            G_dn = torch.zeros((1, N_dense, N_dense), dtype=torch.float32, device=dev) if need_g else None
            for s in range(0, m_tot, chunk):
                x_fp = hidden[s : s + chunk]
                x_q = fake_quant_act(x_fp, ab, ag, asym) if ab < 16 else x_fp
                xq_f = x_q.float()
                H_in[0].addmm_(xq_f.T, xq_f, beta=1.0, alpha=scale_h)
                if G_in is not None:
                    G_in[0].addmm_((x_fp.float() - xq_f).T, xq_f, beta=1.0, alpha=scale_h)
                z_fp = F.silu(F.linear(x_fp, lins["gate"].weight.data)) * F.linear(x_fp, lins["up"].weight.data)
                z_q = fake_quant_act(z_fp, ab, ag, asym) if ab < 16 else z_fp
                zq_f = z_q.float()
                H_dn[0].addmm_(zq_f.T, zq_f, beta=1.0, alpha=scale_h)
                if G_dn is not None:
                    G_dn[0].addmm_((z_fp.float() - zq_f).T, zq_f, beta=1.0, alpha=scale_h)
                del x_fp, x_q, xq_f, z_fp, z_q, zq_f
            U_in, P_in, dead_in, perm_in, inv_in = prepare_up_batched(
                H_in, G_in, ns_vec, percdamp=percdamp, alpha=gptaq_alpha, actorder=actorder
            )
            U_dn, P_dn, dead_dn, perm_dn, inv_dn = prepare_up_batched(
                H_dn, G_dn, ns_vec, percdamp=percdamp, alpha=gptaq_alpha, actorder=actorder
            )
            del H_in, G_in, H_dn, G_dn
            for wk in sorted({sc.weight_key for sc in sc_list}):
                wb, wg, ws = wk
                Q_gu = gptaq_obs_from_up(W_gu_orig, U_in, P_in, dead_in, wb, wg, ws, perm=perm_in, invperm=inv_in)
                Q_dn = gptaq_obs_from_up(W_dn_orig, U_dn, P_dn, dead_dn, wb, wg, ws, perm=perm_dn, invperm=inv_dn)
                qw_map[(wk, ak)] = (Q_gu[0, :N_dense, :], Q_gu[0, N_dense:, :], Q_dn[0])
            del U_in, P_in, U_dn, P_dn, dead_in, dead_dn

    del W_gu_orig, W_dn_orig

    err_sq = {sc.name: [0.0, 0.0, 0.0] for sc in schemes}
    Wg_fp, Wu_fp, Wd_fp = lins["gate"].weight.data, lins["up"].weight.data, lins["down"].weight.data

    for s in range(0, m_tot, chunk):
        x_c = hidden[s : s + chunk]
        gate_fp = F.linear(x_c, Wg_fp)
        up_fp = F.linear(x_c, Wu_fp)
        silu_gate_fp = F.silu(gate_fp)
        z_fp = silu_gate_fp * up_fp
        y_fp = F.linear(z_fp, Wd_fp).to(torch.float64)

        qx_map = {ak: fake_quant_act(x_c, *ak) for ak in unique_akeys}
        qz_map = {ak: fake_quant_act(z_fp, *ak) for ak in unique_akeys}

        for sc in schemes:
            ak = (sc.a_bits, sc.a_gsize, sc.a_sym)
            q_key = (sc.weight_key, ak) if use_gptaq else sc.weight_key
            Qg, Qu, Qd = qw_map[q_key]
            y_g = F.linear(F.silu(F.linear(qx_map[ak], Qg)) * up_fp, Wd_fp).to(torch.float64)
            err_sq[sc.name][0] += float((y_g - y_fp).pow_(2).sum().item())

            y_u = F.linear(silu_gate_fp * F.linear(qx_map[ak], Qu), Wd_fp).to(torch.float64)
            err_sq[sc.name][1] += float((y_u - y_fp).pow_(2).sum().item())

            y_d = F.linear(qz_map[ak], Qd).to(torch.float64)
            err_sq[sc.name][2] += float((y_d - y_fp).pow_(2).sum().item())

    return {sc_name: {"0": [math.sqrt(v) for v in vals]} for sc_name, vals in err_sq.items()}


# ---------------------------------------------------------------------------
# Sequential Mixed-Precision GPTQ/GPTAQ Calibration + Real Bit-Packing + HF Export
# ---------------------------------------------------------------------------


class _RealMxMoEFFNWrapper(nn.Module):
    def __init__(
        self,
        gate_mod: nn.Module,
        mx_layer: nn.Module,
        adapter: MoEArchAdapter,
        parent_layer: nn.Module,
        shared_expert_gate: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.gate = gate_mod
        self.shared_expert_gate = shared_expert_gate
        self.mx_layer = mx_layer
        self.adapter = adapter
        self._parent_layer_ref = [parent_layer]

    def forward(self, hidden_states: torch.Tensor):
        orig_shape = hidden_states.shape
        gate_out = self.gate(hidden_states)
        topk_idx, topk_weight = self.adapter.parse_gate_output(gate_out)
        x_2d = hidden_states.reshape(-1, self.adapter.hidden_size)
        sh_scale = None
        if self.shared_expert_gate is not None:
            sh_scale = torch.sigmoid(self.shared_expert_gate(x_2d)).squeeze(-1)
        out = self.mx_layer(x_2d, topk_idx, topk_weight, shared_gate_scale=sh_scale).reshape(orig_shape)
        if self.adapter.model_type in ("qwen2_moe", "mixtral"):
            return out, gate_out
        return out


def _replace_ffn_module(layer: nn.Module, adapter: MoEArchAdapter, new_ffn: nn.Module) -> None:
    if adapter.model_type == "mixtral":
        layer.block_sparse_moe = new_ffn
    else:
        layer.mlp = new_ffn


def export_packed_hf_checkpoint(
    model: nn.Module,
    tokenizer,
    adapter: MoEArchAdapter,
    packed_moe_tensors: Dict[str, torch.Tensor],
    qconfig_dict: dict,
    save_hf_dir: Path,
    source_model_path: Optional[str],
    rotate: bool,
    seed: int,
    extra_quant_meta: Optional[dict] = None,
    max_shard_bytes: int = 4 * 1024**3,
) -> dict:
    from safetensors.torch import save_file

    save_hf_dir = Path(save_hf_dir)
    save_hf_dir.mkdir(parents=True, exist_ok=True)
    for old_st in save_hf_dir.glob("model-*.safetensors"):
        old_st.unlink()
    if (save_hf_dir / "model.safetensors").exists():
        (save_hf_dir / "model.safetensors").unlink()

    non_moe_tensors: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if (
            ".mlp.experts." in k
            or ".mlp.shared_experts." in k
            or ".mlp.shared_expert." in k
            or ".block_sparse_moe.experts." in k
            or ".mx_layer." in k
        ):
            continue
        non_moe_tensors[k] = v.detach().cpu().contiguous()

    all_tensors: Dict[str, torch.Tensor] = {}
    all_tensors.update(non_moe_tensors)
    all_tensors.update(packed_moe_tensors)

    non_moe_bytes = sum(t.numel() * t.element_size() for t in non_moe_tensors.values())
    packed_moe_bytes = sum(t.numel() * t.element_size() for t in packed_moe_tensors.values())
    total_bytes = non_moe_bytes + packed_moe_bytes

    shards: List[Dict[str, torch.Tensor]] = []
    cur_shard: Dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for name, tensor in all_tensors.items():
        t_bytes = tensor.numel() * tensor.element_size()
        if cur_shard and (cur_bytes + t_bytes > max_shard_bytes):
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[name] = tensor
        cur_bytes += t_bytes
    if cur_shard:
        shards.append(cur_shard)

    num_shards = len(shards)
    weight_map: Dict[str, str] = {}
    for idx, shard_dict in enumerate(shards, start=1):
        shard_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
        save_file(shard_dict, str(save_hf_dir / shard_name), metadata={"format": "pt"})
        for t_name in shard_dict:
            weight_map[t_name] = shard_name

    index_payload = {
        "metadata": {
            "total_size": int(total_bytes),
            "non_moe_bytes": int(non_moe_bytes),
            "packed_moe_bytes": int(packed_moe_bytes),
            "format": "mxmoe_packed_v1",
        },
        "weight_map": weight_map,
    }
    with open(save_hf_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump(index_payload, f, indent=2)

    with open(save_hf_dir / "mxmoe_qconfig.json", "w", encoding="utf-8") as f:
        json.dump(qconfig_dict, f, indent=2)

    src_dir = Path(source_model_path) if (source_model_path and Path(source_model_path).is_dir()) else None
    if src_dir is not None:
        raw_cfg_path = src_dir / "config.json"
        if raw_cfg_path.is_file():
            with open(raw_cfg_path, "r", encoding="utf-8") as f:
                cfg_dict = json.load(f)
        else:
            cfg_dict = model.config.to_dict()
        for item in src_dir.iterdir():
            if not item.is_file():
                continue
            if item.name in ("config.json", "model.safetensors", "model.safetensors.index.json"):
                continue
            if item.suffix in (".safetensors", ".bin", ".pt", ".pth"):
                continue
            if item.name.startswith("."):
                continue
            shutil.copy2(item, save_hf_dir / item.name)
    else:
        cfg_dict = model.config.to_dict()
        tokenizer.save_pretrained(str(save_hf_dir))

    shared_inter_size = int(round(adapter.moe_inter_size * adapter.num_shared_units)) if adapter.has_shared_module else 0
    mxmoe_meta = {
        "quant_method": "mxmoe",
        "format_version": 1,
        "packed": True,
        "zero_fake_quant": True,
        "hadamard_rotated": bool(rotate),
        "hadamard_seed": int(seed),
        "center_embeddings": bool(rotate),
        "fuse_shared_experts": bool(adapter.has_shared_module),
        "n_routed_experts": int(adapter.n_routed),
        "moe_inter_size": int(adapter.moe_inter_size),
        "shared_inter_size": int(shared_inter_size),
        "first_k_dense_replace": int(adapter.first_k_dense),
        "dense_layers_kept_bf16": True,
        "qconfig_file": "mxmoe_qconfig.json",
    }
    if extra_quant_meta:
        mxmoe_meta.update(extra_quant_meta)

    cfg_dict["tie_word_embeddings"] = False
    cfg_dict["mxmoe_quantization"] = mxmoe_meta
    with open(save_hf_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2, ensure_ascii=False)

    export_info = {
        "save_hf_dir": str(save_hf_dir),
        "num_shards": num_shards,
        "num_tensors": len(all_tensors),
        "num_packed_moe_tensors": len(packed_moe_tensors),
        "non_moe_gib": round(non_moe_bytes / (1024**3), 4),
        "packed_moe_gib": round(packed_moe_bytes / (1024**3), 4),
        "total_gib": round(total_bytes / (1024**3), 4),
    }
    print(
        f"[export_packed_hf] Saved {num_shards} safetensors shards to {save_hf_dir} "
        f"(total={export_info['total_gib']:.2f} GiB: non_moe={export_info['non_moe_gib']:.2f} GiB + "
        f"packed_moe={export_info['packed_moe_gib']:.2f} GiB, tensors={len(all_tensors)})",
        flush=True,
    )
    return export_info


@torch.no_grad()
def quantize_and_eval_ppl_streaming(
    model,
    tokenizer,
    adapter: MoEArchAdapter,
    model_id: str,
    qconfig_dict: Optional[dict],
    uniform_scheme: Optional[MxScheme],
    rotate: bool,
    nsamples_gptq: int = 128,
    seqlen: int = 4096,
    seed: int = 42,
    percdamp: float = 0.01,
    cache_dir: Optional[Path] = None,
    device: torch.device = torch.device("cuda:0"),
    save_hf_dir: Optional[Path | str] = None,
    eval_ppl: bool = True,
    source_model_path: Optional[str] = None,
    extra_quant_meta: Optional[dict] = None,
    *,
    quant_method: str = "gptq",
    gptaq_alpha: float = 0.25,
    actorder: bool = False,
) -> dict:
    qm = quant_method.strip().lower()
    assert qm in ("gptq", "gptaq"), f"Unsupported quant_method: {quant_method!r}"
    use_gptaq = qm == "gptaq"

    t_start = time.time()
    if rotate:
        fuse_and_rotate_model(model, adapter, seed=seed, device=device)

    do_quant = (qconfig_dict is not None) or (uniform_scheme is not None)
    assert do_quant or eval_ppl, "Nothing to do when both do_quant=False and eval_ppl=False"

    trainloader, testenc = load_wikitext2(
        tokenizer,
        model_id=model_id,
        nsamples=nsamples_gptq,
        seed=seed,
        seqlen=seqlen,
        cache_dir=cache_dir,
        test_only=(not do_quant),
    )
    n_test = (testenc.numel() // seqlen) if eval_ppl else 0
    test_batches = [testenc[:, i * seqlen : (i + 1) * seqlen] for i in range(n_test)] if eval_ppl else []

    if do_quant:
        calib_inps, layer_kwargs = capture_layer0_inputs(model, trainloader, device)
        calib_outs = torch.empty_like(calib_inps)
        if use_gptaq:
            fp_inps = torch.empty(calib_inps.shape, dtype=calib_inps.dtype, device="cpu", pin_memory=True)
            fp_inps.copy_(calib_inps, non_blocking=True)
            torch.cuda.synchronize(device)
        else:
            fp_inps = None
    else:
        calib_inps = calib_outs = fp_inps = None
        _, layer_kwargs = capture_layer0_inputs(model, test_batches[:1], device)

    if eval_ppl:
        test_inps, _ = capture_layer0_inputs(model, test_batches, device)
        test_outs = torch.empty_like(test_inps)
    else:
        test_inps = test_outs = None

    num_layers = adapter.num_layers
    K = adapter.hidden_size
    N_routed = adapter.moe_inter_size
    n_routed = adapter.n_routed
    has_shared = adapter.has_shared_module
    N_shared = int(round(N_routed * adapter.num_shared_units)) if has_shared else 0

    if do_quant:
        from mxmoe.runtime import (
            MxMoERuntimeLayer,
            MxMoEWorkspace,
            SCHEME_FP16,
            fake_quant_act_ref,
            gptaq_quantize_and_pack_batched,
            gptq_quantize_and_pack_batched,
            qcfg_str_to_scheme_id,
        )

        shared_ws = MxMoEWorkspace(
            max_tokens=seqlen,
            num_experts=n_routed,
            topk=adapter.topk,
            hidden_size=K,
            moe_inter_size=N_routed,
            shared_inter_size=N_shared,
            has_shared=has_shared,
            device=device,
        )
    else:
        shared_ws = None

    packed_moe_tensors: Dict[str, torch.Tensor] = {}
    export_qconfig_dict: Dict[str, Any] = {}
    if qconfig_dict is not None and "LT" in qconfig_dict:
        export_qconfig_dict["LT"] = qconfig_dict["LT"]

    streams_diverged = False

    for layer_idx in range(num_layers):
        lt0 = time.time()
        layer = model.model.layers[layer_idx].to(device)
        experts = adapter.get_layer_experts(model, layer_idx)
        is_dense = adapter.is_dense_layer(layer_idx)

        if do_quant and is_dense:
            export_qconfig_dict[str(layer_idx)] = {"dense_bf16": True, "experts": {}}
            replay_layer_inplace(layer, calib_inps, calib_outs, layer_kwargs)
            calib_inps, calib_outs = calib_outs, calib_inps
            if use_gptaq and fp_inps is not None:
                if not streams_diverged:
                    fp_inps.copy_(calib_inps, non_blocking=True)
                    torch.cuda.synchronize(device)
                else:
                    kw_clean = {k: v for k, v in layer_kwargs.items() if v is not None}
                    for i in range(fp_inps.shape[0]):
                        x_fp_i = fp_inps[i].to(device, non_blocking=True).unsqueeze(0)
                        out_fp_i = layer(x_fp_i, **kw_clean)
                        h_fp_i = out_fp_i[0] if isinstance(out_fp_i, tuple) else out_fp_i
                        fp_inps[i].copy_(h_fp_i.squeeze(0), non_blocking=True)
                    torch.cuda.synchronize(device)
            if eval_ppl:
                replay_layer_inplace(layer, test_inps, test_outs, layer_kwargs)
                test_inps, test_outs = test_outs, test_inps
        elif do_quant and not is_dense:
            layer_scheme_map: Dict[Tuple[int, str], MxScheme] = {}
            if uniform_scheme is not None:
                for e in range(len(experts)):
                    for b in BLOCKS:
                        layer_scheme_map[(e, b)] = uniform_scheme
            else:
                l_exp_cfg = qconfig_dict[str(layer_idx)]["experts"]
                for e in range(len(experts)):
                    ecfg = l_exp_cfg[str(e)]
                    for b in BLOCKS:
                        d = ecfg[b]
                        w_b, a_b, wg, ws = int(d["w_bits"]), int(d["a_bits"]), int(d["w_gsize"]), bool(d["w_sym"])
                        if w_b >= 16 and a_b >= 16:
                            layer_scheme_map[(e, b)] = MxScheme("fp16", 16, -1, True, 16, -1, True)
                        else:
                            name = f"w{w_b}a{a_b}_g{wg}_{'sym' if ws else 'asym'}"
                            layer_scheme_map[(e, b)] = ALL_SCHEMES[name]

            export_qconfig_dict[str(layer_idx)] = {
                "experts": {
                    str(e): {b: layer_scheme_map[(e, b)].to_qlinear_dict() for b in BLOCKS}
                    for e in range(len(experts))
                }
            }

            E_tot = n_routed + (1 if has_shared else 0)
            packed_gu_w: List[Optional[torch.Tensor]] = [None] * E_tot
            packed_gu_s: List[Optional[torch.Tensor]] = [None] * E_tot
            packed_dn_w: List[Optional[torch.Tensor]] = [None] * E_tot
            packed_dn_s: List[Optional[torch.Tensor]] = [None] * E_tot
            gu_sids: List[int] = [0] * E_tot
            dn_sids: List[int] = [0] * E_tot

            gu_groups: Dict[int, List[int]] = defaultdict(list)
            dn_groups: Dict[int, List[int]] = defaultdict(list)
            for e in range(n_routed):
                sc_g = layer_scheme_map[(e, "gate")]
                sc_u = layer_scheme_map[(e, "up")]
                sc_d = layer_scheme_map[(e, "down")]
                sid_g = qcfg_str_to_scheme_id(sc_g.name)
                sid_u = qcfg_str_to_scheme_id(sc_u.name)
                sid_d = qcfg_str_to_scheme_id(sc_d.name)
                assert sid_g == sid_u, f"Mismatched gate/up scheme for layer {layer_idx} expert {e}: {sid_g} vs {sid_u}"
                gu_sids[e] = sid_g
                dn_sids[e] = sid_d
                gu_groups[sid_g].append(e)
                dn_groups[sid_d].append(e)

            ffn = adapter.get_ffn_module(layer)
            kw_clean = {k: v for k, v in layer_kwargs.items() if v is not None}
            chunk = 65536

            if not use_gptaq:
                # --- Standard MxMoE Symmetric GPTQ Path (100% untouched original logic) ---
                hidden_chunks: List[torch.Tensor] = []
                topk_idx_chunks: List[torch.Tensor] = []

                def _gptq_stop_hook(_m, args):
                    x_ffn = args[0].detach()
                    hidden_chunks.append(x_ffn)
                    topk_idx_chunks.append(adapter.parse_gate_output(ffn.gate(x_ffn))[0])
                    raise _StopBeforeFFN

                h_pre = ffn.register_forward_pre_hook(_gptq_stop_hook)
                try:
                    for i in range(calib_inps.shape[0]):
                        try:
                            layer(calib_inps[i].unsqueeze(0), **kw_clean)
                        except _StopBeforeFFN:
                            pass
                finally:
                    h_pre.remove()

                hidden = torch.cat([c.reshape(-1, c.shape[-1]) for c in hidden_chunks], dim=0)
                hidden_chunks.clear()
                topk_idx = torch.cat([t.reshape(-1, t.shape[-1]) for t in topk_idx_chunks], dim=0)
                del topk_idx_chunks

                flat_idx = topk_idx.reshape(-1)
                topk = topk_idx.shape[-1]
                order = torch.argsort(flat_idx)
                sorted_exp = flat_idx[order]
                sorted_tok = order // topk
                counts = torch.bincount(sorted_exp, minlength=n_routed).cpu().tolist()
                offsets = [0]
                for c in counts:
                    offsets.append(offsets[-1] + c)

                H_in_r = torch.zeros((n_routed, K, K), dtype=torch.float32, device=device)
                H_dn_r = torch.zeros((n_routed, N_routed, N_routed), dtype=torch.float32, device=device)
                ns_r = torch.tensor(counts, dtype=torch.int64, device=device)

                for e in range(n_routed):
                    st, ed = offsets[e], offsets[e + 1]
                    m_e = ed - st
                    if m_e == 0:
                        continue
                    lins_e = adapter.get_expert_linears_dict(experts[e])
                    sc_h = 2.0 / float(m_e)
                    for s in range(st, ed, chunk):
                        e_s = min(s + chunk, ed)
                        x_c = hidden[sorted_tok[s:e_s]]
                        xf = x_c.float()
                        H_in_r[e].addmm_(xf.T, xf, beta=1.0, alpha=sc_h)
                        z_c = F.silu(F.linear(x_c, lins_e["gate"].weight.data)) * F.linear(
                            x_c, lins_e["up"].weight.data
                        )
                        zf = z_c.float()
                        H_dn_r[e].addmm_(zf.T, zf, beta=1.0, alpha=sc_h)
                        del x_c, xf, z_c, zf

                if not actorder:
                    Hinv_in_r, dead_in_r = prepare_hinv_batched(H_in_r, ns_r, percdamp=percdamp)
                    Hinv_dn_r, dead_dn_r = prepare_hinv_batched(H_dn_r, ns_r, percdamp=percdamp)
                    perm_in_r = inv_in_r = perm_dn_r = inv_dn_r = None
                else:
                    Hinv_in_r, _, dead_in_r, perm_in_r, inv_in_r = prepare_up_batched(
                        H_in_r, None, ns_r, percdamp=percdamp, alpha=0.0, actorder=True
                    )
                    Hinv_dn_r, _, dead_dn_r, perm_dn_r, inv_dn_r = prepare_up_batched(
                        H_dn_r, None, ns_r, percdamp=percdamp, alpha=0.0, actorder=True
                    )
                del H_in_r, H_dn_r

                for sid_gu, e_list in gu_groups.items():
                    idx_t = torch.tensor(e_list, dtype=torch.int64, device=device)
                    W_sub = torch.stack(
                        [
                            torch.cat(
                                [
                                    adapter.get_expert_linears_dict(experts[e])["gate"].weight.data,
                                    adapter.get_expert_linears_dict(experts[e])["up"].weight.data,
                                ],
                                dim=0,
                            )
                            for e in e_list
                        ],
                        dim=0,
                    )
                    if not actorder:
                        pairs = gptq_quantize_and_pack_batched(W_sub, Hinv_in_r[idx_t], dead_in_r[idx_t], sid_gu)
                    else:
                        pairs, _ = gptaq_quantize_and_pack_batched(
                            W_sub,
                            Hinv_in_r[idx_t],
                            None,
                            dead_in_r[idx_t],
                            sid_gu,
                            perm=perm_in_r[idx_t] if perm_in_r is not None else None,
                            invperm=inv_in_r[idx_t] if inv_in_r is not None else None,
                        )
                    for k_i, e in enumerate(e_list):
                        packed_gu_w[e], packed_gu_s[e] = pairs[k_i]
                    del W_sub, pairs

                for sid_dn, e_list in dn_groups.items():
                    idx_t = torch.tensor(e_list, dtype=torch.int64, device=device)
                    W_sub = torch.stack(
                        [adapter.get_expert_linears_dict(experts[e])["down"].weight.data for e in e_list],
                        dim=0,
                    )
                    if not actorder:
                        pairs = gptq_quantize_and_pack_batched(W_sub, Hinv_dn_r[idx_t], dead_dn_r[idx_t], sid_dn)
                    else:
                        pairs, _ = gptaq_quantize_and_pack_batched(
                            W_sub,
                            Hinv_dn_r[idx_t],
                            None,
                            dead_dn_r[idx_t],
                            sid_dn,
                            perm=perm_dn_r[idx_t] if perm_dn_r is not None else None,
                            invperm=inv_dn_r[idx_t] if inv_dn_r is not None else None,
                        )
                    for k_i, e in enumerate(e_list):
                        packed_dn_w[e], packed_dn_s[e] = pairs[k_i]
                    del W_sub, pairs

                del Hinv_in_r, Hinv_dn_r, dead_in_r, dead_dn_r

                if has_shared:
                    sh_lins = adapter.get_expert_linears_dict(experts[n_routed])
                    H_in_s = torch.zeros((1, K, K), dtype=torch.float32, device=device)
                    H_dn_s = torch.zeros((1, N_shared, N_shared), dtype=torch.float32, device=device)
                    m_sh = hidden.shape[0]
                    sc_sh = 2.0 / float(m_sh)
                    for s in range(0, m_sh, chunk):
                        x_c = hidden[s : s + chunk]
                        xf = x_c.float()
                        H_in_s[0].addmm_(xf.T, xf, beta=1.0, alpha=sc_sh)
                        z_c = F.silu(F.linear(x_c, sh_lins["gate"].weight.data)) * F.linear(
                            x_c, sh_lins["up"].weight.data
                        )
                        zf = z_c.float()
                        H_dn_s[0].addmm_(zf.T, zf, beta=1.0, alpha=sc_sh)
                        del x_c, xf, z_c, zf

                    ns_s = torch.tensor([m_sh], dtype=torch.int64, device=device)
                    sid_sgu = qcfg_str_to_scheme_id(layer_scheme_map[(n_routed, "gate")].name)
                    assert sid_sgu == qcfg_str_to_scheme_id(layer_scheme_map[(n_routed, "up")].name)
                    sid_sdn = qcfg_str_to_scheme_id(layer_scheme_map[(n_routed, "down")].name)
                    gu_sids[n_routed] = sid_sgu
                    dn_sids[n_routed] = sid_sdn

                    W_sgu = torch.cat([sh_lins["gate"].weight.data, sh_lins["up"].weight.data], dim=0).unsqueeze(0)
                    W_sdn = sh_lins["down"].weight.data.unsqueeze(0)
                    if not actorder:
                        Hinv_in_s, dead_in_s = prepare_hinv_batched(H_in_s, ns_s, percdamp=percdamp)
                        Hinv_dn_s, dead_dn_s = prepare_hinv_batched(H_dn_s, ns_s, percdamp=percdamp)
                        (packed_gu_w[n_routed], packed_gu_s[n_routed]) = gptq_quantize_and_pack_batched(
                            W_sgu, Hinv_in_s, dead_in_s, sid_sgu
                        )[0]
                        (packed_dn_w[n_routed], packed_dn_s[n_routed]) = gptq_quantize_and_pack_batched(
                            W_sdn, Hinv_dn_s, dead_dn_s, sid_sdn
                        )[0]
                    else:
                        Hinv_in_s, _, dead_in_s, p_is, ip_is = prepare_up_batched(
                            H_in_s, None, ns_s, percdamp=percdamp, alpha=0.0, actorder=True
                        )
                        Hinv_dn_s, _, dead_dn_s, p_ds, ip_ds = prepare_up_batched(
                            H_dn_s, None, ns_s, percdamp=percdamp, alpha=0.0, actorder=True
                        )
                        pairs_sgu, _ = gptaq_quantize_and_pack_batched(W_sgu, Hinv_in_s, None, dead_in_s, sid_sgu, perm=p_is, invperm=ip_is)
                        pairs_sdn, _ = gptaq_quantize_and_pack_batched(W_sdn, Hinv_dn_s, None, dead_dn_s, sid_sdn, perm=p_ds, invperm=ip_ds)
                        packed_gu_w[n_routed], packed_gu_s[n_routed] = pairs_sgu[0]
                        packed_dn_w[n_routed], packed_dn_s[n_routed] = pairs_sdn[0]
                    del H_in_s, H_dn_s, Hinv_in_s, Hinv_dn_s, dead_in_s, dead_dn_s, W_sgu, W_sdn

                del hidden, topk_idx, flat_idx, order, sorted_exp, sorted_tok
            else:
                # --- Dual-Stream Two-Stage MoE-GPTAQ Path (Asymmetric Calibration) ---
                assert fp_inps is not None
                n_cal = calib_inps.shape[0]
                T_tot = n_cal * seqlen

                U_fp = torch.empty((T_tot, K), dtype=calib_inps.dtype, device=device)
                fp_cursor = [0]

                def _fp_ffn_hook(_m, args):
                    x_b = args[0].detach().reshape(-1, K)
                    n_t = x_b.shape[0]
                    U_fp[fp_cursor[0] : fp_cursor[0] + n_t].copy_(x_b)
                    fp_cursor[0] += n_t

                h_fp = ffn.register_forward_pre_hook(_fp_ffn_hook)
                try:
                    for i in range(n_cal):
                        x_fp_i = fp_inps[i].to(device, non_blocking=True).unsqueeze(0)
                        out_fp_i = layer(x_fp_i, **kw_clean)
                        h_fp_i = out_fp_i[0] if isinstance(out_fp_i, tuple) else out_fp_i
                        fp_inps[i].copy_(h_fp_i.squeeze(0), non_blocking=True)
                    torch.cuda.synchronize(device)
                finally:
                    h_fp.remove()
                assert fp_cursor[0] == T_tot

                if not streams_diverged:
                    U_q = U_fp
                    topk_chunks_0: List[torch.Tensor] = []
                    for s0 in range(0, T_tot, chunk):
                        g_out_0 = ffn.gate(U_q[s0 : min(s0 + chunk, T_tot)].unsqueeze(0))
                        topk_chunks_0.append(adapter.parse_gate_output(g_out_0)[0].reshape(-1, adapter.topk))
                    topk_idx = torch.cat(topk_chunks_0, dim=0)
                    del topk_chunks_0
                else:
                    U_q = torch.empty((T_tot, K), dtype=calib_inps.dtype, device=device)
                    topk_idx_chunks_q: List[torch.Tensor] = []
                    q_cursor = [0]

                    def _q_stop_hook(_m, args):
                        x_ffn = args[0].detach()
                        topk_idx_chunks_q.append(adapter.parse_gate_output(ffn.gate(x_ffn))[0])
                        x_flat = x_ffn.reshape(-1, K)
                        n_t = x_flat.shape[0]
                        U_q[q_cursor[0] : q_cursor[0] + n_t].copy_(x_flat)
                        q_cursor[0] += n_t
                        raise _StopBeforeFFN

                    h_q = ffn.register_forward_pre_hook(_q_stop_hook)
                    try:
                        for i in range(n_cal):
                            try:
                                layer(calib_inps[i].unsqueeze(0), **kw_clean)
                            except _StopBeforeFFN:
                                pass
                    finally:
                        h_q.remove()
                    assert q_cursor[0] == T_tot
                    topk_idx = torch.cat([t.reshape(-1, t.shape[-1]) for t in topk_idx_chunks_q], dim=0)
                    del topk_idx_chunks_q

                streams_diverged = True

                flat_idx = topk_idx.reshape(-1)
                topk = topk_idx.shape[-1]
                order = torch.argsort(flat_idx)
                sorted_exp = flat_idx[order]
                sorted_tok = order // topk
                counts = torch.bincount(sorted_exp, minlength=n_routed).cpu().tolist()
                offsets = [0]
                for c in counts:
                    offsets.append(offsets[-1] + c)
                ns_r = torch.tensor(counts, dtype=torch.int64, device=device)

                # Stage A: `[gate, up]`
                H_in_r = torch.zeros((n_routed, K, K), dtype=torch.float32, device=device)
                G_in_r = torch.zeros((n_routed, K, K), dtype=torch.float32, device=device) if gptaq_alpha != 0.0 else None

                for e in range(n_routed):
                    st, ed = offsets[e], offsets[e + 1]
                    m_e = ed - st
                    if m_e == 0:
                        continue
                    sid_gu_e = gu_sids[e]
                    sc_h = 2.0 / float(m_e)
                    for s in range(st, ed, chunk):
                        e_s = min(s + chunk, ed)
                        tok_ids = sorted_tok[s:e_s]
                        x_fp_c = U_fp[tok_ids].float()
                        x_q_c = fake_quant_act_ref(U_q[tok_ids], sid_gu_e, out_dtype=torch.float32)
                        H_in_r[e].addmm_(x_q_c.T, x_q_c, beta=1.0, alpha=sc_h)
                        if G_in_r is not None:
                            G_in_r[e].addmm_((x_fp_c - x_q_c).T, x_q_c, beta=1.0, alpha=sc_h)
                        del x_fp_c, x_q_c

                U_in_r, P_in_r, dead_in_r, perm_in_r, inv_in_r = prepare_up_batched(
                    H_in_r, G_in_r, ns_r, percdamp=percdamp, alpha=gptaq_alpha, actorder=actorder
                )
                del H_in_r, G_in_r

                Q_gu_deq_r: List[Optional[torch.Tensor]] = [None] * n_routed
                for sid_gu, e_list in gu_groups.items():
                    idx_t = torch.tensor(e_list, dtype=torch.int64, device=device)
                    W_sub = torch.stack(
                        [
                            torch.cat(
                                [
                                    adapter.get_expert_linears_dict(experts[e])["gate"].weight.data,
                                    adapter.get_expert_linears_dict(experts[e])["up"].weight.data,
                                ],
                                dim=0,
                            )
                            for e in e_list
                        ],
                        dim=0,
                    )
                    pairs, deq_sub = gptaq_quantize_and_pack_batched(
                        W_sub,
                        U_in_r[idx_t],
                        P_in_r[idx_t] if P_in_r is not None else None,
                        dead_in_r[idx_t],
                        sid_gu,
                        perm=perm_in_r[idx_t] if perm_in_r is not None else None,
                        invperm=inv_in_r[idx_t] if inv_in_r is not None else None,
                        return_dequant=True,
                    )
                    assert deq_sub is not None
                    for k_i, e in enumerate(e_list):
                        packed_gu_w[e], packed_gu_s[e] = pairs[k_i]
                        Q_gu_deq_r[e] = deq_sub[k_i]
                    del W_sub, pairs, deq_sub
                del U_in_r, P_in_r, dead_in_r, perm_in_r, inv_in_r

                # Stage B: `[down]`
                H_dn_r = torch.zeros((n_routed, N_routed, N_routed), dtype=torch.float32, device=device)
                G_dn_r = (
                    torch.zeros((n_routed, N_routed, N_routed), dtype=torch.float32, device=device)
                    if gptaq_alpha != 0.0
                    else None
                )

                for e in range(n_routed):
                    st, ed = offsets[e], offsets[e + 1]
                    m_e = ed - st
                    if m_e == 0:
                        Q_gu_deq_r[e] = None
                        continue
                    lins_e = adapter.get_expert_linears_dict(experts[e])
                    Wg_fp, Wu_fp = lins_e["gate"].weight.data, lins_e["up"].weight.data
                    Q_gu_e = Q_gu_deq_r[e]
                    assert Q_gu_e is not None
                    sid_gu_e = gu_sids[e]
                    sid_dn_e = dn_sids[e]
                    sc_h = 2.0 / float(m_e)
                    for s in range(st, ed, chunk):
                        e_s = min(s + chunk, ed)
                        tok_ids = sorted_tok[s:e_s]
                        u_fp_c = U_fp[tok_ids]
                        z_fp_c = (F.silu(F.linear(u_fp_c, Wg_fp)) * F.linear(u_fp_c, Wu_fp)).float()

                        x_q_c = fake_quant_act_ref(U_q[tok_ids], sid_gu_e, out_dtype=torch.float32)
                        gu_q = F.linear(x_q_c, Q_gu_e)
                        z_q_pre = (F.silu(gu_q[:, :N_routed]) * gu_q[:, N_routed:]).to(torch.float16)
                        z_q_c = fake_quant_act_ref(z_q_pre, sid_dn_e, out_dtype=torch.float32)

                        H_dn_r[e].addmm_(z_q_c.T, z_q_c, beta=1.0, alpha=sc_h)
                        if G_dn_r is not None:
                            G_dn_r[e].addmm_((z_fp_c - z_q_c).T, z_q_c, beta=1.0, alpha=sc_h)
                        del u_fp_c, z_fp_c, x_q_c, gu_q, z_q_pre, z_q_c
                    Q_gu_deq_r[e] = None
                del Q_gu_deq_r

                U_dn_r, P_dn_r, dead_dn_r, perm_dn_r, inv_dn_r = prepare_up_batched(
                    H_dn_r, G_dn_r, ns_r, percdamp=percdamp, alpha=gptaq_alpha, actorder=actorder
                )
                del H_dn_r, G_dn_r

                for sid_dn, e_list in dn_groups.items():
                    idx_t = torch.tensor(e_list, dtype=torch.int64, device=device)
                    W_sub = torch.stack(
                        [adapter.get_expert_linears_dict(experts[e])["down"].weight.data for e in e_list],
                        dim=0,
                    )
                    pairs, _ = gptaq_quantize_and_pack_batched(
                        W_sub,
                        U_dn_r[idx_t],
                        P_dn_r[idx_t] if P_dn_r is not None else None,
                        dead_dn_r[idx_t],
                        sid_dn,
                        perm=perm_dn_r[idx_t] if perm_dn_r is not None else None,
                        invperm=inv_dn_r[idx_t] if inv_dn_r is not None else None,
                        return_dequant=False,
                    )
                    for k_i, e in enumerate(e_list):
                        packed_dn_w[e], packed_dn_s[e] = pairs[k_i]
                    del W_sub, pairs
                del U_dn_r, P_dn_r, dead_dn_r, perm_dn_r, inv_dn_r

                # Shared Expert Two-Stage `[gate, up] -> [down]` GPTAQ
                if has_shared:
                    sh_lins = adapter.get_expert_linears_dict(experts[n_routed])
                    sid_sgu = qcfg_str_to_scheme_id(layer_scheme_map[(n_routed, "gate")].name)
                    assert sid_sgu == qcfg_str_to_scheme_id(layer_scheme_map[(n_routed, "up")].name)
                    sid_sdn = qcfg_str_to_scheme_id(layer_scheme_map[(n_routed, "down")].name)
                    gu_sids[n_routed] = sid_sgu
                    dn_sids[n_routed] = sid_sdn

                    m_sh = T_tot
                    sc_sh = 2.0 / float(m_sh)
                    ns_s = torch.tensor([m_sh], dtype=torch.int64, device=device)

                    H_in_s = torch.zeros((1, K, K), dtype=torch.float32, device=device)
                    G_in_s = torch.zeros((1, K, K), dtype=torch.float32, device=device) if gptaq_alpha != 0.0 else None
                    for s in range(0, m_sh, chunk):
                        e_s = min(s + chunk, m_sh)
                        x_fp_c = U_fp[s:e_s].float()
                        x_q_c = fake_quant_act_ref(U_q[s:e_s], sid_sgu, out_dtype=torch.float32)
                        H_in_s[0].addmm_(x_q_c.T, x_q_c, beta=1.0, alpha=sc_sh)
                        if G_in_s is not None:
                            G_in_s[0].addmm_((x_fp_c - x_q_c).T, x_q_c, beta=1.0, alpha=sc_sh)
                        del x_fp_c, x_q_c

                    U_in_s, P_in_s, dead_in_s, perm_in_s, inv_in_s = prepare_up_batched(
                        H_in_s, G_in_s, ns_s, percdamp=percdamp, alpha=gptaq_alpha, actorder=actorder
                    )
                    del H_in_s, G_in_s

                    W_sgu = torch.cat([sh_lins["gate"].weight.data, sh_lins["up"].weight.data], dim=0).unsqueeze(0)
                    pairs_sgu, deq_sgu = gptaq_quantize_and_pack_batched(
                        W_sgu,
                        U_in_s,
                        P_in_s,
                        dead_in_s,
                        sid_sgu,
                        perm=perm_in_s,
                        invperm=inv_in_s,
                        return_dequant=True,
                    )
                    packed_gu_w[n_routed], packed_gu_s[n_routed] = pairs_sgu[0]
                    assert deq_sgu is not None
                    Q_sgu_e = deq_sgu[0]
                    del U_in_s, P_in_s, dead_in_s, perm_in_s, inv_in_s, W_sgu, pairs_sgu, deq_sgu

                    H_dn_s = torch.zeros((1, N_shared, N_shared), dtype=torch.float32, device=device)
                    G_dn_s = (
                        torch.zeros((1, N_shared, N_shared), dtype=torch.float32, device=device)
                        if gptaq_alpha != 0.0
                        else None
                    )
                    Wg_s_fp, Wu_s_fp = sh_lins["gate"].weight.data, sh_lins["up"].weight.data
                    for s in range(0, m_sh, chunk):
                        e_s = min(s + chunk, m_sh)
                        u_fp_c = U_fp[s:e_s]
                        z_fp_c = (F.silu(F.linear(u_fp_c, Wg_s_fp)) * F.linear(u_fp_c, Wu_s_fp)).float()

                        x_q_c = fake_quant_act_ref(U_q[s:e_s], sid_sgu, out_dtype=torch.float32)
                        gu_q = F.linear(x_q_c, Q_sgu_e)
                        z_q_pre = (F.silu(gu_q[:, :N_shared]) * gu_q[:, N_shared:]).to(torch.float16)
                        z_q_c = fake_quant_act_ref(z_q_pre, sid_sdn, out_dtype=torch.float32)

                        H_dn_s[0].addmm_(z_q_c.T, z_q_c, beta=1.0, alpha=sc_sh)
                        if G_dn_s is not None:
                            G_dn_s[0].addmm_((z_fp_c - z_q_c).T, z_q_c, beta=1.0, alpha=sc_sh)
                        del u_fp_c, z_fp_c, x_q_c, gu_q, z_q_pre, z_q_c
                    del Q_sgu_e

                    U_dn_s, P_dn_s, dead_dn_s, perm_dn_s, inv_dn_s = prepare_up_batched(
                        H_dn_s, G_dn_s, ns_s, percdamp=percdamp, alpha=gptaq_alpha, actorder=actorder
                    )
                    del H_dn_s, G_dn_s

                    W_sdn = sh_lins["down"].weight.data.unsqueeze(0)
                    pairs_sdn, _ = gptaq_quantize_and_pack_batched(
                        W_sdn,
                        U_dn_s,
                        P_dn_s,
                        dead_dn_s,
                        sid_sdn,
                        perm=perm_dn_s,
                        invperm=inv_dn_s,
                        return_dequant=False,
                    )
                    packed_dn_w[n_routed], packed_dn_s[n_routed] = pairs_sdn[0]
                    del U_dn_s, P_dn_s, dead_dn_s, perm_dn_s, inv_dn_s, W_sdn, pairs_sdn

                if U_q is not U_fp:
                    del U_q
                del U_fp, topk_idx, flat_idx, order, sorted_exp, sorted_tok

            mx_layer = MxMoERuntimeLayer(
                num_experts=n_routed,
                topk=adapter.topk,
                hidden_size=K,
                moe_inter_size=N_routed,
                routed_scaling_factor=1.0,
                shared_inter_size=N_shared,
                has_shared=has_shared,
                max_workspace_tokens=seqlen,
                workspace=shared_ws,
                keep_reference_weights=False,
                device=device,
            )
            mx_layer.load_prepacked_experts(
                packed_gu_weights=packed_gu_w,
                packed_gu_scales=packed_gu_s,
                packed_down_weights=packed_dn_w,
                packed_down_scales=packed_dn_s,
                gu_schemes=gu_sids,
                down_schemes=dn_sids,
            )

            gate_mod = ffn.gate
            sh_gate_mod = getattr(ffn, "shared_expert_gate", None)
            real_ffn = _RealMxMoEFFNWrapper(gate_mod, mx_layer, adapter, layer, shared_expert_gate=sh_gate_mod)
            _replace_ffn_module(layer, adapter, real_ffn)
            del ffn, experts

            replay_layer_inplace(layer, calib_inps, calib_outs, layer_kwargs)
            calib_inps, calib_outs = calib_outs, calib_inps

            if eval_ppl:
                replay_layer_inplace(layer, test_inps, test_outs, layer_kwargs)
                test_inps, test_outs = test_outs, test_inps

            if save_hf_dir is not None:
                exp_prefix = (
                    f"model.layers.{layer_idx}.block_sparse_moe.experts"
                    if adapter.model_type == "mixtral"
                    else f"model.layers.{layer_idx}.mlp.experts"
                )
                for e in range(E_tot):
                    packed_moe_tensors[f"{exp_prefix}.mxmoe_gu_qweight_{e}"] = (
                        packed_gu_w[e].detach().cpu().contiguous()
                    )
                    if gu_sids[e] != SCHEME_FP16 and packed_gu_s[e] is not None and packed_gu_s[e].numel() > 0:
                        packed_moe_tensors[f"{exp_prefix}.mxmoe_gu_qscale_{e}"] = (
                            packed_gu_s[e].detach().cpu().contiguous()
                        )
                    packed_moe_tensors[f"{exp_prefix}.mxmoe_dn_qweight_{e}"] = (
                        packed_dn_w[e].detach().cpu().contiguous()
                    )
                    if dn_sids[e] != SCHEME_FP16 and packed_dn_s[e] is not None and packed_dn_s[e].numel() > 0:
                        packed_moe_tensors[f"{exp_prefix}.mxmoe_dn_qscale_{e}"] = (
                            packed_dn_s[e].detach().cpu().contiguous()
                        )

            real_ffn.mx_layer = nn.Identity()
            del mx_layer, packed_gu_w, packed_gu_s, packed_dn_w, packed_dn_s
        else:
            replay_layer_inplace(layer, test_inps, test_outs, layer_kwargs)
            test_inps, test_outs = test_outs, test_inps

        model.model.layers[layer_idx] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        print(
            f"[{model_id} Layer {layer_idx:02d}/{num_layers - 1}] done in {time.time() - lt0:.1f}s "
            f"(GPU alloc={torch.cuda.memory_allocated(device) / 1024**3:.2f} GiB)",
            flush=True,
        )

    if calib_inps is not None:
        del calib_inps, calib_outs
    if fp_inps is not None:
        del fp_inps
    if shared_ws is not None:
        del shared_ws
    torch.cuda.empty_cache()

    ppl = None
    if eval_ppl:
        del test_outs
        norm_mod = model.model.norm.to(device)
        lm_head = model.lm_head.to(device)
        loss_fct = nn.CrossEntropyLoss()
        nlls = []
        for i in range(n_test):
            h_i = norm_mod(test_inps[i].unsqueeze(0))
            logits = lm_head(h_i)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = test_batches[i][:, 1:].to(device).contiguous()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            nlls.append(loss.float() * seqlen)

        ppl = float(torch.exp(torch.stack(nlls).sum() / float(n_test * seqlen)).item())
        norm_mod.cpu()
        lm_head.cpu()
        del test_inps
        torch.cuda.empty_cache()

    export_info = None
    if save_hf_dir is not None:
        export_info = export_packed_hf_checkpoint(
            model=model,
            tokenizer=tokenizer,
            adapter=adapter,
            packed_moe_tensors=packed_moe_tensors,
            qconfig_dict=export_qconfig_dict,
            save_hf_dir=Path(save_hf_dir),
            source_model_path=source_model_path,
            rotate=rotate,
            seed=seed,
            extra_quant_meta=extra_quant_meta,
        )

    return {
        "ppl": ppl,
        "quant_method": qm,
        "gptaq_alpha": float(gptaq_alpha) if use_gptaq else 0.0,
        "actorder": bool(actorder),
        "eval_mode": "real_bitpacked_mxmoe_cuda_kernel" if do_quant else "bf16_reference",
        "zero_fake_quant": True,
        "n_test_windows": n_test,
        "seqlen": seqlen,
        "elapsed_sec": round(time.time() - t_start, 2),
        "export_hf": export_info,
    }


# ---------------------------------------------------------------------------
# Subcommands & CLI
# ---------------------------------------------------------------------------


def cmd_verify(args):
    device = resolve_cuda_device(args.device, args.require_gpu_uuid)
    out_root = resolve_out_root(args.model, args.out_root)
    print(f"[verify] Model={args.model}, Device={torch.cuda.get_device_name(device)}")

    from mxmoe.quant.gptq import GPTQ as RefGPTQ
    from mxmoe.quant.gptq import Quantizer as RefQuantizer
    from mxmoe.runtime.ops import (
        gptaq_quantize_and_pack_batched,
        gptq_quantize_and_pack_batched,
        qcfg_str_to_scheme_id,
    )

    model, tokenizer, adapter = load_model_cpu(args.model, args.model_path, attn_impl=args.attn_impl)
    fuse_and_rotate_model(model, adapter, seed=args.seed, device=device)
    trainloader, _ = load_wikitext2(
        tokenizer, model_id=args.model, nsamples=args.nsamples, seed=args.seed, seqlen=args.seqlen, cache_dir=out_root / "cache"
    )

    inps, layer_kwargs = capture_layer0_inputs(model, trainloader, device)
    outs = torch.empty_like(inps)

    target_layer = args.layer if args.layer is not None else adapter.first_moe_layer_idx()
    for l_i in range(target_layer):
        l_mod = model.model.layers[l_i].to(device)
        replay_layer_inplace(l_mod, inps, outs, layer_kwargs)
        model.model.layers[l_i] = l_mod.cpu()
        inps, outs = outs, inps
        torch.cuda.empty_cache()

    test_schemes = [ALL_SCHEMES["w4a16_g128_asym"], ALL_SCHEMES["w4a4_g-1_sym"]]
    inps32 = inps.float()
    outs32 = outs.float()
    kw32 = {
        k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in layer_kwargs.items()
        if v is not None
    }
    model.model.layers[target_layer] = model.model.layers[target_layer].float()
    layer_mod, hidden, topk_idx, topk_weight, _ = capture_layer_moe_dispatch(
        model, adapter, target_layer, inps32, outs32, kw32, device
    )

    experts_l = adapter.get_layer_experts(model, target_layer)
    exp0_lins = adapter.get_expert_linears_dict(experts_l[0])
    flat_idx = topk_idx.reshape(-1)
    tok_of_assign = torch.arange(flat_idx.numel(), device=device) // topk_idx.shape[-1]
    x_e0 = hidden[tok_of_assign[flat_idx == 0]]

    lin_copy = nn.Linear(
        exp0_lins["gate"].in_features, exp0_lins["gate"].out_features, bias=False, device=device, dtype=torch.float32
    )
    lin_copy.weight.data.copy_(exp0_lins["gate"].weight.data)
    ref_g = RefGPTQ(lin_copy)
    ref_g.quantizer = RefQuantizer()
    ref_g.quantizer.configure(4, perchannel=True, sym=False, mse=False)
    ref_g.add_batch(x_e0, F.linear(x_e0, lin_copy.weight.data))
    ref_g.fasterquant(percdamp=0.01, groupsize=128, actorder=False, static_groups=False)
    w_ref = lin_copy.weight.data.clone()
    ref_g.free()

    H_single = torch.zeros((1, x_e0.shape[1], x_e0.shape[1]), dtype=torch.float32, device=device)
    H_single[0].addmm_(x_e0.float().T, x_e0.float(), beta=0.0, alpha=2.0 / float(x_e0.shape[0]))
    Hinv_s, dead_s = prepare_hinv_batched(H_single, torch.tensor([x_e0.shape[0]], device=device), percdamp=0.01)
    w_batched = gptq_obs_from_hinv(exp0_lins["gate"].weight.data.unsqueeze(0), Hinv_s, dead_s, 4, 128, False)[0]
    gptq_max_diff = float((w_ref.float() - w_batched.float()).abs().max().item())
    print(f"[verify] GPTQ parity (batched vs reference MxMoE GPTQ): max_abs_diff = {gptq_max_diff:.3e}")

    el_deltas = profile_moe_layer_all_schemes(
        model, adapter, layer_mod, target_layer, hidden, topk_idx, topk_weight, test_schemes
    )

    fp_outs_64 = torch.empty(inps32.shape, dtype=torch.float64, device=device)
    for i in range(inps32.shape[0]):
        out_i = layer_mod(inps32[i].unsqueeze(0), **kw32)
        h_i = out_i[0] if isinstance(out_i, tuple) else out_i
        fp_outs_64[i] = h_i.squeeze(0).to(torch.float64)

    check_experts = [0, len(experts_l) - 1] if len(experts_l) > 1 else [0]
    report_entries = []
    worst_rel = 0.0

    for sc in test_schemes:
        for e in check_experts:
            exp_lins = adapter.get_expert_linears_dict(experts_l[e])
            is_sh = adapter.has_shared_module and (e == adapter.n_routed)
            x_e = hidden if is_sh else hidden[tok_of_assign[flat_idx == e]]
            z_e = F.silu(F.linear(x_e, exp_lins["gate"].weight.data)) * F.linear(x_e, exp_lins["up"].weight.data)

            for bi, b in enumerate(BLOCKS):
                lin = exp_lins[b]
                orig_w = lin.weight.data.clone()
                inp_sub = z_e if b == "down" else x_e
                H_b = torch.zeros((1, inp_sub.shape[1], inp_sub.shape[1]), dtype=torch.float32, device=device)
                H_b[0].addmm_(inp_sub.float().T, inp_sub.float(), beta=0.0, alpha=2.0 / float(inp_sub.shape[0]))
                Hi_b, dd_b = prepare_hinv_batched(H_b, torch.tensor([inp_sub.shape[0]], device=device), percdamp=0.01)
                qw_b = gptq_obs_from_hinv(orig_w.unsqueeze(0), Hi_b, dd_b, sc.w_bits, sc.w_gsize, sc.w_sym)[0]

                lin.weight.data.copy_(qw_b)
                hk = (
                    lin.register_forward_pre_hook(make_act_pre_hook(sc.a_bits, sc.a_gsize, sc.a_sym))
                    if sc.a_bits < 16
                    else None
                )

                err2_ff = 0.0
                for i in range(inps32.shape[0]):
                    out_i = layer_mod(inps32[i].unsqueeze(0), **kw32)
                    qo = (out_i[0] if isinstance(out_i, tuple) else out_i).squeeze(0).to(torch.float64)
                    err2_ff += float((qo - fp_outs_64[i]).pow(2).sum().item())
                if hk is not None:
                    hk.remove()
                lin.weight.data.copy_(orig_w)

                v_ff = math.sqrt(err2_ff)
                v_el = el_deltas[sc.name][str(e)][bi]
                rel = abs(v_el - v_ff) / max(abs(v_ff), 1e-12)
                worst_rel = max(worst_rel, rel)
                report_entries.append(
                    {
                        "scheme": sc.name,
                        "expert": e,
                        "block": b,
                        "expert_local": round(v_el, 6),
                        "full_forward": round(v_ff, 6),
                        "rel_diff": rel,
                    }
                )
                print(
                    f"[verify] {sc.name:16s} E{e:02d}.{b:4s}: expert_local={v_el:.5f}, "
                    f"full_forward={v_ff:.5f}, rel_diff={rel:.3e}"
                )

    out_dir = out_root / "calib"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    x_fp_e0 = x_e0.float()
    x_noisy_e0 = x_fp_e0 + 0.12 * torch.randn_like(x_fp_e0)
    x_q_a4 = fake_quant_act(x_noisy_e0, 4, -1, True)
    m_e0 = x_fp_e0.shape[0]
    ns_e0 = torch.tensor([m_e0], dtype=torch.int64, device=device)

    H_a4 = torch.zeros((1, x_fp_e0.shape[1], x_fp_e0.shape[1]), dtype=torch.float32, device=device)
    G_a4 = torch.zeros_like(H_a4)
    H_a4[0].addmm_(x_q_a4.T, x_q_a4, beta=0.0, alpha=2.0 / float(m_e0))
    G_a4[0].addmm_((x_fp_e0 - x_q_a4).T, x_q_a4, beta=0.0, alpha=2.0 / float(m_e0))

    Wg_e0 = exp0_lins["gate"].weight.data.float()
    Wu_e0 = exp0_lins["up"].weight.data.float()
    Wgu_e0 = torch.cat([Wg_e0, Wu_e0], dim=0).unsqueeze(0)

    Hinv_ref0, dead_ref0 = prepare_hinv_batched(H_a4, ns_e0, percdamp=0.01)
    U_a0, P_a0, dead_a0, _, _ = prepare_up_batched(H_a4, G_a4, ns_e0, percdamp=0.01, alpha=0.0)
    alpha0_diffs = {}
    for tag_g, wb, wg, ws, sname in (
        ("w4_gm1_sym", 4, -1, True, "w4a4_g-1_sym"),
        ("w4_g128_sym", 4, 128, True, "w4a4_g128_sym"),
        ("w4_g128_asym", 4, 128, False, "w4a16_g128_asym"),
    ):
        q_old = gptq_obs_from_hinv(Wgu_e0, Hinv_ref0, dead_ref0, wb, wg, ws)
        q_new0 = gptaq_obs_from_up(Wgu_e0, U_a0, P_a0, dead_a0, wb, wg, ws)
        U_eq, P_eq, dead_eq, _, _ = prepare_up_batched(H_a4, torch.zeros_like(G_a4), ns_e0, percdamp=0.01, alpha=0.25)
        q_eq = gptaq_obs_from_up(Wgu_e0, U_eq, P_eq, dead_eq, wb, wg, ws)
        sid_t = qcfg_str_to_scheme_id(sname)
        pk_old = gptq_quantize_and_pack_batched(Wgu_e0, Hinv_ref0, dead_ref0, sid_t)[0]
        pk_new = gptaq_quantize_and_pack_batched(Wgu_e0, U_a0, P_a0, dead_a0, sid_t)[0][0]
        pack_w_diff = float((pk_old[0].view(torch.int16) != pk_new[0].view(torch.int16)).float().max().item())
        pack_s_diff = float((pk_old[1].view(torch.int16) != pk_new[1].view(torch.int16)).float().max().item())
        alpha0_diffs[tag_g] = {
            "alpha0_vs_gptq_max_diff": float((q_old - q_new0).abs().max().item()),
            "xfp_eq_xq_vs_gptq_max_diff": float((q_old - q_eq).abs().max().item()),
            "packed_qweight_mismatch": pack_w_diff,
            "packed_qscale_mismatch": pack_s_diff,
        }
        assert alpha0_diffs[tag_g]["alpha0_vs_gptq_max_diff"] == 0.0
        assert alpha0_diffs[tag_g]["xfp_eq_xq_vs_gptq_max_diff"] == 0.0
        assert pack_w_diff == 0.0 and pack_s_diff == 0.0

    U_aq, P_aq, dead_aq, _, _ = prepare_up_batched(H_a4, G_a4, ns_e0, percdamp=0.01, alpha=0.25)
    nestmsq_parity = {}
    nestmsq_root = MXMOE_ROOT.parent / "NestMSQ"
    if (nestmsq_root / "nestmsq" / "quant" / "obc_nestmsq.py").is_file():
        if str(nestmsq_root) not in sys.path:
            sys.path.insert(0, str(nestmsq_root))
        from nestmsq.quant.obc_nestmsq import dedicated_gptaq_quantize_layer

        for wg_test in (-1, 128):
            q_batched_asym = gptaq_obs_from_up(Wg_e0.unsqueeze(0), U_aq, P_aq, dead_aq, 4, wg_test, False)[0]
            q_nestmsq_asym = dedicated_gptaq_quantize_layer(
                Wg_e0, H_a4[0], G_a4[0], bits=4, sym=False, group_size=wg_test, act_order=False, mse=False, alpha=0.25
            )
            rms_nest = float((q_batched_asym - q_nestmsq_asym).pow(2).mean().sqrt().item())
            max_nest = float((q_batched_asym - q_nestmsq_asym).abs().max().item())
            exact_rate = float(((q_batched_asym - q_nestmsq_asym).abs() < 1e-6).float().mean().item())
            nestmsq_parity[f"w4_g{wg_test}_asym"] = {
                "rms_err": rms_nest,
                "max_abs_diff": max_nest,
                "exact_element_match_rate": round(exact_rate, 6),
            }
            print(
                f"[verify GPTAQ] g={wg_test:3d} asym vs obc_nestmsq.py: rms_err={rms_nest:.3e}, "
                f"max_abs_diff={max_nest:.3e}, exact_match={100.0*exact_rate:.4f}%",
                flush=True,
            )
            assert rms_nest < 1e-4 and exact_rate > 0.999

    def _closed_form_gptaq_fp64(W_2d: torch.Tensor, H_2d: torch.Tensor, G_2d: torch.Tensor, wb: int, wg: int, ws: bool, alpha_v: float = 0.25):
        Wf64 = W_2d.to(torch.float64).clone()
        C_dim = Wf64.shape[1]
        H64 = H_2d.to(torch.float64).clone()
        G64 = G_2d.to(torch.float64).clone()
        d_idx = torch.arange(C_dim, device=W_2d.device)
        H64[d_idx, d_idx] += 0.01 * H64.diagonal().mean()
        Q64 = torch.empty_like(Wf64)
        if wg == -1:
            sc_cur, zr_cur, mq = find_params_batched(Wf64.float().unsqueeze(0), wb, ws)
            sc64, zr64 = sc_cur[0].double(), zr_cur[0].double()
        for j in range(C_dim):
            if wg != -1 and (j % wg == 0):
                sc_cur, zr_cur, mq = find_params_batched(Wf64[:, j : min(j + wg, C_dim)].float().unsqueeze(0), wb, ws)
                sc64, zr64 = sc_cur[0].double(), zr_cur[0].double()
            H_inv_ge = torch.linalg.inv(H64[j:, j:])
            w_j = Wf64[:, j]
            q_j = sc64 * (torch.clamp(torch.round(w_j / sc64) + zr64, 0.0, mq) - zr64)
            Q64[:, j] = q_j
            if j + 1 < C_dim:
                H_inv_ff = torch.linalg.inv(H64[j + 1 :, j + 1 :])
                err_j = (w_j - q_j) / H_inv_ge[0, 0]
                p_jf = alpha_v * (G64[j, j + 1 :].unsqueeze(0) @ H_inv_ff).squeeze(0)
                Wf64[:, j + 1 :] += -err_j.unsqueeze(1) * H_inv_ge[0, 1:].unsqueeze(0) + w_j.unsqueeze(1) * p_jf.unsqueeze(0)
        return Q64.float()

    W_sub_cf = Wg_e0[:64, :256].contiguous()
    x_fp_sub = x_fp_e0[:, :256].contiguous()
    x_q_sub = x_q_a4[:, :256].contiguous()
    H_sub_cf = ((2.0 / float(m_e0)) * (x_q_sub.T @ x_q_sub)).unsqueeze(0)
    G_sub_cf = ((2.0 / float(m_e0)) * ((x_fp_sub - x_q_sub).T @ x_q_sub)).unsqueeze(0)
    U_sub_cf, P_sub_cf, dead_sub_cf, _, _ = prepare_up_batched(H_sub_cf, G_sub_cf, ns_e0, percdamp=0.01, alpha=0.25)
    closed_form_checks = {}
    for wg_cf in (-1, 128):
        q_cf_ref = _closed_form_gptaq_fp64(W_sub_cf, H_sub_cf[0], G_sub_cf[0], 4, wg_cf, True, alpha_v=0.25)
        q_cf_bat = gptaq_obs_from_up(W_sub_cf.unsqueeze(0), U_sub_cf, P_sub_cf, dead_sub_cf, 4, wg_cf, True)[0]
        rms_cf = float((q_cf_ref - q_cf_bat).pow(2).mean().sqrt().item())
        max_cf = float((q_cf_ref - q_cf_bat).abs().max().item())
        closed_form_checks[f"w4_g{wg_cf}_sym"] = {"rms_err": rms_cf, "max_abs_err": max_cf}
        print(f"[verify GPTAQ] Closed-form Eq.(14) FP64 vs Block-128 Cholesky (g={wg_cf}): rms={rms_cf:.3e}, max={max_cf:.3e}", flush=True)
        assert rms_cf < 1e-4

    obj_checks = {}
    q_gu_stacked = gptaq_obs_from_up(Wgu_e0, U_aq, P_aq, dead_aq, 4, -1, True)
    q_g_sep = gptaq_obs_from_up(Wg_e0.unsqueeze(0), U_aq, P_aq, dead_aq, 4, -1, True)
    q_u_sep = gptaq_obs_from_up(Wu_e0.unsqueeze(0), U_aq, P_aq, dead_aq, 4, -1, True)
    stacked_rms = max(
        float((q_gu_stacked[0, : Wg_e0.shape[0]] - q_g_sep[0]).pow(2).mean().sqrt().item()),
        float((q_gu_stacked[0, Wg_e0.shape[0] :] - q_u_sep[0]).pow(2).mean().sqrt().item()),
    )
    assert stacked_rms < 1e-4

    y_target_64 = x_fp_e0.double() @ Wg_e0.double().T
    for wg_obj in (-1, 128):
        xq_mode = fake_quant_act(x_noisy_e0, 4, wg_obj, True)
        Hm = ((2.0 / float(m_e0)) * (xq_mode.T @ xq_mode)).unsqueeze(0)
        Gm = ((2.0 / float(m_e0)) * ((x_fp_e0 - xq_mode).T @ xq_mode)).unsqueeze(0)
        Um_q, _, dm_q, _, _ = prepare_up_batched(Hm, None, ns_e0, percdamp=0.01, alpha=0.0)
        Um_aq, Pm_aq, dm_aq, _, _ = prepare_up_batched(Hm, Gm, ns_e0, percdamp=0.01, alpha=0.25)
        W_hat_gptq = gptaq_obs_from_up(Wg_e0.unsqueeze(0), Um_q, None, dm_q, 4, wg_obj, True)[0]
        W_hat_gptaq = gptaq_obs_from_up(Wg_e0.unsqueeze(0), Um_aq, Pm_aq, dm_aq, 4, wg_obj, True)[0]
        loss_gptq = float(((xq_mode.double() @ W_hat_gptq.double().T) - y_target_64).pow(2).sum().item() / float(m_e0))
        loss_gptaq = float(((xq_mode.double() @ W_hat_gptaq.double().T) - y_target_64).pow(2).sum().item() / float(m_e0))
        obj_checks[f"w4a4_g{wg_obj}_sym"] = {
            "gptq_asym_obj": round(loss_gptq, 6),
            "gptaq_asym_obj": round(loss_gptaq, 6),
            "reduction_pct": round(100.0 * (loss_gptq - loss_gptaq) / max(loss_gptq, 1e-12), 3),
        }
        print(
            f"[verify GPTAQ] Asym Objective ||X_q W_hat^T - X_fp W^T||^2/M (g={wg_obj:3d}): "
            f"GPTQ={loss_gptq:.4f} -> GPTAQ={loss_gptaq:.4f} (-{obj_checks[f'w4a4_g{wg_obj}_sym']['reduction_pct']:.2f}%)",
            flush=True,
        )
        assert loss_gptaq < loss_gptq

    rep = {
        "model": args.model,
        "layer": target_layer,
        "nsamples": args.nsamples,
        "seqlen": args.seqlen,
        "gptq_max_abs_diff": gptq_max_diff,
        "max_rel_diff": worst_rel,
        "gptaq_gate": {
            "alpha0_and_equal_stream_parity": alpha0_diffs,
            "nestmsq_ref_parity": nestmsq_parity,
            "closed_form_fp64_parity": closed_form_checks,
            "stacked_gate_up_rms_diff": stacked_rms,
            "asymmetric_objective_comparison": obj_checks,
        },
        "pass": worst_rel <= 0.02 and gptq_max_diff <= 5e-2,
        "entries": report_entries,
    }
    # Existing GPTQ callers read equivalence_gate.json. Keep the detailed report separate.
    with open(out_dir / "equivalence_gate.json", "w") as f:
        json.dump({k: v for k, v in rep.items() if k != "gptaq_gate"}, f, indent=2)
    with open(out_dir / "gptaq_equivalence_gate.json", "w") as f:
        json.dump(rep, f, indent=2)
    assert rep["pass"], f"Equivalence gate failed: {rep}"
    print(f"[verify] EQUIVALENCE & GPTAQ GATE PASSED (max_rel_diff={worst_rel:.3e}, gptq_diff={gptq_max_diff:.3e})")


def cmd_profile(args):
    device = resolve_cuda_device(args.device, args.require_gpu_uuid)
    t0 = time.time()
    out_root = resolve_out_root(args.model, args.out_root)
    gate_dir = out_root / "gate"
    calib_dir = out_root / "calib"
    gate_dir.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)

    qm = args.quant_method.strip().lower()
    schemes = [ALL_SCHEMES[s] for s in args.schemes]
    loss_paths = {
        sc.name: calib_dir / calib_loss_filename(args.model, sc, args.nsamples, args.seqlen, quant_method=qm)
        for sc in schemes
    }
    gate_path = gate_dir / "moe-gate.json"

    loss_data: Dict[str, dict] = {sc.name: {} for sc in schemes}
    if args.resume:
        for sc in schemes:
            if loss_paths[sc.name].exists():
                with open(loss_paths[sc.name]) as f:
                    loss_data[sc.name] = json.load(f)

    gate_data: dict = {}
    if args.resume and gate_path.exists():
        with open(gate_path) as f:
            gate_data = json.load(f)

    print(f"[profile] Loading {args.model} on CPU and rotating on {torch.cuda.get_device_name(device)} ...")
    model, tokenizer, adapter = load_model_cpu(args.model, args.model_path, attn_impl=args.attn_impl)
    fuse_and_rotate_model(model, adapter, seed=args.seed, device=device)

    trainloader, _ = load_wikitext2(
        tokenizer, model_id=args.model, nsamples=args.nsamples, seed=args.seed, seqlen=args.seqlen, cache_dir=out_root / "cache"
    )
    inps, layer_kwargs = capture_layer0_inputs(model, trainloader, device)
    outs = torch.empty_like(inps)

    num_layers = adapter.num_layers
    gate_header = {
        "model": args.model,
        "model_type": adapter.model_type,
        "first_k_dense_replace": adapter.first_k_dense,
        "topk": adapter.topk,
        "NK": [adapter.moe_inter_size, adapter.hidden_size],
        "num_layers": num_layers,
        "num_tokens": args.seqlen,
        "num_samples": args.nsamples,
        "num_shared_experts": int(adapter.num_shared_units) if adapter.num_shared_units.is_integer() else adapter.num_shared_units,
    }
    gate_data.update(gate_header)

    for layer_idx in range(num_layers):
        lt0 = time.time()
        is_dense = adapter.is_dense_layer(layer_idx)
        if is_dense:
            gate_data[f"layer-{layer_idx}"] = {
                "access_freq": [0] * adapter.n_routed,
                "weights_sum": [0.0] * adapter.n_routed,
                "percentile_stats": {str(k): {} for k in adapter.percentile_ks},
            }

        already_done = (
            args.resume
            and all(str(layer_idx) in loss_data[sc.name] for sc in schemes)
            and f"layer-{layer_idx}" in gate_data
        )
        if already_done:
            layer = model.model.layers[layer_idx].to(device)
            replay_layer_inplace(layer, inps, outs, layer_kwargs)
            model.model.layers[layer_idx] = layer.cpu()
            inps, outs = outs, inps
            torch.cuda.empty_cache()
            print(f"[profile] Layer {layer_idx:02d} resumed (FP replay {time.time() - lt0:.1f}s)", flush=True)
            continue

        layer, hidden, topk_idx, topk_weight, gate_stat = capture_layer_moe_dispatch(
            model, adapter, layer_idx, inps, outs, layer_kwargs, device
        )
        if is_dense:
            deltas = profile_dense_layer_all_schemes(
                adapter,
                layer,
                hidden,
                schemes,
                quant_method=qm,
                gptaq_alpha=args.gptaq_alpha,
                actorder=args.act_order,
            )
        else:
            gate_data[f"layer-{layer_idx}"] = gate_stat
            deltas = profile_moe_layer_all_schemes(
                model,
                adapter,
                layer,
                layer_idx,
                hidden,
                topk_idx,
                topk_weight,
                schemes,
                quant_method=qm,
                gptaq_alpha=args.gptaq_alpha,
                actorder=args.act_order,
            )

        for sc in schemes:
            loss_data[sc.name][str(layer_idx)] = deltas[sc.name]
            tmp_p = str(loss_paths[sc.name]) + ".tmp"
            with open(tmp_p, "w") as f:
                json.dump(loss_data[sc.name], f)
            os.replace(tmp_p, loss_paths[sc.name])

        if qm == "gptq" or not gate_path.exists():
            tmp_gp = str(gate_path) + ".tmp"
            with open(tmp_gp, "w") as f:
                json.dump(gate_data, f, indent=2)
            os.replace(tmp_gp, gate_path)

        model.model.layers[layer_idx] = layer.cpu()
        del layer, hidden, topk_idx, topk_weight
        inps, outs = outs, inps
        torch.cuda.empty_cache()
        print(
            f"[profile] Layer {layer_idx:02d}/{num_layers - 1} profiled {len(schemes)} schemes in {time.time() - lt0:.1f}s "
            f"(elapsed={time.time() - t0:.0f}s)",
            flush=True,
        )

    meta = {
        "model": args.model,
        "model_path": resolve_model_path(args.model, args.model_path),
        "quant_method": qm,
        "gptaq_alpha": float(args.gptaq_alpha) if qm == "gptaq" else 0.0,
        "act_order": bool(args.act_order),
        "nsamples": args.nsamples,
        "seqlen": args.seqlen,
        "seed": args.seed,
        "schemes": [sc.name for sc in schemes],
        "gate_path": str(gate_path),
        "loss_paths": {k: str(v) for k, v in loss_paths.items()},
        "wall_time_sec": round(time.time() - t0, 2),
    }
    meta_name = "profile_meta.json" if qm == "gptq" else f"profile_meta_{qm}.json"
    with open(calib_dir / meta_name, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[profile:{qm}] All {num_layers} layers completed in {meta['wall_time_sec']}s -> {out_root}")


def cmd_calibrate_r(args):
    qm = args.quant_method.strip().lower()
    lqm = qm if args.loss_quant_method == "auto" else args.loss_quant_method.strip().lower()
    out_root = resolve_out_root(args.model, args.out_root)
    pool_names = POOL_PERF6 if args.pool == "perf6" else (POOL_PERF7 if args.pool == "perf7" else args.schemes)
    schemes = [ALL_SCHEMES[s] for s in pool_names]
    run_tag = args.run_tag or f"{args.pool}_w{args.wbits}_bs{args.batch}"
    run_dir = out_root / "runs" / run_tag
    solve_stem = f"{args.model}_{lqm}-had_Slayer_bs{args.batch}_wbits{args.wbits}_r{args.r}"
    if qm == lqm:
        result_stem = solve_stem
    else:
        result_stem = f"{args.model}_{qm}-had_from-{lqm}-loss_Slayer_bs{args.batch}_wbits{args.wbits}_r{args.r}"
    qcfg_path = run_dir / f"{solve_stem}.json"
    sum_path = run_dir / f"{solve_stem}_summary.json"

    if qcfg_path.exists() and sum_path.exists() and not args.solve_only and not args.force_solve:
        with open(qcfg_path) as f:
            qconfig_json = json.load(f)
        with open(sum_path) as f:
            summary = json.load(f)
        print(
            f"[calibrate_r {args.model} r={args.r} qm={qm} loss={lqm}] Loaded solved qconfig ({qcfg_path.name}): "
            f"avg_W={summary['realized_avg_wbits']}b, avg_A={summary['realized_avg_abits']}b",
            flush=True,
        )
    else:
        qconfig_json, qcfg_path, summary = solve_qconfig_for_r(
            model_id=args.model,
            out_root=out_root,
            schemes=schemes,
            wbits=args.wbits,
            batch_range=args.batch,
            r=args.r,
            nsamples=args.nsamples,
            seqlen=args.seqlen,
            run_tag=run_tag,
            loss_quant_method=lqm,
            stem_prefix=solve_stem,
        )

    if args.solve_only:
        return

    device = resolve_cuda_device(args.device, args.require_gpu_uuid)
    resolved_src_path = resolve_model_path(args.model, args.model_path)
    print(
        f"[calibrate_r {args.model} r={args.r}] Starting sequential mixed-precision {qm.upper()}-Hadamard "
        f"(alpha={args.gptaq_alpha if qm == 'gptaq' else 0.0}, loss_profile={lqm}) calibration "
        f"+ REAL GPU bit-packing + REAL MxMoE CUDA kernel eval on {torch.cuda.get_device_name(device)} ...",
        flush=True,
    )
    model, tokenizer, adapter = load_model_cpu(args.model, args.model_path, attn_impl=args.attn_impl)
    eval_res = quantize_and_eval_ppl_streaming(
        model=model,
        tokenizer=tokenizer,
        adapter=adapter,
        model_id=args.model,
        qconfig_dict=qconfig_json,
        uniform_scheme=None,
        rotate=True,
        nsamples_gptq=args.nsamples,
        seqlen=args.seqlen,
        seed=args.seed,
        quant_method=qm,
        gptaq_alpha=args.gptaq_alpha,
        actorder=args.act_order,
        cache_dir=out_root / "cache",
        device=device,
        save_hf_dir=args.save_hf_dir,
        eval_ppl=args.eval_ppl,
        source_model_path=resolved_src_path,
        extra_quant_meta={
            "calib_quant_method": qm,
            "loss_quant_method": lqm,
            "gptaq_alpha": float(args.gptaq_alpha) if qm == "gptaq" else 0.0,
            "r": float(args.r),
            "target_wbits": float(args.wbits),
            "realized_avg_wbits": float(summary["realized_avg_wbits"]),
            "realized_avg_abits": float(summary["realized_avg_abits"]),
        },
    )
    out_summary = dict(summary)
    out_summary["calib_quant_method"] = qm
    out_summary["loss_quant_method"] = lqm
    out_summary["gptaq_alpha"] = float(args.gptaq_alpha) if qm == "gptaq" else 0.0
    out_summary["eval"] = eval_res
    with open(run_dir / f"{result_stem}_result.json", "w") as f:
        json.dump(out_summary, f, indent=2)
    ppl_str = f"{eval_res['ppl']:.4f}" if eval_res["ppl"] is not None else "skipped"
    print(
        f"[calibrate_r {args.model} r={args.r} {qm.upper()} (loss={lqm})] DONE! Real-kernel WikiText-2 PPL = {ppl_str} "
        f"(avg_W={summary['realized_avg_wbits']}b, avg_A={summary['realized_avg_abits']}b, "
        f"time={eval_res['elapsed_sec']}s)",
        flush=True,
    )


def cmd_pack_hf(args):
    device = resolve_cuda_device(args.device, args.require_gpu_uuid)
    out_root = resolve_out_root(args.model, args.out_root)
    resolved_src_path = resolve_model_path(args.model, args.model_path)

    qcfg_arg = args.qconfig
    qconfig_json = None
    uniform_sc = None
    extra_meta: Dict[str, Any] = {}
    if Path(qcfg_arg).is_file():
        with open(qcfg_arg, "r", encoding="utf-8") as f:
            qconfig_json = json.load(f)
        extra_meta["source_qconfig"] = str(Path(qcfg_arg).resolve())
    elif qcfg_arg in ALL_SCHEMES:
        uniform_sc = ALL_SCHEMES[qcfg_arg]
        extra_meta["uniform_scheme"] = uniform_sc.name
    elif qcfg_arg in ("fp16", "w16a16"):
        uniform_sc = MxScheme("fp16", 16, -1, True, 16, -1, True)
        extra_meta["uniform_scheme"] = "fp16"
    else:
        raise ValueError(f"--qconfig {qcfg_arg!r} is neither an existing JSON file nor a known MxMoE scheme")

    qm = args.quant_method.strip().lower()
    extra_meta["calib_quant_method"] = qm
    if qm == "gptaq":
        extra_meta["gptaq_alpha"] = float(args.gptaq_alpha)

    print(
        f"[pack_hf {args.model} ({qm.upper()})] Calibrating & real-bit-packing -> {args.save_hf_dir} "
        f"on {torch.cuda.get_device_name(device)} (rotate={args.rotate}, eval_ppl={args.eval_ppl}) ...",
        flush=True,
    )
    model, tokenizer, adapter = load_model_cpu(args.model, args.model_path, attn_impl=args.attn_impl)
    res = quantize_and_eval_ppl_streaming(
        model=model,
        tokenizer=tokenizer,
        adapter=adapter,
        model_id=args.model,
        qconfig_dict=qconfig_json,
        uniform_scheme=uniform_sc,
        rotate=args.rotate,
        nsamples_gptq=args.nsamples,
        seqlen=args.seqlen,
        seed=args.seed,
        quant_method=qm,
        gptaq_alpha=args.gptaq_alpha,
        actorder=args.act_order,
        cache_dir=out_root / "cache",
        device=device,
        save_hf_dir=args.save_hf_dir,
        eval_ppl=args.eval_ppl,
        source_model_path=resolved_src_path,
        extra_quant_meta=extra_meta,
    )
    with open(Path(args.save_hf_dir) / "mxmoe_pack_report.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    ppl_str = f"{res['ppl']:.4f}" if res["ppl"] is not None else "skipped"
    print(f"[pack_hf {args.model}] DONE! Real-kernel WikiText-2 PPL = {ppl_str} ({res['elapsed_sec']}s)", flush=True)


@torch.no_grad()
def cmd_eval_packed_hf(args):
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from mxmoe.runtime import MxMoERuntimeLayer, MxMoEWorkspace, SCHEME_FP16, qcfg_dict_to_scheme_id

    device = resolve_cuda_device(args.device, args.require_gpu_uuid)
    out_root = resolve_out_root(args.model, args.out_root)
    packed_dir = Path(os.path.expanduser(args.packed_dir)).resolve()

    with open(packed_dir / "config.json", "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    mx_meta = raw_cfg.get("mxmoe_quantization", {})
    assert mx_meta.get("packed") is True, f"{packed_dir} is not a packed MxMoE checkpoint!"
    with open(packed_dir / mx_meta.get("qconfig_file", "mxmoe_qconfig.json"), "r", encoding="utf-8") as f:
        qconfig_dict = json.load(f)
    with open(packed_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        st_index = json.load(f)
    weight_map: Dict[str, str] = st_index["weight_map"]

    forbidden = [
        k
        for k in weight_map
        if (".mlp.experts." in k or ".mlp.shared_experts." in k or ".block_sparse_moe.experts." in k)
        and (".mxmoe_" not in k)
    ]
    assert not forbidden, f"Found unquantized/fake-quant MoE weights in packed checkpoint: {forbidden[:5]}"

    cfg = AutoConfig.from_pretrained(str(packed_dir), trust_remote_code=True)
    if getattr(cfg, "model_type", None) == "deepseek_v2":
        _patch_dynamic_cache_compat()
    attn_impl = args.attn_impl
    if attn_impl == "flash_attention_2":
        import importlib.util

        if importlib.util.find_spec("flash_attn") is None:
            attn_impl = "eager" if getattr(cfg, "model_type", None) == "deepseek_v2" else "sdpa"
    cfg._attn_implementation = attn_impl

    t0 = time.time()
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model.eval()
    adapter = MoEArchAdapter(model.config)
    tokenizer = AutoTokenizer.from_pretrained(str(packed_dir), trust_remote_code=True)

    for layer_idx in range(adapter.num_layers):
        if not adapter.is_dense_layer(layer_idx):
            layer_m = model.model.layers[layer_idx]
            ffn_m = adapter.get_ffn_module(layer_m)
            ffn_m.experts = nn.ModuleList()
            if hasattr(ffn_m, "shared_experts"):
                ffn_m.shared_experts = None
            if hasattr(ffn_m, "shared_expert"):
                ffn_m.shared_expert = None
    model.to_empty(device="cpu")
    for mod in model.modules():
        if hasattr(mod, "_set_cos_sin_cache") and hasattr(mod, "dim") and hasattr(mod, "base"):
            inv_freq = 1.0 / (
                mod.base ** (torch.arange(0, mod.dim, 2, dtype=torch.float32, device="cpu") / mod.dim)
            )
            mod.register_buffer("inv_freq", inv_freq, persistent=False)
            mod._set_cos_sin_cache(
                seq_len=max(int(args.seqlen), 4096), device=torch.device("cpu"), dtype=torch.bfloat16
            )

    open_shards = {}

    def get_tensor(name: str, target_dev: str | torch.device = "cpu") -> torch.Tensor:
        sh_file = weight_map[name]
        key = (sh_file, str(target_dev))
        if key not in open_shards:
            dev_str = "cpu" if str(target_dev) == "cpu" else f"cuda:{torch.device(target_dev).index or 0}"
            open_shards[key] = safe_open(str(packed_dir / sh_file), framework="pt", device=dev_str)
        return open_shards[key].get_tensor(name)

    params_and_bufs = dict(model.named_parameters())
    params_and_bufs.update(dict(model.named_buffers()))
    for name in weight_map:
        if ".mxmoe_" in name:
            continue
        assert name in params_and_bufs, f"Non-MoE weight {name} missing from model skeleton"
        params_and_bufs[name].data.copy_(get_tensor(name, "cpu"))

    K = adapter.hidden_size
    N_routed = adapter.moe_inter_size
    n_routed = adapter.n_routed
    has_shared = adapter.has_shared_module
    N_shared = int(round(N_routed * adapter.num_shared_units)) if has_shared else 0
    E_tot = n_routed + (1 if has_shared else 0)

    shared_ws = MxMoEWorkspace(
        max_tokens=max(args.seqlen, 256),
        num_experts=n_routed,
        topk=adapter.topk,
        hidden_size=K,
        moe_inter_size=N_routed,
        shared_inter_size=N_shared,
        has_shared=has_shared,
        device=device,
    )

    if args.prompt_logits_out:
        prompt_text = args.prompt_text
        p_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
        p_inps, p_kw = capture_layer0_inputs(model, [p_ids], device)
        p_outs = torch.empty_like(p_inps)
    else:
        p_inps = p_outs = p_kw = None

    if args.eval_ppl:
        _, testenc = load_wikitext2(
            tokenizer, model_id=args.model, seqlen=args.seqlen, cache_dir=out_root / "cache", test_only=True
        )
        n_test = testenc.numel() // args.seqlen
        test_batches = [testenc[:, i * args.seqlen : (i + 1) * args.seqlen] for i in range(n_test)]
        test_inps, layer_kwargs = capture_layer0_inputs(model, test_batches, device)
        test_outs = torch.empty_like(test_inps)
    else:
        n_test = 0
        test_batches = []
        test_inps = test_outs = layer_kwargs = None

    for layer_idx in range(adapter.num_layers):
        layer = model.model.layers[layer_idx].to(device)
        if not adapter.is_dense_layer(layer_idx):
            ffn = adapter.get_ffn_module(layer)
            exp_prefix = (
                f"model.layers.{layer_idx}.block_sparse_moe.experts"
                if adapter.model_type == "mixtral"
                else f"model.layers.{layer_idx}.mlp.experts"
            )
            l_exp_cfg = qconfig_dict[str(layer_idx)]["experts"]
            gu_sids, dn_sids = [], []
            p_gu_w, p_gu_s, p_dn_w, p_dn_s = [], [], [], []
            for e in range(E_tot):
                ec = l_exp_cfg[str(e)]
                s_gu = qcfg_dict_to_scheme_id(ec["gate"])
                s_dn = qcfg_dict_to_scheme_id(ec["down"])
                gu_sids.append(s_gu)
                dn_sids.append(s_dn)
                p_gu_w.append(get_tensor(f"{exp_prefix}.mxmoe_gu_qweight_{e}", device))
                p_gu_s.append(None if s_gu == SCHEME_FP16 else get_tensor(f"{exp_prefix}.mxmoe_gu_qscale_{e}", device))
                p_dn_w.append(get_tensor(f"{exp_prefix}.mxmoe_dn_qweight_{e}", device))
                p_dn_s.append(None if s_dn == SCHEME_FP16 else get_tensor(f"{exp_prefix}.mxmoe_dn_qscale_{e}", device))

            mx_layer = MxMoERuntimeLayer(
                num_experts=n_routed,
                topk=adapter.topk,
                hidden_size=K,
                moe_inter_size=N_routed,
                routed_scaling_factor=1.0,
                shared_inter_size=N_shared,
                has_shared=has_shared,
                max_workspace_tokens=max(args.seqlen, 256),
                workspace=shared_ws,
                keep_reference_weights=False,
                device=device,
            )
            mx_layer.load_prepacked_experts(p_gu_w, p_gu_s, p_dn_w, p_dn_s, gu_sids, dn_sids)
            real_ffn = _RealMxMoEFFNWrapper(
                ffn.gate, mx_layer, adapter, layer, shared_expert_gate=getattr(ffn, "shared_expert_gate", None)
            )
            _replace_ffn_module(layer, adapter, real_ffn)
        else:
            real_ffn = None

        if p_inps is not None:
            replay_layer_inplace(layer, p_inps, p_outs, p_kw)
            p_inps, p_outs = p_outs, p_inps
        if args.eval_ppl:
            replay_layer_inplace(layer, test_inps, test_outs, layer_kwargs)
            test_inps, test_outs = test_outs, test_inps

        if real_ffn is not None:
            real_ffn.mx_layer = nn.Identity()
        layer.cpu()
        torch.cuda.empty_cache()

    norm_mod = model.model.norm.to(device)
    lm_head = model.lm_head.to(device)

    if p_inps is not None:
        h_last = norm_mod(p_inps[0].unsqueeze(0))[:, -1, :]
        last_logits = lm_head(h_last)[0].detach().float().cpu()
        Path(args.prompt_logits_out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(last_logits, args.prompt_logits_out)
        print(f"[eval_packed_hf] Saved standalone packed-HF prompt logits to {args.prompt_logits_out}", flush=True)

    ppl = None
    if args.eval_ppl:
        loss_fct = nn.CrossEntropyLoss()
        nlls = []
        for i in range(n_test):
            h_i = norm_mod(test_inps[i].unsqueeze(0))
            logits = lm_head(h_i)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = test_batches[i][:, 1:].to(device).contiguous()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            nlls.append(loss.float() * args.seqlen)
        ppl = float(torch.exp(torch.stack(nlls).sum() / float(n_test * args.seqlen)).item())
        print(f"[eval_packed_hf] Pre-packed safetensors WikiText-2 PPL = {ppl:.4f} ({time.time() - t0:.1f}s)", flush=True)


def cmd_eval_ref(args):
    device = resolve_cuda_device(args.device, args.require_gpu_uuid)
    out_root = resolve_out_root(args.model, args.out_root)
    ref_dir = out_root / "baselines"
    ref_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, adapter = load_model_cpu(args.model, args.model_path, attn_impl=args.attn_impl)
    if args.mode == "fp16":
        res = quantize_and_eval_ppl_streaming(
            model,
            tokenizer,
            adapter,
            args.model,
            qconfig_dict=None,
            uniform_scheme=None,
            rotate=False,
            cache_dir=out_root / "cache",
            device=device,
        )
        label = "fp16"
    elif args.mode == "fp16_rot":
        res = quantize_and_eval_ppl_streaming(
            model,
            tokenizer,
            adapter,
            args.model,
            qconfig_dict=None,
            uniform_scheme=None,
            rotate=True,
            cache_dir=out_root / "cache",
            device=device,
        )
        label = "fp16_rotated"
    else:
        qm = args.quant_method.strip().lower()
        sc = ALL_SCHEMES[args.scheme]
        res = quantize_and_eval_ppl_streaming(
            model,
            tokenizer,
            adapter,
            args.model,
            qconfig_dict=None,
            uniform_scheme=sc,
            rotate=True,
            nsamples_gptq=args.nsamples,
            quant_method=qm,
            gptaq_alpha=args.gptaq_alpha,
            actorder=args.act_order,
            cache_dir=out_root / "cache",
            device=device,
        )
        label = f"uniform_{sc.name}" if qm == "gptq" else f"uniform_{qm}_{sc.name}"

    res["model"] = args.model
    res["label"] = label
    with open(ref_dir / f"{label}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"[eval_ref {args.model} {label}] WikiText-2 PPL = {res['ppl']:.4f} ({res['elapsed_sec']}s)", flush=True)


def _add_quant_method_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--quant-method",
        type=str,
        choices=["gptq", "gptaq"],
        default=argparse.SUPPRESS,
        help="Calibration solver: symmetric `gptq` or asymmetric `gptaq` (ICML 2025)",
    )
    p.add_argument(
        "--gptaq-alpha",
        type=float,
        default=argparse.SUPPRESS,
        help="GPTAQ asymmetric residual scaling factor alpha (official default: 0.25)",
    )
    p.add_argument(
        "--act-order",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Enable Hessian-diagonal descending column permutation (`actorder`) in GPTQ/GPTAQ",
    )


def build_parser() -> argparse.ArgumentParser:
    # The parent parser must leave eval_ref --mode to its subparser.
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--model", type=str, default="qwen2_moe", help="Model ID (ds2 | qwen2_moe | qwen2_moe_57b | mixtral)")
    ap.add_argument("--model-path", type=str, default=None, help="Optional explicit checkpoint directory or HF repo ID")
    ap.add_argument("--out-root", type=str, default=None, help="Output directory (default: outputs/mxmoe_<model>)")
    ap.add_argument("--attn-impl", type=str, default="flash_attention_2")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--require-gpu-uuid", type=str, default=None, help="Optional physical GPU UUID safety check")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quant-method", type=str, choices=["gptq", "gptaq"], default="gptq")
    ap.add_argument("--gptaq-alpha", type=float, default=0.25)
    ap.add_argument("--act-order", action="store_true", default=False)
    sub = ap.add_subparsers(dest="sub", required=True)

    p_ver = sub.add_parser("verify", help="Equivalence gate on an MoE layer (GPTQ + GPTAQ)")
    p_ver.add_argument("--layer", type=int, default=None, help="MoE layer index (default: first MoE layer)")
    p_ver.add_argument("--nsamples", type=int, default=16)
    p_ver.add_argument("--seqlen", type=int, default=4096)
    _add_quant_method_args(p_ver)
    p_ver.set_defaults(func=cmd_verify)

    p_prof = sub.add_parser("profile", help="Collect gate trace + candidate layer_out_norm Δ")
    p_prof.add_argument("--nsamples", type=int, default=128)
    p_prof.add_argument("--seqlen", type=int, default=4096)
    p_prof.add_argument("--schemes", nargs="+", default=list(ALL_SCHEMES.keys()))
    p_prof.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    _add_quant_method_args(p_prof)
    p_prof.set_defaults(func=cmd_profile)

    p_cal = sub.add_parser("calibrate_r", help="Solve + GPTQ/GPTAQ-Had calibrate + eval PPL for one r")
    p_cal.add_argument("--r", type=float, required=True)
    p_cal.add_argument("--wbits", type=float, default=5.0)
    p_cal.add_argument("--batch", type=int, default=4096)
    p_cal.add_argument("--pool", choices=["perf6", "perf7", "custom"], default="perf7")
    p_cal.add_argument("--schemes", nargs="+", default=POOL_PERF7)
    p_cal.add_argument("--nsamples", type=int, default=128)
    p_cal.add_argument("--seqlen", type=int, default=4096)
    p_cal.add_argument("--run-tag", type=str, default=None)
    p_cal.add_argument(
        "--loss-quant-method",
        choices=["auto", "gptq", "gptaq"],
        default="auto",
        help="Which profiled layer_out_norm files to solve MILP from (`auto` matches `--quant-method`)",
    )
    p_cal.add_argument("--save-hf-dir", type=str, default=None, help="Export standalone bit-packed HF safetensors dir")
    p_cal.add_argument("--no-eval-ppl", dest="eval_ppl", action="store_false", default=True)
    p_cal.add_argument("--solve-only", action="store_true")
    p_cal.add_argument("--force-solve", action="store_true")
    _add_quant_method_args(p_cal)
    p_cal.set_defaults(func=cmd_calibrate_r)

    p_pack = sub.add_parser("pack_hf", help="Calibrate, bit-pack, and export standalone HF safetensors checkpoint")
    p_pack.add_argument("--qconfig", type=str, required=True, help="Solved qconfig.json path or uniform scheme name")
    p_pack.add_argument("--save-hf-dir", type=str, required=True, help="Destination HuggingFace checkpoint directory")
    p_pack.add_argument("--nsamples", type=int, default=128)
    p_pack.add_argument("--seqlen", type=int, default=4096)
    p_pack.add_argument("--no-rotate", dest="rotate", action="store_false", default=True)
    p_pack.add_argument("--no-eval-ppl", dest="eval_ppl", action="store_false", default=True)
    _add_quant_method_args(p_pack)
    p_pack.set_defaults(func=cmd_pack_hf)

    p_epk = sub.add_parser("eval_packed_hf", help="Verify exported pre-packed MxMoE HF safetensors checkpoint")
    p_epk.add_argument("--packed-dir", type=str, required=True)
    p_epk.add_argument("--seqlen", type=int, default=4096)
    p_epk.add_argument("--no-eval-ppl", dest="eval_ppl", action="store_false", default=True)
    p_epk.add_argument(
        "--prompt-text",
        type=str,
        default="The Mixture-of-Experts architecture in large language models improves efficiency by",
    )
    p_epk.add_argument("--prompt-logits-out", type=str, default=None)
    p_epk.set_defaults(func=cmd_eval_packed_hf)

    p_ref = sub.add_parser("eval_ref", help="Evaluate FP16 or uniform baseline PPL")
    p_ref.add_argument("--mode", choices=["fp16", "fp16_rot", "uniform"], required=True)
    p_ref.add_argument("--scheme", type=str, default="w4a16_g128_asym")
    p_ref.add_argument("--nsamples", type=int, default=128)
    _add_quant_method_args(p_ref)
    p_ref.set_defaults(func=cmd_eval_ref)

    return ap


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
