#!/usr/bin/env python3
"""Unit and regression tests for MxMoE GPTQ preservation and GPTAQ integration."""

from __future__ import annotations

import sys
from unittest import skipUnless
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MXMOE_ROOT = Path(__file__).resolve().parent.parent
if str(MXMOE_ROOT) not in sys.path:
    sys.path.insert(0, str(MXMOE_ROOT))

from mxmoe.quant import (
    GPTAQ,
    calibrate_moe_layer_gptaq,
    calibrate_moe_layer_gptq,
    fake_quant_act,
    find_params_batched,
    gptaq_obs_from_up,
    gptq_obs_from_hinv,
    prepare_hinv_batched,
    prepare_up_batched,
)
from mxmoe.quant.gptq import GPTQ
from mxmoe.quant.gptq import Quantizer as GPTQuantizer
from mxmoe.runtime import (
    gptaq_quantize_and_pack_batched,
    gptaq_quantize_and_pack_weight,
    gptq_quantize_and_pack_batched,
    qcfg_str_to_scheme_id,
)


def _closed_form_gptaq_fp64(
    W_2d: torch.Tensor,
    H_2d: torch.Tensor,
    G_2d: torch.Tensor,
    wb: int,
    wg: int,
    ws: bool,
    alpha_v: float = 0.25,
) -> torch.Tensor:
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


@skipUnless(torch.cuda.is_available(), "CUDA required")
def test_single_linear_gptq_and_gptaq(device: torch.device = torch.device("cuda:0")) -> None:
    torch.manual_seed(42)
    N, K, M = 128, 256, 512
    W0 = torch.randn(N, K, device=device, dtype=torch.float32)
    X_fp = torch.randn(M, K, device=device, dtype=torch.float32)
    X_q = fake_quant_act(X_fp + 0.1 * torch.randn_like(X_fp), 4, -1, True)

    for actorder, static_groups, gs in ((False, False, -1), (False, False, 128), (True, True, 128)):
        lin_q = nn.Linear(K, N, bias=False, device=device, dtype=torch.float32)
        lin_q.weight.data.copy_(W0)
        g_ref = GPTQ(lin_q)
        g_ref.quantizer = GPTQuantizer()
        g_ref.quantizer.configure(4, perchannel=True, sym=True, mse=False)
        g_ref.add_batch(X_q[:256], F.linear(X_q[:256], W0))
        g_ref.add_batch(X_q[256:], F.linear(X_q[256:], W0))
        g_ref.fasterquant(percdamp=0.01, groupsize=gs, actorder=actorder, static_groups=static_groups)
        W_gptq = lin_q.weight.data.clone()
        g_ref.free()

        lin_aq0 = nn.Linear(K, N, bias=False, device=device, dtype=torch.float32)
        lin_aq0.weight.data.copy_(W0)
        g_aq0 = GPTAQ(lin_aq0)
        g_aq0.quantizer = GPTQuantizer()
        g_aq0.quantizer.configure(4, perchannel=True, sym=True, mse=False)
        g_aq0.add_batch(X_q[:256], None, fp_inp=X_fp[:256])
        g_aq0.add_batch(X_q[256:], None, fp_inp=X_fp[256:])
        g_aq0.fasterquant(percdamp=0.01, groupsize=gs, actorder=actorder, static_groups=static_groups, alpha=0.0)
        W_aq0 = lin_aq0.weight.data.clone()
        g_aq0.free()

        rms_diff0 = float((W_gptq - W_aq0).pow(2).mean().sqrt().item())
        assert rms_diff0 < 1e-5, f"Single-linear GPTAQ(alpha=0) vs GPTQ mismatch: rms={rms_diff0} (actorder={actorder}, gs={gs})"

        lin_aq = nn.Linear(K, N, bias=False, device=device, dtype=torch.float32)
        lin_aq.weight.data.copy_(W0)
        g_aq = GPTAQ(lin_aq)
        g_aq.quantizer = GPTQuantizer()
        g_aq.quantizer.configure(4, perchannel=True, sym=True, mse=False)
        g_aq.add_batch(X_q[:256], None, fp_inp=X_fp[:256])
        g_aq.add_batch(X_q[256:], None, fp_inp=X_fp[256:])
        g_aq.fasterquant(percdamp=0.01, groupsize=gs, actorder=actorder, static_groups=static_groups, alpha=0.25)
        W_aq = lin_aq.weight.data.clone()
        g_aq.free()

        y_target = X_fp.double() @ W0.double().T
        obj_gptq = float(((X_q.double() @ W_gptq.double().T) - y_target).pow(2).mean().item())
        obj_gptaq = float(((X_q.double() @ W_aq.double().T) - y_target).pow(2).mean().item())
        assert obj_gptaq < obj_gptq, f"Single-linear GPTAQ objective {obj_gptaq} >= GPTQ {obj_gptq}"


@skipUnless(torch.cuda.is_available(), "CUDA required")
def test_batched_gptaq_and_hardware_pack(device: torch.device = torch.device("cuda:0")) -> None:
    torch.manual_seed(123)
    B, N, K, M = 3, 128, 256, 512
    W = torch.randn(B, N, K, device=device, dtype=torch.float32)
    X_fp = torch.randn(B, M, K, device=device, dtype=torch.float32)
    X_q = fake_quant_act(X_fp + 0.12 * torch.randn_like(X_fp), 4, -1, True)

    H = (2.0 / float(M)) * torch.bmm(X_q.transpose(1, 2), X_q)
    G = (2.0 / float(M)) * torch.bmm((X_fp - X_q).transpose(1, 2), X_q)
    ns = torch.tensor([M, M, 0], dtype=torch.int64, device=device)

    Hinv, dead_ref = prepare_hinv_batched(H, ns, percdamp=0.01)
    U0, P0, dead0, _, _ = prepare_up_batched(H, G, ns, percdamp=0.01, alpha=0.0)
    assert torch.equal(Hinv, U0) and torch.equal(dead_ref, dead0) and P0 is None

    for sname, wb, wg, ws in (
        ("w4a4_g-1_sym", 4, -1, True),
        ("w4a4_g128_sym", 4, 128, True),
        ("w4a16_g128_asym", 4, 128, False),
    ):
        q_old = gptq_obs_from_hinv(W, Hinv, dead_ref, wb, wg, ws)
        q_new = gptaq_obs_from_up(W, U0, P0, dead0, wb, wg, ws)
        assert torch.equal(q_old, q_new), f"Batched alpha=0 mismatch on {sname}"

        sid = qcfg_str_to_scheme_id(sname)
        pk_old = gptq_quantize_and_pack_batched(W, Hinv, dead_ref, sid)
        pk_new, deq_new = gptaq_quantize_and_pack_batched(W, U0, P0, dead0, sid, return_dequant=True)
        assert deq_new is not None
        for b in range(B):
            assert torch.equal(pk_old[b][0].view(torch.int16), pk_new[b][0].view(torch.int16))
            assert torch.equal(pk_old[b][1].view(torch.int16), pk_new[b][1].view(torch.int16))

    # Closed-form Eq. (14) parity at alpha = 0.25
    U_aq, P_aq, dead_aq, _, _ = prepare_up_batched(H[:1], G[:1], ns[:1], percdamp=0.01, alpha=0.25)
    for wg in (-1, 128):
        q_cf = _closed_form_gptaq_fp64(W[0], H[0], G[0], 4, wg, True, alpha_v=0.25)
        q_bat = gptaq_obs_from_up(W[:1], U_aq, P_aq, dead_aq, 4, wg, True)[0]
        rms = float((q_cf - q_bat).pow(2).mean().sqrt().item())
        assert rms < 1e-6, f"Closed-form Eq.(14) RMS {rms} >= 1e-6 (wg={wg})"

    # Single-matrix 2D pack wrapper + non-divisible tail group C = 320
    pw, ps, fq = gptaq_quantize_and_pack_weight(W[0], qcfg_str_to_scheme_id("w4a4_g128_sym"), U_aq[0], P_aq[0], dead_aq[0])
    assert pw.shape == (N, K // 4) and fq.shape == (N, K)

    C_tail = 320  # 2 * 128 + 64
    W_tail = torch.randn(1, 32, C_tail, device=device)
    X_tail = fake_quant_act(torch.randn(128, C_tail, device=device), 4, 128, True)
    H_tail = ((2.0 / 128.0) * (X_tail.T @ X_tail)).unsqueeze(0)
    Ut, Pt, dt, pm, ipm = prepare_up_batched(H_tail, H_tail * 0.1, torch.tensor([128], device=device), alpha=0.25, actorder=True)
    Qt = gptaq_obs_from_up(W_tail, Ut, Pt, dt, 4, 128, True, perm=pm, invperm=ipm)
    assert Qt.shape == W_tail.shape


@skipUnless(torch.cuda.is_available(), "CUDA required")
def test_layer_moe_calibrators(device: torch.device = torch.device("cuda:0")) -> None:
    torch.manual_seed(99)
    E, N, K, N_sh, T, topk = 4, 128, 256, 128, 512, 2
    W_gu = torch.randn(E, 2 * N, K, device=device, dtype=torch.bfloat16) * 0.05
    W_dn = torch.randn(E, K, N, device=device, dtype=torch.bfloat16) * 0.05
    sh_gu = torch.randn(2 * N_sh, K, device=device, dtype=torch.bfloat16) * 0.05
    sh_dn = torch.randn(K, N_sh, device=device, dtype=torch.bfloat16) * 0.05
    gate_w = torch.randn(E, K, device=device, dtype=torch.bfloat16)

    u_fp = torch.randn(T, K, device=device, dtype=torch.bfloat16)
    u_q = u_fp + 0.15 * torch.randn_like(u_fp)

    def gate_fn(x_2d: torch.Tensor) -> torch.Tensor:
        return torch.topk(F.linear(x_2d, gate_w), k=topk, dim=-1).indices

    q_gu0, q_dn0, q_sgu0, q_sdn0 = calibrate_moe_layer_gptq(
        u_in=u_q,
        gate_fn=gate_fn,
        W_gu_bf16=W_gu,
        W_dn_bf16=W_dn,
        sh_gu_bf16=sh_gu,
        sh_dn_bf16=sh_dn,
        w_bits=4,
        w_gsize=-1,
        w_sym=True,
        a_bits_calib=4,
        a_gsize_calib=-1,
        mini_batch_tokens=256,
    )
    q_gu_aq0, _, q_sgu_aq0, _ = calibrate_moe_layer_gptaq(
        u_fp=u_q,
        u_q=u_q,
        gate_fn=gate_fn,
        W_gu_bf16=W_gu,
        W_dn_bf16=W_dn,
        sh_gu_bf16=sh_gu,
        sh_dn_bf16=sh_dn,
        w_bits=4,
        w_gsize=-1,
        w_sym=True,
        a_bits_calib=4,
        a_gsize_calib=-1,
        alpha=0.0,
        mini_batch_tokens=256,
    )
    assert torch.equal(q_gu0, q_gu_aq0) and torch.equal(q_sgu0, q_sgu_aq0)

    q_gu_aq, q_dn_aq, q_sgu_aq, q_sdn_aq = calibrate_moe_layer_gptaq(
        u_fp=u_fp,
        u_q=u_q,
        gate_fn=gate_fn,
        W_gu_bf16=W_gu,
        W_dn_bf16=W_dn,
        sh_gu_bf16=sh_gu,
        sh_dn_bf16=sh_dn,
        w_bits=4,
        w_gsize=-1,
        w_sym=True,
        a_bits_calib=4,
        a_gsize_calib=-1,
        alpha=0.25,
        mini_batch_tokens=256,
    )
    assert q_dn_aq.shape == W_dn.shape and q_sdn_aq is not None

    # Shared expert Stage-A asymmetric objective must strictly decrease under GPTAQ vs GPTQ
    xq_sh = fake_quant_act(u_q, 4, -1, True).double()
    y_sh_fp = u_fp.double() @ sh_gu.double().T
    loss_gptq = float(((xq_sh @ q_sgu0.double().T) - y_sh_fp).pow(2).mean().item())
    loss_gptaq = float(((xq_sh @ q_sgu_aq.double().T) - y_sh_fp).pow(2).mean().item())
    assert loss_gptaq < loss_gptq, f"Layer MoE shared gate/up GPTAQ loss {loss_gptaq} >= GPTQ {loss_gptq}"


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for MxMoE GPTQ/GPTAQ tests"
    dev = torch.device("cuda:0")
    test_single_linear_gptq_and_gptaq(dev)
    print("[PASS] test_single_linear_gptq_and_gptaq")
    test_batched_gptaq_and_hardware_pack(dev)
    print("[PASS] test_batched_gptaq_and_hardware_pack")
    test_layer_moe_calibrators(dev)
    print("[PASS] test_layer_moe_calibrators")
    print("ALL MXMOE GPTQ/GPTAQ TESTS PASSED!")


if __name__ == "__main__":
    main()
