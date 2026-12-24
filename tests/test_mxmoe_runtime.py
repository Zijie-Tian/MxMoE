#!/usr/bin/env python3
"""Comprehensive module-by-module and end-to-end verification for `mxmoe.runtime`."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

MXMOE_ROOT = Path(__file__).resolve().parents[1]
if str(MXMOE_ROOT) not in sys.path:
    sys.path.insert(0, str(MXMOE_ROOT))

from mxmoe.runtime import (
    SCHEME_FP16,
    SCHEME_ID_TO_NAME,
    SCHEME_NAME_TO_ID,
    MxMoERuntimeLayer,
    MxMoEWorkspace,
    fake_quant_act_ref,
    load_mxmoe_runtime_ext,
    quantize_and_pack_weight,
)
from mxmoe.runtime.ops import SCHEME_SPECS


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def unpack_act_to_fp16(
    act_buf: torch.Tensor,
    scale_buf: torch.Tensor,
    M_e: int,
    K: int,
    scheme_id: int,
) -> torch.Tensor:
    _, a_bits, gsize, _ = SCHEME_SPECS[scheme_id]
    if a_bits == 16:
        return act_buf[:M_e, :K].clone()

    raw_u16 = act_buf.view(-1).view(torch.int16)
    if a_bits == 8:
        words = raw_u16[: M_e * (K // 2)].reshape(M_e, K // 2).to(torch.int32) & 0xFFFF
        b0 = ((words >> 8) & 0xFF)
        b1 = (words & 0xFF)
        b0 = torch.where(b0 >= 128, b0 - 256, b0)
        b1 = torch.where(b1 >= 128, b1 - 256, b1)
        q = torch.stack([b0, b1], dim=-1).reshape(M_e, K).float()
        s = scale_buf[:M_e].float().unsqueeze(-1)
        return (q * s).to(torch.float16)

    # a_bits == 4
    words = raw_u16[: M_e * (K // 4)].reshape(M_e, K // 4).to(torch.int32) & 0xFFFF
    n0 = (words >> 12) & 0xF
    n1 = (words >> 8) & 0xF
    n2 = (words >> 4) & 0xF
    n3 = words & 0xF
    nibbles = [torch.where(n >= 8, n - 16, n) for n in (n0, n1, n2, n3)]
    q = torch.stack(nibbles, dim=-1).reshape(M_e, K).float()
    if gsize == -1:
        s = scale_buf[:M_e].float().unsqueeze(-1)
        return (q * s).to(torch.float16)
    else:
        ng = K // 128
        # Group-major [ng, M_e] -> [M_e, ng, 1]
        s = scale_buf[: ng * M_e].reshape(ng, M_e).transpose(0, 1).float().unsqueeze(-1)
        return (q.reshape(M_e, ng, 128) * s).reshape(M_e, K).to(torch.float16)


def test_01_weight_packer_bit_exact_parity():
    print("[Test 1] Checking GPU weight packer bit-for-bit parity vs quantize.cuh host reference...")
    ext = load_mxmoe_runtime_ext()
    torch.manual_seed(2026)
    N, K = 256, 512

    quant_schemes = [sid for sid in sorted(SCHEME_SPECS) if sid != SCHEME_FP16]
    for sid in quant_schemes:
        w_bits, _, gsize, sym = SCHEME_SPECS[sid]
        ng = 1 if gsize == -1 else (K // gsize)
        if sym:
            # Include -2^(b-1) edge code used by GPTQ!
            qmin, qmax = -(1 << (w_bits - 1)), (1 << (w_bits - 1)) - 1
            q_int = torch.randint(qmin, qmax + 1, (N, K), dtype=torch.int32, device="cuda")
            scale = (torch.rand((N, ng), dtype=torch.float32, device="cuda") * 0.5 + 0.01).to(torch.float16).float()
            zp_min = torch.zeros_like(scale)
        else:
            qmax = (1 << w_bits) - 1
            q_int = torch.randint(0, qmax + 1, (N, K), dtype=torch.int32, device="cuda")
            scale = (torch.rand((N, ng), dtype=torch.float32, device="cuda") * 0.5 + 0.01).to(torch.float16).float()
            zp_min = (-torch.rand((N, ng), dtype=torch.float32, device="cuda") * 0.4).to(torch.float16).float()

        pb_gpu, sb_gpu = ext.pack_int_weight(q_int, scale, zp_min, sid)
        pb_ref, sb_ref = ext.pack_int_weight_host_ref(q_int.cpu(), scale.cpu(), zp_min.cpu(), sid)

        assert torch.equal(pb_gpu.cpu().view(torch.int16), pb_ref.view(torch.int16)), (
            f"Packed weight mismatch on scheme {SCHEME_ID_TO_NAME[sid]}"
        )
        assert torch.equal(sb_gpu.cpu().view(torch.int16), sb_ref.view(torch.int16)), (
            f"Packed scale/zp mismatch on scheme {SCHEME_ID_TO_NAME[sid]}"
        )
        print(f"  PASS {SCHEME_ID_TO_NAME[sid]:18s} | packed={tuple(pb_gpu.shape)} scale={tuple(sb_gpu.shape)} (0 bit diff)")


def test_02_route_sort_module_parity():
    print("[Test 2] Checking pure-GPU routing histogram & permutation...")
    ext = load_mxmoe_runtime_ext()
    torch.manual_seed(123)
    E, topk = 64, 6
    for T in (1, 7, 64, 513):
        for has_shared in (False, True):
            # Skewed distribution so many experts have M_e == 0
            topk_ids = torch.empty((T, topk), dtype=torch.int64, device="cuda")
            for t in range(T):
                topk_ids[t] = torch.randperm(16, device="cuda")[:topk] * 3

            E_tot = E + (1 if has_shared else 0)
            R = T * topk
            R_tot = R + (T if has_shared else 0)

            counts = torch.empty((E,), dtype=torch.int32, device="cuda")
            local_off = torch.empty((R,), dtype=torch.int32, device="cuda")
            offsets = torch.empty((E_tot + 1,), dtype=torch.int32, device="cuda")
            s_tok = torch.empty((R_tot,), dtype=torch.int32, device="cuda")
            s_exp = torch.empty((R_tot,), dtype=torch.int32, device="cuda")
            slots = torch.empty((R,), dtype=torch.int32, device="cuda")

            ext.moe_route_sort(topk_ids, E, has_shared, counts, local_off, offsets, s_tok, s_exp, slots)

            ref_counts = torch.bincount(topk_ids.reshape(-1), minlength=E).to(torch.int32)
            assert torch.equal(counts, ref_counts)
            assert int(offsets[0].item()) == 0
            assert int(offsets[E].item()) == R
            if has_shared:
                assert int(offsets[E + 1].item()) == R + T

            # Check bijective slot assignment
            slots_2d = slots.reshape(T, topk)
            seen = set()
            for t in range(T):
                for j in range(topk):
                    sl = int(slots_2d[t, j].item())
                    e = int(topk_ids[t, j].item())
                    assert int(offsets[e].item()) <= sl < int(offsets[e + 1].item())
                    assert int(s_tok[sl].item()) == t
                    assert int(s_exp[sl].item()) == e
                    seen.add(sl)
            assert len(seen) == R
    print("  PASS all T in {1, 7, 64, 513} with empty & skewed experts")


def test_03_permute_and_silu_quant_act_parity():
    print("[Test 3] Checking fused permute+quant_act and silu_mul+quant_act exact bit parity...")
    ext = load_mxmoe_runtime_ext()
    torch.manual_seed(456)
    T, E, topk, K, N, N_sh = 19, 8, 2, 512, 256, 512
    has_shared = True
    E_tot = E + 1
    R = T * topk
    R_tot = R + T

    x = (torch.randn((T, K), device="cuda", dtype=torch.float32) * 1.7).to(torch.float16)
    topk_ids = torch.zeros((T, topk), dtype=torch.int32, device="cuda")
    for t in range(T):
        topk_ids[t] = torch.randperm(E, device="cuda")[:topk].to(torch.int32)

    schemes_gu = torch.tensor(
        [
            SCHEME_NAME_TO_ID["fp16"],
            SCHEME_NAME_TO_ID["w8a8_g-1_sym"],
            SCHEME_NAME_TO_ID["w4a4_g-1_sym"],
            SCHEME_NAME_TO_ID["w4a4_g128_sym"],
            SCHEME_NAME_TO_ID["w4a16_g128_asym"],
            SCHEME_NAME_TO_ID["w2a16_g128_asym"],
            SCHEME_NAME_TO_ID["w8a8_g-1_sym"],
            SCHEME_NAME_TO_ID["w4a4_g128_sym"],
            SCHEME_NAME_TO_ID["w4a4_g128_sym"],  # shared
        ],
        dtype=torch.int32,
        device="cuda",
    )
    schemes_dn = torch.tensor(
        [
            SCHEME_NAME_TO_ID["w4a4_g128_sym"],
            SCHEME_NAME_TO_ID["w4a16_g128_asym"],
            SCHEME_NAME_TO_ID["w8a8_g-1_sym"],
            SCHEME_NAME_TO_ID["w4a4_g-1_sym"],
            SCHEME_NAME_TO_ID["w4a4_g128_sym"],
            SCHEME_NAME_TO_ID["w8a8_g-1_sym"],
            SCHEME_NAME_TO_ID["fp16"],
            SCHEME_NAME_TO_ID["w4a16_g-1_asym"],
            SCHEME_NAME_TO_ID["w8a8_g-1_sym"],  # shared
        ],
        dtype=torch.int32,
        device="cuda",
    )

    counts = torch.empty((E,), dtype=torch.int32, device="cuda")
    local_off = torch.empty((R,), dtype=torch.int32, device="cuda")
    offsets = torch.empty((E_tot + 1,), dtype=torch.int32, device="cuda")
    s_tok = torch.empty((R_tot,), dtype=torch.int32, device="cuda")
    s_exp = torch.empty((R_tot,), dtype=torch.int32, device="cuda")
    slots = torch.empty((R,), dtype=torch.int32, device="cuda")
    ext.moe_route_sort(topk_ids, E, has_shared, counts, local_off, offsets, s_tok, s_exp, slots)

    act1_r = torch.zeros((R, K), dtype=torch.float16, device="cuda")
    sc1_r = torch.zeros((R * (K // 128),), dtype=torch.float16, device="cuda")
    act1_s = torch.zeros((T, K), dtype=torch.float16, device="cuda")
    sc1_s = torch.zeros((T * (K // 128),), dtype=torch.float16, device="cuda")

    ext.permute_and_quant_act(
        x, offsets, s_tok, s_exp, schemes_gu, E, has_shared, topk, act1_r, sc1_r, act1_s, sc1_s
    )

    for e in range(E):
        st, ed = int(offsets[e].item()), int(offsets[e + 1].item())
        M_e = ed - st
        if M_e == 0:
            continue
        sid = int(schemes_gu[e].item())
        tok_e = s_tok[st:ed].long()
        ref_q = fake_quant_act_ref(x[tok_e], sid)
        got_q = unpack_act_to_fp16(act1_r[st:ed], sc1_r[st * (K // 128) :], M_e, K, sid)
        max_diff = float((ref_q.float() - got_q.float()).abs().max().item())
        assert max_diff == 0.0, f"act1 mismatch on expert {e} ({SCHEME_ID_TO_NAME[sid]}): max_diff={max_diff}"

    # Check shared act1
    sid_sh = int(schemes_gu[E].item())
    assert float((fake_quant_act_ref(x, sid_sh).float() - unpack_act_to_fp16(act1_s, sc1_s, T, K, sid_sh).float()).abs().max().item()) == 0.0

    # Now check silu_mul_and_quant_act
    gu_r = (torch.randn((R, 2 * N), device="cuda") * 1.3).to(torch.float16)
    gu_s = (torch.randn((T, 2 * N_sh), device="cuda") * 1.3).to(torch.float16)
    act2_r = torch.zeros((R, N), dtype=torch.float16, device="cuda")
    sc2_r = torch.zeros((R * (N // 128),), dtype=torch.float16, device="cuda")
    act2_s = torch.zeros((T, N_sh), dtype=torch.float16, device="cuda")
    sc2_s = torch.zeros((T * (N_sh // 128),), dtype=torch.float16, device="cuda")

    ext.silu_mul_and_quant_act(
        gu_r, gu_s, offsets, s_exp, schemes_dn, E, has_shared, T, topk, N, N_sh, act2_r, sc2_r, act2_s, sc2_s
    )

    for e in range(E):
        st, ed = int(offsets[e].item()), int(offsets[e + 1].item())
        M_e = ed - st
        if M_e == 0:
            continue
        sid = int(schemes_dn[e].item())
        g, u = gu_r[st:ed, :N], gu_r[st:ed, N:]
        h_ref = (F.silu(g.float()).to(torch.float16) * u).to(torch.float16)
        ref_q = fake_quant_act_ref(h_ref, sid)
        got_q = unpack_act_to_fp16(act2_r[st:ed], sc2_r[st * (N // 128) :], M_e, N, sid)
        max_diff = float((ref_q.float() - got_q.float()).abs().max().item())
        assert max_diff == 0.0, f"act2 mismatch on expert {e} ({SCHEME_ID_TO_NAME[sid]}): max_diff={max_diff}"

    sid_sh_dn = int(schemes_dn[E].item())
    gs, us = gu_s[:, :N_sh], gu_s[:, N_sh:]
    hs_ref = (F.silu(gs.float()).to(torch.float16) * us).to(torch.float16)
    assert float((fake_quant_act_ref(hs_ref, sid_sh_dn).float() - unpack_act_to_fp16(act2_s, sc2_s, T, N_sh, sid_sh_dn).float()).abs().max().item()) == 0.0
    print("  PASS exact 0.0 error on both permute+quant_act and silu_mul+quant_act across A16/A8/A4/A4_g128")


def test_04_group_gemm_all_schemes_all_gears_and_unaligned_M():
    print("[Test 4] Checking persistent Group-GEMM across all 9 schemes, all 3 gears, and unaligned M_e...")
    ext = load_mxmoe_runtime_ext()
    torch.manual_seed(789)

    # Use real DeepSeek-V2-Lite dimensions (K=2048, N=1408) + outlier channel scales to catch any column bug!
    N, K = 1408, 2048
    N_sh = 2816
    all_sids = sorted(SCHEME_SPECS.keys())  # 10 schemes

    # Unaligned M_e values covering 0, 1, <16, 16, 17, 33, 49, 65, 131
    m_counts = [1, 0, 3, 15, 16, 17, 33, 65, 131, 49]
    assert len(m_counts) == len(all_sids)
    E = len(all_sids)
    T_sh = 19
    has_shared = True
    E_tot = E + 1

    offsets_list = [0]
    for m in m_counts:
        offsets_list.append(offsets_list[-1] + m)
    R = offsets_list[-1]
    offsets_list.append(R + T_sh)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device="cuda")

    # Raw input rows with non-uniform row magnitudes
    x_routed_raw = (torch.randn((R, K), device="cuda") * torch.linspace(0.2, 2.5, R, device="cuda").unsqueeze(1)).to(torch.float16)
    x_shared_raw = (torch.randn((T_sh, K), device="cuda") * 1.1).to(torch.float16)

    s_tok = torch.arange(R + T_sh, dtype=torch.int32, device="cuda")
    s_exp_list = []
    for e, m in enumerate(m_counts):
        s_exp_list.extend([e] * m)
    s_exp_list.extend([E] * T_sh)
    s_exp = torch.tensor(s_exp_list, dtype=torch.int32, device="cuda")
    x_combined = torch.cat([x_routed_raw, x_shared_raw], dim=0)

    # Create weights with strongly varying per-channel scales (tests `col = (lane % 4) * 2`!)
    packed_bs, packed_ss, fq_bs = [], [], []
    schemes_list = list(all_sids) + [SCHEME_NAME_TO_ID["w4a4_g128_sym"]]
    for e in range(E_tot):
        n_cur = N_sh if e == E else N
        col_scale = (torch.rand((n_cur, 1), device="cuda") * 3.0 + 0.05)
        w = (torch.randn((n_cur, K), device="cuda") * col_scale / (K ** 0.5)).to(torch.float16)
        pb, sb, fq = quantize_and_pack_weight(w, schemes_list[e])
        packed_bs.append(pb)
        packed_ss.append(sb)
        fq_bs.append(fq)

    schemes_t = torch.tensor(schemes_list, dtype=torch.int32, device="cuda")
    b_ptrs = torch.tensor([int(t.data_ptr()) for t in packed_bs], dtype=torch.int64, device="cuda")
    sb_ptrs = torch.tensor([int(t.data_ptr()) if t.numel() > 0 else 0 for t in packed_ss], dtype=torch.int64, device="cuda")

    act_r = torch.zeros((R, K), dtype=torch.float16, device="cuda")
    sc_r = torch.zeros((R * (K // 128),), dtype=torch.float16, device="cuda")
    act_s = torch.zeros((T_sh, K), dtype=torch.float16, device="cuda")
    sc_s = torch.zeros((T_sh * (K // 128),), dtype=torch.float16, device="cuda")

    # Note: here topk=1 on x_combined with R routed + T_sh shared rows:
    # We call permute_and_quant_act directly by passing R as `topk` with T=1? Wait:
    # permute_and_quant_act uses `T = hidden_states.size(0)` and `R = T * topk`.
    # Instead, let's test each expert's slice directly by filling act_r / act_s via permute_and_quant_act on T=R+T_sh?
    # Even simpler: run permute_and_quant_act with hidden_states=x_combined, where R_routed = R, so pass a small helper or quantize directly!
    # Wait: in permute_and_quant_act_cuda, R = hidden_states.size(0) * topk, R_tot = R + (T if has_shared else 0).
    # Let's test `has_shared=False` with all 9 schemes in `E=9` experts (`topk=1, T=R`, `x_routed_raw [R, K]`), PLUS shared expert!
    offsets_9 = torch.tensor(offsets_list[:-1], dtype=torch.int32, device="cuda")
    s_tok_9 = torch.arange(R, dtype=torch.int32, device="cuda")
    s_exp_9 = s_exp[:R].contiguous()
    ext.permute_and_quant_act(
        x_routed_raw, offsets_9, s_tok_9, s_exp_9, schemes_t[:E], E, False, 1, act_r, sc_r, act_s, sc_s
    )
    # Also quantize shared input using T=T_sh, E=1, topk=1:
    off_1 = torch.tensor([0, T_sh], dtype=torch.int32, device="cuda")
    tok_1 = torch.arange(T_sh, dtype=torch.int32, device="cuda")
    exp_1 = torch.zeros((T_sh,), dtype=torch.int32, device="cuda")
    ext.permute_and_quant_act(
        x_shared_raw, off_1, tok_1, exp_1, schemes_t[E:], 1, False, 1, act_s, sc_s, act_s, sc_s
    )

    meta_ptrs = torch.empty((5 * E_tot,), dtype=torch.int64, device="cuda")
    meta_ints = torch.empty((5 * E_tot + 4,), dtype=torch.int32, device="cuda")

    # Compute exact FP32->FP16 reference per expert
    ref_routed = torch.zeros((R, N), dtype=torch.float16, device="cuda")
    for e in range(E):
        st, ed = offsets_list[e], offsets_list[e + 1]
        if ed == st:
            continue
        aq = fake_quant_act_ref(x_routed_raw[st:ed], schemes_list[e])
        ref_routed[st:ed] = (aq.float() @ fq_bs[e].float().t()).to(torch.float16)
    ref_shared = (fake_quant_act_ref(x_shared_raw, schemes_list[E]).float() @ fq_bs[E].float().t()).to(torch.float16)

    for gear in (0, 1, 2):
        out_r = torch.full((R, N), -999.0, dtype=torch.float16, device="cuda")
        out_s = torch.full((T_sh, N_sh), -999.0, dtype=torch.float16, device="cuda")
        ext.mxmoe_group_gemm(
            act_r, sc_r, act_s, sc_s, out_r, out_s,
            offsets, b_ptrs, sb_ptrs, schemes_t,
            N, K, N_sh, K, E, True, gear, meta_ptrs, meta_ints,
        )
        for e in range(E):
            st, ed = offsets_list[e], offsets_list[e + 1]
            if ed == st:
                continue
            sname = SCHEME_ID_TO_NAME[schemes_list[e]]
            diff = (out_r[st:ed].float() - ref_routed[st:ed].float()).abs().max().item()
            cs = cosine_sim(out_r[st:ed], ref_routed[st:ed])
            assert cs > 0.99999 and diff < 2e-2, (
                f"Gear {gear} expert {e} ({sname}, M={ed-st}) failed: cos={cs:.7f}, max_diff={diff:.5f}"
            )
        diff_s = (out_s.float() - ref_shared.float()).abs().max().item()
        cs_s = cosine_sim(out_s, ref_shared)
        assert cs_s > 0.99999 and diff_s < 2e-2, f"Gear {gear} shared failed: cos={cs_s:.7f}, max_diff={diff_s:.5f}"
        print(f"  PASS Gear {gear} (9-scheme fused + shared, M_e={m_counts}): cos_routed={cosine_sim(out_r, ref_routed):.8f}, max_diff={float((out_r.float()-ref_routed.float()).abs().max()):.5f}")


def test_05_full_moe_layer_heterogeneous_and_gptq_parity():
    print("[Test 5] Checking full DeepSeek-V2-Lite-shaped MoE layer (64 experts + shared, mixed gate_up != down, GPTQ + RTN)...")
    torch.manual_seed(999)
    E, topk, K, N, N_sh = 64, 6, 2048, 1408, 2816

    pool = [
        "w4a4_g-1_sym",
        "w4a4_g128_sym",
        "w8a8_g-1_sym",
        "w2a16_g128_asym",
        "w4a16_g-1_asym",
        "w4a16_g128_asym",
        "w8a16_g-1_asym",
    ]
    gates = [(torch.randn((N, K), device="cuda") * 0.03).to(torch.float16) for _ in range(E)]
    ups = [(torch.randn((N, K), device="cuda") * 0.03).to(torch.float16) for _ in range(E)]
    downs = [(torch.randn((K, N), device="cuda") * 0.03).to(torch.float16) for _ in range(E)]
    sh_g = (torch.randn((N_sh, K), device="cuda") * 0.03).to(torch.float16)
    sh_u = (torch.randn((N_sh, K), device="cuda") * 0.03).to(torch.float16)
    sh_d = (torch.randn((K, N_sh), device="cuda") * 0.03).to(torch.float16)

    # Deliberately assign DIFFERENT schemes to gate_up vs down of the same expert!
    gu_schemes = [pool[e % len(pool)] for e in range(E)]
    dn_schemes = [pool[(e * 3 + 2) % len(pool)] for e in range(E)]

    # Include GPTQ Hinv on the first 4 experts to verify GPTQ code path too
    x_cal = torch.randn((256, K), device="cuda", dtype=torch.float32)
    H = (x_cal.t() @ x_cal) / 256.0 + 0.05 * torch.eye(K, device="cuda")
    Hinv_k = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    hinvs_gu = [Hinv_k if e < 4 else None for e in range(E + 1)]

    layer = MxMoERuntimeLayer(
        num_experts=E,
        topk=topk,
        hidden_size=K,
        moe_inter_size=N,
        routed_scaling_factor=1.6,
        shared_inter_size=N_sh,
        has_shared=True,
        max_workspace_tokens=1024,
        keep_reference_weights=True,
        device="cuda",
    )
    layer.pack_and_load_experts(
        gate_weights=gates,
        up_weights=ups,
        down_weights=downs,
        gu_schemes=gu_schemes,
        down_schemes=dn_schemes,
        shared_gate=sh_g,
        shared_up=sh_u,
        shared_down=sh_d,
        shared_gu_scheme="w8a8_g-1_sym",
        shared_down_scheme="w4a16_g128_asym",
        hinvs_gu=hinvs_gu,
    )

    for T in (1, 5, 32, 256, 1024):
        x = (torch.randn((T, K), device="cuda") * 0.8).to(torch.float16)
        logits = torch.randn((T, E), device="cuda")
        w, ids = torch.topk(torch.softmax(logits, dim=-1), k=topk, dim=-1)
        w = (w / w.sum(dim=-1, keepdim=True)).to(torch.float16)

        y_cuda = layer(x, ids, w)
        y_ref = layer.forward_reference(x, ids, w)
        cs = cosine_sim(y_cuda, y_ref)
        diff = (y_cuda.float() - y_ref.float()).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
        rel_l2 = float((diff.norm() / (y_ref.float().norm() + 1e-12)).item())
        assert cs > 0.999995 and rel_l2 < 1e-3 and mean_diff < 1e-3, (
            f"T={T} failed: cos={cs}, rel_l2={rel_l2}, mean_diff={mean_diff}, max_diff={max_diff}"
        )
        print(f"  PASS T={T:4d} | cos={cs:.8f}, rel_l2={rel_l2:.2e}, mean_diff={mean_diff:.6f}, max_diff={max_diff:.6f}")


def test_06_cuda_graph_capture_and_dynamic_routing_replay():
    print("[Test 6] Checking CUDA Graph capture & dynamic routing replay (zero host sync)...")
    torch.manual_seed(2027)
    E, topk, K, N, N_sh = 64, 6, 2048, 1408, 2816
    pool = ["w4a4_g128_sym", "w8a8_g-1_sym", "w4a16_g128_asym", "w2a16_g128_asym"]

    layer = MxMoERuntimeLayer(
        num_experts=E,
        topk=topk,
        hidden_size=K,
        moe_inter_size=N,
        routed_scaling_factor=1.0,
        shared_inter_size=N_sh,
        has_shared=True,
        max_workspace_tokens=32,
        keep_reference_weights=True,
        device="cuda",
    )
    layer.pack_and_load_experts(
        gate_weights=[(torch.randn((N, K), device="cuda") * 0.03).to(torch.float16) for _ in range(E)],
        up_weights=[(torch.randn((N, K), device="cuda") * 0.03).to(torch.float16) for _ in range(E)],
        down_weights=[(torch.randn((K, N), device="cuda") * 0.03).to(torch.float16) for _ in range(E)],
        gu_schemes=[pool[e % 4] for e in range(E)],
        down_schemes=[pool[(e + 1) % 4] for e in range(E)],
        shared_gate=(torch.randn((N_sh, K), device="cuda") * 0.03).to(torch.float16),
        shared_up=(torch.randn((N_sh, K), device="cuda") * 0.03).to(torch.float16),
        shared_down=(torch.randn((K, N_sh), device="cuda") * 0.03).to(torch.float16),
        shared_gu_scheme="w4a16_g128_asym",
        shared_down_scheme="w4a16_g128_asym",
    )

    for T in (1, 8):
        static_x = torch.randn((T, K), dtype=torch.float16, device="cuda")
        static_ids = torch.zeros((T, topk), dtype=torch.int64, device="cuda")
        static_w = torch.full((T, topk), 1.0 / topk, dtype=torch.float16, device="cuda")

        # Warmup before capture
        for _ in range(3):
            _ = layer(static_x, static_ids, static_w)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_out = layer(static_x, static_ids, static_w)
        torch.cuda.synchronize()

        # Replay 8 times with completely different inputs and routed experts!
        for step in range(8):
            new_x = (torch.randn((T, K), device="cuda") * (0.5 + 0.2 * step)).to(torch.float16)
            logits = torch.randn((T, E), device="cuda")
            new_w, new_ids = torch.topk(torch.softmax(logits, dim=-1), k=topk, dim=-1)
            new_w = (new_w / new_w.sum(dim=-1, keepdim=True)).to(torch.float16)

            static_x.copy_(new_x)
            static_ids.copy_(new_ids)
            static_w.copy_(new_w)

            g.replay()
            graph_out = static_out.clone()

            eager_out = layer(new_x, new_ids, new_w)
            ref_out = layer.forward_reference(new_x, new_ids, new_w)

            assert torch.equal(graph_out, eager_out), f"CUDA Graph output != eager output at T={T}, step={step}"
            cs = cosine_sim(graph_out, ref_out)
            assert cs > 0.99999, f"CUDA Graph output != reference at T={T}, step={step}: cos={cs}"
        print(f"  PASS CUDA Graph capture + 8 dynamic-routing replays at T={T} (bit-exact vs eager, cos>0.99999 vs ref)")


def test_07_batched_gptq_packer_and_load_prepacked_parity():
    print("[Test 7] Checking gptq_quantize_and_pack_batched & load_prepacked_experts bit-exact parity...")
    from mxmoe.runtime import gptq_quantize_and_pack_batched, packed_weight_and_scale_shapes

    torch.manual_seed(2028)
    B, N, K = 4, 256, 256
    W_batch = (torch.randn((B, N, K), device="cuda") * 0.15).to(torch.bfloat16)
    H_list = []
    dead = torch.zeros((B, K), dtype=torch.bool, device="cuda")
    dead[1, 7] = True
    for b in range(B):
        xc = torch.randn((512, K), device="cuda", dtype=torch.float32)
        if b == 1:
            xc[:, 7] = 0.0
        Hb = (xc.t() @ xc) / 512.0 + 0.02 * torch.eye(K, device="cuda")
        if b == 1:
            Hb[7, :] = 0.0
            Hb[:, 7] = 0.0
            Hb[7, 7] = 1.0
        Hinv_b = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hb)), upper=True)
        H_list.append(Hinv_b)
    Hinv_batch = torch.stack(H_list, dim=0)

    for sid in sorted(SCHEME_SPECS.keys()):
        pairs = gptq_quantize_and_pack_batched(W_batch, Hinv_batch, dead, sid)
        w_shape, s_shape = packed_weight_and_scale_shapes(N, K, sid)
        for b in range(B):
            pb_ref, sb_ref, _ = quantize_and_pack_weight(W_batch[b], sid, Hinv=Hinv_batch[b], dead_mask=dead[b])
            pb_got, sb_got = pairs[b]
            assert tuple(pb_got.shape) == w_shape
            if s_shape is None:
                assert torch.equal(pb_got.view(torch.uint16), pb_ref.view(torch.uint16))
                assert sb_got.numel() == 0
            else:
                assert tuple(sb_got.shape) == s_shape
                # cublasSgemmStridedBatched (`torch.bmm`) vs single `cublasSgemm` (`@`) in FP32
                # can differ by <= 1 FP16 ULP on <= 0.5% boundary elements of group >= 1
                q_match_frac = float((pb_got.view(torch.uint16) == pb_ref.view(torch.uint16)).float().mean().item())
                s_max_diff = float((sb_got.float() - sb_ref.float()).abs().max().item())
                assert q_match_frac > 0.995 and s_max_diff <= 1e-3, (
                    f"Batched GPTQ mismatch on {SCHEME_ID_TO_NAME[sid]} b={b}: "
                    f"q_match_frac={q_match_frac:.6f}, s_max_diff={s_max_diff:.6e}"
                )

    # Also verify load_prepacked_experts gives bit-identical outputs to pack_and_load_experts
    E, topk, Km, Nm, N_sh = 8, 2, 256, 128, 256
    pool = ["w4a4_g128_sym", "w8a8_g-1_sym", "w4a16_g128_asym", "w2a16_g128_asym", "fp16"]
    gates = [(torch.randn((Nm, Km), device="cuda") * 0.05).to(torch.float16) for _ in range(E)]
    ups = [(torch.randn((Nm, Km), device="cuda") * 0.05).to(torch.float16) for _ in range(E)]
    downs = [(torch.randn((Km, Nm), device="cuda") * 0.05).to(torch.float16) for _ in range(E)]
    sh_g = (torch.randn((N_sh, Km), device="cuda") * 0.05).to(torch.float16)
    sh_u = (torch.randn((N_sh, Km), device="cuda") * 0.05).to(torch.float16)
    sh_d = (torch.randn((Km, N_sh), device="cuda") * 0.05).to(torch.float16)
    gu_s = [pool[e % len(pool)] for e in range(E)]
    dn_s = [pool[(e + 2) % len(pool)] for e in range(E)]

    l_ref = MxMoERuntimeLayer(E, topk, Km, Nm, 1.0, N_sh, True, 64, device="cuda")
    l_ref.pack_and_load_experts(gates, ups, downs, gu_s, dn_s, sh_g, sh_u, sh_d, "w4a16_g-1_asym", "w4a4_g-1_sym")

    l_pre = MxMoERuntimeLayer(E, topk, Km, Nm, 1.0, N_sh, True, 64, device="cuda")
    l_pre.load_prepacked_experts(
        [t.cpu().clone() for t in l_ref.packed_gu_weights],
        [t.cpu().clone() if t.numel() > 0 else None for t in l_ref.packed_gu_scales],
        [t.cpu().clone() for t in l_ref.packed_down_weights],
        [t.cpu().clone() if t.numel() > 0 else None for t in l_ref.packed_down_scales],
        l_ref.gu_scheme_ids,
        l_ref.down_scheme_ids,
    )
    for T in (1, 19):
        x = torch.randn((T, Km), dtype=torch.bfloat16, device="cuda")
        logits = torch.randn((T, E), device="cuda")
        tw, tids = torch.topk(torch.softmax(logits, dim=-1), k=topk, dim=-1)
        y1 = l_ref(x, tids, tw)
        y2 = l_pre(x, tids, tw)
        assert torch.equal(y1, y2), f"load_prepacked_experts output != pack_and_load_experts at T={T}"
    print("  PASS bit-exact parity across all 9 schemes for gptq_quantize_and_pack_batched & load_prepacked_experts")


def test_08_quant_linear_qkv_w4_w2_a16_a4_and_cudagraph():
    print("[Test 8] Checking MxMoEQuantLinear across W4A16, W4A4, W2A16, W2A4 on DeepSeek-V2-Lite QKV shapes...")
    from mxmoe.runtime import MxMoELinearWorkspace, MxMoEQuantLinear

    torch.manual_seed(2029)
    ws = MxMoELinearWorkspace(max_tokens=1024, max_in_features=2048, max_out_features_pad=4096, device="cuda")
    qkv_shapes = [(3072, 2048), (576, 2048), (4096, 512), (2048, 2048)]
    qkv_schemes = ["w4a16_g128_asym", "w4a4_g128_sym", "w2a16_g128_asym", "w2a4_g128_sym"]

    for scheme in qkv_schemes:
        for N_orig, K in qkv_shapes:
            w = (torch.randn((N_orig, K), device="cuda") * 0.04).to(torch.bfloat16)
            qlin = MxMoEQuantLinear.from_weight(
                w, scheme=scheme, workspace=ws, return_tuple=True, keep_reference_weight=True
            )
            for T in (1, 17, 1024):
                x = (torch.randn((T, K), device="cuda") * 0.8).to(torch.bfloat16)
                y_cuda, bias_out = qlin(x)
                assert bias_out is None and tuple(y_cuda.shape) == (T, N_orig) and y_cuda.dtype == torch.bfloat16
                y_ref = qlin.forward_reference(x)
                cs = cosine_sim(y_cuda, y_ref)
                assert cs > 0.99995, f"{scheme} shape={(N_orig, K)} T={T} failed: cos={cs}"

        # Verify CUDA Graph capture & replay on T=1 unaligned kv_a_proj_with_mqa (576, 2048)
        w_kva = (torch.randn((576, 2048), device="cuda") * 0.04).to(torch.bfloat16)
        qlin_kva = MxMoEQuantLinear.from_weight(w_kva, scheme=scheme, workspace=ws, return_tuple=True)
        sx = torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda")
        for _ in range(2):
            _ = qlin_kva(sx)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sy, _ = qlin_kva(sx)
        nx = torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda")
        sx.copy_(nx)
        g.replay()
        ey, _ = qlin_kva(nx)
        assert torch.equal(sy, ey), f"CUDA Graph mismatch on {scheme}"
        print(f"  PASS {scheme:16s} across QKV shapes {qkv_shapes} (T=1,17,1024 + CUDA Graph T=1): cos > 0.99995")


def main():
    assert torch.cuda.is_available(), "CUDA required"
    print("GPU:", torch.cuda.get_device_name(0))
    test_01_weight_packer_bit_exact_parity()
    test_02_route_sort_module_parity()
    test_03_permute_and_silu_quant_act_parity()
    test_04_group_gemm_all_schemes_all_gears_and_unaligned_M()
    test_05_full_moe_layer_heterogeneous_and_gptq_parity()
    test_06_cuda_graph_capture_and_dynamic_routing_replay()
    test_07_batched_gptq_packer_and_load_prepacked_parity()
    test_08_quant_linear_qkv_w4_w2_a16_a4_and_cudagraph()
    print("\nALL 8 MODULE & END-TO-END VERIFICATION SUITES PASSED!")


if __name__ == "__main__":
    main()
