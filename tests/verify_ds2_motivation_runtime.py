#!/usr/bin/env python3
"""Verify `mxmoe.runtime` on real DeepSeek-V2-Lite weights & calibrated alpha={0.0, 0.5, 1.0}
qconfigs, and measure 26-layer MoE Prefill vs CUDA-Graph Decode latency on physical GPU 1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

MXMOE_ROOT = Path(__file__).resolve().parents[1]
# Keep the existing experiment location when running from a parent checkout.
OUTPUT_ROOT = MXMOE_ROOT / "outputs" / "mxmoe_ds2_motivation"
if MXMOE_ROOT.parent.name == "3rdparty":
    OUTPUT_ROOT = MXMOE_ROOT.parents[1] / "outputs" / "mxmoe_ds2_motivation"
if str(MXMOE_ROOT) not in sys.path:
    sys.path.insert(0, str(MXMOE_ROOT))

from mxmoe.quant.arch import (
    capture_layer0_inputs,
    fuse_and_rotate_model,
    load_model_cpu,
    load_wikitext2,
    replay_layer_inplace,
)
from mxmoe.quant.pipeline import capture_layer_moe_dispatch
from mxmoe.runtime import (
    MxMoERuntimeLayer,
    MxMoEWorkspace,
    load_mxmoe_runtime_ext,
)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float(((af - bf).norm() / (bf.norm() + 1e-12)).item())


def make_uniform_layer_qcfg(num_experts: int, has_shared: bool, w_bits: int, a_bits: int, gsize: int, sym: bool) -> dict:
    entry = {
        "w_bits": w_bits,
        "w_gsize": gsize,
        "w_sym": sym,
        "w_clip": [1.0, 1.0],
        "a_bits": a_bits,
        "a_gsize": gsize if a_bits < 16 else -1,
        "a_sym": True,
        "a_clip": [1.0, 1.0],
    }
    exps = {}
    tot = num_experts + (1 if has_shared else 0)
    for e in range(tot):
        exps[str(e)] = {"gate": dict(entry), "up": dict(entry), "down": dict(entry)}
    return {"experts": exps}


@torch.no_grad()
def bench_26layer_stack(
    layers: list[MxMoERuntimeLayer],
    gate_weights: list[torch.Tensor],
    routed_scaling_factor: float,
    topk: int,
    token_counts: list[int],
    use_cuda_graph_up_to: int = 32,
    warmup: int = 25,
    iters: int = 80,
) -> dict[int, float]:
    """Benchmark total MoE stack time (ms) across all 26 MoE layers of DeepSeek-V2-Lite."""
    K = layers[0].hidden_size
    results: dict[int, float] = {}

    for T in token_counts:
        torch.manual_seed(1000 + T)
        x = (torch.randn((T, K), device="cuda", dtype=torch.float32) * 0.5).to(torch.float16)

        # Precompute realistic router topk_ids & topk_weights per layer from real rotated router weights
        per_layer_ids = []
        per_layer_w = []
        for gw in gate_weights:
            logits = F.linear(x.float(), gw.float())
            scores = torch.softmax(logits, dim=-1)
            tw, tids = torch.topk(scores, k=topk, dim=-1, sorted=False)
            per_layer_ids.append(tids.to(torch.int32).contiguous())
            per_layer_w.append(tw.to(torch.float16).contiguous())

        for lyr in layers:
            lyr.workspace.ensure_capacity(T)

        def run_stack():
            h = x
            for idx, lyr in enumerate(layers):
                h = lyr(h, per_layer_ids[idx], per_layer_w[idx])
            return h

        if T <= use_cuda_graph_up_to:
            for _ in range(5):
                _ = run_stack()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _ = run_stack()
            torch.cuda.synchronize()

            for _ in range(warmup):
                g.replay()
            torch.cuda.synchronize()

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                g.replay()
            ev1.record()
            torch.cuda.synchronize()
            results[T] = float(ev0.elapsed_time(ev1) / iters)
            del g
        else:
            for _ in range(warmup):
                _ = run_stack()
            torch.cuda.synchronize()

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                _ = run_stack()
            ev1.record()
            torch.cuda.synchronize()
            results[T] = float(ev0.elapsed_time(ev1) / iters)

    return results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--qcfg-dir",
        type=Path,
        default=OUTPUT_ROOT / "runs" / "perf7_w5.0_bs4096",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=OUTPUT_ROOT / "runtime_verification_ds2.json",
    )
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=OUTPUT_ROOT / "cache",
    )
    args = parser.parse_args()

    assert torch.cuda.is_available()
    dev = torch.device("cuda:0")
    load_mxmoe_runtime_ext()
    print(f"[Device] {torch.cuda.get_device_name(dev)}")

    # 1. Load DeepSeek-V2-Lite on CPU and apply exact offline Hadamard rotation (seed=42)
    print("[1/3] Loading DeepSeek-V2-Lite and applying offline Hadamard rotation (seed=42)...")
    model, tokenizer, adapter = load_model_cpu("ds2", args.model_path)
    fuse_and_rotate_model(model, adapter, seed=42, device=dev)

    # Capture real WikiText-2 hidden states entering Layer 1 MoE!
    _, testenc = load_wikitext2(tokenizer, "ds2", cache_dir=args.cache_dir, test_only=True)
    seq = testenc[:, :1024].cpu()
    inps0, kw = capture_layer0_inputs(model, [seq], dev)
    outs0 = torch.empty_like(inps0)
    layer0_gpu = model.model.layers[0].to(dev)
    replay_layer_inplace(layer0_gpu, inps0, outs0, kw)
    model.model.layers[0] = layer0_gpu.cpu()

    # Capture input & router topk entering Layer 1 MLP (first MoE layer)
    outs1 = torch.empty_like(outs0)
    _, h_moe_raw, topk_idx_raw, topk_w_raw = capture_layer_moe_dispatch(
        model, adapter, 1, outs0, outs1, kw, dev
    )[:4]
    layer1 = model.model.layers[1].to(dev)
    h_moe_in = h_moe_raw.reshape(-1, adapter.hidden_size).to(dev, dtype=torch.float16).contiguous()
    topk_idx_real = topk_idx_raw.reshape(-1, adapter.topk).to(dev, dtype=torch.int32).contiguous()
    topk_w_real = topk_w_raw.reshape(-1, adapter.topk).to(dev, dtype=torch.float16).contiguous()

    # Reference FP16 output on real Layer 1 MoE
    fp16_qcfg = make_uniform_layer_qcfg(64, True, 16, 16, -1, True)
    lyr1_fp16 = MxMoERuntimeLayer.from_hf_moe_block(
        layer1.mlp,
        fp16_qcfg,
        model_type="deepseek_v2",
        routed_scaling_factor=float(model.config.routed_scaling_factor),
        max_workspace_tokens=1024,
        keep_reference_weights=True,
        device=dev,
    )
    y_fp16_cuda = lyr1_fp16(h_moe_in, topk_idx_real, topk_w_real)
    y_fp16_ref = lyr1_fp16.forward_reference(h_moe_in, topk_idx_real, topk_w_real)
    print(
        f"  [Layer 1 FP16 Parity] CUDA vs PyTorch ref: cos={cosine_sim(y_fp16_cuda, y_fp16_ref):.8f}, "
        f"rel_l2={rel_l2(y_fp16_cuda, y_fp16_ref):.6e}"
    )
    assert cosine_sim(y_fp16_cuda, y_fp16_ref) > 0.99999

    qcfg_files = {
        "alpha_0.0_w4a4": args.qcfg_dir / "ds2_gptq-had_Slayer_bs4096_wbits5.0_r0.0.json",
        "alpha_0.5_mixed": args.qcfg_dir / "ds2_gptq-had_Slayer_bs4096_wbits5.0_r0.5.json",
        "alpha_1.0_wxa16": args.qcfg_dir / "ds2_gptq-had_Slayer_bs4096_wbits5.0_r1.0.json",
    }
    qcfgs = {k: json.loads(p.read_text()) for k, p in qcfg_files.items()}

    parity_report = {}
    print("[2/3] Verifying real Layer 1 MoE CUDA Group-GEMM vs PyTorch fake-quant reference on WikiText-2 tokens...")
    for name, qc in qcfgs.items():
        rt_lyr = MxMoERuntimeLayer.from_hf_moe_block(
            layer1.mlp,
            qc["1"],
            model_type="deepseek_v2",
            routed_scaling_factor=float(model.config.routed_scaling_factor),
            max_workspace_tokens=1024,
            keep_reference_weights=True,
            device=dev,
        )
        # Check both Prefill (T=1024) and Decode (T=1)
        y_cu_1024 = rt_lyr(h_moe_in, topk_idx_real, topk_w_real)
        y_rf_1024 = rt_lyr.forward_reference(h_moe_in, topk_idx_real, topk_w_real)
        y_cu_1 = rt_lyr(h_moe_in[:1], topk_idx_real[:1], topk_w_real[:1])
        y_rf_1 = rt_lyr.forward_reference(h_moe_in[:1], topk_idx_real[:1], topk_w_real[:1])

        cs_1024 = cosine_sim(y_cu_1024, y_rf_1024)
        rl2_1024 = rel_l2(y_cu_1024, y_rf_1024)
        cs_1 = cosine_sim(y_cu_1, y_rf_1)
        rl2_1 = rel_l2(y_cu_1, y_rf_1)
        vs_fp16_rl2 = rel_l2(y_cu_1024, y_fp16_ref)

        assert cs_1024 > 0.99999 and cs_1 > 0.99999, f"Parity failed on {name}"
        parity_report[name] = {
            "prefill_T1024_cos_vs_fakequant_ref": cs_1024,
            "prefill_T1024_rel_l2_vs_fakequant_ref": rl2_1024,
            "decode_T1_cos_vs_fakequant_ref": cs_1,
            "decode_T1_rel_l2_vs_fakequant_ref": rl2_1,
            "quant_error_rel_l2_vs_fp16": vs_fp16_rl2,
        }
        print(
            f"  [{name:16s}] CUDA vs FakeQuantRef: T=1024 cos={cs_1024:.8f} (rel_l2={rl2_1024:.2e}) | "
            f"T=1 cos={cs_1:.8f} (rel_l2={rl2_1:.2e}) | QuantErr vs FP16 rel_l2={vs_fp16_rl2:.4f}"
        )

    del lyr1_fp16, rt_lyr
    layer1.cpu()
    torch.cuda.empty_cache()

    # 3. Full 26-MoE-layer stack Prefill & CUDA-Graph Decode benchmark across configurations!
    print("\n[3/3] Benchmarking full 26-layer DeepSeek-V2-Lite MoE stack (Prefill & CUDA-Graph Decode)...")
    moe_layer_indices = list(range(1, 27))  # layers 1..26 are MoE in DeepSeek-V2-Lite
    gate_weights = [
        model.model.layers[idx].mlp.gate.weight.data.to(device=dev, dtype=torch.float16).contiguous()
        for idx in moe_layer_indices
    ]
    rsf = float(model.config.routed_scaling_factor)

    shared_ws = MxMoEWorkspace(
        max_tokens=4096,
        num_experts=64,
        topk=6,
        hidden_size=2048,
        moe_inter_size=1408,
        shared_inter_size=2816,
        has_shared=True,
        device=dev,
    )

    bench_configs = {
        "fp16_w16a16": {str(i): make_uniform_layer_qcfg(64, True, 16, 16, -1, True) for i in moe_layer_indices},
        "mxmoe_alpha_0.0_w4a4": qcfgs["alpha_0.0_w4a4"],
        "mxmoe_alpha_0.5_mixed": qcfgs["alpha_0.5_mixed"],
        "mxmoe_alpha_1.0_wxa16": qcfgs["alpha_1.0_wxa16"],
        "uniform_w4a16_g128": {str(i): make_uniform_layer_qcfg(64, True, 4, 16, 128, False) for i in moe_layer_indices},
        "uniform_w2a16_g128": {str(i): make_uniform_layer_qcfg(64, True, 2, 16, 128, False) for i in moe_layer_indices},
    }

    token_counts = [1, 4, 8, 16, 32, 512, 1024, 2048, 4096]
    latency_table: dict[str, dict[str, float]] = {}

    for cfg_name, full_qcfg in bench_configs.items():
        stack: list[MxMoERuntimeLayer] = []
        for idx in moe_layer_indices:
            hf_mlp = model.model.layers[idx].mlp
            rt_l = MxMoERuntimeLayer.from_hf_moe_block(
                hf_mlp,
                full_qcfg[str(idx)],
                model_type="deepseek_v2",
                routed_scaling_factor=rsf,
                workspace=shared_ws,
                keep_reference_weights=False,
                device=dev,
            )
            stack.append(rt_l)
        torch.cuda.synchronize()

        res = bench_26layer_stack(
            stack,
            gate_weights,
            routed_scaling_factor=rsf,
            topk=6,
            token_counts=token_counts,
            use_cuda_graph_up_to=32,
        )
        latency_table[cfg_name] = {str(k): round(v, 4) for k, v in res.items()}
        row_str = " | ".join([f"T={t}:{res[t]:6.2f}ms" for t in (1, 8, 32, 1024, 4096)])
        print(f"  {cfg_name:24s} -> {row_str}")

        del stack
        torch.cuda.empty_cache()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "device": torch.cuda.get_device_name(dev),
        "layer1_numerical_parity": parity_report,
        "moe_26layers_latency_ms": latency_table,
    }
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved verification & latency report to {args.out_json}")


if __name__ == "__main__":
    main()
