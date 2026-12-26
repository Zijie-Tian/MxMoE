"""FP16-scale fake quantization and layer-streamed MoE-GPTQ calibration.

This module preserves the numerical protocol used by the PhaseMoE accuracy
experiments.  In particular, weight and activation scales are rounded through
FP16 before dequantization.  The standard MxMoE GPTQ implementation remains
unchanged and can continue to use its original scale semantics.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from mxmoe.quant.arch import (
    MoEArchAdapter,
    _patch_dynamic_cache_compat,
    capture_layer0_inputs,
    fuse_and_rotate_model,
    load_wikitext2,
    replay_layer_inplace,
)
from mxmoe.quant.fake_quant import FastFakeQuantMoEBlock
from mxmoe.quant.batched_gptq import prepare_hinv_batched


@torch.no_grad()
def fake_quant_act_fp16_scale(
    x: torch.Tensor,
    bits: int,
    gsize: int,
    clip_ratio: float = 1.0,
) -> torch.Tensor:
    """Symmetric activation fake quantization with FP16-rounded scales."""
    if bits >= 16 or x.numel() == 0:
        return x
    orig_shape = x.shape
    orig_dtype = x.dtype
    width = orig_shape[-1]
    group_size = width if gsize == -1 else gsize
    if width % group_size != 0:
        raise ValueError(f"Last dimension {width} is not divisible by group size {group_size}")

    qmax = float((1 << (bits - 1)) - 1)
    grouped = x.reshape(-1, group_size).float()
    amax = grouped.abs().amax(dim=-1, keepdim=True) * float(clip_ratio)
    scale = (amax / qmax).to(torch.float16).float()
    safe_scale = torch.where(scale == 0.0, torch.ones_like(scale), scale)
    codes = torch.where(
        scale == 0.0,
        torch.zeros_like(grouped),
        torch.clamp(torch.round(grouped / safe_scale), -qmax, qmax),
    )
    return (codes * scale).to(orig_dtype).reshape(orig_shape)


@torch.no_grad()
def gptq_fake_quant_sym_batched_fp16_scale(
    weights: torch.Tensor,
    hinv: torch.Tensor,
    dead_mask: Optional[torch.Tensor],
    w_bits: int,
    w_gsize: int,
    blocksize: int = 128,
) -> torch.Tensor:
    """Batched GPTQ with symmetric codes and FP16-rounded weight scales.

    Args:
        weights: Original weights in ``[experts, rows, columns]`` layout.
        hinv: Batched upper Cholesky factor used by GPTQ.
        dead_mask: Optional dead-column mask in ``[experts, columns]`` layout.
    """
    if weights.dim() != 3:
        raise ValueError(f"Expected 3D weights, got {tuple(weights.shape)}")
    _, _, columns = weights.shape
    if w_gsize not in (-1, blocksize):
        raise ValueError(f"This path supports gsize=-1 or blocksize={blocksize}, got {w_gsize}")

    orig_dtype = weights.dtype
    work = weights.float().clone()
    if dead_mask is not None and dead_mask.any():
        work = work.masked_fill(dead_mask.unsqueeze(1), 0.0)

    maxq = float((1 << w_bits) - 1)
    qmin = -float(1 << (w_bits - 1))
    qmax = float((1 << (w_bits - 1)) - 1)

    def symmetric_scale(x_3d: torch.Tensor) -> torch.Tensor:
        amax = x_3d.abs().amax(dim=-1)
        amax = torch.where(amax == 0.0, torch.ones_like(amax), amax)
        return (2.0 * amax / maxq).to(torch.float16).float()

    current_scale = symmetric_scale(work) if w_gsize == -1 else None
    quantized = torch.empty_like(work)

    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        block = work[:, :, i1:i2].clone()
        q_block = torch.empty_like(block)
        errors = torch.empty_like(block)
        hinv_block = hinv[:, i1:i2, i1:i2]

        if w_gsize != -1:
            current_scale = symmetric_scale(block)
        assert current_scale is not None
        safe_scale = torch.where(current_scale == 0.0, torch.ones_like(current_scale), current_scale)

        for i in range(count):
            column = block[:, :, i]
            diagonal = hinv_block[:, i, i].unsqueeze(1)
            codes = torch.clamp(torch.round(column / safe_scale), qmin, qmax)
            dequantized = codes * current_scale
            q_block[:, :, i] = dequantized
            error = (column - dequantized) / diagonal
            block[:, :, i:] -= error.unsqueeze(2) * hinv_block[:, i, i:].unsqueeze(1)
            errors[:, :, i] = error

        quantized[:, :, i1:i2] = q_block
        if i2 < columns:
            work[:, :, i2:] -= torch.bmm(errors, hinv[:, i1:i2, i2:])

    return quantized.to(orig_dtype)


@torch.no_grad()
def _capture_moe_inputs_and_routes(
    layer: nn.Module,
    adapter: MoEArchAdapter,
    calib_inps: torch.Tensor,
    calib_outs: torch.Tensor,
    layer_kwargs: dict,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ffn = adapter.get_ffn_module(layer)
    hidden_chunks: List[torch.Tensor] = []
    topk_chunks: List[torch.Tensor] = []

    def capture_hidden(_module, args):
        hidden_chunks.append(args[0].detach())

    def capture_gate(_module, _args, output):
        topk_chunks.append(adapter.parse_gate_output(output)[0])

    hidden_handle = ffn.register_forward_pre_hook(capture_hidden)
    gate_handle = ffn.gate.register_forward_hook(capture_gate)
    try:
        replay_layer_inplace(layer, calib_inps, calib_outs, layer_kwargs)
    finally:
        hidden_handle.remove()
        gate_handle.remove()

    hidden = torch.cat([chunk.reshape(-1, chunk.shape[-1]) for chunk in hidden_chunks], dim=0)
    topk_idx = torch.cat([chunk.reshape(-1, chunk.shape[-1]) for chunk in topk_chunks], dim=0)
    return hidden, topk_idx


@torch.no_grad()
def _collect_fp16_scale_hessians(
    hidden: torch.Tensor,
    topk_idx: torch.Tensor,
    experts: List[nn.Module],
    adapter: MoEArchAdapter,
    device: torch.device,
) -> Tuple[torch.Tensor, ...]:
    n_routed = adapter.n_routed
    hidden_size = adapter.hidden_size
    inter_size = adapter.moe_inter_size
    shared_size = int(round(inter_size * adapter.num_shared_units))

    flat_idx = topk_idx.reshape(-1)
    topk = topk_idx.shape[-1]
    order = torch.argsort(flat_idx)
    sorted_expert = flat_idx[order]
    sorted_token = order // topk
    counts = torch.bincount(sorted_expert, minlength=n_routed).cpu().tolist()
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)

    h_input = torch.zeros((n_routed, hidden_size, hidden_size), dtype=torch.float32, device=device)
    h_down = torch.zeros((n_routed, inter_size, inter_size), dtype=torch.float32, device=device)
    n_samples = torch.tensor(counts, dtype=torch.int64, device=device)

    for expert_idx in range(n_routed):
        start, end = offsets[expert_idx], offsets[expert_idx + 1]
        count = end - start
        if count == 0:
            continue
        scale = 2.0 / float(count)
        expert = experts[expert_idx]
        routed_input = hidden[sorted_token[start:end]]
        routed_float = routed_input.float()
        h_input[expert_idx].addmm_(routed_float.T, routed_float, beta=1.0, alpha=scale)
        intermediate = F.silu(F.linear(routed_input, expert.gate_proj.weight.data)) * F.linear(
            routed_input, expert.up_proj.weight.data
        )
        intermediate_float = intermediate.float()
        h_down[expert_idx].addmm_(intermediate_float.T, intermediate_float, beta=1.0, alpha=scale)

    hinv_input, dead_input = prepare_hinv_batched(h_input, n_samples, percdamp=0.01)
    hinv_down, dead_down = prepare_hinv_batched(h_down, n_samples, percdamp=0.01)

    shared = experts[n_routed]
    shared_count = hidden.shape[0]
    h_shared_input = torch.zeros((1, hidden_size, hidden_size), dtype=torch.float32, device=device)
    hidden_float = hidden.float()
    h_shared_input[0].addmm_(hidden_float.T, hidden_float, beta=1.0, alpha=2.0 / float(shared_count))
    shared_intermediate = F.silu(F.linear(hidden, shared.gate_proj.weight.data)) * F.linear(
        hidden, shared.up_proj.weight.data
    )
    shared_float = shared_intermediate.float()
    h_shared_down = torch.zeros((1, shared_size, shared_size), dtype=torch.float32, device=device)
    h_shared_down[0].addmm_(shared_float.T, shared_float, beta=1.0, alpha=2.0 / float(shared_count))
    shared_nsamples = torch.tensor([shared_count], dtype=torch.int64, device=device)
    hinv_shared_input, dead_shared_input = prepare_hinv_batched(
        h_shared_input, shared_nsamples, percdamp=0.01
    )
    hinv_shared_down, dead_shared_down = prepare_hinv_batched(
        h_shared_down, shared_nsamples, percdamp=0.01
    )
    return (
        hinv_input,
        dead_input,
        hinv_down,
        dead_down,
        hinv_shared_input,
        dead_shared_input,
        hinv_shared_down,
        dead_shared_down,
    )


@torch.no_grad()
def _install_fp16_scale_weight_banks(
    block: FastFakeQuantMoEBlock,
    experts: List[nn.Module],
    adapter: MoEArchAdapter,
    statistics: Tuple[torch.Tensor, ...],
) -> None:
    n_routed = adapter.n_routed
    hinv_in, dead_in, hinv_down, dead_down, hinv_sh_in, dead_sh_in, hinv_sh_down, dead_sh_down = statistics

    routed_gate_up = torch.stack(
        [torch.cat([experts[e].gate_proj.weight.data, experts[e].up_proj.weight.data], dim=0) for e in range(n_routed)],
        dim=0,
    )
    routed_down = torch.stack([experts[e].down_proj.weight.data for e in range(n_routed)], dim=0)
    shared = experts[n_routed]
    shared_gate_up = torch.cat([shared.gate_proj.weight.data, shared.up_proj.weight.data], dim=0)
    shared_down = shared.down_proj.weight.data

    block.add_weight_bank(
        "bf16", routed_gate_up, routed_down, shared_gate_up, shared_down, a_gsize=-1, on_cpu=True
    )
    for bank_name, w_bits, w_gsize in (
        ("w8_gm1", 8, -1),
        ("w4_gm1", 4, -1),
        ("w4_g128", 4, 128),
    ):
        q_gate_up = gptq_fake_quant_sym_batched_fp16_scale(
            routed_gate_up, hinv_in, dead_in, w_bits=w_bits, w_gsize=w_gsize
        )
        q_down = gptq_fake_quant_sym_batched_fp16_scale(
            routed_down, hinv_down, dead_down, w_bits=w_bits, w_gsize=w_gsize
        )
        q_shared_gate_up = gptq_fake_quant_sym_batched_fp16_scale(
            shared_gate_up.unsqueeze(0), hinv_sh_in, dead_sh_in, w_bits=w_bits, w_gsize=w_gsize
        )[0]
        q_shared_down = gptq_fake_quant_sym_batched_fp16_scale(
            shared_down.unsqueeze(0), hinv_sh_down, dead_sh_down, w_bits=w_bits, w_gsize=w_gsize
        )[0]
        block.add_weight_bank(
            bank_name,
            q_gate_up,
            q_down,
            q_shared_gate_up,
            q_shared_down,
            a_gsize=w_gsize,
            on_cpu=True,
        )


@torch.no_grad()
def build_fp16_scale_fakequant_model(
    model_path: str,
    num_calib_samples: int,
    calib_seqlen: int,
    device: torch.device,
    *,
    model_id: str = "ds2",
    cache_dir: Optional[Path] = None,
    seed: int = 42,
    max_position_embeddings: int = 8192,
    activation_clip_ratio: float = 0.95,
) -> Tuple[nn.Module, Any, List[FastFakeQuantMoEBlock]]:
    """Build the fake-quantized multi-bank model used by accuracy evaluation."""
    _patch_dynamic_cache_compat()
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config.max_position_embeddings = max(int(max_position_embeddings), int(calib_seqlen))
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cpu",
    )
    model.eval()
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    adapter = MoEArchAdapter(model.config)
    if adapter.model_type != "deepseek_v2" or not adapter.has_shared_module:
        raise ValueError("FP16-scale multi-bank calibration currently supports DeepSeek-V2 with shared experts")

    start = time.time()
    fuse_and_rotate_model(model, adapter, seed=seed, device=device)
    print(f"[Init] Rotated {model_id} on {device} in {time.time() - start:.1f}s", flush=True)

    trainloader, _ = load_wikitext2(
        tokenizer,
        model_id=model_id,
        nsamples=num_calib_samples,
        seed=seed,
        seqlen=calib_seqlen,
        cache_dir=cache_dir,
        test_only=False,
    )
    calib_inps, layer_kwargs = capture_layer0_inputs(model, [tokens.to(device) for tokens in trainloader], device)
    calib_outs = torch.empty_like(calib_inps)
    shared_size = int(round(adapter.moe_inter_size * adapter.num_shared_units))
    blocks: List[FastFakeQuantMoEBlock] = []

    print(
        "[Calib] Running layer-streamed FP16-scale GPTQ for W8(g=-1), W4(g=-1), and W4(g=128)...",
        flush=True,
    )
    calibration_start = time.time()
    for layer_idx in range(adapter.num_layers):
        layer = model.model.layers[layer_idx]
        if adapter.is_dense_layer(layer_idx):
            replay_layer_inplace(layer, calib_inps, calib_outs, layer_kwargs)
            calib_inps, calib_outs = calib_outs, calib_inps
            continue

        hidden, topk_idx = _capture_moe_inputs_and_routes(
            layer, adapter, calib_inps, calib_outs, layer_kwargs
        )
        calib_inps, calib_outs = calib_outs, calib_inps
        experts = adapter.get_layer_experts(model, layer_idx)
        statistics = _collect_fp16_scale_hessians(hidden, topk_idx, experts, adapter, device)

        ffn = adapter.get_ffn_module(layer)
        block = FastFakeQuantMoEBlock(
            ffn.gate,
            adapter.n_routed,
            adapter.moe_inter_size,
            shared_size,
            a4_clip_ratio=activation_clip_ratio,
            activation_fn=fake_quant_act_fp16_scale,
        )
        _install_fp16_scale_weight_banks(block, experts, adapter, statistics)
        if hasattr(layer, "mlp"):
            layer.mlp = block
        elif hasattr(layer, "block_sparse_moe"):
            layer.block_sparse_moe = block
        else:
            raise TypeError(f"Unsupported MoE layer type: {type(layer).__name__}")
        blocks.append(block)
        del hidden, topk_idx, experts, statistics, ffn

    del calib_inps, calib_outs
    torch.cuda.empty_cache()
    print(
        f"[Calib] Converted {len(blocks)} MoE layers to FP16-scale fake quantization "
        f"in {time.time() - calibration_start:.1f}s",
        flush=True,
    )
    return model, tokenizer, blocks


__all__ = [
    "build_fp16_scale_fakequant_model",
    "fake_quant_act_fp16_scale",
    "gptq_fake_quant_sym_batched_fp16_scale",
]
