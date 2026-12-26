"""DeepSeek-V2 expert weight banks and layer-wise fake quantization.

The block uses BF16 matrix multiplies. Packed weights and CUDA inference live
in mxmoe.runtime. Activation precision can change without replacing weights.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .arch import MoEArchAdapter, _StopBeforeFFN, capture_layer0_inputs
from .batched_gptq import calibrate_moe_layer_gptq, fake_quant_act
from .gptaq import calibrate_moe_layer_gptaq

RawLayerBank = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@torch.no_grad()
def fake_quant_act_sym(x: torch.Tensor, bits: int, gsize: int, clip_ratio: float = 1.0) -> torch.Tensor:
    if bits >= 16 or x.numel() == 0:
        return x
    if clip_ratio == 1.0:
        return fake_quant_act(x, a_bits=bits, a_gsize=gsize, a_sym=True)
    orig_shape = x.shape
    orig_dtype = x.dtype
    K = orig_shape[-1]
    gs = K if gsize == -1 else gsize
    qmax = float((1 << (bits - 1)) - 1)
    xr = x.reshape(-1, gs).float()
    gmax = xr.abs().amax(dim=-1, keepdim=True) * clip_ratio
    scale = gmax / qmax
    safe_s = torch.where(scale == 0.0, torch.ones_like(scale), scale)
    q = torch.where(scale == 0.0, torch.zeros_like(xr), torch.clamp(torch.round(xr / safe_s), -qmax, qmax))
    return (q * scale).to(orig_dtype).reshape(orig_shape)


@torch.no_grad()
def rtn_fake_quant_sym_any(W: torch.Tensor, w_bits: int, w_gsize: int) -> torch.Tensor:
    orig_dtype = W.dtype
    orig_shape = W.shape
    K = orig_shape[-1]
    gs = K if w_gsize == -1 else w_gsize
    qmax = float((1 << (w_bits - 1)) - 1)
    xr = W.float().reshape(-1, gs)
    amax = xr.abs().amax(dim=-1, keepdim=True)
    scale = amax / qmax
    safe_s = torch.where(scale == 0.0, torch.ones_like(scale), scale)
    q = torch.where(scale == 0.0, torch.zeros_like(xr), torch.clamp(torch.round(xr / safe_s), -qmax, qmax))
    return (q * scale).reshape(orig_shape).to(orig_dtype)


class FastFakeQuantMoEBlock(nn.Module):
    """Fast `torch._grouped_mm` fake-quantized MoE FFN supporting instant Prefill -> Decode switching."""

    def __init__(
        self,
        gate_module: nn.Module,
        num_experts: int,
        moe_inter_size: int,
        shared_inter_size: int,
        a4_clip_ratio: float = 1.0,
        *,
        single_token_bmm: bool = False,
        activation_fn: Callable = fake_quant_act_sym,
    ):
        super().__init__()
        self.gate = gate_module
        self.single_token_bmm = single_token_bmm
        self.activation_fn = activation_fn
        self.num_experts = int(num_experts)
        self.N = int(moe_inter_size)
        self.N_sh = int(shared_inter_size)

        self.weight_banks: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
        self.active_w_bank: str = "bf16"
        self.active_a_bits: int = 16
        self.a4_clip_ratio: float = float(a4_clip_ratio)

    def add_weight_bank(
        self,
        bank_name: str,
        W_gu: torch.Tensor,
        W_dn: torch.Tensor,
        sh_gu: torch.Tensor,
        sh_dn: torch.Tensor,
        a_gsize: int,
        on_cpu: bool = True,
    ) -> None:
        dev = torch.device("cpu") if on_cpu else W_gu.device
        self.weight_banks[bank_name] = (
            W_gu.to(dtype=torch.bfloat16).transpose(1, 2).contiguous().to(device=dev),
            W_dn.to(dtype=torch.bfloat16).transpose(1, 2).contiguous().to(device=dev),
            sh_gu.to(dtype=torch.bfloat16).contiguous().to(device=dev),
            sh_dn.to(dtype=torch.bfloat16).contiguous().to(device=dev),
            int(a_gsize),
        )

    def move_bank(self, name: str, device: torch.device) -> None:
        *tensors, group_size = self.weight_banks[name]
        if tensors[0].device != device:
            self.weight_banks[name] = (
                *(w.to(device, non_blocking=device.type == "cuda") for w in tensors),
                group_size,
            )

    def route(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.gate(hidden.unsqueeze(0))[0].reshape(hidden.shape[0], -1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        topk_idx, topk_weight, _ = self.gate(hidden_states)
        K = orig_shape[-1]
        x = hidden_states.reshape(-1, K)
        T = x.shape[0]
        topk = topk_idx.shape[-1]

        W_gu_t, W_dn_t, sh_gu, sh_dn, a_gs = self.weight_banks[self.active_w_bank]
        a_bits = self.active_a_bits
        clip = self.a4_clip_ratio if a_bits == 4 else 1.0

        if T == 1 and self.single_token_bmm:
            ids = topk_idx[0]
            x_in = self.activation_fn(x, bits=a_bits, gsize=a_gs, clip_ratio=clip) if a_bits < 16 else x
            w1 = torch.index_select(W_gu_t, 0, ids)
            gu_out = torch.bmm(x_in.expand(topk, 1, K), w1)
            h_act = F.silu(gu_out[..., : self.N]) * gu_out[..., self.N :]
            if a_bits < 16:
                h_act = self.activation_fn(h_act, bits=a_bits, gsize=a_gs, clip_ratio=clip)
            w2 = torch.index_select(W_dn_t, 0, ids)
            d_out = torch.bmm(h_act, w2).squeeze(1)
            y = (d_out.float() * topk_weight[0].unsqueeze(-1)).sum(dim=0, keepdim=True).to(x.dtype)
            x_sh = x_in
        else:
            flat_ids = topk_idx.reshape(-1)
            order = torch.argsort(flat_ids)
            sorted_exp = flat_ids[order]
            sorted_tok = order // topk
            counts = torch.bincount(sorted_exp, minlength=self.num_experts).to(torch.int32)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

            x_perm = x[sorted_tok]
            if a_bits < 16:
                x_perm = self.activation_fn(x_perm, bits=a_bits, gsize=a_gs, clip_ratio=clip)
            gu_out = torch._grouped_mm(x_perm, W_gu_t, offs=offs)
            h_perm = F.silu(gu_out[:, : self.N]) * gu_out[:, self.N :]
            if a_bits < 16:
                h_perm = self.activation_fn(h_perm, bits=a_bits, gsize=a_gs, clip_ratio=clip)
            d_out = torch._grouped_mm(h_perm, W_dn_t, offs=offs)

            unsorted = torch.empty_like(d_out)
            unsorted[order] = d_out
            y = (unsorted.view(T, topk, K).float() * topk_weight.unsqueeze(-1)).sum(dim=1).to(x.dtype)
            x_sh = self.activation_fn(x, bits=a_bits, gsize=a_gs, clip_ratio=clip) if a_bits < 16 else x

        gu_sh = F.linear(x_sh, sh_gu)
        h_sh = F.silu(gu_sh[:, : self.N_sh]) * gu_sh[:, self.N_sh :]
        if a_bits < 16:
            h_sh = self.activation_fn(h_sh, bits=a_bits, gsize=a_gs, clip_ratio=clip)
        y = y + F.linear(h_sh, sh_dn)

        return y.reshape(orig_shape)


def set_all_moe_mode(moe_blocks: List[FastFakeQuantMoEBlock], w_bank: str, a_bits: int) -> None:
    for blk in moe_blocks:
        blk.active_w_bank = w_bank
        blk.active_a_bits = a_bits


def move_bank_to_device(moe_blocks: list[FastFakeQuantMoEBlock], bank_name: str, device: torch.device) -> None:
    for block in moe_blocks:
        block.move_bank(bank_name, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def activate_needed_banks_on_gpu(
    moe_blocks: list[FastFakeQuantMoEBlock],
    needed_banks: tuple[str, ...],
    device: torch.device,
) -> None:
    for block in moe_blocks:
        for name in block.weight_banks.keys() - set(needed_banks):
            block.move_bank(name, torch.device("cpu"))
    torch.cuda.empty_cache()
    for name in needed_banks:
        move_bank_to_device(moe_blocks, name, device)


@torch.no_grad()
def replace_expert_blocks(
    model: nn.Module,
    adapter: MoEArchAdapter,
    *,
    a4_clip_ratio: float = 1.0,
    single_token_bmm: bool = False,
) -> tuple[dict[int, FastFakeQuantMoEBlock], dict[int, RawLayerBank]]:
    """Save rotated master weights on CPU, preserving the router on each layer."""
    if adapter.model_type != "deepseek_v2" or not adapter.has_shared_module:
        raise ValueError("The grouped fake-quant block requires DeepSeek-V2 with shared experts")
    blocks, masters = {}, {}
    n = adapter.n_routed
    for index, layer in enumerate(model.model.layers):
        if adapter.is_dense_layer(index):
            continue
        experts = adapter.get_layer_experts(model, index)
        shared = experts[n]
        masters[index] = (
            torch.stack([torch.cat((e.gate_proj.weight, e.up_proj.weight)) for e in experts[:n]]).cpu(),
            torch.stack([e.down_proj.weight for e in experts[:n]]).cpu(),
            torch.cat((shared.gate_proj.weight, shared.up_proj.weight)).cpu(),
            shared.down_proj.weight.detach().cpu(),
        )
        layer.mlp = FastFakeQuantMoEBlock(
            layer.mlp.gate, n, adapter.moe_inter_size, shared.gate_proj.out_features,
            a4_clip_ratio=a4_clip_ratio, single_token_bmm=single_token_bmm,
        )
        blocks[index] = layer.mlp
    torch.cuda.empty_cache()
    return blocks, masters


@dataclass(frozen=True)
class BankSpec:
    name: str
    weight_bits: int
    group_size: int
    calibration_bits: int


def _replay(
    layer: nn.Module,
    states: torch.Tensor,
    kwargs: dict,
    device: torch.device,
    *,
    capture: FastFakeQuantMoEBlock | None = None,
    advance: bool = True,
) -> torch.Tensor | None:
    """Capture inputs in original token order, before routing can differ between streams."""
    hidden = None
    hook = None
    if capture is not None:
        hidden = torch.empty_like(states, device=device)
        captured = 0

        def save_input(_module, args):
            nonlocal captured
            if captured != i:
                raise RuntimeError("Expected one MoE call per calibration sequence")
            hidden[i].copy_(args[0].squeeze(0))
            captured += 1
            if not advance:
                raise _StopBeforeFFN

        hook = capture.register_forward_pre_hook(save_input)
    try:
        for i in range(len(states)):
            x = states[i].to(device, non_blocking=True).unsqueeze(0)
            try:
                out = layer(x, **kwargs)
            except _StopBeforeFFN:
                if advance:
                    raise
                continue
            if not advance:
                raise RuntimeError("Layer did not reach the expected expert block")
            h = out[0] if isinstance(out, tuple) else out
            states[i].copy_(h.squeeze(0), non_blocking=True)
    finally:
        if hook is not None:
            hook.remove()
    if capture is not None and captured != len(states):
        raise RuntimeError("Missing MoE input during calibration replay")
    if states.is_cpu and device.type == "cuda":
        torch.cuda.synchronize(device)
    return hidden.flatten(0, 1) if hidden is not None else None


@torch.no_grad()
def install_weight_banks(
    model: nn.Module,
    blocks: dict[int, FastFakeQuantMoEBlock],
    masters: dict[int, RawLayerBank],
    specs: list[BankSpec],
    device: torch.device,
    *,
    method: str,
    trainloader: list[torch.Tensor] | None = None,
    propagate_gptq: bool = False,
    offload: bool = True,
    release_masters: bool = False,
    mini_batch: int = 8,
    percdamp: float = 0.01,
    gptaq_alpha: float = 0.25,
    actorder: bool = False,
) -> None:
    """Replace evaluation banks without modifying any original weight tensor.

    A one-pass caller may set release_masters to drop each processed layer
    from the supplied CPU dictionary. Repeated PPL sweeps retain it by default.

    LongBench GPTQ calibrates all banks on one BF16 stream. Sequential GPTQ
    (PPL) instead propagates the quantized outputs of each bank. GPTAQ needs
    both the original stream and a separate quantized stream for each bank.
    """
    if method not in {"gptq", "gptaq", "rtn"}:
        raise ValueError(f"Unknown quantization method {method!r}")
    if not specs or len({s.name for s in specs}) != len(specs) or any(s.name == "_reference" for s in specs):
        raise ValueError("Expected unique bank names, excluding the reserved name _reference")
    quantized = [s for s in specs if s.weight_bits < 16]
    calibrate = bool(quantized) and method != "rtn"
    if calibrate and not trainloader:
        raise ValueError("At least one calibration sequence is required")
    for block in blocks.values():
        block.weight_banks.clear()
    torch.cuda.empty_cache()

    reference = None
    streams = {}
    if calibrate:
        inputs, layer_kwargs = capture_layer0_inputs(model, [t.to(device) for t in trainloader], device)
        kwargs = {k: v for k, v in layer_kwargs.items() if v is not None}
        batch_tokens = mini_batch * inputs.shape[1]
        if method == "gptaq":
            reference = torch.empty_like(inputs, device="cpu", pin_memory=device.type == "cuda")
            reference.copy_(inputs)
            streams = {s.name: reference.clone() if offload else inputs.clone() for s in quantized}
        elif propagate_gptq:
            streams = {s.name: inputs.clone() for s in quantized}
        else:
            reference = inputs
        del inputs

    diverged = False
    for index, layer in enumerate(model.model.layers):
        if index not in blocks:
            if calibrate:
                if reference is not None:
                    _replay(layer, reference, kwargs, device)
                for state in streams.values():
                    if reference is None or diverged:
                        _replay(layer, state, kwargs, device)
                    else:
                        state.copy_(reference)
            continue

        start = time.monotonic()
        block = blocks[index]
        weights = tuple(w.to(device) for w in masters[index])
        for spec in specs:
            if spec.weight_bits == 16:
                block.add_weight_bank(spec.name, *weights, a_gsize=-1, on_cpu=offload)
            elif method == "rtn":
                rounded = (rtn_fake_quant_sym_any(w, spec.weight_bits, spec.group_size) for w in weights)
                block.add_weight_bank(spec.name, *rounded, a_gsize=spec.group_size, on_cpu=offload)

        if calibrate:
            u_fp = None
            if reference is not None:
                block.add_weight_bank("_reference", *weights, a_gsize=-1, on_cpu=False)
                block.active_w_bank, block.active_a_bits = "_reference", 16
                try:
                    u_fp = _replay(layer, reference, kwargs, device, capture=block)
                finally:
                    del block.weight_banks["_reference"]

            for spec in quantized:
                state = streams.get(spec.name)
                if state is None or (u_fp is not None and not diverged):
                    u_q = u_fp
                else:
                    u_q = _replay(layer, state, kwargs, device, capture=block, advance=False)
                options = dict(
                    gate_fn=block.route, W_gu_bf16=weights[0], W_dn_bf16=weights[1],
                    sh_gu_bf16=weights[2], sh_dn_bf16=weights[3],
                    w_bits=spec.weight_bits, w_gsize=spec.group_size, w_sym=True,
                    a_bits_calib=spec.calibration_bits, a_gsize_calib=spec.group_size,
                    a_clip_ratio=block.a4_clip_ratio if spec.calibration_bits == 4 else 1.0,
                    percdamp=percdamp, mini_batch_tokens=batch_tokens,
                )
                if method == "gptaq":
                    result = calibrate_moe_layer_gptaq(
                        u_fp=u_fp, u_q=u_q, alpha=gptaq_alpha, actorder=actorder, **options
                    )
                else:
                    result = calibrate_moe_layer_gptq(u_in=u_q, **options)
                del options, u_q
                block.add_weight_bank(spec.name, *result, a_gsize=spec.group_size, on_cpu=False)
                del result
                if state is not None:
                    block.active_w_bank, block.active_a_bits = spec.name, spec.calibration_bits
                    _replay(layer, state, kwargs, device)
                if offload:
                    block.move_bank(spec.name, torch.device("cpu"))
            del u_fp
            diverged = True
            print(f"  [{method.upper()} Layer {index:02d}/{len(model.model.layers)-1}] "
                  f"calibrated in {time.monotonic() - start:.1f}s", flush=True)

        del weights
        if release_masters:
            del masters[index]
        block.active_w_bank = specs[0].name
        block.active_a_bits = specs[0].calibration_bits
