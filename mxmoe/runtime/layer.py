from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import (
    SCHEME_FP16,
    SCHEME_SPECS,
    fake_quant_act_ref,
    load_mxmoe_runtime_ext,
    packed_weight_and_scale_shapes,
    qcfg_dict_to_scheme_id,
    qcfg_str_to_scheme_id,
    quantize_and_pack_weight,
)


def _compute_wxa16_max_bits(scheme_ids: Sequence[int]) -> int:
    """Return max weight bits (2, 4, or 8) if ALL experts in projection use WxA16, else 0."""
    if not scheme_ids:
        return 0
    max_w = 0
    for sid in scheme_ids:
        w_bits, a_bits, _, _ = SCHEME_SPECS[int(sid)]
        if a_bits != 16 or w_bits >= 16:
            return 0
        if w_bits > max_w:
            max_w = w_bits
    return max_w if max_w in (2, 4, 8) else 0


class MxMoEWorkspace:
    """Pre-allocated, CUDA-Graph-safe GPU workspace for an MxMoE layer (or shared across layers)."""

    def __init__(
        self,
        max_tokens: int,
        num_experts: int,
        topk: int,
        hidden_size: int,
        moe_inter_size: int,
        shared_inter_size: int,
        has_shared: bool,
        device: torch.device,
    ):
        self.max_tokens = 0
        self.num_experts = int(num_experts)
        self.topk = int(topk)
        self.hidden_size = int(hidden_size)
        self.moe_inter_size = int(moe_inter_size)
        self.shared_inter_size = int(shared_inter_size)
        self.has_shared = bool(has_shared)
        self.device = device
        self.ensure_capacity(max_tokens)

    def ensure_capacity(self, num_tokens: int) -> None:
        if num_tokens <= self.max_tokens:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Cannot grow MxMoEWorkspace during CUDA Graph capture "
                f"(needed {num_tokens} > allocated {self.max_tokens}); pre-allocate max_tokens before capture!"
            )

        T = max(int(num_tokens), 1)
        E = self.num_experts
        E_tot = E + (1 if self.has_shared else 0)
        K = self.hidden_size
        N = self.moe_inter_size
        N_sh = self.shared_inter_size if self.has_shared else N
        R = T * self.topk
        R_tot = R + (T if self.has_shared else 0)

        i32 = dict(dtype=torch.int32, device=self.device)
        i64 = dict(dtype=torch.int64, device=self.device)
        f16 = dict(dtype=torch.float16, device=self.device)

        self.expert_counts = torch.empty((E,), **i32)
        self.pair_local_offset = torch.empty((max(R, 1),), **i32)
        self.expert_offsets = torch.empty((E_tot + 1,), **i32)
        self.sorted_token_ids = torch.empty((max(R_tot, 1),), **i32)
        self.sorted_expert_ids = torch.empty((max(R_tot, 1),), **i32)
        self.token_topk_slots = torch.empty((max(R, 1),), **i32)

        self.act1_routed = torch.empty((max(R, 1), K), **f16)
        self.scale1_routed = torch.empty((max(R, 1) * (K // 128),), **f16)
        self.act1_shared = torch.empty((T if self.has_shared else 1, K), **f16)
        self.scale1_shared = torch.empty(((T if self.has_shared else 1) * (K // 128),), **f16)

        self.gu_out_routed = torch.empty((max(R, 1), 2 * N), **f16)
        self.gu_out_shared = torch.empty((T if self.has_shared else 1, 2 * N_sh), **f16)

        self.act2_routed = torch.empty((max(R, 1), N), **f16)
        self.scale2_routed = torch.empty((max(R, 1) * (N // 128),), **f16)
        self.act2_shared = torch.empty((T if self.has_shared else 1, N_sh), **f16)
        self.scale2_shared = torch.empty(((T if self.has_shared else 1) * (N_sh // 128),), **f16)

        self.down_out_routed = torch.empty((max(R, 1), K), **f16)
        self.down_out_shared = torch.empty((T if self.has_shared else 1, K), **f16)

        self.meta_ptrs = torch.empty((5 * E_tot,), **i64)
        self.meta_ints = torch.empty((5 * E_tot + 4,), **i32)
        self.final_out = torch.empty((T, K), **f16)
        self.final_out_bf16 = torch.empty((T, K), dtype=torch.bfloat16, device=self.device)

        self.max_tokens = T


class MxMoERuntimeLayer(nn.Module):
    """GPU-resident MxMoE Horizontally-Fused Group-GEMM MoE Layer.

    Supports heterogeneous per-expert and per-projection (`gate_up` vs `down`)
    quantization schemes across all 8 MxMoE precision formats, horizontally-fused
    shared experts, and zero-host-sync CUDA Graph capture & replay.
    """

    def __init__(
        self,
        num_experts: int,
        topk: int,
        hidden_size: int,
        moe_inter_size: int,
        routed_scaling_factor: float = 1.0,
        shared_inter_size: int = 0,
        has_shared: bool = False,
        max_workspace_tokens: int = 4096,
        workspace: Optional[MxMoEWorkspace] = None,
        keep_reference_weights: bool = False,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        self.ext = load_mxmoe_runtime_ext()
        self.num_experts = int(num_experts)
        self.topk = int(topk)
        self.hidden_size = int(hidden_size)
        self.moe_inter_size = int(moe_inter_size)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.has_shared = bool(has_shared)
        self.shared_inter_size = int(shared_inter_size) if has_shared else 0
        self.keep_reference_weights = bool(keep_reference_weights)
        self.dev = torch.device(device)

        assert self.hidden_size % 128 == 0
        assert self.moe_inter_size % 128 == 0
        if self.has_shared:
            assert self.shared_inter_size > 0 and self.shared_inter_size % 128 == 0

        self.packed_gu_weights: List[torch.Tensor] = []
        self.packed_gu_scales: List[torch.Tensor] = []
        self.packed_down_weights: List[torch.Tensor] = []
        self.packed_down_scales: List[torch.Tensor] = []

        self.ref_gu_weights: List[torch.Tensor] = []
        self.ref_down_weights: List[torch.Tensor] = []

        self.gu_scheme_ids: List[int] = []
        self.down_scheme_ids: List[int] = []
        self.gu_wxa16_max_bits: int = 0
        self.down_wxa16_max_bits: int = 0

        self.register_buffer("b_ptrs_gu", torch.empty(0, dtype=torch.int64, device=self.dev), persistent=False)
        self.register_buffer("scale_b_ptrs_gu", torch.empty(0, dtype=torch.int64, device=self.dev), persistent=False)
        self.register_buffer("schemes_gu", torch.empty(0, dtype=torch.int32, device=self.dev), persistent=False)
        self.register_buffer("b_ptrs_down", torch.empty(0, dtype=torch.int64, device=self.dev), persistent=False)
        self.register_buffer("scale_b_ptrs_down", torch.empty(0, dtype=torch.int64, device=self.dev), persistent=False)
        self.register_buffer("schemes_down", torch.empty(0, dtype=torch.int32, device=self.dev), persistent=False)

        if workspace is not None:
            self.workspace = workspace
        else:
            self.workspace = MxMoEWorkspace(
                max_tokens=max_workspace_tokens,
                num_experts=self.num_experts,
                topk=self.topk,
                hidden_size=self.hidden_size,
                moe_inter_size=self.moe_inter_size,
                shared_inter_size=self.shared_inter_size,
                has_shared=self.has_shared,
                device=self.dev,
            )

    @torch.no_grad()
    def pack_and_load_experts(
        self,
        gate_weights: Sequence[torch.Tensor],
        up_weights: Sequence[torch.Tensor],
        down_weights: Sequence[torch.Tensor],
        gu_schemes: Sequence[int | str | dict],
        down_schemes: Sequence[int | str | dict],
        shared_gate: Optional[torch.Tensor] = None,
        shared_up: Optional[torch.Tensor] = None,
        shared_down: Optional[torch.Tensor] = None,
        shared_gu_scheme: Optional[int | str | dict] = None,
        shared_down_scheme: Optional[int | str | dict] = None,
        hinvs_gu: Optional[Sequence[Optional[torch.Tensor]]] = None,
        dead_gu: Optional[Sequence[Optional[torch.Tensor]]] = None,
        hinvs_down: Optional[Sequence[Optional[torch.Tensor]]] = None,
        dead_down: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> None:
        def _to_id(s) -> int:
            if isinstance(s, int):
                return s
            if isinstance(s, str):
                return qcfg_str_to_scheme_id(s)
            if isinstance(s, dict):
                return qcfg_dict_to_scheme_id(s)
            raise TypeError(f"Unsupported scheme spec: {s!r}")

        assert len(gate_weights) == self.num_experts
        assert len(up_weights) == self.num_experts
        assert len(down_weights) == self.num_experts

        self.packed_gu_weights.clear()
        self.packed_gu_scales.clear()
        self.packed_down_weights.clear()
        self.packed_down_scales.clear()
        self.ref_gu_weights.clear()
        self.ref_down_weights.clear()
        self.gu_scheme_ids.clear()
        self.down_scheme_ids.clear()

        E_tot = self.num_experts + (1 if self.has_shared else 0)
        for e in range(E_tot):
            is_sh = self.has_shared and (e == self.num_experts)
            if not is_sh:
                g_w = gate_weights[e].to(device=self.dev)
                u_w = up_weights[e].to(device=self.dev)
                d_w = down_weights[e].to(device=self.dev)
                s_gu = _to_id(gu_schemes[e])
                s_dn = _to_id(down_schemes[e])
            else:
                assert shared_gate is not None and shared_up is not None and shared_down is not None
                g_w = shared_gate.to(device=self.dev)
                u_w = shared_up.to(device=self.dev)
                d_w = shared_down.to(device=self.dev)
                s_gu = _to_id(shared_gu_scheme if shared_gu_scheme is not None else SCHEME_FP16)
                s_dn = _to_id(shared_down_scheme if shared_down_scheme is not None else SCHEME_FP16)

            gu_w = torch.cat([g_w, u_w], dim=0)
            h_gu = hinvs_gu[e].to(self.dev) if (hinvs_gu is not None and hinvs_gu[e] is not None) else None
            m_gu = dead_gu[e].to(self.dev) if (dead_gu is not None and dead_gu[e] is not None) else None
            h_dn = hinvs_down[e].to(self.dev) if (hinvs_down is not None and hinvs_down[e] is not None) else None
            m_dn = dead_down[e].to(self.dev) if (dead_down is not None and dead_down[e] is not None) else None

            pb_gu, sb_gu, fq_gu = quantize_and_pack_weight(gu_w, s_gu, Hinv=h_gu, dead_mask=m_gu)
            pb_dn, sb_dn, fq_dn = quantize_and_pack_weight(d_w, s_dn, Hinv=h_dn, dead_mask=m_dn)

            self.packed_gu_weights.append(pb_gu)
            self.packed_gu_scales.append(sb_gu)
            self.packed_down_weights.append(pb_dn)
            self.packed_down_scales.append(sb_dn)
            self.gu_scheme_ids.append(s_gu)
            self.down_scheme_ids.append(s_dn)

            if self.keep_reference_weights:
                self.ref_gu_weights.append(fq_gu)
                self.ref_down_weights.append(fq_dn)

        self._refresh_device_pointer_tables()

    @torch.no_grad()
    def load_prepacked_experts(
        self,
        packed_gu_weights: Sequence[torch.Tensor],
        packed_gu_scales: Sequence[Optional[torch.Tensor]],
        packed_down_weights: Sequence[torch.Tensor],
        packed_down_scales: Sequence[Optional[torch.Tensor]],
        gu_schemes: Sequence[int | str | dict],
        down_schemes: Sequence[int | str | dict],
    ) -> None:
        """Directly load pre-packed MxMoE hardware weights & scales (e.g. from `.safetensors`)
        without any runtime quantization or temporary unpacked FP16/BF16 allocations.
        """
        def _to_id(s) -> int:
            if isinstance(s, int):
                return s
            if isinstance(s, str):
                return qcfg_str_to_scheme_id(s)
            if isinstance(s, dict):
                return qcfg_dict_to_scheme_id(s)
            raise TypeError(f"Unsupported scheme spec: {s!r}")

        E_tot = self.num_experts + (1 if self.has_shared else 0)
        assert len(packed_gu_weights) == E_tot, f"Expected {E_tot} gu weights, got {len(packed_gu_weights)}"
        assert len(packed_gu_scales) == E_tot, f"Expected {E_tot} gu scales, got {len(packed_gu_scales)}"
        assert len(packed_down_weights) == E_tot, f"Expected {E_tot} down weights, got {len(packed_down_weights)}"
        assert len(packed_down_scales) == E_tot, f"Expected {E_tot} down scales, got {len(packed_down_scales)}"
        assert len(gu_schemes) == E_tot, f"Expected {E_tot} gu schemes, got {len(gu_schemes)}"
        assert len(down_schemes) == E_tot, f"Expected {E_tot} down schemes, got {len(down_schemes)}"

        self.packed_gu_weights.clear()
        self.packed_gu_scales.clear()
        self.packed_down_weights.clear()
        self.packed_down_scales.clear()
        self.ref_gu_weights.clear()
        self.ref_down_weights.clear()
        self.gu_scheme_ids.clear()
        self.down_scheme_ids.clear()

        K = self.hidden_size
        empty_scale = torch.empty((0,), dtype=torch.float16, device=self.dev)

        for e in range(E_tot):
            is_sh = self.has_shared and (e == self.num_experts)
            N_cur = self.shared_inter_size if is_sh else self.moe_inter_size
            s_gu = _to_id(gu_schemes[e])
            s_dn = _to_id(down_schemes[e])

            exp_gu_w_shape, exp_gu_s_shape = packed_weight_and_scale_shapes(2 * N_cur, K, s_gu)
            exp_dn_w_shape, exp_dn_s_shape = packed_weight_and_scale_shapes(K, N_cur, s_dn)

            pb_gu = packed_gu_weights[e].to(device=self.dev, dtype=torch.float16).contiguous()
            assert tuple(pb_gu.shape) == exp_gu_w_shape, (
                f"Expert {e} gu_qweight shape {tuple(pb_gu.shape)} != expected {exp_gu_w_shape} (scheme={s_gu})"
            )
            if exp_gu_s_shape is None:
                sb_gu = empty_scale
            else:
                raw_s_gu = packed_gu_scales[e]
                assert raw_s_gu is not None and raw_s_gu.numel() > 0, (
                    f"Expert {e} missing gu_qscale for quantized scheme {s_gu}"
                )
                sb_gu = raw_s_gu.to(device=self.dev, dtype=torch.float16).contiguous()
                assert tuple(sb_gu.shape) == exp_gu_s_shape, (
                    f"Expert {e} gu_qscale shape {tuple(sb_gu.shape)} != expected {exp_gu_s_shape} (scheme={s_gu})"
                )

            pb_dn = packed_down_weights[e].to(device=self.dev, dtype=torch.float16).contiguous()
            assert tuple(pb_dn.shape) == exp_dn_w_shape, (
                f"Expert {e} dn_qweight shape {tuple(pb_dn.shape)} != expected {exp_dn_w_shape} (scheme={s_dn})"
            )
            if exp_dn_s_shape is None:
                sb_dn = empty_scale
            else:
                raw_s_dn = packed_down_scales[e]
                assert raw_s_dn is not None and raw_s_dn.numel() > 0, (
                    f"Expert {e} missing dn_qscale for quantized scheme {s_dn}"
                )
                sb_dn = raw_s_dn.to(device=self.dev, dtype=torch.float16).contiguous()
                assert tuple(sb_dn.shape) == exp_dn_s_shape, (
                    f"Expert {e} dn_qscale shape {tuple(sb_dn.shape)} != expected {exp_dn_s_shape} (scheme={s_dn})"
                )

            self.packed_gu_weights.append(pb_gu)
            self.packed_gu_scales.append(sb_gu)
            self.packed_down_weights.append(pb_dn)
            self.packed_down_scales.append(sb_dn)
            self.gu_scheme_ids.append(s_gu)
            self.down_scheme_ids.append(s_dn)

        self._refresh_device_pointer_tables()

    def _refresh_device_pointer_tables(self) -> None:
        gu_b = [int(t.data_ptr()) for t in self.packed_gu_weights]
        gu_s = [int(t.data_ptr()) if t.numel() > 0 else 0 for t in self.packed_gu_scales]
        dn_b = [int(t.data_ptr()) for t in self.packed_down_weights]
        dn_s = [int(t.data_ptr()) if t.numel() > 0 else 0 for t in self.packed_down_scales]

        self.b_ptrs_gu = torch.tensor(gu_b, dtype=torch.int64, device=self.dev)
        self.scale_b_ptrs_gu = torch.tensor(gu_s, dtype=torch.int64, device=self.dev)
        self.schemes_gu = torch.tensor(self.gu_scheme_ids, dtype=torch.int32, device=self.dev)

        self.b_ptrs_down = torch.tensor(dn_b, dtype=torch.int64, device=self.dev)
        self.scale_b_ptrs_down = torch.tensor(dn_s, dtype=torch.int64, device=self.dev)
        self.schemes_down = torch.tensor(self.down_scheme_ids, dtype=torch.int32, device=self.dev)
        self.gu_wxa16_max_bits = _compute_wxa16_max_bits(self.gu_scheme_ids)
        self.down_wxa16_max_bits = _compute_wxa16_max_bits(self.down_scheme_ids)

    @classmethod
    @torch.no_grad()
    def from_hf_moe_block(
        cls,
        hf_moe: nn.Module,
        layer_qcfg: dict,
        model_type: str = "deepseek_v2",
        routed_scaling_factor: float = 1.0,
        max_workspace_tokens: int = 4096,
        workspace: Optional[MxMoEWorkspace] = None,
        keep_reference_weights: bool = False,
        hinvs_gu: Optional[Sequence[Optional[torch.Tensor]]] = None,
        dead_gu: Optional[Sequence[Optional[torch.Tensor]]] = None,
        hinvs_down: Optional[Sequence[Optional[torch.Tensor]]] = None,
        dead_down: Optional[Sequence[Optional[torch.Tensor]]] = None,
        device: torch.device | str = "cuda",
    ) -> "MxMoERuntimeLayer":
        experts_list = list(hf_moe.experts)
        E = len(experts_list)
        if model_type == "mixtral":
            g0, d0 = experts_list[0].w1.weight, experts_list[0].w2.weight
            gates = [exp.w1.weight.data for exp in experts_list]
            ups = [exp.w3.weight.data for exp in experts_list]
            downs = [exp.w2.weight.data for exp in experts_list]
            sh_mod = None
            topk = int(getattr(hf_moe, "top_k", 2))
        else:
            g0, d0 = experts_list[0].gate_proj.weight, experts_list[0].down_proj.weight
            gates = [exp.gate_proj.weight.data for exp in experts_list]
            ups = [exp.up_proj.weight.data for exp in experts_list]
            downs = [exp.down_proj.weight.data for exp in experts_list]
            sh_mod = getattr(hf_moe, "shared_experts", None) or getattr(hf_moe, "shared_expert", None)
            topk = int(getattr(hf_moe, "top_k", getattr(hf_moe, "num_experts_per_tok", 6)))

        N, K = g0.shape
        has_shared = sh_mod is not None
        N_sh = int(sh_mod.gate_proj.weight.shape[0]) if has_shared else 0

        exp_qcfgs = layer_qcfg["experts"]
        gu_schemes = []
        dn_schemes = []
        for e in range(E):
            ec = exp_qcfgs[str(e)]
            s_g = qcfg_dict_to_scheme_id(ec["gate"])
            s_u = qcfg_dict_to_scheme_id(ec["up"])
            assert s_g == s_u, f"MxMoE ties gate and up scheme per expert, got {s_g} vs {s_u}"
            gu_schemes.append(s_g)
            dn_schemes.append(qcfg_dict_to_scheme_id(ec["down"]))

        sh_gu_scheme = sh_dn_scheme = None
        sh_g = sh_u = sh_d = None
        if has_shared:
            sh_g = sh_mod.gate_proj.weight.data
            sh_u = sh_mod.up_proj.weight.data
            sh_d = sh_mod.down_proj.weight.data
            sh_cfg = exp_qcfgs.get(str(E)) or layer_qcfg.get("shared")
            if sh_cfg is not None:
                sh_gu_scheme = qcfg_dict_to_scheme_id(sh_cfg["gate"])
                assert sh_gu_scheme == qcfg_dict_to_scheme_id(sh_cfg["up"])
                sh_dn_scheme = qcfg_dict_to_scheme_id(sh_cfg["down"])
            else:
                sh_gu_scheme = SCHEME_FP16
                sh_dn_scheme = SCHEME_FP16

        layer = cls(
            num_experts=E,
            topk=topk,
            hidden_size=K,
            moe_inter_size=N,
            routed_scaling_factor=routed_scaling_factor,
            shared_inter_size=N_sh,
            has_shared=has_shared,
            max_workspace_tokens=max_workspace_tokens,
            workspace=workspace,
            keep_reference_weights=keep_reference_weights,
            device=device,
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
            shared_gu_scheme=sh_gu_scheme,
            shared_down_scheme=sh_dn_scheme,
            hinvs_gu=hinvs_gu,
            dead_gu=dead_gu,
            hinvs_down=hinvs_down,
            dead_down=dead_down,
        )
        return layer

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        shared_gate_scale: Optional[torch.Tensor] = None,
        gear_override: int = -1,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        x_2d = hidden_states.reshape(-1, self.hidden_size)
        if orig_dtype not in (torch.float16, torch.bfloat16):
            x_2d = x_2d.to(torch.float16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        T = x_2d.size(0)
        ws = self.workspace
        ws.ensure_capacity(T)
        out_buf = ws.final_out_bf16 if x_2d.dtype == torch.bfloat16 else ws.final_out

        out = self.ext.moe_forward(
            x_2d,
            topk_ids,
            topk_weights,
            shared_gate_scale,
            self.b_ptrs_gu,
            self.scale_b_ptrs_gu,
            self.schemes_gu,
            self.b_ptrs_down,
            self.scale_b_ptrs_down,
            self.schemes_down,
            self.num_experts,
            self.moe_inter_size,
            self.shared_inter_size,
            self.has_shared,
            self.routed_scaling_factor,
            int(gear_override),
            ws.expert_counts,
            ws.pair_local_offset,
            ws.expert_offsets,
            ws.sorted_token_ids,
            ws.sorted_expert_ids,
            ws.token_topk_slots,
            ws.act1_routed,
            ws.scale1_routed,
            ws.act1_shared,
            ws.scale1_shared,
            ws.gu_out_routed,
            ws.gu_out_shared,
            ws.act2_routed,
            ws.scale2_routed,
            ws.act2_shared,
            ws.scale2_shared,
            ws.down_out_routed,
            ws.down_out_shared,
            ws.meta_ptrs,
            ws.meta_ints,
            out_buf,
            self.gu_wxa16_max_bits,
            self.down_wxa16_max_bits,
        )
        res = out.reshape(orig_shape)
        return res if res.dtype == orig_dtype else res.to(orig_dtype)

    @torch.no_grad()
    def forward_reference(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        shared_gate_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact PyTorch FP32-accumulated fake-quantized reference for numerical verification."""
        if not self.keep_reference_weights or len(self.ref_gu_weights) == 0:
            raise RuntimeError("Construct MxMoERuntimeLayer with keep_reference_weights=True for reference check")

        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size).to(torch.float16)
        T = x.size(0)
        acc = torch.zeros((T, self.hidden_size), dtype=torch.float32, device=x.device)

        for e in range(self.num_experts):
            mask = topk_ids == e
            if not mask.any():
                continue
            tok_idx, k_pos = torch.where(mask)
            xe = fake_quant_act_ref(x[tok_idx], self.gu_scheme_ids[e], out_dtype=torch.float32)
            gu = (xe @ self.ref_gu_weights[e].float().t()).to(torch.float16)
            g, u = gu[:, : self.moe_inter_size], gu[:, self.moe_inter_size :]
            h = (F.silu(g.float()).to(torch.float16) * u).to(torch.float16)
            hq = fake_quant_act_ref(h, self.down_scheme_ids[e], out_dtype=torch.float32)
            dn = (hq @ self.ref_down_weights[e].float().t()).to(torch.float16)
            w = topk_weights[tok_idx, k_pos].float().unsqueeze(-1)
            acc.index_add_(0, tok_idx, dn.float() * w * self.routed_scaling_factor)

        if self.has_shared:
            sh_idx = self.num_experts
            xs = fake_quant_act_ref(x, self.gu_scheme_ids[sh_idx], out_dtype=torch.float32)
            gu_s = (xs @ self.ref_gu_weights[sh_idx].float().t()).to(torch.float16)
            gs, us = gu_s[:, : self.shared_inter_size], gu_s[:, self.shared_inter_size :]
            hs = (F.silu(gs.float()).to(torch.float16) * us).to(torch.float16)
            hsq = fake_quant_act_ref(hs, self.down_scheme_ids[sh_idx], out_dtype=torch.float32)
            dn_s = (hsq @ self.ref_down_weights[sh_idx].float().t()).to(torch.float16)
            if shared_gate_scale is not None:
                acc += dn_s.float() * shared_gate_scale.float().unsqueeze(-1)
            else:
                acc += dn_s.float()

        return acc.to(torch.float16).reshape(orig_shape).to(hidden_states.dtype)
