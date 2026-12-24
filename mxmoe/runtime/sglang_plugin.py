"""Zero-intrusion external SGLang / KTransformers MoE plugin for MxMoE.

Hooks `MxMoERuntimeLayer` into SGLang's `FusedMoE` via `register_moe_quant_wrapper`
(`sglang.srt.layers.moe.quant_method_registry`) without modifying any file inside
`third_party/sglang`.

Features:
  1. Per-layer, per-expert, per-projection (`gate_up` vs `down`) heterogeneous
     mixed-precision execution from an MxMoE calibrated `qconfig` JSON (or any
     uniform MxMoE scheme name such as `"fp16"`, `"w4a16_g128_asym"`, etc.).
  2. Horizontal Group-GEMM fusion of `DeepseekV2MoE.shared_experts` alongside
     routed experts in a single `MxMoERuntimeLayer` call (`fuse_shared_experts=True`).
  3. Optional offline RMSNorm folding + orthogonal Random Hadamard Rotation
     (`apply_hadamard_rotation=True`) applied once in-memory after checkpoint
     load (zero runtime overhead, suppresses activation/weight outliers for
     low-bit `W4A4` / `W8A8` / `W2A16` schemes).
  4. Single shared pre-allocated `MxMoEWorkspace` across all MoE layers, 100%
     compatible with SGLang's Decode `CudaGraphRunner` and Piecewise CUDA Graph.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

from .layer import MxMoERuntimeLayer, MxMoEWorkspace
from .linear import MxMoELinearWorkspace, MxMoEQuantLinear
from .ops import (
    SCHEME_FP16,
    SCHEME_ID_TO_NAME,
    packed_weight_and_scale_shapes,
    qcfg_dict_to_scheme_id,
    qcfg_str_to_scheme_id,
)


@dataclass
class MxMoESGLangPluginConfig:
    qconfig: Optional[Dict[str, Any]] = None
    uniform_scheme_id: Optional[int] = None
    auto_detect_from_model_path: bool = False
    is_prepacked: bool = False
    prepacked_shared_inter_size: int = 0
    prepacked_meta: Optional[Dict[str, Any]] = None
    resolved_model_path: Optional[str] = None
    fuse_shared_experts: bool = True
    apply_hadamard_rotation: bool = False
    hadamard_seed: int = 42
    center_embeddings: bool = False
    max_workspace_tokens: int = 8192
    free_unpacked_weights: bool = True
    qkv_quant_scheme: Optional[str] = None
    qkv_quant_scope: str = "qkv"
    quantized_qkv_modules: int = 0
    shared_workspaces: Dict[tuple, MxMoEWorkspace] = field(default_factory=dict)
    shared_linear_workspaces: Dict[str, MxMoELinearWorkspace] = field(default_factory=dict)
    packed_layers: int = 0
    scheme_histogram: Dict[str, int] = field(default_factory=dict)


def inspect_prepacked_mxmoe_dir(model_path: Union[str, Path, None]) -> Optional[ tuple[Dict[str, Any], Dict[str, Any]] ]:
    """If `model_path` is an exported pre-packed MxMoE HuggingFace checkpoint directory,
    return `(mxmoe_quantization_meta, qconfig_dict)`, else `None`.
    """
    if not model_path:
        return None
    p = Path(os.path.expanduser(str(model_path)))
    cfg_file = p / "config.json"
    if not (p.is_dir() and cfg_file.is_file()):
        return None
    try:
        with open(cfg_file, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
    except Exception:
        return None
    mx_meta = raw_cfg.get("mxmoe_quantization")
    if not (isinstance(mx_meta, dict) and mx_meta.get("packed") is True):
        return None
    qcfg_rel = mx_meta.get("qconfig_file", "mxmoe_qconfig.json")
    qcfg_file = p / qcfg_rel
    if not qcfg_file.is_file():
        raise FileNotFoundError(f"Pre-packed MxMoE checkpoint at {p} is missing {qcfg_rel!r}")
    with open(qcfg_file, "r", encoding="utf-8") as f:
        qcfg_dict = json.load(f)
    return mx_meta, qcfg_dict


def _bind_prepacked_meta_to_config(
    cfg: MxMoESGLangPluginConfig,
    mx_meta: Dict[str, Any],
    qcfg_dict: Dict[str, Any],
    model_path_str: str,
) -> None:
    cfg.resolved_model_path = model_path_str
    cfg.is_prepacked = True
    cfg.prepacked_meta = mx_meta
    cfg.qconfig = qcfg_dict
    cfg.uniform_scheme_id = None
    cfg.fuse_shared_experts = bool(mx_meta.get("fuse_shared_experts", True))
    cfg.prepacked_shared_inter_size = int(mx_meta.get("shared_inter_size", 0))
    # Pre-packed checkpoints already contain Hadamard-rotated & RMSNorm-folded weights on disk
    cfg.apply_hadamard_rotation = False


_ACTIVE_CONFIG: Optional[MxMoESGLangPluginConfig] = None
_LOADER_PATCHED: bool = False
_WRAPPER_REGISTERED: bool = False


def _random_hadamard_matrix(n: int, seed: int, device: torch.device) -> torch.Tensor:
    """Orthogonal randomized Hadamard matrix Q = H_n @ diag(±1) in float64."""
    if n & (n - 1) != 0:
        raise ValueError(f"Hadamard dimension {n} must be a power of 2 for this helper.")
    H = torch.tensor([[1.0]], dtype=torch.float64, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(float(n))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = (torch.randint(0, 2, (n,), generator=gen) * 2 - 1).to(dtype=torch.float64, device=device)
    return H * signs.unsqueeze(0)


@torch.no_grad()
def fuse_and_rotate_sglang_deepseek_v2(
    model: nn.Module,
    seed: int = 42,
    center_embeddings: bool = False,
    device: Optional[torch.device] = None,
) -> None:
    """Offline RMSNorm gamma folding + residual Random Hadamard Rotation on SGLang DeepseekV2ForCausalLM."""
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "layers") or not hasattr(inner, "embed_tokens"):
        raise TypeError(f"Expected SGLang DeepseekV2ForCausalLM-like module, got {type(model)}")

    emb_w = inner.embed_tokens.weight.data
    if device is None:
        device = emb_w.device
    hidden_size = int(emb_w.shape[1])

    Q = _random_hadamard_matrix(hidden_size, seed=seed, device=device)
    Qt = Q.t().contiguous()

    def fold_and_rot_in(w_tensor: torch.Tensor, gamma_f64: Optional[torch.Tensor] = None) -> None:
        assert w_tensor.shape[-1] == hidden_size, f"Expected last dim {hidden_size}, got {tuple(w_tensor.shape)}"
        orig_dt = w_tensor.dtype
        wf = w_tensor.to(device=device, dtype=torch.float64)
        if gamma_f64 is not None:
            wf = wf * gamma_f64.unsqueeze(0)
        wf = wf @ Q
        w_tensor.copy_(wf.to(dtype=orig_dt, device=w_tensor.device))

    def rot_out(w_tensor: torch.Tensor) -> None:
        assert w_tensor.shape[0] == hidden_size, f"Expected first dim {hidden_size}, got {tuple(w_tensor.shape)}"
        orig_dt = w_tensor.dtype
        wf = Qt @ w_tensor.to(device=device, dtype=torch.float64)
        w_tensor.copy_(wf.to(dtype=orig_dt, device=w_tensor.device))

    # 1. Input embeddings
    if center_embeddings:
        orig_dt = emb_w.dtype
        ew = emb_w.to(device=device, dtype=torch.float64)
        ew = ew - ew.mean(dim=-1, keepdim=True)
        emb_w.copy_((ew @ Q).to(dtype=orig_dt, device=emb_w.device))
    else:
        fold_and_rot_in(emb_w, None)

    # 2. Transformer layers (dense + MoE)
    for decoder_layer in inner.layers:
        g_in = decoder_layer.input_layernorm.weight.data.to(device=device, dtype=torch.float64)
        attn = decoder_layer.self_attn
        attn_in_linears = []
        if hasattr(attn, "fused_qkv_a_proj_with_mqa"):
            attn_in_linears.append(attn.fused_qkv_a_proj_with_mqa)
        else:
            if hasattr(attn, "q_proj"):
                attn_in_linears.append(attn.q_proj)
            elif hasattr(attn, "q_a_proj"):
                attn_in_linears.append(attn.q_a_proj)
            if hasattr(attn, "kv_a_proj_with_mqa"):
                attn_in_linears.append(attn.kv_a_proj_with_mqa)
        if not attn_in_linears:
            raise RuntimeError(f"Could not locate attention input projections on {type(attn)}")

        for lin in attn_in_linears:
            fold_and_rot_in(lin.weight.data, g_in)
        decoder_layer.input_layernorm.weight.data.fill_(1.0)

        rot_out(attn.o_proj.weight.data)

        g_post = decoder_layer.post_attention_layernorm.weight.data.to(device=device, dtype=torch.float64)
        mlp = decoder_layer.mlp
        if hasattr(mlp, "experts"):
            # MoE layer: router gate + routed experts + optional shared_experts
            fold_and_rot_in(mlp.gate.weight.data, g_post)
            w13 = mlp.experts.w13_weight.data
            w2 = mlp.experts.w2_weight.data
            for e in range(w13.shape[0]):
                fold_and_rot_in(w13[e], g_post)
                rot_out(w2[e])
            if hasattr(mlp, "shared_experts") and mlp.shared_experts is not None:
                fold_and_rot_in(mlp.shared_experts.gate_up_proj.weight.data, g_post)
                rot_out(mlp.shared_experts.down_proj.weight.data)
        else:
            # Dense MLP layer (e.g. Layer 0 on DeepSeek-V2-Lite)
            fold_and_rot_in(mlp.gate_up_proj.weight.data, g_post)
            rot_out(mlp.down_proj.weight.data)
        decoder_layer.post_attention_layernorm.weight.data.fill_(1.0)

    # 3. Final RMSNorm + LM Head
    g_final = inner.norm.weight.data.to(device=device, dtype=torch.float64)
    if model.lm_head.weight.data.data_ptr() == emb_w.data_ptr():
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.data.clone(), requires_grad=False)
    fold_and_rot_in(model.lm_head.weight.data, g_final)
    inner.norm.weight.data.fill_(1.0)

    del Q, Qt
    torch.cuda.empty_cache()


@torch.no_grad()
def _quantize_sglang_attention_projections(
    model: nn.Module,
    cfg: MxMoESGLangPluginConfig,
    target_device: Any,
) -> None:
    """Replace SGLang Attention QKV (and optional O) projections in-memory with real
    hardware bit-packed `MxMoEQuantLinear` CUDA modules (zero edits to `third_party/sglang`).
    """
    if not cfg.qkv_quant_scheme:
        return
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "layers"):
        return

    dev = torch.device(target_device)
    ws_key = str(dev)
    lin_ws = cfg.shared_linear_workspaces.get(ws_key)
    if lin_ws is None:
        lin_ws = MxMoELinearWorkspace(
            max_tokens=cfg.max_workspace_tokens,
            max_in_features=4096,
            max_out_features_pad=4096,
            device=dev,
        )
        cfg.shared_linear_workspaces[ws_key] = lin_ws

    target_attrs = [
        "q_proj",
        "q_a_proj",
        "q_b_proj",
        "fused_qkv_a_proj_with_mqa",
        "kv_a_proj_with_mqa",
        "kv_b_proj",
    ]
    if cfg.qkv_quant_scope.lower() == "qkvo":
        target_attrs.append("o_proj")

    for decoder_layer in inner.layers:
        attn = getattr(decoder_layer, "self_attn", None)
        if attn is None:
            continue
        for attr_name in target_attrs:
            orig_mod = getattr(attn, attr_name, None)
            if orig_mod is None or isinstance(orig_mod, MxMoEQuantLinear) or not hasattr(orig_mod, "weight"):
                continue
            w_orig = orig_mod.weight.data
            if w_orig.dim() != 2 or (w_orig.shape[1] % 128 != 0):
                continue

            qlin = MxMoEQuantLinear(
                in_features=int(w_orig.shape[1]),
                out_features=int(w_orig.shape[0]),
                scheme=cfg.qkv_quant_scheme,
                workspace=lin_ws,
                return_tuple=True,
                max_workspace_tokens=cfg.max_workspace_tokens,
                device=w_orig.device,
            )
            qlin.reduce_results = getattr(orig_mod, "reduce_results", False)
            fq_w = qlin.pack_from_weight(w_orig, keep_reference_weight=False)

            if attr_name == "kv_b_proj" and getattr(attn, "w_kc", None) is not None:
                # Synchronize MLA Decode matrix-absorbed w_kc / w_vc with quantized kv_b_proj weight
                w_deq = fq_w.to(dtype=w_orig.dtype, device=w_orig.device)
                w_kc, w_vc = w_deq.unflatten(
                    0, (-1, attn.qk_nope_head_dim + attn.v_head_dim)
                ).split([attn.qk_nope_head_dim, attn.v_head_dim], dim=1)
                attn.w_kc = w_kc.transpose(1, 2).contiguous().transpose(1, 2)
                attn.w_vc = w_vc.contiguous().transpose(1, 2)
                del w_deq, w_kc, w_vc

            del fq_w
            setattr(attn, attr_name, qlin)
            if attr_name == "kv_b_proj" and hasattr(attn, "attn_mha"):
                attn.attn_mha.kv_b_proj = qlin
            del orig_mod
            cfg.quantized_qkv_modules += 1

    torch.cuda.empty_cache()


def _install_loader_postprocess_hook() -> None:
    """Wrap DefaultModelLoader.load_weights_and_postprocess in-memory (zero disk edits)."""
    global _LOADER_PATCHED
    if _LOADER_PATCHED:
        return

    from sglang.srt.model_loader.loader import DefaultModelLoader

    orig_fn = DefaultModelLoader.load_weights_and_postprocess

    def _wrapped_load_weights_and_postprocess(model, weights, target_device):
        cfg = _ACTIVE_CONFIG
        if cfg is None:
            return orig_fn(model, weights, target_device)

        model.load_weights(weights)

        if cfg.apply_hadamard_rotation and not cfg.is_prepacked:
            fuse_and_rotate_sglang_deepseek_v2(
                model,
                seed=cfg.hadamard_seed,
                center_embeddings=cfg.center_embeddings,
                device=torch.device(target_device),
            )

        if cfg.qkv_quant_scheme:
            _quantize_sglang_attention_projections(model, cfg, target_device)

        # Attach sibling `mlp.shared_experts` to `mlp.experts` for horizontal Group-GEMM fusion
        inner = getattr(model, "model", None)
        if cfg.fuse_shared_experts and inner is not None and hasattr(inner, "layers"):
            for decoder_layer in inner.layers:
                mlp = getattr(decoder_layer, "mlp", None)
                if mlp is None or not hasattr(mlp, "experts"):
                    continue
                qmethod = getattr(mlp.experts, "quant_method", None)
                if getattr(qmethod, "_quant_wrapper_id", None) != "mxmoe":
                    continue
                sh = getattr(mlp, "shared_experts", None)
                if sh is not None and getattr(mlp, "num_fused_shared_experts", 0) == 0:
                    mlp._forward_shared_experts = lambda *args, **kwargs: None
                    if cfg.is_prepacked:
                        # Shared expert is already packed inside `mxmoe_*_{E}` in safetensors;
                        # immediately release the unused `mlp.shared_experts` buffers!
                        if hasattr(sh, "gate_up_proj") and hasattr(sh.gate_up_proj, "weight"):
                            sh.gate_up_proj.weight = nn.Parameter(
                                torch.empty(
                                    (0,),
                                    dtype=sh.gate_up_proj.weight.dtype,
                                    device=sh.gate_up_proj.weight.device,
                                ),
                                requires_grad=False,
                            )
                        if hasattr(sh, "down_proj") and hasattr(sh.down_proj, "weight"):
                            sh.down_proj.weight = nn.Parameter(
                                torch.empty(
                                    (0,),
                                    dtype=sh.down_proj.weight.dtype,
                                    device=sh.down_proj.weight.device,
                                ),
                                requires_grad=False,
                            )
                    else:
                        mlp.experts._mxmoe_shared_experts = sh

        from sglang.srt.model_loader.loader import _is_npu, device_loading_context

        for _, module in model.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                with device_loading_context(module, target_device):
                    quant_method.process_weights_after_loading(module)
                if _is_npu:
                    torch.npu.empty_cache()

    DefaultModelLoader.load_weights_and_postprocess = staticmethod(_wrapped_load_weights_and_postprocess)
    _LOADER_PATCHED = True


def _resolve_layer_schemes(
    cfg: MxMoESGLangPluginConfig,
    layer_id: int,
    num_experts: int,
    has_shared: bool,
):
    if cfg.uniform_scheme_id is not None:
        sid = int(cfg.uniform_scheme_id)
        gu_schemes = [sid] * num_experts
        dn_schemes = [sid] * num_experts
        sh_gu = sid if has_shared else None
        sh_dn = sid if has_shared else None
        return gu_schemes, dn_schemes, sh_gu, sh_dn

    assert cfg.qconfig is not None, "Either qconfig or uniform_scheme_id must be provided"
    layer_key = str(layer_id)
    if layer_key not in cfg.qconfig:
        raise KeyError(f"Layer {layer_key!r} not found in MxMoE qconfig keys={list(cfg.qconfig.keys())[:8]}...")
    exp_qcfgs = cfg.qconfig[layer_key]["experts"]
    gu_schemes: List[int] = []
    dn_schemes: List[int] = []
    for e in range(num_experts):
        ec = exp_qcfgs[str(e)]
        s_g = qcfg_dict_to_scheme_id(ec["gate"])
        s_u = qcfg_dict_to_scheme_id(ec["up"])
        if s_g != s_u:
            raise ValueError(f"Layer {layer_id} expert {e} has mismatched gate/up schemes: {s_g} vs {s_u}")
        gu_schemes.append(s_g)
        dn_schemes.append(qcfg_dict_to_scheme_id(ec["down"]))

    sh_gu = sh_dn = None
    if has_shared:
        sh_cfg = exp_qcfgs.get(str(num_experts)) or cfg.qconfig[layer_key].get("shared")
        if sh_cfg is not None:
            sh_gu = qcfg_dict_to_scheme_id(sh_cfg["gate"])
            if sh_gu != qcfg_dict_to_scheme_id(sh_cfg["up"]):
                raise ValueError(f"Layer {layer_id} shared expert has mismatched gate/up schemes")
            sh_dn = qcfg_dict_to_scheme_id(sh_cfg["down"])
        else:
            sh_gu = SCHEME_FP16
            sh_dn = SCHEME_FP16
    return gu_schemes, dn_schemes, sh_gu, sh_dn


def register_mxmoe_sglang_plugin(
    scheme_or_qconfig: Union[str, Path, Dict[str, Any]] = "auto",
    *,
    fuse_shared_experts: bool = True,
    apply_hadamard_rotation: bool = False,
    hadamard_seed: int = 42,
    center_embeddings: bool = False,
    max_workspace_tokens: int = 8192,
    free_unpacked_weights: bool = True,
    qkv_quant_scheme: Optional[str] = None,
    qkv_quant_scope: str = "qkv",
) -> MxMoESGLangPluginConfig:
    """Activate the external MxMoE MoE quant-method wrapper in SGLang.

    `scheme_or_qconfig` accepts:
      - `"auto"` (default) or a path to an exported pre-packed MxMoE HuggingFace
        checkpoint directory: auto-detects `config.json["mxmoe_quantization"]["packed"]`
        + `mxmoe_qconfig.json` and loads bit-packed weights directly from `.safetensors`
        with zero temporary 16-bit MoE weight buffers and zero online quantization.
      - Path to a `qconfig.json` file, a `qconfig` dict, or a uniform scheme string
        (legacy online RTN quantization from an unquantized 16-bit checkpoint).
    """
    global _ACTIVE_CONFIG, _WRAPPER_REGISTERED

    if fuse_shared_experts:
        os.environ["SGLANG_OPT_ALLOW_SHARED_EXPERT_DUAL_STREAM"] = "0"
    os.environ.setdefault("SGLANG_APPLY_CONFIG_BACKUP", "none")

    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.quant_method_registry import register_moe_quant_wrapper
    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput, StandardDispatchOutput
    from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
    from sglang.srt.model_loader.weight_utils import default_weight_loader
    from sglang.srt.utils import set_weight_attrs

    if fuse_shared_experts and hasattr(envs, "SGLANG_OPT_ALLOW_SHARED_EXPERT_DUAL_STREAM"):
        try:
            envs.SGLANG_OPT_ALLOW_SHARED_EXPERT_DUAL_STREAM.set(False)
        except Exception:
            pass

    qcfg_dict: Optional[Dict[str, Any]] = None
    uniform_sid: Optional[int] = None
    auto_detect = False
    prepacked_detected: Optional[tuple[Dict[str, Any], Dict[str, Any]]] = None
    prepacked_path_str: Optional[str] = None

    if isinstance(scheme_or_qconfig, dict):
        qcfg_dict = scheme_or_qconfig
    else:
        s_str = str(scheme_or_qconfig).strip()
        if s_str.lower() == "auto":
            auto_detect = True
        else:
            p = Path(os.path.expanduser(s_str))
            if p.is_dir():
                prepacked_detected = inspect_prepacked_mxmoe_dir(p)
                if prepacked_detected is None:
                    raise ValueError(f"Directory {p} is not a pre-packed MxMoE HuggingFace checkpoint!")
                prepacked_path_str = str(p.resolve())
            elif p.is_file():
                with open(p, "r", encoding="utf-8") as f:
                    qcfg_dict = json.load(f)
            else:
                uniform_sid = qcfg_str_to_scheme_id(s_str)

    _ACTIVE_CONFIG = MxMoESGLangPluginConfig(
        qconfig=qcfg_dict,
        uniform_scheme_id=uniform_sid,
        auto_detect_from_model_path=auto_detect,
        fuse_shared_experts=fuse_shared_experts,
        apply_hadamard_rotation=apply_hadamard_rotation,
        hadamard_seed=hadamard_seed,
        center_embeddings=center_embeddings,
        max_workspace_tokens=max_workspace_tokens,
        free_unpacked_weights=free_unpacked_weights,
        qkv_quant_scheme=qkv_quant_scheme,
        qkv_quant_scope=qkv_quant_scope,
    )
    if prepacked_detected is not None and prepacked_path_str is not None:
        _bind_prepacked_meta_to_config(_ACTIVE_CONFIG, prepacked_detected[0], prepacked_detected[1], prepacked_path_str)

    _install_loader_postprocess_hook()

    class MxMoEFusedMoEMethod(FusedMoEMethodBase):
        """External MxMoE FusedMoEMethod wrapper for SGLang FusedMoE."""

        _quant_wrapper_id = "mxmoe"

        def __init__(self, base_method: FusedMoEMethodBase, plugin_cfg: MxMoESGLangPluginConfig):
            super().__init__()
            self.base_method = base_method
            self.plugin_cfg = plugin_cfg
            self.moe_runner_config = None
            self.mxmoe_layer: Optional[MxMoERuntimeLayer] = None
            self._prepacked_spec: Optional[tuple] = None

        @property
        def load_up_proj_weight_first(self) -> bool:
            return False

        def create_weights(
            self,
            layer: torch.nn.Module,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ):
            if not self.plugin_cfg.is_prepacked:
                return self.base_method.create_weights(
                    layer=layer,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    intermediate_size_per_partition=intermediate_size_per_partition,
                    params_dtype=params_dtype,
                    **extra_weight_attrs,
                )

            # Pre-packed safetensors mode: do NOT allocate 28 GB temporary `w13_weight`/`w2_weight`!
            # Register exact bit-packed FP16-container parameters so SGLang's native
            # `DefaultModelLoader` streams them straight from `.safetensors` onto GPU.
            if getattr(layer, "num_fused_shared_experts", 0) != 0:
                raise RuntimeError(
                    "MxMoE pre-packed loader requires `--disable-shared-experts-fusion` "
                    f"(got num_fused_shared_experts={layer.num_fused_shared_experts})."
                )
            layer_id = int(layer.layer_id)
            E = int(num_experts)
            K = int(hidden_size)
            N = int(intermediate_size_per_partition)
            assert self.plugin_cfg.qconfig is not None
            exp_dict = self.plugin_cfg.qconfig[str(layer_id)]["experts"]
            has_shared = bool(
                self.plugin_cfg.fuse_shared_experts
                and (str(E) in exp_dict or "shared" in self.plugin_cfg.qconfig[str(layer_id)])
                and self.plugin_cfg.prepacked_shared_inter_size > 0
            )
            N_sh = int(self.plugin_cfg.prepacked_shared_inter_size) if has_shared else 0

            gu_schemes, dn_schemes, sh_gu_scheme, sh_dn_scheme = _resolve_layer_schemes(
                self.plugin_cfg, layer_id=layer_id, num_experts=E, has_shared=has_shared
            )
            all_gu_schemes = list(gu_schemes) + ([int(sh_gu_scheme)] if has_shared and sh_gu_scheme is not None else [])
            all_dn_schemes = list(dn_schemes) + ([int(sh_dn_scheme)] if has_shared and sh_dn_scheme is not None else [])
            self._prepacked_spec = (E, K, N, has_shared, N_sh, all_gu_schemes, all_dn_schemes)

            for e in range(len(all_gu_schemes)):
                is_sh = has_shared and (e == E)
                N_cur = N_sh if is_sh else N
                s_gu = int(all_gu_schemes[e])
                s_dn = int(all_dn_schemes[e])
                gu_w_shape, gu_s_shape = packed_weight_and_scale_shapes(2 * N_cur, K, s_gu)
                dn_w_shape, dn_s_shape = packed_weight_and_scale_shapes(K, N_cur, s_dn)

                p_gu_w = nn.Parameter(torch.empty(gu_w_shape, dtype=torch.float16), requires_grad=False)
                set_weight_attrs(p_gu_w, {"weight_loader": default_weight_loader})
                layer.register_parameter(f"mxmoe_gu_qweight_{e}", p_gu_w)

                if gu_s_shape is not None:
                    p_gu_s = nn.Parameter(torch.empty(gu_s_shape, dtype=torch.float16), requires_grad=False)
                    set_weight_attrs(p_gu_s, {"weight_loader": default_weight_loader})
                    layer.register_parameter(f"mxmoe_gu_qscale_{e}", p_gu_s)

                p_dn_w = nn.Parameter(torch.empty(dn_w_shape, dtype=torch.float16), requires_grad=False)
                set_weight_attrs(p_dn_w, {"weight_loader": default_weight_loader})
                layer.register_parameter(f"mxmoe_dn_qweight_{e}", p_dn_w)

                if dn_s_shape is not None:
                    p_dn_s = nn.Parameter(torch.empty(dn_s_shape, dtype=torch.float16), requires_grad=False)
                    set_weight_attrs(p_dn_s, {"weight_loader": default_weight_loader})
                    layer.register_parameter(f"mxmoe_dn_qscale_{e}", p_dn_s)

        def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config):
            self.moe_runner_config = moe_runner_config

        @torch.no_grad()
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            rcfg = layer.moe_runner_config
            topk = int(rcfg.top_k)
            rsf = float(rcfg.routed_scaling_factor if rcfg.routed_scaling_factor is not None else 1.0)

            if self.plugin_cfg.is_prepacked:
                assert self._prepacked_spec is not None, "create_weights was not called in pre-packed mode!"
                E, K, N, has_shared, N_sh, all_gu_schemes, all_dn_schemes = self._prepacked_spec

                packed_gu_w: List[torch.Tensor] = []
                packed_gu_s: List[Optional[torch.Tensor]] = []
                packed_dn_w: List[torch.Tensor] = []
                packed_dn_s: List[Optional[torch.Tensor]] = []

                for e in range(len(all_gu_schemes)):
                    gw_attr = f"mxmoe_gu_qweight_{e}"
                    gs_attr = f"mxmoe_gu_qscale_{e}"
                    dw_attr = f"mxmoe_dn_qweight_{e}"
                    ds_attr = f"mxmoe_dn_qscale_{e}"

                    packed_gu_w.append(getattr(layer, gw_attr).data)
                    delattr(layer, gw_attr)
                    if hasattr(layer, gs_attr):
                        packed_gu_s.append(getattr(layer, gs_attr).data)
                        delattr(layer, gs_attr)
                    else:
                        packed_gu_s.append(None)

                    packed_dn_w.append(getattr(layer, dw_attr).data)
                    delattr(layer, dw_attr)
                    if hasattr(layer, ds_attr):
                        packed_dn_s.append(getattr(layer, ds_attr).data)
                        delattr(layer, ds_attr)
                    else:
                        packed_dn_s.append(None)

                dev = packed_gu_w[0].device
                ws_key = (str(dev), E, topk, K, N, N_sh, has_shared)
                ws = self.plugin_cfg.shared_workspaces.get(ws_key)
                if ws is None:
                    ws = MxMoEWorkspace(
                        max_tokens=self.plugin_cfg.max_workspace_tokens,
                        num_experts=E,
                        topk=topk,
                        hidden_size=K,
                        moe_inter_size=N,
                        shared_inter_size=N_sh,
                        has_shared=has_shared,
                        device=dev,
                    )
                    self.plugin_cfg.shared_workspaces[ws_key] = ws

                mx_layer = MxMoERuntimeLayer(
                    num_experts=E,
                    topk=topk,
                    hidden_size=K,
                    moe_inter_size=N,
                    routed_scaling_factor=rsf,
                    shared_inter_size=N_sh,
                    has_shared=has_shared,
                    max_workspace_tokens=self.plugin_cfg.max_workspace_tokens,
                    workspace=ws,
                    keep_reference_weights=False,
                    device=dev,
                )
                mx_layer.load_prepacked_experts(
                    packed_gu_weights=packed_gu_w,
                    packed_gu_scales=packed_gu_s,
                    packed_down_weights=packed_dn_w,
                    packed_down_scales=packed_dn_s,
                    gu_schemes=all_gu_schemes,
                    down_schemes=all_dn_schemes,
                )
                self.mxmoe_layer = mx_layer
                for sid in list(all_gu_schemes) + list(all_dn_schemes):
                    sname = SCHEME_ID_TO_NAME.get(int(sid), str(sid))
                    self.plugin_cfg.scheme_histogram[sname] = self.plugin_cfg.scheme_histogram.get(sname, 0) + 1
                self.plugin_cfg.packed_layers += 1
                return

            E = int(rcfg.num_local_experts)
            K = int(rcfg.hidden_size)
            N = int(rcfg.intermediate_size_per_partition)
            layer_id = int(rcfg.layer_id)

            w13 = layer.w13_weight.data
            w2 = layer.w2_weight.data
            dev = w13.device
            assert w13.shape == (E, 2 * N, K), f"Unexpected w13_weight shape {tuple(w13.shape)} vs {(E, 2 * N, K)}"
            assert w2.shape == (E, K, N), f"Unexpected w2_weight shape {tuple(w2.shape)} vs {(E, K, N)}"

            sh_mod = getattr(layer, "_mxmoe_shared_experts", None)
            has_shared = sh_mod is not None
            N_sh = 0
            sh_g = sh_u = sh_d = None
            if has_shared:
                sh_gu = sh_mod.gate_up_proj.weight.data
                sh_dn = sh_mod.down_proj.weight.data
                assert sh_gu.shape[1] == K and sh_gu.shape[0] % 2 == 0
                N_sh = int(sh_gu.shape[0] // 2)
                assert sh_dn.shape == (K, N_sh)
                sh_g = sh_gu[:N_sh, :]
                sh_u = sh_gu[N_sh:, :]
                sh_d = sh_dn

            gu_schemes, dn_schemes, sh_gu_scheme, sh_dn_scheme = _resolve_layer_schemes(
                self.plugin_cfg, layer_id=layer_id, num_experts=E, has_shared=has_shared
            )

            ws_key = (str(dev), E, topk, K, N, N_sh, has_shared)
            ws = self.plugin_cfg.shared_workspaces.get(ws_key)
            if ws is None:
                ws = MxMoEWorkspace(
                    max_tokens=self.plugin_cfg.max_workspace_tokens,
                    num_experts=E,
                    topk=topk,
                    hidden_size=K,
                    moe_inter_size=N,
                    shared_inter_size=N_sh,
                    has_shared=has_shared,
                    device=dev,
                )
                self.plugin_cfg.shared_workspaces[ws_key] = ws

            mx_layer = MxMoERuntimeLayer(
                num_experts=E,
                topk=topk,
                hidden_size=K,
                moe_inter_size=N,
                routed_scaling_factor=rsf,
                shared_inter_size=N_sh,
                has_shared=has_shared,
                max_workspace_tokens=self.plugin_cfg.max_workspace_tokens,
                workspace=ws,
                keep_reference_weights=False,
                device=dev,
            )

            gates = [w13[e, :N, :] for e in range(E)]
            ups = [w13[e, N:, :] for e in range(E)]
            downs = [w2[e] for e in range(E)]
            mx_layer.pack_and_load_experts(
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
            )
            self.mxmoe_layer = mx_layer

            # Record scheme histogram for diagnostics
            for sid in list(gu_schemes) + list(dn_schemes):
                sname = SCHEME_ID_TO_NAME.get(sid, str(sid))
                self.plugin_cfg.scheme_histogram[sname] = self.plugin_cfg.scheme_histogram.get(sname, 0) + 1
            if has_shared and sh_gu_scheme is not None and sh_dn_scheme is not None:
                for sid in (sh_gu_scheme, sh_dn_scheme):
                    sname = SCHEME_ID_TO_NAME.get(sid, str(sid))
                    self.plugin_cfg.scheme_histogram[sname] = self.plugin_cfg.scheme_histogram.get(sname, 0) + 1
            self.plugin_cfg.packed_layers += 1

            # Free original unpacked FP16/BF16 expert tensors to reclaim GPU memory before KV pool allocation
            if self.plugin_cfg.free_unpacked_weights:
                layer.w13_weight = nn.Parameter(torch.empty((0,), dtype=w13.dtype, device=dev), requires_grad=False)
                layer.w2_weight = nn.Parameter(torch.empty((0,), dtype=w2.dtype, device=dev), requires_grad=False)
                if has_shared:
                    sh_mod.gate_up_proj.weight = nn.Parameter(
                        torch.empty((0,), dtype=sh_mod.gate_up_proj.weight.dtype, device=dev),
                        requires_grad=False,
                    )
                    sh_mod.down_proj.weight = nn.Parameter(
                        torch.empty((0,), dtype=sh_mod.down_proj.weight.dtype, device=dev),
                        requires_grad=False,
                    )
                    layer._mxmoe_shared_experts = None
                del gates, ups, downs, w13, w2
                torch.cuda.empty_cache()

        def apply(
            self,
            layer: torch.nn.Module,
            dispatch_output: StandardDispatchOutput,
        ):
            x = dispatch_output.hidden_states
            if x.shape[0] == 0:
                return StandardCombineInput(hidden_states=x)
            assert self.mxmoe_layer is not None, "MxMoEFusedMoEMethod.process_weights_after_loading was not called!"
            topk_output = dispatch_output.topk_output
            out = self.mxmoe_layer(x, topk_output.topk_ids, topk_output.topk_weights)
            return StandardCombineInput(hidden_states=out)

    if not _WRAPPER_REGISTERED:
        def _predicate(layer: Any, server_args: Any) -> Optional[MxMoESGLangPluginConfig]:
            cfg = _ACTIVE_CONFIG
            if cfg is None:
                return None
            mpath = getattr(server_args, "model_path", None) if server_args is not None else None
            if mpath and cfg.resolved_model_path != mpath:
                detected = inspect_prepacked_mxmoe_dir(mpath)
                if detected is not None:
                    _bind_prepacked_meta_to_config(cfg, detected[0], detected[1], str(mpath))
                elif cfg.auto_detect_from_model_path and cfg.qconfig is None and cfg.uniform_scheme_id is None:
                    raise ValueError(
                        f"MxMoE plugin is in 'auto' mode, but --model-path {mpath!r} is not a pre-packed "
                        "MxMoE HuggingFace checkpoint directory (missing config.json['mxmoe_quantization']['packed'])."
                    )
                else:
                    cfg.resolved_model_path = str(mpath)
            return cfg

        def _factory(layer: Any, gpu_method: FusedMoEMethodBase, ctx: MxMoESGLangPluginConfig) -> FusedMoEMethodBase:
            return MxMoEFusedMoEMethod(gpu_method, ctx)

        register_moe_quant_wrapper("mxmoe", _predicate, _factory, priority=5)
        _WRAPPER_REGISTERED = True

    return _ACTIVE_CONFIG
