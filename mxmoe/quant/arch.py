"""Architecture-neutral MoE adapter, scheme registry, data loading, and offline Hadamard rotation for MxMoE."""

from __future__ import annotations

import math
import os
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MXMOE_ROOT = Path(__file__).resolve().parent.parent.parent
BLOCKS = ("gate", "up", "down")

MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "ds2": {
        "hf_repo": "deepseek-ai/DeepSeek-V2-Lite",
        "local_name": "DeepSeek-V2-Lite",
        "env_var": "MXMOE_MODEL_DS2",
    },
    "qwen2_moe": {
        "hf_repo": "Qwen/Qwen1.5-MoE-A2.7B",
        "local_name": "Qwen1.5-MoE-A2.7B",
        "env_var": "MXMOE_MODEL_QWEN2_MOE",
    },
    "qwen2_moe_57b": {
        "hf_repo": "Qwen/Qwen2-57B-A14B-Instruct",
        "local_name": "Qwen2-57B-A14B-Instruct",
        "env_var": "MXMOE_MODEL_QWEN2_MOE_57B",
    },
    "mixtral": {
        "hf_repo": "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "local_name": "Mixtral-8x7B-Instruct-v0.1",
        "env_var": "MXMOE_MODEL_MIXTRAL",
    },
}


class _StopBeforeFFN(Exception):
    """Internal signal to stop layer replay immediately after capturing FFN input & routing."""


def resolve_cuda_device(device_str: str = "cuda:0", require_gpu_uuid: Optional[str] = None) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    dev = torch.device(device_str)
    idx = dev.index if dev.index is not None else 0
    props = torch.cuda.get_device_properties(idx)
    if require_gpu_uuid is not None:
        uuid_str = str(getattr(props, "uuid", ""))
        if uuid_str != require_gpu_uuid:
            raise RuntimeError(
                f"Visible GPU {idx} UUID {uuid_str!r} != required UUID {require_gpu_uuid!r} ({props.name})!"
            )
    return dev


def resolve_model_path(model_id: str, model_path: Optional[str] = None) -> str:
    if model_path:
        return os.path.expanduser(model_path)
    info = MODEL_REGISTRY.get(model_id)
    if info is not None:
        env_val = os.getenv(info["env_var"])
        if env_val:
            return os.path.expanduser(env_val)
        model_root = os.getenv("MODEL_ROOT")
        base_dir = Path(os.path.expanduser(model_root)) if model_root else (Path.home() / "models")
        candidate = base_dir / info["local_name"]
        if candidate.exists():
            return str(candidate)
        return info["hf_repo"]
    return model_id


def resolve_out_root(
    model_id: str,
    out_root: Optional[str] = None,
    default_base: Optional[Path] = None,
) -> Path:
    if out_root:
        return Path(os.path.expanduser(out_root))
    env_base = os.getenv("MXMOE_DEFAULT_OUT_BASE")
    base = Path(default_base) if default_base is not None else (Path(env_base) if env_base else MXMOE_ROOT)
    return base / "outputs" / f"mxmoe_{model_id}"


@dataclass(frozen=True)
class MxScheme:
    name: str          # e.g. "w4a4_g-1_sym", "w4a16_g128_asym"
    w_bits: int
    w_gsize: int       # -1 = per-channel
    w_sym: bool
    a_bits: int        # 16 = no activation quantization
    a_gsize: int       # -1 = per-token
    a_sym: bool

    @property
    def eff_wbits(self) -> float:
        if self.w_gsize == -1:
            return float(self.w_bits)
        return float(self.w_bits) + 32.0 / float(self.w_gsize)

    @property
    def eff_abits(self) -> float:
        if self.a_bits >= 16:
            return 16.0
        if self.a_gsize == -1:
            return float(self.a_bits)
        return (
            float(self.a_bits) + 16.0 / float(self.a_gsize)
            if self.a_sym
            else float(self.a_bits) + 32.0 / float(self.a_gsize)
        )

    @property
    def weight_key(self) -> Tuple[int, int, bool]:
        return (self.w_bits, self.w_gsize, self.w_sym)

    @property
    def calib_qcfg_str(self) -> str:
        g = f"g{self.w_gsize}"
        s = "sym" if self.w_sym else "asym"
        return f"W{self.w_bits}A{self.a_bits}_{g}_{s}"

    def to_qlinear_dict(self) -> dict:
        return {
            "w_bits": self.w_bits,
            "w_gsize": self.w_gsize,
            "w_sym": self.w_sym,
            "w_clip": [1.0, 1.0],
            "a_bits": self.a_bits,
            "a_gsize": self.a_gsize,
            "a_sym": self.a_sym,
            "a_clip": [1.0, 1.0],
        }


ALL_SCHEMES: Dict[str, MxScheme] = {
    "w2a16_g128_asym": MxScheme("w2a16_g128_asym", 2, 128, False, 16, -1, True),
    "w4a16_g-1_asym":  MxScheme("w4a16_g-1_asym",  4, -1,  False, 16, -1, True),
    "w4a16_g128_asym": MxScheme("w4a16_g128_asym", 4, 128, False, 16, -1, True),
    "w8a16_g-1_asym":  MxScheme("w8a16_g-1_asym",  8, -1,  False, 16, -1, True),
    "w4a4_g-1_sym":    MxScheme("w4a4_g-1_sym",    4, -1,  True,  4,  -1, True),
    "w4a4_g128_sym":   MxScheme("w4a4_g128_sym",   4, 128, True,  4,  128, True),
    "w8a8_g-1_sym":    MxScheme("w8a8_g-1_sym",    8, -1,  True,  8,  -1, True),
}

POOL_PERF6 = [
    "w2a16_g128_asym",
    "w4a16_g-1_asym",
    "w4a16_g128_asym",
    "w4a4_g-1_sym",
    "w4a4_g128_sym",
    "w8a8_g-1_sym",
]

POOL_PERF7 = POOL_PERF6 + ["w8a16_g-1_asym"]

DENSE_FALLBACK_SCHEME = ALL_SCHEMES["w4a16_g-1_asym"]


def calib_loss_filename(
    model_id: str,
    scheme: MxScheme,
    nsamples: int = 128,
    seqlen: int = 4096,
    quant_method: str = "gptq",
) -> str:
    qm = quant_method.strip().lower()
    assert qm in ("gptq", "gptaq"), f"Unsupported quant_method: {quant_method!r}"
    return f"{model_id}-MOE-{qm}-had-{scheme.calib_qcfg_str}-wiki2-{nsamples}-{seqlen}-layer_out_norm.json"


class MoEArchAdapter:
    """Architecture-neutral accessor over HuggingFace MoE CausalLM configs & modules."""

    def __init__(self, config):
        self.config = config
        self.model_type: str = config.model_type
        if self.model_type not in ("deepseek_v2", "qwen2_moe", "mixtral"):
            raise NotImplementedError(f"Unsupported MoE model_type: {self.model_type!r}")

        self.num_layers: int = int(config.num_hidden_layers)
        self.hidden_size: int = int(config.hidden_size)
        self.topk: int = int(config.num_experts_per_tok)

        if self.model_type == "deepseek_v2":
            self.n_routed: int = int(config.n_routed_experts)
            self.moe_inter_size: int = int(config.moe_intermediate_size)
            self.num_shared_units: float = float(getattr(config, "n_shared_experts", 0) or 0)
            self.has_shared_module: bool = self.num_shared_units > 0
            self.first_k_dense: int = int(getattr(config, "first_k_dense_replace", 0) or 0)
            self.percentile_ks: Tuple[int, ...] = (1, 4, 8, 16, 32, 48)
        elif self.model_type == "qwen2_moe":
            self.n_routed = int(config.num_experts)
            self.moe_inter_size = int(config.moe_intermediate_size)
            sh_inter = int(getattr(config, "shared_expert_intermediate_size", 0) or 0)
            self.num_shared_units = float(sh_inter) / float(self.moe_inter_size) if sh_inter > 0 else 0.0
            self.has_shared_module = sh_inter > 0
            self.first_k_dense = 0
            self.percentile_ks = (1, 4, 8, 15, 30, 45)
        elif self.model_type == "mixtral":
            self.n_routed = int(config.num_local_experts)
            self.moe_inter_size = int(config.intermediate_size)
            self.num_shared_units = 0.0
            self.has_shared_module = False
            self.first_k_dense = 0
            self.percentile_ks = (1, 2, 4, 6)

    def is_dense_layer(self, layer_idx: int) -> bool:
        return layer_idx < self.first_k_dense

    def first_moe_layer_idx(self) -> int:
        return self.first_k_dense

    def get_ffn_module(self, layer: nn.Module) -> nn.Module:
        if self.model_type == "mixtral":
            return layer.block_sparse_moe
        return layer.mlp

    def get_layer_experts(self, model, layer_idx: int) -> List[nn.Module]:
        layer = model.model.layers[layer_idx]
        ffn = self.get_ffn_module(layer)
        if self.is_dense_layer(layer_idx):
            return [ffn]
        exps = list(ffn.experts)
        if self.model_type == "deepseek_v2" and self.has_shared_module:
            exps.append(ffn.shared_experts)
        elif self.model_type == "qwen2_moe" and self.has_shared_module:
            exps.append(ffn.shared_expert)
        return exps

    def get_expert_linears_dict(self, expert: nn.Module) -> Dict[str, nn.Linear]:
        if self.model_type == "mixtral":
            return {"gate": expert.w1, "up": expert.w3, "down": expert.w2}
        return {"gate": expert.gate_proj, "up": expert.up_proj, "down": expert.down_proj}

    def get_attn_input_linears(self, layer: nn.Module) -> List[nn.Linear]:
        attn = layer.self_attn
        if self.model_type == "deepseek_v2":
            q_in = attn.q_proj if getattr(self.config, "q_lora_rank", None) is None else attn.q_a_proj
            return [q_in, attn.kv_a_proj_with_mqa]
        return [attn.q_proj, attn.k_proj, attn.v_proj]

    def get_attn_output_linears(self, layer: nn.Module) -> List[nn.Linear]:
        return [layer.self_attn.o_proj]

    def get_router_input_params_and_linears(self, layer: nn.Module, layer_idx: int) -> Tuple[List[nn.Linear], List[nn.Parameter]]:
        if self.is_dense_layer(layer_idx):
            return [], []
        ffn = self.get_ffn_module(layer)
        if self.model_type == "deepseek_v2":
            return [], [ffn.gate.weight]
        if self.model_type == "qwen2_moe":
            lins = [ffn.gate]
            if hasattr(ffn, "shared_expert_gate") and ffn.shared_expert_gate is not None:
                lins.append(ffn.shared_expert_gate)
            return lins, []
        if self.model_type == "mixtral":
            return [ffn.gate], []
        return [], []

    def parse_gate_output(self, gate_out) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert raw router forward output into `(topk_idx [T, K], topk_weight [T, K])`."""
        if self.model_type == "deepseek_v2":
            topk_idx, topk_weight, _ = gate_out
            return topk_idx.detach(), topk_weight.detach()

        router_logits = gate_out.detach()
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        topk_weight, topk_idx = torch.topk(probs, k=self.topk, dim=-1)
        norm_prob = True if self.model_type == "mixtral" else bool(getattr(self.config, "norm_topk_prob", False))
        if norm_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_idx, topk_weight

    @torch.no_grad()
    def compute_shared_gate_scale(self, layer: nn.Module, x_chunk: torch.Tensor) -> Optional[torch.Tensor]:
        if self.model_type == "qwen2_moe" and self.has_shared_module:
            ffn = self.get_ffn_module(layer)
            if hasattr(ffn, "shared_expert_gate") and ffn.shared_expert_gate is not None:
                return torch.sigmoid(ffn.shared_expert_gate(x_chunk)).squeeze(-1)
        return None


def _patch_dynamic_cache_compat() -> None:
    from transformers.cache_utils import DynamicCache

    if not hasattr(DynamicCache, "get_max_length"):
        DynamicCache.get_max_length = lambda self: None
    if not hasattr(DynamicCache, "get_usable_length"):
        DynamicCache.get_usable_length = lambda self, new_seq_length, layer_idx=0: self.get_seq_length(layer_idx)


def load_model_cpu(model_id: str, model_path: Optional[str] = None, attn_impl: str = "flash_attention_2"):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    resolved_path = resolve_model_path(model_id, model_path)
    cfg = AutoConfig.from_pretrained(resolved_path, trust_remote_code=True)
    if getattr(cfg, "model_type", None) == "deepseek_v2":
        _patch_dynamic_cache_compat()

    if attn_impl == "flash_attention_2":
        import importlib.util

        if importlib.util.find_spec("flash_attn") is None:
            attn_impl = "eager" if getattr(cfg, "model_type", None) == "deepseek_v2" else "sdpa"

    model = AutoModelForCausalLM.from_pretrained(
        resolved_path,
        config=cfg,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="cpu",
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(resolved_path, trust_remote_code=True)
    adapter = MoEArchAdapter(model.config)
    return model, tokenizer, adapter


def load_wikitext2(
    tokenizer,
    model_id: str,
    nsamples: int = 128,
    seed: int = 42,
    seqlen: int = 4096,
    cache_dir: Optional[Path] = None,
    test_only: bool = False,
):
    if cache_dir is None:
        cache_dir = resolve_out_root(model_id) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    test_cache = cache_dir / f"{model_id}-wiki2-test.pkl"
    train_cache = cache_dir / f"{model_id}-wiki2-train.pkl"

    fallback_dirs = [MXMOE_ROOT / "data" / "cache"]
    extra_cache = os.getenv("MXMOE_CALIB_CACHE")
    if extra_cache:
        fallback_dirs.insert(0, Path(os.path.expanduser(extra_cache)))
    if not test_cache.exists():
        for fd in fallback_dirs:
            cand = fd / f"{model_id}-wiki2-test.pkl"
            if cand.exists():
                test_cache = cand
                break
    if not train_cache.exists():
        for fd in fallback_dirs:
            cand = fd / f"{model_id}-wiki2-train.pkl"
            if cand.exists():
                train_cache = cand
                break

    if test_cache.exists():
        with open(test_cache, "rb") as f:
            testenc = pickle.load(f)
    else:
        from datasets import load_dataset

        testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")["input_ids"]
        with open(cache_dir / f"{model_id}-wiki2-test.pkl", "wb") as f:
            pickle.dump(testenc, f)

    if test_only:
        return None, testenc

    if train_cache.exists():
        with open(train_cache, "rb") as f:
            trainenc = pickle.load(f)
    else:
        from datasets import load_dataset

        traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        trainenc = tokenizer("\n\n".join(traindata["text"]), return_tensors="pt")
        with open(cache_dir / f"{model_id}-wiki2-train.pkl", "wb") as f:
            pickle.dump(trainenc, f)

    rng = random.Random(seed)
    trainloader = []
    total_len = trainenc.input_ids.shape[1]
    for _ in range(nsamples):
        i = rng.randint(0, total_len - seqlen - 1)
        trainloader.append(trainenc.input_ids[:, i : i + seqlen])
    return trainloader, testenc


def _paley_hadamard_28(device: torch.device | str) -> torch.Tensor:
    """Exact 28x28 Hadamard matrix via Paley Type-I construction over GF(3^3) (q=27 ≡ 3 mod 4)."""
    elems = [(a, b, c) for a in range(3) for b in range(3) for c in range(3)]

    def mul_gf27(u, v):
        p0 = u[0] * v[0]
        p1 = u[0] * v[1] + u[1] * v[0]
        p2 = u[0] * v[2] + u[1] * v[1] + u[2] * v[0]
        p3 = u[1] * v[2] + u[2] * v[1]
        p4 = u[2] * v[2]
        r0 = (p0 + 2 * p3) % 3
        r1 = (p1 + p3 + 2 * p4) % 3
        r2 = (p2 + p4) % 3
        return (r0, r1, r2)

    def sub_gf27(u, v):
        return ((u[0] - v[0]) % 3, (u[1] - v[1]) % 3, (u[2] - v[2]) % 3)

    squares = {mul_gf27(e, e) for e in elems if e != (0, 0, 0)}
    q = 27
    Q_mat = torch.zeros((q, q), dtype=torch.float64, device=device)
    for i, ei in enumerate(elems):
        for j, ej in enumerate(elems):
            if i == j:
                continue
            diff = sub_gf27(ei, ej)
            Q_mat[i, j] = 1.0 if diff in squares else -1.0

    H = torch.ones((q + 1, q + 1), dtype=torch.float64, device=device)
    H[1:, 0] = -1.0
    H[1:, 1:] = Q_mat + torch.eye(q, dtype=torch.float64, device=device)
    return H


def random_hadamard_matrix(n: int, seed: int = 42, device: torch.device | str = "cuda:0") -> torch.Tensor:
    """Orthogonal randomized Hadamard matrix Q = H_n @ diag(±1) in float64."""
    if n & (n - 1) == 0:
        H = torch.tensor([[1.0]], dtype=torch.float64, device=device)
        target = n
    elif n % 28 == 0 and ((n // 28) & ((n // 28) - 1) == 0):
        H = _paley_hadamard_28(device)
        target = n
    else:
        raise ValueError(f"Unsupported Hadamard dimension {n} (expected 2^k or 28*2^k).")

    while H.shape[0] < target:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(float(n))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (n,), generator=gen) * 2 - 1).to(dtype=torch.float64, device=device)
    return H * signs.unsqueeze(0)


@torch.no_grad()
def fuse_and_rotate_model(
    model,
    adapter: MoEArchAdapter,
    seed: int = 42,
    device: torch.device | str = "cuda:0",
) -> None:
    """Exact offline RMSNorm fusion + residual Random Hadamard Rotation across MoE architectures."""
    emb_w = model.model.embed_tokens.weight.data
    model.model.embed_tokens.weight.data = (
        emb_w.double() - emb_w.double().mean(dim=-1, keepdim=True)
    ).to(emb_w.dtype)

    def fold_norm(norm_mod: nn.Module, linears: List[nn.Linear], raw_params: Optional[List[nn.Parameter]] = None):
        g = norm_mod.weight.data.double()
        for lin in linears:
            w = lin.weight.data
            lin.weight.data = (w.double() * g.unsqueeze(0)).to(w.dtype)
        if raw_params:
            for p in raw_params:
                p.data = (p.data.double() * g.unsqueeze(0)).to(p.data.dtype)
        norm_mod.weight.data = torch.ones_like(norm_mod.weight.data)

    for layer_i, layer in enumerate(model.model.layers):
        fold_norm(layer.input_layernorm, adapter.get_attn_input_linears(layer))

        experts = adapter.get_layer_experts(model, layer_i)
        gate_ups = []
        for exp in experts:
            d = adapter.get_expert_linears_dict(exp)
            gate_ups.extend([d["gate"], d["up"]])
        r_lins, r_params = adapter.get_router_input_params_and_linears(layer, layer_i)
        fold_norm(layer.post_attention_layernorm, gate_ups + r_lins, r_params)

    if model.lm_head.weight.data.data_ptr() == model.model.embed_tokens.weight.data.data_ptr():
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.data.clone(), requires_grad=False)
    fold_norm(model.model.norm, [model.lm_head])

    Q = random_hadamard_matrix(adapter.hidden_size, seed=seed, device=device)
    Qt = Q.t().contiguous()

    def rot_in(t: torch.Tensor):
        orig_dev, orig_dt = t.device, t.dtype
        t.copy_((t.to(device=device, dtype=torch.float64) @ Q).to(dtype=orig_dt, device=orig_dev))

    def rot_out(t: torch.Tensor):
        orig_dev, orig_dt = t.device, t.dtype
        t.copy_((Qt @ t.to(device=device, dtype=torch.float64)).to(dtype=orig_dt, device=orig_dev))

    rot_in(model.model.embed_tokens.weight.data)
    rot_in(model.lm_head.weight.data)

    for layer_i, layer in enumerate(model.model.layers):
        for lin in adapter.get_attn_input_linears(layer):
            rot_in(lin.weight.data)
        for lin in adapter.get_attn_output_linears(layer):
            rot_out(lin.weight.data)

        r_lins, r_params = adapter.get_router_input_params_and_linears(layer, layer_i)
        for lin in r_lins:
            rot_in(lin.weight.data)
        for p in r_params:
            rot_in(p.data)

        for exp in adapter.get_layer_experts(model, layer_i):
            d = adapter.get_expert_linears_dict(exp)
            rot_in(d["gate"].weight.data)
            rot_in(d["up"].weight.data)
            rot_out(d["down"].weight.data)

    Q = Qt = None
    torch.cuda.empty_cache()


@torch.no_grad()
def capture_layer0_inputs(model, seq_batches: List[torch.Tensor], device: torch.device):
    layers = model.model.layers
    n = len(seq_batches)
    seqlen = seq_batches[0].shape[1]
    hidden = model.config.hidden_size
    dtype = model.model.embed_tokens.weight.dtype
    inps = torch.empty((n, seqlen, hidden), dtype=dtype, device=device)
    cache: dict = {"i": 0}

    use_cache_orig = model.config.use_cache
    model.config.use_cache = False

    class Catcher(nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.mod = mod

        def forward(self, inp, **kwargs):
            inps[cache["i"]].copy_(inp.squeeze(0).to(device))
            cache["i"] += 1
            if cache["i"] == 1:
                cache["attention_mask"] = kwargs.get("attention_mask")
                cache["position_ids"] = kwargs.get("position_ids")
                cache["position_embeddings"] = kwargs.get("position_embeddings")
            raise StopIteration

    def to_dev(x):
        if isinstance(x, torch.Tensor):
            return x.to(device)
        if isinstance(x, (tuple, list)):
            return type(x)(to_dev(v) for v in x)
        return x

    layers[0] = Catcher(layers[0])
    try:
        for ids in seq_batches:
            try:
                model.model(ids)
            except StopIteration:
                pass
    finally:
        layers[0] = layers[0].mod
        model.config.use_cache = use_cache_orig

    kwargs = {
        "attention_mask": to_dev(cache.get("attention_mask")),
        "position_ids": to_dev(cache.get("position_ids")),
        "position_embeddings": to_dev(cache.get("position_embeddings")),
    }
    return inps, kwargs


@torch.no_grad()
def replay_layer_inplace(layer: nn.Module, src_inps: torch.Tensor, dst_outs: torch.Tensor, layer_kwargs: dict):
    kw = {k: v for k, v in layer_kwargs.items() if v is not None}
    for i in range(src_inps.shape[0]):
        out_i = layer(src_inps[i].unsqueeze(0), **kw)
        h_i = out_i[0] if isinstance(out_i, tuple) else out_i
        dst_outs[i].copy_(h_i.squeeze(0))
