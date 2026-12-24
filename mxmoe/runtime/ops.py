from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.cpp_extension import load

SCHEME_FP16 = 0
SCHEME_W8A16_G_1_ASYM = 1
SCHEME_W4A16_G_1_ASYM = 2
SCHEME_W4A16_G128_ASYM = 3
SCHEME_W2A16_G128_ASYM = 4
SCHEME_W8A8_G_1_SYM = 5
SCHEME_W4A4_G_1_SYM = 6
SCHEME_W4A4_G128_SYM = 7
SCHEME_W8A16_G128_ASYM = 8
SCHEME_W2A4_G128_SYM = 9

SCHEME_NAME_TO_ID: Dict[str, int] = {
    "fp16": SCHEME_FP16,
    "w16a16": SCHEME_FP16,
    "w8a16_g-1_asym": SCHEME_W8A16_G_1_ASYM,
    "w4a16_g-1_asym": SCHEME_W4A16_G_1_ASYM,
    "w4a16_g128_asym": SCHEME_W4A16_G128_ASYM,
    "w2a16_g128_asym": SCHEME_W2A16_G128_ASYM,
    "w8a8_g-1_sym": SCHEME_W8A8_G_1_SYM,
    "w4a4_g-1_sym": SCHEME_W4A4_G_1_SYM,
    "w4a4_g128_sym": SCHEME_W4A4_G128_SYM,
    "w8a16_g128_asym": SCHEME_W8A16_G128_ASYM,
    "w2a4_g128_sym": SCHEME_W2A4_G128_SYM,
}

SCHEME_ID_TO_NAME: Dict[int, str] = {
    v: k for k, v in SCHEME_NAME_TO_ID.items() if k != "w16a16"
}

SCHEME_SPECS: Dict[int, Tuple[int, int, int, bool]] = {
    # scheme_id: (w_bits, a_bits, gsize, sym)
    SCHEME_FP16: (16, 16, -1, True),
    SCHEME_W8A16_G_1_ASYM: (8, 16, -1, False),
    SCHEME_W4A16_G_1_ASYM: (4, 16, -1, False),
    SCHEME_W4A16_G128_ASYM: (4, 16, 128, False),
    SCHEME_W2A16_G128_ASYM: (2, 16, 128, False),
    SCHEME_W8A8_G_1_SYM: (8, 8, -1, True),
    SCHEME_W4A4_G_1_SYM: (4, 4, -1, True),
    SCHEME_W4A4_G128_SYM: (4, 4, 128, True),
    SCHEME_W8A16_G128_ASYM: (8, 16, 128, False),
    SCHEME_W2A4_G128_SYM: (2, 4, 128, True),
}

_EXT_MODULE = None


def _ensure_valid_cuda_home() -> None:
    import torch.utils.cpp_extension as cpp_ext

    cur = os.environ.get("CUDA_HOME") or getattr(cpp_ext, "CUDA_HOME", None)
    if cur and (Path(cur) / "bin" / "nvcc").is_file():
        return

    candidates = []
    if torch.version.cuda:
        candidates.append(Path(f"/usr/local/cuda-{torch.version.cuda}"))
        major = str(torch.version.cuda).split(".")[0]
        for minor in ("8", "6", "4", "2", "1", "0"):
            candidates.append(Path(f"/usr/local/cuda-{major}.{minor}"))
        candidates.append(Path(f"/usr/local/cuda-{major}"))
    candidates.append(Path("/usr/local/cuda"))
    for cand in candidates:
        if (cand / "bin" / "nvcc").is_file():
            os.environ["CUDA_HOME"] = str(cand)
            cpp_ext.CUDA_HOME = str(cand)
            return


def load_mxmoe_runtime_ext(verbose: bool = False):
    """Compile (with Ninja build cache) and load `mxmoe_runtime_ext` targeting SM80."""
    import sys

    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE

    _ensure_valid_cuda_home()

    here = Path(__file__).resolve().parent
    mxmoe_root = here.parent.parent
    csrc_file = here / "csrc" / "mxmoe_runtime.cu"
    inc_dir = mxmoe_root / "mxmoe" / "kernels" / "src" / "include"
    src_dir = mxmoe_root / "mxmoe" / "kernels" / "src"

    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    pt_tag = torch.__version__.split("+")[0].replace(".", "")
    cu_tag = (torch.version.cuda or "cpu").replace(".", "")
    if py_tag == "py312" and pt_tag == "260" and cu_tag == "124":
        build_dir = mxmoe_root / "build" / "mxmoe_runtime_ext"
    else:
        build_dir = mxmoe_root / "build" / f"mxmoe_runtime_ext_{py_tag}_pt{pt_tag}_cu{cu_tag}"
    build_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")

    _EXT_MODULE = load(
        name="mxmoe_runtime_ext",
        sources=[str(csrc_file)],
        extra_include_paths=[str(inc_dir), str(src_dir)],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "-DCOMPUTE_ARCH=80",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-gencode=arch=compute_80,code=sm_80",
        ],
        build_directory=str(build_dir),
        verbose=verbose,
    )
    if torch.cuda.is_available():
        _EXT_MODULE.init_kernels()
    return _EXT_MODULE


def qcfg_str_to_scheme_id(name: str) -> int:
    key = name.strip().lower()
    if key not in SCHEME_NAME_TO_ID:
        raise KeyError(f"Unsupported MxMoE scheme {name!r}; supported={list(SCHEME_NAME_TO_ID)}")
    return SCHEME_NAME_TO_ID[key]


def qcfg_dict_to_scheme_id(d: dict) -> int:
    w_bits = int(d["w_bits"])
    a_bits = int(d["a_bits"])
    w_gsize = int(d.get("w_gsize", -1))
    w_sym = bool(d.get("w_sym", w_bits == a_bits))
    if w_bits >= 16 and a_bits >= 16:
        return SCHEME_FP16
    sym_str = "sym" if w_sym else "asym"
    key = f"w{w_bits}a{a_bits}_g{w_gsize}_{sym_str}"
    return qcfg_str_to_scheme_id(key)


def packed_weight_and_scale_shapes(
    out_features: int,
    in_features: int,
    scheme_id: int,
) -> Tuple[Tuple[int, int], Optional[Tuple[int]]]:
    """Return `(qweight_shape, qscale_shape)` (both `torch.float16` containers)
    for a linear weight `[out_features, in_features]` packed under `scheme_id`.
    For `SCHEME_FP16`, `qscale_shape` is `None`.
    """
    N = int(out_features)
    K = int(in_features)
    sid = int(scheme_id)
    if sid == SCHEME_FP16:
        return (N, K), None

    if sid not in SCHEME_SPECS:
        raise KeyError(f"Unsupported MxMoE scheme_id: {sid}")
    w_bits, a_bits, gsize, sym = SCHEME_SPECS[sid]
    assert N % 128 == 0 and K % 128 == 0, f"MxMoE requires N ({N}) and K ({K}) divisible by 128"
    gs = K if gsize == -1 else gsize
    assert K % gs == 0
    n_group = K // gs
    pack_num = 16 // w_bits

    if sid == SCHEME_W2A4_G128_SYM:
        return (N // 2, K // 4), (n_group * N,)

    if a_bits == 16:
        assert not sym
        return (N // pack_num, K), (n_group * N * 2,)
    else:
        assert sym
        return (N, K // pack_num), (n_group * N,)


@torch.no_grad()
def gptq_quantize_and_pack_batched(
    W_orig: torch.Tensor,
    Hinv: torch.Tensor,
    dead_mask: Optional[torch.Tensor],
    scheme_id: int,
    gptq_blocksize: int = 128,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Vectorized Hessian-compensated GPTQ quantization + direct GPU bit-packing
    across a batch of `B` expert matrices `[B, N, K]`.

    Produces real hardware-packed `(packed_b, scale_zp_b)` pairs directly from
    integer codes `q_int` and FP16-rounded `(scale, zp_min)` — zero fake-quant
    weight tensors are materialized or returned.
    """
    assert W_orig.is_cuda and W_orig.dim() == 3, f"Expected 3D CUDA tensor [B, N, K], got {tuple(W_orig.shape)}"
    B, N, K = W_orig.shape
    sid = int(scheme_id)
    if sid == SCHEME_FP16:
        empty_s = torch.empty((0,), dtype=torch.float16, device=W_orig.device)
        return [(W_orig[b].to(torch.float16).contiguous(), empty_s) for b in range(B)]

    ext = load_mxmoe_runtime_ext()
    w_bits, _, gsize, sym = SCHEME_SPECS[sid]
    gs = K if gsize == -1 else gsize
    assert K % gs == 0
    n_group = K // gs
    maxq = float((1 << w_bits) - 1)
    qmin_code = -float(1 << (w_bits - 1)) if sym else 0.0
    qmax_code = float((1 << (w_bits - 1)) - 1) if sym else maxq

    def _find_qparams_3d(x_3d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zeros = torch.zeros((x_3d.shape[0], x_3d.shape[1]), dtype=torch.float32, device=x_3d.device)
        xmin = torch.minimum(x_3d.amin(dim=-1), zeros)
        xmax = torch.maximum(x_3d.amax(dim=-1), zeros)
        if sym and w_bits == 2:
            raw_scale = torch.maximum((-xmin) / 2.0, xmax)
            raw_scale = torch.where(raw_scale == 0, torch.ones_like(raw_scale), raw_scale)
            raw_zp_min = torch.zeros_like(raw_scale)
            return raw_scale.to(torch.float16).float(), raw_zp_min.to(torch.float16).float()
        if sym:
            xmax = torch.maximum(xmin.abs(), xmax)
            xmin = torch.where(xmin < 0, -xmax, xmin)
        all_zero = (xmin == 0) & (xmax == 0)
        xmin = torch.where(all_zero, torch.full_like(xmin, -1.0), xmin)
        xmax = torch.where(all_zero, torch.full_like(xmax, 1.0), xmax)
        raw_scale = (xmax - xmin) / maxq
        if sym:
            raw_zp_min = torch.zeros_like(raw_scale)
        else:
            zero_int = torch.round(-xmin / raw_scale)
            raw_zp_min = -zero_int * raw_scale
        # Round to FP16 so GPTQ column error feedback matches exact hardware FP16 scale/zp
        return raw_scale.to(torch.float16).float(), raw_zp_min.to(torch.float16).float()

    W = W_orig.float().clone()
    if dead_mask is not None and dead_mask.any():
        W = W.masked_fill(dead_mask.unsqueeze(1), 0.0)

    q_int_all = torch.empty((B, N, K), dtype=torch.int32, device=W.device)
    scale_all = torch.empty((B, N, n_group), dtype=torch.float32, device=W.device)
    zp_min_all = torch.empty((B, N, n_group), dtype=torch.float32, device=W.device)

    if gsize == -1:
        s_cur, z_min_cur = _find_qparams_3d(W)
        scale_all[:, :, 0] = s_cur
        zp_min_all[:, :, 0] = z_min_cur
    else:
        assert gsize == gptq_blocksize == 128
        s_cur = z_min_cur = None

    for g_idx, i1 in enumerate(range(0, K, gptq_blocksize)):
        i2 = min(i1 + gptq_blocksize, K)
        count = i2 - i1
        W1 = W[:, :, i1:i2].clone()
        Err1 = torch.empty_like(W1)
        Hinv1 = Hinv[:, i1:i2, i1:i2]

        if gsize != -1:
            s_cur, z_min_cur = _find_qparams_3d(W1)
            scale_all[:, :, g_idx] = s_cur
            zp_min_all[:, :, g_idx] = z_min_cur

        safe_s = torch.where(s_cur == 0, torch.ones_like(s_cur), s_cur)
        for i in range(count):
            w_col = W1[:, :, i]
            d = Hinv1[:, i, i].unsqueeze(1)
            q_code = torch.clamp(torch.round((w_col - z_min_cur) / safe_s), qmin_code, qmax_code)
            q_int_all[:, :, i1 + i] = q_code.to(torch.int32)
            q_deq = q_code * s_cur + z_min_cur
            err1 = (w_col - q_deq) / d
            W1[:, :, i:] -= err1.unsqueeze(2) * Hinv1[:, i, i:].unsqueeze(1)
            Err1[:, :, i] = err1

        if i2 < K:
            W[:, :, i2:] -= torch.bmm(Err1, Hinv[:, i1:i2, i2:])

    del W
    out_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for b in range(B):
        pb, sb = ext.pack_int_weight(q_int_all[b], scale_all[b], zp_min_all[b], sid)
        out_pairs.append((pb, sb))
    return out_pairs


@torch.no_grad()
def fake_quant_act_ref(x: torch.Tensor, scheme_id: int, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Exact PyTorch reference matching CUDA `quantize_or_copy_row_cta256`."""
    _, a_bits, gsize, a_sym = SCHEME_SPECS[scheme_id]
    x_h = x.to(torch.float16)
    if a_bits >= 16:
        return x_h.to(out_dtype)
    assert a_sym, "MxMoE activation quantization is symmetric"
    orig_shape = x_h.shape
    gs = orig_shape[-1] if gsize == -1 else gsize
    xr = x_h.reshape(-1, gs).float()
    qmax = float((1 << (a_bits - 1)) - 1)
    gmax = xr.abs().amax(dim=-1, keepdim=True)
    # Round scale to FP16 exactly as QuantTileA / scale_a_buf stores FP16 scales
    scale_h = (gmax / qmax).to(torch.float16)
    scale_f = scale_h.float()
    safe_scale = torch.where(scale_f == 0, torch.ones_like(scale_f), scale_f)
    q = torch.where(scale_f == 0, torch.zeros_like(xr), torch.clamp(torch.round(xr / safe_scale), -qmax, qmax))
    return (q * scale_f).to(out_dtype).reshape(orig_shape)


@torch.no_grad()
def find_weight_qparams(
    weight: torch.Tensor,
    w_bits: int,
    gsize: int,
    sym: bool,
    gptq_grid: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Compute (xr [N, n_group, gs], scale [N, n_group], zp_min [N, n_group], qmin, qmax)."""
    assert weight.dim() == 2
    N, K = weight.shape
    gs = K if gsize == -1 else gsize
    assert K % gs == 0
    n_group = K // gs
    xr = weight.float().reshape(N, n_group, gs)

    if sym and w_bits == 2:
        # Full 4-level signed 2-bit two's complement grid {-2, -1, 0, 1}
        qmin = -2.0
        qmax = 1.0
        zeros = torch.zeros((N, n_group), dtype=torch.float32, device=weight.device)
        xmin = torch.minimum(xr.amin(dim=-1), zeros)
        xmax = torch.maximum(xr.amax(dim=-1), zeros)
        scale = torch.maximum((-xmin) / 2.0, xmax)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        zp_min = torch.zeros_like(scale)
        return xr, scale, zp_min, qmin, qmax

    if sym and not gptq_grid:
        qmax = float((1 << (w_bits - 1)) - 1)
        qmin = -qmax
        amax = xr.abs().amax(dim=-1)
        scale = amax / qmax
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        zp_min = torch.zeros_like(scale)
        return xr, scale, zp_min, qmin, qmax

    # GPTQ grid (`_find_params_batched`) or asymmetric RTN
    maxq = float((1 << w_bits) - 1)
    zeros = torch.zeros((N, n_group), dtype=torch.float32, device=weight.device)
    xmin = torch.minimum(xr.amin(dim=-1), zeros)
    xmax = torch.maximum(xr.amax(dim=-1), zeros)
    if sym:
        xmax = torch.maximum(xmin.abs(), xmax)
        xmin = torch.where(xmin < 0, -xmax, xmin)
    all_zero = (xmin == 0) & (xmax == 0)
    xmin = torch.where(all_zero, torch.full_like(xmin, -1.0), xmin)
    xmax = torch.where(all_zero, torch.full_like(xmax, 1.0), xmax)
    scale = (xmax - xmin) / maxq
    if sym:
        # [-2^(b-1), 2^(b-1)-1] signed grid
        qmin = -float(1 << (w_bits - 1))
        qmax = float((1 << (w_bits - 1)) - 1)
        zp_min = torch.zeros_like(scale)
    else:
        zero_int = torch.round(-xmin / scale)
        zp_min = -zero_int * scale
        qmin = 0.0
        qmax = maxq
    return xr, scale, zp_min, qmin, qmax


@torch.no_grad()
def quantize_and_pack_weight(
    weight: torch.Tensor,
    scheme_id: int,
    Hinv: Optional[torch.Tensor] = None,
    dead_mask: Optional[torch.Tensor] = None,
    gptq_blocksize: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize (via RTN or exact Hessian-compensated GPTQ if `Hinv` is provided)
    and pack `[N, K]` weight into MxMoE hardware format.

    Returns:
        packed_b: CUDA FP16 tensor (`[N, K]` for FP16, `[N/pack, K]` for WxA16, `[N, K/pack]` for WxAx)
        scale_zp_b: CUDA FP16 tensor (empty for FP16, `[n_group*N*2]` for WxA16 asym, `[n_group*N]` for WxAx sym)
        fake_quant_w: CUDA FP16 tensor `[N, K]` matching exact hardware dequantization semantics!
    """
    assert weight.is_cuda and weight.dim() == 2
    ext = load_mxmoe_runtime_ext()
    N, K = weight.shape

    if scheme_id == SCHEME_FP16:
        w_h = weight.to(torch.float16).contiguous()
        empty_s = torch.empty((0,), dtype=torch.float16, device=weight.device)
        return w_h, empty_s, w_h

    w_bits, _, gsize, sym = SCHEME_SPECS[scheme_id]
    gs = K if gsize == -1 else gsize
    n_group = K // gs

    if Hinv is None:
        # Fast RTN quantization
        xr, scale, zp_min, qmin, qmax = find_weight_qparams(weight, w_bits, gsize, sym, gptq_grid=False)
        scale_h = scale.to(torch.float16)
        zp_h = zp_min.to(torch.float16)
        scale_f = scale_h.float()
        zp_f = zp_h.float()
        safe_s = torch.where(scale_f == 0, torch.ones_like(scale_f), scale_f)
        q_int = torch.clamp(torch.round((xr - zp_f.unsqueeze(-1)) / safe_s.unsqueeze(-1)), qmin, qmax).to(torch.int32)
        fq_f32 = (q_int.float() * scale_f.unsqueeze(-1) + zp_f.unsqueeze(-1)).reshape(N, K)
        # WxA16 dequantizes weights to FP16 registers before MMA_FP16_FP32; WxAx accumulates int32 then scales in FP32!
        fq = fq_f32.to(torch.float16) if not sym else fq_f32
        packed_b, scale_zp_b = ext.pack_int_weight(q_int.reshape(N, K), scale_f, zp_f, int(scheme_id))
        return packed_b, scale_zp_b, fq

    # Exact GPTQ quantization matching `scripts/mxmoe_calib.py:gptq_obs_from_hinv`
    W = weight.float().clone()
    if dead_mask is not None and dead_mask.any():
        W = W.masked_fill(dead_mask.unsqueeze(0), 0.0)

    q_int_all = torch.empty((N, K), dtype=torch.int32, device=weight.device)
    scale_all = torch.empty((N, n_group), dtype=torch.float32, device=weight.device)
    zp_min_all = torch.empty((N, n_group), dtype=torch.float32, device=weight.device)

    maxq = float((1 << w_bits) - 1)
    if gsize == -1:
        _, s0, z0, _, _ = find_weight_qparams(W, w_bits, -1, sym, gptq_grid=True)
        # Round scale & zp_min to FP16 so GPTQ error feedback compensates exact hardware FP16 scale/zp!
        s_cur = s0[:, 0].to(torch.float16).float()
        z_min_cur = z0[:, 0].to(torch.float16).float()
        scale_all[:, 0] = s_cur
        zp_min_all[:, 0] = z_min_cur
    else:
        assert gsize == gptq_blocksize == 128
        s_cur = z_min_cur = None

    qmin_code = -float(1 << (w_bits - 1)) if sym else 0.0
    qmax_code = float((1 << (w_bits - 1)) - 1) if sym else maxq

    Q = torch.empty_like(W)
    for g_idx, i1 in enumerate(range(0, K, gptq_blocksize)):
        i2 = min(i1 + gptq_blocksize, K)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        if gsize != -1:
            _, sg, zg, _, _ = find_weight_qparams(W1, w_bits, gsize, sym, gptq_grid=True)
            s_cur = sg[:, 0].to(torch.float16).float()
            z_min_cur = zg[:, 0].to(torch.float16).float()
            scale_all[:, g_idx] = s_cur
            zp_min_all[:, g_idx] = z_min_cur

        safe_s = torch.where(s_cur == 0, torch.ones_like(s_cur), s_cur)
        for i in range(count):
            w_col = W1[:, i]
            d = Hinv1[i, i]
            q_code = torch.clamp(torch.round((w_col - z_min_cur) / safe_s), qmin_code, qmax_code)
            q_int_all[:, i1 + i] = q_code.to(torch.int32)
            q_deq = q_code * s_cur + z_min_cur
            Q1[:, i] = q_deq
            err1 = (w_col - q_deq) / d
            W1[:, i:] -= err1.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        if i2 < K:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    packed_b, scale_zp_b = ext.pack_int_weight(q_int_all, scale_all, zp_min_all, int(scheme_id))
    return packed_b, scale_zp_b, (Q.to(torch.float16) if not sym else Q)
