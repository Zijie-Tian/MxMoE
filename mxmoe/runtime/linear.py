from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from .ops import (
    SCHEME_FP16,
    SCHEME_ID_TO_NAME,
    SCHEME_SPECS,
    fake_quant_act_ref,
    load_mxmoe_runtime_ext,
    qcfg_dict_to_scheme_id,
    qcfg_str_to_scheme_id,
    quantize_and_pack_weight,
)


def _round_up_128(x: int) -> int:
    return ((int(x) + 127) // 128) * 128


class MxMoELinearWorkspace:
    """Shared, CUDA-Graph-safe scratch workspace for `MxMoEQuantLinear` modules."""

    def __init__(
        self,
        max_tokens: int = 8192,
        max_in_features: int = 4096,
        max_out_features_pad: int = 4096,
        device: Union[torch.device, str] = "cuda",
    ):
        self.max_tokens = 0
        self.max_in_features = 0
        self.max_out_features_pad = 0
        self.device = torch.device(device)
        self.ensure_capacity(max_tokens, max_in_features, max_out_features_pad)

    def ensure_capacity(self, num_tokens: int, in_features: int, out_features_pad: int) -> None:
        if (
            num_tokens <= self.max_tokens
            and in_features <= self.max_in_features
            and out_features_pad <= self.max_out_features_pad
        ):
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Cannot grow MxMoELinearWorkspace during CUDA Graph capture "
                f"(needed ({num_tokens}, {in_features}, {out_features_pad}) > "
                f"allocated ({self.max_tokens}, {self.max_in_features}, {self.max_out_features_pad}))!"
            )

        M = max(int(num_tokens), self.max_tokens, 1)
        K = max(_round_up_128(in_features), self.max_in_features, 128)
        N = max(_round_up_128(out_features_pad), self.max_out_features_pad, 128)

        opts = dict(dtype=torch.float16, device=self.device)
        self.ws_act = torch.empty((M, K), **opts)
        self.ws_scale_a = torch.empty((M * (K // 128),), **opts)
        self.ws_out_fp16 = torch.empty((M, N), **opts)

        self.max_tokens = M
        self.max_in_features = K
        self.max_out_features_pad = N


class MxMoEQuantLinear(nn.Module):
    """Real hardware bit-packed quantized Linear layer (`W4A16`, `W4A4`, `W2A16`, `W2A4`, etc.)
    backed by MxMoE's SM80 Tensor Core & Slice-K Decode CUDA kernels.

    Supports unaligned `out_features` (e.g. `kv_a_proj_with_mqa` `576 -> 640`),
    both `bfloat16` and `float16` inputs/outputs, CUDA Graph capture & replay,
    and SGLang's `(output, None)` tuple return convention (`return_tuple=True`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        scheme: Union[int, str, dict],
        workspace: Optional[MxMoELinearWorkspace] = None,
        return_tuple: bool = False,
        max_workspace_tokens: int = 8192,
        device: Union[torch.device, str] = "cuda",
    ):
        super().__init__()
        self.ext = load_mxmoe_runtime_ext()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        assert self.in_features % 128 == 0, f"in_features ({self.in_features}) must be divisible by 128"
        self.out_features_pad = _round_up_128(self.out_features)

        if isinstance(scheme, int):
            self.scheme_id = scheme
        elif isinstance(scheme, str):
            self.scheme_id = qcfg_str_to_scheme_id(scheme)
        elif isinstance(scheme, dict):
            self.scheme_id = qcfg_dict_to_scheme_id(scheme)
        else:
            raise TypeError(f"Unsupported scheme: {scheme!r}")

        self.return_tuple = bool(return_tuple)
        self.dev = torch.device(device)

        self.register_buffer("qweight", torch.empty(0, dtype=torch.float16, device=self.dev), persistent=False)
        self.register_buffer("qscale", torch.empty(0, dtype=torch.float16, device=self.dev), persistent=False)
        self.ref_weight: Optional[torch.Tensor] = None

        if workspace is not None:
            workspace.ensure_capacity(1, self.in_features, self.out_features_pad)
            self.workspace = workspace
        else:
            self.workspace = MxMoELinearWorkspace(
                max_tokens=max_workspace_tokens,
                max_in_features=self.in_features,
                max_out_features_pad=self.out_features_pad,
                device=self.dev,
            )

    @property
    def scheme_name(self) -> str:
        return SCHEME_ID_TO_NAME.get(self.scheme_id, str(self.scheme_id))

    @property
    def weight(self) -> torch.Tensor:
        return self.qweight

    @torch.no_grad()
    def pack_from_weight(
        self,
        weight: torch.Tensor,
        Hinv: Optional[torch.Tensor] = None,
        dead_mask: Optional[torch.Tensor] = None,
        keep_reference_weight: bool = False,
    ) -> torch.Tensor:
        """Quantize & hardware-pack `[out_features, in_features]` weight on GPU.
        Returns the exact quantized `[out_features, in_features]` float32 tensor once
        (useful if caller needs to synchronize MLA absorbed `w_kc`/`w_vc`, otherwise discarded).
        """
        assert tuple(weight.shape) == (self.out_features, self.in_features), (
            f"Expected weight shape {(self.out_features, self.in_features)}, got {tuple(weight.shape)}"
        )
        w_gpu = weight.to(device=self.dev)
        if self.out_features_pad > self.out_features:
            pad_rows = self.out_features_pad - self.out_features
            w_pad = torch.zeros((self.out_features_pad, self.in_features), dtype=w_gpu.dtype, device=self.dev)
            w_pad[: self.out_features].copy_(w_gpu)
        else:
            w_pad = w_gpu

        pb, sb, fq_pad = quantize_and_pack_weight(w_pad, self.scheme_id, Hinv=Hinv, dead_mask=dead_mask)
        self.qweight = pb
        self.qscale = sb
        fq_orig = fq_pad[: self.out_features]
        if keep_reference_weight:
            self.ref_weight = fq_orig.clone()
        return fq_orig

    @classmethod
    @torch.no_grad()
    def from_weight(
        cls,
        weight: torch.Tensor,
        scheme: Union[int, str, dict],
        workspace: Optional[MxMoELinearWorkspace] = None,
        return_tuple: bool = False,
        max_workspace_tokens: int = 8192,
        Hinv: Optional[torch.Tensor] = None,
        dead_mask: Optional[torch.Tensor] = None,
        keep_reference_weight: bool = False,
        return_dequant_weight: bool = False,
    ) -> Union["MxMoEQuantLinear", Tuple["MxMoEQuantLinear", torch.Tensor]]:
        N, K = weight.shape
        mod = cls(
            in_features=K,
            out_features=N,
            scheme=scheme,
            workspace=workspace,
            return_tuple=return_tuple,
            max_workspace_tokens=max_workspace_tokens,
            device=weight.device if weight.is_cuda else "cuda",
        )
        fq = mod.pack_from_weight(weight, Hinv=Hinv, dead_mask=dead_mask, keep_reference_weight=keep_reference_weight)
        if return_dequant_weight:
            return mod, fq
        return mod

    def forward(self, x: torch.Tensor):
        orig_shape = x.shape
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, self.in_features)
        if orig_dtype not in (torch.float16, torch.bfloat16):
            x_2d = x_2d.to(torch.float16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        M = x_2d.size(0)
        self.workspace.ensure_capacity(M, self.in_features, self.out_features_pad)
        out_2d = self.ext.linear_forward(
            x_2d,
            self.qweight,
            self.qscale,
            self.scheme_id,
            self.out_features,
            self.out_features_pad,
            self.workspace.ws_act,
            self.workspace.ws_scale_a,
            self.workspace.ws_out_fp16,
        )
        out = out_2d.reshape(*orig_shape[:-1], self.out_features)
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        if self.return_tuple:
            return out, None
        return out

    @torch.no_grad()
    def forward_reference(self, x: torch.Tensor) -> torch.Tensor:
        if self.ref_weight is None:
            raise RuntimeError("Construct MxMoEQuantLinear with keep_reference_weight=True")
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features).to(torch.float16)
        xq = fake_quant_act_ref(x_2d, self.scheme_id, out_dtype=torch.float32)
        y = (xq @ self.ref_weight.float().t()).to(torch.float16)
        return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)
