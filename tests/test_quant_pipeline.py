"""CPU regression tests for the public calibration API and layer replay."""

import inspect
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mxmoe.quant import BankSpec, build_parser, install_weight_banks, quantize_and_eval_ppl_streaming
from mxmoe.quant import fake_quant


def test_package_import_has_no_quantizer_side_effects():
    subprocess.run(
        [sys.executable, "-c", (
            "import sys, mxmoe.quant\n"
            "assert not {'mxmoe.quant.gptq', 'mxmoe.quant.gptaq', 'mxmoe.quant.pipeline', "
            "'transformers', 'datasets', 'torch'}.intersection(sys.modules)"
        )],
        cwd=ROOT,
        check=True,
    )


def test_gptq_defaults_and_positional_compatibility():
    parser = build_parser()
    assert parser.parse_args(["profile"]).quant_method == "gptq"
    assert parser.parse_args(["eval_ref", "--mode", "fp16"]).mode == "fp16"
    for argv in (["--quant-method", "gptaq", "profile"], ["profile", "--quant-method", "gptaq"]):
        args = parser.parse_args(argv)
        assert args.quant_method == "gptaq" and args.gptaq_alpha == 0.25

    signature = inspect.signature(quantize_and_eval_ppl_streaming)
    bound = signature.bind(
        None, None, None, "ds2", None, None, False, 128, 4096, 42, 0.01,
        Path("cache"), "cuda:0", None, True, "source", {"experiment": "legacy"},
    )
    bound.apply_defaults()
    assert bound.arguments["cache_dir"] == Path("cache")
    assert bound.arguments["device"] == "cuda:0"
    assert bound.arguments["extra_quant_meta"] == {"experiment": "legacy"}
    assert bound.arguments["quant_method"] == "gptq"


class _Block(nn.Module):
    """Make the propagated state reveal which bank was used at the previous layer."""

    def __init__(self):
        super().__init__()
        self.weight_banks = {}
        self.a4_clip_ratio = 1.0

    def add_weight_bank(self, name, *weights, **kwargs):
        self.weight_banks[name] = weights

    def forward(self, x):
        return x + {"_reference": 1, "w4": 4, "w8": 8}[self.active_w_bank]

    def route(self, x):
        raise AssertionError("The solver is stubbed for this replay test")


def test_multiple_banks_keep_separate_reference_and_quantized_inputs():
    blocks = {0: _Block(), 1: _Block()}
    model = SimpleNamespace(model=SimpleNamespace(layers=list(blocks.values())))
    masters = {i: (torch.zeros(1),) * 4 for i in blocks}
    initial = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    specs = [BankSpec("w4", 4, -1, 4), BankSpec("w8", 8, -1, 8)]

    def run(method, propagate_gptq):
        seen = []

        def solve(**kw):
            x = kw["u_q"] if method == "gptaq" else kw["u_in"]
            ref = kw.get("u_fp", x)
            seen.append((ref.clone(), x.clone()))
            return masters[0]

        layer_weights = masters.copy()
        with patch.object(fake_quant, "capture_layer0_inputs", return_value=(initial.clone(), {})), \
             patch.object(fake_quant, "calibrate_moe_layer_" + method, side_effect=solve):
            install_weight_banks(
                model, blocks, layer_weights, specs, torch.device("cpu"), method=method,
                trainloader=[torch.zeros(1)], propagate_gptq=propagate_gptq, offload=False,
                release_masters=not propagate_gptq,
            )
        assert set(layer_weights) == (set(masters) if propagate_gptq else set())
        assert len(seen) == 4
        for block in blocks.values():
            assert set(block.weight_banks) == {"w4", "w8"}
            assert not block._forward_pre_hooks
        return seen

    flat = initial.flatten(0, 1)
    for method, propagate in (("gptaq", False), ("gptq", True), ("gptq", False)):
        seen = run(method, propagate)
        for index, increment in enumerate((4, 8)):
            ref, quant = seen[index + 2]
            expected = increment if method == "gptaq" or propagate else 1
            assert torch.equal(quant, flat + expected)
            if method == "gptaq":
                assert torch.equal(ref, flat + 1)


def test_replay_removes_capture_hook_on_error():
    block = _Block()
    layer = nn.Sequential(block)
    block.active_w_bank = "missing"
    try:
        fake_quant._replay(layer, torch.zeros(1, 2, 2), {}, torch.device("cpu"), capture=block)
    except KeyError as exc:
        assert exc.args == ("missing",)
    else:
        raise AssertionError("Expected the forward error to propagate")
    assert not block._forward_pre_hooks


def test_accuracy_path_rounds_scales_to_fp16():
    from mxmoe.quant.fp16_scale import (
        fake_quant_act_fp16_scale,
        gptq_fake_quant_sym_batched_fp16_scale,
    )

    # Identity Hessian removes column-to-column feedback, leaving only the
    # signed integer grid and the scale rounding used by the accuracy suite.
    weights = torch.linspace(-1.23, 1.67, 512).view(1, 2, 256)
    hinv = torch.eye(256).unsqueeze(0)
    for bits in (4, 8):
        high = (1 << (bits - 1)) - 1
        for group in (-1, 128):
            grouped = weights.reshape(-1, weights.shape[-1] if group == -1 else group)
            peak = grouped.abs().amax(dim=1, keepdim=True)
            w_scale = (2 * peak / (2**bits - 1)).half().float()
            expected_w = (grouped / w_scale).round().clamp(-high - 1, high) * w_scale
            actual_w = gptq_fake_quant_sym_batched_fp16_scale(weights, hinv, None, bits, group)
            assert torch.equal(actual_w, expected_w.view_as(weights))

            a_scale = (peak * 0.95 / high).half().float()
            expected_a = (grouped / a_scale).round().clamp(-high, high) * a_scale
            actual_a = fake_quant_act_fp16_scale(weights, bits, group, clip_ratio=0.95)
            assert torch.equal(actual_a, expected_a.view_as(weights))
