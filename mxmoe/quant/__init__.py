"""Public API for MxMoE quantization and calibration.

The package deliberately keeps import-time work minimal. Public objects are loaded
from their implementation modules on first access so that ``import mxmoe.quant`` does
not import PyTorch, Transformers, dataset loaders, or change CUDA math settings.
"""

from __future__ import annotations

from importlib import import_module


_EXPORT_MODULES = {
    # Architecture adapters and data/model helpers.
    "ALL_SCHEMES": "mxmoe.quant.arch",
    "BLOCKS": "mxmoe.quant.arch",
    "DENSE_FALLBACK_SCHEME": "mxmoe.quant.arch",
    "MODEL_REGISTRY": "mxmoe.quant.arch",
    "MXMOE_ROOT": "mxmoe.quant.arch",
    "POOL_PERF6": "mxmoe.quant.arch",
    "POOL_PERF7": "mxmoe.quant.arch",
    "MoEArchAdapter": "mxmoe.quant.arch",
    "MxScheme": "mxmoe.quant.arch",
    "_StopBeforeFFN": "mxmoe.quant.arch",
    "_patch_dynamic_cache_compat": "mxmoe.quant.arch",
    "calib_loss_filename": "mxmoe.quant.arch",
    "capture_layer0_inputs": "mxmoe.quant.arch",
    "fuse_and_rotate_model": "mxmoe.quant.arch",
    "load_model_cpu": "mxmoe.quant.arch",
    "load_wikitext2": "mxmoe.quant.arch",
    "random_hadamard_matrix": "mxmoe.quant.arch",
    "replay_layer_inplace": "mxmoe.quant.arch",
    "resolve_cuda_device": "mxmoe.quant.arch",
    "resolve_model_path": "mxmoe.quant.arch",
    "resolve_out_root": "mxmoe.quant.arch",
    # GPTQ/GPTAQ solvers.
    "GPTQ": "mxmoe.quant.gptq",
    "GPTAQ": "mxmoe.quant.gptaq",
    "_find_params_batched": "mxmoe.quant.batched_gptq",
    "calibrate_moe_layer_gptaq": "mxmoe.quant.gptaq",
    "calibrate_moe_layer_gptq": "mxmoe.quant.batched_gptq",
    "fake_quant_act": "mxmoe.quant.batched_gptq",
    "find_params_batched": "mxmoe.quant.batched_gptq",
    "gptaq_obs_from_up": "mxmoe.quant.gptaq",
    "gptq_obs_from_hinv": "mxmoe.quant.batched_gptq",
    "make_act_pre_hook": "mxmoe.quant.batched_gptq",
    "prepare_hinv_batched": "mxmoe.quant.batched_gptq",
    "prepare_up_batched": "mxmoe.quant.gptaq",
    # Grouped fake-quantized inference.
    "BankSpec": "mxmoe.quant.fake_quant",
    "FastFakeQuantMoEBlock": "mxmoe.quant.fake_quant",
    "install_weight_banks": "mxmoe.quant.fake_quant",
    "replace_expert_blocks": "mxmoe.quant.fake_quant",
    # MILP allocation.
    "ProblemShape": "mxmoe.quant.milp_solver",
    "compute_layer_workloads_and_costs": "mxmoe.quant.milp_solver",
    "get_scheme_candidate_tiles": "mxmoe.quant.milp_solver",
    "solve_layer_exact_mxmoe": "mxmoe.quant.milp_solver",
    "solve_qconfig_for_r": "mxmoe.quant.milp_solver",
    "summarize_solved_allocation": "mxmoe.quant.milp_solver",
    # End-to-end profiling, packing, and evaluation pipeline.
    "build_parser": "mxmoe.quant.pipeline",
    "capture_layer_moe_dispatch": "mxmoe.quant.pipeline",
    "export_packed_hf_checkpoint": "mxmoe.quant.pipeline",
    "main": "mxmoe.quant.pipeline",
    "profile_dense_layer_all_schemes": "mxmoe.quant.pipeline",
    "profile_moe_layer_all_schemes": "mxmoe.quant.pipeline",
    "quantize_and_eval_ppl_streaming": "mxmoe.quant.pipeline",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
