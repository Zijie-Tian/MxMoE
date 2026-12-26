"""Exact global Pareto solver for MxMoE's `min L^r * T^(1-r)` objective via Scipy HiGHS MILP."""

from __future__ import annotations

import heapq
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from mxmoe.quant.arch import (
    DENSE_FALLBACK_SCHEME,
    MXMOE_ROOT,
    MxScheme,
    calib_loss_filename,
)


@dataclass
class ProblemShape:
    M: int
    N: int
    K: int

    def num_tiles(self, bm: int, bn: int) -> int:
        return ((self.M + bm - 1) // bm) * ((self.N + bn - 1) // bn)


def get_scheme_candidate_tiles(scheme_name: str, perf_table: dict, warp_count: int = 8) -> List[dict]:
    from mxmoe.kernels.tile_config import QCFG_MAP, get_possible_tile_list

    if scheme_name == "w8a16_g-1_asym" and "w8a16_g-1_asym" not in perf_table:
        base_tiles = get_scheme_candidate_tiles("w4a16_g-1_asym", perf_table, warp_count=warp_count)
        return [
            {
                "repr": t["repr"].replace("QConfig<half, false, 4,", "QConfig<half, false, 8,"),
                "BM": t["BM"],
                "BN": t["BN"],
                "BK": t["BK"],
                "inc": t["inc"] * 1.65,
            }
            for t in base_tiles
        ]

    pt_key = "w2a16_g128_asym_accfp16" if scheme_name == "w2a16_g128_asym" else scheme_name
    subkey = "1" if "a16" in pt_key else "3"
    possible = [x.set_qcfg(QCFG_MAP[pt_key]) for x in get_possible_tile_list("89", pt_key)]
    seen_bmbn: Dict[Tuple[int, int], dict] = {}
    for t in possible:
        if t.num_warps != warp_count:
            continue
        rep = repr(t)
        if rep not in perf_table[pt_key][subkey]:
            continue
        inc = float(perf_table[pt_key][subkey][rep]["inc"])
        entry = {"repr": rep, "BM": t.BM, "BN": t.BN, "BK": t.BK, "inc": inc}
        bmbn = (t.BM, t.BN)
        if bmbn not in seen_bmbn or inc < seen_bmbn[bmbn]["inc"]:
            seen_bmbn[bmbn] = entry
    out = list(seen_bmbn.values())
    assert len(out) > 0, f"No {warp_count}-warp tile configs found for {scheme_name}"
    return out


def compute_layer_workloads_and_costs(
    layer_idx: int,
    batch_range: int,
    gate_trace: dict,
    perf_table: dict,
    schemes: List[MxScheme],
    warp_count: int = 8,
):
    num_shared = float(gate_trace["num_shared_experts"])
    task_scale = float(batch_range) / float(gate_trace["num_tokens"])
    N, K = [int(v) for v in gate_trace["NK"]]
    layer_freq = gate_trace[f"layer-{layer_idx}"]["access_freq"]

    has_shared = num_shared > 0
    sh_inter = int(round(N * num_shared))
    Ms = [int(task_scale * x) for x in layer_freq] + ([int(batch_range)] if has_shared else [])
    Ns = [N] * len(layer_freq) + ([sh_inter] if has_shared else [])
    Ks = [K] * len(layer_freq) + ([K] if has_shared else [])

    workloads = [[ProblemShape(m, n, k), ProblemShape(m, n, k), ProblemShape(m, k, n)] for (m, n, k) in zip(Ms, Ns, Ks)]
    expert_sizes = [(n * k) / float(N * K) for (n, k) in zip(Ns, Ks)]

    cand_tiles = {sc.name: get_scheme_candidate_tiles(sc.name, perf_table, warp_count=warp_count) for sc in schemes}

    E = len(workloads)
    S = len(schemes)
    cost = np.zeros((E, 3, S), dtype=np.float64)
    chosen_tiles: Dict[str, dict] = {}

    for s_i, sc in enumerate(schemes):
        tiles = cand_tiles[sc.name]
        best_tile = min(
            tiles,
            key=lambda t: sum(w.num_tiles(t["BM"], t["BN"]) * t["inc"] for exp_w in workloads for w in exp_w),
        )
        chosen_tiles[sc.name] = best_tile
        for e in range(E):
            for n_i in range(3):
                w = workloads[e][n_i]
                cost[e, n_i, s_i] = w.num_tiles(best_tile["BM"], best_tile["BN"]) * best_tile["inc"]

    return workloads, expert_sizes, cost, chosen_tiles


def solve_layer_exact_mxmoe(
    delta: np.ndarray,
    runtime_cost: np.ndarray,
    expert_sizes: List[float],
    schemes: List[MxScheme],
    wbits_budget_per_param: float,
    r: float,
    rel_tol: float = 1e-7,
) -> Tuple[Dict[int, Dict[int, str]], float, float, dict]:
    from scipy.optimize import Bounds, LinearConstraint, milp

    E, N_blk, S = delta.shape
    assert N_blk == 3

    n_vars = 2 * E * S
    c_L = np.zeros(n_vars, dtype=np.float64)
    c_T = np.zeros(n_vars, dtype=np.float64)
    w_mem = np.zeros(n_vars, dtype=np.float64)

    eff_w = np.array([sc.eff_wbits for sc in schemes], dtype=np.float64)
    for e in range(E):
        sz = float(expert_sizes[e])
        u_slice = slice(e * S, (e + 1) * S)
        v_slice = slice((E + e) * S, (E + e + 1) * S)
        c_L[u_slice] = delta[e, 0, :] + delta[e, 1, :]
        c_L[v_slice] = delta[e, 2, :]
        c_T[u_slice] = runtime_cost[e, 0, :] + runtime_cost[e, 1, :]
        c_T[v_slice] = runtime_cost[e, 2, :]
        w_mem[u_slice] = 2.0 * sz * eff_w
        w_mem[v_slice] = 1.0 * sz * eff_w

    total_budget = float(wbits_budget_per_param) * sum(expert_sizes) * 3.0

    rows = [w_mem]
    lb = [-np.inf]
    ub = [total_budget + 1e-9]
    for grp in range(2 * E):
        row = np.zeros(n_vars, dtype=np.float64)
        row[grp * S : (grp + 1) * S] = 1.0
        rows.append(row)
        lb.append(1.0)
        ub.append(1.0)

    A_base = np.vstack(rows)
    lb_base = np.array(lb, dtype=np.float64)
    ub_base = np.array(ub, dtype=np.float64)
    integrality = np.ones(n_vars, dtype=np.float64)
    bounds = Bounds(0.0, 1.0)

    L_scale = max(float(c_L.max()) * 2 * E, 1.0)
    T_scale = max(float(c_T.max()) * 2 * E, 1.0)

    milp_calls = 0

    def solve_linear(obj_vec: np.ndarray):
        nonlocal milp_calls
        milp_calls += 1
        cons = LinearConstraint(A_base, lb_base, ub_base)
        res = milp(
            obj_vec,
            constraints=cons,
            integrality=integrality,
            bounds=bounds,
            options={"mip_rel_gap": 0.0},
        )
        if res.status != 0 or res.x is None:
            return None
        x_bin = np.rint(res.x).astype(np.int64)
        L_val = float(np.dot(c_L, x_bin))
        T_val = float(np.dot(c_T, x_bin))
        return x_bin, L_val, T_val

    def log_obj(L_val: float, T_val: float) -> float:
        L_safe = max(L_val, 1e-12)
        T_safe = max(T_val, 1e-12)
        if r == 0.0:
            return math.log(T_safe)
        if r == 1.0:
            return math.log(L_safe)
        return r * math.log(L_safe) + (1.0 - r) * math.log(T_safe)

    if r == 0.0:
        sol = solve_linear(c_T + (1e-9 * T_scale / L_scale) * c_L)
        assert sol is not None, "MILP infeasible at r=0.0"
        best_x, best_L, best_T = sol
        solver_meta = {"method": "highs_exact_milp", "milp_calls": milp_calls, "rel_gap": 0.0}
    elif r == 1.0:
        sol = solve_linear(c_L + (1e-9 * L_scale / T_scale) * c_T)
        assert sol is not None, "MILP infeasible at r=1.0"
        best_x, best_L, best_T = sol
        solver_meta = {"method": "highs_exact_milp", "milp_calls": milp_calls, "rel_gap": 0.0}
    else:
        sol_Lmin = solve_linear(c_L + (1e-9 * L_scale / T_scale) * c_T)
        sol_Tmin = solve_linear(c_T + (1e-9 * T_scale / L_scale) * c_L)
        assert sol_Lmin is not None and sol_Tmin is not None, "MILP infeasible"

        best_x, best_L, best_T = sol_Lmin
        best_log = log_obj(best_L, best_T)

        def consider(sol_tuple):
            nonlocal best_x, best_L, best_T, best_log
            if sol_tuple is None:
                return
            xb, Lv, Tv = sol_tuple
            lv = log_obj(Lv, Tv)
            if lv < best_log:
                best_x, best_L, best_T, best_log = xb, Lv, Tv, lv

        consider(sol_Tmin)

        L_min, T_at_Lmin = sol_Lmin[1], sol_Lmin[2]
        L_at_Tmin, T_min = sol_Tmin[1], sol_Tmin[2]

        pq = []
        certified_lbs: List[float] = []
        if L_at_Tmin > L_min + 1e-11 and T_at_Lmin > T_min + 1e-11:
            heapq.heappush(pq, (log_obj(L_min, T_min), L_min, T_at_Lmin, L_at_Tmin, T_min))
        else:
            certified_lbs.append(best_log)

        splits = 0
        while pq and splits < 64:
            box_lb, L_a, T_a, L_b, T_b = heapq.heappop(pq)
            if best_log - box_lb <= rel_tol:
                certified_lbs.append(box_lb)
                continue
            splits += 1
            lam = T_a - T_b
            mu = L_b - L_a
            sol_c = solve_linear(lam * c_L + mu * c_T)
            assert sol_c is not None
            consider(sol_c)
            L_c, T_c = sol_c[1], sol_c[2]
            C_ab = lam * L_a + mu * T_a
            C_c = lam * L_c + mu * T_c

            if C_ab - C_c > 1e-9 * C_ab and (abs(L_c - L_a) > 1e-9 and abs(L_c - L_b) > 1e-9):
                if L_c > L_a + 1e-11 and T_a > T_c + 1e-11:
                    heapq.heappush(pq, (log_obj(L_a, T_c), L_a, T_a, L_c, T_c))
                if L_b > L_c + 1e-11 and T_c > T_b + 1e-11:
                    heapq.heappush(pq, (log_obj(L_c, T_b), L_c, T_c, L_b, T_b))
            else:
                C_valid = min(C_ab, C_c)
                L_star = min(max(r * C_valid / lam, L_a), L_b)
                T_star = max((C_valid - lam * L_star) / mu, T_b)
                certified_lbs.append(log_obj(L_star, T_star))

        while pq:
            certified_lbs.append(pq.pop()[0])
        global_lb_log = min(certified_lbs) if certified_lbs else best_log
        rel_gap = max(0.0, math.expm1(max(0.0, best_log - global_lb_log)))
        solver_meta = {
            "method": "highs_dichotomic_pareto",
            "milp_calls": milp_calls,
            "chord_checks": splits,
            "rel_gap": rel_gap,
        }

    selected: Dict[int, Dict[int, str]] = {}
    for e in range(E):
        u_vec = best_x[e * S : (e + 1) * S]
        v_vec = best_x[(E + e) * S : (E + e + 1) * S]
        s_gu = int(np.argmax(u_vec))
        s_dn = int(np.argmax(v_vec))
        selected[e] = {0: schemes[s_gu].name, 1: schemes[s_gu].name, 2: schemes[s_dn].name}

    return selected, best_L, best_T, solver_meta


def _infer_dense_layer_count(model_id: str, gate_trace: dict) -> int:
    if "first_k_dense_replace" in gate_trace:
        return int(gate_trace["first_k_dense_replace"])
    if model_id == "ds2":
        return 1
    return 0


def summarize_solved_allocation(
    model_id: str,
    selected_by_layer: Dict[int, Dict[int, Dict[int, str]]],
    LT_by_layer: Dict[int, Tuple[float, float]],
    schemes: List[MxScheme],
    gate_trace: dict,
    perf_table: dict,
    target_wbits: float,
    r: float,
    batch_calib: int,
) -> dict:
    sc_map = {sc.name: sc for sc in schemes}
    dense_k = _infer_dense_layer_count(model_id, gate_trace)
    num_shared_units = float(gate_trace.get("num_shared_experts", 0) or 0)
    has_shared = num_shared_units > 0

    global_counts: Dict[str, int] = defaultdict(int)
    weighted_units: Dict[str, float] = defaultdict(float)
    proj_counts: Dict[str, Dict[str, int]] = {"gate_up": defaultdict(int), "down": defaultdict(int)}
    tier_counts: Dict[str, Dict[str, int]] = {
        "shared_expert": defaultdict(int),
        "hot_top_quart_routed": defaultdict(int),
        "mid_half_routed": defaultdict(int),
        "cold_bot_quart_routed": defaultdict(int),
    }

    total_w_num = 0.0
    total_a_num = 0.0
    total_den = 0.0

    eval_batches = [1, 8, 16, 64, 512, 4096, 8192]
    modeled_T_by_batch = {b: 0.0 for b in eval_batches}
    total_L = 0.0

    for layer_idx in sorted(selected_by_layer.keys()):
        if layer_idx < dense_k:
            continue
        sel = selected_by_layer[layer_idx]
        L_val, _ = LT_by_layer[layer_idx]
        total_L += L_val

        freqs = gate_trace[f"layer-{layer_idx}"]["access_freq"]
        n_routed = len(freqs)
        q_size = max(n_routed // 4, 1)
        ranked_routed = sorted(range(n_routed), key=lambda idx: freqs[idx], reverse=True)
        hot_set = set(ranked_routed[:q_size])
        cold_set = set(ranked_routed[-q_size:])

        for e, bdict in sel.items():
            is_sh = has_shared and (e == n_routed)
            sz = num_shared_units if is_sh else 1.0
            tier = (
                "shared_expert"
                if is_sh
                else (
                    "hot_top_quart_routed"
                    if e in hot_set
                    else ("cold_bot_quart_routed" if e in cold_set else "mid_half_routed")
                )
            )
            for n_i, sc_name in bdict.items():
                sc = sc_map[sc_name]
                global_counts[sc_name] += 1
                weighted_units[sc_name] += sz
                total_w_num += sc.eff_wbits * sz
                total_a_num += sc.eff_abits * sz
                total_den += sz
                if n_i in (0, 1):
                    proj_counts["gate_up"][sc_name] += 1
                else:
                    proj_counts["down"][sc_name] += 1
                tier_counts[tier][sc_name] += 1

        for bs in eval_batches:
            _, _, cost_bs, _ = compute_layer_workloads_and_costs(layer_idx, bs, gate_trace, perf_table, schemes)
            s_idx_map = {sc.name: idx for idx, sc in enumerate(schemes)}
            for e, bdict in sel.items():
                for n_i, sc_name in bdict.items():
                    modeled_T_by_batch[bs] += float(cost_bs[e, n_i, s_idx_map[sc_name]])

    unit_pct = {k: round(100.0 * v / max(total_den, 1e-9), 2) for k, v in sorted(weighted_units.items())}
    return {
        "model": model_id,
        "r": r,
        "target_wbits": target_wbits,
        "calib_batch": batch_calib,
        "realized_avg_wbits": round(total_w_num / max(total_den, 1e-9), 4),
        "realized_avg_abits": round(total_a_num / max(total_den, 1e-9), 4),
        "total_L_sum": round(total_L, 4),
        "scheme_block_counts": dict(sorted(global_counts.items())),
        "scheme_param_weighted_pct": unit_pct,
        "by_projection": {k: dict(sorted(v.items())) for k, v in proj_counts.items()},
        "by_expert_tier": {k: dict(sorted(v.items())) for k, v in tier_counts.items() if v},
        "modeled_runtime_cost_T_by_tokens": {str(k): round(v, 4) for k, v in modeled_T_by_batch.items()},
    }


def solve_qconfig_for_r(
    model_id: str,
    out_root: Path,
    schemes: List[MxScheme],
    wbits: float,
    batch_range: int,
    r: float,
    nsamples: int = 128,
    seqlen: int = 4096,
    run_tag: str = "perf7_w5.0_bs4096",
    loss_quant_method: str = "gptq",
    stem_prefix: Optional[str] = None,
) -> Tuple[dict, Path, dict]:
    lqm = loss_quant_method.strip().lower()
    gate_path = out_root / "gate" / "moe-gate.json"
    perf_path = MXMOE_ROOT / "perf" / "performance_table.json"
    calib_dir = out_root / "calib"

    with open(gate_path) as f:
        gate_trace = json.load(f)
    with open(perf_path) as f:
        perf_table = json.load(f)

    loss_by_scheme = {}
    for sc in schemes:
        with open(calib_dir / calib_loss_filename(model_id, sc, nsamples, seqlen, quant_method=lqm)) as f:
            loss_by_scheme[sc.name] = json.load(f)

    num_layers = int(gate_trace["num_layers"])
    dense_k = _infer_dense_layer_count(model_id, gate_trace)
    S = len(schemes)

    selected_by_layer: Dict[int, Dict[int, Dict[int, str]]] = {}
    LT_by_layer: Dict[int, Tuple[float, float]] = {}
    tiles_by_layer: Dict[str, dict] = {}
    solver_metas: Dict[str, dict] = {}

    t0 = time.time()
    for layer_idx in range(num_layers):
        if layer_idx < dense_k:
            selected_by_layer[layer_idx] = {
                0: {0: DENSE_FALLBACK_SCHEME.name, 1: DENSE_FALLBACK_SCHEME.name, 2: DENSE_FALLBACK_SCHEME.name}
            }
            LT_by_layer[layer_idx] = (0.0, 0.0)
            tiles_by_layer[str(layer_idx)] = {}
            continue

        _, expert_sizes, runtime_cost, chosen_tiles = compute_layer_workloads_and_costs(
            layer_idx, batch_range, gate_trace, perf_table, schemes
        )
        E = len(expert_sizes)
        delta = np.zeros((E, 3, S), dtype=np.float64)
        for s_i, sc in enumerate(schemes):
            l_loss = loss_by_scheme[sc.name][str(layer_idx)]
            for e in range(E):
                delta[e, :, s_i] = l_loss[str(e)]

        sel, best_L, best_T, smeta = solve_layer_exact_mxmoe(
            delta, runtime_cost, expert_sizes, schemes, wbits_budget_per_param=wbits, r=r
        )
        selected_by_layer[layer_idx] = sel
        LT_by_layer[layer_idx] = (best_L, best_T)
        tiles_by_layer[str(layer_idx)] = chosen_tiles
        solver_metas[str(layer_idx)] = smeta

    solve_ms = (time.time() - t0) * 1000.0

    idx2b = {0: "gate", 1: "up", 2: "down"}
    sc_map = {sc.name: sc for sc in schemes}
    sc_map[DENSE_FALLBACK_SCHEME.name] = DENSE_FALLBACK_SCHEME

    qconfig_json: dict = {}
    for layer_idx in range(num_layers):
        qconfig_json[str(layer_idx)] = {
            "experts": {
                str(e): {idx2b[n_i]: sc_map[sc_name].to_qlinear_dict() for n_i, sc_name in bdict.items()}
                for e, bdict in selected_by_layer[layer_idx].items()
            }
        }
    qconfig_json["LT"] = {str(k): [v[0], v[1]] for k, v in LT_by_layer.items()}

    run_dir = out_root / "runs" / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = stem_prefix or f"{model_id}_{lqm}-had_Slayer_bs{batch_range}_wbits{wbits}_r{r}"
    qcfg_path = run_dir / f"{stem}.json"
    with open(qcfg_path, "w") as f:
        json.dump(qconfig_json, f, indent=2)
    with open(run_dir / f"{stem}_tile_cfg.json", "w") as f:
        json.dump(tiles_by_layer, f, indent=2)

    summary = summarize_solved_allocation(
        model_id, selected_by_layer, LT_by_layer, schemes, gate_trace, perf_table, wbits, r, batch_range
    )
    summary["loss_quant_method"] = lqm
    summary["solve_wall_ms"] = round(solve_ms, 2)
    summary["max_solver_rel_gap"] = max((m.get("rel_gap", 0.0) for m in solver_metas.values()), default=0.0)
    summary["total_milp_calls"] = sum(m.get("milp_calls", 0) for m in solver_metas.values())
    summary["qconfig_path"] = str(qcfg_path)

    with open(run_dir / f"{stem}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[solve {model_id} r={r}] solved {num_layers - dense_k} MoE layers in {solve_ms:.1f}ms "
        f"(MILP calls={summary['total_milp_calls']}, max_gap={summary['max_solver_rel_gap']:.2e}): "
        f"avg_W={summary['realized_avg_wbits']}b, avg_A={summary['realized_avg_abits']}b, "
        f"mix={summary['scheme_param_weighted_pct']}",
        flush=True,
    )
    return qconfig_json, qcfg_path, summary
