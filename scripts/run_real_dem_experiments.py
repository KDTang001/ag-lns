"""Real NASA SRTM 30m DEM Benchmark Suite Runner for DyNA-Search (Real-A / Real-B / Real-C).

Evaluates all methods & mechanistic ablations on genuine 1-arcsecond (~30m) SRTM terrain:
  - Real-A (Grand Canyon N36W113): Mountain Canyon -> 3D LoS Terrain Occlusion
  - Real-B (Blue Ridge N35W083):   Rolling Hills & Ridges -> Multi-Agent Coordination
  - Real-C (Rockies N39W106):      Complex Alpine Mountain -> Heading-Turn & Effort Co-Optimization

Reports COS, Feasibility Rate, Max Turn Angle, Runtime, Occlusion-Aware Gains (vs Blind-Raw &
Blind-Path+Oracle-Effort + Wasted Scan Effort %), and Multi-Agent Coordination Metrics.

Usage:
  PYTHONPATH=. python -u scripts/run_real_dem_experiments.py --stage eval-worker --group Real-A --gpu 0 --n-seeds 2
  PYTHONPATH=. python -u scripts/run_real_dem_experiments.py --stage aggregate --out-dir runs/real_dem
  PYTHONPATH=. python -u scripts/run_real_dem_experiments.py --stage visuals --out-dir runs/real_dem
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
import torch

from dyna_search.env.real_dem import (
    REAL_DEM_GROUP_CONFIGS,
    build_real_dem_suite,
    compute_fleet_coordination_metrics,
    evaluate_plan_under_true_los,
    generate_real_dem_pair,
    load_real_dem_manifest,
)
from dyna_search.models.gnn import DynamicSearchGNN, StaticNGASPNet
from dyna_search.solvers.absrr import (
    solve_perturbative_aco,
    solve_random_perturb_repair,
)
from dyna_search.solvers.baselines import (
    solve_acs,
    solve_cmv,
    solve_dacs,
    solve_fab_dp,
    solve_fab_pointwise,
    solve_greedy_vis,
    solve_pdg,
)
from dyna_search.solvers.dyna_solver import solve_dyna_search, solve_ngasp
from dyna_search.solvers.feasibility import check_plan_feasibility


def load_models(ckpt_dir: str, device: torch.device) -> Tuple[DynamicSearchGNN, StaticNGASPNet]:
    dyna_p = os.path.join(ckpt_dir, "dyna_best.pt")
    ng_p = os.path.join(ckpt_dir, "ngasp.pt")
    dyna_m = DynamicSearchGNN(hidden_dim=32, num_layers=6, logit_scale=3.0).to(device)
    dyna_m.load_state_dict(torch.load(dyna_p, map_location=device, weights_only=True))
    ng_m = StaticNGASPNet(hidden_dim=32, num_layers=12).to(device)
    ng_m.load_state_dict(torch.load(ng_p, map_location=device, weights_only=True))
    return dyna_m, ng_m


def _warmup_solvers(dyna_m: DynamicSearchGNN, ng_m: StaticNGASPNet, device: torch.device) -> None:
    real_w, _ = generate_real_dem_pair("Real-A", crop_idx=0, scenario_idx=0)
    solve_fab_dp(real_w, max_iters=1, seed=0)
    solve_perturbative_aco(real_w, num_iters=1, num_ants=2, window_len=6, repair_sweeps=1, seed=0)
    solve_dyna_search(real_w, dyna_m, device, num_macro_steps=1, inner_iters=1, num_ants=2, window_len=6, repair_sweeps=1, seed=0)
    solve_ngasp(real_w, ng_m, device, num_iters=1, num_ants=2, seed=0)


def compute_stats_summary(
    per_instance_scores: Dict[str, List[float]],
    per_instance_times: Dict[str, List[float]],
    methods: List[str],
    target_method: str = "DyNA-Search (Ours)",
    extra: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    n_inst = len(per_instance_scores[methods[0]])
    mat = np.column_stack([np.asarray(per_instance_scores[m], dtype=np.float64) for m in methods])
    ranks = np.array([rankdata(-row) for row in mat])
    avg_ranks = ranks.mean(axis=0)
    try:
        fried_stat, fried_p = friedmanchisquare(*[mat[:, j] for j in range(len(methods))])
        fried_stat, fried_p = float(fried_stat), float(fried_p)
    except Exception:
        fried_stat, fried_p = float("nan"), float("nan")

    ours = np.asarray(per_instance_scores[target_method], dtype=np.float64)
    comp_methods = [m for m in methods if m != target_method]
    raw_pvals: Dict[str, float] = {}
    for m in comp_methods:
        other = np.asarray(per_instance_scores[m], dtype=np.float64)
        if np.any(np.abs(ours - other) > 1e-12):
            try:
                _, p = wilcoxon(ours, other, alternative="greater")
                raw_pvals[m] = float(p)
            except Exception:
                raw_pvals[m] = 1.0
        else:
            raw_pvals[m] = 1.0

    sorted_comp = sorted(comp_methods, key=lambda m: raw_pvals[m])
    holm_pvals: Dict[str, float] = {}
    running_max = 0.0
    m_comp = len(sorted_comp)
    for idx, m in enumerate(sorted_comp):
        adj = min(1.0, raw_pvals[m] * (m_comp - idx))
        running_max = max(running_max, adj)
        holm_pvals[m] = running_max

    table: Dict[str, Any] = {}
    for j, m in enumerate(methods):
        arr = np.asarray(per_instance_scores[m], dtype=np.float64)
        t_arr = np.asarray(per_instance_times[m], dtype=np.float64)
        wins = int(np.sum(ours > arr + 1e-9)) if m != target_method else None
        ties = int(np.sum(np.abs(ours - arr) <= 1e-9)) if m != target_method else None
        losses = int(np.sum(ours < arr - 1e-9)) if m != target_method else None
        rec = dict(
            cos_mean=float(arr.mean()),
            cos_std=float(arr.std()),
            time_s=float(t_arr.mean()),
            friedman_rank=float(avg_ranks[j]),
            wins=wins,
            ties=ties,
            losses=losses,
            raw_wilcoxon_p=raw_pvals.get(m),
            holm_wilcoxon_p=holm_pvals.get(m),
        )
        if extra and m in extra:
            rec.update(extra[m])
        table[m] = rec

    return dict(
        n_instances=n_inst,
        target_method=target_method,
        friedman_chi2=fried_stat,
        friedman_p=fried_p,
        methods=table,
        per_instance_scores=per_instance_scores,
    )


def evaluate_real_dem_group(
    group: str,
    dyna_m: DynamicSearchGNN,
    ng_m: StaticNGASPNet,
    device: torch.device,
    n_seeds: int = 2,
    only_methods: Optional[List[str]] = None,
) -> Dict[str, Any]:
    cfg = REAL_DEM_GROUP_CONFIGS[group]
    suite_name = cfg["suite_name"]
    pairs = build_real_dem_suite(group)
    macro_steps, inner_iters, num_ants = 6, 4, 6
    tot_it = macro_steps * inner_iters

    # Runner returns (eval_cos, plan_for_feas_and_coord, extra_metrics_dict)
    def _std(fn: Callable[[Any, int], Any]) -> Callable[[Any, Any, int], Tuple[float, Any, Dict[str, float]]]:
        def _run(real_inst, blind_inst, sd):
            plan = fn(real_inst, sd)
            return float(plan.cos), plan, {}
        return _run

    def _blind_dyna(real_inst, blind_inst, sd):
        blind_plan, _, _ = solve_dyna_search(
            blind_inst, dyna_m, device,
            num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants,
            gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True,
            static_prior_only=False, seed=sd,
        )
        ev = evaluate_plan_under_true_los(real_inst, blind_inst, blind_plan, reopt_sweeps=3)
        return float(ev["cos_blind_raw"]), ev["raw_plan"], ev

    all_runners: List[Tuple[str, Callable[[Any, Any, int], Tuple[float, Any, Dict[str, float]]]]] = [
        ("Greedy-Vis", _std(lambda inst, sd: solve_greedy_vis(inst))),
        ("CMV (ESWA'26)", _std(lambda inst, sd: solve_cmv(inst, competitive=True))),
        ("PDG", _std(lambda inst, sd: solve_pdg(inst, num_samples=16, seed=sd))),
        ("ACS", _std(lambda inst, sd: solve_acs(inst, num_iters=tot_it, num_ants=num_ants, seed=sd)[0])),
        ("DACS", _std(lambda inst, sd: solve_dacs(inst, num_iters=tot_it, num_ants=num_ants, seed=sd)[0])),
        ("NGASP (TEVC'26)", _std(lambda inst, sd: solve_ngasp(inst, ng_m, device, num_iters=tot_it, num_ants=num_ants, seed=sd)[0])),
        ("Classical FAB-Pointwise", _std(lambda inst, sd: solve_fab_pointwise(inst, max_sweeps=25, seed=sd)[0])),
        ("Classical FAB-DP", _std(lambda inst, sd: solve_fab_dp(inst, max_iters=10, seed=sd)[0])),
        ("DyNA (Occlusion-Blind)", _blind_dyna),
        ("Random-Perturb + FBA", _std(lambda inst, sd: solve_random_perturb_repair(inst, num_iters=tot_it, num_ants=num_ants, window_len=12, repair_sweeps=2, dp_warmstart=True, seed=sd)[0])),
        ("DyNA w/o Water-Filling", _std(lambda inst, sd: solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, uniform_effort=True, seed=sd)[0])),
        ("DyNA w/o Adjoint-q", _std(lambda inst, sd: solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, use_adjoint_q=False, seed=sd)[0])),
        ("Unguided A-BSRR", _std(lambda inst, sd: solve_perturbative_aco(inst, num_iters=tot_it, num_ants=num_ants, window_len=12, repair_sweeps=2, dp_warmstart=True, seed=sd)[0])),
        ("Static-Prior DyNA", _std(lambda inst, sd: solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, static_prior_only=True, seed=sd)[0])),
        ("DyNA-Search (Ours)", _std(lambda inst, sd: solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, static_prior_only=False, seed=sd)[0])),
    ]
    only_set = set(only_methods) if only_methods else None
    runners = [r for r in all_runners if only_set is None or r[0] in only_set]

    methods = [r[0] for r in runners]
    per_inst_scores: Dict[str, List[float]] = {m: [] for m in methods}
    per_inst_times: Dict[str, List[float]] = {m: [] for m in methods}
    feas_ok: Dict[str, int] = {m: 0 for m in methods}
    feas_tot: Dict[str, int] = {m: 0 for m in methods}
    max_turn: Dict[str, float] = {m: 0.0 for m in methods}
    turn_viols: Dict[str, int] = {m: 0 for m in methods}
    stalls: Dict[str, int] = {m: 0 for m in methods}
    pair_dist_by_m: Dict[str, List[float]] = {m: [] for m in methods}
    fov_ovl_by_m: Dict[str, List[float]] = {m: [] for m in methods}

    blind_raw_list: List[float] = []
    blind_path_only_list: List[float] = []
    blind_wasted_q_list: List[float] = []
    dyna_cos_list: List[float] = []

    per_instance_records: List[Dict[str, Any]] = []

    for idx, (real_inst, blind_inst) in enumerate(pairs):
        patch_meta = real_inst.metadata["patch"]
        scen_meta = real_inst.metadata["scenario"]
        for m, run_fn in runners:
            sc_l, tm_l = [], []
            for sd in range(n_seeds):
                seed = 8000 + 1000 * sd + idx
                t0 = time.perf_counter()
                eval_cos, plan, emeta = run_fn(real_inst, blind_inst, seed)
                dt = time.perf_counter() - t0
                rep = check_plan_feasibility(real_inst, plan, check_efforts=True)
                coord = compute_fleet_coordination_metrics(real_inst, plan)

                feas_tot[m] += 1
                if rep.feasible:
                    feas_ok[m] += 1
                if rep.max_turn_deg > max_turn[m]:
                    max_turn[m] = float(rep.max_turn_deg)
                turn_viols[m] += int(rep.num_turn_violations)
                stalls[m] += int(rep.num_stalls)
                pair_dist_by_m[m].append(coord["mean_pair_dist_m"])
                fov_ovl_by_m[m].append(coord["fov_overlap_pct"])

                eff_cos = float(eval_cos) if rep.feasible else 0.0
                sc_l.append(eff_cos)
                tm_l.append(float(dt))

                if m == "DyNA (Occlusion-Blind)":
                    blind_raw_list.append(float(emeta["cos_blind_raw"]))
                    blind_path_only_list.append(float(emeta["cos_blind_path_only"]))
                    blind_wasted_q_list.append(float(emeta["wasted_effort_pct"]))
                elif m == "DyNA-Search (Ours)":
                    dyna_cos_list.append(eff_cos)

                per_instance_records.append(
                    dict(
                        group=group,
                        suite=suite_name,
                        terrain_type=cfg["terrain_type"],
                        instance_idx=int(idx),
                        crop_idx=int(real_inst.metadata["crop_idx"]),
                        scenario_idx=int(real_inst.metadata["scenario_idx"]),
                        tile_id=patch_meta["tile_id"],
                        center_lat=float(patch_meta["center_lat"]),
                        center_lon=float(patch_meta["center_lon"]),
                        relief_m=float(patch_meta["relief_m"]),
                        mean_slope_deg=float(patch_meta["mean_slope_deg"]),
                        type0_occl_pct=float(real_inst.metadata["type0_occl_pct"]),
                        type1_occl_pct=float(real_inst.metadata["type1_occl_pct"]),
                        drift_mode=str(scen_meta["drift_mode"]),
                        drift_strength=float(scen_meta["drift_strength"]),
                        seed_idx=int(sd),
                        eval_seed=int(seed),
                        method=m,
                        cos=eff_cos,
                        runtime_s=float(dt),
                        feasible=bool(rep.feasible),
                        max_turn_deg=float(rep.max_turn_deg),
                        turn_violations=int(rep.num_turn_violations),
                        stalls=int(rep.num_stalls),
                        mean_pair_dist_m=float(coord["mean_pair_dist_m"]),
                        fov_overlap_pct=float(coord["fov_overlap_pct"]),
                        cos_blind_path_only=float(emeta["cos_blind_path_only"]) if "cos_blind_path_only" in emeta else None,
                        wasted_effort_pct=float(emeta["wasted_effort_pct"]) if "wasted_effort_pct" in emeta else None,
                    )
                )

            per_inst_scores[m].append(float(np.mean(sc_l)))
            per_inst_times[m].append(float(np.mean(tm_l)))

        br_s = per_inst_scores["DyNA (Occlusion-Blind)"][-1] if "DyNA (Occlusion-Blind)" in per_inst_scores else float("nan")
        dy_s = per_inst_scores["DyNA-Search (Ours)"][-1] if "DyNA-Search (Ours)" in per_inst_scores else float("nan")
        print(
            f"[{group}] inst {idx + 1}/{len(pairs)} ({patch_meta['patch_id']}, {scen_meta['drift_mode']}) done | "
            f"BlindRaw={br_s:.4f} DyNA={dy_s:.4f}",
            flush=True,
        )

    extra: Dict[str, Dict[str, Any]] = {}
    for m in methods:
        rec = dict(
            feasible_rate_pct=100.0 * feas_ok[m] / max(1, feas_tot[m]),
            feasible_runs=feas_ok[m],
            total_runs=feas_tot[m],
            max_turn_deg=max_turn[m],
            turn_violations=turn_viols[m],
            stalls=stalls[m],
            mean_pair_dist_m=float(np.mean(pair_dist_by_m[m])),
            fov_overlap_pct=float(np.mean(fov_ovl_by_m[m])),
        )
        if m == "DyNA (Occlusion-Blind)":
            rec["cos_blind_raw_mean"] = float(np.mean(blind_raw_list))
            rec["cos_blind_path_only_mean"] = float(np.mean(blind_path_only_list))
            rec["wasted_effort_pct_mean"] = float(np.mean(blind_wasted_q_list))
        extra[m] = rec

    if "DyNA-Search (Ours)" in per_inst_scores and len(methods) >= 2:
        summary = compute_stats_summary(
            per_inst_scores, per_inst_times, methods, target_method="DyNA-Search (Ours)", extra=extra
        )
    else:
        summary = dict(
            n_instances=len(pairs),
            target_method="DyNA-Search (Ours)",
            friedman_chi2=float("nan"),
            friedman_p=float("nan"),
            methods={
                m: dict(
                    cos_mean=float(np.mean(per_inst_scores[m])),
                    cos_std=float(np.std(per_inst_scores[m])),
                    time_s=float(np.mean(per_inst_times[m])),
                    friedman_rank=float("nan"),
                    wins=None, ties=None, losses=None,
                    raw_wilcoxon_p=None, holm_wilcoxon_p=None,
                    **extra.get(m, {}),
                )
                for m in methods
            },
            per_instance_scores=per_inst_scores,
        )

    # Terrain & occlusion summary metrics
    dy_arr = np.asarray(dyna_cos_list, dtype=np.float64) if dyna_cos_list else np.zeros(1)
    br_arr = np.asarray(blind_raw_list, dtype=np.float64) if blind_raw_list else np.zeros(1)
    bp_arr = np.asarray(blind_path_only_list, dtype=np.float64) if blind_path_only_list else np.zeros(1)
    wq_arr = np.asarray(blind_wasted_q_list, dtype=np.float64) if blind_wasted_q_list else np.zeros(1)
    summary.update(
        group=group,
        suite_name=suite_name,
        terrain_type=cfg["terrain_type"],
        purpose=cfg["purpose"],
        K=cfg["K"],
        T=cfg["T"],
        max_turn_deg_limit=cfg["max_turn_deg"],
        relief_min_m=float(min(p[0].metadata["patch"]["relief_m"] for p in pairs)),
        relief_max_m=float(max(p[0].metadata["patch"]["relief_m"] for p in pairs)),
        mean_type0_occl_pct=float(np.mean([p[0].metadata["type0_occl_pct"] for p in pairs])),
        mean_type1_occl_pct=float(np.mean([p[0].metadata["type1_occl_pct"] for p in pairs])),
        occlusion_analysis=dict(
            dyna_mean_cos=float(dy_arr.mean()),
            blind_raw_mean_cos=float(br_arr.mean()),
            blind_path_only_mean_cos=float(bp_arr.mean()),
            total_occl_aware_gain=float((dy_arr - br_arr).mean()),
            total_occl_aware_rel_pct=float(100.0 * (dy_arr.mean() / max(br_arr.mean(), 1e-12) - 1.0)),
            path_only_occl_gain=float((dy_arr - bp_arr).mean()),
            path_only_occl_rel_pct=float(100.0 * (dy_arr.mean() / max(bp_arr.mean(), 1e-12) - 1.0)),
            blind_wasted_effort_pct=float(wq_arr.mean()),
            dyna_beats_blind_runs=f"{int(np.sum(dy_arr > br_arr + 1e-9))}/{len(dy_arr)}",
        ),
        method_order=[r[0] for r in all_runners],
        per_instance_records=per_instance_records,
    )
    print(
        f"[{suite_name}] Friedman chi2={summary['friedman_chi2']:.2f}, p={summary['friedman_p']:.2e} | "
        f"OcclGain={summary['occlusion_analysis']['total_occl_aware_gain']:+.5f} "
        f"({summary['occlusion_analysis']['total_occl_aware_rel_pct']:+.2f}%, wasted_Q={summary['occlusion_analysis']['blind_wasted_effort_pct']:.1f}%)",
        flush=True,
    )
    return summary


def _merge_patched_real_dem_suite(existing: Dict[str, Any], patched: Dict[str, Any]) -> Dict[str, Any]:
    """Replace only methods present in `patched` and recompute full 15-method statistics."""
    method_order: List[str] = list(existing["methods"].keys())
    patched_recs = patched.get("per_instance_records", [])
    replaced_methods = {r["method"] for r in patched_recs}
    kept_recs = [r for r in existing.get("per_instance_records", []) if r["method"] not in replaced_methods]
    all_recs = kept_recs + patched_recs
    rank_map = {m: i for i, m in enumerate(method_order)}
    all_recs.sort(key=lambda r: (int(r["instance_idx"]), rank_map[r["method"]], int(r["seed_idx"])))

    n_inst = int(existing["n_instances"])
    by_m_inst: Dict[str, Dict[int, List[Dict[str, Any]]]] = {m: {} for m in method_order}
    for r in all_recs:
        by_m_inst[r["method"]].setdefault(int(r["instance_idx"]), []).append(r)

    per_inst_scores: Dict[str, List[float]] = {m: [] for m in method_order}
    per_inst_times: Dict[str, List[float]] = {m: [] for m in method_order}
    extra: Dict[str, Dict[str, Any]] = {}
    blind_raw_list: List[float] = []
    blind_path_only_list: List[float] = []
    blind_wasted_q_list: List[float] = []
    dyna_cos_list: List[float] = []

    for m in method_order:
        inst_map = by_m_inst[m]
        m_recs: List[Dict[str, Any]] = []
        for idx in range(n_inst):
            recs_i = sorted(inst_map[idx], key=lambda r: int(r["seed_idx"]))
            per_inst_scores[m].append(float(np.mean([r["cos"] for r in recs_i])))
            per_inst_times[m].append(float(np.mean([r["runtime_s"] for r in recs_i])))
            m_recs.extend(recs_i)
        rec = dict(
            feasible_rate_pct=100.0 * sum(1 for r in m_recs if r["feasible"]) / max(1, len(m_recs)),
            feasible_runs=sum(1 for r in m_recs if r["feasible"]),
            total_runs=len(m_recs),
            max_turn_deg=float(max(r["max_turn_deg"] for r in m_recs)),
            turn_violations=int(sum(r["turn_violations"] for r in m_recs)),
            stalls=int(sum(r["stalls"] for r in m_recs)),
            mean_pair_dist_m=float(np.mean([r["mean_pair_dist_m"] for r in m_recs])),
            fov_overlap_pct=float(np.mean([r["fov_overlap_pct"] for r in m_recs])),
        )
        if m == "DyNA (Occlusion-Blind)":
            blind_raw_list = [float(r["cos"]) for r in m_recs]
            blind_path_only_list = [float(r["cos_blind_path_only"]) for r in m_recs]
            blind_wasted_q_list = [float(r["wasted_effort_pct"]) for r in m_recs]
            rec["cos_blind_raw_mean"] = float(np.mean(blind_raw_list))
            rec["cos_blind_path_only_mean"] = float(np.mean(blind_path_only_list))
            rec["wasted_effort_pct_mean"] = float(np.mean(blind_wasted_q_list))
        elif m == "DyNA-Search (Ours)":
            dyna_cos_list = [float(r["cos"]) for r in m_recs]
        extra[m] = rec

    merged = compute_stats_summary(
        per_inst_scores, per_inst_times, method_order, target_method="DyNA-Search (Ours)", extra=extra
    )
    dy_arr = np.asarray(dyna_cos_list, dtype=np.float64)
    br_arr = np.asarray(blind_raw_list, dtype=np.float64)
    bp_arr = np.asarray(blind_path_only_list, dtype=np.float64)
    wq_arr = np.asarray(blind_wasted_q_list, dtype=np.float64)
    for k in ("group", "suite_name", "terrain_type", "purpose", "K", "T", "max_turn_deg_limit", "relief_min_m", "relief_max_m", "mean_type0_occl_pct", "mean_type1_occl_pct"):
        merged[k] = existing[k]
    merged["occlusion_analysis"] = dict(
        dyna_mean_cos=float(dy_arr.mean()),
        blind_raw_mean_cos=float(br_arr.mean()),
        blind_path_only_mean_cos=float(bp_arr.mean()),
        total_occl_aware_gain=float((dy_arr - br_arr).mean()),
        total_occl_aware_rel_pct=float(100.0 * (dy_arr.mean() / max(br_arr.mean(), 1e-12) - 1.0)),
        path_only_occl_gain=float((dy_arr - bp_arr).mean()),
        path_only_occl_rel_pct=float(100.0 * (dy_arr.mean() / max(bp_arr.mean(), 1e-12) - 1.0)),
        blind_wasted_effort_pct=float(wq_arr.mean()),
        dyna_beats_blind_runs=f"{int(np.sum(dy_arr > br_arr + 1e-9))}/{len(dy_arr)}",
    )
    merged["per_instance_records"] = all_recs
    return merged


def run_eval_worker(args) -> None:
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    os.makedirs(args.out_dir, exist_ok=True)
    dyna_m, ng_m = load_models(args.ckpt_dir, device)
    _warmup_solvers(dyna_m, ng_m, device)

    only_methods = (
        [m.strip() for m in args.only_methods.split(",") if m.strip()]
        if getattr(args, "only_methods", None)
        else None
    )
    res = evaluate_real_dem_group(args.group, dyna_m, ng_m, device, n_seeds=args.n_seeds, only_methods=only_methods)
    out_path = os.path.join(args.out_dir, f"real_dem_worker_{args.group}.json")
    if only_methods:
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        res = _merge_patched_real_dem_suite(existing, res)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path}", flush=True)


def run_aggregate(args) -> None:
    manifest = load_real_dem_manifest()
    merged: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []
    for group in ("Real-A", "Real-B", "Real-C"):
        wpath = os.path.join(args.out_dir, f"real_dem_worker_{group}.json")
        if os.path.exists(wpath):
            with open(wpath, encoding="utf-8") as f:
                sdata = json.load(f)
            merged[group] = sdata
            all_rows.extend(sdata.get("per_instance_records", []))

    summary_path = os.path.join(args.out_dir, "real_dem_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "results": merged}, f, indent=2)

    if all_rows:
        csv_path = os.path.join(args.out_dir, "real_dem_per_instance.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    lines: List[str] = [
        "# Real-World NASA SRTM 30m DEM Verification (`Real-A`, `Real-B`, `Real-C`)\n",
        "> **Terrain Provenance & Simulation Boundary Note**: Elevation heightfields $z_T(r)$ are genuine NASA/USGS SRTMGL1 v003 (~30m) measurements (Grand Canyon `N36W113`, Blue Ridge `N35W083`, Colorado Rockies `N39W106`) resampled to isotropic `30.0m` metric grids with `0` voids, governing true 3D ray-cast LoS terrain self-occlusion and terrain downhill slope gradients. Target existence priors $\\mathrm{POC}_0$, Markov drift transitions $M$, UAV kinematic heading limits, and Poisson-exponential conical FoV detection $W(s,r)$ remain simulated (without Gazebo or physical UAV hardware).\n",
        "## 1. Real SRTM Terrain Patches & Occlusion Summary\n",
        "| Group | Region (SRTM Tile) | Terrain Type | Validation Purpose | Crops | Relief Range (m) | Mean LoS Occl (Scout / Fine) | UAV Turn Cap |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for group, sdata in merged.items():
        reg = manifest["groups"][group]["region"]
        tid = manifest["groups"][group]["tile_id"]
        lines.append(
            f"| **{group}** | {reg} (`{tid}`) | {sdata['terrain_type']} | {sdata['purpose']} | "
            f"5 crops x 3 scenarios (`n={sdata['n_instances']}`) | {sdata['relief_min_m']:.1f}–{sdata['relief_max_m']:.1f} | "
            f"{sdata['mean_type0_occl_pct']:.1f}% / {sdata['mean_type1_occl_pct']:.1f}% | {sdata['max_turn_deg_limit']:.0f}° |"
        )

    lines.append("\n## 2. Occlusion-Aware Gains (Same DyNA-Search Solver Planned With vs Without 3D Terrain LoS)\n")
    lines.append("| Group | Blind Raw COS | Blind Wasted Q (%) | Blind Path + Oracle Effort COS | Occl-Aware DyNA COS | Total Occl Gain | Path-Level Occl Gain | DyNA > Blind |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for group, sdata in merged.items():
        oa = sdata["occlusion_analysis"]
        lines.append(
            f"| **{group}** | {oa['blind_raw_mean_cos']:.5f} | {oa['blind_wasted_effort_pct']:.1f}% | "
            f"{oa['blind_path_only_mean_cos']:.5f} | **{oa['dyna_mean_cos']:.5f}** | "
            f"{oa['total_occl_aware_gain']:+.5f} ({oa['total_occl_aware_rel_pct']:+.2f}%) | "
            f"{oa['path_only_occl_gain']:+.5f} ({oa['path_only_occl_rel_pct']:+.2f}%) | {oa['dyna_beats_blind_runs']} |"
        )

    for group, sdata in merged.items():
        lines.append(
            f"\n## {group}: {sdata['suite_name']} (`n={sdata['n_instances']}`, $K={sdata['K']}$, $T={sdata['T']}$, "
            f"Turn $\\le {sdata['max_turn_deg_limit']:.0f}^\\circ$, Friedman $\\chi^2={sdata['friedman_chi2']:.2f}$, $p={sdata['friedman_p']:.2e}$)\n"
        )
        lines.append("| Method | Mean COS ± Std | Max Turn (°) | Feas Rate | Pair Dist (m) | FoV Ovl (%) | Time (s) | Rank | W/T/L | Holm-p |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m, r in sdata["methods"].items():
            wtl = f"{r['wins']}/{r['ties']}/{r['losses']}" if r["wins"] is not None else "—"
            hp = f"{r['holm_wilcoxon_p']:.4f}" if r["holm_wilcoxon_p"] is not None else "—"
            lines.append(
                f"| {m} | {r['cos_mean']:.5f} ± {r['cos_std']:.5f} | {r['max_turn_deg']:.2f}° | "
                f"{r['feasible_rate_pct']:.1f}% ({r['feasible_runs']}/{r['total_runs']}) | "
                f"{r['mean_pair_dist_m']:.1f} | {r['fov_overlap_pct']:.1f}% | "
                f"{r['time_s']:.3f} | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
            )

    md_text = "\n".join(lines)
    md_path = os.path.join(args.out_dir, "real_dem_tables.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(md_text, flush=True)


def run_visuals(args) -> None:
    from scripts.render_trajectory_gifs import render_threeway_smooth_gif

    device = torch.device("cpu")
    dyna_m, ng_m = load_models(args.ckpt_dir, device)
    vis_dir = os.path.join(args.out_dir, "visuals")
    os.makedirs(vis_dir, exist_ok=True)

    for group, fname, title in [
        ("Real-A", "real_a_grand_canyon_N36W113", "Real-A: Grand Canyon (30m SRTM) — 3D LoS Occlusion (Turn <= 60 deg)"),
        ("Real-B", "real_b_blue_ridge_N35W083", "Real-B: Blue Ridge Hills (30m SRTM) — Multi-Agent Coordination (Turn <= 60 deg)"),
        ("Real-C", "real_c_rockies_N39W106", "Real-C: Colorado Rockies (30m SRTM) — Turn <= 55 deg & Resource Co-Opt"),
    ]:
        real_inst, _ = generate_real_dem_pair(group, crop_idx=0, scenario_idx=0)
        p_ng, _ = solve_ngasp(real_inst, ng_m, device, num_iters=24, num_ants=6, seed=101)
        p_cm = solve_cmv(real_inst, competitive=True)
        p_dy, _, _ = solve_dyna_search(real_inst, dyna_m, device, num_macro_steps=6, inner_iters=4, num_ants=6, seed=101)
        render_threeway_smooth_gif(
            real_inst,
            [("NGASP (TEVC'26)", p_ng, "#A78BFA"), ("CMV (ESWA'26)", p_cm, "#F59E0B"), ("DyNA-Search (Ours)", p_dy, "#00E5FF")],
            title,
            os.path.join(vis_dir, f"{fname}.gif"),
            os.path.join(vis_dir, f"{fname}_final.png"),
            sub_steps=2,
            fps=14,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["eval-worker", "aggregate", "visuals"], required=True)
    parser.add_argument("--group", choices=["Real-A", "Real-B", "Real-C"], default="Real-A")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--n-seeds", type=int, default=2)
    parser.add_argument("--only-methods", type=str, default=None)
    parser.add_argument("--ckpt-dir", type=str, default=os.path.join("runs", "final_journal"))
    parser.add_argument("--out-dir", type=str, default=os.path.join("runs", "real_dem"))
    args = parser.parse_args()

    if args.stage == "eval-worker":
        run_eval_worker(args)
    elif args.stage == "aggregate":
        run_aggregate(args)
    else:
        run_visuals(args)


if __name__ == "__main__":
    main()
