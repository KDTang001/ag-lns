"""Simulated search on Mapzen Terrain Tiles (Skadi) resampled to a nominal 30 m grid.

Compare DEM-based and flat-terrain sensor models at planning time. All plans are
scored on the DEM. Scenarios share terrain crops and seeds repeat each scenario.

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


TERRAIN = "DyNA-Search (Ours)"
FLAT = "DyNA (Flat-Terrain Planning)"
UNGUIDED = "Unguided A-BSRR"


def terrain_comparison(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pair identical runs, average seeds within a scenario, then scenarios within a crop."""
    grouped = {}
    for row in records:
        key = (row["crop_idx"], row["scenario_idx"], row["seed_idx"])
        run = grouped.setdefault(key, {})
        if row["method"] in run:
            raise ValueError(f"Duplicate method for {key}")
        run[row["method"]] = row

    if not grouped:
        raise ValueError("No DEM records")
    methods = set(next(iter(grouped.values())))
    if not {TERRAIN, FLAT, UNGUIDED} <= methods:
        raise ValueError("Missing paired DEM comparison methods")
    crops = sorted({k[0] for k in grouped})
    scenarios = sorted({k[1] for k in grouped})
    seeds = sorted({k[2] for k in grouped})
    if len(grouped) != len(crops) * len(scenarios) * len(seeds):
        raise ValueError("Incomplete crop × scenario × seed grid")

    def average(rows):
        return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}

    by_crop = {}
    wins = 0
    for crop in crops:
        by_scenario = []
        for scenario in scenarios:
            by_seed = []
            for seed in seeds:
                key = (crop, scenario, seed)
                run = grouped[key]
                if set(run) != methods or len({r["eval_seed"] for r in run.values()}) != 1:
                    raise ValueError(f"Unmatched methods or evaluation seeds for {key}")
                flat = run[FLAT]
                scores = dict(
                    terrain_cos=run[TERRAIN]["cos"],
                    flat_cos=flat["cos"],
                    fixed_path_cos=flat["cos_flat_reallocated"],
                    unguided_cos=run[UNGUIDED]["cos"],
                    unsupported_effort_pct=flat["unsupported_effort_pct"],
                )
                wins += int(scores["terrain_cos"] > scores["flat_cos"] + 1e-9)
                by_seed.append(scores)
            by_scenario.append(average(by_seed))
        by_crop[str(crop)] = average(by_scenario)

    means = average(list(by_crop.values()))
    delta = means["terrain_cos"] - means["flat_cos"]
    return dict(
        n_crops=len(crops),
        scenarios_per_crop=len(scenarios),
        seeds_per_scenario=len(seeds),
        n_paired_runs=len(grouped),
        fixed_path_effort_sweeps=3,
        **means,
        terrain_minus_flat=delta,
        relative_gain_pct=100.0 * delta / means["flat_cos"] if means["flat_cos"] else None,
        terrain_minus_fixed_path=means["terrain_cos"] - means["fixed_path_cos"],
        terrain_wins_runs=wins,
        terrain_wins_crops=sum(r["terrain_cos"] > r["flat_cos"] + 1e-9 for r in by_crop.values()),
        unguided_wins_crops=sum(r["unguided_cos"] > r["terrain_cos"] + 1e-9 for r in by_crop.values()),
        crop_means=by_crop,
    )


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
    target_method: str = TERRAIN,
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
        (FLAT, _blind_dyna),
        ("Random-Perturb + FBA", _std(lambda inst, sd: solve_random_perturb_repair(inst, num_iters=tot_it, num_ants=num_ants, window_len=12, repair_sweeps=2, dp_warmstart=True, seed=sd)[0])),
        ("DyNA w/o Water-Filling", _std(lambda inst, sd: solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, uniform_effort=True, seed=sd)[0])),
        ("DyNA w/o Adjoint-q", _std(lambda inst, sd: solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, use_adjoint_q=False, seed=sd)[0])),
        (UNGUIDED, _std(lambda inst, sd: solve_perturbative_aco(inst, num_iters=tot_it, num_ants=num_ants, window_len=12, repair_sweeps=2, dp_warmstart=True, seed=sd)[0])),
        ("Static-Prior DyNA", _std(lambda inst, sd: solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, static_prior_only=True, seed=sd)[0])),
        (TERRAIN, _std(lambda inst, sd: solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, static_prior_only=False, seed=sd)[0])),
    ]
    only_set = set(only_methods) if only_methods else None
    runners = [r for r in all_runners if only_set is None or r[0] in only_set]

    methods = [r[0] for r in runners]
    if only_set and only_set.difference(methods):
        raise ValueError(f"Unknown DEM methods: {sorted(only_set.difference(methods))}")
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

                if m == FLAT:
                    blind_raw_list.append(float(emeta["cos_blind_raw"]))
                    blind_path_only_list.append(float(emeta["cos_blind_path_only"]))
                    blind_wasted_q_list.append(float(emeta["wasted_effort_pct"]))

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
                        type0_link_reduction_pct=float(real_inst.metadata["type0_link_reduction_pct"]),
                        type1_link_reduction_pct=float(real_inst.metadata["type1_link_reduction_pct"]),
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
                        cos_flat_reallocated=float(emeta["cos_blind_path_only"]) if "cos_blind_path_only" in emeta else None,
                        unsupported_effort_pct=float(emeta["wasted_effort_pct"]) if "wasted_effort_pct" in emeta else None,
                    )
                )

            per_inst_scores[m].append(float(np.mean(sc_l)))
            per_inst_times[m].append(float(np.mean(tm_l)))

        br_s = per_inst_scores[FLAT][-1] if FLAT in per_inst_scores else float("nan")
        dy_s = per_inst_scores[TERRAIN][-1] if TERRAIN in per_inst_scores else float("nan")
        print(
            f"[{group}] inst {idx + 1}/{len(pairs)} ({patch_meta['patch_id']}, {scen_meta['drift_mode']}) done | "
            f"FlatPlan={br_s:.4f} DyNA={dy_s:.4f}",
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
        if m == FLAT:
            rec["cos_flat_mean"] = float(np.mean(blind_raw_list))
            rec["cos_flat_reallocated_mean"] = float(np.mean(blind_path_only_list))
            rec["unsupported_effort_pct_mean"] = float(np.mean(blind_wasted_q_list))
        extra[m] = rec

    if TERRAIN in per_inst_scores and len(methods) >= 2:
        summary = compute_stats_summary(
            per_inst_scores, per_inst_times, methods, target_method=TERRAIN, extra=extra
        )
    else:
        summary = dict(
            n_instances=len(pairs),
            target_method=TERRAIN,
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
        mean_type0_link_reduction_pct=float(np.mean([p[0].metadata["type0_link_reduction_pct"] for p in pairs])),
        mean_type1_link_reduction_pct=float(np.mean([p[0].metadata["type1_link_reduction_pct"] for p in pairs])),
        method_order=[r[0] for r in all_runners],
        per_instance_records=per_instance_records,
    )
    if only_methods is None:
        summary["terrain_analysis"] = terrain_comparison(per_instance_records)
    print(f"[{suite_name}] {len(pairs)} crop–scenario pairs, {n_seeds} solver seeds", flush=True)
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
        if m == FLAT:
            blind_raw_list = [float(r["cos"]) for r in m_recs]
            blind_path_only_list = [float(r["cos_flat_reallocated"]) for r in m_recs]
            blind_wasted_q_list = [float(r["unsupported_effort_pct"]) for r in m_recs]
            rec["cos_flat_mean"] = float(np.mean(blind_raw_list))
            rec["cos_flat_reallocated_mean"] = float(np.mean(blind_path_only_list))
            rec["unsupported_effort_pct_mean"] = float(np.mean(blind_wasted_q_list))
        extra[m] = rec

    merged = compute_stats_summary(
        per_inst_scores, per_inst_times, method_order, target_method=TERRAIN, extra=extra
    )
    for k in ("group", "suite_name", "terrain_type", "purpose", "K", "T", "max_turn_deg_limit", "relief_min_m", "relief_max_m", "mean_type0_link_reduction_pct", "mean_type1_link_reduction_pct"):
        merged[k] = existing[k]
    merged["terrain_analysis"] = terrain_comparison(all_recs)
    merged["method_order"] = method_order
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
        with open(wpath, encoding="utf-8") as f:
            sdata = json.load(f)
        records = sdata["per_instance_records"]
        analysis = terrain_comparison(records)
        if (sdata["group"] != group or analysis["n_crops"] != len(manifest["groups"][group]["patches"])
                or analysis["scenarios_per_crop"] != len(REAL_DEM_GROUP_CONFIGS[group]["scenarios"])
                or sdata["n_instances"] != analysis["n_crops"] * analysis["scenarios_per_crop"]
                or any(r["group"] != group for r in records)
                or {r["method"] for r in records} != set(sdata["methods"])):
            raise ValueError(f"Incomplete or mismatched DEM group {group}")
        sdata["terrain_analysis"] = analysis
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
        "# Simulated search on Mapzen elevation data",
        "",
        "The [manifest](../../dyna_search/data/real_dem_manifest.json) identifies the AWS Skadi tiles, "
        "compressed-file hashes and crop coordinates. [Mapzen](https://github.com/tilezen/joerd/blob/master/docs/data-sources.md) "
        "combines elevation sources. Individual crop lineage is unverified. The 40 × 40 grids use nominal 30 m spacing. "
        "Target motion, sensing and aircraft motion are simulated.",
        "",
        "## Terrain and sampling",
        "",
        "Link reduction is the mean of 100 × (1 − DEM link count / flat link count) for positive-weight sensor links. "
        "Changes in the sensing footprint can add or remove links, so this net change cannot measure ray blockage alone.",
        "",
        "| Group | Region (tile) | Crops × scenarios × seeds | Relief (m) | Link reduction (Scout / Fine) | Turn limit |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for group, sdata in merged.items():
        tile = manifest["groups"][group]
        t = sdata["terrain_analysis"]
        lines.append(
            f"| **{group}** | {tile['region']} (`{tile['tile_id']}`) | "
            f"{t['n_crops']} × {t['scenarios_per_crop']} × {t['seeds_per_scenario']} | "
            f"{sdata['relief_min_m']:.1f}–{sdata['relief_max_m']:.1f} | "
            f"{sdata['mean_type0_link_reduction_pct']:.1f}% / {sdata['mean_type1_link_reduction_pct']:.1f}% | "
            f"{sdata['max_turn_deg_limit']:.0f}° |"
        )

    lines.extend([
        "",
        "## Paired comparison of planning models",
        "",
        "Both DyNA variants share the target prior, terrain-dependent drift, starts, motion constraints and solver seeds. "
        "Only the flat variant plans with zero elevations. All plans are scored on the DEM. "
        "The contrast combines line-of-sight blockage, field of view, slant range and angle-dependent detection weights.",
        "",
        "Flat COS discards effort on links absent from the DEM sensor table (unsupported effort). "
        "Fixed-path COS uses three effort reallocation sweeps on the same flat-planned paths. "
        "This diagnostic provides no optimality guarantee. The remaining difference cannot isolate a path-only effect. "
        "Flat runtime includes rescoring and reallocation. This comparison uses no common time limit.",
        "",
        "| Group | Flat COS | Unsupported effort | Fixed-path COS | DEM COS | DEM − flat (relative to flat) | DEM − fixed-path |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for group, sdata in merged.items():
        t = sdata["terrain_analysis"]
        rel = t["relative_gain_pct"]
        pct = f" ({rel:+.2f}%)" if rel is not None else ""
        lines.append(
            f"| **{group}** | {t['flat_cos']:.5f} | {t['unsupported_effort_pct']:.1f}% | "
            f"{t['fixed_path_cos']:.5f} | {t['terrain_cos']:.5f} | {t['terrain_minus_flat']:+.5f}{pct} | "
            f"{t['terrain_minus_fixed_path']:+.5f} |"
        )

    lines.extend([
        "",
        "Crop means average solver seeds within each scenario, then scenarios within each crop. "
        "Counts are descriptive. The crops in each region share one source tile.",
        "",
        "| Group | DEM DyNA > flat DyNA (runs) | DEM DyNA > flat DyNA (crops) | Unguided A-BSRR > DEM DyNA (crops) |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for group, sdata in merged.items():
        t = sdata["terrain_analysis"]
        lines.append(
            f"| **{group}** | {t['terrain_wins_runs']}/{t['n_paired_runs']} | "
            f"{t['terrain_wins_crops']}/{t['n_crops']} | {t['unguided_wins_crops']}/{t['n_crops']} |"
        )

    lines.extend([
        "",
        "## Exploratory comparisons by crop and scenario",
        "",
        "COS means and population SDs (ddof = 0), Friedman ranks and tests, and W/T/L use one seed-averaged score "
        "per crop–scenario pair. Feasibility counts individual runs. W/T/L is from DyNA-Search’s perspective "
        "(tie tolerance 1e-9). One-sided paired Wilcoxon signed-rank tests favoring higher DyNA COS use Holm "
        "adjustment across the other methods within each group. Scenarios sharing a crop may be correlated. "
        "These exploratory p-values do not establish significance across independent terrain samples.",
    ])
    for group, sdata in merged.items():
        lines.append(
            f"\n## {group}: {sdata['suite_name']} ({sdata['n_instances']} crop–scenario pairs, $K={sdata['K']}$, $T={sdata['T']}$, "
            f"Turn $\\le {sdata['max_turn_deg_limit']:.0f}^\\circ$, Friedman $\\chi^2={sdata['friedman_chi2']:.2f}$, $p={sdata['friedman_p']:.2e}$)\n"
        )
        lines.append("| Method | Mean COS ± Std | Max Turn (°) | Feas Rate | Pair Dist (m) | FoV Ovl (%) | Time (s) | Rank | W/T/L | Holm-p |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m, r in sdata["methods"].items():
            wtl = f"{r['wins']}/{r['ties']}/{r['losses']}" if r["wins"] is not None else "—"
            hp = f"{r['holm_wilcoxon_p']:.4g}" if r["holm_wilcoxon_p"] is not None else "—"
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
        ("Real-A", "real_a_grand_canyon_N36W113", "Real-A  |  Grand Canyon  |  Mapzen DEM, 30 m grid  |  Simulated search, seed 101"),
        ("Real-B", "real_b_blue_ridge_N35W083", "Real-B  |  Blue Ridge  |  Mapzen DEM, 30 m grid  |  Simulated search, seed 101"),
        ("Real-C", "real_c_rockies_N39W106", "Real-C  |  Colorado Rockies  |  Mapzen DEM, 30 m grid  |  Simulated search, seed 101"),
    ]:
        real_inst, _ = generate_real_dem_pair(group, crop_idx=0, scenario_idx=0)
        p_ng, _ = solve_ngasp(real_inst, ng_m, device, num_iters=24, num_ants=6, seed=101)
        p_cm = solve_cmv(real_inst, competitive=True)
        p_dy, _, _ = solve_dyna_search(real_inst, dyna_m, device, num_macro_steps=6, inner_iters=4, num_ants=6, seed=101)
        render_threeway_smooth_gif(
            real_inst,
            [("NGASP (TEVC'26)", p_ng, "#A78BFA"), ("CMV (ESWA'26)", p_cm, "#F59E0B"), (TERRAIN, p_dy, "#00E5FF")],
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
