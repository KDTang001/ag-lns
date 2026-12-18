"""Stage 3 & Stage 5 Equal-Wall-Clock Benchmark, Multi-Seed Training, and Ablation Runner
for the DyNA-LNS decoupled neural large neighborhood search controller (`runs/lns_branch/`).
"""
from __future__ import annotations

import os
if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.env.real_dem import (
    REAL_DEM_GROUP_CONFIGS,
    build_real_dem_suite,
    compute_fleet_coordination_metrics,
)
from dyna_search.solvers.baselines import solve_fab_dp
from dyna_search.solvers.dyna_lns import solve_dyna_lns
from dyna_search.solvers.feasibility import check_plan_feasibility
from scripts.run_p1_experiments import _sample_anytime, compute_stats_summary


def _warmup_numba() -> None:
    """Trigger Numba JIT compilation before any timed wall-clock runs."""
    w0 = generate_ma_ospv_instance(
        grid_h=10, grid_w=10, horizon=12, num_agents=2, effort_budget=2, seed=1
    )
    solve_fab_dp(w0, max_iters=2, seed=0)
    solve_dyna_lns(w0, mode="adaptive_alns", max_macro_steps=4, seed=0)

    w1 = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=14, num_agents=2, effort_budget=2,
        cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
        use_25d_dem=True, dem_relief_m=180.0, uav_altitude_agl=55.0,
        fov_half_angle_deg=70.0, max_turn_deg=60.0, seed=2,
    )
    solve_fab_dp(w1, max_iters=2, seed=0)
    solve_dyna_lns(w1, mode="adaptive_alns", max_macro_steps=4, seed=0)


def build_gate_suites(smoke: bool = False) -> Dict[str, Dict[str, Any]]:
    """Build exact Stage-3 / P1 / Mapzen Real-A/B/C equal wall-clock benchmark suites."""
    n_p1_v = 1 if smoke else 20
    n_p1_s = 1 if smoke else 12

    wc_vortex = [
        generate_ma_ospv_instance(
            grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
            num_modes=4, drift_mode="vortex", drift_strength=2.5, effort_budget=3,
            alpha=1.5, nu=2.6, sensor_gain=0.14, seed=4100 + i,
        )
        for i in range(n_p1_v)
    ]
    wc_dem = [
        generate_ma_ospv_instance(
            grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
            cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
            num_modes=4, drift_mode="uniform", drift_strength=2.2, effort_budget=3,
            sensor_gain=0.8, use_25d_dem=True, dem_relief_m=220.0,
            uav_altitude_agl=60.0, fov_half_angle_deg=68.0, seed=4200 + i,
        )
        for i in range(n_p1_v)
    ]
    wc_smooth = [
        generate_ma_ospv_instance(
            grid_h=64, grid_w=64, horizon=75, num_agents=4, heterogeneous=True,
            obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
            effort_budget=4, alpha=1.45, nu=3.2, sensor_gain=0.22,
            max_turn_deg=60.0, seed=4300 + i,
        )
        for i in range(n_p1_s)
    ]

    suites: Dict[str, Dict[str, Any]] = {
        "Vortex25_2s": {"instances": wc_vortex, "wall_budget_s": 2.0, "n_seeds": 1 if smoke else 2, "is_real": False},
        "DEM25_2s": {"instances": wc_dem, "wall_budget_s": 2.0, "n_seeds": 1 if smoke else 2, "is_real": False},
        "Smooth64_5s": {"instances": wc_smooth, "wall_budget_s": 5.0, "n_seeds": 1, "is_real": False},
    }
    for grp in ("Real-A", "Real-B", "Real-C"):
        pairs = build_real_dem_suite(grp)
        real_insts = [pair[0] for pair in (pairs[:1] if smoke else pairs)]
        for bud in (2.0, 4.0):
            suites[f"{grp}_{int(bud)}s"] = {
                "instances": real_insts,
                "wall_budget_s": float(bud),
                "n_seeds": 1 if smoke else 2,
                "is_real": True,
                "group": grp,
            }
    return suites


def evaluate_wallclock_lns_suite(
    suite_name: str,
    instances: List[Any],
    runners: List[Tuple[str, Callable[[Any, int], Tuple[Any, List[Tuple[float, float]], Dict[str, Any]]]]],
    target_method: str,
    wall_budget_s: float,
    n_seeds: int = 2,
    is_real: bool = False,
) -> Dict[str, Any]:
    """Run strict equal-wall-clock evaluation with separate pre-deadline COS & overrun stats."""
    methods = [r[0] for r in runners]
    per_inst_scores: Dict[str, List[float]] = {m: [] for m in methods}
    per_inst_times: Dict[str, List[float]] = {m: [] for m in methods}
    extra: Dict[str, Dict[str, Any]] = {}
    ckpts = [wall_budget_s * f for f in (0.1, 0.25, 0.5, 0.75, 1.0)]

    run_accum: Dict[str, Dict[str, List[Any]]] = {
        m: {
            "strict_cos": [], "returned_s": [], "overrun_s": [], "last_accept_s": [],
            "warmstart_s": [], "feas": [], "max_turn": [], "pair_dist": [], "fov_ovl": [],
            "anytime": [], "op_counts": [], "op_accepts": [],
        }
        for m in methods
    }

    for idx, inst in enumerate(instances):
        for m, run_fn in runners:
            inst_cos_l, inst_ret_l = [], []
            for sd in range(n_seeds):
                seed = 5000 + 1000 * sd + idx
                t0 = time.perf_counter()
                plan, alog, meta = run_fn(inst, seed)
                wall_dt = time.perf_counter() - t0
                rep = check_plan_feasibility(inst, plan, check_efforts=True)

                alog_within = [(float(tl), float(cl)) for (tl, cl) in alog if tl <= float(wall_budget_s) + 1e-9]
                strict_cos = float(alog_within[-1][1]) if alog_within else float(meta.get("cos_at_budget", plan.cos))
                returned_s = float(meta.get("returned_s", wall_dt))
                overrun_s = float(meta.get("budget_overrun_s", max(0.0, returned_s - float(wall_budget_s))))
                last_acc_s = float(
                    meta.get("last_accept_s", alog_within[-1][0] if alog_within else wall_dt)
                )

                inst_cos_l.append(strict_cos)
                inst_ret_l.append(returned_s)
                ra = run_accum[m]
                ra["strict_cos"].append(strict_cos)
                ra["returned_s"].append(returned_s)
                ra["overrun_s"].append(overrun_s)
                ra["last_accept_s"].append(last_acc_s)
                ra["warmstart_s"].append(float(meta.get("warmstart_s", 0.0)))
                ra["feas"].append(bool(rep.feasible))
                ra["max_turn"].append(float(rep.max_turn_deg))
                ra["anytime"].append(_sample_anytime(alog, ckpts))
                if "op_counts" in meta:
                    ra["op_counts"].append(meta["op_counts"])
                    ra["op_accepts"].append(meta["op_accepts"])
                if is_real:
                    cm = compute_fleet_coordination_metrics(inst, plan)
                    ra["pair_dist"].append(float(cm["mean_pair_dist_m"]))
                    ra["fov_ovl"].append(float(cm["fov_overlap_pct"]))

            per_inst_scores[m].append(float(np.mean(inst_cos_l)))
            per_inst_times[m].append(float(np.mean(inst_ret_l)))

    for m in methods:
        ra = run_accum[m]
        rec: Dict[str, Any] = {
            "cos_at_budget_mean": float(np.mean(ra["strict_cos"])),
            "cos_at_budget_std": float(np.std(ra["strict_cos"])),
            "returned_s_mean": float(np.mean(ra["returned_s"])),
            "overrun_s_mean": float(np.mean(ra["overrun_s"])),
            "overrun_s_max": float(np.max(ra["overrun_s"])),
            "last_accept_s_mean": float(np.mean(ra["last_accept_s"])),
            "warmstart_s_mean": float(np.mean(ra["warmstart_s"])),
            "feasible_rate_pct": 100.0 * sum(1 for x in ra["feas"] if x) / max(1, len(ra["feas"])),
            "feasible_runs": int(sum(1 for x in ra["feas"] if x)),
            "total_runs": int(len(ra["feas"])),
            "max_turn_deg": float(max(ra["max_turn"])) if ra["max_turn"] else 0.0,
            "anytime_t": ckpts,
            "anytime_cos": np.mean(np.asarray(ra["anytime"], dtype=np.float64), axis=0).tolist(),
        }
        if ra["pair_dist"]:
            rec["pair_dist_m"] = float(np.mean(ra["pair_dist"]))
            rec["fov_overlap_pct"] = float(np.mean(ra["fov_ovl"]))
        if ra["op_counts"]:
            op_keys = list(ra["op_counts"][0].keys())
            rec["mean_op_counts"] = {k: float(np.mean([d[k] for d in ra["op_counts"]])) for k in op_keys}
            rec["mean_op_accepts"] = {k: float(np.mean([d[k] for d in ra["op_accepts"]])) for k in op_keys}
        extra[m] = rec

    summary = compute_stats_summary(
        per_inst_scores, per_inst_times, methods, target_method=target_method, extra=extra
    )
    summary["wall_budget_s"] = float(wall_budget_s)
    return summary


def run_non_neural_gate_worker(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup_numba()
    suites = build_gate_suites(smoke=bool(args.smoke))
    all_names = list(suites.keys())
    if args.suite_filter:
        chosen = [s.strip() for s in args.suite_filter.split(",") if s.strip()]
    else:
        chosen = [s for i, s in enumerate(all_names) if (i % args.num_workers) == args.worker_id]

    def _runners(budget_s: float):
        def _fab(inst, sd):
            lg: List[Tuple[float, float]] = []
            t0 = time.perf_counter()
            p, _ = solve_fab_dp(inst, max_iters=10, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
            dt = time.perf_counter() - t0
            return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - budget_s)}

        def _lns(mode: str, tol_max: float):
            def _fn(inst, sd):
                lg: List[Tuple[float, float]] = []
                p, _, meta = solve_dyna_lns(
                    inst, mode=mode, wall_budget_s=budget_s, dp_warmstart_frac=0.15,
                    tol_max=tol_max, seed=sd, anytime_log=lg,
                )
                return p, lg, meta
            return _fn

        return [
            ("Classical FAB-DP", _fab),
            ("Random-LNS", _lns("random_lns", 0.004)),
            ("Heuristic-ALNS", _lns("heuristic_alns", 0.004)),
            ("Adaptive-ALNS (tol=0.0)", _lns("adaptive_alns", 0.0)),
            ("Adaptive-ALNS (tol=0.004)", _lns("adaptive_alns", 0.004)),
        ]

    out: Dict[str, Any] = {}
    for sname in chosen:
        cfg = suites[sname]
        t0 = time.perf_counter()
        res = evaluate_wallclock_lns_suite(
            sname,
            cfg["instances"],
            _runners(cfg["wall_budget_s"]),
            target_method="Adaptive-ALNS (tol=0.004)",
            wall_budget_s=cfg["wall_budget_s"],
            n_seeds=cfg["n_seeds"],
            is_real=cfg["is_real"],
        )
        out[sname] = res
        print(f"[Gate worker {args.worker_id}] finished {sname} in {time.perf_counter() - t0:.1f}s", flush=True)

    out_path = os.path.join(args.out_dir, f"gate_worker_{args.worker_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Gate worker {args.worker_id}] saved {out_path}", flush=True)


def aggregate_non_neural_gate(args: argparse.Namespace) -> None:
    merged: Dict[str, Any] = {}
    for wid in range(args.num_workers):
        p = os.path.join(args.out_dir, f"gate_worker_{wid}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                merged.update(json.load(f))

    ordered = [
        "Vortex25_2s", "DEM25_2s", "Smooth64_5s",
        "Real-A_2s", "Real-A_4s", "Real-B_2s", "Real-B_4s", "Real-C_2s", "Real-C_4s",
    ]
    md_lines = ["# Stage 3 Non-Neural LNS vs Classical FAB-DP Gate\n"]
    for sname in ordered:
        if sname not in merged:
            continue
        s = merged[sname]
        md_lines.append(
            f"## {sname} (n={s['n_instances']}, wall={s['wall_budget_s']}s, "
            f"Friedman chi2={s['friedman_chi2']:.2f}, p={s['friedman_p']:.3e})\n"
        )
        md_lines.append(
            "| Method | Strict COS ± Std | Warm (s) | Ret (s) | Overrun max (s) | Feas | Rank | W/T/L | Holm-p |\n"
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        for m, r in s["methods"].items():
            wtl = f"{r['wins']}/{r['ties']}/{r['losses']}" if r["wins"] is not None else "—"
            hp = f"{r['holm_wilcoxon_p']:.4g}" if r["holm_wilcoxon_p"] is not None else "—"
            md_lines.append(
                f"| {m} | {r['cos_at_budget_mean']:.5f} ± {r['cos_at_budget_std']:.5f} "
                f"| {r['warmstart_s_mean']:.3f} | {r['returned_s_mean']:.3f} | {r['overrun_s_max']:.3f} "
                f"| {r['feasible_rate_pct']:.1f}% | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
            )
        ck = next(iter(s["methods"].values()))["anytime_t"]
        md_lines.append("\n**Anytime Trajectory (Strict t <= checkpoint)**\n")
        md_lines.append("| Method | " + " | ".join(f"{t:.2f}s" for t in ck) + " |")
        md_lines.append("| :--- | " + " | ".join([":---:"] * len(ck)) + " |")
        for m, r in s["methods"].items():
            md_lines.append("| " + m + " | " + " | ".join(f"{v:.5f}" for v in r["anytime_cos"]) + " |")
        md_lines.append("")

    with open(os.path.join(args.out_dir, "non_neural_gate.json"), "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    with open(os.path.join(args.out_dir, "non_neural_gate.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[Gate Aggregate] wrote {os.path.join(args.out_dir, 'non_neural_gate.md')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["non_neural_gate", "aggregate_gate"],
        required=True,
    )
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--suite-filter", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default=os.path.join("runs", "lns_branch"))
    args = parser.parse_args()

    if args.stage == "non_neural_gate":
        run_non_neural_gate_worker(args)
    elif args.stage == "aggregate_gate":
        aggregate_non_neural_gate(args)


if __name__ == "__main__":
    main()
