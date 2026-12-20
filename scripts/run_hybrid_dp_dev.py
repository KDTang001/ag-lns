"""Dev-set controlled warmstart ablation & adaptive-depth exploration.

Runs strictly on DEVELOPMENT suites disjoint from all formal test suites:
  - Vortex25_Dev  (n=16, 25x25, T=45, K=3, 2.0s, seeds 95100..95115)
  - DEM25_Dev     (n=16, 25x25, T=45, K=3, 2.0s, seeds 95200..95215)
  - Smooth48_Dev  (n=12, 48x48, T=60, K=4, 3.5s, seeds 95300..95311)
  - Large80_Dev   (n=12, 80x80, T=60, K=6, 6.0s, seeds 96100..96111)  [NEW]
  - Large96_Dev   (n=12, 96x96, T=60, K=8, 8.0s, seeds 96200..96211)  [NEW]

Tests the 3 x 4 x 2 = 24 fixed grid:
  sweeps in {1, 3, 6} x frac in {0.15, 0.30, 0.45, 0.58} x polish in {False, True}
plus 6 dimensionless, scale-invariant adaptive strategies (no test-set hardcoding).
Saves raw JSON and a complete markdown comparison report inside `runs/hybrid_dp_warmstart/dev/`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.solvers.dyna_lns import solve_dyna_lns
from dyna_search.solvers.feasibility import check_plan_feasibility
from scripts.run_lns_benchmarks import _warmup_numba

DEV_SUITE_NAMES = ("Vortex25_Dev", "DEM25_Dev", "Smooth48_Dev", "Large80_Dev", "Large96_Dev")


def build_dev_suites(smoke: bool = False) -> Dict[str, Dict[str, Any]]:
    n_s = 1 if smoke else 16
    n_m = 1 if smoke else 12
    n_l = 1 if smoke else 12
    v_insts = [
        generate_ma_ospv_instance(
            grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
            num_modes=4, drift_mode="vortex", drift_strength=2.5, effort_budget=3,
            alpha=1.5, nu=2.6, sensor_gain=0.14, seed=95100 + i,
        )
        for i in range(n_s)
    ]
    d_insts = [
        generate_ma_ospv_instance(
            grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
            cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
            num_modes=4, drift_mode="uniform", drift_strength=2.2, effort_budget=3,
            sensor_gain=0.8, use_25d_dem=True, dem_relief_m=220.0,
            uav_altitude_agl=60.0, fov_half_angle_deg=68.0, seed=95200 + i,
        )
        for i in range(n_s)
    ]
    s_insts = [
        generate_ma_ospv_instance(
            grid_h=48, grid_w=48, horizon=60, num_agents=4, heterogeneous=True,
            obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
            effort_budget=4, alpha=1.45, nu=3.0, sensor_gain=0.20,
            max_turn_deg=60.0, seed=95300 + i,
        )
        for i in range(n_m)
    ]
    l80_insts = [
        generate_ma_ospv_instance(
            grid_h=80, grid_w=80, horizon=60, num_agents=6, heterogeneous=True,
            obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
            effort_budget=3, alpha=1.6, nu=3.5, sensor_gain=0.14, seed=96100 + i,
        )
        for i in range(n_l)
    ]
    l96_insts = [
        generate_ma_ospv_instance(
            grid_h=96, grid_w=96, horizon=60, num_agents=8, heterogeneous=True,
            obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
            effort_budget=3, alpha=1.6, nu=3.5, sensor_gain=0.14, seed=96200 + i,
        )
        for i in range(n_l)
    ]
    return {
        "Vortex25_Dev": {"instances": v_insts, "wall_budget_s": 2.0},
        "DEM25_Dev": {"instances": d_insts, "wall_budget_s": 2.0},
        "Smooth48_Dev": {"instances": s_insts, "wall_budget_s": 3.5},
        "Large80_Dev": {"instances": l80_insts, "wall_budget_s": 6.0},
        "Large96_Dev": {"instances": l96_insts, "wall_budget_s": 8.0},
    }


def build_configs(smoke: bool = False) -> List[Tuple[str, Dict[str, Any]]]:
    cfgs: List[Tuple[str, Dict[str, Any]]] = []
    if smoke:
        return [
            ("F_sw1_f15_p0", dict(dp_warmstart_sweeps=1, dp_warmstart_frac=0.15, dp_warmstart_polish=False)),
            ("F_sw6_f58_p1", dict(dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_warmstart_polish=True)),
            ("A_d10_r40_p0", dict(dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_warmstart_polish=False,
                                  dp_warmstart_adaptive=True, dp_warmstart_min_sweeps=1,
                                  dp_warmstart_gain_decay_ratio=0.10, dp_warmstart_reserve_frac=0.40)),
        ]
    for sw in (1, 3, 6):
        for fr in (0.15, 0.30, 0.45, 0.58):
            for pol in (False, True):
                name = f"F_sw{sw}_f{int(round(fr*100))}_p{int(pol)}"
                cfgs.append((name, dict(
                    dp_warmstart_sweeps=sw,
                    dp_warmstart_frac=fr,
                    dp_warmstart_polish=pol,
                    dp_warmstart_adaptive=False,
                )))
    # Dimensionless, scale-invariant adaptive strategies
    cfgs.extend([
        ("A_d05_r40_p0", dict(dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_warmstart_polish=False,
                              dp_warmstart_adaptive=True, dp_warmstart_min_sweeps=1,
                              dp_warmstart_gain_decay_ratio=0.05, dp_warmstart_reserve_frac=0.40)),
        ("A_d10_r40_p0", dict(dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_warmstart_polish=False,
                              dp_warmstart_adaptive=True, dp_warmstart_min_sweeps=1,
                              dp_warmstart_gain_decay_ratio=0.10, dp_warmstart_reserve_frac=0.40)),
        ("A_d15_r45_p0", dict(dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_warmstart_polish=False,
                              dp_warmstart_adaptive=True, dp_warmstart_min_sweeps=1,
                              dp_warmstart_gain_decay_ratio=0.15, dp_warmstart_reserve_frac=0.45)),
        ("A_d10_r40_p1", dict(dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_warmstart_polish=True,
                              dp_warmstart_adaptive=True, dp_warmstart_min_sweeps=1,
                              dp_warmstart_gain_decay_ratio=0.10, dp_warmstart_reserve_frac=0.40)),
        ("A_d15_r50_p1", dict(dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_warmstart_polish=True,
                              dp_warmstart_adaptive=True, dp_warmstart_min_sweeps=1,
                              dp_warmstart_gain_decay_ratio=0.15, dp_warmstart_reserve_frac=0.50)),
        ("A_rel1e3_r42_p0", dict(dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_warmstart_polish=False,
                                 dp_warmstart_adaptive=True, dp_warmstart_min_sweeps=1,
                                 dp_warmstart_min_rel_gain=0.001, dp_warmstart_reserve_frac=0.42)),
    ])
    return cfgs


def _run_config_worker(task: Tuple[str, Dict[str, Any], int, bool, str]) -> str:
    cname, ckw, reps, smoke, out_dir = task
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _warmup_numba()
    suites = build_dev_suites(smoke=smoke)
    t_all = time.perf_counter()
    res: Dict[str, Any] = {"config": cname, "params": ckw, "suites": {}}
    for sname in DEV_SUITE_NAMES:
        scfg = suites[sname]
        b_s = float(scfg["wall_budget_s"])
        recs = []
        for idx, inst in enumerate(scfg["instances"]):
            for rep in range(reps):
                sd = 6000 + 1000 * rep + idx
                lg: List[Tuple[float, float]] = []
                p, _, meta = solve_dyna_lns(
                    inst,
                    mode="factorized_alns",
                    op_sel="uniform",
                    tgt_sel="uniform",
                    temp_sel="uniform",
                    wall_budget_s=b_s,
                    tol_max=0.0,
                    op3_mode="disable",
                    seed=sd,
                    anytime_log=lg,
                    **ckw,
                )
                frep = check_plan_feasibility(inst, p, check_efforts=True)
                within = [(float(tl), float(cl)) for (tl, cl) in lg if tl <= b_s + 1e-9]
                strict_cos = float(within[-1][1]) if within else float(meta.get("cos_at_budget", p.cos))
                recs.append({
                    "inst_idx": idx,
                    "rep": rep,
                    "seed": sd,
                    "init0_cos": float(meta["warmstart_init0_cos"]),
                    "warm_cos": float(meta["warmstart_cos"]),
                    "strict_cos": strict_cos,
                    "warm_s": float(meta["warmstart_s"]),
                    "warm_frac_used": float(meta["warmstart_s"]) / b_s,
                    "sweeps_done": int(meta["warmstart_sweeps_completed"]),
                    "dp_passes": int(meta["warmstart_dp_passes"]),
                    "mean_dp_pass_s": float(meta["warmstart_mean_dp_pass_s"]),
                    "polish_s": float(meta["warmstart_total_polish_s"]),
                    "stop_reason": str(meta["warmstart_stop_reason"]),
                    "macro_steps": int(meta["macro_steps"]),
                    "op_counts": meta["op_counts"],
                    "op_masked": meta["op_masked_out_steps"],
                    "returned_s": float(meta["returned_s"]),
                    "overrun_ms": 1000.0 * float(meta["budget_overrun_s"]),
                    "feasible": bool(frep.feasible),
                })
        res["suites"][sname] = {"wall_budget_s": b_s, "n_instances": len(scfg["instances"]), "records": recs}
    out_p = os.path.join(out_dir, f"dev_{cname}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f)
    print(f"[Dev] {cname} finished in {time.perf_counter()-t_all:.1f}s -> {out_p}", flush=True)
    return out_p


def _summarize(out_dir: str, cfgs: List[Tuple[str, Dict[str, Any]]]) -> None:
    data = {}
    for cname, _ in cfgs:
        p = os.path.join(out_dir, f"dev_{cname}.json")
        if os.path.exists(p):
            data[cname] = json.load(open(p, encoding="utf-8"))
    ref_name = "F_sw1_f15_p0"
    assert ref_name in data, "Reference config F_sw1_f15_p0 missing!"

    def _inst_means(cfg_d: Dict[str, Any], sname: str, key: str = "strict_cos") -> np.ndarray:
        recs = cfg_d["suites"][sname]["records"]
        n = int(cfg_d["suites"][sname]["n_instances"])
        reps = sorted(set(r["rep"] for r in recs))
        mat = np.zeros((n, len(reps)), dtype=np.float64)
        for r in recs:
            mat[r["inst_idx"], reps.index(r["rep"])] = float(r[key])
        return mat.mean(axis=1)

    summary: Dict[str, Any] = {"reference": ref_name, "configs": {}}
    md: List[str] = [
        "# Dev-Set Warmstart Controlled Ablation & Adaptive Exploration\n",
        f"Baseline reference: `{ref_name}` (current canonical UU: 1 sweep, 15% cap, no polish).\n",
        "| Config | Vortex25 Δbp | DEM25 Δbp | Smooth48 Δbp | Large80 Δbp | Large96 Δbp | Large Avg Δbp | Sm/Med Avg Δbp | Lg Sweeps | Lg Warm% | Lg Steps | p95 Ovr(ms) | Feas |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ranked = []
    for cname, blk in data.items():
        row: Dict[str, Any] = {"params": blk["params"], "suites": {}}
        all_ovr = []
        all_feas = []
        deltas = {}
        for sname in DEV_SUITE_NAMES:
            recs = blk["suites"][sname]["records"]
            sc = _inst_means(blk, sname, "strict_cos")
            rc = _inst_means(data[ref_name], sname, "strict_cos")
            d = (sc - rc) * 1e4
            w = int(np.sum(d > 1e-9))
            l = int(np.sum(d < -1e-9))
            try:
                rp = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if (w + l) else 1.0
            except Exception:
                rp = 1.0
            deltas[sname] = float(d.mean())
            ovr = [r["overrun_ms"] for r in recs]
            feas = [r["feasible"] for r in recs]
            all_ovr.extend(ovr)
            all_feas.extend(feas)
            stops: Dict[str, int] = {}
            for r in recs:
                stops[r["stop_reason"]] = stops.get(r["stop_reason"], 0) + 1
            row["suites"][sname] = {
                "strict_cos": float(sc.mean()),
                "warm_cos": float(_inst_means(blk, sname, "warm_cos").mean()),
                "init0_cos": float(_inst_means(blk, sname, "init0_cos").mean()),
                "delta_bp": float(d.mean()),
                "raw_p": rp,
                "W": w, "L": l,
                "warm_s": float(np.mean([r["warm_s"] for r in recs])),
                "warm_pct": float(100.0 * np.mean([r["warm_frac_used"] for r in recs])),
                "sweeps_done": float(np.mean([r["sweeps_done"] for r in recs])),
                "dp_passes": float(np.mean([r["dp_passes"] for r in recs])),
                "macro_steps": float(np.mean([r["macro_steps"] for r in recs])),
                "op1_masked_mean": float(np.mean([r["op_masked"]["Single-DP"] for r in recs])),
                "op2_masked_mean": float(np.mean([r["op_masked"]["Coupled-Pair"] for r in recs])),
                "p95_ovr_ms": float(np.percentile(ovr, 95)),
                "feas_pct": 100.0 * sum(feas) / max(1, len(feas)),
                "stop_reasons": stops,
            }
        lg_avg = 0.5 * (deltas["Large80_Dev"] + deltas["Large96_Dev"])
        sm_avg = (deltas["Vortex25_Dev"] + deltas["DEM25_Dev"] + deltas["Smooth48_Dev"]) / 3.0
        lg_sw = 0.5 * (row["suites"]["Large80_Dev"]["sweeps_done"] + row["suites"]["Large96_Dev"]["sweeps_done"])
        lg_wp = 0.5 * (row["suites"]["Large80_Dev"]["warm_pct"] + row["suites"]["Large96_Dev"]["warm_pct"])
        lg_st = 0.5 * (row["suites"]["Large80_Dev"]["macro_steps"] + row["suites"]["Large96_Dev"]["macro_steps"])
        p95_ovr = float(np.percentile(all_ovr, 95))
        feas_pct = 100.0 * sum(all_feas) / max(1, len(all_feas))
        row["large_avg_delta_bp"] = lg_avg
        row["sm_med_avg_delta_bp"] = sm_avg
        row["overall_p95_ovr_ms"] = p95_ovr
        row["overall_feas_pct"] = feas_pct
        summary["configs"][cname] = row
        ranked.append((cname, deltas, lg_avg, sm_avg, lg_sw, lg_wp, lg_st, p95_ovr, feas_pct))

    ranked.sort(key=lambda x: -x[2])
    for cname, deltas, lg_avg, sm_avg, lg_sw, lg_wp, lg_st, p95_ovr, feas_pct in ranked:
        md.append(
            f"| `{cname}` | {deltas['Vortex25_Dev']:+.1f} | {deltas['DEM25_Dev']:+.1f} | "
            f"{deltas['Smooth48_Dev']:+.1f} | {deltas['Large80_Dev']:+.1f} | {deltas['Large96_Dev']:+.1f} | "
            f"**{lg_avg:+.1f}** | {sm_avg:+.1f} | {lg_sw:.2f} | {lg_wp:.1f}% | {lg_st:.1f} | {p95_ovr:.1f} | {feas_pct:.1f}% |"
        )
    json.dump(summary, open(os.path.join(out_dir, "dev_summary.json"), "w", encoding="utf-8"), indent=2)
    open(os.path.join(out_dir, "dev_report.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="runs/hybrid_dp_warmstart/dev")
    p.add_argument("--workers", type=int, default=15)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--summarize_only", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cfgs = build_configs(smoke=bool(args.smoke))
    if not args.summarize_only:
        tasks = [(n, kw, 1 if args.smoke else int(args.reps), bool(args.smoke), args.out_dir) for n, kw in cfgs]
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            list(ex.map(_run_config_worker, tasks))
    _summarize(args.out_dir, cfgs)


if __name__ == "__main__":
    main()
