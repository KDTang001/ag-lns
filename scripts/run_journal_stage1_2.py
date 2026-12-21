"""Stage 1 (2x2 Factorized LNS Ablation) & Stage 2 (Core Component + Incremental Eval Ablation).

Follows the pre-specified protocol in journal_plan_and_audit.md:
  - Stage 1 runs on FRESH dev seed ranges (951xx/952xx/953xx), disjoint from test sets.
  - All 4 cells (UU, AU, UA, AA) fix op3_mode="disable", temp_sel="uniform", and CRN quantiles.
  - Extra references: Orig-Random (No-Op3) and Orig-Adaptive (No-Op3, adaptive temp).
  - R=3 independent solve seeds per instance; aggregated per instance before paired tests.
  - Block-randomized method order per (instance, rep) and OMP_NUM_THREADS=1.
  - Reports Cohen's d_z, Cliff's delta, bootstrap 95% CI (B=20,000), two-sided Wilcoxon + Holm.
"""
from __future__ import annotations

import os

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json

if __package__:
    from ._result_labels import load_results
else:
    from _result_labels import load_results
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from ag_lns.env.adjoint import evaluate_cos
from ag_lns.env.generators import generate_ma_ospv_instance
from ag_lns.env.real_dem import build_real_dem_suite
from ag_lns.solvers.absrr import (
    LNSWorkspace,
    construct_dp_warmstart_plan,
    eval_window_cos,
    populate_cache,
)
from ag_lns.solvers.baselines import solve_fab_dp
from ag_lns.solvers.ag_lns import solve_ag_lns
from ag_lns.solvers.feasibility import check_plan_feasibility
from ag_lns.solvers.lns_ops import (
    OP_COUPLED_PAIR,
    OP_ESCAPE,
    OP_LOCAL_FBA,
    OP_NAMES,
    OP_SINGLE_DP,
    CandidateWindow,
    WallClockBudget,
    TimeStratifiedPheromone,
    _repopulate_cache_preserving_paths,
    execute_lns_operator,
    generate_candidate_windows,
)
from scripts.run_lns_benchmarks import _warmup_numba, build_gate_suites


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Cliff's delta dominance statistic P(a > b) - P(a < b)."""
    diff = a[:, None] - b[None, :]
    gt = float(np.sum(diff > 1e-12))
    lt = float(np.sum(diff < -1e-12))
    return (gt - lt) / max(float(a.size * b.size), 1.0)


def paired_stats_full(
    vals: List[float] | np.ndarray,
    ref: List[float] | np.ndarray,
    n_boot: int = 20000,
    seed: int = 2026,
) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    d = a - b
    n = int(len(d))
    if n == 0:
        return dict(n=0, delta_bp=0.0, median_bp=0.0, lo_bp=0.0, hi_bp=0.0, cohen_dz=0.0, cliffs_d=0.0, W=0, T=0, L=0, raw_p=1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = d[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    dz = float(np.mean(d) / sd) if sd > 1e-15 else 0.0
    w = int(np.sum(d > 1e-12))
    l = int(np.sum(d < -1e-12))
    if w + l == 0:
        pval = 1.0
    else:
        try:
            pval = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            pval = 1.0
    return {
        "n": n,
        "delta_bp": float(np.mean(d) * 1e4),
        "median_bp": float(np.median(d) * 1e4),
        "lo_bp": float(lo * 1e4),
        "hi_bp": float(hi * 1e4),
        "cohen_dz": dz,
        "cliffs_d": cliffs_delta(a, b),
        "W": w,
        "T": n - w - l,
        "L": l,
        "raw_p": pval,
    }


def contrast_stats_full(diff_arr: np.ndarray, n_boot: int = 20000, seed: int = 2026) -> Dict[str, Any]:
    """Paired stats on a precomputed contrast vector (e.g. main effect or interaction)."""
    d = np.asarray(diff_arr, dtype=np.float64)
    n = int(len(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    dz = float(np.mean(d) / sd) if sd > 1e-15 else 0.0
    w = int(np.sum(d > 1e-12))
    l = int(np.sum(d < -1e-12))
    pval = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if (w + l) else 1.0
    return {
        "n": n,
        "delta_bp": float(np.mean(d) * 1e4),
        "median_bp": float(np.median(d) * 1e4),
        "lo_bp": float(lo * 1e4),
        "hi_bp": float(hi * 1e4),
        "cohen_dz": dz,
        "W": w,
        "T": n - w - l,
        "L": l,
        "raw_p": pval,
    }


def holm_adjust(items: List[Dict[str, Any]], key: str = "raw_p") -> None:
    running = 0.0
    m = len(items)
    for j, r in enumerate(sorted(items, key=lambda x: float(x[key]))):
        adj = min(1.0, float(r[key]) * (m - j))
        running = max(running, adj)
        r["holm_p"] = float(running)


def build_dev_suites(smoke: bool = False) -> Dict[str, Dict[str, Any]]:
    """Fresh development suites disjoint from all test suites (seeds 951xx/952xx/953xx)."""
    n_v = 2 if smoke else 24
    n_s = 2 if smoke else 16
    v_insts = [
        generate_ma_ospv_instance(
            grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
            num_modes=4, drift_mode="vortex", drift_strength=2.5, effort_budget=3,
            alpha=1.5, nu=2.6, sensor_gain=0.14, seed=95100 + i,
        )
        for i in range(n_v)
    ]
    d_insts = [
        generate_ma_ospv_instance(
            grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
            cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
            num_modes=4, drift_mode="uniform", drift_strength=2.2, effort_budget=3,
            sensor_gain=0.8, use_25d_dem=True, dem_relief_m=220.0,
            uav_altitude_agl=60.0, fov_half_angle_deg=68.0, seed=95200 + i,
        )
        for i in range(n_v)
    ]
    s_insts = [
        generate_ma_ospv_instance(
            grid_h=48, grid_w=48, horizon=60, num_agents=4, heterogeneous=True,
            obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
            effort_budget=4, alpha=1.45, nu=3.0, sensor_gain=0.20,
            max_turn_deg=60.0, seed=95300 + i,
        )
        for i in range(n_s)
    ]
    return {
        "Vortex25_Dev": {"instances": v_insts, "wall_budget_s": 2.0, "fixed_steps": 48, "n_reps": 1 if smoke else 3},
        "DEM25_Dev": {"instances": d_insts, "wall_budget_s": 2.0, "fixed_steps": 48, "n_reps": 1 if smoke else 3},
        "Smooth48_Dev": {"instances": s_insts, "wall_budget_s": 3.5, "fixed_steps": 24, "n_reps": 1 if smoke else 3},
    }


FACTOR_METHODS = ("UU", "AU", "UA", "AA", "Orig-Random", "Orig-Adaptive")


def _run_factor_one(inst: Any, mname: str, seed: int, wall_budget_s: Optional[float], fixed_steps: Optional[int], crn_draws: np.ndarray) -> Dict[str, Any]:
    lg: List[Tuple[float, float]] = []
    kw: Dict[str, Any] = dict(
        op3_mode="disable",
        wall_budget_s=wall_budget_s,
        max_macro_steps=fixed_steps if wall_budget_s is None else None,
        dp_warmstart_frac=0.15,
        tol_max=0.0,
        seed=seed,
        anytime_log=lg,
        track_diversity=True,
    )
    if mname == "UU":
        p, h, m = solve_ag_lns(inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform", crn_draws=crn_draws, **kw)
    elif mname == "AU":
        p, h, m = solve_ag_lns(inst, mode="factorized_alns", op_sel="adaptive", tgt_sel="uniform", temp_sel="uniform", crn_draws=crn_draws, **kw)
    elif mname == "UA":
        p, h, m = solve_ag_lns(inst, mode="factorized_alns", op_sel="uniform", tgt_sel="adaptive", temp_sel="uniform", crn_draws=crn_draws, **kw)
    elif mname == "AA":
        p, h, m = solve_ag_lns(inst, mode="factorized_alns", op_sel="adaptive", tgt_sel="adaptive", temp_sel="uniform", crn_draws=crn_draws, **kw)
    elif mname == "Orig-Random":
        p, h, m = solve_ag_lns(inst, mode="random_lns", **kw)
    elif mname == "Orig-Adaptive":
        p, h, m = solve_ag_lns(inst, mode="adaptive_alns", **kw)
    else:
        raise ValueError(mname)

    rep = check_plan_feasibility(inst, p, check_efforts=True)
    if wall_budget_s is not None:
        within = [(float(tl), float(cl)) for (tl, cl) in lg if tl <= float(wall_budget_s) + 1e-9]
        sc = float(within[-1][1]) if within else float(m.get("cos_at_budget", p.cos))
    else:
        sc = float(p.cos)
    search_s = max(float(m.get("returned_s", 0.0)) - float(m.get("warmstart_s", 0.0)), 1e-6)
    return {
        "cos": sc,
        "final_cos": float(p.cos),
        "warm_cos": float(m["warmstart_cos"]),
        "warm_s": float(m["warmstart_s"]),
        "returned_s": float(m.get("returned_s", 0.0)),
        "overrun_s": float(m.get("budget_overrun_s", 0.0)),
        "search_s": search_s,
        "steps": int(m["macro_steps"]),
        "feasible": bool(rep.feasible),
        "op_counts": m["op_counts"],
        "op_accepts": m["op_accepts"],
        "op_best_hits": m["op_best_hits"],
        "op_dt_sum": m["op_dt_sum"],
        "op_best_gain_sum": m["op_best_gain_sum"],
        "diversity": m["diversity"],
    }


def run_factor_worker(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup_numba()
    dev = build_dev_suites(smoke=bool(args.smoke))
    sname = str(args.suite)
    regime = str(args.regime)  # "wall" or "fixed"
    cfg = dev[sname]
    b_s = float(cfg["wall_budget_s"]) if regime == "wall" else None
    f_st = int(cfg["fixed_steps"]) if regime == "fixed" else None
    n_reps = int(cfg["n_reps"])

    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, inst in enumerate(cfg["instances"]):
        for rep in range(n_reps):
            seed = 61000 + 1000 * rep + idx
            # Shared CRN quantile matrix per (instance, rep)
            crn_draws = np.random.default_rng(2000000 + seed).random((400, 3))
            # Block-randomize execution order to remove thermal/cache drift bias
            order = list(FACTOR_METHODS)
            np.random.default_rng(3000000 + seed).shuffle(order)
            for mname in order:
                rec = _run_factor_one(inst, mname, seed, b_s, f_st, crn_draws)
                rec.update({"suite": sname, "regime": regime, "inst_idx": idx, "rep": rep, "seed": seed, "method": mname})
                records.append(rec)
        if (idx + 1) % max(1, len(cfg["instances"]) // 4) == 0 or idx + 1 == len(cfg["instances"]):
            print(f"[Factor2x2 {sname} {regime}] {idx+1}/{len(cfg['instances'])} ({time.perf_counter()-t0:.1f}s)", flush=True)

    path = os.path.join(args.out_dir, f"factor_{sname}_{regime}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"suite": sname, "regime": regime, "wall_budget_s": b_s, "fixed_steps": f_st, "n_instances": len(cfg["instances"]), "n_reps": n_reps, "records": records}, f)
    print(f"[Factor2x2 {sname} {regime}] saved {path}", flush=True)


def run_factor_aggregate(args: argparse.Namespace) -> None:
    md: List[str] = [
        "# Stage 1: Strict 2×2 Factorized LNS Ablation (`UU / AU / UA / AA`)\n",
        "> **Protocol**: Fresh development suites (`seeds 951xx/952xx/953xx`, disjoint from final test sets). All 4 cells disable `Op3`, fix uniform temperature, share DP warmstart & CRN decision quantiles, and use block-randomized execution order with `OMP_NUM_THREADS=1`. `R=3` solve seeds averaged per instance prior to paired tests (`B=20,000` bootstrap).\n",
    ]
    summary: Dict[str, Any] = {}
    for regime in ("wall", "fixed"):
        md.append(f"## Regime: {'Equal Wall-Clock' if regime == 'wall' else 'Fixed Macro-Steps'}\n")
        summary[regime] = {}
        for sname in ("Vortex25_Dev", "DEM25_Dev", "Smooth48_Dev"):
            p = os.path.join(args.out_dir, f"factor_{sname}_{regime}.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p, encoding="utf-8"))
            n_inst, n_reps = int(d["n_instances"]), int(d["n_reps"])
            recs = d["records"]
            assert all(r["feasible"] for r in recs), f"Infeasible plan in {p}!"
            # Build per-instance averaged matrices
            per_m: Dict[str, np.ndarray] = {}
            md.append(f"### {sname} (n={n_inst}, R={n_reps}, {'wall='+str(d['wall_budget_s'])+'s' if regime=='wall' else 'M='+str(d['fixed_steps'])})\n")
            md.append("| Method | Mean COS ± InstSD | Gain/s (bps/s) | Steps | Op0/1/2 % | Accept % | Best-Hit % | Repeat Win % | Ag Entropy (norm) | Overrun p95/max (ms) |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            st_block: Dict[str, Any] = {"n_instances": n_inst, "n_reps": n_reps, "methods": {}, "contrasts": {}}
            for mname in FACTOR_METHODS:
                sub = [r for r in recs if r["method"] == mname]
                mat = np.zeros((n_inst, n_reps), dtype=np.float64)
                for r in sub:
                    mat[r["inst_idx"], r["rep"]] = float(r["cos"])
                inst_mean = mat.mean(axis=1)
                per_m[mname] = inst_mean
                steps_m = float(np.mean([r["steps"] for r in sub]))
                gain_per_s = float(np.mean([1e4 * (r["cos"] - r["warm_cos"]) / max(r["search_s"], 1e-6) for r in sub]))
                op_tot = np.array([sum(r["op_counts"][k] for k in OP_NAMES[:3]) for r in sub], dtype=np.float64)
                op_pct = [100.0 * float(np.mean([r["op_counts"][k] / max(t, 1.0) for r, t in zip(sub, op_tot)])) for k in OP_NAMES[:3]]
                acc_pct = 100.0 * float(np.mean([sum(r["op_accepts"].values()) / max(r["steps"], 1) for r in sub]))
                bh_pct = 100.0 * float(np.mean([sum(r["op_best_hits"].values()) / max(r["steps"], 1) for r in sub]))
                rep_win = 100.0 * float(np.mean([r["diversity"]["repeat_window_ratio"] for r in sub]))
                ent_n = float(np.mean([r["diversity"]["agent_entropy_norm"] for r in sub]))
                ovrs = np.array([1000.0 * r["overrun_s"] for r in sub])
                md.append(
                    f"| {mname} | {inst_mean.mean():.5f} ± {inst_mean.std(ddof=0):.5f} | {gain_per_s:.1f} | {steps_m:.1f} | "
                    f"{op_pct[0]:.0f}/{op_pct[1]:.0f}/{op_pct[2]:.0f} | {acc_pct:.1f}% | {bh_pct:.1f}% | "
                    f"{rep_win:.1f}% | {ent_n:.3f} | {np.percentile(ovrs,95):.1f}/{ovrs.max():.1f} |"
                )
                # Per-operator unit-time net gain (bps/s)
                op_eff = {}
                for k in OP_NAMES[:3]:
                    tot_dt = sum(r["op_dt_sum"][k] for r in sub)
                    tot_g = sum(r["op_best_gain_sum"][k] for r in sub)
                    op_eff[k] = float(1e4 * tot_g / max(tot_dt, 1e-9))
                st_block["methods"][mname] = {
                    "cos_mean": float(inst_mean.mean()),
                    "cos_std": float(inst_mean.std(ddof=0)),
                    "steps_mean": steps_m,
                    "gain_bps_per_s": gain_per_s,
                    "op_pct": dict(zip(OP_NAMES[:3], op_pct)),
                    "op_gain_bps_per_s": op_eff,
                    "accept_pct": acc_pct,
                    "best_hit_pct": bh_pct,
                    "repeat_window_pct": rep_win,
                    "agent_entropy_norm": ent_n,
                }
            # 2x2 factorial contrasts + temperature check
            uu, au, ua, aa = per_m["UU"], per_m["AU"], per_m["UA"], per_m["AA"]
            contrasts = [
                ("Op Main Effect: (AU+AA-UU-UA)/2", 0.5 * (au + aa - uu - ua)),
                ("Target Main Effect: (UA+AA-UU-AU)/2", 0.5 * (ua + aa - uu - au)),
                ("Interaction: AA-AU-UA+UU", aa - au - ua + uu),
                ("AA - UU", aa - uu),
                ("AU - UU", au - uu),
                ("UA - UU", ua - uu),
                ("Temp Effect: Orig-Adaptive - AA", per_m["Orig-Adaptive"] - aa),
                ("Parity Check: Orig-Random - UU", per_m["Orig-Random"] - uu),
            ]
            c_rows = []
            for cname, dvec in contrasts:
                cs = contrast_stats_full(dvec)
                cs["contrast"] = cname
                c_rows.append(cs)
            holm_adjust(c_rows[:6])  # Holm across the 6 factorial hypotheses
            for r_c in c_rows[6:]:
                r_c["holm_p"] = r_c["raw_p"]
            md.append("")
            md.append("| Contrast | ΔCOS (bp) | Median (bp) | 95% Boot CI (bp) | Cohen $d_z$ | W/T/L | Raw p | Holm p |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for r_c in c_rows:
                md.append(
                    f"| {r_c['contrast']} | {r_c['delta_bp']:+.2f} | {r_c['median_bp']:+.2f} | "
                    f"[{r_c['lo_bp']:+.2f}, {r_c['hi_bp']:+.2f}] | {r_c['cohen_dz']:+.2f} | "
                    f"{r_c['W']}/{r_c['T']}/{r_c['L']} | {r_c['raw_p']:.4g} | {r_c['holm_p']:.4g} |"
                )
                st_block["contrasts"][r_c["contrast"]] = r_c
            # Per-operator net bps/s mini-table
            md.append("")
            md.append("| Method | Op0 (bps/s) | Op1 (bps/s) | Op2 (bps/s) |")
            md.append("| :--- | :---: | :---: | :---: |")
            for mname in FACTOR_METHODS:
                oe = st_block["methods"][mname]["op_gain_bps_per_s"]
                md.append(f"| {mname} | {oe['Local-FBA']:.1f} | {oe['Single-DP']:.1f} | {oe['Coupled-Pair']:.1f} |")
            md.append("")
            summary[regime][sname] = st_block

    mp = os.path.join(args.out_dir, "factor_2x2_report.md")
    jp = os.path.join(args.out_dir, "factor_2x2_summary.json")
    open(mp, "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(summary, open(jp, "w", encoding="utf-8"), indent=2)
    print(f"[Factor2x2 Aggregate] wrote {mp} and {jp}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Core Algorithm Component Ablation under Frozen Controller
# ---------------------------------------------------------------------------
CORE_ABL_SPECS = (
    "Full AG-LNS",
    "w/o Op0",
    "w/o Op1",
    "w/o Op2",
    "with Op3",
    "Single-DP Only",
    "w/o Adjoint Guidance",
    "w/o Incremental Eval",
    "Classical FAB-DP",
)


def _run_core_one(
    inst: Any,
    mname: str,
    seed: int,
    wall_budget_s: float,
    op_sel: str,
    tgt_sel: str,
    temp_sel: str,
) -> Dict[str, Any]:
    lg: List[Tuple[float, float]] = []
    if mname == "Classical FAB-DP":
        t0 = time.perf_counter()
        p, _ = solve_fab_dp(inst, max_iters=10, seed=seed, wall_budget_s=wall_budget_s, anytime_log=lg)
        dt = time.perf_counter() - t0
        rep = check_plan_feasibility(inst, p, check_efforts=True)
        within = [(float(tl), float(cl)) for (tl, cl) in lg if tl <= wall_budget_s + 1e-9]
        sc = float(within[-1][1]) if within else float(p.cos)
        return {"cos": sc, "steps": 0, "returned_s": dt, "overrun_s": max(0.0, dt - wall_budget_s), "feasible": bool(rep.feasible), "op_counts": None}

    kw: Dict[str, Any] = dict(
        mode="factorized_alns",
        op_sel=op_sel,
        tgt_sel=tgt_sel,
        temp_sel=temp_sel,
        op3_mode="disable",
        wall_budget_s=wall_budget_s,
        dp_warmstart_frac=0.15,
        tol_max=0.0,
        seed=seed,
        anytime_log=lg,
        use_adjoint_q=True,
        use_incremental_eval=True,
    )
    if mname == "Full AG-LNS":
        pass
    elif mname == "w/o Op0":
        kw["enabled_ops"] = (OP_SINGLE_DP, OP_COUPLED_PAIR)
    elif mname == "w/o Op1":
        kw["enabled_ops"] = (OP_LOCAL_FBA, OP_COUPLED_PAIR)
    elif mname == "w/o Op2":
        kw["enabled_ops"] = (OP_LOCAL_FBA, OP_SINGLE_DP)
    elif mname == "with Op3":
        kw["op3_mode"] = "allow"
        kw["enabled_ops"] = (OP_LOCAL_FBA, OP_SINGLE_DP, OP_COUPLED_PAIR, OP_ESCAPE)
    elif mname == "Single-DP Only":
        kw["enabled_ops"] = (OP_SINGLE_DP,)
    elif mname == "w/o Adjoint Guidance":
        kw["use_adjoint_q"] = False
    elif mname == "w/o Incremental Eval":
        kw["use_incremental_eval"] = False
    else:
        raise ValueError(mname)

    p, _, m = solve_ag_lns(inst, **kw)
    rep = check_plan_feasibility(inst, p, check_efforts=True)
    # Cross-check true COS independently on w/o Adjoint and w/o Incremental
    true_err = abs(evaluate_cos(inst, p.paths, p.efforts) - float(p.cos))
    assert true_err < 1e-9, f"{mname} true_cos mismatch: {true_err}"
    within = [(float(tl), float(cl)) for (tl, cl) in lg if tl <= wall_budget_s + 1e-9]
    sc = float(within[-1][1]) if within else float(m.get("cos_at_budget", p.cos))
    return {
        "cos": sc,
        "steps": int(m["macro_steps"]),
        "returned_s": float(m.get("returned_s", 0.0)),
        "overrun_s": float(m.get("budget_overrun_s", 0.0)),
        "feasible": bool(rep.feasible),
        "op_counts": m["op_counts"],
    }


def run_core_worker(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup_numba()
    suites = build_gate_suites(smoke=bool(args.smoke))
    sname = str(args.suite)
    cfg = suites[sname]
    insts = cfg["instances"]
    lo = int(args.idx_lo)
    hi = len(insts) if int(args.idx_hi) < 0 else min(len(insts), int(args.idx_hi))
    b_s = float(cfg["wall_budget_s"])
    n_reps = 1 if args.smoke else int(args.reps)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx in range(lo, hi):
        inst = insts[idx]
        for rep in range(n_reps):
            seed = 71000 + 1000 * rep + idx
            order = list(CORE_ABL_SPECS)
            np.random.default_rng(4000000 + seed).shuffle(order)
            for mname in order:
                rec = _run_core_one(inst, mname, seed, b_s, args.frozen_op_sel, args.frozen_tgt_sel, args.frozen_temp_sel)
                rec.update({"suite": sname, "inst_idx": idx, "rep": rep, "seed": seed, "method": mname})
                records.append(rec)
        print(f"[CoreAbl {sname} {lo}:{hi}] idx={idx} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    tag = f"{sname}_{lo}_{hi}"
    path = os.path.join(args.out_dir, f"core_{tag}.json")
    json.dump({"suite": sname, "wall_budget_s": b_s, "n_reps": n_reps, "frozen": [args.frozen_op_sel, args.frozen_tgt_sel, args.frozen_temp_sel], "records": records}, open(path, "w", encoding="utf-8"))
    print(f"[CoreAbl {tag}] saved {path}", flush=True)


def run_inc_microbench(args: argparse.Namespace) -> None:
    """Measure exact numerical parity and pure CPU speedup of incremental window eval vs full populate_cache."""
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup_numba()
    configs = [
        ("25x25_T45_K3", 25, 45, 3, 12, 100),
        ("40x40_T28_K4", 40, 28, 4, 8, 80),
        ("64x64_T75_K4", 64, 75, 4, 12, 40),
        ("100x100_T60_K8", 100, 60, 8, 12, 20),
    ]
    rows: List[Dict[str, Any]] = []
    for label, n, T, K, Lw, n_trials in configs:
        inst = generate_ma_ospv_instance(
            grid_h=n, grid_w=n, horizon=T, num_agents=K, heterogeneous=True,
            num_modes=4, drift_mode="vortex", drift_strength=2.2, effort_budget=3,
            max_turn_deg=60.0 if n >= 40 else None, seed=88000 + n,
        )
        base = construct_dp_warmstart_plan(inst, max_sweeps=1, polish=False)
        ws = LNSWorkspace.from_plan(inst, base)
        cands = generate_candidate_windows(inst, base, window_len=Lw)
        hot = [c for c in cands if c.kind == "single_hotspot"][0]
        ta, tb = int(hot.t_a), int(hot.t_b)
        pher = TimeStratifiedPheromone(inst, num_epochs=4, rho=0.25)
        pher.update(base)

        # Pure evaluation timing (eval_window_cos vs populate_cache)
        w1 = base.clone(copy_cache=True)
        w2 = base.clone(copy_cache=True)
        c_inc = eval_window_cos(inst, w1, ta, tb, ws)
        _repopulate_cache_preserving_paths(inst, w2)
        c_ful = float(w2.cos)
        err = abs(c_inc - c_ful)

        t0 = time.perf_counter()
        for _ in range(n_trials):
            eval_window_cos(inst, w1, ta, tb, ws)
        dt_inc_ms = 1000.0 * (time.perf_counter() - t0) / n_trials

        t0 = time.perf_counter()
        for _ in range(n_trials):
            _repopulate_cache_preserving_paths(inst, w2)
        dt_full_ms = 1000.0 * (time.perf_counter() - t0) / n_trials

        # End-to-end Op0 timing (use_incremental_eval=True vs False)
        n_op = max(4, n_trials // 4)
        op_inc_ts, op_full_ts = [], []
        for s_i in range(n_op):
            _, ti, _ = execute_lns_operator(
                inst, ws, base, pher, OP_LOCAL_FBA, hot, 1,
                np.random.default_rng(900 + s_i), WallClockBudget(None), use_incremental_eval=True,
            )
            _, tf, _ = execute_lns_operator(
                inst, ws, base, pher, OP_LOCAL_FBA, hot, 1,
                np.random.default_rng(900 + s_i), WallClockBudget(None), use_incremental_eval=False,
            )
            op_inc_ts.append(ti)
            op_full_ts.append(tf)

        rows.append({
            "config": label,
            "N": n * n,
            "T": T,
            "K": K,
            "Lw": Lw,
            "cos_abs_err": float(err),
            "eval_inc_ms": float(dt_inc_ms),
            "eval_full_ms": float(dt_full_ms),
            "eval_speedup": float(dt_full_ms / max(dt_inc_ms, 1e-9)),
            "op0_inc_ms": float(1000.0 * np.mean(op_inc_ts)),
            "op0_full_ms": float(1000.0 * np.mean(op_full_ts)),
            "op0_speedup": float(np.mean(op_full_ts) / max(np.mean(op_inc_ts), 1e-9)),
        })
        print(f"[Microbench] {label}: err={err:.2e}, eval {dt_full_ms:.2f}/{dt_inc_ms:.2f}ms ({rows[-1]['eval_speedup']:.2f}x), op0 {rows[-1]['op0_speedup']:.2f}x", flush=True)

    json.dump(rows, open(os.path.join(args.out_dir, "inc_microbench.json"), "w", encoding="utf-8"), indent=2)


def run_core_aggregate(args: argparse.Namespace) -> None:
    import glob
    files = sorted(glob.glob(os.path.join(args.out_dir, "core_*.json")))
    by_suite: Dict[str, List[Dict[str, Any]]] = {}
    frozen = None
    for fp in files:
        d = load_results(open(fp, encoding="utf-8"))
        if "suite" not in d or "records" not in d:
            continue
        frozen = d.get("frozen")
        by_suite.setdefault(d["suite"], []).extend(d["records"])

    md: List[str] = [
        "# Stage 2: Core Algorithm Component Ablation Report\n",
        f"> **Frozen Controller**: `op_sel={frozen[0]}, tgt_sel={frozen[1]}, temp_sel={frozen[2]}, op3_mode=disable` (unless overridden by `with Op3`). `R=3` solve seeds averaged per instance before paired tests (`B=20,000` bootstrap).\n",
    ]
    summary: Dict[str, Any] = {"frozen": frozen, "suites": {}}
    for sname in ("Vortex25_2s", "DEM25_2s", "Smooth64_5s", "Real-A_2s", "Real-C_2s"):
        recs = by_suite.get(sname, [])
        if not recs:
            continue
        assert all(r["feasible"] for r in recs)
        idxs = sorted(set(r["inst_idx"] for r in recs))
        reps = sorted(set(r["rep"] for r in recs))
        n_inst = len(idxs)
        idx_map = {v: i for i, v in enumerate(idxs)}
        rep_map = {v: i for i, v in enumerate(reps)}
        per_m: Dict[str, np.ndarray] = {}
        md.append(f"## {sname} (n={n_inst}, R={len(reps)})\n")
        md.append("| Method | Mean COS ± InstSD | vs Full (bp) | 95% Boot CI | Cohen $d_z$ | W/T/L | Holm p | Steps | Feas | Rank |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        st_rows = []
        for mname in CORE_ABL_SPECS:
            sub = [r for r in recs if r["method"] == mname]
            mat = np.zeros((n_inst, len(reps)), dtype=np.float64)
            for r in sub:
                mat[idx_map[r["inst_idx"]], rep_map[r["rep"]]] = float(r["cos"])
            per_m[mname] = mat.mean(axis=1)
        score_mat = np.column_stack([per_m[m] for m in CORE_ABL_SPECS])
        ranks = rankdata(-score_mat, method="average", axis=1).mean(axis=0)
        for mname in CORE_ABL_SPECS:
            if mname == "Full AG-LNS":
                continue
            ps = paired_stats_full(per_m[mname], per_m["Full AG-LNS"])
            ps["method"] = mname
            st_rows.append(ps)
        holm_adjust(st_rows)
        st_map = {r["method"]: r for r in st_rows}
        summary["suites"][sname] = {"n_instances": n_inst, "methods": {}}
        for mi, mname in enumerate(CORE_ABL_SPECS):
            sub = [r for r in recs if r["method"] == mname]
            v = per_m[mname]
            steps_m = float(np.mean([r["steps"] for r in sub]))
            if mname == "Full AG-LNS":
                d_s = ci_s = dz_s = wtl_s = hp_s = "—"
            else:
                r = st_map[mname]
                d_s = f"{r['delta_bp']:+.1f}"
                ci_s = f"[{r['lo_bp']:+.1f}, {r['hi_bp']:+.1f}]"
                dz_s = f"{r['cohen_dz']:+.2f}"
                wtl_s = f"{r['W']}/{r['T']}/{r['L']}"
                hp_s = f"{r['holm_p']:.4g}"
            md.append(f"| {mname} | {v.mean():.5f} ± {v.std(ddof=0):.5f} | {d_s} | {ci_s} | {dz_s} | {wtl_s} | {hp_s} | {steps_m:.1f} | 100.0% | {ranks[mi]:.2f} |")
            summary["suites"][sname]["methods"][mname] = {
                "cos_mean": float(v.mean()),
                "cos_std": float(v.std(ddof=0)),
                "steps_mean": steps_m,
                "rank": float(ranks[mi]),
                "vs_full": None if mname == "Full AG-LNS" else st_map[mname],
            }
        md.append("")

    mb_p = os.path.join(args.out_dir, "inc_microbench.json")
    if os.path.exists(mb_p):
        mb = json.load(open(mb_p, encoding="utf-8"))
        summary["inc_microbench"] = mb
        md.append("## Incremental Window Evaluation Microbenchmark\n")
        md.append("| Config | N | T | K | Lw | Max |ΔCOS| | Eval Inc (ms) | Eval Full (ms) | Eval Speedup | Op0 Inc (ms) | Op0 Full (ms) | Op0 Speedup |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in mb:
            md.append(
                f"| {r['config']} | {r['N']} | {r['T']} | {r['K']} | {r['Lw']} | {r['cos_abs_err']:.2e} | "
                f"{r['eval_inc_ms']:.3f} | {r['eval_full_ms']:.3f} | **{r['eval_speedup']:.2f}×** | "
                f"{r['op0_inc_ms']:.2f} | {r['op0_full_ms']:.2f} | **{r['op0_speedup']:.2f}×** |"
            )
        md.append("")

    mp = os.path.join(args.out_dir, "core_ablation_report.md")
    jp = os.path.join(args.out_dir, "core_ablation_summary.json")
    open(mp, "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(summary, open(jp, "w", encoding="utf-8"), indent=2)
    print(f"[CoreAbl Aggregate] wrote {mp} and {jp}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["factor_worker", "factor_agg", "core_worker", "inc_microbench", "core_agg"])
    p.add_argument("--out_dir", default="runs/paper_final/stage1_2")
    p.add_argument("--suite", default="Vortex25_Dev")
    p.add_argument("--regime", default="wall", choices=["wall", "fixed"])
    p.add_argument("--idx_lo", type=int, default=0)
    p.add_argument("--idx_hi", type=int, default=-1)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--frozen_op_sel", default="uniform")
    p.add_argument("--frozen_tgt_sel", default="uniform")
    p.add_argument("--frozen_temp_sel", default="uniform")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.stage == "factor_worker":
        run_factor_worker(args)
    elif args.stage == "factor_agg":
        run_factor_aggregate(args)
    elif args.stage == "core_worker":
        run_core_worker(args)
    elif args.stage == "inc_microbench":
        run_inc_microbench(args)
    elif args.stage == "core_agg":
        run_core_aggregate(args)


if __name__ == "__main__":
    main()
