"""Formal paired evaluation on original 12 suites + fresh independent 100x100 suite.

Compares on the SAME host, single-threaded CPU (`OMP_NUM_THREADS=1`), explicit Numba+CUDA warmup,
block-randomized method order per (instance, rep) so every method experiences identical system load:
  1. Original UU (1sw/15%/noPol)
  2. Hybrid-DP-LNS (Frozen)    -- loaded verbatim from `--frozen_cfg` JSON (NO post-hoc tuning!)
  3. Legacy DyNA-Search        -- 4 training seeds averaged per instance (GPU 4 or CPU; never GPU 1!)
  4. Unguided A-BSRR           -- legacy 6sw/58%/escape=1
  5. Classical FAB-DP          -- sparse coordinate-wise DP baseline

Records: init0_cos, warmstart_cos, strict_cos (pre-deadline), warmstart_s, completed DP sweeps & passes,
LNS macro_steps, op_counts, op_masked_out_steps, 25-point anytime curves, returned_s, overrun_s, feasibility,
and max_turn_deg. Computes Friedman, paired two-sided Wilcoxon + Holm, bootstrap 95% CI (B=20,000),
Cohen's d_z, and Real-DEM crop-level (n=5 primary) + instance-level (n=15 supp.) stats.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.models.dynamic_gnn import DynamicSearchGNN
from dyna_search.solvers.absrr import solve_dyna_search
from dyna_search.solvers.baselines import solve_fab_dp
from dyna_search.solvers.dyna_lns import solve_dyna_lns
from dyna_search.solvers.feasibility import check_plan_feasibility
from scripts.run_journal_stage3_final import ALL_FINAL_SUITES, TRAIN_SEEDS, build_final_suites
from scripts.run_lns_benchmarks import _warmup_numba

ANYTIME_FRACS = [round(0.04 * i, 4) for i in range(1, 26)]
ALL_SUITES_13 = list(ALL_FINAL_SUITES) + ["Fresh_100x100_8s"]


def _sample_anytime(alog: List[Tuple[float, float]], ckpts: List[float]) -> List[float]:
    if not alog:
        return [0.0 for _ in ckpts]
    pts = sorted((float(t), float(c)) for t, c in alog)
    out = []
    j = 0
    cur = pts[0][1]
    for tk in ckpts:
        while j < len(pts) and pts[j][0] <= tk + 1e-9:
            cur = max(cur, pts[j][1])
            j += 1
        out.append(cur)
    return out


def build_eval_suites(smoke: bool = False) -> Dict[str, Dict[str, Any]]:
    suites = build_final_suites(smoke=smoke)
    n_f = 1 if smoke else 15
    fresh_100 = [
        generate_ma_ospv_instance(
            grid_h=100, grid_w=100, horizon=60, num_agents=8, heterogeneous=True,
            obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
            effort_budget=3, alpha=1.6, nu=3.5, sensor_gain=0.14, seed=99100 + i,
        )
        for i in range(n_f)
    ]
    suites["Fresh_100x100_8s"] = {"instances": fresh_100, "wall_budget_s": 8.0, "is_real": False}
    return suites


def _load_dyna_models(device: torch.device) -> List[DynamicSearchGNN]:
    models = []
    for s_idx in range(len(TRAIN_SEEDS)):
        p = os.path.join(ROOT, "runs", "p1_journal", "seeds", f"seed_{s_idx}", "dyna_best.pt")
        m = DynamicSearchGNN(hidden_dim=32, num_layers=6, logit_scale=3.0).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m.eval()
        models.append(m)
    return models


def _warmup_all(device: torch.device, dm: DynamicSearchGNN) -> None:
    _warmup_numba()
    w = generate_ma_ospv_instance(
        grid_h=16, grid_w=16, horizon=16, num_agents=2, heterogeneous=True,
        num_modes=2, drift_mode="vortex", drift_strength=2.0, effort_budget=2,
        sensor_gain=0.16, seed=999,
    )
    solve_fab_dp(w, max_iters=2, seed=0)
    solve_dyna_lns(w, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
                   op3_mode="disable", max_macro_steps=4, dp_warmstart_sweeps=2, dp_warmstart_polish=True, seed=0)
    solve_dyna_search(w, dm, device, inner_iters=1, num_ants=2, gamma_neural=1.4,
                      dp_warmstart=True, dp_warmstart_sweeps=1, dp_warmstart_frac=0.5, seed=0)
    solve_dyna_search(w, None, device, inner_iters=1, num_ants=2, gamma_neural=0.0,
                      dp_warmstart=True, dp_warmstart_sweeps=1, dp_warmstart_frac=0.5, seed=0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def paired_test(a: np.ndarray, b: np.ndarray, n_boot: int = 20000, seed: int = 2026) -> Dict[str, Any]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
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
        "n": n, "delta_bp": float(d.mean() * 1e4), "median_bp": float(np.median(d) * 1e4),
        "lo_bp": float(lo * 1e4), "hi_bp": float(hi * 1e4), "cohen_dz": dz,
        "W": w, "T": n - w - l, "L": l, "raw_p": pval,
    }


def holm_family(rows: List[Dict[str, Any]]) -> None:
    run_max = 0.0
    m = len(rows)
    for j, r in enumerate(sorted(rows, key=lambda x: x["raw_p"])):
        run_max = max(run_max, min(1.0, float(r["raw_p"]) * (m - j)))
        r["holm_p"] = float(run_max)


def run_suite(args: argparse.Namespace) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.makedirs(args.out_dir, exist_ok=True)
    frozen = json.load(open(args.frozen_cfg, encoding="utf-8"))
    h_name = str(frozen["name"])
    h_kw = dict(frozen["params"])

    device = torch.device(f"cuda:{args.gpu}" if (args.gpu >= 0 and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dyna_models = _load_dyna_models(device)
    _warmup_all(device, dyna_models[0])

    suites = build_eval_suites(smoke=bool(args.smoke))
    target_suites = args.suites.split(",") if args.suites else ALL_SUITES_13
    reps = 1 if args.smoke else int(args.reps)
    n_dyna_seeds = 1 if args.smoke else len(TRAIN_SEEDS)

    method_names = [
        "Original UU",
        "Hybrid-DP-LNS",
        "Legacy DyNA-Search",
        "Unguided A-BSRR",
        "Classical FAB-DP",
    ]
    block_rng = np.random.default_rng(20261221)

    for sname in target_suites:
        out_p = os.path.join(args.out_dir, f"final_{sname}.json")
        if os.path.exists(out_p) and not args.overwrite:
            print(f"[Skip existing] {out_p}", flush=True)
            continue
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        ckpts = [b_s * f for f in ANYTIME_FRACS]
        t_s0 = time.perf_counter()
        recs_by_m: Dict[str, List[Dict[str, Any]]] = {m: [] for m in method_names}

        for idx, inst in enumerate(cfg["instances"]):
            for rep in range(reps):
                sd = 5000 + 1000 * rep + idx
                order = list(method_names)
                block_rng.shuffle(order)
                for mname in order:
                    if mname == "Legacy DyNA-Search":
                        # Average across 4 training seeds inside instance during aggregation;
                        # store each training seed explicitly (rep==0 uses all 4 seeds, matching Stage-3 protocol!)
                        if rep > 0:
                            continue
                        for s_idx in range(n_dyna_seeds):
                            lg: List[Tuple[float, float]] = []
                            t0 = time.perf_counter()
                            p, _h, _ = solve_dyna_search(
                                inst, dyna_models[s_idx], device,
                                inner_iters=2, num_ants=4, gamma_neural=1.4,
                                window_len=12, repair_sweeps=2,
                                dp_warmstart=True, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58,
                                dp_escape_every=1, static_prior_only=False,
                                seed=sd, wall_budget_s=b_s, anytime_log=lg,
                            )
                            dt = time.perf_counter() - t0
                            frep = check_plan_feasibility(inst, p, check_efforts=True)
                            within = [(float(tl), float(cl)) for (tl, cl) in lg if tl <= b_s + 1e-9]
                            sc = float(within[-1][1]) if within else float(p.cos)
                            recs_by_m[mname].append({
                                "inst_idx": idx, "rep": s_idx, "train_seed": int(TRAIN_SEEDS[s_idx]), "seed": sd,
                                "init0_cos": float(lg[0][1]) if lg else float(p.cos),
                                "warm_cos": float(lg[-1][1]) if lg else float(p.cos),
                                "strict_cos": sc, "warm_s": None, "sweeps_done": None, "dp_passes": None,
                                "mean_dp_pass_s": None, "polish_s": None, "stop_reason": "legacy",
                                "macro_steps": 0, "op_counts": None, "op_masked": None,
                                "anytime_curve": _sample_anytime(lg, ckpts),
                                "returned_s": dt, "overrun_s": max(0.0, dt - b_s),
                                "feasible": bool(frep.feasible), "max_turn_deg": float(frep.max_turn_deg),
                            })
                    elif mname == "Original UU":
                        lg = []
                        p, _, meta = solve_dyna_lns(
                            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
                            wall_budget_s=b_s, dp_warmstart_frac=0.15, dp_warmstart_sweeps=1, dp_warmstart_polish=False,
                            tol_max=0.0, op3_mode="disable", seed=sd, anytime_log=lg,
                        )
                        frep = check_plan_feasibility(inst, p, check_efforts=True)
                        within = [(float(tl), float(cl)) for (tl, cl) in lg if tl <= b_s + 1e-9]
                        sc = float(within[-1][1]) if within else float(meta.get("cos_at_budget", p.cos))
                        recs_by_m[mname].append({
                            "inst_idx": idx, "rep": rep, "seed": sd,
                            "init0_cos": float(meta["warmstart_init0_cos"]),
                            "warm_cos": float(meta["warmstart_cos"]),
                            "strict_cos": sc, "warm_s": float(meta["warmstart_s"]),
                            "sweeps_done": int(meta["warmstart_sweeps_completed"]),
                            "dp_passes": int(meta["warmstart_dp_passes"]),
                            "mean_dp_pass_s": float(meta["warmstart_mean_dp_pass_s"]),
                            "polish_s": float(meta["warmstart_total_polish_s"]),
                            "stop_reason": str(meta["warmstart_stop_reason"]),
                            "macro_steps": int(meta["macro_steps"]),
                            "op_counts": meta["op_counts"],
                            "op_masked": meta["op_masked_out_steps"],
                            "anytime_curve": _sample_anytime(lg, ckpts),
                            "returned_s": float(meta["returned_s"]),
                            "overrun_s": float(meta["budget_overrun_s"]),
                            "feasible": bool(frep.feasible), "max_turn_deg": float(frep.max_turn_deg),
                        })
                    elif mname == "Hybrid-DP-LNS":
                        lg = []
                        p, _, meta = solve_dyna_lns(
                            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
                            wall_budget_s=b_s, tol_max=0.0, op3_mode="disable", seed=sd, anytime_log=lg,
                            **h_kw,
                        )
                        frep = check_plan_feasibility(inst, p, check_efforts=True)
                        within = [(float(tl), float(cl)) for (tl, cl) in lg if tl <= b_s + 1e-9]
                        sc = float(within[-1][1]) if within else float(meta.get("cos_at_budget", p.cos))
                        recs_by_m[mname].append({
                            "inst_idx": idx, "rep": rep, "seed": sd,
                            "init0_cos": float(meta["warmstart_init0_cos"]),
                            "warm_cos": float(meta["warmstart_cos"]),
                            "strict_cos": sc, "warm_s": float(meta["warmstart_s"]),
                            "sweeps_done": int(meta["warmstart_sweeps_completed"]),
                            "dp_passes": int(meta["warmstart_dp_passes"]),
                            "mean_dp_pass_s": float(meta["warmstart_mean_dp_pass_s"]),
                            "polish_s": float(meta["warmstart_total_polish_s"]),
                            "stop_reason": str(meta["warmstart_stop_reason"]),
                            "macro_steps": int(meta["macro_steps"]),
                            "op_counts": meta["op_counts"],
                            "op_masked": meta["op_masked_out_steps"],
                            "anytime_curve": _sample_anytime(lg, ckpts),
                            "returned_s": float(meta["returned_s"]),
                            "overrun_s": float(meta["budget_overrun_s"]),
                            "feasible": bool(frep.feasible), "max_turn_deg": float(frep.max_turn_deg),
                        })
                    elif mname == "Unguided A-BSRR":
                        lg = []
                        t0 = time.perf_counter()
                        p, _, _ = solve_dyna_search(
                            inst, None, device, inner_iters=2, num_ants=4, gamma_neural=0.0,
                            window_len=12, repair_sweeps=2,
                            dp_warmstart=True, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58,
                            dp_escape_every=1, seed=sd, wall_budget_s=b_s, anytime_log=lg,
                        )
                        dt = time.perf_counter() - t0
                        frep = check_plan_feasibility(inst, p, check_efforts=True)
                        within = [(float(tl), float(cl)) for (tl, cl) in lg if tl <= b_s + 1e-9]
                        sc = float(within[-1][1]) if within else float(p.cos)
                        recs_by_m[mname].append({
                            "inst_idx": idx, "rep": rep, "seed": sd,
                            "init0_cos": float(lg[0][1]) if lg else float(p.cos),
                            "warm_cos": None, "strict_cos": sc, "warm_s": None,
                            "sweeps_done": None, "dp_passes": None, "mean_dp_pass_s": None,
                            "polish_s": None, "stop_reason": "legacy", "macro_steps": 0,
                            "op_counts": None, "op_masked": None,
                            "anytime_curve": _sample_anytime(lg, ckpts),
                            "returned_s": dt, "overrun_s": max(0.0, dt - b_s),
                            "feasible": bool(frep.feasible), "max_turn_deg": float(frep.max_turn_deg),
                        })
                    else:  # Classical FAB-DP
                        lg = []
                        t0 = time.perf_counter()
                        p, _ = solve_fab_dp(inst, max_iters=10, seed=sd, wall_budget_s=b_s, anytime_log=lg)
                        dt = time.perf_counter() - t0
                        frep = check_plan_feasibility(inst, p, check_efforts=True)
                        within = [(float(tl), float(cl)) for (tl, cl) in lg if tl <= b_s + 1e-9]
                        sc = float(within[-1][1]) if within else float(p.cos)
                        recs_by_m[mname].append({
                            "inst_idx": idx, "rep": rep, "seed": sd,
                            "init0_cos": float(lg[0][1]) if lg else float(p.cos),
                            "warm_cos": None, "strict_cos": sc, "warm_s": None,
                            "sweeps_done": None, "dp_passes": None, "mean_dp_pass_s": None,
                            "polish_s": None, "stop_reason": "fab_dp", "macro_steps": 0,
                            "op_counts": None, "op_masked": None,
                            "anytime_curve": _sample_anytime(lg, ckpts),
                            "returned_s": dt, "overrun_s": max(0.0, dt - b_s),
                            "feasible": bool(frep.feasible), "max_turn_deg": float(frep.max_turn_deg),
                        })

        bundle = {
            "suite": sname, "is_real": bool(cfg["is_real"]),
            "n_instances": len(cfg["instances"]), "wall_budget_s": b_s,
            "anytime_fracs": ANYTIME_FRACS,
            "hybrid_name": h_name, "hybrid_params": h_kw,
            "methods": recs_by_m,
        }
        json.dump(bundle, open(out_p, "w", encoding="utf-8"))
        print(f"[Final] {sname} done in {time.perf_counter()-t_s0:.1f}s -> {out_p}", flush=True)


def summarize(out_dir: str) -> None:
    method_names = ["Original UU", "Hybrid-DP-LNS", "Legacy DyNA-Search", "Unguided A-BSRR", "Classical FAB-DP"]
    suites_present = []
    bundles = {}
    for sn in ALL_SUITES_13:
        p = os.path.join(out_dir, f"final_{sn}.json")
        if os.path.exists(p):
            bundles[sn] = json.load(open(p, encoding="utf-8"))
            suites_present.append(sn)

    def _agg(recs: List[Dict[str, Any]], n_inst: int) -> Dict[str, Any]:
        reps = sorted(set(r["rep"] for r in recs))
        mat = np.zeros((n_inst, len(reps)), dtype=np.float64)
        for r in recs:
            mat[r["inst_idx"], reps.index(r["rep"])] = float(r["strict_cos"])
        inst_sc = mat.mean(axis=1)
        ovr_ms = [1000.0 * float(r["overrun_s"]) for r in recs]
        feas = [bool(r["feasible"]) for r in recs]
        ws_vals = [float(r["warm_s"]) for r in recs if r["warm_s"] is not None]
        sw_vals = [int(r["sweeps_done"]) for r in recs if r["sweeps_done"] is not None]
        dp_vals = [int(r["dp_passes"]) for r in recs if r["dp_passes"] is not None]
        wc_vals = [float(r["warm_cos"]) for r in recs if r["warm_cos"] is not None]
        st_vals = [int(r["macro_steps"]) for r in recs]
        return {
            "inst_scores": inst_sc,
            "mean": float(inst_sc.mean()),
            "std": float(inst_sc.std(ddof=0)),
            "warm_cos": float(np.mean(wc_vals)) if wc_vals else None,
            "warm_s": float(np.mean(ws_vals)) if ws_vals else None,
            "sweeps_done": float(np.mean(sw_vals)) if sw_vals else None,
            "dp_passes": float(np.mean(dp_vals)) if dp_vals else None,
            "macro_steps": float(np.mean(st_vals)),
            "med_ovr_ms": float(np.percentile(ovr_ms, 50)),
            "p95_ovr_ms": float(np.percentile(ovr_ms, 95)),
            "max_ovr_ms": float(np.max(ovr_ms)),
            "ovr_ms_all": ovr_ms,
            "feas_pct": 100.0 * sum(feas) / max(1, len(feas)),
            "anytime_mean": np.asarray([r["anytime_curve"] for r in recs], dtype=np.float64).mean(axis=0).tolist(),
        }

    md: List[str] = [
        "# Formal Paired Evaluation: Hybrid-DP-LNS vs. Original UU, Legacy DyNA-Search, Unguided A-BSRR & Classical FAB-DP\n",
        f"> Frozen Hybrid config: `{bundles[suites_present[0]]['hybrid_name']}` = `{json.dumps(bundles[suites_present[0]]['hybrid_params'])}`\n",
        "> Real-DEM primary inference: crop-level (`n=5` crops per tile, min exact two-sided Wilcoxon `p=0.0625`); instance-level (`n=15`) supplementary.\n",
        "## Summary Table: Strict Pre-Deadline COS (Primary Units)\n",
        "| Suite | Orig UU | Hybrid-DP-LNS | Legacy DyNA | A-BSRR | FAB-DP | Hybrid−UU (bp, Holm-p) | Hybrid−FAB (bp, Holm-p) | Hybrid−DyNA (bp, Holm-p) | Hyb Sw/Steps/Warm(s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    full_summary: Dict[str, Any] = {"hybrid_name": bundles[suites_present[0]]["hybrid_name"], "hybrid_params": bundles[suites_present[0]]["hybrid_params"], "suites": {}, "overruns": {}}
    all_ovr: Dict[str, List[float]] = {m: [] for m in method_names}

    for sn in suites_present:
        b = bundles[sn]
        n = int(b["n_instances"])
        is_r = bool(b["is_real"])
        ag = {m: _agg(b["methods"][m], n) for m in method_names}
        for m in method_names:
            all_ovr[m].extend(ag[m]["ovr_ms_all"])

        unit = "crop" if is_r else "instance"
        vecs = {m: (ag[m]["inst_scores"].reshape(5, 3).mean(1) if is_r else ag[m]["inst_scores"]) for m in method_names}
        chi2, fp = friedmanchisquare(*[vecs[m] for m in method_names])

        # Holm family: Hybrid vs each of the 4 comparators within (suite, unit)
        fam = []
        for ref_m in ("Original UU", "Classical FAB-DP", "Legacy DyNA-Search", "Unguided A-BSRR"):
            pt = paired_test(vecs["Hybrid-DP-LNS"], vecs[ref_m])
            pt["ref"] = ref_m
            fam.append(pt)
        holm_family(fam)
        fmap = {r["ref"]: r for r in fam}

        def _fmt(r: Dict[str, Any]) -> str:
            return f"{r['delta_bp']:+.1f} ({r['holm_p']:.3g})"

        hg = ag["Hybrid-DP-LNS"]
        md.append(
            f"| `{sn}` ({'5c' if is_r else n}) | {ag['Original UU']['mean']:.5f} | **{hg['mean']:.5f}** | "
            f"{ag['Legacy DyNA-Search']['mean']:.5f} | {ag['Unguided A-BSRR']['mean']:.5f} | {ag['Classical FAB-DP']['mean']:.5f} | "
            f"{_fmt(fmap['Original UU'])} | {_fmt(fmap['Classical FAB-DP'])} | {_fmt(fmap['Legacy DyNA-Search'])} | "
            f"{hg['sweeps_done']:.1f}/{hg['macro_steps']:.1f}/{hg['warm_s']:.2f}s |"
        )
        full_summary["suites"][sn] = {
            "unit": unit, "wall_budget_s": b["wall_budget_s"],
            "friedman_chi2": float(chi2), "friedman_p": float(fp),
            "methods": {m: {k: v for k, v in ag[m].items() if k not in ("inst_scores", "ovr_ms_all")} for m in method_names},
            "hybrid_vs": fmap,
        }

    md.append("\n## Overall Return-Time Overrun & Feasibility (All 13 Suites Pooled)\n")
    md.append("| Method | Median Overrun (ms) | p95 Overrun (ms) | Max Overrun (ms) | Feasibility |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for m in method_names:
        ov = np.asarray(all_ovr[m], dtype=np.float64)
        feas_all = [bool(r["feasible"]) for sn in suites_present for r in bundles[sn]["methods"][m]]
        fpct = 100.0 * sum(feas_all) / max(1, len(feas_all))
        md.append(f"| {m} | {np.percentile(ov, 50):.1f} | {np.percentile(ov, 95):.1f} | {ov.max():.1f} | {fpct:.1f}% |")
        full_summary["overruns"][m] = {
            "median_ms": float(np.percentile(ov, 50)),
            "p95_ms": float(np.percentile(ov, 95)),
            "max_ms": float(ov.max()),
            "feas_pct": fpct,
        }

    json.dump(full_summary, open(os.path.join(out_dir, "final_summary.json"), "w", encoding="utf-8"), indent=2)
    open(os.path.join(out_dir, "final_report.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frozen_cfg", default="runs/hybrid_dp_warmstart/frozen_config.json")
    p.add_argument("--out_dir", default="runs/hybrid_dp_warmstart/final_eval")
    p.add_argument("--suites", default="")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--gpu", type=int, default=4, help="GPU index for Legacy DyNA-Search (NEVER use GPU 1!)")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--summarize_only", action="store_true")
    args = p.parse_args()
    if args.gpu == 1:
        raise ValueError("Refusing to use GPU 1 per project policy!")
    if not args.summarize_only:
        run_suite(args)
    if args.summarize_only:
        summarize(args.out_dir)


if __name__ == "__main__":
    main()
