"""Priority-2 Diagnostic Suite & Non-Neural Operator Ablation Runner.

Answers three concrete scientific questions using existing 4-seed checkpoints:
  Exp A: Fixed Macro-Steps (M=28, equal search decisions) vs Equal Wall-Clock (2.0s),
         including stochastic vs deterministic=True neural rollout across 4 training seeds.
  Exp B: Non-Neural Adaptive-ALNS operator ablation (Op0-Only, w/o Op1, w/o Op2, w/o Op3,
         Full Adaptive-ALNS, Heuristic-ALNS vs Classical FAB-DP) under equal wall budgets.
  Exp C: Fine-grained CUDA-synchronized module-level latency breakdown across 25x25, Real-A, 64x64.
"""
from __future__ import annotations

import os

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
import torch

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.env.real_dem import build_real_dem_suite
from dyna_search.models.lns_controller import MLPLNSController, NeuralLNSController
from dyna_search.solvers.baselines import solve_fab_dp
from dyna_search.solvers.dyna_lns import solve_dyna_lns
from dyna_search.solvers.feasibility import check_plan_feasibility
from dyna_search.solvers.lns_ops import (
    OP_COUPLED_PAIR,
    OP_ESCAPE,
    OP_LOCAL_FBA,
    OP_NAMES,
    OP_SINGLE_DP,
)
from scripts.run_lns_benchmarks import TRAIN_SEEDS, _load_controller, _warmup_numba, build_gate_suites


def paired_bootstrap_ci(
    vals: List[float], ref_vals: List[float], n_boot: int = 20000, seed: int = 2026
) -> Dict[str, Any]:
    """Compute paired mean/median difference, win counts, Wilcoxon p, and 95% bootstrap CI."""
    a = np.asarray(vals, dtype=np.float64)
    b = np.asarray(ref_vals, dtype=np.float64)
    diff = a - b
    n = int(len(diff))
    if n == 0:
        return {"mean_diff": 0.0, "median_diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wilcoxon_p": 1.0, "wins": 0, "ties": 0, "losses": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    if np.all(np.abs(diff) <= 1e-12):
        pval = 1.0
    else:
        try:
            pval = float(wilcoxon(diff, zero_method="wilcox").pvalue)
        except Exception:
            pval = 1.0
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n - wins - losses)
    return {
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "wilcoxon_p": pval,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def _run_suite_diag(
    instances: List[Any],
    runners: List[Tuple[str, Callable[[Any, int], Tuple[Any, List[Tuple[float, float]], Dict[str, Any]]]]],
    wall_budget_s: Optional[float],
    ref_method: str,
    n_seeds: int = 1,
) -> Dict[str, Any]:
    """Run suite preserving per-instance scores, macro steps, operator counts, and feasible counts."""
    methods = [r[0] for r in runners]
    per_inst_scores: Dict[str, List[float]] = {m: [] for m in methods}
    per_inst_steps: Dict[str, List[float]] = {m: [] for m in methods}
    per_inst_ret: Dict[str, List[float]] = {m: [] for m in methods}
    accum: Dict[str, Dict[str, List[Any]]] = {
        m: {"feas": [], "op_counts": [], "op_accepts": [], "warm": [], "overrun": []}
        for m in methods
    }

    for idx, inst in enumerate(instances):
        for m, fn in runners:
            s_l, st_l, rt_l = [], [], []
            for sd in range(n_seeds):
                eval_seed = 5000 + 1000 * sd + idx
                t0 = time.perf_counter()
                plan, alog, meta = fn(inst, eval_seed)
                dt = time.perf_counter() - t0
                rep = check_plan_feasibility(inst, plan, check_efforts=True)
                if wall_budget_s is not None:
                    within = [(float(tl), float(cl)) for (tl, cl) in alog if tl <= float(wall_budget_s) + 1e-9]
                    sc = float(within[-1][1]) if within else float(meta.get("cos_at_budget", plan.cos))
                else:
                    sc = float(plan.cos)
                ret_s = float(meta.get("returned_s", dt))
                ovr_s = float(meta.get("budget_overrun_s", max(0.0, ret_s - float(wall_budget_s)) if wall_budget_s else 0.0))
                s_l.append(sc)
                st_l.append(float(meta.get("macro_steps", 0)))
                rt_l.append(ret_s)
                accum[m]["feas"].append(bool(rep.feasible))
                accum[m]["warm"].append(float(meta.get("warmstart_s", 0.0)))
                accum[m]["overrun"].append(ovr_s)
                if "op_counts" in meta:
                    accum[m]["op_counts"].append(meta["op_counts"])
                    accum[m]["op_accepts"].append(meta["op_accepts"])
            per_inst_scores[m].append(float(np.mean(s_l)))
            per_inst_steps[m].append(float(np.mean(st_l)))
            per_inst_ret[m].append(float(np.mean(rt_l)))

    # Friedman rank + Holm-adjusted pairwise vs ref_method
    score_mat = np.column_stack([per_inst_scores[m] for m in methods])
    ranks = np.argsort(np.argsort(-score_mat, axis=1), axis=1) + 1.0
    mean_ranks = ranks.mean(axis=0)
    try:
        chi2, fp = friedmanchisquare(*[per_inst_scores[m] for m in methods])
    except Exception:
        chi2, fp = 0.0, 1.0

    ref_scores = per_inst_scores[ref_method]
    raw_p: Dict[str, float] = {}
    p_stats: Dict[str, Dict[str, Any]] = {}
    for m in methods:
        if m == ref_method:
            continue
        ps = paired_bootstrap_ci(per_inst_scores[m], ref_scores)
        p_stats[m] = ps
        raw_p[m] = float(ps["wilcoxon_p"])
    # Holm adjustment
    sorted_p = sorted(raw_p.items(), key=lambda kv: kv[1])
    holm: Dict[str, float] = {}
    m_cnt = len(sorted_p)
    running_max = 0.0
    for r_i, (k_m, pv) in enumerate(sorted_p):
        adj = min(1.0, pv * (m_cnt - r_i))
        running_max = max(running_max, adj)
        holm[k_m] = running_max

    out_methods: Dict[str, Any] = {}
    for mi, m in enumerate(methods):
        rec: Dict[str, Any] = {
            "cos_mean": float(np.mean(per_inst_scores[m])),
            "cos_std": float(np.std(per_inst_scores[m])),
            "macro_steps_mean": float(np.mean(per_inst_steps[m])),
            "returned_s_mean": float(np.mean(per_inst_ret[m])),
            "warmstart_s_mean": float(np.mean(accum[m]["warm"])),
            "overrun_s_max": float(np.max(accum[m]["overrun"])),
            "feasible_pct": 100.0 * sum(1 for x in accum[m]["feas"] if x) / max(1, len(accum[m]["feas"])),
            "friedman_rank": float(mean_ranks[mi]),
        }
        if m != ref_method:
            rec["vs_ref"] = {**p_stats[m], "holm_p": float(holm[m])}
        if accum[m]["op_counts"]:
            rec["op_counts_mean"] = {k: float(np.mean([d[k] for d in accum[m]["op_counts"]])) for k in OP_NAMES}
            rec["op_accepts_mean"] = {k: float(np.mean([d[k] for d in accum[m]["op_accepts"]])) for k in OP_NAMES}
        out_methods[m] = rec

    return {
        "n_instances": len(instances),
        "n_seeds": n_seeds,
        "wall_budget_s": wall_budget_s,
        "ref_method": ref_method,
        "friedman_chi2": float(chi2),
        "friedman_p": float(fp),
        "per_inst_scores": per_inst_scores,
        "per_inst_steps": per_inst_steps,
        "per_inst_ret": per_inst_ret,
        "methods": out_methods,
    }


def run_nonneural_ablation_worker(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup_numba()
    suites = build_gate_suites(smoke=bool(args.smoke))
    wid = int(args.worker_id)
    chosen = ("Vortex25_2s", "Smooth64_5s") if wid == 0 else ("DEM25_2s", "Real-A_2s", "Real-C_2s")

    out: Dict[str, Any] = {}
    for sname in chosen:
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])

        def _fab(inst, sd, bud=b_s):
            lg: List[Tuple[float, float]] = []
            t0 = time.perf_counter()
            p, _ = solve_fab_dp(inst, max_iters=10, seed=sd, wall_budget_s=bud, anytime_log=lg)
            dt = time.perf_counter() - t0
            return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - bud)}

        def _alns(mode: str, eops: Optional[Tuple[int, ...]] = None, bud=b_s):
            def _fn(inst, sd):
                lg: List[Tuple[float, float]] = []
                p, _, meta = solve_dyna_lns(
                    inst, mode=mode, wall_budget_s=bud, dp_warmstart_frac=0.15,
                    tol_max=0.0, enabled_ops=eops, seed=sd, anytime_log=lg,
                )
                return p, lg, meta
            return _fn

        runners = [
            ("Classical FAB-DP", _fab),
            ("Op0-Only (Local-FBA)", _alns("adaptive_alns", (OP_LOCAL_FBA,))),
            ("Adaptive w/o Op1", _alns("adaptive_alns", (OP_LOCAL_FBA, OP_COUPLED_PAIR, OP_ESCAPE))),
            ("Adaptive w/o Op2", _alns("adaptive_alns", (OP_LOCAL_FBA, OP_SINGLE_DP, OP_ESCAPE))),
            ("Adaptive w/o Op3", _alns("adaptive_alns", (OP_LOCAL_FBA, OP_SINGLE_DP, OP_COUPLED_PAIR))),
            ("Adaptive-ALNS (Full)", _alns("adaptive_alns", None)),
            ("Heuristic-ALNS (Full)", _alns("heuristic_alns", None)),
        ]
        t0 = time.perf_counter()
        out[sname] = _run_suite_diag(
            cfg["instances"], runners, wall_budget_s=b_s, ref_method="Adaptive-ALNS (Full)", n_seeds=int(cfg["n_seeds"])
        )
        print(f"[NonNeural Abl wid={wid}] finished {sname} in {time.perf_counter() - t0:.1f}s", flush=True)

    path = os.path.join(args.out_dir, f"diag_nonneural_ablation_{wid}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[NonNeural Abl wid={wid}] saved {path}", flush=True)


def run_fixedstep_seed_worker(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    _warmup_numba()

    s_idx = int(args.worker_id) - 2
    assert 0 <= s_idx < 4
    ctrls = {
        m: _load_controller(args.ckpt_root, m, s_idx, device)
        for m in ("mlp", "static_gnn", "dynamic_gnn", "dynamic_gnn_eff")
    }
    suites = build_gate_suites(smoke=bool(args.smoke))
    target_names = ("Vortex25_2s", "DEM25_2s", "Real-A_2s", "Real-C_2s")
    n_macros = 6 if args.smoke else 28

    out: Dict[str, Any] = {
        "seed_idx": s_idx,
        "train_seed": TRAIN_SEEDS[s_idx],
        "fixed_macro_steps": n_macros,
        "fixed_steps": {},
        "equal_wall_2s": {},
    }

    for sname in target_names:
        cfg = suites[sname]
        insts = cfg["instances"]
        b_s = float(cfg["wall_budget_s"])

        def _mk_fixed(mode: str, ctrl: Optional[Any] = None, det: bool = False):
            def _fn(inst, sd):
                p, _, meta = solve_dyna_lns(
                    inst, mode=mode, controller=ctrl, device=device,
                    wall_budget_s=None, max_macro_steps=n_macros,
                    tol_max=0.0, seed=sd, deterministic=det,
                )
                return p, [], meta
            return _fn

        runners_fs = [
            ("Adaptive-ALNS", _mk_fixed("adaptive_alns")),
            ("Heuristic-ALNS", _mk_fixed("heuristic_alns")),
            ("Random-LNS", _mk_fixed("random_lns")),
            ("MLP-PPO", _mk_fixed("mlp_ppo", ctrls["mlp"])),
            ("Static-GNN-PPO", _mk_fixed("neural_static", ctrls["static_gnn"])),
            ("Dynamic-GNN-Eff", _mk_fixed("neural_dynamic", ctrls["dynamic_gnn_eff"])),
            ("Dynamic-GNN-Fixed", _mk_fixed("neural_dynamic", ctrls["dynamic_gnn"])),
            ("Dynamic-GNN-Fixed (det)", _mk_fixed("neural_dynamic", ctrls["dynamic_gnn"], det=True)),
        ]
        t0 = time.perf_counter()
        out["fixed_steps"][sname] = _run_suite_diag(
            insts, runners_fs, wall_budget_s=None, ref_method="Adaptive-ALNS", n_seeds=1
        )
        print(f"[FixedStep seed={s_idx}] finished M={n_macros} {sname} in {time.perf_counter() - t0:.1f}s", flush=True)

        def _mk_eq(mode: str, ctrl: Optional[Any] = None, det: bool = False):
            def _fn(inst, sd):
                lg: List[Tuple[float, float]] = []
                p, _, meta = solve_dyna_lns(
                    inst, mode=mode, controller=ctrl, device=device,
                    wall_budget_s=b_s, dp_warmstart_frac=0.15,
                    tol_max=0.0, seed=sd, anytime_log=lg, deterministic=det,
                )
                return p, lg, meta
            return _fn

        runners_eq = [
            ("Adaptive-ALNS", _mk_eq("adaptive_alns")),
            ("Static-GNN-PPO", _mk_eq("neural_static", ctrls["static_gnn"])),
            ("Dynamic-GNN-Eff", _mk_eq("neural_dynamic", ctrls["dynamic_gnn_eff"])),
            ("Dynamic-GNN-Fixed", _mk_eq("neural_dynamic", ctrls["dynamic_gnn"])),
            ("Dynamic-GNN-Fixed (det)", _mk_eq("neural_dynamic", ctrls["dynamic_gnn"], det=True)),
        ]
        t1 = time.perf_counter()
        out["equal_wall_2s"][sname] = _run_suite_diag(
            insts, runners_eq, wall_budget_s=b_s, ref_method="Adaptive-ALNS", n_seeds=1
        )
        print(f"[FixedStep seed={s_idx}] finished wall={b_s}s {sname} in {time.perf_counter() - t1:.1f}s", flush=True)

    path = os.path.join(args.out_dir, f"diag_fixedstep_seed_{s_idx}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[FixedStep seed={s_idx}] saved {path}", flush=True)


def run_timing_profile_worker(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    _warmup_numba()

    ctrls = {
        m: _load_controller(args.ckpt_root, m, 0, device)
        for m in ("mlp", "static_gnn", "dynamic_gnn", "dynamic_gnn_eff")
    }
    suites = build_gate_suites(smoke=bool(args.smoke))
    # Explicit GPU warmup before timed runs so cold cuBLAS kernels are excluded
    w_inst = suites["Vortex25_2s"]["instances"][0]
    for m_k, mode in (("mlp", "mlp_ppo"), ("static_gnn", "neural_static"), ("dynamic_gnn", "neural_dynamic")):
        solve_dyna_lns(w_inst, mode=mode, controller=ctrls[m_k], device=device, max_macro_steps=3, seed=0, profile_timing=True)

    n_inst = 1 if args.smoke else 5
    prof_suites = ("Vortex25_2s", "Real-A_2s", "Smooth64_5s")
    methods = [
        ("Adaptive-ALNS", "adaptive_alns", None),
        ("MLP-PPO", "mlp_ppo", ctrls["mlp"]),
        ("Static-GNN-PPO", "neural_static", ctrls["static_gnn"]),
        ("Dynamic-GNN-Eff", "neural_dynamic", ctrls["dynamic_gnn_eff"]),
        ("Dynamic-GNN-Fixed", "neural_dynamic", ctrls["dynamic_gnn"]),
    ]
    timing_keys = [
        "warmstart_dp_s", "static_cache_s", "cand_and_mask_s", "cand_vec_extract_s",
        "graph_feat_extract_s", "gnn_encode_s", "gnn_encode_calls", "spatial_pool_s",
        "policy_head_s", "op0_exec_s", "op1_exec_s", "op2_exec_s", "op3_exec_s",
        "accept_and_sync_s", "final_cache_s",
    ]
    out: Dict[str, Any] = {}
    for sname in prof_suites:
        cfg = suites[sname]
        insts = cfg["instances"][:n_inst]
        b_s = float(cfg["wall_budget_s"])
        out[sname] = {"n_instances": len(insts), "wall_budget_s": b_s, "methods": {}}
        for mname, mode, ctrl in methods:
            rows = []
            for idx, inst in enumerate(insts):
                _, _, meta = solve_dyna_lns(
                    inst, mode=mode, controller=ctrl, device=device,
                    wall_budget_s=b_s, dp_warmstart_frac=0.15, tol_max=0.0,
                    seed=5000 + idx, profile_timing=True,
                )
                tb = dict(meta["timing_breakdown"])
                tb["macro_steps"] = float(meta["macro_steps"])
                tb["returned_s"] = float(meta["returned_s"])
                tb["cos_at_budget"] = float(meta["cos_at_budget"])
                tb["op_counts"] = meta["op_counts"]
                rows.append(tb)
            agg: Dict[str, Any] = {
                k: float(np.mean([r[k] for r in rows])) for k in timing_keys + ["macro_steps", "returned_s", "cos_at_budget"]
            }
            agg["op_counts_mean"] = {k: float(np.mean([r["op_counts"][k] for r in rows])) for k in OP_NAMES}
            out[sname]["methods"][mname] = agg
        print(f"[Timing Profile] finished {sname}", flush=True)

    path = os.path.join(args.out_dir, "diag_timing_profile.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Timing Profile] saved {path}", flush=True)


def run_aggregate(args: argparse.Namespace) -> None:
    md: List[str] = [
        "# DyNA-LNS Priority-2 Diagnostics & Non-Neural Operator Ablation Report\n",
        "> **Scope**: Diagnoses using existing post-fix codebase (`311b11c` + `profile_timing`) and unchanged 4-seed checkpoints (`{101, 202, 303, 404}`). Paired CIs use `B=20,000` bootstrap resamples.\n",
    ]
    summary: Dict[str, Any] = {}

    # 1. Experiment A: Fixed Macro-Steps vs Equal Wall-Clock (4-seed pooled + per-seed)
    fs_runs = []
    for s_idx in range(4):
        p = os.path.join(args.out_dir, f"diag_fixedstep_seed_{s_idx}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                fs_runs.append(json.load(f))
    if fs_runs:
        n_m = fs_runs[0]["fixed_macro_steps"]
        summary["exp_a_seeds"] = len(fs_runs)
        summary["exp_a_pooled"] = {}
        md.append(f"## 1. Experiment A: Pure Decision Quality (Fixed Macro-Steps M={n_macros_str(fs_runs)}) vs Equal Wall-Clock (2.0s) Across {len(fs_runs)} Seeds\n")
        for block_key, block_title in (
            ("fixed_steps", f"Fixed Macro-Steps (M={n_m}, wall_budget_s=None)"),
            ("equal_wall_2s", "Matched Equal Wall-Clock (wall=2.0s, stochastic vs deterministic=True)"),
        ):
            md.append(f"### 1.{1 if block_key == 'fixed_steps' else 2} {block_title}\n")
            summary["exp_a_pooled"][block_key] = {}
            for sname in ("Vortex25_2s", "DEM25_2s", "Real-A_2s", "Real-C_2s"):
                if sname not in fs_runs[0][block_key]:
                    continue
                b0 = fs_runs[0][block_key][sname]
                methods = list(b0["methods"].keys())
                n_inst = b0["n_instances"]
                md.append(f"#### {sname} (n={n_inst}, {len(fs_runs)} training seeds pooled per instance)\n")
                md.append("| Method | 4-Seed Mean ± Std | Diff vs ALNS (bps) | 95% Boot CI (bps) | W/T/L | Holm-p | Steps | Ret (s) | Op0 / Op1 / Op2 / Op3 |")
                md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

                # Average each instance across the 4 training seeds -> paired test against ALNS across n_inst
                inst_mean_by_m: Dict[str, List[float]] = {}
                seed_means_by_m: Dict[str, List[float]] = {}
                for m in methods:
                    mat = np.asarray([r[block_key][sname]["per_inst_scores"][m] for r in fs_runs], dtype=np.float64)
                    inst_mean_by_m[m] = mat.mean(axis=0).tolist()
                    seed_means_by_m[m] = mat.mean(axis=1).tolist()

                ref_inst = inst_mean_by_m["Adaptive-ALNS"]
                pvals = {}
                pstats = {}
                for m in methods:
                    if m == "Adaptive-ALNS":
                        continue
                    ps = paired_bootstrap_ci(inst_mean_by_m[m], ref_inst)
                    pstats[m] = ps
                    pvals[m] = ps["wilcoxon_p"]
                holm_m: Dict[str, float] = {}
                rmax = 0.0
                for ri, (km, pv) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
                    rmax = max(rmax, min(1.0, pv * (len(pvals) - ri)))
                    holm_m[km] = rmax

                suite_rec = {}
                for m in methods:
                    sm = seed_means_by_m[m]
                    steps_m = float(np.mean([r[block_key][sname]["methods"][m]["macro_steps_mean"] for r in fs_runs]))
                    ret_m = float(np.mean([r[block_key][sname]["methods"][m]["returned_s_mean"] for r in fs_runs]))
                    opc_l = [r[block_key][sname]["methods"][m].get("op_counts_mean", {}) for r in fs_runs]
                    tot_op = max(1e-9, sum(float(np.mean([d.get(k, 0.0) for d in opc_l])) for k in OP_NAMES))
                    op_pcts = " / ".join(
                        f"{100.0 * float(np.mean([d.get(k, 0.0) for d in opc_l])) / tot_op:.1f}%" for k in OP_NAMES
                    )
                    if m == "Adaptive-ALNS":
                        md.append(f"| {m} | {np.mean(sm):.5f} ± {np.std(sm):.5f} | — | — | — | — | {steps_m:.1f} | {ret_m:.3f} | {op_pcts} |")
                    else:
                        ps = pstats[m]
                        hp = holm_m[m]
                        md.append(
                            f"| {m} | {np.mean(sm):.5f} ± {np.std(sm):.5f} | {ps['mean_diff']*1e4:+.1f} "
                            f"| [{ps['ci_lo']*1e4:+.1f}, {ps['ci_hi']*1e4:+.1f}] | {ps['wins']}/{ps['ties']}/{ps['losses']} "
                            f"| {hp:.4g} | {steps_m:.1f} | {ret_m:.3f} | {op_pcts} |"
                        )
                    suite_rec[m] = {
                        "seed_mean": float(np.mean(sm)), "seed_std": float(np.std(sm)),
                        "steps_mean": steps_m, "ret_s_mean": ret_m,
                        "vs_alns": ({**pstats[m], "holm_p": holm_m[m]} if m != "Adaptive-ALNS" else None),
                    }
                summary["exp_a_pooled"][block_key][sname] = suite_rec
                md.append("")

    # 2. Experiment B: Non-Neural Operator Ablation
    nn_merged: Dict[str, Any] = {}
    for wid in (0, 1):
        p = os.path.join(args.out_dir, f"diag_nonneural_ablation_{wid}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                nn_merged.update(json.load(f))
    if nn_merged:
        summary["exp_b_nonneural_ablation"] = nn_merged
        md.append("## 2. Experiment B: Non-Neural Adaptive-ALNS Operator Ablation (Equal Wall-Clock vs FAB-DP)\n")
        for sname in ("Vortex25_2s", "DEM25_2s", "Smooth64_5s", "Real-A_2s", "Real-C_2s"):
            if sname not in nn_merged:
                continue
            s = nn_merged[sname]
            md.append(f"### {sname} (n={s['n_instances']}, wall={s['wall_budget_s']}s, Friedman chi2={s['friedman_chi2']:.2f}, p={s['friedman_p']:.3e})\n")
            md.append("| Method | Strict COS ± Std | Diff vs Full (bps) | 95% Boot CI (bps) | W/T/L | Holm-p | Steps | Feas | Rank |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for m, r in s["methods"].items():
                if "vs_ref" in r:
                    vs = r["vs_ref"]
                    md.append(
                        f"| {m} | {r['cos_mean']:.5f} ± {r['cos_std']:.5f} | {vs['mean_diff']*1e4:+.1f} "
                        f"| [{vs['ci_lo']*1e4:+.1f}, {vs['ci_hi']*1e4:+.1f}] | {vs['wins']}/{vs['ties']}/{vs['losses']} "
                        f"| {vs['holm_p']:.4g} | {r['macro_steps_mean']:.1f} | {r['feasible_pct']:.1f}% | {r['friedman_rank']:.2f} |"
                    )
                else:
                    md.append(
                        f"| {m} | {r['cos_mean']:.5f} ± {r['cos_std']:.5f} | — | — | — | — "
                        f"| {r['macro_steps_mean']:.1f} | {r['feasible_pct']:.1f}% | {r['friedman_rank']:.2f} |"
                    )
            md.append("")

    # 3. Experiment C: Module-Level Latency Breakdown
    tp_path = os.path.join(args.out_dir, "diag_timing_profile.json")
    if os.path.exists(tp_path):
        with open(tp_path, encoding="utf-8") as f:
            tp = json.load(f)
        summary["exp_c_timing_profile"] = tp
        md.append("## 3. Experiment C: Fine-Grained Module Latency Breakdown (CUDA-Synchronized, Warmed-Up)\n")
        for sname, srec in tp.items():
            md.append(f"### {sname} (n={srec['n_instances']}, budget={srec['wall_budget_s']}s)\n")
            md.append("| Method | Steps | Ret (ms) | WarmDP | Cand+Mask | CandVec | GraphFeat | GNN Enc (calls) | SpatialPool | PolicyHead | Op0 | Op1 | Op2 | Op3 | Sync | FinalCache |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for m, r in srec["methods"].items():
                md.append(
                    f"| {m} | {r['macro_steps']:.1f} | {r['returned_s']*1e3:.1f} "
                    f"| {r['warmstart_dp_s']*1e3:.1f} | {r['cand_and_mask_s']*1e3:.1f} | {r['cand_vec_extract_s']*1e3:.1f} "
                    f"| {r['graph_feat_extract_s']*1e3:.1f} | {r['gnn_encode_s']*1e3:.1f} ({r['gnn_encode_calls']:.1f}) "
                    f"| {r['spatial_pool_s']*1e3:.1f} | {r['policy_head_s']*1e3:.1f} "
                    f"| {r['op0_exec_s']*1e3:.1f} | {r['op1_exec_s']*1e3:.1f} | {r['op2_exec_s']*1e3:.1f} | {r['op3_exec_s']*1e3:.1f} "
                    f"| {r['accept_and_sync_s']*1e3:.1f} | {r['final_cache_s']*1e3:.1f} |"
                )
            md.append("\n**Per-Step Cost (ms/step) & Budget Share (%)**\n")
            md.append("| Method | Neural Overhead (ms, %) | Per-Step Non-Op (ms/step) | Cand+Mask % | CandVec % | Graph+GNN % | SpatialPool % | PolicyHead % | Op0..Op3 Exec % |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for m, r in srec["methods"].items():
                st = max(1.0, float(r["macro_steps"]))
                ret = max(1e-6, float(r["returned_s"]))
                cm = float(r["cand_and_mask_s"])
                cv = float(r["cand_vec_extract_s"])
                gg = float(r["graph_feat_extract_s"]) + float(r["gnn_encode_s"])
                sp = float(r["spatial_pool_s"])
                ph = float(r["policy_head_s"])
                op_tot = float(r["op0_exec_s"] + r["op1_exec_s"] + r["op2_exec_s"] + r["op3_exec_s"])
                neur_ov = cv + gg + sp + (ph if m != "Adaptive-ALNS" else 0.0)
                non_op = cm + cv + gg + sp + ph
                md.append(
                    f"| {m} | {neur_ov*1e3:.1f} ({100*neur_ov/ret:.1f}%) | {1e3*non_op/st:.2f} "
                    f"| {100*cm/ret:.1f}% | {100*cv/ret:.1f}% | {100*gg/ret:.1f}% "
                    f"| {100*sp/ret:.1f}% | {100*ph/ret:.1f}% | {100*op_tot/ret:.1f}% |"
                )
            md.append("")

    with open(os.path.join(args.out_dir, "lns_diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out_dir, "lns_diagnostics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[Diagnostics Aggregate] wrote {os.path.join(args.out_dir, 'lns_diagnostics.md')}", flush=True)


def n_macros_str(fs_runs: List[Dict[str, Any]]) -> str:
    return str(fs_runs[0]["fixed_macro_steps"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["worker", "aggregate"], required=True)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ckpt-root", type=str, default=os.path.join("runs", "lns_branch"))
    parser.add_argument("--out-dir", type=str, default=os.path.join("runs", "lns_branch", "diagnostics"))
    args = parser.parse_args()

    if args.stage == "aggregate":
        run_aggregate(args)
    else:
        wid = int(args.worker_id)
        if wid in (0, 1):
            run_nonneural_ablation_worker(args)
        elif wid in (2, 3, 4, 5):
            run_fixedstep_seed_worker(args)
        elif wid == 6:
            run_timing_profile_worker(args)
        else:
            raise ValueError(f"Unknown worker_id={wid}")


if __name__ == "__main__":
    main()
