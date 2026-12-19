"""Priority-3 Evaluation Suite: Fast Vectorized Caching, Op3 Budget Gating,
and Low-Frequency Hybrid Neural-LNS Controllers.

Uses existing unchanged 4-seed checkpoints ({101, 202, 303, 404}) to cleanly
deconfound three interventions:
  1. Speedup (vectorized spatial pooling + plan_ver caching + shared fields)
  2. Op3 gating (allow vs budget_gated vs disable)
  3. Low-frequency stagnation-triggered Hybrid-ALNS-{MLP, Static, GNN-Eff, GNN-Fixed}

All paired comparisons report B=20,000 bootstrap 95% CIs and Holm-adjusted Wilcoxon p-values.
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

from dyna_search.solvers.baselines import solve_fab_dp
from dyna_search.solvers.dyna_lns import solve_dyna_lns
from dyna_search.solvers.feasibility import check_plan_feasibility
from dyna_search.solvers.lns_ops import OP_NAMES
from scripts.run_lns_benchmarks import (
    TRAIN_SEEDS,
    _load_controller,
    _warmup_numba,
    build_gate_suites,
    build_zeroshot_100x100_suite,
)
from scripts.run_lns_diagnostics import paired_bootstrap_ci

ALL_SUITE_NAMES = (
    "Vortex25_2s",
    "DEM25_2s",
    "Smooth64_5s",
    "Real-A_2s",
    "Real-A_4s",
    "Real-B_2s",
    "Real-C_2s",
    "Real-C_4s",
    "ZeroShot_100x100_8s",
)
CORE_SUITE_NAMES = ("Vortex25_2s", "DEM25_2s", "Real-A_2s", "Real-C_2s")
EXTRA_SUITE_NAMES = ("Smooth64_5s", "Real-A_4s", "Real-B_2s", "Real-C_4s", "ZeroShot_100x100_8s")

NEURAL_METHOD_SPECS: List[Tuple[str, str, str, str]] = [
    # (display_name, ckpt_type, dyna_lns_mode, op3_mode)
    ("Static-GNN-PPO (Fast)", "static_gnn", "neural_static", "allow"),
    ("Dynamic-GNN-Eff (Fast)", "dynamic_gnn_eff", "neural_dynamic", "allow"),
    ("Dynamic-GNN-Fixed (Fast)", "dynamic_gnn", "neural_dynamic", "allow"),
    ("Hybrid-ALNS-MLP (Gated-Op3)", "mlp", "hybrid_alns_mlp", "budget_gated"),
    ("Hybrid-ALNS-Static (Gated-Op3)", "static_gnn", "hybrid_alns_static", "budget_gated"),
    ("Hybrid-ALNS-GNN-Eff (Gated-Op3)", "dynamic_gnn_eff", "hybrid_alns_gnn", "budget_gated"),
    ("Hybrid-ALNS-GNN-Fixed (Gated-Op3)", "dynamic_gnn", "hybrid_alns_gnn", "budget_gated"),
]

NONNEURAL_METHOD_SPECS: List[Tuple[str, str, str]] = [
    ("Classical FAB-DP", "fab_dp", "allow"),
    ("Adaptive-ALNS (Full)", "adaptive_alns", "allow"),
    ("Adaptive-ALNS (Gated-Op3)", "adaptive_alns", "budget_gated"),
    ("Adaptive-ALNS (No-Op3)", "adaptive_alns", "disable"),
    ("Heuristic-ALNS (No-Op3)", "heuristic_alns", "disable"),
    ("Random-LNS (No-Op3)", "random_lns", "disable"),
]

TIMING_KEYS = [
    "warmstart_dp_s",
    "static_cache_s",
    "cand_and_mask_s",
    "cand_vec_extract_s",
    "graph_feat_extract_s",
    "gnn_encode_s",
    "gnn_encode_calls",
    "spatial_pool_s",
    "policy_head_s",
    "op0_exec_s",
    "op1_exec_s",
    "op2_exec_s",
    "op3_exec_s",
    "accept_and_sync_s",
    "final_cache_s",
]


def _build_all_suites(smoke: bool = False) -> Dict[str, Dict[str, Any]]:
    suites = build_gate_suites(smoke=smoke)
    suites["ZeroShot_100x100_8s"] = build_zeroshot_100x100_suite(smoke=smoke)
    return {k: suites[k] for k in ALL_SUITE_NAMES}


def _run_method_on_suite(
    instances: List[Any],
    wall_budget_s: float,
    run_fn: Callable[[Any, int], Tuple[Any, List[Tuple[float, float]], Dict[str, Any]]],
    seed_offset: int = 0,
) -> Dict[str, Any]:
    scores: List[float] = []
    steps: List[float] = []
    ncalls: List[float] = []
    acalls: List[float] = []
    rets: List[float] = []
    warms: List[float] = []
    ovrs: List[float] = []
    feas: List[bool] = []
    op_counts_l: List[Dict[str, int]] = []
    op_accepts_l: List[Dict[str, int]] = []

    for idx, inst in enumerate(instances):
        eval_seed = 5000 + seed_offset + idx
        t0 = time.perf_counter()
        plan, alog, meta = run_fn(inst, eval_seed)
        dt = time.perf_counter() - t0
        rep = check_plan_feasibility(inst, plan, check_efforts=True)
        within = [(float(tl), float(cl)) for (tl, cl) in alog if tl <= float(wall_budget_s) + 1e-9]
        sc = float(within[-1][1]) if within else float(meta.get("cos_at_budget", plan.cos))
        ret_s = float(meta.get("returned_s", dt))
        ovr_s = float(meta.get("budget_overrun_s", max(0.0, ret_s - float(wall_budget_s))))

        scores.append(sc)
        steps.append(float(meta.get("macro_steps", 0)))
        ncalls.append(float(meta.get("neural_calls", 0)))
        acalls.append(float(meta.get("alns_calls", 0)))
        rets.append(ret_s)
        warms.append(float(meta.get("warmstart_s", 0.0)))
        ovrs.append(ovr_s)
        feas.append(bool(rep.feasible))
        if "op_counts" in meta:
            op_counts_l.append(meta["op_counts"])
            op_accepts_l.append(meta["op_accepts"])

    rec: Dict[str, Any] = {
        "n_instances": len(instances),
        "wall_budget_s": float(wall_budget_s),
        "per_inst_scores": scores,
        "per_inst_steps": steps,
        "per_inst_neural_calls": ncalls,
        "per_inst_alns_calls": acalls,
        "per_inst_ret": rets,
        "warmstart_s_mean": float(np.mean(warms)),
        "overrun_s_max": float(np.max(ovrs)),
        "feasible_pct": 100.0 * sum(1 for x in feas if x) / max(1, len(feas)),
    }
    if op_counts_l:
        rec["op_counts_mean"] = {k: float(np.mean([d[k] for d in op_counts_l])) for k in OP_NAMES}
        rec["op_accepts_mean"] = {k: float(np.mean([d[k] for d in op_accepts_l])) for k in OP_NAMES}
    return rec


def _make_nonneural_runner(mode: str, op3_mode: str, b_s: float):
    if mode == "fab_dp":
        def _fab(inst, sd):
            lg: List[Tuple[float, float]] = []
            t0 = time.perf_counter()
            p, _ = solve_fab_dp(inst, max_iters=10, seed=sd, wall_budget_s=b_s, anytime_log=lg)
            dt = time.perf_counter() - t0
            return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - b_s)}
        return _fab

    def _lns(inst, sd):
        lg: List[Tuple[float, float]] = []
        p, _, meta = solve_dyna_lns(
            inst,
            mode=mode,
            wall_budget_s=b_s,
            dp_warmstart_frac=0.15,
            tol_max=0.0,
            op3_mode=op3_mode,
            escape_stag_thresh=4,
            escape_min_rem_frac=0.25,
            seed=sd,
            anytime_log=lg,
        )
        return p, lg, meta
    return _lns


def _make_neural_runner(mode: str, op3_mode: str, ctrl: torch.nn.Module, device: torch.device, b_s: float):
    def _lns(inst, sd):
        lg: List[Tuple[float, float]] = []
        p, _, meta = solve_dyna_lns(
            inst,
            mode=mode,
            controller=ctrl,
            device=device,
            wall_budget_s=b_s,
            dp_warmstart_frac=0.15,
            tol_max=0.0,
            op3_mode=op3_mode,
            escape_stag_thresh=4,
            escape_min_rem_frac=0.25,
            hybrid_stag_trig=2,
            hybrid_cooldown=2,
            seed=sd,
            anytime_log=lg,
        )
        return p, lg, meta
    return _lns


def run_timing_worker(args: argparse.Namespace) -> None:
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
    w_inst = suites["Vortex25_2s"]["instances"][0]
    for m_k, mode in (
        ("mlp", "mlp_ppo"),
        ("static_gnn", "neural_static"),
        ("dynamic_gnn", "neural_dynamic"),
        ("dynamic_gnn", "hybrid_alns_gnn"),
    ):
        solve_dyna_lns(
            w_inst, mode=mode, controller=ctrls[m_k], device=device,
            max_macro_steps=4, seed=0, op3_mode="budget_gated", profile_timing=True,
        )

    n_inst = 1 if args.smoke else 5
    prof_suites = ("Vortex25_2s", "Real-A_2s", "Smooth64_5s")
    methods = [
        ("Adaptive-ALNS (Fast)", "adaptive_alns", None, "allow"),
        ("Adaptive-ALNS (Gated-Op3)", "adaptive_alns", None, "budget_gated"),
        ("MLP-PPO (Fast)", "mlp_ppo", ctrls["mlp"], "allow"),
        ("Static-GNN-PPO (Fast)", "neural_static", ctrls["static_gnn"], "allow"),
        ("Dynamic-GNN-Eff (Fast)", "neural_dynamic", ctrls["dynamic_gnn_eff"], "allow"),
        ("Dynamic-GNN-Fixed (Fast)", "neural_dynamic", ctrls["dynamic_gnn"], "allow"),
        ("Hybrid-ALNS-MLP (Gated-Op3)", "hybrid_alns_mlp", ctrls["mlp"], "budget_gated"),
        ("Hybrid-ALNS-Static (Gated-Op3)", "hybrid_alns_static", ctrls["static_gnn"], "budget_gated"),
        ("Hybrid-ALNS-GNN-Eff (Gated-Op3)", "hybrid_alns_gnn", ctrls["dynamic_gnn_eff"], "budget_gated"),
        ("Hybrid-ALNS-GNN-Fixed (Gated-Op3)", "hybrid_alns_gnn", ctrls["dynamic_gnn"], "budget_gated"),
    ]
    out: Dict[str, Any] = {}
    for sname in prof_suites:
        cfg = suites[sname]
        insts = cfg["instances"][:n_inst]
        b_s = float(cfg["wall_budget_s"])
        out[sname] = {"n_instances": len(insts), "wall_budget_s": b_s, "methods": {}}
        for mname, mode, ctrl, op3_mode in methods:
            rows = []
            for idx, inst in enumerate(insts):
                _, _, meta = solve_dyna_lns(
                    inst,
                    mode=mode,
                    controller=ctrl,
                    device=device,
                    wall_budget_s=b_s,
                    dp_warmstart_frac=0.15,
                    tol_max=0.0,
                    op3_mode=op3_mode,
                    escape_stag_thresh=4,
                    escape_min_rem_frac=0.25,
                    hybrid_stag_trig=2,
                    hybrid_cooldown=2,
                    seed=5000 + idx,
                    profile_timing=True,
                )
                tb = dict(meta["timing_breakdown"])
                tb["macro_steps"] = float(meta["macro_steps"])
                tb["neural_calls"] = float(meta["neural_calls"])
                tb["alns_calls"] = float(meta["alns_calls"])
                tb["returned_s"] = float(meta["returned_s"])
                tb["cos_at_budget"] = float(meta["cos_at_budget"])
                tb["op_counts"] = meta["op_counts"]
                rows.append(tb)
            agg: Dict[str, Any] = {
                k: float(np.mean([r[k] for r in rows]))
                for k in TIMING_KEYS + ["macro_steps", "neural_calls", "alns_calls", "returned_s", "cos_at_budget"]
            }
            agg["op_counts_mean"] = {k: float(np.mean([r["op_counts"][k] for r in rows])) for k in OP_NAMES}
            out[sname]["methods"][mname] = agg
        print(f"[P3 Timing] finished {sname}", flush=True)

    path = os.path.join(args.out_dir, "p3_timing_profile.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[P3 Timing] saved {path}", flush=True)


def run_nonneural_worker(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup_numba()
    suites = _build_all_suites(smoke=bool(args.smoke))
    part = int(args.part)
    # 3 workers split the 6 non-neural methods cleanly (2 methods each)
    slices = [(0, 2), (2, 4), (4, 6)]
    lo, hi = slices[part]
    specs = NONNEURAL_METHOD_SPECS[lo:hi]
    out: Dict[str, Any] = {"part": part, "suites": {}}
    for sname in ALL_SUITE_NAMES:
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        out["suites"][sname] = {}
        for mname, mode, op3_mode in specs:
            t0 = time.perf_counter()
            fn = _make_nonneural_runner(mode, op3_mode, b_s)
            out["suites"][sname][mname] = _run_method_on_suite(cfg["instances"], b_s, fn, seed_offset=0)
            print(f"[P3 NonNeural p={part}] {sname} | {mname} done in {time.perf_counter() - t0:.1f}s", flush=True)
    path = os.path.join(args.out_dir, f"p3_nonneural_part_{part}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[P3 NonNeural p={part}] saved {path}", flush=True)


def run_neural_core_worker(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    _warmup_numba()
    s_idx = int(args.seed_idx)
    ctrls = {
        m: _load_controller(args.ckpt_root, m, s_idx, device)
        for m in ("mlp", "static_gnn", "dynamic_gnn", "dynamic_gnn_eff")
    }
    suites = _build_all_suites(smoke=bool(args.smoke))
    out: Dict[str, Any] = {"seed_idx": s_idx, "train_seed": TRAIN_SEEDS[s_idx], "suites": {}}
    for sname in CORE_SUITE_NAMES:
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        out["suites"][sname] = {}
        for mname, ckpt_t, mode, op3_mode in NEURAL_METHOD_SPECS:
            t0 = time.perf_counter()
            fn = _make_neural_runner(mode, op3_mode, ctrls[ckpt_t], device, b_s)
            out["suites"][sname][mname] = _run_method_on_suite(cfg["instances"], b_s, fn, seed_offset=0)
            print(f"[P3 Core s={s_idx}] {sname} | {mname} done in {time.perf_counter() - t0:.1f}s", flush=True)
    path = os.path.join(args.out_dir, f"p3_core_seed_{s_idx}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[P3 Core s={s_idx}] saved {path}", flush=True)


def run_neural_extra_method_worker(args: argparse.Namespace) -> None:
    """One GPU runs ONE neural method across all 4 seeds on the 5 extra suites."""
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    _warmup_numba()
    midx = int(args.method_idx)
    mname, ckpt_t, mode, op3_mode = NEURAL_METHOD_SPECS[midx]
    suites = _build_all_suites(smoke=bool(args.smoke))
    out: Dict[str, Any] = {"method_idx": midx, "method_name": mname, "seeds": {}}
    for s_idx in range(len(TRAIN_SEEDS)):
        ctrl = _load_controller(args.ckpt_root, ckpt_t, s_idx, device)
        out["seeds"][str(s_idx)] = {}
        for sname in EXTRA_SUITE_NAMES:
            cfg = suites[sname]
            b_s = float(cfg["wall_budget_s"])
            t0 = time.perf_counter()
            fn = _make_neural_runner(mode, op3_mode, ctrl, device, b_s)
            out["seeds"][str(s_idx)][sname] = _run_method_on_suite(cfg["instances"], b_s, fn, seed_offset=0)
            print(f"[P3 Extra m={midx} s={s_idx}] {sname} | {mname} done in {time.perf_counter() - t0:.1f}s", flush=True)
    path = os.path.join(args.out_dir, f"p3_extra_method_{midx}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[P3 Extra m={midx}] saved {path}", flush=True)


def _holm_adjust(raw_p: Dict[str, float]) -> Dict[str, float]:
    sorted_p = sorted(raw_p.items(), key=lambda kv: kv[1])
    holm: Dict[str, float] = {}
    m_cnt = len(sorted_p)
    running = 0.0
    for r_i, (k_m, pv) in enumerate(sorted_p):
        adj = min(1.0, pv * (m_cnt - r_i))
        running = max(running, adj)
        holm[k_m] = running
    return holm


def run_aggregate(args: argparse.Namespace) -> None:
    # Load all available shards
    nonneural_data: Dict[str, Dict[str, Any]] = {s: {} for s in ALL_SUITE_NAMES}
    for part in range(3):
        p = os.path.join(args.out_dir, f"p3_nonneural_part_{part}.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            for sname, mdict in d["suites"].items():
                nonneural_data[sname].update(mdict)

    # Neural data per (suite, method) -> list of seed dicts
    neural_data: Dict[str, Dict[str, List[Dict[str, Any]]]] = {s: {} for s in ALL_SUITE_NAMES}
    for s_idx in range(4):
        p = os.path.join(args.out_dir, f"p3_core_seed_{s_idx}.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            for sname, mdict in d["suites"].items():
                for mname, rec in mdict.items():
                    neural_data[sname].setdefault(mname, []).append(rec)
    for midx in range(len(NEURAL_METHOD_SPECS)):
        p = os.path.join(args.out_dir, f"p3_extra_method_{midx}.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            mname = d["method_name"]
            for s_idx_s, sdict in d["seeds"].items():
                for sname, rec in sdict.items():
                    neural_data[sname].setdefault(mname, []).append(rec)

    md: List[str] = [
        "# DyNA-LNS Priority-3 Evaluation Report: Speedup, Op3 Budget Gating & Hybrid Neural-LNS\n",
        "> **Scope**: Uses unchanged 4-seed checkpoints (`{101, 202, 303, 404}`), Priority-3 vectorized spatial pooling + `plan_ver` caching + shared epoch fields, `op3_mode` gating (`escape_stag_thresh=4, escape_min_rem_frac=0.25`), and stagnation-triggered Hybrid-ALNS (`hybrid_stag_trig=2, hybrid_cooldown=2`). Paired CIs use `B=20,000` bootstrap resamples and exact instance-seed matching (`seed=5000+idx`).\n",
    ]
    summary: Dict[str, Any] = {"suites": {}, "timing_comparison": {}}

    # 1. Before vs After timing breakdown
    p3_tp_path = os.path.join(args.out_dir, "p3_timing_profile.json")
    old_tp_path = os.path.join(args.diag_dir, "diag_timing_profile.json")
    if os.path.exists(p3_tp_path):
        tp_new = json.load(open(p3_tp_path, encoding="utf-8"))
        tp_old = json.load(open(old_tp_path, encoding="utf-8")) if os.path.exists(old_tp_path) else {}
        md.append("## 1. Before vs After Latency Breakdown (CUDA-Synchronized, Warmed-Up)\n")
        old_map = {
            "Adaptive-ALNS (Fast)": "Adaptive-ALNS",
            "MLP-PPO (Fast)": "MLP-PPO",
            "Static-GNN-PPO (Fast)": "Static-GNN-PPO",
            "Dynamic-GNN-Eff (Fast)": "Dynamic-GNN-Eff",
            "Dynamic-GNN-Fixed (Fast)": "Dynamic-GNN-Fixed",
        }
        for sname in ("Vortex25_2s", "Real-A_2s", "Smooth64_5s"):
            if sname not in tp_new:
                continue
            b_ms = 1000.0 * float(tp_new[sname]["wall_budget_s"])
            md.append(f"### {sname} (n={tp_new[sname]['n_instances']}, budget={tp_new[sname]['wall_budget_s']:.1f}s)\n")
            md.append("| Method | Steps (Old -> New) | Neural ms (Old -> New) | Cand+Mask ms | CandVec ms | Graph+GNN ms (calls) | Pool ms | Head ms | Op3 ms | Non-Op ms/step |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            summary["timing_comparison"][sname] = {}
            for mname, r in tp_new[sname]["methods"].items():
                n_oh = 1000.0 * (
                    r["static_cache_s"] + r["cand_vec_extract_s"] + r["graph_feat_extract_s"]
                    + r["gnn_encode_s"] + r["spatial_pool_s"] + r["policy_head_s"]
                )
                if mname.startswith("Adaptive-ALNS"):
                    n_oh = 0.0
                non_op = 1000.0 * (
                    r["static_cache_s"] + r["cand_and_mask_s"] + r["cand_vec_extract_s"]
                    + r["graph_feat_extract_s"] + r["gnn_encode_s"] + r["spatial_pool_s"]
                    + r["policy_head_s"]
                ) / max(r["macro_steps"], 1.0)
                old_key = old_map.get(mname)
                if old_key and sname in tp_old and old_key in tp_old[sname]["methods"]:
                    ro = tp_old[sname]["methods"][old_key]
                    o_oh = 0.0 if old_key == "Adaptive-ALNS" else 1000.0 * (
                        ro["static_cache_s"] + ro["cand_vec_extract_s"] + ro["graph_feat_extract_s"]
                        + ro["gnn_encode_s"] + ro["spatial_pool_s"] + ro["policy_head_s"]
                    )
                    st_str = f"{ro['macro_steps']:.1f} -> {r['macro_steps']:.1f}"
                    oh_str = f"{o_oh:.1f} -> {n_oh:.1f} ({100.0*n_oh/b_ms:.1f}%)"
                else:
                    st_str = f"— -> {r['macro_steps']:.1f}"
                    oh_str = f"— -> {n_oh:.1f} ({100.0*n_oh/b_ms:.1f}%)"
                gg_ms = 1000.0 * (r["graph_feat_extract_s"] + r["gnn_encode_s"])
                md.append(
                    f"| {mname} | {st_str} | {oh_str} | {1000*r['cand_and_mask_s']:.1f} | "
                    f"{1000*r['cand_vec_extract_s']:.1f} | {gg_ms:.1f} ({r['gnn_encode_calls']:.1f}) | "
                    f"{1000*r['spatial_pool_s']:.1f} | {1000*r['policy_head_s']:.1f} | "
                    f"{1000*r['op3_exec_s']:.1f} | {non_op:.2f} |"
                )
                summary["timing_comparison"][sname][mname] = {
                    "steps": r["macro_steps"],
                    "neural_overhead_ms": n_oh,
                    "non_op_ms_per_step": non_op,
                    "cand_mask_ms": 1000.0 * r["cand_and_mask_s"],
                    "spatial_pool_ms": 1000.0 * r["spatial_pool_s"],
                    "gnn_encode_calls": r["gnn_encode_calls"],
                    "op3_ms": 1000.0 * r["op3_exec_s"],
                }
            md.append("")

    # 2. Equal-Wall-Clock Main Deconfounded Table per Suite
    md.append("## 2. Equal-Wall-Clock Deconfounded Comparison (4-Seed Pooled Neural & Hybrid vs Non-Neural)\n")
    method_order = [x[0] for x in NONNEURAL_METHOD_SPECS] + [x[0] for x in NEURAL_METHOD_SPECS]
    wins_vs_fab: Dict[str, List[str]] = {m: [] for m in method_order}
    wins_vs_full: Dict[str, List[str]] = {m: [] for m in method_order}
    wins_vs_gated: Dict[str, List[str]] = {m: [] for m in method_order}

    for sname in ALL_SUITE_NAMES:
        pooled: Dict[str, Dict[str, Any]] = {}
        for m in [x[0] for x in NONNEURAL_METHOD_SPECS]:
            if m in nonneural_data[sname]:
                rec = nonneural_data[sname][m]
                pooled[m] = {
                    "scores": rec["per_inst_scores"],
                    "mean": float(np.mean(rec["per_inst_scores"])),
                    "seed_std": 0.0,
                    "steps": float(np.mean(rec["per_inst_steps"])),
                    "ncalls": float(np.mean(rec["per_inst_neural_calls"])),
                    "acalls": float(np.mean(rec["per_inst_alns_calls"])),
                    "ret_s": float(np.mean(rec["per_inst_ret"])),
                    "ovr_max": float(rec["overrun_s_max"]),
                    "feas": float(rec["feasible_pct"]),
                    "op_counts": rec.get("op_counts_mean"),
                    "n_seeds": 1,
                }
        for m in [x[0] for x in NEURAL_METHOD_SPECS]:
            recs = neural_data[sname].get(m, [])
            if recs:
                mat = np.asarray([r["per_inst_scores"] for r in recs], dtype=np.float64)
                p_mean = mat.mean(axis=0).tolist()
                seed_means = mat.mean(axis=1)
                oc_mean = None
                if "op_counts_mean" in recs[0]:
                    oc_mean = {k: float(np.mean([r["op_counts_mean"][k] for r in recs])) for k in OP_NAMES}
                pooled[m] = {
                    "scores": p_mean,
                    "mean": float(np.mean(p_mean)),
                    "seed_std": float(np.std(seed_means)),
                    "steps": float(np.mean([np.mean(r["per_inst_steps"]) for r in recs])),
                    "ncalls": float(np.mean([np.mean(r["per_inst_neural_calls"]) for r in recs])),
                    "acalls": float(np.mean([np.mean(r["per_inst_alns_calls"]) for r in recs])),
                    "ret_s": float(np.mean([np.mean(r["per_inst_ret"]) for r in recs])),
                    "ovr_max": float(np.max([r["overrun_s_max"] for r in recs])),
                    "feas": float(np.mean([r["feasible_pct"] for r in recs])),
                    "op_counts": oc_mean,
                    "n_seeds": len(recs),
                }
        if not pooled:
            continue
        present = [m for m in method_order if m in pooled]
        n_inst = len(pooled[present[0]]["scores"])
        score_mat = np.column_stack([pooled[m]["scores"] for m in present])
        ranks = np.argsort(np.argsort(-score_mat, axis=1), axis=1) + 1.0
        mean_ranks = ranks.mean(axis=0)
        try:
            chi2, fp = friedmanchisquare(*[pooled[m]["scores"] for m in present])
        except Exception:
            chi2, fp = 0.0, 1.0

        ref_gated = "Adaptive-ALNS (Gated-Op3)" if "Adaptive-ALNS (Gated-Op3)" in pooled else present[0]
        ref_full = "Adaptive-ALNS (Full)" if "Adaptive-ALNS (Full)" in pooled else present[0]
        ref_fab = "Classical FAB-DP" if "Classical FAB-DP" in pooled else None

        raw_p_gated: Dict[str, float] = {}
        vs_gated: Dict[str, Dict[str, Any]] = {}
        vs_full: Dict[str, Dict[str, Any]] = {}
        vs_fab: Dict[str, Dict[str, Any]] = {}
        for m in present:
            if m != ref_gated:
                st_g = paired_bootstrap_ci(pooled[m]["scores"], pooled[ref_gated]["scores"])
                vs_gated[m] = st_g
                raw_p_gated[m] = float(st_g["wilcoxon_p"])
                if pooled[m]["mean"] > pooled[ref_gated]["mean"]:
                    wins_vs_gated[m].append(sname)
            if m != ref_full:
                vs_full[m] = paired_bootstrap_ci(pooled[m]["scores"], pooled[ref_full]["scores"])
                if pooled[m]["mean"] > pooled[ref_full]["mean"]:
                    wins_vs_full[m].append(sname)
            if ref_fab is not None and m != ref_fab:
                vs_fab[m] = paired_bootstrap_ci(pooled[m]["scores"], pooled[ref_fab]["scores"])
                if pooled[m]["mean"] > pooled[ref_fab]["mean"]:
                    wins_vs_fab[m].append(sname)
        holm_gated = _holm_adjust(raw_p_gated)

        md.append(f"### {sname} (n={n_inst}, Friedman chi2={chi2:.2f}, p={fp:.3e})\n")
        md.append("| Method | Mean ± SeedStd | vs Gated-ALNS (bps) | 95% CI (bps) | W/T/L | Holm-p | vs Full-ALNS | vs FAB-DP | Steps (N/A) | Op0/1/2/3 % | Feas | Rank |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        summary["suites"][sname] = {"n_instances": n_inst, "friedman_chi2": float(chi2), "friedman_p": float(fp), "methods": {}}

        for mi, m in enumerate(present):
            pm = pooled[m]
            if m == ref_gated:
                dg_s = ci_s = wtl_s = hp_s = "—"
            else:
                st_g = vs_gated[m]
                dg_s = f"{1e4*st_g['mean_diff']:+.1f}"
                ci_s = f"[{1e4*st_g['ci_lo']:+.1f}, {1e4*st_g['ci_hi']:+.1f}]"
                wtl_s = f"{st_g['wins']}/{st_g['ties']}/{st_g['losses']}"
                hp_s = f"{holm_gated[m]:.4g}"
            df_s = "—" if m == ref_full else f"{1e4*vs_full[m]['mean_diff']:+.1f}"
            dfb_s = "—" if (ref_fab is None or m == ref_fab) else f"{1e4*vs_fab[m]['mean_diff']:+.1f}"
            if pm["op_counts"]:
                tot_o = max(sum(pm["op_counts"].values()), 1e-9)
                op_s = "/".join(f"{100*pm['op_counts'][k]/tot_o:.0f}" for k in OP_NAMES)
            else:
                op_s = "—"
            step_s = f"{pm['steps']:.1f} ({pm['ncalls']:.1f}/{pm['acalls']:.1f})" if pm["steps"] > 0 else "0.0"
            md.append(
                f"| {m} | {pm['mean']:.5f} ± {pm['seed_std']:.5f} | {dg_s} | {ci_s} | {wtl_s} | {hp_s} | "
                f"{df_s} | {dfb_s} | {step_s} | {op_s} | {pm['feas']:.1f}% | {mean_ranks[mi]:.2f} |"
            )
            summary["suites"][sname]["methods"][m] = {
                "cos_mean": pm["mean"],
                "seed_std": pm["seed_std"],
                "n_seeds": pm["n_seeds"],
                "macro_steps": pm["steps"],
                "neural_calls": pm["ncalls"],
                "alns_calls": pm["acalls"],
                "returned_s": pm["ret_s"],
                "overrun_s_max": pm["ovr_max"],
                "feasible_pct": pm["feas"],
                "friedman_rank": float(mean_ranks[mi]),
                "op_counts_mean": pm["op_counts"],
                "vs_gated": None if m == ref_gated else {**vs_gated[m], "holm_p": float(holm_gated[m])},
                "vs_full": None if m == ref_full else vs_full[m],
                "vs_fab": None if (ref_fab is None or m == ref_fab) else vs_fab[m],
            }
        md.append("")

    # 3. Cross-Suite Mean-COS Win Counts
    n_tot = len(summary["suites"])
    md.append(f"## 3. Cross-Suite Mean-COS Lead Summary (out of {n_tot} suites)\n")
    md.append("| Method | Beats FAB-DP | Beats Adaptive-ALNS (Full) | Beats Adaptive-ALNS (Gated-Op3) |")
    md.append("| :--- | :---: | :---: | :---: |")
    for m in method_order:
        if m in ("Classical FAB-DP",):
            continue
        md.append(
            f"| {m} | {len(wins_vs_fab[m])}/{n_tot} | {len(wins_vs_full[m])}/{n_tot} | {len(wins_vs_gated[m])}/{n_tot} |"
        )
    summary["suite_wins"] = {
        "vs_fab": wins_vs_fab,
        "vs_full": wins_vs_full,
        "vs_gated": wins_vs_gated,
    }
    md.append("")

    md_path = os.path.join(args.out_dir, "lns_priority3.md")
    js_path = os.path.join(args.out_dir, "lns_priority3.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(js_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[P3 Aggregate] wrote {md_path} and {js_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["timing", "nonneural", "neural_core", "neural_extra", "aggregate"])
    p.add_argument("--out_dir", default="runs/lns_branch/priority3")
    p.add_argument("--ckpt_root", default="runs/lns_branch")
    p.add_argument("--diag_dir", default="runs/lns_branch/diagnostics")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--seed_idx", type=int, default=0)
    p.add_argument("--method_idx", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.stage == "timing":
        run_timing_worker(args)
    elif args.stage == "nonneural":
        run_nonneural_worker(args)
    elif args.stage == "neural_core":
        run_neural_core_worker(args)
    elif args.stage == "neural_extra":
        run_neural_extra_method_worker(args)
    elif args.stage == "aggregate":
        run_aggregate(args)


if __name__ == "__main__":
    main()
