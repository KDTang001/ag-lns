"""Stage 3: Single-Batch Unified Equal-Wall-Clock Final Benchmark + Real-DEM Flat Counterfactual
+ MILP Table 1A/1B Supplement + Representative Real-DEM Trajectory Export.

Unified protocol:
  - Identical host, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1
  - Explicit Numba + CUDA warmup before any timed solves
  - 12 suites (including Real-B 4s + unseen Vortex25_Fresh_2s & DEM25_Fresh_2s)
  - 15 methods (External, Strong Opt, Original Repo, New LNS Framework, Learned Controls)
  - Non-neural stochastic solvers use R=3 solve seeds (aggregated per instance);
    CMV is deterministic (R=1); neural methods use 4 independent training seeds.
  - Logs 25-point anytime curves, returned_s, overrun_s, feasibility, max_turn_deg, coordination.
"""
from __future__ import annotations

import os

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import glob
import json
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from dyna_search.env.adjoint import evaluate_cos
from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.env.real_dem import (
    build_real_dem_suite,
    compute_fleet_coordination_metrics,
    evaluate_plan_under_true_los,
)
from dyna_search.models.gnn import DynamicSearchGNN, StaticNGASPNet
from dyna_search.models.lns_controller import MLPLNSController, NeuralLNSController
from dyna_search.solvers.absrr import solve_perturbative_aco
from dyna_search.solvers.baselines import (
    solve_cmv,
    solve_dacs,
    solve_fab_dp,
    solve_fab_pointwise,
)
from dyna_search.solvers.dyna_lns import solve_dyna_lns
from dyna_search.solvers.dyna_solver import solve_dyna_search, solve_ngasp
from dyna_search.solvers.feasibility import check_plan_feasibility
from dyna_search.solvers.lns_ops import OP_NAMES
from scripts.run_lns_benchmarks import (
    TRAIN_SEEDS,
    _warmup_numba,
    build_gate_suites,
    build_zeroshot_100x100_suite,
)
from scripts.run_p1_experiments import _sample_anytime

ALL_FINAL_SUITES = (
    "Vortex25_2s",
    "DEM25_2s",
    "Smooth64_5s",
    "Real-A_2s",
    "Real-A_4s",
    "Real-B_2s",
    "Real-B_4s",
    "Real-C_2s",
    "Real-C_4s",
    "ZeroShot_100x100_8s",
    "Vortex25_Fresh_2s",
    "DEM25_Fresh_2s",
)

NONNEURAL_METHODS = (
    "CMV (ESWA'26)",
    "DACS",
    "Classical FAB-Pointwise",
    "Classical FAB-DP",
    "Adaptive-ALNS (Full)",
    "Unguided A-BSRR",
    "Random-LNS (No-Op3)",
    "Heuristic-ALNS (No-Op3)",
    "Frozen DyNA-LNS (UU)",
)

LEGACY_NEURAL_METHODS = (
    "NGASP (TEVC'26)",
    "Static-Prior DyNA",
    "DyNA-Search",
)

HYBRID_NEURAL_METHODS = (
    "Hybrid-Spec-MLP",
    "Hybrid-Spec-Static",
    "Hybrid-Spec-GNN",
)

ANYTIME_FRACS = [round(0.04 * i, 2) for i in range(1, 26)]


def build_final_suites(smoke: bool = False) -> Dict[str, Dict[str, Any]]:
    suites = build_gate_suites(smoke=smoke)
    suites["ZeroShot_100x100_8s"] = build_zeroshot_100x100_suite(smoke=smoke)
    n_f = 1 if smoke else 20
    suites["Vortex25_Fresh_2s"] = {
        "instances": [
            generate_ma_ospv_instance(
                grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                num_modes=4, drift_mode="vortex", drift_strength=2.5, effort_budget=3,
                alpha=1.5, nu=2.6, sensor_gain=0.14, seed=98100 + i,
            )
            for i in range(n_f)
        ],
        "wall_budget_s": 2.0,
        "is_real": False,
    }
    suites["DEM25_Fresh_2s"] = {
        "instances": [
            generate_ma_ospv_instance(
                grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
                num_modes=4, drift_mode="uniform", drift_strength=2.2, effort_budget=3,
                sensor_gain=0.8, use_25d_dem=True, dem_relief_m=220.0,
                uav_altitude_agl=60.0, fov_half_angle_deg=68.0, seed=98200 + i,
            )
            for i in range(n_f)
        ],
        "wall_budget_s": 2.0,
        "is_real": False,
    }
    return {k: suites[k] for k in ALL_FINAL_SUITES}


def _load_legacy_models(seed_idx: int, device: torch.device) -> Tuple[DynamicSearchGNN, StaticNGASPNet]:
    sdir = os.path.join("runs", "p1_journal", "seeds", f"seed_{seed_idx}")
    dyna_m = DynamicSearchGNN(hidden_dim=32, num_layers=6, logit_scale=3.0).to(device)
    dyna_m.load_state_dict(torch.load(os.path.join(sdir, "dyna_best.pt"), map_location=device, weights_only=True))
    dyna_m.eval()
    ng_m = StaticNGASPNet(hidden_dim=32, num_layers=12).to(device)
    ng_m.load_state_dict(torch.load(os.path.join(sdir, "ngasp.pt"), map_location=device, weights_only=True))
    ng_m.eval()
    return dyna_m, ng_m


def _load_hybrid_model(subdir: str, seed_idx: int, device: torch.device) -> torch.nn.Module:
    p = os.path.join("runs", "lns_branch", "hybrid_specialist", "checkpoints", subdir, f"seed_{seed_idx}.pt")
    m = MLPLNSController(hidden_dim=64).to(device) if subdir == "hybrid_mlp" else NeuralLNSController(hidden_dim=32, num_layers=4).to(device)
    m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
    m.eval()
    return m


def _warmup_all(device: torch.device, dyna_m: Optional[DynamicSearchGNN] = None, ng_m: Optional[StaticNGASPNet] = None, hyb_m: Optional[torch.nn.Module] = None) -> None:
    _warmup_numba()
    w = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=16, num_agents=2, heterogeneous=True,
        obstacle_ratio=0.05, num_modes=2, effort_budget=2, max_turn_deg=60.0, seed=11,
    )
    solve_cmv(w, competitive=True)
    solve_dacs(w, num_iters=2, num_ants=2, seed=0)
    solve_fab_pointwise(w, max_sweeps=2, seed=0)
    solve_fab_dp(w, max_iters=2, seed=0)
    solve_dyna_search(w, None, device, num_macro_steps=2, inner_iters=1, num_ants=2, window_len=6, repair_sweeps=1, seed=0)
    if dyna_m is not None:
        solve_dyna_search(w, dyna_m, device, num_macro_steps=2, inner_iters=1, num_ants=2, window_len=6, repair_sweeps=1, seed=0)
    if ng_m is not None:
        solve_ngasp(w, ng_m, device, num_iters=2, num_ants=2, seed=0)
    if hyb_m is not None:
        solve_dyna_lns(w, mode="hybrid_alns_gnn", controller=hyb_m, device=device, max_macro_steps=4, op3_mode="disable", hybrid_stag_trig=1, hybrid_cooldown=1, seed=0)


def _eval_runner_on_suite(
    suite_name: str,
    instances: List[Any],
    wall_budget_s: float,
    method_name: str,
    run_fn: Callable[[Any, int], Tuple[Any, List[Tuple[float, float]], Dict[str, Any]]],
    reps: int,
    is_real: bool,
    seed_base: int = 5000,
) -> Dict[str, Any]:
    ckpts = [wall_budget_s * f for f in ANYTIME_FRACS]
    records: List[Dict[str, Any]] = []
    for idx, inst in enumerate(instances):
        for rep in range(reps):
            sd = seed_base + 1000 * rep + idx
            t0 = time.perf_counter()
            plan, alog, meta = run_fn(inst, sd)
            dt = time.perf_counter() - t0
            rep_f = check_plan_feasibility(inst, plan, check_efforts=True)
            within = [(float(tl), float(cl)) for (tl, cl) in alog if tl <= wall_budget_s + 1e-9]
            if method_name == "CMV (ESWA'26)":
                sc = float(plan.cos)
                acurve = [sc for _ in ckpts]
            else:
                sc = float(within[-1][1]) if within else float(meta.get("cos_at_budget", plan.cos))
                acurve = _sample_anytime(alog, ckpts)
            ret_s = float(meta.get("returned_s", dt))
            ovr_s = float(meta.get("budget_overrun_s", max(0.0, ret_s - wall_budget_s)))
            rec: Dict[str, Any] = {
                "inst_idx": idx,
                "rep": rep,
                "seed": sd,
                "strict_cos": sc,
                "returned_s": ret_s,
                "overrun_s": ovr_s,
                "warmstart_s": float(meta.get("warmstart_s", 0.0)),
                "macro_steps": int(meta.get("macro_steps", 0)),
                "neural_calls": int(meta.get("neural_calls", 0)),
                "alns_calls": int(meta.get("alns_calls", 0)),
                "feasible": bool(rep_f.feasible),
                "max_turn_deg": float(rep_f.max_turn_deg),
                "anytime_curve": acurve,
            }
            if is_real:
                cm = compute_fleet_coordination_metrics(inst, plan)
                rec["mean_pair_dist_m"] = float(cm["mean_pair_dist_m"])
                rec["fov_overlap_pct"] = float(cm["fov_overlap_pct"])
            if "op_counts" in meta:
                rec["op_counts"] = meta["op_counts"]
            records.append(rec)
    return {
        "suite": suite_name,
        "method": method_name,
        "wall_budget_s": float(wall_budget_s),
        "n_instances": len(instances),
        "reps": reps,
        "anytime_fracs": ANYTIME_FRACS,
        "records": records,
    }


def _make_nonneural_fn(method: str, b_s: float, device: torch.device):
    if method == "CMV (ESWA'26)":
        def _fn(inst, sd):
            t0 = time.perf_counter()
            p = solve_cmv(inst, competitive=True)
            dt = time.perf_counter() - t0
            return p, [(dt, float(p.cos))], {"returned_s": dt, "budget_overrun_s": 0.0}
        return _fn
    if method == "DACS":
        def _fn(inst, sd):
            lg: List[Tuple[float, float]] = []
            t0 = time.perf_counter()
            p, _ = solve_dacs(inst, num_ants=12, seed=sd, wall_budget_s=b_s, anytime_log=lg)
            dt = time.perf_counter() - t0
            return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - b_s)}
        return _fn
    if method == "Classical FAB-Pointwise":
        def _fn(inst, sd):
            lg: List[Tuple[float, float]] = []
            t0 = time.perf_counter()
            p, _ = solve_fab_pointwise(inst, max_sweeps=20, seed=sd, wall_budget_s=b_s, anytime_log=lg)
            dt = time.perf_counter() - t0
            return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - b_s)}
        return _fn
    if method == "Classical FAB-DP":
        def _fn(inst, sd):
            lg: List[Tuple[float, float]] = []
            t0 = time.perf_counter()
            p, _ = solve_fab_dp(inst, max_iters=10, seed=sd, wall_budget_s=b_s, anytime_log=lg)
            dt = time.perf_counter() - t0
            return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - b_s)}
        return _fn
    if method == "Adaptive-ALNS (Full)":
        def _fn(inst, sd):
            lg: List[Tuple[float, float]] = []
            p, _, meta = solve_dyna_lns(inst, mode="adaptive_alns", wall_budget_s=b_s, dp_warmstart_frac=0.15, tol_max=0.0, op3_mode="allow", seed=sd, anytime_log=lg)
            return p, lg, meta
        return _fn
    if method == "Unguided A-BSRR":
        def _fn(inst, sd):
            lg: List[Tuple[float, float]] = []
            t0 = time.perf_counter()
            p, _, _ = solve_dyna_search(inst, None, device, inner_iters=2, num_ants=4, gamma_neural=0.0, window_len=12, repair_sweeps=2, dp_warmstart=True, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_escape_every=1, seed=sd, wall_budget_s=b_s, anytime_log=lg)
            dt = time.perf_counter() - t0
            return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - b_s)}
        return _fn
    if method == "Random-LNS (No-Op3)":
        def _fn(inst, sd):
            lg: List[Tuple[float, float]] = []
            p, _, meta = solve_dyna_lns(inst, mode="random_lns", wall_budget_s=b_s, dp_warmstart_frac=0.15, tol_max=0.0, op3_mode="disable", seed=sd, anytime_log=lg)
            return p, lg, meta
        return _fn
    if method == "Heuristic-ALNS (No-Op3)":
        def _fn(inst, sd):
            lg: List[Tuple[float, float]] = []
            p, _, meta = solve_dyna_lns(inst, mode="heuristic_alns", wall_budget_s=b_s, dp_warmstart_frac=0.15, tol_max=0.0, op3_mode="disable", seed=sd, anytime_log=lg)
            return p, lg, meta
        return _fn
    if method == "Frozen DyNA-LNS (UU)":
        def _fn(inst, sd):
            lg: List[Tuple[float, float]] = []
            p, _, meta = solve_dyna_lns(inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform", wall_budget_s=b_s, dp_warmstart_frac=0.15, tol_max=0.0, op3_mode="disable", seed=sd, anytime_log=lg)
            return p, lg, meta
        return _fn
    raise ValueError(method)


def run_nonneural_method_worker(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cpu")
    _warmup_all(device)
    mname = NONNEURAL_METHODS[int(args.method_idx)]
    reps = 1 if (mname == "CMV (ESWA'26)" or args.smoke) else int(args.reps)
    suites = build_final_suites(smoke=bool(args.smoke))
    out: Dict[str, Any] = {"method": mname, "suites": {}}
    for sname in ALL_FINAL_SUITES:
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        t0 = time.perf_counter()
        fn = _make_nonneural_fn(mname, b_s, device)
        out["suites"][sname] = _eval_runner_on_suite(sname, cfg["instances"], b_s, mname, fn, reps=reps, is_real=bool(cfg["is_real"]))
        print(f"[Final NN {mname}] {sname} done in {time.perf_counter()-t0:.1f}s", flush=True)
    path = os.path.join(args.out_dir, f"final_nn_{int(args.method_idx)}.json")
    json.dump(out, open(path, "w", encoding="utf-8"))
    print(f"[Final NN] saved {path}", flush=True)


def run_legacy_neural_worker(args: argparse.Namespace) -> None:
    """One GPU runs ONE legacy neural method (NGASP / Static-Prior DyNA / DyNA-Search) across all 4 seeds."""
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    mname = LEGACY_NEURAL_METHODS[int(args.method_idx)]
    d0, n0 = _load_legacy_models(0, device)
    _warmup_all(device, dyna_m=d0, ng_m=n0)
    suites = build_final_suites(smoke=bool(args.smoke))
    out: Dict[str, Any] = {"method": mname, "seeds": {}}
    if int(args.seed_idx) >= 0:
        seed_indices = [int(args.seed_idx)]
    else:
        seed_indices = [0] if args.smoke else list(range(len(TRAIN_SEEDS)))
    for s_idx in seed_indices:
        dyna_m, ng_m = _load_legacy_models(s_idx, device)
        out["seeds"][str(s_idx)] = {}
        for sname in ALL_FINAL_SUITES:
            cfg = suites[sname]
            b_s = float(cfg["wall_budget_s"])
            if mname == "NGASP (TEVC'26)":
                def _fn(inst, sd, bud=b_s, nm=ng_m):
                    lg: List[Tuple[float, float]] = []
                    t0 = time.perf_counter()
                    p, _ = solve_ngasp(inst, nm, device, num_ants=12, seed=sd, wall_budget_s=bud, anytime_log=lg)
                    dt = time.perf_counter() - t0
                    return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - bud)}
            elif mname == "Static-Prior DyNA":
                def _fn(inst, sd, bud=b_s, dm=dyna_m):
                    lg: List[Tuple[float, float]] = []
                    t0 = time.perf_counter()
                    p, _, _ = solve_dyna_search(inst, dm, device, inner_iters=2, num_ants=4, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_escape_every=1, static_prior_only=True, seed=sd, wall_budget_s=bud, anytime_log=lg)
                    dt = time.perf_counter() - t0
                    return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - bud)}
            else:
                def _fn(inst, sd, bud=b_s, dm=dyna_m):
                    lg: List[Tuple[float, float]] = []
                    t0 = time.perf_counter()
                    p, _, _ = solve_dyna_search(inst, dm, device, inner_iters=2, num_ants=4, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_escape_every=1, static_prior_only=False, seed=sd, wall_budget_s=bud, anytime_log=lg)
                    dt = time.perf_counter() - t0
                    return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - bud)}
            t0 = time.perf_counter()
            out["seeds"][str(s_idx)][sname] = _eval_runner_on_suite(sname, cfg["instances"], b_s, mname, _fn, reps=1, is_real=bool(cfg["is_real"]))
            print(f"[Final Legacy {mname} s={s_idx}] {sname} done in {time.perf_counter()-t0:.1f}s", flush=True)
    sfx = f"_s{int(args.seed_idx)}" if int(args.seed_idx) >= 0 else ""
    path = os.path.join(args.out_dir, f"final_legacy_{int(args.method_idx)}{sfx}.json")
    json.dump(out, open(path, "w", encoding="utf-8"))
    print(f"[Final Legacy] saved {path}", flush=True)


def run_hybrid_seed_worker(args: argparse.Namespace) -> None:
    """One GPU runs all 3 specialist Hybrid models for one training seed index."""
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    s_idx = int(args.seed_idx)
    specs = [
        ("Hybrid-Spec-MLP", "hybrid_mlp", "hybrid_alns_mlp"),
        ("Hybrid-Spec-Static", "hybrid_static_gnn", "hybrid_alns_static"),
        ("Hybrid-Spec-GNN", "hybrid_dynamic_gnn", "hybrid_alns_gnn"),
    ]
    ctrls = {m: _load_hybrid_model(sd, s_idx, device) for m, sd, _ in specs}
    _warmup_all(device, hyb_m=ctrls["Hybrid-Spec-GNN"])
    suites = build_final_suites(smoke=bool(args.smoke))
    out: Dict[str, Any] = {"seed_idx": s_idx, "train_seed": TRAIN_SEEDS[s_idx], "methods": {m: {} for m, _, _ in specs}}
    for sname in ALL_FINAL_SUITES:
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        for mname, _, mode in specs:
            def _fn(inst, sd, bud=b_s, md=mode, ct=ctrls[mname]):
                lg: List[Tuple[float, float]] = []
                p, _, meta = solve_dyna_lns(inst, mode=md, controller=ct, device=device, wall_budget_s=bud, dp_warmstart_frac=0.15, tol_max=0.0, op3_mode="disable", hybrid_stag_trig=2, hybrid_cooldown=2, seed=sd, anytime_log=lg)
                return p, lg, meta
            t0 = time.perf_counter()
            out["methods"][mname][sname] = _eval_runner_on_suite(sname, cfg["instances"], b_s, mname, _fn, reps=1, is_real=bool(cfg["is_real"]))
            print(f"[Final Hybrid s={s_idx}] {sname} | {mname} done in {time.perf_counter()-t0:.1f}s", flush=True)
    path = os.path.join(args.out_dir, f"final_hybrid_s{s_idx}.json")
    json.dump(out, open(path, "w", encoding="utf-8"))
    print(f"[Final Hybrid] saved {path}", flush=True)


def run_extras_worker(args: argparse.Namespace) -> None:
    """Runs same-batch Real-DEM flat-terrain counterfactual, MILP Table 1A/1B supplement, and Real-DEM traj export."""
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup_all(torch.device("cpu"))

    # 1. Same-batch Real-A/B/C flat-terrain counterfactual (2.0s & 4.0s)
    cf_out: Dict[str, Any] = {}
    groups = ("Real-A", "Real-B", "Real-C")
    for grp in groups:
        pairs = build_real_dem_suite(grp)
        if args.smoke:
            pairs = pairs[:1]
        for bud in (2.0, 4.0):
            sname = f"{grp}_{int(bud)}s"
            rows = []
            for idx, (real_inst, blind_inst) in enumerate(pairs):
                sd = 5000 + idx
                # DEM-aware vs Flat-blind for Frozen DyNA-LNS (UU), FAB-DP, and CMV
                p_uu_dem, _, _ = solve_dyna_lns(real_inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform", wall_budget_s=bud, op3_mode="disable", seed=sd)
                p_uu_flt, _, _ = solve_dyna_lns(blind_inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform", wall_budget_s=bud, op3_mode="disable", seed=sd)
                ev_uu = evaluate_plan_under_true_los(real_inst, blind_inst, p_uu_flt)

                p_fb_dem, _ = solve_fab_dp(real_inst, max_iters=10, seed=sd, wall_budget_s=bud)
                p_fb_flt, _ = solve_fab_dp(blind_inst, max_iters=10, seed=sd, wall_budget_s=bud)
                ev_fb = evaluate_plan_under_true_los(real_inst, blind_inst, p_fb_flt)

                rows.append({
                    "inst_idx": idx,
                    "crop_idx": int(real_inst.metadata["crop_idx"]),
                    "scenario_idx": int(real_inst.metadata["scenario_idx"]),
                    "uu_dem_cos": float(p_uu_dem.cos),
                    "uu_blind_raw_cos": float(ev_uu["cos_blind_raw"]),
                    "uu_blind_reopt_cos": float(ev_uu["cos_blind_path_only"]),
                    "uu_wasted_eff_pct": float(ev_uu["wasted_effort_pct"]),
                    "fab_dem_cos": float(p_fb_dem.cos),
                    "fab_blind_raw_cos": float(ev_fb["cos_blind_raw"]),
                    "fab_blind_reopt_cos": float(ev_fb["cos_blind_path_only"]),
                    "fab_wasted_eff_pct": float(ev_fb["wasted_effort_pct"]),
                    "uu_dem_feas": bool(check_plan_feasibility(real_inst, p_uu_dem, check_efforts=True).feasible),
                    "fab_dem_feas": bool(check_plan_feasibility(real_inst, p_fb_dem, check_efforts=True).feasible),
                })
            cf_out[sname] = rows
            print(f"[Counterfactual] {sname} done ({len(rows)} pairs)", flush=True)
    json.dump(cf_out, open(os.path.join(args.out_dir, "real_dem_counterfactual.json"), "w", encoding="utf-8"), indent=2)

    # 2. Small-scale MILP Table 1A & 1B supplement (reusing exact archived MILP optima & dual bounds)
    js_arch = json.load(open(os.path.join("runs", "final_journal", "journal_summary.json"), encoding="utf-8"))
    milp_s = [
        generate_ma_ospv_instance(
            grid_h=5, grid_w=5, horizon=5, num_agents=1, obstacle_ratio=0.04,
            num_modes=2, drift_mode="uniform", drift_strength=1.5,
            alpha=1.5, nu=1.6, effort_budget=2, sensor_gain=0.18, seed=7000 + i,
        )
        for i in range(15)
    ]
    milp_m = [
        generate_ma_ospv_instance(
            grid_h=5, grid_w=5, horizon=4, num_agents=2, heterogeneous=True, obstacle_ratio=0.04,
            num_modes=2, drift_mode="vortex", drift_strength=1.5,
            alpha=1.0, nu=1.4, effort_budget=1, sensor_gain=0.20, seed=7100 + i,
        )
        for i in range(15)
    ]
    milp_out: Dict[str, Any] = {}
    for tname, insts in (("Table1A_MILP_5x5_K1_T5_Q2", milp_s), ("Table1B_MILP_5x5_K2_T4_Q1", milp_m)):
        arch_t = js_arch["results"][tname]
        arch_m = arch_t["methods"]
        milp_inst_scores = arch_t["per_instance_scores"]["Exact MILP"]
        milp_ref_mean = float(arch_m["Exact MILP"]["cos_mean"])
        rec_t: Dict[str, Any] = {
            "archived_milp": arch_m["Exact MILP"],
            "archived_milp_per_inst": milp_inst_scores,
            "archived_methods": arch_m,
            "new_methods": {},
        }
        for mname in ("Classical FAB-DP", "Adaptive-ALNS (Full)", "Frozen DyNA-LNS (UU)"):
            scores, times_l, feas_l = [], [], []
            for idx, inst in enumerate(insts):
                rep_sc, rep_t = [], []
                for rep in range(3):
                    sd = 5000 + 1000 * rep + idx
                    t0 = time.perf_counter()
                    if mname == "Classical FAB-DP":
                        p, _ = solve_fab_dp(inst, max_iters=12, seed=sd)
                    elif mname == "Adaptive-ALNS (Full)":
                        p, _, _ = solve_dyna_lns(inst, mode="adaptive_alns", max_macro_steps=32, op3_mode="allow", seed=sd)
                    else:
                        p, _, _ = solve_dyna_lns(inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform", max_macro_steps=32, op3_mode="disable", seed=sd)
                    dt = time.perf_counter() - t0
                    rep_sc.append(float(p.cos))
                    rep_t.append(dt)
                    feas_l.append(bool(check_plan_feasibility(inst, p, check_efforts=True).feasible))
                scores.append(float(np.mean(rep_sc)))
                times_l.append(float(np.mean(rep_t)))
            mean_c = float(np.mean(scores))
            rel_gap_mean = float(np.mean([100.0 * (float(mr) - float(sc)) / max(float(mr), 1e-12) for mr, sc in zip(milp_inst_scores, scores)]))
            rec_t["new_methods"][mname] = {
                "cos_mean": mean_c,
                "cos_std": float(np.std(scores, ddof=0)),
                "time_s": float(np.mean(times_l)),
                "feasible_pct": 100.0 * sum(feas_l) / len(feas_l),
                "gap_vs_milp_mean_pct": rel_gap_mean,
                "gap_vs_milp_mean_ratio_pct": float(100.0 * (milp_ref_mean - mean_c) / max(milp_ref_mean, 1e-12)),
                "per_inst_scores": scores,
            }
        milp_out[tname] = rec_t
        print(f"[MILP] {tname} done", flush=True)
    json.dump(milp_out, open(os.path.join(args.out_dir, "milp_supplement.json"), "w", encoding="utf-8"), indent=2)

    # 3. Export representative Real-A/B/C trajectory arrays for Stage-4 publication figure
    traj_bundle: Dict[str, Any] = {}
    for grp in ("Real-A", "Real-B", "Real-C"):
        real_inst, blind_inst = build_real_dem_suite(grp)[0]  # crop 0, scenario 0
        p_uu_dem, _, _ = solve_dyna_lns(real_inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform", wall_budget_s=4.0, op3_mode="disable", seed=5000)
        p_uu_flt, _, _ = solve_dyna_lns(blind_inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform", wall_budget_s=4.0, op3_mode="disable", seed=5000)
        ev_uu = evaluate_plan_under_true_los(real_inst, blind_inst, p_uu_flt)
        p_fab, _ = solve_fab_dp(real_inst, max_iters=10, seed=5000, wall_budget_s=4.0)
        p_cmv = solve_cmv(real_inst, competitive=True)
        # Per-cell visibility degree map for occlusion shading
        vdeg_dem = real_inst.type_tables[0].vis_deg.reshape(real_inst.grid_h, real_inst.grid_w).astype(np.float32)
        vdeg_flt = blind_inst.type_tables[0].vis_deg.reshape(real_inst.grid_h, real_inst.grid_w).astype(np.float32)
        occl_pct = 100.0 * (1.0 - vdeg_dem / np.maximum(vdeg_flt, 1.0))
        traj_bundle[f"{grp}_elev"] = real_inst.elevation.reshape(real_inst.grid_h, real_inst.grid_w)
        traj_bundle[f"{grp}_occl_pct"] = occl_pct
        traj_bundle[f"{grp}_poc0"] = real_inst.poc0.reshape(real_inst.grid_h, real_inst.grid_w)
        traj_bundle[f"{grp}_uu_dem_paths"] = p_uu_dem.paths
        traj_bundle[f"{grp}_uu_flt_paths"] = p_uu_flt.paths
        traj_bundle[f"{grp}_fab_paths"] = p_fab.paths
        traj_bundle[f"{grp}_cmv_paths"] = p_cmv.paths
        traj_bundle[f"{grp}_meta"] = np.array([
            float(p_uu_dem.cos),
            float(ev_uu["cos_blind_raw"]),
            float(ev_uu["cos_blind_path_only"]),
            float(ev_uu["wasted_effort_pct"]),
            float(p_fab.cos),
            float(p_cmv.cos),
            float(real_inst.grid_h),
            float(real_inst.grid_w),
            float(real_inst.cell_size),
        ], dtype=np.float64)
    np.savez_compressed(os.path.join(args.out_dir, "real_dem_trajs.npz"), **traj_bundle)
    print("[Extras] saved real_dem_counterfactual.json, milp_supplement.json, real_dem_trajs.npz", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["nonneural", "legacy", "hybrid", "extras"])
    p.add_argument("--out_dir", default="runs/paper_final/stage3")
    p.add_argument("--method_idx", type=int, default=0)
    p.add_argument("--seed_idx", type=int, default=-1)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.stage == "nonneural":
        run_nonneural_method_worker(args)
    elif args.stage == "legacy":
        run_legacy_neural_worker(args)
    elif args.stage == "hybrid":
        run_hybrid_seed_worker(args)
    elif args.stage == "extras":
        run_extras_worker(args)


if __name__ == "__main__":
    main()
