"""Stage-2 Validation of Hybrid-DP-LNS (Frozen F_sw1_f45_p1).

Strict isolation rules:
  - Does NOT tune F_sw1_f45_p1 on formal test suites.
  - Does NOT retrain neural controllers (frozen-policy transfer only).
  - Does NOT touch GPU 1 (hard assertion).
  - Saves everything independently under `runs/hybrid_dp_warmstart/stage2/`.

Modules:
  A: Dev-set fairness & mechanism verification (R=3, block-randomized):
     - Fixed 1-sweep 2x2 factorial: frac in {0.15, 0.45} x polish in {False, True}
     - Budget sensitivity controls: frac in {0.30, 0.58} x polish in {False, True}
     - Two 086d3e0 attribution controls (1sw/15%/noPol): naive dt vs measured dt
  B: 5 Core Component Ablations under frozen F_sw1_f45_p1 (R=3, 9 variants)
  C: 6 Real-DEM Terrain-Aware vs Flat-Terrain Sensor Comparisons (R=3)
  D: Small-Scale MILP Solution Quality Verification (reuses 15/15 certified bounds)
  E_nn: Unified F_sw1_f45_p1 non-neural outer controllers on all 13 suites (R=3)
  E_hyb: Frozen-policy transfer neural controllers (Hybrid-Spec-MLP/Static/GNN)
         under F_sw1_f45_p1 across 4 training seeds (on GPUs 4-7, never GPU 1)
  summarize: Aggregates Modules A-E + same-batch Stage-1 corrections into
             stage2_report.md and stage2_summary.json.
"""
from __future__ import annotations

import os

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dyna_search.env.adjoint import evaluate_cos
from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.env.real_dem import build_real_dem_suite, evaluate_plan_under_true_los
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
from scripts.run_hybrid_dp_dev import DEV_SUITE_NAMES, build_dev_suites
from scripts.run_hybrid_dp_final import ALL_SUITES_13, ANYTIME_FRACS, build_eval_suites
from scripts.run_journal_stage3_final import TRAIN_SEEDS
from scripts.run_lns_benchmarks import _warmup_numba

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FROZEN_NAME = "F_sw1_f45_p1"
FROZEN_KW: Dict[str, Any] = dict(
    dp_warmstart_sweeps=1,
    dp_warmstart_frac=0.45,
    dp_warmstart_polish=True,
    dp_warmstart_adaptive=False,
    use_measured_dp_dt=True,
)
ORIG_UU_KW: Dict[str, Any] = dict(
    dp_warmstart_sweeps=1,
    dp_warmstart_frac=0.15,
    dp_warmstart_polish=False,
    dp_warmstart_adaptive=False,
    use_measured_dp_dt=False,
)

# Module A: 9 configs (2x2 factorial + 30/58 sensitivity + true 086d3e0 naive control)
MOD_A_CFGS: List[Tuple[str, Dict[str, Any]]] = [
    ("f15_p0_naive", dict(dp_warmstart_sweeps=1, dp_warmstart_frac=0.15, dp_warmstart_polish=False, dp_warmstart_adaptive=False, use_measured_dp_dt=False)),
    ("f15_p0_meas",  dict(dp_warmstart_sweeps=1, dp_warmstart_frac=0.15, dp_warmstart_polish=False, dp_warmstart_adaptive=False, use_measured_dp_dt=True)),
    ("f15_p1_meas",  dict(dp_warmstart_sweeps=1, dp_warmstart_frac=0.15, dp_warmstart_polish=True,  dp_warmstart_adaptive=False, use_measured_dp_dt=True)),
    ("f30_p0_meas",  dict(dp_warmstart_sweeps=1, dp_warmstart_frac=0.30, dp_warmstart_polish=False, dp_warmstart_adaptive=False, use_measured_dp_dt=True)),
    ("f30_p1_meas",  dict(dp_warmstart_sweeps=1, dp_warmstart_frac=0.30, dp_warmstart_polish=True,  dp_warmstart_adaptive=False, use_measured_dp_dt=True)),
    ("f45_p0_meas",  dict(dp_warmstart_sweeps=1, dp_warmstart_frac=0.45, dp_warmstart_polish=False, dp_warmstart_adaptive=False, use_measured_dp_dt=True)),
    ("f45_p1_meas",  dict(dp_warmstart_sweeps=1, dp_warmstart_frac=0.45, dp_warmstart_polish=True,  dp_warmstart_adaptive=False, use_measured_dp_dt=True)),
    ("f58_p0_meas",  dict(dp_warmstart_sweeps=1, dp_warmstart_frac=0.58, dp_warmstart_polish=False, dp_warmstart_adaptive=False, use_measured_dp_dt=True)),
    ("f58_p1_meas",  dict(dp_warmstart_sweeps=1, dp_warmstart_frac=0.58, dp_warmstart_polish=True,  dp_warmstart_adaptive=False, use_measured_dp_dt=True)),
]

# Module B: 5 core ablation suites x 9 variants
CORE_ABL_SUITES = ("Vortex25_2s", "DEM25_2s", "Smooth64_5s", "Real-A_2s", "Real-C_2s")
CORE_ABL_SPECS = (
    "Full DyNA-LNS",
    "w/o Op0",
    "w/o Op1",
    "w/o Op2",
    "with Op3",
    "Single-DP Only",
    "w/o Adjoint Guidance",
    "w/o Incremental Eval",
    "Classical FAB-DP",
)

# Module E: unified F_sw1_f45_p1 outer controllers
MOD_E_NN_METHODS = (
    "Hybrid-DP-LNS (UU)",
    "Random-LNS (No-Op3)",
    "Heuristic-ALNS (No-Op3)",
    "Adaptive-ALNS (Full)",
)
MOD_E_HYB_SPECS = (
    ("Hybrid-Spec-MLP", "hybrid_mlp", "hybrid_alns_mlp"),
    ("Hybrid-Spec-Static", "hybrid_static_gnn", "hybrid_alns_static"),
    ("Hybrid-Spec-GNN", "hybrid_dynamic_gnn", "hybrid_alns_gnn"),
)


def _host_meta() -> Dict[str, Any]:
    try:
        la = [round(float(x), 2) for x in os.getloadavg()]
    except Exception:
        la = []
    try:
        out = subprocess.check_output(["pgrep", "-fc", "ray::RLRunner"], text=True).strip()
        n_ray = int(out)
    except Exception:
        n_ray = -1
    return {"loadavg_1_5_15": la, "ray_rlrunner_procs": n_ray, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}


def _verify_frozen_cfg(path: str) -> None:
    d = json.load(open(path, encoding="utf-8"))
    assert d["name"] == FROZEN_NAME, f"Unexpected frozen name: {d['name']}"
    p = d["params"]
    for k in ("dp_warmstart_sweeps", "dp_warmstart_frac", "dp_warmstart_polish", "dp_warmstart_adaptive"):
        assert p[k] == FROZEN_KW[k], f"Frozen mismatch on {k}: {p[k]} != {FROZEN_KW[k]}"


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
        out.append(float(cur))
    return out


def _strict_cos(alog: List[Tuple[float, float]], wall_budget_s: float, fallback: float) -> float:
    within = [float(cl) for tl, cl in alog if float(tl) <= wall_budget_s + 1e-9]
    return float(max(within)) if within else float(fallback)


def _warmup(device: torch.device, hyb_m: Optional[torch.nn.Module] = None) -> None:
    _warmup_numba()
    w = generate_ma_ospv_instance(
        grid_h=16, grid_w=16, horizon=16, num_agents=2, heterogeneous=True,
        num_modes=2, drift_mode="vortex", drift_strength=2.0, effort_budget=2,
        sensor_gain=0.16, seed=999,
    )
    solve_fab_dp(w, max_iters=2, seed=0)
    solve_dyna_lns(w, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
                   op3_mode="disable", max_macro_steps=4, dp_warmstart_sweeps=1, dp_warmstart_frac=0.45,
                   dp_warmstart_polish=True, use_measured_dp_dt=True, seed=0)
    if hyb_m is not None:
        mode = "hybrid_alns_mlp" if isinstance(hyb_m, MLPLNSController) else "hybrid_alns_gnn"
        solve_dyna_lns(w, mode=mode, controller=hyb_m, device=device, max_macro_steps=3,
                       dp_warmstart_sweeps=1, dp_warmstart_frac=0.45, dp_warmstart_polish=True,
                       op3_mode="disable", hybrid_stag_trig=2, hybrid_cooldown=2, seed=0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def _load_hybrid_model(subdir: str, seed_idx: int, device: torch.device) -> torch.nn.Module:
    p = os.path.join(ROOT, "runs", "lns_branch", "hybrid_specialist", "checkpoints", subdir, f"seed_{seed_idx}.pt")
    m = MLPLNSController(hidden_dim=64).to(device) if subdir == "hybrid_mlp" else NeuralLNSController(hidden_dim=32, num_layers=4).to(device)
    m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
    m.eval()
    return m


def _extract_lns_telemetry(meta: Dict[str, Any], strict_c: float, rep: Any, ckpts: List[float], lg: List[Tuple[float, float]]) -> Dict[str, Any]:
    warm_c = float(meta.get("warmstart_cos", strict_c))
    init0_c = float(meta.get("warmstart_init0_cos", warm_c))
    op_mask = meta.get("op_masked_out_steps", {})
    return {
        "strict_cos": float(strict_c),
        "init0_cos": init0_c,
        "warm_cos": warm_c,
        "lns_gain_cos": float(strict_c - warm_c),
        "warmstart_s": float(meta.get("warmstart_s", 0.0)),
        "dp_passes_completed": int(meta.get("warmstart_dp_passes", 0)),
        "dp_sweeps_completed": int(meta.get("warmstart_sweeps_completed", 0)),
        "dp_accepted": int(meta.get("warmstart_dp_accepted", 0)),
        "dp_discarded_deadline": int(meta.get("warmstart_dp_discarded_deadline", 0)),
        "dp_discarded_nonimp": int(meta.get("warmstart_dp_discarded_nonimp", 0)),
        "dp_gain_cos": float(meta.get("warmstart_dp_gain_cos", 0.0)),
        "polish_calls": int(meta.get("warmstart_polish_calls", 0)),
        "polish_accepted": int(meta.get("warmstart_polish_accepted", 0)),
        "polish_gain_cos": float(meta.get("warmstart_polish_gain_cos", 0.0)),
        "est_dt_per_dp_init": float(meta.get("est_dt_per_dp_init", 0.0)),
        "macro_steps": int(meta.get("macro_steps", 0)),
        "op_counts": dict(meta.get("op_counts", {})),
        "op_masked_out_steps": dict(op_mask),
        "op_masked_total": int(sum(int(v) for v in op_mask.values())) if isinstance(op_mask, dict) else 0,
        "neural_calls": int(meta.get("neural_calls", 0)),
        "alns_calls": int(meta.get("alns_calls", 0)),
        "returned_s": float(meta.get("returned_s", 0.0)),
        "overrun_s": float(meta.get("budget_overrun_s", 0.0)),
        "feasible": bool(rep.feasible),
        "max_turn_deg": float(getattr(rep, "max_turn_deg", 0.0)),
        "anytime": _sample_anytime(lg, ckpts),
    }


def _paired_test(a: np.ndarray, b: np.ndarray, n_boot: int = 20000, seed: int = 2026) -> Dict[str, Any]:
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


def _holm(rows: List[Dict[str, Any]]) -> None:
    run_max = 0.0
    m = len(rows)
    for j, r in enumerate(sorted(rows, key=lambda x: x["raw_p"])):
        run_max = max(run_max, min(1.0, float(r["raw_p"]) * (m - j)))
        r["holm_p"] = float(run_max)


def _agg_inst(recs: List[Dict[str, Any]], key: str = "strict_cos", crop_level: bool = False) -> np.ndarray:
    by_i: Dict[int, List[float]] = {}
    for r in recs:
        by_i.setdefault(int(r["inst_idx"]), []).append(float(r[key]))
    if not crop_level:
        return np.array([float(np.mean(by_i[i])) for i in sorted(by_i)], dtype=np.float64)
    by_c2: Dict[int, Dict[int, List[float]]] = {}
    for r in recs:
        by_c2.setdefault(int(r["crop_idx"]), {}).setdefault(int(r["inst_idx"]), []).append(float(r[key]))
    return np.array(
        [float(np.mean([np.mean(v) for v in by_c2[c].values()])) for c in sorted(by_c2)],
        dtype=np.float64,
    )


def _agg_anytime(recs: List[Dict[str, Any]]) -> List[float]:
    arr = np.array([r["anytime"] for r in recs if r.get("anytime")], dtype=np.float64)
    return [float(x) for x in arr.mean(axis=0)] if len(arr) else []


def _p95_ovr_ms(recs: List[Dict[str, Any]]) -> float:
    return float(np.percentile([r["overrun_s"] * 1000.0 for r in recs], 95)) if recs else 0.0


def _feas_pct(recs: List[Dict[str, Any]]) -> float:
    return float(100.0 * sum(1 for r in recs if r["feasible"]) / len(recs)) if recs else 0.0


# ---------------------------------------------------------------------------
# Module A: Dev-set 2x2 factorial + sensitivity + 086d3e0 attribution
# ---------------------------------------------------------------------------
def run_mod_a(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup(torch.device("cpu"))
    suites = build_dev_suites(smoke=bool(args.smoke))
    target = args.suites.split(",") if args.suites else list(DEV_SUITE_NAMES)
    reps = 1 if args.smoke else int(args.reps)
    rng = np.random.default_rng(20261222)
    cfgs = MOD_A_CFGS if not args.smoke else [MOD_A_CFGS[0], MOD_A_CFGS[1], MOD_A_CFGS[6]]

    for sname in target:
        out_p = os.path.join(args.out_dir, f"modA_{sname}.json")
        if os.path.exists(out_p) and not args.overwrite:
            print(f"[Skip] {out_p}", flush=True)
            continue
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        ckpts = [b_s * f for f in ANYTIME_FRACS]
        t0 = time.perf_counter()
        recs: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm, _ in cfgs}
        for idx, inst in enumerate(cfg["instances"]):
            for rep in range(reps):
                sd = 5000 + 1000 * rep + idx
                order = list(cfgs)
                rng.shuffle(order)
                for nm, kw in order:
                    lg: List[Tuple[float, float]] = []
                    p, _, meta = solve_dyna_lns(
                        inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
                        temp_sel="uniform", op3_mode="disable", tol_max=0.0,
                        wall_budget_s=b_s, seed=sd, anytime_log=lg, **kw,
                    )
                    rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                    sc = _strict_cos(lg, b_s, float(meta.get("cos_at_budget", p.cos)))
                    row = _extract_lns_telemetry(meta, sc, rep_f, ckpts, lg)
                    row.update({"inst_idx": idx, "rep": rep, "seed": sd})
                    recs[nm].append(row)
        payload = {
            "module": "A", "suite": sname, "wall_budget_s": b_s, "reps": reps,
            "n_instances": len(cfg["instances"]), "elapsed_s": time.perf_counter() - t0,
            "host": _host_meta(), "records": recs,
        }
        json.dump(payload, open(out_p, "w", encoding="utf-8"))
        print(f"[ModA] {sname} done in {payload['elapsed_s']:.1f}s -> {out_p}", flush=True)


# ---------------------------------------------------------------------------
# Module B: 5 Core Component Ablations under frozen F_sw1_f45_p1
# ---------------------------------------------------------------------------
def run_mod_b(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup(torch.device("cpu"))
    suites = build_eval_suites(smoke=bool(args.smoke))
    target = args.suites.split(",") if args.suites else list(CORE_ABL_SUITES)
    reps = 1 if args.smoke else int(args.reps)
    rng = np.random.default_rng(20261223)

    for sname in target:
        out_p = os.path.join(args.out_dir, f"modB_{sname}.json")
        if os.path.exists(out_p) and not args.overwrite:
            print(f"[Skip] {out_p}", flush=True)
            continue
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        is_real = bool(cfg["is_real"])
        ckpts = [b_s * f for f in ANYTIME_FRACS]
        t0 = time.perf_counter()
        recs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in CORE_ABL_SPECS}

        for idx, inst in enumerate(cfg["instances"]):
            crop_idx = int(inst.metadata.get("crop_idx", -1)) if is_real else -1
            for rep in range(reps):
                sd = 5000 + 1000 * rep + idx
                order = list(CORE_ABL_SPECS)
                rng.shuffle(order)
                for mname in order:
                    lg: List[Tuple[float, float]] = []
                    if mname == "Classical FAB-DP":
                        ts = time.perf_counter()
                        p, _ = solve_fab_dp(inst, max_iters=10, seed=sd, wall_budget_s=b_s, anytime_log=lg)
                        dt = time.perf_counter() - ts
                        rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                        sc = _strict_cos(lg, b_s, float(p.cos))
                        row = {
                            "strict_cos": sc, "init0_cos": sc, "warm_cos": sc, "lns_gain_cos": 0.0,
                            "macro_steps": 0, "returned_s": dt, "overrun_s": max(0.0, dt - b_s),
                            "feasible": bool(rep_f.feasible), "max_turn_deg": float(getattr(rep_f, "max_turn_deg", 0.0)),
                            "anytime": _sample_anytime(lg, ckpts), "inst_idx": idx, "crop_idx": crop_idx, "rep": rep, "seed": sd,
                        }
                    else:
                        kw: Dict[str, Any] = dict(
                            mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
                            temp_sel="uniform", op3_mode="disable", wall_budget_s=b_s,
                            tol_max=0.0, seed=sd, anytime_log=lg,
                            use_adjoint_q=True, use_incremental_eval=True, **FROZEN_KW,
                        )
                        if mname == "Full DyNA-LNS":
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
                        p, _, meta = solve_dyna_lns(inst, **kw)
                        rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                        err = abs(evaluate_cos(inst, p.paths, p.efforts) - float(p.cos))
                        assert err < 1e-9, f"{mname} true_cos mismatch: {err}"
                        sc = _strict_cos(lg, b_s, float(meta.get("cos_at_budget", p.cos)))
                        row = _extract_lns_telemetry(meta, sc, rep_f, ckpts, lg)
                        row.update({"inst_idx": idx, "crop_idx": crop_idx, "rep": rep, "seed": sd})
                    recs[mname].append(row)

        payload = {
            "module": "B", "suite": sname, "wall_budget_s": b_s, "is_real": is_real,
            "reps": reps, "n_instances": len(cfg["instances"]),
            "elapsed_s": time.perf_counter() - t0, "host": _host_meta(), "records": recs,
        }
        json.dump(payload, open(out_p, "w", encoding="utf-8"))
        print(f"[ModB] {sname} done in {payload['elapsed_s']:.1f}s -> {out_p}", flush=True)


# ---------------------------------------------------------------------------
# Module C: 6 Real-DEM Terrain-Aware vs Flat-Terrain Sensor Comparisons
# ---------------------------------------------------------------------------
def run_mod_c(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, "modC_terrain.json")
    if os.path.exists(out_p) and not args.overwrite:
        print(f"[Skip] {out_p}", flush=True)
        return
    _warmup(torch.device("cpu"))
    reps = 1 if args.smoke else int(args.reps)
    out: Dict[str, Any] = {"module": "C", "reps": reps, "host": _host_meta(), "suites": {}}
    for grp in ("Real-A", "Real-B", "Real-C"):
        pairs = build_real_dem_suite(grp)
        if args.smoke:
            pairs = pairs[:1]
        for bud in (2.0, 4.0):
            sname = f"{grp}_{int(bud)}s"
            t0 = time.perf_counter()
            rows = []
            for idx, (real_inst, blind_inst) in enumerate(pairs):
                crop_idx = int(real_inst.metadata["crop_idx"])
                scen_idx = int(real_inst.metadata["scenario_idx"])
                for rep in range(reps):
                    sd = 5000 + 1000 * rep + idx
                    p_hyb_dem, _, _ = solve_dyna_lns(
                        real_inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
                        temp_sel="uniform", op3_mode="disable", tol_max=0.0,
                        wall_budget_s=bud, seed=sd, **FROZEN_KW,
                    )
                    p_hyb_flt, _, _ = solve_dyna_lns(
                        blind_inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
                        temp_sel="uniform", op3_mode="disable", tol_max=0.0,
                        wall_budget_s=bud, seed=sd, **FROZEN_KW,
                    )
                    ev_h = evaluate_plan_under_true_los(real_inst, blind_inst, p_hyb_flt)

                    p_fb_dem, _ = solve_fab_dp(real_inst, max_iters=10, seed=sd, wall_budget_s=bud)
                    p_fb_flt, _ = solve_fab_dp(blind_inst, max_iters=10, seed=sd, wall_budget_s=bud)
                    ev_f = evaluate_plan_under_true_los(real_inst, blind_inst, p_fb_flt)

                    rows.append({
                        "inst_idx": idx, "crop_idx": crop_idx, "scenario_idx": scen_idx, "rep": rep, "seed": sd,
                        "hyb_dem_cos": float(p_hyb_dem.cos),
                        "hyb_blind_raw_cos": float(ev_h["cos_blind_raw"]),
                        "hyb_blind_reopt_cos": float(ev_h["cos_blind_path_only"]),
                        "hyb_wasted_eff_pct": float(ev_h["wasted_effort_pct"]),
                        "hyb_dem_feas": bool(check_plan_feasibility(real_inst, p_hyb_dem, check_efforts=True).feasible),
                        "fab_dem_cos": float(p_fb_dem.cos),
                        "fab_blind_raw_cos": float(ev_f["cos_blind_raw"]),
                        "fab_blind_reopt_cos": float(ev_f["cos_blind_path_only"]),
                        "fab_wasted_eff_pct": float(ev_f["wasted_effort_pct"]),
                        "fab_dem_feas": bool(check_plan_feasibility(real_inst, p_fb_dem, check_efforts=True).feasible),
                    })
            out["suites"][sname] = rows
            print(f"[ModC] {sname} done in {time.perf_counter()-t0:.1f}s ({len(rows)} rows)", flush=True)
    json.dump(out, open(out_p, "w", encoding="utf-8"), indent=2)
    print(f"[ModC] saved {out_p}", flush=True)


# ---------------------------------------------------------------------------
# Module D: Small-Scale MILP Quality Verification (15/15 certified bounds)
# ---------------------------------------------------------------------------
def run_mod_d(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, "modD_milp.json")
    if os.path.exists(out_p) and not args.overwrite:
        print(f"[Skip] {out_p}", flush=True)
        return
    _warmup(torch.device("cpu"))
    bounds = json.load(open(os.path.join(ROOT, "runs", "paper_final", "stage3", "milp_verified_bounds.json"), encoding="utf-8"))
    reps = 1 if args.smoke else int(args.reps)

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
    out: Dict[str, Any] = {"module": "D", "reps": reps, "host": _host_meta(), "tables": {}}
    for tname, insts in (("Table1A_MILP_5x5_K1_T5_Q2", milp_s), ("Table1B_MILP_5x5_K2_T4_Q1", milp_m)):
        tb = bounds["tables"][tname]
        b_insts = tb["instances"]
        if args.smoke:
            insts = insts[:2]
            b_insts = b_insts[:2]
        opt_cos = [float(r["cos"]) for r in b_insts]
        dual_cos = [float(r["dual_bound_cos"]) for r in b_insts]
        is_opt = [bool(r["optimal"]) for r in b_insts]
        m_out: Dict[str, Any] = {}
        for mname in ("Hybrid-DP-LNS", "Original UU", "Classical FAB-DP"):
            per_inst, per_t, feas_l = [], [], []
            for idx, inst in enumerate(insts):
                rs, rt = [], []
                for rep in range(reps):
                    sd = 5000 + 1000 * rep + idx
                    ts = time.perf_counter()
                    if mname == "Classical FAB-DP":
                        p, _ = solve_fab_dp(inst, max_iters=12, seed=sd)
                    elif mname == "Original UU":
                        p, _, _ = solve_dyna_lns(
                            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
                            temp_sel="uniform", max_macro_steps=32, op3_mode="disable", seed=sd, **ORIG_UU_KW,
                        )
                    else:
                        p, _, _ = solve_dyna_lns(
                            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
                            temp_sel="uniform", max_macro_steps=32, op3_mode="disable", seed=sd, **FROZEN_KW,
                        )
                    dt = time.perf_counter() - ts
                    rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                    rs.append(float(p.cos))
                    rt.append(dt)
                    feas_l.append(bool(rep_f.feasible))
                per_inst.append(float(np.mean(rs)))
                per_t.append(float(np.mean(rt)))
            opt_gaps = [100.0 * (o - s) / max(o, 1e-12) for o, s, fl in zip(opt_cos, per_inst, is_opt) if fl]
            dual_gaps = [100.0 * (d - s) / max(d, 1e-12) for d, s in zip(dual_cos, per_inst)]
            m_out[mname] = {
                "cos_mean": float(np.mean(per_inst)),
                "cos_std": float(np.std(per_inst, ddof=0)),
                "time_s": float(np.mean(per_t)),
                "feasible_pct": float(100.0 * sum(feas_l) / len(feas_l)),
                "n_proven_opt_used": int(len(opt_gaps)),
                "opt_gap_mean_pct": float(np.mean(opt_gaps)) if opt_gaps else None,
                "opt_gap_max_pct": float(np.max(opt_gaps)) if opt_gaps else None,
                "n_exact_opt": int(sum(1 for g in opt_gaps if g <= 1e-6)),
                "dual_gap_mean_pct": float(np.mean(dual_gaps)),
                "dual_gap_max_pct": float(np.max(dual_gaps)),
                "per_inst_scores": per_inst,
            }
        out["tables"][tname] = {
            "n_instances": len(insts),
            "n_proven_optimal": int(sum(is_opt)),
            "milp_mean_cos": float(np.mean(opt_cos)),
            "milp_mean_dual": float(np.mean(dual_cos)),
            "opt_cos": opt_cos,
            "dual_cos": dual_cos,
            "methods": m_out,
        }
        print(f"[ModD] {tname} done", flush=True)
    json.dump(out, open(out_p, "w", encoding="utf-8"), indent=2)
    print(f"[ModD] saved {out_p}", flush=True)


# ---------------------------------------------------------------------------
# Module E (non-neural): Unified F_sw1_f45_p1 outer controllers on 13 suites
# ---------------------------------------------------------------------------
def run_mod_e_nn(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup(torch.device("cpu"))
    suites = build_eval_suites(smoke=bool(args.smoke))
    target = args.suites.split(",") if args.suites else list(ALL_SUITES_13)
    reps = 1 if args.smoke else int(args.reps)
    rng = np.random.default_rng(20261224)

    for sname in target:
        out_p = os.path.join(args.out_dir, f"modE_nn_{sname}.json")
        if os.path.exists(out_p) and not args.overwrite:
            print(f"[Skip] {out_p}", flush=True)
            continue
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        is_real = bool(cfg["is_real"])
        ckpts = [b_s * f for f in ANYTIME_FRACS]
        t0 = time.perf_counter()
        recs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MOD_E_NN_METHODS}

        for idx, inst in enumerate(cfg["instances"]):
            crop_idx = int(inst.metadata.get("crop_idx", -1)) if is_real else -1
            for rep in range(reps):
                sd = 5000 + 1000 * rep + idx
                order = list(MOD_E_NN_METHODS)
                rng.shuffle(order)
                for mname in order:
                    lg: List[Tuple[float, float]] = []
                    if mname == "Hybrid-DP-LNS (UU)":
                        p, _, meta = solve_dyna_lns(
                            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform",
                            temp_sel="uniform", op3_mode="disable", tol_max=0.0,
                            wall_budget_s=b_s, seed=sd, anytime_log=lg, **FROZEN_KW,
                        )
                    elif mname == "Random-LNS (No-Op3)":
                        p, _, meta = solve_dyna_lns(
                            inst, mode="random_lns", op3_mode="disable", tol_max=0.0,
                            wall_budget_s=b_s, seed=sd, anytime_log=lg, **FROZEN_KW,
                        )
                    elif mname == "Heuristic-ALNS (No-Op3)":
                        p, _, meta = solve_dyna_lns(
                            inst, mode="heuristic_alns", op3_mode="disable", tol_max=0.0,
                            wall_budget_s=b_s, seed=sd, anytime_log=lg, **FROZEN_KW,
                        )
                    elif mname == "Adaptive-ALNS (Full)":
                        p, _, meta = solve_dyna_lns(
                            inst, mode="adaptive_alns", op3_mode="allow", tol_max=0.0,
                            wall_budget_s=b_s, seed=sd, anytime_log=lg, **FROZEN_KW,
                        )
                    else:
                        raise ValueError(mname)
                    rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                    sc = _strict_cos(lg, b_s, float(meta.get("cos_at_budget", p.cos)))
                    row = _extract_lns_telemetry(meta, sc, rep_f, ckpts, lg)
                    row.update({"inst_idx": idx, "crop_idx": crop_idx, "rep": rep, "seed": sd})
                    recs[mname].append(row)

        payload = {
            "module": "E_nn", "suite": sname, "wall_budget_s": b_s, "is_real": is_real,
            "reps": reps, "n_instances": len(cfg["instances"]),
            "elapsed_s": time.perf_counter() - t0, "host": _host_meta(), "records": recs,
        }
        json.dump(payload, open(out_p, "w", encoding="utf-8"))
        print(f"[ModE-NN] {sname} done in {payload['elapsed_s']:.1f}s -> {out_p}", flush=True)


# ---------------------------------------------------------------------------
# Module E (neural transfer): Frozen Hybrid-Spec-* under F_sw1_f45_p1
# ---------------------------------------------------------------------------
def run_mod_e_hyb(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    gpu = int(args.gpu)
    assert gpu != 1, "HARD POLICY VIOLATION: NEVER touch GPU 1!"
    s_idx = int(args.seed_idx)
    out_p = os.path.join(args.out_dir, f"modE_hyb_s{s_idx}.json")
    if os.path.exists(out_p) and not args.overwrite:
        print(f"[Skip] {out_p}", flush=True)
        return
    device = torch.device(f"cuda:{gpu}" if (gpu >= 0 and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    ctrls = {m: _load_hybrid_model(sd, s_idx, device) for m, sd, _ in MOD_E_HYB_SPECS}
    _warmup(device, hyb_m=ctrls["Hybrid-Spec-GNN"])

    suites = build_eval_suites(smoke=bool(args.smoke))
    rng = np.random.default_rng(20261225 + s_idx)
    out: Dict[str, Any] = {
        "module": "E_hyb", "seed_idx": s_idx, "train_seed": TRAIN_SEEDS[s_idx],
        "gpu": gpu, "distribution_shift": "Trained with 1sw/15%/noPol; evaluated frozen under 1sw/45%/polish=True",
        "host": _host_meta(), "suites": {},
    }
    for sname in ALL_SUITES_13:
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        is_real = bool(cfg["is_real"])
        ckpts = [b_s * f for f in ANYTIME_FRACS]
        t0 = time.perf_counter()
        recs: Dict[str, List[Dict[str, Any]]] = {m: [] for m, _, _ in MOD_E_HYB_SPECS}
        for idx, inst in enumerate(cfg["instances"]):
            crop_idx = int(inst.metadata.get("crop_idx", -1)) if is_real else -1
            sd = 5000 + idx
            order = list(MOD_E_HYB_SPECS)
            rng.shuffle(order)
            for mname, _, mode in order:
                lg: List[Tuple[float, float]] = []
                p, _, meta = solve_dyna_lns(
                    inst, mode=mode, controller=ctrls[mname], device=device,
                    wall_budget_s=b_s, tol_max=0.0, op3_mode="disable",
                    hybrid_stag_trig=2, hybrid_cooldown=2, seed=sd, anytime_log=lg,
                    **FROZEN_KW,
                )
                rep_f = check_plan_feasibility(inst, p, check_efforts=True)
                sc = _strict_cos(lg, b_s, float(meta.get("cos_at_budget", p.cos)))
                row = _extract_lns_telemetry(meta, sc, rep_f, ckpts, lg)
                row.update({"inst_idx": idx, "crop_idx": crop_idx, "rep": 0, "seed": sd, "train_seed": TRAIN_SEEDS[s_idx]})
                recs[mname].append(row)
        out["suites"][sname] = recs
        print(f"[ModE-Hyb s={s_idx} g={gpu}] {sname} done in {time.perf_counter()-t0:.1f}s", flush=True)
    json.dump(out, open(out_p, "w", encoding="utf-8"))
    print(f"[ModE-Hyb] saved {out_p}", flush=True)


# ---------------------------------------------------------------------------
# Summarize all Stage-2 results + same-batch Stage-1 corrections
# ---------------------------------------------------------------------------
def summarize(args: argparse.Namespace) -> None:
    d = args.out_dir
    md: List[str] = []
    summary: Dict[str, Any] = {"frozen_cfg": FROZEN_NAME, "frozen_kw": FROZEN_KW, "host_at_summary": _host_meta()}

    md.append("# Hybrid-DP-LNS (`F_sw1_f45_p1`) Stage-2 Validation Report")
    md.append("")
    md.append(f"- **Frozen Config**: `{FROZEN_NAME}` = `{json.dumps(FROZEN_KW)}` (no test-set tuning)")
    md.append("- **Isolation**: Remote `/home/cy/dyna_search_hybrid_dp` (`feat/hybrid-dp-warmstart`) only; local, `main`, `feat/neural-lns-controller`, `paper_eswa/`, `runs/paper_final/`, and GPU 1 untouched.")
    md.append("- **Distribution Shift Note**: Neural weights (`Hybrid-Spec-MLP/Static/GNN`, 4 train seeds `{101,202,303,404}`) were trained under `1sw/15%/noPol` and evaluated here as **frozen-policy transfer controls** under `1sw/45%/polish=True` (no retraining).")
    md.append("")

    # Stage-1 exact same-batch corrections
    s1_dir = os.path.join(ROOT, "runs", "hybrid_dp_warmstart", "final_eval")
    s1_corr: Dict[str, Any] = {}
    if os.path.exists(os.path.join(s1_dir, "final_summary.json")):
        s1 = json.load(open(os.path.join(s1_dir, "final_summary.json"), encoding="utf-8"))
        z_uu = s1["suites"]["ZeroShot_100x100_8s"]["methods"]["Original UU"]["mean"]
        z_fab = s1["suites"]["ZeroShot_100x100_8s"]["methods"]["Classical FAB-DP"]["mean"]
        z_hyb = s1["suites"]["ZeroShot_100x100_8s"]["methods"]["Hybrid-DP-LNS"]["mean"]
        fr_row = s1["suites"]["Fresh_100x100_8s"]["hybrid_vs"]["Classical FAB-DP"]
        s1_corr = {
            "ZeroShot_100x100_8s_same_batch_uu_minus_fab_bp": (z_uu - z_fab) * 1e4,
            "ZeroShot_100x100_8s_same_batch_hyb_minus_fab_bp": (z_hyb - z_fab) * 1e4,
            "Fresh_100x100_8s_hyb_minus_fab_bp": fr_row["delta_bp"],
            "Fresh_100x100_8s_raw_p": fr_row["raw_p"],
            "Fresh_100x100_8s_holm_p": fr_row["holm_p"],
        }
        md.append("## 0. Stage-1 Same-Batch Reporting Corrections")
        md.append("")
        md.append(f"- `ZeroShot_100x100_8s` same-batch `Original UU − Classical FAB-DP` = **`{s1_corr['ZeroShot_100x100_8s_same_batch_uu_minus_fab_bp']:+.2f} bp`** (replaces cross-batch `−81.1 bp`; `Hybrid-DP-LNS − Classical FAB-DP` = `{s1_corr['ZeroShot_100x100_8s_same_batch_hyb_minus_fab_bp']:+.2f} bp`).")
        md.append(f"- `Fresh_100x100_8s` `Hybrid-DP-LNS − Classical FAB-DP` = **`{s1_corr['Fresh_100x100_8s_hyb_minus_fab_bp']:+.2f} bp`** (**raw `p = {s1_corr['Fresh_100x100_8s_raw_p']:.4f}`**, **Holm-`p = {s1_corr['Fresh_100x100_8s_holm_p']:.4f}`**).")
        md.append("")
    summary["stage1_corrections"] = s1_corr

    # Module A
    modA_files = [os.path.join(d, f"modA_{s}.json") for s in DEV_SUITE_NAMES if os.path.exists(os.path.join(d, f"modA_{s}.json"))]
    if modA_files:
        md.append("## 1. Module A — Fairness & Mechanism Verification (Dev Sets, R=3, Block-Randomized)")
        md.append("")
        modA_sum: Dict[str, Any] = {}
        for fp in modA_files:
            dat = json.load(open(fp, encoding="utf-8"))
            sn = dat["suite"]
            recs = dat["records"]
            host = dat.get("host", {})
            md.append(f"### {sn} (`B={dat['wall_budget_s']}s`, `n={dat['n_instances']}`, `R={dat['reps']}`, load=`{host.get('loadavg_1_5_15')}`, ray=`{host.get('ray_rlrunner_procs')}`)")
            md.append("")
            md.append("| Config | Strict COS | init0 | warm | LNS gain | DP comp | DP acc | DP dl-drop | DP ni-drop | Pol acc/calls | Pol gain (bp) | Steps | MaskOut | P95 ovr (ms) | Feas% |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            st_s: Dict[str, Any] = {"methods": {}, "contrasts": {}}
            arrs: Dict[str, np.ndarray] = {}
            for nm in recs:
                rr = recs[nm]
                arrs[nm] = _agg_inst(rr, "strict_cos")
                m_row = {
                    "cos": float(np.mean(arrs[nm])),
                    "init0": float(np.mean(_agg_inst(rr, "init0_cos"))),
                    "warm": float(np.mean(_agg_inst(rr, "warm_cos"))),
                    "lns_gain_bp": float(np.mean(_agg_inst(rr, "lns_gain_cos")) * 1e4),
                    "dp_comp": float(np.mean([r["dp_passes_completed"] for r in rr])),
                    "dp_acc": float(np.mean([r["dp_accepted"] for r in rr])),
                    "dp_dl": float(np.mean([r["dp_discarded_deadline"] for r in rr])),
                    "dp_ni": float(np.mean([r["dp_discarded_nonimp"] for r in rr])),
                    "pol_calls": float(np.mean([r["polish_calls"] for r in rr])),
                    "pol_acc": float(np.mean([r["polish_accepted"] for r in rr])),
                    "pol_gain_bp": float(np.mean([r["polish_gain_cos"] for r in rr]) * 1e4),
                    "steps": float(np.mean([r["macro_steps"] for r in rr])),
                    "masked": float(np.mean([r["op_masked_total"] for r in rr])),
                    "est_dt_init": float(np.mean([r["est_dt_per_dp_init"] for r in rr])),
                    "p95_ovr_ms": _p95_ovr_ms(rr),
                    "feas_pct": _feas_pct(rr),
                }
                st_s["methods"][nm] = m_row
                md.append(
                    f"| `{nm}` | {m_row['cos']:.5f} | {m_row['init0']:.5f} | {m_row['warm']:.5f} | "
                    f"{m_row['lns_gain_bp']:+.1f}bp | {m_row['dp_comp']:.2f} | {m_row['dp_acc']:.2f} | "
                    f"{m_row['dp_dl']:.2f} | {m_row['dp_ni']:.2f} | {m_row['pol_acc']:.2f}/{m_row['pol_calls']:.2f} | "
                    f"{m_row['pol_gain_bp']:+.1f} | {m_row['steps']:.1f} | {m_row['masked']:.1f} | "
                    f"{m_row['p95_ovr_ms']:.1f} | {m_row['feas_pct']:.1f}% |"
                )
            # Paired factor decomposition
            ct_defs = []
            if "f15_p0_meas" in arrs and "f15_p0_naive" in arrs:
                ct_defs.append(("Masking (f15_p0_meas - f15_p0_naive)", arrs["f15_p0_meas"], arrs["f15_p0_naive"]))
            if all(k in arrs for k in ("f15_p0_meas", "f15_p1_meas", "f45_p0_meas", "f45_p1_meas")):
                bud_main_a = 0.5 * (arrs["f45_p0_meas"] + arrs["f45_p1_meas"])
                bud_main_b = 0.5 * (arrs["f15_p0_meas"] + arrs["f15_p1_meas"])
                pol_main_a = 0.5 * (arrs["f15_p1_meas"] + arrs["f45_p1_meas"])
                pol_main_b = 0.5 * (arrs["f15_p0_meas"] + arrs["f45_p0_meas"])
                inter_a = arrs["f45_p1_meas"] - arrs["f45_p0_meas"]
                inter_b = arrs["f15_p1_meas"] - arrs["f15_p0_meas"]
                ct_defs.extend([
                    ("Budget main (f45 - f15)", bud_main_a, bud_main_b),
                    ("Polish main (p1 - p0)", pol_main_a, pol_main_b),
                    ("Interaction (f45_pol - f15_pol)", inter_a, inter_b),
                    ("Total (f45_p1 - f15_p0_naive)", arrs["f45_p1_meas"], arrs["f15_p0_naive"]),
                    ("Total vs meas (f45_p1 - f15_p0_meas)", arrs["f45_p1_meas"], arrs["f15_p0_meas"]),
                ])
            if ct_defs:
                c_rows = []
                for label, a, b in ct_defs:
                    r = _paired_test(a, b)
                    r["contrast"] = label
                    c_rows.append(r)
                _holm(c_rows)
                md.append("")
                md.append("| Contrast | Mean Δ (bp) | 95% CI (bp) | d_z | W/T/L | raw p | Holm p |")
                md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
                for r in c_rows:
                    st_s["contrasts"][r["contrast"]] = r
                    md.append(f"| {r['contrast']} | {r['delta_bp']:+.2f} | [{r['lo_bp']:+.2f}, {r['hi_bp']:+.2f}] | {r['cohen_dz']:+.2f} | {r['W']}/{r['T']}/{r['L']} | {r['raw_p']:.4g} | {r['holm_p']:.4g} |")
            md.append("")
            modA_sum[sn] = st_s
        summary["module_A"] = modA_sum

    # Module B
    modB_files = [os.path.join(d, f"modB_{s}.json") for s in CORE_ABL_SUITES if os.path.exists(os.path.join(d, f"modB_{s}.json"))]
    if modB_files:
        md.append("## 2. Module B — Core Component Ablations under Frozen `F_sw1_f45_p1` (R=3)")
        md.append("")
        md.append("*Real-DEM primary inference: crop-level (`n=5`); instance-level (`n=15`) reported in JSON / parentheses.*")
        md.append("")
        modB_sum: Dict[str, Any] = {}
        for fp in modB_files:
            dat = json.load(open(fp, encoding="utf-8"))
            sn = dat["suite"]
            is_real = bool(dat["is_real"])
            recs = dat["records"]
            full_arr = _agg_inst(recs["Full DyNA-LNS"], "strict_cos", crop_level=is_real)
            full_inst = _agg_inst(recs["Full DyNA-LNS"], "strict_cos", crop_level=False)
            c_rows = []
            c_inst = {}
            for m in CORE_ABL_SPECS:
                if m == "Full DyNA-LNS":
                    continue
                m_arr = _agg_inst(recs[m], "strict_cos", crop_level=is_real)
                r = _paired_test(m_arr, full_arr)
                r["variant"] = m
                c_rows.append(r)
                if is_real:
                    c_inst[m] = _paired_test(_agg_inst(recs[m], "strict_cos", False), full_inst)
            _holm(c_rows)
            by_m = {r["variant"]: r for r in c_rows}
            unit_lbl = "n=5 crops (supp. n=15)" if is_real else f"n={len(full_arr)}"
            md.append(f"### {sn} (`{unit_lbl}`)")
            md.append("")
            md.append("| Variant | COS | Δ vs Full (bp) | 95% CI | d_z | W/T/L | raw p | Holm p | Steps | P95 ovr (ms) | Feas% |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            st_b: Dict[str, Any] = {"methods": {}, "vs_full": by_m, "vs_full_inst_supp": c_inst}
            for m in CORE_ABL_SPECS:
                rr = recs[m]
                mc = float(np.mean(_agg_inst(rr, "strict_cos", crop_level=False)))
                st_b["methods"][m] = {"cos": mc, "steps": float(np.mean([x["macro_steps"] for x in rr])), "p95_ovr_ms": _p95_ovr_ms(rr), "feas_pct": _feas_pct(rr)}
                if m == "Full DyNA-LNS":
                    md.append(f"| **{m}** | **{mc:.5f}** | — | — | — | — | — | — | {st_b['methods'][m]['steps']:.1f} | {st_b['methods'][m]['p95_ovr_ms']:.1f} | {st_b['methods'][m]['feas_pct']:.1f}% |")
                else:
                    r = by_m[m]
                    md.append(f"| {m} | {mc:.5f} | {r['delta_bp']:+.2f} | [{r['lo_bp']:+.2f}, {r['hi_bp']:+.2f}] | {r['cohen_dz']:+.2f} | {r['W']}/{r['T']}/{r['L']} | {r['raw_p']:.4g} | {r['holm_p']:.4g} | {st_b['methods'][m]['steps']:.1f} | {st_b['methods'][m]['p95_ovr_ms']:.1f} | {st_b['methods'][m]['feas_pct']:.1f}% |")
            md.append("")
            modB_sum[sn] = st_b
        summary["module_B"] = modB_sum

    # Module C
    modC_p = os.path.join(d, "modC_terrain.json")
    if os.path.exists(modC_p):
        dat = json.load(open(modC_p, encoding="utf-8"))
        md.append("## 3. Module C — Real-DEM Terrain-Aware vs Flat-Terrain Counterfactual (Frozen `F_sw1_f45_p1`, R=3)")
        md.append("")
        md.append("*Primary inference: `n=5` crops; instance-level `n=15` in JSON.*")
        md.append("")
        md.append("| Suite | Hybrid DEM | Hybrid Flat-Raw | Δ (bp) | p (crop n=5) | Hybrid Reopt | Wasted% | FAB DEM | FAB Flat-Raw | Δ (bp) | p (crop n=5) | Wasted% |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        modC_sum: Dict[str, Any] = {}
        for sn, rows in dat["suites"].items():
            hyb_d = _agg_inst(rows, "hyb_dem_cos", True)
            hyb_r = _agg_inst(rows, "hyb_blind_raw_cos", True)
            hyb_ro = _agg_inst(rows, "hyb_blind_reopt_cos", True)
            hyb_w = float(np.mean([r["hyb_wasted_eff_pct"] for r in rows]))
            fab_d = _agg_inst(rows, "fab_dem_cos", True)
            fab_r = _agg_inst(rows, "fab_blind_raw_cos", True)
            fab_w = float(np.mean([r["fab_wasted_eff_pct"] for r in rows]))
            th = _paired_test(hyb_d, hyb_r)
            tf = _paired_test(fab_d, fab_r)
            th_i = _paired_test(_agg_inst(rows, "hyb_dem_cos", False), _agg_inst(rows, "hyb_blind_raw_cos", False))
            tf_i = _paired_test(_agg_inst(rows, "fab_dem_cos", False), _agg_inst(rows, "fab_blind_raw_cos", False))
            modC_sum[sn] = {
                "hyb_dem": float(np.mean(hyb_d)), "hyb_raw": float(np.mean(hyb_r)),
                "hyb_reopt": float(np.mean(hyb_ro)), "hyb_wasted_pct": hyb_w,
                "hyb_test_crop": th, "hyb_test_inst_supp": th_i,
                "fab_dem": float(np.mean(fab_d)), "fab_raw": float(np.mean(fab_r)),
                "fab_wasted_pct": fab_w, "fab_test_crop": tf, "fab_test_inst_supp": tf_i,
            }
            md.append(f"| {sn} | {np.mean(hyb_d):.5f} | {np.mean(hyb_r):.5f} | {th['delta_bp']:+.1f} | {th['raw_p']:.4g} | {np.mean(hyb_ro):.5f} | {hyb_w:.1f}% | {np.mean(fab_d):.5f} | {np.mean(fab_r):.5f} | {tf['delta_bp']:+.1f} | {tf['raw_p']:.4g} | {fab_w:.1f}% |")
        md.append("")
        summary["module_C"] = modC_sum

    # Module D
    modD_p = os.path.join(d, "modD_milp.json")
    if os.path.exists(modD_p):
        dat = json.load(open(modD_p, encoding="utf-8"))
        md.append("## 4. Module D — Small-Scale MILP Verification (No Turn Limit, 15/15 Certified Bounds Reused)")
        md.append("")
        for tn, td in dat["tables"].items():
            md.append(f"### {tn} (`n={td['n_instances']}`, proven optimal=`{td['n_proven_optimal']}`, MILP opt=`{td['milp_mean_cos']:.6f}`, dual=`{td['milp_mean_dual']:.6f}`)")
            md.append("")
            md.append("| Method | Mean COS | Opt Gap Mean% | Opt Gap Max% | Exact Opt | Dual Gap Mean% | Dual Gap Max% | Time (s) | Feas% |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for m, mr in td["methods"].items():
                md.append(f"| {m} | {mr['cos_mean']:.6f} | {mr['opt_gap_mean_pct']:.4f}% | {mr['opt_gap_max_pct']:.4f}% | {mr['n_exact_opt']}/{mr['n_proven_opt_used']} | {mr['dual_gap_mean_pct']:.4f}% | {mr['dual_gap_max_pct']:.4f}% | {mr['time_s']:.4f} | {mr['feasible_pct']:.1f}% |")
            md.append("")
        summary["module_D"] = dat["tables"]

    # Module E
    modE_nn_files = [os.path.join(d, f"modE_nn_{s}.json") for s in ALL_SUITES_13 if os.path.exists(os.path.join(d, f"modE_nn_{s}.json"))]
    modE_hyb_files = sorted([os.path.join(d, f"modE_hyb_s{i}.json") for i in range(len(TRAIN_SEEDS)) if os.path.exists(os.path.join(d, f"modE_hyb_s{i}.json"))])
    if modE_nn_files:
        md.append("## 5. Module E — Unified `F_sw1_f45_p1` Outer Controllers (13 Suites; Neural = Frozen-Policy Transfer)")
        md.append("")
        hyb_data = [json.load(open(fp, encoding="utf-8")) for fp in modE_hyb_files]
        all_e_methods = list(MOD_E_NN_METHODS) + ([m for m, _, _ in MOD_E_HYB_SPECS] if hyb_data else [])
        md.append("| Suite | UU (`Hybrid`) | Random (No-Op3) | Heuristic (No-Op3) | Adaptive (Full) | Hyb-MLP* | Hyb-Static* | Hyb-GNN* | Friedman p | Best |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        modE_sum: Dict[str, Any] = {}
        win_vs_uu = {m: {"mean_wins": 0, "holm_sig_wins": 0, "holm_sig_losses": 0} for m in all_e_methods if m != "Hybrid-DP-LNS (UU)"}
        anytime_out: Dict[str, Any] = {}
        for fp in modE_nn_files:
            dat = json.load(open(fp, encoding="utf-8"))
            sn = dat["suite"]
            is_real = bool(dat["is_real"])
            recs_all: Dict[str, List[Dict[str, Any]]] = dict(dat["records"])
            for hd in hyb_data:
                if sn in hd["suites"]:
                    for m, _, _ in MOD_E_HYB_SPECS:
                        recs_all.setdefault(m, []).extend(hd["suites"][sn][m])
            arrs = {m: _agg_inst(recs_all[m], "strict_cos", crop_level=is_real) for m in all_e_methods if m in recs_all}
            arrs_i = {m: _agg_inst(recs_all[m], "strict_cos", crop_level=False) for m in all_e_methods if m in recs_all}
            means = {m: float(np.mean(arrs_i[m])) for m in arrs_i}
            best_m = max(means, key=means.get)
            fr_p = float(friedmanchisquare(*[arrs[m] for m in arrs]).pvalue) if (len(arrs) >= 3 and len(arrs["Hybrid-DP-LNS (UU)"]) >= 2) else 1.0
            uu_arr = arrs["Hybrid-DP-LNS (UU)"]
            uu_i = arrs_i["Hybrid-DP-LNS (UU)"]
            c_rows = []
            c_inst_supp = {}
            for m in arrs:
                if m == "Hybrid-DP-LNS (UU)":
                    continue
                r = _paired_test(arrs[m], uu_arr)
                r["method"] = m
                c_rows.append(r)
                if is_real:
                    c_inst_supp[m] = _paired_test(arrs_i[m], uu_i)
            _holm(c_rows)
            for r in c_rows:
                m = r["method"]
                if r["delta_bp"] > 0:
                    win_vs_uu[m]["mean_wins"] += 1
                    if r["holm_p"] < 0.05:
                        win_vs_uu[m]["holm_sig_wins"] += 1
                elif r["delta_bp"] < 0 and r["holm_p"] < 0.05:
                    win_vs_uu[m]["holm_sig_losses"] += 1
            anytime_out[sn] = {m: _agg_anytime(recs_all[m]) for m in arrs}
            modE_sum[sn] = {
                "is_real": is_real,
                "friedman_p": fr_p,
                "best": best_m,
                "methods": {
                    m: {
                        "cos_mean": means[m],
                        "steps": float(np.mean([x["macro_steps"] for x in recs_all[m]])),
                        "p95_ovr_ms": _p95_ovr_ms(recs_all[m]),
                        "feas_pct": _feas_pct(recs_all[m]),
                    }
                    for m in arrs
                },
                "vs_uu": {r["method"]: r for r in c_rows},
                "vs_uu_inst_supp": c_inst_supp,
            }
            def _fmt(m):
                return f"{means[m]:.5f}" if m in means else "—"
            md.append(
                f"| {sn} | {_fmt('Hybrid-DP-LNS (UU)')} | {_fmt('Random-LNS (No-Op3)')} | "
                f"{_fmt('Heuristic-ALNS (No-Op3)')} | {_fmt('Adaptive-ALNS (Full)')} | "
                f"{_fmt('Hybrid-Spec-MLP')} | {_fmt('Hybrid-Spec-Static')} | {_fmt('Hybrid-Spec-GNN')} | "
                f"{fr_p:.4g} | {best_m} |"
            )
        md.append("")
        md.append("*`*` Frozen-policy transfer (trained on `1sw/15%/noPol`, evaluated on `1sw/45%/polish=True`, 4 seeds averaged per instance).*")
        md.append("")
        md.append("### Module E Summary vs `Hybrid-DP-LNS (UU)` (across 13 suites; Real-DEM crop-level n=5 primary)")
        md.append("")
        md.append("| Controller | Mean Wins | Holm-sig Wins | Holm-sig Losses |")
        md.append("| :--- | :---: | :---: | :---: |")
        for m, wc in win_vs_uu.items():
            md.append(f"| {m} | {wc['mean_wins']}/{len(modE_nn_files)} | {wc['holm_sig_wins']}/{len(modE_nn_files)} | {wc['holm_sig_losses']}/{len(modE_nn_files)} |")
        md.append("")
        summary["module_E"] = modE_sum
        summary["module_E_wins_vs_uu"] = win_vs_uu
        summary["module_E_anytime_25pt"] = anytime_out

    mp = os.path.join(d, "stage2_report.md")
    jp = os.path.join(d, "stage2_summary.json")
    open(mp, "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(summary, open(jp, "w", encoding="utf-8"), indent=2)
    print(f"[Summarize] wrote {mp} and {jp}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True, choices=["A", "B", "C", "D", "E_nn", "E_hyb", "summarize"])
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "runs", "hybrid_dp_warmstart", "stage2"))
    ap.add_argument("--frozen_cfg", default=os.path.join(ROOT, "runs", "hybrid_dp_warmstart", "frozen_config.json"))
    ap.add_argument("--suites", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed_idx", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=-1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    _verify_frozen_cfg(args.frozen_cfg)
    if args.module == "A":
        run_mod_a(args)
    elif args.module == "B":
        run_mod_b(args)
    elif args.module == "C":
        run_mod_c(args)
    elif args.module == "D":
        run_mod_d(args)
    elif args.module == "E_nn":
        run_mod_e_nn(args)
    elif args.module == "E_hyb":
        run_mod_e_hyb(args)
    elif args.module == "summarize":
        summarize(args)


if __name__ == "__main__":
    main()
