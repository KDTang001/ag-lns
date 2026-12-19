"""Stagnation-Breaking Specialist Hybrid-PPO Retraining & Evaluation Suite.

Trains 3 specialist Hybrid-ALNS model families x 4 independent seeds ({101, 202, 303, 404})
using exact Semi-MDP option reward telescoping across ALNS cooldown steps with op3_mode="disable":
  - hybrid_mlp          (MLPLNSController, hidden_dim=64)
  - hybrid_static_gnn   (NeuralLNSController, hidden_dim=32, num_layers=4, H_0 cached)
  - hybrid_dynamic_gnn  (NeuralLNSController, hidden_dim=32, num_layers=4, dynamic H_m)

Evaluates across all 9 equal-wall-clock suites against:
  - Classical FAB-DP, Adaptive-ALNS (Full)
  - Strongest No-Op3 non-neural rivals: Adaptive (seg=8), Adaptive (seg=4), Heuristic, Random
  - Old pure-neural dynamic_gnn checkpoint run as Hybrid-Old-GNN (No-Op3) to isolate retraining!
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
from scipy.stats import friedmanchisquare
import torch

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.models.lns_controller import MLPLNSController, NeuralLNSController
from dyna_search.solvers.baselines import solve_fab_dp
from dyna_search.solvers.dyna_lns import ALNSConfig, solve_dyna_lns
from dyna_search.solvers.feasibility import check_plan_feasibility
from dyna_search.solvers.lns_ops import OP_NAMES
from dyna_search.training.lns_ppo import LNSPPOConfig, train_lns_ppo
from scripts.run_lns_benchmarks import (
    TRAIN_SEEDS,
    _warmup_numba,
    build_gate_suites,
    build_lns_train_sampler,
    build_lns_val_instances,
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

MODEL_TYPES = ("hybrid_mlp", "hybrid_static_gnn", "hybrid_dynamic_gnn")

NEURAL_EVAL_SPECS: List[Tuple[str, str, str, str]] = [
    # (display_name, source_tag, ckpt_subdir, dyna_lns_mode)
    ("Hybrid-Old-GNN (No-Op3)", "old", "dynamic_gnn", "hybrid_alns_gnn"),
    ("Hybrid-Spec-MLP (No-Op3)", "new", "hybrid_mlp", "hybrid_alns_mlp"),
    ("Hybrid-Spec-Static (No-Op3)", "new", "hybrid_static_gnn", "hybrid_alns_static"),
    ("Hybrid-Spec-GNN (No-Op3)", "new", "hybrid_dynamic_gnn", "hybrid_alns_gnn"),
]

NONNEURAL_EVAL_SPECS: List[Tuple[str, str, str, Optional[Dict[str, Any]]]] = [
    ("Classical FAB-DP", "fab_dp", "allow", None),
    ("Adaptive-ALNS (Full)", "adaptive_alns", "allow", None),
    ("Adaptive-ALNS (No-Op3, s8)", "adaptive_alns", "disable", None),
    ("Adaptive-ALNS (No-Op3, s4)", "adaptive_alns", "disable", {"seg_len": 4, "rho": 0.3, "p_min": 0.05}),
    ("Heuristic-ALNS (No-Op3)", "heuristic_alns", "disable", None),
    ("Random-LNS (No-Op3)", "random_lns", "disable", None),
]


def _build_all_suites(smoke: bool = False) -> Dict[str, Dict[str, Any]]:
    suites = build_gate_suites(smoke=smoke)
    suites["ZeroShot_100x100_8s"] = build_zeroshot_100x100_suite(smoke=smoke)
    return {k: suites[k] for k in ALL_SUITE_NAMES}


def build_specialist_train_sampler() -> Callable[[int], Any]:
    """Existing multi-scale DEM/smooth distribution + 15% larger grids (48/64) for scale transfer."""
    base = build_lns_train_sampler()

    def sampler(s: int):
        rng = np.random.default_rng(s + 99991)
        if rng.random() < 0.15:
            n = int(rng.choice([48, 64]))
            K = int(rng.choice([4, 5, 6]))
            T = int(rng.choice([45, 60]))
            dmode = str(rng.choice(["shear", "vortex"]))
            return generate_ma_ospv_instance(
                grid_h=n,
                grid_w=n,
                horizon=T,
                num_agents=K,
                heterogeneous=True,
                obstacle_ratio=0.05,
                num_modes=int(rng.choice([4, 5])),
                drift_mode=dmode,
                drift_strength=float(rng.uniform(1.8, 2.6)),
                effort_budget=int(rng.choice([3, 4])),
                alpha=1.45,
                nu=3.0,
                sensor_gain=float(rng.uniform(0.14, 0.24)),
                max_turn_deg=60.0 if rng.random() < 0.6 else None,
                seed=s,
            )
        return base(s)

    return sampler


def _make_model(ckpt_subdir: str, device: torch.device) -> torch.nn.Module:
    if ckpt_subdir in ("mlp", "hybrid_mlp"):
        return MLPLNSController(hidden_dim=64).to(device)
    return NeuralLNSController(hidden_dim=32, num_layers=4).to(device)


def _mode_for_type(model_type: str) -> str:
    return {
        "hybrid_mlp": "hybrid_alns_mlp",
        "hybrid_static_gnn": "hybrid_alns_static",
        "hybrid_dynamic_gnn": "hybrid_alns_gnn",
    }[model_type]


def _load_ckpt(root_dir: str, ckpt_subdir: str, s_idx: int, device: torch.device) -> torch.nn.Module:
    path = os.path.join(root_dir, "checkpoints", ckpt_subdir, f"seed_{s_idx}.pt")
    ctrl = _make_model(ckpt_subdir, device)
    ctrl.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    ctrl.eval()
    return ctrl


def run_train(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)

    s_idx = int(args.seed_idx)
    t_seed = TRAIN_SEEDS[s_idx]
    torch.manual_seed(t_seed)
    np.random.seed(t_seed)
    _warmup_numba()

    solver_mode = _mode_for_type(args.model_type)
    ctrl = _make_model(args.model_type, device)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints", args.model_type)
    os.makedirs(ckpt_dir, exist_ok=True)
    save_path = os.path.join(ckpt_dir, f"seed_{s_idx}.pt")
    log_path = os.path.join(ckpt_dir, f"seed_{s_idx}_log.json")

    n_ep = 8 if args.smoke else int(args.episodes)
    ev_every = 4 if args.smoke else int(args.eval_every)
    val_insts = build_lns_val_instances()[:2] if args.smoke else build_lns_val_instances()
    val_seeds = 1 if args.smoke else int(args.val_seeds)
    batch_ep = 4 if args.smoke else int(args.batch_episodes)

    cfg = LNSPPOConfig(
        lr=3e-4,
        lr_min=3e-5,
        clip_eps=0.15,
        ppo_epochs=4,
        rollout_chunk=16,
        batch_episodes=batch_ep,
        gamma_rl=1.0,
        gae_lambda=0.92,
        vf_coef=0.5,
        entropy_coef=0.015,
        target_kl=0.02,
        dp_warmstart_frac=0.15,
        tol_max=0.0,
        reward_mode="fixed_budget",
        val_wall_budget_s=0.6 if args.smoke else float(args.val_budget),
        early_stop_patience=int(args.patience),
        op3_mode="disable",
        hybrid_stag_trig=2,
        hybrid_cooldown=2,
        val_seeds=val_seeds,
        val_ref_mode="adaptive_alns",
    )
    print(
        f"[HybridSpec Train] type={args.model_type} mode={solver_mode} seed_idx={s_idx} "
        f"(seed={t_seed}) dev={device} params={ctrl.num_parameters():,} ep={n_ep} val_seeds={val_seeds}",
        flush=True,
    )
    _, logs = train_lns_ppo(
        ctrl,
        build_specialist_train_sampler(),
        val_insts,
        cfg,
        device=device,
        mode=solver_mode,
        num_episodes=n_ep,
        eval_every=ev_every,
        save_path=save_path,
        seed=t_seed,
    )
    for row in logs:
        row["train_seed"] = int(t_seed)
        row["model_type"] = str(args.model_type)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)
    print(f"[HybridSpec Train] saved {save_path} and {log_path}", flush=True)


def _eval_method(
    instances: List[Any],
    wall_budget_s: float,
    run_fn: Callable[[Any, int], Tuple[Any, List[Tuple[float, float]], Dict[str, Any]]],
) -> Dict[str, Any]:
    scores, steps, ncalls, acalls, rets, warms, ovrs, feas = [], [], [], [], [], [], [], []
    op_counts_l, op_accepts_l = [], []
    for idx, inst in enumerate(instances):
        eval_seed = 5000 + idx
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


def _make_nn_runner(mode: str, op3_mode: str, b_s: float, cfg_kw: Optional[Dict[str, Any]]):
    if mode == "fab_dp":
        def _fab(inst, sd):
            lg: List[Tuple[float, float]] = []
            t0 = time.perf_counter()
            p, _ = solve_fab_dp(inst, max_iters=10, seed=sd, wall_budget_s=b_s, anytime_log=lg)
            dt = time.perf_counter() - t0
            return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - b_s)}
        return _fab

    acfg = ALNSConfig(**cfg_kw) if cfg_kw is not None else None

    def _lns(inst, sd):
        lg: List[Tuple[float, float]] = []
        p, _, meta = solve_dyna_lns(
            inst, mode=mode, wall_budget_s=b_s, dp_warmstart_frac=0.15, tol_max=0.0,
            alns_cfg=acfg, op3_mode=op3_mode, seed=sd, anytime_log=lg,
        )
        return p, lg, meta
    return _lns


def _make_h_runner(mode: str, ctrl: torch.nn.Module, device: torch.device, b_s: float):
    def _lns(inst, sd):
        lg: List[Tuple[float, float]] = []
        p, _, meta = solve_dyna_lns(
            inst, mode=mode, controller=ctrl, device=device, wall_budget_s=b_s,
            dp_warmstart_frac=0.15, tol_max=0.0, op3_mode="disable",
            hybrid_stag_trig=2, hybrid_cooldown=2, seed=sd, anytime_log=lg,
        )
        return p, lg, meta
    return _lns


def run_eval_nonneural(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    _warmup_numba()
    suites = _build_all_suites(smoke=bool(args.smoke))
    part = int(args.part)
    slices = [(0, 2), (2, 4), (4, 6)]
    specs = NONNEURAL_EVAL_SPECS[slices[part][0] : slices[part][1]]
    out: Dict[str, Any] = {"part": part, "suites": {}}
    for sname in ALL_SUITE_NAMES:
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        out["suites"][sname] = {}
        for mname, mode, op3_mode, ckw in specs:
            t0 = time.perf_counter()
            out["suites"][sname][mname] = _eval_method(
                cfg["instances"], b_s, _make_nn_runner(mode, op3_mode, b_s, ckw)
            )
            print(f"[HS NonNeural p={part}] {sname} | {mname} done in {time.perf_counter() - t0:.1f}s", flush=True)
    path = os.path.join(args.out_dir, f"hs_nonneural_part_{part}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[HS NonNeural p={part}] saved {path}", flush=True)


def run_eval_seed(args: argparse.Namespace) -> None:
    """Evaluate all 4 Hybrid methods for one training seed index across all 9 suites."""
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    _warmup_numba()
    s_idx = int(args.seed_idx)
    ctrls = {}
    for mname, src_tag, subdir, _ in NEURAL_EVAL_SPECS:
        root = args.old_ckpt_root if src_tag == "old" else args.out_dir
        ctrls[mname] = _load_ckpt(root, subdir, s_idx, device)

    suites = _build_all_suites(smoke=bool(args.smoke))
    out: Dict[str, Any] = {"seed_idx": s_idx, "train_seed": TRAIN_SEEDS[s_idx], "suites": {}}
    for sname in ALL_SUITE_NAMES:
        cfg = suites[sname]
        b_s = float(cfg["wall_budget_s"])
        out["suites"][sname] = {}
        for mname, _, _, mode in NEURAL_EVAL_SPECS:
            t0 = time.perf_counter()
            out["suites"][sname][mname] = _eval_method(
                cfg["instances"], b_s, _make_h_runner(mode, ctrls[mname], device, b_s)
            )
            print(f"[HS Eval s={s_idx}] {sname} | {mname} done in {time.perf_counter() - t0:.1f}s", flush=True)
    path = os.path.join(args.out_dir, f"hs_eval_seed_{s_idx}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[HS Eval s={s_idx}] saved {path}", flush=True)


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
    md: List[str] = [
        "# Stagnation-Breaking Specialist Hybrid-PPO Retraining & Equal-Time Evaluation\n",
        "> **Protocol**: Trains `hybrid_mlp`, `hybrid_static_gnn`, and `hybrid_dynamic_gnn` × 4 seeds (`{101, 202, 303, 404}`) with exact Semi-MDP option reward telescoping across ALNS cooldown steps (`hybrid_stag_trig=2, hybrid_cooldown=2`), `op3_mode=\"disable\"`, `gamma_rl=1.0`, `batch_episodes=8`, and 3-seed validation on the disjoint 9-instance set. Paired CIs use `B=20,000` bootstrap resamples and exact `seed=5000+idx` pairing.\n",
    ]
    summary: Dict[str, Any] = {"training": {}, "suites": {}}

    # 1. Training curve summary
    md.append("## 1. Specialist Training Curves (3-Seed Disjoint Validation, `op3_mode=disable`)\n")
    md.append("| Model | Seed | Ep0 COS | Best COS | Final COS | Ep@Best | Gain vs Ep0 (bps) | Val ALNS(No-Op3) | Val Heur(No-Op3) | Val Rand(No-Op3) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mt in MODEL_TYPES:
        summary["training"][mt] = []
        for s_idx in range(4):
            lp = os.path.join(args.out_dir, "checkpoints", mt, f"seed_{s_idx}_log.json")
            if not os.path.exists(lp):
                continue
            rows = json.load(open(lp, encoding="utf-8"))
            vrows = [r for r in rows if "val_cos" in r]
            if not vrows:
                continue
            r0 = vrows[0]
            rbest = max(vrows[1:] if len(vrows) > 1 else vrows, key=lambda r: float(r["val_cos"]))
            rlast = vrows[-1]
            gain_bps = 1e4 * (float(rbest["val_cos"]) - float(r0["val_cos"]))
            md.append(
                f"| {mt} | {TRAIN_SEEDS[s_idx]} | {r0['val_cos']:.5f} | {rbest['val_cos']:.5f} | "
                f"{rlast['val_cos']:.5f} | {rbest['episode']} | {gain_bps:+.1f} | "
                f"{r0.get('val_alns_cos', 0.0):.5f} | {r0.get('val_heur_cos', 0.0):.5f} | {r0.get('val_rand_cos', 0.0):.5f} |"
            )
            summary["training"][mt].append({
                "seed": TRAIN_SEEDS[s_idx],
                "ep0": float(r0["val_cos"]),
                "best": float(rbest["val_cos"]),
                "final": float(rlast["val_cos"]),
                "best_ep": int(rbest["episode"]),
                "alns_ref": float(r0.get("val_alns_cos", 0.0)),
                "heur_ref": float(r0.get("val_heur_cos", 0.0)),
                "rand_ref": float(r0.get("val_rand_cos", 0.0)),
            })
    md.append("")

    # 2. Load eval shards
    nn_data: Dict[str, Dict[str, Any]] = {s: {} for s in ALL_SUITE_NAMES}
    for part in range(3):
        p = os.path.join(args.out_dir, f"hs_nonneural_part_{part}.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            for sname, mdict in d["suites"].items():
                nn_data[sname].update(mdict)

    h_data: Dict[str, Dict[str, List[Dict[str, Any]]]] = {s: {} for s in ALL_SUITE_NAMES}
    for s_idx in range(4):
        p = os.path.join(args.out_dir, f"hs_eval_seed_{s_idx}.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            for sname, mdict in d["suites"].items():
                for mname, rec in mdict.items():
                    h_data[sname].setdefault(mname, []).append(rec)

    method_order = [x[0] for x in NONNEURAL_EVAL_SPECS] + [x[0] for x in NEURAL_EVAL_SPECS]
    wins_vs_heur: Dict[str, List[str]] = {m: [] for m in method_order}
    wins_vs_rand: Dict[str, List[str]] = {m: [] for m in method_order}
    wins_vs_alns8: Dict[str, List[str]] = {m: [] for m in method_order}
    wins_vs_alns4: Dict[str, List[str]] = {m: [] for m in method_order}
    wins_vs_old: Dict[str, List[str]] = {m: [] for m in method_order}
    wins_vs_fab: Dict[str, List[str]] = {m: [] for m in method_order}

    md.append("## 2. Equal-Wall-Clock Evaluation Across All 9 Suites (4-Seed Pooled Specialists vs Strongest No-Op3 Rivals)\n")
    for sname in ALL_SUITE_NAMES:
        pooled: Dict[str, Dict[str, Any]] = {}
        for m in [x[0] for x in NONNEURAL_EVAL_SPECS]:
            if m in nn_data[sname]:
                rec = nn_data[sname][m]
                pooled[m] = {
                    "scores": rec["per_inst_scores"],
                    "mean": float(np.mean(rec["per_inst_scores"])),
                    "seed_std": 0.0,
                    "steps": float(np.mean(rec["per_inst_steps"])),
                    "ncalls": float(np.mean(rec["per_inst_neural_calls"])),
                    "acalls": float(np.mean(rec["per_inst_alns_calls"])),
                    "feas": float(rec["feasible_pct"]),
                    "op_counts": rec.get("op_counts_mean"),
                }
        for m in [x[0] for x in NEURAL_EVAL_SPECS]:
            recs = h_data[sname].get(m, [])
            if recs:
                mat = np.asarray([r["per_inst_scores"] for r in recs], dtype=np.float64)
                p_mean = mat.mean(axis=0).tolist()
                oc_mean = None
                if "op_counts_mean" in recs[0]:
                    oc_mean = {k: float(np.mean([r["op_counts_mean"][k] for r in recs])) for k in OP_NAMES}
                pooled[m] = {
                    "scores": p_mean,
                    "mean": float(np.mean(p_mean)),
                    "seed_std": float(np.std(mat.mean(axis=1))),
                    "steps": float(np.mean([np.mean(r["per_inst_steps"]) for r in recs])),
                    "ncalls": float(np.mean([np.mean(r["per_inst_neural_calls"]) for r in recs])),
                    "acalls": float(np.mean([np.mean(r["per_inst_alns_calls"]) for r in recs])),
                    "feas": float(np.mean([r["feasible_pct"] for r in recs])),
                    "op_counts": oc_mean,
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

        ref_m = "Heuristic-ALNS (No-Op3)" if "Heuristic-ALNS (No-Op3)" in pooled else present[0]
        raw_p: Dict[str, float] = {}
        vs_ref: Dict[str, Dict[str, Any]] = {}
        vs_old: Dict[str, Dict[str, Any]] = {}
        vs_fab: Dict[str, Dict[str, Any]] = {}
        for m in present:
            if m != ref_m:
                st = paired_bootstrap_ci(pooled[m]["scores"], pooled[ref_m]["scores"])
                vs_ref[m] = st
                raw_p[m] = float(st["wilcoxon_p"])
                if pooled[m]["mean"] > pooled[ref_m]["mean"]:
                    wins_vs_heur[m].append(sname)
            if "Random-LNS (No-Op3)" in pooled and m != "Random-LNS (No-Op3)" and pooled[m]["mean"] > pooled["Random-LNS (No-Op3)"]["mean"]:
                wins_vs_rand[m].append(sname)
            if "Adaptive-ALNS (No-Op3, s8)" in pooled and m != "Adaptive-ALNS (No-Op3, s8)" and pooled[m]["mean"] > pooled["Adaptive-ALNS (No-Op3, s8)"]["mean"]:
                wins_vs_alns8[m].append(sname)
            if "Adaptive-ALNS (No-Op3, s4)" in pooled and m != "Adaptive-ALNS (No-Op3, s4)" and pooled[m]["mean"] > pooled["Adaptive-ALNS (No-Op3, s4)"]["mean"]:
                wins_vs_alns4[m].append(sname)
            if "Hybrid-Old-GNN (No-Op3)" in pooled and m != "Hybrid-Old-GNN (No-Op3)":
                vs_old[m] = paired_bootstrap_ci(pooled[m]["scores"], pooled["Hybrid-Old-GNN (No-Op3)"]["scores"])
                if pooled[m]["mean"] > pooled["Hybrid-Old-GNN (No-Op3)"]["mean"]:
                    wins_vs_old[m].append(sname)
            if "Classical FAB-DP" in pooled and m != "Classical FAB-DP":
                vs_fab[m] = paired_bootstrap_ci(pooled[m]["scores"], pooled["Classical FAB-DP"]["scores"])
                if pooled[m]["mean"] > pooled["Classical FAB-DP"]["mean"]:
                    wins_vs_fab[m].append(sname)
        holm_ref = _holm_adjust(raw_p)

        md.append(f"### {sname} (n={n_inst}, Friedman chi2={chi2:.2f}, p={fp:.3e})\n")
        md.append("| Method | Mean ± SeedStd | vs Heur(No-Op3) bps | 95% CI | W/T/L | Holm-p | vs Old-GNN | vs FAB-DP | Steps (N/A) | Op0/1/2/3 % | Feas | Rank |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        summary["suites"][sname] = {"n_instances": n_inst, "friedman_chi2": float(chi2), "friedman_p": float(fp), "methods": {}}

        for mi, m in enumerate(present):
            pm = pooled[m]
            if m == ref_m:
                dr_s = ci_s = wtl_s = hp_s = "—"
            else:
                st = vs_ref[m]
                dr_s = f"{1e4*st['mean_diff']:+.1f}"
                ci_s = f"[{1e4*st['ci_lo']:+.1f}, {1e4*st['ci_hi']:+.1f}]"
                wtl_s = f"{st['wins']}/{st['ties']}/{st['losses']}"
                hp_s = f"{holm_ref[m]:.4g}"
            do_s = "—" if m not in vs_old else f"{1e4*vs_old[m]['mean_diff']:+.1f}"
            df_s = "—" if m not in vs_fab else f"{1e4*vs_fab[m]['mean_diff']:+.1f}"
            if pm["op_counts"]:
                tot_o = max(sum(pm["op_counts"].values()), 1e-9)
                op_s = "/".join(f"{100*pm['op_counts'][k]/tot_o:.0f}" for k in OP_NAMES)
            else:
                op_s = "—"
            step_s = f"{pm['steps']:.1f} ({pm['ncalls']:.1f}/{pm['acalls']:.1f})" if pm["steps"] > 0 else "0.0"
            md.append(
                f"| {m} | {pm['mean']:.5f} ± {pm['seed_std']:.5f} | {dr_s} | {ci_s} | {wtl_s} | {hp_s} | "
                f"{do_s} | {df_s} | {step_s} | {op_s} | {pm['feas']:.1f}% | {mean_ranks[mi]:.2f} |"
            )
            summary["suites"][sname]["methods"][m] = {
                "cos_mean": pm["mean"],
                "seed_std": pm["seed_std"],
                "macro_steps": pm["steps"],
                "neural_calls": pm["ncalls"],
                "alns_calls": pm["acalls"],
                "feasible_pct": pm["feas"],
                "friedman_rank": float(mean_ranks[mi]),
                "op_counts_mean": pm["op_counts"],
                "vs_heur_no3": None if m == ref_m else {**vs_ref[m], "holm_p": float(holm_ref[m])},
                "vs_old_gnn": None if m not in vs_old else vs_old[m],
                "vs_fab": None if m not in vs_fab else vs_fab[m],
            }
        md.append("")

    n_tot = len(summary["suites"])
    md.append(f"## 3. Cross-Suite Mean-COS Lead Summary (out of {n_tot} suites)\n")
    md.append("| Method | vs FAB-DP | vs Adaptive(No3,s8) | vs Adaptive(No3,s4) | vs Heuristic(No3) | vs Random(No3) | vs Old-GNN(No3) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in method_order:
        if m == "Classical FAB-DP":
            continue
        md.append(
            f"| {m} | {len(wins_vs_fab[m])}/{n_tot} | {len(wins_vs_alns8[m])}/{n_tot} | "
            f"{len(wins_vs_alns4[m])}/{n_tot} | {len(wins_vs_heur[m])}/{n_tot} | "
            f"{len(wins_vs_rand[m])}/{n_tot} | {len(wins_vs_old[m])}/{n_tot} |"
        )
    summary["suite_wins"] = {
        "vs_fab": wins_vs_fab,
        "vs_alns8": wins_vs_alns8,
        "vs_alns4": wins_vs_alns4,
        "vs_heur": wins_vs_heur,
        "vs_rand": wins_vs_rand,
        "vs_old": wins_vs_old,
    }
    md.append("")

    md_path = os.path.join(args.out_dir, "lns_hybrid_specialist.md")
    js_path = os.path.join(args.out_dir, "lns_hybrid_specialist.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(js_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[HS Aggregate] wrote {md_path} and {js_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["train", "eval_nonneural", "eval_seed", "aggregate"])
    p.add_argument("--out_dir", default="runs/lns_branch/hybrid_specialist")
    p.add_argument("--old_ckpt_root", default="runs/lns_branch")
    p.add_argument("--model_type", choices=list(MODEL_TYPES), default="hybrid_dynamic_gnn")
    p.add_argument("--seed_idx", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--episodes", type=int, default=240)
    p.add_argument("--batch_episodes", type=int, default=8)
    p.add_argument("--eval_every", type=int, default=24)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--val_budget", type=float, default=1.5)
    p.add_argument("--val_seeds", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.stage == "train":
        run_train(args)
    elif args.stage == "eval_nonneural":
        run_eval_nonneural(args)
    elif args.stage == "eval_seed":
        run_eval_seed(args)
    elif args.stage == "aggregate":
        run_aggregate(args)


if __name__ == "__main__":
    main()
