"""Complete Stage 3 & Stage 5 Equal-Wall-Clock Benchmark, Multi-Seed Training,
and Ablation Runner for the AG-LNS Controller (`runs/lns_branch/`).

Covers:
  - `--stage train`: 16-step bootstrapped Semi-MDP PPO for dynamic_gnn, static_gnn, mlp, dynamic_gnn_eff
  - `--stage eval_worker`: 7-GPU parallel P1 Equal-Time, 100x100 Zero-Shot, Mapzen Real-A/B/C (2s/4s + flat counterfactual), and Op1/Op2/Op3 ablations
  - `--stage eval_multiseed`: 4-seed evaluation across Vortex25_2s, DEM25_2s, Real-A_2s, Real-C_2s
  - `--stage aggregate_all`: Merges training curves, main P1/Real-DEM/ZeroShot tables, anytime trajectories, counterfactuals, operator ablations, and multi-seed stability into `runs/lns_branch/lns_tables.md` & `lns_summary.json`.
"""
from __future__ import annotations

import os

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json

if __package__:
    from ._result_labels import load_results
else:
    from _result_labels import load_results
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from ag_lns.env.generators import generate_ma_ospv_instance
from ag_lns.env.real_dem import (
    build_real_dem_suite,
    compute_fleet_coordination_metrics,
    evaluate_plan_under_true_los,
)
from ag_lns.models.lns_controller import MLPLNSController, NeuralLNSController
from ag_lns.solvers.baselines import solve_fab_dp
from ag_lns.solvers.ag_lns import solve_ag_lns
from ag_lns.solvers.feasibility import check_plan_feasibility
from ag_lns.solvers.lns_ops import OP_COUPLED_PAIR, OP_ESCAPE, OP_LOCAL_FBA, OP_SINGLE_DP
from ag_lns.training.lns_ppo import LNSPPOConfig, train_lns_ppo
from scripts.run_p1_experiments import _sample_anytime, compute_stats_summary

TRAIN_SEEDS = [101, 202, 303, 404]


def _warmup_numba() -> None:
    """Trigger Numba JIT compilation before any timed wall-clock runs."""
    w0 = generate_ma_ospv_instance(
        grid_h=10, grid_w=10, horizon=12, num_agents=2, effort_budget=2, seed=1
    )
    solve_fab_dp(w0, max_iters=2, seed=0)
    solve_ag_lns(w0, mode="adaptive_alns", max_macro_steps=4, seed=0)

    w1 = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=14, num_agents=2, effort_budget=2,
        cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
        use_25d_dem=True, dem_relief_m=180.0, uav_altitude_agl=55.0,
        fov_half_angle_deg=70.0, max_turn_deg=60.0, seed=2,
    )
    solve_fab_dp(w1, max_iters=2, seed=0)
    solve_ag_lns(w1, mode="adaptive_alns", max_macro_steps=4, seed=0)


def build_lns_train_sampler() -> Callable[[int], Any]:
    """Multi-scale, high-relief DEM, multi-budget, turn-constrained training distribution."""
    def train_sampler(s: int):
        rng = np.random.default_rng(s)
        use_dem = bool(rng.random() < 0.45)
        use_smooth = bool(rng.random() < 0.45)
        n = int(rng.choice([16, 20, 24, 28, 32, 36]))
        K = 1 if rng.random() < 0.08 else int(rng.choice([2, 3, 4, 5]))
        T = int(rng.choice([24, 28, 36, 45]))
        dmode = str(rng.choice(["uniform", "shear", "vortex"]))
        dstr = float(rng.uniform(1.4, 3.0))
        het = bool(K >= 2 and rng.random() < 0.65)
        Q = int(rng.choice([2, 3, 5, 8, 10]))
        modes = int(rng.choice([3, 4, 5]))
        turn_lim = float(rng.choice([55.0, 60.0])) if use_smooth else None
        disc = 0.96 if rng.random() < 0.20 else 1.0
        if use_dem:
            relief = float(rng.uniform(180.0, 560.0))
            agl = float(rng.uniform(50.0, 68.0))
            fov = float(rng.uniform(68.0, 76.0))
            gain = float(rng.uniform(1.0, 5.5)) if Q >= 5 else float(rng.uniform(0.7, 1.5))
            return generate_ma_ospv_instance(
                grid_h=n, grid_w=n, horizon=T, num_agents=K, heterogeneous=het,
                cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
                num_modes=modes, drift_mode=dmode, drift_strength=dstr, effort_budget=Q,
                sensor_gain=gain, use_25d_dem=True, dem_relief_m=relief,
                uav_altitude_agl=agl, fov_half_angle_deg=fov,
                discount=disc, max_turn_deg=turn_lim, seed=s,
            )
        return generate_ma_ospv_instance(
            grid_h=n, grid_w=n, horizon=T, num_agents=K, heterogeneous=het,
            num_modes=modes, drift_mode=dmode, drift_strength=dstr, effort_budget=Q,
            alpha=1.45 if use_smooth else 1.5, nu=2.6,
            sensor_gain=float(rng.uniform(0.08, 0.25)),
            discount=disc, max_turn_deg=turn_lim, seed=s,
        )
    return train_sampler


def build_lns_val_instances() -> List[Any]:
    """9 held-out validation instances disjoint from all test suites and Mapzen tiles."""
    return [
        generate_ma_ospv_instance(
            grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
            num_modes=4, drift_mode="vortex", drift_strength=2.5, effort_budget=3,
            sensor_gain=0.14, seed=7100 + i,
        )
        for i in range(3)
    ] + [
        generate_ma_ospv_instance(
            grid_h=32, grid_w=32, horizon=30, num_agents=4, heterogeneous=True,
            cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
            num_modes=4, drift_mode="uniform", drift_strength=2.2, effort_budget=8,
            sensor_gain=4.8, use_25d_dem=True, dem_relief_m=420.0,
            uav_altitude_agl=55.0, fov_half_angle_deg=73.0, max_turn_deg=55.0, seed=7200 + i,
        )
        for i in range(3)
    ] + [
        generate_ma_ospv_instance(
            grid_h=36, grid_w=36, horizon=45, num_agents=4, heterogeneous=True,
            num_modes=5, drift_mode="vortex", drift_strength=2.2, effort_budget=4,
            alpha=1.45, nu=2.8, sensor_gain=0.18, max_turn_deg=60.0, seed=7300 + i,
        )
        for i in range(3)
    ]


def _make_controller(model_type: str, device: torch.device) -> torch.nn.Module:
    if model_type == "mlp":
        return MLPLNSController(hidden_dim=64).to(device)
    return NeuralLNSController(hidden_dim=32, num_layers=4).to(device)


def _model_mode_and_reward(model_type: str) -> Tuple[str, str, float]:
    if model_type == "mlp":
        return "mlp_ppo", "fixed_budget", 1.0
    if model_type == "static_gnn":
        return "neural_static", "fixed_budget", 1.0
    if model_type == "dynamic_gnn_eff":
        return "neural_dynamic", "efficiency", 1.0
    if model_type == "dynamic_gnn":
        return "neural_dynamic", "fixed_budget", 1.0
    raise ValueError(f"Unknown model_type={model_type}")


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
    solver_mode, reward_mode, gamma_rl = _model_mode_and_reward(args.model_type)
    ctrl = _make_controller(args.model_type, device)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints", args.model_type)
    os.makedirs(ckpt_dir, exist_ok=True)
    save_path = os.path.join(ckpt_dir, f"seed_{s_idx}.pt")
    log_path = os.path.join(ckpt_dir, f"seed_{s_idx}_log.json")

    cfg = LNSPPOConfig(
        lr=3e-4, lr_min=3e-5, clip_eps=0.15, ppo_epochs=4, rollout_chunk=16,
        batch_episodes=4, gamma_rl=gamma_rl, gae_lambda=0.92, vf_coef=0.5,
        entropy_coef=0.015, target_kl=0.02, dp_warmstart_frac=0.15, tol_max=0.0,
        reward_mode=reward_mode, val_wall_budget_s=float(args.val_budget),
        early_stop_patience=int(args.patience),
    )
    print(
        f"[Train] model_type={args.model_type} seed_idx={s_idx} (seed={t_seed}) "
        f"device={device} params={ctrl.num_parameters():,} reward={reward_mode}",
        flush=True,
    )
    _, logs = train_lns_ppo(
        ctrl,
        build_lns_train_sampler(),
        build_lns_val_instances(),
        cfg,
        device=device,
        mode=solver_mode,
        num_episodes=int(args.episodes),
        eval_every=int(args.eval_every),
        save_path=save_path,
        seed=t_seed,
    )
    for row in logs:
        row["train_seed"] = int(t_seed)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)
    print(f"[Train] saved {save_path} and {log_path}", flush=True)


def _load_controller(out_dir: str, model_type: str, seed_idx: int, device: torch.device) -> torch.nn.Module:
    ckpt = os.path.join(out_dir, "checkpoints", model_type, f"seed_{seed_idx}.pt")
    ctrl = _make_controller(model_type, device)
    ctrl.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    ctrl.eval()
    return ctrl


def build_gate_suites(smoke: bool = False) -> Dict[str, Dict[str, Any]]:
    """Build P1 Equal-Time & Mapzen Real-A/B/C suites (kept clean for Stage 3 gate reuse)."""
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
                "pairs": pairs[:1] if smoke else pairs,
                "wall_budget_s": float(bud),
                "n_seeds": 1 if smoke else 2,
                "is_real": True,
                "group": grp,
            }
    return suites


def build_zeroshot_100x100_suite(smoke: bool = False) -> Dict[str, Any]:
    """Large-scale 100x100 K=8 zero-shot suite (Suite3B scale) under strict 8.0s wall budget."""
    n = 1 if smoke else 10
    insts = [
        generate_ma_ospv_instance(
            grid_h=100, grid_w=100, horizon=60, num_agents=8, heterogeneous=True,
            obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
            effort_budget=3, alpha=1.6, nu=3.5, sensor_gain=0.14, seed=3100 + i,
        )
        for i in range(n)
    ]
    return {"instances": insts, "wall_budget_s": 8.0, "n_seeds": 1, "is_real": False}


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
            "anytime": [], "op_counts": [], "op_accepts": [], "unsupported_eff": [],
            "fixed_path_cos": [], "solve_seeds": [], "torch_action_seeds": [],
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
                eval_inst = meta.get("eval_inst", inst)
                rep = check_plan_feasibility(eval_inst, plan, check_efforts=True)

                if "override_strict_cos" in meta:
                    strict_cos = float(meta["override_strict_cos"])
                else:
                    alog_within = [(float(tl), float(cl)) for (tl, cl) in alog if tl <= float(wall_budget_s) + 1e-9]
                    strict_cos = float(alog_within[-1][1]) if alog_within else float(meta.get("cos_at_budget", plan.cos))
                returned_s = float(meta.get("returned_s", wall_dt))
                overrun_s = float(meta.get("budget_overrun_s", max(0.0, returned_s - float(wall_budget_s))))
                last_acc_s = float(meta.get("last_accept_s", wall_dt))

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
                ra["solve_seeds"].append(int(seed))
                if meta.get("torch_action_seed") is not None:
                    ra["torch_action_seeds"].append(int(meta["torch_action_seed"]))
                ra["anytime"].append(_sample_anytime(alog, ckpts))
                if "op_counts" in meta:
                    ra["op_counts"].append(meta["op_counts"])
                    ra["op_accepts"].append(meta["op_accepts"])
                if "wasted_effort_pct" in meta:
                    ra["unsupported_eff"].append(float(meta["wasted_effort_pct"]))
                    ra["fixed_path_cos"].append(float(meta["cos_blind_path_only"]))
                if is_real:
                    cm = compute_fleet_coordination_metrics(eval_inst, plan)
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
            "solve_seeds": ra["solve_seeds"],
            "torch_action_seeds": ra["torch_action_seeds"],
        }
        if ra["pair_dist"]:
            rec["pair_dist_m"] = float(np.mean(ra["pair_dist"]))
            rec["fov_overlap_pct"] = float(np.mean(ra["fov_ovl"]))
        if ra["unsupported_eff"]:
            rec["unsupported_effort_pct"] = float(np.mean(ra["unsupported_eff"]))
            rec["fixed_path_cos_mean"] = float(np.mean(ra["fixed_path_cos"]))
        if ra["op_counts"]:
            op_keys = list(ra["op_counts"][0].keys())
            rec["mean_op_counts"] = {k: float(np.mean([d[k] for d in ra["op_counts"]])) for k in op_keys}
            rec["mean_op_accepts"] = {k: float(np.mean([d[k] for d in ra["op_accepts"]])) for k in op_keys}
        extra[m] = rec

    summary = compute_stats_summary(
        per_inst_scores, per_inst_times, methods, target_method=target_method, extra=extra
    )
    summary["wall_budget_s"] = float(wall_budget_s)
    summary["per_inst_scores"] = {m: [float(v) for v in vals] for m, vals in per_inst_scores.items()}
    return summary


def _build_main_runners(
    budget_s: float,
    ctrls: Dict[str, Any],
    device: torch.device,
    pairs: Optional[List[Tuple[Any, Any]]] = None,
):
    def _fab(inst, sd):
        lg: List[Tuple[float, float]] = []
        t0 = time.perf_counter()
        p, _ = solve_fab_dp(inst, max_iters=10, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
        dt = time.perf_counter() - t0
        return p, lg, {"returned_s": dt, "budget_overrun_s": max(0.0, dt - budget_s)}

    def _lns(mode: str, ctrl: Optional[Any] = None, enabled_ops: Optional[Tuple[int, ...]] = None):
        def _fn(inst, sd):
            lg: List[Tuple[float, float]] = []
            p, _, meta = solve_ag_lns(
                inst, mode=mode, controller=ctrl, device=device,
                wall_budget_s=budget_s, dp_warmstart_frac=0.15, tol_max=0.0,
                enabled_ops=enabled_ops, seed=sd, anytime_log=lg,
            )
            return p, lg, meta
        return _fn

    runners = [
        ("Classical FAB-DP", _fab),
        ("Random-LNS", _lns("random_lns")),
        ("Heuristic-ALNS", _lns("heuristic_alns")),
        ("Adaptive-ALNS", _lns("adaptive_alns")),
        ("MLP-PPO", _lns("mlp_ppo", ctrls["mlp"])),
        ("Static-GNN-PPO (H_0)", _lns("neural_static", ctrls["static_gnn"])),
        ("Dynamic-GNN-PPO (Eff)", _lns("neural_dynamic", ctrls["dynamic_gnn_eff"])),
        ("Dynamic-GNN-PPO (Fixed)", _lns("neural_dynamic", ctrls["dynamic_gnn"])),
    ]
    if pairs is not None:
        pair_map = {p[0].name: p[1] for p in pairs}

        def _flat_dyn(inst, sd):
            blind_inst = pair_map[inst.name]
            lg_blind: List[Tuple[float, float]] = []
            bp, _, meta = solve_ag_lns(
                blind_inst, mode="neural_dynamic", controller=ctrls["dynamic_gnn"], device=device,
                wall_budget_s=budget_s, dp_warmstart_frac=0.15, tol_max=0.0,
                seed=sd, anytime_log=lg_blind,
            )
            ev = evaluate_plan_under_true_los(inst, blind_inst, bp, reopt_sweeps=3)
            # Do not report blind surrogate belief COS in true-LOS anytime columns
            lg_true: List[Tuple[float, float]] = [(float(budget_s), float(ev["cos_blind_raw"]))]
            meta_out = dict(meta)
            meta_out.update(
                {
                    "eval_inst": inst,
                    "override_strict_cos": ev["cos_blind_raw"],
                    "wasted_effort_pct": ev["wasted_effort_pct"],
                    "cos_blind_path_only": ev["cos_blind_path_only"],
                }
            )
            return ev["raw_plan"], lg_true, meta_out

        runners.insert(4, ("AG-LNS (Flat-Terrain)", _flat_dyn))
    return runners


def run_eval_worker(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    _warmup_numba()

    ctrls = {
        m: _load_controller(args.out_dir, m, int(args.seed_idx), device)
        for m in ("mlp", "static_gnn", "dynamic_gnn", "dynamic_gnn_eff")
    }
    smoke = bool(args.smoke)
    gate_suites = build_gate_suites(smoke=smoke)
    zs_100 = build_zeroshot_100x100_suite(smoke=smoke)

    wid = int(args.worker_id)
    out: Dict[str, Any] = {}

    if wid == 0:
        for sname in ("Vortex25_2s", "Smooth64_5s"):
            cfg = gate_suites[sname]
            out[sname] = evaluate_wallclock_lns_suite(
                sname, cfg["instances"], _build_main_runners(cfg["wall_budget_s"], ctrls, device),
                target_method="Dynamic-GNN-PPO (Fixed)", wall_budget_s=cfg["wall_budget_s"],
                n_seeds=cfg["n_seeds"], is_real=False,
            )
    elif wid == 1:
        cfg = gate_suites["DEM25_2s"]
        out["DEM25_2s"] = evaluate_wallclock_lns_suite(
            "DEM25_2s", cfg["instances"], _build_main_runners(cfg["wall_budget_s"], ctrls, device),
            target_method="Dynamic-GNN-PPO (Fixed)", wall_budget_s=cfg["wall_budget_s"],
            n_seeds=cfg["n_seeds"], is_real=False,
        )
        out["ZeroShot_100x100_8s"] = evaluate_wallclock_lns_suite(
            "ZeroShot_100x100_8s", zs_100["instances"], _build_main_runners(zs_100["wall_budget_s"], ctrls, device),
            target_method="Dynamic-GNN-PPO (Fixed)", wall_budget_s=zs_100["wall_budget_s"],
            n_seeds=zs_100["n_seeds"], is_real=False,
        )
    elif wid in (2, 3, 4):
        grp = ("Real-A", "Real-B", "Real-C")[wid - 2]
        for bud in ("2s", "4s"):
            sname = f"{grp}_{bud}"
            cfg = gate_suites[sname]
            out[sname] = evaluate_wallclock_lns_suite(
                sname, cfg["instances"],
                _build_main_runners(cfg["wall_budget_s"], ctrls, device, pairs=cfg["pairs"]),
                target_method="Dynamic-GNN-PPO (Fixed)", wall_budget_s=cfg["wall_budget_s"],
                n_seeds=cfg["n_seeds"], is_real=True,
            )
    elif wid == 5:
        # Operator Ablations on Real-A_2s & Smooth64_5s
        for sname in ("Real-A_2s", "Smooth64_5s"):
            cfg = gate_suites[sname]
            b_s = cfg["wall_budget_s"]

            def _abl(name: str, mode: str, ctrl: Optional[Any], eops: Optional[Tuple[int, ...]]):
                def _fn(inst, sd):
                    lg: List[Tuple[float, float]] = []
                    p, _, meta = solve_ag_lns(
                        inst, mode=mode, controller=ctrl, device=device,
                        wall_budget_s=b_s, dp_warmstart_frac=0.15, tol_max=0.0,
                        enabled_ops=eops, seed=sd, anytime_log=lg,
                    )
                    return p, lg, meta
                return name, _fn

            ab_runners = [
                _abl("Adaptive-ALNS", "adaptive_alns", None, None),
                _abl("w/o Op1 (Single-DP)", "neural_dynamic", ctrls["dynamic_gnn"], (OP_LOCAL_FBA, OP_COUPLED_PAIR, OP_ESCAPE)),
                _abl("w/o Op2 (Coupled-Pair)", "neural_dynamic", ctrls["dynamic_gnn"], (OP_LOCAL_FBA, OP_SINGLE_DP, OP_ESCAPE)),
                _abl("w/o Op3 (Escape)", "neural_dynamic", ctrls["dynamic_gnn"], (OP_LOCAL_FBA, OP_SINGLE_DP, OP_COUPLED_PAIR)),
                _abl("Dynamic-GNN-PPO (Full)", "neural_dynamic", ctrls["dynamic_gnn"], None),
            ]
            out[f"Ablation_Ops_{sname}"] = evaluate_wallclock_lns_suite(
                f"Ablation_Ops_{sname}", cfg["instances"], ab_runners,
                target_method="Dynamic-GNN-PPO (Full)", wall_budget_s=b_s,
                n_seeds=cfg["n_seeds"], is_real=cfg["is_real"],
            )

    out_path = os.path.join(args.out_dir, f"eval_worker_{wid}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Eval worker {wid}] saved {out_path} suites={list(out.keys())}", flush=True)


def run_eval_multiseed(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    _warmup_numba()

    s_idx = int(args.seed_idx)
    ctrls = {
        m: _load_controller(args.out_dir, m, s_idx, device)
        for m in ("mlp", "static_gnn", "dynamic_gnn", "dynamic_gnn_eff")
    }
    suites = build_gate_suites(smoke=bool(args.smoke))
    target_suites = ("Vortex25_2s", "DEM25_2s", "Real-A_2s", "Real-C_2s")
    out: Dict[str, Any] = {"seed_idx": s_idx, "train_seed": TRAIN_SEEDS[s_idx], "suites": {}}

    for sname in target_suites:
        cfg = suites[sname]
        insts = cfg["instances"]
        b_s = cfg["wall_budget_s"]

        def _r(mode: str, ctrl: Optional[Any]):
            def _fn(inst, sd):
                lg: List[Tuple[float, float]] = []
                p, _, meta = solve_ag_lns(
                    inst, mode=mode, controller=ctrl, device=device,
                    wall_budget_s=b_s, dp_warmstart_frac=0.15, tol_max=0.0,
                    seed=sd, anytime_log=lg,
                )
                return p, lg, meta
            return _fn

        runners = [
            ("Adaptive-ALNS", _r("adaptive_alns", None)),
            ("MLP-PPO", _r("mlp_ppo", ctrls["mlp"])),
            ("Static-GNN-PPO", _r("neural_static", ctrls["static_gnn"])),
            ("Dynamic-GNN-PPO (Eff)", _r("neural_dynamic", ctrls["dynamic_gnn_eff"])),
            ("Dynamic-GNN-PPO", _r("neural_dynamic", ctrls["dynamic_gnn"])),
        ]
        out["suites"][sname] = evaluate_wallclock_lns_suite(
            sname, insts, runners, target_method="Dynamic-GNN-PPO",
            wall_budget_s=b_s, n_seeds=1, is_real=cfg["is_real"],
        )

    out_path = os.path.join(args.out_dir, f"multiseed_seed_{s_idx}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[MultiSeed seed={s_idx}] saved {out_path}", flush=True)


def run_aggregate_all(args: argparse.Namespace) -> None:
    merged: Dict[str, Any] = {}
    for wid in range(6):
        p = os.path.join(args.out_dir, f"eval_worker_{wid}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                merged.update(load_results(f))

    md: List[str] = [
        "# AG-LNS Controller Evaluation Report\n",
        "> **Scope Note**: All 6 controller classes share the identical `1-sweep / <=15%` DP warmstart, `Op0..Op3` library, `tol_max=0.0` acceptance, and feasibility checks. Target distributions, drift transitions, UAV kinematics, and conical FoV weights remain simulated.\n",
    ]

    # 1. Training trajectories across 4 seeds
    md.append("## 1. Training Trajectories Across Seeds (Held-Out Val Budget = 1.5s vs Adaptive-ALNS)\n")
    md.append("| Model Type | Seed | ep=0 Val | Best Val (ep) | Final Val | Val ALNS | Best Adv | Final Adv |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    train_summary: Dict[str, Any] = {}
    for mt in ("mlp", "static_gnn", "dynamic_gnn", "dynamic_gnn_eff"):
        for s_idx, tsd in enumerate(TRAIN_SEEDS):
            lp = os.path.join(args.out_dir, "checkpoints", mt, f"seed_{s_idx}_log.json")
            if not os.path.exists(lp):
                continue
            with open(lp, encoding="utf-8") as f:
                lg = json.load(f)
            val_pts = [e for e in lg if "val_cos" in e]
            if not val_pts:
                continue
            e0 = val_pts[0]
            post_pts = [e for e in val_pts if e["episode"] > 0] or val_pts
            best_pt = max(post_pts, key=lambda e: e["val_advantage"])
            fin_pt = val_pts[-1]
            train_summary.setdefault(mt, []).append(
                {
                    "seed": tsd, "ep0_val": e0["val_cos"], "best_val": best_pt["val_cos"],
                    "best_ep": best_pt["episode"], "final_val": fin_pt["val_cos"],
                    "val_alns": e0["val_alns_cos"], "best_adv": best_pt["val_advantage"],
                    "final_adv": fin_pt["val_advantage"],
                }
            )
            md.append(
                f"| {mt} | {tsd} | {e0['val_cos']:.5f} | {best_pt['val_cos']:.5f} (ep {best_pt['episode']}) "
                f"| {fin_pt['val_cos']:.5f} | {e0['val_alns_cos']:.5f} "
                f"| {best_pt['val_advantage']:+.5f} | {fin_pt['val_advantage']:+.5f} |"
            )
    md.append("")

    # 2. Main Equal Wall-Clock & Real-DEM Tables
    md.append("## 2. Single-Checkpoint Full Suite Evaluations (Neural Models at seed_idx=0 / train_seed=101; see Section 3 for 4-Seed Averages)\n")
    order = [
        "Vortex25_2s", "DEM25_2s", "Smooth64_5s", "ZeroShot_100x100_8s",
        "Real-A_2s", "Real-A_4s", "Real-B_2s", "Real-B_4s", "Real-C_2s", "Real-C_4s",
        "Ablation_Ops_Real-A_2s", "Ablation_Ops_Smooth64_5s",
    ]
    for sname in order:
        if sname not in merged:
            continue
        s = merged[sname]
        md.append(
            f"## {sname} (n={s['n_instances']}, wall={s['wall_budget_s']}s, "
            f"Friedman chi2={s['friedman_chi2']:.2f}, p={s['friedman_p']:.3e})\n"
        )
        is_real = sname.startswith("Real-") or sname.startswith("Ablation_Ops_Real-")
        if is_real:
            md.append(
                "| Method | Strict COS ± Std | Warm (s) | Ret (s) | Overrun max | Pair Dist | FoV Ovl | Feas | Rank | W/T/L | Holm-p |\n"
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
            )
        else:
            md.append(
                "| Method | Strict COS ± Std | Warm (s) | Ret (s) | Overrun max | Feas | Rank | W/T/L | Holm-p |\n"
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
            )
        for m, r in s["methods"].items():
            wtl = f"{r['wins']}/{r['ties']}/{r['losses']}" if r["wins"] is not None else "—"
            hp = f"{r['holm_wilcoxon_p']:.4g}" if r["holm_wilcoxon_p"] is not None else "—"
            if is_real:
                pd_s = f"{r.get('pair_dist_m', 0.0):.1f}" if "pair_dist_m" in r else "—"
                ov_s = f"{r.get('fov_overlap_pct', 0.0):.1f}%" if "fov_overlap_pct" in r else "—"
                md.append(
                    f"| {m} | {r['cos_at_budget_mean']:.5f} ± {r['cos_at_budget_std']:.5f} "
                    f"| {r['warmstart_s_mean']:.3f} | {r['returned_s_mean']:.3f} | {r['overrun_s_max']:.3f} "
                    f"| {pd_s} | {ov_s} | {r['feasible_rate_pct']:.1f}% | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
                )
            else:
                md.append(
                    f"| {m} | {r['cos_at_budget_mean']:.5f} ± {r['cos_at_budget_std']:.5f} "
                    f"| {r['warmstart_s_mean']:.3f} | {r['returned_s_mean']:.3f} | {r['overrun_s_max']:.3f} "
                    f"| {r['feasible_rate_pct']:.1f}% | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
                )
        ck = next(iter(s["methods"].values()))["anytime_t"]
        md.append("\n**Anytime Trajectory (Strict t <= checkpoint)**\n")
        md.append("| Method | " + " | ".join(f"{t:.2f}s" for t in ck) + " |")
        md.append("| :--- | " + " | ".join([":---:"] * len(ck)) + " |")
        for m, r in s["methods"].items():
            if m == "AG-LNS (Flat-Terrain)":
                continue
            md.append("| " + m + " | " + " | ".join(f"{v:.5f}" for v in r["anytime_cos"]) + " |")
        if "AG-LNS (Flat-Terrain)" in s["methods"]:
            fr = s["methods"]["AG-LNS (Flat-Terrain)"]
            md.append(
                f"\n> **Flat-Terrain Counterfactual**: Raw True-LOS COS = `{fr['cos_at_budget_mean']:.5f}`, "
                f"Path-Only Resource Re-opt COS = `{fr.get('fixed_path_cos_mean', 0.0):.5f}`, "
                f"Wasted Unsupported Effort = `{fr.get('unsupported_effort_pct', 0.0):.1f}%`.\n"
            )
        op_rows = [(m, r) for m, r in s["methods"].items() if "mean_op_counts" in r]
        if op_rows:
            op_keys = ("Local-FBA", "Single-DP", "Coupled-Pair", "Escape")
            md.append("\n**Mean Operator Selection Counts / Accepts**\n")
            md.append("| Method | Op0 (Local-FBA) | Op1 (Single-DP) | Op2 (Coupled-Pair) | Op3 (Escape) |")
            md.append("| :--- | :---: | :---: | :---: | :---: |")
            for m, r in op_rows:
                mc = r["mean_op_counts"]
                ma = r["mean_op_accepts"]
                cells = [f"{mc.get(k, 0.0):.1f} ({ma.get(k, 0.0):.1f})" for k in op_keys]
                md.append(f"| {m} | " + " | ".join(cells) + " |")
        md.append("")

    # 3. Multi-seed summary
    ms_list = []
    for s_idx in range(4):
        mp = os.path.join(args.out_dir, f"multiseed_seed_{s_idx}.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                ms_list.append(json.load(f))
    if ms_list:
        md.append("## 3. Multi-Seed Stability Across Controllers (4 Independent Training Seeds {101, 202, 303, 404}; n=20 Vortex25/DEM25, n=15 Real-A/C, n_seeds=1 eval/seed)\n")
        md.append("| Suite (n) | Adaptive-ALNS | MLP-PPO (Mean ± Std) | Static-GNN-PPO (Mean ± Std) | Dynamic-GNN-Eff (Mean ± Std) | Dynamic-GNN-PPO (Mean ± Std) | Dyn > ALNS Seeds |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for sname in ("Vortex25_2s", "DEM25_2s", "Real-A_2s", "Real-C_2s"):
            alns_vals = [m["suites"][sname]["methods"]["Adaptive-ALNS"]["cos_at_budget_mean"] for m in ms_list if sname in m["suites"]]
            if not alns_vals:
                continue
            n_ms = ms_list[0]["suites"][sname].get("n_instances", "?")
            alns_m = float(np.mean(alns_vals))
            mlp_v = [m["suites"][sname]["methods"]["MLP-PPO"]["cos_at_budget_mean"] for m in ms_list if sname in m["suites"]]
            st_v = [m["suites"][sname]["methods"]["Static-GNN-PPO"]["cos_at_budget_mean"] for m in ms_list if sname in m["suites"]]
            has_eff = all("Dynamic-GNN-PPO (Eff)" in m["suites"][sname]["methods"] for m in ms_list if sname in m["suites"])
            eff_v = [m["suites"][sname]["methods"]["Dynamic-GNN-PPO (Eff)"]["cos_at_budget_mean"] for m in ms_list if sname in m["suites"]] if has_eff else []
            dy_v = [m["suites"][sname]["methods"]["Dynamic-GNN-PPO"]["cos_at_budget_mean"] for m in ms_list if sname in m["suites"]]
            win_cnt = sum(1 for dv, av in zip(dy_v, alns_vals) if dv > av + 1e-6)
            eff_str = f"{np.mean(eff_v):.5f} ± {np.std(eff_v):.5f}" if eff_v else "—"
            md.append(
                f"| {sname} (n={n_ms}) | {alns_m:.5f} | {np.mean(mlp_v):.5f} ± {np.std(mlp_v):.5f} "
                f"| {np.mean(st_v):.5f} ± {np.std(st_v):.5f} | {eff_str} "
                f"| {np.mean(dy_v):.5f} ± {np.std(dy_v):.5f} | {win_cnt}/{len(dy_v)} |"
            )
        md.append("")

    full_summary = {"train": train_summary, "suites": merged, "multiseed": ms_list}
    with open(os.path.join(args.out_dir, "lns_summary.json"), "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    with open(os.path.join(args.out_dir, "lns_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[Aggregate All] wrote {os.path.join(args.out_dir, 'lns_tables.md')}", flush=True)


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
                p, _, meta = solve_ag_lns(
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
            sname, cfg["instances"], _runners(cfg["wall_budget_s"]),
            target_method="Adaptive-ALNS (tol=0.004)", wall_budget_s=cfg["wall_budget_s"],
            n_seeds=cfg["n_seeds"], is_real=cfg["is_real"],
        )
        out[sname] = res
        print(f"[Gate worker {args.worker_id}] finished {sname} in {time.perf_counter() - t0:.1f}s", flush=True)

    out_path = os.path.join(args.out_dir, f"gate_worker_{args.worker_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


def aggregate_non_neural_gate(args: argparse.Namespace) -> None:
    merged: Dict[str, Any] = {}
    for wid in range(args.num_workers):
        p = os.path.join(args.out_dir, f"gate_worker_{wid}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                merged.update(load_results(f))
    with open(os.path.join(args.out_dir, "non_neural_gate.json"), "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["non_neural_gate", "aggregate_gate", "train", "eval_worker", "eval_multiseed", "aggregate_all"],
        required=True,
    )
    parser.add_argument("--model-type", choices=["dynamic_gnn", "static_gnn", "mlp", "dynamic_gnn_eff"], default="dynamic_gnn")
    parser.add_argument("--seed-idx", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=112)
    parser.add_argument("--eval-every", type=int, default=16)
    parser.add_argument("--val-budget", type=float, default=1.5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=9)
    parser.add_argument("--suite-filter", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default=os.path.join("runs", "lns_branch"))
    args = parser.parse_args()

    if args.stage == "non_neural_gate":
        run_non_neural_gate_worker(args)
    elif args.stage == "aggregate_gate":
        aggregate_non_neural_gate(args)
    elif args.stage == "train":
        run_train(args)
    elif args.stage == "eval_worker":
        run_eval_worker(args)
    elif args.stage == "eval_multiseed":
        run_eval_multiseed(args)
    elif args.stage == "aggregate_all":
        run_aggregate_all(args)


if __name__ == "__main__":
    main()
