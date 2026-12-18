"""Publication-Critical P1 Experimental Suite for DyNA-Search (IEEE TEVC / T-ASE / ESWA).

Covers all 5 P1 experiments:
  1. Equal Wall-Clock Time Budget & Anytime Convergence Curves (`wall_budget_s`)
  2. Classical Search-Theory FAB Baselines (`FAB-Pointwise` and Horizon-DP `FAB-DP`)
  3. Uniform Random Perturbation + Identical FBA-BSRR Repair (`Random-Perturb`, `Heuristic-Perturb`)
  4. Multi-Seed Training Stability Verification (4 independent PPO + NGASP training seeds)
  5. Unseen Held-Out Generalization Suites (fresh scales, obstacles, steep DEM relief, smooth turns)

Usage:
  # Stage 1: Train 1 independent seed (run --seed-idx 0..3 in parallel across 4 GPUs)
  PYTHONPATH=. python -u scripts/run_p1_experiments.py --stage train-seed --seed-idx 0 --gpu 0 --out-dir runs/p1_journal

  # Stage 2: Run P1 evaluation workers (--worker-id 0..3 across idle GPUs)
  PYTHONPATH=. python -u scripts/run_p1_experiments.py --stage eval-worker --worker-id 0 --gpu 0 --out-dir runs/p1_journal

  # Stage 3: Aggregate P1 statistical tables & JSON
  PYTHONPATH=. python -u scripts/run_p1_experiments.py --stage aggregate --out-dir runs/p1_journal
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
import torch

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.models.gnn import DynamicSearchGNN, StaticNGASPNet
from dyna_search.solvers.absrr import (
    solve_heuristic_perturb_repair,
    solve_perturbative_aco,
    solve_random_perturb_repair,
)
from dyna_search.solvers.baselines import (
    solve_acs,
    solve_cmv,
    solve_dacs,
    solve_fab_dp,
    solve_fab_pointwise,
    solve_greedy_vis,
    solve_pdg,
)
from dyna_search.solvers.dyna_solver import solve_dyna_search, solve_ngasp
from dyna_search.solvers.feasibility import check_plan_feasibility
from dyna_search.training.ppo import (
    PPOConfig,
    train_dyna_search_ppo,
    train_ngasp_reinforce,
)


TRAIN_SEEDS = [101, 202, 303, 404]


def build_train_sampler():
    def train_sampler(s: int):
        rng = np.random.default_rng(s)
        use_dem = bool(rng.random() < 0.35)
        use_smooth = bool(rng.random() < 0.25)
        n = int(rng.choice([16, 20, 24, 28]))
        K = int(rng.choice([1, 2, 3, 4]))
        T = int(rng.choice([30, 40, 50]))
        dmode = str(rng.choice(["uniform", "shear", "vortex"]))
        dstr = float(rng.uniform(1.5, 3.0))
        het = bool(K >= 2 and rng.random() < 0.55)
        Q = int(rng.choice([2, 3, 5]))
        modes = int(rng.choice([3, 4, 5]))
        turn_lim = 60.0 if use_smooth else None
        if use_dem:
            return generate_ma_ospv_instance(
                grid_h=n, grid_w=n, horizon=T, num_agents=K, heterogeneous=het,
                cell_size=30.0, alpha=43.5 if use_smooth else 45.0, nu=115.0, obstacle_ratio=0.0,
                num_modes=modes, drift_mode=dmode, drift_strength=dstr, effort_budget=Q,
                sensor_gain=0.8, use_25d_dem=True, dem_relief_m=220.0,
                uav_altitude_agl=60.0, fov_half_angle_deg=68.0, max_turn_deg=turn_lim, seed=s,
            )
        return generate_ma_ospv_instance(
            grid_h=n, grid_w=n, horizon=T, num_agents=K, heterogeneous=het,
            num_modes=modes, drift_mode=dmode, drift_strength=dstr, effort_budget=Q,
            alpha=1.45 if use_smooth else 1.5, nu=2.6,
            sensor_gain=float(rng.uniform(0.08, 0.20)), max_turn_deg=turn_lim, seed=s,
        )
    return train_sampler


def build_val_instances():
    return [
        generate_ma_ospv_instance(
            grid_h=24, grid_w=24, horizon=45, num_agents=3, heterogeneous=True,
            num_modes=4, drift_mode="vortex", drift_strength=2.5, effort_budget=3,
            sensor_gain=0.14, seed=500 + i,
        )
        for i in range(4)
    ] + [
        generate_ma_ospv_instance(
            grid_h=24, grid_w=24, horizon=45, num_agents=3, heterogeneous=True,
            cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
            num_modes=4, drift_mode="uniform", drift_strength=2.2, effort_budget=3,
            sensor_gain=0.8, use_25d_dem=True, dem_relief_m=220.0,
            uav_altitude_agl=60.0, fov_half_angle_deg=68.0, seed=600 + i,
        )
        for i in range(2)
    ] + [
        generate_ma_ospv_instance(
            grid_h=24, grid_w=24, horizon=45, num_agents=3, heterogeneous=True,
            num_modes=4, drift_mode="vortex", drift_strength=2.2, effort_budget=3,
            alpha=1.45, nu=2.8, sensor_gain=0.16, max_turn_deg=60.0, seed=650 + i,
        )
        for i in range(2)
    ]


def compute_stats_summary(
    per_instance_scores: Dict[str, List[float]],
    per_instance_times: Dict[str, List[float]],
    methods: List[str],
    target_method: str,
    extra: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    n_inst = len(per_instance_scores[methods[0]])
    mat = np.column_stack([np.asarray(per_instance_scores[m], dtype=np.float64) for m in methods])
    ranks = np.array([rankdata(-row) for row in mat])
    avg_ranks = ranks.mean(axis=0)
    try:
        fried_stat, fried_p = friedmanchisquare(*[mat[:, j] for j in range(len(methods))])
        fried_stat, fried_p = float(fried_stat), float(fried_p)
    except Exception:
        fried_stat, fried_p = float("nan"), float("nan")

    ours = np.asarray(per_instance_scores[target_method], dtype=np.float64)
    comp_methods = [m for m in methods if m != target_method]
    raw_pvals: Dict[str, float] = {}
    for m in comp_methods:
        other = np.asarray(per_instance_scores[m], dtype=np.float64)
        if np.any(np.abs(ours - other) > 1e-12):
            try:
                _, p = wilcoxon(ours, other, alternative="greater")
                raw_pvals[m] = float(p)
            except Exception:
                raw_pvals[m] = 1.0
        else:
            raw_pvals[m] = 1.0

    sorted_comp = sorted(comp_methods, key=lambda m: raw_pvals[m])
    holm_pvals: Dict[str, float] = {}
    running_max = 0.0
    m_comp = len(sorted_comp)
    for idx, m in enumerate(sorted_comp):
        adj = min(1.0, raw_pvals[m] * (m_comp - idx))
        running_max = max(running_max, adj)
        holm_pvals[m] = running_max

    table: Dict[str, Any] = {}
    for j, m in enumerate(methods):
        arr = np.asarray(per_instance_scores[m], dtype=np.float64)
        t_arr = np.asarray(per_instance_times[m], dtype=np.float64)
        wins = int(np.sum(ours > arr + 1e-9)) if m != target_method else None
        ties = int(np.sum(np.abs(ours - arr) <= 1e-9)) if m != target_method else None
        losses = int(np.sum(ours < arr - 1e-9)) if m != target_method else None
        rec = dict(
            cos_mean=float(arr.mean()),
            cos_std=float(arr.std()),
            time_s=float(t_arr.mean()),
            friedman_rank=float(avg_ranks[j]),
            wins=wins,
            ties=ties,
            losses=losses,
            raw_wilcoxon_p=raw_pvals.get(m),
            holm_wilcoxon_p=holm_pvals.get(m),
        )
        if extra and m in extra:
            rec.update(extra[m])
        table[m] = rec

    return dict(
        n_instances=n_inst,
        target_method=target_method,
        friedman_chi2=fried_stat,
        friedman_p=fried_p,
        methods=table,
        per_instance_scores=per_instance_scores,
    )


def _sample_anytime(log: List[Tuple[float, float]], checkpoints: List[float]) -> List[float]:
    if not log:
        return [0.0] * len(checkpoints)
    vals: List[float] = []
    for t_c in checkpoints:
        best = 0.0
        for t_l, c_l in log:
            if t_l <= t_c + 1e-9:
                if c_l > best:
                    best = c_l
            else:
                break
        vals.append(float(best))
    return vals


def evaluate_method_suite(
    suite_name: str,
    instances: List,
    runners: List[Tuple[str, Callable[[Any, int], Tuple[Any, List[Tuple[float, float]]]]]],
    target_method: str = "DyNA-Search (Ours)",
    n_seeds: int = 1,
    wall_budget_s: Optional[float] = None,
) -> Dict[str, Any]:
    methods = [r[0] for r in runners]
    per_inst_scores: Dict[str, List[float]] = {m: [] for m in methods}
    per_inst_times: Dict[str, List[float]] = {m: [] for m in methods}
    raw_cos_by_method: Dict[str, List[float]] = {m: [] for m in methods}
    last_accept_by_method: Dict[str, List[float]] = {m: [] for m in methods}
    max_mismatch_by_method: Dict[str, float] = {m: 0.0 for m in methods}
    within_budget_ok: Dict[str, int] = {m: 0 for m in methods}
    feas_ok: Dict[str, int] = {m: 0 for m in methods}
    feas_tot: Dict[str, int] = {m: 0 for m in methods}
    max_turn: Dict[str, float] = {m: 0.0 for m in methods}
    turn_viols: Dict[str, int] = {m: 0 for m in methods}
    stalls: Dict[str, int] = {m: 0 for m in methods}

    ckpts = (
        [wall_budget_s * f for f in (0.1, 0.25, 0.5, 0.75, 1.0)]
        if wall_budget_s is not None
        else []
    )
    anytime_accum: Dict[str, List[List[float]]] = {m: [] for m in methods}
    per_instance_records: List[Dict[str, Any]] = []
    has_turn = any(inst.max_turn_deg is not None for inst in instances)

    for idx, inst in enumerate(instances):
        for m, run_fn in runners:
            sc_l, tm_l, raw_l = [], [], []
            for sd in range(n_seeds):
                seed = 5000 + 1000 * sd + idx
                t0 = time.perf_counter()
                plan, alog = run_fn(inst, seed)
                dt = time.perf_counter() - t0
                rep = check_plan_feasibility(inst, plan, check_efforts=True)
                feas_tot[m] += 1
                if rep.feasible:
                    feas_ok[m] += 1
                if rep.max_turn_deg > max_turn[m]:
                    max_turn[m] = float(rep.max_turn_deg)
                turn_viols[m] += int(rep.num_turn_violations)
                stalls[m] += int(rep.num_stalls)

                raw_cos = float(plan.cos)
                alog_clean = [(float(t_l), float(c_l)) for (t_l, c_l) in alog]
                if wall_budget_s is not None:
                    alog_within = [
                        (t_l, c_l) for (t_l, c_l) in alog_clean if t_l <= float(wall_budget_s) + 1e-9
                    ]
                    strict_cos = float(alog_within[-1][1]) if alog_within else 0.0
                    last_acc_t = (
                        float(alog_within[-1][0])
                        if alog_within
                        else (float(alog_clean[-1][0]) if alog_clean else float(dt))
                    )
                    effective_cos = strict_cos if rep.feasible else 0.0
                    cos_mismatch = abs(raw_cos - strict_cos)
                    if cos_mismatch > max_mismatch_by_method[m]:
                        max_mismatch_by_method[m] = float(cos_mismatch)
                    in_budget = bool(
                        alog_within
                        and last_acc_t <= float(wall_budget_s) + 1e-9
                        and cos_mismatch <= 1e-6
                    )
                    if in_budget:
                        within_budget_ok[m] += 1
                    else:
                        print(
                            f"[STRICT_CUTOFF_WARN] {suite_name} inst={idx} sd={sd} {m}: "
                            f"raw={raw_cos:.6f} strict={strict_cos:.6f} t_acc={last_acc_t:.4f}s dt={dt:.4f}s",
                            flush=True,
                        )
                    anytime_vals = _sample_anytime(alog_within, ckpts)
                    anytime_accum[m].append(anytime_vals)
                else:
                    strict_cos = raw_cos
                    last_acc_t = float(alog_clean[-1][0]) if alog_clean else float(dt)
                    effective_cos = raw_cos
                    cos_mismatch = 0.0
                    in_budget = True
                    anytime_vals = []

                sc_l.append(float(effective_cos))
                raw_l.append(float(raw_cos))
                tm_l.append(float(dt))
                last_accept_by_method[m].append(float(last_acc_t))

                if wall_budget_s is not None:
                    per_instance_records.append(
                        dict(
                            suite=suite_name,
                            wall_budget_s=float(wall_budget_s),
                            instance_idx=int(idx),
                            seed_idx=int(sd),
                            eval_seed=int(seed),
                            method=m,
                            strict_budget_cos=float(effective_cos),
                            raw_returned_cos=float(raw_cos),
                            log_cos_at_budget=float(strict_cos),
                            cos_mismatch=float(cos_mismatch),
                            runtime_s=float(dt),
                            last_accept_t_s=float(last_acc_t),
                            within_budget=bool(in_budget),
                            feasible=bool(rep.feasible),
                            max_turn_deg=float(rep.max_turn_deg),
                            turn_violations=int(rep.num_turn_violations),
                            stalls=int(rep.num_stalls),
                            num_log_events=int(len(alog_clean)),
                            anytime_t=ckpts,
                            anytime_cos=anytime_vals,
                            anytime_log=alog_clean,
                        )
                    )

            per_inst_scores[m].append(float(np.mean(sc_l)))
            raw_cos_by_method[m].append(float(np.mean(raw_l)))
            per_inst_times[m].append(float(np.mean(tm_l)))

    extra: Dict[str, Dict[str, Any]] = {}
    for m in methods:
        rec = dict(
            feasible_rate_pct=100.0 * feas_ok[m] / max(1, feas_tot[m]),
            feasible_runs=feas_ok[m],
            total_runs=feas_tot[m],
            max_turn_deg=max_turn[m],
            turn_violations=turn_viols[m],
            stalls=stalls[m],
        )
        if wall_budget_s is not None:
            rec["raw_returned_cos_mean"] = float(np.mean(raw_cos_by_method[m]))
            rec["mean_last_accept_t_s"] = float(np.mean(last_accept_by_method[m]))
            rec["max_last_accept_t_s"] = float(np.max(last_accept_by_method[m]))
            rec["max_runtime_s"] = float(max(r["runtime_s"] for r in per_instance_records if r["method"] == m))
            rec["within_budget_runs"] = int(within_budget_ok[m])
            rec["max_cos_mismatch"] = float(max_mismatch_by_method[m])
        if ckpts and anytime_accum[m]:
            rec["anytime_t"] = ckpts
            rec["anytime_cos"] = np.mean(np.asarray(anytime_accum[m], dtype=np.float64), axis=0).tolist()
        extra[m] = rec

    if target_method in per_inst_scores and len(methods) >= 2:
        summary = compute_stats_summary(
            per_inst_scores, per_inst_times, methods, target_method=target_method, extra=extra
        )
    else:
        summary = dict(
            n_instances=len(instances),
            target_method=target_method,
            friedman_chi2=float("nan"),
            friedman_p=float("nan"),
            methods={
                m: dict(
                    cos_mean=float(np.mean(per_inst_scores[m])),
                    cos_std=float(np.std(per_inst_scores[m])),
                    time_s=float(np.mean(per_inst_times[m])),
                    friedman_rank=float("nan"),
                    wins=None,
                    ties=None,
                    losses=None,
                    raw_wilcoxon_p=None,
                    holm_wilcoxon_p=None,
                    **extra.get(m, {}),
                )
                for m in methods
            },
            per_instance_scores=per_inst_scores,
        )
    summary["has_turn_limit"] = has_turn
    summary["wall_budget_s"] = wall_budget_s
    if wall_budget_s is not None:
        summary["per_instance_records"] = per_instance_records
    print(
        f"[{suite_name}] n={len(instances)}, seeds={n_seeds}, wall={wall_budget_s} | "
        f"Friedman chi2={summary['friedman_chi2']:.2f}, p={summary['friedman_p']:.2e}",
        flush=True,
    )
    return summary


def _merge_patched_wallclock_suite(
    existing_suite: Dict[str, Any],
    patched_suite: Dict[str, Any],
    method_order: List[str],
    target_method: str = "DyNA-Search (Ours)",
) -> Dict[str, Any]:
    """Replace only selected methods in a wall-clock suite and recompute full suite statistics."""
    patched_recs = patched_suite.get("per_instance_records", [])
    replaced_methods = {r["method"] for r in patched_recs}
    kept_recs = [
        r for r in existing_suite.get("per_instance_records", []) if r["method"] not in replaced_methods
    ]
    all_recs = kept_recs + patched_recs
    rank_map = {m: i for i, m in enumerate(method_order)}
    all_recs.sort(key=lambda r: (int(r["instance_idx"]), rank_map[r["method"]], int(r["seed_idx"])))

    n_inst = int(existing_suite["n_instances"])
    wall_budget_s = float(existing_suite["wall_budget_s"])
    ckpts = [wall_budget_s * f for f in (0.1, 0.25, 0.5, 0.75, 1.0)]

    by_m_inst: Dict[str, Dict[int, List[Dict[str, Any]]]] = {m: {} for m in method_order}
    for r in all_recs:
        by_m_inst[r["method"]].setdefault(int(r["instance_idx"]), []).append(r)

    per_inst_scores: Dict[str, List[float]] = {m: [] for m in method_order}
    per_inst_times: Dict[str, List[float]] = {m: [] for m in method_order}
    extra: Dict[str, Dict[str, Any]] = {}

    for m in method_order:
        inst_map = by_m_inst[m]
        if len(inst_map) != n_inst:
            raise ValueError(f"Expected {n_inst} instances for {m}, found {len(inst_map)}")
        raw_means: List[float] = []
        m_recs: List[Dict[str, Any]] = []
        for idx in range(n_inst):
            recs_i = inst_map[idx]
            per_inst_scores[m].append(float(np.mean([r["strict_budget_cos"] for r in recs_i])))
            per_inst_times[m].append(float(np.mean([r["runtime_s"] for r in recs_i])))
            raw_means.append(float(np.mean([r["raw_returned_cos"] for r in recs_i])))
            m_recs.extend(recs_i)

        extra[m] = dict(
            feasible_rate_pct=100.0 * sum(1 for r in m_recs if r["feasible"]) / max(1, len(m_recs)),
            feasible_runs=sum(1 for r in m_recs if r["feasible"]),
            total_runs=len(m_recs),
            max_turn_deg=float(max(r["max_turn_deg"] for r in m_recs)),
            turn_violations=int(sum(r["turn_violations"] for r in m_recs)),
            stalls=int(sum(r["stalls"] for r in m_recs)),
            raw_returned_cos_mean=float(np.mean(raw_means)),
            mean_last_accept_t_s=float(np.mean([r["last_accept_t_s"] for r in m_recs])),
            max_last_accept_t_s=float(max(r["last_accept_t_s"] for r in m_recs)),
            max_runtime_s=float(max(r["runtime_s"] for r in m_recs)),
            within_budget_runs=int(sum(1 for r in m_recs if r["within_budget"])),
            max_cos_mismatch=float(max(r["cos_mismatch"] for r in m_recs)),
            anytime_t=ckpts,
            anytime_cos=np.mean(
                np.asarray([r["anytime_cos"] for r in m_recs], dtype=np.float64), axis=0
            ).tolist(),
        )

    merged_suite = compute_stats_summary(
        per_inst_scores, per_inst_times, method_order, target_method=target_method, extra=extra
    )
    merged_suite["has_turn_limit"] = bool(existing_suite.get("has_turn_limit"))
    merged_suite["wall_budget_s"] = wall_budget_s
    merged_suite["per_instance_records"] = all_recs
    return merged_suite


def load_models(out_dir: str, seed_idx: int, device: torch.device):
    sdir = os.path.join(out_dir, "seeds", f"seed_{seed_idx}")
    dyna_p = os.path.join(sdir, "dyna_best.pt")
    ng_p = os.path.join(sdir, "ngasp.pt")
    if not os.path.exists(dyna_p):
        dyna_p = os.path.join("runs", "final_journal", "dyna_best.pt")
    if not os.path.exists(ng_p):
        ng_p = os.path.join("runs", "final_journal", "ngasp.pt")
    dyna_m = DynamicSearchGNN(hidden_dim=32, num_layers=6, logit_scale=3.0).to(device)
    dyna_m.load_state_dict(torch.load(dyna_p, map_location=device, weights_only=True))
    ng_m = StaticNGASPNet(hidden_dim=32, num_layers=12).to(device)
    ng_m.load_state_dict(torch.load(ng_p, map_location=device, weights_only=True))
    return dyna_m, ng_m


def run_train_seed(args) -> None:
    s_idx = int(args.seed_idx)
    t_seed = TRAIN_SEEDS[s_idx]
    sdir = os.path.join(args.out_dir, "seeds", f"seed_{s_idx}")
    os.makedirs(sdir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)

    torch.manual_seed(t_seed)
    np.random.seed(t_seed)

    train_sampler = build_train_sampler()
    val_instances = build_val_instances()

    # Record Unguided baseline on exact val_instances before training
    ung_cos, ung_auc = [], []
    for vi, v_inst in enumerate(val_instances):
        for vsd in (1000, 2000):
            up, uh = solve_perturbative_aco(
                v_inst,
                num_iters=24,
                num_ants=8,
                rho=0.25,
                window_len=12,
                repair_sweeps=2,
                dp_warmstart=True,
                dp_warmstart_sweeps=3,
                seed=vsd + vi,
            )
            ung_cos.append(float(up.cos))
            ung_auc.append(float(np.mean(uh)))
    print(
        f"[Seed {s_idx} (seed={t_seed})] Val Unguided baseline: COS={np.mean(ung_cos):.5f}, AUC={np.mean(ung_auc):.5f}",
        flush=True,
    )

    dyna_model = DynamicSearchGNN(hidden_dim=32, num_layers=6, logit_scale=3.0).to(device)
    ppo_cfg = PPOConfig(
        lr=6e-4, lr_min=6e-5, clip_eps=0.18, ppo_epochs=4, batch_episodes=4, target_kl=0.03,
        entropy_coef=0.02, kl_base_coef=0.008, gamma_neural=1.4,
        num_macro_steps=6, inner_iters=4, num_ants=8, num_epochs=4, window_len=12, repair_sweeps=2,
        dp_warmstart=True, dp_warmstart_sweeps=3, dp_escape_every=0,
    )
    ckpt_dyna = os.path.join(sdir, "dyna_best.pt")
    dyna_model, logs = train_dyna_search_ppo(
        dyna_model, train_sampler, val_instances, ppo_cfg, device=device,
        num_episodes=args.episodes, eval_every=24, save_path=ckpt_dyna, seed=t_seed,
    )
    with open(os.path.join(sdir, "ppo_logs.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed_idx": s_idx,
                "train_seed": t_seed,
                "val_unguided_cos": float(np.mean(ung_cos)),
                "val_unguided_auc": float(np.mean(ung_auc)),
                "logs": logs,
            },
            f,
            indent=2,
        )

    if not args.skip_ngasp:
        ngasp_model = StaticNGASPNet(hidden_dim=32, num_layers=12).to(device)
        ckpt_ng = os.path.join(sdir, "ngasp.pt")
        print(f"[Seed {s_idx}] Training StaticNGASPNet for {args.ngasp_episodes} episodes...", flush=True)
        train_ngasp_reinforce(
            ngasp_model, train_sampler, device=device,
            num_episodes=args.ngasp_episodes, num_ants=12, lr=3e-4, save_path=ckpt_ng, seed=t_seed + 700,
        )
    print(f"[Seed {s_idx}] Done -> {sdir}", flush=True)


def _warmup_numba_solvers(dyna_m, device, ng_m=None) -> None:
    """Trigger Numba JIT and PyTorch graph inference warmup before timed wall-clock runs."""
    for turn in (None, 60.0):
        w = generate_ma_ospv_instance(
            grid_h=12, grid_w=12, horizon=16, num_agents=2, heterogeneous=False,
            obstacle_ratio=0.05, num_modes=2, effort_budget=2, max_turn_deg=turn, seed=11,
        )
        solve_pdg(w, num_samples=2, seed=0)
        solve_fab_pointwise(w, max_sweeps=2, seed=0)
        solve_fab_dp(w, max_iters=2, seed=0)
        solve_perturbative_aco(w, num_iters=2, num_ants=2, window_len=6, repair_sweeps=1, seed=0)
        solve_dyna_search(w, dyna_m, device, num_macro_steps=2, inner_iters=1, num_ants=2, window_len=6, repair_sweeps=1, seed=0)
        if ng_m is not None:
            solve_ngasp(w, ng_m, device, num_iters=2, num_ants=2, seed=0)


def run_eval_worker(args) -> None:
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)

    os.makedirs(args.out_dir, exist_ok=True)
    dyna_m, ng_m = load_models(args.out_dir, seed_idx=0, device=device)
    _warmup_numba_solvers(dyna_m, device, ng_m=ng_m)

    wid = args.worker_id
    out: Dict[str, Any] = {}

    if wid == 0:
        # P1-1: STRICT EQUAL WALL-CLOCK BUDGET COMPARISON
        def _wc_runners(budget_s: float):
            def _cmv(inst, sd):
                t0 = time.perf_counter()
                p = solve_cmv(inst, competitive=True)
                dt = time.perf_counter() - t0
                return p, [(dt, float(p.cos))]

            def _pdg(inst, sd):
                lg = []
                p = solve_pdg(inst, temperature=0.25, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
                return p, lg

            def _acs(inst, sd):
                lg = []
                p, _ = solve_acs(inst, num_ants=12, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
                return p, lg

            def _dacs(inst, sd):
                lg = []
                p, _ = solve_dacs(inst, num_ants=12, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
                return p, lg

            def _ngasp(inst, sd):
                lg = []
                p, _ = solve_ngasp(inst, ng_m, device, num_ants=12, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
                return p, lg

            def _fab_pw(inst, sd):
                lg = []
                p, _ = solve_fab_pointwise(inst, max_sweeps=20, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
                return p, lg

            def _fab_dp(inst, sd):
                lg = []
                p, _ = solve_fab_dp(inst, max_iters=10, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
                return p, lg

            def _rnd(inst, sd):
                lg = []
                p, _ = solve_random_perturb_repair(inst, num_ants=4, window_len=12, repair_sweeps=2, dp_warmstart=True, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
                return p, lg

            def _ung(inst, sd):
                lg = []
                p, _, _ = solve_dyna_search(inst, None, device, inner_iters=2, num_ants=4, gamma_neural=0.0, window_len=12, repair_sweeps=2, dp_warmstart=True, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_escape_every=1, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
                return p, lg

            def _stat(inst, sd):
                lg = []
                p, _, _ = solve_dyna_search(inst, dyna_m, device, inner_iters=2, num_ants=4, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_escape_every=1, static_prior_only=True, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
                return p, lg

            def _dyna(inst, sd):
                lg = []
                p, _, _ = solve_dyna_search(inst, dyna_m, device, inner_iters=2, num_ants=4, gamma_neural=1.4, window_len=12, repair_sweeps=2, dp_warmstart=True, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_escape_every=1, static_prior_only=False, seed=sd, wall_budget_s=budget_s, anytime_log=lg)
                return p, lg

            all_runners = [
                ("CMV (ESWA'26)", _cmv),
                ("PDG", _pdg),
                ("ACS", _acs),
                ("DACS", _dacs),
                ("NGASP (TEVC'26)", _ngasp),
                ("Classical FAB-Pointwise", _fab_pw),
                ("Classical FAB-DP", _fab_dp),
                ("Random-Perturb + FBA", _rnd),
                ("Unguided A-BSRR", _ung),
                ("Static-Prior DyNA", _stat),
                ("DyNA-Search (Ours)", _dyna),
            ]
            if only_methods_set is not None:
                return [r for r in all_runners if r[0] in only_methods_set]
            return all_runners

        only_methods_set = (
            {m.strip() for m in args.only_methods.split(",") if m.strip()}
            if getattr(args, "only_methods", None)
            else None
        )
        full_method_order = [
            "CMV (ESWA'26)", "PDG", "ACS", "DACS", "NGASP (TEVC'26)",
            "Classical FAB-Pointwise", "Classical FAB-DP", "Random-Perturb + FBA",
            "Unguided A-BSRR", "Static-Prior DyNA", "DyNA-Search (Ours)",
        ]
        existing_w0: Dict[str, Any] = {}
        w0_path = os.path.join(args.out_dir, "p1_worker_0.json")
        if only_methods_set is not None:
            with open(w0_path, encoding="utf-8") as f:
                existing_w0 = json.load(f)

        wc_vortex = [
            generate_ma_ospv_instance(
                grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                num_modes=4, drift_mode="vortex", drift_strength=2.5, effort_budget=3,
                alpha=1.5, nu=2.6, sensor_gain=0.14, seed=4100 + i,
            )
            for i in range(20)
        ]
        res_vortex = evaluate_method_suite(
            "P1_WallClock_Vortex25_2s", wc_vortex, _wc_runners(2.0), n_seeds=2, wall_budget_s=2.0
        )
        out["P1_WallClock_Vortex25_2s"] = (
            _merge_patched_wallclock_suite(existing_w0["P1_WallClock_Vortex25_2s"], res_vortex, full_method_order)
            if only_methods_set is not None else res_vortex
        )

        wc_dem = [
            generate_ma_ospv_instance(
                grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
                num_modes=4, drift_mode="uniform", drift_strength=2.2, effort_budget=3,
                sensor_gain=0.8, use_25d_dem=True, dem_relief_m=220.0,
                uav_altitude_agl=60.0, fov_half_angle_deg=68.0, seed=4200 + i,
            )
            for i in range(20)
        ]
        res_dem = evaluate_method_suite(
            "P1_WallClock_DEM25_2s", wc_dem, _wc_runners(2.0), n_seeds=2, wall_budget_s=2.0
        )
        out["P1_WallClock_DEM25_2s"] = (
            _merge_patched_wallclock_suite(existing_w0["P1_WallClock_DEM25_2s"], res_dem, full_method_order)
            if only_methods_set is not None else res_dem
        )

        wc_smooth = [
            generate_ma_ospv_instance(
                grid_h=64, grid_w=64, horizon=75, num_agents=4, heterogeneous=True,
                obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
                effort_budget=4, alpha=1.45, nu=3.2, sensor_gain=0.22,
                max_turn_deg=60.0, seed=4300 + i,
            )
            for i in range(12)
        ]
        res_smooth = evaluate_method_suite(
            "P1_WallClock_Smooth64_5s", wc_smooth, _wc_runners(5.0), n_seeds=1, wall_budget_s=5.0
        )
        out["P1_WallClock_Smooth64_5s"] = (
            _merge_patched_wallclock_suite(existing_w0["P1_WallClock_Smooth64_5s"], res_smooth, full_method_order)
            if only_methods_set is not None else res_smooth
        )

    elif wid == 1:
        # P1-2 (Classical FAB) & P1-3 (Random/Heuristic Perturb + FBA-BSRR) LADDER
        def _ladder_runners(macro_steps=6, inner_iters=4, num_ants=8):
            tot_it = macro_steps * inner_iters
            return [
                ("Greedy-Vis", lambda inst, sd: (solve_greedy_vis(inst), [])),
                ("CMV (ESWA'26)", lambda inst, sd: (solve_cmv(inst, competitive=True), [])),
                ("Classical FAB-Pointwise", lambda inst, sd: (solve_fab_pointwise(inst, max_sweeps=25, seed=sd)[0], [])),
                ("Classical FAB-DP", lambda inst, sd: (solve_fab_dp(inst, max_iters=12, seed=sd)[0], [])),
                ("DyNA w/o DP-Init", lambda inst, sd: (solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, dp_warmstart=False, static_prior_only=False, seed=sd)[0], [])),
                ("Random-Perturb + FBA", lambda inst, sd: (solve_random_perturb_repair(inst, num_iters=tot_it, num_ants=num_ants, window_len=12, repair_sweeps=2, dp_warmstart=True, seed=sd)[0], [])),
                ("Heuristic-Perturb + FBA", lambda inst, sd: (solve_heuristic_perturb_repair(inst, num_iters=tot_it, num_ants=num_ants, window_len=12, repair_sweeps=2, dp_warmstart=True, seed=sd)[0], [])),
                ("Unguided A-BSRR", lambda inst, sd: (solve_perturbative_aco(inst, num_iters=tot_it, num_ants=num_ants, window_len=12, repair_sweeps=2, dp_warmstart=True, seed=sd)[0], [])),
                ("Static-Prior DyNA", lambda inst, sd: (solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, dp_warmstart=True, static_prior_only=True, seed=sd)[0], [])),
                ("DyNA-Search (Ours)", lambda inst, sd: (solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, dp_warmstart=True, static_prior_only=False, seed=sd)[0], [])),
            ]

        s2_sub = [
            generate_ma_ospv_instance(
                grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                num_modes=4, drift_mode="vortex", drift_strength=2.5, effort_budget=3,
                alpha=1.5, nu=2.6, sensor_gain=0.14, seed=1200 + i,
            )
            for i in range(25)
        ]
        out["P1_FAB_Ladder_Suite2_Vortex"] = evaluate_method_suite(
            "P1_FAB_Ladder_Suite2_Vortex", s2_sub, _ladder_runners(6, 4, 8), n_seeds=2
        )

        s4_sub = [
            generate_ma_ospv_instance(
                grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
                num_modes=4, drift_mode="uniform", drift_strength=2.2, effort_budget=3,
                sensor_gain=0.8, use_25d_dem=True, dem_relief_m=220.0,
                uav_altitude_agl=60.0, fov_half_angle_deg=68.0, seed=1400 + i,
            )
            for i in range(25)
        ]
        out["P1_FAB_Ladder_Suite4_DEM25D"] = evaluate_method_suite(
            "P1_FAB_Ladder_Suite4_DEM25D", s4_sub, _ladder_runners(6, 4, 8), n_seeds=2
        )

    elif wid == 2:
        # P1-5: COMPLETELY UNSEEN HELD-OUT OOD GENERALIZATION SUITES
        def _unseen_runners(macro_steps=6, inner_iters=4, num_ants=6):
            tot_it = macro_steps * inner_iters
            return [
                ("PDG", lambda inst, sd: (solve_pdg(inst, num_samples=16, seed=sd), [])),
                ("CMV (ESWA'26)", lambda inst, sd: (solve_cmv(inst, competitive=True), [])),
                ("Greedy-Vis", lambda inst, sd: (solve_greedy_vis(inst), [])),
                ("ACS", lambda inst, sd: (solve_acs(inst, num_iters=tot_it, num_ants=num_ants, seed=sd)[0], [])),
                ("DACS", lambda inst, sd: (solve_dacs(inst, num_iters=tot_it, num_ants=num_ants, seed=sd)[0], [])),
                ("NGASP (TEVC'26)", lambda inst, sd: (solve_ngasp(inst, ng_m, device, num_iters=tot_it, num_ants=num_ants, seed=sd)[0], [])),
                ("Classical FAB-DP", lambda inst, sd: (solve_fab_dp(inst, max_iters=10, seed=sd)[0], [])),
                ("Random-Perturb + FBA", lambda inst, sd: (solve_random_perturb_repair(inst, num_iters=tot_it, num_ants=num_ants, window_len=12, dp_warmstart=True, seed=sd)[0], [])),
                ("Unguided A-BSRR", lambda inst, sd: (solve_perturbative_aco(inst, num_iters=tot_it, num_ants=num_ants, window_len=12, dp_warmstart=True, seed=sd)[0], [])),
                ("Static-Prior DyNA", lambda inst, sd: (solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, dp_warmstart=True, static_prior_only=True, seed=sd)[0], [])),
                ("DyNA-Search (Ours)", lambda inst, sd: (solve_dyna_search(inst, dyna_m, device, num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants, gamma_neural=1.4, window_len=12, dp_warmstart=True, static_prior_only=False, seed=sd)[0], [])),
            ]

        unseen_a = [
            generate_ma_ospv_instance(
                grid_h=36, grid_w=36, horizon=55, num_agents=4, heterogeneous=True,
                obstacle_ratio=0.08, num_modes=5, drift_mode="shear", drift_strength=2.6,
                effort_budget=2, alpha=1.45, nu=2.9, sensor_gain=0.19,
                max_turn_deg=60.0, seed=9000 + i,
            )
            for i in range(15)
        ]
        out["P1_UnseenA_Archipelago_36x36_K4"] = evaluate_method_suite(
            "P1_UnseenA_Archipelago_36x36_K4", unseen_a, _unseen_runners(6, 4, 6), n_seeds=2
        )

        unseen_b = [
            generate_ma_ospv_instance(
                grid_h=40, grid_w=40, horizon=55, num_agents=4, heterogeneous=True,
                cell_size=30.0, alpha=43.5, nu=120.0, obstacle_ratio=0.0,
                num_modes=5, drift_mode="vortex", drift_strength=2.3, effort_budget=3,
                sensor_gain=0.95, use_25d_dem=True, dem_relief_m=280.0,
                uav_altitude_agl=60.0, fov_half_angle_deg=66.0, max_turn_deg=55.0, seed=9100 + i,
            )
            for i in range(15)
        ]
        out["P1_UnseenB_AlpineDEM_40x40_K4"] = evaluate_method_suite(
            "P1_UnseenB_AlpineDEM_40x40_K4", unseen_b, _unseen_runners(6, 4, 6), n_seeds=2
        )

        unseen_c = [
            generate_ma_ospv_instance(
                grid_h=72, grid_w=72, horizon=65, num_agents=6, heterogeneous=True,
                obstacle_ratio=0.06, num_modes=6, drift_mode="shear", drift_strength=2.8,
                effort_budget=3, alpha=1.45, nu=3.4, sensor_gain=0.22,
                max_turn_deg=60.0, seed=9200 + i,
            )
            for i in range(10)
        ]
        out["P1_UnseenC_ZeroShot_72x72_K6"] = evaluate_method_suite(
            "P1_UnseenC_ZeroShot_72x72_K6", unseen_c, _unseen_runners(6, 4, 6), n_seeds=1
        )

    elif wid == 3:
        # P1-4: MULTI-SEED TRAINING STABILITY EVALUATION ACROSS ALL TRAINED SEEDS
        loaded_seeds: List[Tuple[int, DynamicSearchGNN, StaticNGASPNet]] = []
        for si in range(len(TRAIN_SEEDS)):
            sdir = os.path.join(args.out_dir, "seeds", f"seed_{si}")
            dp = os.path.join(sdir, "dyna_best.pt")
            np_p = os.path.join(sdir, "ngasp.pt")
            if os.path.exists(dp):
                dm = DynamicSearchGNN(hidden_dim=32, num_layers=6, logit_scale=3.0).to(device)
                dm.load_state_dict(torch.load(dp, map_location=device, weights_only=True))
                nm = StaticNGASPNet(hidden_dim=32, num_layers=12).to(device)
                if os.path.exists(np_p):
                    nm.load_state_dict(torch.load(np_p, map_location=device, weights_only=True))
                else:
                    nm = ng_m
                loaded_seeds.append((si, dm, nm))

        eval_sets = {
            "MultiSeed_Suite2_Vortex25": [
                generate_ma_ospv_instance(
                    grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                    num_modes=4, drift_mode="vortex", drift_strength=2.5, effort_budget=3,
                    alpha=1.5, nu=2.6, sensor_gain=0.14, seed=1200 + i,
                )
                for i in range(15)
            ],
            "MultiSeed_Suite4_DEM25": [
                generate_ma_ospv_instance(
                    grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                    cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
                    num_modes=4, drift_mode="uniform", drift_strength=2.2, effort_budget=3,
                    sensor_gain=0.8, use_25d_dem=True, dem_relief_m=220.0,
                    uav_altitude_agl=60.0, fov_half_angle_deg=68.0, seed=1400 + i,
                )
                for i in range(15)
            ],
            "MultiSeed_UnseenA_36x36_Smooth": [
                generate_ma_ospv_instance(
                    grid_h=36, grid_w=36, horizon=55, num_agents=4, heterogeneous=True,
                    obstacle_ratio=0.08, num_modes=5, drift_mode="shear", drift_strength=2.6,
                    effort_budget=2, alpha=1.45, nu=2.9, sensor_gain=0.19,
                    max_turn_deg=60.0, seed=9000 + i,
                )
                for i in range(12)
            ],
        }

        stability_out: Dict[str, Any] = {}
        for sname, insts in eval_sets.items():
            # Fixed baseline comparisons
            ung_scores = [
                float(solve_perturbative_aco(inst, num_iters=24, num_ants=6, window_len=12, dp_warmstart=True, seed=7000 + idx)[0].cos)
                for idx, inst in enumerate(insts)
            ]
            fab_scores = [
                float(solve_fab_dp(inst, max_iters=10, seed=7000 + idx)[0].cos)
                for idx, inst in enumerate(insts)
            ]
            per_seed_dyna, per_seed_stat, per_seed_ngasp = [], [], []
            for si, dm, nm in loaded_seeds:
                d_sc = [
                    float(solve_dyna_search(inst, dm, device, num_macro_steps=6, inner_iters=4, num_ants=6, gamma_neural=1.4, window_len=12, dp_warmstart=True, static_prior_only=False, seed=7000 + idx)[0].cos)
                    for idx, inst in enumerate(insts)
                ]
                s_sc = [
                    float(solve_dyna_search(inst, dm, device, num_macro_steps=6, inner_iters=4, num_ants=6, gamma_neural=1.4, window_len=12, dp_warmstart=True, static_prior_only=True, seed=7000 + idx)[0].cos)
                    for idx, inst in enumerate(insts)
                ]
                n_sc = [
                    float(solve_ngasp(inst, nm, device, num_iters=24, num_ants=6, seed=7000 + idx)[0].cos)
                    for idx, inst in enumerate(insts)
                ]
                per_seed_dyna.append(float(np.mean(d_sc)))
                per_seed_stat.append(float(np.mean(s_sc)))
                per_seed_ngasp.append(float(np.mean(n_sc)))
                print(
                    f"  [MultiSeed {sname} seed_idx={si}] DyNA={np.mean(d_sc):.5f} Static={np.mean(s_sc):.5f} "
                    f"Unguided={np.mean(ung_scores):.5f} FAB-DP={np.mean(fab_scores):.5f} NGASP={np.mean(n_sc):.5f}",
                    flush=True,
                )
            stability_out[sname] = dict(
                n_instances=len(insts),
                num_train_seeds=len(loaded_seeds),
                unguided_mean=float(np.mean(ung_scores)),
                fab_dp_mean=float(np.mean(fab_scores)),
                dyna_per_seed=per_seed_dyna,
                dyna_mean=float(np.mean(per_seed_dyna)),
                dyna_std=float(np.std(per_seed_dyna)),
                static_per_seed=per_seed_stat,
                static_mean=float(np.mean(per_seed_stat)),
                static_std=float(np.std(per_seed_stat)),
                ngasp_per_seed=per_seed_ngasp,
                ngasp_mean=float(np.mean(per_seed_ngasp)),
                ngasp_std=float(np.std(per_seed_ngasp)),
            )
        out["P1_MultiSeed_Stability"] = stability_out

    wpath = os.path.join(args.out_dir, f"p1_worker_{wid}.json")
    with open(wpath, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[P1 Worker {wid}] Saved {wpath}", flush=True)


def run_aggregate(args) -> None:
    merged: Dict[str, Any] = {}
    for wid in range(4):
        wpath = os.path.join(args.out_dir, f"p1_worker_{wid}.json")
        if os.path.exists(wpath):
            with open(wpath, encoding="utf-8") as f:
                merged.update(json.load(f))

    # Load all training seed curves
    seed_logs: Dict[str, Any] = {}
    for si in range(len(TRAIN_SEEDS)):
        p = os.path.join(args.out_dir, "seeds", f"seed_{si}", "ppo_logs.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                seed_logs[f"seed_{si}"] = json.load(f)

    summary_path = os.path.join(args.out_dir, "p1_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"train_seeds": seed_logs, "results": merged}, f, indent=2)

    # Export complete per-instance wall-clock records to CSV
    wc_rows: List[Dict[str, Any]] = []
    for key, sdata in merged.items():
        if isinstance(sdata, dict) and sdata.get("wall_budget_s") is not None and sdata.get("per_instance_records"):
            for rec in sdata["per_instance_records"]:
                avals = rec.get("anytime_cos", [])
                wc_rows.append(
                    dict(
                        suite=rec["suite"],
                        wall_budget_s=rec["wall_budget_s"],
                        instance_idx=rec["instance_idx"],
                        seed_idx=rec["seed_idx"],
                        eval_seed=rec["eval_seed"],
                        method=rec["method"],
                        strict_budget_cos=f"{rec['strict_budget_cos']:.10f}",
                        raw_returned_cos=f"{rec['raw_returned_cos']:.10f}",
                        cos_mismatch=f"{rec['cos_mismatch']:.3e}",
                        runtime_s=f"{rec['runtime_s']:.6f}",
                        last_accept_t_s=f"{rec['last_accept_t_s']:.6f}",
                        within_budget=rec["within_budget"],
                        feasible=rec["feasible"],
                        max_turn_deg=f"{rec['max_turn_deg']:.4f}",
                        turn_violations=rec["turn_violations"],
                        stalls=rec["stalls"],
                        num_log_events=rec["num_log_events"],
                        anytime_t10=f"{avals[0]:.10f}" if len(avals) > 0 else "",
                        anytime_t25=f"{avals[1]:.10f}" if len(avals) > 1 else "",
                        anytime_t50=f"{avals[2]:.10f}" if len(avals) > 2 else "",
                        anytime_t75=f"{avals[3]:.10f}" if len(avals) > 3 else "",
                        anytime_t100=f"{avals[4]:.10f}" if len(avals) > 4 else "",
                    )
                )
    if wc_rows:
        csv_path = os.path.join(args.out_dir, "wallclock_per_instance.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(wc_rows[0].keys()))
            writer.writeheader()
            writer.writerows(wc_rows)

    lines = ["# DyNA-Search P1 Critical Experiments (Equal Time, Classical FAB, Random-Perturb, Multi-Seed, Unseen)\n"]
    lines.extend([
        "Each ranked table uses n benchmark instances. Repeated solver seeds are averaged within each instance. "
        "Mean COS and population SD (ddof = 0) summarize the instance scores. Lower Friedman ranks are better.",
        "",
        "W/T/L counts wins, ties and losses of the reference method (dashes in its row) against each listed method "
        "with a tie tolerance of 1e-9. Holm-p adjusts one-sided paired Wilcoxon signed-rank tests "
        "(reference COS greater) across comparators within each table. No correction spans suites.",
        "",
        "In the training stability table, SD is over training-seed means. The final column counts training seeds "
        "whose mean DyNA COS exceeds the unguided mean by more than 1e-6. These counts are descriptive.",
    ])
    for key, sdata in merged.items():
        if key == "P1_MultiSeed_Stability":
            lines.append("\n## P1-4 Multi-Seed Training Stability (4 Independent PPO + NGASP Seeds)\n")
            lines.append("| Benchmark | FAB-DP | Unguided A-BSRR | NGASP (Mean ± Std) | Static-Prior (Mean ± Std) | DyNA-Search (Mean ± Std) | DyNA seeds > Unguided |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for bname, rec in sdata.items():
                wins_u = sum(1 for v in rec["dyna_per_seed"] if v > rec["unguided_mean"] + 1e-6)
                lines.append(
                    f"| {bname} (n={rec['n_instances']}) | {rec['fab_dp_mean']:.5f} | {rec['unguided_mean']:.5f} | "
                    f"{rec['ngasp_mean']:.5f} ± {rec['ngasp_std']:.5f} | {rec['static_mean']:.5f} ± {rec['static_std']:.5f} | "
                    f"{rec['dyna_mean']:.5f} ± {rec['dyna_std']:.5f} | {wins_u}/{rec['num_train_seeds']} |"
                )
            continue

        lines.append(
            f"\n## {key} (n={sdata['n_instances']}, wall={sdata.get('wall_budget_s')}, Friedman $\\chi^2={sdata['friedman_chi2']:.2f}$, $p={sdata['friedman_p']:.2e}$)\n"
        )
        has_turn = bool(sdata.get("has_turn_limit"))
        is_wc = sdata.get("wall_budget_s") is not None and any(
            "within_budget_runs" in r for r in sdata["methods"].values()
        )
        if has_turn and is_wc:
            lines.append("| Method | Strict Budget COS ± Std | Max Turn (°) | Feas Rate | Last Accept (s) | Runtime (s) | Rank | W/T/L | Holm-p |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        elif is_wc:
            lines.append("| Method | Strict Budget COS ± Std | Last Accept (s) | Runtime (s) | Rank | W/T/L | Holm-p |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        elif has_turn:
            lines.append("| Method | Mean COS ± Std | Max Turn (°) | Feas Rate | Time (s) | Rank | W/T/L | Holm-p |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| Method | Mean COS ± Std | Time (s) | Rank | W/T/L | Holm-p |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

        for m, r in sdata["methods"].items():
            wtl = f"{r['wins']}/{r['ties']}/{r['losses']}" if r["wins"] is not None else "—"
            hp = f"{r['holm_wilcoxon_p']:.4g}" if r["holm_wilcoxon_p"] is not None else "—"
            if has_turn and is_wc:
                lines.append(
                    f"| {m} | {r['cos_mean']:.5f} ± {r['cos_std']:.5f} | {r['max_turn_deg']:.2f}° | "
                    f"{r['feasible_rate_pct']:.1f}% ({r['feasible_runs']}/{r['total_runs']}) | "
                    f"{r['mean_last_accept_t_s']:.3f} (max {r['max_last_accept_t_s']:.3f}) | "
                    f"{r['time_s']:.3f} | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
                )
            elif is_wc:
                lines.append(
                    f"| {m} | {r['cos_mean']:.5f} ± {r['cos_std']:.5f} | "
                    f"{r['mean_last_accept_t_s']:.3f} (max {r['max_last_accept_t_s']:.3f}) | "
                    f"{r['time_s']:.3f} | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
                )
            elif has_turn:
                lines.append(
                    f"| {m} | {r['cos_mean']:.5f} ± {r['cos_std']:.5f} | {r['max_turn_deg']:.2f}° | "
                    f"{r['feasible_rate_pct']:.1f}% ({r['feasible_runs']}/{r['total_runs']}) | {r['time_s']:.3f} | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
                )
            else:
                lines.append(
                    f"| {m} | {r['cos_mean']:.5f} ± {r['cos_std']:.5f} | {r['time_s']:.3f} | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
                )

        if is_wc:
            any_t = next((r.get("anytime_t") for r in sdata["methods"].values() if r.get("anytime_t")), None)
            if any_t:
                hdr_t = " | ".join(f"{t:.2f}s" for t in any_t)
                lines.append(f"\n**{key} Anytime Trajectory (Strict `t <= checkpoint`)**\n")
                lines.append(f"| Method | {hdr_t} |")
                lines.append("| :--- | " + " | ".join(":---:" for _ in any_t) + " |")
                for m, r in sdata["methods"].items():
                    ac = r.get("anytime_cos", [])
                    vals_s = " | ".join(f"{v:.5f}" for v in ac) if ac else " | ".join("—" for _ in any_t)
                    lines.append(f"| {m} | {vals_s} |")

    if seed_logs:
        lines.append("\n## P1-4 Validation Training Trajectory Across Independent Seeds\n")
        lines.append("| Train Seed | Val Unguided | ep=0 COS | ep=48 COS | ep=96 COS | ep=144 COS | Final ep COS | Final Entropy |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for sname, srec in seed_logs.items():
            by_ep = {x["episode"]: x for x in srec["logs"]}
            max_ep = max(by_ep.keys()) if by_ep else 0
            def _v(ep):
                return f"{by_ep[ep]['val_final_cos']:.5f}" if ep in by_ep and "val_final_cos" in by_ep[ep] else "—"
            ent_s = f"{by_ep[max_ep].get('entropy', 0.0):.3f}" if max_ep in by_ep else "—"
            lines.append(
                f"| {sname} ({srec['train_seed']}) | {srec['val_unguided_cos']:.5f} | {_v(0)} | {_v(48)} | {_v(96)} | {_v(144)} | {_v(max_ep)} | {ent_s} |"
            )

    md_text = "\n".join(lines)
    md_path = os.path.join(args.out_dir, "p1_tables.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(md_text, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train-seed", "eval-worker", "aggregate"], required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed-idx", type=int, default=0)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=192)
    parser.add_argument("--ngasp-episodes", type=int, default=280)
    parser.add_argument("--skip-ngasp", action="store_true")
    parser.add_argument("--only-methods", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="runs/p1_journal")
    args = parser.parse_args()

    if args.stage == "train-seed":
        run_train_seed(args)
    elif args.stage == "eval-worker":
        run_eval_worker(args)
    else:
        run_aggregate(args)


if __name__ == "__main__":
    main()
