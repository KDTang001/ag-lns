"""Publication-Grade Journal Experimental Suite for DyNA-Search (IEEE TEVC / ESWA).

Includes:
  - Stage 'train': Stabilized Batch-Accumulated Semi-MDP PPO (4-instance gradient accumulation,
    lr=5e-4 -> 5e-5, KL early stopping, entropy=0.018, warmup-gated checkpointing) + StaticNGASPNet REINFORCE baseline.
  - Stage 'eval-worker --worker-id {0,1,2,3}': Parallel isolated evaluation across idle GPUs:
      * Worker 0: Exact MILP optimality gap (5x5 K=1 T=5 Q=2, 5x5 K=2 T=4 Q=1, n=15 x 3 seeds each)
                  + Suite 1 (OSPV-VI 18x18 K=1, n=30 x 3 seeds)
                  + Suite 5A/5B Smooth Kinematic Large-Scale Vortex & DEM25D (64x64 K=4, n=15 x 1 seed each)
      * Worker 1: Suite 2 (Hetero-Vortex 25x25 K=3, n=30 x 3 seeds)
                  + Full 7-Variant Component Ablation on Suite 2 (n=30 x 3 seeds)
      * Worker 2: Suite 4 (2.5D DEM + 3D LoS Occlusion 25x25 K=3, n=30 x 3 seeds)
                  + Full 7-Variant Component Ablation on Suite 4 (n=30 x 3 seeds)
      * Worker 3: Suite 3A (Zero-Shot 50x50 K=5, n=20 x 2 seeds)
                  + Suite 3B (Zero-Shot 100x100 K=8, n=10 x 1 seed)
                  + Suite 3C (OOD Tight Budget Q=1, n=30 x 2 seeds)
                  + Suite 3D (OOD Extreme Drift F=4.0, n=30 x 2 seeds)
  - Stage 'aggregate': Computes Friedman omnibus chi2/p, average Friedman ranks,
    pairwise Wilcoxon signed-rank tests with Holm-Bonferroni step-down correction,
    Win/Tie/Loss counts, and exports journal_summary.json + journal_tables.md!
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
import torch

from dyna_search.env.generators import (
    generate_ma_ospv_instance,
    generate_ngasp_suite_instance,
)
from dyna_search.models.gnn import DynamicSearchGNN, StaticNGASPNet
from dyna_search.solvers.absrr import solve_perturbative_aco
from dyna_search.solvers.baselines import (
    solve_acs,
    solve_cmv,
    solve_dacs,
    solve_greedy_vis,
    solve_pdg,
)
from dyna_search.solvers.dyna_solver import extract_ngasp_static_features, solve_dyna_search, solve_ngasp
from dyna_search.solvers.exact_milp import solve_exact_milp
from dyna_search.solvers.feasibility import check_plan_feasibility
from dyna_search.training.ppo import (
    PPOConfig,
    train_dyna_search_ppo,
    train_ngasp_reinforce,
)


def compute_stats_summary(
    per_instance_scores: Dict[str, List[float]],
    per_instance_auc: Dict[str, List[float]],
    per_instance_times: Dict[str, List[float]],
    methods: List[str],
    target_method: str = "DyNA-Search (Ours)",
    extra_per_instance: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Compute Mean ± Std, Friedman omnibus test + avg ranks, and Holm-Bonferroni Wilcoxon p-values."""
    n_inst = len(per_instance_scores[methods[0]])
    mat = np.column_stack([np.asarray(per_instance_scores[m], dtype=np.float64) for m in methods])

    # Friedman test & average ranks (higher COS -> rank 1)
    # rankdata on negative scores gives rank 1 to highest COS
    ranks = np.array([rankdata(-row) for row in mat])  # (n_inst, M)
    avg_ranks = ranks.mean(axis=0)
    try:
        fried_stat, fried_p = friedmanchisquare(*[mat[:, j] for j in range(len(methods))])
        fried_stat, fried_p = float(fried_stat), float(fried_p)
    except Exception:
        fried_stat, fried_p = float("nan"), float("nan")

    # Pairwise Wilcoxon vs target_method + Holm-Bonferroni correction
    ours = np.asarray(per_instance_scores[target_method], dtype=np.float64)
    raw_pvals: Dict[str, float] = {}
    comp_methods = [m for m in methods if m != target_method]
    for m in comp_methods:
        other = np.asarray(per_instance_scores[m], dtype=np.float64)
        diff = ours - other
        if np.any(np.abs(diff) > 1e-12):
            try:
                _, p = wilcoxon(ours, other, alternative="greater")
                raw_pvals[m] = float(p)
            except Exception:
                raw_pvals[m] = 1.0
        else:
            raw_pvals[m] = 1.0

    # Holm step-down adjusted p-values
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
        other = arr
        wins = int(np.sum(ours > other + 1e-9)) if m != target_method else None
        ties = int(np.sum(np.abs(ours - other) <= 1e-9)) if m != target_method else None
        losses = int(np.sum(ours < other - 1e-9)) if m != target_method else None

        rec = dict(
            cos_mean=float(arr.mean()),
            cos_std=float(arr.std()),
            auc_mean=float(np.mean(per_instance_auc[m])) if m in per_instance_auc and per_instance_auc[m] else None,
            time_s=float(t_arr.mean()),
            friedman_rank=float(avg_ranks[j]),
            wins=wins,
            ties=ties,
            losses=losses,
            raw_wilcoxon_p=raw_pvals.get(m),
            holm_wilcoxon_p=holm_pvals.get(m),
        )
        if extra_per_instance and m in extra_per_instance:
            rec.update(extra_per_instance[m])
        table[m] = rec

    return dict(
        n_instances=n_inst,
        friedman_chi2=fried_stat,
        friedman_p=fried_p,
        methods=table,
        per_instance_scores=per_instance_scores,
    )


def run_training(args) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    print(f"[Train] Device={device}, episodes={args.episodes}, ngasp_episodes={args.ngasp_episodes}", flush=True)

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

    # Unify training distribution so StaticNGASPNet and DynamicSearchGNN see the exact same curriculum
    ngasp_train_sampler = train_sampler

    val_instances = [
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

    dyna_model = DynamicSearchGNN(hidden_dim=32, num_layers=6, logit_scale=3.0).to(device)
    print(f"[Train] DynamicSearchGNN params: {dyna_model.num_parameters():,}", flush=True)
    ppo_cfg = PPOConfig(
        lr=6e-4, lr_min=6e-5, clip_eps=0.18, ppo_epochs=4, batch_episodes=4, target_kl=0.03,
        entropy_coef=0.02, kl_base_coef=0.008, num_macro_steps=6, inner_iters=4, num_ants=8,
        num_epochs=4, window_len=12, repair_sweeps=2, rho=0.25,
        alpha_pher=1.2, beta_heur=1.0, gamma_neural=1.4, dp_warmstart=True, dp_warmstart_sweeps=3,
    )
    ckpt_dyna = os.path.join(args.out_dir, "dyna_best.pt")
    dyna_model, ppo_logs = train_dyna_search_ppo(
        dyna_model, train_sampler, val_instances, ppo_cfg, device=device,
        num_episodes=args.episodes, eval_every=24, save_path=ckpt_dyna, seed=42,
    )
    with open(os.path.join(args.out_dir, "ppo_logs.json"), "w") as f:
        json.dump(ppo_logs, f, indent=2)

    ngasp_model = StaticNGASPNet(hidden_dim=32, num_layers=12).to(device)
    ckpt_ngasp = os.path.join(args.out_dir, "ngasp.pt")
    if getattr(args, "skip_ngasp", False) and os.path.exists(ckpt_ngasp):
        ngasp_model.load_state_dict(torch.load(ckpt_ngasp, map_location=device))
        print(f"[Train] Loaded existing {ckpt_ngasp} (--skip-ngasp)", flush=True)
    else:
        train_ngasp_reinforce(
            ngasp_model, ngasp_train_sampler, device=device,
            num_episodes=args.ngasp_episodes, num_ants=10, lr=3e-4, save_path=ckpt_ngasp, seed=42,
        )
    probe = generate_ngasp_suite_instance("OSPV-VI", seed=1100, drift_strength=2.2, sensor_gain=0.06)
    nf, ef, src, dst = extract_ngasp_static_features(probe, 0)
    ngasp_model.eval()
    with torch.no_grad():
        eta = ngasp_model(
            torch.from_numpy(nf).to(device), torch.from_numpy(ef).to(device),
            torch.from_numpy(src).to(device), torch.from_numpy(dst).to(device),
        ).cpu().numpy()
    corr = float(np.corrcoef(eta, probe.poc0)[0, 1])
    print(f"[Train] StaticNGASPNet corr(eta, poc0)={corr:+.4f}, range=[{eta.min():.3f}, {eta.max():.3f}]", flush=True)
    print("[Train] Done.", flush=True)


def evaluate_suite(
    suite_name: str,
    instances: List,
    dyna_model: DynamicSearchGNN,
    ngasp_model: StaticNGASPNet,
    device: torch.device,
    n_seeds: int = 3,
    macro_steps: int = 6,
    inner_iters: int = 4,
    num_ants: int = 8,
    rho: float = 0.25,
    window_len: int = 12,
    repair_sweeps: int = 2,
    gamma_neural: float = 1.4,
    include_milp: bool = False,
    milp_time_limit: float = 25.0,
) -> Dict[str, Any]:
    total_iters = macro_steps * inner_iters
    methods = [
        "PDG",
        "CMV (ESWA'26)",
        "Greedy-Vis",
        "ACS",
        "DACS",
        "NGASP (TEVC'26)",
        "Unguided A-BSRR",
        "Static-Prior DyNA",
        "DyNA-Search (Ours)",
    ]
    if include_milp:
        methods = ["Exact MILP"] + methods

    per_inst_scores: Dict[str, List[float]] = {m: [] for m in methods}
    per_inst_auc: Dict[str, List[float]] = {m: [] for m in ["Unguided A-BSRR", "Static-Prior DyNA", "DyNA-Search (Ours)"]}
    per_inst_times: Dict[str, List[float]] = {m: [] for m in methods}
    feas_ok_cnt: Dict[str, int] = {m: 0 for m in methods}
    feas_tot_cnt: Dict[str, int] = {m: 0 for m in methods}
    max_turn_obs: Dict[str, float] = {m: 0.0 for m in methods}
    turn_viol_cnt: Dict[str, int] = {m: 0 for m in methods}
    stall_cnt: Dict[str, int] = {m: 0 for m in methods}
    has_turn_limit = any(inst.max_turn_deg is not None for inst in instances)
    turn_limit_vals = [float(inst.max_turn_deg) for inst in instances if inst.max_turn_deg is not None]
    milp_gaps = []
    milp_duals = []
    milp_optimals = []
    milp_opt_cnt = 0

    def _audit_plan(method_name: str, inst_obj, plan_obj) -> None:
        if plan_obj is None:
            return
        rep = check_plan_feasibility(inst_obj, plan_obj, check_efforts=True)
        feas_tot_cnt[method_name] += 1
        if rep.feasible:
            feas_ok_cnt[method_name] += 1
        if rep.max_turn_deg > max_turn_obs[method_name]:
            max_turn_obs[method_name] = float(rep.max_turn_deg)
        turn_viol_cnt[method_name] += int(rep.num_turn_violations)
        stall_cnt[method_name] += int(rep.num_stalls)

    for idx, inst in enumerate(instances):
        # Deterministic single-run methods
        t0 = time.perf_counter()
        p_cmv = solve_cmv(inst, competitive=True)
        per_inst_times["CMV (ESWA'26)"].append(time.perf_counter() - t0)
        per_inst_scores["CMV (ESWA'26)"].append(float(p_cmv.cos))
        _audit_plan("CMV (ESWA'26)", inst, p_cmv)

        t0 = time.perf_counter()
        p_gv = solve_greedy_vis(inst)
        per_inst_times["Greedy-Vis"].append(time.perf_counter() - t0)
        per_inst_scores["Greedy-Vis"].append(float(p_gv.cos))
        _audit_plan("Greedy-Vis", inst, p_gv)

        if include_milp:
            m_res = solve_exact_milp(inst, time_limit=milp_time_limit)
            per_inst_scores["Exact MILP"].append(float(m_res.cos))
            per_inst_times["Exact MILP"].append(float(m_res.runtime_s))
            _audit_plan("Exact MILP", inst, m_res.plan)
            milp_gaps.append(float(m_res.gap))
            milp_duals.append(float(m_res.dual_bound_cos))
            milp_optimals.append(bool(m_res.optimal))
            if m_res.optimal:
                milp_opt_cnt += 1

        # Multi-seed average per instance for stochastic solvers
        seed_cos: Dict[str, List[float]] = {m: [] for m in methods if m not in ("CMV (ESWA'26)", "Greedy-Vis", "Exact MILP")}
        seed_auc: Dict[str, List[float]] = {m: [] for m in ["Unguided A-BSRR", "Static-Prior DyNA", "DyNA-Search (Ours)"]}
        seed_t: Dict[str, List[float]] = {m: [] for m in seed_cos}

        for sd in range(n_seeds):
            seed = 1000 * (sd + 1) + idx

            t0 = time.perf_counter()
            p = solve_pdg(inst, num_samples=16, seed=seed)
            seed_t["PDG"].append(time.perf_counter() - t0)
            seed_cos["PDG"].append(float(p.cos))
            _audit_plan("PDG", inst, p)

            t0 = time.perf_counter()
            p, _ = solve_acs(inst, num_iters=total_iters, num_ants=num_ants, seed=seed)
            seed_t["ACS"].append(time.perf_counter() - t0)
            seed_cos["ACS"].append(float(p.cos))
            _audit_plan("ACS", inst, p)

            t0 = time.perf_counter()
            p, _ = solve_dacs(inst, num_iters=total_iters, num_ants=num_ants, seed=seed)
            seed_t["DACS"].append(time.perf_counter() - t0)
            seed_cos["DACS"].append(float(p.cos))
            _audit_plan("DACS", inst, p)

            t0 = time.perf_counter()
            p, _ = solve_ngasp(inst, ngasp_model, device=device, num_iters=total_iters, num_ants=num_ants, seed=seed)
            seed_t["NGASP (TEVC'26)"].append(time.perf_counter() - t0)
            seed_cos["NGASP (TEVC'26)"].append(float(p.cos))
            _audit_plan("NGASP (TEVC'26)", inst, p)

            t0 = time.perf_counter()
            p, h = solve_perturbative_aco(
                inst, num_iters=total_iters, num_ants=num_ants, rho=rho,
                window_len=window_len, repair_sweeps=repair_sweeps, seed=seed,
            )
            seed_t["Unguided A-BSRR"].append(time.perf_counter() - t0)
            seed_cos["Unguided A-BSRR"].append(float(p.cos))
            seed_auc["Unguided A-BSRR"].append(float(np.mean(h)))
            _audit_plan("Unguided A-BSRR", inst, p)

            t0 = time.perf_counter()
            p, h, _ = solve_dyna_search(
                inst, model=dyna_model, device=device,
                num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants,
                rho=rho, gamma_neural=gamma_neural, window_len=window_len, repair_sweeps=repair_sweeps,
                static_prior_only=True, seed=seed,
            )
            seed_t["Static-Prior DyNA"].append(time.perf_counter() - t0)
            seed_cos["Static-Prior DyNA"].append(float(p.cos))
            seed_auc["Static-Prior DyNA"].append(float(np.mean(h)))
            _audit_plan("Static-Prior DyNA", inst, p)

            t0 = time.perf_counter()
            p, h, _ = solve_dyna_search(
                inst, model=dyna_model, device=device,
                num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants,
                rho=rho, gamma_neural=gamma_neural, window_len=window_len, repair_sweeps=repair_sweeps,
                static_prior_only=False, seed=seed,
            )
            seed_t["DyNA-Search (Ours)"].append(time.perf_counter() - t0)
            seed_cos["DyNA-Search (Ours)"].append(float(p.cos))
            seed_auc["DyNA-Search (Ours)"].append(float(np.mean(h)))
            _audit_plan("DyNA-Search (Ours)", inst, p)

        for m in seed_cos:
            per_inst_scores[m].append(float(np.mean(seed_cos[m])))
            per_inst_times[m].append(float(np.mean(seed_t[m])))
        for m in seed_auc:
            per_inst_auc[m].append(float(np.mean(seed_auc[m])))

    extra: Dict[str, Dict[str, Any]] = {
        m: dict(
            feasible_rate_pct=100.0 * feas_ok_cnt[m] / max(1, feas_tot_cnt[m]),
            feasible_runs=feas_ok_cnt[m],
            total_runs=feas_tot_cnt[m],
            max_turn_deg=max_turn_obs[m],
            turn_violations=turn_viol_cnt[m],
            stalls=stall_cnt[m],
        )
        for m in methods
    }
    if include_milp:
        milp_arr = np.asarray(per_inst_scores["Exact MILP"], dtype=np.float64)
        dual_arr = np.asarray(milp_duals, dtype=np.float64)
        opt_mask = np.asarray(milp_optimals, dtype=bool)
        proven_n = int(np.sum(opt_mask))
        for m in methods:
            m_arr = np.asarray(per_inst_scores[m], dtype=np.float64)
            proven_gap_pct = (
                float(
                    np.mean(
                        np.maximum(0.0, milp_arr[opt_mask] - m_arr[opt_mask])
                        / np.maximum(milp_arr[opt_mask], 1e-12)
                    )
                    * 100.0
                )
                if proven_n > 0
                else None
            )
            dual_gap_pct = float(
                np.mean(np.maximum(0.0, dual_arr - m_arr) / np.maximum(dual_arr, 1e-12)) * 100.0
            )
            extra[m].update(
                proven_opt_gap_pct=proven_gap_pct,
                dual_bound_gap_pct=dual_gap_pct,
                milp_proven_count=proven_n,
            )
        extra["Exact MILP"]["milp_internal_gap_pct"] = float(np.mean(milp_gaps) * 100.0)
        extra["Exact MILP"]["milp_proven_opt_count"] = milp_opt_cnt

    summary = compute_stats_summary(
        per_inst_scores, per_inst_auc, per_inst_times, methods,
        target_method="DyNA-Search (Ours)", extra_per_instance=extra,
    )
    summary["has_turn_limit"] = has_turn_limit
    summary["max_turn_limit_deg"] = max(turn_limit_vals) if turn_limit_vals else None
    print(
        f"[{suite_name}] n={len(instances)}, seeds={n_seeds} | "
        f"Friedman chi2={summary['friedman_chi2']:.2f}, p={summary['friedman_p']:.2e}",
        flush=True,
    )
    if has_turn_limit:
        for m in methods:
            r = summary["methods"][m]
            print(
                f"  [Feas {suite_name}] {m:18s}: Feas={r['feasible_runs']}/{r['total_runs']} "
                f"({r['feasible_rate_pct']:.1f}%) | MaxTurn={r['max_turn_deg']:.2f} deg | "
                f"TurnViol={r['turn_violations']} | Stalls={r['stalls']}",
                flush=True,
            )
    return summary


def evaluate_ablations(
    suite_name: str,
    instances: List,
    dyna_model: DynamicSearchGNN,
    device: torch.device,
    n_seeds: int = 3,
    macro_steps: int = 6,
    inner_iters: int = 4,
    num_ants: int = 8,
    rho: float = 0.25,
    window_len: int = 12,
    gamma_neural: float = 1.4,
) -> Dict[str, Any]:
    variants = [
        ("DyNA-Search (Full)", dict(model=dyna_model, static_prior_only=False, dp_warmstart=True, num_epochs=4, use_adjoint_q=True, uniform_effort=False, repair_sweeps=2, polish_init=True)),
        ("w/o Closed-Loop Refresh", dict(model=dyna_model, static_prior_only=True, dp_warmstart=True, num_epochs=4, use_adjoint_q=True, uniform_effort=False, repair_sweeps=2, polish_init=True)),
        ("w/o Neural Guidance", dict(model=None, static_prior_only=False, dp_warmstart=True, num_epochs=4, use_adjoint_q=True, uniform_effort=False, repair_sweeps=2, polish_init=True)),
        ("w/o Stage-1 DP Init", dict(model=dyna_model, static_prior_only=False, dp_warmstart=False, num_epochs=4, use_adjoint_q=True, uniform_effort=False, repair_sweeps=2, polish_init=True)),
        ("w/o Backward Adjoint q_t", dict(model=dyna_model, static_prior_only=False, dp_warmstart=True, num_epochs=4, use_adjoint_q=False, uniform_effort=False, repair_sweeps=2, polish_init=True)),
        ("w/o Time-Stratified tau", dict(model=dyna_model, static_prior_only=False, dp_warmstart=True, num_epochs=1, use_adjoint_q=True, uniform_effort=False, repair_sweeps=2, polish_init=True)),
        ("w/o Adjoint Water-Filling", dict(model=dyna_model, static_prior_only=False, dp_warmstart=True, num_epochs=4, use_adjoint_q=True, uniform_effort=True, repair_sweeps=2, polish_init=True)),
        ("w/o FBA-BSRR Repair", dict(model=dyna_model, static_prior_only=False, dp_warmstart=True, num_epochs=4, use_adjoint_q=True, uniform_effort=False, repair_sweeps=0, polish_init=False)),
    ]
    methods = [v[0] for v in variants]
    per_inst_scores: Dict[str, List[float]] = {m: [] for m in methods}
    per_inst_auc: Dict[str, List[float]] = {m: [] for m in methods}
    per_inst_times: Dict[str, List[float]] = {m: [] for m in methods}

    for idx, inst in enumerate(instances):
        for vname, kw in variants:
            sc_list, auc_list, t_list = [], [], []
            for sd in range(n_seeds):
                seed = 1000 * (sd + 1) + idx
                t0 = time.perf_counter()
                p, h, _ = solve_dyna_search(
                    inst, device=device,
                    num_macro_steps=macro_steps, inner_iters=inner_iters, num_ants=num_ants,
                    rho=rho, gamma_neural=gamma_neural, window_len=window_len, seed=seed, **kw,
                )
                t_list.append(time.perf_counter() - t0)
                sc_list.append(float(p.cos))
                auc_list.append(float(np.mean(h)))
            per_inst_scores[vname].append(float(np.mean(sc_list)))
            per_inst_auc[vname].append(float(np.mean(auc_list)))
            per_inst_times[vname].append(float(np.mean(t_list)))

    summary = compute_stats_summary(
        per_inst_scores, per_inst_auc, per_inst_times, methods,
        target_method="DyNA-Search (Full)",
    )
    print(
        f"[{suite_name} Ablation] n={len(instances)}, seeds={n_seeds} | "
        f"Friedman chi2={summary['friedman_chi2']:.2f}, p={summary['friedman_p']:.2e}",
        flush=True,
    )
    return summary


def run_eval_worker(args) -> None:
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)

    dyna_model = DynamicSearchGNN(hidden_dim=32, num_layers=6, logit_scale=3.0).to(device)
    dyna_model.load_state_dict(torch.load(os.path.join(args.out_dir, "dyna_best.pt"), map_location=device, weights_only=True))
    ngasp_model = StaticNGASPNet(hidden_dim=32, num_layers=12).to(device)
    ngasp_model.load_state_dict(torch.load(os.path.join(args.out_dir, "ngasp.pt"), map_location=device, weights_only=True))

    # Warmup Numba JIT kernels before measuring suite timings
    for turn in (None, 60.0):
        w_inst = generate_ma_ospv_instance(
            grid_h=12, grid_w=12, horizon=16, num_agents=2, heterogeneous=False,
            obstacle_ratio=0.05, num_modes=2, effort_budget=2, max_turn_deg=turn, seed=11,
        )
        solve_dyna_search(w_inst, dyna_model, device, num_macro_steps=2, inner_iters=1, num_ants=2, window_len=6, repair_sweeps=1, seed=0)

    out: Dict[str, Any] = {}
    wid = args.worker_id
    wpath = os.path.join(args.out_dir, f"worker_{wid}.json")
    if getattr(args, "only_smooth", False) and wid == 0 and os.path.exists(wpath):
        with open(wpath, encoding="utf-8") as f:
            out.update(json.load(f))

    if wid == 0:
        if not getattr(args, "only_smooth", False):
            # Table I: Exact MILP Optimality Gap + Suite 1 (OSPV-VI, 30x3)
            milp_s = [
                generate_ma_ospv_instance(
                    grid_h=5, grid_w=5, horizon=5, num_agents=1, obstacle_ratio=0.04,
                    num_modes=2, drift_mode="uniform", drift_strength=1.5,
                    alpha=1.5, nu=1.6, effort_budget=2, sensor_gain=0.18, seed=7000 + i,
                )
                for i in range(15)
            ]
            out["Table1A_MILP_5x5_K1_T5_Q2"] = evaluate_suite(
                "Table1A_MILP_5x5_K1_T5_Q2", milp_s, dyna_model, ngasp_model, device,
                n_seeds=3, macro_steps=6, inner_iters=4, num_ants=6, window_len=5,
                include_milp=True, milp_time_limit=20.0,
            )
            milp_m = [
                generate_ma_ospv_instance(
                    grid_h=5, grid_w=5, horizon=4, num_agents=2, heterogeneous=True, obstacle_ratio=0.04,
                    num_modes=2, drift_mode="vortex", drift_strength=1.5,
                    alpha=1.0, nu=1.4, effort_budget=1, sensor_gain=0.20, seed=7100 + i,
                )
                for i in range(15)
            ]
            out["Table1B_MILP_5x5_K2_T4_Q1"] = evaluate_suite(
                "Table1B_MILP_5x5_K2_T4_Q1", milp_m, dyna_model, ngasp_model, device,
                n_seeds=3, macro_steps=6, inner_iters=4, num_ants=6, window_len=4,
                include_milp=True, milp_time_limit=20.0,
            )
            s1_vi = [
                generate_ngasp_suite_instance("OSPV-VI", seed=1100 + i, drift_strength=2.2, sensor_gain=0.06)
                for i in range(30)
            ]
            out["Suite1_OSPV-VI_18x18_K1"] = evaluate_suite(
                "Suite1_OSPV-VI_18x18_K1", s1_vi, dyna_model, ngasp_model, device, n_seeds=3,
            )
        s5a_smooth = [
            generate_ma_ospv_instance(
                grid_h=64, grid_w=64, horizon=75, num_agents=4, heterogeneous=True,
                obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
                effort_budget=4, alpha=1.45, nu=3.2, sensor_gain=0.22,
                max_turn_deg=60.0, seed=3000 + i,
            )
            for i in range(15)
        ]
        out["Suite5A_SmoothVortex_64x64_K4"] = evaluate_suite(
            "Suite5A_SmoothVortex_64x64_K4", s5a_smooth, dyna_model, ngasp_model, device,
            n_seeds=1, macro_steps=6, inner_iters=4, num_ants=6,
        )
        s5b_smooth_dem = [
            generate_ma_ospv_instance(
                grid_h=64, grid_w=64, horizon=75, num_agents=4, heterogeneous=True,
                cell_size=30.0, alpha=43.5, nu=125.0, obstacle_ratio=0.0,
                num_modes=5, drift_mode="uniform", drift_strength=2.0, effort_budget=4,
                sensor_gain=1.1, use_25d_dem=True, dem_relief_m=240.0,
                uav_altitude_agl=65.0, fov_half_angle_deg=68.0,
                max_turn_deg=60.0, seed=3100 + i,
            )
            for i in range(15)
        ]
        out["Suite5B_SmoothDEM25D_64x64_K4"] = evaluate_suite(
            "Suite5B_SmoothDEM25D_64x64_K4", s5b_smooth_dem, dyna_model, ngasp_model, device,
            n_seeds=1, macro_steps=6, inner_iters=4, num_ants=6,
        )

    elif wid == 1:
        s2_het = [
            generate_ma_ospv_instance(
                grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                num_modes=4, drift_mode="vortex", drift_strength=2.5, effort_budget=3,
                alpha=1.5, nu=2.6, sensor_gain=0.14, seed=1200 + i,
            )
            for i in range(30)
        ]
        out["Suite2_HeteroVortex_25x25_K3"] = evaluate_suite(
            "Suite2_HeteroVortex_25x25_K3", s2_het, dyna_model, ngasp_model, device, n_seeds=3,
        )
        out["Ablation_Suite2_HeteroVortex"] = evaluate_ablations(
            "Suite2_HeteroVortex", s2_het, dyna_model, device, n_seeds=3,
        )

    elif wid == 2:
        s4_dem = [
            generate_ma_ospv_instance(
                grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
                num_modes=4, drift_mode="uniform", drift_strength=2.2, effort_budget=3,
                sensor_gain=0.8, use_25d_dem=True, dem_relief_m=220.0,
                uav_altitude_agl=60.0, fov_half_angle_deg=68.0, seed=1400 + i,
            )
            for i in range(30)
        ]
        out["Suite4_DEM25D_Occlusion_25x25_K3"] = evaluate_suite(
            "Suite4_DEM25D_Occlusion_25x25_K3", s4_dem, dyna_model, ngasp_model, device, n_seeds=3,
        )
        out["Ablation_Suite4_DEM25D"] = evaluate_ablations(
            "Suite4_DEM25D", s4_dem, dyna_model, device, n_seeds=3,
        )

    elif wid == 3:
        s3a_50 = [
            generate_ma_ospv_instance(
                grid_h=50, grid_w=50, horizon=60, num_agents=5, heterogeneous=True,
                num_modes=5, drift_mode="shear", drift_strength=2.5, effort_budget=3,
                alpha=1.5, nu=3.0, sensor_gain=0.18, seed=1300 + i,
            )
            for i in range(20)
        ]
        out["Suite3A_ZeroShot_50x50_K5"] = evaluate_suite(
            "Suite3A_ZeroShot_50x50_K5", s3a_50, dyna_model, ngasp_model, device, n_seeds=2,
        )
        s3b_100 = [
            generate_ma_ospv_instance(
                grid_h=100, grid_w=100, horizon=60, num_agents=8, heterogeneous=True,
                num_modes=6, drift_mode="vortex", drift_strength=2.5, effort_budget=4,
                alpha=1.5, nu=3.5, sensor_gain=0.22, seed=1500 + i,
            )
            for i in range(10)
        ]
        out["Suite3B_ZeroShot_100x100_K8"] = evaluate_suite(
            "Suite3B_ZeroShot_100x100_K8", s3b_100, dyna_model, ngasp_model, device,
            n_seeds=1, macro_steps=6, inner_iters=3, num_ants=6,
        )
        s3c_tight = [
            generate_ma_ospv_instance(
                grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                num_modes=4, drift_mode="shear", drift_strength=2.5, effort_budget=1,
                alpha=1.5, nu=2.6, sensor_gain=0.25, seed=1600 + i,
            )
            for i in range(30)
        ]
        out["Suite3C_OOD_TightBudget_Q1"] = evaluate_suite(
            "Suite3C_OOD_TightBudget_Q1", s3c_tight, dyna_model, ngasp_model, device, n_seeds=2,
        )
        s3d_extreme = [
            generate_ma_ospv_instance(
                grid_h=25, grid_w=25, horizon=45, num_agents=3, heterogeneous=True,
                num_modes=4, drift_mode="vortex", drift_strength=4.0, effort_budget=3,
                alpha=1.5, nu=2.6, sensor_gain=0.14, seed=1700 + i,
            )
            for i in range(30)
        ]
        out["Suite3D_OOD_ExtremeDrift_F4"] = evaluate_suite(
            "Suite3D_OOD_ExtremeDrift_F4", s3d_extreme, dyna_model, ngasp_model, device, n_seeds=2,
        )

    wpath = os.path.join(args.out_dir, f"worker_{wid}.json")
    with open(wpath, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Worker {wid}] Saved {wpath}", flush=True)


def run_aggregate(args) -> None:
    merged: Dict[str, Any] = {}
    for wid in range(4):
        wpath = os.path.join(args.out_dir, f"worker_{wid}.json")
        if os.path.exists(wpath):
            with open(wpath, encoding="utf-8") as f:
                merged.update(json.load(f))

    ppo_path = os.path.join(args.out_dir, "ppo_logs.json")
    ppo_logs = json.load(open(ppo_path, encoding="utf-8")) if os.path.exists(ppo_path) else []

    out_json = os.path.join(args.out_dir, "journal_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"ppo_logs": ppo_logs, "results": merged}, f, indent=2)

    lines = ["# DyNA-Search Journal Evaluation Tables (Friedman + Holm-Wilcoxon)\n"]
    lines.extend([
        "Each ranked table uses n benchmark instances. Repeated solver seeds are averaged within each instance. "
        "Mean COS and population SD (ddof = 0) summarize the instance scores. Lower Friedman ranks are better.",
        "",
        "W/T/L counts wins, ties and losses of the reference method (dashes in its row) against each listed method "
        "with a tie tolerance of 1e-9. Holm-p adjusts one-sided paired Wilcoxon signed-rank tests "
        "(reference COS greater) across comparators within each table. No correction spans suites.",
        "",
        "Proven gap averages relative shortfalls on instances with a certified MILP optimum. "
        "Dual gap uses MILP upper bounds on all instances. These small-grid results give no guarantee for larger suites.",
    ])
    for sname, sdata in merged.items():
        lines.append(
            f"\n## {sname} (n={sdata['n_instances']}, Friedman $\\chi^2={sdata['friedman_chi2']:.2f}$, $p={sdata['friedman_p']:.2e}$)\n"
        )
        has_gap = any(("proven_opt_gap_pct" in v or "opt_gap_pct" in v) for v in sdata["methods"].values())
        has_turn = bool(sdata.get("has_turn_limit")) or any(
            v.get("feasible_runs") is not None and ("Smooth" in sname)
            for v in sdata["methods"].values()
        )
        if has_gap:
            proven_n = next(
                (v.get("milp_proven_count") for v in sdata["methods"].values() if v.get("milp_proven_count") is not None),
                sdata["n_instances"],
            )
            lines.append(
                f"| Method | Mean COS ± Std | Proven Gap ({proven_n}/{sdata['n_instances']}) | Dual Gap (All {sdata['n_instances']}) | Time (s) | Rank | W/T/L | Holm-p |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        elif has_turn:
            lines.append("| Method | Mean COS ± Std | AUC | Max Turn (°) | Feas Rate | Time (s) | Rank | W/T/L | Holm-p |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| Method | Mean COS ± Std | AUC | Time (s) | Rank | W/T/L | Holm-p |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

        for m, r in sdata["methods"].items():
            wtl = f"{r['wins']}/{r['ties']}/{r['losses']}" if r["wins"] is not None else "—"
            hp = f"{r['holm_wilcoxon_p']:.4g}" if r["holm_wilcoxon_p"] is not None else "—"
            if has_gap:
                if "proven_opt_gap_pct" in r:
                    pg_s = f"{r['proven_opt_gap_pct']:.2f}%" if r["proven_opt_gap_pct"] is not None else "—"
                    dg_s = f"{r['dual_bound_gap_pct']:.2f}%" if r["dual_bound_gap_pct"] is not None else "—"
                else:
                    pg_s = f"{r['opt_gap_pct']:.2f}%"
                    dg_s = "—"
                lines.append(
                    f"| {m} | {r['cos_mean']:.5f} ± {r['cos_std']:.5f} | {pg_s} | {dg_s} | {r['time_s']:.3f} | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
                )
            elif has_turn:
                auc_s = f"{r['auc_mean']:.5f}" if r["auc_mean"] is not None else "—"
                mt_s = f"{r['max_turn_deg']:.2f}°" if r.get("max_turn_deg") is not None else "—"
                feas_s = (
                    f"{r['feasible_rate_pct']:.1f}% ({r['feasible_runs']}/{r['total_runs']})"
                    if r.get("feasible_runs") is not None
                    else "—"
                )
                lines.append(
                    f"| {m} | {r['cos_mean']:.5f} ± {r['cos_std']:.5f} | {auc_s} | {mt_s} | {feas_s} | {r['time_s']:.3f} | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
                )
            else:
                auc_s = f"{r['auc_mean']:.5f}" if r["auc_mean"] is not None else "—"
                lines.append(
                    f"| {m} | {r['cos_mean']:.5f} ± {r['cos_std']:.5f} | {auc_s} | {r['time_s']:.3f} | {r['friedman_rank']:.2f} | {wtl} | {hp} |"
                )

    md_text = "\n".join(lines)
    md_path = os.path.join(args.out_dir, "journal_tables.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(md_text, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "eval-worker", "aggregate"], required=True)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--ngasp-episodes", type=int, default=350)
    parser.add_argument("--skip-ngasp", action="store_true")
    parser.add_argument("--only-smooth", action="store_true")
    parser.add_argument("--out-dir", type=str, default="runs/final_journal")
    args = parser.parse_args()

    if args.stage == "train":
        run_training(args)
    elif args.stage == "eval-worker":
        run_eval_worker(args)
    else:
        run_aggregate(args)


if __name__ == "__main__":
    main()
