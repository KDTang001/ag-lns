"""Closed-Loop Semi-MDP Dynamic Neural-Guided Solver (DyNA-Search / ADG-Search)
plus Static-Prior Ablation and Trained NGASP Solver for fair benchmarking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import List, Optional, Tuple

import numpy as np
import torch

from ..env.instance import SparseSearchInstance
from ..models.features import MacroStateFeatures, extract_macro_state_features
from ..models.gnn import DynamicSearchGNN, StaticNGASPNet
from .absrr import (
    PlanState,
    PerturbationTrace,
    TimeStratifiedPheromone,
    WallClockBudget,
    construct_dp_warmstart_plan,
    construct_greedy_initial_plan,
    dp_single_agent_pass,
    fba_bsrr_window,
    feasible_next_mask,
    perturb_and_repair,
    populate_cache,
    sample_perturbation_window,
)
from .baselines import solve_cmv
from .feasibility import check_trajectory_feasibility
from ._numba_kernels import HAS_NUMBA, score_fov_neighbors_njit
from ..env.adjoint import optimal_effort_discrete, optimal_effort_continuous, uniform_effort_discrete


def _sample_joint_neural_pheromone_plan(
    inst: SparseSearchInstance,
    pheromone: TimeStratifiedPheromone,
    neural_logits: Optional[List[np.ndarray]],
    rng: np.random.Generator,
    temp: float = 0.35,
    gamma_neural: float = 1.4,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    deadline: Optional[float] = None,
) -> Optional[PlanState]:
    """Sample a turn-feasible coupled K-agent joint rollout shaped by pheromone & GNN logits."""
    K, T, N = inst.num_agents, inst.horizon, inst.num_cells
    M = inst.M_csr
    if uniform_effort:
        effort_fn = uniform_effort_discrete
    elif continuous_effort:
        effort_fn = optimal_effort_continuous
    else:
        effort_fn = optimal_effort_discrete

    paths = np.zeros((K, T), dtype=np.int32)
    efforts = [
        np.zeros((T, inst.agent_tables(k).vis_nbrs.shape[1]), dtype=np.float64)
        for k in range(K)
    ]
    b_cur = inst.poc0.copy()
    cur = [inst.agents[k].start_cell for k in range(K)]
    q_ones = np.ones(N, dtype=np.float64)
    zeros_nl = np.zeros(N, dtype=np.float64)
    max_deg = max(tbl.acc_nbrs.shape[1] for tbl in inst.type_tables)
    eta_buf = np.empty(max_deg, dtype=np.float64)

    for t in range(T):
        if deadline is not None and time.perf_counter() >= deadline:
            return None
        b_rem = b_cur.copy()
        ep = pheromone.epoch_of(max(0, t - 1))
        for k in range(K):
            atype = inst.agents[k].agent_type
            tbl = inst.type_tables[atype]
            Q_k = inst.agents[k].effort_budget
            if t > 0:
                deg_a = int(tbl.acc_deg[cur[k]])
                nbrs = tbl.acc_nbrs[cur[k], :deg_a]
                eids = tbl.acc_edge_id[cur[k], :deg_a]
                p2 = int(paths[k, t - 2]) if t >= 2 else -1
                km = feasible_next_mask(inst, k, t, p2, cur[k])
                if not np.any(km):
                    return None
                nbrs_v = nbrs[km]
                eids_v = eids[km]
                if HAS_NUMBA:
                    eta_sl = eta_buf[:deg_a]
                    score_fov_neighbors_njit(
                        nbrs, km, deg_a, Q_k, False,
                        tbl.vis_nbrs, tbl.vis_w, tbl.vis_deg, b_rem, q_ones, zeros_nl, eta_sl,
                    )
                    eta_v = eta_sl[km]
                else:
                    eta_v = np.empty(len(nbrs_v), dtype=np.float64)
                    for idx_r, rr in enumerate(nbrs_v):
                        dv_r = int(tbl.vis_deg[rr])
                        if dv_r == 0:
                            eta_v[idx_r] = 1e-8
                        else:
                            vn_r = tbl.vis_nbrs[rr, :dv_r]
                            vw_r = tbl.vis_w[rr, :dv_r]
                            _, eta_v[idx_r] = effort_fn(b_rem[vn_r], vw_r, Q_k)

                tau_v = np.maximum(pheromone.tables[atype][ep, eids_v], 1e-8)
                sc = np.log(np.maximum(eta_v, 1e-12)) + 0.35 * np.log(tau_v)
                if neural_logits is not None and gamma_neural > 0.0:
                    sc = sc + 0.45 * gamma_neural * neural_logits[atype][ep, eids_v]
                sc = sc / max(temp, 1e-6)
                sc = sc - sc.max()
                pr = np.exp(sc)
                pr /= pr.sum()
                cur[k] = int(nbrs_v[int(rng.choice(len(nbrs_v), p=pr))])

            paths[k, t] = cur[k]
            dv = int(tbl.vis_deg[cur[k]])
            if dv > 0:
                vn = tbl.vis_nbrs[cur[k], :dv]
                vw = tbl.vis_w[cur[k], :dv]
                e_opt, _ = effort_fn(b_rem[vn], vw, Q_k)
                efforts[k][t, :dv] = e_opt
                b_rem[vn] *= np.exp(-vw * e_opt)
        if t + 1 < T:
            b_cur = M.dot(b_rem)

    if inst.max_turn_deg is not None and not check_trajectory_feasibility(inst, paths).feasible:
        return None
    return populate_cache(inst, PlanState(paths=paths, efforts=efforts, cos=0.0))


@dataclass
class MacroStepRecord:
    """Stored Semi-MDP macro-step transition for Trajectory-Aware Clipped PPO."""

    macro_step: int
    features_by_type: List[MacroStateFeatures]
    traces: List[PerturbationTrace] = field(default_factory=list)
    advantages: List[float] = field(default_factory=list)


@torch.no_grad()
def infer_neural_logits(
    model: DynamicSearchGNN,
    feats_list: List[MacroStateFeatures],
    device: torch.device,
) -> List[np.ndarray]:
    """Run sparse DynamicSearchGNN on macro-state features -> list of (G, E_A) float32 logits."""
    model.eval()
    out: List[np.ndarray] = []
    for f in feats_list:
        nf = torch.from_numpy(f.node_feats).to(device)
        ef = torch.from_numpy(f.edge_feats).to(device)
        esrc = torch.from_numpy(f.edge_src).to(device)
        edst = torch.from_numpy(f.edge_dst).to(device)
        z = model(nf, ef, esrc, edst)  # (G, E_A)
        out.append(z.detach().cpu().numpy().astype(np.float32))
    return out


def solve_dyna_search(
    inst: SparseSearchInstance,
    model: Optional[DynamicSearchGNN],
    device: torch.device,
    num_macro_steps: int = 6,
    inner_iters: int = 4,
    num_ants: int = 8,
    num_epochs: int = 4,
    rho: float = 0.25,
    alpha_pher: float = 1.2,
    beta_heur: float = 1.0,
    gamma_neural: float = 1.4,
    window_len: int = 12,
    repair_sweeps: int = 2,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    polish_init: bool = True,
    dp_warmstart: bool = True,
    dp_warmstart_sweeps: int = 3,
    dp_warmstart_frac: float = 0.38,
    dp_escape_every: int = 0,
    static_prior_only: bool = False,
    record_for_ppo: bool = False,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float], List[MacroStepRecord]]:
    """Run Closed-Loop Semi-MDP DyNA-Search (or Static-Prior / component ablations).

    Ablation switches:
      - dp_warmstart=False : w/o Stage-1 Adjoint-DP Init (CMV init only)
      - static_prior_only=True : freezes GNN at h=0 (w/o Closed-Loop Refresh)
      - model=None / gamma_neural=0 : w/o Neural Guidance (Unguided A-BSRR)
      - use_adjoint_q=False : myopic forward b_t only (w/o Backward Adjoint q_t)
      - num_epochs=1 : time-collapsed pheromone (w/o Time-Stratified Pheromone)
      - uniform_effort=True : uniform effort spread (w/o Adjoint Water-Filling)
      - repair_sweeps=0, polish_init=False : w/o FBA-BSRR Local Repair
    """
    budget = WallClockBudget(wall_budget_s=wall_budget_s, anytime_log=anytime_log)
    rng = np.random.default_rng(seed)
    pheromone = TimeStratifiedPheromone(inst, num_epochs=num_epochs, rho=rho)
    if dp_warmstart:
        dp_dl = (
            (budget.t_start + float(dp_warmstart_frac) * float(wall_budget_s))
            if wall_budget_s is not None
            else None
        )
        incumbent = construct_dp_warmstart_plan(
            inst,
            max_sweeps=dp_warmstart_sweeps,
            continuous_effort=continuous_effort,
            uniform_effort=uniform_effort,
            use_adjoint_q=use_adjoint_q,
            polish=polish_init,
            dp_deadline=dp_dl,
            rng=rng,
            budget=budget,
        )
    else:
        inc0 = construct_greedy_initial_plan(
            inst,
            continuous_effort=continuous_effort,
            uniform_effort=uniform_effort,
            use_adjoint_q=use_adjoint_q,
            polish=polish_init,
        )
        budget.record_initial(inst, inc0, check_feas=True)
        assert budget.best is not None
        incumbent = budget.best
    pheromone.update(incumbent)

    history: List[float] = [float(incumbent.cos)]
    macro_records: List[MacroStepRecord] = []
    cached_static_logits: Optional[List[np.ndarray]] = None
    prev_improved = True
    stagnation_count = 0
    dp_escape_idx = 0

    max_macro = 100000 if budget.deadline is not None else int(num_macro_steps)
    denom_macro = max((num_macro_steps if budget.deadline is None else max(num_macro_steps, 6)) - 1, 1)
    for h in range(max_macro):
        if budget.expired():
            break
        neural_logits: Optional[List[np.ndarray]] = None
        feats_list: Optional[List[MacroStateFeatures]] = None
        macro_progress = min(1.0, h / denom_macro)
        stag_ratio = min(1.0, stagnation_count / 3.0)

        if model is not None and gamma_neural > 0.0:
            if static_prior_only and cached_static_logits is not None:
                neural_logits = cached_static_logits
            else:
                feats_list = extract_macro_state_features(
                    inst,
                    incumbent,
                    pheromone,
                    macro_progress=macro_progress,
                    stagnation_ratio=stag_ratio,
                    use_adjoint_q=use_adjoint_q,
                )
                neural_logits = infer_neural_logits(model, feats_list, device)
                if static_prior_only:
                    cached_static_logits = neural_logits
            if budget.expired():
                break

        rec = (
            MacroStepRecord(macro_step=h, features_by_type=feats_list or [])
            if (record_for_ppo and model is not None)
            else None
        )

        improved_in_macro = False
        for _s in range(inner_iters):
            if budget.expired():
                break
            iter_traces: List[PerturbationTrace] = []
            trace_rewards: List[float] = []

            assert budget.best is not None
            incumbent_iter_start = budget.best
            prev_best_cos = incumbent_iter_start.cos
            shared_win = sample_perturbation_window(
                inst, rng, window_len=window_len, tail_prob=0.35, full_agent_prob=0.20
            )

            for a_idx in range(num_ants):
                if budget.expired():
                    break
                cand, tr = perturb_and_repair(
                    inst,
                    incumbent_iter_start,
                    pheromone,
                    rng,
                    neural_logits=neural_logits,
                    alpha_pher=alpha_pher,
                    beta_heur=beta_heur,
                    gamma_neural=gamma_neural,
                    window_len=window_len,
                    tail_prob=0.35,
                    full_agent_prob=0.20,
                    repair_sweeps=repair_sweeps,
                    continuous_effort=continuous_effort,
                    uniform_effort=uniform_effort,
                    use_adjoint_q=use_adjoint_q,
                    record_trace=record_for_ppo,
                    forced_window=shared_win,
                )
                if budget.try_accept(inst, cand, check_feas=True, clone=False):
                    improved_in_macro = True
                if tr is not None and not budget.expired():
                    iter_traces.append(tr)
                    trace_rewards.append(float(cand.cos))

            assert budget.best is not None
            incumbent = budget.best
            if budget.expired():
                history.append(float(incumbent.cos))
                break
            pheromone.update(incumbent)
            history.append(float(incumbent.cos))

            if rec is not None and iter_traces:
                r_arr = np.asarray(trace_rewards, dtype=np.float64)
                r_mean = float(r_arr.mean())
                r_std = float(r_arr.std())
                if r_std > 1e-6:
                    adv_denom = max(r_std, 1e-4)
                    for tr, r_val in zip(iter_traces, trace_rewards):
                        adv = float(np.clip((r_val - r_mean) / adv_denom, -2.5, 2.5))
                        if r_val > prev_best_cos + 1e-7:
                            adv += 0.25
                        rec.traces.append(tr)
                        rec.advantages.append(adv)

        if (
            dp_escape_every > 0
            and dp_warmstart
            and not improved_in_macro
            and ((h + 1) % dp_escape_every == 0)
            and not budget.expired()
        ):
            if dp_escape_idx % 2 == 0:
                k_esc = ((dp_escape_idx // 2) + int(rng.integers(0, inst.num_agents))) % inst.num_agents
                atype_esc = inst.agents[k_esc].agent_type
                tau_esc = pheromone.tables[atype_esc]
                rew_scale = max(float(incumbent.cos) / max(inst.horizon * inst.num_agents, 1), 1e-4)
                log_tau = np.log(np.maximum(tau_esc, 1e-6))
                log_tau = log_tau - log_tau.mean(axis=1, keepdims=True)
                bias_src = -0.35 * log_tau + rng.normal(0.0, 0.8, size=log_tau.shape)
                if neural_logits is not None and gamma_neural > 0.0:
                    z_esc = neural_logits[atype_esc].astype(np.float64)
                    bias_src = bias_src + 0.5 * gamma_neural * (z_esc - z_esc.mean(axis=1, keepdims=True))
                edge_bias = rew_scale * rng.choice([0.5, 1.0]) * bias_src
                rew_noise = rng.normal(0.0, rew_scale * 0.35, size=(inst.horizon, inst.num_cells))
                cand_dp = dp_single_agent_pass(
                    inst, incumbent, k_esc,
                    continuous_effort=continuous_effort, uniform_effort=uniform_effort,
                    use_adjoint_q=use_adjoint_q, edge_bias=edge_bias, rew_noise=rew_noise,
                )
                if cand_dp is not None:
                    if budget.try_accept(inst, cand_dp, check_feas=True, clone=False):
                        improved_in_macro = True
                    if polish_init and repair_sweeps > 0 and not budget.expired():
                        work_dp = cand_dp.clone(copy_cache=True)
                        for _rs in range(repair_sweeps):
                            if budget.expired():
                                break
                            prev_dp_c = work_dp.cos
                            _, mv_dp = fba_bsrr_window(
                                inst, work_dp, 0, inst.horizon - 1, max_sweeps=1,
                                continuous_effort=continuous_effort, uniform_effort=uniform_effort,
                                use_adjoint_q=use_adjoint_q, rng=rng, deadline=budget.deadline,
                            )
                            if budget.try_accept(inst, work_dp, check_feas=True, clone=True):
                                improved_in_macro = True
                            if mv_dp == 0 or work_dp.cos <= prev_dp_c + 1e-12:
                                break
            else:
                warm_j = _sample_joint_neural_pheromone_plan(
                    inst, pheromone, neural_logits, rng, temp=0.35, gamma_neural=gamma_neural,
                    continuous_effort=continuous_effort, uniform_effort=uniform_effort,
                    deadline=budget.deadline,
                )
                if warm_j is not None and not budget.expired():
                    if budget.try_accept(inst, warm_j, check_feas=True, clone=False):
                        improved_in_macro = True
                    work_j = warm_j.clone(copy_cache=True)
                    for _sw_j in range(4):
                        if budget.expired():
                            break
                        sw_imp = False
                        for k_j in range(inst.num_agents):
                            if budget.expired():
                                break
                            c_j = dp_single_agent_pass(
                                inst, work_j, k_j,
                                continuous_effort=continuous_effort, uniform_effort=uniform_effort,
                                use_adjoint_q=use_adjoint_q,
                            )
                            if c_j is not None and c_j.cos > work_j.cos + 1e-12:
                                work_j = c_j
                                sw_imp = True
                                if budget.try_accept(inst, work_j, check_feas=True, clone=False):
                                    improved_in_macro = True
                        if polish_init and repair_sweeps > 0 and not budget.expired():
                            work_p = work_j.clone(copy_cache=True)
                            for _rj in range(repair_sweeps):
                                if budget.expired():
                                    break
                                pc_j = work_p.cos
                                _, mv_j = fba_bsrr_window(
                                    inst, work_p, 0, inst.horizon - 1, max_sweeps=1,
                                    continuous_effort=continuous_effort, uniform_effort=uniform_effort,
                                    use_adjoint_q=use_adjoint_q, rng=rng, deadline=budget.deadline,
                                )
                                if mv_j == 0 or work_p.cos <= pc_j + 1e-12:
                                    break
                                if budget.expired():
                                    break
                                work_j = work_p.clone(copy_cache=True)
                                sw_imp = True
                                if budget.try_accept(inst, work_j, check_feas=True, clone=False):
                                    improved_in_macro = True
                        if not sw_imp:
                            break
            dp_escape_idx += 1

            assert budget.best is not None
            incumbent = budget.best
            if improved_in_macro and not budget.expired():
                pheromone.update(incumbent)
                history.append(float(incumbent.cos))

        prev_improved = improved_in_macro
        stagnation_count = 0 if improved_in_macro else (stagnation_count + 1)
        if rec is not None:
            macro_records.append(rec)

    assert budget.best is not None
    final_plan = budget.best if budget.best.b is not None else populate_cache(inst, budget.best)
    return final_plan, history, macro_records


def extract_ngasp_static_features(inst: SparseSearchInstance, atype: int = 0):
    """Exact 6-dim static node + 2-dim edge features matching NGASP (TEVC 2026) Eqs. (14)-(16)."""
    N = inst.num_cells
    H, W = inst.grid_h, inst.grid_w
    tbl = inst.type_tables[atype]

    rows = np.arange(H, dtype=np.float32)
    cols = np.arange(W, dtype=np.float32)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    p0 = inst.poc0.astype(np.float32)
    pmin, pmax = float(p0.min()), float(p0.max())
    p0_norm = (p0 - pmin) / max(pmax - pmin, 1e-12)

    amax = max(float(tbl.acc_deg.max()), 1.0)
    vmax = max(float(tbl.vis_deg.max()), 1.0)
    node_f = np.stack([
        rr.reshape(-1) / max(H - 1, 1),
        cc.reshape(-1) / max(W - 1, 1),
        p0_norm,
        tbl.acc_deg.astype(np.float32) / amax,
        tbl.vis_deg.astype(np.float32) / vmax,
        inst.obstacle_mask.astype(np.float32),
    ], axis=-1)

    src = tbl.edge_src.astype(np.int64)
    dst = tbl.edge_dst.astype(np.int64)
    alpha_rep = max(float(tbl.edge_dist.max()), 1e-6)
    # Detectability weight W(s, r) along accessible edges
    w_edge = np.zeros(len(src), dtype=np.float32)
    for i in range(len(src)):
        s, r = int(src[i]), int(dst[i])
        dv = int(tbl.vis_deg[s])
        if dv > 0:
            m = np.nonzero(tbl.vis_nbrs[s, :dv] == r)[0]
            if len(m) > 0:
                w_edge[i] = tbl.vis_w[s, m[0]]
    edge_f = np.stack([tbl.edge_dist / alpha_rep, w_edge], axis=-1).astype(np.float32)
    return node_f, edge_f, src, dst


def solve_ngasp(
    inst: SparseSearchInstance,
    ngasp_model: StaticNGASPNet,
    device: torch.device,
    num_iters: int = 50,
    num_ants: int = 16,
    rho: float = 0.9,
    xi: float = 1.0,
    beta: float = 1.5,
    beta_N: float = 1.0,
    gamma_dyn: float = 0.5,
    continuous_effort: bool = False,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float]]:
    """Faithful NGASP (TEVC 2026) inference baseline (extended cleanly to K >= 1 agents)."""
    budget = WallClockBudget(wall_budget_s=wall_budget_s, anytime_log=anytime_log)
    rng = np.random.default_rng(seed)
    K, T, N = inst.num_agents, inst.horizon, inst.num_cells
    M = inst.M_csr
    effort_fn = optimal_effort_continuous if continuous_effort else optimal_effort_discrete

    # One-shot frozen GNN inference on static POC_0 (NGASP Sec. IV-A)
    ngasp_model.eval()
    eta_neural_by_type: List[np.ndarray] = []
    with torch.no_grad():
        for atype in range(len(inst.type_tables)):
            nf, ef, src, dst = extract_ngasp_static_features(inst, atype)
            eta_node = ngasp_model(
                torch.from_numpy(nf).to(device),
                torch.from_numpy(ef).to(device),
                torch.from_numpy(src).to(device),
                torch.from_numpy(dst).to(device),
            ).cpu().numpy().astype(np.float64)
            emin, emax = float(eta_node.min()), float(eta_node.max())
            eta_norm = 0.25 + 0.75 * ((eta_node - emin) / max(emax - emin, 1e-8))
            eta_neural_by_type.append(eta_norm)

    tau_min = 0.1
    taus = [np.full(len(tbl.edge_src), tau_min, dtype=np.float64) for tbl in inst.type_tables]
    coords = inst.coords() if inst.max_turn_deg is not None else None

    history: List[float] = []
    if budget.expired():
        cmv_fb = solve_cmv(inst, competitive=True, continuous_effort=continuous_effort)
        budget.record_initial(inst, cmv_fb, check_feas=True)
        assert budget.best is not None
        return populate_cache(inst, budget.best), [float(budget.best.cos)]

    max_iters = 100000 if budget.deadline is not None else int(num_iters)
    denom_iters = max(1, (num_iters if budget.deadline is None else max(num_iters, 24)) - 1)
    for it in range(max_iters):
        if it > 0 and budget.expired():
            break
        frac = min(1.0, it / denom_iters)
        temp = 1.0 - 0.3 * frac
        soft_s = 0.25 * (1.0 - frac)
        eps = 0.05 * (1.0 - frac)

        iter_best: Optional[PlanState] = None
        for a_idx in range(num_ants):
            if (it > 0 or a_idx > 0) and budget.expired():
                break
            paths = np.zeros((K, T), dtype=np.int32)
            efforts = [
                np.zeros((T, inst.agent_tables(k).vis_nbrs.shape[1]), dtype=np.float64)
                for k in range(K)
            ]
            b_cur = inst.poc0.copy()
            cur = [inst.agents[k].start_cell for k in range(K)]
            ant_failed = False

            for t in range(T):
                if (it > 0 or a_idx > 0) and budget.expired():
                    ant_failed = True
                    break
                b_rem = b_cur.copy()
                for k in range(K):
                    atype = inst.agents[k].agent_type
                    tbl = inst.type_tables[atype]
                    if t > 0:
                        deg_a = int(tbl.acc_deg[cur[k]])
                        nbrs = tbl.acc_nbrs[cur[k], :deg_a]
                        eids = tbl.acc_edge_id[cur[k], :deg_a]
                        if coords is not None or inst.agents[k].depot_cell is not None:
                            p2 = int(paths[k, t - 2]) if t >= 2 else -1
                            kmask = feasible_next_mask(inst, k, t, p2, cur[k])
                            nbrs = nbrs[kmask]
                            eids = eids[kmask]
                        n_cands = len(nbrs)
                        if n_cands == 0:
                            ant_failed = True
                            break
                        if eps > 0.0 and rng.random() < eps:
                            cur[k] = int(nbrs[int(rng.integers(0, n_cands))])
                        else:
                            eta_n = eta_neural_by_type[atype][nbrs]
                            if soft_s > 0.0:
                                eta_soft = np.power(eta_n, 0.1)
                                eta_soft /= max(float(eta_soft.sum()), 1e-12)
                                eta_n_norm = eta_n / max(float(eta_n.sum()), 1e-12)
                                eta_n = (1.0 - soft_s) * eta_n_norm + soft_s * eta_soft
                            eta_dyn = (b_rem[nbrs] * N + 1e-6) * (tbl.vis_total_w[nbrs] + 1e-6)
                            eta_hyb = np.power(eta_n, 0.6 * beta_N) * np.power(eta_dyn, max(gamma_dyn, 1.0))
                            tau_v = taus[atype][eids]
                            scores = np.power(np.maximum(np.power(tau_v, xi) * np.power(eta_hyb, max(beta, 1.8)), 1e-30), 1.0 / temp)
                            s_sum = float(scores.sum())
                            if s_sum <= 1e-15 or not np.isfinite(s_sum):
                                cur[k] = int(nbrs[int(rng.integers(0, n_cands))])
                            else:
                                cur[k] = int(nbrs[int(rng.choice(n_cands, p=scores / s_sum))])
                    paths[k, t] = cur[k]
                    dv = int(tbl.vis_deg[cur[k]])
                    if dv > 0:
                        vn = tbl.vis_nbrs[cur[k], :dv]
                        vw = tbl.vis_w[cur[k], :dv]
                        e_opt, _ = effort_fn(b_rem[vn], vw, inst.agents[k].effort_budget)
                        efforts[k][t, :dv] = e_opt
                        b_rem[vn] *= np.exp(-vw * e_opt)
                if ant_failed:
                    break
                if t + 1 < T:
                    b_cur = M.dot(b_rem)

            if ant_failed:
                continue
            if inst.max_turn_deg is not None and not check_trajectory_feasibility(inst, paths).feasible:
                continue

            if inst.discount == 1.0:
                cand = PlanState(paths=paths, efforts=efforts, cos=float(1.0 - b_rem.sum()))
            else:
                cand = populate_cache(inst, PlanState(paths=paths, efforts=efforts, cos=0.0))
            budget.try_accept(inst, cand, check_feas=False, clone=False)
            if iter_best is None or cand.cos > iter_best.cos:
                iter_best = cand

        if budget.best is None:
            cmv_fb = solve_cmv(inst, competitive=True, continuous_effort=continuous_effort)
            budget.record_initial(inst, cmv_fb, check_feas=True)
        assert budget.best is not None
        if budget.expired():
            history.append(float(budget.best.cos))
            break
        if iter_best is None:
            iter_best = budget.best

        tau_max = max(tau_min * 2.0, budget.best.cos * 20.0)
        for atype in range(len(taus)):
            taus[atype] *= rho
        for k in range(K):
            atype = inst.agents[k].agent_type
            tbl = inst.type_tables[atype]
            pk = iter_best.paths[k]
            for t in range(T - 1):
                s, r = int(pk[t]), int(pk[t + 1])
                deg = int(tbl.acc_deg[s])
                m_idx = np.nonzero(tbl.acc_nbrs[s, :deg] == r)[0]
                if len(m_idx) > 0:
                    eid = int(tbl.acc_edge_id[s, m_idx[0]])
                    if eid >= 0:
                        taus[atype][eid] += iter_best.cos
        for atype in range(len(taus)):
            np.clip(taus[atype], tau_min, tau_max, out=taus[atype])
        history.append(float(budget.best.cos))

    assert budget.best is not None
    return populate_cache(inst, budget.best), history
