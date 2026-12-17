"""Strong Classical Baselines for Multi-Agent Dynamic Target Search (MA-OSPV):
  1. PDG (Probability-Density-Guided sampling / greedy, NGASP baseline)
  2. Greedy-Vis (Myopic Full-FoV visibility gain + Corollary-1 optimal single-step effort)
  3. MV & CMV (Wen et al., ESWA 2026: Rolling Maximum Value & Competitive Maximum Value)
  4. ACS & DACS (Classical & Dynamic Ant Colony System with time-collapsed MMAS, NGASP baselines)
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import time

import numpy as np

from ..env.instance import SparseSearchInstance
from ..env.adjoint import (
    backward_adjoint,
    forward_belief,
    optimal_effort_continuous,
    optimal_effort_discrete,
    uniform_effort_discrete,
)
from ._numba_kernels import (
    HAS_NUMBA,
    optimal_effort_continuous_njit,
    optimal_effort_discrete_njit,
    precompute_agent_step_rewards_njit,
    solve_node_dp_njit,
    solve_turn_dp_njit,
)
from .absrr import (
    PlanState,
    WallClockBudget,
    construct_greedy_initial_plan,
    dp_single_agent_pass,
    fba_bsrr_window,
    feasible_next_mask,
    find_feasible_path_with_rollback,
    populate_cache,
    recompute_efforts_along_paths,
)
from .feasibility import check_trajectory_feasibility


def solve_pdg(
    inst: SparseSearchInstance,
    num_samples: int = 32,
    temperature: float = 0.2,
    continuous_effort: bool = False,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
    respect_num_samples: bool = False,
) -> PlanState:
    """Probability-Density-Guided (PDG) sampling baseline (from NGASP TEVC 2026)."""
    budget = WallClockBudget(wall_budget_s=wall_budget_s, anytime_log=anytime_log)
    rng = np.random.default_rng(seed)
    K, T = inst.num_agents, inst.horizon
    M = inst.M_csr
    effort_fn = optimal_effort_continuous if continuous_effort else optimal_effort_discrete

    coords = inst.coords().astype(np.float64) if inst.max_turn_deg is not None else None

    def _rollback_feasible_plan() -> PlanState:
        paths_fb = np.zeros((K, T), dtype=np.int32)
        for k in range(K):
            p_k = find_feasible_path_with_rollback(inst, k, paths_fb[k], 1)
            if p_k is None:
                raise RuntimeError(
                    f"No kinematically feasible trajectory for agent {k} under max_turn_deg={inst.max_turn_deg}"
                )
            paths_fb[k] = p_k
        efforts_fb = recompute_efforts_along_paths(inst, paths_fb, effort_fn)
        return populate_cache(inst, PlanState(paths=paths_fb, efforts=efforts_fb, cos=0.0))

    max_samples = (
        int(num_samples)
        if (budget.deadline is None or respect_num_samples)
        else 1000000
    )
    for smp in range(max_samples):
        if smp > 0 and budget.expired():
            break
        paths = np.zeros((K, T), dtype=np.int32)
        efforts = [
            np.zeros((T, inst.agent_tables(k).vis_nbrs.shape[1]), dtype=np.float64)
            for k in range(K)
        ]
        b_cur = inst.poc0.copy()
        cur = [inst.agents[k].start_cell for k in range(K)]
        sample_failed = False

        for t in range(T):
            if smp > 0 and budget.expired():
                sample_failed = True
                break
            b_rem = b_cur.copy()
            for k in range(K):
                tbl = inst.agent_tables(k)
                if t > 0:
                    deg_a = int(tbl.acc_deg[cur[k]])
                    nbrs = tbl.acc_nbrs[cur[k], :deg_a]
                    if coords is not None or inst.agents[k].depot_cell is not None:
                        p2 = int(paths[k, t - 2]) if t >= 2 else -1
                        kmask = feasible_next_mask(inst, k, t, p2, cur[k])
                        nbrs_k = nbrs[kmask]
                    else:
                        nbrs_k = nbrs
                    if len(nbrs_k) == 0:
                        sample_failed = True
                        break
                    vals = b_rem[nbrs_k] + 1e-12
                    logits = np.log(vals) / max(temperature, 1e-3)
                    logits -= logits.max()
                    p = np.exp(logits)
                    p /= p.sum()
                    cur[k] = int(nbrs_k[int(rng.choice(len(nbrs_k), p=p))])
                paths[k, t] = cur[k]
                dv = int(tbl.vis_deg[cur[k]])
                if dv > 0:
                    vn = tbl.vis_nbrs[cur[k], :dv]
                    vw = tbl.vis_w[cur[k], :dv]
                    e_opt, _ = effort_fn(b_rem[vn], vw, inst.agents[k].effort_budget)
                    efforts[k][t, :dv] = e_opt
                    b_rem[vn] *= np.exp(-vw * e_opt)
            if sample_failed:
                break
            if t + 1 < T:
                b_cur = M.dot(b_rem)

        if sample_failed:
            continue
        if inst.max_turn_deg is not None and not check_trajectory_feasibility(inst, paths).feasible:
            continue
        cand = populate_cache(inst, PlanState(paths=paths, efforts=efforts, cos=0.0))
        budget.try_accept(inst, cand, check_feas=False, clone=False)

    if budget.best is None:
        budget.record_initial(inst, _rollback_feasible_plan(), check_feas=False)
    assert budget.best is not None
    return budget.best


def solve_greedy_vis(
    inst: SparseSearchInstance, continuous_effort: bool = False
) -> PlanState:
    """Myopic Full-FoV Visibility-Gain Greedy (no lookahead, no global multistart, no FBA-BSRR polish)."""
    from .absrr import construct_greedy_initial_plan
    return construct_greedy_initial_plan(
        inst, continuous_effort=continuous_effort, polish=False, use_global_multistart=False
    )


def solve_cmv(
    inst: SparseSearchInstance,
    competitive: bool = True,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
) -> PlanState:
    """Rolling Competitive Maximum Value (CMV) & MV baseline (Wen et al., ESWA 2026).

    At each step t, scores every free cell r by V_{k,t}(r) = EP_t(r) * gain_k / max(dist(p_k, r)/alpha_k, eps),
    assigns distinct target cells 1-to-1 across agents (CMV) or independently (MV),
    moves each agent 1 feasible step toward its assigned target cell, and allocates optimal single-step effort.
    """
    K, T, N = inst.num_agents, inst.horizon, inst.num_cells
    coords = inst.coords()  # (N, 2)
    free_cells = np.nonzero(~inst.obstacle_mask)[0]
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
    M = inst.M_csr
    cur = [inst.agents[k].start_cell for k in range(K)]
    preplanned: List[Optional[np.ndarray]] = [None] * K

    for t in range(T):
        if t > 0:
            # Top-M candidate cells by current EP_t to keep O(K * M) fast even at N=10,000
            top_m = min(len(free_cells), max(64, 16 * K))
            ep_free = b_cur[free_cells]
            if top_m < len(free_cells):
                top_idx = np.argpartition(-ep_free, top_m)[:top_m]
                cand_cells = free_cells[top_idx]
            else:
                cand_cells = free_cells

            cand_xy = coords[cand_cells]  # (M, 2)
            cand_ep = b_cur[cand_cells]  # (M,)
            V_mat = np.zeros((K, len(cand_cells)), dtype=np.float64)
            for k in range(K):
                d = np.hypot(cand_xy[:, 0] - coords[cur[k], 0], cand_xy[:, 1] - coords[cur[k], 1])
                et = np.maximum(d / max(inst.agents[k].alpha, 1e-3), 0.5)
                V_mat[k] = cand_ep * inst.agents[k].sensor_gain / et

            assigned_targets = [-1] * K
            if competitive:
                # Greedy global descending sort matching Wen et al. Alg. CMV
                flat_order = np.argsort(-V_mat.ravel())
                used_k = set()
                used_c = set()
                for fidx in flat_order:
                    k_i = int(fidx // len(cand_cells))
                    c_i = int(fidx % len(cand_cells))
                    if k_i in used_k or c_i in used_c:
                        continue
                    assigned_targets[k_i] = int(cand_cells[c_i])
                    used_k.add(k_i)
                    used_c.add(c_i)
                    if len(used_k) == K:
                        break
            else:
                for k in range(K):
                    assigned_targets[k] = int(cand_cells[int(np.argmax(V_mat[k]))])

            # Step each agent toward its assigned target along feasible surviving neighbors
            for k in range(K):
                if preplanned[k] is not None:
                    cur[k] = int(preplanned[k][t])
                    continue
                tgt = assigned_targets[k]
                tbl = inst.agent_tables(k)
                deg_a = int(tbl.acc_deg[cur[k]])
                nbrs = tbl.acc_nbrs[cur[k], :deg_a]
                if inst.max_turn_deg is not None or inst.agents[k].depot_cell is not None:
                    p2 = int(paths[k, t - 2]) if t >= 2 else -1
                    kmask = feasible_next_mask(inst, k, t, p2, cur[k])
                    nbrs = nbrs[kmask]
                if len(nbrs) == 0:
                    def _rank_tgt(_ts: int, _p: int, cs: np.ndarray, target: int = tgt) -> np.ndarray:
                        if target < 0:
                            return np.arange(len(cs), dtype=np.int64)
                        return np.argsort(
                            np.hypot(coords[cs, 0] - coords[target, 0], coords[cs, 1] - coords[target, 1])
                        )

                    repaired_k = find_feasible_path_with_rollback(
                        inst, k, paths[k], t, rank_candidates_fn=_rank_tgt
                    )
                    if repaired_k is None:
                        raise RuntimeError(
                            f"No kinematically feasible trajectory for agent {k} from step t={t} "
                            f"under max_turn_deg={inst.max_turn_deg}"
                        )
                    preplanned[k] = repaired_k
                    cur[k] = int(repaired_k[t])
                elif tgt >= 0:
                    d_to_tgt = np.hypot(
                        coords[nbrs, 0] - coords[tgt, 0],
                        coords[nbrs, 1] - coords[tgt, 1],
                    )
                    cur[k] = int(nbrs[int(np.argmin(d_to_tgt))])
                else:
                    cur[k] = int(nbrs[0])

        b_rem = b_cur.copy()
        for k in range(K):
            paths[k, t] = cur[k]
            tbl = inst.agent_tables(k)
            dv = int(tbl.vis_deg[cur[k]])
            if dv > 0:
                vn = tbl.vis_nbrs[cur[k], :dv]
                vw = tbl.vis_w[cur[k], :dv]
                e_opt, _ = effort_fn(b_rem[vn], vw, inst.agents[k].effort_budget)
                efforts[k][t, :dv] = e_opt
                b_rem[vn] *= np.exp(-vw * e_opt)

        if t + 1 < T:
            b_cur = M.dot(b_rem)

    if any(p is not None for p in preplanned):
        for k in range(K):
            if preplanned[k] is not None:
                paths[k] = preplanned[k]
        efforts = recompute_efforts_along_paths(inst, paths, effort_fn)

    if inst.max_turn_deg is not None:
        rep = check_trajectory_feasibility(inst, paths)
        if not rep.feasible:
            raise RuntimeError(f"CMV plan failed feasibility check: {rep.first_violation}")
    return populate_cache(inst, PlanState(paths=paths, efforts=efforts, cos=0.0))


def _solve_classical_aco_core(
    inst: SparseSearchInstance,
    num_iters: int = 50,
    num_ants: int = 16,
    dynamic_schedule: bool = False,
    rho: float = 0.9,
    xi: float = 1.0,
    beta: float = 2.0,
    continuous_effort: bool = False,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float]]:
    """Faithful classical ACS / DACS with time-collapsed MMAS sparse pheromones (NGASP baselines)."""
    budget = WallClockBudget(wall_budget_s=wall_budget_s, anytime_log=anytime_log)
    rng = np.random.default_rng(seed)
    K, T, N = inst.num_agents, inst.horizon, inst.num_cells
    M = inst.M_csr
    effort_fn = optimal_effort_continuous if continuous_effort else optimal_effort_discrete

    tau_min = 0.1
    # Time-collapsed sparse pheromone per agent type (matches NGASP Eqs. 33-37 without O(N^2) blowup)
    taus = [np.full(len(tbl.edge_src), tau_min, dtype=np.float64) for tbl in inst.type_tables]
    coords = inst.coords() if inst.max_turn_deg is not None else None

    history: List[float] = []

    max_iters = 100000 if budget.deadline is not None else int(num_iters)
    denom_iters = max(1, (num_iters if budget.deadline is None else max(num_iters, 24)) - 1)
    for it in range(max_iters):
        if it > 0 and budget.expired():
            break
        if dynamic_schedule:
            frac = min(1.0, it / denom_iters)
            temp = 1.0 + 1.0 * frac
            eps = 0.0 + 0.05 * frac
        else:
            temp = 1.0
            eps = 0.0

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
                        if len(nbrs) == 0:
                            ant_failed = True
                            break
                        if eps > 0.0 and rng.random() < eps:
                            cur[k] = int(nbrs[int(rng.integers(0, len(nbrs)))])
                        else:
                            tau_v = taus[atype][eids]
                            # Classical ACS heuristic: local visibility weight + current POC_t(r) * N
                            eta_v = (b_rem[nbrs] * N + 1e-6) * (tbl.vis_total_w[nbrs] + 1e-6)
                            scores = np.power(tau_v, xi) * np.power(eta_v, beta)
                            if temp != 1.0:
                                scores = np.power(np.maximum(scores, 1e-30), 1.0 / temp)
                            s_sum = float(scores.sum())
                            if s_sum <= 1e-15 or not np.isfinite(s_sum):
                                cur[k] = int(nbrs[int(rng.integers(0, len(nbrs)))])
                            else:
                                cur[k] = int(nbrs[int(rng.choice(len(nbrs), p=scores / s_sum))])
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

            # Fast COS directly from final b_rem if undiscounted
            if inst.discount == 1.0:
                cos_val = float(1.0 - b_rem.sum())
                cand = PlanState(paths=paths, efforts=efforts, cos=cos_val)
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

        # MMAS evaporation + elitist deposit (NGASP Eqs. 34-37)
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
    final_plan = populate_cache(inst, budget.best)
    return final_plan, history


def solve_acs(
    inst: SparseSearchInstance,
    num_iters: int = 50,
    num_ants: int = 16,
    continuous_effort: bool = False,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float]]:
    return _solve_classical_aco_core(
        inst, num_iters=num_iters, num_ants=num_ants, dynamic_schedule=False,
        continuous_effort=continuous_effort, seed=seed,
        wall_budget_s=wall_budget_s, anytime_log=anytime_log,
    )


def solve_dacs(
    inst: SparseSearchInstance,
    num_iters: int = 50,
    num_ants: int = 16,
    continuous_effort: bool = False,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float]]:
    return _solve_classical_aco_core(
        inst, num_iters=num_iters, num_ants=num_ants, dynamic_schedule=True,
        continuous_effort=continuous_effort, seed=seed,
        wall_budget_s=wall_budget_s, anytime_log=anytime_log,
    )


def solve_fab_pointwise(
    inst: SparseSearchInstance,
    max_sweeps: int = 20,
    continuous_effort: bool = False,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float]]:
    """Classical Coordinate-wise Forward-And-Backward (FAB) Search Theory baseline.

    Uses greedy/CMV initialization + iterative exact forward belief (b_t) and
    backward survival (q_t) alternating coordinate optimization with Corollary-1
    effort equalization (no ACO pheromone, no spatiotemporal perturbation, no GNN).
    Under wall_budget_s, performs randomized feasible PDG restarts + FAB sweeps.
    """
    t_start = time.perf_counter()
    budget = WallClockBudget(wall_budget_s=wall_budget_s, anytime_log=anytime_log, t_start=t_start)
    rng = np.random.default_rng(seed)

    init0 = construct_greedy_initial_plan(
        inst, continuous_effort=continuous_effort, use_adjoint_q=True, polish=False
    )
    budget.record_initial(inst, init0, check_feas=True)
    assert budget.best is not None
    history: List[float] = [float(budget.best.cos)]

    def _polish_and_accept(start_plan: PlanState) -> None:
        work = start_plan.clone(copy_cache=True)
        for _sw in range(max_sweeps):
            if budget.expired():
                break
            prev_c = work.cos
            _, mv = fba_bsrr_window(
                inst, work, 0, inst.horizon - 1,
                max_sweeps=1, continuous_effort=continuous_effort, use_adjoint_q=True, rng=rng,
                deadline=budget.deadline,
            )
            budget.try_accept(inst, work, check_feas=True, clone=True)
            if mv == 0 or work.cos <= prev_c + 1e-12:
                break

    _polish_and_accept(budget.best)
    history.append(float(budget.best.cos))

    if budget.deadline is not None:
        restart = 0
        while not budget.expired(slack_s=1e-4):
            restart += 1
            rem = budget.remaining()
            if rem is None or rem <= 1e-4:
                break
            cand = solve_pdg(
                inst, num_samples=4, temperature=0.35,
                continuous_effort=continuous_effort, seed=seed + 1009 * restart,
                wall_budget_s=rem, respect_num_samples=True,
            )
            budget.try_accept(inst, cand, check_feas=True, clone=False)
            if budget.expired():
                break
            _polish_and_accept(cand)
            history.append(float(budget.best.cos))

    assert budget.best is not None
    return populate_cache(inst, budget.best), history


def _fab_dp_single_agent_pass(
    inst: SparseSearchInstance,
    plan: PlanState,
    k: int,
    continuous_effort: bool = False,
) -> Optional[PlanState]:
    """Solve one Brown/Washburn Horizon-DP FAB subproblem for agent k against exact teammate fields."""
    return dp_single_agent_pass(inst, plan, k, continuous_effort=continuous_effort)


def solve_fab_dp(
    inst: SparseSearchInstance,
    max_iters: int = 12,
    continuous_effort: bool = False,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float]]:
    """Classical Moving-Target Horizon-DP Forward-And-Backward (FAB) Search Theory baseline.

    Implements Brown (1980) / Washburn (1998) / Stone-Royset-Washburn iterative
    per-agent Viterbi Dynamic Programming over exact forward/backward adjoint fields
    (b_{-k}, q_{-k}), strictly respecting kinematic turn & d_max constraints, with
    exact nonlinear monotonic evaluation, coordinate FAB polish, and randomized
    feasible restarts under equal wall_budget_s.
    """
    t_start = time.perf_counter()
    budget = WallClockBudget(wall_budget_s=wall_budget_s, anytime_log=anytime_log, t_start=t_start)
    rng = np.random.default_rng(seed)

    def _run_dp_fab_from(init_plan: PlanState) -> Tuple[PlanState, List[float]]:
        cur_p = init_plan.clone(copy_cache=True)
        sub_hist: List[float] = []
        for it in range(max_iters):
            if budget.expired():
                break
            improved_any = False
            for k in range(inst.num_agents):
                if budget.expired():
                    break
                cand = _fab_dp_single_agent_pass(inst, cur_p, k, continuous_effort=continuous_effort)
                if cand is not None:
                    if cand.cos > cur_p.cos + 1e-12 and (
                        inst.max_turn_deg is None or check_trajectory_feasibility(inst, cand.paths).feasible
                    ):
                        if not budget.expired():
                            cur_p = cand
                            improved_any = True
                            budget.try_accept(inst, cur_p, check_feas=False, clone=False)
                    elif cand.cos <= cur_p.cos + 1e-12 and not budget.expired():
                        for _ps in range(2):
                            if budget.expired():
                                break
                            prev_ck = cand.cos
                            _, mvk = fba_bsrr_window(
                                inst, cand, 0, inst.horizon - 1, agent_ids=[k],
                                max_sweeps=1, continuous_effort=continuous_effort, use_adjoint_q=True, rng=rng,
                                deadline=budget.deadline,
                            )
                            if cand.cos > cur_p.cos + 1e-12 and (
                                inst.max_turn_deg is None or check_trajectory_feasibility(inst, cand.paths).feasible
                            ):
                                if budget.expired():
                                    break
                                cur_p = cand.clone(copy_cache=True)
                                improved_any = True
                                budget.try_accept(inst, cur_p, check_feas=False, clone=False)
                            if mvk == 0 or cand.cos <= prev_ck + 1e-12:
                                break
            if not budget.expired():
                work_p = cur_p.clone(copy_cache=True)
                for _swp in range(3):
                    if budget.expired():
                        break
                    prev_c = work_p.cos
                    _, moves = fba_bsrr_window(
                        inst, work_p, 0, inst.horizon - 1,
                        max_sweeps=1, continuous_effort=continuous_effort, use_adjoint_q=True, rng=rng,
                        deadline=budget.deadline,
                    )
                    if moves == 0 or work_p.cos <= prev_c + 1e-12:
                        break
                    if budget.expired():
                        break
                    cur_p = work_p.clone(copy_cache=True)
                    improved_any = True
                    budget.try_accept(inst, cur_p, check_feas=True, clone=False)
            assert budget.best is not None
            sub_hist.append(float(budget.best.cos))
            if not improved_any:
                break
        return cur_p, sub_hist

    init0 = construct_greedy_initial_plan(
        inst, continuous_effort=continuous_effort, use_adjoint_q=True, polish=False
    )
    budget.record_initial(inst, init0, check_feas=True)
    assert budget.best is not None
    history: List[float] = [float(budget.best.cos)]

    _, sub0 = _run_dp_fab_from(budget.best)
    history.extend(sub0)

    if budget.deadline is not None:
        restart = 0
        while not budget.expired(slack_s=1e-4):
            restart += 1
            rem = budget.remaining()
            if rem is None or rem <= 1e-4:
                break
            warm = solve_pdg(
                inst, num_samples=4, temperature=0.35,
                continuous_effort=continuous_effort, seed=seed + 2027 * restart,
                wall_budget_s=rem, respect_num_samples=True,
            )
            budget.try_accept(inst, warm, check_feas=True, clone=False)
            if budget.expired():
                break
            _, _sub_h = _run_dp_fab_from(warm)
            history.append(float(budget.best.cos))

    assert budget.best is not None
    return populate_cache(inst, budget.best), history
