"""Decoupled Large Neighborhood Search (LNS) Operator Library, Candidate Windows,
and Shared Acceptance Criterion for DyNA-LNS & Classical ALNS Baselines.

All path transitions and effort allocations are strictly mathematical:
  - Op0 (OP_LOCAL_FBA): Incremental window bridge/tail perturbation + FBA-BSRR
  - Op1 (OP_SINGLE_DP): Full-horizon single-agent Adjoint-DP re-plan + FBA polish
  - Op2 (OP_COUPLED_PAIR): Symmetric dual-agent destroy-and-rebuild + joint FBA
  - Op3 (OP_ESCAPE): Pheromone diversification + joint soft rollout + alternating DP

Zero per-edge neural logits are injected into local step sampling.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..env.adjoint import (
    backward_adjoint,
    forward_belief,
    optimal_effort_continuous,
    optimal_effort_discrete,
    uniform_effort_discrete,
)
from ..env.instance import SparseSearchInstance
from ._numba_kernels import (
    HAS_NUMBA,
    bounded_bfs_dist_njit,
    bounded_turn_reach_njit,
    csr_matvec_prod_into,
    optimal_effort_continuous_njit,
    optimal_effort_discrete_njit,
    score_fov_neighbors_njit,
    uniform_effort_discrete_njit,
)
from .absrr import (
    LNSWorkspace,
    PlanState,
    TimeStratifiedPheromone,
    WallClockBudget,
    _bounded_bfs_distances,
    _bounded_turn_reachable,
    dp_single_agent_pass,
    eval_window_cos,
    fba_bsrr_window,
    feasible_next_mask,
    get_turn_dmax,
    heading_valid_mask,
    populate_cache,
    retreat_window_q,
    sync_accepted_window,
)
from .feasibility import check_trajectory_feasibility

OP_LOCAL_FBA = 0
OP_SINGLE_DP = 1
OP_COUPLED_PAIR = 2
OP_ESCAPE = 3
NUM_LNS_OPS = 4

OP_NAMES = ("Local-FBA", "Single-DP", "Coupled-Pair", "Escape")
TEMP_TIERS = (0.25, 0.60, 1.25)  # intensify, balanced, explore
NUM_TEMP_TIERS = len(TEMP_TIERS)


@dataclass
class CandidateWindow:
    """Structured LNS neighborhood specification independent of map size N or fleet size K."""

    kind: str  # single_hotspot | single_tail | single_full | pair_window | pair_full | fleet_global
    agent_a: int
    agent_b: int
    t_a: int
    t_b: int
    is_bridge: bool
    tier: int  # 0..5 matching kind order
    conflict_score: float = 0.0
    residual_gap: float = 0.0


@dataclass
class LNSAcceptanceCriterion:
    """Shared two-state Record-to-Record / Threshold Acceptance rule across all controllers.

    Return codes:
      3 : new global best (cand.cos > best.cos + tol)
      2 : strict current_plan improvement without beating global best
      1 : bounded exploratory worse acceptance (cand.cos >= best.cos - slack)
      0 : rejected
    """

    tol_max: float = 0.004
    cos_init: float = 0.0
    tol: float = 1e-12

    def slack(self, progress: float) -> float:
        p = float(np.clip(progress, 0.0, 1.0))
        scale = max(1.0 - float(self.cos_init), 0.05)
        return float(self.tol_max) * scale * (1.0 - p)

    def classify(
        self,
        cand_cos: float,
        current_cos: float,
        best_cos: float,
        progress: float,
        allow_explore: bool = True,
    ) -> int:
        if cand_cos > best_cos + self.tol:
            return 3
        if cand_cos > current_cos + self.tol:
            return 2
        if allow_explore and self.tol_max > 0.0:
            if cand_cos >= best_cos - self.slack(progress) - self.tol:
                return 1
        return 0


def _compute_agent_segment_metrics(
    inst: SparseSearchInstance, plan: PlanState
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-agent step overlap conflict, neighbor residual gap, and pairwise FoV overlap."""
    K, T = plan.paths.shape
    N = inst.num_cells
    b = plan.b if plan.b is not None else np.broadcast_to(inst.poc0[None, :], (T, N))
    S = plan.S if plan.S is not None else np.ones((T, N), dtype=np.float64)
    q = plan.q if plan.q is not None else np.ones((T, N), dtype=np.float64)

    phi_res = b * S * q  # residual uncaptured potential
    cov_cnt = np.zeros((T, N), dtype=np.int32)
    agent_cov_cells: List[List[np.ndarray]] = [[] for _ in range(K)]

    for k in range(K):
        tbl = inst.agent_tables(k)
        pk = plan.paths[k]
        ek = plan.efforts[k]
        for t in range(T):
            s = int(pk[t])
            dv = int(tbl.vis_deg[s]) if s >= 0 else 0
            if dv > 0 and float(ek[t, :dv].sum()) > 1e-12:
                active = tbl.vis_nbrs[s, :dv][ek[t, :dv] > 1e-12]
                if len(active) > 0:
                    cov_cnt[t, active] += 1
                    agent_cov_cells[k].append(active)
                else:
                    agent_cov_cells[k].append(np.empty(0, dtype=np.int32))
            else:
                agent_cov_cells[k].append(np.empty(0, dtype=np.int32))

    overlap_kt = np.zeros((K, T), dtype=np.float64)
    gap_kt = np.zeros((K, T), dtype=np.float64)
    pair_conflict = np.zeros((K, K, T), dtype=np.float64)
    coords = inst.coords()
    inv_prox_scale = 1.0 / max(inst.cell_size * 8.0, 1e-6)
    mark = np.full(N, -1, dtype=np.int32)
    mark_id = 0
    agent_tbls = [inst.agent_tables(k) for k in range(K)]

    for t in range(T):
        pt = phi_res[t]
        denom_t = max(float(pt.sum()), 1e-12)
        for k in range(K):
            cells_k = agent_cov_cells[k][t]
            if len(cells_k) > 0:
                shared = cov_cnt[t, cells_k] > 1
                if np.any(shared):
                    overlap_kt[k, t] = float(pt[cells_k[shared]].sum()) / denom_t

            # One-step accessible residual gap near current agent location
            s = int(plan.paths[k, t])
            if s >= 0:
                tbl = agent_tbls[k]
                da = int(tbl.acc_deg[s])
                nbrs_a = tbl.acc_nbrs[s, :da]
                gap_kt[k, t] = float(pt[nbrs_a].mean()) / denom_t

        for k1 in range(K):
            c1 = agent_cov_cells[k1][t]
            if len(c1) == 0:
                continue
            mark_id += 1
            mark[c1] = mark_id
            p1 = int(plan.paths[k1, t])
            x1, y1 = float(coords[p1, 0]), float(coords[p1, 1])
            for k2 in range(k1 + 1, K):
                c2 = agent_cov_cells[k2][t]
                if len(c2) == 0:
                    continue
                both_mask = mark[c2] == mark_id
                if np.any(both_mask):
                    # Deduplicate matches if c2 contains repeats (exact np.intersect1d parity)
                    hits = c2[both_mask]
                    mark_id2 = mark_id + 1000000
                    acc = 0.0
                    for hcell in hits:
                        hc = int(hcell)
                        if mark[hc] != mark_id2:
                            mark[hc] = mark_id2
                            acc += float(pt[hc])
                    # Restore mark[c1] tags for subsequent k2 sharing c1
                    mark[c1] = mark_id
                    val = acc / denom_t
                else:
                    p2 = int(plan.paths[k2, t])
                    d = float(np.hypot(x1 - float(coords[p2, 0]), y1 - float(coords[p2, 1])))
                    val = 0.05 * max(0.0, 1.0 - d * inv_prox_scale)
                pair_conflict[k1, k2, t] = val
                pair_conflict[k2, k1, t] = val

    return overlap_kt, gap_kt, pair_conflict


def generate_candidate_windows(
    inst: SparseSearchInstance,
    plan: PlanState,
    window_len: int = 12,
    max_pairs: int = 3,
) -> List[CandidateWindow]:
    """Enumerate structured, scale-invariant single-agent, pair, and fleet LNS windows."""
    K, T = inst.num_agents, inst.horizon
    if plan.b is None or plan.S is None or plan.q is None:
        populate_cache(inst, plan)

    overlap_kt, gap_kt, pair_conflict = _compute_agent_segment_metrics(inst, plan)
    Lw = min(max(3, int(window_len)), max(2, T - 1))
    t_tail = max(0, min(T - 2, T - 1 - min(Lw, max(2, T // 2))))

    cands: List[CandidateWindow] = []
    for k in range(K):
        has_depot = inst.agents[k].depot_cell is not None
        step_score = 0.55 * overlap_kt[k] + 0.45 * gap_kt[k]

        # W0: hotspot anchor maximizing moving window conflict/gap sum
        max_start = max(0, (T - 1) - Lw)
        best_ta = 0
        best_sc = -1.0
        for ta in range(0, max_start + 1):
            tb = min(T - 1, ta + Lw)
            sc = float(step_score[ta : tb + 1].sum())
            if sc > best_sc:
                best_sc = sc
                best_ta = ta
        tb_hot = min(T - 1, best_ta + Lw)
        cands.append(
            CandidateWindow(
                kind="single_hotspot",
                agent_a=k,
                agent_b=-1,
                t_a=int(best_ta),
                t_b=int(tb_hot),
                is_bridge=bool(tb_hot < T - 1 or has_depot),
                tier=0,
                conflict_score=float(overlap_kt[k, best_ta : tb_hot + 1].mean()),
                residual_gap=float(gap_kt[k, best_ta : tb_hot + 1].mean()),
            )
        )

        # W1: tail window targeting late drifting escape clouds
        cands.append(
            CandidateWindow(
                kind="single_tail",
                agent_a=k,
                agent_b=-1,
                t_a=int(t_tail),
                t_b=T - 1,
                is_bridge=bool(has_depot),
                tier=1,
                conflict_score=float(overlap_kt[k, t_tail:].mean()),
                residual_gap=float(gap_kt[k, t_tail:].mean()),
            )
        )

        # W2: full horizon [0, T-1] (only valid target slot for Op1 Single-DP to avoid aliasing)
        cands.append(
            CandidateWindow(
                kind="single_full",
                agent_a=k,
                agent_b=-1,
                t_a=0,
                t_b=T - 1,
                is_bridge=bool(has_depot),
                tier=2,
                conflict_score=float(overlap_kt[k].mean()),
                residual_gap=float(gap_kt[k].mean()),
            )
        )

    if K >= 2:
        ranked_pairs: List[Tuple[float, int, int]] = []
        for k1 in range(K):
            for k2 in range(k1 + 1, K):
                ranked_pairs.append((float(pair_conflict[k1, k2].sum()), k1, k2))
        ranked_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        for _, k1, k2 in ranked_pairs[:max_pairs]:
            p_seq = pair_conflict[k1, k2]
            max_start = max(0, (T - 1) - Lw)
            best_ta, best_sc = 0, -1.0
            for ta in range(0, max_start + 1):
                tb = min(T - 1, ta + Lw)
                sc = float(p_seq[ta : tb + 1].sum())
                if sc > best_sc:
                    best_sc = sc
                    best_ta = ta
            tb_p = min(T - 1, best_ta + Lw)
            dep_pair = (inst.agents[k1].depot_cell is not None) or (
                inst.agents[k2].depot_cell is not None
            )
            cands.append(
                CandidateWindow(
                    kind="pair_window",
                    agent_a=k1,
                    agent_b=k2,
                    t_a=int(best_ta),
                    t_b=int(tb_p),
                    is_bridge=bool(tb_p < T - 1 or dep_pair),
                    tier=3,
                    conflict_score=float(p_seq[best_ta : tb_p + 1].mean()),
                    residual_gap=0.5 * float(gap_kt[k1, best_ta : tb_p + 1].mean() + gap_kt[k2, best_ta : tb_p + 1].mean()),
                )
            )
            cands.append(
                CandidateWindow(
                    kind="pair_full",
                    agent_a=k1,
                    agent_b=k2,
                    t_a=0,
                    t_b=T - 1,
                    is_bridge=bool(dep_pair),
                    tier=4,
                    conflict_score=float(p_seq.mean()),
                    residual_gap=0.5 * float(gap_kt[k1].mean() + gap_kt[k2].mean()),
                )
            )

    cands.append(
        CandidateWindow(
            kind="fleet_global",
            agent_a=-1,
            agent_b=-1,
            t_a=0,
            t_b=T - 1,
            is_bridge=False,
            tier=5,
            conflict_score=float(overlap_kt.mean()) if K > 0 else 0.0,
            residual_gap=float(gap_kt.mean()) if K > 0 else 0.0,
        )
    )
    return cands


def valid_action_masks(
    inst: SparseSearchInstance,
    candidates: List[CandidateWindow],
    remaining_s: Optional[float] = None,
    est_op_dt: Optional[Dict[int, float]] = None,
    enabled_ops: Optional[Tuple[int, ...]] = None,
) -> Dict[str, np.ndarray]:
    """Compute exact boolean masks: op_mask (4,) and tgt_masks (4, C)."""
    C = len(candidates)
    tgt_masks = np.zeros((NUM_LNS_OPS, C), dtype=bool)
    op_mask = np.zeros(NUM_LNS_OPS, dtype=bool)

    for idx, c in enumerate(candidates):
        if c.kind in ("single_hotspot", "single_tail", "single_full"):
            tgt_masks[OP_LOCAL_FBA, idx] = True
        if c.kind == "single_full":
            tgt_masks[OP_SINGLE_DP, idx] = True
        if c.kind == "pair_window" and inst.num_agents >= 2:
            tgt_masks[OP_COUPLED_PAIR, idx] = True
        if c.kind == "pair_full" and inst.num_agents >= 2:
            has_dep = (
                inst.agents[c.agent_a].depot_cell is not None
                or inst.agents[c.agent_b].depot_cell is not None
            )
            if not has_dep or inst.horizon >= 2:
                tgt_masks[OP_COUPLED_PAIR, idx] = True
        if c.kind == "fleet_global":
            tgt_masks[OP_ESCAPE, idx] = True

    allowed_set = set(enabled_ops) if enabled_ops is not None else {0, 1, 2, 3}
    for op in range(NUM_LNS_OPS):
        if op in allowed_set and np.any(tgt_masks[op]):
            op_mask[op] = True

    # Time-budget guard: disable heavy ops only if OP_LOCAL_FBA remains valid
    if remaining_s is not None and est_op_dt is not None and op_mask[OP_LOCAL_FBA]:
        for heavy_op in (OP_SINGLE_DP, OP_COUPLED_PAIR, OP_ESCAPE):
            if op_mask[heavy_op] and float(est_op_dt.get(heavy_op, 0.0)) > float(remaining_s) * 0.95:
                op_mask[heavy_op] = False
        if not np.any(op_mask):
            op_mask[OP_LOCAL_FBA] = True

    return {"op_mask": op_mask, "tgt_masks": tgt_masks}


def _strip_agent_window(
    inst: SparseSearchInstance,
    plan: PlanState,
    k: int,
    t_from_inc: int,
    t_to_inc: int,
) -> None:
    """Zero agent k's efforts over [t_from_inc, t_to_inc] and subtract cleanly from neg_log_S / S."""
    assert plan.neg_log_S is not None and plan.S is not None
    tbl = inst.agent_tables(k)
    ek = plan.efforts[k]
    pk = plan.paths[k]
    for ts in range(max(0, t_from_inc), min(inst.horizon, t_to_inc + 1)):
        old_p = int(pk[ts])
        dv = int(tbl.vis_deg[old_p]) if old_p >= 0 else 0
        if dv > 0:
            vn = tbl.vis_nbrs[old_p, :dv]
            vw = tbl.vis_w[old_p, :dv].astype(np.float64)
            np.subtract.at(plan.neg_log_S[ts], vn, vw * ek[ts, :dv])
            plan.neg_log_S[ts, vn] = np.maximum(plan.neg_log_S[ts, vn], 0.0)
            plan.S[ts, vn] = np.exp(-plan.neg_log_S[ts, vn])
        ek[ts, :] = 0.0


def _rollout_agent_window(
    inst: SparseSearchInstance,
    plan: PlanState,
    pheromone: TimeStratifiedPheromone,
    k: int,
    t_a: int,
    t_b: int,
    is_bridge: bool,
    rng: np.random.Generator,
    alpha_pher: float = 1.2,
    beta_heur: float = 1.0,
    temp: float = 0.60,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
) -> bool:
    """Analytic turn- and depot-feasible stochastic rollout for agent k inside [t_a, t_b]."""
    T = inst.horizon
    atype = inst.agents[k].agent_type
    tbl = inst.type_tables[atype]
    Q_k = inst.agents[k].effort_budget

    assert plan.b is not None and plan.q is not None and plan.S is not None and plan.neg_log_S is not None
    coords64 = inst.coords().astype(np.float64)
    coords_kin = coords64 if inst.max_turn_deg is not None else None
    d_max_k = get_turn_dmax(inst, atype)
    last_sample_step = (t_b - 1) if is_bridge else t_b
    if last_sample_step <= t_a:
        return True

    dist_to_end: Optional[Dict[int, int]] = None
    dist_arr: Optional[np.ndarray] = None
    turn_reach: Optional[List[set]] = None
    turn_reach_mat: Optional[np.ndarray] = None
    if is_bridge:
        anchor_cell = int(plan.paths[k, t_b])
        if HAS_NUMBA:
            dist_arr = bounded_bfs_dist_njit(tbl.rev_acc_nbrs, tbl.rev_acc_deg, anchor_cell, t_b - t_a)
            if inst.max_turn_deg is not None and (t_b - t_a) >= 2:
                post_anchor = int(plan.paths[k, t_b + 1]) if (t_b + 1) < T else -1
                cos_min_b = float(np.cos(np.deg2rad(float(inst.max_turn_deg)))) - 1e-6
                turn_reach_mat = bounded_turn_reach_njit(
                    len(tbl.edge_src),
                    t_b - t_a,
                    anchor_cell,
                    post_anchor,
                    cos_min_b,
                    coords64,
                    dist_arr,
                    tbl.acc_nbrs,
                    tbl.acc_deg,
                    tbl.acc_edge_id,
                    tbl.rev_acc_nbrs,
                    tbl.rev_acc_deg,
                    tbl.edge_src,
                    tbl.edge_dst,
                )
        else:
            dist_to_end = _bounded_bfs_distances(tbl.rev_acc_nbrs, tbl.rev_acc_deg, anchor_cell, t_b - t_a)
            if inst.max_turn_deg is not None and (t_b - t_a) >= 2:
                post_anchor = int(plan.paths[k, t_b + 1]) if (t_b + 1) < T else -1
                cos_min_b = float(np.cos(np.deg2rad(float(inst.max_turn_deg)))) - 1e-6
                turn_reach = _bounded_turn_reachable(
                    tbl, coords64, dist_to_end, anchor_cell, post_anchor, t_b - t_a, cos_min_b
                )

    if uniform_effort:
        effort_fn = uniform_effort_discrete
    elif continuous_effort:
        effort_fn = optimal_effort_continuous
    else:
        effort_fn = optimal_effort_discrete

    pk_nb = inst.numba_pack() if HAS_NUMBA else None
    M = inst.M_csr
    b_live = plan.b[t_a].copy()
    eta_buf = np.empty(tbl.acc_nbrs.shape[1], dtype=np.float64)
    e_opt_buf = np.empty(tbl.vis_nbrs.shape[1], dtype=np.float64)
    cur_p = int(plan.paths[k, t_a])

    for t in range(t_a, last_sample_step):
        t_next = t + 1
        if t_next > t_b or (is_bridge and t_next == t_b):
            break

        if pk_nb is not None:
            csr_matvec_prod_into(
                pk_nb["m_indptr"], pk_nb["m_indices"], pk_nb["m_data"],
                plan.S[t], b_live, plan.b[t_next],
            )
            b_live = plan.b[t_next]
        else:
            b_live = M.dot(plan.S[t] * b_live)
            plan.b[t_next] = b_live

        deg_a = int(tbl.acc_deg[cur_p])
        nbrs_a = tbl.acc_nbrs[cur_p, :deg_a]
        eids_a = tbl.acc_edge_id[cur_p, :deg_a]
        rem_hops = t_b - t_next

        if is_bridge and dist_arr is not None:
            valid = dist_arr[nbrs_a] <= rem_hops
        elif is_bridge and dist_to_end is not None:
            valid = np.array([dist_to_end.get(int(r), 10**9) <= rem_hops for r in nbrs_a], dtype=bool)
        else:
            valid = np.ones(deg_a, dtype=bool)

        if coords_kin is not None:
            p2 = int(plan.paths[k, t - 1]) if t >= 1 else -1
            if is_bridge and turn_reach_mat is not None and 1 <= rem_hops < turn_reach_mat.shape[0]:
                valid = valid & (eids_a >= 0) & (turn_reach_mat[rem_hops, eids_a] != 0)
            elif is_bridge and turn_reach is not None and 1 <= rem_hops < len(turn_reach):
                valid = valid & np.array([(cur_p, int(r)) in turn_reach[rem_hops] for r in nbrs_a], dtype=bool)
            elif is_bridge and (t_b - t_a) == 1 and t_next == t_b:
                valid = valid & (nbrs_a == int(plan.paths[k, t_b]))
            valid = heading_valid_mask(
                coords_kin, p2, cur_p, nbrs_a, inst.max_turn_deg, inst.cell_size,
                base_valid=valid, tbl=tbl, edge_ids=eids_a, d_max=d_max_k,
                rem_steps_after=max(0, (T - 1) - t_next),
            )
        if not np.any(valid):
            return False

        q_next = plan.q[t_next]
        neg_log_next = plan.neg_log_S[t_next]
        eta_vis = eta_buf[:deg_a]
        if HAS_NUMBA:
            score_fov_neighbors_njit(
                nbrs_a, valid, deg_a, Q_k, bool(use_adjoint_q),
                tbl.vis_nbrs, tbl.vis_w, tbl.vis_deg,
                b_live, q_next, neg_log_next, eta_vis,
            )
        else:
            eta_vis[:] = 0.0
            for idx in range(deg_a):
                if not valid[idx]:
                    continue
                r = int(nbrs_a[idx])
                dv = int(tbl.vis_deg[r])
                if dv == 0:
                    eta_vis[idx] = 1e-8
                    continue
                vn = tbl.vis_nbrs[r, :dv]
                vw = tbl.vis_w[r, :dv]
                qv = q_next[vn] if use_adjoint_q else 1.0
                phi_v = b_live[vn] * qv * np.exp(-neg_log_next[vn])
                e_bar = max(1.0, float(Q_k) / max(1.0, min(float(dv), 4.0)))
                eta_vis[idx] = float(np.dot(phi_v, -np.expm1(-vw.astype(np.float64) * e_bar))) + 1e-10

        max_eta = float(eta_vis[valid].max()) if np.any(valid) else 1.0
        eta_norm = np.maximum(eta_vis / max(max_eta, 1e-12), 2e-3)
        ep = pheromone.epoch_of(t)
        tau_a = pheromone.tables[atype][ep, eids_a].astype(np.float64)
        base_log = (alpha_pher * np.log(np.maximum(tau_a, 1e-8)) + beta_heur * np.log(eta_norm)) / max(temp, 1e-3)
        base_log[~valid] = -1e30
        shifted = base_log - float(base_log[valid].max())
        probs = np.exp(shifted)
        probs[~valid] = 0.0
        p_sum = float(probs.sum())
        if p_sum <= 0.0 or not np.isfinite(p_sum):
            probs = valid.astype(np.float64)
            probs /= probs.sum()
        else:
            probs /= p_sum

        slot = int(rng.choice(deg_a, p=probs))
        chosen_r = int(nbrs_a[slot])
        plan.paths[k, t_next] = chosen_r
        plan.efforts[k][t_next, :] = 0.0
        dv_c = int(tbl.vis_deg[chosen_r])
        if dv_c > 0:
            vn_c = tbl.vis_nbrs[chosen_r, :dv_c]
            vw_c = tbl.vis_w[chosen_r, :dv_c]
            qv_c = q_next[vn_c] if use_adjoint_q else 1.0
            phi_c = b_live[vn_c] * qv_c * np.exp(-neg_log_next[vn_c])
            if HAS_NUMBA:
                if uniform_effort:
                    uniform_effort_discrete_njit(phi_c, vw_c, dv_c, Q_k, e_opt_buf)
                elif continuous_effort:
                    optimal_effort_continuous_njit(phi_c, vw_c, dv_c, float(Q_k), e_opt_buf)
                else:
                    optimal_effort_discrete_njit(phi_c, vw_c, dv_c, Q_k, e_opt_buf)
                e_opt = e_opt_buf[:dv_c]
            else:
                e_opt, _ = effort_fn(phi_c, vw_c, Q_k)
            plan.efforts[k][t_next, :dv_c] = e_opt
            np.add.at(plan.neg_log_S[t_next], vn_c, vw_c * e_opt)
            plan.S[t_next, vn_c] = np.exp(-plan.neg_log_S[t_next, vn_c])
        cur_p = chosen_r
    return True


def _repopulate_cache_preserving_paths(inst: SparseSearchInstance, plan: PlanState) -> None:
    """Recompute neg_log_S, S, b, q in-place from current paths & efforts without allocating new PlanState."""
    T, N = inst.horizon, inst.num_cells
    if plan.neg_log_S is None:
        plan.neg_log_S = np.zeros((T, N), dtype=np.float64)
    else:
        plan.neg_log_S.fill(0.0)
    for k in range(inst.num_agents):
        tbl = inst.agent_tables(k)
        pk = plan.paths[k]
        ek = plan.efforts[k]
        for t in range(T):
            s = int(pk[t])
            dv = int(tbl.vis_deg[s]) if s >= 0 else 0
            if dv > 0:
                np.add.at(plan.neg_log_S[t], tbl.vis_nbrs[s, :dv], tbl.vis_w[s, :dv] * ek[t, :dv])
    plan.S = np.exp(-plan.neg_log_S)
    plan.b, b_plus = forward_belief(inst, plan.S)
    plan.q = backward_adjoint(inst, plan.S)
    if inst.discount == 1.0:
        plan.cos = float(1.0 - b_plus[-1].sum())
    else:
        plan.cos = float(np.dot(inst.step_weights(), ((1.0 - plan.S) * plan.b).sum(axis=1)))


def _reset_myopic_q(inst: SparseSearchInstance, plan: PlanState) -> None:
    plan.q = np.broadcast_to(inst.step_weights()[:, None], (inst.horizon, inst.num_cells)).copy()


def _refresh_guidance_after_strip(
    inst: SparseSearchInstance,
    work: PlanState,
    t_a: int,
    q_start: int,
    use_adjoint_q: bool,
    use_incremental_eval: bool,
) -> None:
    if use_incremental_eval:
        retreat_window_q(inst, work, t_a, q_start, use_adjoint_q=use_adjoint_q)
    else:
        _repopulate_cache_preserving_paths(inst, work)
        if not use_adjoint_q:
            _reset_myopic_q(inst, work)


def _score_cand_state(
    inst: SparseSearchInstance,
    work: PlanState,
    t_a: int,
    t_b: int,
    ws_local: LNSWorkspace,
    use_adjoint_q: bool,
    use_incremental_eval: bool,
) -> float:
    """Return exact global COS while keeping guidance buffer `work.q` faithful to `use_adjoint_q`."""
    if not use_incremental_eval:
        _repopulate_cache_preserving_paths(inst, work)
        if not use_adjoint_q:
            _reset_myopic_q(inst, work)
        return float(work.cos)
    if use_adjoint_q:
        return eval_window_cos(inst, work, t_a, t_b, ws_local)
    sync_accepted_window(inst, work, t_a, t_b, ws_local, use_adjoint_q=False)
    return float(work.cos)


def execute_lns_operator(
    inst: SparseSearchInstance,
    ws: LNSWorkspace,
    current_plan: PlanState,
    pheromone: TimeStratifiedPheromone,
    op_id: int,
    cand: CandidateWindow,
    temp_tier_idx: int,
    rng: np.random.Generator,
    budget: WallClockBudget,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    use_incremental_eval: bool = True,
    forced_pair_order: Optional[int] = None,
) -> Tuple[Optional[PlanState], float, Tuple[int, int]]:
    """Execute one pure mathematical LNS operator without mutating `current_plan`.

    Returns (candidate_plan_or_None, elapsed_dt, dirty_window=(t_a, t_b)).
    """
    t0 = time.perf_counter()
    T, K = inst.horizon, inst.num_agents
    temp = TEMP_TIERS[int(np.clip(temp_tier_idx, 0, NUM_TEMP_TIERS - 1))]
    deadline = budget.deadline

    if current_plan.b is None or current_plan.q is None or current_plan.neg_log_S is None:
        populate_cache(inst, current_plan)

    if op_id == OP_LOCAL_FBA:
        k = int(cand.agent_a)
        base_ta, base_tb = int(cand.t_a), int(cand.t_b)
        Lw_win = max(2, base_tb - base_ta)
        work = current_plan.clone(copy_cache=True)
        ws_local = LNSWorkspace(
            T=ws.T, K=ws.K, N=ws.N,
            prefix_cos=ws.prefix_cos.copy(),
            eff_pad=ws.eff_pad,
        )
        has_dep = inst.agents[k].depot_cell is not None
        best_trial_snap = None
        best_trial_cos = -1.0
        best_win = (base_ta, base_tb)

        num_trials = 3 if temp_tier_idx > 0 else 2
        repair_agents = list(range(K)) if K <= 4 else [k, (k + 1) % K]

        for tr_idx in range(num_trials):
            if deadline is not None and tr_idx > 0 and time.perf_counter() >= deadline:
                break
            if tr_idx > 0 and cand.kind == "single_hotspot" and (T - 1) > Lw_win:
                shift = int(rng.integers(-2, 3))
                t_a = int(np.clip(base_ta + shift, 0, max(0, (T - 1) - Lw_win)))
                t_b = min(T - 1, t_a + Lw_win)
                is_bridge = bool(t_b < T - 1 or has_dep)
            else:
                t_a, t_b, is_bridge = base_ta, base_tb, bool(cand.is_bridge)

            q_start = min(T - 1, t_b) if is_bridge else (T - 1)
            last_sample = (t_b - 1) if is_bridge else t_b
            need_full_snap = (not use_incremental_eval) or (not use_adjoint_q)
            tr_snap = ws_local.snapshot_window(work, t_a, t_b)
            b_full_save = work.b.copy() if need_full_snap else None
            q_full_save = work.q.copy() if need_full_snap else None
            pref_save = ws_local.prefix_cos.copy() if need_full_snap else None

            def _restore_trial() -> None:
                ws_local.restore_window(work, tr_snap)
                if need_full_snap:
                    work.b[:] = b_full_save
                    work.q[:] = q_full_save
                    ws_local.prefix_cos[:] = pref_save

            _strip_agent_window(inst, work, k, t_a + 1, last_sample)
            _refresh_guidance_after_strip(inst, work, t_a, q_start, use_adjoint_q, use_incremental_eval)

            ok = _rollout_agent_window(
                inst, work, pheromone, k, t_a, t_b, is_bridge, rng,
                alpha_pher=1.2, beta_heur=1.0, temp=temp,
                continuous_effort=continuous_effort, uniform_effort=uniform_effort,
                use_adjoint_q=use_adjoint_q,
            )
            if not ok:
                _restore_trial()
                continue
            _score_cand_state(inst, work, t_a, t_b, ws_local, use_adjoint_q, use_incremental_eval)
            _refresh_guidance_after_strip(inst, work, t_a, q_start, use_adjoint_q, use_incremental_eval)

            fba_bsrr_window(
                inst, work, t_a, t_b, agent_ids=repair_agents,
                max_sweeps=2, continuous_effort=continuous_effort,
                uniform_effort=uniform_effort, use_adjoint_q=use_adjoint_q,
                sync_full_cache=(not use_incremental_eval), rng=rng, deadline=deadline, ws=ws_local,
            )
            tr_cos = _score_cand_state(inst, work, t_a, t_b, ws_local, use_adjoint_q, use_incremental_eval)
            if inst.max_turn_deg is not None and not check_trajectory_feasibility(inst, work.paths).feasible:
                _restore_trial()
                continue
            if tr_cos > best_trial_cos:
                best_trial_cos = tr_cos
                best_trial_snap = ws_local.snapshot_window(work, t_a, t_b)
                best_win = (t_a, t_b)
            _restore_trial()

        dt = max(0.0, time.perf_counter() - t0)
        if best_trial_snap is None:
            return None, dt, best_win
        ws_local.restore_window(work, best_trial_snap)
        work.cos = float(best_trial_cos)
        return work, dt, best_win

    if op_id == OP_SINGLE_DP:
        k = int(cand.agent_a)
        edge_bias = None
        rew_noise = None
        if temp_tier_idx >= 1:
            atype = inst.agents[k].agent_type
            tau_tab = pheromone.tables[atype]
            log_tau = np.log(np.maximum(tau_tab, 1e-6))
            log_tau = log_tau - log_tau.mean(axis=1, keepdims=True)
            rew_scale = max(float(current_plan.cos) / max(T * K, 1), 1e-4)
            noise_amp = 0.15 if temp_tier_idx == 1 else 0.40
            edge_bias = rew_scale * (-0.30 * log_tau + rng.normal(0.0, noise_amp, size=log_tau.shape))
            rew_noise = rng.normal(0.0, rew_scale * noise_amp * 0.5, size=(T, inst.num_cells))

        dp_cand = dp_single_agent_pass(
            inst, current_plan, k,
            continuous_effort=continuous_effort, uniform_effort=uniform_effort,
            use_adjoint_q=use_adjoint_q, edge_bias=edge_bias, rew_noise=rew_noise,
        )
        if dp_cand is None:
            return None, max(0.0, time.perf_counter() - t0), (0, T - 1)
        if (deadline is None or time.perf_counter() < deadline):
            sweeps = 2 if temp_tier_idx == 0 else 1
            fba_bsrr_window(
                inst, dp_cand, 0, T - 1,
                agent_ids=[k] if K == 1 else [k, (k + 1) % K],
                max_sweeps=sweeps, continuous_effort=continuous_effort,
                uniform_effort=uniform_effort, use_adjoint_q=use_adjoint_q,
                sync_full_cache=True, rng=rng, deadline=deadline, ws=ws,
            )
        if inst.max_turn_deg is not None and not check_trajectory_feasibility(inst, dp_cand.paths).feasible:
            return None, max(0.0, time.perf_counter() - t0), (0, T - 1)
        return dp_cand, max(0.0, time.perf_counter() - t0), (0, T - 1)

    if op_id == OP_COUPLED_PAIR:
        k1, k2 = int(cand.agent_a), int(cand.agent_b)
        if k1 < 0 or k2 < 0 or k1 == k2 or K < 2:
            return None, max(0.0, time.perf_counter() - t0), (0, T - 1)

        order_idx = int(forced_pair_order) if forced_pair_order is not None else int(rng.random() < 0.5)
        first, second = (k1, k2) if order_idx == 0 else (k2, k1)

        work = current_plan.clone(copy_cache=True)
        if cand.kind == "pair_full":
            # Strip BOTH agents AND explicitly zero BOTH effort tensors before sequential DP
            _strip_agent_window(inst, work, first, 0, T - 1)
            _strip_agent_window(inst, work, second, 0, T - 1)
            _repopulate_cache_preserving_paths(inst, work)

            rew_noise1 = None
            rew_noise2 = None
            if temp_tier_idx == 2:
                rew_scale = max(float(current_plan.cos) / max(T * K, 1), 1e-4)
                rew_noise1 = rng.normal(0.0, rew_scale * 0.25, size=(T, inst.num_cells))
                rew_noise2 = rng.normal(0.0, rew_scale * 0.25, size=(T, inst.num_cells))

            c1 = dp_single_agent_pass(
                inst, work, first,
                continuous_effort=continuous_effort, uniform_effort=uniform_effort,
                use_adjoint_q=use_adjoint_q, rew_noise=rew_noise1,
            )
            if c1 is None:
                return None, max(0.0, time.perf_counter() - t0), (0, T - 1)
            # Zero second agent effort stays intact in c1!
            work = c1
            if deadline is not None and time.perf_counter() >= deadline:
                return None, max(0.0, time.perf_counter() - t0), (0, T - 1)

            c2 = dp_single_agent_pass(
                inst, work, second,
                continuous_effort=continuous_effort, uniform_effort=uniform_effort,
                use_adjoint_q=use_adjoint_q, rew_noise=rew_noise2,
            )
            if c2 is None:
                return None, max(0.0, time.perf_counter() - t0), (0, T - 1)
            work = c2

            if deadline is None or time.perf_counter() < deadline:
                fba_bsrr_window(
                    inst, work, 0, T - 1, agent_ids=[first, second],
                    max_sweeps=2, continuous_effort=continuous_effort,
                    uniform_effort=uniform_effort, use_adjoint_q=use_adjoint_q,
                    sync_full_cache=True, rng=rng, deadline=deadline, ws=ws,
                )
            if inst.max_turn_deg is not None and not check_trajectory_feasibility(inst, work.paths).feasible:
                return None, max(0.0, time.perf_counter() - t0), (0, T - 1)
            return work, max(0.0, time.perf_counter() - t0), (0, T - 1)

        # pair_window sub-window bridge rollout
        t_a, t_b, is_bridge = int(cand.t_a), int(cand.t_b), bool(cand.is_bridge)
        last_sample = (t_b - 1) if is_bridge else t_b
        q_start = min(T - 1, t_b) if is_bridge else (T - 1)

        ws_local = LNSWorkspace(
            T=ws.T, K=ws.K, N=ws.N,
            prefix_cos=ws.prefix_cos.copy(),
            eff_pad=ws.eff_pad,
        )
        # Strip BOTH k1 and k2 inside (t_a .. last_sample] and explicitly zero both effort slices
        _strip_agent_window(inst, work, first, t_a + 1, last_sample)
        _strip_agent_window(inst, work, second, t_a + 1, last_sample)
        _refresh_guidance_after_strip(inst, work, t_a, q_start, use_adjoint_q, use_incremental_eval)

        ok1 = _rollout_agent_window(
            inst, work, pheromone, first, t_a, t_b, is_bridge, rng,
            alpha_pher=1.1, beta_heur=1.0, temp=temp,
            continuous_effort=continuous_effort, uniform_effort=uniform_effort,
            use_adjoint_q=use_adjoint_q,
        )
        if not ok1:
            return None, max(0.0, time.perf_counter() - t0), (t_a, t_b)
        # Sync b and q after first commits so second sees first's coverage
        _score_cand_state(inst, work, t_a, t_b, ws_local, use_adjoint_q, use_incremental_eval)
        _refresh_guidance_after_strip(inst, work, t_a, q_start, use_adjoint_q, use_incremental_eval)

        ok2 = _rollout_agent_window(
            inst, work, pheromone, second, t_a, t_b, is_bridge, rng,
            alpha_pher=1.1, beta_heur=1.0, temp=temp,
            continuous_effort=continuous_effort, uniform_effort=uniform_effort,
            use_adjoint_q=use_adjoint_q,
        )
        if not ok2:
            return None, max(0.0, time.perf_counter() - t0), (t_a, t_b)
        _score_cand_state(inst, work, t_a, t_b, ws_local, use_adjoint_q, use_incremental_eval)
        _refresh_guidance_after_strip(inst, work, t_a, q_start, use_adjoint_q, use_incremental_eval)

        fba_bsrr_window(
            inst, work, t_a, t_b, agent_ids=[first, second],
            max_sweeps=2, continuous_effort=continuous_effort,
            uniform_effort=uniform_effort, use_adjoint_q=use_adjoint_q,
            sync_full_cache=(not use_incremental_eval), rng=rng, deadline=deadline, ws=ws_local,
        )
        work.cos = _score_cand_state(inst, work, t_a, t_b, ws_local, use_adjoint_q, use_incremental_eval)
        if inst.max_turn_deg is not None and not check_trajectory_feasibility(inst, work.paths).feasible:
            return None, max(0.0, time.perf_counter() - t0), (t_a, t_b)
        return work, max(0.0, time.perf_counter() - t0), (t_a, t_b)

    if op_id == OP_ESCAPE:
        from copy import copy
        from .dyna_solver import _sample_joint_neural_pheromone_plan

        # Sample using a softly decayed pheromone copy so rejected escapes keep incumbent memory
        soft_lam = 0.25 + 0.25 * float(temp_tier_idx)
        pher_soft = copy(pheromone)
        pher_soft.tables = [
            ((1.0 - soft_lam) * tab + soft_lam * (0.5 * (float(tmin) + float(pheromone.tau_max)))).astype(np.float32)
            for tab, tmin in zip(pheromone.tables, pheromone.tau_mins)
        ]

        warm_j = _sample_joint_neural_pheromone_plan(
            inst, pher_soft, None, rng,
            temp=max(0.25, temp * 0.65),
            gamma_neural=0.0,
            continuous_effort=continuous_effort,
            uniform_effort=uniform_effort,
            deadline=deadline,
        )
        if warm_j is None:
            return None, max(0.0, time.perf_counter() - t0), (0, T - 1)
        order_k = rng.permutation(K).tolist()
        for k_j in order_k:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            c_j = dp_single_agent_pass(
                inst, warm_j, int(k_j),
                continuous_effort=continuous_effort, uniform_effort=uniform_effort,
                use_adjoint_q=use_adjoint_q,
            )
            if c_j is not None:
                warm_j = c_j
        if deadline is None or time.perf_counter() < deadline:
            fba_bsrr_window(
                inst, warm_j, 0, T - 1, max_sweeps=1,
                continuous_effort=continuous_effort, uniform_effort=uniform_effort,
                use_adjoint_q=use_adjoint_q, sync_full_cache=True, rng=rng, deadline=deadline, ws=ws,
            )
        if inst.max_turn_deg is not None and not check_trajectory_feasibility(inst, warm_j.paths).feasible:
            return None, max(0.0, time.perf_counter() - t0), (0, T - 1)
        return warm_j, max(0.0, time.perf_counter() - t0), (0, T - 1)

    raise ValueError(f"Unknown LNS op_id={op_id}")
