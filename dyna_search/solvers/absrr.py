"""Core Perturbative ACO + Forward-Backward Alternating Exact Sweep (FBA-BSRR)
+ Time-Stratified Stabilized Sparse Pheromones for Multi-Agent Dynamic Target Search.

Key Algorithmic Breakthroughs:
  1. FBA-BSRR (Forward-Backward Alternating Exact Sweeps):
     Exploits Theorem 1's invariance: during a forward sweep t_a -> t_b, modifying step t
     leaves future adjoints q_{t+1..T-1} unchanged, requiring only 1 sparse SpMV to keep b_{t+1}
     exact; during a backward sweep t_b -> t_a, modifying step t leaves past beliefs b_{0..t-1}
     unchanged, requiring only 1 sparse transpose SpMV to keep q_{t-1} exact!
     Guarantees strict monotonic ascent in exact global horizon-T COS with O(|C|*|V|) per step.
  2. Time-Stratified Stabilized Sparse Pheromones (O(G * |E_A|) = O(N)):
     Eliminates NGASP's time-collapsed pheromone contamination & O(N^2) dense memory,
     using scale-invariant DyNACO-style bounds [tau_min, tau_max] and convex updates.
  3. Spatiotemporal Window Perturbation with Exact Bounded-BFS Bridge Masking:
     Perturbs local segments [t_a, t_b] of length L_w << T (preserving PPO credit assignment)
     and records exact normalized action log-probs for Trajectory-Aware PPO.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..env.instance import AgentSparseTables, SparseSearchInstance
from ..env.adjoint import (
    compute_survival_factors,
    forward_belief,
    backward_adjoint,
    evaluate_cos,
    optimal_effort_discrete,
    optimal_effort_continuous,
    uniform_effort_discrete,
)
from ._numba_kernels import (
    HAS_NUMBA,
    build_turn_succ_njit,
    compute_edge_max_horizon_njit,
    csr_matvec_prod_into,
    eval_window_exact_cos_njit,
    fba_bsrr_window_njit,
    optimal_effort_discrete_njit,
    optimal_effort_continuous_njit,
    precompute_agent_step_rewards_fast_njit,
    retreat_q_discounted_into,
    retreat_window_q_njit,
    score_fov_neighbors_njit,
    solve_node_dp_weighted_njit,
    solve_turn_dp_active_njit,
    sync_full_cache_from_window_njit,
    uniform_effort_discrete_njit,
)
from .feasibility import check_trajectory_feasibility


_uniform_effort_discrete = uniform_effort_discrete


@dataclass
class PlanState:
    """Multi-agent search plan with optional cached forward-backward adjoint state."""

    paths: np.ndarray  # (K, T) int32
    efforts: List[np.ndarray]  # K arrays of shape (T, max_deg_V_k) float64
    cos: float
    neg_log_S: Optional[np.ndarray] = None  # (T, N) float64: sum_k W_k * e_k
    S: Optional[np.ndarray] = None  # (T, N) float64: exp(-neg_log_S)
    b: Optional[np.ndarray] = None  # (T, N) float64: forward belief
    q: Optional[np.ndarray] = None  # (T, N) float64: backward adjoint

    def clone(self, copy_cache: bool = True) -> "PlanState":
        return PlanState(
            paths=self.paths.copy(),
            efforts=[e.copy() for e in self.efforts],
            cos=float(self.cos),
            neg_log_S=self.neg_log_S.copy() if (copy_cache and self.neg_log_S is not None) else None,
            S=self.S.copy() if (copy_cache and self.S is not None) else None,
            b=self.b.copy() if (copy_cache and self.b is not None) else None,
            q=self.q.copy() if (copy_cache and self.q is not None) else None,
        )


class WallClockBudget:
    """Strict wall-clock anytime budget manager and pre-deadline incumbent snapshotter."""

    def __init__(
        self,
        wall_budget_s: Optional[float] = None,
        anytime_log: Optional[List[Tuple[float, float]]] = None,
        t_start: Optional[float] = None,
        deadline: Optional[float] = None,
    ) -> None:
        now = time.perf_counter()
        self.t_start: float = float(now if t_start is None else t_start)
        self.wall_budget_s: Optional[float] = (
            float(wall_budget_s) if wall_budget_s is not None else None
        )
        if deadline is not None:
            self.deadline: Optional[float] = float(deadline)
        elif wall_budget_s is not None:
            self.deadline = self.t_start + float(wall_budget_s)
        else:
            self.deadline = None
        self.anytime_log: Optional[List[Tuple[float, float]]] = anytime_log
        self.best: Optional[PlanState] = None
        self.last_accept_dt: float = 0.0
        self.best_is_strictly_within_budget: bool = True
        self.cos_at_budget: float = 0.0
        self.returned_dt: float = 0.0
        self.budget_overrun_s: float = 0.0

    def elapsed(self) -> float:
        return time.perf_counter() - self.t_start

    def remaining(self) -> Optional[float]:
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.perf_counter())

    def expired(self, slack_s: float = 0.0) -> bool:
        return self.deadline is not None and (time.perf_counter() + slack_s) >= self.deadline

    def record_initial(
        self,
        inst: SparseSearchInstance,
        init_plan: PlanState,
        check_feas: bool = True,
    ) -> bool:
        """Record initial feasible plan; keeps fallback best even if init exceeded deadline."""
        if check_feas and inst.max_turn_deg is not None:
            if not check_trajectory_feasibility(inst, init_plan.paths).feasible:
                return False
        now = time.perf_counter()
        dt = max(0.0, now - self.t_start)
        snap = init_plan.clone(copy_cache=True)
        self.best = snap
        self.last_accept_dt = dt
        self.best_is_strictly_within_budget = (self.deadline is None) or (now <= self.deadline)
        self.cos_at_budget = float(snap.cos) if self.best_is_strictly_within_budget else 0.0
        if self.anytime_log is not None:
            if not self.anytime_log or float(snap.cos) > self.anytime_log[-1][1] + 1e-12:
                t_log = max(dt, self.anytime_log[-1][0] if self.anytime_log else 0.0)
                self.anytime_log.append((t_log, float(snap.cos)))
        return True

    def try_accept(
        self,
        inst: SparseSearchInstance,
        cand: Optional[PlanState],
        check_feas: bool = True,
        tol: float = 1e-12,
        clone: bool = True,
        accept_deadline: Optional[float] = None,
    ) -> bool:
        """Accept cand strictly iff post-verification timestamp <= min(deadline, accept_deadline),
        feasible, and improves best.cos."""
        if cand is None:
            return False
        if self.best is None:
            return self.record_initial(inst, cand, check_feas=check_feas)
        now_pre = time.perf_counter()
        if accept_deadline is not None and self.deadline is not None:
            eff_dl: Optional[float] = min(float(self.deadline), float(accept_deadline))
        elif accept_deadline is not None:
            eff_dl = float(accept_deadline)
        else:
            eff_dl = self.deadline
        if eff_dl is not None and now_pre > eff_dl:
            return False
        if float(cand.cos) <= float(self.best.cos) + tol:
            return False
        if check_feas and inst.max_turn_deg is not None:
            if not check_trajectory_feasibility(inst, cand.paths).feasible:
                return False
        now = time.perf_counter()
        if eff_dl is not None and now > eff_dl:
            return False
        dt = max(0.0, now - self.t_start)
        self.best = cand.clone(copy_cache=True) if clone else cand
        self.last_accept_dt = dt
        if self.deadline is None or now <= self.deadline:
            self.cos_at_budget = float(self.best.cos)
        if self.anytime_log is not None:
            t_log = max(dt, self.anytime_log[-1][0] if self.anytime_log else 0.0)
            self.anytime_log.append((t_log, float(self.best.cos)))
        return True

    def finalize_timing(self) -> Dict[str, float]:
        """Snapshot final wall-clock usage, strict pre-deadline COS, and overrun."""
        now = time.perf_counter()
        self.returned_dt = max(0.0, now - self.t_start)
        if self.deadline is not None:
            self.budget_overrun_s = max(0.0, now - self.deadline)
        else:
            self.budget_overrun_s = 0.0
        best_c = float(self.best.cos) if self.best is not None else 0.0
        return {
            "cos_at_budget": float(self.cos_at_budget if self.best is not None else 0.0),
            "cos_final": best_c,
            "last_accept_s": float(self.last_accept_dt),
            "returned_s": float(self.returned_dt),
            "budget_overrun_s": float(self.budget_overrun_s),
        }


def populate_cache(inst: SparseSearchInstance, plan: PlanState) -> PlanState:
    """Compute and attach exact (neg_log_S, S, b, q, cos) in O(T * N)."""
    K, T = plan.paths.shape
    N = inst.num_cells
    neg_log_S = np.zeros((T, N), dtype=np.float64)
    for k in range(K):
        tbl = inst.agent_tables(k)
        pk = plan.paths[k]
        ek = plan.efforts[k]
        for t in range(T):
            s = int(pk[t])
            if s < 0:
                continue
            deg = int(tbl.vis_deg[s])
            if deg > 0:
                np.add.at(neg_log_S[t], tbl.vis_nbrs[s, :deg], tbl.vis_w[s, :deg] * ek[t, :deg])
    S = np.exp(-neg_log_S)
    b, b_plus = forward_belief(inst, S)
    q = backward_adjoint(inst, S)
    if inst.discount == 1.0:
        cos = float(1.0 - b_plus[-1].sum())
    else:
        c = inst.step_weights()
        cos = float(np.dot(c, ((1.0 - S) * b).sum(axis=1)))
    plan.neg_log_S = neg_log_S
    plan.S = S
    plan.b = b
    plan.q = q
    plan.cos = cos
    return plan


@dataclass
class LNSWorkspace:
    """Preallocated workspace and prefix-COS cache for fast incremental LNS window search."""

    T: int
    K: int
    N: int
    prefix_cos: np.ndarray  # (T + 1,) float64
    eff_pad: np.ndarray     # (K, T, max_V) float64

    @classmethod
    def from_plan(cls, inst: SparseSearchInstance, plan: PlanState) -> "LNSWorkspace":
        if plan.b is None or plan.q is None or plan.S is None:
            populate_cache(inst, plan)
        T, K, N = inst.horizon, inst.num_agents, inst.num_cells
        max_V = max((int(inst.agent_tables(k).vis_nbrs.shape[1]) for k in range(K)), default=1)
        ws = cls(
            T=T,
            K=K,
            N=N,
            prefix_cos=np.zeros(T + 1, dtype=np.float64),
            eff_pad=np.zeros((K, T, max_V), dtype=np.float64),
        )
        ws.sync_prefix_cos(inst, plan, start_t=0)
        return ws

    def sync_prefix_cos(self, inst: SparseSearchInstance, plan: PlanState, start_t: int = 0) -> None:
        assert plan.S is not None and plan.b is not None
        t0 = max(0, int(start_t))
        if t0 == 0:
            self.prefix_cos[0] = 0.0
        c_weights = inst.step_weights()
        for t in range(t0, self.T):
            step_cap = float(c_weights[t]) * float(np.dot(1.0 - plan.S[t], plan.b[t]))
            self.prefix_cos[t + 1] = self.prefix_cos[t] + step_cap

    def snapshot_window(self, plan: PlanState, t_a: int, t_b: int) -> Tuple:
        assert plan.neg_log_S is not None and plan.S is not None and plan.b is not None and plan.q is not None
        return (
            int(t_a),
            int(t_b),
            float(plan.cos),
            plan.paths[:, t_a : t_b + 1].copy(),
            [e[t_a : t_b + 1].copy() for e in plan.efforts],
            plan.neg_log_S[t_a : t_b + 1].copy(),
            plan.S[t_a : t_b + 1].copy(),
            plan.b[t_a : t_b + 1].copy(),
            plan.q[t_a : t_b + 1].copy(),
        )

    def restore_window(self, plan: PlanState, snap: Tuple) -> None:
        assert plan.neg_log_S is not None and plan.S is not None and plan.b is not None and plan.q is not None
        t_a, t_b, cos_val, p_sl, e_sl, nl_sl, s_sl, b_sl, q_sl = snap
        plan.paths[:, t_a : t_b + 1] = p_sl
        for k, ek in enumerate(e_sl):
            plan.efforts[k][t_a : t_b + 1] = ek
        plan.neg_log_S[t_a : t_b + 1] = nl_sl
        plan.S[t_a : t_b + 1] = s_sl
        plan.b[t_a : t_b + 1] = b_sl
        plan.q[t_a : t_b + 1] = q_sl
        plan.cos = float(cos_val)


def retreat_window_q(
    inst: SparseSearchInstance,
    plan: PlanState,
    t_a: int,
    t_b: int,
    use_adjoint_q: bool = True,
) -> None:
    """Retreat exact backward adjoint q[t_b-1 .. t_a] from invariant q[t_b] after modifying S in (t_a, t_b]."""
    if not use_adjoint_q or t_b <= t_a:
        return
    assert plan.S is not None and plan.q is not None
    if HAS_NUMBA:
        pk = inst.numba_pack()
        retreat_window_q_njit(
            int(t_a), int(t_b), float(inst.discount), pk["c_weights"],
            pk["mt_indptr"], pk["mt_indices"], pk["mt_data"], plan.S, plan.q,
        )
    else:
        MT = inst.MT_csr
        c_weights = inst.step_weights() if inst.discount != 1.0 else None
        for t in range(int(t_b), int(t_a), -1):
            if inst.discount == 1.0:
                plan.q[t - 1] = MT.dot(plan.S[t] * plan.q[t])
            else:
                ct = float(c_weights[t])
                u = ct * (1.0 - plan.S[t]) + plan.S[t] * (ct - plan.q[t])
                plan.q[t - 1] = float(c_weights[t - 1]) - MT.dot(u)


def eval_window_cos(
    inst: SparseSearchInstance,
    plan: PlanState,
    t_a: int,
    t_b: int,
    ws: Optional[LNSWorkspace] = None,
) -> float:
    """Sync b[t_a..t_b] forward and evaluate exact global COS using invariant q[t_b] (and prefix_cos[t_a])."""
    assert plan.S is not None and plan.b is not None and plan.q is not None
    t_a_i = max(0, int(t_a))
    t_b_i = min(inst.horizon - 1, int(t_b))
    prefix_ta = float(ws.prefix_cos[t_a_i]) if ws is not None else 0.0
    if ws is None and inst.discount != 1.0 and t_a_i > 0:
        c_w = inst.step_weights()
        prefix_ta = float(np.dot(c_w[:t_a_i], ((1.0 - plan.S[:t_a_i]) * plan.b[:t_a_i]).sum(axis=1)))

    if HAS_NUMBA:
        pk = inst.numba_pack()
        cos_val = float(
            eval_window_exact_cos_njit(
                t_a_i, t_b_i, float(inst.discount), pk["c_weights"], prefix_ta,
                pk["m_indptr"], pk["m_indices"], pk["m_data"], plan.S, plan.b, plan.q,
            )
        )
    else:
        M = inst.M_csr
        for t in range(t_a_i, t_b_i):
            plan.b[t + 1] = M.dot(plan.S[t] * plan.b[t])
        if inst.discount == 1.0:
            cos_val = float(1.0 - np.dot(plan.S[t_b_i] * plan.b[t_b_i], plan.q[t_b_i]))
        else:
            c_w = inst.step_weights()
            acc = prefix_ta
            for t in range(t_a_i, t_b_i + 1):
                acc += float(c_w[t]) * float(np.dot(1.0 - plan.S[t], plan.b[t]))
            acc += float(np.dot(plan.S[t_b_i] * plan.b[t_b_i], float(c_w[t_b_i]) - plan.q[t_b_i]))
            cos_val = float(acc)
    plan.cos = cos_val
    return cos_val


def sync_accepted_window(
    inst: SparseSearchInstance,
    plan: PlanState,
    t_a: int,
    t_b: int,
    ws: Optional[LNSWorkspace] = None,
    use_adjoint_q: bool = True,
) -> PlanState:
    """Propagate b[t_a..T-1], q[t_b..0], and prefix_cos[t_a+1..T] after accepting window [t_a, t_b]."""
    assert plan.S is not None and plan.b is not None and plan.q is not None
    t_a_i = max(0, int(t_a))
    t_b_i = min(inst.horizon - 1, int(t_b))
    T = inst.horizon
    pref = ws.prefix_cos if ws is not None else np.zeros(T + 1, dtype=np.float64)
    if HAS_NUMBA:
        pk = inst.numba_pack()
        cos_val = float(
            sync_full_cache_from_window_njit(
                t_a_i, t_b_i, T, float(inst.discount), pk["c_weights"], bool(use_adjoint_q),
                pk["m_indptr"], pk["m_indices"], pk["m_data"],
                pk["mt_indptr"], pk["mt_indices"], pk["mt_data"],
                plan.S, plan.b, plan.q, pref,
            )
        )
    else:
        M = inst.M_csr
        MT = inst.MT_csr
        for t in range(t_a_i, T - 1):
            plan.b[t + 1] = M.dot(plan.S[t] * plan.b[t])
        c_w = inst.step_weights()
        if use_adjoint_q:
            for t in range(t_b_i, 0, -1):
                if inst.discount == 1.0:
                    plan.q[t - 1] = MT.dot(plan.S[t] * plan.q[t])
                else:
                    ct = float(c_w[t])
                    u = ct * (1.0 - plan.S[t]) + plan.S[t] * (ct - plan.q[t])
                    plan.q[t - 1] = float(c_w[t - 1]) - MT.dot(u)
        if t_a_i == 0:
            pref[0] = 0.0
        for t in range(t_a_i, T):
            pref[t + 1] = pref[t] + float(c_w[t]) * float(np.dot(1.0 - plan.S[t], plan.b[t]))
        cos_val = (
            float(1.0 - (plan.S[-1] * plan.b[-1]).sum())
            if inst.discount == 1.0
            else float(pref[T])
        )
    plan.cos = cos_val
    return plan


class TimeStratifiedPheromone:
    """O(G * |E_A|) scale-invariant time-stratified sparse pheromone tensor.

    Divides horizon T into G temporal epochs so pheromones track the moving
    target probability cloud rather than contaminating across time (fixing NGASP Eq. 35).
    Uses DyNACO's stabilized scale-invariant bounds [tau_min, tau_max] = [1/deg_A, 1.0]
    with convex interpolation updates.
    """

    def __init__(
        self,
        inst: SparseSearchInstance,
        num_epochs: int = 4,
        rho: float = 0.15,
    ):
        self.inst = inst
        self.G = min(max(1, num_epochs), inst.horizon)
        self.rho = float(rho)
        self.tau_max = 1.0
        self.tables: List[np.ndarray] = []
        self.tau_mins: List[float] = []
        for tbl in inst.type_tables:
            valid_deg = tbl.acc_deg[tbl.acc_deg > 0]
            mean_deg = float(valid_deg.mean()) if len(valid_deg) > 0 else 9.0
            tmin = 1.0 / max(mean_deg, 2.0)
            self.tau_mins.append(tmin)
            E_A = len(tbl.edge_src)
            # Initialize midway between tau_min and tau_max
            init_val = 0.5 * (tmin + self.tau_max)
            self.tables.append(np.full((self.G, E_A), init_val, dtype=np.float32))

    def epoch_of(self, t: int) -> int:
        return min(self.G - 1, (t * self.G) // self.inst.horizon)

    def update(self, best_plan: PlanState) -> None:
        """Convex interpolation update toward elite multi-agent paths (DyNACO Eq. 3)."""
        T = self.inst.horizon
        # Build binary target mask per agent type
        targets = [
            np.full_like(tab, tmin) for tab, tmin in zip(self.tables, self.tau_mins)
        ]
        for k in range(self.inst.num_agents):
            atype = self.inst.agents[k].agent_type
            tbl = self.inst.type_tables[atype]
            pk = best_plan.paths[k]
            tgt = targets[atype]
            for t in range(T - 1):
                s = int(pk[t])
                r = int(pk[t + 1])
                deg = int(tbl.acc_deg[s])
                # Find edge slot for s -> r
                nbrs = tbl.acc_nbrs[s, :deg]
                matches = np.nonzero(nbrs == r)[0]
                if len(matches) > 0:
                    eid = int(tbl.acc_edge_id[s, matches[0]])
                    if eid >= 0:
                        tgt[self.epoch_of(t), eid] = self.tau_max

        for atype in range(len(self.tables)):
            self.tables[atype] = (
                (1.0 - self.rho) * self.tables[atype] + self.rho * targets[atype]
            )

    def get_edge_taus(self, atype: int, t: int, cell_s: int) -> np.ndarray:
        """Return pheromone values for all accessible outgoing edges from cell_s at step t."""
        tbl = self.inst.type_tables[atype]
        deg = int(tbl.acc_deg[cell_s])
        eids = tbl.acc_edge_id[cell_s, :deg]
        return self.tables[atype][self.epoch_of(t), eids]


def compute_edge_max_horizon(
    inst: SparseSearchInstance, tbl: AgentSparseTables
) -> Optional[np.ndarray]:
    """Compute exact remaining-horizon survival length d_max(e) for every edge e=(u->v).

    For each non-stalling accessible edge e=(u->v), d_max[e] equals the maximum
    number of subsequent turn-feasible transitions possible after arriving at v
    (or >= 1e9 if e can reach a turn-feasible cycle). Returns None if max_turn_deg is None.
    """
    if inst.max_turn_deg is None:
        return None
    E = len(tbl.edge_src)
    coords64 = inst.coords().astype(np.float64)
    cos_min = float(np.cos(np.deg2rad(float(inst.max_turn_deg)))) - 1e-6
    min_step = 0.5 * float(inst.cell_size)

    if HAS_NUMBA:
        return compute_edge_max_horizon_njit(
            E,
            tbl.acc_nbrs,
            tbl.acc_deg,
            tbl.acc_edge_id,
            tbl.edge_src,
            tbl.edge_dst,
            tbl.edge_dist,
            coords64,
            cos_min,
            min_step,
        )

    out_deg = np.zeros(E, dtype=np.int32)
    non_self = np.zeros(E, dtype=bool)
    in_adj: List[List[int]] = [[] for _ in range(E)]

    for e in range(E):
        u, v = int(tbl.edge_src[e]), int(tbl.edge_dst[e])
        if u == v or float(tbl.edge_dist[e]) < min_step:
            continue
        vx1 = float(coords64[v, 0] - coords64[u, 0])
        vy1 = float(coords64[v, 1] - coords64[u, 1])
        n1 = float(np.hypot(vx1, vy1))
        if n1 <= 1e-9:
            continue
        non_self[e] = True
        deg_v = int(tbl.acc_deg[v])
        cnt = 0
        for j in range(deg_v):
            w = int(tbl.acc_nbrs[v, j])
            e_next = int(tbl.acc_edge_id[v, j])
            if w == v or e_next < 0 or float(tbl.edge_dist[e_next]) < min_step:
                continue
            vx2 = float(coords64[w, 0] - coords64[v, 0])
            vy2 = float(coords64[w, 1] - coords64[v, 1])
            n2 = float(np.hypot(vx2, vy2))
            if n2 > 1e-9 and ((vx1 * vx2 + vy1 * vy2) / (n1 * n2)) >= cos_min:
                cnt += 1
                in_adj[e_next].append(e)
        out_deg[e] = cnt

    d_max = np.full(E, 1000000000, dtype=np.int32)
    d_max[~non_self] = -1
    rem_out = out_deg.copy()
    cur_best = np.zeros(E, dtype=np.int32)
    dq: deque[int] = deque()
    for e in range(E):
        if non_self[e] and rem_out[e] == 0:
            d_max[e] = 0
            dq.append(e)
    while dq:
        e_child = dq.popleft()
        val = 1 + int(d_max[e_child])
        for e_par in in_adj[e_child]:
            if val > cur_best[e_par]:
                cur_best[e_par] = val
            rem_out[e_par] -= 1
            if rem_out[e_par] == 0:
                d_max[e_par] = cur_best[e_par]
                dq.append(e_par)
    return d_max


def get_turn_dmax(inst: SparseSearchInstance, atype: int) -> Optional[np.ndarray]:
    """Lazily compute and cache remaining-horizon survival array d_max for agent type."""
    if inst.max_turn_deg is None:
        return None
    key = (int(atype), round(float(inst.max_turn_deg), 6))
    cached = inst._turn_dmax_cache.get(key)
    if cached is None:
        cached = compute_edge_max_horizon(inst, inst.type_tables[atype])
        inst._turn_dmax_cache[key] = cached
    return cached


def get_depot_turn_reach(inst: SparseSearchInstance, k: int) -> Optional[List[set]]:
    """Lazily compute exact turn-feasible backward reachability sets to agent depot_cell."""
    ag = inst.agents[k]
    if inst.max_turn_deg is None or ag.depot_cell is None:
        return None
    atype = int(ag.agent_type)
    depot = int(ag.depot_cell)
    T = int(inst.horizon)
    key = (atype, depot, T, round(float(inst.max_turn_deg), 6))
    cached = inst._depot_reach_cache.get(key)
    if cached is None:
        tbl = inst.type_tables[atype]
        dist_d = _bounded_bfs_distances(tbl.rev_acc_nbrs, tbl.rev_acc_deg, depot, T - 1)
        cos_min = float(np.cos(np.deg2rad(float(inst.max_turn_deg)))) - 1e-6
        cached = _bounded_turn_reachable(
            tbl, inst.coords().astype(np.float64), dist_d, depot, -1, T - 1, cos_min
        )
        inst._depot_reach_cache[key] = cached
    return cached


def heading_valid_mask(
    coords: np.ndarray,
    p_prev2: int,
    p_prev1: int,
    nbrs: np.ndarray,
    max_turn_deg: Optional[float],
    cell_size: float = 1.0,
    base_valid: Optional[np.ndarray] = None,
    tbl: Optional[AgentSparseTables] = None,
    edge_ids: Optional[np.ndarray] = None,
    d_max: Optional[np.ndarray] = None,
    rem_steps_after: Optional[int] = None,
) -> np.ndarray:
    """Strict kinematic heading-continuity + remaining-horizon survival filter.

    When max_turn_deg is set:
      1. Eliminates stationary stalls (nbr == p_prev1 or step < 0.5 * cell_size).
      2. Eliminates transitions exceeding max_turn_deg (NO violation fallback).
      3. Prunes dead-end traps using exact remaining-horizon d_max (or strict 1-step exit).
    """
    mask = base_valid.copy() if base_valid is not None else np.ones(len(nbrs), dtype=bool)
    if max_turn_deg is None or len(nbrs) == 0 or not np.any(mask):
        return mask

    coords64 = np.asarray(coords, dtype=np.float64)
    dv = coords64[nbrs] - coords64[p_prev1]
    n2 = np.hypot(dv[:, 0], dv[:, 1])
    step_ok = mask & (nbrs != p_prev1) & (n2 >= 0.5 * float(cell_size))
    cos_min = float(np.cos(np.deg2rad(float(max_turn_deg)))) - 1e-6

    if p_prev2 < 0 or p_prev2 == p_prev1:
        kin_ok = step_ok
    else:
        v1x = float(coords64[p_prev1, 0] - coords64[p_prev2, 0])
        v1y = float(coords64[p_prev1, 1] - coords64[p_prev2, 1])
        n1 = float(np.hypot(v1x, v1y))
        if n1 <= 1e-9:
            return np.zeros(len(nbrs), dtype=bool)
        cos_ang = (v1x * dv[:, 0] + v1y * dv[:, 1]) / np.maximum(n1 * n2, 1e-12)
        kin_ok = step_ok & (cos_ang >= cos_min)

    if not np.any(kin_ok):
        return kin_ok

    need_exit = rem_steps_after is None or rem_steps_after > 0
    if d_max is not None and edge_ids is not None:
        if rem_steps_after is not None and rem_steps_after > 0:
            eids = np.asarray(edge_ids, dtype=np.int32)
            valid_e = eids >= 0
            survives = np.zeros(len(nbrs), dtype=bool)
            survives[valid_e] = d_max[eids[valid_e]] >= int(rem_steps_after)
            kin_ok = kin_ok & survives
    elif tbl is not None and need_exit:
        has_exit = np.array(
            [
                bool(kin_ok[i])
                and any(
                    _path_turn_feasible(coords64, p_prev1, int(nbrs[i]), int(w), cos_min)
                    for w in tbl.acc_nbrs[int(nbrs[i]), : int(tbl.acc_deg[int(nbrs[i])])]
                )
                for i in range(len(nbrs))
            ],
            dtype=bool,
        )
        kin_ok = kin_ok & has_exit

    return kin_ok


def feasible_next_mask(
    inst: SparseSearchInstance,
    k: int,
    t: int,
    p_prev2: int,
    p_prev1: int,
    base_valid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return strict feasible neighbor mask for agent k transitioning at step t-1 -> t."""
    atype = inst.agents[k].agent_type
    tbl = inst.type_tables[atype]
    deg = int(tbl.acc_deg[p_prev1])
    nbrs = tbl.acc_nbrs[p_prev1, :deg]
    eids = tbl.acc_edge_id[p_prev1, :deg]
    rem_after = max(0, (inst.horizon - 1) - int(t))

    mask = base_valid.copy() if base_valid is not None else np.ones(deg, dtype=bool)
    depot_cell = inst.agents[k].depot_cell
    if depot_cell is not None:
        if rem_after == 0:
            mask = mask & (nbrs == int(depot_cell))
        elif inst.max_turn_deg is not None:
            d_reach = get_depot_turn_reach(inst, k)
            if d_reach is not None and 0 <= rem_after < len(d_reach):
                mask = mask & np.array(
                    [(p_prev1, int(r)) in d_reach[rem_after] for r in nbrs], dtype=bool
                )

    if inst.max_turn_deg is None:
        return mask

    return heading_valid_mask(
        inst.coords().astype(np.float64),
        p_prev2,
        p_prev1,
        nbrs,
        inst.max_turn_deg,
        inst.cell_size,
        base_valid=mask,
        tbl=tbl,
        edge_ids=eids,
        d_max=get_turn_dmax(inst, atype),
        rem_steps_after=rem_after,
    )


def find_feasible_path_with_rollback(
    inst: SparseSearchInstance,
    k: int,
    prefix_path: np.ndarray,
    t_fail: int,
    rank_candidates_fn: Optional[Callable[[int, int, np.ndarray], np.ndarray]] = None,
    base_valid_fn: Optional[Callable[[int, int, np.ndarray], Optional[np.ndarray]]] = None,
    max_expansions: int = 4096,
) -> Optional[np.ndarray]:
    """DFS step-back rollback when a forward prefix hits an infeasible candidate/dead-end.

    Never relaxes max_turn_deg or obstacle/edge rules. Unwinds from t_fail - 1 back toward
    t = 1 rejecting infeasible dead-end branches and completing [0..T-1] cleanly.
    """
    T = inst.horizon
    tbl = inst.agent_tables(k)
    path = np.asarray(prefix_path, dtype=np.int32).copy()
    if len(path) != T:
        full = np.zeros(T, dtype=np.int32)
        full[: min(T, len(path))] = path[:T]
        path = full
    path[0] = int(inst.agents[k].start_cell)

    dead_states: set = set()
    expansions = 0

    def _dfs(t: int, p2: int, p1: int, bad_first_dst: int = -1) -> bool:
        nonlocal expansions
        if t >= T:
            return True
        if expansions >= max_expansions:
            return False
        state = (t, p2, p1, bad_first_dst)
        if state in dead_states:
            return False
        expansions += 1

        deg = int(tbl.acc_deg[p1])
        nbrs = tbl.acc_nbrs[p1, :deg]
        bmask = base_valid_fn(t, p1, nbrs) if base_valid_fn is not None else None
        kmask = feasible_next_mask(inst, k, t, p2, p1, base_valid=bmask)
        if bad_first_dst >= 0:
            kmask = kmask & (nbrs != bad_first_dst)
        cands = nbrs[kmask]
        if len(cands) == 0:
            dead_states.add(state)
            return False

        if rank_candidates_fn is not None and len(cands) > 1:
            order = rank_candidates_fn(t, p1, cands)
            cands = cands[order]

        for r_raw in cands:
            r = int(r_raw)
            path[t] = r
            if _dfs(t + 1, p1, r, -1):
                return True
        dead_states.add(state)
        return False

    t_start = max(1, int(t_fail))
    for t_back in range(min(t_start, T - 1), 0, -1):
        p2_b = int(path[t_back - 2]) if t_back >= 2 else -1
        p1_b = int(path[t_back - 1])
        bad_dst = int(path[t_back]) if t_back < t_start else -1
        if _dfs(t_back, p2_b, p1_b, bad_dst):
            return path
    return None


def recompute_efforts_along_paths(
    inst: SparseSearchInstance,
    paths: np.ndarray,
    effort_fn: Callable[[np.ndarray, np.ndarray, int], Tuple[np.ndarray, float]],
) -> List[np.ndarray]:
    """Sequentially allocate single-step optimal effort vectors along fixed multi-agent paths."""
    K, T = inst.num_agents, inst.horizon
    M = inst.M_csr
    efforts = [
        np.zeros((T, inst.agent_tables(k).vis_nbrs.shape[1]), dtype=np.float64)
        for k in range(K)
    ]
    b_cur = inst.poc0.copy()
    for t in range(T):
        b_rem = b_cur.copy()
        for k in range(K):
            tbl = inst.agent_tables(k)
            pos = int(paths[k, t])
            dv = int(tbl.vis_deg[pos])
            if dv > 0:
                vn = tbl.vis_nbrs[pos, :dv]
                vw = tbl.vis_w[pos, :dv]
                e_opt, _ = effort_fn(b_rem[vn], vw, inst.agents[k].effort_budget)
                efforts[k][t, :dv] = e_opt
                b_rem[vn] *= np.exp(-vw * e_opt)
        if t + 1 < T:
            b_cur = M.dot(b_rem)
    return efforts


def _path_turn_feasible(
    coords: np.ndarray, p_a: int, p_b: int, p_c: int, cos_min: float
) -> bool:
    """Return True if segment p_a -> p_b -> p_c turns by at most max_turn_deg without stall."""
    if p_b == p_a or p_c == p_b:
        return False
    v1x = float(coords[p_b, 0] - coords[p_a, 0])
    v1y = float(coords[p_b, 1] - coords[p_a, 1])
    v2x = float(coords[p_c, 0] - coords[p_b, 0])
    v2y = float(coords[p_c, 1] - coords[p_b, 1])
    n1 = float(np.hypot(v1x, v1y))
    n2 = float(np.hypot(v2x, v2y))
    if n1 <= 1e-9 or n2 <= 1e-9:
        return False
    return ((v1x * v2x + v1y * v2y) / (n1 * n2)) >= cos_min


def _optimize_single_agent_step(
    inst: SparseSearchInstance,
    plan: PlanState,
    k: int,
    t: int,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
) -> bool:
    """Exact O(|C_{k,t}| * |V_k|) optimization of (p_{k,t}, e_{k,t}) using Theorem 1 + Corollary 1.

    Requires plan.b[t] and plan.q[t] to be exact for current plan.S.
    Mutates plan.paths, plan.efforts, plan.neg_log_S[t], plan.S[t], plan.cos in place.
    Returns True if strictly improved (> 1e-13).
    """
    tbl = inst.agent_tables(k)
    T = inst.horizon
    Q_k = inst.agents[k].effort_budget

    old_p = int(plan.paths[k, t])
    old_deg = int(tbl.vis_deg[old_p])
    old_nbrs = tbl.vis_nbrs[old_p, :old_deg]
    old_w = tbl.vis_w[old_p, :old_deg]
    old_e = plan.efforts[k][t, :old_deg]

    # Remove agent k's contribution at step t from neg_log_S[t] in O(|V_k|)
    neg_log_t = plan.neg_log_S[t]
    if old_deg > 0:
        old_contrib = old_w * old_e
        np.subtract.at(neg_log_t, old_nbrs, old_contrib)
        # Guard against tiny negative float roundoff
        neg_log_t[old_nbrs] = np.maximum(neg_log_t[old_nbrs], 0.0)

    # Determine feasible candidate positions C_{k,t}
    if t == 0:
        candidates = np.array([old_p], dtype=np.int32)
    elif t == T - 1:
        if inst.agents[k].depot_cell is not None:
            candidates = np.array([old_p], dtype=np.int32)
        else:
            prev_p = int(plan.paths[k, t - 1])
            candidates = tbl.acc_nbrs[prev_p, : tbl.acc_deg[prev_p]]
    else:
        prev_p = int(plan.paths[k, t - 1])
        next_p = int(plan.paths[k, t + 1])
        c_prev = tbl.acc_nbrs[prev_p, : tbl.acc_deg[prev_p]]
        c_next = tbl.rev_acc_nbrs[next_p, : tbl.rev_acc_deg[next_p]]
        candidates = np.intersect1d(c_prev, c_next, assume_unique=True)
        if len(candidates) == 0:
            candidates = np.array([old_p], dtype=np.int32)

    if inst.max_turn_deg is not None and t > 0 and len(candidates) > 1:
        coords = inst.coords().astype(np.float64)
        cos_min = float(np.cos(np.deg2rad(float(inst.max_turn_deg)))) - 1e-6
        prev_p = int(plan.paths[k, t - 1])
        prev2_p = int(plan.paths[k, t - 2]) if t >= 2 else -1
        next_p = int(plan.paths[k, t + 1]) if t < T - 1 else -1
        next2_p = int(plan.paths[k, t + 2]) if t < T - 2 else -1
        filtered: List[int] = [old_p]
        for cand_p in candidates:
            cp = int(cand_p)
            if cp == old_p:
                continue
            if cp == prev_p or (next_p >= 0 and cp == next_p):
                continue
            if prev2_p >= 0 and not _path_turn_feasible(coords, prev2_p, prev_p, cp, cos_min):
                continue
            if next_p >= 0 and not _path_turn_feasible(coords, prev_p, cp, next_p, cos_min):
                continue
            if next2_p >= 0 and not _path_turn_feasible(coords, cp, next_p, next2_p, cos_min):
                continue
            filtered.append(cp)
        candidates = np.asarray(filtered, dtype=np.int32)

    b_t = plan.b[t]
    q_t = plan.q[t]

    # Compute old exact lookahead gain G_{k,t}(old_p, old_e)
    if old_deg > 0:
        old_w64 = old_w.astype(np.float64)
        q_old = q_t[old_nbrs] if use_adjoint_q else 1.0
        phi_old = b_t[old_nbrs] * q_old * np.exp(-neg_log_t[old_nbrs])
        old_gain = float(np.dot(phi_old, -np.expm1(-old_w64 * old_e)))
    else:
        old_gain = 0.0

    best_p = old_p
    best_e = old_e.copy()
    best_gain = old_gain

    if uniform_effort:
        effort_fn = _uniform_effort_discrete
    elif continuous_effort:
        effort_fn = optimal_effort_continuous
    else:
        effort_fn = optimal_effort_discrete

    for cand_p in candidates:
        cp = int(cand_p)
        deg_c = int(tbl.vis_deg[cp])
        if deg_c == 0:
            continue
        nbrs_c = tbl.vis_nbrs[cp, :deg_c]
        w_c = tbl.vis_w[cp, :deg_c]
        q_c = q_t[nbrs_c] if use_adjoint_q else 1.0
        phi_c = b_t[nbrs_c] * q_c * np.exp(-neg_log_t[nbrs_c])
        e_c, gain_c = effort_fn(phi_c, w_c, Q_k)
        if gain_c > best_gain + 1e-13:
            best_gain = gain_c
            best_p = cp
            best_e = e_c

    # Re-apply chosen agent k contribution to neg_log_S[t] and S[t] in O(|V_k|)
    new_deg = int(tbl.vis_deg[best_p])
    new_nbrs = tbl.vis_nbrs[best_p, :new_deg]
    new_w = tbl.vis_w[best_p, :new_deg]
    if new_deg > 0:
        np.add.at(neg_log_t, new_nbrs, new_w * best_e)

    # Update affected S[t] entries only (O(|V_k|))
    if old_deg > 0:
        plan.S[t, old_nbrs] = np.exp(-neg_log_t[old_nbrs])
    if new_deg > 0:
        plan.S[t, new_nbrs] = np.exp(-neg_log_t[new_nbrs])

    improved = (best_gain > old_gain + 1e-13)
    if improved:
        plan.paths[k, t] = best_p
        plan.efforts[k][t, :] = 0.0
        plan.efforts[k][t, :new_deg] = best_e
        plan.cos += (best_gain - old_gain)
    return improved


def fba_bsrr_window(
    inst: SparseSearchInstance,
    plan: PlanState,
    t_start: int,
    t_end: int,
    agent_ids: Optional[List[int]] = None,
    max_sweeps: int = 4,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    sync_full_cache: bool = True,
    rng: Optional[np.random.Generator] = None,
    use_numba: bool = True,
    deadline: Optional[float] = None,
    ws: Optional[LNSWorkspace] = None,
) -> Tuple[PlanState, int]:
    """Forward-Backward Alternating Exact Sweep Scope-Restricted Repair (FBA-BSRR).

    Guarantees:
      - Every accepted move strictly increases exact global horizon-T COS (zero approximation).
      - Runs strictly within [t_start, t_end] without re-rolling outside [t_start, t_end]
        until after convergence!
      - Cost per sweep: O(L_w * (nnz(M) + K * |C| * |V|)), completely independent of T!

    Returns
    -------
    (plan, num_accepted_moves)
    """
    if deadline is not None and time.perf_counter() >= deadline:
        return plan, 0
    if plan.b is None or plan.q is None or plan.neg_log_S is None:
        populate_cache(inst, plan)

    T = inst.horizon
    t_a = max(0, int(t_start))
    t_b = min(T - 1, int(t_end))
    if agent_ids is None:
        agent_ids = list(range(inst.num_agents))

    if use_numba and HAS_NUMBA:
        pk = inst.numba_pack()
        K = inst.num_agents
        max_V = pk["max_V"]
        if ws is not None:
            eff_pad = ws.eff_pad
            eff_pad[:, t_a : t_b + 1, :] = 0.0
            for k in agent_ids:
                ek = plan.efforts[k]
                eff_pad[k, t_a : t_b + 1, : ek.shape[1]] = ek[t_a : t_b + 1]
        else:
            eff_pad = np.zeros((K, T, max_V), dtype=np.float64)
            for k in range(K):
                ek = plan.efforts[k]
                eff_pad[k, :, : ek.shape[1]] = ek

        act_arr = np.asarray(agent_ids, dtype=np.int32)
        use_turn_limit = inst.max_turn_deg is not None
        cos_min = float(np.cos(np.deg2rad(float(inst.max_turn_deg)))) - 1e-6 if use_turn_limit else -2.0

        if deadline is not None:
            total_moves = 0
            modified_any = False
            for _sw in range(max_sweeps):
                if time.perf_counter() >= deadline:
                    break
                if rng is not None and len(act_arr) > 1:
                    rng.shuffle(act_arr)
                sw_cos, sw_moves = fba_bsrr_window_njit(
                    t_a, t_b, T, float(inst.discount), pk["c_weights"],
                    1, bool(continuous_effort), bool(uniform_effort),
                    bool(use_adjoint_q), bool(sync_full_cache),
                    bool(use_turn_limit), cos_min, pk["coords64"],
                    act_arr, pk["agent_types"], pk["agent_Q"], pk["agent_has_depot"],
                    pk["acc_nbrs_all"], pk["acc_deg_all"],
                    pk["rev_acc_nbrs_all"], pk["rev_acc_deg_all"],
                    pk["vis_nbrs_all"], pk["vis_w_all"], pk["vis_deg_all"],
                    pk["m_indptr"], pk["m_indices"], pk["m_data"],
                    pk["mt_indptr"], pk["mt_indices"], pk["mt_data"],
                    plan.paths, eff_pad, plan.neg_log_S, plan.S, plan.b, plan.q, float(plan.cos),
                )
                plan.cos = float(sw_cos)
                total_moves += int(sw_moves)
                if sw_moves > 0:
                    modified_any = True
                else:
                    break
            if modified_any:
                write_ks = agent_ids if ws is not None else range(K)
                for k in write_ks:
                    dv_k = plan.efforts[k].shape[1]
                    plan.efforts[k][t_a : t_b + 1, :] = eff_pad[k, t_a : t_b + 1, :dv_k]
            return plan, int(total_moves)

        if rng is not None and len(act_arr) > 1:
            rng.shuffle(act_arr)

        new_cos, total_moves = fba_bsrr_window_njit(
            t_a, t_b, T, float(inst.discount), pk["c_weights"],
            int(max_sweeps), bool(continuous_effort), bool(uniform_effort),
            bool(use_adjoint_q), bool(sync_full_cache),
            bool(use_turn_limit), cos_min, pk["coords64"],
            act_arr, pk["agent_types"], pk["agent_Q"], pk["agent_has_depot"],
            pk["acc_nbrs_all"], pk["acc_deg_all"],
            pk["rev_acc_nbrs_all"], pk["rev_acc_deg_all"],
            pk["vis_nbrs_all"], pk["vis_w_all"], pk["vis_deg_all"],
            pk["m_indptr"], pk["m_indices"], pk["m_data"],
            pk["mt_indptr"], pk["mt_indices"], pk["mt_data"],
            plan.paths, eff_pad, plan.neg_log_S, plan.S, plan.b, plan.q, float(plan.cos),
        )
        plan.cos = float(new_cos)
        if total_moves > 0:
            write_ks = agent_ids if ws is not None else range(K)
            for k in write_ks:
                dv_k = plan.efforts[k].shape[1]
                plan.efforts[k][t_a : t_b + 1, :] = eff_pad[k, t_a : t_b + 1, :dv_k]
        return plan, int(total_moves)

    M = inst.M_csr
    MT = inst.MT_csr
    c_weights = inst.step_weights() if inst.discount != 1.0 else None

    total_moves = 0
    modified_any = False

    def _retreat_q(t_step: int) -> None:
        """Update q[t_step - 1] from exact S[t_step] and exact q[t_step]."""
        if t_step <= 0:
            return
        if inst.discount == 1.0:
            plan.q[t_step - 1] = MT.dot(plan.S[t_step] * plan.q[t_step])
        else:
            ct = c_weights[t_step]
            g_t = ct - plan.q[t_step]
            u_t = ct * (1.0 - plan.S[t_step]) + plan.S[t_step] * g_t
            plan.q[t_step - 1] = c_weights[t_step - 1] - MT.dot(u_t)

    for sweep in range(max_sweeps):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        sweep_moves = 0
        order = list(agent_ids)

        # ---- FORWARD SWEEP: t = t_a -> t_b ----
        for t in range(t_a, t_b + 1):
            if rng is not None and len(order) > 1:
                rng.shuffle(order)
            for k in order:
                if _optimize_single_agent_step(
                    inst, plan, k, t,
                    continuous_effort=continuous_effort,
                    uniform_effort=uniform_effort,
                    use_adjoint_q=use_adjoint_q,
                ):
                    sweep_moves += 1
                    modified_any = True
            if t < t_b:
                plan.b[t + 1] = M.dot(plan.S[t] * plan.b[t])

        # ---- BACKWARD SWEEP: t = t_b -> t_a ----
        # Always execute the symmetric backward temporal sweep so use_adjoint_q=False
        # ablates ONLY adjoint weighting (q_t vs 1) without halving repair sweeps.
        back_moves = 0
        for t in range(t_b, t_a - 1, -1):
            if rng is not None and len(order) > 1:
                rng.shuffle(order)
            for k in order:
                if _optimize_single_agent_step(
                    inst, plan, k, t,
                    continuous_effort=continuous_effort,
                    uniform_effort=uniform_effort,
                    use_adjoint_q=use_adjoint_q,
                ):
                    back_moves += 1
                    modified_any = True
            if use_adjoint_q and t > t_a:
                _retreat_q(t)

        total_moves += sweep_moves + back_moves
        if sweep_moves == 0 and back_moves == 0:
            break

    if modified_any and sync_full_cache:
        for t in range(t_a, T - 1):
            plan.b[t + 1] = M.dot(plan.S[t] * plan.b[t])
        if use_adjoint_q:
            for t in range(t_a, 0, -1):
                _retreat_q(t)
        if inst.discount == 1.0:
            plan.cos = float(1.0 - (plan.S[-1] * plan.b[-1]).sum())
        else:
            plan.cos = float(np.dot(c_weights, ((1.0 - plan.S) * plan.b).sum(axis=1)))

    return plan, total_moves


def _bounded_turn_reachable(
    tbl: AgentSparseTables,
    coords: np.ndarray,
    dist_to_end: Dict[int, int],
    anchor: int,
    post_anchor: int,
    max_hops: int,
    cos_min: float,
) -> List[set]:
    """Build backward exact turn-feasible directed edge reachability sets can_reach[rem].

    Pair (u, v) is in can_reach[rem] iff moving u -> v leaves `rem` remaining hops
    to reach `anchor` cleanly into `post_anchor` with every turn <= max_turn_deg.
    """
    if max_hops <= 0:
        return [set()]
    base0 = set()
    deg_a = int(tbl.rev_acc_deg[anchor])
    for u_raw in tbl.rev_acc_nbrs[anchor, :deg_a]:
        u = int(u_raw)
        if u == anchor:
            continue
        if post_anchor < 0 or _path_turn_feasible(coords, u, anchor, post_anchor, cos_min):
            base0.add((u, anchor))
    layers: List[set] = [base0]
    for rem in range(1, max_hops):
        prev_layer = layers[rem - 1]
        cur_layer = set()
        for v, w in prev_layer:
            deg_v = int(tbl.rev_acc_deg[v])
            for u_raw in tbl.rev_acc_nbrs[v, :deg_v]:
                u = int(u_raw)
                if dist_to_end.get(u, 10**9) > rem + 1:
                    continue
                if _path_turn_feasible(coords, u, v, w, cos_min):
                    cur_layer.add((u, v))
        layers.append(cur_layer)
    return layers


def _bounded_bfs_distances(
    rev_acc_nbrs: np.ndarray,
    rev_acc_deg: np.ndarray,
    target_cell: int,
    max_hops: int,
) -> Dict[int, int]:
    """Microsecond bounded BFS returning hop distances <= max_hops to target_cell."""
    dist: Dict[int, int] = {int(target_cell): 0}
    dq = deque([int(target_cell)])
    while dq:
        u = dq.popleft()
        du = dist[u]
        if du >= max_hops:
            continue
        deg = int(rev_acc_deg[u])
        for v in rev_acc_nbrs[u, :deg]:
            vi = int(v)
            if vi not in dist:
                dist[vi] = du + 1
                dq.append(vi)
    return dist


def diffuse_potential_sparse(
    inst: SparseSearchInstance, field: np.ndarray, num_steps: int = 6, decay: float = 0.75
) -> np.ndarray:
    """O(num_steps * nnz(M)) obstacle-respecting multi-hop graph diffusion of an adjoint potential.

    Radiates distant unguarded probability peaks around obstacles & ridges so agents starting
    in low-probability valleys or perimeters receive smooth long-range guidance.
    """
    MT = inst.MT_csr
    cur = field.astype(np.float64, copy=True)
    acc = cur.copy()
    w = decay
    for _ in range(num_steps):
        cur = MT.dot(cur)
        acc += w * cur
        w *= decay
    return acc


def construct_greedy_initial_plan(
    inst: SparseSearchInstance,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    polish: bool = True,
    use_global_multistart: bool = True,
) -> PlanState:
    """Fast O(K * T * (nnz(M) + |A|*|V|)) visibility-aware warm-start + optional global CMV race & FBA-BSRR polish."""
    K, T, N = inst.num_agents, inst.horizon, inst.num_cells
    paths = np.zeros((K, T), dtype=np.int32)
    efforts = [
        np.zeros((T, inst.agent_tables(k).vis_nbrs.shape[1]), dtype=np.float64)
        for k in range(K)
    ]
    if uniform_effort:
        effort_fn = _uniform_effort_discrete
    elif continuous_effort:
        effort_fn = optimal_effort_continuous
    else:
        effort_fn = optimal_effort_discrete

    b_cur = inst.poc0.copy()
    M = inst.M_csr
    cur_pos = [inst.agents[k].start_cell for k in range(K)]
    preplanned: List[Optional[np.ndarray]] = [None] * K

    for t in range(T):
        b_rem = b_cur.copy()
        # Add mild long-range graph-diffused pull to prevent perimeter trapping on sparse/2.5D maps
        b_pull = diffuse_potential_sparse(inst, b_rem, num_steps=4, decay=0.65)
        for k in range(K):
            tbl = inst.agent_tables(k)
            Q_k = inst.agents[k].effort_budget
            if t == 0:
                cands = np.array([cur_pos[k]], dtype=np.int32)
            elif preplanned[k] is not None:
                cands = np.array([int(preplanned[k][t])], dtype=np.int32)
            else:
                nbrs_raw = tbl.acc_nbrs[cur_pos[k], : tbl.acc_deg[cur_pos[k]]]
                p2 = int(paths[k, t - 2]) if t >= 2 else -1
                kmask = feasible_next_mask(inst, k, t, p2, cur_pos[k])
                cands = nbrs_raw[kmask]
                if len(cands) == 0:
                    repaired_k = find_feasible_path_with_rollback(
                        inst,
                        k,
                        paths[k],
                        t,
                        rank_candidates_fn=lambda _ts, _p, cs: np.argsort(-b_pull[cs]),
                    )
                    if repaired_k is None:
                        raise RuntimeError(
                            f"No kinematically feasible trajectory for agent {k} from step t={t} "
                            f"under max_turn_deg={inst.max_turn_deg}"
                        )
                    preplanned[k] = repaired_k
                    cands = np.array([int(repaired_k[t])], dtype=np.int32)

            best_p = int(cands[0])
            best_e = np.zeros(int(tbl.vis_deg[best_p]), dtype=np.float64)
            best_score = -1.0
            for cp in cands:
                cpi = int(cp)
                deg_v = int(tbl.vis_deg[cpi])
                if deg_v == 0:
                    sc = 0.05 * float(b_pull[cpi])
                    if sc > best_score:
                        best_p, best_e, best_score = cpi, np.zeros(0), sc
                    continue
                nbrs_v = tbl.vis_nbrs[cpi, :deg_v]
                w_v = tbl.vis_w[cpi, :deg_v]
                e_c, g_c = effort_fn(b_rem[nbrs_v], w_v, Q_k)
                sc = g_c + 0.05 * float(b_pull[cpi])
                if sc > best_score:
                    best_score = sc
                    best_p = cpi
                    best_e = e_c

            cur_pos[k] = best_p
            paths[k, t] = best_p
            deg_b = int(tbl.vis_deg[best_p])
            if deg_b > 0:
                efforts[k][t, :deg_b] = best_e
                nbrs_b = tbl.vis_nbrs[best_p, :deg_b]
                w_b = tbl.vis_w[best_p, :deg_b]
                b_rem[nbrs_b] *= np.exp(-w_b * best_e)

        if t + 1 < T:
            b_cur = M.dot(b_rem)

    if any(p is not None for p in preplanned):
        for k in range(K):
            if preplanned[k] is not None:
                paths[k] = preplanned[k]
        efforts = recompute_efforts_along_paths(inst, paths, effort_fn)

    plan = PlanState(paths=paths, efforts=efforts, cos=0.0)
    populate_cache(inst, plan)

    if use_global_multistart:
        from .baselines import solve_cmv
        cmv_plan = solve_cmv(
            inst, competitive=True, continuous_effort=continuous_effort, uniform_effort=uniform_effort
        )
        if cmv_plan.cos > plan.cos and (
            inst.max_turn_deg is None or check_trajectory_feasibility(inst, cmv_plan.paths).feasible
        ):
            plan = cmv_plan

    if polish:
        fba_bsrr_window(
            inst, plan, 0, T - 1, max_sweeps=3,
            continuous_effort=continuous_effort,
            uniform_effort=uniform_effort,
            use_adjoint_q=use_adjoint_q,
        )
    if inst.max_turn_deg is not None:
        rep = check_trajectory_feasibility(inst, plan.paths)
        if not rep.feasible:
            raise RuntimeError(f"Initial plan failed feasibility check: {rep.first_violation}")
    return plan


@dataclass
class PerturbationTrace:
    """Action trace recorded during a single perturbative ant rollout (for Semi-MDP PPO)."""

    agent_id: int
    t_start: int
    t_end: int
    epochs: List[int] = field(default_factory=list)
    src_cells: List[int] = field(default_factory=list)
    chosen_slots: List[int] = field(default_factory=list)
    chosen_edge_ids: List[int] = field(default_factory=list)
    valid_masks: List[np.ndarray] = field(default_factory=list)
    base_log_scores: List[np.ndarray] = field(default_factory=list)  # alpha*log(tau) + beta*log(eta_vis)
    old_step_log_probs: List[float] = field(default_factory=list)  # per-decision log pi_old(a_i | s_i)
    old_log_prob: float = 0.0  # length-normalized mean log-prob
    reward_cos: float = 0.0


def sample_perturbation_window(
    inst: SparseSearchInstance,
    rng: np.random.Generator,
    window_len: int = 8,
    tail_prob: float = 0.30,
    full_agent_prob: float = 0.25,
) -> Tuple[int, int, int, bool]:
    """Sample a perturbation window (k, t_a, t_b, is_bridge).

    Supports 3 complementary multi-scale perturbation modes:
      1. Full-agent re-rollout [0, T-1]: lets agent k switch to a completely different distant peak/valley
         while holding teammates j != k fixed (critical on multi-modal & 2.5D occluded maps!).
      2. Tail re-rollout [t_a, T-1]: redirects agent k mid-mission toward drifting escape clouds.
      3. Interior bridge [t_a, t_b]: refines local path around obstacles/ridges with BFS bridge mask.
    """
    T = inst.horizon
    K = inst.num_agents
    k = int(rng.integers(0, K))
    no_depot = inst.agents[k].depot_cell is None

    u = rng.random()
    Lw = min(max(2, window_len), max(2, T - 1))
    if no_depot and u < full_agent_prob:
        return k, 0, T - 1, False
    elif no_depot and (u < full_agent_prob + tail_prob or Lw >= T - 1):
        t_a = int(rng.integers(0, max(1, T - Lw)))
        return k, t_a, T - 1, False
    else:
        t_a = int(rng.integers(0, max(1, T - Lw)))
        t_b = min(T - 1, t_a + Lw)
        is_bridge = (t_b < T - 1) or (not no_depot)
        return k, t_a, t_b, is_bridge


def perturb_and_repair(
    inst: SparseSearchInstance,
    incumbent: PlanState,
    pheromone: TimeStratifiedPheromone,
    rng: np.random.Generator,
    neural_logits: Optional[List[np.ndarray]] = None,  # per atype: (G, E_A) float32
    alpha_pher: float = 1.2,
    beta_heur: float = 1.0,
    gamma_neural: float = 1.2,
    window_len: int = 8,
    tail_prob: float = 0.30,
    full_agent_prob: float = 0.25,
    repair_sweeps: int = 2,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    record_trace: bool = False,
    forced_window: Optional[Tuple[int, int, int, bool]] = None,
) -> Tuple[PlanState, Optional[PerturbationTrace]]:
    """Sample one perturbative ant from incumbent over window (k, t_a, t_b) and apply FBA-BSRR.

    Fixes teammate-only adjoint stripping (q_{-k}) BEFORE stepping forward so agent k
    never gets poisoned by its own stale future trajectory ghost!
    """
    T = inst.horizon
    K = inst.num_agents
    if forced_window is not None:
        k, t_a, t_b, is_bridge = forced_window
    else:
        k, t_a, t_b, is_bridge = sample_perturbation_window(
            inst, rng, window_len=window_len, tail_prob=tail_prob, full_agent_prob=full_agent_prob
        )

    atype = inst.agents[k].agent_type
    tbl = inst.type_tables[atype]
    Q_k = inst.agents[k].effort_budget

    cand = incumbent.clone(copy_cache=True)
    if cand.b is None:
        populate_cache(inst, cand)

    # Precompute bounded BFS reachability to anchor p_{k, t_b} for interior bridges
    dist_to_end: Optional[Dict[int, int]] = None
    turn_reach: Optional[List[set]] = None
    cos_min_bridge: float = -2.0
    coords64 = inst.coords().astype(np.float64)
    if is_bridge:
        anchor_cell = int(cand.paths[k, t_b])
        dist_to_end = _bounded_bfs_distances(tbl.rev_acc_nbrs, tbl.rev_acc_deg, anchor_cell, t_b - t_a)
        if inst.max_turn_deg is not None and (t_b - t_a) >= 2:
            post_anchor = int(cand.paths[k, t_b + 1]) if (t_b + 1) < T else -1
            cos_min_bridge = float(np.cos(np.deg2rad(float(inst.max_turn_deg)))) - 1e-6
            turn_reach = _bounded_turn_reachable(
                tbl, coords64, dist_to_end, anchor_cell, post_anchor, t_b - t_a, cos_min_bridge
            )

    trace = PerturbationTrace(agent_id=k, t_start=t_a, t_end=t_b) if record_trace else None
    sum_log_p = 0.0
    num_decisions = 0

    if uniform_effort:
        effort_fn = _uniform_effort_discrete
    elif continuous_effort:
        effort_fn = optimal_effort_continuous
    else:
        effort_fn = optimal_effort_discrete
    M = inst.M_csr
    MT = inst.MT_csr
    pk_nb = inst.numba_pack() if HAS_NUMBA else None
    b_live = cand.b[t_a].copy()
    eta_buf = np.empty(tbl.acc_nbrs.shape[1], dtype=np.float64)
    e_opt_buf = np.empty(tbl.vis_nbrs.shape[1], dtype=np.float64)

    # Step through [t_a, t_b]: sample transitions t -> t+1
    last_sample_step = (t_b - 1) if is_bridge else t_b
    cur_p = int(cand.paths[k, t_a])
    coords_kin = coords64 if inst.max_turn_deg is not None else None
    d_max_k = get_turn_dmax(inst, atype)

    # Pre-strip agent k's old efforts across ALL perturbed steps [t_a+1 .. last_sample_step]
    # and retreat q backward to obtain exact teammate-only adjoint q_{-k}!
    for ts in range(t_a + 1, last_sample_step + 1):
        old_ps = int(cand.paths[k, ts])
        old_degs = int(tbl.vis_deg[old_ps])
        if old_degs > 0:
            old_ns = tbl.vis_nbrs[old_ps, :old_degs]
            old_ws = tbl.vis_w[old_ps, :old_degs]
            old_es = cand.efforts[k][ts, :old_degs]
            np.subtract.at(cand.neg_log_S[ts], old_ns, old_ws * old_es)
            cand.neg_log_S[ts, old_ns] = np.maximum(cand.neg_log_S[ts, old_ns], 0.0)
            cand.S[ts, old_ns] = np.exp(-cand.neg_log_S[ts, old_ns])
        cand.efforts[k][ts, :] = 0.0

    if use_adjoint_q and last_sample_step >= t_a + 1:
        c_weights = inst.step_weights() if inst.discount != 1.0 else None
        q_start = min(T - 1, last_sample_step + 1) if is_bridge else (T - 1)
        if not is_bridge:
            if inst.discount == 1.0:
                cand.q[T - 1] = 1.0
            else:
                cand.q[T - 1] = c_weights[T - 1]
        for ts in range(q_start, t_a + 1, -1):
            if inst.discount == 1.0:
                if pk_nb is not None:
                    csr_matvec_prod_into(
                        pk_nb["mt_indptr"], pk_nb["mt_indices"], pk_nb["mt_data"],
                        cand.S[ts], cand.q[ts], cand.q[ts - 1],
                    )
                else:
                    cand.q[ts - 1] = MT.dot(cand.S[ts] * cand.q[ts])
            else:
                if pk_nb is not None:
                    retreat_q_discounted_into(
                        pk_nb["mt_indptr"], pk_nb["mt_indices"], pk_nb["mt_data"],
                        cand.S[ts], cand.q[ts], c_weights[ts], c_weights[ts - 1], cand.q[ts - 1],
                    )
                else:
                    ct = c_weights[ts]
                    u_t = ct * (1.0 - cand.S[ts]) + cand.S[ts] * (ct - cand.q[ts])
                    cand.q[ts - 1] = c_weights[ts - 1] - MT.dot(u_t)

    for t in range(t_a, last_sample_step):
        t_next = t + 1
        if t_next > t_b or (is_bridge and t_next == t_b):
            break

        # Advance live belief from t -> t_next (exact!)
        if pk_nb is not None:
            csr_matvec_prod_into(
                pk_nb["m_indptr"], pk_nb["m_indices"], pk_nb["m_data"],
                cand.S[t], b_live, cand.b[t_next],
            )
            b_live = cand.b[t_next]
        else:
            b_live = M.dot(cand.S[t] * b_live)
            cand.b[t_next] = b_live

        # Candidate outgoing accessible edges from cur_p
        deg_a = int(tbl.acc_deg[cur_p])
        nbrs_a = tbl.acc_nbrs[cur_p, :deg_a]
        eids_a = tbl.acc_edge_id[cur_p, :deg_a]

        rem_hops = t_b - t_next
        if is_bridge and dist_to_end is not None:
            valid = np.array([dist_to_end.get(int(r), 10**9) <= rem_hops for r in nbrs_a], dtype=bool)
        else:
            valid = np.ones(deg_a, dtype=bool)
        if coords_kin is not None:
            p2 = int(cand.paths[k, t - 1]) if t >= 1 else -1
            if is_bridge and turn_reach is not None and 1 <= rem_hops < len(turn_reach):
                valid = valid & np.array(
                    [(cur_p, int(r)) in turn_reach[rem_hops] for r in nbrs_a],
                    dtype=bool,
                )
            elif is_bridge and (t_b - t_a) == 1 and t_next == t_b:
                valid = valid & (nbrs_a == int(cand.paths[k, t_b]))
            valid = heading_valid_mask(
                coords_kin, p2, cur_p, nbrs_a, inst.max_turn_deg, inst.cell_size,
                base_valid=valid, tbl=tbl, edge_ids=eids_a, d_max=d_max_k,
                rem_steps_after=max(0, (T - 1) - t_next),
            )
        if not np.any(valid):
            # Infeasible candidate branch: strict rollback without relaxing turn constraints
            return incumbent.clone(copy_cache=True), None

        # Compute Full-FoV Adjoint Lookahead Heuristic eta_vis(r)
        q_next = cand.q[t_next]
        neg_log_next = cand.neg_log_S[t_next]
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
        base_log = alpha_pher * np.log(np.maximum(tau_a, 1e-8)) + beta_heur * np.log(eta_norm)

        if neural_logits is not None:
            z_a = neural_logits[atype][ep, eids_a].astype(np.float64)
            logits = base_log + gamma_neural * z_a
        else:
            logits = base_log.copy()

        logits[~valid] = -1e30
        logits_shifted = logits - float(logits[valid].max())
        probs = np.exp(logits_shifted)
        probs[~valid] = 0.0
        p_sum = float(probs.sum())
        if p_sum <= 0.0 or not np.isfinite(p_sum):
            probs = valid.astype(np.float64)
            probs /= probs.sum()
        else:
            probs /= p_sum

        slot = int(rng.choice(deg_a, p=probs))
        chosen_r = int(nbrs_a[slot])
        step_lp = float(np.log(max(probs[slot], 1e-12)))
        sum_log_p += step_lp
        num_decisions += 1

        if trace is not None:
            trace.epochs.append(ep)
            trace.src_cells.append(cur_p)
            trace.chosen_slots.append(slot)
            trace.chosen_edge_ids.append(int(eids_a[slot]))
            trace.valid_masks.append(valid.copy())
            trace.base_log_scores.append(base_log.astype(np.float32))
            trace.old_step_log_probs.append(step_lp)

        # Assign optimal Corollary-1 (or uniform ablation) effort at chosen_r immediately
        dv_c = int(tbl.vis_deg[chosen_r])
        cand.paths[k, t_next] = chosen_r
        cand.efforts[k][t_next, :] = 0.0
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
            cand.efforts[k][t_next, :dv_c] = e_opt
            np.add.at(cand.neg_log_S[t_next], vn_c, vw_c * e_opt)
            cand.S[t_next, vn_c] = np.exp(-cand.neg_log_S[t_next, vn_c])

        cur_p = chosen_r

    # Sync b forward [t_a..T-1] and sync q backward [last_sample_step+1..0] for new S
    # BEFORE entering fba_bsrr_window so Theorem 1 holds at EVERY single local repair step!
    if pk_nb is not None:
        for t in range(t_a, T - 1):
            csr_matvec_prod_into(
                pk_nb["m_indptr"], pk_nb["m_indices"], pk_nb["m_data"],
                cand.S[t], cand.b[t], cand.b[t + 1],
            )
    else:
        for t in range(t_a, T - 1):
            cand.b[t + 1] = M.dot(cand.S[t] * cand.b[t])
    if use_adjoint_q and last_sample_step >= t_a + 1:
        c_weights_q = inst.step_weights() if inst.discount != 1.0 else None
        q_ret_start = min(T - 1, last_sample_step + 1)
        if not is_bridge or q_ret_start >= T - 1:
            cand.q[T - 1] = 1.0 if inst.discount == 1.0 else c_weights_q[T - 1]
        for ts in range(q_ret_start, 0, -1):
            if inst.discount == 1.0:
                if pk_nb is not None:
                    csr_matvec_prod_into(
                        pk_nb["mt_indptr"], pk_nb["mt_indices"], pk_nb["mt_data"],
                        cand.S[ts], cand.q[ts], cand.q[ts - 1],
                    )
                else:
                    cand.q[ts - 1] = MT.dot(cand.S[ts] * cand.q[ts])
            else:
                if pk_nb is not None:
                    retreat_q_discounted_into(
                        pk_nb["mt_indptr"], pk_nb["mt_indices"], pk_nb["mt_data"],
                        cand.S[ts], cand.q[ts], c_weights_q[ts], c_weights_q[ts - 1], cand.q[ts - 1],
                    )
                else:
                    ct = c_weights_q[ts]
                    u_t = ct * (1.0 - cand.S[ts]) + cand.S[ts] * (ct - cand.q[ts])
                    cand.q[ts - 1] = c_weights_q[ts - 1] - MT.dot(u_t)
    if inst.discount == 1.0:
        cand.cos = float(1.0 - (cand.S[-1] * cand.b[-1]).sum())
    else:
        cand.cos = float(np.dot(inst.step_weights(), ((1.0 - cand.S) * cand.b).sum(axis=1)))

    if repair_sweeps > 0:
        if K <= 4:
            repair_agents = list(range(K))
        else:
            partner = int(rng.integers(0, K))
            repair_agents = [k] if partner == k else [k, partner]
        fba_bsrr_window(
            inst,
            cand,
            t_a,
            t_b,
            agent_ids=repair_agents,
            max_sweeps=repair_sweeps,
            continuous_effort=continuous_effort,
            uniform_effort=uniform_effort,
            use_adjoint_q=use_adjoint_q,
            sync_full_cache=True,
            rng=rng,
        )
    elif not use_adjoint_q or last_sample_step < t_a + 1:
        cand.q = backward_adjoint(inst, cand.S)

    if inst.max_turn_deg is not None:
        rep = check_trajectory_feasibility(inst, cand.paths)
        if not rep.feasible:
            return incumbent.clone(copy_cache=True), None

    if trace is not None:
        trace.old_log_prob = sum_log_p / max(1, num_decisions)
        trace.reward_cos = float(cand.cos)

    return cand, trace


def get_vis_decay_tables(inst: SparseSearchInstance, atype: int) -> Tuple[np.ndarray, np.ndarray]:
    """Lazily precompute float64 exp(-w) and 1-exp(-w) visibility weight tables."""
    cached = inst._vis_decay_cache.get(int(atype))
    if cached is None:
        vw = inst.type_tables[atype].vis_w.astype(np.float64)
        cached = (np.exp(-vw), -np.expm1(-vw))
        inst._vis_decay_cache[int(atype)] = cached
    return cached


def get_turn_succ_tables(inst: SparseSearchInstance, atype: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Lazily precompute Numba-compiled turn-feasible edge successor lists and d_max."""
    if inst.max_turn_deg is None or not HAS_NUMBA:
        return None
    key = (int(atype), round(float(inst.max_turn_deg), 6))
    cached = inst._turn_succ_cache.get(key)
    if cached is None:
        tbl = inst.type_tables[atype]
        d_max = get_turn_dmax(inst, atype)
        cos_min = float(np.cos(np.deg2rad(float(inst.max_turn_deg)))) - 1e-6
        min_step = 0.5 * float(inst.cell_size)
        ts, td = build_turn_succ_njit(
            len(tbl.edge_src),
            int(tbl.acc_deg.max()),
            tbl.acc_nbrs,
            tbl.acc_deg,
            tbl.acc_edge_id,
            tbl.edge_src,
            tbl.edge_dst,
            tbl.edge_dist,
            inst.coords().astype(np.float64),
            cos_min,
            min_step,
            d_max,
        )
        cached = (ts, td, d_max)
        inst._turn_succ_cache[key] = cached
    return cached


def dp_single_agent_pass(
    inst: SparseSearchInstance,
    plan: PlanState,
    k: int,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    edge_bias: Optional[np.ndarray] = None,
    rew_noise: Optional[np.ndarray] = None,
) -> Optional[PlanState]:
    """Solve one turn- and d_max-feasible finite-horizon Bellman DP pass for agent k."""
    if not HAS_NUMBA:
        return None
    T, N = inst.horizon, inst.num_cells
    ag = inst.agents[k]
    atype = ag.agent_type
    tbl = inst.agent_tables(k)
    Q_k = ag.effort_budget

    neg_log_mk = plan.neg_log_S.copy()
    for t in range(T):
        old_p = int(plan.paths[k, t])
        dv = int(tbl.vis_deg[old_p])
        if dv > 0:
            vn = tbl.vis_nbrs[old_p, :dv]
            vw = tbl.vis_w[old_p, :dv].astype(np.float64)
            np.subtract.at(neg_log_mk[t], vn, vw * plan.efforts[k][t, :dv])
            neg_log_mk[t, vn] = np.maximum(neg_log_mk[t, vn], 0.0)
    S_mk = np.exp(-neg_log_mk)
    b_mk, _ = forward_belief(inst, S_mk)
    c_weights = inst.step_weights()
    q_mk = backward_adjoint(inst, S_mk) if use_adjoint_q else np.broadcast_to(c_weights[:, None], (T, N))

    decay_w, omd_w = get_vis_decay_tables(inst, atype)
    rew = precompute_agent_step_rewards_fast_njit(
        T, N, Q_k, bool(continuous_effort), c_weights,
        b_mk, q_mk, S_mk, tbl.vis_nbrs, tbl.vis_w, tbl.vis_deg, decay_w, omd_w,
    )
    if rew_noise is not None:
        rew = rew + rew_noise

    use_bias = edge_bias is not None
    eb = np.asarray(edge_bias, dtype=np.float64) if use_bias else np.zeros((1, 1), dtype=np.float64)
    ne = eb.shape[0]
    has_depot = ag.depot_cell is not None
    depot = int(ag.depot_cell) if has_depot else -1

    if inst.max_turn_deg is None:
        new_path_k = solve_node_dp_weighted_njit(
            T, N, int(ag.start_cell), has_depot, depot,
            rew, tbl.acc_nbrs, tbl.acc_deg, tbl.acc_edge_id, eb, ne, use_bias,
        )
    else:
        ts_pack = get_turn_succ_tables(inst, atype)
        if ts_pack is None:
            return None
        turn_succ, turn_deg, d_max_k = ts_pack
        new_path_k = solve_turn_dp_active_njit(
            T, len(tbl.edge_src), int(ag.start_cell), has_depot, depot,
            0.5 * float(inst.cell_size), rew,
            tbl.acc_nbrs, tbl.acc_deg, tbl.acc_edge_id,
            tbl.edge_src, tbl.edge_dst, tbl.edge_dist, d_max_k,
            turn_succ, turn_deg, eb, ne, use_bias,
        )

    if len(new_path_k) != T or int(new_path_k[0]) != int(ag.start_cell) or (T > 1 and int(new_path_k[1]) < 0):
        return None

    cand_paths = plan.paths.copy()
    cand_paths[k] = new_path_k
    if inst.max_turn_deg is not None and not check_trajectory_feasibility(inst, cand_paths).feasible:
        return None

    cand_efforts = [e.copy() for e in plan.efforts]
    cand_efforts[k][:] = 0.0
    if uniform_effort:
        effort_fn = _uniform_effort_discrete
    elif continuous_effort:
        effort_fn = optimal_effort_continuous
    else:
        effort_fn = optimal_effort_discrete
    b_cur = inst.poc0.copy()
    M = inst.M_csr
    for t in range(T):
        pos = int(new_path_k[t])
        dv = int(tbl.vis_deg[pos])
        if dv > 0:
            vn = tbl.vis_nbrs[pos, :dv]
            vw = tbl.vis_w[pos, :dv]
            phi_v = b_cur[vn] * q_mk[t, vn] * S_mk[t, vn]
            e_opt, _ = effort_fn(phi_v, vw, Q_k)
            cand_efforts[k][t, :dv] = e_opt
            s_tot = S_mk[t].copy()
            s_tot[vn] *= np.exp(-vw.astype(np.float64) * e_opt)
        else:
            s_tot = S_mk[t]
        if t + 1 < T:
            b_cur = M.dot(s_tot * b_cur)

    cand = populate_cache(inst, PlanState(paths=cand_paths, efforts=cand_efforts, cos=0.0))
    if not use_adjoint_q:
        cand.q = np.broadcast_to(c_weights[:, None], (T, N)).copy()
    return cand


def construct_dp_warmstart_plan(
    inst: SparseSearchInstance,
    max_sweeps: int = 3,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    polish: bool = True,
    dp_deadline: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
    t_start: Optional[float] = None,
    budget: Optional[WallClockBudget] = None,
    adaptive_depth: bool = False,
    adaptive_min_sweeps: int = 1,
    adaptive_gain_decay_ratio: float = 0.0,
    adaptive_min_rel_gain: float = 0.0,
    adaptive_min_gain_rate: float = 0.0,
    adaptive_reserve_frac: float = 0.0,
    dp_stats: Optional[Dict[str, Any]] = None,
) -> PlanState:
    """Stage-1 Adjoint Horizon-DP warm-start followed by optional FBA-BSRR monotonic polish.

    When `dp_stats` is provided, it is populated in-place with exact measured single-agent
    DP pass timings, sweep counts, marginal COS gains, and stopping reason.
    When `adaptive_depth=True`, sweeps may terminate early after `adaptive_min_sweeps` based on
    measured per-sweep marginal gain decay, relative gain, gain rate, or total-budget reserve.
    """
    if budget is None:
        budget = WallClockBudget(
            wall_budget_s=None,
            anytime_log=anytime_log,
            t_start=t_start,
            deadline=dp_deadline,
        )

    if dp_deadline is not None and budget.deadline is not None:
        eff_dl: Optional[float] = min(float(dp_deadline), float(budget.deadline))
    else:
        eff_dl = dp_deadline if dp_deadline is not None else budget.deadline

    t_init0 = time.perf_counter()
    init0 = construct_greedy_initial_plan(
        inst,
        continuous_effort=continuous_effort,
        uniform_effort=uniform_effort,
        use_adjoint_q=use_adjoint_q,
        polish=False,
    )
    init0_s = time.perf_counter() - t_init0
    if budget.best is None:
        budget.record_initial(inst, init0, check_feas=True)
    else:
        budget.try_accept(inst, init0, check_feas=True, clone=False)
    assert budget.best is not None
    init0_cos = float(budget.best.cos)

    dp_pass_times: List[float] = []
    sweep_cos: List[float] = []
    sweep_gains: List[float] = []
    sweep_times: List[float] = []
    sweep_gain_rates: List[float] = []
    total_polish_s = 0.0
    polish_calls = 0
    polish_accepted = 0
    polish_gain_cos = 0.0
    dp_accepted = 0
    dp_discarded_deadline = 0
    dp_discarded_nonimp = 0
    dp_gain_cos = 0.0
    sweeps_started = 0
    sweeps_completed = 0
    accepted_updates = 0
    stop_reason = "max_sweeps"
    last_dp_dt = 0.0
    last_polish_dt = 0.0
    first_gain_rate: Optional[float] = None
    tot_budget_s = budget.wall_budget_s

    for sw in range(int(max_sweeps)):
        now_sw = time.perf_counter()
        if eff_dl is not None and now_sw >= eff_dl:
            stop_reason = "deadline"
            break
        if (
            adaptive_depth
            and sweeps_completed >= int(adaptive_min_sweeps)
            and adaptive_reserve_frac > 0.0
            and budget.deadline is not None
            and tot_budget_s is not None
        ):
            mean_dp = (sum(dp_pass_times) / len(dp_pass_times)) if dp_pass_times else last_dp_dt
            est_next_sw = inst.num_agents * mean_dp + (last_polish_dt if polish else 0.0)
            if (budget.deadline - now_sw - est_next_sw) < float(adaptive_reserve_frac) * float(tot_budget_s):
                stop_reason = "adaptive_reserve"
                break

        sweeps_started += 1
        t_sw0 = now_sw
        cos_sw_start = float(budget.best.cos)
        improved = False
        broke_early_dl = False
        broke_early_res = False
        sw_polish_s = 0.0

        for k in range(inst.num_agents):
            now_dp = time.perf_counter()
            if eff_dl is not None and (now_dp >= eff_dl or (last_dp_dt > 0.0 and now_dp + 0.9 * last_dp_dt > eff_dl)):
                broke_early_dl = True
                break
            if (
                adaptive_depth
                and sweeps_completed >= int(adaptive_min_sweeps)
                and adaptive_reserve_frac > 0.0
                and budget.deadline is not None
                and tot_budget_s is not None
                and last_dp_dt > 0.0
                and (budget.deadline - now_dp - 0.9 * last_dp_dt) < float(adaptive_reserve_frac) * float(tot_budget_s)
            ):
                broke_early_res = True
                break
            assert budget.best is not None
            t_dp0 = now_dp
            cand = dp_single_agent_pass(
                inst,
                budget.best,
                k,
                continuous_effort=continuous_effort,
                uniform_effort=uniform_effort,
                use_adjoint_q=use_adjoint_q,
            )
            dt_pass = time.perf_counter() - t_dp0
            dp_pass_times.append(float(dt_pass))
            last_dp_dt = max(last_dp_dt, dt_pass)
            if cand is not None:
                if eff_dl is not None and time.perf_counter() > eff_dl:
                    dp_discarded_deadline += 1
                    broke_early_dl = True
                    break
                if cand.cos > budget.best.cos + 1e-12:
                    prev_best_dp = float(budget.best.cos)
                    if budget.try_accept(inst, cand, check_feas=True, clone=False, accept_deadline=eff_dl):
                        improved = True
                        accepted_updates += 1
                        dp_accepted += 1
                        dp_gain_cos += max(0.0, float(budget.best.cos) - prev_best_dp)
                    elif eff_dl is not None and time.perf_counter() > eff_dl:
                        dp_discarded_deadline += 1
                    else:
                        dp_discarded_nonimp += 1
                else:
                    dp_discarded_nonimp += 1
                    if polish and (eff_dl is None or time.perf_counter() < eff_dl):
                        for _ps in range(2):
                            if eff_dl is not None and time.perf_counter() >= eff_dl:
                                broke_early_dl = True
                                break
                            prev_c_k = cand.cos
                            t_p0 = time.perf_counter()
                            _, mv_k = fba_bsrr_window(
                                inst,
                                cand,
                                0,
                                inst.horizon - 1,
                                agent_ids=[k],
                                max_sweeps=1,
                                continuous_effort=continuous_effort,
                                uniform_effort=uniform_effort,
                                use_adjoint_q=use_adjoint_q,
                                rng=rng,
                                deadline=eff_dl,
                            )
                            p_dt = time.perf_counter() - t_p0
                            total_polish_s += p_dt
                            sw_polish_s += p_dt
                            polish_calls += 1
                            prev_best_pk = float(budget.best.cos)
                            if budget.try_accept(inst, cand, check_feas=True, clone=True, accept_deadline=eff_dl):
                                improved = True
                                accepted_updates += 1
                                polish_accepted += 1
                                polish_gain_cos += max(0.0, float(budget.best.cos) - prev_best_pk)
                            if mv_k == 0 or cand.cos <= prev_c_k + 1e-12:
                                break
        if polish and not broke_early_dl and not broke_early_res and (eff_dl is None or time.perf_counter() < eff_dl):
            assert budget.best is not None
            work_p = budget.best.clone(copy_cache=True)
            for _p in range(3):
                if eff_dl is not None and time.perf_counter() >= eff_dl:
                    broke_early_dl = True
                    break
                prev_c = work_p.cos
                t_p0 = time.perf_counter()
                _, mv = fba_bsrr_window(
                    inst,
                    work_p,
                    0,
                    inst.horizon - 1,
                    max_sweeps=1,
                    continuous_effort=continuous_effort,
                    uniform_effort=uniform_effort,
                    use_adjoint_q=use_adjoint_q,
                    rng=rng,
                    deadline=eff_dl,
                )
                p_dt = time.perf_counter() - t_p0
                total_polish_s += p_dt
                sw_polish_s += p_dt
                polish_calls += 1
                if mv == 0 or work_p.cos <= prev_c + 1e-12:
                    break
                prev_best_pg = float(budget.best.cos)
                if budget.try_accept(inst, work_p, check_feas=True, clone=True, accept_deadline=eff_dl):
                    improved = True
                    accepted_updates += 1
                    polish_accepted += 1
                    polish_gain_cos += max(0.0, float(budget.best.cos) - prev_best_pg)
                elif (eff_dl is not None and time.perf_counter() >= eff_dl) or budget.expired():
                    broke_early_dl = True
                    break

        sw_dt = time.perf_counter() - t_sw0
        sw_cos = float(budget.best.cos)
        sw_gain = sw_cos - cos_sw_start
        sw_rate = sw_gain / max(sw_dt, 1e-6)
        sweep_cos.append(sw_cos)
        sweep_gains.append(sw_gain)
        sweep_times.append(sw_dt)
        sweep_gain_rates.append(sw_rate)
        last_polish_dt = sw_polish_s
        if first_gain_rate is None and sw_gain > 1e-12:
            first_gain_rate = sw_rate
        if not broke_early_dl and not broke_early_res:
            sweeps_completed += 1

        if broke_early_dl:
            stop_reason = "deadline"
            break
        if broke_early_res:
            stop_reason = "adaptive_reserve"
            break
        if not improved:
            stop_reason = "no_improvement"
            break
        if adaptive_depth and sweeps_completed >= int(adaptive_min_sweeps) and (sw + 1) < int(max_sweeps):
            if (
                adaptive_gain_decay_ratio > 0.0
                and first_gain_rate is not None
                and first_gain_rate > 0.0
                and sw_rate <= float(adaptive_gain_decay_ratio) * float(first_gain_rate)
            ):
                stop_reason = "adaptive_gain_decay"
                break
            if (
                adaptive_min_rel_gain > 0.0
                and (sw_gain / max(1.0 - cos_sw_start, 1e-6)) < float(adaptive_min_rel_gain)
            ):
                stop_reason = "adaptive_min_rel_gain"
                break
            if adaptive_min_gain_rate > 0.0 and sw_rate < float(adaptive_min_gain_rate):
                stop_reason = "adaptive_min_gain_rate"
                break

    if dp_stats is not None:
        n_dp = len(dp_pass_times)
        tot_dp_s = float(sum(dp_pass_times))
        dp_stats.update({
            "init0_s": float(init0_s),
            "init0_cos": float(init0_cos),
            "dp_passes_completed": int(n_dp),
            "sweeps_started": int(sweeps_started),
            "sweeps_completed": int(sweeps_completed),
            "dp_pass_times": [float(x) for x in dp_pass_times],
            "mean_dp_pass_s": float(tot_dp_s / n_dp) if n_dp > 0 else 0.0,
            "median_dp_pass_s": float(np.median(dp_pass_times)) if n_dp > 0 else 0.0,
            "max_dp_pass_s": float(max(dp_pass_times)) if n_dp > 0 else 0.0,
            "total_dp_s": tot_dp_s,
            "total_polish_s": float(total_polish_s),
            "polish_calls": int(polish_calls),
            "polish_accepted": int(polish_accepted),
            "polish_gain_cos": float(polish_gain_cos),
            "dp_accepted": int(dp_accepted),
            "dp_discarded_deadline": int(dp_discarded_deadline),
            "dp_discarded_nonimp": int(dp_discarded_nonimp),
            "dp_gain_cos": float(dp_gain_cos),
            "sweep_cos": sweep_cos,
            "sweep_gains": sweep_gains,
            "sweep_times": sweep_times,
            "sweep_gain_rates": sweep_gain_rates,
            "accepted_updates": int(accepted_updates),
            "stop_reason": str(stop_reason),
        })

    assert budget.best is not None
    return budget.best


def _run_perturbative_core(
    inst: SparseSearchInstance,
    num_iters: int = 40,
    num_ants: int = 8,
    num_epochs: int = 4,
    rho: float = 0.25,
    window_len: int = 12,
    repair_sweeps: int = 2,
    alpha_pher: float = 1.2,
    beta_heur: float = 1.0,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    polish_init: bool = True,
    dp_warmstart: bool = True,
    dp_warmstart_sweeps: int = 3,
    dp_warmstart_frac: float = 0.38,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float]]:
    """Shared perturbative ACO / random-perturb / heuristic-perturb + FBA-BSRR runner."""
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
        incumbent = budget.best
    assert incumbent is not None
    pheromone.update(incumbent)

    history: List[float] = [float(incumbent.cos)]

    max_iters = 100000 if budget.deadline is not None else int(num_iters)
    for it in range(max_iters):
        if budget.expired():
            break
        assert budget.best is not None
        incumbent_iter_start = budget.best
        shared_win = sample_perturbation_window(inst, rng, window_len=window_len, tail_prob=0.35, full_agent_prob=0.20)
        for a_idx in range(num_ants):
            if budget.expired():
                break
            cand, _ = perturb_and_repair(
                inst,
                incumbent_iter_start,
                pheromone,
                rng,
                neural_logits=None,
                alpha_pher=alpha_pher,
                beta_heur=beta_heur,
                gamma_neural=0.0,
                window_len=window_len,
                tail_prob=0.35,
                full_agent_prob=0.20,
                repair_sweeps=repair_sweeps,
                continuous_effort=continuous_effort,
                uniform_effort=uniform_effort,
                use_adjoint_q=use_adjoint_q,
                record_trace=False,
                forced_window=shared_win,
            )
            budget.try_accept(inst, cand, check_feas=True, clone=False)
        assert budget.best is not None
        incumbent = budget.best
        if not budget.expired():
            pheromone.update(incumbent)
        history.append(float(incumbent.cos))

    assert budget.best is not None
    final_plan = budget.best if budget.best.b is not None else populate_cache(inst, budget.best)
    return final_plan, history


def solve_perturbative_aco(
    inst: SparseSearchInstance,
    num_iters: int = 40,
    num_ants: int = 8,
    num_epochs: int = 4,
    rho: float = 0.25,
    window_len: int = 12,
    repair_sweeps: int = 2,
    alpha_pher: float = 1.2,
    beta_heur: float = 1.0,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    polish_init: bool = True,
    dp_warmstart: bool = True,
    dp_warmstart_sweeps: int = 3,
    dp_warmstart_frac: float = 0.38,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float]]:
    """Unguided Perturbative ACO + Time-Stratified Pheromones + FBA-BSRR (strong ablation baseline)."""
    return _run_perturbative_core(
        inst, num_iters=num_iters, num_ants=num_ants, num_epochs=num_epochs, rho=rho,
        window_len=window_len, repair_sweeps=repair_sweeps, alpha_pher=alpha_pher, beta_heur=beta_heur,
        continuous_effort=continuous_effort, uniform_effort=uniform_effort,
        use_adjoint_q=use_adjoint_q, polish_init=polish_init,
        dp_warmstart=dp_warmstart, dp_warmstart_sweeps=dp_warmstart_sweeps,
        dp_warmstart_frac=dp_warmstart_frac, seed=seed,
        wall_budget_s=wall_budget_s, anytime_log=anytime_log,
    )


def solve_random_perturb_repair(
    inst: SparseSearchInstance,
    num_iters: int = 40,
    num_ants: int = 8,
    window_len: int = 12,
    repair_sweeps: int = 2,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    polish_init: bool = True,
    dp_warmstart: bool = True,
    dp_warmstart_sweeps: int = 3,
    dp_warmstart_frac: float = 0.38,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float]]:
    """Uniform random spatiotemporal window perturbation + identical FBA-BSRR repair (no pheromone, no eta, no GNN)."""
    return _run_perturbative_core(
        inst, num_iters=num_iters, num_ants=num_ants, num_epochs=1, rho=0.25,
        window_len=window_len, repair_sweeps=repair_sweeps, alpha_pher=0.0, beta_heur=0.0,
        continuous_effort=continuous_effort, uniform_effort=uniform_effort,
        use_adjoint_q=use_adjoint_q, polish_init=polish_init,
        dp_warmstart=dp_warmstart, dp_warmstart_sweeps=dp_warmstart_sweeps,
        dp_warmstart_frac=dp_warmstart_frac, seed=seed,
        wall_budget_s=wall_budget_s, anytime_log=anytime_log,
    )


def solve_heuristic_perturb_repair(
    inst: SparseSearchInstance,
    num_iters: int = 40,
    num_ants: int = 8,
    window_len: int = 12,
    repair_sweeps: int = 2,
    beta_heur: float = 1.0,
    continuous_effort: bool = False,
    uniform_effort: bool = False,
    use_adjoint_q: bool = True,
    polish_init: bool = True,
    dp_warmstart: bool = True,
    dp_warmstart_sweeps: int = 3,
    seed: int = 0,
    wall_budget_s: Optional[float] = None,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[PlanState, List[float]]:
    """Adjoint-lookahead perturbation (alpha_pher=0, no pheromone) + identical FBA-BSRR repair."""
    return _run_perturbative_core(
        inst, num_iters=num_iters, num_ants=num_ants, num_epochs=1, rho=0.25,
        window_len=window_len, repair_sweeps=repair_sweeps, alpha_pher=0.0, beta_heur=beta_heur,
        continuous_effort=continuous_effort, uniform_effort=uniform_effort,
        use_adjoint_q=use_adjoint_q, polish_init=polish_init,
        dp_warmstart=dp_warmstart, dp_warmstart_sweeps=dp_warmstart_sweeps, seed=seed,
        wall_budget_s=wall_budget_s, anytime_log=anytime_log,
    )
