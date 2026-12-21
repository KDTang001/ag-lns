"""Exact Mixed-Integer Linear Programming (MILP) Solver for Small-Scale MA-OSPV.

Uses SciPy's HiGHS C++ MIP solver (`scipy.optimize.milp`) with:
  - Reachability-pruned binary position flow variables x_{t, k, s}
  - Exact unit-effort binary variables y_{t, k, q, r} with Q_k! symmetry breaking
  - Tight Big-M = (M^t poc_0)(r) McCormick-exact belief-depletion linearization
  - Non-negative exact objective coefficients supporting both discount == 1.0 and discount < 1.0

Provides provably global optimal COS & dual MIP upper bounds (optimality gap)
on small-scale instances (e.g. 5x5 / 6x6) for rigorous TEVC/ESWA benchmarking.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from ..env.instance import SparseSearchInstance
from ..env.adjoint import evaluate_cos
from .absrr import PlanState, populate_cache


@dataclass
class MILPResult:
    plan: Optional[PlanState]
    cos: float
    dual_bound_cos: float
    gap: float
    runtime_s: float
    optimal: bool
    status_msg: str


def _compute_reachable_sets(inst: SparseSearchInstance) -> List[List[np.ndarray]]:
    """Compute forward-backward pruned reachable cell sets R_k(t) per agent k and step t."""
    T = inst.horizon
    K = inst.num_agents
    out: List[List[np.ndarray]] = []
    for k in range(K):
        tbl = inst.agent_tables(k)
        s0 = int(inst.agents[k].start_cell)
        fwd: List[set] = [{s0}]
        for t in range(1, T):
            nxt = set()
            for u in fwd[-1]:
                deg = int(tbl.acc_deg[u])
                for v in tbl.acc_nbrs[u, :deg]:
                    nxt.add(int(v))
            fwd.append(nxt)

        if inst.agents[k].depot_cell is not None:
            dep = int(inst.agents[k].depot_cell)
            bwd: List[set] = [set() for _ in range(T)]
            bwd[T - 1] = {dep} if dep in fwd[T - 1] else set()
            for t in range(T - 2, -1, -1):
                for u in fwd[t]:
                    deg = int(tbl.acc_deg[u])
                    if any(int(v) in bwd[t + 1] for v in tbl.acc_nbrs[u, :deg]):
                        bwd[t].add(u)
            sets = [np.array(sorted(fwd[t] & bwd[t]), dtype=np.int32) for t in range(T)]
        else:
            sets = [np.array(sorted(fwd[t]), dtype=np.int32) for t in range(T)]
        out.append(sets)
    return out


def solve_exact_milp(
    inst: SparseSearchInstance,
    time_limit: float = 30.0,
    mip_rel_gap: float = 1e-6,
) -> MILPResult:
    """Solve small-scale MA-OSPV to exact global optimality (or certified dual gap) via HiGHS MILP."""
    t_start = time.perf_counter()
    K, T, N = inst.num_agents, inst.horizon, inst.num_cells
    reach = _compute_reachable_sets(inst)

    # Precompute tight upper bounds B_bar[t, r] = (M^t poc0)[r]
    B_bar = np.zeros((T, N), dtype=np.float64)
    B_bar[0] = inst.poc0
    M_csc = inst.M_csr.tocsc()
    for t in range(1, T):
        B_bar[t] = inst.M_csr.dot(B_bar[t - 1])

    # Variable indexing
    x_idx: Dict[Tuple[int, int, int], int] = {}
    y_idx: Dict[Tuple[int, int, int, int], int] = {}
    var_lb: List[float] = []
    var_ub: List[float] = []
    integrality: List[int] = []  # 1 = integer/binary, 0 = continuous

    def add_var(lb: float, ub: float, is_int: int) -> int:
        idx = len(var_lb)
        var_lb.append(lb)
        var_ub.append(ub)
        integrality.append(is_int)
        return idx

    # 1. Position binaries x[t, k, s]
    for k in range(K):
        for t in range(T):
            for s in reach[k][t]:
                si = int(s)
                if t == 0:
                    x_idx[(t, k, si)] = add_var(1.0, 1.0, 1)
                else:
                    x_idx[(t, k, si)] = add_var(0.0, 1.0, 1)

    # 2. Effort slot binaries y[t, k, q, r]
    vis_reach: Dict[Tuple[int, int], List[int]] = {}
    vis_preimage: Dict[Tuple[int, int, int], List[int]] = {}
    for k in range(K):
        tbl = inst.agent_tables(k)
        for t in range(T):
            vset = set()
            for s in reach[k][t]:
                si = int(s)
                dv = int(tbl.vis_deg[si])
                for r in tbl.vis_nbrs[si, :dv]:
                    ri = int(r)
                    if B_bar[t, ri] > 1e-14:
                        vset.add(ri)
                        vis_preimage.setdefault((t, k, ri), []).append(si)
            vlist = sorted(vset)
            vis_reach[(t, k)] = vlist
            Q_k = int(inst.agents[k].effort_budget)
            for q in range(Q_k):
                for ri in vlist:
                    y_idx[(t, k, q, ri)] = add_var(0.0, 1.0, 1)

    # Sparse constraint builder
    row_idx: List[int] = []
    col_idx: List[int] = []
    vals: List[float] = []
    con_lb: List[float] = []
    con_ub: List[float] = []

    def add_con(entries: List[Tuple[int, float]], lb: float, ub: float) -> None:
        r_i = len(con_lb)
        for c_i, v in entries:
            if abs(v) > 1e-16:
                row_idx.append(r_i)
                col_idx.append(c_i)
                vals.append(float(v))
        con_lb.append(float(lb))
        con_ub.append(float(ub))

    # Position conservation & transitions
    for k in range(K):
        tbl = inst.agent_tables(k)
        for t in range(T):
            add_con([(x_idx[(t, k, int(s))], 1.0) for s in reach[k][t]], 1.0, 1.0)
            if t < T - 1:
                reach_t = set(int(s) for s in reach[k][t])
                for sp in reach[k][t + 1]:
                    spi = int(sp)
                    # Allowed predecessors in R_k(t)
                    d_rev = int(tbl.rev_acc_deg[spi])
                    preds = [
                        int(u) for u in tbl.rev_acc_nbrs[spi, :d_rev] if int(u) in reach_t
                    ]
                    entries = [(x_idx[(t + 1, k, spi)], 1.0)] + [
                        (x_idx[(t, k, u)], -1.0) for u in preds
                    ]
                    add_con(entries, -np.inf, 0.0)

    # Effort budget, visibility gating, & symmetry breaking
    for k in range(K):
        Q_k = int(inst.agents[k].effort_budget)
        for t in range(T):
            vlist = vis_reach[(t, k)]
            if not vlist:
                continue
            for q in range(Q_k):
                add_con([(y_idx[(t, k, q, ri)], 1.0) for ri in vlist], 0.0, 1.0)
                for ri in vlist:
                    preds = vis_preimage[(t, k, ri)]
                    entries = [(y_idx[(t, k, q, ri)], 1.0)] + [
                        (x_idx[(t, k, s)], -1.0) for s in preds
                    ]
                    add_con(entries, -np.inf, 0.0)
            # Symmetry breaking across q = 0 .. Q_k - 2
            for q in range(Q_k - 1):
                # sum y_{q+1} <= sum y_q
                ent_cnt = [(y_idx[(t, k, q + 1, ri)], 1.0) for ri in vlist] + [
                    (y_idx[(t, k, q, ri)], -1.0) for ri in vlist
                ]
                add_con(ent_cnt, -np.inf, 0.0)
                # sum (ri+1)*y_q <= sum (ri+1)*y_{q+1} + (N+1)*(1 - sum y_{q+1})
                # => sum (ri+1)*y_q + sum (N - ri)*y_{q+1} <= N + 1
                ent_ord = [(y_idx[(t, k, q, ri)], float(ri + 1)) for ri in vlist] + [
                    (y_idx[(t, k, q + 1, ri)], float(N - ri)) for ri in vlist
                ]
                add_con(ent_ord, -np.inf, float(N + 1))

    # 3. Exact Belief Propagation Variables & Big-M = B_bar[t, r] Constraints
    # Track current state at each cell r: either (is_const=True, float_val) or (is_const=False, var_id)
    b_plus_vars: List[Dict[int, Tuple[bool, float]]] = []

    for t in range(T):
        # Current belief b_t(r)
        cur_state: Dict[int, Tuple[bool, float]] = {}
        if t == 0:
            for r in range(N):
                if B_bar[0, r] > 1e-14:
                    cur_state[r] = (True, float(B_bar[0, r]))
        else:
            prev_plus = b_plus_vars[t - 1]
            for r in range(N):
                if B_bar[t, r] <= 1e-14:
                    continue
                b_tr = add_var(0.0, float(B_bar[t, r]), 0)
                cur_state[r] = (False, float(b_tr))
                # b_t[r] == sum_{r'} M_{r, r'} * b^+_{t-1}[r']
                # Note: M_csc row r is MT_csr row r!
                row_start = int(inst.M_csr.indptr[r])
                row_end = int(inst.M_csr.indptr[r + 1])
                entries = [(b_tr, 1.0)]
                rhs_const = 0.0
                for jj in range(row_start, row_end):
                    r_src = int(inst.M_csr.indices[jj])
                    m_val = float(inst.M_csr.data[jj])
                    if r_src not in prev_plus:
                        continue
                    is_c, val_or_id = prev_plus[r_src]
                    if is_c:
                        rhs_const += m_val * val_or_id
                    else:
                        entries.append((int(val_or_id), -m_val))
                add_con(entries, rhs_const, rhs_const)

        # Sequential unit-effort micro-steps across k=0..K-1, q=0..Q_k-1
        for k in range(K):
            tbl = inst.agent_tables(k)
            Q_k = int(inst.agents[k].effort_budget)
            vlist = vis_reach[(t, k)]
            if not vlist:
                continue
            # Build fast lookup W_k(s, r) for active (s, r)
            w_lookup: Dict[Tuple[int, int], float] = {}
            for s in reach[k][t]:
                si = int(s)
                dv = int(tbl.vis_deg[si])
                for slot in range(dv):
                    ri = int(tbl.vis_nbrs[si, slot])
                    if B_bar[t, ri] > 1e-14:
                        w_lookup[(si, ri)] = float(tbl.vis_w[si, slot])

            for q in range(Q_k):
                for ri in vlist:
                    if ri not in cur_state:
                        continue
                    prev_is_c, prev_val = cur_state[ri]
                    bm = float(B_bar[t, ri])
                    beta_new = add_var(0.0, bm, 0)
                    yi = y_idx[(t, k, q, ri)]
                    s_list = vis_preimage[(t, k, ri)]
                    decays = [float(np.exp(-w_lookup[(si, ri)])) for si in s_list]
                    d_max = max(1.0 - dc for dc in decays)
                    dc_min = min(decays)

                    # McCormick upper envelope v_r = beta_prev * y_r <= min(bm * y_r, beta_prev)
                    vr = add_var(0.0, bm, 0)
                    add_con([(vr, 1.0), (yi, -bm)], -np.inf, 0.0)
                    if prev_is_c:
                        add_con([(vr, 1.0)], -np.inf, prev_val)
                    else:
                        add_con([(vr, 1.0), (int(prev_val), -1.0)], -np.inf, 0.0)

                    # 1) Tight non-allocation: beta_new >= beta_prev - d_max * v_r
                    if prev_is_c:
                        add_con([(beta_new, 1.0), (vr, d_max)], prev_val, np.inf)
                    else:
                        add_con([(beta_new, 1.0), (int(prev_val), -1.0), (vr, d_max)], 0.0, np.inf)

                    # 2) Position-aggregated non-depletion: beta_new >= beta_prev - sum (1-dc_s)*bm*x_s
                    ent_x = [(beta_new, 1.0)] + [
                        (x_idx[(t, k, si)], (1.0 - dc) * bm) for si, dc in zip(s_list, decays)
                    ]
                    if prev_is_c:
                        add_con(ent_x, prev_val, np.inf)
                    else:
                        add_con(ent_x + [(int(prev_val), -1.0)], 0.0, np.inf)

                    # 3) Global decay lower bound: beta_new >= dc_min * beta_prev
                    if prev_is_c:
                        add_con([(beta_new, 1.0)], dc_min * prev_val, np.inf)
                    else:
                        add_con([(beta_new, 1.0), (int(prev_val), -dc_min)], 0.0, np.inf)

                    # 4) Position-exact tightened Big-M without y slack
                    for si, dc in zip(s_list, decays):
                        slack = (dc - dc_min) * bm
                        if slack < 1e-15:
                            continue
                        xi = x_idx[(t, k, si)]
                        if prev_is_c:
                            add_con([(beta_new, 1.0), (xi, -slack)], dc * prev_val - slack, np.inf)
                        else:
                            add_con(
                                [(beta_new, 1.0), (int(prev_val), -dc), (xi, -slack)],
                                -slack,
                                np.inf,
                            )

                    cur_state[ri] = (False, float(beta_new))

        b_plus_vars.append(cur_state)

    # 4. Objective: minimize sum_{t=0}^{T-2} (c_t - c_{t+1}) * sum b^+_t + c_{T-1} * sum b^+_{T-1}
    n_vars = len(var_lb)
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_weights = inst.step_weights()
    const_offset = float(c_weights[0])  # COS = c_0 - (const_part + c_obj @ var)
    const_part = 0.0

    for t in range(T):
        wt = float(c_weights[t] - c_weights[t + 1]) if t < T - 1 else float(c_weights[T - 1])
        if abs(wt) <= 1e-15:
            continue
        for ri, (is_c, val) in b_plus_vars[t].items():
            if is_c:
                const_part += wt * val
            else:
                c_obj[int(val)] += wt

    A_mat = sparse.csc_matrix(
        (np.asarray(vals, dtype=np.float64), (np.asarray(row_idx), np.asarray(col_idx))),
        shape=(len(con_lb), n_vars),
    )
    constraints = LinearConstraint(A_mat, np.asarray(con_lb), np.asarray(con_ub))
    bounds = Bounds(np.asarray(var_lb), np.asarray(var_ub))

    res = milp(
        c=c_obj,
        integrality=np.asarray(integrality, dtype=np.int32),
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap), "presolve": True},
    )
    elapsed = time.perf_counter() - t_start

    if res.x is None:
        return MILPResult(
            plan=None,
            cos=0.0,
            dual_bound_cos=1.0,
            gap=1.0,
            runtime_s=elapsed,
            optimal=False,
            status_msg=str(res.message),
        )

    # Extract exact PlanState from integer solution
    sol = res.x
    paths = np.zeros((K, T), dtype=np.int32)
    efforts = [
        np.zeros((T, inst.agent_tables(k).vis_nbrs.shape[1]), dtype=np.float64)
        for k in range(K)
    ]
    for k in range(K):
        tbl = inst.agent_tables(k)
        Q_k = int(inst.agents[k].effort_budget)
        for t in range(T):
            best_s = max(reach[k][t], key=lambda s: sol[x_idx[(t, k, int(s))]])
            si = int(best_s)
            paths[k, t] = si
            dv = int(tbl.vis_deg[si])
            nbr_to_slot = {int(tbl.vis_nbrs[si, slot]): slot for slot in range(dv)}
            vlist = vis_reach[(t, k)]
            for q in range(Q_k):
                if not vlist:
                    continue
                best_r = max(vlist, key=lambda ri: sol[y_idx[(t, k, q, ri)]])
                if sol[y_idx[(t, k, q, best_r)]] > 0.5 and best_r in nbr_to_slot:
                    efforts[k][t, nbr_to_slot[best_r]] += 1.0

    plan = PlanState(paths=paths, efforts=efforts, cos=0.0)
    populate_cache(inst, plan)
    exact_cos = float(evaluate_cos(inst, plan.paths, plan.efforts))

    # Extract certified dual upper bound on COS from res.mip_dual_bound
    mip_dual = getattr(res, "mip_dual_bound", None)
    if mip_dual is not None and np.isfinite(mip_dual):
        dual_bound_cos = float(min(1.0, max(exact_cos, const_offset - (const_part + float(mip_dual)))))
    else:
        dual_bound_cos = exact_cos if res.success else 1.0

    rel_gap = max(0.0, dual_bound_cos - exact_cos) / max(dual_bound_cos, 1e-12)
    return MILPResult(
        plan=plan,
        cos=exact_cos,
        dual_bound_cos=dual_bound_cos,
        gap=rel_gap,
        runtime_s=elapsed,
        optimal=bool(res.success and rel_gap <= 1e-4),
        status_msg=str(res.message),
    )
