"""Numba-JIT Compiled Native Kernels for FBA-BSRR, Adjoint Water-Filling, and Sparse SpMV.

Eliminates Python/NumPy loop dispatch overhead inside:
  - Corollary 1 discrete & continuous optimal effort allocation
  - Theorem 1 exact O(|C_{k,t}| * |V_k|) single-step optimization
  - Exact CSR forward/backward SpMV (M @ x and M^T @ x)
  - Complete Forward-Backward Alternating Exact Sweep (FBA-BSRR) over window [t_a, t_b]
  - Perturbative rollout full-FoV lookahead heuristic scoring

Bit-accurate / <1e-13 equivalent to pure-NumPy float64 reference implementation.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        def _dec(fn):
            return fn
        return _dec


@njit(cache=True)
def csr_matvec_into(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    x: np.ndarray,
    out: np.ndarray,
) -> None:
    """Zero-allocation O(nnz) CSR matrix-vector product: out = A @ x."""
    n = indptr.shape[0] - 1
    for i in range(n):
        acc = 0.0
        start = indptr[i]
        end = indptr[i + 1]
        for jj in range(start, end):
            acc += data[jj] * x[indices[jj]]
        out[i] = acc


@njit(cache=True)
def csr_matvec_prod_into(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    s: np.ndarray,
    v: np.ndarray,
    out: np.ndarray,
) -> None:
    """Fused zero-allocation CSR matvec: out = A @ (s * v)."""
    n = indptr.shape[0] - 1
    for i in range(n):
        acc = 0.0
        start = indptr[i]
        end = indptr[i + 1]
        for jj in range(start, end):
            col = indices[jj]
            acc += data[jj] * s[col] * v[col]
        out[i] = acc


@njit(cache=True)
def retreat_q_discounted_into(
    mt_indptr: np.ndarray,
    mt_indices: np.ndarray,
    mt_data: np.ndarray,
    S_t: np.ndarray,
    q_t: np.ndarray,
    c_t: float,
    c_prev: float,
    q_prev_out: np.ndarray,
) -> None:
    """Fused zero-allocation backward adjoint retreat for general discount != 1.0."""
    n = mt_indptr.shape[0] - 1
    for i in range(n):
        acc = 0.0
        start = mt_indptr[i]
        end = mt_indptr[i + 1]
        for jj in range(start, end):
            col = mt_indices[jj]
            st = S_t[col]
            gt = c_t - q_t[col]
            u_col = c_t * (1.0 - st) + st * gt
            acc += mt_data[jj] * u_col
        q_prev_out[i] = c_prev - acc


@njit(cache=True)
def optimal_effort_discrete_njit(
    phi_vis: np.ndarray,
    w_vis: np.ndarray,
    deg: int,
    budget_Q: int,
    e_out: np.ndarray,
) -> float:
    """Corollary 1 (Discrete) compiled kernel: exact global horizon-T optimal integer allocation."""
    for j in range(deg):
        e_out[j] = 0.0
    if deg == 0 or budget_Q <= 0:
        return 0.0

    rem_phi = np.empty(deg, dtype=np.float64)
    decay = np.empty(deg, dtype=np.float64)
    one_m_decay = np.empty(deg, dtype=np.float64)
    marg = np.empty(deg, dtype=np.float64)

    for j in range(deg):
        wj = np.float64(w_vis[j])
        dj = np.exp(-wj)
        omdj = -np.expm1(-wj)
        pj = phi_vis[j]
        rem_phi[j] = pj
        decay[j] = dj
        one_m_decay[j] = omdj
        marg[j] = pj * omdj

    total_gain = 0.0
    for _ in range(budget_Q):
        best_j = 0
        best_m = marg[0]
        for j in range(1, deg):
            if marg[j] > best_m:
                best_m = marg[j]
                best_j = j
        if best_m <= 0.0:
            break
        e_out[best_j] += 1.0
        total_gain += best_m
        rp = rem_phi[best_j] * decay[best_j]
        rem_phi[best_j] = rp
        marg[best_j] = rp * one_m_decay[best_j]
    return total_gain


@njit(cache=True)
def optimal_effort_continuous_njit(
    phi_vis: np.ndarray,
    w_vis: np.ndarray,
    deg: int,
    budget_Q: float,
    e_out: np.ndarray,
) -> float:
    """Corollary 1 (Continuous) compiled exact closed-form KKT Water-Filling."""
    for j in range(deg):
        e_out[j] = 0.0
    if deg == 0 or budget_Q <= 0.0:
        return 0.0

    pos_idx = np.empty(deg, dtype=np.int32)
    a_pos = np.empty(deg, dtype=np.float64)
    w_pos = np.empty(deg, dtype=np.float64)
    cnt = 0
    for j in range(deg):
        wj = np.float64(w_vis[j])
        aj = phi_vis[j] * wj
        if aj > 0.0 and wj > 0.0:
            pos_idx[cnt] = j
            a_pos[cnt] = aj
            w_pos[cnt] = wj
            cnt += 1
    if cnt == 0:
        return 0.0

    order = np.argsort(-a_pos[:cnt])
    cum_inv_w = 0.0
    cum_ln_a_over_w = 0.0
    m_star = 1
    ln_mu_star = 0.0
    for m in range(cnt):
        idx = order[m]
        lna = np.log(a_pos[idx])
        iw = 1.0 / w_pos[idx]
        cum_inv_w += iw
        cum_ln_a_over_w += lna * iw
        ln_mu = (cum_ln_a_over_w - budget_Q) / cum_inv_w
        if ln_mu < lna:
            m_star = m + 1
            ln_mu_star = ln_mu

    gain = 0.0
    for m in range(m_star):
        idx = order[m]
        orig_j = pos_idx[idx]
        wj = w_pos[idx]
        ej = (np.log(a_pos[idx]) - ln_mu_star) / wj
        if ej > 0.0:
            e_out[orig_j] = ej
            gain += phi_vis[orig_j] * (-np.expm1(-wj * ej))
    return gain


@njit(cache=True)
def uniform_effort_discrete_njit(
    phi_vis: np.ndarray,
    w_vis: np.ndarray,
    deg: int,
    budget_Q: int,
    e_out: np.ndarray,
) -> float:
    """Ablation baseline: uniform effort spread across reachable visible cells (ignoring Corollary 1)."""
    for j in range(deg):
        e_out[j] = 0.0
    if deg == 0 or budget_Q <= 0:
        return 0.0
    # Spread 1 unit round-robin over visible cells with positive weight
    rem = budget_Q
    idx = 0
    guard = 0
    while rem > 0 and guard < budget_Q * (deg + 1):
        if w_vis[idx] > 0.0:
            e_out[idx] += 1.0
            rem -= 1
        idx += 1
        if idx >= deg:
            idx = 0
        guard += 1
    gain = 0.0
    for j in range(deg):
        if e_out[j] > 0.0:
            gain += phi_vis[j] * (-np.expm1(-np.float64(w_vis[j]) * e_out[j]))
    return gain


@njit(cache=True)
def _path_turn_feasible_njit(
    coords: np.ndarray, p_a: int, p_b: int, p_c: int, cos_min: float
) -> bool:
    """Return True if segment p_a -> p_b -> p_c turns by at most max_turn_deg without stall."""
    if p_b == p_a or p_c == p_b:
        return False
    v1x = coords[p_b, 0] - coords[p_a, 0]
    v1y = coords[p_b, 1] - coords[p_a, 1]
    v2x = coords[p_c, 0] - coords[p_b, 0]
    v2y = coords[p_c, 1] - coords[p_b, 1]
    n1 = np.hypot(v1x, v1y)
    n2 = np.hypot(v2x, v2y)
    if n1 <= 1e-9 or n2 <= 1e-9:
        return False
    return ((v1x * v2x + v1y * v2y) / (n1 * n2)) >= cos_min


@njit(cache=True)
def optimize_single_agent_step_njit(
    k: int,
    t: int,
    T: int,
    Q_k: int,
    has_depot: bool,
    continuous_effort: bool,
    uniform_effort: bool,
    use_adjoint_q: bool,
    use_turn_limit: bool,
    cos_min: float,
    coords: np.ndarray,        # (N, 2) float64
    acc_nbrs: np.ndarray,      # (N, max_deg_A) int32
    acc_deg: np.ndarray,       # (N,) int32
    rev_acc_nbrs: np.ndarray,  # (N, max_deg_A) int32
    rev_acc_deg: np.ndarray,   # (N,) int32
    vis_nbrs: np.ndarray,      # (N, max_deg_V) int32
    vis_w: np.ndarray,         # (N, max_deg_V) float32
    vis_deg: np.ndarray,       # (N,) int32
    paths: np.ndarray,         # (K, T) int32
    eff_k: np.ndarray,         # (T, max_deg_V) float64
    neg_log_S_t: np.ndarray,   # (N,) float64
    S_t: np.ndarray,           # (N,) float64
    b_t: np.ndarray,           # (N,) float64
    q_t: np.ndarray,           # (N,) float64
    phi_buf: np.ndarray,       # (max_deg_V,) float64 scratch
    e_cand_buf: np.ndarray,    # (max_deg_V,) float64 scratch
    e_best_buf: np.ndarray,    # (max_deg_V,) float64 scratch
    cand_cells_buf: np.ndarray,# (max_deg_A,) int32 scratch
    cand_cells_buf2: np.ndarray,# (max_deg_A,) int32 scratch
) -> float:
    """Exact O(|C_{k,t}| * |V_k|) single-step optimization via Theorem 1 + Corollary 1.

    Returns delta_cos > 0.0 if improved, else 0.0.
    """
    old_p = paths[k, t]
    old_deg = vis_deg[old_p]

    # 1. Remove agent k's old contribution from neg_log_S_t in O(|V_k|)
    for j in range(old_deg):
        r = vis_nbrs[old_p, j]
        val = neg_log_S_t[r] - np.float64(vis_w[old_p, j]) * eff_k[t, j]
        neg_log_S_t[r] = val if val > 0.0 else 0.0

    # 2. Compute old lookahead gain G_{k,t}(old_p, old_e)
    old_gain = 0.0
    for j in range(old_deg):
        r = vis_nbrs[old_p, j]
        wj = np.float64(vis_w[old_p, j])
        ej = eff_k[t, j]
        if ej > 0.0:
            qv = q_t[r] if use_adjoint_q else 1.0
            phi_r = b_t[r] * qv * np.exp(-neg_log_S_t[r])
            old_gain += phi_r * (-np.expm1(-wj * ej))
        e_best_buf[j] = ej

    # 3. Build feasible candidate position set C_{k,t} without allocations
    n_cands = 0
    if t == 0 or (t == T - 1 and has_depot):
        cand_cells_buf[0] = old_p
        n_cands = 1
    elif t == T - 1:
        prev_p = paths[k, t - 1]
        d_prev = acc_deg[prev_p]
        for i in range(d_prev):
            cand_cells_buf[i] = acc_nbrs[prev_p, i]
        n_cands = d_prev
    else:
        prev_p = paths[k, t - 1]
        next_p = paths[k, t + 1]
        d_prev = acc_deg[prev_p]
        d_next = rev_acc_deg[next_p]
        for i in range(d_prev):
            cp = acc_nbrs[prev_p, i]
            for jj in range(d_next):
                if rev_acc_nbrs[next_p, jj] == cp:
                    cand_cells_buf[n_cands] = cp
                    n_cands += 1
                    break
        if n_cands == 0:
            cand_cells_buf[0] = old_p
            n_cands = 1

    # 3b. Enforce max_turn_deg heading continuity across 3 consecutive turns when enabled
    if use_turn_limit and t > 0 and n_cands > 1:
        prev_p = paths[k, t - 1]
        prev2_p = paths[k, t - 2] if t >= 2 else -1
        next_p = paths[k, t + 1] if t < T - 1 else -1
        next2_p = paths[k, t + 2] if t < T - 2 else -1
        cand_cells_buf2[0] = old_p
        w_idx = 1
        for ci in range(n_cands):
            cp = cand_cells_buf[ci]
            if cp == old_p:
                continue
            if cp == prev_p or (next_p >= 0 and cp == next_p):
                continue
            if prev2_p >= 0 and not _path_turn_feasible_njit(coords, prev2_p, prev_p, cp, cos_min):
                continue
            if next_p >= 0 and not _path_turn_feasible_njit(coords, prev_p, cp, next_p, cos_min):
                continue
            if next2_p >= 0 and not _path_turn_feasible_njit(coords, cp, next_p, next2_p, cos_min):
                continue
            cand_cells_buf2[w_idx] = cp
            w_idx += 1
        for ci in range(w_idx):
            cand_cells_buf[ci] = cand_cells_buf2[ci]
        n_cands = w_idx

    # 4. Evaluate every candidate
    best_p = old_p
    best_deg = old_deg
    best_gain = old_gain

    for ci in range(n_cands):
        cp = cand_cells_buf[ci]
        deg_c = vis_deg[cp]
        if deg_c == 0:
            continue
        for j in range(deg_c):
            r = vis_nbrs[cp, j]
            qv = q_t[r] if use_adjoint_q else 1.0
            phi_buf[j] = b_t[r] * qv * np.exp(-neg_log_S_t[r])
        if uniform_effort:
            gain_c = uniform_effort_discrete_njit(phi_buf, vis_w[cp], deg_c, Q_k, e_cand_buf)
        elif continuous_effort:
            gain_c = optimal_effort_continuous_njit(phi_buf, vis_w[cp], deg_c, float(Q_k), e_cand_buf)
        else:
            gain_c = optimal_effort_discrete_njit(phi_buf, vis_w[cp], deg_c, Q_k, e_cand_buf)
        if gain_c > best_gain + 1e-13:
            best_gain = gain_c
            best_p = cp
            best_deg = deg_c
            for j in range(deg_c):
                e_best_buf[j] = e_cand_buf[j]

    # 5. Re-apply chosen contribution to neg_log_S_t and S_t in O(|V_k|)
    for j in range(best_deg):
        r = vis_nbrs[best_p, j]
        neg_log_S_t[r] += np.float64(vis_w[best_p, j]) * e_best_buf[j]

    for j in range(old_deg):
        r = vis_nbrs[old_p, j]
        S_t[r] = np.exp(-neg_log_S_t[r])
    for j in range(best_deg):
        r = vis_nbrs[best_p, j]
        S_t[r] = np.exp(-neg_log_S_t[r])

    delta = best_gain - old_gain
    if delta > 1e-13:
        paths[k, t] = best_p
        max_v = eff_k.shape[1]
        for j in range(best_deg):
            eff_k[t, j] = e_best_buf[j]
        for j in range(best_deg, max_v):
            eff_k[t, j] = 0.0
        return delta
    return 0.0


@njit(cache=True)
def fba_bsrr_window_njit(
    t_a: int,
    t_b: int,
    T: int,
    discount: float,
    c_weights: np.ndarray,     # (T,) float64
    max_sweeps: int,
    continuous_effort: bool,
    uniform_effort: bool,
    use_adjoint_q: bool,
    sync_full_cache: bool,
    use_turn_limit: bool,
    cos_min: float,
    coords: np.ndarray,        # (N, 2) float64
    agent_ids: np.ndarray,     # (M_act,) int32
    agent_types: np.ndarray,   # (K,) int32
    agent_Q: np.ndarray,       # (K,) int32
    agent_has_depot: np.ndarray,  # (K,) bool
    # Per-type stacked padded tables: (num_types, N, ...)
    acc_nbrs_all: np.ndarray,
    acc_deg_all: np.ndarray,
    rev_acc_nbrs_all: np.ndarray,
    rev_acc_deg_all: np.ndarray,
    vis_nbrs_all: np.ndarray,
    vis_w_all: np.ndarray,
    vis_deg_all: np.ndarray,
    # CSR M and M^T
    m_indptr: np.ndarray,
    m_indices: np.ndarray,
    m_data: np.ndarray,
    mt_indptr: np.ndarray,
    mt_indices: np.ndarray,
    mt_data: np.ndarray,
    # Mutable plan state
    paths: np.ndarray,         # (K, T) int32
    efforts_padded: np.ndarray,# (K, T, max_V_global) float64
    neg_log_S: np.ndarray,     # (T, N) float64
    S: np.ndarray,             # (T, N) float64
    b: np.ndarray,             # (T, N) float64
    q: np.ndarray,             # (T, N) float64
    cos_in: float,
) -> tuple:
    """Complete compiled FBA-BSRR window sweep returning (new_cos, total_moves)."""
    max_V_global = vis_nbrs_all.shape[2]
    max_A_global = acc_nbrs_all.shape[2]
    phi_buf = np.empty(max_V_global, dtype=np.float64)
    e_cand_buf = np.empty(max_V_global, dtype=np.float64)
    e_best_buf = np.empty(max_V_global, dtype=np.float64)
    cand_cells_buf = np.empty(max_A_global, dtype=np.int32)
    cand_cells_buf2 = np.empty(max_A_global, dtype=np.int32)

    n_act = agent_ids.shape[0]
    cos_val = cos_in
    total_moves = 0
    modified_any = False

    for _sweep in range(max_sweeps):
        fwd_moves = 0
        # Forward sweep: t_a -> t_b
        for t in range(t_a, t_b + 1):
            for ai in range(n_act):
                k = agent_ids[ai]
                at = agent_types[k]
                delta = optimize_single_agent_step_njit(
                    k, t, T, agent_Q[k], agent_has_depot[k],
                    continuous_effort, uniform_effort, use_adjoint_q,
                    use_turn_limit, cos_min, coords,
                    acc_nbrs_all[at], acc_deg_all[at],
                    rev_acc_nbrs_all[at], rev_acc_deg_all[at],
                    vis_nbrs_all[at], vis_w_all[at], vis_deg_all[at],
                    paths, efforts_padded[k],
                    neg_log_S[t], S[t], b[t], q[t],
                    phi_buf, e_cand_buf, e_best_buf, cand_cells_buf, cand_cells_buf2,
                )
                if delta > 0.0:
                    cos_val += delta
                    fwd_moves += 1
                    modified_any = True
            if t < t_b:
                csr_matvec_prod_into(m_indptr, m_indices, m_data, S[t], b[t], b[t + 1])

        # Backward sweep: t_b -> t_a
        # Keep symmetric backward sweep active even when use_adjoint_q=False so
        # ablations isolate backward adjoint q_t sensitivity cleanly.
        bwd_moves = 0
        for t in range(t_b, t_a - 1, -1):
            for ai in range(n_act):
                k = agent_ids[ai]
                at = agent_types[k]
                delta = optimize_single_agent_step_njit(
                    k, t, T, agent_Q[k], agent_has_depot[k],
                    continuous_effort, uniform_effort, use_adjoint_q,
                    use_turn_limit, cos_min, coords,
                    acc_nbrs_all[at], acc_deg_all[at],
                    rev_acc_nbrs_all[at], rev_acc_deg_all[at],
                    vis_nbrs_all[at], vis_w_all[at], vis_deg_all[at],
                    paths, efforts_padded[k],
                    neg_log_S[t], S[t], b[t], q[t],
                    phi_buf, e_cand_buf, e_best_buf, cand_cells_buf, cand_cells_buf2,
                )
                if delta > 0.0:
                    cos_val += delta
                    bwd_moves += 1
                    modified_any = True
            if use_adjoint_q and t > t_a:
                if discount == 1.0:
                    csr_matvec_prod_into(mt_indptr, mt_indices, mt_data, S[t], q[t], q[t - 1])
                else:
                    retreat_q_discounted_into(
                        mt_indptr, mt_indices, mt_data, S[t], q[t],
                        c_weights[t], c_weights[t - 1], q[t - 1],
                    )

        total_moves += fwd_moves + bwd_moves
        if fwd_moves == 0 and bwd_moves == 0:
            break

    if modified_any and sync_full_cache:
        for t in range(t_a, T - 1):
            csr_matvec_prod_into(m_indptr, m_indices, m_data, S[t], b[t], b[t + 1])
        if use_adjoint_q:
            for t in range(t_a, 0, -1):
                if discount == 1.0:
                    csr_matvec_prod_into(mt_indptr, mt_indices, mt_data, S[t], q[t], q[t - 1])
                else:
                    retreat_q_discounted_into(
                        mt_indptr, mt_indices, mt_data, S[t], q[t],
                        c_weights[t], c_weights[t - 1], q[t - 1],
                    )
        # Re-anchor exact COS directly from synced b/S
        N = b.shape[1]
        if discount == 1.0:
            rem = 0.0
            for r in range(N):
                rem += S[T - 1, r] * b[T - 1, r]
            cos_val = 1.0 - rem
        else:
            acc = 0.0
            for t in range(T):
                ct = c_weights[t]
                s_pos = 0.0
                for r in range(N):
                    s_pos += (1.0 - S[t, r]) * b[t, r]
                acc += ct * s_pos
            cos_val = acc

    return cos_val, total_moves


@njit(cache=True)
def score_fov_neighbors_njit(
    nbrs_a: np.ndarray,       # (deg_a,) int32
    valid: np.ndarray,        # (deg_a,) bool
    deg_a: int,
    Q_k: int,
    use_adjoint_q: bool,
    vis_nbrs: np.ndarray,     # (N, max_deg_V) int32
    vis_w: np.ndarray,        # (N, max_deg_V) float32
    vis_deg: np.ndarray,      # (N,) int32
    b_live: np.ndarray,       # (N,) float64
    q_next: np.ndarray,       # (N,) float64
    neg_log_next: np.ndarray, # (N,) float64
    eta_out: np.ndarray,      # (deg_a,) float64
) -> None:
    """Compiled Full-FoV Adjoint Lookahead Heuristic scoring across accessible neighbors."""
    for idx in range(deg_a):
        if not valid[idx]:
            eta_out[idx] = 0.0
            continue
        r = nbrs_a[idx]
        dv = vis_deg[r]
        if dv == 0:
            eta_out[idx] = 1e-8
            continue
        denom = float(dv) if dv < 4 else 4.0
        e_bar = float(Q_k) / denom
        if e_bar < 1.0:
            e_bar = 1.0
        acc = 0.0
        for j in range(dv):
            u = vis_nbrs[r, j]
            qv = q_next[u] if use_adjoint_q else 1.0
            phi_u = b_live[u] * qv * np.exp(-neg_log_next[u])
            acc += phi_u * (-np.expm1(-np.float64(vis_w[r, j]) * e_bar))
        eta_out[idx] = acc + 1e-10


@njit(cache=True)
def compute_edge_max_horizon_njit(
    E: int,
    acc_nbrs: np.ndarray,      # (N, max_deg_A) int32
    acc_deg: np.ndarray,       # (N,) int32
    acc_edge_id: np.ndarray,   # (N, max_deg_A) int32
    edge_src: np.ndarray,      # (E,) int32
    edge_dst: np.ndarray,      # (E,) int32
    edge_dist: np.ndarray,     # (E,) float32
    coords: np.ndarray,        # (N, 2) float64
    cos_min: float,
    min_step: float,
) -> np.ndarray:
    """Exact linear-time reverse Kahn longest-walk DP on kinematic line graph.

    For each non-stalling directed edge e = (u -> v), returns the maximum number
    of subsequent turn-feasible transitions possible after edge e (or 1e9 if a cycle
    is reachable). Self/short edges get -1.
    """
    non_self = np.zeros(E, dtype=np.uint8)
    out_deg = np.zeros(E, dtype=np.int32)
    in_counts = np.zeros(E, dtype=np.int32)
    d_max = np.full(E, 1000000000, dtype=np.int32)

    total_arcs = 0
    for e in range(E):
        u = edge_src[e]
        v = edge_dst[e]
        if u == v or np.float64(edge_dist[e]) < min_step:
            d_max[e] = -1
            continue
        vx1 = coords[v, 0] - coords[u, 0]
        vy1 = coords[v, 1] - coords[u, 1]
        n1 = np.hypot(vx1, vy1)
        if n1 <= 1e-9:
            d_max[e] = -1
            continue
        non_self[e] = 1
        deg_v = acc_deg[v]
        cnt = 0
        for j in range(deg_v):
            w = acc_nbrs[v, j]
            e_next = acc_edge_id[v, j]
            if w == v or e_next < 0 or np.float64(edge_dist[e_next]) < min_step:
                continue
            vx2 = coords[w, 0] - coords[v, 0]
            vy2 = coords[w, 1] - coords[v, 1]
            n2 = np.hypot(vx2, vy2)
            if n2 <= 1e-9:
                continue
            if ((vx1 * vx2 + vy1 * vy2) / (n1 * n2)) >= cos_min:
                cnt += 1
                in_counts[e_next] += 1
                total_arcs += 1
        out_deg[e] = cnt

    in_indptr = np.zeros(E + 1, dtype=np.int32)
    for e in range(E):
        in_indptr[e + 1] = in_indptr[e] + in_counts[e]
    cursor = in_indptr.copy()
    in_tail = np.empty(total_arcs if total_arcs > 0 else 1, dtype=np.int32)

    for e in range(E):
        if non_self[e] == 0:
            continue
        u = edge_src[e]
        v = edge_dst[e]
        vx1 = coords[v, 0] - coords[u, 0]
        vy1 = coords[v, 1] - coords[u, 1]
        n1 = np.hypot(vx1, vy1)
        deg_v = acc_deg[v]
        for j in range(deg_v):
            w = acc_nbrs[v, j]
            e_next = acc_edge_id[v, j]
            if w == v or e_next < 0 or np.float64(edge_dist[e_next]) < min_step:
                continue
            vx2 = coords[w, 0] - coords[v, 0]
            vy2 = coords[w, 1] - coords[v, 1]
            n2 = np.hypot(vx2, vy2)
            if n2 <= 1e-9:
                continue
            if ((vx1 * vx2 + vy1 * vy2) / (n1 * n2)) >= cos_min:
                pos = cursor[e_next]
                in_tail[pos] = e
                cursor[e_next] = pos + 1

    rem_out = out_deg.copy()
    cur_best = np.zeros(E, dtype=np.int32)
    queue = np.empty(E, dtype=np.int32)
    q_head = 0
    q_tail = 0
    for e in range(E):
        if non_self[e] == 1 and rem_out[e] == 0:
            d_max[e] = 0
            queue[q_tail] = e
            q_tail += 1

    while q_head < q_tail:
        e_child = queue[q_head]
        q_head += 1
        val = 1 + d_max[e_child]
        s_idx = in_indptr[e_child]
        e_idx = in_indptr[e_child + 1]
        for p in range(s_idx, e_idx):
            e_par = in_tail[p]
            if val > cur_best[e_par]:
                cur_best[e_par] = val
            rem_out[e_par] -= 1
            if rem_out[e_par] == 0:
                d_max[e_par] = cur_best[e_par]
                queue[q_tail] = e_par
                q_tail += 1

    return d_max


@njit(cache=True)
def precompute_agent_step_rewards_njit(
    T: int,
    N: int,
    Q_k: int,
    continuous_effort: bool,
    c_weights: np.ndarray,   # (T,) float64
    b_mk: np.ndarray,        # (T, N) float64
    q_mk: np.ndarray,        # (T, N) float64
    S_mk: np.ndarray,        # (T, N) float64
    vis_nbrs: np.ndarray,    # (N, max_deg_V) int32
    vis_w: np.ndarray,       # (N, max_deg_V) float32
    vis_deg: np.ndarray,     # (N,) int32
) -> np.ndarray:
    """Precompute exact single-step linearized FAB lookahead reward R_{k,t}(u) for all (t, u)."""
    rew = np.zeros((T, N), dtype=np.float64)
    max_V = vis_nbrs.shape[1]
    phi_buf = np.empty(max_V, dtype=np.float64)
    e_buf = np.empty(max_V, dtype=np.float64)
    phi_row = np.empty(N, dtype=np.float64)

    for t in range(T):
        for r in range(N):
            phi_row[r] = b_mk[t, r] * q_mk[t, r] * S_mk[t, r]
        for u in range(N):
            dv = vis_deg[u]
            if dv == 0:
                continue
            for j in range(dv):
                phi_buf[j] = phi_row[vis_nbrs[u, j]]
            if continuous_effort:
                g = optimal_effort_continuous_njit(phi_buf, vis_w[u], dv, float(Q_k), e_buf)
            else:
                g = optimal_effort_discrete_njit(phi_buf, vis_w[u], dv, Q_k, e_buf)
            rew[t, u] = g
    return rew


@njit(cache=True)
def solve_node_dp_njit(
    T: int,
    N: int,
    start_cell: int,
    has_depot: bool,
    depot_cell: int,
    rew: np.ndarray,       # (T, N) float64
    acc_nbrs: np.ndarray,  # (N, max_deg_A) int32
    acc_deg: np.ndarray,   # (N,) int32
) -> np.ndarray:
    """Finite-horizon Bellman/Viterbi DP over cell nodes when max_turn_deg is None."""
    path_out = np.empty(T, dtype=np.int32)
    path_out[0] = start_cell
    if T <= 1:
        return path_out

    dp_cur = np.full(N, -1e30, dtype=np.float64)
    dp_nxt = np.full(N, -1e30, dtype=np.float64)
    parent = np.full((T, N), -1, dtype=np.int32)
    dp_cur[start_cell] = rew[0, start_cell]

    for t in range(1, T):
        for r in range(N):
            dp_nxt[r] = -1e30
        for u in range(N):
            val_u = dp_cur[u]
            if val_u < -1e29:
                continue
            du = acc_deg[u]
            for j in range(du):
                v = acc_nbrs[u, j]
                cand = val_u + rew[t, v]
                if cand > dp_nxt[v]:
                    dp_nxt[v] = cand
                    parent[t, v] = u
        for r in range(N):
            dp_cur[r] = dp_nxt[r]

    if has_depot:
        cur = depot_cell
    else:
        best_v = 0
        best_val = -1e30
        for r in range(N):
            if dp_cur[r] > best_val:
                best_val = dp_cur[r]
                best_v = r
        cur = best_v

    for t in range(T - 1, 0, -1):
        path_out[t] = cur
        p = parent[t, cur]
        cur = p if p >= 0 else start_cell
    path_out[0] = start_cell
    return path_out


@njit(cache=True)
def solve_turn_dp_njit(
    T: int,
    E: int,
    start_cell: int,
    has_depot: bool,
    depot_cell: int,
    cos_min: float,
    min_step: float,
    coords: np.ndarray,        # (N, 2) float64
    rew: np.ndarray,           # (T, N) float64
    acc_nbrs: np.ndarray,      # (N, max_deg_A) int32
    acc_deg: np.ndarray,       # (N,) int32
    acc_edge_id: np.ndarray,   # (N, max_deg_A) int32
    edge_src: np.ndarray,      # (E,) int32
    edge_dst: np.ndarray,      # (E,) int32
    edge_dist: np.ndarray,     # (E,) float32
    d_max: np.ndarray,         # (E,) int32
) -> np.ndarray:
    """Exact turn-constrained & d_max-surviving edge-state Bellman DP over horizon T."""
    path_out = np.full(T, -1, dtype=np.int32)
    path_out[0] = start_cell
    if T <= 1:
        return path_out

    dp_cur = np.full(E, -1e30, dtype=np.float64)
    dp_nxt = np.full(E, -1e30, dtype=np.float64)
    parent_e = np.full((T, E), -1, dtype=np.int32)
    active = np.empty(E, dtype=np.int32)
    nxt_active = np.empty(E, dtype=np.int32)
    seen_nxt = np.zeros(E, dtype=np.uint8)

    n_act = 0
    rem1 = (T - 1) - 1
    deg0 = acc_deg[start_cell]
    for j in range(deg0):
        v = acc_nbrs[start_cell, j]
        e = acc_edge_id[start_cell, j]
        if e < 0 or v == start_cell or np.float64(edge_dist[e]) < min_step or d_max[e] < rem1:
            continue
        dp_cur[e] = rew[0, start_cell] + rew[1, v]
        active[n_act] = e
        n_act += 1

    if n_act == 0:
        return path_out

    for t in range(2, T):
        rem_after = (T - 1) - t
        n_nxt = 0
        for ia in range(n_act):
            e = active[ia]
            val_e = dp_cur[e]
            u = edge_src[e]
            v = edge_dst[e]
            vx1 = coords[v, 0] - coords[u, 0]
            vy1 = coords[v, 1] - coords[u, 1]
            n1 = np.hypot(vx1, vy1)
            dv = acc_deg[v]
            for j in range(dv):
                w = acc_nbrs[v, j]
                e2 = acc_edge_id[v, j]
                if e2 < 0 or w == v or np.float64(edge_dist[e2]) < min_step or d_max[e2] < rem_after:
                    continue
                vx2 = coords[w, 0] - coords[v, 0]
                vy2 = coords[w, 1] - coords[v, 1]
                n2 = np.hypot(vx2, vy2)
                if n2 <= 1e-9:
                    continue
                if ((vx1 * vx2 + vy1 * vy2) / (n1 * n2)) < cos_min:
                    continue
                cand = val_e + rew[t, w]
                if seen_nxt[e2] == 0:
                    seen_nxt[e2] = 1
                    dp_nxt[e2] = cand
                    parent_e[t, e2] = e
                    nxt_active[n_nxt] = e2
                    n_nxt += 1
                elif cand > dp_nxt[e2]:
                    dp_nxt[e2] = cand
                    parent_e[t, e2] = e

        if n_nxt == 0:
            return path_out
        for ia in range(n_act):
            dp_cur[active[ia]] = -1e30
        for ia in range(n_nxt):
            e2 = nxt_active[ia]
            dp_cur[e2] = dp_nxt[e2]
            seen_nxt[e2] = 0
            active[ia] = e2
        n_act = n_nxt

    best_e = -1
    best_val = -1e30
    for ia in range(n_act):
        e = active[ia]
        if has_depot and edge_dst[e] != depot_cell:
            continue
        if dp_cur[e] > best_val:
            best_val = dp_cur[e]
            best_e = e
    if best_e < 0:
        return path_out

    cur_e = best_e
    for t in range(T - 1, 0, -1):
        path_out[t] = edge_dst[cur_e]
        cur_e = parent_e[t, cur_e]
        if t > 1 and cur_e < 0:
            path_out[1] = -1
            return path_out
    path_out[0] = start_cell
    return path_out


@njit(cache=True)
def precompute_agent_step_rewards_fast_njit(
    T: int,
    N: int,
    Q_k: int,
    continuous_effort: bool,
    c_weights: np.ndarray,
    b_mk: np.ndarray,
    q_mk: np.ndarray,
    S_mk: np.ndarray,
    vis_nbrs: np.ndarray,
    vis_w: np.ndarray,
    vis_deg: np.ndarray,
    decay_w: np.ndarray,
    one_m_decay_w: np.ndarray,
) -> np.ndarray:
    """Zero-allocation compiled FAB lookahead reward table R_{k,t}(u) using precomputed vis decays."""
    rew = np.zeros((T, N), dtype=np.float64)
    max_V = vis_nbrs.shape[1]
    phi_row = np.empty(N, dtype=np.float64)
    rem_phi = np.empty(max_V, dtype=np.float64)
    marg = np.empty(max_V, dtype=np.float64)
    d_buf = np.empty(max_V, dtype=np.float64)
    omd_buf = np.empty(max_V, dtype=np.float64)
    phi_buf = np.empty(max_V, dtype=np.float64)
    e_buf = np.empty(max_V, dtype=np.float64)

    for t in range(T):
        for r in range(N):
            phi_row[r] = b_mk[t, r] * q_mk[t, r] * S_mk[t, r]
        for u in range(N):
            dv = vis_deg[u]
            if dv == 0:
                continue
            if continuous_effort:
                max_p = 0.0
                for j in range(dv):
                    pj = phi_row[vis_nbrs[u, j]]
                    phi_buf[j] = pj
                    if pj > max_p:
                        max_p = pj
                if max_p <= 1e-18:
                    continue
                rew[t, u] = optimal_effort_continuous_njit(phi_buf, vis_w[u], dv, float(Q_k), e_buf)
            else:
                max_m = 0.0
                for j in range(dv):
                    pj = phi_row[vis_nbrs[u, j]]
                    omdj = one_m_decay_w[u, j]
                    mj = pj * omdj
                    rem_phi[j] = pj
                    marg[j] = mj
                    d_buf[j] = decay_w[u, j]
                    omd_buf[j] = omdj
                    if mj > max_m:
                        max_m = mj
                if max_m <= 1e-18:
                    continue
                total_gain = 0.0
                for _ in range(Q_k):
                    best_j = 0
                    best_m = marg[0]
                    for j in range(1, dv):
                        if marg[j] > best_m:
                            best_m = marg[j]
                            best_j = j
                    if best_m <= 0.0:
                        break
                    total_gain += best_m
                    rp = rem_phi[best_j] * d_buf[best_j]
                    rem_phi[best_j] = rp
                    marg[best_j] = rp * omd_buf[best_j]
                rew[t, u] = total_gain
    return rew


@njit(cache=True)
def build_turn_succ_njit(
    E: int,
    max_d: int,
    acc_nbrs: np.ndarray,
    acc_deg: np.ndarray,
    acc_edge_id: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_dist: np.ndarray,
    coords: np.ndarray,
    cos_min: float,
    min_step: float,
    d_max: np.ndarray,
) -> tuple:
    """Compile turn-feasible outgoing directed edge adjacency list per directed edge e."""
    turn_succ = np.full((E, max_d), -1, dtype=np.int32)
    turn_deg = np.zeros(E, dtype=np.int32)
    for e in range(E):
        if edge_src[e] == edge_dst[e] or np.float64(edge_dist[e]) < min_step or d_max[e] < 0:
            continue
        u = edge_src[e]
        v = edge_dst[e]
        vx1 = coords[v, 0] - coords[u, 0]
        vy1 = coords[v, 1] - coords[u, 1]
        n1 = np.hypot(vx1, vy1)
        if n1 <= 1e-9:
            continue
        cnt = 0
        dv = acc_deg[v]
        for j in range(dv):
            w = acc_nbrs[v, j]
            en = acc_edge_id[v, j]
            if w == v or en < 0 or np.float64(edge_dist[en]) < min_step or d_max[en] < 0:
                continue
            vx2 = coords[w, 0] - coords[v, 0]
            vy2 = coords[w, 1] - coords[v, 1]
            n2 = np.hypot(vx2, vy2)
            if n2 > 1e-9 and ((vx1 * vx2 + vy1 * vy2) / (n1 * n2)) >= cos_min:
                turn_succ[e, cnt] = en
                cnt += 1
        turn_deg[e] = cnt
    return turn_succ, turn_deg


@njit(cache=True)
def solve_turn_dp_active_njit(
    T: int,
    E: int,
    start_cell: int,
    has_depot: bool,
    depot_cell: int,
    min_step: float,
    rew: np.ndarray,
    acc_nbrs: np.ndarray,
    acc_deg: np.ndarray,
    acc_edge_id: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_dist: np.ndarray,
    d_max: np.ndarray,
    turn_succ: np.ndarray,
    turn_deg: np.ndarray,
    edge_bias_epoch: np.ndarray,
    num_epochs: int,
    use_bias: bool,
) -> np.ndarray:
    """Fast turn- and d_max-constrained active-frontier Bellman DP using precomputed turn_succ."""
    path_out = np.full(T, -1, dtype=np.int32)
    path_out[0] = start_cell
    if T <= 1:
        return path_out

    dp_cur = np.full(E, -1e30, dtype=np.float64)
    dp_nxt = np.full(E, -1e30, dtype=np.float64)
    parent_e = np.full((T, E), -1, dtype=np.int32)
    active = np.empty(E, dtype=np.int32)
    nxt_active = np.empty(E, dtype=np.int32)
    seen_nxt = np.zeros(E, dtype=np.uint8)
    denom_t = max(T - 1, 1)

    n_act = 0
    rem1 = (T - 1) - 1
    deg0 = acc_deg[start_cell]
    for j in range(deg0):
        v = acc_nbrs[start_cell, j]
        e = acc_edge_id[start_cell, j]
        if e < 0 or v == start_cell or np.float64(edge_dist[e]) < min_step or d_max[e] < rem1:
            continue
        b0 = edge_bias_epoch[0, e] if use_bias else 0.0
        dp_cur[e] = rew[0, start_cell] + rew[1, v] + b0
        active[n_act] = e
        n_act += 1
    if n_act == 0:
        return path_out

    for t in range(2, T):
        rem_after = (T - 1) - t
        ep = min(num_epochs - 1, ((t - 1) * num_epochs) // denom_t) if use_bias else 0
        n_nxt = 0
        for ia in range(n_act):
            e = active[ia]
            val_e = dp_cur[e]
            td = turn_deg[e]
            for m in range(td):
                e2 = turn_succ[e, m]
                if d_max[e2] < rem_after:
                    continue
                cand = val_e + rew[t, edge_dst[e2]] + (edge_bias_epoch[ep, e2] if use_bias else 0.0)
                if seen_nxt[e2] == 0:
                    seen_nxt[e2] = 1
                    dp_nxt[e2] = cand
                    parent_e[t, e2] = e
                    nxt_active[n_nxt] = e2
                    n_nxt += 1
                elif cand > dp_nxt[e2]:
                    dp_nxt[e2] = cand
                    parent_e[t, e2] = e
        if n_nxt == 0:
            return path_out
        for ia in range(n_act):
            dp_cur[active[ia]] = -1e30
        for ia in range(n_nxt):
            e2 = nxt_active[ia]
            dp_cur[e2] = dp_nxt[e2]
            seen_nxt[e2] = 0
            active[ia] = e2
        n_act = n_nxt

    best_e = -1
    best_val = -1e30
    for ia in range(n_act):
        e = active[ia]
        if has_depot and edge_dst[e] != depot_cell:
            continue
        if dp_cur[e] > best_val:
            best_val = dp_cur[e]
            best_e = e
    if best_e < 0:
        return path_out

    cur_e = best_e
    for t in range(T - 1, 0, -1):
        path_out[t] = edge_dst[cur_e]
        cur_e = parent_e[t, cur_e]
        if t > 1 and cur_e < 0:
            path_out[1] = -1
            return path_out
    path_out[0] = start_cell
    return path_out


@njit(cache=True)
def solve_node_dp_weighted_njit(
    T: int,
    N: int,
    start_cell: int,
    has_depot: bool,
    depot_cell: int,
    rew: np.ndarray,
    acc_nbrs: np.ndarray,
    acc_deg: np.ndarray,
    acc_edge_id: np.ndarray,
    edge_bias_epoch: np.ndarray,
    num_epochs: int,
    use_bias: bool,
) -> np.ndarray:
    """Finite-horizon Bellman DP over cell nodes with optional epoch-indexed edge biases."""
    path_out = np.empty(T, dtype=np.int32)
    path_out[0] = start_cell
    if T <= 1:
        return path_out

    dp_cur = np.full(N, -1e30, dtype=np.float64)
    dp_nxt = np.full(N, -1e30, dtype=np.float64)
    parent = np.full((T, N), -1, dtype=np.int32)
    dp_cur[start_cell] = rew[0, start_cell]
    denom_t = max(T - 1, 1)

    for t in range(1, T):
        ep = min(num_epochs - 1, ((t - 1) * num_epochs) // denom_t) if use_bias else 0
        for r in range(N):
            dp_nxt[r] = -1e30
        for u in range(N):
            val_u = dp_cur[u]
            if val_u < -1e29:
                continue
            du = acc_deg[u]
            for j in range(du):
                v = acc_nbrs[u, j]
                eid = acc_edge_id[u, j]
                b = edge_bias_epoch[ep, eid] if (use_bias and eid >= 0) else 0.0
                cand = val_u + rew[t, v] + b
                if cand > dp_nxt[v]:
                    dp_nxt[v] = cand
                    parent[t, v] = u
        for r in range(N):
            dp_cur[r] = dp_nxt[r]

    if has_depot:
        cur = depot_cell
    else:
        best_v = 0
        best_val = -1e30
        for r in range(N):
            if dp_cur[r] > best_val:
                best_val = dp_cur[r]
                best_v = r
        cur = best_v

    for t in range(T - 1, 0, -1):
        path_out[t] = cur
        p = parent[t, cur]
        cur = p if p >= 0 else start_cell
    path_out[0] = start_cell
    return path_out


@njit(cache=True)
def retreat_window_q_njit(
    t_a: int,
    t_b: int,
    discount: float,
    c_weights: np.ndarray,
    mt_indptr: np.ndarray,
    mt_indices: np.ndarray,
    mt_data: np.ndarray,
    S: np.ndarray,
    q: np.ndarray,
) -> None:
    """Retreat exact backward adjoint q[t_b-1 .. t_a] from invariant q[t_b]."""
    for t in range(t_b, t_a, -1):
        if discount == 1.0:
            csr_matvec_prod_into(mt_indptr, mt_indices, mt_data, S[t], q[t], q[t - 1])
        else:
            retreat_q_discounted_into(
                mt_indptr, mt_indices, mt_data,
                S[t], q[t], c_weights[t], c_weights[t - 1], q[t - 1],
            )


@njit(cache=True)
def eval_window_exact_cos_njit(
    t_a: int,
    t_b: int,
    discount: float,
    c_weights: np.ndarray,
    prefix_cos_ta: float,
    m_indptr: np.ndarray,
    m_indices: np.ndarray,
    m_data: np.ndarray,
    S: np.ndarray,
    b: np.ndarray,
    q: np.ndarray,
) -> float:
    """Sync b[t_a..t_b] forward and evaluate exact global horizon-T COS using invariant q[t_b]."""
    N = b.shape[1]
    for t in range(t_a, t_b):
        csr_matvec_prod_into(m_indptr, m_indices, m_data, S[t], b[t], b[t + 1])

    if discount == 1.0:
        surv = 0.0
        for r in range(N):
            surv += S[t_b, r] * b[t_b, r] * q[t_b, r]
        return 1.0 - surv

    acc = prefix_cos_ta
    for t in range(t_a, t_b + 1):
        ct = c_weights[t]
        step_sum = 0.0
        for r in range(N):
            step_sum += (1.0 - S[t, r]) * b[t, r]
        acc += ct * step_sum
    ct_b = c_weights[t_b]
    fut_acc = 0.0
    for r in range(N):
        fut_acc += S[t_b, r] * b[t_b, r] * (ct_b - q[t_b, r])
    return acc + fut_acc


@njit(cache=True)
def sync_full_cache_from_window_njit(
    t_a: int,
    t_b: int,
    T: int,
    discount: float,
    c_weights: np.ndarray,
    use_adjoint_q: bool,
    m_indptr: np.ndarray,
    m_indices: np.ndarray,
    m_data: np.ndarray,
    mt_indptr: np.ndarray,
    mt_indices: np.ndarray,
    mt_data: np.ndarray,
    S: np.ndarray,
    b: np.ndarray,
    q: np.ndarray,
    prefix_cos: np.ndarray,
) -> float:
    """Sync b[t_a..T-1], q[t_b..0], and prefix_cos[t_a+1..T] after accepting window [t_a, t_b]."""
    N = b.shape[1]
    for t in range(t_a, T - 1):
        csr_matvec_prod_into(m_indptr, m_indices, m_data, S[t], b[t], b[t + 1])

    if use_adjoint_q:
        for t in range(t_b, 0, -1):
            if discount == 1.0:
                csr_matvec_prod_into(mt_indptr, mt_indices, mt_data, S[t], q[t], q[t - 1])
            else:
                retreat_q_discounted_into(
                    mt_indptr, mt_indices, mt_data,
                    S[t], q[t], c_weights[t], c_weights[t - 1], q[t - 1],
                )

    prefix_cos[0] = 0.0
    for t in range(t_a, T):
        ct = c_weights[t]
        step_sum = 0.0
        for r in range(N):
            step_sum += (1.0 - S[t, r]) * b[t, r]
        prefix_cos[t + 1] = prefix_cos[t] + ct * step_sum

    if discount == 1.0:
        rem = 0.0
        for r in range(N):
            rem += S[T - 1, r] * b[T - 1, r]
        return 1.0 - rem
    return prefix_cos[T]


@njit(cache=True)
def bounded_bfs_dist_njit(
    rev_acc_nbrs: np.ndarray,  # (N, max_deg_R) int32
    rev_acc_deg: np.ndarray,   # (N,) int32
    target_cell: int,
    max_hops: int,
) -> np.ndarray:
    """Fast Numba bounded BFS returning int32 hop distances <= max_hops (else 1e9)."""
    N = rev_acc_deg.shape[0]
    dist = np.full(N, 1000000000, dtype=np.int32)
    queue = np.empty(N, dtype=np.int32)
    head = 0
    tail = 0
    dist[target_cell] = 0
    queue[tail] = target_cell
    tail += 1
    while head < tail:
        u = queue[head]
        head += 1
        du = dist[u]
        if du >= max_hops:
            continue
        deg = rev_acc_deg[u]
        for j in range(deg):
            v = rev_acc_nbrs[u, j]
            if dist[v] == 1000000000:
                dist[v] = du + 1
                queue[tail] = v
                tail += 1
    return dist


@njit(cache=True)
def _find_edge_id_njit(acc_nbrs: np.ndarray, acc_deg: np.ndarray, acc_edge_id: np.ndarray, u: int, v: int) -> int:
    du = acc_deg[u]
    for j in range(du):
        if acc_nbrs[u, j] == v:
            return acc_edge_id[u, j]
    return -1


@njit(cache=True)
def _turn_ok_coords_njit(coords: np.ndarray, a: int, b: int, c: int, cos_min: float) -> bool:
    if b == a or c == b:
        return False
    v1x = coords[b, 0] - coords[a, 0]
    v1y = coords[b, 1] - coords[a, 1]
    v2x = coords[c, 0] - coords[b, 0]
    v2y = coords[c, 1] - coords[b, 1]
    n1 = np.hypot(v1x, v1y)
    n2 = np.hypot(v2x, v2y)
    if n1 <= 1e-9 or n2 <= 1e-9:
        return False
    return ((v1x * v2x + v1y * v2y) / (n1 * n2)) >= cos_min


@njit(cache=True)
def bounded_turn_reach_njit(
    E: int,
    max_hops: int,
    anchor: int,
    post_anchor: int,
    cos_min: float,
    coords: np.ndarray,        # (N, 2) float64
    dist_arr: np.ndarray,      # (N,) int32
    acc_nbrs: np.ndarray,      # (N, max_deg_A) int32
    acc_deg: np.ndarray,       # (N,) int32
    acc_edge_id: np.ndarray,   # (N, max_deg_A) int32
    rev_acc_nbrs: np.ndarray,  # (N, max_deg_R) int32
    rev_acc_deg: np.ndarray,   # (N,) int32
    edge_src: np.ndarray,      # (E,) int32
    edge_dst: np.ndarray,      # (E,) int32
) -> np.ndarray:
    """Fast Numba exact equivalent of `_bounded_turn_reachable`, returning uint8 (max_hops, E)."""
    reach = np.zeros((max(1, max_hops), E), dtype=np.uint8)
    if max_hops <= 0:
        return reach
    front = np.empty(E, dtype=np.int32)
    next_front = np.empty(E, dtype=np.int32)
    f_len = 0

    deg_a = rev_acc_deg[anchor]
    for j in range(deg_a):
        u = rev_acc_nbrs[anchor, j]
        if u == anchor:
            continue
        if post_anchor < 0 or _turn_ok_coords_njit(coords, u, anchor, post_anchor, cos_min):
            eid = _find_edge_id_njit(acc_nbrs, acc_deg, acc_edge_id, u, anchor)
            if eid >= 0 and reach[0, eid] == 0:
                reach[0, eid] = 1
                front[f_len] = eid
                f_len += 1

    for rem in range(1, max_hops):
        nf_len = 0
        for idx in range(f_len):
            e_next = front[idx]
            v = edge_src[e_next]
            w = edge_dst[e_next]
            deg_v = rev_acc_deg[v]
            for j in range(deg_v):
                u = rev_acc_nbrs[v, j]
                if dist_arr[u] > rem + 1:
                    continue
                if _turn_ok_coords_njit(coords, u, v, w, cos_min):
                    eid_uv = _find_edge_id_njit(acc_nbrs, acc_deg, acc_edge_id, u, v)
                    if eid_uv >= 0 and reach[rem, eid_uv] == 0:
                        reach[rem, eid_uv] = 1
                        next_front[nf_len] = eid_uv
                        nf_len += 1
        f_len = nf_len
        for idx in range(f_len):
            front[idx] = next_front[idx]
    return reach
