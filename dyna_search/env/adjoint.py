"""Exact Forward-Backward Adjoint Engine for Multi-Agent Dynamic Target Search.

Implements:
  - O(T * N) sparse forward belief propagation (b_t) and backward adjoint
    escape-probability propagation (q_t), supporting both undiscounted COS
    (discount == 1.0) and time-discounted MTTD-aware COS (discount in (0, 1]).
  - Theorem 1: Exact O(|V_k|) global horizon-T single-step sensitivity ΔCOS.
  - Corollary 1: Exact global horizon-T optimal scan effort allocation via
    Adjoint-Weighted Discrete Greedy and Closed-Form KKT Water-Filling.
  - Batched GPU-accelerated sparse propagation for high-throughput ACO & PPO.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch

from .instance import SparseSearchInstance


def compute_survival_factors(
    inst: SparseSearchInstance,
    paths: np.ndarray,
    efforts: List[np.ndarray],
    exclude_agent: Optional[int] = None,
) -> np.ndarray:
    """Compute cell survival (non-detection) factors S_t(r) in (0, 1], shape (T, N).

    Parameters
    ----------
    inst : SparseSearchInstance
    paths : np.ndarray, shape (K, T), int
        paths[k, t] is the cell index occupied by agent k at time t (or -1 if inactive).
    efforts : list of K arrays, each shape (T, max_deg_V_k), float
        efforts[k][t, slot] is scan effort allocated by agent k to its visible neighbor slot.
    exclude_agent : int or None
        If provided, computes S_{-k, t}(r) excluding agent `exclude_agent`.
    """
    K, T = paths.shape
    N = inst.num_cells
    neg_log_S = np.zeros((T, N), dtype=np.float64)

    for k in range(K):
        if exclude_agent is not None and k == exclude_agent:
            continue
        tbl = inst.agent_tables(k)
        ek = efforts[k]
        pk = paths[k]
        for t in range(T):
            s = int(pk[t])
            if s < 0:
                continue
            deg = int(tbl.vis_deg[s])
            if deg == 0:
                continue
            nbrs = tbl.vis_nbrs[s, :deg]
            w = tbl.vis_w[s, :deg]
            e = ek[t, :deg]
            np.add.at(neg_log_S[t], nbrs, w * e)

    return np.exp(-neg_log_S)


def forward_belief(
    inst: SparseSearchInstance, S: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """O(T * N) sparse forward belief propagation.

    Returns
    -------
    b : (T, N) float64 — pre-search belief POC_t at each step t
    b_plus : (T, N) float64 — post-search unnormalized belief POC_t^+ = S_t * b_t
    """
    T, N = S.shape
    b = np.empty((T, N), dtype=np.float64)
    b_plus = np.empty((T, N), dtype=np.float64)
    b[0] = inst.poc0
    M = inst.M_csr
    for t in range(T):
        bp = S[t] * b[t]
        b_plus[t] = bp
        if t + 1 < T:
            b[t + 1] = M.dot(bp)
    return b, b_plus


def backward_adjoint(inst: SparseSearchInstance, S: np.ndarray) -> np.ndarray:
    """O(T * N) sparse backward adjoint escape-probability recursion.

    For discount == 1.0:
        q_{T-1} = 1,   q_{t-1} = M^T (S_t * q_t)
    For general discount in (0, 1] with step weights c_t = discount^t:
        g_{T-1} = 0,   q_t = c_t - g_t > 0,
        g_{t-1} = M^T (c_t (1 - S_t) + S_t * g_t)
    Notice that for c_t == 1 and column-stochastic M (M^T 1 = 1), both are identical.

    Returns
    -------
    q : (T, N) float64 — exact marginal value of capturing a unit mass at (t, r)
    """
    T, N = S.shape
    q = np.empty((T, N), dtype=np.float64)
    MT = inst.MT_csr

    if inst.discount == 1.0:
        q[T - 1] = 1.0
        for t in range(T - 1, 0, -1):
            q[t - 1] = MT.dot(S[t] * q[t])
    else:
        c = inst.step_weights()
        g = np.zeros(N, dtype=np.float64)
        for t in range(T - 1, -1, -1):
            q[t] = c[t] - g
            if t > 0:
                u = c[t] * (1.0 - S[t]) + S[t] * g
                g = MT.dot(u)
    return q


def evaluate_cos(
    inst: SparseSearchInstance,
    paths: np.ndarray,
    efforts: List[np.ndarray],
    S: Optional[np.ndarray] = None,
) -> float:
    """Compute exact global (optionally discounted) Cumulative Probability of Success (COS)."""
    if S is None:
        S = compute_survival_factors(inst, paths, efforts)
    b, b_plus = forward_belief(inst, S)
    if inst.discount == 1.0:
        return float(1.0 - b_plus[-1].sum())
    c = inst.step_weights()
    step_pos = ((1.0 - S) * b).sum(axis=1)
    return float(np.dot(c, step_pos))


def single_step_lookahead_gain(
    phi_minus_k: np.ndarray,
    vis_nbrs: np.ndarray,
    vis_w: np.ndarray,
    effort: np.ndarray,
) -> float:
    """Compute G_{k,t}(p, e) = sum_{r in V_k(p)} phi_{-k}(r) * (1 - exp(-W(p, r) * e(r))) in O(|V_k|)."""
    if len(vis_nbrs) == 0:
        return 0.0
    phi_v = phi_minus_k[vis_nbrs]
    return float(np.dot(phi_v, 1.0 - np.exp(-vis_w * effort)))


def exact_single_step_delta_cos(
    b_t: np.ndarray,
    q_t: np.ndarray,
    S_minus_k_t: np.ndarray,
    old_vis_nbrs: np.ndarray,
    old_vis_w: np.ndarray,
    old_e: np.ndarray,
    new_vis_nbrs: np.ndarray,
    new_vis_w: np.ndarray,
    new_e: np.ndarray,
) -> float:
    """Theorem 1: Exact global horizon-T ΔCOS of changing agent k at single step t in O(|V_k|).

    Uses the exact separable identity:
      ΔCOS = G(p_new, e_new) - G(p_old, e_old)
    where phi_{-k}(r) = b_t(r) * q_t(r) * S_{-k, t}(r).
    """
    phi_minus_k = b_t * q_t * S_minus_k_t
    new_gain = single_step_lookahead_gain(phi_minus_k, new_vis_nbrs, new_vis_w, new_e)
    old_gain = single_step_lookahead_gain(phi_minus_k, old_vis_nbrs, old_vis_w, old_e)
    return new_gain - old_gain


def uniform_effort_discrete(
    phi_vis: np.ndarray, w_vis: np.ndarray, budget_Q: int
) -> Tuple[np.ndarray, float]:
    """Ablation baseline: round-robin uniform effort across visible cells (no Corollary 1)."""
    deg = len(phi_vis)
    e = np.zeros(deg, dtype=np.float64)
    if deg == 0 or budget_Q <= 0:
        return e, 0.0
    rem = int(budget_Q)
    idx = 0
    guard = 0
    while rem > 0 and guard < budget_Q * (deg + 1):
        if w_vis[idx] > 0.0:
            e[idx] += 1.0
            rem -= 1
        idx = (idx + 1) % deg
        guard += 1
    w64 = np.asarray(w_vis, dtype=np.float64)
    gain = float(np.dot(phi_vis, -np.expm1(-w64 * e)))
    return e, gain


def optimal_effort_discrete(
    phi_vis: np.ndarray, w_vis: np.ndarray, budget_Q: int
) -> Tuple[np.ndarray, float]:
    """Corollary 1 (Discrete): Exact global horizon-T optimal integer effort allocation.

    Solves:
        max_{e in Z>=0, sum e <= Q} sum_i phi_vis[i] * (1 - exp(-w_vis[i] * e[i]))
    Because each term is strictly concave in e[i], greedy marginal-gain allocation
    over Q discrete units is provably globally optimal.

    Returns
    -------
    e : (deg,) float64 integer-valued allocation
    gain : float — exact lookahead gain G_{k,t}(p, e)
    """
    deg = len(phi_vis)
    e = np.zeros(deg, dtype=np.float64)
    if deg == 0 or budget_Q <= 0:
        return e, 0.0

    w64 = np.asarray(w_vis, dtype=np.float64)
    decay = np.exp(-w64)
    # Initial marginal gain of allocating 1 unit to each cell: phi * (1 - exp(-w))
    rem_phi = phi_vis.astype(np.float64, copy=True)
    one_minus_decay = -np.expm1(-w64)
    marg = rem_phi * one_minus_decay

    total_gain = 0.0
    for _ in range(budget_Q):
        idx = int(np.argmax(marg))
        best_m = marg[idx]
        if best_m <= 0.0:
            break
        e[idx] += 1.0
        total_gain += best_m
        rem_phi[idx] *= decay[idx]
        marg[idx] = rem_phi[idx] * one_minus_decay[idx]
    return e, float(total_gain)


def optimal_effort_continuous(
    phi_vis: np.ndarray, w_vis: np.ndarray, budget_Q: float
) -> Tuple[np.ndarray, float]:
    """Corollary 1 (Continuous): Exact closed-form KKT Adjoint-Weighted Water-Filling.

    Solves:
        max_{e >= 0, sum e <= Q} sum_i phi_vis[i] * (1 - exp(-w_vis[i] * e[i]))
    Exact O(|V| log |V|) closed-form KKT solution (zero iterative root-finding error):
        e_i*(mu) = max(0, (1 / w_i) * ln(phi_i * w_i / mu)).
    """
    deg = len(phi_vis)
    e = np.zeros(deg, dtype=np.float64)
    if deg == 0 or budget_Q <= 0.0:
        return e, 0.0

    w64 = np.asarray(w_vis, dtype=np.float64)
    a = phi_vis * w64
    pos_mask = (a > 0.0) & (w64 > 0.0)
    if not np.any(pos_mask):
        return e, 0.0

    pos_idx = np.nonzero(pos_mask)[0]
    a_pos = a[pos_idx]
    w_pos = w64[pos_idx]
    order = np.argsort(-a_pos)  # descending a_i = phi_i * w_i
    a_sorted = a_pos[order]
    w_sorted = w_pos[order]
    inv_w = 1.0 / w_sorted
    ln_a = np.log(a_sorted)

    cum_inv_w = np.cumsum(inv_w)
    cum_ln_a_over_w = np.cumsum(ln_a * inv_w)

    # Candidate log(mu) assuming top m cells (m = 1..M) are active
    ln_mu_all = (cum_ln_a_over_w - budget_Q) / cum_inv_w
    # Active set is valid when ln_mu < ln_a[m-1]; pick largest valid m
    valid = ln_mu_all < ln_a
    m_star = int(np.nonzero(valid)[0][-1]) + 1
    ln_mu = ln_mu_all[m_star - 1]

    e_active = (ln_a[:m_star] - ln_mu) * inv_w[:m_star]
    e_active = np.maximum(e_active, 0.0)
    e[pos_idx[order[:m_star]]] = e_active
    gain = float(np.dot(phi_vis, 1.0 - np.exp(-w_vis * e)))
    return e, gain


@torch.no_grad()
def forward_backward_torch(
    M_csr: torch.Tensor,
    MT_csr: torch.Tensor,
    poc0: torch.Tensor,
    S: torch.Tensor,
    discount: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched GPU/CPU O(T * N) sparse forward-backward adjoint pass.

    Parameters
    ----------
    M_csr, MT_csr : (N, N) torch.sparse_csr_tensor
    poc0 : (N,) or (B, N) float tensor
    S : (B, T, N) float tensor — cell survival factors

    Returns
    -------
    b : (B, T, N) pre-search belief
    q : (B, T, N) backward adjoint escape value
    cos : (B,) exact global COS per batch element
    """
    B, T, N = S.shape
    device = S.device
    dtype = S.dtype

    b = torch.empty((B, T, N), device=device, dtype=dtype)
    if poc0.dim() == 1:
        b[:, 0, :] = poc0.unsqueeze(0).expand(B, N)
    else:
        b[:, 0, :] = poc0

    # Forward pass: b_{t+1} = (M @ (S_t * b_t)^T)^T
    for t in range(T - 1):
        bp_T = (S[:, t, :] * b[:, t, :]).transpose(0, 1).contiguous()  # (N, B)
        b[:, t + 1, :] = torch.sparse.mm(M_csr, bp_T).transpose(0, 1)

    # Backward pass + COS
    q = torch.empty((B, T, N), device=device, dtype=dtype)
    if discount == 1.0:
        last_bp = S[:, T - 1, :] * b[:, T - 1, :]
        cos = 1.0 - last_bp.sum(dim=-1)
        q[:, T - 1, :] = 1.0
        for t in range(T - 1, 0, -1):
            sq_T = (S[:, t, :] * q[:, t, :]).transpose(0, 1).contiguous()
            q[:, t - 1, :] = torch.sparse.mm(MT_csr, sq_T).transpose(0, 1)
    else:
        c = torch.pow(
            torch.tensor(discount, device=device, dtype=dtype),
            torch.arange(T, device=device, dtype=dtype),
        )
        step_pos = ((1.0 - S) * b).sum(dim=-1)  # (B, T)
        cos = (step_pos * c.unsqueeze(0)).sum(dim=-1)
        g = torch.zeros((B, N), device=device, dtype=dtype)
        for t in range(T - 1, -1, -1):
            ct = c[t]
            q[:, t, :] = ct - g
            if t > 0:
                u_T = (ct * (1.0 - S[:, t, :]) + S[:, t, :] * g).transpose(0, 1).contiguous()
                g = torch.sparse.mm(MT_csr, u_T).transpose(0, 1)

    return b, q, cos
