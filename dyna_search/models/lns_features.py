"""Scale-Invariant Cached Spatial Features, Normalized Adjoint Channels,
and Candidate Operational Descriptors for DyNA-LNS & MLP-PPO Controllers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ..env.instance import SparseSearchInstance
from ..models.features import EDGE_FEAT_DIM, NODE_FEAT_DIM, MacroStateFeatures
from ..solvers.absrr import PlanState, TimeStratifiedPheromone, diffuse_potential_sparse, populate_cache
from ..solvers.lns_ops import CandidateWindow

LNS_CAND_DIM = 16
LNS_MLP_SUMMARY_DIM = 12
LNS_GLOBAL_DIM = 8


@dataclass
class StaticLNSGraphCache:
    """Per-agent-type static normalized node & edge topology cached once per instance."""

    atype: int
    num_epochs: int
    num_nodes: int
    static_node_base: np.ndarray  # (G, N, 8) float32: rows 0..7
    static_edge_base: np.ndarray  # (E_A, 3) float32: dist_norm, is_self, drift_align
    edge_src: np.ndarray          # (E_A,) int64
    edge_dst: np.ndarray          # (E_A,) int64
    deg_src: np.ndarray           # (N,) float32
    vis_deg_norm: np.ndarray      # (N,) float32
    z_std_norm: float             # scalar normalized elevation dispersion


def build_static_lns_cache(
    inst: SparseSearchInstance, num_epochs: int = 4
) -> List[StaticLNSGraphCache]:
    """Precompute scale-invariant static spatial node & edge features once per solve."""
    H, W, N = inst.grid_h, inst.grid_w, inst.num_cells
    G = max(1, int(num_epochs))

    rows = np.arange(H, dtype=np.float32)
    cols = np.arange(W, dtype=np.float32)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    row_norm = (rr.reshape(-1) / max(H - 1, 1)).astype(np.float32)
    col_norm = (cc.reshape(-1) / max(W - 1, 1)).astype(np.float32)

    fx = inst.drift_field[:, 0]
    fy = inst.drift_field[:, 1]
    f_mag = np.hypot(fx, fy)
    fx_norm = (fx / (f_mag + 1.0)).astype(np.float32)
    fy_norm = (fy / (f_mag + 1.0)).astype(np.float32)

    if inst.elevation is not None:
        z = inst.elevation.astype(np.float32)
        z_span = max(float(z.max() - z.min()), 1e-6)
        z_norm = (z - z.min()) / z_span
        z_std_norm = float(z_norm.std())
    else:
        z_norm = np.zeros(N, dtype=np.float32)
        z_std_norm = 0.0

    coords = inst.coords()
    caches: List[StaticLNSGraphCache] = []
    for atype, tbl in enumerate(inst.type_tables):
        src = tbl.edge_src.astype(np.int64)
        dst = tbl.edge_dst.astype(np.int64)
        max_vdeg = max(float(tbl.vis_deg.max()), 1.0)
        vis_deg_norm = (tbl.vis_deg.astype(np.float32) / max_vdeg)
        max_vw = max(float(tbl.vis_total_w.max()), 1e-6)
        vis_w_norm = (tbl.vis_total_w.astype(np.float32) / max_vw)

        static_node = np.zeros((G, N, 8), dtype=np.float32)
        for g in range(G):
            static_node[g, :, 0] = row_norm
            static_node[g, :, 1] = col_norm
            static_node[g, :, 2] = vis_deg_norm
            static_node[g, :, 3] = vis_w_norm
            static_node[g, :, 4] = fx_norm
            static_node[g, :, 5] = fy_norm
            static_node[g, :, 6] = z_norm
            static_node[g, :, 7] = (g + 0.5) / float(G)

        alpha_rep = max(float(tbl.edge_dist.max()), 1e-6)
        dist_norm = (tbl.edge_dist / alpha_rep).astype(np.float32)
        is_self = (src == dst).astype(np.float32)
        dx = coords[dst, 0] - coords[src, 0]
        dy = coords[dst, 1] - coords[src, 1]
        d_len = np.hypot(dx, dy)
        ux = np.where(d_len > 1e-6, dx / np.maximum(d_len, 1e-6), 0.0)
        uy = np.where(d_len > 1e-6, dy / np.maximum(d_len, 1e-6), 0.0)
        drift_align = ((ux * fx[src] + uy * fy[src]) / (f_mag[src] + 1.0)).astype(np.float32)
        static_edge = np.stack([dist_norm, is_self, drift_align], axis=-1).astype(np.float32)
        deg_src = np.maximum(tbl.acc_deg.astype(np.float32), 1.0)

        caches.append(
            StaticLNSGraphCache(
                atype=atype,
                num_epochs=G,
                num_nodes=N,
                static_node_base=static_node,
                static_edge_base=static_edge,
                edge_src=src,
                edge_dst=dst,
                deg_src=deg_src,
                vis_deg_norm=vis_deg_norm,
                z_std_norm=z_std_norm,
            )
        )
    return caches


def _compute_epoch_normalized_fields(
    inst: SparseSearchInstance,
    plan: PlanState,
    G: int,
    with_diffusion: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized scale- & discount-normalized epoch fields:
    (log_b_g, log_phi_g, log_q_g, cov_tanh_g, diff_phi_mid, diff_phi_far), each (G, N) float32."""
    if plan.b is None or plan.q is None or plan.neg_log_S is None or plan.S is None:
        populate_cache(inst, plan)
    T, N = inst.horizon, inst.num_cells
    ep_idx = np.minimum(G - 1, (np.arange(T) * G) // max(T, 1))

    b_g = np.zeros((G, N), dtype=np.float32)
    q_g = np.zeros((G, N), dtype=np.float32)
    phi_g = np.zeros((G, N), dtype=np.float32)
    max_cov_g = np.zeros((G, N), dtype=np.float32)
    counts = np.zeros(G, dtype=np.float32)

    np.add.at(b_g, ep_idx, plan.b.astype(np.float32))
    np.add.at(q_g, ep_idx, plan.q.astype(np.float32))
    np.add.at(phi_g, ep_idx, (plan.b * plan.S * plan.q).astype(np.float32))
    for g in range(G):
        mask_g = ep_idx == g
        if np.any(mask_g):
            max_cov_g[g] = plan.neg_log_S[mask_g].max(axis=0).astype(np.float32)
            counts[g] = float(mask_g.sum())

    counts = np.maximum(counts, 1.0)[:, None]
    b_g /= counts
    q_g /= counts
    phi_g /= counts

    b_mean = np.maximum(b_g.mean(axis=1, keepdims=True), 1e-12)
    q_mean = np.maximum(q_g.mean(axis=1, keepdims=True), 1e-12)
    phi_mean = np.maximum(phi_g.mean(axis=1, keepdims=True), 1e-12)

    log_b_g = np.log1p(np.maximum(b_g / b_mean, 0.0)).astype(np.float32)
    # Fixed normalized backward adjoint potential q_g (invariant across discounts & horizons)
    log_q_g = np.log1p(np.maximum(q_g / q_mean, 0.0)).astype(np.float32)
    log_phi_g = np.log1p(np.maximum(phi_g / phi_mean, 0.0)).astype(np.float32)
    cov_tanh_g = (1.0 - np.exp(-max_cov_g)).astype(np.float32)

    diff_phi_mid = np.zeros((G, N), dtype=np.float32)
    diff_phi_far = np.zeros((G, N), dtype=np.float32)
    if with_diffusion:
        for g in range(G):
            d3 = diffuse_potential_sparse(inst, phi_g[g], num_steps=3, decay=0.8)
            d8 = diffuse_potential_sparse(inst, phi_g[g], num_steps=8, decay=0.85)
            d3_m = max(float(d3.mean()), 1e-12)
            d8_m = max(float(d8.mean()), 1e-12)
            diff_phi_mid[g] = np.log1p(np.maximum(d3 / d3_m, 0.0)).astype(np.float32)
            diff_phi_far[g] = np.log1p(np.maximum(d8 / d8_m, 0.0)).astype(np.float32)

    return log_b_g, log_phi_g, log_q_g, cov_tanh_g, diff_phi_mid, diff_phi_far


def extract_lns_graph_features(
    inst: SparseSearchInstance,
    plan: PlanState,
    pheromone: TimeStratifiedPheromone,
    static_cache: Optional[List[StaticLNSGraphCache]] = None,
    stag_ratio: float = 0.0,
    progress: float = 0.0,
    precomputed_fields: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> List[MacroStateFeatures]:
    """Build normalized (G, N, 16) node and (G, E_A, 8) edge features using cached static topology."""
    if static_cache is None:
        static_cache = build_static_lns_cache(inst, num_epochs=pheromone.G)
    G, N, T = pheromone.G, inst.num_cells, inst.horizon

    if precomputed_fields is None:
        log_b_g, log_phi_g, log_q_g, cov_tanh_g, diff_mid, diff_far = _compute_epoch_normalized_fields(
            inst, plan, G, with_diffusion=True
        )
    else:
        log_b_g, log_phi_g, log_q_g, cov_tanh_g, diff_mid, diff_far = precomputed_fields

    # Vectorized incumbent edge traversal mask per (atype, g, eid)
    inc_edge_masks = [
        np.zeros((G, len(tbl.edge_src)), dtype=np.float32) for tbl in inst.type_tables
    ]
    if T > 1:
        step_epochs = np.array([pheromone.epoch_of(t) for t in range(T - 1)], dtype=np.int64)
        for k in range(inst.num_agents):
            atype = inst.agents[k].agent_type
            tbl = inst.type_tables[atype]
            pk = plan.paths[k]
            s_arr = pk[:-1]
            r_arr = pk[1:]
            match_mat = tbl.acc_nbrs[s_arr] == r_arr[:, None]
            t_idx, slot_idx = np.nonzero(match_mat)
            if len(t_idx) > 0:
                eids = tbl.acc_edge_id[s_arr[t_idx], slot_idx]
                ok = eids >= 0
                if np.any(ok):
                    inc_edge_masks[atype][step_epochs[t_idx[ok]], eids[ok]] = 1.0

    results: List[MacroStateFeatures] = []
    for atype, st in enumerate(static_cache):
        tbl = inst.type_tables[atype]
        E_A = len(tbl.edge_src)
        src, dst = st.edge_src, st.edge_dst

        node_feats = np.zeros((G, N, NODE_FEAT_DIM), dtype=np.float32)
        node_feats[:, :, :8] = st.static_node_base
        node_feats[:, :, 8] = log_b_g
        node_feats[:, :, 9] = log_phi_g
        node_feats[:, :, 10] = log_q_g
        node_feats[:, :, 11] = cov_tanh_g
        node_feats[:, :, 12] = diff_mid
        node_feats[:, :, 13] = diff_far
        node_feats[:, :, 14] = float(progress)
        node_feats[:, :, 15] = float(stag_ratio)

        tau_tab = pheromone.tables[atype]
        edge_feats = np.zeros((G, E_A, EDGE_FEAT_DIM), dtype=np.float32)
        edge_feats[:, :, :3] = st.static_edge_base[None, :, :]
        for g in range(G):
            tg = tau_tab[g]
            sum_tau = np.bincount(src, weights=tg, minlength=N).astype(np.float32)
            mean_tau = sum_tau / st.deg_src
            var_tau = np.bincount(src, weights=(tg - mean_tau[src]) ** 2, minlength=N).astype(np.float32) / st.deg_src
            disp_src = np.sqrt(np.maximum(var_tau, 0.0)) / (mean_tau + 1e-6)
            rel_log_tau = np.log(np.maximum(tg, 1e-8) / (mean_tau[src] + 1e-6))

            edge_feats[g, :, 3] = disp_src[src]
            edge_feats[g, :, 4] = rel_log_tau
            edge_feats[g, :, 5] = inc_edge_masks[atype][g]
            edge_feats[g, :, 6] = log_phi_g[g, dst] - log_phi_g[g, src]
            edge_feats[g, :, 7] = diff_far[g, dst] - diff_far[g, src]

        results.append(
            MacroStateFeatures(
                atype=atype,
                num_epochs=G,
                num_nodes=N,
                node_feats=node_feats,
                edge_feats=edge_feats,
                edge_src=src,
                edge_dst=dst,
            )
        )
    return results


def extract_candidate_vectors(
    inst: SparseSearchInstance,
    plan: PlanState,
    pheromone: TimeStratifiedPheromone,
    candidates: List[CandidateWindow],
    stag_cnt: int = 0,
    rem_budget_frac: float = 1.0,
    last_dt: float = 0.0,
    agent_last_imp: Optional[np.ndarray] = None,
    agent_win_ema: Optional[np.ndarray] = None,
    precomputed_fields: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (u_cand (C, 16), u_mlp_summary (C, 12), u_global (8,)) feature arrays."""
    K, T, N = inst.num_agents, inst.horizon, inst.num_cells
    G = pheromone.G
    C = len(candidates)

    if precomputed_fields is None:
        log_b_g, log_phi_g, log_q_g, cov_tanh_g, _, _ = _compute_epoch_normalized_fields(
            inst, plan, G, with_diffusion=False
        )
    else:
        log_b_g, log_phi_g, log_q_g, cov_tanh_g, _, _ = precomputed_fields
    mean_Q = max(float(np.mean([ag.effort_budget for ag in inst.agents])), 1.0)
    turn_slack = float(inst.max_turn_deg) / 180.0 if inst.max_turn_deg is not None else 1.0
    max_vdegs = [max(float(tbl.vis_deg.max()), 1.0) for tbl in inst.type_tables]

    if agent_last_imp is None:
        agent_last_imp = np.zeros(K, dtype=np.int64)
    if agent_win_ema is None:
        agent_win_ema = np.zeros(K, dtype=np.float64)

    u_cand = np.zeros((C, LNS_CAND_DIM), dtype=np.float32)
    u_mlp = np.zeros((C, LNS_MLP_SUMMARY_DIM), dtype=np.float32)
    ep_steps = np.array([pheromone.epoch_of(t) for t in range(T)], dtype=np.int64)

    for idx, c in enumerate(candidates):
        if 0 <= c.tier < 6:
            u_cand[idx, c.tier] = 1.0
        ta, tb = int(c.t_a), int(c.t_b)
        seg_ep = ep_steps[ta : tb + 1]

        if c.agent_a >= 0 and c.agent_b >= 0:
            agents_c = [int(c.agent_a), int(c.agent_b)]
        elif c.agent_a >= 0:
            agents_c = [int(c.agent_a)]
        else:
            agents_c = list(range(K))

        cap_norm = np.mean([inst.agents[k].effort_budget / mean_Q for k in agents_c])
        occl_vals = []
        seg_b, seg_q, seg_phi, seg_cov = [], [], [], []
        halo_phi_vals = []

        for k in agents_c:
            tbl = inst.agent_tables(k)
            seg_cells = plan.paths[k, ta : tb + 1]
            occl_vals.append(1.0 - float(tbl.vis_deg[seg_cells].mean()) / max_vdegs[inst.agents[k].agent_type])
            seg_b.append(log_b_g[seg_ep, seg_cells])
            seg_q.append(log_q_g[seg_ep, seg_cells])
            seg_phi.append(log_phi_g[seg_ep, seg_cells])
            seg_cov.append(cov_tanh_g[seg_ep, seg_cells])

            # Accessible 1-hop halo residual summary for MLP baseline comparison
            for t_off, s_c in enumerate((int(seg_cells[0]), int(seg_cells[len(seg_cells) // 2]), int(seg_cells[-1]))):
                da = int(tbl.acc_deg[s_c]) if s_c >= 0 else 0
                if da > 0:
                    ep_s = int(seg_ep[min(len(seg_ep) - 1, (t_off * len(seg_ep)) // 2)])
                    halo_phi_vals.append(float(log_phi_g[ep_s, tbl.acc_nbrs[s_c, :da]].max()))

        b_vec = np.concatenate(seg_b)
        q_vec = np.concatenate(seg_q)
        p_vec = np.concatenate(seg_phi)
        cov_vec = np.concatenate(seg_cov)

        u_cand[idx, 6] = float(cap_norm)
        u_cand[idx, 7] = float(np.mean(occl_vals))
        u_cand[idx, 8] = turn_slack
        u_cand[idx, 9] = float(np.log1p(max(0.0, 10.0 * float(c.conflict_score))))
        u_cand[idx, 10] = float(np.log1p(max(0.0, 10.0 * float(c.residual_gap))))
        u_cand[idx, 11] = float(tb - ta + 1) / float(max(T, 1))
        u_cand[idx, 12] = 0.5 * float(ta + tb) / float(max(T - 1, 1))
        u_cand[idx, 13] = 1.0 if c.is_bridge else 0.0
        u_cand[idx, 14] = float(min(1.0, np.mean([agent_last_imp[k] for k in agents_c]) / 8.0))
        u_cand[idx, 15] = float(np.mean([agent_win_ema[k] for k in agents_c]))

        u_mlp[idx, 0] = float(b_vec.mean())
        u_mlp[idx, 1] = float(b_vec.max())
        u_mlp[idx, 2] = float(q_vec.mean())
        u_mlp[idx, 3] = float(q_vec.max())
        u_mlp[idx, 4] = float(p_vec.mean())
        u_mlp[idx, 5] = float(p_vec.max())
        u_mlp[idx, 6] = float(cov_vec.mean())
        u_mlp[idx, 7] = float((cov_vec < 0.2).mean())
        u_mlp[idx, 8] = float((cov_vec > 0.8).mean())
        u_mlp[idx, 9] = float(np.mean(halo_phi_vals)) if halo_phi_vals else 0.0
        u_mlp[idx, 10] = float(np.max(halo_phi_vals)) if halo_phi_vals else 0.0
        u_mlp[idx, 11] = float(p_vec.std())

    z_std = 0.0
    if inst.elevation is not None:
        z = inst.elevation.astype(np.float32)
        z_std = float(((z - z.min()) / max(float(z.max() - z.min()), 1e-6)).std())

    u_global = np.array(
        [
            float(plan.cos),
            float(np.clip(rem_budget_frac, 0.0, 1.0)),
            float(min(1.0, float(stag_cnt) / 5.0)),
            float(np.log1p(max(0.0, 10.0 * float(last_dt)))),
            float(np.log1p(K) / 3.0),
            float(np.log1p(N) / 10.0),
            float(cov_tanh_g.mean()),
            z_std,
        ],
        dtype=np.float32,
    )
    return u_cand, u_mlp, u_global
