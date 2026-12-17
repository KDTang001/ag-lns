"""Scale-Invariant, Adjoint- & Pheromone-Aware Dynamic Feature Extractor.

Extracts strictly O(G * (N + |E_A|)) relative features from Semi-MDP macro-state
S_h = (G_sparse, tau^(h), P^(h), b^(h), q^(h)), guaranteeing zero-shot transfer
across 16x+ map scales (25x25 -> 100x100) and varying fleet sizes K.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from ..env.instance import SparseSearchInstance
from ..solvers.absrr import (
    PlanState,
    TimeStratifiedPheromone,
    diffuse_potential_sparse,
    populate_cache,
)

NODE_FEAT_DIM = 16
EDGE_FEAT_DIM = 8


@dataclass
class MacroStateFeatures:
    """Compact sparse graph features for one agent type at macro-step h."""

    atype: int
    num_epochs: int
    num_nodes: int
    node_feats: np.ndarray  # (G, N, NODE_FEAT_DIM) float32
    edge_feats: np.ndarray  # (G, E_A, EDGE_FEAT_DIM) float32
    edge_src: np.ndarray  # (E_A,) int64
    edge_dst: np.ndarray  # (E_A,) int64


def extract_macro_state_features(
    inst: SparseSearchInstance,
    incumbent: PlanState,
    pheromone: TimeStratifiedPheromone,
    macro_progress: float = 0.0,
    stagnation_ratio: float = 0.0,
    use_adjoint_q: bool = True,
) -> List[MacroStateFeatures]:
    """Build scale-invariant dynamic node & edge features for every agent type."""
    if incumbent.b is None or incumbent.q is None or incumbent.neg_log_S is None:
        populate_cache(inst, incumbent)

    N = inst.num_cells
    H, W = inst.grid_h, inst.grid_w
    T = inst.horizon
    G = pheromone.G

    # Epoch-aggregated forward belief b_g, backward adjoint q_g,
    # escape-weighted lookahead belief Phi_g = b_g * q_g, and incumbent scan intensity cov_g
    b_g = np.zeros((G, N), dtype=np.float32)
    q_g = np.zeros((G, N), dtype=np.float32)
    phi_g = np.zeros((G, N), dtype=np.float32)
    max_cov_g = np.zeros((G, N), dtype=np.float32)
    counts = np.zeros(G, dtype=np.float32)

    for t in range(T):
        g = pheromone.epoch_of(t)
        bt = incumbent.b[t]
        st = incumbent.S[t] if incumbent.S is not None else np.exp(-incumbent.neg_log_S[t])
        qt = incumbent.q[t] if use_adjoint_q else np.ones(N, dtype=np.float64)
        b_g[g] += bt.astype(np.float32)
        q_g[g] += qt.astype(np.float32)
        phi_g[g] += (bt * st * qt).astype(np.float32)
        ns_t = incumbent.neg_log_S[t].astype(np.float32)
        max_cov_g[g] = np.maximum(max_cov_g[g], ns_t)
        counts[g] += 1.0

    counts = np.maximum(counts, 1.0)[:, None]
    b_g /= counts
    q_g /= counts
    phi_g /= counts

    # Scale- & depletion-invariant relative hotspot potentials (invariant across h=0..H, T, and N)
    b_mean = np.maximum(b_g.mean(axis=1, keepdims=True), 1e-12)
    phi_mean = np.maximum(phi_g.mean(axis=1, keepdims=True), 1e-12)
    log_b_g = np.log1p(np.maximum(b_g / b_mean, 0.0))
    log_phi_g = np.log1p(np.maximum(phi_g / phi_mean, 0.0))
    cov_tanh_g = (1.0 - np.exp(-max_cov_g)).astype(np.float32)

    diff_phi_mid = np.zeros((G, N), dtype=np.float32)
    diff_phi_far = np.zeros((G, N), dtype=np.float32)
    for g in range(G):
        d4 = diffuse_potential_sparse(inst, phi_g[g], num_steps=4, decay=0.8)
        d10 = diffuse_potential_sparse(inst, phi_g[g], num_steps=10, decay=0.85)
        d4_mean = max(float(d4.mean()), 1e-12)
        d10_mean = max(float(d10.mean()), 1e-12)
        diff_phi_mid[g] = np.log1p(np.maximum(d4 / d4_mean, 0.0)).astype(np.float32)
        diff_phi_far[g] = np.log1p(np.maximum(d10 / d10_mean, 0.0)).astype(np.float32)

    # Static normalized coordinates, drift field, and optional 2.5D elevation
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
        z_norm = (z - z.min()) / max(float(z.max() - z.min()), 1e-6)
    else:
        z_norm = np.zeros(N, dtype=np.float32)

    coords = inst.coords()

    # Incumbent edge traversal indicator per (atype, g, eid)
    inc_edge_masks = [
        np.zeros((G, len(tbl.edge_src)), dtype=np.float32) for tbl in inst.type_tables
    ]
    for k in range(inst.num_agents):
        atype = inst.agents[k].agent_type
        tbl = inst.type_tables[atype]
        pk = incumbent.paths[k]
        for t in range(T - 1):
            s, r = int(pk[t]), int(pk[t + 1])
            deg = int(tbl.acc_deg[s])
            matches = np.nonzero(tbl.acc_nbrs[s, :deg] == r)[0]
            if len(matches) > 0:
                eid = int(tbl.acc_edge_id[s, matches[0]])
                if eid >= 0:
                    inc_edge_masks[atype][pheromone.epoch_of(t), eid] = 1.0

    results: List[MacroStateFeatures] = []
    for atype, tbl in enumerate(inst.type_tables):
        E_A = len(tbl.edge_src)
        src = tbl.edge_src.astype(np.int64)
        dst = tbl.edge_dst.astype(np.int64)

        max_vdeg = max(float(tbl.vis_deg.max()), 1.0)
        vis_deg_norm = (tbl.vis_deg.astype(np.float32) / max_vdeg)
        max_vw = max(float(tbl.vis_total_w.max()), 1e-6)
        vis_w_norm = (tbl.vis_total_w.astype(np.float32) / max_vw)

        node_feats = np.zeros((G, N, NODE_FEAT_DIM), dtype=np.float32)
        for g in range(G):
            node_feats[g, :, 0] = row_norm
            node_feats[g, :, 1] = col_norm
            node_feats[g, :, 2] = vis_deg_norm
            node_feats[g, :, 3] = vis_w_norm
            node_feats[g, :, 4] = fx_norm
            node_feats[g, :, 5] = fy_norm
            node_feats[g, :, 6] = z_norm
            node_feats[g, :, 7] = (g + 0.5) / G
            node_feats[g, :, 8] = log_b_g[g]
            node_feats[g, :, 9] = log_phi_g[g]
            node_feats[g, :, 10] = q_g[g]
            node_feats[g, :, 11] = cov_tanh_g[g]
            node_feats[g, :, 12] = diff_phi_mid[g]
            node_feats[g, :, 13] = diff_phi_far[g]
            node_feats[g, :, 14] = float(macro_progress)
            node_feats[g, :, 15] = float(stagnation_ratio)

        # Static edge geometry
        # Recover representative alpha for this agent type
        alpha_rep = max(float(tbl.edge_dist.max()), 1e-6)
        dist_norm = (tbl.edge_dist / alpha_rep).astype(np.float32)
        is_self = (src == dst).astype(np.float32)

        dx = coords[dst, 0] - coords[src, 0]
        dy = coords[dst, 1] - coords[src, 1]
        d_len = np.hypot(dx, dy)
        ux = np.where(d_len > 1e-6, dx / np.maximum(d_len, 1e-6), 0.0)
        uy = np.where(d_len > 1e-6, dy / np.maximum(d_len, 1e-6), 0.0)
        drift_align = ((ux * fx[src] + uy * fy[src]) / (f_mag[src] + 1.0)).astype(np.float32)

        # Dynamic pheromone statistics per source node s (DyNACO Table A1: dispersion + relative log-tau)
        tau_tab = pheromone.tables[atype]  # (G, E_A)
        edge_feats = np.zeros((G, E_A, EDGE_FEAT_DIM), dtype=np.float32)
        deg_src = np.maximum(tbl.acc_deg.astype(np.float32), 1.0)

        for g in range(G):
            tg = tau_tab[g]  # (E_A,)
            sum_tau = np.bincount(src, weights=tg, minlength=N).astype(np.float32)
            mean_tau = sum_tau / deg_src
            sq_diff = (tg - mean_tau[src]) ** 2
            var_tau = np.bincount(src, weights=sq_diff, minlength=N).astype(np.float32) / deg_src
            std_tau = np.sqrt(np.maximum(var_tau, 0.0))

            disp_src = std_tau / (mean_tau + 1e-6)
            rel_log_tau = np.log(np.maximum(tg, 1e-8) / (mean_tau[src] + 1e-6))

            edge_feats[g, :, 0] = dist_norm
            edge_feats[g, :, 1] = is_self
            edge_feats[g, :, 2] = drift_align
            edge_feats[g, :, 3] = disp_src[src]
            edge_feats[g, :, 4] = rel_log_tau
            edge_feats[g, :, 5] = inc_edge_masks[atype][g]
            edge_feats[g, :, 6] = log_phi_g[g, dst] - log_phi_g[g, src]
            edge_feats[g, :, 7] = diff_phi_far[g, dst] - diff_phi_far[g, src]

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
