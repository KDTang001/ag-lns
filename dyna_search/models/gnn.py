"""Pure-PyTorch Sparse Dual-Stream Spatiotemporal Edge-Gated MPNN (DynamicSearchGNN)
plus faithful StaticNGASPNet reproduction (TEVC 2026 baseline).

Runs strictly in O(G * L * (N + |E_A|)) memory & time with zero PyG dependency,
supporting 10,000+ node graphs in a few milliseconds on GPU.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import NODE_FEAT_DIM, EDGE_FEAT_DIM


class SparseEdgeGatedLayer(nn.Module):
    """Dual-stream node + edge message passing with edge-gated mean pooling + temporal epoch mixing."""

    def __init__(self, hidden_dim: int, temporal_mix: bool = True):
        super().__init__()
        d = hidden_dim
        self.lin_h1 = nn.Linear(d, d, bias=False)
        self.lin_h2 = nn.Linear(d, d, bias=False)
        self.lin_h3 = nn.Linear(d, d, bias=False)
        self.lin_h4 = nn.Linear(d, d, bias=False)
        self.lin_e = nn.Linear(d, d, bias=False)
        self.norm_h = nn.LayerNorm(d)
        self.norm_e = nn.LayerNorm(d)
        self.temporal_mix = temporal_mix
        if temporal_mix:
            self.temp_conv = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=1)
            self.norm_t = nn.LayerNorm(d)

    def forward(
        self,
        h: torch.Tensor,        # (G, N, d)
        w: torch.Tensor,        # (G, E, d)
        edge_src: torch.Tensor, # (E,) int64
        edge_dst: torch.Tensor, # (E,) int64
        inv_deg: torch.Tensor,  # (N, 1) float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        G, N, d = h.shape
        h1 = self.lin_h1(h)
        h2 = self.lin_h2(h)
        h3 = self.lin_h3(h)
        h4 = self.lin_h4(h)

        # Edge-gated incoming messages: src -> dst
        gate = torch.sigmoid(w)  # (G, E, d)
        msg = gate * h2[:, edge_src, :]  # (G, E, d)

        agg = torch.zeros_like(h)
        idx = edge_dst.view(1, -1, 1).expand(G, -1, d)
        agg.scatter_add_(dim=1, index=idx, src=msg)
        agg = agg * inv_deg.unsqueeze(0)

        h_new = h + F.silu(self.norm_h(h1 + agg))

        # Cross-epoch temporal mixing (propagates drift & escape anticipation across g-1, g, g+1)
        if self.temporal_mix and G > 1:
            # (G, N, d) -> (N, d, G) -> Conv1d(k=3) -> (G, N, d)
            ht = h_new.permute(1, 2, 0).contiguous()
            ht = self.temp_conv(ht).permute(2, 0, 1).contiguous()
            h_new = h_new + F.silu(self.norm_t(ht))

        w_new = w + F.silu(self.norm_e(self.lin_e(w) + h3[:, edge_src, :] + h4[:, edge_dst, :]))
        return h_new, w_new


class DynamicSearchGNN(nn.Module):
    """Closed-Loop Spatiotemporal Sparse GNN for Semi-MDP Dynamic Neural Guidance (DyNA-Search).

    Outputs bounded residual edge logits z_{sr, g} in [-logit_scale, +logit_scale],
    added in log-space to alpha*log(tau) + beta*log(eta_vis) (DyNACO Eq. 1).
    """

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 48,
        num_layers: int = 6,
        logit_scale: float = 4.0,
        temporal_mix: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.logit_scale = float(logit_scale)
        self.node_enc = nn.Linear(node_dim, hidden_dim)
        self.edge_enc = nn.Linear(edge_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [SparseEdgeGatedLayer(hidden_dim, temporal_mix=temporal_mix) for _ in range(num_layers)]
        )
        self.edge_head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Initialize final layer near zero so initial policy starts near Unguided A-BSRR
        # while allowing immediate non-zero gradient flow through all 6 MPNN layers
        nn.init.normal_(self.edge_head[-1].weight, mean=0.0, std=0.03)
        nn.init.zeros_(self.edge_head[-1].bias)

    def forward(
        self,
        node_feats: torch.Tensor,  # (G, N, node_dim)
        edge_feats: torch.Tensor,  # (G, E, edge_dim)
        edge_src: torch.Tensor,    # (E,) int64
        edge_dst: torch.Tensor,    # (E,) int64
    ) -> torch.Tensor:
        """Return (G, E) residual edge guidance logits z_{sr, g}."""
        G, N, _ = node_feats.shape
        device = node_feats.device

        deg = torch.zeros(N, device=device, dtype=node_feats.dtype)
        deg.scatter_add_(0, edge_dst, torch.ones_like(edge_dst, dtype=node_feats.dtype))
        inv_deg = 1.0 / torch.clamp(deg, min=1.0).unsqueeze(-1)  # (N, 1)

        h = F.silu(self.node_enc(node_feats))
        w = F.silu(self.edge_enc(edge_feats))
        for layer in self.layers:
            h, w = layer(h, w, edge_src, edge_dst, inv_deg)

        pair = torch.cat([w, h[:, edge_src, :], h[:, edge_dst, :]], dim=-1)  # (G, E, 3d)
        raw = self.edge_head(pair).squeeze(-1)  # (G, E)
        # Center raw logits per source node so tanh never saturates from arbitrary global state shifts
        deg_out = torch.zeros(N, device=device, dtype=raw.dtype)
        deg_out.scatter_add_(0, edge_src, torch.ones_like(edge_src, dtype=raw.dtype))
        mean_src = torch.zeros(G, N, device=device, dtype=raw.dtype)
        mean_src.scatter_add_(1, edge_src.view(1, -1).expand(G, -1), raw)
        mean_src = mean_src / torch.clamp(deg_out, min=1.0).unsqueeze(0)
        raw_centered = raw - mean_src[:, edge_src]
        return self.logit_scale * torch.tanh(raw_centered / max(self.logit_scale, 1e-6))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class StaticNGASPNet(nn.Module):
    """Faithful reproduction of NGASP (TEVC 2026) ASPVEmbNet:
    6-dim static node features + 2-dim edge features -> L=12 dual-stream edge-gated MPNN
    -> 3-layer MLP -> static node-level heuristic eta_r in (0, 1).
    """

    def __init__(self, node_dim: int = 6, edge_dim: int = 2, hidden_dim: int = 32, num_layers: int = 12):
        super().__init__()
        self.node_enc = nn.Linear(node_dim, hidden_dim)
        self.edge_enc = nn.Linear(edge_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [SparseEdgeGatedLayer(hidden_dim, temporal_mix=False) for _ in range(num_layers)]
        )
        self.node_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_feats: torch.Tensor,  # (N, 6)
        edge_feats: torch.Tensor,  # (E, 2)
        edge_src: torch.Tensor,    # (E,) int64
        edge_dst: torch.Tensor,    # (E,) int64
    ) -> torch.Tensor:
        N = node_feats.shape[0]
        device = node_feats.device
        deg = torch.zeros(N, device=device, dtype=node_feats.dtype)
        deg.scatter_add_(0, edge_dst, torch.ones_like(edge_dst, dtype=node_feats.dtype))
        inv_deg = 1.0 / torch.clamp(deg, min=1.0).unsqueeze(-1)

        h = F.silu(self.node_enc(node_feats)).unsqueeze(0)  # (1, N, d)
        w = F.silu(self.edge_enc(edge_feats)).unsqueeze(0)  # (1, E, d)
        for layer in self.layers:
            h, w = layer(h, w, edge_src, edge_dst, inv_deg)
        return torch.sigmoid(self.node_head(h.squeeze(0)).squeeze(-1))  # (N,)
