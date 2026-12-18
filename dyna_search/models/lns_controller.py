"""Decoupled Hierarchical Actor-Critic Controllers for DyNA-LNS:
  - NeuralLNSController: Sparse Spatiotemporal GNN + Trajectory Segment/Halo Pooler +
                         Cross-Candidate Self-Attention + Masked Factored Actor & Critic
  - MLPLNSController:    Identical Attention + Actor-Critic Heads operating strictly on
                         candidate vectors u_cand + segment summary stats u_mlp (no GNN)
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..env.instance import SparseSearchInstance
from ..models.features import EDGE_FEAT_DIM, NODE_FEAT_DIM, MacroStateFeatures
from ..models.gnn import SparseEdgeGatedLayer
from ..models.lns_features import LNS_CAND_DIM, LNS_GLOBAL_DIM, LNS_MLP_SUMMARY_DIM
from ..solvers.lns_ops import NUM_LNS_OPS, NUM_TEMP_TIERS, CandidateWindow


class _ControllerHeadCore(nn.Module):
    """Shared Fleet-Attention + Factored Autoregressive Actor (op -> target -> temp) + Value Critic."""

    def __init__(self, in_cand_dim: int, d_model: int = 64, nhead: int = 4) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.cand_mlp = nn.Sequential(
            nn.Linear(in_cand_dim, d_model),
            nn.SiLU(),
            nn.LayerNorm(d_model),
        )
        self.attn = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.global_enc = nn.Sequential(
            nn.Linear(LNS_GLOBAL_DIM, d_model),
            nn.SiLU(),
        )
        self.state_proj = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.SiLU(),
            nn.LayerNorm(d_model),
        )
        self.critic = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.op_head = nn.Linear(d_model, NUM_LNS_OPS)
        self.op_emb = nn.Embedding(NUM_LNS_OPS, d_model)
        self.tgt_scorer = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.temp_head = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, NUM_TEMP_TIERS),
        )

        # Conservative initial logits so initial policy stays balanced without erratic collapses
        nn.init.normal_(self.op_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.op_head.bias)
        nn.init.normal_(self.tgt_scorer[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.tgt_scorer[-1].bias)
        nn.init.normal_(self.temp_head[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.temp_head[-1].bias)
        nn.init.normal_(self.critic[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.critic[-1].bias)

    def _encode_set(
        self, cand_feats: torch.Tensor, u_global_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # cand_feats: (C, in_cand_dim), u_global_t: (LNS_GLOBAL_DIM,)
        e = self.cand_mlp(cand_feats).unsqueeze(0)  # (1, C, d_model)
        e_tilde = self.attn(e).squeeze(0)  # (C, d_model)
        e_mean = e_tilde.mean(dim=0)
        e_max = e_tilde.max(dim=0).values
        g_in = self.global_enc(u_global_t)
        g_S = self.state_proj(torch.cat([e_mean, e_max, g_in], dim=-1))
        return e_tilde, g_S

    def forward_value(self, cand_feats: torch.Tensor, u_global_t: torch.Tensor) -> torch.Tensor:
        _, g_S = self._encode_set(cand_feats, u_global_t)
        return self.critic(g_S).squeeze(-1)

    def forward_policy(
        self,
        cand_feats: torch.Tensor,
        u_global_t: torch.Tensor,
        op_mask_t: torch.Tensor,     # (4,) bool
        tgt_masks_t: torch.Tensor,   # (4, C) bool
        deterministic: bool = False,
        chosen_action: Optional[Tuple[int, int, int]] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        e_tilde, g_S = self._encode_set(cand_feats, u_global_t)
        value = self.critic(g_S).squeeze(-1)

        op_logits = self.op_head(g_S).masked_fill(~op_mask_t, -1e9)
        op_logp_all = F.log_softmax(op_logits, dim=-1)
        op_p_all = torch.exp(op_logp_all) * op_mask_t.to(op_logits.dtype)
        op_entropy = -(op_p_all * torch.where(op_mask_t, op_logp_all, torch.zeros_like(op_logp_all))).sum()

        if chosen_action is not None:
            op_id = int(chosen_action[0])
        elif deterministic:
            op_id = int(torch.argmax(op_logits).item())
        else:
            op_id = int(torch.multinomial(op_p_all.clamp(min=0.0), 1, generator=generator).item())
        op_lp = op_logp_all[op_id]

        op_t = torch.tensor(op_id, device=cand_feats.device, dtype=torch.long)
        op_vec = self.op_emb(op_t)

        C = e_tilde.shape[0]
        ctx = (g_S + op_vec).unsqueeze(0).expand(C, -1)
        tgt_raw = self.tgt_scorer(torch.cat([e_tilde, ctx], dim=-1)).squeeze(-1)
        tgt_mask_op = tgt_masks_t[op_id]
        tgt_logits = tgt_raw.masked_fill(~tgt_mask_op, -1e9)
        tgt_logp_all = F.log_softmax(tgt_logits, dim=-1)
        tgt_p_all = torch.exp(tgt_logp_all) * tgt_mask_op.to(tgt_logits.dtype)
        tgt_entropy = -(tgt_p_all * torch.where(tgt_mask_op, tgt_logp_all, torch.zeros_like(tgt_logp_all))).sum()

        if chosen_action is not None:
            tgt_idx = int(chosen_action[1])
        elif deterministic:
            tgt_idx = int(torch.argmax(tgt_logits).item())
        else:
            tgt_idx = int(torch.multinomial(tgt_p_all.clamp(min=0.0), 1, generator=generator).item())
        tgt_lp = tgt_logp_all[tgt_idx]

        temp_in = torch.cat([g_S, op_vec, e_tilde[tgt_idx]], dim=-1)
        temp_logits = self.temp_head(temp_in)
        temp_logp_all = F.log_softmax(temp_logits, dim=-1)
        temp_p_all = torch.exp(temp_logp_all)
        temp_entropy = -(temp_p_all * temp_logp_all).sum()

        if chosen_action is not None:
            temp_idx = int(chosen_action[2])
        elif deterministic:
            temp_idx = int(torch.argmax(temp_logits).item())
        else:
            temp_idx = int(torch.multinomial(temp_p_all.clamp(min=0.0), 1, generator=generator).item())
        temp_lp = temp_logp_all[temp_idx]

        total_lp = op_lp + tgt_lp + temp_lp
        total_ent = op_entropy + tgt_entropy + temp_entropy
        return {
            "op": op_id,
            "tgt_idx": tgt_idx,
            "temp_idx": temp_idx,
            "log_prob": total_lp,
            "op_log_prob": op_lp,
            "tgt_log_prob": tgt_lp,
            "temp_log_prob": temp_lp,
            "entropy": total_ent,
            "value": value,
        }


def _pool_candidate_spatial(
    H_list: List[torch.Tensor],
    inst: SparseSearchInstance,
    paths: np.ndarray,
    candidates: List[CandidateWindow],
    device: torch.device,
) -> torch.Tensor:
    """Gather segment (mean, max) and endpoint frontier halo (mean, max) embeddings per candidate."""
    G = H_list[0].shape[0]
    d = H_list[0].shape[2]
    T, K = inst.horizon, inst.num_agents
    ep_steps = np.minimum(G - 1, (np.arange(T) * G) // max(T, 1))

    # Pre-cache per-agent path embeddings + 1-hop halo mean/max? Gathering per candidate slice is sub-ms!
    out_rows: List[torch.Tensor] = []

    def _agent_seg_feat(k: int, ta: int, tb: int) -> torch.Tensor:
        atype = inst.agents[k].agent_type
        H = H_list[atype]  # (G, N, d)
        tbl = inst.type_tables[atype]
        seg_cells = paths[k, ta : tb + 1]
        ep_t = torch.from_numpy(ep_steps[ta : tb + 1]).to(device=device, dtype=torch.long)
        cell_t = torch.from_numpy(seg_cells.astype(np.int64)).to(device=device, dtype=torch.long)
        h_seg = H[ep_t, cell_t]  # (L, d)
        seg_mean = h_seg.mean(dim=0)
        seg_max = h_seg.max(dim=0).values

        # Gather 1-hop accessible frontier halo at segment start, mid, end
        halo_ep_l: List[int] = []
        halo_cell_l: List[int] = []
        for t_idx in (ta, (ta + tb) // 2, tb):
            s_c = int(paths[k, t_idx])
            da = int(tbl.acc_deg[s_c]) if s_c >= 0 else 0
            if da > 0:
                ep_v = int(ep_steps[t_idx])
                for nb in tbl.acc_nbrs[s_c, :da]:
                    halo_ep_l.append(ep_v)
                    halo_cell_l.append(int(nb))
        if halo_cell_l:
            h_halo = H[
                torch.tensor(halo_ep_l, device=device, dtype=torch.long),
                torch.tensor(halo_cell_l, device=device, dtype=torch.long),
            ]
            halo_mean = h_halo.mean(dim=0)
            halo_max = h_halo.max(dim=0).values
        else:
            halo_mean = seg_mean
            halo_max = seg_max
        return torch.cat([seg_mean, seg_max, halo_mean, halo_max], dim=-1)  # (4d,)

    for c in candidates:
        ta, tb = int(c.t_a), int(c.t_b)
        if c.agent_a >= 0 and c.agent_b >= 0:
            v1 = _agent_seg_feat(int(c.agent_a), ta, tb)
            v2 = _agent_seg_feat(int(c.agent_b), ta, tb)
            out_rows.append(0.5 * (v1 + v2))
        elif c.agent_a >= 0:
            out_rows.append(_agent_seg_feat(int(c.agent_a), ta, tb))
        else:
            vecs = torch.stack([_agent_seg_feat(k, 0, T - 1) for k in range(K)], dim=0)
            out_rows.append(vecs.mean(dim=0))

    return torch.stack(out_rows, dim=0)  # (C, 4d)


class NeuralLNSController(nn.Module):
    """Spatiotemporal Sparse GNN + Fleet-Attention LNS Orchestrator (DyNA-LNS)."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 32,
        num_layers: int = 4,
        d_model: int = 64,
        temporal_mix: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.node_enc = nn.Linear(node_dim, hidden_dim)
        self.edge_enc = nn.Linear(edge_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [SparseEdgeGatedLayer(hidden_dim, temporal_mix=temporal_mix) for _ in range(num_layers)]
        )
        self.head_core = _ControllerHeadCore(in_cand_dim=4 * hidden_dim + LNS_CAND_DIM, d_model=d_model)

    def _forward_graph_one(self, f: MacroStateFeatures, device: torch.device) -> torch.Tensor:
        nf = torch.from_numpy(f.node_feats).to(device)
        ef = torch.from_numpy(f.edge_feats).to(device)
        esrc = torch.from_numpy(f.edge_src).to(device=device, dtype=torch.long)
        edst = torch.from_numpy(f.edge_dst).to(device=device, dtype=torch.long)
        N = f.num_nodes
        deg = torch.zeros(N, device=device, dtype=nf.dtype)
        deg.scatter_add_(0, edst, torch.ones_like(edst, dtype=nf.dtype))
        inv_deg = 1.0 / torch.clamp(deg, min=1.0).unsqueeze(-1)
        h = F.silu(self.node_enc(nf))
        w = F.silu(self.edge_enc(ef))
        for layer in self.layers:
            h, w = layer(h, w, esrc, edst, inv_deg)
        return h  # (G, N, hidden_dim)

    def encode_spatial(
        self,
        feats_list: List[MacroStateFeatures],
        device: Optional[torch.device] = None,
        no_grad: bool = True,
    ) -> List[torch.Tensor]:
        dev = device if device is not None else next(self.parameters()).device
        if no_grad:
            was_training = self.training
            self.eval()
            try:
                with torch.no_grad():
                    return [self._forward_graph_one(f, dev) for f in feats_list]
            finally:
                if was_training:
                    self.train()
        return [self._forward_graph_one(f, dev) for f in feats_list]

    def _build_cand_inputs(
        self,
        H_list: List[torch.Tensor],
        inst: SparseSearchInstance,
        plan_or_paths: Union[Any, np.ndarray],
        candidates: List[CandidateWindow],
        u_cand: np.ndarray,
        u_global: np.ndarray,
        dev: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        paths = plan_or_paths.paths if hasattr(plan_or_paths, "paths") else plan_or_paths
        h_spatial = _pool_candidate_spatial(H_list, inst, paths, candidates, dev)
        u_c_t = torch.from_numpy(u_cand).to(device=dev, dtype=h_spatial.dtype)
        u_g_t = torch.from_numpy(u_global).to(device=dev, dtype=h_spatial.dtype)
        return torch.cat([h_spatial, u_c_t], dim=-1), u_g_t

    def act_and_value(
        self,
        H_list: Optional[List[torch.Tensor]],
        inst: SparseSearchInstance,
        plan_or_paths: Union[Any, np.ndarray],
        candidates: List[CandidateWindow],
        u_cand: np.ndarray,
        u_mlp: np.ndarray,
        u_global: np.ndarray,
        masks: Dict[str, np.ndarray],
        device: Optional[torch.device] = None,
        deterministic: bool = False,
        chosen_action: Optional[Tuple[int, int, int]] = None,
        generator: Optional[torch.Generator] = None,
        profile_timing: bool = False,
    ) -> Dict[str, Any]:
        assert H_list is not None
        dev = device if device is not None else next(self.parameters()).device
        if profile_timing:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_p0 = time.perf_counter()
        cand_in, u_g_t = self._build_cand_inputs(
            H_list, inst, plan_or_paths, candidates, u_cand, u_global, dev
        )
        op_m = torch.from_numpy(masks["op_mask"]).to(device=dev, dtype=torch.bool)
        tgt_m = torch.from_numpy(masks["tgt_masks"]).to(device=dev, dtype=torch.bool)
        if profile_timing:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            pool_s = time.perf_counter() - t_p0
            t_h0 = time.perf_counter()
        out = self.head_core.forward_policy(
            cand_in,
            u_g_t,
            op_m,
            tgt_m,
            deterministic=deterministic,
            chosen_action=chosen_action,
            generator=generator,
        )
        if profile_timing:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            out["spatial_pool_s"] = pool_s
            out["policy_head_s"] = time.perf_counter() - t_h0
        return out

    def value_only(
        self,
        H_list: Optional[List[torch.Tensor]],
        inst: SparseSearchInstance,
        plan_or_paths: Union[Any, np.ndarray],
        candidates: List[CandidateWindow],
        u_cand: np.ndarray,
        u_mlp: np.ndarray,
        u_global: np.ndarray,
        device: Optional[torch.device] = None,
    ) -> float:
        assert H_list is not None
        dev = device if device is not None else next(self.parameters()).device
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                cand_in, u_g_t = self._build_cand_inputs(
                    H_list, inst, plan_or_paths, candidates, u_cand, u_global, dev
                )
                return float(self.head_core.forward_value(cand_in, u_g_t).item())
        finally:
            if was_training:
                self.train()

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MLPLNSController(nn.Module):
    """Non-graph ablation controller with identical Attention + Actor-Critic heads,
    using candidate vectors u_cand + direct segment residual stats u_mlp without GNN."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.head_core = _ControllerHeadCore(
            in_cand_dim=LNS_MLP_SUMMARY_DIM + LNS_CAND_DIM, d_model=int(hidden_dim)
        )

    def encode_spatial(
        self,
        feats_list: List[MacroStateFeatures],
        device: Optional[torch.device] = None,
        no_grad: bool = True,
    ) -> None:
        return None

    def _build_cand_inputs(
        self, u_cand: np.ndarray, u_mlp: np.ndarray, u_global: np.ndarray, dev: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        uc_t = torch.from_numpy(u_cand).to(device=dev, dtype=torch.float32)
        um_t = torch.from_numpy(u_mlp).to(device=dev, dtype=torch.float32)
        ug_t = torch.from_numpy(u_global).to(device=dev, dtype=torch.float32)
        return torch.cat([um_t, uc_t], dim=-1), ug_t

    def act_and_value(
        self,
        H_list: Optional[List[torch.Tensor]],
        inst: SparseSearchInstance,
        plan_or_paths: Union[Any, np.ndarray],
        candidates: List[CandidateWindow],
        u_cand: np.ndarray,
        u_mlp: np.ndarray,
        u_global: np.ndarray,
        masks: Dict[str, np.ndarray],
        device: Optional[torch.device] = None,
        deterministic: bool = False,
        chosen_action: Optional[Tuple[int, int, int]] = None,
        generator: Optional[torch.Generator] = None,
        profile_timing: bool = False,
    ) -> Dict[str, Any]:
        dev = device if device is not None else next(self.parameters()).device
        if profile_timing:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_p0 = time.perf_counter()
        cand_in, u_g_t = self._build_cand_inputs(u_cand, u_mlp, u_global, dev)
        op_m = torch.from_numpy(masks["op_mask"]).to(device=dev, dtype=torch.bool)
        tgt_m = torch.from_numpy(masks["tgt_masks"]).to(device=dev, dtype=torch.bool)
        if profile_timing:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            pool_s = time.perf_counter() - t_p0
            t_h0 = time.perf_counter()
        out = self.head_core.forward_policy(
            cand_in,
            u_g_t,
            op_m,
            tgt_m,
            deterministic=deterministic,
            chosen_action=chosen_action,
            generator=generator,
        )
        if profile_timing:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            out["spatial_pool_s"] = pool_s
            out["policy_head_s"] = time.perf_counter() - t_h0
        return out

    def value_only(
        self,
        H_list: Optional[List[torch.Tensor]],
        inst: SparseSearchInstance,
        plan_or_paths: Union[Any, np.ndarray],
        candidates: List[CandidateWindow],
        u_cand: np.ndarray,
        u_mlp: np.ndarray,
        u_global: np.ndarray,
        device: Optional[torch.device] = None,
    ) -> float:
        dev = device if device is not None else next(self.parameters()).device
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                cand_in, u_g_t = self._build_cand_inputs(u_cand, u_mlp, u_global, dev)
                return float(self.head_core.forward_value(cand_in, u_g_t).item())
        finally:
            if was_training:
                self.train()

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
