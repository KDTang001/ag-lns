"""Core sparse data structures for Large-Scale Heterogeneous Multi-Agent
Dynamic Target Search with Visibility & Effort Allocation (MA-OSPV / H-OSPV)
and 2.5D Uneven-Terrain DEM Occlusion.

All matrices scale strictly O(N) in memory and compute via sparse stencils / CSR
and padded neighbor lists, eliminating NGASP's O(N^2) dense bottleneck.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy import sparse
import torch


@dataclass
class AgentSpec:
    """Specification of a single (possibly heterogeneous) search agent."""

    agent_id: int
    start_cell: int
    alpha: float  # accessibility radius (grid units or meters)
    nu: float  # visibility radius (nu >= alpha)
    effort_budget: int  # Q_k per-step scan effort budget
    sensor_gain: float = 1.0  # gamma_k detectability multiplier
    altitude_agl: float = 0.0  # used for 2.5D DEM ray-cast LoS (>0 for UAV)
    fov_half_angle_deg: float = 90.0  # pyramidal/conical FoV limit for 2.5D DEM
    max_steps: Optional[int] = None  # endurance T_k <= T (None => full T)
    depot_cell: Optional[int] = None  # optional return-to-depot cell
    agent_type: int = 0  # type index for sharing sparse tables among identical agents


@dataclass
class AgentSparseTables:
    """Precomputed O(N * deg) sparse accessibility and visibility tables for an agent type."""

    # Accessibility: acc_nbrs[s] holds valid accessible cells r in A(s), padded with -1.
    acc_nbrs: np.ndarray  # (N, max_deg_A), int32
    acc_deg: np.ndarray  # (N,), int32
    # Reverse accessibility (in-neighbors): for symmetric grids identical to acc_nbrs.
    rev_acc_nbrs: np.ndarray  # (N, max_deg_A), int32
    rev_acc_deg: np.ndarray  # (N,), int32
    # Sparse directed edge list for GNN and time-stratified pheromone tensor.
    edge_src: np.ndarray  # (E_A,), int32
    edge_dst: np.ndarray  # (E_A,), int32
    edge_dist: np.ndarray  # (E_A,), float32
    # Visibility: vis_nbrs[s] holds visible cells r in V(s) with weight vis_w[s] > 0, padded with -1 / 0.0.
    vis_nbrs: np.ndarray  # (N, max_deg_V), int32
    vis_w: np.ndarray  # (N, max_deg_V), float32
    vis_deg: np.ndarray  # (N,), int32
    vis_total_w: np.ndarray  # (N,), float32: sum_{r in V(s)} W(s, r)
    # Optional fast lookup map from (s, slot) -> global edge id in [0, E_A), -1 if padded.
    acc_edge_id: np.ndarray  # (N, max_deg_A), int32


@dataclass
class SparseSearchInstance:
    """Complete sparse representation of a dynamic target search problem instance.

    Notation matches NGASP (TEVC 2026) and Wen et al. (ESWA 2026), extended to:
      - O(N) sparse column-stochastic Markov transition matrix M (nnz <= 9N)
      - Heterogeneous multi-agent fleet K >= 1
      - Optional 2.5D elevation heightfield z_T(r) with 3D ray-cast LoS occlusion
      - Optional time-discount factor gamma_disc in (0, 1]
    """

    name: str
    grid_h: int
    grid_w: int
    cell_size: float  # ell
    horizon: int  # T
    obstacle_mask: np.ndarray  # (N,) bool, True if cell in O
    poc0: np.ndarray  # (N,) float64, sum == 1.0, 0 on obstacles
    # Sparse column-stochastic Markov transition matrix M: b_{t+1} = M @ b_t^+
    # Stored both as scipy CSR (for CPU) and compact 9-neighbor gather stencils (for ultra-fast GPU/CPU).
    M_csr: sparse.csr_matrix  # (N, N) float64
    MT_csr: sparse.csr_matrix  # (N, N) float64 (transpose M^T for backward adjoint!)
    drift_field: np.ndarray  # (N, 2) float32: local drift vector (fx, fy) per cell
    p_stay: float
    agents: List[AgentSpec]
    type_tables: List[AgentSparseTables]  # indexed by agent.agent_type
    discount: float = 1.0  # gamma_disc in (0, 1]; 1.0 => exact undiscounted COS
    elevation: Optional[np.ndarray] = None  # (N,) float32, 2.5D DEM z_T(r) if uneven terrain
    max_turn_deg: Optional[float] = None  # optional kinematic heading turn limit (degrees)
    metadata: dict = field(default_factory=dict)
    _coords_cache: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    _numba_pack_cache: Optional[dict] = field(default=None, repr=False, compare=False)
    _turn_dmax_cache: dict = field(default_factory=dict, repr=False, compare=False)
    _depot_reach_cache: dict = field(default_factory=dict, repr=False, compare=False)
    _turn_succ_cache: dict = field(default_factory=dict, repr=False, compare=False)
    _vis_decay_cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def num_cells(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def num_agents(self) -> int:
        return len(self.agents)

    def coords(self) -> np.ndarray:
        """Return cached (N, 2) geometric centers (x_r, y_r) matching cell_size."""
        if self._coords_cache is None:
            rows = np.arange(self.grid_h, dtype=np.float32)
            cols = np.arange(self.grid_w, dtype=np.float32)
            rr, cc = np.meshgrid(rows, cols, indexing="ij")
            x = (cc.reshape(-1) + 0.5) * self.cell_size
            y = (rr.reshape(-1) + 0.5) * self.cell_size
            self._coords_cache = np.stack([x, y], axis=-1)
        return self._coords_cache

    def agent_tables(self, k: int) -> AgentSparseTables:
        return self.type_tables[self.agents[k].agent_type]

    def step_weights(self) -> np.ndarray:
        """Return (T,) step weights c_t = discount^t."""
        if self.discount == 1.0:
            return np.ones(self.horizon, dtype=np.float64)
        return np.power(self.discount, np.arange(self.horizon, dtype=np.float64))

    def numba_pack(self) -> dict:
        """Lazily pack per-type tables & CSR arrays into contiguous arrays for Numba JIT kernels."""
        if self._numba_pack_cache is not None:
            return self._numba_pack_cache

        num_types = len(self.type_tables)
        N = self.num_cells
        max_A = max(tbl.acc_nbrs.shape[1] for tbl in self.type_tables)
        max_V = max(tbl.vis_nbrs.shape[1] for tbl in self.type_tables)

        acc_nbrs_all = np.full((num_types, N, max_A), -1, dtype=np.int32)
        acc_deg_all = np.zeros((num_types, N), dtype=np.int32)
        rev_acc_nbrs_all = np.full((num_types, N, max_A), -1, dtype=np.int32)
        rev_acc_deg_all = np.zeros((num_types, N), dtype=np.int32)
        vis_nbrs_all = np.full((num_types, N, max_V), -1, dtype=np.int32)
        vis_w_all = np.zeros((num_types, N, max_V), dtype=np.float32)
        vis_deg_all = np.zeros((num_types, N), dtype=np.int32)

        for at, tbl in enumerate(self.type_tables):
            da = tbl.acc_nbrs.shape[1]
            dv = tbl.vis_nbrs.shape[1]
            acc_nbrs_all[at, :, :da] = tbl.acc_nbrs
            acc_deg_all[at] = tbl.acc_deg
            rev_acc_nbrs_all[at, :, :da] = tbl.rev_acc_nbrs
            rev_acc_deg_all[at] = tbl.rev_acc_deg
            vis_nbrs_all[at, :, :dv] = tbl.vis_nbrs
            vis_w_all[at, :, :dv] = tbl.vis_w
            vis_deg_all[at] = tbl.vis_deg

        M = self.M_csr.tocsr()
        MT = self.MT_csr.tocsr()
        pack = dict(
            max_A=max_A,
            max_V=max_V,
            acc_nbrs_all=acc_nbrs_all,
            acc_deg_all=acc_deg_all,
            rev_acc_nbrs_all=rev_acc_nbrs_all,
            rev_acc_deg_all=rev_acc_deg_all,
            vis_nbrs_all=vis_nbrs_all,
            vis_w_all=vis_w_all,
            vis_deg_all=vis_deg_all,
            agent_types=np.asarray([a.agent_type for a in self.agents], dtype=np.int32),
            agent_Q=np.asarray([a.effort_budget for a in self.agents], dtype=np.int32),
            agent_has_depot=np.asarray([a.depot_cell is not None for a in self.agents], dtype=np.bool_),
            m_indptr=M.indptr.astype(np.int32, copy=False),
            m_indices=M.indices.astype(np.int32, copy=False),
            m_data=M.data.astype(np.float64, copy=False),
            mt_indptr=MT.indptr.astype(np.int32, copy=False),
            mt_indices=MT.indices.astype(np.int32, copy=False),
            mt_data=MT.data.astype(np.float64, copy=False),
            c_weights=self.step_weights(),
            coords64=self.coords().astype(np.float64),
        )
        self._numba_pack_cache = pack
        return pack

    def to_torch_sparse_M(
        self, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert M and M^T to PyTorch sparse CSR tensors for O(N) GPU SpMV."""
        def _csr_to_torch(mat: sparse.csr_matrix) -> torch.Tensor:
            mat = mat.tocsr()
            crow = torch.from_numpy(mat.indptr.astype(np.int64)).to(device)
            col = torch.from_numpy(mat.indices.astype(np.int64)).to(device)
            val = torch.from_numpy(mat.data).to(device=device, dtype=dtype)
            return torch.sparse_csr_tensor(crow, col, val, size=mat.shape, device=device, dtype=dtype)

        return _csr_to_torch(self.M_csr), _csr_to_torch(self.MT_csr)


def build_agent_sparse_tables(
    grid_h: int,
    grid_w: int,
    cell_size: float,
    obstacle_mask: np.ndarray,
    alpha: float,
    nu: float,
    sensor_gain: float = 1.0,
    elevation: Optional[np.ndarray] = None,
    altitude_agl: float = 0.0,
    fov_half_angle_deg: float = 90.0,
    check_2d_obstacle_los: bool = False,
) -> AgentSparseTables:
    """Build O(N * deg) sparse accessibility and visibility tables.

    Supports both:
      - Standard 2D OSPV (NGASP / Wen): W(s, r) = sensor_gain * (nu - d(s, r)) / cell_area
      - 2.5D Uneven-Terrain DEM (S1 bridge): 3D ray-cast LoS occlusion over elevation z_T(r),
        plus conical/pyramidal FoV angle filtering and slant-range attenuation.
    """
    N = grid_h * grid_w
    obs_2d = obstacle_mask.reshape(grid_h, grid_w)
    cell_area = cell_size * cell_size

    # Precompute integer grid offsets within alpha and nu
    r_acc = int(np.ceil(alpha / cell_size))
    acc_offsets: List[Tuple[int, int, float]] = []
    for dr in range(-r_acc, r_acc + 1):
        for dc in range(-r_acc, r_acc + 1):
            dist = float(np.hypot(dr, dc) * cell_size)
            if dist <= alpha + 1e-9:
                acc_offsets.append((dr, dc, dist))

    r_vis = int(np.ceil(nu / cell_size))
    vis_offsets: List[Tuple[int, int, float]] = []
    for dr in range(-r_vis, r_vis + 1):
        for dc in range(-r_vis, r_vis + 1):
            dist = float(np.hypot(dr, dc) * cell_size)
            if dist <= nu + 1e-9:
                vis_offsets.append((dr, dc, dist))

    max_deg_A = max(1, len(acc_offsets))
    max_deg_V = max(1, len(vis_offsets))

    acc_nbrs = np.full((N, max_deg_A), -1, dtype=np.int32)
    acc_deg = np.zeros(N, dtype=np.int32)
    acc_edge_id = np.full((N, max_deg_A), -1, dtype=np.int32)
    vis_nbrs = np.full((N, max_deg_V), -1, dtype=np.int32)
    vis_w = np.zeros((N, max_deg_V), dtype=np.float32)
    vis_deg = np.zeros(N, dtype=np.int32)
    vis_total_w = np.zeros(N, dtype=np.float32)

    elev_2d = elevation.reshape(grid_h, grid_w) if elevation is not None else None
    tan_fov = float(np.tan(np.deg2rad(fov_half_angle_deg))) if elevation is not None else np.inf

    edge_src_list: List[int] = []
    edge_dst_list: List[int] = []
    edge_dist_list: List[float] = []

    def _has_los_2d(r0: int, c0: int, r1: int, c1: int) -> bool:
        steps = max(abs(r1 - r0), abs(c1 - c0))
        if steps <= 1:
            return True
        for st in range(1, steps):
            frac = st / steps
            ri = int(round(r0 + frac * (r1 - r0)))
            ci = int(round(c0 + frac * (c1 - c0)))
            if obs_2d[ri, ci]:
                return False
        return True

    def _has_los_25d(r0: int, c0: int, z_uav: float, r1: int, c1: int, z_tgt: float) -> bool:
        """Exact ray-march line-of-sight check over 2.5D elevation heightfield z_T."""
        steps = max(abs(r1 - r0), abs(c1 - c0)) * 2
        if steps <= 1:
            return True
        for st in range(1, steps):
            frac = st / steps
            rf = r0 + frac * (r1 - r0)
            cf = c0 + frac * (c1 - c0)
            ri = int(round(rf))
            ci = int(round(cf))
            z_ray = z_uav + frac * (z_tgt - z_uav)
            # Terrain self-occlusion check
            if elev_2d[ri, ci] > z_ray + 1e-4:
                return False
            if obs_2d[ri, ci]:
                return False
        return True

    for r0 in range(grid_h):
        for c0 in range(grid_w):
            s = r0 * grid_w + c0
            if obs_2d[r0, c0]:
                continue

            # Accessibility neighbors (always includes self s)
            k_a = 0
            for dr, dc, dist in acc_offsets:
                r1, c1 = r0 + dr, c0 + dc
                if 0 <= r1 < grid_h and 0 <= c1 < grid_w and not obs_2d[r1, c1]:
                    dst = r1 * grid_w + c1
                    eid = len(edge_src_list)
                    acc_nbrs[s, k_a] = dst
                    acc_edge_id[s, k_a] = eid
                    edge_src_list.append(s)
                    edge_dst_list.append(dst)
                    edge_dist_list.append(dist)
                    k_a += 1
            acc_deg[s] = k_a

            # Visibility neighbors
            k_v = 0
            w_sum = 0.0
            z_uav = float(elev_2d[r0, c0] + altitude_agl) if elev_2d is not None else 0.0
            for dr, dc, h_dist in vis_offsets:
                r1, c1 = r0 + dr, c0 + dc
                if 0 <= r1 < grid_h and 0 <= c1 < grid_w and not obs_2d[r1, c1]:
                    if elev_2d is not None:
                        z_tgt = float(elev_2d[r1, c1])
                        dz = z_uav - z_tgt
                        if dz <= 0.0:
                            continue  # target above UAV
                        # Conical/pyramidal FoV check
                        if h_dist > dz * tan_fov + 1e-9:
                            continue
                        if not _has_los_25d(r0, c0, z_uav, r1, c1, z_tgt):
                            continue
                        slant = float(np.hypot(h_dist, dz))
                        slant_max = float(np.hypot(nu, altitude_agl)) + 1e-6
                        w_val = sensor_gain * max(0.0, slant_max - slant) / cell_area
                        # Also attenuate gently by grazing angle cos(theta) = dz / slant
                        w_val *= dz / max(slant, 1e-6)
                    else:
                        if check_2d_obstacle_los and not _has_los_2d(r0, c0, r1, c1):
                            continue
                        w_val = sensor_gain * (nu - h_dist) / cell_area
                    if w_val > 1e-9:
                        vis_nbrs[s, k_v] = r1 * grid_w + c1
                        vis_w[s, k_v] = w_val
                        w_sum += w_val
                        k_v += 1
            vis_deg[s] = k_v
            vis_total_w[s] = w_sum

    # Trim padding columns to actual max degrees for tight cache locality
    actual_max_A = max(1, int(acc_deg.max()))
    actual_max_V = max(1, int(vis_deg.max()))
    acc_nbrs = acc_nbrs[:, :actual_max_A].copy()
    acc_edge_id = acc_edge_id[:, :actual_max_A].copy()
    vis_nbrs = vis_nbrs[:, :actual_max_V].copy()
    vis_w = vis_w[:, :actual_max_V].copy()

    # For undirected accessibility radius alpha, reverse accessibility == accessibility
    return AgentSparseTables(
        acc_nbrs=acc_nbrs,
        acc_deg=acc_deg,
        rev_acc_nbrs=acc_nbrs.copy(),
        rev_acc_deg=acc_deg.copy(),
        edge_src=np.asarray(edge_src_list, dtype=np.int32),
        edge_dst=np.asarray(edge_dst_list, dtype=np.int32),
        edge_dist=np.asarray(edge_dist_list, dtype=np.float32),
        vis_nbrs=vis_nbrs,
        vis_w=vis_w,
        vis_deg=vis_deg,
        vis_total_w=vis_total_w,
        acc_edge_id=acc_edge_id,
    )
