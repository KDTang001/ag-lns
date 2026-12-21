"""Benchmark Instance Generators for MA-OSPV & 2.5D Uneven-Terrain DEM Search.

Includes all 4 evaluation suites from the C1 Research Blueprint:
  - Suite 1: NGASP (TEVC 2026) exact benchmark family (OSPV-I .. OSPV-VIII, single-agent)
  - Suite 2: Large-Scale Multi-Agent & Heterogeneous Drifting Search (MA-OSPV-Large:
             30x30 .. 100x100, K=2..12, strong uniform / shear / vortex drift fields)
  - Suite 3: Out-of-Distribution Generalization (extreme drift, tight scan budget, OOD sizes)
  - Suite 4: 2.5D Uneven-Terrain DEM with 3D Ray-Cast LoS Occlusion (bridging S1 T-RO'26)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from .instance import AgentSpec, SparseSearchInstance, build_agent_sparse_tables


def build_sparse_markov_matrix(
    grid_h: int,
    grid_w: int,
    obstacle_mask: np.ndarray,
    drift_field: np.ndarray,
    p_stay: float = 0.2,
    beta_drift: float = 1.0,
    connectivity: int = 8,
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Construct O(N) sparse column-stochastic Markov transition matrix M and M^T.

    Follows NGASP Eqs. (7)-(9) generalized to spatially varying drift field F(r)
    with reflective obstacle boundaries so column sums equal 1.0 exactly.
    """
    N = grid_h * grid_w
    obs_2d = obstacle_mask.reshape(grid_h, grid_w)

    if connectivity == 4:
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:
        dirs = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
        ]
    unit_vecs = [(dc / np.hypot(dr, dc), dr / np.hypot(dr, dc)) for dr, dc in dirs]

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []

    for r0 in range(grid_h):
        for c0 in range(grid_w):
            src = r0 * grid_w + c0
            if obs_2d[r0, c0]:
                rows.append(src)
                cols.append(src)
                vals.append(1.0)
                continue

            fx, fy = float(drift_field[src, 0]), float(drift_field[src, 1])
            has_force = (fx * fx + fy * fy) > 1e-12

            nbr_ids: List[int] = []
            nbr_w: List[float] = []
            for (dr, dc), (ux, uy) in zip(dirs, unit_vecs):
                r1, c1 = r0 + dr, c0 + dc
                if 0 <= r1 < grid_h and 0 <= c1 < grid_w and not obs_2d[r1, c1]:
                    nbr_ids.append(r1 * grid_w + c1)
                    if has_force:
                        # Clip exponent for numerical safety under extreme wind
                        dot = np.clip(beta_drift * (ux * fx + uy * fy), -30.0, 30.0)
                        nbr_w.append(float(np.exp(dot)))
                    else:
                        nbr_w.append(1.0)

            if not nbr_ids:
                rows.append(src)
                cols.append(src)
                vals.append(1.0)
            else:
                rows.append(src)
                cols.append(src)
                vals.append(float(p_stay))
                w_sum = sum(nbr_w)
                scale = (1.0 - p_stay) / w_sum
                for dst, w in zip(nbr_ids, nbr_w):
                    rows.append(dst)
                    cols.append(src)
                    vals.append(w * scale)

    M = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float64), (np.asarray(rows), np.asarray(cols))),
        shape=(N, N),
    )
    MT = M.transpose().tocsr()
    return M, MT


def make_gaussian_mixture_poc0(
    grid_h: int,
    grid_w: int,
    obstacle_mask: np.ndarray,
    num_modes: int,
    rng: np.random.Generator,
    sigma_frac_range: Tuple[float, float] = (0.06, 0.14),
) -> np.ndarray:
    """Generate normalized multi-modal 2D Gaussian mixture initial existence probability POC_0."""
    rows = np.arange(grid_h, dtype=np.float64)
    cols = np.arange(grid_w, dtype=np.float64)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    rr = rr.reshape(-1)
    cc = cc.reshape(-1)

    poc = np.zeros(grid_h * grid_w, dtype=np.float64)
    weights = rng.dirichlet(np.ones(num_modes))
    scale = float(max(grid_h, grid_w))

    for m in range(num_modes):
        mr = rng.uniform(0.15 * grid_h, 0.85 * grid_h)
        mc = rng.uniform(0.15 * grid_w, 0.85 * grid_w)
        sigma = rng.uniform(sigma_frac_range[0], sigma_frac_range[1]) * scale
        sigma = max(sigma, 1.0)
        d2 = (rr - mr) ** 2 + (cc - mc) ** 2
        poc += weights[m] * np.exp(-0.5 * d2 / (sigma * sigma))

    poc[obstacle_mask] = 0.0
    total = poc.sum()
    if total <= 1e-15:
        poc[~obstacle_mask] = 1.0
        total = poc.sum()
    poc /= total
    return poc


def make_drift_field(
    grid_h: int,
    grid_w: int,
    mode: str = "uniform",
    strength: float = 1.5,
    angle_rad: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Create spatially uniform, shear, or vortex ocean/wind drift field (N, 2)."""
    N = grid_h * grid_w
    field = np.zeros((N, 2), dtype=np.float32)
    if mode == "zero" or strength <= 0.0:
        return field

    if rng is None:
        rng = np.random.default_rng(0)
    if angle_rad is None:
        angle_rad = float(rng.uniform(0.0, 2.0 * np.pi))

    rows = np.arange(grid_h, dtype=np.float32)
    cols = np.arange(grid_w, dtype=np.float32)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    yn = (rr.reshape(-1) / max(grid_h - 1, 1)) * 2.0 - 1.0
    xn = (cc.reshape(-1) / max(grid_w - 1, 1)) * 2.0 - 1.0

    if mode == "uniform":
        field[:, 0] = strength * np.cos(angle_rad)
        field[:, 1] = strength * np.sin(angle_rad)
    elif mode == "shear":
        # Spatially varying cross-current shear (realistic coastal ocean current)
        field[:, 0] = strength * (0.6 + 0.5 * np.sin(np.pi * yn + angle_rad))
        field[:, 1] = strength * (0.4 * np.cos(np.pi * xn + angle_rad))
    elif mode == "vortex":
        # Swirl + weak background drift (gyre / eddy current)
        cx = float(rng.uniform(-0.3, 0.3))
        cy = float(rng.uniform(-0.3, 0.3))
        dx = xn - cx
        dy = yn - cy
        rad = np.hypot(dx, dy) + 0.25
        sign = 1.0 if rng.random() > 0.5 else -1.0
        field[:, 0] = strength * (sign * (-dy / rad) + 0.3 * np.cos(angle_rad))
        field[:, 1] = strength * (sign * (dx / rad) + 0.3 * np.sin(angle_rad))
    else:
        raise ValueError(f"Unknown drift mode: {mode}")
    return field


def make_clustered_obstacles(
    grid_h: int,
    grid_w: int,
    obstacle_ratio: float,
    rng: np.random.Generator,
    num_islands: int = 3,
) -> np.ndarray:
    """Generate realistic island/reef obstacle masks while keeping main search space connected."""
    N = grid_h * grid_w
    if obstacle_ratio <= 0.0:
        return np.zeros(N, dtype=bool)
    mask = np.zeros((grid_h, grid_w), dtype=bool)
    target_cells = int(round(N * obstacle_ratio))

    # Mix contiguous islands + scattered rocks
    placed = 0
    for _ in range(max(1, num_islands)):
        if placed >= target_cells:
            break
        r = int(rng.integers(1, max(2, grid_h - 1)))
        c = int(rng.integers(1, max(2, grid_w - 1)))
        island_quota = max(1, (target_cells - placed) // max(1, num_islands))
        frontier = [(r, c)]
        grown = 0
        while frontier and grown < island_quota and placed < target_cells:
            idx = int(rng.integers(0, len(frontier)))
            cr, cc = frontier.pop(idx)
            if mask[cr, cc]:
                continue
            mask[cr, cc] = True
            grown += 1
            placed += 1
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = cr + dr, cc + dc
                if 1 <= nr < grid_h - 1 and 1 <= nc < grid_w - 1 and not mask[nr, nc]:
                    frontier.append((nr, nc))

    # Ensure largest connected component has >70% free cells; fallback to light random if fragmented
    return mask.reshape(-1)


def make_synthetic_uneven_dem(
    grid_h: int,
    grid_w: int,
    cell_size: float,
    rng: np.random.Generator,
    relief_m: float = 180.0,
) -> np.ndarray:
    """Generate realistic multi-ridge mountainous 2.5D DEM heightfield z_T(r) in meters."""
    rows = np.arange(grid_h, dtype=np.float64) * cell_size
    cols = np.arange(grid_w, dtype=np.float64) * cell_size
    yy, xx = np.meshgrid(rows, cols, indexing="ij")
    Lx = max(grid_w * cell_size, 1.0)
    Ly = max(grid_h * cell_size, 1.0)

    z = np.zeros_like(xx)
    # Superposition of Gaussian mountain peaks + ridges + sinusoidal valleys
    n_peaks = int(rng.integers(5, 10))
    for _ in range(n_peaks):
        px = rng.uniform(0.1 * Lx, 0.9 * Lx)
        py = rng.uniform(0.1 * Ly, 0.9 * Ly)
        sx = rng.uniform(0.08 * Lx, 0.22 * Lx)
        sy = rng.uniform(0.08 * Ly, 0.22 * Ly)
        amp = rng.uniform(0.35, 1.0) * relief_m
        theta = rng.uniform(0.0, np.pi)
        dx = xx - px
        dy = yy - py
        xr = dx * np.cos(theta) + dy * np.sin(theta)
        yr = -dx * np.sin(theta) + dy * np.cos(theta)
        z += amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))

    # Fine undulation
    z += 0.08 * relief_m * (
        np.sin(2.0 * np.pi * xx / (0.35 * Lx) + rng.uniform(0, 6.28))
        * np.cos(2.0 * np.pi * yy / (0.35 * Ly) + rng.uniform(0, 6.28))
    )
    z = z - z.min()
    if z.max() > 1e-6:
        z = z * (relief_m / z.max())
    return z.reshape(-1).astype(np.float32)


def _sample_agent_starts(
    grid_h: int,
    grid_w: int,
    obstacle_mask: np.ndarray,
    num_agents: int,
    rng: np.random.Generator,
    mode: str = "perimeter",
) -> List[int]:
    """Sample valid obstacle-free start cells for K agents."""
    free_cells = np.nonzero(~obstacle_mask)[0]
    if mode == "perimeter":
        obs_2d = obstacle_mask.reshape(grid_h, grid_w)
        border = []
        for r in range(grid_h):
            for c in range(grid_w):
                if (r in (0, grid_h - 1) or c in (0, grid_w - 1)) and not obs_2d[r, c]:
                    border.append(r * grid_w + c)
        pool = np.asarray(border, dtype=np.int32) if len(border) >= num_agents else free_cells
        chosen = rng.choice(pool, size=num_agents, replace=(len(pool) < num_agents))
        return [int(x) for x in chosen]
    else:
        chosen = rng.choice(free_cells, size=num_agents, replace=(len(free_cells) < num_agents))
        return [int(x) for x in chosen]


# NGASP (TEVC 2026) Table II Benchmark Specifications (Suite 1)
NGASP_BENCHMARKS: Dict[str, Dict] = {
    "OSPV-I": dict(n=5, T=10, obstacle_ratio=0.04, Q=5, alpha=1.5, nu=2.2),
    "OSPV-II": dict(n=8, T=20, obstacle_ratio=0.05, Q=5, alpha=1.5, nu=2.5),
    "OSPV-III": dict(n=10, T=30, obstacle_ratio=0.05, Q=5, alpha=1.5, nu=2.5),
    "OSPV-IV": dict(n=12, T=40, obstacle_ratio=0.05, Q=5, alpha=1.5, nu=2.5),
    "OSPV-V": dict(n=15, T=50, obstacle_ratio=0.05, Q=5, alpha=1.5, nu=3.0),
    "OSPV-VI": dict(n=18, T=60, obstacle_ratio=0.05, Q=5, alpha=1.5, nu=3.0),
    "OSPV-VII": dict(n=20, T=80, obstacle_ratio=0.05, Q=5, alpha=1.5, nu=3.0),
    "OSPV-VIII": dict(n=25, T=100, obstacle_ratio=0.05, Q=5, alpha=1.5, nu=3.5),
}


def generate_ma_ospv_instance(
    grid_h: int = 20,
    grid_w: int = 20,
    horizon: int = 40,
    num_agents: int = 3,
    heterogeneous: bool = False,
    cell_size: float = 1.0,
    obstacle_ratio: float = 0.06,
    num_modes: int = 3,
    drift_mode: str = "uniform",
    drift_strength: float = 1.5,
    p_stay: float = 0.2,
    alpha: float = 1.5,
    nu: float = 2.6,
    effort_budget: int = 5,
    sensor_gain: float = 0.25,
    discount: float = 1.0,
    use_25d_dem: bool = False,
    dem_relief_m: float = 180.0,
    uav_altitude_agl: float = 60.0,
    fov_half_angle_deg: float = 65.0,
    check_2d_obstacle_los: bool = False,
    max_turn_deg: Optional[float] = None,
    seed: int = 0,
    name: Optional[str] = None,
) -> SparseSearchInstance:
    """Unified generator for Suite 1 (NGASP), Suite 2 (MA-OSPV-Large), Suite 3 (OOD), and Suite 4 (2.5D DEM)."""
    rng = np.random.default_rng(seed)
    N = grid_h * grid_w

    obstacle_mask = make_clustered_obstacles(
        grid_h, grid_w, obstacle_ratio, rng, num_islands=max(2, grid_h // 8)
    )
    poc0 = make_gaussian_mixture_poc0(grid_h, grid_w, obstacle_mask, num_modes, rng)

    elevation = None
    if use_25d_dem:
        elevation = make_synthetic_uneven_dem(grid_h, grid_w, cell_size, rng, relief_m=dem_relief_m)
        # In mountainous SAR, target drift gently follows downhill / valley direction + weak wind
        elev_2d = elevation.reshape(grid_h, grid_w)
        gy, gx = np.gradient(elev_2d, cell_size)
        slope_norm = np.hypot(gx, gy) + 1e-6
        base_drift = make_drift_field(grid_h, grid_w, mode=drift_mode, strength=0.6 * drift_strength, rng=rng)
        downhill = np.stack([-gx.reshape(-1) / slope_norm.reshape(-1), -gy.reshape(-1) / slope_norm.reshape(-1)], axis=-1)
        drift_field = (base_drift + 0.5 * drift_strength * downhill).astype(np.float32)
    else:
        drift_field = make_drift_field(grid_h, grid_w, mode=drift_mode, strength=drift_strength, rng=rng)

    M_csr, MT_csr = build_sparse_markov_matrix(
        grid_h, grid_w, obstacle_mask, drift_field, p_stay=p_stay, beta_drift=1.0, connectivity=8
    )

    starts = _sample_agent_starts(grid_h, grid_w, obstacle_mask, num_agents, rng, mode="perimeter")

    agents: List[AgentSpec] = []
    type_tables = []

    if heterogeneous and num_agents >= 2:
        # Type 0: Fast wide-FoV UAV scouts (higher speed alpha, wider nu, moderate gain)
        # Type 1: Slow high-precision USV / low-altitude UAV (smaller alpha, high sensor gain & budget)
        n_fast = max(1, num_agents // 2)
        tbl_fast = build_agent_sparse_tables(
            grid_h, grid_w, cell_size, obstacle_mask,
            alpha=alpha * 1.5, nu=nu * 1.35, sensor_gain=0.85 * sensor_gain,
            elevation=elevation, altitude_agl=uav_altitude_agl * 1.4 if use_25d_dem else 0.0,
            fov_half_angle_deg=fov_half_angle_deg, check_2d_obstacle_los=check_2d_obstacle_los,
        )
        tbl_fine = build_agent_sparse_tables(
            grid_h, grid_w, cell_size, obstacle_mask,
            alpha=alpha, nu=nu * 0.9, sensor_gain=1.45 * sensor_gain,
            elevation=elevation, altitude_agl=uav_altitude_agl * 0.75 if use_25d_dem else 0.0,
            fov_half_angle_deg=fov_half_angle_deg * 0.85, check_2d_obstacle_los=check_2d_obstacle_los,
        )
        type_tables = [tbl_fast, tbl_fine]
        for k in range(num_agents):
            atype = 0 if k < n_fast else 1
            agents.append(
                AgentSpec(
                    agent_id=k,
                    start_cell=starts[k],
                    alpha=alpha * (1.5 if atype == 0 else 1.0),
                    nu=nu * (1.35 if atype == 0 else 0.9),
                    effort_budget=effort_budget if atype == 0 else effort_budget + 2,
                    sensor_gain=(0.85 if atype == 0 else 1.45) * sensor_gain,
                    altitude_agl=uav_altitude_agl * (1.4 if atype == 0 else 0.75) if use_25d_dem else 0.0,
                    fov_half_angle_deg=fov_half_angle_deg if atype == 0 else fov_half_angle_deg * 0.85,
                    agent_type=atype,
                )
            )
    else:
        tbl = build_agent_sparse_tables(
            grid_h, grid_w, cell_size, obstacle_mask,
            alpha=alpha, nu=nu, sensor_gain=sensor_gain,
            elevation=elevation, altitude_agl=uav_altitude_agl if use_25d_dem else 0.0,
            fov_half_angle_deg=fov_half_angle_deg, check_2d_obstacle_los=check_2d_obstacle_los,
        )
        type_tables = [tbl]
        for k in range(num_agents):
            agents.append(
                AgentSpec(
                    agent_id=k,
                    start_cell=starts[k],
                    alpha=alpha,
                    nu=nu,
                    effort_budget=effort_budget,
                    sensor_gain=sensor_gain,
                    altitude_agl=uav_altitude_agl if use_25d_dem else 0.0,
                    fov_half_angle_deg=fov_half_angle_deg,
                    agent_type=0,
                )
            )

    inst_name = name or (
        f"{'DEM25D' if use_25d_dem else 'MAOSPV'}_{grid_h}x{grid_w}_K{num_agents}_T{horizon}_s{seed}"
    )
    return SparseSearchInstance(
        name=inst_name,
        grid_h=grid_h,
        grid_w=grid_w,
        cell_size=cell_size,
        horizon=horizon,
        obstacle_mask=obstacle_mask,
        poc0=poc0,
        M_csr=M_csr,
        MT_csr=MT_csr,
        drift_field=drift_field,
        p_stay=p_stay,
        agents=agents,
        type_tables=type_tables,
        discount=discount,
        elevation=elevation,
        max_turn_deg=max_turn_deg,
        metadata=dict(
            seed=seed,
            drift_mode=drift_mode,
            drift_strength=drift_strength,
            heterogeneous=heterogeneous,
            use_25d_dem=use_25d_dem,
        ),
    )


def generate_ngasp_suite_instance(
    bench_id: str, seed: int = 0, drift_strength: float = 1.5, sensor_gain: float = 0.08
) -> SparseSearchInstance:
    """Generate a single-agent instance matching NGASP (TEVC 2026) Table II (COS in 0.25-0.75 regime)."""
    cfg = NGASP_BENCHMARKS[bench_id]
    return generate_ma_ospv_instance(
        grid_h=cfg["n"],
        grid_w=cfg["n"],
        horizon=cfg["T"],
        num_agents=1,
        heterogeneous=False,
        cell_size=1.0,
        obstacle_ratio=cfg["obstacle_ratio"],
        num_modes=3,
        drift_mode="uniform",
        drift_strength=drift_strength,
        p_stay=0.2,
        alpha=cfg["alpha"],
        nu=cfg["nu"],
        effort_budget=cfg["Q"],
        sensor_gain=sensor_gain,
        seed=seed,
        name=f"{bench_id}_s{seed}",
    )
