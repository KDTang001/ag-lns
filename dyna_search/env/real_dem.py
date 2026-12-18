"""Real NASA/USGS SRTM 30m DEM terrain benchmark suite & 3D LoS counterfactual evaluators.

Provides:
  - Packaged real SRTMGL1 v003 (~30m) terrain patches for:
      * Real-A: Mountain Canyon (Grand Canyon N36W113) -> 3D LoS occlusion
      * Real-B: Rolling Hills & Ridges (Blue Ridge N35W083) -> Multi-agent coordination
      * Real-C: Complex Alpine Mountain (Colorado Rockies N39W106) -> Heading-turn & effort co-opt
  - Exact paired counterfactual evaluation (`evaluate_plan_under_true_los`) separating
    wasted scan effort from trajectory sub-optimality under occlusion.
  - Fleet spatial dispersion & FoV non-overlap coordination metrics (`compute_fleet_coordination_metrics`).

Simulation boundary note: terrain heightfields z_T(r) are genuine NASA SRTMGL1 measurements,
while target priors POC_0, Markov drift M, UAV kinematics, and the Poisson conical sensor
model W(s, r) remain simulated.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .adjoint import backward_adjoint, forward_belief, optimal_effort_discrete
from .generators import (
    _sample_agent_starts,
    build_sparse_markov_matrix,
    make_drift_field,
    make_gaussian_mixture_poc0,
)
from .instance import (
    AgentSparseTables,
    AgentSpec,
    SparseSearchInstance,
    build_agent_sparse_tables,
)

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_NPZ_PATH = os.path.join(_DATA_DIR, "real_dem_srtm_patches.npz")
_MANIFEST_PATH = os.path.join(_DATA_DIR, "real_dem_manifest.json")

REAL_DEM_GROUP_CONFIGS: Dict[str, Dict[str, Any]] = {
    "Real-A": {
        "suite_name": "Real-A_Canyon_GrandCanyon",
        "terrain_type": "Mountain Canyon",
        "purpose": "3D LoS Terrain Occlusion",
        "seed_base": 7100,
        "K": 3,
        "T": 28,
        "alpha": 43.5,
        "nu": 165.0,
        "uav_altitude_agl": 58.0,
        "fov_half_angle_deg": 74.0,
        "effort_budget": 10,
        "sensor_gain": 5.8,
        "max_turn_deg": 60.0,
        "scenarios": [
            {"num_modes": 5, "sigma_frac_range": (0.08, 0.16), "valley_bias": 1.2, "drift_mode": "uniform", "drift_strength": 1.8, "p_stay": 0.25},
            {"num_modes": 6, "sigma_frac_range": (0.07, 0.15), "valley_bias": 0.6, "drift_mode": "shear", "drift_strength": 2.4, "p_stay": 0.20},
            {"num_modes": 4, "sigma_frac_range": (0.06, 0.13), "valley_bias": 1.6, "drift_mode": "vortex", "drift_strength": 2.1, "p_stay": 0.18},
        ],
    },
    "Real-B": {
        "suite_name": "Real-B_Hills_BlueRidge",
        "terrain_type": "Rolling Hills & Ridges",
        "purpose": "Multi-Agent Spatial Coordination",
        "seed_base": 7200,
        "K": 4,
        "T": 30,
        "alpha": 43.5,
        "nu": 165.0,
        "uav_altitude_agl": 50.0,
        "fov_half_angle_deg": 75.0,
        "effort_budget": 8,
        "sensor_gain": 4.6,
        "max_turn_deg": 60.0,
        "scenarios": [
            {"num_modes": 6, "sigma_frac_range": (0.08, 0.15), "valley_bias": 0.5, "drift_mode": "vortex", "drift_strength": 2.0, "p_stay": 0.22},
            {"num_modes": 7, "sigma_frac_range": (0.07, 0.14), "valley_bias": 0.2, "drift_mode": "shear", "drift_strength": 2.6, "p_stay": 0.18},
            {"num_modes": 5, "sigma_frac_range": (0.08, 0.16), "valley_bias": 0.9, "drift_mode": "uniform", "drift_strength": 2.3, "p_stay": 0.20},
        ],
    },
    "Real-C": {
        "suite_name": "Real-C_Alpine_Rockies",
        "terrain_type": "Complex Alpine Mountain",
        "purpose": "Joint Heading-Turn & Effort Optimization",
        "seed_base": 7300,
        "K": 4,
        "T": 28,
        "alpha": 43.5,
        "nu": 165.0,
        "uav_altitude_agl": 55.0,
        "fov_half_angle_deg": 73.0,
        "effort_budget": 6,
        "sensor_gain": 5.2,
        "max_turn_deg": 55.0,
        "scenarios": [
            {"num_modes": 5, "sigma_frac_range": (0.08, 0.15), "valley_bias": 0.8, "drift_mode": "uniform", "drift_strength": 2.2, "p_stay": 0.22},
            {"num_modes": 6, "sigma_frac_range": (0.07, 0.14), "valley_bias": 0.5, "drift_mode": "shear", "drift_strength": 2.8, "p_stay": 0.15},
            {"num_modes": 4, "sigma_frac_range": (0.07, 0.14), "valley_bias": 1.1, "drift_mode": "vortex", "drift_strength": 2.4, "p_stay": 0.20},
        ],
    },
}


@lru_cache(maxsize=1)
def load_real_dem_manifest() -> Dict[str, Any]:
    """Load real SRTM DEM provenance manifest."""
    with open(_MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _load_patch_archive() -> Dict[str, np.ndarray]:
    with np.load(_NPZ_PATH) as zf:
        return {k: zf[k].astype(np.float32) for k in zf.files}


def load_real_dem_patch(group: str, crop_idx: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return `(grid_h, grid_w)` float32 metric elevation patch (m) and metadata dict."""
    manifest = load_real_dem_manifest()
    if group not in manifest["groups"]:
        raise KeyError(f"Unknown real DEM group '{group}'")
    patches = manifest["groups"][group]["patches"]
    if not (0 <= crop_idx < len(patches)):
        raise IndexError(f"crop_idx={crop_idx} out of range [0, {len(patches)})")
    rec = patches[crop_idx]
    arr = _load_patch_archive()[rec["patch_id"]].copy()
    return arr, dict(rec)


@lru_cache(maxsize=16)
def _cached_flat_type_tables(
    grid_h: int,
    grid_w: int,
    cell_size: float,
    alpha: float,
    nu: float,
    sensor_gain: float,
    altitude_agl: float,
    fov_half_angle_deg: float,
) -> Tuple[AgentSparseTables, AgentSparseTables]:
    obs = np.zeros(grid_h * grid_w, dtype=bool)
    z_zero = np.zeros(grid_h * grid_w, dtype=np.float32)
    t0 = build_agent_sparse_tables(
        grid_h, grid_w, cell_size, obs,
        alpha=alpha * 1.5, nu=nu * 1.25, sensor_gain=0.85 * sensor_gain,
        elevation=z_zero, altitude_agl=altitude_agl * 1.15, fov_half_angle_deg=fov_half_angle_deg,
    )
    t1 = build_agent_sparse_tables(
        grid_h, grid_w, cell_size, obs,
        alpha=alpha, nu=nu * 0.95, sensor_gain=1.45 * sensor_gain,
        elevation=z_zero, altitude_agl=altitude_agl * 0.9, fov_half_angle_deg=fov_half_angle_deg * 0.95,
    )
    return t0, t1


@lru_cache(maxsize=32)
def _cached_real_type_tables(group: str, crop_idx: int) -> Tuple[AgentSparseTables, AgentSparseTables]:
    cfg = REAL_DEM_GROUP_CONFIGS[group]
    manifest = load_real_dem_manifest()
    H, W = int(manifest["grid_h"]), int(manifest["grid_w"])
    cell_m = float(manifest["cell_size_m"])
    elev2d, _ = load_real_dem_patch(group, crop_idx)
    elev_flat = elev2d.reshape(-1)
    obs = np.zeros(H * W, dtype=bool)
    alpha = float(cfg["alpha"])
    nu = float(cfg["nu"])
    gain = float(cfg["sensor_gain"])
    alt = float(cfg["uav_altitude_agl"])
    fov = float(cfg["fov_half_angle_deg"])
    t0 = build_agent_sparse_tables(
        H, W, cell_m, obs,
        alpha=alpha * 1.5, nu=nu * 1.25, sensor_gain=0.85 * gain,
        elevation=elev_flat, altitude_agl=alt * 1.15, fov_half_angle_deg=fov,
    )
    t1 = build_agent_sparse_tables(
        H, W, cell_m, obs,
        alpha=alpha, nu=nu * 0.95, sensor_gain=1.45 * gain,
        elevation=elev_flat, altitude_agl=alt * 0.9, fov_half_angle_deg=fov * 0.95,
    )
    return t0, t1


def generate_real_dem_pair(
    group: str,
    crop_idx: int,
    scenario_idx: int,
) -> Tuple[SparseSearchInstance, SparseSearchInstance]:
    """Build paired `(real_inst, occlusion_blind_inst)` on genuine SRTM patch `(group, crop_idx)`.

    Both instances share identical grid geometry, POC_0, Markov transition matrix M,
    drift field, agent specs, and turn constraint; `real_inst` enforces exact 3D SRTM ray-cast
    LoS self-occlusion whereas `occlusion_blind_inst` uses flat terrain (identical conical FoV
    but zero terrain occlusion) to isolate occlusion-aware planning gains.
    """
    cfg = REAL_DEM_GROUP_CONFIGS[group]
    scen = cfg["scenarios"][scenario_idx]
    manifest = load_real_dem_manifest()
    H, W = int(manifest["grid_h"]), int(manifest["grid_w"])
    cell_m = float(manifest["cell_size_m"])
    N = H * W

    elev2d, patch_meta = load_real_dem_patch(group, crop_idx)
    elev_flat = elev2d.reshape(-1)
    obs = np.zeros(N, dtype=bool)
    seed = int(cfg["seed_base"]) + 20 * int(crop_idx) + int(scenario_idx)
    rng = np.random.default_rng(seed)

    poc0 = make_gaussian_mixture_poc0(
        H, W, obs,
        num_modes=int(scen["num_modes"]),
        rng=rng,
        sigma_frac_range=tuple(scen["sigma_frac_range"]),
    )
    vb = float(scen["valley_bias"])
    if vb > 0.0:
        z_rel = (elev_flat - elev_flat.min()) / max(float(elev_flat.max() - elev_flat.min()), 1.0)
        poc0 = poc0 * np.exp(-vb * z_rel)
        poc0 /= poc0.sum()

    # Mountain search drift: wind/base field + local terrain downhill gradient
    gy, gx = np.gradient(elev2d, cell_m)
    slope_norm = np.hypot(gx, gy) + 1e-6
    dstr = float(scen["drift_strength"])
    base_drift = make_drift_field(H, W, mode=str(scen["drift_mode"]), strength=0.6 * dstr, rng=rng)
    downhill = np.stack([-gx.reshape(-1) / slope_norm.reshape(-1), -gy.reshape(-1) / slope_norm.reshape(-1)], axis=-1)
    drift_field = (base_drift + 0.5 * dstr * downhill).astype(np.float32)

    p_stay = float(scen["p_stay"])
    M_csr, MT_csr = build_sparse_markov_matrix(H, W, obs, drift_field, p_stay=p_stay, beta_drift=1.0, connectivity=8)

    K = int(cfg["K"])
    T = int(cfg["T"])
    starts = _sample_agent_starts(H, W, obs, K, rng, mode="perimeter")
    alpha = float(cfg["alpha"])
    nu = float(cfg["nu"])
    Q = int(cfg["effort_budget"])
    gain = float(cfg["sensor_gain"])
    alt = float(cfg["uav_altitude_agl"])
    fov = float(cfg["fov_half_angle_deg"])
    max_turn = float(cfg["max_turn_deg"])

    nf = max(1, K // 2)
    agents: List[AgentSpec] = []
    for k in range(K):
        at = 0 if k < nf else 1
        agents.append(
            AgentSpec(
                agent_id=k,
                start_cell=starts[k],
                alpha=alpha * (1.5 if at == 0 else 1.0),
                nu=nu * (1.25 if at == 0 else 0.95),
                effort_budget=Q if at == 0 else Q + 2,
                sensor_gain=(0.85 if at == 0 else 1.45) * gain,
                altitude_agl=alt * (1.15 if at == 0 else 0.9),
                fov_half_angle_deg=fov if at == 0 else fov * 0.95,
                agent_type=at,
            )
        )

    real_tables = list(_cached_real_type_tables(group, crop_idx))
    flat_tables = list(_cached_flat_type_tables(H, W, cell_m, alpha, nu, gain, alt, fov))

    type0_occl_pct = 100.0 * (1.0 - float(real_tables[0].vis_deg.sum()) / max(1.0, float(flat_tables[0].vis_deg.sum())))
    type1_occl_pct = 100.0 * (1.0 - float(real_tables[1].vis_deg.sum()) / max(1.0, float(flat_tables[1].vis_deg.sum())))

    meta_common = {
        "group": group,
        "crop_idx": int(crop_idx),
        "scenario_idx": int(scenario_idx),
        "seed": seed,
        "patch": patch_meta,
        "scenario": dict(scen),
        "type0_occl_pct": round(type0_occl_pct, 2),
        "type1_occl_pct": round(type1_occl_pct, 2),
        "heterogeneous": True,
        "simulated_components": "target_poc0,markov_drift,uav_kinematics,poisson_fov_sensor",
        "real_components": "nasa_srtmgl1_30m_elevation,3d_raycast_los_occlusion,terrain_slope_gradient",
    }

    inst_name = f"{group}_c{crop_idx}_s{scenario_idx}_{patch_meta['tile_id']}"
    real_inst = SparseSearchInstance(
        name=inst_name,
        grid_h=H, grid_w=W, cell_size=cell_m, horizon=T,
        obstacle_mask=obs, poc0=poc0, M_csr=M_csr, MT_csr=MT_csr,
        drift_field=drift_field, p_stay=p_stay,
        agents=agents, type_tables=real_tables,
        elevation=elev_flat.copy(), max_turn_deg=max_turn,
        metadata={**meta_common, "occlusion_blind": False},
    )
    blind_inst = SparseSearchInstance(
        name=f"{inst_name}_blind",
        grid_h=H, grid_w=W, cell_size=cell_m, horizon=T,
        obstacle_mask=obs, poc0=poc0, M_csr=M_csr, MT_csr=MT_csr,
        drift_field=drift_field, p_stay=p_stay,
        agents=agents, type_tables=flat_tables,
        elevation=np.zeros(N, dtype=np.float32), max_turn_deg=max_turn,
        metadata={**meta_common, "occlusion_blind": True},
    )
    return real_inst, blind_inst


def build_real_dem_suite(group: str) -> List[Tuple[SparseSearchInstance, SparseSearchInstance]]:
    """Build all 15 `(real_inst, blind_inst)` pairs (5 real crops x 3 target/motion scenarios)."""
    manifest = load_real_dem_manifest()
    n_crops = len(manifest["groups"][group]["patches"])
    n_scen = len(REAL_DEM_GROUP_CONFIGS[group]["scenarios"])
    return [
        generate_real_dem_pair(group, c_idx, s_idx)
        for c_idx in range(n_crops)
        for s_idx in range(n_scen)
    ]


def evaluate_plan_under_true_los(
    real_inst: SparseSearchInstance,
    blind_inst: SparseSearchInstance,
    blind_plan: Any,
    reopt_sweeps: int = 3,
) -> Dict[str, float]:
    """Evaluate an occlusion-blind plan strictly under real 3D SRTM terrain LoS physics.

    Returns:
      - `cos_blind_raw`: exact COS of `(blind_plan.paths, blind_plan.efforts)` when terrain-occluded
        rays yield zero detection.
      - `cos_blind_path_only`: exact COS along fixed `blind_plan.paths` after exact adjoint
        effort re-allocation under true 3D LoS (isolating trajectory error from effort waste).
      - `wasted_effort_pct`: percentage of blind scan effort assigned to terrain-occluded cells.
    """
    from ..solvers.absrr import PlanState, populate_cache

    K, T, N = real_inst.num_agents, real_inst.horizon, real_inst.num_cells
    eff_fixed = [
        np.zeros((T, real_inst.agent_tables(k).vis_nbrs.shape[1]), dtype=np.float64)
        for k in range(K)
    ]
    wasted_eff = 0.0
    tot_eff = 0.0
    for k in range(K):
        btbl = blind_inst.agent_tables(k)
        rtbl = real_inst.agent_tables(k)
        for t in range(T):
            s = int(blind_plan.paths[k, t])
            bdv = int(btbl.vis_deg[s])
            rdv = int(rtbl.vis_deg[s])
            bmap = {int(btbl.vis_nbrs[s, i]): float(blind_plan.efforts[k][t, i]) for i in range(bdv)}
            rmap = {int(rtbl.vis_nbrs[s, j]): j for j in range(rdv)}
            for rcell, e_val in bmap.items():
                tot_eff += e_val
                if rcell in rmap:
                    eff_fixed[k][t, rmap[rcell]] = e_val
                else:
                    wasted_eff += e_val

    raw_plan = populate_cache(real_inst, PlanState(paths=blind_plan.paths.copy(), efforts=eff_fixed, cos=0.0))

    # Fixed-path exact adjoint effort re-optimization (using full forward belief b & backward adjoint q)
    work = raw_plan.clone(copy_cache=True)
    for _ in range(reopt_sweeps):
        for k in range(K):
            tbl = real_inst.agent_tables(k)
            Q_k = real_inst.agents[k].effort_budget
            for t in range(T):
                pos = int(work.paths[k, t])
                dv = int(tbl.vis_deg[pos])
                if dv == 0:
                    continue
                vn = tbl.vis_nbrs[pos, :dv]
                vw = tbl.vis_w[pos, :dv].astype(np.float64)
                old_e = work.efforts[k][t, :dv]
                # Exact S_{-k, t}(vn) recovered from S_t and agent k's current effort
                nl_mk = np.maximum(work.neg_log_S[t, vn] - vw * old_e, 0.0)
                s_mk = np.exp(-nl_mk)
                phi_v = work.b[t, vn] * work.q[t, vn] * s_mk
                new_e, _ = optimal_effort_discrete(phi_v, vw, Q_k)
                work.efforts[k][t, :dv] = new_e
                work.neg_log_S[t, vn] = nl_mk + vw * new_e
                work.S[t, vn] = np.exp(-work.neg_log_S[t, vn])
            work.b, _ = forward_belief(real_inst, work.S)
            work.q = backward_adjoint(real_inst, work.S)
    reopt_plan = populate_cache(real_inst, work)

    return {
        "cos_blind_raw": float(raw_plan.cos),
        "cos_blind_path_only": float(reopt_plan.cos),
        "wasted_effort_pct": float(100.0 * wasted_eff / max(tot_eff, 1e-12)),
        "raw_plan": raw_plan,
    }


def compute_fleet_coordination_metrics(inst: SparseSearchInstance, plan: Any) -> Dict[str, float]:
    """Measure multi-agent spatial dispersion and non-redundant FoV coverage."""
    K, T = inst.num_agents, inst.horizon
    coords = inst.coords()
    pair_dists: List[float] = []
    overlap_rates: List[float] = []

    for t in range(T):
        if K >= 2:
            step_xy = coords[plan.paths[:, t]]
            for k1 in range(K):
                for k2 in range(k1 + 1, K):
                    d = float(np.hypot(step_xy[k1, 0] - step_xy[k2, 0], step_xy[k1, 1] - step_xy[k2, 1]))
                    pair_dists.append(d)
        cell_hits: Dict[int, int] = {}
        total_vis_slots = 0
        for k in range(K):
            tbl = inst.agent_tables(k)
            pos = int(plan.paths[k, t])
            dv = int(tbl.vis_deg[pos])
            total_vis_slots += dv
            for i in range(dv):
                c = int(tbl.vis_nbrs[pos, i])
                cell_hits[c] = cell_hits.get(c, 0) + 1
        shared_slots = sum(cnt for cnt in cell_hits.values() if cnt >= 2)
        if total_vis_slots > 0:
            overlap_rates.append(100.0 * shared_slots / total_vis_slots)

    return {
        "mean_pair_dist_m": float(np.mean(pair_dists)) if pair_dists else 0.0,
        "fov_overlap_pct": float(np.mean(overlap_rates)) if overlap_rates else 0.0,
    }
