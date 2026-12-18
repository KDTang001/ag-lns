"""Unit tests verifying genuine NASA SRTM Real-A/B/C DEM patches and counterfactual evaluators."""
from __future__ import annotations

import numpy as np

from dyna_search.env.real_dem import (
    REAL_DEM_GROUP_CONFIGS,
    build_real_dem_suite,
    compute_fleet_coordination_metrics,
    evaluate_plan_under_true_los,
    generate_real_dem_pair,
    load_real_dem_manifest,
    load_real_dem_patch,
)
from dyna_search.solvers.baselines import solve_cmv, solve_fab_dp
from dyna_search.solvers.feasibility import check_plan_feasibility


def test_real_dem_manifest_and_patches_valid():
    manifest = load_real_dem_manifest()
    assert manifest["grid_h"] == 40 and manifest["grid_w"] == 40
    assert abs(float(manifest["cell_size_m"]) - 30.0) < 1e-6
    for group in ("Real-A", "Real-B", "Real-C"):
        patches = manifest["groups"][group]["patches"]
        assert len(patches) == 5
        for idx, rec in enumerate(patches):
            elev, meta = load_real_dem_patch(group, idx)
            assert elev.shape == (40, 40)
            assert np.all(np.isfinite(elev))
            assert float(elev.min()) > -500.0, f"Void elevation in {group}[{idx}]"
            assert float(elev.max() - elev.min()) >= 240.0
            assert rec["occlusion_rate_pct"] > 30.0
            assert meta["patch_id"] == rec["patch_id"]


def test_real_dem_paired_counterfactual_and_feasibility():
    for group in ("Real-A", "Real-B", "Real-C"):
        real_inst, blind_inst = generate_real_dem_pair(group, crop_idx=0, scenario_idx=0)
        assert real_inst.elevation is not None and float(real_inst.elevation.max()) > 500.0
        assert blind_inst.elevation is not None and float(np.max(np.abs(blind_inst.elevation))) == 0.0
        assert np.allclose(real_inst.poc0, blind_inst.poc0)
        assert real_inst.max_turn_deg == REAL_DEM_GROUP_CONFIGS[group]["max_turn_deg"]
        # Real DEM must exhibit strictly stronger LoS blockage than unoccluded conical FoV
        assert int(real_inst.type_tables[0].vis_deg.sum()) < int(blind_inst.type_tables[0].vis_deg.sum())

        p_real = solve_cmv(real_inst, competitive=True)
        p_blind = solve_cmv(blind_inst, competitive=True)
        rep = check_plan_feasibility(real_inst, p_real, check_efforts=True)
        assert rep.feasible and rep.max_turn_deg <= real_inst.max_turn_deg + 1e-3

        ev = evaluate_plan_under_true_los(real_inst, blind_inst, p_blind, reopt_sweeps=2)
        assert check_plan_feasibility(real_inst, ev["raw_plan"], check_efforts=True).feasible
        assert 0.0 <= ev["cos_blind_raw"] <= ev["cos_blind_path_only"] + 1e-9 <= 1.0
        assert 0.0 <= ev["wasted_effort_pct"] <= 100.0

        coord = compute_fleet_coordination_metrics(real_inst, p_real)
        assert coord["mean_pair_dist_m"] > 0.0
        assert 0.0 <= coord["fov_overlap_pct"] <= 100.0


def test_real_dem_suite_counts_and_turn_solver():
    suite_c = build_real_dem_suite("Real-C")
    assert len(suite_c) == 15
    real_c, _ = suite_c[0]
    p_dp, _ = solve_fab_dp(real_c, max_iters=4, seed=0)
    rep = check_plan_feasibility(real_c, p_dp, check_efforts=True)
    assert rep.feasible and rep.max_turn_deg <= 55.0 + 1e-3
