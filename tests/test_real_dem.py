"""Unit tests verifying Mapzen terrain patches and paired DEM evaluations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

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
    assert "Mapzen" in manifest["source"] and "Skadi" in manifest["source"]
    assert manifest["grid_h"] == 40 and manifest["grid_w"] == 40
    assert abs(float(manifest["cell_size_m"]) - 30.0) < 1e-6
    for group in ("Real-A", "Real-B", "Real-C"):
        tile = manifest["groups"][group]
        assert tile["tile_url"].endswith(f"/{tile['tile_id']}.hgt.gz")
        assert len(bytes.fromhex(tile["tile_gz_sha256"])) == 32
        patches = tile["patches"]
        assert len(patches) == 5
        for idx, rec in enumerate(patches):
            elev, meta = load_real_dem_patch(group, idx)
            assert elev.shape == (40, 40)
            assert np.all(np.isfinite(elev))
            assert float(elev.min()) > -500.0, f"Void elevation in {group}[{idx}]"
            assert float(elev.max() - elev.min()) >= 240.0
            assert rec["reference_link_reduction_pct"] > 30.0
            assert meta["patch_id"] == rec["patch_id"]


def test_real_dem_paired_counterfactual_and_feasibility():
    for group in ("Real-A", "Real-B", "Real-C"):
        real_inst, blind_inst = generate_real_dem_pair(group, crop_idx=0, scenario_idx=0)
        assert real_inst.elevation is not None and float(real_inst.elevation.max()) > 500.0
        assert blind_inst.elevation is not None and float(np.max(np.abs(blind_inst.elevation))) == 0.0
        assert np.allclose(real_inst.poc0, blind_inst.poc0)
        assert real_inst.max_turn_deg == REAL_DEM_GROUP_CONFIGS[group]["max_turn_deg"]
        assert (real_inst.M_csr != blind_inst.M_csr).nnz == 0
        assert real_inst.metadata["planning_terrain"] == "dem"
        assert blind_inst.metadata["planning_terrain"] == "flat"
        # Positive link counts reflect both ray visibility and sensor geometry.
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


def test_dem_aggregation_matches_archived_runs():
    from scripts.run_real_dem_experiments import FLAT, TERRAIN, UNGUIDED, terrain_comparison

    root = Path(__file__).resolve().parents[1] / "runs" / "real_dem"
    for group in REAL_DEM_GROUP_CONFIGS:
        worker = json.loads((root / f"real_dem_worker_{group}.json").read_bytes())
        rows = worker["per_instance_records"]
        stats = terrain_comparison(rows[::-1])
        assert stats == worker["terrain_analysis"]
        assert stats["n_crops"] == 5 and stats["scenarios_per_crop"] == 3
        assert stats["n_paired_runs"] == 15 * stats["seeds_per_scenario"]
        assert len(rows) == stats["n_paired_runs"] * len(worker["methods"])
        for method, key in [(TERRAIN, "terrain_cos"), (FLAT, "flat_cos"), (UNGUIDED, "unguided_cos")]:
            assert stats[key] == pytest.approx(worker["methods"][method]["cos_mean"])
            scores = np.asarray(worker["per_instance_scores"][method]).reshape(5, 3)
            for crop, mean in enumerate(scores.mean(axis=1)):
                assert stats["crop_means"][str(crop)][key] == pytest.approx(mean)


def test_dem_aggregation_rejects_unmatched_runs():
    from scripts.run_real_dem_experiments import FLAT, TERRAIN, UNGUIDED, terrain_comparison

    rows = [
        dict(crop_idx=0, scenario_idx=0, seed_idx=seed, eval_seed=8000 + seed, method=method,
             cos=0.5, cos_flat_reallocated=0.5, unsupported_effort_pct=0.0)
        for seed in (0, 1) for method in (FLAT, TERRAIN, UNGUIDED)
    ]
    assert terrain_comparison(rows)["terrain_wins_crops"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        terrain_comparison(rows + rows[:1])
    with pytest.raises(ValueError, match="Unmatched"):
        terrain_comparison(rows[:-1])
    with pytest.raises(ValueError, match="Unmatched"):
        terrain_comparison(rows[:-1] + [dict(rows[-1], eval_seed=99)])
