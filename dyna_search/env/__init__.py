"""Sparse Multi-Agent Dynamic Target Search (MA-OSPV / 2.5D DEM) Environments."""
from .instance import AgentSpec, SparseSearchInstance
from .adjoint import (
    compute_survival_factors,
    forward_belief,
    backward_adjoint,
    evaluate_cos,
    exact_single_step_delta_cos,
    optimal_effort_discrete,
    optimal_effort_continuous,
    uniform_effort_discrete,
)
from .real_dem import (
    REAL_DEM_GROUP_CONFIGS,
    build_real_dem_suite,
    compute_fleet_coordination_metrics,
    evaluate_plan_under_true_los,
    generate_real_dem_pair,
    load_real_dem_manifest,
    load_real_dem_patch,
)

__all__ = [
    "AgentSpec",
    "SparseSearchInstance",
    "REAL_DEM_GROUP_CONFIGS",
    "build_real_dem_suite",
    "compute_fleet_coordination_metrics",
    "compute_survival_factors",
    "evaluate_cos",
    "evaluate_plan_under_true_los",
    "exact_single_step_delta_cos",
    "forward_belief",
    "backward_adjoint",
    "generate_real_dem_pair",
    "load_real_dem_manifest",
    "load_real_dem_patch",
    "optimal_effort_discrete",
    "optimal_effort_continuous",
    "uniform_effort_discrete",
]
