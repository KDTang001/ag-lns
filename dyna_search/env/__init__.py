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

__all__ = [
    "AgentSpec",
    "SparseSearchInstance",
    "compute_survival_factors",
    "forward_belief",
    "backward_adjoint",
    "evaluate_cos",
    "exact_single_step_delta_cos",
    "optimal_effort_discrete",
    "optimal_effort_continuous",
    "uniform_effort_discrete",
]
