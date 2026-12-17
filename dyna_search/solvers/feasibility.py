"""Independent Trajectory Feasibility Checker for MA-OSPV & Kinematic Search.

Performs solver-agnostic verification of a candidate path array or PlanState
directly against grid geometry, obstacle mask, accessibility tables, scan effort
budgets, and kinematic turning-angle / zero-stall constraints.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..env.instance import SparseSearchInstance


@dataclass
class FeasibilityReport:
    """Structured feasibility audit for a trajectory plan."""

    feasible: bool
    max_turn_deg: float
    num_turn_violations: int
    num_stalls: int
    num_edge_violations: int
    num_obstacle_violations: int
    num_boundary_violations: int
    num_effort_violations: int
    first_violation: Optional[str] = None
    violations: List[Dict[str, Any]] = field(default_factory=list)


def check_trajectory_feasibility(
    inst: SparseSearchInstance,
    paths: np.ndarray,
    efforts: Optional[Sequence[np.ndarray]] = None,
    check_efforts: bool = False,
    angle_tol_deg: float = 1e-3,
    record_all: bool = False,
) -> FeasibilityReport:
    """Independently check feasibility of paths (and optional efforts) for `inst`.

    Does NOT rely on any solver heuristic or cached helper masks. Computes
    3-point turning angles strictly in float64 degrees.
    """
    K, T, N = inst.num_agents, inst.horizon, inst.num_cells
    paths_arr = np.asarray(paths, dtype=np.int64)
    if paths_arr.shape != (K, T):
        msg = f"Invalid paths shape {paths_arr.shape}, expected {(K, T)}"
        return FeasibilityReport(
            feasible=False,
            max_turn_deg=float("nan"),
            num_turn_violations=0,
            num_stalls=0,
            num_edge_violations=0,
            num_obstacle_violations=0,
            num_boundary_violations=1,
            num_effort_violations=0,
            first_violation=msg,
            violations=[{"type": "shape", "message": msg}],
        )

    coords = inst.coords().astype(np.float64)
    obs = inst.obstacle_mask
    min_step = 0.5 * float(inst.cell_size)

    num_turn_viol = 0
    num_stalls = 0
    num_edge_viol = 0
    num_obs_viol = 0
    num_bnd_viol = 0
    num_eff_viol = 0
    max_turn_observed = 0.0
    first_viol: Optional[str] = None
    violations: List[Dict[str, Any]] = []

    def _add_viol(vtype: str, msg: str, **meta: Any) -> None:
        nonlocal first_viol
        if first_viol is None:
            first_viol = msg
        if record_all or len(violations) < 16:
            violations.append({"type": vtype, "message": msg, **meta})

    for k in range(K):
        ag = inst.agents[k]
        tbl = inst.agent_tables(k)
        pk = paths_arr[k]

        # 1. Start and depot boundaries
        if int(pk[0]) != int(ag.start_cell):
            num_bnd_viol += 1
            _add_viol(
                "boundary_start",
                f"k={k}: start cell {int(pk[0])} != expected {int(ag.start_cell)}",
                k=k, t=0,
            )
        if ag.depot_cell is not None and int(pk[T - 1]) != int(ag.depot_cell):
            num_bnd_viol += 1
            _add_viol(
                "boundary_depot",
                f"k={k}: terminal cell {int(pk[T - 1])} != depot {int(ag.depot_cell)}",
                k=k, t=T - 1,
            )

        # 2. Cell bounds, obstacles, and accessibility transitions
        for t in range(T):
            c = int(pk[t])
            if c < 0 or c >= N or bool(obs[c]):
                num_obs_viol += 1
                _add_viol("obstacle_or_oob", f"k={k}, t={t}: invalid/obstacle cell {c}", k=k, t=t, cell=c)

            if t > 0:
                prev_c = int(pk[t - 1])
                if 0 <= prev_c < N and 0 <= c < N:
                    deg = int(tbl.acc_deg[prev_c])
                    nbrs = tbl.acc_nbrs[prev_c, :deg]
                    if not np.any(nbrs == c):
                        num_edge_viol += 1
                        _add_viol(
                            "inaccessible_edge",
                            f"k={k}, t={t}: {prev_c} -> {c} not in acc_nbrs",
                            k=k, t=t, prev_cell=prev_c, cell=c,
                        )
                    dist = float(np.hypot(coords[c, 0] - coords[prev_c, 0], coords[c, 1] - coords[prev_c, 1]))
                    if dist > float(ag.alpha) + 1e-5:
                        num_edge_viol += 1
                        _add_viol(
                            "step_exceeds_alpha",
                            f"k={k}, t={t}: step dist {dist:.4f} > alpha {ag.alpha:.4f}",
                            k=k, t=t, dist=dist,
                        )

        # 3. Kinematic turning-angle and zero-stall checks
        # Note: even for T >= 2 on start edge p_0 -> p_1, zero-stall holds when max_turn_deg is set
        if inst.max_turn_deg is not None and T >= 2:
            if int(pk[1]) == int(pk[0]):
                num_stalls += 1
                _add_viol("stall", f"k={k}, t=0->1: stationary stall at cell {int(pk[0])}", k=k, t=0)

        for t in range(1, T - 1):
            p0, p1, p2 = int(pk[t - 1]), int(pk[t]), int(pk[t + 1])
            if not (0 <= p0 < N and 0 <= p1 < N and 0 <= p2 < N):
                continue
            v1x = coords[p1, 0] - coords[p0, 0]
            v1y = coords[p1, 1] - coords[p0, 1]
            v2x = coords[p2, 0] - coords[p1, 0]
            v2y = coords[p2, 1] - coords[p1, 1]
            n1 = float(np.hypot(v1x, v1y))
            n2 = float(np.hypot(v2x, v2y))
            if p1 == p0 or p2 == p1 or n1 <= 1e-9 or n2 <= 1e-9 or (inst.max_turn_deg is not None and (n1 < min_step or n2 < min_step)):
                if inst.max_turn_deg is not None:
                    num_stalls += 1
                    _add_viol("stall", f"k={k}, t={t}: stall ({p0}->{p1}->{p2})", k=k, t=t)
                continue
            cos_a = float(np.clip((v1x * v2x + v1y * v2y) / (n1 * n2), -1.0, 1.0))
            ang_deg = float(np.rad2deg(np.arccos(cos_a)))
            if ang_deg > max_turn_observed:
                max_turn_observed = ang_deg
            if inst.max_turn_deg is not None and ang_deg > float(inst.max_turn_deg) + angle_tol_deg:
                num_turn_viol += 1
                _add_viol(
                    "turn_exceeded",
                    f"k={k}, t={t}: turn {ang_deg:.2f} deg > limit {float(inst.max_turn_deg):.2f} deg "
                    f"({divmod(p0, inst.grid_w)}->{divmod(p1, inst.grid_w)}->{divmod(p2, inst.grid_w)})",
                    k=k, t=t, angle_deg=ang_deg, p0=p0, p1=p1, p2=p2,
                )

        # 4. Optional effort budget check
        if check_efforts and efforts is not None:
            ek = np.asarray(efforts[k], dtype=np.float64)
            if ek.shape[0] != T:
                num_eff_viol += 1
                _add_viol("effort_shape", f"k={k}: effort T mismatch {ek.shape[0]} != {T}", k=k)
            else:
                for t in range(T):
                    pos = int(pk[t])
                    dv = int(tbl.vis_deg[pos]) if 0 <= pos < N else 0
                    row = ek[t]
                    if np.any(row < -1e-9):
                        num_eff_viol += 1
                        _add_viol("effort_negative", f"k={k}, t={t}: negative effort", k=k, t=t)
                    if float(np.sum(row[:dv])) > float(ag.effort_budget) + 1e-6:
                        num_eff_viol += 1
                        _add_viol("effort_budget", f"k={k}, t={t}: effort sum exceeds budget", k=k, t=t)
                    if dv < len(row) and np.any(np.abs(row[dv:]) > 1e-9):
                        num_eff_viol += 1
                        _add_viol("effort_padded_nonzero", f"k={k}, t={t}: nonzero effort outside vis_deg", k=k, t=t)

    feasible = (
        num_turn_viol == 0
        and num_stalls == 0
        and num_edge_viol == 0
        and num_obs_viol == 0
        and num_bnd_viol == 0
        and num_eff_viol == 0
    )
    return FeasibilityReport(
        feasible=feasible,
        max_turn_deg=max_turn_observed,
        num_turn_violations=num_turn_viol,
        num_stalls=num_stalls,
        num_edge_violations=num_edge_viol,
        num_obstacle_violations=num_obs_viol,
        num_boundary_violations=num_bnd_viol,
        num_effort_violations=num_eff_viol,
        first_violation=first_viol,
        violations=violations,
    )


def check_plan_feasibility(
    inst: SparseSearchInstance,
    plan: Any,
    check_efforts: bool = True,
    angle_tol_deg: float = 1e-3,
    record_all: bool = False,
) -> FeasibilityReport:
    """Convenience wrapper checking both `plan.paths` and `plan.efforts`."""
    return check_trajectory_feasibility(
        inst,
        plan.paths,
        efforts=getattr(plan, "efforts", None),
        check_efforts=check_efforts,
        angle_tol_deg=angle_tol_deg,
        record_all=record_all,
    )
