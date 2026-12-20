"""Unit tests for configurable/adaptive DP warmstart in DyNA-LNS."""
from __future__ import annotations

import numpy as np

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.solvers.absrr import construct_dp_warmstart_plan
from dyna_search.solvers.dyna_lns import solve_dyna_lns
from dyna_search.solvers.feasibility import check_plan_feasibility


def _make_inst(seed: int = 1234, turn: float | None = 60.0):
    return generate_ma_ospv_instance(
        grid_h=20, grid_w=20, horizon=24, num_agents=3, heterogeneous=True,
        num_modes=3, drift_mode="vortex", drift_strength=2.0, effort_budget=3,
        alpha=1.45, nu=2.6, sensor_gain=0.16, max_turn_deg=turn, seed=seed,
    )


def test_default_matches_explicit_uu_1sweep():
    inst = _make_inst(seed=101, turn=60.0)
    p_def, _, m_def = solve_dyna_lns(
        inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
        max_macro_steps=6, op3_mode="disable", tol_max=0.0, seed=5000,
    )
    p_exp, _, m_exp = solve_dyna_lns(
        inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
        max_macro_steps=6, op3_mode="disable", tol_max=0.0, seed=5000,
        dp_warmstart_frac=0.15, dp_warmstart_sweeps=1, dp_warmstart_polish=False,
        dp_warmstart_adaptive=False,
    )
    assert np.array_equal(p_def.paths, p_exp.paths)
    assert abs(float(p_def.cos) - float(p_exp.cos)) < 1e-12
    assert m_def["warmstart_sweeps_completed"] == 1
    assert m_def["warmstart_dp_passes"] == inst.num_agents
    assert m_exp["warmstart_cfg"]["polish"] is False
    assert check_plan_feasibility(inst, p_def, check_efforts=True).feasible


def test_legacy_warmstart_config_and_dp_time_estimate_fix():
    inst = _make_inst(seed=202, turn=60.0)
    p1, _, m1 = solve_dyna_lns(
        inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
        max_macro_steps=6, op3_mode="disable", tol_max=0.0, seed=5001,
        dp_warmstart_sweeps=1, dp_warmstart_polish=False,
    )
    p6, _, m6 = solve_dyna_lns(
        inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
        max_macro_steps=6, op3_mode="disable", tol_max=0.0, seed=5001,
        dp_warmstart_sweeps=6, dp_warmstart_polish=True,
    )
    assert m6["warmstart_dp_passes"] >= m1["warmstart_dp_passes"]
    assert m6["warmstart_cos"] >= m1["warmstart_cos"] - 1e-12
    assert m6["warmstart_polish_calls"] > 0
    expected = max(float(m6["warmstart_mean_dp_pass_s"]), 0.005)
    assert abs(float(m6["est_dt_per_dp_init"]) - expected) < 1e-12
    assert check_plan_feasibility(inst, p1, check_efforts=True).feasible
    assert check_plan_feasibility(inst, p6, check_efforts=True).feasible


def test_multi_sweep_warmstart_respects_budget_and_does_not_mask_op1():
    inst = _make_inst(seed=303, turn=None)
    lg = []
    p, _, m = solve_dyna_lns(
        inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
        wall_budget_s=1.5, op3_mode="disable", tol_max=0.0, seed=5002, anytime_log=lg,
        dp_warmstart_frac=0.58, dp_warmstart_sweeps=6, dp_warmstart_polish=True,
    )
    assert check_plan_feasibility(inst, p, check_efforts=True).feasible
    assert m["op_counts"]["Single-DP"] + m["op_counts"]["Local-FBA"] + m["op_counts"]["Coupled-Pair"] > 0
    assert m["est_op_dt_init"]["Single-DP"] < 1.35 * max(m["warmstart_mean_dp_pass_s"], 0.005) + 1e-9
    # Initial single-agent DP pass cost must be strictly smaller than naive warmstart_s/K when >1 sweep runs
    if m["warmstart_sweeps_completed"] >= 2 and m["warmstart_total_dp_s"] > 0.05:
        naive = m["warmstart_s"] / inst.num_agents
        assert m["warmstart_mean_dp_pass_s"] < naive


def test_adaptive_warmstart_stats_and_stopping():
    inst = _make_inst(seed=404, turn=60.0)
    stats = {}
    p = construct_dp_warmstart_plan(
        inst, max_sweeps=6, polish=False, dp_stats=stats,
        adaptive_depth=True, adaptive_min_sweeps=1, adaptive_gain_decay_ratio=0.5,
    )
    assert check_plan_feasibility(inst, p, check_efforts=True).feasible
    assert 1 <= stats["sweeps_completed"] <= 6
    assert stats["dp_passes_completed"] >= inst.num_agents
    assert stats["stop_reason"] in ("max_sweeps", "no_improvement", "adaptive_gain_decay", "deadline", "adaptive_reserve")
    assert len(stats["sweep_cos"]) == stats["sweeps_started"]

    p2, _, m2 = solve_dyna_lns(
        inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
        wall_budget_s=1.0, op3_mode="disable", tol_max=0.0, seed=5003,
        dp_warmstart_frac=0.58, dp_warmstart_sweeps=6, dp_warmstart_polish=True,
        dp_warmstart_adaptive=True, dp_warmstart_min_sweeps=1,
        dp_warmstart_gain_decay_ratio=0.15, dp_warmstart_reserve_frac=0.35,
    )
    assert check_plan_feasibility(inst, p2, check_efforts=True).feasible
    assert m2["warmstart_cfg"]["adaptive"] is True
    assert m2["warmstart_stop_reason"] in (
        "max_sweeps", "no_improvement", "adaptive_gain_decay", "deadline", "adaptive_reserve"
    )


def test_telemetry_and_naive_dt_control():
    inst = _make_inst(seed=505, turn=60.0)
    p_naive, _, m_naive = solve_dyna_lns(
        inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
        max_macro_steps=4, op3_mode="disable", tol_max=0.0, seed=5004,
        dp_warmstart_frac=0.45, dp_warmstart_sweeps=1, dp_warmstart_polish=True,
        use_measured_dp_dt=False,
    )
    p_meas, _, m_meas = solve_dyna_lns(
        inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
        max_macro_steps=4, op3_mode="disable", tol_max=0.0, seed=5004,
        dp_warmstart_frac=0.45, dp_warmstart_sweeps=1, dp_warmstart_polish=True,
        use_measured_dp_dt=True,
    )
    assert check_plan_feasibility(inst, p_naive, check_efforts=True).feasible
    assert check_plan_feasibility(inst, p_meas, check_efforts=True).feasible
    assert m_naive["use_measured_dp_dt"] is False
    assert m_meas["use_measured_dp_dt"] is True
    assert m_meas["est_dt_per_dp_init"] <= m_naive["est_dt_per_dp_init"] + 1e-6
    tot_dp = (
        m_meas["warmstart_dp_accepted"]
        + m_meas["warmstart_dp_discarded_deadline"]
        + m_meas["warmstart_dp_discarded_nonimp"]
    )
    assert tot_dp == m_meas["warmstart_dp_passes"]
    assert m_meas["warmstart_polish_gain_cos"] >= 0.0
    assert m_meas["warmstart_dp_gain_cos"] >= 0.0
