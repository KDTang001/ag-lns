"""Unit and integration tests for DyNA-LNS decoupled neural large neighborhood search."""
from __future__ import annotations

import time
import numpy as np
import pytest

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.env.adjoint import evaluate_cos, optimal_effort_discrete
from dyna_search.solvers.absrr import (
    LNSWorkspace,
    WallClockBudget,
    construct_dp_warmstart_plan,
    construct_greedy_initial_plan,
    eval_window_cos,
    fba_bsrr_window,
    populate_cache,
    recompute_efforts_along_paths,
    sync_accepted_window,
)


@pytest.mark.parametrize("discount", [1.0, 0.96])
def test_incremental_window_cos_exact_parity(discount: float) -> None:
    """Verify exact <1e-12 parity between incremental [t_a, t_b] COS and full evaluate_cos
    across 5 window shapes, candidate rejection rollback, and 3 sequential acceptances."""
    inst = generate_ma_ospv_instance(
        grid_h=12,
        grid_w=12,
        horizon=20,
        num_agents=3,
        heterogeneous=True,
        drift_mode="vortex",
        drift_strength=2.2,
        effort_budget=3,
        discount=discount,
        max_turn_deg=60.0,
        seed=701,
    )
    base_plan = construct_greedy_initial_plan(inst, polish=False)
    ws = LNSWorkspace.from_plan(inst, base_plan)
    rng = np.random.default_rng(702)

    windows = [(0, 5), (8, 16), (14, 19), (0, 19), (5, 5)]
    work = base_plan.clone(copy_cache=True)

    for idx, (t_a, t_b) in enumerate(windows):
        backup = ws.snapshot_window(work, t_a, t_b)
        # Apply window-restricted FBA-BSRR without full cache sync
        fba_bsrr_window(
            inst,
            work,
            t_a,
            t_b,
            agent_ids=[0, 1, 2],
            max_sweeps=2,
            sync_full_cache=False,
            rng=rng,
        )
        inc_cos = eval_window_cos(inst, work, t_a, t_b, ws)
        ref_cos = evaluate_cos(inst, work.paths, work.efforts)
        assert abs(inc_cos - ref_cos) < 1e-12, (
            f"discount={discount} window=({t_a},{t_b}): inc={inc_cos} ref={ref_cos}"
        )
        if idx % 2 == 1:
            # Verify clean rejection rollback leaves full plan cache exact
            ws.restore_window(work, backup)
            assert abs(work.cos - evaluate_cos(inst, work.paths, work.efforts)) < 1e-12
        else:
            # Sequential acceptance updates full cache + prefix_cos smoothly
            sync_accepted_window(inst, work, t_a, t_b, ws)
            assert abs(work.cos - evaluate_cos(inst, work.paths, work.efforts)) < 1e-12


def test_strict_warmstart_accept_deadline(monkeypatch) -> None:
    """Simulated clock test: a DP pass completing past 15% warmstart deadline (0.31s > 0.30s)
    under a 2.00s total budget must NOT be accepted into warmstart best."""
    inst = generate_ma_ospv_instance(
        grid_h=12,
        grid_w=12,
        horizon=16,
        num_agents=2,
        effort_budget=2,
        seed=808,
    )
    import dyna_search.solvers.absrr as absrr_mod

    clock_t = [100.0]

    def fake_perf_counter() -> float:
        return clock_t[0]

    monkeypatch.setattr(absrr_mod.time, "perf_counter", fake_perf_counter)

    orig_dp = absrr_mod.dp_single_agent_pass

    def slow_dp_pass(*args, **kwargs):
        res = orig_dp(*args, **kwargs)
        # Advance simulated clock past 0.30s warmstart deadline (15% of 2.00s), still inside 2.00s total
        clock_t[0] += 0.31
        return res

    monkeypatch.setattr(absrr_mod, "dp_single_agent_pass", slow_dp_pass)

    anytime_log = []
    budget = WallClockBudget(wall_budget_s=2.0, anytime_log=anytime_log)
    dp_dl = budget.t_start + 0.15 * 2.0  # 100.30
    greedy0 = construct_greedy_initial_plan(inst, polish=False)
    warm = construct_dp_warmstart_plan(
        inst,
        max_sweeps=1,
        polish=False,
        dp_deadline=dp_dl,
        budget=budget,
    )
    timing = budget.finalize_timing()

    # The 0.31s candidate must NOT have replaced greedy0
    assert np.array_equal(warm.paths, greedy0.paths)
    assert abs(float(warm.cos) - float(greedy0.cos)) < 1e-12
    assert timing["last_accept_s"] <= 0.30 + 1e-9
    assert timing["returned_s"] >= 0.31 - 1e-9
    assert timing["budget_overrun_s"] == 0.0
    assert abs(timing["cos_at_budget"] - float(greedy0.cos)) < 1e-12
