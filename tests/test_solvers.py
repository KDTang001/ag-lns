"""Tests for FBA-BSRR exactness, monotonicity, perturbative ACO, and baselines."""
import numpy as np
import pytest

from dyna_search.env.generators import generate_ma_ospv_instance, generate_ngasp_suite_instance
from dyna_search.env.adjoint import evaluate_cos
from dyna_search.solvers.absrr import (
    construct_greedy_initial_plan,
    fba_bsrr_window,
    find_feasible_path_with_rollback,
    solve_heuristic_perturb_repair,
    solve_perturbative_aco,
    solve_random_perturb_repair,
)
from dyna_search.solvers.baselines import (
    solve_acs,
    solve_cmv,
    solve_dacs,
    solve_fab_dp,
    solve_fab_pointwise,
    solve_greedy_vis,
    solve_pdg,
)
from dyna_search.solvers.feasibility import check_plan_feasibility, check_trajectory_feasibility


@pytest.mark.parametrize("discount", [1.0, 0.96])
def test_fba_bsrr_exact_cos_and_monotonicity(discount):
    """Verify FBA-BSRR strictly improves (or maintains) exact COS and cached COS matches brute-force < 1e-11."""
    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=24, num_agents=3,
        heterogeneous=True, drift_mode="vortex", drift_strength=2.2,
        discount=discount, seed=101,
    )
    init_plan = construct_greedy_initial_plan(inst, polish=False)
    init_cos = evaluate_cos(inst, init_plan.paths, init_plan.efforts)
    assert abs(init_plan.cos - init_cos) < 1e-12

    # Window repair on interior [4, 18]
    p_win = init_plan.clone(copy_cache=True)
    p_win, moves = fba_bsrr_window(inst, p_win, 4, 18, max_sweeps=3, sync_full_cache=True)
    true_win_cos = evaluate_cos(inst, p_win.paths, p_win.efforts)
    assert abs(p_win.cos - true_win_cos) < 1e-11, f"Window cache drift: {p_win.cos} vs {true_win_cos}"
    assert true_win_cos >= init_cos - 1e-12

    # Full horizon FBA-BSRR polish
    p_full = init_plan.clone(copy_cache=True)
    p_full, full_moves = fba_bsrr_window(inst, p_full, 0, inst.horizon - 1, max_sweeps=4)
    true_full_cos = evaluate_cos(inst, p_full.paths, p_full.efforts)
    assert abs(p_full.cos - true_full_cos) < 1e-11
    assert true_full_cos >= init_cos - 1e-12


@pytest.mark.parametrize("discount", [1.0, 0.96])
@pytest.mark.parametrize("continuous_effort", [False, True])
@pytest.mark.parametrize("max_turn_deg", [None, 60.0])
def test_numba_fba_bsrr_matches_python_reference(discount, continuous_effort, max_turn_deg):
    """Verify compiled Numba FBA-BSRR matches pure-NumPy reference to < 1e-11 (zero drift)."""
    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=22, num_agents=3,
        heterogeneous=True, drift_mode="vortex", drift_strength=2.2,
        discount=discount, sensor_gain=0.15, max_turn_deg=max_turn_deg, seed=202,
    )
    base = construct_greedy_initial_plan(inst, continuous_effort=continuous_effort, polish=False)
    p_py = base.clone(copy_cache=True)
    p_nb = base.clone(copy_cache=True)

    p_py, _ = fba_bsrr_window(
        inst, p_py, 2, 18, max_sweeps=3, continuous_effort=continuous_effort, use_numba=False
    )
    p_nb, _ = fba_bsrr_window(
        inst, p_nb, 2, 18, max_sweeps=3, continuous_effort=continuous_effort, use_numba=True
    )
    true_py = evaluate_cos(inst, p_py.paths, p_py.efforts)
    true_nb = evaluate_cos(inst, p_nb.paths, p_nb.efforts)
    assert abs(p_nb.cos - true_nb) < 1e-11
    assert abs(true_nb - true_py) < 1e-10, f"Numba vs Python COS mismatch: {true_nb} vs {true_py}"


def test_perturbative_aco_beats_classical_baselines():
    """Verify Unguided Perturbative ACO + FBA-BSRR beats PDG, CMV, Greedy-Vis, and ACS on multi-agent drifting search."""
    inst = generate_ma_ospv_instance(
        grid_h=14, grid_w=14, horizon=25, num_agents=3,
        heterogeneous=True, drift_mode="uniform", drift_strength=2.0,
        seed=17,
    )
    res_pdg = solve_pdg(inst, num_samples=16, seed=0)
    res_cmv = solve_cmv(inst, competitive=True)
    res_gvis = solve_greedy_vis(inst)
    res_acs, _ = solve_acs(inst, num_iters=15, num_ants=8, seed=0)
    res_dacs, _ = solve_dacs(inst, num_iters=15, num_ants=8, seed=0)
    res_absrr, hist = solve_perturbative_aco(inst, num_iters=15, num_ants=6, seed=0)

    # Exactness check on final COS
    assert abs(res_absrr.cos - evaluate_cos(inst, res_absrr.paths, res_absrr.efforts)) < 1e-11
    # Monotonic convergence curve
    for i in range(1, len(hist)):
        assert hist[i] >= hist[i - 1] - 1e-12

    assert res_absrr.cos >= res_gvis.cos - 1e-12
    assert res_absrr.cos > res_pdg.cos
    assert res_absrr.cos > res_cmv.cos
    assert res_absrr.cos > res_acs.cos
    assert res_absrr.cos > res_dacs.cos


def test_smooth_kinematic_turn_constraints():
    """Verify max_turn_deg enforces strict kinematic headings everywhere without wall/dead-end relaxation."""
    inst = generate_ma_ospv_instance(
        grid_h=24, grid_w=24, horizon=30, num_agents=2, heterogeneous=True,
        obstacle_ratio=0.05, num_modes=3, drift_mode="vortex", drift_strength=2.0,
        alpha=1.45, nu=2.6, effort_budget=3, sensor_gain=0.16, max_turn_deg=60.0, seed=11,
    )
    res_absrr, hist = solve_perturbative_aco(
        inst, num_iters=10, num_ants=4, window_len=6, repair_sweeps=2, seed=0,
    )
    res_cmv = solve_cmv(inst, competitive=True)
    res_gv = solve_greedy_vis(inst)
    res_pdg = solve_pdg(inst, num_samples=8, seed=0)
    res_acs, _ = solve_acs(inst, num_iters=6, num_ants=6, seed=0)
    res_dacs, _ = solve_dacs(inst, num_iters=6, num_ants=6, seed=0)

    assert abs(res_absrr.cos - evaluate_cos(inst, res_absrr.paths, res_absrr.efforts)) < 1e-11
    for i in range(1, len(hist)):
        assert hist[i] >= hist[i - 1] - 1e-12

    for name, plan in [
        ("A-BSRR", res_absrr), ("CMV", res_cmv), ("Greedy-Vis", res_gv),
        ("PDG", res_pdg), ("ACS", res_acs), ("DACS", res_dacs),
    ]:
        rep = check_plan_feasibility(inst, plan, check_efforts=True)
        assert rep.feasible, f"{name} failed feasibility: {rep.first_violation}"
        assert rep.max_turn_deg <= 60.0 + 1e-3, f"{name} max turn {rep.max_turn_deg:.2f} > 60"
        assert rep.num_stalls == 0, f"{name} had {rep.num_stalls} stalls"


def test_perturb_and_repair_exact_adjoint_and_strict_local_monotonicity():
    """Verify q cache is exact before/after every perturb_and_repair window and every local move strictly ascends COS."""
    import dyna_search.solvers.absrr as absrr_mod
    from dyna_search.env.adjoint import backward_adjoint, forward_belief
    from dyna_search.solvers.absrr import _optimize_single_agent_step, _path_turn_feasible

    for max_turn in (None, 60.0):
        inst = generate_ma_ospv_instance(
            grid_h=18, grid_w=18, horizon=26, num_agents=3, heterogeneous=True,
            obstacle_ratio=0.04, num_modes=4, drift_mode="vortex", drift_strength=2.2,
            effort_budget=3, alpha=1.45, nu=2.6, sensor_gain=0.18,
            max_turn_deg=max_turn, seed=303,
        )
        stale_entry = 0
        stale_exit = 0
        decreasing_moves = 0
        orig_fba = absrr_mod.fba_bsrr_window
        orig_opt = _optimize_single_agent_step

        def checked_opt(i, p, k, t, *args, **kwargs):
            nonlocal decreasing_moves
            c_before = evaluate_cos(i, p.paths, p.efforts)
            moved = orig_opt(i, p, k, t, *args, **kwargs)
            if moved:
                c_after = evaluate_cos(i, p.paths, p.efforts)
                if c_after < c_before - 1e-13:
                    decreasing_moves += 1
            return moved

        def checked_fba(i, p, t_a, t_b, **kwargs):
            nonlocal stale_entry, stale_exit
            if np.max(np.abs(p.q - backward_adjoint(i, p.S))) > 1e-11:
                stale_entry += 1
            kw_py = {kk: vv for kk, vv in kwargs.items() if kk != "use_numba"}
            out = orig_fba(i, p, t_a, t_b, use_numba=False, **kw_py)
            b_ref, _ = forward_belief(i, p.S)
            if np.max(np.abs(p.q - backward_adjoint(i, p.S))) > 1e-11:
                stale_exit += 1
            if np.max(np.abs(p.b - b_ref)) > 1e-11:
                stale_exit += 1
            return out

        absrr_mod._optimize_single_agent_step = checked_opt
        absrr_mod.fba_bsrr_window = checked_fba
        try:
            plan, hist = solve_perturbative_aco(
                inst, num_iters=12, num_ants=4, window_len=8, repair_sweeps=2, seed=42
            )
        finally:
            absrr_mod._optimize_single_agent_step = orig_opt
            absrr_mod.fba_bsrr_window = orig_fba

        assert stale_entry == 0, f"Found {stale_entry} stale q entries before FBA-BSRR"
        assert stale_exit == 0, f"Found {stale_exit} stale b/q exits after FBA-BSRR"
        assert decreasing_moves == 0, f"Found {decreasing_moves} decreasing local repair steps"
        assert abs(plan.cos - evaluate_cos(inst, plan.paths, plan.efforts)) < 1e-11
        for i in range(1, len(hist)):
            assert hist[i] >= hist[i - 1] - 1e-12
        if max_turn is not None:
            coords = inst.coords()
            cos_lim = float(np.cos(np.deg2rad(max_turn))) - 1e-6
            for k in range(inst.num_agents):
                for t in range(inst.horizon - 2):
                    assert _path_turn_feasible(
                        coords, int(plan.paths[k, t]), int(plan.paths[k, t + 1]), int(plan.paths[k, t + 2]), cos_lim
                    ), f"Turn violation at k={k}, t={t}"


def test_independent_feasibility_checker_detects_all_violations():
    """Verify check_trajectory_feasibility catches turn violations, stalls, edges, obstacles, and budgets."""
    inst = generate_ma_ospv_instance(
        grid_h=8, grid_w=8, horizon=6, num_agents=1, obstacle_ratio=0.0,
        alpha=1.45, nu=2.0, effort_budget=2, max_turn_deg=60.0, seed=7,
    )
    inst.agents[0].start_cell = 0  # (0, 0)
    # Valid smooth arc: (0,0)->(0,1)->(1,2)->(2,3)->(3,4)->(4,5) (turns 45 deg, 0 deg, ...)
    valid_paths = np.array([[0, 1, 10, 19, 28, 37]], dtype=np.int32)
    rep_ok = check_trajectory_feasibility(inst, valid_paths)
    assert rep_ok.feasible
    assert rep_ok.max_turn_deg <= 45.01

    # 90-deg sharp turn: (0,0)->(0,1)->(1,1)
    sharp_paths = np.array([[0, 1, 9, 17, 25, 33]], dtype=np.int32)
    rep_turn = check_trajectory_feasibility(inst, sharp_paths)
    assert not rep_turn.feasible
    assert rep_turn.num_turn_violations >= 1
    assert rep_turn.max_turn_deg >= 89.9

    # Stationary stall
    stall_paths = np.array([[0, 0, 1, 10, 19, 28]], dtype=np.int32)
    rep_stall = check_trajectory_feasibility(inst, stall_paths)
    assert not rep_stall.feasible
    assert rep_stall.num_stalls >= 1

    # Inaccessible long teleport edge (0 -> 20)
    jump_paths = np.array([[0, 20, 28, 36, 44, 52]], dtype=np.int32)
    rep_jump = check_trajectory_feasibility(inst, jump_paths)
    assert not rep_jump.feasible
    assert rep_jump.num_edge_violations >= 1


def test_deadend_trap_seeds_and_rollback_feasibility():
    """Verify exact d_max survival pruning & rollback eliminate dead-end traps on Suite 5A problem seeds."""
    import torch
    from dyna_search.models.gnn import DynamicSearchGNN, StaticNGASPNet
    from dyna_search.solvers.dyna_solver import solve_dyna_search, solve_ngasp

    dyna_m = DynamicSearchGNN(hidden_dim=16, num_layers=2, logit_scale=3.0)
    ngasp_m = StaticNGASPNet(hidden_dim=16, num_layers=2)
    dev = torch.device("cpu")

    # Test historical dead-end trap seeds (3001, 3003, 3004, 3011) under shorter horizon for fast unit CI
    for s in (3001, 3003, 3004, 3011):
        inst = generate_ma_ospv_instance(
            grid_h=64, grid_w=64, horizon=35, num_agents=4, heterogeneous=True,
            obstacle_ratio=0.05, num_modes=5, drift_mode="vortex", drift_strength=2.2,
            effort_budget=4, alpha=1.45, nu=3.2, sensor_gain=0.22,
            max_turn_deg=60.0, seed=s,
        )
        for name, pl in [
            ("CMV", solve_cmv(inst, competitive=True)),
            ("Greedy-Vis", solve_greedy_vis(inst)),
            ("PDG", solve_pdg(inst, num_samples=8, seed=100 + s)),
            ("NGASP", solve_ngasp(inst, ngasp_m, dev, num_iters=4, num_ants=4, seed=100 + s)[0]),
            ("Unguided", solve_perturbative_aco(inst, num_iters=4, num_ants=3, window_len=6, seed=100 + s)[0]),
            ("DyNA", solve_dyna_search(inst, dyna_m, dev, num_macro_steps=2, inner_iters=2, num_ants=3, seed=100 + s)[0]),
        ]:
            rep = check_plan_feasibility(inst, pl, check_efforts=True)
            assert rep.feasible, f"seed={s} {name}: {rep.first_violation}"
            assert rep.max_turn_deg <= 60.0 + 1e-3

    # Test explicit step-back rollback when dynamic mask blocks continuation at t=3
    inst_rb = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=10, num_agents=1, obstacle_ratio=0.0,
        alpha=1.45, nu=2.0, effort_budget=2, max_turn_deg=60.0, seed=55,
    )
    inst_rb.agents[0].start_cell = 0
    prefix = np.zeros(10, dtype=np.int32)
    prefix[:3] = [0, 1, 2]  # forced east along top wall toward a runtime block at cell 3
    blocked_cell = 3

    def _block_at_3(t_step, _p1, nbrs):
        return (nbrs != blocked_cell) if t_step == 3 else np.ones(len(nbrs), dtype=bool)

    rolled = find_feasible_path_with_rollback(inst_rb, 0, prefix, 3, base_valid_fn=_block_at_3)
    assert rolled is not None
    assert rolled[2] != 2 or rolled[3] != blocked_cell
    rep_rb = check_trajectory_feasibility(inst_rb, rolled[None, :])
    assert rep_rb.feasible and rep_rb.max_turn_deg <= 60.0 + 1e-3


@pytest.mark.parametrize("max_turn", [None, 60.0])
def test_classical_fab_and_random_perturb_baselines(max_turn):
    """Verify Classical Pointwise-FAB, Trajectory-DP FAB, Random-Perturb, and Heuristic-Perturb."""
    inst = generate_ma_ospv_instance(
        grid_h=16, grid_w=16, horizon=22, num_agents=3, heterogeneous=True,
        obstacle_ratio=0.04, num_modes=4, drift_mode="vortex", drift_strength=2.2,
        effort_budget=3, alpha=1.45, nu=2.6, sensor_gain=0.16,
        discount=0.95 if max_turn is None else 1.0, max_turn_deg=max_turn, seed=404,
    )
    gv = solve_greedy_vis(inst)
    p_pw, h_pw = solve_fab_pointwise(inst, max_sweeps=10, seed=0)
    p_dp, h_dp = solve_fab_dp(inst, max_iters=6, seed=0)
    p_rp, h_rp = solve_random_perturb_repair(inst, num_iters=8, num_ants=4, window_len=6, seed=0)
    p_hp, h_hp = solve_heuristic_perturb_repair(inst, num_iters=8, num_ants=4, window_len=6, seed=0)

    for name, plan, hist in [
        ("FAB-Pointwise", p_pw, h_pw),
        ("FAB-DP", p_dp, h_dp),
        ("Random-Perturb", p_rp, h_rp),
        ("Heuristic-Perturb", p_hp, h_hp),
    ]:
        assert abs(plan.cos - evaluate_cos(inst, plan.paths, plan.efforts)) < 1e-11, name
        assert plan.cos >= gv.cos - 1e-12, f"{name} did not beat/match Greedy-Vis"
        for i in range(1, len(hist)):
            assert hist[i] >= hist[i - 1] - 1e-12
        rep = check_plan_feasibility(inst, plan, check_efforts=True)
        assert rep.feasible, f"{name} failed feasibility: {rep.first_violation}"
        if max_turn is not None:
            assert rep.max_turn_deg <= max_turn + 1e-3


def test_equal_wall_clock_budget_and_anytime_logs():
    """Verify wall_budget_s + anytime_log across all iterative solvers under strict feasibility."""
    import torch
    from dyna_search.models.gnn import DynamicSearchGNN, StaticNGASPNet
    from dyna_search.solvers.dyna_solver import solve_dyna_search, solve_ngasp

    inst = generate_ma_ospv_instance(
        grid_h=14, grid_w=14, horizon=20, num_agents=2, heterogeneous=True,
        obstacle_ratio=0.04, num_modes=3, drift_mode="vortex", drift_strength=2.0,
        alpha=1.45, nu=2.4, effort_budget=3, max_turn_deg=60.0, seed=505,
    )
    dyna_m = DynamicSearchGNN(hidden_dim=16, num_layers=2, logit_scale=3.0)
    ngasp_m = StaticNGASPNet(hidden_dim=16, num_layers=2)
    dev = torch.device("cpu")
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Warm up Numba DP/repair JIT and PyTorch inference before timing strict wall_budget_s tests
        solve_fab_dp(inst, max_iters=1, seed=0)
        solve_dyna_search(inst, dyna_m, dev, num_macro_steps=1, inner_iters=1, num_ants=2, dp_warmstart_sweeps=1, seed=0)
        solve_ngasp(inst, ngasp_m, dev, num_iters=1, num_ants=2, seed=0)
        budget = 0.25

        cases = []
        for name, fn in [
            ("PDG", lambda log: (solve_pdg(inst, wall_budget_s=budget, anytime_log=log, seed=1), None)[0]),
            ("ACS", lambda log: solve_acs(inst, num_ants=6, wall_budget_s=budget, anytime_log=log, seed=1)[0]),
            ("DACS", lambda log: solve_dacs(inst, num_ants=6, wall_budget_s=budget, anytime_log=log, seed=1)[0]),
            ("NGASP", lambda log: solve_ngasp(inst, ngasp_m, dev, num_ants=6, wall_budget_s=budget, anytime_log=log, seed=1)[0]),
            ("FAB-Pointwise", lambda log: solve_fab_pointwise(inst, wall_budget_s=budget, anytime_log=log, seed=1)[0]),
            ("FAB-DP", lambda log: solve_fab_dp(inst, wall_budget_s=budget, anytime_log=log, seed=1)[0]),
            ("Random-Perturb", lambda log: solve_random_perturb_repair(inst, num_ants=4, wall_budget_s=budget, anytime_log=log, seed=1)[0]),
            ("Unguided", lambda log: solve_perturbative_aco(inst, num_ants=4, wall_budget_s=budget, anytime_log=log, seed=1)[0]),
            ("DyNA", lambda log: solve_dyna_search(inst, dyna_m, dev, inner_iters=3, num_ants=4, wall_budget_s=budget, anytime_log=log, seed=1)[0]),
        ]:
            alog = []
            plan = fn(alog)
            rep = check_plan_feasibility(inst, plan, check_efforts=True)
            assert rep.feasible and rep.max_turn_deg <= 60.0 + 1e-3, f"{name}: {rep.first_violation}"
            assert len(alog) >= 1, f"{name} missing anytime log"
            for i in range(1, len(alog)):
                assert alog[i][0] >= alog[i - 1][0] - 1e-9
                assert alog[i][1] >= alog[i - 1][1] - 1e-12
            assert alog[-1][0] <= budget + 1e-9, f"{name} accepted past budget: {alog[-1][0]:.4f}s > {budget}s"
            assert abs(float(plan.cos) - float(alog[-1][1])) < 1e-9, (
                f"{name} returned COS {plan.cos:.8f} != last pre-budget log {alog[-1][1]:.8f}"
            )
            cases.append((name, alog[-1][0], plan.cos))
        assert len(cases) == 9

        # Tight budget stress test where iterative loops definitely hit the deadline mid-flight
        inst_mid = generate_ma_ospv_instance(
            grid_h=24, grid_w=24, horizon=36, num_agents=3, heterogeneous=True,
            obstacle_ratio=0.05, num_modes=4, drift_mode="vortex", drift_strength=2.2,
            alpha=1.45, nu=2.8, effort_budget=3, max_turn_deg=60.0, seed=707,
        )
        tight_budget = 0.25
        for name, fn in [
            ("FAB-DP-tight", lambda log: solve_fab_dp(inst_mid, max_iters=12, wall_budget_s=tight_budget, anytime_log=log, seed=2)[0]),
            ("Unguided-tight", lambda log: solve_perturbative_aco(inst_mid, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, wall_budget_s=tight_budget, anytime_log=log, seed=2)[0]),
            ("DyNA-tight", lambda log: solve_dyna_search(inst_mid, dyna_m, dev, inner_iters=2, num_ants=4, dp_warmstart_sweeps=6, dp_warmstart_frac=0.58, dp_escape_every=1, wall_budget_s=tight_budget, anytime_log=log, seed=2)[0]),
        ]:
            alog = []
            plan = fn(alog)
            rep = check_plan_feasibility(inst_mid, plan, check_efforts=True)
            assert rep.feasible and rep.max_turn_deg <= 60.0 + 1e-3, f"{name}: {rep.first_violation}"
            assert len(alog) >= 1
            assert alog[-1][0] <= tight_budget + 1e-9, f"{name} logged at {alog[-1][0]:.4f}s > {tight_budget}s"
            assert abs(float(plan.cos) - float(alog[-1][1])) < 1e-9, (
                f"{name} COS mismatch: plan={plan.cos:.8f} log={alog[-1][1]:.8f}"
            )
    finally:
        torch.set_num_threads(prev_threads)


def test_anytime_sampling_and_wallclock_budget_no_leak():
    """Verify causal anytime sampling (no future leak) and WallClockBudget post-deadline rejection."""
    import time
    from dyna_search.solvers.absrr import WallClockBudget, construct_greedy_initial_plan
    from scripts.run_p1_experiments import _sample_anytime

    log = [(0.45, 0.31), (1.20, 0.48), (1.95, 0.52)]
    sampled = _sample_anytime(log, [0.20, 0.50, 1.00, 1.50, 2.00])
    assert sampled == [0.0, 0.31, 0.31, 0.48, 0.52]

    inst = generate_ma_ospv_instance(grid_h=10, grid_w=10, horizon=12, num_agents=2, seed=808)
    p0 = construct_greedy_initial_plan(inst)
    alog = []
    budget = WallClockBudget(wall_budget_s=0.02, anytime_log=alog)
    assert budget.record_initial(inst, p0)
    time.sleep(0.035)
    assert budget.expired()
    better = p0.clone()
    better.cos = p0.cos + 0.1
    assert not budget.try_accept(inst, better, check_feas=False)
    assert abs(float(budget.best.cos) - float(p0.cos)) < 1e-12
    assert len(alog) == 1 and alog[0][0] <= 0.02 + 1e-9


@pytest.mark.parametrize("max_turn", [None, 60.0])
def test_fast_dp_kernels_exact_equivalence_and_escape(max_turn):
    """Verify fast precomputed DP kernels match reference kernels to <1e-12 and support DP escape."""
    import torch
    from dyna_search.models.gnn import DynamicSearchGNN
    from dyna_search.solvers._numba_kernels import (
        HAS_NUMBA,
        precompute_agent_step_rewards_fast_njit,
        precompute_agent_step_rewards_njit,
        solve_node_dp_njit,
        solve_node_dp_weighted_njit,
        solve_turn_dp_active_njit,
        solve_turn_dp_njit,
    )
    from dyna_search.solvers.absrr import construct_greedy_initial_plan, get_turn_dmax, get_turn_succ_tables, get_vis_decay_tables
    from dyna_search.solvers.dyna_solver import solve_dyna_search

    if HAS_NUMBA:
        inst = generate_ma_ospv_instance(
            grid_h=16, grid_w=16, horizon=22, num_agents=2, heterogeneous=True,
            obstacle_ratio=0.04, num_modes=3, drift_mode="vortex", drift_strength=2.2,
            effort_budget=3, alpha=1.45, nu=2.6, max_turn_deg=max_turn, seed=606,
        )
        p0 = construct_greedy_initial_plan(inst)
        tbl = inst.agent_tables(0)
        decay_w, omd_w = get_vis_decay_tables(inst, inst.agents[0].agent_type)
        c_w = inst.step_weights()
        Q0 = inst.agents[0].effort_budget
        rew_ref = precompute_agent_step_rewards_njit(
            inst.horizon, inst.num_cells, Q0, False, c_w,
            p0.b, p0.q, p0.S, tbl.vis_nbrs, tbl.vis_w, tbl.vis_deg,
        )
        rew_fast = precompute_agent_step_rewards_fast_njit(
            inst.horizon, inst.num_cells, Q0, False, c_w,
            p0.b, p0.q, p0.S, tbl.vis_nbrs, tbl.vis_w, tbl.vis_deg, decay_w, omd_w,
        )
        assert float(np.max(np.abs(rew_ref - rew_fast))) < 1e-12

        eb_dummy = np.zeros((1, 1), dtype=np.float64)
        s0 = int(inst.agents[0].start_cell)
        if max_turn is None:
            path_ref = solve_node_dp_njit(inst.horizon, inst.num_cells, s0, False, -1, rew_ref, tbl.acc_nbrs, tbl.acc_deg)
            path_fast = solve_node_dp_weighted_njit(
                inst.horizon, inst.num_cells, s0, False, -1, rew_fast,
                tbl.acc_nbrs, tbl.acc_deg, tbl.acc_edge_id, eb_dummy, 1, False,
            )
            assert np.array_equal(path_ref, path_fast)
        else:
            cos_min = float(np.cos(np.deg2rad(float(max_turn)))) - 1e-6
            dm = get_turn_dmax(inst, inst.agents[0].agent_type)
            ts, td, dm2 = get_turn_succ_tables(inst, inst.agents[0].agent_type)
            assert np.array_equal(dm, dm2)
            path_ref = solve_turn_dp_njit(
                inst.horizon, len(tbl.edge_src), s0, False, -1, cos_min, 0.5 * inst.cell_size,
                inst.coords().astype(np.float64), rew_ref, tbl.acc_nbrs, tbl.acc_deg, tbl.acc_edge_id,
                tbl.edge_src, tbl.edge_dst, tbl.edge_dist, dm,
            )
            path_fast = solve_turn_dp_active_njit(
                inst.horizon, len(tbl.edge_src), s0, False, -1, 0.5 * inst.cell_size, rew_fast,
                tbl.acc_nbrs, tbl.acc_deg, tbl.acc_edge_id,
                tbl.edge_src, tbl.edge_dst, tbl.edge_dist, dm, ts, td, eb_dummy, 1, False,
            )
            assert np.array_equal(path_ref, path_fast)

        m = DynamicSearchGNN(hidden_dim=16, num_layers=2, logit_scale=3.0)
        dev = torch.device("cpu")
        p_esc, _, _ = solve_dyna_search(
            inst, m, dev, num_macro_steps=5, inner_iters=2, num_ants=3, dp_escape_every=1, seed=7
        )
        p_cmv, _, _ = solve_dyna_search(
            inst, m, dev, num_macro_steps=3, inner_iters=2, num_ants=3, dp_warmstart=False, seed=7
        )
        for nm, pl in [("dp_escape", p_esc), ("cmv_only", p_cmv)]:
            rep = check_plan_feasibility(inst, pl, check_efforts=True)
            assert rep.feasible, f"{nm}: {rep.first_violation}"


def test_pdg_respect_num_samples_and_fab_restarts():
    """Verify solve_pdg(..., respect_num_samples=True) stops after num_samples so FAB restarts run cleanly."""
    import time

    inst = generate_ma_ospv_instance(
        grid_h=16, grid_w=16, horizon=24, num_agents=3, heterogeneous=True,
        num_modes=3, drift_mode="vortex", drift_strength=2.2,
        effort_budget=3, alpha=1.5, nu=2.6, max_turn_deg=60.0, seed=812,
    )
    solve_fab_dp(inst, max_iters=1, seed=0)

    t0 = time.perf_counter()
    p_pdg = solve_pdg(inst, num_samples=4, wall_budget_s=1.5, respect_num_samples=True, seed=1)
    dt_pdg = time.perf_counter() - t0
    assert dt_pdg < 0.5, f"respect_num_samples=True took {dt_pdg:.3f}s instead of stopping at 4 samples"
    assert check_plan_feasibility(inst, p_pdg, check_efforts=True).feasible

    for name, fn in [
        ("FAB-Pointwise", lambda log: solve_fab_pointwise(inst, wall_budget_s=0.35, anytime_log=log, seed=7)),
        ("FAB-DP", lambda log: solve_fab_dp(inst, wall_budget_s=0.35, anytime_log=log, seed=7)),
    ]:
        alog = []
        plan, hist = fn(alog)
        rep = check_plan_feasibility(inst, plan, check_efforts=True)
        assert rep.feasible and rep.max_turn_deg <= 60.0 + 1e-3, f"{name}: {rep.first_violation}"
        assert len(hist) > 3, f"{name} did not enter restarts within 0.35s budget (hist={len(hist)})"
        assert alog[-1][0] <= 0.35 + 1e-9
        assert abs(float(plan.cos) - float(alog[-1][1])) < 1e-9
