"""Verification of Exact MILP Solver vs Brute-Force Enumeration,
plus Stabilized Batch PPO and all 6 Component Ablation Modes.
"""
import itertools
import numpy as np
import pytest
import torch

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.env.adjoint import evaluate_cos
from dyna_search.models.gnn import DynamicSearchGNN
from dyna_search.solvers.dyna_solver import solve_dyna_search
from dyna_search.solvers.exact_milp import solve_exact_milp
from dyna_search.training.ppo import PPOConfig, ppo_update_on_batch


def _bruteforce_optimal_cos(inst) -> float:
    """Exhaustive path + effort enumeration for tiny verification instances."""
    K, T = inst.num_agents, inst.horizon
    # Enumerate all single/multi-agent paths
    agent_paths = []
    for k in range(K):
        tbl = inst.agent_tables(k)
        s0 = inst.agents[k].start_cell
        paths_k = [[s0]]
        for _t in range(1, T):
            nxt = []
            for p in paths_k:
                u = p[-1]
                for v in tbl.acc_nbrs[u, : tbl.acc_deg[u]]:
                    nxt.append(p + [int(v)])
            paths_k = nxt
        agent_paths.append(paths_k)

    best_cos = -1.0
    for joint_p in itertools.product(*agent_paths):
        paths_arr = np.asarray(joint_p, dtype=np.int32)
        # Enumerate effort allocations at every (k, t)
        choices_per_kt = []
        for k in range(K):
            tbl = inst.agent_tables(k)
            Q_k = inst.agents[k].effort_budget
            for t in range(T):
                s = int(paths_arr[k, t])
                dv = int(tbl.vis_deg[s])
                if dv == 0:
                    choices_per_kt.append([(k, t, np.zeros(0, dtype=np.float64))])
                else:
                    opts = []
                    for comb in itertools.combinations_with_replacement(range(dv), Q_k):
                        e = np.bincount(comb, minlength=dv).astype(np.float64)
                        opts.append((k, t, e))
                    choices_per_kt.append(opts)
        for eff_combo in itertools.product(*choices_per_kt):
            efforts = [
                np.zeros((T, inst.agent_tables(k).vis_nbrs.shape[1]), dtype=np.float64)
                for k in range(K)
            ]
            for k, t, e in eff_combo:
                efforts[k][t, : len(e)] = e
            val = evaluate_cos(inst, paths_arr, efforts)
            if val > best_cos:
                best_cos = val
    return best_cos


@pytest.mark.parametrize("discount", [1.0, 0.90])
def test_exact_milp_matches_bruteforce_single_agent(discount):
    """Exact MILP must match exhaustive brute-force global optimum to < 1e-10!"""
    inst = generate_ma_ospv_instance(
        grid_h=4, grid_w=4, horizon=3, num_agents=1,
        obstacle_ratio=0.0, drift_mode="uniform", drift_strength=1.5,
        alpha=1.1, nu=1.5, effort_budget=2, sensor_gain=0.25,
        discount=discount, seed=11,
    )
    bf_cos = _bruteforce_optimal_cos(inst)
    milp_res = solve_exact_milp(inst, time_limit=20.0)
    assert milp_res.optimal
    assert abs(milp_res.cos - bf_cos) < 1e-10, f"MILP {milp_res.cos} vs BF {bf_cos}"
    assert abs(milp_res.dual_bound_cos - bf_cos) < 1e-6


def test_exact_milp_matches_bruteforce_multi_agent():
    """Exact MILP must match exhaustive brute-force on multi-agent K=2 coupled search."""
    inst = generate_ma_ospv_instance(
        grid_h=4, grid_w=4, horizon=2, num_agents=2, heterogeneous=True,
        obstacle_ratio=0.0, drift_mode="vortex", drift_strength=1.5,
        alpha=1.0, nu=1.2, effort_budget=1, sensor_gain=0.3,
        discount=1.0, seed=29,
    )
    bf_cos = _bruteforce_optimal_cos(inst)
    milp_res = solve_exact_milp(inst, time_limit=20.0)
    assert milp_res.optimal
    assert abs(milp_res.cos - bf_cos) < 1e-10, f"MILP {milp_res.cos} vs BF {bf_cos}"

    # Also verify exactness & optimality gap on K=2, T=5 (larger than brute-force)
    inst5 = generate_ma_ospv_instance(
        grid_h=5, grid_w=5, horizon=5, num_agents=2, heterogeneous=True,
        obstacle_ratio=0.05, drift_mode="vortex", drift_strength=1.8,
        alpha=1.0, nu=1.5, effort_budget=1, sensor_gain=0.2,
        discount=1.0, seed=31,
    )
    res5 = solve_exact_milp(inst5, time_limit=20.0)
    assert res5.plan is not None
    assert abs(res5.cos - evaluate_cos(inst5, res5.plan.paths, res5.plan.efforts)) < 1e-11
    assert res5.cos <= res5.dual_bound_cos + 1e-9


def test_all_six_ablations_and_batch_ppo():
    """Verify all 6 component ablation modes run cleanly and match exact COS, plus batch PPO."""
    device = torch.device("cpu")
    inst = generate_ma_ospv_instance(
        grid_h=10, grid_w=10, horizon=16, num_agents=2,
        heterogeneous=True, drift_mode="vortex", drift_strength=2.0,
        effort_budget=3, sensor_gain=0.14, seed=7,
    )
    model = DynamicSearchGNN(hidden_dim=24, num_layers=3).to(device)

    ablation_configs = [
        ("Full", dict(model=model, static_prior_only=False)),
        ("w/o_ClosedLoop", dict(model=model, static_prior_only=True)),
        ("w/o_Neural", dict(model=None, gamma_neural=0.0)),
        ("w/o_AdjointQ", dict(model=model, use_adjoint_q=False)),
        ("w/o_TimeStrat", dict(model=model, num_epochs=1)),
        ("w/o_WaterFill", dict(model=model, uniform_effort=True)),
        ("w/o_FBA_BSRR", dict(model=model, repair_sweeps=0, polish_init=False)),
    ]
    for name, kw in ablation_configs:
        plan, hist, _ = solve_dyna_search(
            inst, device=device, num_macro_steps=3, inner_iters=2, num_ants=4,
            window_len=6, seed=0, **kw,
        )
        true_cos = evaluate_cos(inst, plan.paths, plan.efforts)
        assert abs(plan.cos - true_cos) < 1e-10, f"{name}: cached {plan.cos} vs true {true_cos}"
        assert all(hist[i] >= hist[i - 1] - 1e-12 for i in range(1, len(hist))), f"{name} non-monotonic"

    # Batch PPO accumulation test
    cfg = PPOConfig(
        num_macro_steps=2, inner_iters=2, num_ants=4, window_len=6,
        repair_sweeps=1, ppo_epochs=2, batch_episodes=2,
    )
    batch_data = []
    for s in [10, 11]:
        ins_s = generate_ma_ospv_instance(grid_h=8, grid_w=8, horizon=12, num_agents=2, seed=s)
        _, _, recs = solve_dyna_search(
            ins_s, model=model, device=device, num_macro_steps=2, inner_iters=2,
            num_ants=4, window_len=6, repair_sweeps=1, record_for_ppo=True, seed=s,
        )
        batch_data.append((ins_s, recs))
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    stats = ppo_update_on_batch(model, opt, batch_data, cfg, device)
    assert "approx_kl" in stats and not np.isnan(stats["loss"])
    assert any(not torch.allclose(p0, p1) for p0, p1 in zip(before, model.parameters()))


def test_ablation_deconfounding_cmv_backward_and_ngasp_smooth_dem():
    """Verify ablation fixes isolate single factors cleanly:
    1. uniform_effort=True preserves CMV global multistart (with uniform effort allocation).
    2. use_adjoint_q=False still executes symmetric backward repair sweeps (Numba & Python parity).
    3. StaticNGASPNet REINFORCE supports unified 2.5D DEM + smooth max_turn_deg rollouts.
    """
    import dyna_search.solvers.baselines as base_mod
    from dyna_search.models.gnn import StaticNGASPNet
    from dyna_search.solvers.absrr import construct_greedy_initial_plan, fba_bsrr_window
    from dyna_search.training.ppo import train_ngasp_reinforce

    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=18, num_agents=2, heterogeneous=True,
        drift_mode="vortex", drift_strength=2.2, effort_budget=3,
        sensor_gain=0.18, seed=19,
    )

    # 1. Confirm CMV multistart runs even when uniform_effort=True
    cmv_calls = []
    orig_cmv = base_mod.solve_cmv

    def spy_cmv(*args, **kwargs):
        cmv_calls.append(kwargs.get("uniform_effort", False))
        return orig_cmv(*args, **kwargs)

    base_mod.solve_cmv = spy_cmv
    try:
        p_wf = construct_greedy_initial_plan(inst, uniform_effort=True, polish=False, use_global_multistart=True)
    finally:
        base_mod.solve_cmv = orig_cmv
    assert cmv_calls == [True], f"Expected solve_cmv(..., uniform_effort=True), got {cmv_calls}"
    assert abs(p_wf.cos - evaluate_cos(inst, p_wf.paths, p_wf.efforts)) < 1e-11

    # 2. Confirm use_adjoint_q=False runs backward sweep identically in Numba & pure Python
    base = construct_greedy_initial_plan(inst, polish=False)
    p_py, mv_py = fba_bsrr_window(inst, base.clone(True), 0, inst.horizon - 1, max_sweeps=2, use_adjoint_q=False, use_numba=False)
    p_nb, mv_nb = fba_bsrr_window(inst, base.clone(True), 0, inst.horizon - 1, max_sweeps=2, use_adjoint_q=False, use_numba=True)
    assert mv_py == mv_nb
    assert abs(p_py.cos - p_nb.cos) < 1e-11
    assert abs(p_nb.cos - evaluate_cos(inst, p_nb.paths, p_nb.efforts)) < 1e-11

    # 3. Confirm NGASP REINFORCE runs cleanly on unified DEM + max_turn_deg sampler
    ngasp_m = StaticNGASPNet(hidden_dim=16, num_layers=3)

    def unified_sampler(s: int):
        return generate_ma_ospv_instance(
            grid_h=10, grid_w=10, horizon=14, num_agents=2, heterogeneous=True,
            cell_size=30.0, alpha=43.5, nu=115.0, obstacle_ratio=0.0,
            num_modes=3, drift_mode="uniform", drift_strength=2.0, effort_budget=2,
            sensor_gain=0.8, use_25d_dem=True, dem_relief_m=200.0,
            uav_altitude_agl=60.0, fov_half_angle_deg=68.0, max_turn_deg=60.0, seed=s,
        )

    train_ngasp_reinforce(ngasp_m, unified_sampler, device=torch.device("cpu"), num_episodes=2, num_ants=3, seed=5)
