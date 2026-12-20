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


def test_lns_op2_dual_strip_and_turn_feasibility() -> None:
    """Verify Op2 (Coupled-Pair) zeroing of both efforts prevents double-subtraction,
    tests both (k1->k2) and (k2->k1) orderings on 55-deg turn + depot-locked DEM instances,
    and ensures clean full rollback on rejection."""
    from dataclasses import replace
    from dyna_search.env.adjoint import compute_survival_factors
    from dyna_search.solvers.absrr import TimeStratifiedPheromone
    from dyna_search.solvers.feasibility import check_trajectory_feasibility
    from dyna_search.solvers.lns_ops import (
        OP_COUPLED_PAIR,
        CandidateWindow,
        execute_lns_operator,
    )

    inst = generate_ma_ospv_instance(
        grid_h=14,
        grid_w=14,
        horizon=18,
        num_agents=3,
        heterogeneous=True,
        cell_size=30.0,
        alpha=45.0,
        nu=110.0,
        obstacle_ratio=0.0,
        use_25d_dem=True,
        dem_relief_m=240.0,
        uav_altitude_agl=55.0,
        fov_half_angle_deg=72.0,
        effort_budget=4,
        sensor_gain=4.5,
        max_turn_deg=55.0,
        seed=901,
    )
    inst.agents = [replace(ag, depot_cell=ag.start_cell) for ag in inst.agents]
    base = construct_dp_warmstart_plan(inst, max_sweeps=1, polish=False)
    ws = LNSWorkspace.from_plan(inst, base)
    pheromone = TimeStratifiedPheromone(inst, num_epochs=4, rho=0.25)
    pheromone.update(base)
    budget = WallClockBudget(wall_budget_s=None)
    budget.record_initial(inst, base, check_feas=True)

    # Test both pair_full (even with depot via DP) and pair_window (sub-window bridge)
    c_full = CandidateWindow(kind="pair_full", agent_a=0, agent_b=2, t_a=0, t_b=inst.horizon - 1, is_bridge=False, tier=4)
    c_win = CandidateWindow(kind="pair_window", agent_a=0, agent_b=1, t_a=2, t_b=10, is_bridge=True, tier=3)

    for cand_spec in (c_win, c_full):
        for pair_order in (0, 1):
            cur = base.clone(copy_cache=True)
            # rng seed chosen or explicit forced_pair_order passed if supported; also check rng seeds
            rng = np.random.default_rng(100 + pair_order * 777)
            out_plan, op_dt, _ = execute_lns_operator(
                inst,
                ws,
                cur,
                pheromone,
                op_id=OP_COUPLED_PAIR,
                cand=cand_spec,
                temp_tier_idx=1,
                rng=rng,
                budget=budget,
                forced_pair_order=pair_order,
            )
            assert op_dt >= 0.0
            assert out_plan is not None
            assert check_trajectory_feasibility(inst, out_plan.paths).feasible
            for k in range(inst.num_agents):
                assert np.all(out_plan.efforts[k].sum(axis=1) <= inst.agents[k].effort_budget + 1e-9)
            # Exact check against compute_survival_factors proves zero double-subtraction!
            ref_S = compute_survival_factors(inst, out_plan.paths, out_plan.efforts)
            assert np.max(np.abs(out_plan.S - ref_S)) < 1e-12
            assert abs(float(out_plan.cos) - evaluate_cos(inst, out_plan.paths, out_plan.efforts)) < 1e-12
            # Confirm original base state was never mutated by candidate evaluation!
            assert np.array_equal(base.paths, cur.paths)
            assert np.allclose(base.S, cur.S, atol=1e-12)
            assert abs(float(cur.cos) - float(base.cos)) < 1e-12


def test_lns_masking_k1_and_depot() -> None:
    """Verify action masks never yield all-False under K=1 or depot-locked horizons,
    Op1 cleanly eliminates W0/W1 aliasing (exactly K targets), and Op3 gets singleton mask."""
    from dyna_search.solvers.lns_ops import (
        OP_COUPLED_PAIR,
        OP_ESCAPE,
        OP_LOCAL_FBA,
        OP_SINGLE_DP,
        LNSAcceptanceCriterion,
        generate_candidate_windows,
        valid_action_masks,
    )

    inst_k1 = generate_ma_ospv_instance(
        grid_h=10, grid_w=10, horizon=14, num_agents=1, effort_budget=2, seed=911
    )
    p1 = construct_dp_warmstart_plan(inst_k1, max_sweeps=1, polish=False)
    cands1 = generate_candidate_windows(inst_k1, p1)
    op_mask1 = valid_action_masks(inst_k1, cands1)["op_mask"]
    assert op_mask1[OP_LOCAL_FBA]
    assert op_mask1[OP_SINGLE_DP]
    assert not op_mask1[OP_COUPLED_PAIR]
    assert op_mask1[OP_ESCAPE]
    tgt1 = valid_action_masks(inst_k1, cands1)["tgt_masks"]
    assert int(tgt1[OP_SINGLE_DP].sum()) == 1
    assert int(tgt1[OP_ESCAPE].sum()) == 1
    assert int(tgt1[OP_LOCAL_FBA].sum()) >= 1

    from dataclasses import replace as dc_replace
    inst_depot = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=14, num_agents=3, effort_budget=2,
        max_turn_deg=55.0, seed=912,
    )
    inst_depot.agents = [dc_replace(ag, depot_cell=ag.start_cell) for ag in inst_depot.agents]
    p2 = construct_dp_warmstart_plan(inst_depot, max_sweeps=1, polish=False)
    cands2 = generate_candidate_windows(inst_depot, p2)
    masks2 = valid_action_masks(inst_depot, cands2)
    assert np.all(masks2["op_mask"])
    assert int(masks2["tgt_masks"][OP_SINGLE_DP].sum()) == 3
    assert int(masks2["tgt_masks"][OP_ESCAPE].sum()) == 1
    assert int(masks2["tgt_masks"][OP_COUPLED_PAIR].sum()) >= 1
    # Check acceptance criterion outcomes (3=new best, 2=improve current, 1=explore, 0=reject)
    acc = LNSAcceptanceCriterion(tol_max=0.01, cos_init=0.5)
    assert acc.classify(0.75, 0.70, 0.72, progress=0.2, allow_explore=False) == 3
    assert acc.classify(0.71, 0.70, 0.72, progress=0.2, allow_explore=False) == 2
    assert acc.classify(0.719, 0.72, 0.72, progress=0.2, allow_explore=True) == 1
    assert acc.classify(0.60, 0.70, 0.72, progress=0.2, allow_explore=True) == 0


def test_adaptive_alns_ropke_pisinger_and_budget_stats() -> None:
    """Verify AdaptiveALNSPolicy weight updates (seg_len=8, rho=0.2, p_min=0.03),
    shared acceptance criterion (current_plan vs best_plan), 100% turn feasibility on 55-deg DEM,
    and strict budget/overrun/warmstart timing telemetry."""
    from dyna_search.solvers.dyna_lns import ALNSConfig, AdaptiveALNSPolicy, solve_dyna_lns
    from dyna_search.solvers.feasibility import check_trajectory_feasibility
    from dyna_search.solvers.lns_ops import OP_COUPLED_PAIR, OP_ESCAPE, OP_LOCAL_FBA, OP_SINGLE_DP

    # 1. Deterministic weight-update verification
    cfg = ALNSConfig(seg_len=8, rho=0.2, scores=(10.0, 5.0, 1.0, 0.0), p_min=0.03, stag_escape_thresh=3)
    pol = AdaptiveALNSPolicy(cfg)
    for _ in range(8):
        pol.record_outcome(OP_COUPLED_PAIR, cand_tier=4, temp_idx=1, outcome_code=3)  # +10 each
    assert pol.op_weights[OP_COUPLED_PAIR] > 1.0  # 0.8*1 + 0.2*10 = 2.8
    assert abs(float(pol.op_weights[OP_COUPLED_PAIR]) - 2.8) < 1e-9
    assert pol.op_weights[OP_LOCAL_FBA] == 1.0  # unused weight kept at 1.0

    # Verify Op3 capped <= 0.03 + 1e-9 when stag_cnt < stag_escape_thresh
    op_m = np.array([True, True, True, True])
    p_no_stag = pol.op_probabilities(op_m, stag_cnt=0)
    assert p_no_stag[OP_ESCAPE] <= 0.03 + 1e-9
    assert np.all(p_no_stag >= 0.03 - 1e-9)
    assert abs(float(p_no_stag.sum()) - 1.0) < 1e-9

    # 2. End-to-end solver run on 55-deg 2.5D DEM across all 3 non-neural modes
    inst = generate_ma_ospv_instance(
        grid_h=16, grid_w=16, horizon=20, num_agents=3, heterogeneous=True,
        cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
        use_25d_dem=True, dem_relief_m=240.0, uav_altitude_agl=55.0,
        fov_half_angle_deg=72.0, effort_budget=4, sensor_gain=4.5,
        max_turn_deg=55.0, seed=920,
    )
    for mode in ("random_lns", "heuristic_alns", "adaptive_alns"):
        best_p, hist, metrics = solve_dyna_lns(
            inst, mode=mode, wall_budget_s=0.45, dp_warmstart_frac=0.15, seed=11,
        )
        assert check_trajectory_feasibility(inst, best_p.paths).feasible
        assert abs(float(best_p.cos) - evaluate_cos(inst, best_p.paths, best_p.efforts)) < 1e-10
        assert hist[-1] >= hist[0] - 1e-12
        assert metrics["warmstart_s"] <= 0.45 + 0.10  # bounded light warmstart
        assert "cos_at_budget" in metrics
        assert "returned_s" in metrics
        assert "budget_overrun_s" in metrics
        assert "last_accept_s" in metrics
        assert sum(metrics["op_counts"].values()) == metrics["macro_steps"]


def test_numba_bounded_turn_reach_matches_python_reference() -> None:
    """Verify Numba bounded_turn_reach_njit matches _bounded_turn_reachable element-for-element."""
    from dyna_search.solvers._numba_kernels import bounded_bfs_dist_njit, bounded_turn_reach_njit
    from dyna_search.solvers.absrr import _bounded_bfs_distances, _bounded_turn_reachable

    inst = generate_ma_ospv_instance(
        grid_h=16, grid_w=16, horizon=16, num_agents=2,
        alpha=2.2, nu=3.5, effort_budget=2, max_turn_deg=60.0, seed=940,
    )
    tbl = inst.type_tables[0]
    coords64 = inst.coords().astype(np.float64)
    anchor = int(inst.agents[0].start_cell)
    post_anchor = int(tbl.acc_nbrs[anchor, 0])
    if post_anchor == anchor:
        post_anchor = int(tbl.acc_nbrs[anchor, min(1, int(tbl.acc_deg[anchor]) - 1)])
    max_hops = 6
    cos_min = float(np.cos(np.deg2rad(60.0))) - 1e-6

    ref_dist = _bounded_bfs_distances(tbl.rev_acc_nbrs, tbl.rev_acc_deg, anchor, max_hops)
    ref_layers = _bounded_turn_reachable(
        tbl, coords64, ref_dist, anchor, post_anchor, max_hops, cos_min
    )
    nb_dist = bounded_bfs_dist_njit(tbl.rev_acc_nbrs, tbl.rev_acc_deg, anchor, max_hops)
    nb_reach = bounded_turn_reach_njit(
        len(tbl.edge_src), max_hops, anchor, post_anchor, cos_min, coords64, nb_dist,
        tbl.acc_nbrs, tbl.acc_deg, tbl.acc_edge_id,
        tbl.rev_acc_nbrs, tbl.rev_acc_deg, tbl.edge_src, tbl.edge_dst,
    )
    for rem in range(max_hops):
        nb_pairs = {
            (int(tbl.edge_src[e]), int(tbl.edge_dst[e]))
            for e in np.nonzero(nb_reach[rem])[0]
        }
        assert nb_pairs == ref_layers[rem], f"Mismatch at layer rem={rem}"


def test_lns_features_q_normalization_and_scale() -> None:
    """Verify normalized q_g eliminates discount/horizon scale drift, static topology cache
    reduces rebuilds, and candidate vectors (u_cand, u_mlp_summary, u_global) stay finite
    and scale-invariant across 16x16 and 48x48 maps."""
    from dyna_search.models.lns_features import (
        LNS_CAND_DIM,
        LNS_GLOBAL_DIM,
        LNS_MLP_SUMMARY_DIM,
        build_static_lns_cache,
        extract_candidate_vectors,
        extract_lns_graph_features,
    )
    from dyna_search.solvers.absrr import TimeStratifiedPheromone
    from dyna_search.solvers.lns_ops import generate_candidate_windows

    for n, disc, sd in ((16, 1.0, 951), (16, 0.85, 951), (48, 0.96, 952)):
        inst = generate_ma_ospv_instance(
            grid_h=n, grid_w=n, horizon=24, num_agents=3, heterogeneous=True,
            cell_size=30.0, alpha=45.0, nu=110.0, obstacle_ratio=0.0,
            use_25d_dem=True, dem_relief_m=220.0, uav_altitude_agl=55.0,
            fov_half_angle_deg=70.0, effort_budget=4, sensor_gain=4.0,
            discount=disc, seed=sd,
        )
        plan = construct_dp_warmstart_plan(inst, max_sweeps=1, polish=False)
        pher = TimeStratifiedPheromone(inst, num_epochs=4, rho=0.25)
        pher.update(plan)
        st_cache = build_static_lns_cache(inst, num_epochs=4)
        feats = extract_lns_graph_features(inst, plan, pher, st_cache)

        assert len(feats) == len(inst.type_tables)
        for f in feats:
            assert f.node_feats.shape == (4, n * n, 16)
            assert np.all(np.isfinite(f.node_feats))
            assert np.all(np.isfinite(f.edge_feats))
            # Feature 10 is normalized log1p(q_g / q_mean) -> non-negative & bounded across discounts!
            q_feat = f.node_feats[:, :, 10]
            assert q_feat.min() >= 0.0
            assert q_feat.max() < 10.0

        cands = generate_candidate_windows(inst, plan)
        u_cand, u_mlp, u_global = extract_candidate_vectors(
            inst, plan, pher, cands,
            stag_cnt=1, rem_budget_frac=0.6, last_dt=0.02,
            agent_last_imp=np.zeros(3, dtype=np.int64),
            agent_win_ema=np.zeros(3, dtype=np.float64),
        )
        C = len(cands)
        assert u_cand.shape == (C, LNS_CAND_DIM)
        assert u_mlp.shape == (C, LNS_MLP_SUMMARY_DIM)
        assert u_global.shape == (LNS_GLOBAL_DIM,)
        assert np.all(np.isfinite(u_cand))
        assert np.all(np.isfinite(u_mlp))
        assert np.all(np.isfinite(u_global))


def test_controller_equivariance_masking_and_gradients() -> None:
    """Verify NeuralLNSController and MLPLNSController work across K=1, K=3, and K=6
    on varying map scales (16x16 to 36x36), enforce valid masking (Op2 blocked for K=1,
    Op3 singleton target logp=0), and yield finite gradients across all heads + critic."""
    import torch
    from dyna_search.models.lns_controller import MLPLNSController, NeuralLNSController
    from dyna_search.models.lns_features import (
        build_static_lns_cache,
        extract_candidate_vectors,
        extract_lns_graph_features,
    )
    from dyna_search.solvers.absrr import TimeStratifiedPheromone
    from dyna_search.solvers.lns_ops import (
        OP_COUPLED_PAIR,
        OP_ESCAPE,
        generate_candidate_windows,
        valid_action_masks,
    )

    dev = torch.device("cpu")
    gnn_ctrl = NeuralLNSController(hidden_dim=32, num_layers=4).to(dev)
    mlp_ctrl = MLPLNSController(hidden_dim=64).to(dev)

    for K, n, sd in ((1, 16, 961), (3, 24, 962), (6, 36, 963)):
        inst = generate_ma_ospv_instance(
            grid_h=n, grid_w=n, horizon=20, num_agents=K, heterogeneous=(K >= 2),
            effort_budget=3, seed=sd,
        )
        plan = construct_dp_warmstart_plan(inst, max_sweeps=1, polish=False)
        pher = TimeStratifiedPheromone(inst, num_epochs=4, rho=0.25)
        st_cache = build_static_lns_cache(inst, num_epochs=4)
        feats = extract_lns_graph_features(inst, plan, pher, st_cache)
        cands = generate_candidate_windows(inst, plan)
        u_cand, u_mlp, u_global = extract_candidate_vectors(inst, plan, pher, cands)
        masks = valid_action_masks(inst, cands)

        for ctrl, is_gnn in ((gnn_ctrl, True), (mlp_ctrl, False)):
            ctrl.zero_grad()
            H_list = ctrl.encode_spatial(feats, dev, no_grad=False) if is_gnn else None
            out = ctrl.act_and_value(
                H_list, inst, plan.paths, cands, u_cand, u_mlp, u_global, masks, device=dev
            )
            op = int(out["op"])
            if K == 1:
                assert op != OP_COUPLED_PAIR
            assert out["log_prob"].requires_grad
            assert out["value"].requires_grad
            assert torch.isfinite(out["log_prob"])
            assert torch.isfinite(out["entropy"])
            assert torch.isfinite(out["value"])

            # Verify Op3 singleton mask gives zero target log-prob contribution cleanly
            if masks["op_mask"][OP_ESCAPE]:
                esc_tgt = int(np.nonzero(masks["tgt_masks"][OP_ESCAPE])[0][0])
                out_esc = ctrl.act_and_value(
                    H_list, inst, plan.paths, cands, u_cand, u_mlp, u_global, masks,
                    device=dev, chosen_action=(OP_ESCAPE, esc_tgt, 1),
                )
                assert abs(float(out_esc["tgt_log_prob"].item())) < 1e-6

            loss = -out["log_prob"] - 0.01 * out["entropy"] + 0.5 * (out["value"] ** 2)
            loss.backward()
            grad_norms = [p.grad.abs().sum().item() for p in ctrl.parameters() if p.grad is not None]
            assert len(grad_norms) > 0 and sum(grad_norms) > 0.0
            for p in ctrl.parameters():
                if p.grad is not None:
                    assert torch.all(torch.isfinite(p.grad))


def test_lns_ppo_chunk_bootstrapping_and_gradients() -> None:
    """Verify 16-step chunked rollout GAE bootstrapping (done=False uses V_next; done=True uses 0),
    static H_0 vs dynamic H_m GNN refresh counts, and PPO parameter updates across
    Dynamic-GNN, Static-GNN, and MLP-PPO (both FixedBudget and Eff reward modes)."""
    import torch
    from dyna_search.models.lns_controller import MLPLNSController, NeuralLNSController
    from dyna_search.solvers.dyna_lns import solve_dyna_lns
    from dyna_search.training.lns_ppo import (
        LNSPPOConfig,
        compute_chunk_gae,
        ppo_update_on_chunks,
        train_lns_ppo,
    )

    # 1. Exact hand-verified GAE check on non-terminal vs terminal chunk
    dummy_chunk_cont = {
        "steps": [
            {"reward": 0.2, "value": 0.5},
            {"reward": 0.1, "value": 0.4},
        ],
        "done": False,
        "bootstrap_value": 0.3,
    }
    adv_c, ret_c = compute_chunk_gae(dummy_chunk_cont, gamma_rl=1.0, gae_lambda=0.9)
    # t=1: delta1 = 0.1 + 1.0*0.3 - 0.4 = 0.0 -> A1 = 0.0
    # t=0: delta0 = 0.2 + 1.0*0.4 - 0.5 = 0.1 -> A0 = 0.1 + 1.0*0.9*0.0 = 0.1
    assert abs(float(adv_c[1]) - 0.0) < 1e-6
    assert abs(float(adv_c[0]) - 0.1) < 1e-6
    assert abs(float(ret_c[0]) - 0.6) < 1e-6

    dummy_chunk_done = {
        "steps": [{"reward": 0.2, "value": 0.5}, {"reward": 0.1, "value": 0.4}],
        "done": True,
        "bootstrap_value": 99.0,  # MUST be ignored when done=True!
    }
    adv_d, ret_d = compute_chunk_gae(dummy_chunk_done, gamma_rl=1.0, gae_lambda=0.9)
    # t=1: delta1 = 0.1 + 0.0 - 0.4 = -0.3 -> A1 = -0.3, ret1 = 0.1
    # t=0: delta0 = 0.2 + 0.4 - 0.5 = 0.1 -> A0 = 0.1 + 0.9*(-0.3) = -0.17, ret0 = 0.33
    assert abs(float(adv_d[1]) - (-0.3)) < 1e-6
    assert abs(float(adv_d[0]) - (-0.17)) < 1e-6
    assert abs(float(ret_d[1]) - 0.1) < 1e-6

    # 2. Verify Static-GNN encodes H_0 exactly once while Dynamic-GNN encodes on acceptance
    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=16, num_agents=3, heterogeneous=True,
        effort_budget=3, seed=971,
    )
    dev = torch.device("cpu")
    gnn_ctrl = NeuralLNSController(hidden_dim=32, num_layers=3).to(dev)

    enc_calls = [0]
    orig_enc = gnn_ctrl.encode_spatial

    def counted_enc(*args, **kwargs):
        enc_calls[0] += 1
        return orig_enc(*args, **kwargs)

    gnn_ctrl.encode_spatial = counted_enc  # type: ignore[method-assign]
    _, _, meta_static = solve_dyna_lns(
        inst, mode="neural_static", controller=gnn_ctrl, device=dev,
        max_macro_steps=10, dp_warmstart_frac=0.15, record_rollout=True, rollout_chunk_len=4, seed=5,
    )
    assert enc_calls[0] == 1
    assert sum(len(ch["steps"]) for ch in meta_static["rollout_chunks"]) == 10
    assert meta_static["rollout_chunks"][0]["done"] is False
    assert meta_static["rollout_chunks"][-1]["done"] is True
    # Every chunk step has non-None feats at step 0 for PPO graph backward
    for ch in meta_static["rollout_chunks"]:
        assert ch["steps"][0]["feats"] is not None

    gnn_ctrl.encode_spatial = orig_enc  # restore clean method
    _, _, meta_dyn = solve_dyna_lns(
        inst, mode="neural_dynamic", controller=gnn_ctrl, device=dev,
        max_macro_steps=10, record_rollout=True, rollout_chunk_len=4, reward_mode="efficiency", seed=5,
    )
    assert len(meta_dyn["rollout_chunks"]) >= 2

    # 3. Verify PPO parameter updates across FixedBudget & Eff, and GNN (dyn/static) + MLP
    for mode, ctrl_cls, rmode in (
        ("neural_dynamic", lambda: NeuralLNSController(hidden_dim=32, num_layers=3), "fixed_budget"),
        ("neural_static", lambda: NeuralLNSController(hidden_dim=32, num_layers=3), "efficiency"),
        ("mlp_ppo", lambda: MLPLNSController(hidden_dim=64), "fixed_budget"),
    ):
        ctrl = ctrl_cls().to(dev)
        opt = torch.optim.AdamW(ctrl.parameters(), lr=3e-4)
        _, _, meta_r = solve_dyna_lns(
            inst, mode=mode, controller=ctrl, device=dev,
            max_macro_steps=8, record_rollout=True, rollout_chunk_len=4, reward_mode=rmode, seed=7,
        )
        w_before = [p.detach().clone() for p in ctrl.parameters() if p.requires_grad]
        stats = ppo_update_on_chunks(
            ctrl, opt, inst, meta_r["rollout_chunks"], LNSPPOConfig(reward_mode=rmode), dev, mode=mode
        )
        assert np.isfinite(stats["loss"])
        delta_w = sum(
            float((p.detach() - wb).abs().sum().item())
            for p, wb in zip((p for p in ctrl.parameters() if p.requires_grad), w_before)
        )
        assert delta_w > 0.0

    # 4. Short train_lns_ppo curriculum smoke
    val_list = [inst]
    ctrl_tr = NeuralLNSController(hidden_dim=32, num_layers=3).to(dev)
    cfg_tr = LNSPPOConfig(rollout_chunk=4, batch_episodes=2, ppo_epochs=2, train_wall_budget_s=0.35)
    _, logs = train_lns_ppo(
        ctrl_tr, lambda s: generate_ma_ospv_instance(12, 12, 16, 2, effort_budget=2, seed=s),
        val_list, cfg_tr, dev, mode="neural_dynamic", num_episodes=2, eval_every=2, seed=11,
    )
    assert len(logs) >= 1 and "val_advantage" in logs[-1]


def test_review_fixes_eff_scale_state_and_cache(monkeypatch) -> None:
    """RED->GREEN checks for normalized Eff-PPO reward, chunk reuse, training mode, and cache sync."""
    import time

    import torch

    from dyna_search.env.adjoint import backward_adjoint, forward_belief
    import dyna_search.models.lns_features as lns_feat
    from dyna_search.models.lns_controller import MLPLNSController, NeuralLNSController
    from dyna_search.solvers.absrr import TimeStratifiedPheromone, WallClockBudget
    from dyna_search.solvers.dyna_lns import solve_dyna_lns

    inst = generate_ma_ospv_instance(
        grid_h=10, grid_w=10, horizon=14, num_agents=2, heterogeneous=True, effort_budget=2, seed=981
    )
    dev = torch.device("cpu")
    ctrl = NeuralLNSController(hidden_dim=16, num_layers=2).to(dev)
    mlp = MLPLNSController(hidden_dim=32).to(dev)
    pher = TimeStratifiedPheromone(inst, num_epochs=4, rho=0.25)

    # 1. preserve self.training state on encode_spatial(no_grad=True) and value_only()
    plan0 = construct_greedy_initial_plan(inst, polish=True)
    pher.update(plan0)
    feats = lns_feat.extract_lns_graph_features(inst, plan0, pher)
    from dyna_search.solvers.lns_ops import generate_candidate_windows

    cands = generate_candidate_windows(inst, plan0)
    u_c, u_m, u_g = lns_feat.extract_candidate_vectors(inst, plan0, pher, cands)
    ctrl.train()
    H0 = ctrl.encode_spatial(feats, device=dev, no_grad=True)
    assert ctrl.training is True
    _ = ctrl.value_only(H0, inst, plan0, cands, u_c, u_m, u_g, device=dev)
    assert ctrl.training is True
    mlp.train()
    _ = mlp.value_only(None, inst, plan0, cands, u_c, u_m, u_g, device=dev)
    assert mlp.training is True

    # 2. record_initial sets cos_at_budget = 0.0 when already expired at t_start + wall_budget_s
    clk = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clk[0])
    wb = WallClockBudget(wall_budget_s=1.0)
    clk[0] = 102.0  # simulate init itself exceeding deadline
    assert wb.record_initial(inst, plan0, check_feas=False) is True
    assert wb.best_is_strictly_within_budget is False
    assert wb.cos_at_budget == 0.0
    monkeypatch.undo()

    # 3. Eff-PPO scaled reward matches normalized COS identity + no double extract across chunks
    extract_calls = [0]
    orig_ext = lns_feat.extract_candidate_vectors

    def counted_ext(*args, **kwargs):
        extract_calls[0] += 1
        return orig_ext(*args, **kwargs)

    monkeypatch.setattr(lns_feat, "extract_candidate_vectors", counted_ext)
    best_eff, _, meta_eff = solve_dyna_lns(
        inst,
        mode="neural_dynamic",
        controller=ctrl,
        device=dev,
        max_macro_steps=10,
        rollout_chunk_len=4,
        record_rollout=True,
        reward_mode="efficiency",
        seed=23,
    )
    n_acc_eff = sum(meta_eff["op_accepts"].values())
    assert extract_calls[0] <= min(10, n_acc_eff + 1), (
        f"Expected <= min(10, {n_acc_eff + 1}) extractions (plan_ver cache + no chunk duplicate), got {extract_calls[0]}"
    )
    steps = [st for ch in meta_eff["rollout_chunks"] for st in ch["steps"]]
    recon = sum(st["reward"] * (st["dt"] + 0.01) / 0.04 for st in steps)
    exp = (float(best_eff.cos) - float(meta_eff["warmstart_cos"])) / max(
        1.0 - float(meta_eff["warmstart_cos"]), 1e-3
    )
    assert abs(recon - exp) < 1e-9

    # 4. Mid-run plan returned caches match forward_belief / backward_adjoint within <1e-12
    b_ref, _ = forward_belief(inst, best_eff.S)
    q_ref = backward_adjoint(inst, best_eff.S)
    assert float(np.max(np.abs(best_eff.b - b_ref))) < 1e-12
    assert float(np.max(np.abs(best_eff.q - q_ref))) < 1e-12


def test_neural_sampling_reproducible_against_global_torch_rng() -> None:
    """Fix 1 RED->GREEN: Stochastic neural sampling must be pinned to solver seed, independent of global torch RNG."""
    import torch

    from dyna_search.models.lns_controller import MLPLNSController, NeuralLNSController
    from dyna_search.solvers.dyna_lns import solve_dyna_lns

    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=16, num_agents=3, heterogeneous=True, effort_budget=3, seed=991
    )
    dev = torch.device("cpu")
    for mode, ctrl in (
        ("neural_dynamic", NeuralLNSController(hidden_dim=16, num_layers=2).to(dev)),
        ("mlp_ppo", MLPLNSController(hidden_dim=32).to(dev)),
    ):
        torch.manual_seed(71)
        p1, _, m1 = solve_dyna_lns(
            inst, mode=mode, controller=ctrl, device=dev,
            max_macro_steps=6, deterministic=False, record_rollout=True, seed=5000,
        )
        torch.manual_seed(72)
        p2, _, m2 = solve_dyna_lns(
            inst, mode=mode, controller=ctrl, device=dev,
            max_macro_steps=6, deterministic=False, record_rollout=True, seed=5000,
        )
        acts1 = [(s["op"], s["tgt_idx"], s["temp_idx"]) for ch in m1["rollout_chunks"] for s in ch["steps"]]
        acts2 = [(s["op"], s["tgt_idx"], s["temp_idx"]) for ch in m2["rollout_chunks"] for s in ch["steps"]]
        assert acts1 == acts2
        assert abs(float(p1.cos) - float(p2.cos)) < 1e-12
        assert "torch_action_seed" in m1 and m1["seed"] == 5000


def test_budget_try_accept_post_feasibility_and_end_timing(monkeypatch) -> None:
    """Fix 2 RED->GREEN: Reject candidates whose feasibility verification finishes past deadline,
    and measure final returned_s after final populate_cache and feasibility verification."""
    import time

    import dyna_search.solvers.absrr as absrr_mod
    import dyna_search.solvers.dyna_lns as dyna_lns_mod
    from dyna_search.solvers.absrr import WallClockBudget

    inst = generate_ma_ospv_instance(
        grid_h=10, grid_w=10, horizon=12, num_agents=2, effort_budget=2, max_turn_deg=60.0, seed=992
    )
    init_p = construct_greedy_initial_plan(inst, polish=False)
    better_p = construct_greedy_initial_plan(inst, polish=True)
    # Construct cand guaranteed to improve COS slightly if equal
    better_p = better_p.clone(copy_cache=True)
    better_p.cos = float(init_p.cos) + 0.05

    clk = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clk[0])
    wb = WallClockBudget(wall_budget_s=2.0)
    clk[0] = 100.05
    assert wb.record_initial(inst, init_p, check_feas=True) is True

    orig_feas = absrr_mod.check_trajectory_feasibility

    def slow_feas(i, paths):
        res = orig_feas(i, paths)
        clk[0] = 102.01  # exceeds 2.0s deadline DURING feasibility check
        return res

    monkeypatch.setattr(absrr_mod, "check_trajectory_feasibility", slow_feas)
    clk[0] = 101.99  # starts before 102.00 deadline
    accepted = wb.try_accept(inst, better_p, check_feas=True)
    assert accepted is False
    assert abs(float(wb.cos_at_budget) - float(init_p.cos)) < 1e-12
    monkeypatch.undo()

    # Check end-to-end returned_s includes final populate_cache time inside solve_dyna_lns
    clk2 = [200.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clk2[0])
    orig_pop = dyna_lns_mod.populate_cache

    def slow_pop(i, p):
        clk2[0] += 0.25
        return orig_pop(i, p)

    monkeypatch.setattr(dyna_lns_mod, "populate_cache", slow_pop)
    _, _, meta = dyna_lns_mod.solve_dyna_lns(inst, mode="random_lns", max_macro_steps=2, seed=1)
    assert meta["returned_s"] >= 0.25


def test_ppo_chunk_boundary_budget_expiry_marks_done_true(monkeypatch) -> None:
    """Fix 3 RED->GREEN: Reaching wall budget inside chunk-boundary value_only or before next action
    must mark the final chunk done=True with bootstrap_value=0.0."""
    import time

    import torch

    from dyna_search.models.lns_controller import NeuralLNSController
    import dyna_search.solvers.dyna_lns as dyna_lns_mod

    inst = generate_ma_ospv_instance(
        grid_h=10, grid_w=10, horizon=12, num_agents=2, heterogeneous=True, effort_budget=2, seed=993
    )
    dev = torch.device("cpu")

    # Case A: timeout right during chunk-boundary value_only
    ctrl_a = NeuralLNSController(hidden_dim=16, num_layers=2).to(dev)
    clk_a = [300.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clk_a[0])
    orig_vo = ctrl_a.value_only

    def slow_vo(*args, **kwargs):
        val = orig_vo(*args, **kwargs)
        clk_a[0] = 302.05  # expires right inside value_only at step 4!
        return val + 0.123  # ensure non-zero before fix

    monkeypatch.setattr(ctrl_a, "value_only", slow_vo)
    _, _, m_a = dyna_lns_mod.solve_dyna_lns(
        inst, mode="neural_dynamic", controller=ctrl_a, device=dev,
        wall_budget_s=2.0, dp_warmstart_frac=0.15, max_macro_steps=8,
        rollout_chunk_len=4, record_rollout=True, seed=3,
    )
    monkeypatch.undo()
    assert len(m_a["rollout_chunks"]) == 1
    assert m_a["rollout_chunks"][-1]["done"] is True
    assert m_a["rollout_chunks"][-1]["bootstrap_value"] == 0.0

    # Case B: value_only succeeds within budget, then budget expires inside act_and_value of step 4
    ctrl_b = NeuralLNSController(hidden_dim=16, num_layers=2).to(dev)
    clk_b = [400.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clk_b[0])
    orig_av = ctrl_b.act_and_value
    av_count = [0]

    def slow_av(*args, **kwargs):
        av_count[0] += 1
        out = orig_av(*args, **kwargs)
        if av_count[0] == 5:  # first action of chunk 2!
            clk_b[0] = 402.05
        return out

    monkeypatch.setattr(ctrl_b, "act_and_value", slow_av)
    _, _, m_b = dyna_lns_mod.solve_dyna_lns(
        inst, mode="neural_dynamic", controller=ctrl_b, device=dev,
        wall_budget_s=2.0, dp_warmstart_frac=0.15, max_macro_steps=8,
        rollout_chunk_len=4, record_rollout=True, seed=3,
    )
    assert len(m_b["rollout_chunks"]) == 1
    assert m_b["rollout_chunks"][-1]["done"] is True
    assert m_b["rollout_chunks"][-1]["bootstrap_value"] == 0.0


def test_dyna_lns_profile_timing_breakdown() -> None:
    """Verify optional profile_timing captures exact sub-module wall-clock breakdown without breaking default API."""
    import torch

    from dyna_search.models.lns_controller import NeuralLNSController
    from dyna_search.solvers.dyna_lns import solve_dyna_lns

    inst = generate_ma_ospv_instance(
        grid_h=10, grid_w=10, horizon=12, num_agents=2, heterogeneous=True, effort_budget=2, seed=994
    )
    dev = torch.device("cpu")
    ctrl = NeuralLNSController(hidden_dim=16, num_layers=2).to(dev)

    _, _, m_off = solve_dyna_lns(inst, mode="neural_dynamic", controller=ctrl, device=dev, max_macro_steps=4, seed=1)
    assert "timing_breakdown" not in m_off

    _, _, m_st = solve_dyna_lns(
        inst, mode="neural_static", controller=ctrl, device=dev, max_macro_steps=5, seed=1, profile_timing=True
    )
    tb_st = m_st["timing_breakdown"]
    assert tb_st["gnn_encode_calls"] == 1
    for k in (
        "warmstart_dp_s", "cand_and_mask_s", "cand_vec_extract_s",
        "graph_feat_extract_s", "gnn_encode_s", "spatial_pool_s",
        "policy_head_s", "accept_and_sync_s", "final_cache_s",
    ):
        assert tb_st[k] >= 0.0
    assert tb_st["spatial_pool_s"] > 0.0 and tb_st["policy_head_s"] > 0.0

    _, _, m_dy = solve_dyna_lns(
        inst, mode="neural_dynamic", controller=ctrl, device=dev, max_macro_steps=5, seed=1, profile_timing=True
    )
    assert m_dy["timing_breakdown"]["gnn_encode_calls"] >= 1


def test_vectorized_pool_matches_reference() -> None:
    """Verify vectorized _pool_candidate_spatial matches reference loop implementation within <1e-6."""
    import torch

    from dyna_search.models.lns_controller import _pool_candidate_spatial
    from dyna_search.solvers.lns_ops import generate_candidate_windows

    def _ref_pool(H_list, inst, paths, candidates, device):
        G = H_list[0].shape[0]
        T, K = inst.horizon, inst.num_agents
        ep_steps = np.minimum(G - 1, (np.arange(T) * G) // max(T, 1))
        def _one(k, ta, tb):
            at = inst.agents[k].agent_type
            H = H_list[at]
            tbl = inst.type_tables[at]
            seg = paths[k, ta : tb + 1]
            hs = H[torch.from_numpy(ep_steps[ta : tb + 1]).to(device, torch.long),
                   torch.from_numpy(seg.astype(np.int64)).to(device, torch.long)]
            sm, sx = hs.mean(dim=0), hs.max(dim=0).values
            he, hc = [], []
            for ti in (ta, (ta + tb) // 2, tb):
                sc = int(paths[k, ti])
                da = int(tbl.acc_deg[sc]) if sc >= 0 else 0
                for nb in tbl.acc_nbrs[sc, :da]:
                    he.append(int(ep_steps[ti])); hc.append(int(nb))
            if hc:
                hh = H[torch.tensor(he, device=device, dtype=torch.long),
                       torch.tensor(hc, device=device, dtype=torch.long)]
                hm, hx = hh.mean(dim=0), hh.max(dim=0).values
            else:
                hm, hx = sm, sx
            return torch.cat([sm, sx, hm, hx], dim=-1)
        rows = []
        for c in candidates:
            ta, tb = int(c.t_a), int(c.t_b)
            if c.agent_a >= 0 and c.agent_b >= 0:
                rows.append(0.5 * (_one(int(c.agent_a), ta, tb) + _one(int(c.agent_b), ta, tb)))
            elif c.agent_a >= 0:
                rows.append(_one(int(c.agent_a), ta, tb))
            else:
                rows.append(torch.stack([_one(k, 0, T - 1) for k in range(K)], dim=0).mean(dim=0))
        return torch.stack(rows, dim=0)

    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=16, num_agents=3, heterogeneous=True, effort_budget=3, seed=1011
    )
    plan = construct_greedy_initial_plan(inst, polish=True)
    cands = generate_candidate_windows(inst, plan, window_len=8)
    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(42)
    num_types = max(ag.agent_type for ag in inst.agents) + 1
    H_list = [torch.randn((4, inst.num_cells, 16), generator=gen, device=dev) for _ in range(num_types)]
    ref = _ref_pool(H_list, inst, plan.paths, cands, dev)
    got = _pool_candidate_spatial(H_list, inst, plan.paths, cands, dev)
    assert got.shape == ref.shape
    assert float((got - ref).abs().max().item()) < 1e-6


def test_fast_candidate_gen_caches_on_plan_ver(monkeypatch) -> None:
    """Verify generate_candidate_windows is only rebuilt when plan changes (not on rejected moves)."""
    import dyna_search.solvers.dyna_lns as dl
    import dyna_search.solvers.lns_ops as lo

    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=16, num_agents=3, heterogeneous=True, effort_budget=3, seed=1012
    )
    calls = [0]
    orig = lo.generate_candidate_windows

    def counted(*args, **kwargs):
        calls[0] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(dl, "generate_candidate_windows", counted)
    _, _, meta = dl.solve_dyna_lns(inst, mode="adaptive_alns", max_macro_steps=16, tol_max=0.0, seed=7)
    n_acc = sum(meta["op_accepts"].values())
    assert calls[0] <= n_acc + 1, f"Expected <= {n_acc + 1} candidate rebuilds, got {calls[0]}"


def test_hybrid_alns_modes_and_op3_budget_gate() -> None:
    """Verify op3_mode gating and low-frequency Hybrid-ALNS controllers (MLP/Static/Dynamic)."""
    import torch

    from dyna_search.models.lns_controller import MLPLNSController, NeuralLNSController
    from dyna_search.solvers.dyna_lns import solve_dyna_lns
    from dyna_search.solvers.feasibility import check_plan_feasibility

    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=16, num_agents=3, heterogeneous=True, effort_budget=3,
        max_turn_deg=60.0, seed=1013,
    )
    # 1. op3_mode="disable" never selects Escape
    _, _, m_no3 = solve_dyna_lns(
        inst, mode="adaptive_alns", max_macro_steps=20, op3_mode="disable", seed=5
    )
    assert m_no3["op_counts"]["Escape"] == 0

    # 2. op3_mode="budget_gated" blocks Escape when remaining budget < escape_min_rem_frac
    _, _, m_gate = solve_dyna_lns(
        inst, mode="adaptive_alns", max_macro_steps=16, op3_mode="budget_gated",
        escape_stag_thresh=1, escape_min_rem_frac=0.99, wall_budget_s=2.0, seed=5,
    )
    assert m_gate["op_counts"]["Escape"] == 0

    # 3. Hybrid modes mix ALNS and neural calls, respect feasibility, and remain deterministic per seed
    dev = torch.device("cpu")
    gnn = NeuralLNSController(hidden_dim=16, num_layers=2).to(dev)
    mlp = MLPLNSController(hidden_dim=32).to(dev)
    for mode, ctrl in (
        ("hybrid_alns_mlp", mlp),
        ("hybrid_alns_static", gnn),
        ("hybrid_alns_gnn", gnn),
    ):
        torch.manual_seed(11)
        p1, _, m1 = solve_dyna_lns(
            inst, mode=mode, controller=ctrl, device=dev, max_macro_steps=14,
            hybrid_stag_trig=1, hybrid_cooldown=2, op3_mode="budget_gated", seed=123,
        )
        torch.manual_seed(99)
        p2, _, m2 = solve_dyna_lns(
            inst, mode=mode, controller=ctrl, device=dev, max_macro_steps=14,
            hybrid_stag_trig=1, hybrid_cooldown=2, op3_mode="budget_gated", seed=123,
        )
        assert check_plan_feasibility(inst, p1, check_efforts=True).feasible
        assert abs(float(p1.cos) - float(p2.cos)) < 1e-12
        assert m1["neural_calls"] + m1["alns_calls"] == m1["macro_steps"]
        assert m1["alns_calls"] >= 1
        assert m1["neural_calls"] <= m1["macro_steps"] // 2 + 1


def test_hybrid_smdp_rollout_telescoping_and_ppo_update() -> None:
    """Verify exact SMDP option reward telescoping, Op3=0, chunk bootstrapping, and PPO updates in Hybrid modes."""
    import math
    import torch

    from dyna_search.models.lns_controller import MLPLNSController, NeuralLNSController
    from dyna_search.solvers.dyna_lns import solve_dyna_lns
    from dyna_search.training.lns_ppo import LNSPPOConfig, ppo_update_on_batch

    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=16, num_agents=3, heterogeneous=True,
        effort_budget=3, max_turn_deg=60.0, seed=1021,
    )
    dev = torch.device("cpu")
    cfg = LNSPPOConfig(
        lr=1e-3, ppo_epochs=2, rollout_chunk=2, gamma_rl=1.0,
        op3_mode="disable", hybrid_stag_trig=1, hybrid_cooldown=2,
    )
    for mode, ctrl in (
        ("hybrid_alns_mlp", MLPLNSController(hidden_dim=32).to(dev)),
        ("hybrid_alns_static", NeuralLNSController(hidden_dim=16, num_layers=2).to(dev)),
        ("hybrid_alns_gnn", NeuralLNSController(hidden_dim=16, num_layers=2).to(dev)),
    ):
        best, _, meta = solve_dyna_lns(
            inst,
            mode=mode,
            controller=ctrl,
            device=dev,
            max_macro_steps=18,
            op3_mode="disable",
            hybrid_stag_trig=1,
            hybrid_cooldown=2,
            record_rollout=True,
            rollout_chunk_len=2,
            reward_mode="fixed_budget",
            seed=31,
        )
        assert meta["op_counts"]["Escape"] == 0
        chunks = meta["rollout_chunks"]
        assert len(chunks) >= 2, f"Expected >=2 chunks for {mode}, got {len(chunks)}"
        for ch_i, ch in enumerate(chunks):
            assert len(ch["steps"]) > 0
            if ch_i < len(chunks) - 1:
                assert ch["done"] is False
            else:
                assert ch["done"] is True
                assert ch["bootstrap_value"] == 0.0
            if mode != "hybrid_alns_mlp":
                assert ch["steps"][0]["feats"] is not None
            for st in ch["steps"]:
                assert bool(st["masks"]["op_mask"][3]) is False

        all_steps = [st for ch in chunks for st in ch["steps"]]
        assert len(all_steps) == meta["neural_calls"]
        assert meta["first_neural_best_cos"] is not None
        norm_scale = max(1.0 - float(meta["warmstart_cos"]), 1e-3)
        exp_sum = (float(best.cos) - float(meta["first_neural_best_cos"])) / norm_scale
        got_sum = sum(float(st["reward"]) for st in all_steps)
        assert abs(got_sum - exp_sum) < 1e-9, f"{mode}: got={got_sum} exp={exp_sum}"

        opt = torch.optim.AdamW(ctrl.parameters(), lr=cfg.lr)
        stats = ppo_update_on_batch(ctrl, opt, [(inst, chunks)], cfg, dev, mode=mode)
        assert all(math.isfinite(float(v)) for v in stats.values())
        g_norm = sum(
            float(p.grad.abs().sum().item())
            for p in ctrl.parameters()
            if p.grad is not None
        )
        assert g_norm > 0.0


def test_factorized_alns_2x2_crn_and_diversity() -> None:
    """Verify 2x2 factorized_alns (UU/AU/UA/AA) disables Op3, uses CRN, matches true COS, and logs diversity."""
    from dyna_search.env.adjoint import evaluate_cos
    from dyna_search.solvers.dyna_lns import solve_dyna_lns
    from dyna_search.solvers.feasibility import check_plan_feasibility

    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=16, num_agents=3, heterogeneous=True,
        effort_budget=3, max_turn_deg=60.0, seed=1031,
    )
    draws = np.random.default_rng(777).random((16, 3))
    warms = []
    for op_s, tgt_s in (("uniform", "uniform"), ("adaptive", "uniform"), ("uniform", "adaptive"), ("adaptive", "adaptive")):
        p, h, m = solve_dyna_lns(
            inst, mode="factorized_alns", op_sel=op_s, tgt_sel=tgt_s, temp_sel="uniform",
            op3_mode="disable", crn_draws=draws, max_macro_steps=16,
            track_diversity=True, seed=55,
        )
        assert check_plan_feasibility(inst, p, check_efforts=True).feasible
        assert m["op_counts"]["Escape"] == 0
        assert abs(evaluate_cos(inst, p.paths, p.efforts) - float(p.cos)) < 1e-10
        assert "diversity" in m
        assert 0.0 <= m["diversity"]["repeat_window_ratio"] <= 1.0
        assert m["diversity"]["unique_actions"] >= 1
        assert abs(sum(m["op_best_hits"].values()) - m["op_accepts"]["Local-FBA"] - m["op_accepts"]["Single-DP"] - m["op_accepts"]["Coupled-Pair"]) <= m["macro_steps"]
        warms.append(float(h[0]))
    assert max(warms) - min(warms) < 1e-12


def test_wo_adjoint_guidance_keeps_true_cos_scoring() -> None:
    """Verify use_adjoint_q=False keeps exact true COS scoring (no corrupted q=1 COS)."""
    from dyna_search.env.adjoint import evaluate_cos
    from dyna_search.solvers.dyna_lns import solve_dyna_lns
    from dyna_search.solvers.feasibility import check_plan_feasibility

    for disc in (1.0, 0.96):
        inst = generate_ma_ospv_instance(
            grid_h=10, grid_w=10, horizon=14, num_agents=2, heterogeneous=True,
            effort_budget=2, discount=disc, seed=1032,
        )
        p, h, m = solve_dyna_lns(
            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
            op3_mode="disable", use_adjoint_q=False, max_macro_steps=12, seed=19,
        )
        assert check_plan_feasibility(inst, p, check_efforts=True).feasible
        true_c = evaluate_cos(inst, p.paths, p.efforts)
        assert abs(true_c - float(p.cos)) < 1e-10
        assert all(h[i] <= h[i + 1] + 1e-12 for i in range(len(h) - 1))


def test_incremental_vs_full_eval_exact_equivalence() -> None:
    """Verify use_incremental_eval=True and False yield bit-close identical trajectories & COS."""
    from dyna_search.env.adjoint import evaluate_cos
    from dyna_search.solvers.dyna_lns import solve_dyna_lns

    for disc in (1.0, 0.96):
        inst = generate_ma_ospv_instance(
            grid_h=12, grid_w=12, horizon=18, num_agents=3, heterogeneous=True,
            effort_budget=3, discount=disc, max_turn_deg=60.0, seed=1033,
        )
        p_inc, h_inc, m_inc = solve_dyna_lns(
            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
            op3_mode="disable", use_incremental_eval=True, max_macro_steps=18, seed=42,
        )
        p_full, h_full, m_full = solve_dyna_lns(
            inst, mode="factorized_alns", op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
            op3_mode="disable", use_incremental_eval=False, max_macro_steps=18, seed=42,
        )
        assert abs(float(p_inc.cos) - float(p_full.cos)) < 1e-11
        assert abs(evaluate_cos(inst, p_inc.paths, p_inc.efforts) - float(p_inc.cos)) < 1e-11
        assert np.array_equal(p_inc.paths, p_full.paths)
        assert m_inc["op_counts"] == m_full["op_counts"]
        assert max(abs(a - b) for a, b in zip(h_inc, h_full)) < 1e-11
