"""Rigorous numerical proofs / unit tests for Theorem 1, Corollary 1,
Sparse Markov Conservation, Batched GPU/CPU Adjoint Equivalence, and 2.5D DEM Ray-Cast LoS.
"""
import itertools
import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from dyna_search.env.generators import generate_ma_ospv_instance, generate_ngasp_suite_instance
from dyna_search.env.adjoint import (
    compute_survival_factors,
    forward_belief,
    backward_adjoint,
    evaluate_cos,
    exact_single_step_delta_cos,
    optimal_effort_discrete,
    optimal_effort_continuous,
    forward_backward_torch,
)


def _random_feasible_plan(inst, seed=42):
    rng = np.random.default_rng(seed)
    K, T = inst.num_agents, inst.horizon
    paths = np.zeros((K, T), dtype=np.int32)
    efforts = []
    for k in range(K):
        tbl = inst.agent_tables(k)
        ek = np.zeros((T, tbl.vis_nbrs.shape[1]), dtype=np.float64)
        cur = inst.agents[k].start_cell
        for t in range(T):
            paths[k, t] = cur
            deg_v = int(tbl.vis_deg[cur])
            if deg_v > 0:
                Q = inst.agents[k].effort_budget
                for _ in range(Q):
                    slot = int(rng.integers(0, deg_v))
                    ek[t, slot] += 1.0
            deg_a = int(tbl.acc_deg[cur])
            cur = int(tbl.acc_nbrs[cur, int(rng.integers(0, deg_a))])
        efforts.append(ek)
    return paths, efforts


def test_sparse_markov_column_stochastic():
    for drift_mode in ["zero", "uniform", "shear", "vortex"]:
        inst = generate_ma_ospv_instance(
            grid_h=15, grid_w=15, horizon=20, num_agents=2,
            drift_mode=drift_mode, drift_strength=2.5, seed=7
        )
        col_sums = np.asarray(inst.M_csr.sum(axis=0)).ravel()
        np.testing.assert_allclose(col_sums, 1.0, atol=1e-13)
        assert inst.M_csr.nnz <= 9 * inst.num_cells
        assert np.isclose(inst.poc0.sum(), 1.0, atol=1e-13)
        assert np.all(inst.poc0[inst.obstacle_mask] == 0.0)


@pytest.mark.parametrize("discount", [1.0, 0.95])
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_theorem1_exact_single_step_sensitivity(discount, heterogeneous):
    """Verify Theorem 1 ΔCOS matches brute-force full horizon rollout to < 1e-12!"""
    inst = generate_ma_ospv_instance(
        grid_h=12, grid_w=12, horizon=25, num_agents=3,
        heterogeneous=heterogeneous, drift_mode="vortex", drift_strength=2.0,
        discount=discount, seed=123
    )
    paths, efforts = _random_feasible_plan(inst, seed=99)
    S = compute_survival_factors(inst, paths, efforts)
    b, _ = forward_belief(inst, S)
    q = backward_adjoint(inst, S)
    base_cos = evaluate_cos(inst, paths, efforts, S=S)

    rng = np.random.default_rng(777)
    max_err = 0.0
    for trial in range(25):
        k = int(rng.integers(0, inst.num_agents))
        t = int(rng.integers(0, inst.horizon))
        tbl = inst.agent_tables(k)

        old_p = int(paths[k, t])
        old_deg = int(tbl.vis_deg[old_p])
        old_nbrs = tbl.vis_nbrs[old_p, :old_deg]
        old_w = tbl.vis_w[old_p, :old_deg]
        old_e = efforts[k][t, :old_deg].copy()

        # Pick a random valid new position and effort
        deg_a = int(tbl.acc_deg[old_p])
        new_p = int(tbl.acc_nbrs[old_p, int(rng.integers(0, deg_a))])
        new_deg = int(tbl.vis_deg[new_p])
        new_nbrs = tbl.vis_nbrs[new_p, :new_deg]
        new_w = tbl.vis_w[new_p, :new_deg]
        new_e = np.zeros(new_deg, dtype=np.float64)
        if new_deg > 0:
            for _ in range(inst.agents[k].effort_budget):
                new_e[int(rng.integers(0, new_deg))] += 1.0

        # S_{-k, t}
        S_minus_k = compute_survival_factors(inst, paths, efforts, exclude_agent=k)[t]

        # Theorem 1 O(|V_k|) prediction
        pred_delta = exact_single_step_delta_cos(
            b[t], q[t], S_minus_k, old_nbrs, old_w, old_e, new_nbrs, new_w, new_e
        )

        # Brute-force full rollout
        paths_mod = paths.copy()
        efforts_mod = [ek.copy() for ek in efforts]
        paths_mod[k, t] = new_p
        efforts_mod[k][t, :] = 0.0
        efforts_mod[k][t, :new_deg] = new_e
        true_cos = evaluate_cos(inst, paths_mod, efforts_mod)
        true_delta = true_cos - base_cos

        err = abs(pred_delta - true_delta)
        max_err = max(max_err, err)
        assert err < 1e-12, f"Theorem 1 mismatch on trial {trial}: {pred_delta} vs {true_delta} (err={err})"

    assert max_err < 1e-12


def test_corollary1_discrete_exact_vs_bruteforce():
    """Verify Corollary 1 discrete greedy matches exhaustive enumeration over all integer compositions."""
    rng = np.random.default_rng(11)
    for _ in range(15):
        deg = 6
        Q = 5
        phi = rng.uniform(0.0, 0.2, size=deg)
        w = rng.uniform(0.1, 1.5, size=deg)
        e_opt, g_opt = optimal_effort_discrete(phi, w, Q)
        assert int(round(e_opt.sum())) <= Q

        # Exhaustive stars-and-bars enumeration of all allocations summing to Q
        best_bf = -1.0
        for comb in itertools.combinations_with_replacement(range(deg), Q):
            e_bf = np.bincount(comb, minlength=deg).astype(np.float64)
            val = float(np.dot(phi, 1.0 - np.exp(-w * e_bf)))
            if val > best_bf:
                best_bf = val
        assert abs(g_opt - best_bf) < 1e-13


def test_corollary1_continuous_exact_vs_scipy():
    """Verify Corollary 1 closed-form KKT water-filling matches SciPy SLSQP to < 1e-9."""
    rng = np.random.default_rng(22)
    for _ in range(15):
        deg = 12
        Q = 4.5
        phi = rng.uniform(0.0, 0.3, size=deg)
        phi[rng.random(deg) < 0.2] = 0.0  # include zero-belief cells
        w = rng.uniform(0.2, 2.0, size=deg)
        e_wf, g_wf = optimal_effort_continuous(phi, w, Q)
        assert e_wf.sum() <= Q + 1e-10
        assert np.all(e_wf >= -1e-12)

        # SciPy SLSQP verification
        res = minimize(
            lambda x: -float(np.dot(phi, 1.0 - np.exp(-w * x))),
            x0=np.full(deg, Q / deg),
            bounds=[(0.0, Q)] * deg,
            constraints={"type": "ineq", "fun": lambda x: Q - np.sum(x)},
            method="SLSQP",
            options={"ftol": 1e-13, "maxiter": 500},
        )
        g_scipy = -float(res.fun)
        assert g_wf >= g_scipy - 1e-9
        assert abs(g_wf - g_scipy) < 1e-8


def test_torch_batched_adjoint_matches_numpy():
    """Verify GPU/CPU PyTorch sparse forward-backward matches float64 NumPy exact engine."""
    inst = generate_ngasp_suite_instance("OSPV-III", seed=5)
    paths1, eff1 = _random_feasible_plan(inst, seed=1)
    paths2, eff2 = _random_feasible_plan(inst, seed=2)
    S1 = compute_survival_factors(inst, paths1, eff1)
    S2 = compute_survival_factors(inst, paths2, eff2)
    b1, _ = forward_belief(inst, S1)
    q1 = backward_adjoint(inst, S1)
    cos1 = evaluate_cos(inst, paths1, eff1, S=S1)
    cos2 = evaluate_cos(inst, paths2, eff2, S=S2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    M_t, MT_t = inst.to_torch_sparse_M(device, dtype=torch.float64)
    poc0_t = torch.from_numpy(inst.poc0).to(device=device, dtype=torch.float64)
    S_batch = torch.from_numpy(np.stack([S1, S2], axis=0)).to(device=device, dtype=torch.float64)

    b_t, q_t, cos_t = forward_backward_torch(M_t, MT_t, poc0_t, S_batch, discount=inst.discount)
    np.testing.assert_allclose(b_t[0].cpu().numpy(), b1, atol=1e-12)
    np.testing.assert_allclose(q_t[0].cpu().numpy(), q1, atol=1e-12)
    np.testing.assert_allclose(cos_t.cpu().numpy(), np.array([cos1, cos2]), atol=1e-12)


def test_25d_dem_occlusion_reduces_visibility():
    """Verify 2.5D uneven-terrain DEM ray-casting genuinely creates terrain shadow occlusion."""
    inst_flat = generate_ma_ospv_instance(
        grid_h=15, grid_w=15, horizon=15, num_agents=2,
        cell_size=30.0, alpha=45.0, nu=120.0, obstacle_ratio=0.0,
        use_25d_dem=False, seed=42,
    )
    inst_dem = generate_ma_ospv_instance(
        grid_h=15, grid_w=15, horizon=15, num_agents=2,
        cell_size=30.0, alpha=45.0, nu=120.0, obstacle_ratio=0.0,
        use_25d_dem=True, dem_relief_m=240.0, uav_altitude_agl=55.0,
        fov_half_angle_deg=70.0, seed=42,
    )
    flat_deg = inst_flat.agent_tables(0).vis_deg.mean()
    dem_deg = inst_dem.agent_tables(0).vis_deg.mean()
    assert dem_deg > 1.0
    assert dem_deg < flat_deg, f"Expected 2.5D terrain shadows to reduce mean visible cells ({dem_deg} vs {flat_deg})"
