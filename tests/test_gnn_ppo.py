"""End-to-end smoke tests for DynamicSearchGNN, StaticNGASPNet, DyNA-Search, and PPO update."""
import torch

from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.env.adjoint import evaluate_cos
from dyna_search.models.gnn import DynamicSearchGNN, StaticNGASPNet
from dyna_search.solvers.dyna_solver import solve_dyna_search, solve_ngasp
from dyna_search.training.ppo import PPOConfig, ppo_update_on_records, train_ngasp_reinforce


def test_dyna_search_gnn_and_ppo_step():
    device = torch.device("cpu")
    inst = generate_ma_ospv_instance(
        grid_h=10, grid_w=10, horizon=16, num_agents=2,
        heterogeneous=True, drift_mode="shear", drift_strength=1.8, seed=3,
    )
    model = DynamicSearchGNN(hidden_dim=32, num_layers=3).to(device)
    assert model.num_parameters() > 5000

    cfg = PPOConfig(num_macro_steps=2, inner_iters=2, num_ants=4, window_len=6, repair_sweeps=1, ppo_epochs=2)
    plan, hist, records = solve_dyna_search(
        inst, model=model, device=device,
        num_macro_steps=cfg.num_macro_steps, inner_iters=cfg.inner_iters,
        num_ants=cfg.num_ants, window_len=cfg.window_len, repair_sweeps=cfg.repair_sweeps,
        record_for_ppo=True, seed=0,
    )
    assert abs(plan.cos - evaluate_cos(inst, plan.paths, plan.efforts)) < 1e-11
    assert len(records) == cfg.num_macro_steps
    assert all(hist[i] >= hist[i - 1] - 1e-12 for i in range(1, len(hist)))

    # Verify PPO backward updates parameters cleanly without NaN
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    stats = ppo_update_on_records(model, opt, inst, records, cfg, device)
    assert not torch.isnan(torch.tensor(stats["loss"]))
    changed = any(not torch.allclose(p0, p1) for p0, p1 in zip(before, model.parameters()))
    assert changed, "Expected PPO update to modify model weights"


def test_static_ngasp_train_and_eval():
    device = torch.device("cpu")
    model = StaticNGASPNet(hidden_dim=16, num_layers=3).to(device)
    sampler = lambda s: generate_ma_ospv_instance(grid_h=8, grid_w=8, horizon=12, num_agents=2, seed=s)
    train_ngasp_reinforce(model, sampler, device=device, num_episodes=2, num_ants=4, seed=0)
    inst = sampler(99)
    plan, hist = solve_ngasp(inst, model, device=device, num_iters=5, num_ants=4, seed=0)
    assert abs(plan.cos - evaluate_cos(inst, plan.paths, plan.efforts)) < 1e-11
    assert plan.cos > 0.0
