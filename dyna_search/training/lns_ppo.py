"""Bootstrapped Semi-MDP PPO Trainer for DyNA-LNS, Static-GNN-LNS, and MLP-LNS Controllers.

Features:
  - FixedBudget-PPO (primary, finite-horizon gamma=1.0, normalized best-COS delta)
    and Eff-PPO (cost-aware ablation) without action-dependent baseline bias
  - 16-step chunked rollout truncation with Critic GAE bootstrapping up to true wall budget
  - Multi-scale, multi-budget, 2.5D terrain & turn-constrained curriculum
  - Independent equal-time validation checkpointing vs Adaptive-ALNS + early stopping
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..env.instance import SparseSearchInstance
from ..solvers.dyna_lns import solve_dyna_lns


@dataclass
class LNSPPOConfig:
    lr: float = 3e-4
    lr_min: float = 3e-5
    weight_decay: float = 1e-5
    clip_eps: float = 0.15
    ppo_epochs: int = 4
    rollout_chunk: int = 16
    batch_episodes: int = 4
    gamma_rl: float = 1.0
    gae_lambda: float = 0.92
    vf_coef: float = 0.5
    entropy_coef: float = 0.015
    target_kl: float = 0.02
    grad_clip: float = 1.0
    dp_warmstart_frac: float = 0.15
    tol_max: float = 0.0
    reward_mode: str = "fixed_budget"  # fixed_budget | efficiency
    train_wall_budget_s: Optional[float] = None
    val_wall_budget_s: float = 1.5
    early_stop_patience: int = 4
    op3_mode: str = "allow"
    escape_stag_thresh: int = 4
    escape_min_rem_frac: float = 0.25
    hybrid_stag_trig: int = 2
    hybrid_cooldown: int = 2
    val_seeds: int = 1
    val_ref_mode: str = "adaptive_alns"


def default_train_budget_s(inst: SparseSearchInstance) -> float:
    """Scale training rollout budget smoothly with instance size so early & late stagnation fit."""
    return float(min(2.2, 0.55 + 0.00045 * inst.num_cells + 0.04 * inst.num_agents))


def compute_chunk_gae(
    chunk: Dict[str, Any], gamma_rl: float = 1.0, gae_lambda: float = 0.92
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact finite-horizon / bootstrapped GAE advantages and value targets for one chunk."""
    steps = chunk["steps"]
    L = len(steps)
    adv = np.zeros(L, dtype=np.float32)
    ret = np.zeros(L, dtype=np.float32)
    if L == 0:
        return adv, ret

    done = bool(chunk.get("done", True))
    boot = 0.0 if done else float(chunk.get("bootstrap_value", 0.0))
    gae = 0.0
    for t in range(L - 1, -1, -1):
        val_t = float(steps[t]["value"])
        rew_t = float(steps[t]["reward"])
        next_v = boot if (t == L - 1) else float(steps[t + 1]["value"])
        delta = rew_t + float(gamma_rl) * next_v - val_t
        gae = delta + float(gamma_rl) * float(gae_lambda) * gae
        adv[t] = float(gae)
        ret[t] = float(gae + val_t)
    return adv, ret


def ppo_update_on_batch(
    controller: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch_items: List[Tuple[SparseSearchInstance, List[Dict[str, Any]]]],
    cfg: LNSPPOConfig,
    device: torch.device,
    mode: str = "neural_dynamic",
) -> Dict[str, float]:
    """Run clipped PPO updates over accumulated chunks across instances."""
    controller.train()
    all_chunks: List[Tuple[SparseSearchInstance, Dict[str, Any], np.ndarray, np.ndarray]] = []
    all_adv_vals: List[np.ndarray] = []

    for inst, chunks in batch_items:
        for ch in chunks:
            if not ch.get("steps"):
                continue
            adv, ret = compute_chunk_gae(ch, gamma_rl=cfg.gamma_rl, gae_lambda=cfg.gae_lambda)
            all_chunks.append((inst, ch, adv, ret))
            all_adv_vals.append(adv)

    if not all_chunks:
        return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0, approx_kl=0.0)

    cat_adv = np.concatenate(all_adv_vals)
    adv_mean = float(cat_adv.mean())
    adv_std = max(float(cat_adv.std()), 1e-6)
    total_steps = int(cat_adv.shape[0])

    tot_loss = 0.0
    tot_pl = 0.0
    tot_vl = 0.0
    tot_ent = 0.0
    tot_kl = 0.0
    epochs_done = 0

    for _ep in range(cfg.ppo_epochs):
        optimizer.zero_grad()
        ep_loss = 0.0
        ep_pl = 0.0
        ep_vl = 0.0
        ep_ent = 0.0
        ep_kl = 0.0

        for inst, ch, adv_np, ret_np in all_chunks:
            adv_norm = (adv_np - adv_mean) / adv_std
            H_cached = None
            steps = ch["steps"]

            lps_l: List[torch.Tensor] = []
            ents_l: List[torch.Tensor] = []
            vals_l: List[torch.Tensor] = []
            old_lps_l: List[float] = []

            for st in steps:
                if mode not in ("mlp_ppo", "hybrid_alns_mlp") and st["feats"] is not None:
                    # Differentiable graph encoding on chunk entry / dynamic state refresh
                    H_cached = controller.encode_spatial(st["feats"], device, no_grad=False)
                out = controller.act_and_value(
                    H_cached,
                    inst,
                    st["plan_paths"],
                    st["candidates"],
                    st["u_cand"],
                    st["u_mlp"],
                    st["u_global"],
                    st["masks"],
                    device=device,
                    chosen_action=(st["op"], st["tgt_idx"], st["temp_idx"]),
                )
                lps_l.append(out["log_prob"])
                ents_l.append(out["entropy"])
                vals_l.append(out["value"])
                old_lps_l.append(float(st["old_log_prob"]))

            new_lp = torch.stack(lps_l)
            ent = torch.stack(ents_l)
            val_pred = torch.stack(vals_l)
            old_lp = torch.tensor(old_lps_l, device=device, dtype=new_lp.dtype)
            adv_t = torch.from_numpy(adv_norm).to(device=device, dtype=new_lp.dtype)
            ret_t = torch.from_numpy(ret_np).to(device=device, dtype=new_lp.dtype)

            log_ratio = torch.clamp(new_lp - old_lp, -5.0, 5.0)
            ratios = torch.exp(log_ratio)
            surr1 = ratios * adv_t
            surr2 = torch.clamp(ratios, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t

            pol_loss = -torch.min(surr1, surr2)
            val_loss = F.smooth_l1_loss(val_pred, ret_t, reduction="none")
            step_loss = (pol_loss + cfg.vf_coef * val_loss - cfg.entropy_coef * ent).sum() / float(total_steps)
            step_loss.backward()

            ep_loss += float(step_loss.item())
            ep_pl += float(pol_loss.sum().item()) / float(total_steps)
            ep_vl += float(val_loss.sum().item()) / float(total_steps)
            ep_ent += float(ent.sum().item()) / float(total_steps)
            with torch.no_grad():
                ep_kl += float(((ratios - 1.0) - log_ratio).sum().item()) / float(total_steps)

        nn.utils.clip_grad_norm_(controller.parameters(), cfg.grad_clip)
        optimizer.step()

        tot_loss += ep_loss
        tot_pl += ep_pl
        tot_vl += ep_vl
        tot_ent += ep_ent
        tot_kl += ep_kl
        epochs_done += 1
        if ep_kl > cfg.target_kl:
            break

    d = float(max(1, epochs_done))
    return {
        "loss": tot_loss / d,
        "policy_loss": tot_pl / d,
        "value_loss": tot_vl / d,
        "entropy": tot_ent / d,
        "approx_kl": tot_kl / d,
    }


def ppo_update_on_chunks(
    controller: nn.Module,
    optimizer: torch.optim.Optimizer,
    inst: SparseSearchInstance,
    chunks: List[Dict[str, Any]],
    cfg: LNSPPOConfig,
    device: torch.device,
    mode: str = "neural_dynamic",
) -> Dict[str, float]:
    """Single-instance wrapper delegating to chunked PPO batch update."""
    return ppo_update_on_batch(controller, optimizer, [(inst, chunks)], cfg, device, mode=mode)


def train_lns_ppo(
    controller: nn.Module,
    train_sampler: Callable[[int], SparseSearchInstance],
    val_instances: List[SparseSearchInstance],
    cfg: LNSPPOConfig,
    device: torch.device,
    mode: str = "neural_dynamic",
    num_episodes: int = 120,
    eval_every: int = 16,
    save_path: Optional[str] = None,
    seed: int = 0,
) -> Tuple[nn.Module, List[Dict[str, Any]]]:
    """Train NeuralLNSController or MLPLNSController with independent Adaptive-ALNS validation gating."""
    optimizer = torch.optim.AdamW(controller.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    num_batches = max(1, (num_episodes + cfg.batch_episodes - 1) // cfg.batch_episodes)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_batches, eta_min=cfg.lr_min
    )

    n_vseeds = max(1, int(cfg.val_seeds))
    common_lns_kw = dict(
        dp_warmstart_frac=cfg.dp_warmstart_frac,
        tol_max=cfg.tol_max,
        op3_mode=cfg.op3_mode,
        escape_stag_thresh=cfg.escape_stag_thresh,
        escape_min_rem_frac=cfg.escape_min_rem_frac,
        hybrid_stag_trig=cfg.hybrid_stag_trig,
        hybrid_cooldown=cfg.hybrid_cooldown,
    )

    def _eval_nonneural_ref(ref_mode: str) -> float:
        if not val_instances:
            return 0.0
        vals: List[float] = []
        for vi, v_inst in enumerate(val_instances):
            for sd in range(n_vseeds):
                _, _, mr = solve_dyna_lns(
                    v_inst,
                    mode=ref_mode,
                    wall_budget_s=cfg.val_wall_budget_s,
                    seed=2000 + 100 * sd + vi,
                    **common_lns_kw,
                )
                vals.append(float(mr["cos_at_budget"]))
        return float(np.mean(vals))

    # Compute independent equal-time non-neural baseline scores on val_instances once
    alns_val_mean = _eval_nonneural_ref(cfg.val_ref_mode)
    heur_val_mean = _eval_nonneural_ref("heuristic_alns") if n_vseeds >= 1 else 0.0
    rand_val_mean = _eval_nonneural_ref("random_lns") if n_vseeds >= 1 else 0.0

    def _eval_val() -> Tuple[float, float]:
        if not val_instances:
            return 0.0, 0.0
        scores: List[float] = []
        for vi, v_inst in enumerate(val_instances):
            for sd in range(n_vseeds):
                _, _, m_ctrl = solve_dyna_lns(
                    v_inst,
                    mode=mode,
                    controller=controller,
                    device=device,
                    wall_budget_s=cfg.val_wall_budget_s,
                    seed=2000 + 100 * sd + vi,
                    **common_lns_kw,
                )
                scores.append(float(m_ctrl["cos_at_budget"]))
        mc = float(np.mean(scores))
        return mc, mc - alns_val_mean

    logs: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    v0_cos, v0_adv = _eval_val()
    logs.append(
        dict(
            episode=0,
            lr=float(cfg.lr),
            elapsed_s=round(time.perf_counter() - t0, 2),
            val_cos=v0_cos,
            val_alns_cos=alns_val_mean,
            val_heur_cos=heur_val_mean,
            val_rand_cos=rand_val_mean,
            val_advantage=v0_adv,
        )
    )
    print(
        f"[LNS-PPO {mode} ep=  0/{num_episodes}] val_COS={v0_cos:.5f} "
        f"REF({cfg.val_ref_mode})={alns_val_mean:.5f} HEUR={heur_val_mean:.5f} "
        f"RAND={rand_val_mean:.5f} adv={v0_adv:+.5f} op3={cfg.op3_mode}",
        flush=True,
    )

    best_val_adv = -1e9
    best_state_dict = None
    no_improve_cnt = 0
    batch_buf: List[Tuple[SparseSearchInstance, List[Dict[str, Any]]]] = []
    batch_cos: List[float] = []

    for ep in range(1, num_episodes + 1):
        inst = train_sampler(seed + ep * 17)
        wb = cfg.train_wall_budget_s if cfg.train_wall_budget_s is not None else default_train_budget_s(inst)
        _, _, meta = solve_dyna_lns(
            inst,
            mode=mode,
            controller=controller,
            device=device,
            wall_budget_s=wb,
            seed=seed + ep,
            record_rollout=True,
            rollout_chunk_len=cfg.rollout_chunk,
            reward_mode=cfg.reward_mode,
            **common_lns_kw,
        )
        batch_buf.append((inst, meta["rollout_chunks"]))
        batch_cos.append(float(meta["cos_at_budget"]))

        if len(batch_buf) >= cfg.batch_episodes or ep == num_episodes:
            stats = ppo_update_on_batch(controller, optimizer, batch_buf, cfg, device, mode=mode)
            scheduler.step()
            entry: Dict[str, Any] = dict(
                episode=ep,
                lr=float(scheduler.get_last_lr()[0]),
                elapsed_s=round(time.perf_counter() - t0, 2),
                train_cos=float(np.mean(batch_cos)),
                **stats,
            )
            batch_buf.clear()
            batch_cos.clear()

            if ep % eval_every == 0 or ep == num_episodes:
                v_cos, v_adv = _eval_val()
                entry["val_cos"] = v_cos
                entry["val_alns_cos"] = alns_val_mean
                entry["val_heur_cos"] = heur_val_mean
                entry["val_rand_cos"] = rand_val_mean
                entry["val_advantage"] = v_adv
                if v_adv > best_val_adv + 1e-7:
                    best_val_adv = v_adv
                    no_improve_cnt = 0
                    best_state_dict = {k: v.detach().cpu().clone() for k, v in controller.state_dict().items()}
                    if save_path is not None:
                        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                        torch.save(controller.state_dict(), save_path)
                else:
                    no_improve_cnt += 1

                print(
                    f"[LNS-PPO {mode} ep={ep:3d}/{num_episodes}] loss={stats['loss']:+.4f} "
                    f"kl={stats['approx_kl']:.4f} ent={stats['entropy']:.3f} "
                    f"val_COS={v_cos:.5f} adv={v_adv:+.5f} best_adv={best_val_adv:+.5f}",
                    flush=True,
                )
                logs.append(entry)
                if no_improve_cnt >= int(cfg.early_stop_patience) and ep >= max(eval_every * 2, 32):
                    print(f"[LNS-PPO {mode}] Early stopping at ep={ep} (patience={cfg.early_stop_patience}).", flush=True)
                    break
            else:
                logs.append(entry)

    if best_state_dict is not None:
        controller.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    return controller, logs
