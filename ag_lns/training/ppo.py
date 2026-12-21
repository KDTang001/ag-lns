"""Trajectory-Aware Semi-MDP Clipped PPO Trainer for DyNA-Search (ADG-Search),
plus faithful REINFORCE trainer for the StaticNGASPNet baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..env.instance import SparseSearchInstance
from ..models.gnn import DynamicSearchGNN, StaticNGASPNet
from ..solvers.absrr import feasible_next_mask
from ..solvers.dyna_solver import (
    MacroStepRecord,
    extract_ngasp_static_features,
    solve_dyna_search,
)
from ..env.adjoint import optimal_effort_discrete


@dataclass
class PPOConfig:
    lr: float = 6e-4
    lr_min: float = 6e-5
    weight_decay: float = 1e-5
    clip_eps: float = 0.18
    ppo_epochs: int = 4
    batch_episodes: int = 4
    target_kl: float = 0.03
    entropy_coef: float = 0.02
    kl_base_coef: float = 0.008
    grad_clip: float = 1.0
    gamma_neural: float = 1.4
    num_macro_steps: int = 6
    inner_iters: int = 4
    num_ants: int = 8
    num_epochs: int = 4
    window_len: int = 12
    repair_sweeps: int = 2
    rho: float = 0.25
    alpha_pher: float = 1.2
    beta_heur: float = 1.0
    dp_warmstart: bool = True
    dp_warmstart_sweeps: int = 3
    dp_escape_every: int = 0


def _evaluate_traces_batch_vectorized(
    z_table: torch.Tensor,     # (G, E_A)
    acc_edge_id: np.ndarray,   # (N, max_deg_A)
    acc_deg: np.ndarray,       # (N,)
    traces: List,
    advantages: List[float],
    gamma_neural: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fully vectorized GPU per-decision log-prob, entropy, KL-to-prior, old_lp & advantage."""
    max_deg = acc_edge_id.shape[1]

    ep_list: List[int] = []
    eids_rows: List[np.ndarray] = []
    base_rows: List[np.ndarray] = []
    valid_rows: List[np.ndarray] = []
    slot_list: List[int] = []
    old_lp_list: List[float] = []
    adv_list: List[float] = []

    for tr, adv in zip(traces, advantages):
        n_dec = len(tr.src_cells)
        has_step_lps = hasattr(tr, "old_step_log_probs") and len(tr.old_step_log_probs) == n_dec
        for i in range(n_dec):
            s = tr.src_cells[i]
            deg = int(acc_deg[s])
            eids_row = np.zeros(max_deg, dtype=np.int64)
            eids_row[:deg] = acc_edge_id[s, :deg]
            base_row = np.zeros(max_deg, dtype=np.float32)
            base_row[:deg] = tr.base_log_scores[i]
            valid_row = np.zeros(max_deg, dtype=np.bool_)
            valid_row[:deg] = tr.valid_masks[i]

            ep_list.append(tr.epochs[i])
            eids_rows.append(eids_row)
            base_rows.append(base_row)
            valid_rows.append(valid_row)
            slot_list.append(tr.chosen_slots[i])
            old_lp_list.append(float(tr.old_step_log_probs[i]) if has_step_lps else float(tr.old_log_prob))
            adv_list.append(float(adv))

    if not ep_list:
        empty = torch.zeros(0, device=device, dtype=z_table.dtype)
        return empty, empty, empty, empty, empty

    M_tot = len(ep_list)
    ep_t = torch.tensor(ep_list, device=device, dtype=torch.long).unsqueeze(1).expand(M_tot, max_deg)
    eids_t = torch.from_numpy(np.stack(eids_rows, axis=0)).to(device)
    base_t = torch.from_numpy(np.stack(base_rows, axis=0)).to(device=device, dtype=z_table.dtype)
    valid_t = torch.from_numpy(np.stack(valid_rows, axis=0)).to(device)
    slots_t = torch.tensor(slot_list, device=device, dtype=torch.long)
    old_lps_t = torch.tensor(old_lp_list, device=device, dtype=z_table.dtype)
    advs_t = torch.tensor(adv_list, device=device, dtype=z_table.dtype)

    z_gathered = z_table[ep_t, eids_t]  # (M_tot, max_deg)
    logits = base_t + gamma_neural * z_gathered
    masked_logits = logits.masked_fill(~valid_t, -1e9)
    log_p_all = F.log_softmax(masked_logits, dim=-1)
    p_all = torch.exp(log_p_all) * valid_t.to(z_table.dtype)

    chosen_lp = log_p_all[torch.arange(M_tot, device=device), slots_t]  # (M_tot,)
    step_ent = -(p_all * torch.where(valid_t, log_p_all, torch.zeros_like(log_p_all))).sum(dim=-1)
    base_log_p = F.log_softmax(base_t.masked_fill(~valid_t, -1e9), dim=-1)
    kl_base = (p_all * torch.where(valid_t, log_p_all - base_log_p, torch.zeros_like(log_p_all))).sum(dim=-1)
    return chosen_lp, step_ent, kl_base, old_lps_t, advs_t


def ppo_update_on_batch(
    model: DynamicSearchGNN,
    optimizer: torch.optim.Optimizer,
    batch_data: List[Tuple[SparseSearchInstance, List[MacroStepRecord]]],
    cfg: PPOConfig,
    device: torch.device,
) -> Dict[str, float]:
    """Stabilized multi-instance gradient-accumulated per-decision Clipped PPO with KL early stopping."""
    model.train()
    total_loss_val = 0.0
    total_ent_val = 0.0
    total_clip_frac = 0.0
    total_kl_val = 0.0
    num_epochs_done = 0

    all_items: List[Tuple[SparseSearchInstance, MacroStepRecord]] = [
        (inst, rec) for inst, recs in batch_data for rec in recs if rec.traces
    ]
    if not all_items:
        return dict(loss=0.0, entropy=0.0, clip_frac=0.0, approx_kl=0.0)

    n_macro_total = len(all_items)

    for _epoch in range(cfg.ppo_epochs):
        optimizer.zero_grad()
        epoch_loss_sum = 0.0
        epoch_ent_sum = 0.0
        epoch_clip_cnt = 0
        epoch_dec_cnt = 0
        epoch_kl_sum = 0.0

        for inst, rec in all_items:
            traces_by_type: Dict[int, List[Tuple]] = {}
            for tr, adv in zip(rec.traces, rec.advantages):
                atype = inst.agents[tr.agent_id].agent_type
                traces_by_type.setdefault(atype, []).append((tr, adv))

            lps_parts: List[torch.Tensor] = []
            ents_parts: List[torch.Tensor] = []
            klb_parts: List[torch.Tensor] = []
            olds_parts: List[torch.Tensor] = []
            advs_parts: List[torch.Tensor] = []

            for atype, items in traces_by_type.items():
                f = rec.features_by_type[atype]
                tbl = inst.type_tables[atype]
                nf = torch.from_numpy(f.node_feats).to(device)
                ef = torch.from_numpy(f.edge_feats).to(device)
                esrc = torch.from_numpy(f.edge_src).to(device)
                edst = torch.from_numpy(f.edge_dst).to(device)

                z_table = model(nf, ef, esrc, edst)  # (G, E_A) with gradients!

                tr_list = [x[0] for x in items]
                adv_list = [float(x[1]) for x in items]

                lp_t, ent_t, klb_t, old_t, adv_t = _evaluate_traces_batch_vectorized(
                    z_table, tbl.acc_edge_id, tbl.acc_deg, tr_list, adv_list, cfg.gamma_neural, device
                )
                if lp_t.numel() > 0:
                    lps_parts.append(lp_t)
                    ents_parts.append(ent_t)
                    klb_parts.append(klb_t)
                    olds_parts.append(old_t)
                    advs_parts.append(adv_t)

            if lps_parts:
                new_lps = torch.cat(lps_parts, dim=0)
                ents = torch.cat(ents_parts, dim=0)
                klb = torch.cat(klb_parts, dim=0)
                old_lps = torch.cat(olds_parts, dim=0)
                advs = torch.cat(advs_parts, dim=0)

                log_ratio = torch.clamp(new_lps - old_lps, -5.0, 5.0)
                ratios = torch.exp(log_ratio)
                surr1 = ratios * advs
                surr2 = torch.clamp(ratios, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advs

                macro_surr = torch.min(surr1, surr2).mean()
                macro_ent_mean = ents.mean()
                macro_klb_mean = klb.mean()
                loss_item = (
                    -macro_surr - cfg.entropy_coef * macro_ent_mean + cfg.kl_base_coef * macro_klb_mean
                ) / n_macro_total
                loss_item.backward()

                epoch_loss_sum += float(loss_item.item()) * n_macro_total
                epoch_ent_sum += float(macro_ent_mean.item())
                with torch.no_grad():
                    epoch_clip_cnt += int((torch.abs(ratios - 1.0) > cfg.clip_eps).sum().item())
                    epoch_dec_cnt += int(new_lps.numel())
                    epoch_kl_sum += float(((ratios - 1.0) - log_ratio).sum().item())

        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        avg_kl = epoch_kl_sum / max(1, epoch_dec_cnt)
        total_loss_val += epoch_loss_sum / n_macro_total
        total_ent_val += epoch_ent_sum / n_macro_total
        total_clip_frac += epoch_clip_cnt / max(1, epoch_dec_cnt)
        total_kl_val += avg_kl
        num_epochs_done += 1

        if avg_kl > cfg.target_kl:
            break

    denom = max(1, num_epochs_done)
    return dict(
        loss=total_loss_val / denom,
        entropy=total_ent_val / denom,
        clip_frac=total_clip_frac / denom,
        approx_kl=total_kl_val / denom,
    )


def ppo_update_on_records(
    model: DynamicSearchGNN,
    optimizer: torch.optim.Optimizer,
    inst: SparseSearchInstance,
    records: List[MacroStepRecord],
    cfg: PPOConfig,
    device: torch.device,
) -> Dict[str, float]:
    """Single-instance wrapper delegating to stabilized batch PPO update."""
    return ppo_update_on_batch(model, optimizer, [(inst, records)], cfg, device)


def train_dyna_search_ppo(
    model: DynamicSearchGNN,
    instance_sampler: Callable[[int], SparseSearchInstance],
    val_instances: List[SparseSearchInstance],
    cfg: PPOConfig,
    device: torch.device,
    num_episodes: int = 240,
    eval_every: int = 24,
    save_path: Optional[str] = None,
    seed: int = 0,
    min_save_ep: Optional[int] = None,
) -> Tuple[DynamicSearchGNN, List[Dict[str, float]]]:
    """Stabilized Batch-Accumulated Semi-MDP Trajectory-Aware PPO training loop."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    num_batches = max(1, (num_episodes + cfg.batch_episodes - 1) // cfg.batch_episodes)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_batches, eta_min=cfg.lr_min
    )
    logs: List[Dict[str, float]] = []
    best_val_cos = -1.0
    warmup_ep = (
        min(num_episodes, max(eval_every * 2, 48))
        if (min_save_ep is None and num_episodes >= 48)
        else (min_save_ep or 0)
    )
    warmup_reset_done = warmup_ep <= 0
    t0 = time.time()

    def _run_val() -> Tuple[float, float]:
        val_final, val_auc = [], []
        for vi, v_inst in enumerate(val_instances):
            for vsd in (1000, 2000):
                vp, vh, _ = solve_dyna_search(
                    v_inst,
                    model=model,
                    device=device,
                    num_macro_steps=cfg.num_macro_steps,
                    inner_iters=cfg.inner_iters,
                    num_ants=cfg.num_ants,
                    num_epochs=cfg.num_epochs,
                    rho=cfg.rho,
                    alpha_pher=cfg.alpha_pher,
                    beta_heur=cfg.beta_heur,
                    gamma_neural=cfg.gamma_neural,
                    window_len=cfg.window_len,
                    repair_sweeps=cfg.repair_sweeps,
                    dp_warmstart=cfg.dp_warmstart,
                    dp_warmstart_sweeps=cfg.dp_warmstart_sweeps,
                    dp_escape_every=cfg.dp_escape_every,
                    record_for_ppo=False,
                    seed=vsd + vi,
                )
                val_final.append(float(vp.cos))
                val_auc.append(float(np.mean(vh)))
        return float(np.mean(val_final)), float(np.mean(val_auc))

    if val_instances:
        v0_cos, v0_auc = _run_val()
        logs.append(dict(episode=0, lr=float(cfg.lr), elapsed_s=0.0, val_final_cos=v0_cos, val_auc_cos=v0_auc))
        print(f"[DyNA-PPO ep=  0/{num_episodes}] val_COS={v0_cos:.5f} val_AUC={v0_auc:.5f} (init)", flush=True)

    batch_buf: List[Tuple[SparseSearchInstance, List[MacroStepRecord]]] = []
    batch_train_cos: List[float] = []
    batch_train_auc: List[float] = []

    for ep in range(1, num_episodes + 1):
        inst = instance_sampler(seed + ep * 13)
        plan, hist, records = solve_dyna_search(
            inst,
            model=model,
            device=device,
            num_macro_steps=cfg.num_macro_steps,
            inner_iters=cfg.inner_iters,
            num_ants=cfg.num_ants,
            num_epochs=cfg.num_epochs,
            rho=cfg.rho,
            alpha_pher=cfg.alpha_pher,
            beta_heur=cfg.beta_heur,
            gamma_neural=cfg.gamma_neural,
            window_len=cfg.window_len,
            repair_sweeps=cfg.repair_sweeps,
            dp_warmstart=cfg.dp_warmstart,
            dp_warmstart_sweeps=cfg.dp_warmstart_sweeps,
            dp_escape_every=cfg.dp_escape_every,
            record_for_ppo=True,
            seed=seed + ep,
        )
        batch_buf.append((inst, records))
        batch_train_cos.append(float(plan.cos))
        batch_train_auc.append(float(np.mean(hist)))

        if len(batch_buf) >= cfg.batch_episodes or ep == num_episodes:
            stats = ppo_update_on_batch(model, optimizer, batch_buf, cfg, device)
            scheduler.step()
            entry = dict(
                episode=ep,
                lr=float(scheduler.get_last_lr()[0]),
                elapsed_s=round(time.time() - t0, 2),
                train_final_cos=float(np.mean(batch_train_cos)),
                train_auc_cos=float(np.mean(batch_train_auc)),
                **stats,
            )
            batch_buf.clear()
            batch_train_cos.clear()
            batch_train_auc.clear()

            if ep % eval_every == 0 or ep == num_episodes:
                v_cos, v_auc = _run_val()
                entry["val_final_cos"] = v_cos
                entry["val_auc_cos"] = v_auc
                if not warmup_reset_done and ep >= warmup_ep:
                    best_val_cos = -1.0
                    warmup_reset_done = True
                if entry["val_final_cos"] > best_val_cos:
                    best_val_cos = entry["val_final_cos"]
                    if save_path is not None:
                        torch.save(model.state_dict(), save_path)
                if save_path is not None and ep == num_episodes:
                    final_path = os.path.join(os.path.dirname(save_path), "dyna_final.pt")
                    torch.save(model.state_dict(), final_path)
                print(
                    f"[DyNA-PPO ep={ep:3d}/{num_episodes}] lr={entry['lr']:.2e} "
                    f"loss={stats['loss']:+.4f} kl={stats['approx_kl']:.4f} ent={stats['entropy']:.3f} "
                    f"val_COS={entry['val_final_cos']:.5f} val_AUC={entry['val_auc_cos']:.5f} "
                    f"best={best_val_cos:.5f} ({entry['elapsed_s']:.1f}s)",
                    flush=True,
                )
            logs.append(entry)

    return model, logs


def train_ngasp_reinforce(
    model: StaticNGASPNet,
    instance_sampler: Callable[[int], SparseSearchInstance],
    device: torch.device,
    num_episodes: int = 80,
    num_ants: int = 12,
    lr: float = 3e-4,
    save_path: Optional[str] = None,
    seed: int = 0,
) -> StaticNGASPNet:
    """Faithful REINFORCE trainer for StaticNGASPNet (NGASP TEVC 2026 Eqs. 28-29)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    for ep in range(1, num_episodes + 1):
        inst = instance_sampler(seed + ep * 17)
        K, T, N = inst.num_agents, inst.horizon, inst.num_cells
        M = inst.M_csr
        model.train()
        optimizer.zero_grad()

        # Forward pass per agent type
        eta_by_type = []
        for atype in range(len(inst.type_tables)):
            nf, ef, src, dst = extract_ngasp_static_features(inst, atype)
            eta_node = model(
                torch.from_numpy(nf).to(device),
                torch.from_numpy(ef).to(device),
                torch.from_numpy(src).to(device),
                torch.from_numpy(dst).to(device),
            ) + 1e-10
            eta_by_type.append(eta_node)

        coords = inst.coords() if inst.max_turn_deg is not None else None
        ant_lps = []
        ant_rewards = []
        for _a in range(num_ants):
            b_cur = inst.poc0.copy()
            cur = [inst.agents[k].start_cell for k in range(K)]
            paths_a = np.zeros((K, T), dtype=np.int32)
            lp_sum = torch.tensor(0.0, device=device)
            ant_failed = False

            for t in range(T):
                b_rem = b_cur.copy()
                for k in range(K):
                    atype = inst.agents[k].agent_type
                    tbl = inst.type_tables[atype]
                    if t > 0:
                        deg_a = int(tbl.acc_deg[cur[k]])
                        nbrs = tbl.acc_nbrs[cur[k], :deg_a]
                        if coords is not None or inst.agents[k].depot_cell is not None:
                            p2 = int(paths_a[k, t - 2]) if t >= 2 else -1
                            kmask = feasible_next_mask(inst, k, t, p2, cur[k])
                            nbrs = nbrs[kmask]
                        if len(nbrs) == 0:
                            ant_failed = True
                            break
                        nbrs_t = torch.from_numpy(nbrs.astype(np.int64)).to(device)
                        eta_n = eta_by_type[atype][nbrs_t]
                        eta_d = torch.from_numpy((b_rem[nbrs] * N + 1e-6).astype(np.float32)).to(device)
                        logits = torch.log(eta_n) + 0.5 * torch.log(eta_d)
                        log_p = F.log_softmax(logits, dim=-1)
                        probs = torch.exp(log_p).detach().cpu().numpy().astype(np.float64)
                        p_sum = float(probs.sum())
                        if p_sum <= 0.0 or not np.isfinite(p_sum):
                            probs = np.full(len(nbrs), 1.0 / max(1, len(nbrs)), dtype=np.float64)
                        else:
                            probs /= p_sum
                        slot = int(rng.choice(len(nbrs), p=probs))
                        lp_sum = lp_sum + log_p[slot]
                        cur[k] = int(nbrs[slot])
                    paths_a[k, t] = cur[k]
                    dv = int(tbl.vis_deg[cur[k]])
                    if dv > 0:
                        vn = tbl.vis_nbrs[cur[k], :dv]
                        vw = tbl.vis_w[cur[k], :dv]
                        e_opt, _ = optimal_effort_discrete(b_rem[vn], vw, inst.agents[k].effort_budget)
                        b_rem[vn] *= np.exp(-vw * e_opt)
                if ant_failed:
                    break
                if t + 1 < T:
                    b_cur = M.dot(b_rem)

            if not ant_failed:
                ant_lps.append(lp_sum)
                ant_rewards.append(float(1.0 - b_rem.sum()))

        if not ant_lps:
            continue

        r_arr = np.asarray(ant_rewards, dtype=np.float64)
        r_mean = float(r_arr.mean())
        loss = torch.tensor(0.0, device=device)
        for lp, rv in zip(ant_lps, ant_rewards):
            loss = loss - ((rv - r_mean) / max(float(r_arr.std()), 1e-4)) * lp
        loss = loss / max(1, num_ants * K)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    if save_path is not None:
        torch.save(model.state_dict(), save_path)
    return model
