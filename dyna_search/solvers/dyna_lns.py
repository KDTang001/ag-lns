"""Unified Decoupled LNS Search Engine for Adaptive-ALNS, Heuristic-ALNS, Random-LNS,
and Neural/MLP LNS Controllers (`DyNA-LNS`).

Shares identical candidate windows, Op0-Op3 operators, feasibility validation,
warmstart depth, and two-state acceptance rule across all controllers.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..env.instance import SparseSearchInstance
from .absrr import (
    LNSWorkspace,
    PlanState,
    TimeStratifiedPheromone,
    WallClockBudget,
    construct_dp_warmstart_plan,
    populate_cache,
    sync_accepted_window,
)
from .feasibility import check_trajectory_feasibility
from .lns_ops import (
    NUM_LNS_OPS,
    NUM_TEMP_TIERS,
    OP_COUPLED_PAIR,
    OP_ESCAPE,
    OP_LOCAL_FBA,
    OP_NAMES,
    OP_SINGLE_DP,
    CandidateWindow,
    LNSAcceptanceCriterion,
    _repopulate_cache_preserving_paths,
    _reset_myopic_q,
    execute_lns_operator,
    generate_candidate_windows,
    valid_action_masks,
)


@dataclass
class ALNSConfig:
    """Ropke & Pisinger (2006) Adaptive Large Neighborhood Search parameters."""

    seg_len: int = 8
    rho: float = 0.2
    scores: Tuple[float, float, float, float] = (10.0, 5.0, 1.0, 0.0)  # best, cur_imp, explore, reject
    p_min: float = 0.03
    stag_escape_thresh: int = 3
    weight_min: float = 0.05


def _floor_probs(weights: np.ndarray, mask: np.ndarray, p_min: float, total_mass: float = 1.0) -> np.ndarray:
    out = np.zeros_like(weights, dtype=np.float64)
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return out
    m = len(idx)
    eff_min = min(float(p_min), float(total_mass) / max(m, 1))
    rem = max(0.0, float(total_mass) - m * eff_min)
    w_act = np.maximum(weights[idx].astype(np.float64), 1e-8)
    out[idx] = eff_min + rem * (w_act / float(w_act.sum()))
    return out


class AdaptiveALNSPolicy:
    """Ropke-Pisinger adaptive roulette-wheel operator, window-tier, and exploration selector."""

    def __init__(self, cfg: Optional[ALNSConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else ALNSConfig()
        self.op_weights = np.ones(NUM_LNS_OPS, dtype=np.float64)
        self.tier_weights = np.ones(6, dtype=np.float64)
        self.temp_weights = np.ones(NUM_TEMP_TIERS, dtype=np.float64)

        self._seg_steps = 0
        self._op_sc = np.zeros(NUM_LNS_OPS, dtype=np.float64)
        self._op_cnt = np.zeros(NUM_LNS_OPS, dtype=np.int64)
        self._tier_sc = np.zeros(6, dtype=np.float64)
        self._tier_cnt = np.zeros(6, dtype=np.int64)
        self._temp_sc = np.zeros(NUM_TEMP_TIERS, dtype=np.float64)
        self._temp_cnt = np.zeros(NUM_TEMP_TIERS, dtype=np.int64)

    def op_probabilities(self, op_mask: np.ndarray, stag_cnt: int) -> np.ndarray:
        mask = op_mask.astype(bool)
        if not np.any(mask):
            return np.zeros(NUM_LNS_OPS, dtype=np.float64)
        # Gate Op3 to minimum floor while search is not plateaued
        if mask[OP_ESCAPE] and int(stag_cnt) < int(self.cfg.stag_escape_thresh):
            non_esc = mask.copy()
            non_esc[OP_ESCAPE] = False
            if np.any(non_esc):
                probs = np.zeros(NUM_LNS_OPS, dtype=np.float64)
                p_esc = float(self.cfg.p_min)
                probs[OP_ESCAPE] = p_esc
                probs += _floor_probs(self.op_weights, non_esc, self.cfg.p_min, total_mass=1.0 - p_esc)
                return probs
        return _floor_probs(self.op_weights, mask, self.cfg.p_min, total_mass=1.0)

    def select_action(
        self,
        op_mask: np.ndarray,
        tgt_masks: np.ndarray,
        candidates: List[CandidateWindow],
        stag_cnt: int,
        rng: np.random.Generator,
    ) -> Tuple[int, int, int]:
        p_op = self.op_probabilities(op_mask, stag_cnt)
        op_id = int(rng.choice(NUM_LNS_OPS, p=p_op))

        valid_tgts = np.nonzero(tgt_masks[op_id])[0]
        if len(valid_tgts) == 1:
            tgt_idx = int(valid_tgts[0])
        else:
            scores = np.empty(len(valid_tgts), dtype=np.float64)
            for j, ci in enumerate(valid_tgts):
                c = candidates[int(ci)]
                heuristic_prior = 0.5 + float(c.conflict_score) + float(c.residual_gap)
                scores[j] = float(self.tier_weights[c.tier]) * max(heuristic_prior, 0.05)
            scores /= float(scores.sum())
            tgt_idx = int(valid_tgts[int(rng.choice(len(valid_tgts), p=scores))])

        p_temp = _floor_probs(
            self.temp_weights, np.ones(NUM_TEMP_TIERS, dtype=bool), self.cfg.p_min, total_mass=1.0
        )
        temp_idx = int(rng.choice(NUM_TEMP_TIERS, p=p_temp))
        return op_id, tgt_idx, temp_idx

    def record_outcome(self, op_id: int, cand_tier: int, temp_idx: int, outcome_code: int) -> None:
        # outcome_code: 3=best, 2=current_improve, 1=explore_accept, 0=reject
        reward_idx = {3: 0, 2: 1, 1: 2, 0: 3}.get(int(outcome_code), 3)
        sc = float(self.cfg.scores[reward_idx])

        self._op_sc[op_id] += sc
        self._op_cnt[op_id] += 1
        self._tier_sc[cand_tier] += sc
        self._tier_cnt[cand_tier] += 1
        self._temp_sc[temp_idx] += sc
        self._temp_cnt[temp_idx] += 1
        self._seg_steps += 1

        if self._seg_steps >= int(self.cfg.seg_len):
            rho = float(self.cfg.rho)
            wmin = float(self.cfg.weight_min)
            for arr_w, arr_s, arr_c in (
                (self.op_weights, self._op_sc, self._op_cnt),
                (self.tier_weights, self._tier_sc, self._tier_cnt),
                (self.temp_weights, self._temp_sc, self._temp_cnt),
            ):
                active = arr_c > 0
                if np.any(active):
                    arr_w[active] = np.maximum(
                        wmin, (1.0 - rho) * arr_w[active] + rho * (arr_s[active] / arr_c[active])
                    )
                arr_s.fill(0.0)
                arr_c.fill(0)
            self._seg_steps = 0


def _cdf_pick(weights: np.ndarray, u: float) -> int:
    cdf = np.cumsum(np.maximum(weights.astype(np.float64), 0.0))
    tot = float(cdf[-1])
    if tot <= 0.0:
        return 0
    idx = int(np.searchsorted(cdf, float(u) * tot, side="right"))
    return min(idx, len(weights) - 1)


class FactorizedALNSPolicy(AdaptiveALNSPolicy):
    """Deconfounded 2x2 (+ temperature) ALNS policy supporting CRN matched quantiles."""

    def __init__(
        self,
        cfg: Optional[ALNSConfig] = None,
        op_sel: str = "adaptive",
        tgt_sel: str = "adaptive",
        temp_sel: str = "uniform",
        crn_draws: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(cfg)
        if op_sel not in ("uniform", "adaptive"):
            raise ValueError(f"Unknown op_sel={op_sel!r}")
        if tgt_sel not in ("uniform", "adaptive"):
            raise ValueError(f"Unknown tgt_sel={tgt_sel!r}")
        if temp_sel not in ("uniform", "adaptive"):
            raise ValueError(f"Unknown temp_sel={temp_sel!r}")
        self.op_sel = str(op_sel)
        self.tgt_sel = str(tgt_sel)
        self.temp_sel = str(temp_sel)
        self.crn_draws = crn_draws
        self._draw_idx = 0

    def select_action(
        self,
        op_mask: np.ndarray,
        tgt_masks: np.ndarray,
        candidates: List[CandidateWindow],
        stag_cnt: int,
        rng: np.random.Generator,
    ) -> Tuple[int, int, int]:
        if self.crn_draws is not None and self._draw_idx < len(self.crn_draws):
            u, v, w = self.crn_draws[self._draw_idx]
        else:
            u, v, w = rng.random(3)
        self._draw_idx += 1

        if self.op_sel == "adaptive":
            p_op = self.op_probabilities(op_mask, stag_cnt)
        else:
            m = op_mask.astype(np.float64)
            p_op = m / max(float(m.sum()), 1.0)
        op_id = _cdf_pick(p_op, float(u))

        valid_tgts = np.nonzero(tgt_masks[op_id])[0]
        if len(valid_tgts) == 1:
            tgt_idx = int(valid_tgts[0])
        else:
            if self.tgt_sel == "adaptive":
                scores = np.empty(len(valid_tgts), dtype=np.float64)
                for j, ci in enumerate(valid_tgts):
                    c = candidates[int(ci)]
                    heuristic_prior = 0.5 + float(c.conflict_score) + float(c.residual_gap)
                    scores[j] = float(self.tier_weights[c.tier]) * max(heuristic_prior, 0.05)
            else:
                scores = np.ones(len(valid_tgts), dtype=np.float64)
            tgt_idx = int(valid_tgts[_cdf_pick(scores, float(v))])

        if self.temp_sel == "adaptive":
            p_temp = _floor_probs(
                self.temp_weights, np.ones(NUM_TEMP_TIERS, dtype=bool), self.cfg.p_min, total_mass=1.0
            )
            temp_idx = _cdf_pick(p_temp, float(w))
        else:
            temp_idx = min(NUM_TEMP_TIERS - 1, int(float(w) * NUM_TEMP_TIERS))
        return op_id, tgt_idx, temp_idx


class HeuristicALNSPolicy:
    """Fixed stagnation-gated heuristic selector sharing identical operators and acceptance."""

    def __init__(self, stag_escape_thresh: int = 3) -> None:
        self.stag_escape_thresh = int(stag_escape_thresh)

    def select_action(
        self,
        op_mask: np.ndarray,
        tgt_masks: np.ndarray,
        candidates: List[CandidateWindow],
        stag_cnt: int,
        rng: np.random.Generator,
    ) -> Tuple[int, int, int]:
        priors = (
            np.array([0.42, 0.20, 0.16, 0.22], dtype=np.float64)
            if int(stag_cnt) >= self.stag_escape_thresh
            else np.array([0.55, 0.25, 0.17, 0.03], dtype=np.float64)
        )
        priors[~op_mask] = 0.0
        s = float(priors.sum())
        p_op = priors / s if s > 0.0 else (op_mask.astype(np.float64) / max(1, int(op_mask.sum())))
        op_id = int(rng.choice(NUM_LNS_OPS, p=p_op))

        valid_tgts = np.nonzero(tgt_masks[op_id])[0]
        if len(valid_tgts) == 1:
            tgt_idx = int(valid_tgts[0])
        else:
            scores = np.array(
                [0.5 + candidates[int(ci)].conflict_score + candidates[int(ci)].residual_gap for ci in valid_tgts],
                dtype=np.float64,
            )
            scores /= float(scores.sum())
            tgt_idx = int(valid_tgts[int(rng.choice(len(valid_tgts), p=scores))])

        p_temp = np.array([0.25, 0.50, 0.25], dtype=np.float64)
        temp_idx = int(rng.choice(NUM_TEMP_TIERS, p=p_temp))
        return op_id, tgt_idx, temp_idx

    def record_outcome(self, op_id: int, cand_tier: int, temp_idx: int, outcome_code: int) -> None:
        return None


class RandomLNSPolicy:
    """Uniform random operator & target selection (with shared stagnation gate on Op3)."""

    def __init__(self, stag_escape_thresh: int = 3) -> None:
        self.stag_escape_thresh = int(stag_escape_thresh)

    def select_action(
        self,
        op_mask: np.ndarray,
        tgt_masks: np.ndarray,
        candidates: List[CandidateWindow],
        stag_cnt: int,
        rng: np.random.Generator,
    ) -> Tuple[int, int, int]:
        mask = op_mask.astype(bool)
        if mask[OP_ESCAPE] and int(stag_cnt) < self.stag_escape_thresh:
            non_esc = mask.copy()
            non_esc[OP_ESCAPE] = False
            if np.any(non_esc):
                p_op = np.zeros(NUM_LNS_OPS, dtype=np.float64)
                p_op[OP_ESCAPE] = 0.03
                p_op[non_esc] = 0.97 / float(non_esc.sum())
            else:
                p_op = mask.astype(np.float64) / float(mask.sum())
        else:
            p_op = mask.astype(np.float64) / max(1.0, float(mask.sum()))
        op_id = int(rng.choice(NUM_LNS_OPS, p=p_op))
        valid_tgts = np.nonzero(tgt_masks[op_id])[0]
        tgt_idx = int(valid_tgts[int(rng.integers(0, len(valid_tgts)))])
        temp_idx = int(rng.integers(0, NUM_TEMP_TIERS))
        return op_id, tgt_idx, temp_idx

    def record_outcome(self, op_id: int, cand_tier: int, temp_idx: int, outcome_code: int) -> None:
        return None


def solve_dyna_lns(
    inst: SparseSearchInstance,
    mode: str = "adaptive_alns",
    controller: Optional[Any] = None,
    device: Optional[Any] = None,
    wall_budget_s: Optional[float] = None,
    max_macro_steps: Optional[int] = None,
    dp_warmstart_frac: float = 0.15,
    dp_warmstart_sweeps: int = 1,
    dp_warmstart_polish: bool = False,
    dp_warmstart_adaptive: bool = False,
    dp_warmstart_min_sweeps: int = 1,
    dp_warmstart_gain_decay_ratio: float = 0.0,
    dp_warmstart_min_rel_gain: float = 0.0,
    dp_warmstart_min_gain_rate: float = 0.0,
    dp_warmstart_reserve_frac: float = 0.0,
    use_measured_dp_dt: bool = True,
    tol_max: float = 0.0,
    alns_cfg: Optional[ALNSConfig] = None,
    window_len: int = 12,
    enabled_ops: Optional[Tuple[int, ...]] = None,
    seed: int = 0,
    anytime_log: Optional[List[Tuple[float, float]]] = None,
    deterministic: bool = False,
    record_rollout: bool = False,
    rollout_chunk_len: int = 16,
    reward_mode: str = "fixed_budget",
    on_chunk_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    profile_timing: bool = False,
    op3_mode: str = "allow",
    escape_stag_thresh: int = 4,
    escape_min_rem_frac: float = 0.25,
    hybrid_stag_trig: int = 2,
    hybrid_cooldown: int = 2,
    use_adjoint_q: bool = True,
    use_incremental_eval: bool = True,
    op_sel: str = "adaptive",
    tgt_sel: str = "adaptive",
    temp_sel: str = "uniform",
    crn_draws: Optional[np.ndarray] = None,
    track_diversity: bool = False,
) -> Tuple[PlanState, List[float], Dict[str, Any]]:
    """Run unified LNS search with shared operators, warmstart, and strict budget accounting.

    Supported modes:
      - "random_lns": uniform random operator & target selection
      - "heuristic_alns": fixed stagnation-gated heuristic prior
      - "adaptive_alns": Ropke & Pisinger (2006) adaptive roulette-wheel ALNS
      - "mlp_ppo": MLPLNSController (candidate + residual summary MLP/Attention without GNN)
      - "neural_static": NeuralLNSController evaluating GNN H_0 once at m=0
      - "neural_dynamic": Closed-loop NeuralLNSController refreshing H_m on state changes
      - "hybrid_alns_mlp": Adaptive-ALNS default, low-frequency MLPLNSController on stagnation
      - "hybrid_alns_static": Adaptive-ALNS default, low-frequency static GNN H_0 on stagnation
      - "hybrid_alns_gnn": Adaptive-ALNS default, low-frequency dynamic GNN on stagnation

    op3_mode:
      - "allow": keep Op3 (Escape) subject only to enabled_ops & time feasibility
      - "disable": mask out Op3 for the entire solve
      - "budget_gated": allow Op3 only when stag_cnt >= escape_stag_thresh and rem_frac >= escape_min_rem_frac
    """
    if op3_mode not in ("allow", "disable", "budget_gated"):
        raise ValueError(f"Unknown op3_mode={op3_mode!r}")
    t0 = time.perf_counter()
    budget = WallClockBudget(wall_budget_s=wall_budget_s, anytime_log=anytime_log, t_start=t0)
    rng = np.random.default_rng(seed)
    pheromone = TimeStratifiedPheromone(inst, num_epochs=4, rho=0.25)

    dp_dl = (
        (budget.t_start + float(dp_warmstart_frac) * float(wall_budget_s))
        if wall_budget_s is not None
        else None
    )
    dp_stats: Dict[str, Any] = {}
    best_warm = construct_dp_warmstart_plan(
        inst,
        max_sweeps=int(dp_warmstart_sweeps),
        polish=bool(dp_warmstart_polish),
        use_adjoint_q=bool(use_adjoint_q),
        dp_deadline=dp_dl,
        rng=rng,
        budget=budget,
        adaptive_depth=bool(dp_warmstart_adaptive),
        adaptive_min_sweeps=int(dp_warmstart_min_sweeps),
        adaptive_gain_decay_ratio=float(dp_warmstart_gain_decay_ratio),
        adaptive_min_rel_gain=float(dp_warmstart_min_rel_gain),
        adaptive_min_gain_rate=float(dp_warmstart_min_gain_rate),
        adaptive_reserve_frac=float(dp_warmstart_reserve_frac),
        dp_stats=dp_stats,
    )
    warmstart_s = time.perf_counter() - t0
    warmstart_cos = float(best_warm.cos)
    pheromone.update(best_warm)

    current_plan = best_warm.clone(copy_cache=True)
    if not use_adjoint_q:
        _reset_myopic_q(inst, current_plan)
    ws = LNSWorkspace.from_plan(inst, current_plan)
    accept = LNSAcceptanceCriterion(tol_max=float(tol_max), cos_init=warmstart_cos)

    is_hybrid = mode in ("hybrid_alns_mlp", "hybrid_alns_static", "hybrid_alns_gnn")
    is_mlp_mode = mode in ("mlp_ppo", "hybrid_alns_mlp")
    is_static_gnn_mode = mode in ("neural_static", "hybrid_alns_static")
    if mode == "factorized_alns":
        classical_pol: Optional[Any] = FactorizedALNSPolicy(
            alns_cfg, op_sel=op_sel, tgt_sel=tgt_sel, temp_sel=temp_sel, crn_draws=crn_draws
        )
    elif mode == "adaptive_alns" or is_hybrid:
        classical_pol = AdaptiveALNSPolicy(alns_cfg)
    elif mode == "heuristic_alns":
        classical_pol = HeuristicALNSPolicy()
    elif mode == "random_lns":
        classical_pol = RandomLNSPolicy()
    else:
        classical_pol = None

    base_enabled_ops: Tuple[int, ...] = (
        tuple(int(x) for x in enabled_ops) if enabled_ops is not None else (0, 1, 2, 3)
    )
    if op3_mode == "disable":
        base_enabled_ops = tuple(x for x in base_enabled_ops if x != OP_ESCAPE)
    neural_calls = 0
    alns_calls = 0
    cooldown_rem = 0

    # Use actual measured single-agent DP pass duration from warmstart rather than
    # warmstart_s / num_agents, so multi-sweep / polish warmstarts do not inflate
    # DP operator time estimates and prematurely mask out Op1/Op2/Op3.
    n_dp_done = int(dp_stats.get("dp_passes_completed", 0))
    mean_dp_pass = float(dp_stats.get("mean_dp_pass_s", 0.0))
    if bool(use_measured_dp_dt) and n_dp_done > 0 and mean_dp_pass > 0.0:
        dt_per_dp = max(mean_dp_pass, 0.005)
    else:
        # Legacy 086d3e0 naive estimate (preserved as explicit attribution control)
        dt_per_dp = max(warmstart_s / max(inst.num_agents, 1), 0.005)
    est_op_dt: Dict[int, float] = {
        OP_LOCAL_FBA: max(0.004, 0.4 * dt_per_dp),
        OP_SINGLE_DP: 1.35 * dt_per_dp,
        OP_COUPLED_PAIR: 2.5 * dt_per_dp,
        OP_ESCAPE: (inst.num_agents + 1.5) * dt_per_dp,
    }
    est_op_dt_init = {OP_NAMES[k]: float(v) for k, v in est_op_dt.items()}
    op_masked_steps: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    op_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    op_accepts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    op_best_hits: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    op_dt_sum: Dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    op_best_gain_sum: Dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    div_actions: List[Tuple[int, int, int, str, int, int]] = []
    div_windows: List[Tuple[int, int, int, int]] = []
    agent_sel_counts = np.zeros(inst.num_agents, dtype=np.float64)
    history: List[float] = [warmstart_cos]

    default_max = 100000 if budget.deadline is not None else 48
    n_macros = int(max_macro_steps) if max_macro_steps is not None else default_max
    denom_macros = max(n_macros if max_macro_steps is not None else 32, 1)

    stag_cnt = 0
    agent_last_imp = np.zeros(inst.num_agents, dtype=np.int64)
    agent_win_ema = np.zeros(inst.num_agents, dtype=np.float64)
    last_dt = 0.0

    # Lazy Stage-4 neural hook state + plan_ver caches
    static_cache = None
    cached_H_list = None
    last_feats = None
    cached_plan_ver = -1
    plan_ver = 0
    cached_cands: Optional[List[CandidateWindow]] = None
    cached_cands_ver = -1
    cached_fields: Optional[Tuple[Any, ...]] = None
    cached_fields_diff = False
    cached_fields_ver = -1
    cached_u_cand_base: Optional[np.ndarray] = None
    cached_u_mlp_base: Optional[np.ndarray] = None
    cached_u_global_base: Optional[np.ndarray] = None
    cached_cand_agents: Optional[List[List[int]]] = None
    cached_vecs_ver = -1
    cached_h_spatial: Optional[Any] = None
    cached_h_spatial_ver = -1
    cached_h_spatial_hver = -1
    chunk_steps: List[Dict[str, Any]] = []
    completed_chunks: List[Dict[str, Any]] = []
    pending_state: Optional[Tuple[int, Tuple[Any, ...]]] = None
    pending_chunk: Optional[Dict[str, Any]] = None
    open_hybrid_step: Optional[Dict[str, Any]] = None
    need_hybrid_boot: bool = False
    first_neural_best_cos: Optional[float] = None
    was_ctrl_training = bool(getattr(controller, "training", False)) if controller is not None else False
    tprof: Optional[Dict[str, Any]] = (
        {
            "warmstart_dp_s": float(warmstart_s),
            "static_cache_s": 0.0,
            "cand_and_mask_s": 0.0,
            "cand_vec_extract_s": 0.0,
            "graph_feat_extract_s": 0.0,
            "gnn_encode_s": 0.0,
            "gnn_encode_calls": 0,
            "spatial_pool_s": 0.0,
            "policy_head_s": 0.0,
            "op0_exec_s": 0.0,
            "op1_exec_s": 0.0,
            "op2_exec_s": 0.0,
            "op3_exec_s": 0.0,
            "accept_and_sync_s": 0.0,
            "final_cache_s": 0.0,
        }
        if profile_timing
        else None
    )
    torch_action_seed: Optional[int] = None
    torch_gen = None
    if controller is not None:
        import torch

        torch_action_seed = ((int(seed) & 0xFFFFFFFF) * 6364136223846793005 + 1442695040888963407) & ((1 << 63) - 1)
        p0 = next(controller.parameters(), None) if hasattr(controller, "parameters") else None
        gen_dev = p0.device if p0 is not None else (torch.device(device) if device is not None else torch.device("cpu"))
        if device is not None:
            d_arg = torch.device(device)
            if d_arg.type == gen_dev.type and d_arg.index is not None:
                gen_dev = d_arg
        torch_gen = torch.Generator(device=gen_dev)
        torch_gen.manual_seed(torch_action_seed)
    else:
        gen_dev = None

    def _get_step_enabled_ops(rem_frac: float) -> Tuple[int, ...]:
        if op3_mode == "budget_gated" and OP_ESCAPE in base_enabled_ops:
            if int(stag_cnt) < int(escape_stag_thresh) or float(rem_frac) < float(escape_min_rem_frac):
                non_esc = tuple(x for x in base_enabled_ops if x != OP_ESCAPE)
                if non_esc:
                    return non_esc
        return base_enabled_ops

    def _get_candidates() -> List[CandidateWindow]:
        nonlocal cached_cands, cached_cands_ver
        if cached_cands is None or cached_cands_ver != plan_ver:
            t_cm0 = time.perf_counter() if tprof is not None else 0.0
            cached_cands = generate_candidate_windows(inst, current_plan, window_len=window_len)
            cached_cands_ver = plan_ver
            if tprof is not None:
                tprof["cand_and_mask_s"] += time.perf_counter() - t_cm0
        return cached_cands

    def _build_neural_state(step_idx: int) -> Tuple[Any, ...]:
        nonlocal static_cache, cached_H_list, last_feats, cached_plan_ver
        nonlocal cached_fields, cached_fields_diff, cached_fields_ver
        nonlocal cached_u_cand_base, cached_u_mlp_base, cached_u_global_base, cached_cand_agents, cached_vecs_ver
        nonlocal cached_h_spatial, cached_h_spatial_ver, cached_h_spatial_hver
        from ..models.lns_features import (
            _compute_epoch_normalized_fields,
            build_static_lns_cache,
            extract_candidate_vectors,
            extract_lns_graph_features,
        )

        if static_cache is None:
            t_sc0 = time.perf_counter() if tprof is not None else 0.0
            static_cache = build_static_lns_cache(inst, num_epochs=pheromone.G)
            if tprof is not None:
                tprof["static_cache_s"] += time.perf_counter() - t_sc0
        progress = (
            min(1.0, budget.elapsed() / max(float(wall_budget_s), 1e-6))
            if wall_budget_s is not None
            else min(1.0, step_idx / max(denom_macros, 1))
        )
        rem_frac = (
            max(0.0, (budget.remaining() or 0.0) / max(float(wall_budget_s), 1e-6))
            if wall_budget_s is not None
            else max(0.0, 1.0 - progress)
        )
        cands_now = _get_candidates()

        need_gnn_encode = False
        if not is_mlp_mode:
            if is_static_gnn_mode:
                need_gnn_encode = cached_H_list is None
            else:
                need_gnn_encode = (cached_H_list is None) or (cached_plan_ver != plan_ver)

        # Compute shared normalized epoch fields once per plan_ver (with diffusion when GNN needs encoding)
        if need_gnn_encode and (cached_fields_ver != plan_ver or not cached_fields_diff):
            t_gf0 = time.perf_counter() if tprof is not None else 0.0
            cached_fields = _compute_epoch_normalized_fields(inst, current_plan, pheromone.G, with_diffusion=True)
            cached_fields_diff = True
            cached_fields_ver = plan_ver
            if tprof is not None:
                tprof["graph_feat_extract_s"] += time.perf_counter() - t_gf0
        elif cached_vecs_ver != plan_ver and cached_fields_ver != plan_ver:
            t_cv0 = time.perf_counter() if tprof is not None else 0.0
            cached_fields = _compute_epoch_normalized_fields(inst, current_plan, pheromone.G, with_diffusion=False)
            cached_fields_diff = False
            cached_fields_ver = plan_ver
            if tprof is not None:
                tprof["cand_vec_extract_s"] += time.perf_counter() - t_cv0

        t_cv0 = time.perf_counter() if tprof is not None else 0.0
        if cached_vecs_ver != plan_ver or cached_u_cand_base is None:
            uc_b, um_b, ug_b = extract_candidate_vectors(
                inst,
                current_plan,
                pheromone,
                cands_now,
                stag_cnt=stag_cnt,
                rem_budget_frac=rem_frac,
                last_dt=last_dt,
                agent_last_imp=agent_last_imp,
                agent_win_ema=agent_win_ema,
                precomputed_fields=cached_fields,
            )
            cached_u_cand_base = uc_b
            cached_u_mlp_base = um_b
            cached_u_global_base = ug_b
            all_k = list(range(inst.num_agents))
            cached_cand_agents = [
                [int(c.agent_a), int(c.agent_b)]
                if (c.agent_a >= 0 and c.agent_b >= 0)
                else ([int(c.agent_a)] if c.agent_a >= 0 else all_k)
                for c in cands_now
            ]
            cached_vecs_ver = plan_ver
            u_cand = uc_b.copy()
            u_mlp = um_b
            u_global = ug_b.copy()
        else:
            u_cand = cached_u_cand_base.copy()
            assert cached_cand_agents is not None and cached_u_mlp_base is not None and cached_u_global_base is not None
            for ci_u, ags_c in enumerate(cached_cand_agents):
                u_cand[ci_u, 14] = float(min(1.0, float(agent_last_imp[ags_c].mean()) / 8.0))
                u_cand[ci_u, 15] = float(agent_win_ema[ags_c].mean())
            u_mlp = cached_u_mlp_base
            u_global = cached_u_global_base.copy()
            u_global[1] = float(np.clip(rem_frac, 0.0, 1.0))
            u_global[2] = float(min(1.0, float(stag_cnt) / 5.0))
            u_global[3] = float(np.log1p(max(0.0, 10.0 * float(last_dt))))
        if tprof is not None:
            tprof["cand_vec_extract_s"] += time.perf_counter() - t_cv0

        need_chunk_feats = bool(record_rollout and len(chunk_steps) == 0)
        if is_mlp_mode:
            H_use = None
            feats = None
        else:
            if need_gnn_encode:
                t_gf0 = time.perf_counter() if tprof is not None else 0.0
                feats = extract_lns_graph_features(
                    inst,
                    current_plan,
                    pheromone,
                    static_cache,
                    stag_ratio=min(1.0, stag_cnt / 5.0),
                    progress=progress,
                    precomputed_fields=cached_fields,
                )
                if tprof is not None:
                    tprof["graph_feat_extract_s"] += time.perf_counter() - t_gf0
                    if gen_dev is not None and gen_dev.type == "cuda":
                        torch.cuda.synchronize(gen_dev)
                    t_ge0 = time.perf_counter()
                cached_H_list = controller.encode_spatial(feats, device, no_grad=True)
                if tprof is not None:
                    if gen_dev is not None and gen_dev.type == "cuda":
                        torch.cuda.synchronize(gen_dev)
                    tprof["gnn_encode_s"] += time.perf_counter() - t_ge0
                    tprof["gnn_encode_calls"] += 1
                last_feats = feats
                cached_plan_ver = plan_ver
            else:
                feats = last_feats if need_chunk_feats else None
            H_use = cached_H_list

        if (not record_rollout) and H_use is not None and hasattr(controller, "pool_candidates"):
            if (
                cached_h_spatial is None
                or cached_h_spatial_ver != plan_ver
                or cached_h_spatial_hver != cached_plan_ver
            ):
                if tprof is not None:
                    if gen_dev is not None and gen_dev.type == "cuda":
                        torch.cuda.synchronize(gen_dev)
                    t_sp0 = time.perf_counter()
                cached_h_spatial = controller.pool_candidates(H_use, inst, current_plan, cands_now, device=device)
                if tprof is not None:
                    if gen_dev is not None and gen_dev.type == "cuda":
                        torch.cuda.synchronize(gen_dev)
                    tprof["spatial_pool_s"] += time.perf_counter() - t_sp0
                cached_h_spatial_ver = plan_ver
                cached_h_spatial_hver = cached_plan_ver

        t_mk0 = time.perf_counter() if tprof is not None else 0.0
        masks_now = valid_action_masks(
            inst,
            cands_now,
            remaining_s=budget.remaining(),
            est_op_dt=est_op_dt,
            enabled_ops=_get_step_enabled_ops(rem_frac),
        )
        if tprof is not None:
            tprof["cand_and_mask_s"] += time.perf_counter() - t_mk0
        return cands_now, masks_now, u_cand, u_mlp, u_global, H_use, feats

    for m in range(n_macros):
        if budget.expired():
            break

        assert budget.best is not None
        prev_best_cos = float(budget.best.cos)
        pre_paths = current_plan.paths.copy() if record_rollout else None
        progress = (
            min(1.0, budget.elapsed() / max(float(wall_budget_s), 1e-6))
            if wall_budget_s is not None
            else min(1.0, m / max(denom_macros, 1))
        )
        rem_frac_step = (
            max(0.0, (budget.remaining() or 0.0) / max(float(wall_budget_s), 1e-6))
            if wall_budget_s is not None
            else max(0.0, 1.0 - progress)
        )

        if is_hybrid:
            use_classical = not (
                controller is not None
                and int(stag_cnt) >= int(hybrid_stag_trig)
                and cooldown_rem == 0
            )
        else:
            use_classical = classical_pol is not None

        if use_classical:
            assert classical_pol is not None
            candidates = _get_candidates()
            t_cm0 = time.perf_counter() if tprof is not None else 0.0
            step_en = _get_step_enabled_ops(rem_frac_step)
            masks = valid_action_masks(
                inst,
                candidates,
                remaining_s=budget.remaining(),
                est_op_dt=est_op_dt,
                enabled_ops=step_en,
            )
            for _op_e in step_en:
                if not bool(masks["op_mask"][_op_e]):
                    op_masked_steps[_op_e] = op_masked_steps.get(_op_e, 0) + 1
            if tprof is not None:
                tprof["cand_and_mask_s"] += time.perf_counter() - t_cm0
                t_ph0 = time.perf_counter()
            op_id, tgt_idx, temp_idx = classical_pol.select_action(
                masks["op_mask"], masks["tgt_masks"], candidates, stag_cnt, rng
            )
            if tprof is not None:
                tprof["policy_head_s"] += time.perf_counter() - t_ph0
            act_info = None
            u_cand = u_mlp = u_global = H_use = feats = None
        else:
            assert controller is not None
            import torch

            if record_rollout and is_hybrid and need_hybrid_boot:
                finished_steps = list(chunk_steps)
                chunk_steps.clear()
                open_hybrid_step = None
                need_hybrid_boot = False
                next_state = _build_neural_state(m)
                c_n, _, uc_n, um_n, ug_n, H_n, _ = next_state
                boot_val = float(
                    controller.value_only(
                        H_n, inst, current_plan, c_n, uc_n, um_n, ug_n, device=device
                    )
                )
                if budget.expired():
                    chunk_rec = {"steps": finished_steps, "done": True, "bootstrap_value": 0.0}
                    completed_chunks.append(chunk_rec)
                    if on_chunk_cb is not None:
                        on_chunk_cb(chunk_rec)
                    break
                pending_chunk = {"steps": finished_steps, "done": False, "bootstrap_value": boot_val}
                candidates, masks, u_cand, u_mlp, u_global, H_use, feats = next_state
            elif pending_state is not None and pending_state[0] == m:
                candidates, masks, u_cand, u_mlp, u_global, H_use, feats = pending_state[1]
                pending_state = None
            else:
                candidates, masks, u_cand, u_mlp, u_global, H_use, feats = _build_neural_state(m)
            hs_arg = cached_h_spatial if ((not record_rollout) and (not is_mlp_mode)) else None
            controller.eval()
            with torch.no_grad():
                act_info = controller.act_and_value(
                    H_use,
                    inst,
                    current_plan,
                    candidates,
                    u_cand,
                    u_mlp,
                    u_global,
                    masks,
                    device=device,
                    deterministic=deterministic,
                    generator=torch_gen,
                    profile_timing=profile_timing,
                    cached_h_spatial=hs_arg,
                )
            if tprof is not None:
                tprof["spatial_pool_s"] += float(act_info.get("spatial_pool_s", 0.0))
                tprof["policy_head_s"] += float(act_info.get("policy_head_s", 0.0))
            op_id = int(act_info["op"])
            tgt_idx = int(act_info["tgt_idx"])
            temp_idx = int(act_info["temp_idx"])

        if budget.expired():
            break

        cand_spec = candidates[tgt_idx]
        t_op0 = time.perf_counter() if tprof is not None else 0.0
        cand_plan, op_dt, dirty_win = execute_lns_operator(
            inst,
            ws,
            current_plan,
            pheromone,
            op_id=op_id,
            cand=cand_spec,
            temp_tier_idx=temp_idx,
            rng=rng,
            budget=budget,
            use_adjoint_q=bool(use_adjoint_q),
            use_incremental_eval=bool(use_incremental_eval),
        )
        if tprof is not None:
            tprof[f"op{op_id}_exec_s"] += time.perf_counter() - t_op0
        op_counts[op_id] = op_counts.get(op_id, 0) + 1
        op_dt_sum[op_id] = op_dt_sum.get(op_id, 0.0) + float(op_dt)
        if track_diversity:
            div_actions.append((op_id, int(cand_spec.agent_a), int(cand_spec.agent_b), str(cand_spec.kind), int(cand_spec.t_a), int(cand_spec.t_b)))
            div_windows.append((int(cand_spec.agent_a), int(cand_spec.agent_b), int(cand_spec.t_a), int(cand_spec.t_b)))
            if cand_spec.agent_a >= 0 and cand_spec.agent_b >= 0:
                agent_sel_counts[cand_spec.agent_a] += 0.5
                agent_sel_counts[cand_spec.agent_b] += 0.5
            elif cand_spec.agent_a >= 0:
                agent_sel_counts[cand_spec.agent_a] += 1.0
        est_op_dt[op_id] = 0.7 * est_op_dt.get(op_id, op_dt) + 0.3 * op_dt
        last_dt = op_dt

        outcome_code = 0
        t_acc0 = time.perf_counter() if tprof is not None else 0.0
        if cand_plan is not None and not budget.expired():
            assert budget.best is not None
            outcome_code = accept.classify(
                float(cand_plan.cos),
                float(current_plan.cos),
                float(budget.best.cos),
                progress=progress,
                allow_explore=(temp_idx >= 1),
            )
            if outcome_code == 3:
                if budget.try_accept(inst, cand_plan, check_feas=True, clone=False):
                    if use_incremental_eval:
                        sync_accepted_window(
                            inst, cand_plan, dirty_win[0], dirty_win[1], ws, use_adjoint_q=bool(use_adjoint_q)
                        )
                    else:
                        _repopulate_cache_preserving_paths(inst, cand_plan)
                        if not use_adjoint_q:
                            _reset_myopic_q(inst, cand_plan)
                    budget.best = cand_plan.clone(copy_cache=True)
                    current_plan = cand_plan
                    pheromone.update(current_plan)
                    plan_ver += 1
                    stag_cnt = 0
                    op_accepts[op_id] = op_accepts.get(op_id, 0) + 1
                    op_best_hits[op_id] = op_best_hits.get(op_id, 0) + 1
                    if cand_spec.agent_a >= 0:
                        agent_last_imp[cand_spec.agent_a] = 0
                        agent_win_ema[cand_spec.agent_a] = 0.8 * agent_win_ema[cand_spec.agent_a] + 0.2
                    if cand_spec.agent_b >= 0:
                        agent_last_imp[cand_spec.agent_b] = 0
                        agent_win_ema[cand_spec.agent_b] = 0.8 * agent_win_ema[cand_spec.agent_b] + 0.2
                else:
                    outcome_code = 0
            elif outcome_code in (1, 2):
                current_plan = cand_plan
                if use_incremental_eval:
                    sync_accepted_window(
                        inst, current_plan, dirty_win[0], dirty_win[1], ws, use_adjoint_q=bool(use_adjoint_q)
                    )
                else:
                    _repopulate_cache_preserving_paths(inst, current_plan)
                    if not use_adjoint_q:
                        _reset_myopic_q(inst, current_plan)
                plan_ver += 1
                stag_cnt = 0 if op_id == OP_ESCAPE else (stag_cnt + 1)
                op_accepts[op_id] = op_accepts.get(op_id, 0) + 1
            else:
                stag_cnt = 0 if op_id == OP_ESCAPE else (stag_cnt + 1)
        else:
            stag_cnt = 0 if op_id == OP_ESCAPE else (stag_cnt + 1)

        if outcome_code != 3:
            agent_last_imp += 1
            agent_win_ema *= 0.85

        if use_classical:
            assert classical_pol is not None
            classical_pol.record_outcome(op_id, cand_spec.tier, temp_idx, outcome_code)
            alns_calls += 1
            if cooldown_rem > 0:
                cooldown_rem -= 1
        else:
            neural_calls += 1
            if is_hybrid:
                cooldown_rem = int(hybrid_cooldown)
        if tprof is not None:
            tprof["accept_and_sync_s"] += time.perf_counter() - t_acc0

        assert budget.best is not None
        new_best_cos = float(budget.best.cos)
        if outcome_code == 3:
            op_best_gain_sum[op_id] = op_best_gain_sum.get(op_id, 0.0) + max(0.0, new_best_cos - prev_best_cos)
        history.append(new_best_cos)

        if record_rollout:
            delta_best = max(0.0, new_best_cos - prev_best_cos)
            norm_scale = max(1.0 - warmstart_cos, 1e-3)
            if act_info is not None:
                if first_neural_best_cos is None:
                    first_neural_best_cos = float(prev_best_cos)
                if reward_mode == "efficiency":
                    step_r = (0.04 * delta_best / norm_scale) / (op_dt + 0.01)
                else:
                    step_r = delta_best / norm_scale
                step_rec = {
                    "macro_step": m,
                    "feats": feats,
                    "H_list_detached": [h.detach() for h in H_use] if H_use is not None else None,
                    "plan_paths": pre_paths,
                    "candidates": candidates,
                    "masks": masks,
                    "u_cand": u_cand,
                    "u_mlp": u_mlp,
                    "u_global": u_global,
                    "op": op_id,
                    "tgt_idx": tgt_idx,
                    "temp_idx": temp_idx,
                    "old_log_prob": float(act_info["log_prob"]),
                    "value": float(act_info["value"]),
                    "reward": float(step_r),
                    "dt": float(op_dt),
                    "_acc_delta": float(delta_best),
                }
                chunk_steps.append(step_rec)
                if is_hybrid:
                    open_hybrid_step = step_rec
                if pending_chunk is not None:
                    completed_chunks.append(pending_chunk)
                    if on_chunk_cb is not None:
                        on_chunk_cb(pending_chunk)
                    pending_chunk = None
                if len(chunk_steps) >= int(rollout_chunk_len) and not budget.expired() and (m + 1) < n_macros:
                    if is_hybrid:
                        need_hybrid_boot = True
                    else:
                        finished_steps = list(chunk_steps)
                        chunk_steps.clear()
                        next_state = _build_neural_state(m + 1)
                        c_n, _, uc_n, um_n, ug_n, H_n, _ = next_state
                        boot_val = float(
                            controller.value_only(
                                H_n, inst, current_plan, c_n, uc_n, um_n, ug_n, device=device
                            )
                        )
                        if budget.expired():
                            chunk_rec = {"steps": finished_steps, "done": True, "bootstrap_value": 0.0}
                            completed_chunks.append(chunk_rec)
                            if on_chunk_cb is not None:
                                on_chunk_cb(chunk_rec)
                            pending_state = None
                            break
                        pending_state = (m + 1, next_state)
                        pending_chunk = {"steps": finished_steps, "done": False, "bootstrap_value": boot_val}
            elif is_hybrid and open_hybrid_step is not None:
                # Semi-MDP option accumulation across ALNS cooldown steps between neural decisions
                open_hybrid_step["_acc_delta"] = float(open_hybrid_step["_acc_delta"]) + float(delta_best)
                open_hybrid_step["dt"] = float(open_hybrid_step["dt"]) + float(op_dt)
                if reward_mode == "efficiency":
                    open_hybrid_step["reward"] = float(
                        (0.04 * float(open_hybrid_step["_acc_delta"]) / norm_scale)
                        / (float(open_hybrid_step["dt"]) + 0.01)
                    )
                else:
                    open_hybrid_step["reward"] = float(open_hybrid_step["_acc_delta"]) / norm_scale

    if record_rollout:
        if pending_chunk is not None:
            pending_chunk["done"] = True
            pending_chunk["bootstrap_value"] = 0.0
            completed_chunks.append(pending_chunk)
            if on_chunk_cb is not None:
                on_chunk_cb(pending_chunk)
            pending_chunk = None
        if chunk_steps:
            chunk_rec = {"steps": list(chunk_steps), "done": True, "bootstrap_value": 0.0}
            completed_chunks.append(chunk_rec)
            if on_chunk_cb is not None:
                on_chunk_cb(chunk_rec)
            chunk_steps.clear()

    if controller is not None and was_ctrl_training:
        controller.train()
    assert budget.best is not None
    t_fc0 = time.perf_counter() if tprof is not None else 0.0
    final_best = populate_cache(inst, budget.best.clone(copy_cache=False))
    feas_ok = (
        True if inst.max_turn_deg is None else bool(check_trajectory_feasibility(inst, final_best.paths).feasible)
    )
    if tprof is not None:
        tprof["final_cache_s"] = time.perf_counter() - t_fc0
    timing = budget.finalize_timing()
    metrics: Dict[str, Any] = {
        **timing,
        "seed": int(seed),
        "torch_action_seed": int(torch_action_seed) if torch_action_seed is not None else None,
        "warmstart_s": float(warmstart_s),
        "warmstart_cos": float(warmstart_cos),
        "warmstart_init0_cos": float(dp_stats.get("init0_cos", warmstart_cos)),
        "warmstart_init0_s": float(dp_stats.get("init0_s", 0.0)),
        "warmstart_sweeps_started": int(dp_stats.get("sweeps_started", 0)),
        "warmstart_sweeps_completed": int(dp_stats.get("sweeps_completed", 0)),
        "warmstart_dp_passes": int(dp_stats.get("dp_passes_completed", 0)),
        "warmstart_mean_dp_pass_s": float(dp_stats.get("mean_dp_pass_s", 0.0)),
        "warmstart_median_dp_pass_s": float(dp_stats.get("median_dp_pass_s", 0.0)),
        "warmstart_max_dp_pass_s": float(dp_stats.get("max_dp_pass_s", 0.0)),
        "warmstart_total_dp_s": float(dp_stats.get("total_dp_s", 0.0)),
        "warmstart_total_polish_s": float(dp_stats.get("total_polish_s", 0.0)),
        "warmstart_polish_calls": int(dp_stats.get("polish_calls", 0)),
        "warmstart_polish_accepted": int(dp_stats.get("polish_accepted", 0)),
        "warmstart_polish_gain_cos": float(dp_stats.get("polish_gain_cos", 0.0)),
        "warmstart_dp_accepted": int(dp_stats.get("dp_accepted", 0)),
        "warmstart_dp_discarded_deadline": int(dp_stats.get("dp_discarded_deadline", 0)),
        "warmstart_dp_discarded_nonimp": int(dp_stats.get("dp_discarded_nonimp", 0)),
        "warmstart_dp_gain_cos": float(dp_stats.get("dp_gain_cos", 0.0)),
        "use_measured_dp_dt": bool(use_measured_dp_dt),
        "warmstart_stop_reason": str(dp_stats.get("stop_reason", "unknown")),
        "warmstart_sweep_cos": list(dp_stats.get("sweep_cos", [])),
        "warmstart_sweep_gains": list(dp_stats.get("sweep_gains", [])),
        "warmstart_sweep_times": list(dp_stats.get("sweep_times", [])),
        "warmstart_cfg": {
            "max_sweeps": int(dp_warmstart_sweeps),
            "frac": float(dp_warmstart_frac),
            "polish": bool(dp_warmstart_polish),
            "adaptive": bool(dp_warmstart_adaptive),
            "min_sweeps": int(dp_warmstart_min_sweeps),
            "gain_decay_ratio": float(dp_warmstart_gain_decay_ratio),
            "min_rel_gain": float(dp_warmstart_min_rel_gain),
            "min_gain_rate": float(dp_warmstart_min_gain_rate),
            "reserve_frac": float(dp_warmstart_reserve_frac),
        },
        "est_dt_per_dp_init": float(dt_per_dp),
        "est_op_dt_init": est_op_dt_init,
        "est_op_dt_final": {OP_NAMES[k]: float(v) for k, v in est_op_dt.items()},
        "op_masked_out_steps": {OP_NAMES[k]: int(v) for k, v in op_masked_steps.items()},
        "macro_steps": int(sum(op_counts.values())),
        "neural_calls": int(neural_calls),
        "alns_calls": int(alns_calls),
        "op3_mode": str(op3_mode),
        "op_counts": {OP_NAMES[k]: int(v) for k, v in op_counts.items()},
        "op_accepts": {OP_NAMES[k]: int(v) for k, v in op_accepts.items()},
        "op_best_hits": {OP_NAMES[k]: int(v) for k, v in op_best_hits.items()},
        "op_dt_sum": {OP_NAMES[k]: float(v) for k, v in op_dt_sum.items()},
        "op_best_gain_sum": {OP_NAMES[k]: float(v) for k, v in op_best_gain_sum.items()},
        "feasible_best": feas_ok,
        "first_neural_best_cos": float(first_neural_best_cos) if first_neural_best_cos is not None else None,
        "rollout_chunks": completed_chunks,
    }
    if track_diversity:
        n_act = len(div_actions)
        n_win = len(div_windows)
        ag_tot = float(agent_sel_counts.sum())
        if ag_tot > 0.0:
            p_ag = agent_sel_counts / ag_tot
            p_nz = p_ag[p_ag > 0.0]
            h_bits = float(-(p_nz * np.log2(p_nz)).sum())
            h_norm = h_bits / max(float(np.log2(max(inst.num_agents, 2))), 1e-9)
        else:
            h_bits = 0.0
            h_norm = 0.0
        metrics["diversity"] = {
            "unique_actions": int(len(set(div_actions))),
            "unique_action_ratio": float(len(set(div_actions)) / max(1, n_act)),
            "repeat_window_ratio": float(1.0 - len(set(div_windows)) / max(1, n_win)),
            "agent_selection_counts": [float(x) for x in agent_sel_counts],
            "agent_entropy_bits": h_bits,
            "agent_entropy_norm": h_norm,
        }
    if tprof is not None:
        metrics["timing_breakdown"] = tprof
    return final_best, history, metrics
