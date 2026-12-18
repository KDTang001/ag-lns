# DyNA-LNS Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor `DyNA-Search` on branch `feat/neural-lns-controller` into a decoupled Neural Large Neighborhood Search controller (`DyNA-LNS`) paired with Theorem-1 exact incremental window evaluation, strict budget accounting, Ropke–Pisinger Adaptive-ALNS baselines, and 16-step bootstrapped Semi-MDP PPO.

**Architecture:** Separate global combinatorial search orchestration (selecting operator `Op0..Op3`, target agent/pair window slot, and exploration scale) from exact mathematical path/effort execution (`score_fov_neighbors_njit`, `dp_single_agent_pass`, `fba_bsrr_window`, Corollary-1 water-filling). Run an empirical Stage-3 non-neural competitiveness gate against `Classical FAB-DP` before training `MLP-PPO`, `Static-GNN-PPO (H_0)`, and `Dynamic-GNN-PPO (H_m)`.

**Tech Stack:** Python 3.10+, NumPy, Numba `@njit(cache=True)`, SciPy CSR, PyTorch (sparse MPNN + Multi-Head Attention + Actor-Critic PPO), Pytest.

**Spec:** [docs/superpowers/specs/2026-12-18-neural-lns-controller-design.md](../../specs/2026-12-18-neural-lns-controller-design.md)

## Global Constraints

- Preserve `main` at `a4cca60` completely untouched; all work and new artifacts (`runs/lns_branch/`) live strictly on `feat/neural-lns-controller`.
- Keep all `43` existing tests in `tests/` passing without regressing `solve_dyna_search`, `solve_fab_dp`, or `DynamicSearchGNN`.
- Maintain strict `<= 15%` budget cutoff on 1-sweep DP warmstart via explicit post-pass `accept_deadline` verification.
- Separate strict pre-deadline `cos_at_budget` from `returned_s` / `budget_overrun_s` / `last_accept_s` across every solver run.
- Share the identical candidate generator, `Op0..Op3` library, `check_trajectory_feasibility`, and `LNSAcceptanceCriterion` across all 6 controllers (`Random-LNS`, `Heuristic-ALNS`, `Adaptive-ALNS`, `MLP-PPO`, `Static-GNN-PPO`, `Dynamic-GNN-PPO`).
- Separate engineering correctness gates (`<1e-12` parity, `100%` turn/depot feasibility) from empirical research hypotheses (honest negative findings allowed).

## Review Focus

- **Single-agent (`K = 1`) instances**: `Op2` (`Coupled-Pair`) has zero valid pairs and must be hard-masked (`-inf`) in `pi_op` without NaNs in softmax or entropy (pinned by `test_lns_masking_k1_and_depot`).
- **Locked terminal `depot_cell` constraints**: Full-horizon `W_pair_full` slots (when either agent has a terminal depot constraint) and single-agent `W2_FULL` slots under kinematic turn limits must mask smoothly so `Op0` / `W_pair_overlap_window` and `Op1` (`dp_single_agent_pass`, which enforces `depot_cell` over `[0, T-1]`) never yield empty all-`-inf` masks (pinned by `test_lns_masking_k1_and_depot`).
- **Cache invariance across accept/reject sequences**: Repeated `Op0`/`Op2` acceptances, rejection rollbacks, and mixed window orders (`t_a..t_b` forward/backward) must match full `evaluate_cos` within `<1e-12` for both `discount=1.0` and `discount=0.96` (pinned by `test_incremental_window_cos_exact_parity`).
- **Non-preemptive deadline overruns during warmstart**: A DP pass returning past `eff_dl` (e.g., `0.31s > 0.30s`) under a `2.0s` total budget must NOT be accepted into warmstart `best` even though `2.0s` hasn't expired (pinned by `test_strict_warmstart_accept_deadline`).
- **16-step PPO chunked rollout boundary**: Reaching macro-step `16` with remaining wall budget sets `done=False` and bootstraps with Critic `V(S_16)`, resuming the exact same `(current_plan, best_plan, pheromone, deadline)`; expiring at budget sets `done=True` with `0.0` bootstrap (pinned by `test_lns_ppo_chunk_bootstrapping_and_gradients`).

---

### Task 1 (Stage 1): Incremental Window Exact COS, `LNSWorkspace`, & Strict Warmstart Cutoff

**Files:**
- Modify: `dyna_search/solvers/_numba_kernels.py` (append incremental window forward/COS kernels)
- Modify: `dyna_search/solvers/absrr.py` (lines 82–170 `WallClockBudget`, lines 754–938 `fba_bsrr_window`, lines 1672–1782 `construct_dp_warmstart_plan`)
- Test: `tests/test_neural_lns.py` (Create)

**Interfaces:**
- Consumes: `PlanState`, `SparseSearchInstance.numba_pack()`, `evaluate_cos`, `forward_belief`, `backward_adjoint`
- Produces:
  - `eval_window_exact_cos_njit(t_a, t_b, discount, c_weights, prefix_cos_ta, m_indptr, m_indices, m_data, S, b, q) -> float` in `_numba_kernels.py`
  - `sync_full_cache_from_window_njit(t_a, t_b, T, discount, c_weights, use_adjoint_q, m_indptr, m_indices, m_data, mt_indptr, mt_indices, mt_data, S, b, q) -> float` in `_numba_kernels.py`
  - `LNSWorkspace` dataclass + `sync_prefix_cos(inst, plan, ws)` + `eval_window_cos(inst, plan, t_a, t_b, ws)` in `absrr.py`
  - `WallClockBudget.try_accept(..., accept_deadline: Optional[float] = None)` & timing fields `returned_dt`, `budget_overrun_s`, `cos_at_budget`
  - `construct_dp_warmstart_plan(...)` checking `eff_dl` strictly inside `accept_deadline` after DP return

- [ ] **Step 1: Write failing Stage-1 unit tests in `tests/test_neural_lns.py`**

```python
def test_incremental_window_cos_exact_parity():
    # Test 5 window shapes ([0,5], [8,16], [14,19], [0,19], [5,5]) on discount=1.0 and discount=0.96:
    # mutate efforts/paths inside [t_a, t_b], run sync_window_b + fba_bsrr_window(..., sync_full_cache=False),
    # assert abs(eval_window_cos(inst, plan, t_a, t_b, ws) - evaluate_cos(inst, plan.paths, plan.efforts)) < 1e-12,
    # also test reject rollback + 3 sequential acceptances on overlapping windows!

def test_strict_warmstart_accept_deadline(monkeypatch):
    # Deterministic clock simulation via time.perf_counter monkeypatch:
    # wall_budget_s=2.0, dp_warmstart_frac=0.15 (dp_dl=0.30).
    # Advance simulated clock during DP pass to 0.31s -> assert warmstart rejects the 0.31s candidate
    # and falls back to initial plan recorded <= 0.30s; verify returned_dt, budget_overrun_s, cos_at_budget fields.
```

- [ ] **Step 2: Run Stage-1 tests to verify failure**

Run: `python -m pytest tests/test_neural_lns.py -v`
Expected: FAIL (`ImportError` / missing functions)

- [ ] **Step 3: Implement `_numba_kernels.py` incremental forward & COS evaluation + `sync_full_cache_from_window_njit`**

Write `eval_window_exact_cos_njit` (propagating `b[t]` strictly across `t_a..t_b`, returning `1 - dot(S[t_b]*b[t_b], q[t_b])` for `discount == 1.0` and `prefix_cos[t_a] + sum_{t=t_a}^{t_b} c_t <1-S_t, b_t> + dot(S[t_b]*b[t_b], c[t_b]-q[t_b])` for `discount < 1.0`) and `sync_full_cache_from_window_njit`. Also update `fba_bsrr_window_njit` so even when `sync_full_cache=False` and `modified_any`, it uses exact window COS re-anchoring if requested (zero delta accumulation drift) while keeping existing `sync_full_cache=True` bit-identical.

- [ ] **Step 4: Update `WallClockBudget`, `construct_dp_warmstart_plan`, and add `LNSWorkspace` / `eval_window_cos` in `dyna_search/solvers/absrr.py`**

Add `accept_deadline: Optional[float] = None` to `WallClockBudget.try_accept`, add `cos_at_budget` (updated strictly only when `now <= self.deadline`) and helper `finalize_timing() -> Dict[str, float]` (`cos_at_budget`, `last_accept_s`, `returned_s`, `budget_overrun_s`). In `construct_dp_warmstart_plan`, pass `accept_deadline=eff_dl` to every `budget.try_accept(...)` call and break cleanly when past `eff_dl`. Add `LNSWorkspace(inst, plan)` holding reusable `(T, N)` buffers, `eff_pad`, `prefix_cos`, `sync_prefix_cos()`, `backup()` / `restore()` snapshot helpers, and `retreat_window_q()` / `sync_accepted_window()`.

- [ ] **Step 5: Run existing `43` tests + Stage-1 tests**

Run: `python -m pytest -v`
Expected: `45 passed` (`43` existing + `2` new Stage-1 tests).

- [ ] **Step 6: Commit Stage 1**

```bash
git add dyna_search/solvers/_numba_kernels.py dyna_search/solvers/absrr.py tests/test_neural_lns.py
git commit -m "feat(lns): add Theorem-1 exact incremental window evaluation and strict warmstart deadlines"
```

---

### Task 2 (Stage 2a): Shared Acceptance Criterion, Candidate Windows & `Op0..Op3` Library

**Files:**
- Create: `dyna_search/solvers/lns_ops.py`
- Modify: `tests/test_neural_lns.py`

**Interfaces:**
- Consumes: `LNSWorkspace`, `eval_window_cos`, `dp_single_agent_pass`, `fba_bsrr_window`, `perturb_and_repair`, `_bounded_turn_reachable`, `check_trajectory_feasibility`
- Produces:
  - `OP_LOCAL_FBA = 0`, `OP_SINGLE_DP = 1`, `OP_COUPLED_PAIR = 2`, `OP_ESCAPE = 3`
  - `TEMP_TIERS = (0.25, 0.60, 1.25)` (`intensify`, `balanced`, `explore`)
  - `@dataclass CandidateWindow(kind: str, agent_a: int, agent_b: int, t_a: int, t_b: int, is_bridge: bool, tier: int, conflict_score: float, residual_gap: float)`
  - `@dataclass LNSAcceptanceCriterion(tol_max: float = 0.004, cos_init: float = 0.0)` with `should_accept(cand_cos, current_cos, best_cos, progress, allow_explore: bool) -> int` (`3`=new best, `2`=improves current, `1`=explore worse accepted, `0`=rejected)
  - `generate_candidate_windows(inst, plan, stats) -> Tuple[List[CandidateWindow], np.ndarray]` (single-agent `3K` candidates + up to 6 top-overlap pair candidates)
  - `valid_action_masks(inst, candidates, op_id) -> np.ndarray` (cleanly enforcing `K==1`, depot locks, `Op1 -> W2_FULL` non-aliased `K` targets, `Op3 -> singleton fleet token`)
  - `execute_lns_operator(inst, ws, current_plan, best_plan, pheromone, op_id, cand, temp_tier_idx, rng, budget, est_op_dt, continuous_effort=False) -> Tuple[Optional[PlanState], float, bool]`

- [ ] **Step 1: Write failing tests for Stage 2a in `tests/test_neural_lns.py`**

Add tests pinning:
1. `test_lns_op2_dual_strip_and_turn_feasibility`: tests `OP_COUPLED_PAIR` on both `W_pair_full` (`[0, T-1]`) and `W_pair_overlap_window` (with `max_turn_deg=55.0` and `depot_cell` set) across alternating orders `(k1->k2)` & `(k2->k1)`, verifying zero double-subtraction (by comparing final `neg_log_S` against `compute_survival_factors(inst, plan.paths, plan.efforts)` to `<1e-12`), `100%` trajectory/effort feasibility, and exact rollback upon rejection!
2. `test_lns_masking_k1_and_depot`: verifies valid masks on `K=1` (`Op2` masked out) and depot-locked `K=2` (`W2_FULL` / `W_pair_full` cleanly handled; `Op3` gets exact singleton mask; zero empty masks).

- [ ] **Step 2: Run tests to verify expected failure**

Run: `python -m pytest tests/test_neural_lns.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'dyna_search.solvers.lns_ops'`)

- [ ] **Step 3: Implement `dyna_search/solvers/lns_ops.py`**

Implement:
- `LNSAcceptanceCriterion` (supports `tol_max=0.0` pure hill-climbing or linear-decay threshold accepting shared across all 6 controllers).
- `generate_candidate_windows`: computes per-step agent FoV footprint coverage overlaps (`O(K*T*deg_V)`) and unharvested residual potential $\Phi_t$ around each step; picks `W0_HOTSPOT` anchored on worst residual-gap / highest-conflict window of length `clamp(T//3, 4, 12)`, `W1_TAIL` (`[max(1, T//2), T-1]`), `W2_FULL` (`[0, T-1]`), and top `<=6` overlapping agent pairs `(k1, k2)` with both `W_pair_overlap_window` and `W_pair_full`.
- `Op0`: fast multi-trial local perturbation (without neural edge bias!) + incremental `fba_bsrr_window(..., sync_full_cache=False)` + `eval_window_cos`.
- `Op1`: full-horizon `dp_single_agent_pass` (`rew_noise`/`bias` scaled smoothly for `temp_tier > 0`) + targeted FBA polish.
- `Op2`: simultaneous strip of **both** `k1` & `k2` + **explicit zeroing of BOTH `efforts[k1]` and `efforts[k2]`** -> working `S, b, q` sync -> randomized order `(k1, k2)` vs `(k2, k1)` -> `dp_single_agent_pass` (for `W_pair_full`) OR turn/depot-safe bridge rollout (for `W_pair_overlap_window`) -> synchronized joint `[k1, k2]` `fba_bsrr_window` repair -> feasibility + COS check -> full rollback on reject.
- `Op3`: fleet pheromone soft reset (`lam` by `temp_tier`) + `_sample_joint_neural_pheromone_plan(..., neural_logits=None)` + `1`-sweep alternating DP + FBA polish.
- Pre-execution budget guard: skips heavy ops when `budget.remaining()` is below `0.8 * max(est_op_dt, min_op_dt)` and falls back to cheap `Op0` (`W0_HOTSPOT`).

- [ ] **Step 4: Run tests to verify pass and commit**

Run: `python -m pytest tests/test_neural_lns.py -v`
Expected: PASS

```bash
git add dyna_search/solvers/lns_ops.py tests/test_neural_lns.py
git commit -m "feat(lns): implement Op0-Op3 incremental operators with exact Op2 dual-strip semantics"
```

---

### Task 3 (Stage 2b): Unified `solve_dyna_lns` Engine & Classical Non-Neural Controllers

**Files:**
- Create: `dyna_search/solvers/dyna_lns.py`
- Modify: `tests/test_neural_lns.py`

**Interfaces:**
- Consumes: `construct_dp_warmstart_plan`, `LNSWorkspace`, `LNSAcceptanceCriterion`, `generate_candidate_windows`, `execute_lns_operator`, `WallClockBudget`
- Produces:
  - `@dataclass ALNSConfig` (`seg_len=8, rho=0.2, scores=(10.0, 5.0, 1.0, 0.0), p_min=0.03, stag_escape_thresh=3`)
  - `AdaptiveALNSPolicy` & `HeuristicALNSPolicy` & `RandomLNSPolicy`
  - `solve_dyna_lns(inst, mode="adaptive_alns", controller=None, device=None, wall_budget_s=None, max_macro_steps=None, dp_warmstart_frac=0.15, tol_max=0.004, alns_cfg=None, seed=0, anytime_log=None, return_metrics=False) -> Tuple[PlanState, List[float], Dict[str, Any]]`

- [ ] **Step 1: Write failing Stage-2b tests in `tests/test_neural_lns.py`**

`test_adaptive_alns_ropke_pisinger_and_budget_stats`: verifies Ropke–Pisinger weight updates (`seg_len=8`, `rho=0.2`, `scores=(10,5,1,0)`, `p_min >= 0.03`, `Op3` capped near floor when `stag < 3`), shared `current_plan`/`best_plan` tracking, `Random-LNS`/`Heuristic-ALNS`/`Adaptive-ALNS` `100%` turn feasibility on `55°` DEM instances, and complete `metrics` dict (`cos_at_budget`, `last_accept_s`, `returned_s`, `budget_overrun_s`, `op_counts`).

- [ ] **Step 2: Run test to verify failure**

Run: `python -m pytest tests/test_neural_lns.py::test_adaptive_alns_ropke_pisinger_and_budget_stats -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `dyna_search/solvers/dyna_lns.py`**

Implement `AdaptiveALNSPolicy` (roulette-wheel weights over `op`, `tier`, `temp_tier`, updated every `seg_len=8` steps), `HeuristicALNSPolicy`, `RandomLNSPolicy`, and `solve_dyna_lns` with clean hooks ready for `neural_dynamic`, `neural_static`, and `mlp_ppo` controllers in Stage 4 (plus `enabled_ops` mask for `w/o Op1/Op2/Op3` ablations!).

- [ ] **Step 4: Run full pytest suite (`43+` tests) and commit**

Run: `python -m pytest -v`
Expected: all passing (`47 passed`).

```bash
git add dyna_search/solvers/dyna_lns.py tests/test_neural_lns.py
git commit -m "feat(lns): add Adaptive-ALNS (Ropke-Pisinger), Heuristic-ALNS, and Random-LNS solvers"
```

---

### Task 4 (Stage 3 Gate): Non-Neural LNS vs `Classical FAB-DP` Competitiveness Benchmark

**Files:**
- Create: `scripts/run_lns_benchmarks.py` (Stage-3 `--stage non_neural_gate` runner & aggregator)
- Run output: `runs/lns_branch/non_neural_gate.{json,md}` (and inspect timings!)

**Interfaces:**
- Consumes: `solve_dyna_lns`, `solve_fab_dp`, `REAL_DEM_GROUP_CONFIGS`, `build_real_dem_suite`, `evaluate_plan_under_true_los`, benchmark suites from `run_p1_experiments.py`

- [ ] **Step 1: Add `--stage non_neural_gate` to `scripts/run_lns_benchmarks.py`**

Evaluate `Classical FAB-DP`, `Random-LNS`, `Heuristic-ALNS`, `Adaptive-ALNS (tol=0.004)` and `Adaptive-ALNS (tol=0.0)` on:
- `P1_WallClock_Vortex25_2s` (`wall_budget_s=2.0`)
- `P1_WallClock_DEM25_2s` (`wall_budget_s=2.0`)
- `P1_WallClock_Smooth64_5s` (`wall_budget_s=5.0`)
- `Mapzen Real-A / Real-B / Real-C` (`wall_budget_s=2.0` & `4.0`, recording `cos_at_budget`, `returned_s`, `overrun_s`, `last_accept_s`, `op_counts`, `100%` feasibility)

- [ ] **Step 2: Run Stage 3 gate remotely on idle GPUs/CPUs, sync to `runs/lns_branch/`, and review!**

Analyze `Adaptive-ALNS` vs `FAB-DP` anytime & final equal-time COS:
- Lock `tol_max` (`0.004` vs `0.0`) based on clean empirical gate evidence.
- **Stop-&-Inspect Gate**: If `Adaptive-ALNS` clearly trails `FAB-DP` due to per-macro-step overhead inside `Op0..Op3`, profile & speed up `lns_ops.py` BEFORE writing/training neural controllers!

- [ ] **Step 3: Commit Stage 3 benchmark script & gate report**

```bash
git add scripts/run_lns_benchmarks.py runs/lns_branch/
git commit -m "chore(lns): add Stage-3 non-neural gate benchmarks vs FAB-DP"
```

---

### Task 5 (Stage 4a): Normalized Spatial Features & Candidate Descriptors (`lns_features.py`)

**Files:**
- Create: `dyna_search/models/lns_features.py`
- Modify: `tests/test_neural_lns.py`

**Interfaces:**
- Consumes: `SparseSearchInstance`, `PlanState`, `TimeStratifiedPheromone`, `CandidateWindow`, `StaticGraphFeatures`
- Produces:
  - `build_static_lns_cache(inst, num_epochs) -> List[StaticLNSGraphCache]` (computed once per solve!)
  - `extract_lns_graph_features(inst, plan, pheromone, static_cache) -> List[MacroStateFeatures]` (with normalized `q_g = log1p(q_g / mean)` + vectorized edge masks!)
  - `extract_candidate_vectors(inst, plan, pheromone, candidates, step_meta) -> Tuple[np.ndarray, np.ndarray, np.ndarray]` returning `u_cand (C, 16)`, `u_mlp_summary (C, 12)` (for `MLP-PPO` without GNN!), and `u_global (8,)`

- [ ] **Step 1: Write failing Stage-4a tests in `tests/test_neural_lns.py`**

`test_lns_features_q_normalization_and_scale`: verifies `extract_lns_graph_features` normalizes `q_g` identically across `discount=1.0` vs `discount=0.85` (zero unbounded raw `q` spike), zero NaNs, finite `u_cand`/`u_mlp_summary`/`u_global`, and identical outputs for `(16x16)` and `(64x64)` scale bounds.

- [ ] **Step 2: Run test to verify failure, implement `lns_features.py`, verify pass, and commit**

```bash
python -m pytest tests/test_neural_lns.py -v
git add dyna_search/models/lns_features.py tests/test_neural_lns.py
git commit -m "feat(lns): add cached static graph features, normalized q_g, and candidate descriptors"
```

---

### Task 6 (Stage 4b): `NeuralLNSController` & `MLPLNSController` Models (`lns_controller.py`)

**Files:**
- Create: `dyna_search/models/lns_controller.py`
- Modify: `tests/test_neural_lns.py`

**Interfaces:**
- Consumes: `SparseEdgeGatedLayer`, `MacroStateFeatures`, `CandidateWindow`, `u_cand`, `u_mlp_summary`, `u_global`
- Produces:
  - `NeuralLNSController(nn.Module)` with `encode_spatial(feats_list, device) -> List[torch.Tensor]` (cached when `Static` or dirty-skip!), and `act_and_value(H_list, inst, plan, candidates, u_cand, u_global, action_masks, deterministic=False, chosen_action=None) -> Dict[str, Any]` (`op, tgt_idx, temp_idx, log_prob, entropy, value, logits_dict`)
  - `MLPLNSController(nn.Module)` with identical `act_and_value(...)` contract (`H_list=None`, consuming `u_cand` + `u_mlp_summary` via identical self-attention + actor-critic heads)

- [ ] **Step 1: Write failing Stage-4b tests in `tests/test_neural_lns.py`**

`test_controller_equivariance_masking_and_gradients`:
1. Forward both `NeuralLNSController` and `MLPLNSController` on `K=1`, `K=3`, and `K=6` (`20x20` and `48x48`) instances using the same checkpoint.
2. Verify valid action sampling respects masks (`Op2` never sampled when `K=1`; `Op3` gets `tgt_log_prob == 0`).
3. Verify `.backward()` produces non-zero finite gradients on GNN spatial layers, attention weights, all 3 actor heads, and Critic head!

- [ ] **Step 2: Run test to verify failure, implement `lns_controller.py`, verify pass, and commit**

```bash
python -m pytest tests/test_neural_lns.py -v
git add dyna_search/models/lns_controller.py tests/test_neural_lns.py
git commit -m "feat(lns): implement NeuralLNSController (GNN+Attention+Actor-Critic) and MLPLNSController"
```

---

### Task 7 (Stage 4c): Wire Neural Modes into `dyna_lns.py` & Implement Bootstrapped PPO (`lns_ppo.py`)

**Files:**
- Modify: `dyna_search/solvers/dyna_lns.py` (enable `neural_dynamic`, `neural_static`, `mlp_ppo` + `on_chunk_callback` / resumable state for 16-step training rollouts!)
- Create: `dyna_search/training/lns_ppo.py`
- Modify: `tests/test_neural_lns.py`

**Interfaces:**
- Consumes: `solve_dyna_lns`, `NeuralLNSController`, `MLPLNSController`, `extract_lns_graph_features`
- Produces:
  - `LNSPPOConfig(lr=3e-4, lr_min=3e-5, clip_eps=0.15, ppo_epochs=4, rollout_chunk=16, batch_chunks=4, gamma_rl=1.0, gae_lambda=0.92, target_kl=0.02, vf_coef=0.5, entropy_coef=0.015, reward_mode="fixed_budget")`
  - `train_lns_ppo(controller, train_sampler, val_instances, cfg, device, ...) -> Tuple[nn.Module, List[Dict]]` supporting **16-step chunked GAE with Critic bootstrap** until true `wall_budget_train` termination, both `fixed_budget` and `efficiency` reward modes, curriculum across `n=16..36, K=2..5, Q=2..10, 2.5D DEM & max_turn_deg`, and equal-time validation early stopping vs `Adaptive-ALNS`.

- [ ] **Step 1: Write failing Stage-4c tests in `tests/test_neural_lns.py`**

`test_lns_ppo_chunk_bootstrapping_and_gradients`:
Runs a 2-chunk episode (`wall_budget_s` enough for >16 steps -> triggers chunk flush at `m=16` with `done=False` bootstrap `V(S_16)`, resumes exact same `current_plan`/`best_plan`/`pheromone`, ends at budget with `done=True` bootstrap `0.0`), verifies GAE math & PPO parameter updates on both `FixedBudget-PPO` and `Eff-PPO`, plus `neural_static` reuses `H_0` without calling `encode_spatial` for `m > 0`.

- [ ] **Step 2: Run test to verify failure, implement wiring in `dyna_lns.py` + `lns_ppo.py`, run full `pytest -v`, and commit**

Run: `python -m pytest -v`
Expected: ALL tests (`43` baseline + new `test_neural_lns.py` suite) PASS cleanly!

```bash
git add dyna_search/solvers/dyna_lns.py dyna_search/training/lns_ppo.py tests/test_neural_lns.py
git commit -m "feat(lns): add 16-step bootstrapped Semi-MDP PPO and static/dynamic/MLP controller modes"
```

---

### Task 8 (Stage 5): Full Multi-Seed Training, P1 Equal Wall-Clock, Mapzen Real-A/B/C & Complete Ablation Suite

**Files:**
- Modify: `scripts/run_lns_benchmarks.py` (add `--stage train`, `--stage eval_p1`, `--stage eval_real_dem`, `--stage eval_ablation`, `--stage aggregate`)

- [ ] **Step 1: Implement all evaluation & training stages in `scripts/run_lns_benchmarks.py`**

Ensure all tables compute Friedman chi2/p, Holm-adjusted paired Wilcoxon, `cos_at_budget`, `last_accept_s`, `returned_s`, `overrun_s`, `feasible_rate_pct`, `max_turn_deg`, Pair Dist & FoV overlap (`Real-A/B/C`), saving cleanly to `runs/lns_branch/`.

- [ ] **Step 2: Verify smoke run locally (`--episodes 4` + 1-instance equal-time eval) then run multi-GPU training & benchmarks on remote server (GPUs `0, 2, 3`, never GPU `1`)**
- [ ] **Step 3: Sync results back, run full local & remote `pytest -v`, inspect empirical results objectively, and commit `runs/lns_branch/` tables & checkpoints on `feat/neural-lns-controller`.**

---

## Self-Review Check (Completed Against Spec)
- Every Section 3 & 4 requirement (15% strict warmstart, incremental COS parity, `Op2` dual strip + both orders, shared `LNSAcceptanceCriterion`, Ropke–Pisinger `Adaptive-ALNS`, `MLP-PPO`, `Static-GNN H_0`, `Dynamic-GNN H_m`, `FixedBudget-PPO` vs `Eff-PPO`, 16-step Critic-bootstrapped rollouts, Stage-3 non-neural gate, `Real-A/B/C` 2s/4s + Flat-Terrain Planning) maps 1-to-1 to Tasks 1–8.
- Function & parameter names match across Tasks 1–7 (`LNSWorkspace`, `eval_window_cos`, `LNSAcceptanceCriterion`, `AdaptiveALNSPolicy`, `solve_dyna_lns`, `NeuralLNSController`, `MLPLNSController`, `LNSPPOConfig`, `train_lns_ppo`).
- No `TBD` placeholders or missing assertions; Stage 3 explicitly gates Stage 4+ neural work.
