# DyNA-LNS Design Spec: Decoupled Neural Large Neighborhood Search Controller for Multi-Agent Dynamic Target Search

- **Branch**: `feat/neural-lns-controller` (branched from `main` @ `a4cca60`; `main` remains untouched and preserved)
- **Date**: 2026-12-18
- **Status**: Conditionally approved & revised (incorporating all 5 review revisions)

---

## 1. Context & Diagnosis

Empirical benchmarks on `main` (`Journal`, `P1`, and `Mapzen Real-A/B/C`) revealed three intertwined limitations in the original `DyNA-Search` design:

1. **Functional Redundancy with Exact Theorem-1 Adjoints**:
   `perturb_and_repair` already scores candidate transitions at every step $t$ via `score_fov_neighbors_njit` ($\eta_{\text{vis}}$) using exact live forward belief $b_t$, exact teammate-stripped backward adjoint $q_{-k}[t+1]$, teammate survival $\neg\log S_{t+1}$, and Corollary-1 discrete water-filling. Injecting epoch-collapsed ($G=4$) GNN per-edge logits (`gamma_neural=1.4`) into local edge sampling competes directly with step-exact $\eta_{\text{vis}}$—explaining why `DyNA-Search` achieves Holm-significant gains over `Unguided A-BSRR` on only 2/9 main suites (`Suite 3A`, `Suite 5B`) and trails `Unguided A-BSRR` on unseen `Real-A/B/C` terrains.
2. **PPO Late Collapse & Noise Amplification**:
   Because `dp_warmstart` + `FBA-BSRR` already solve >98% of local decisions, single-step ant rewards within a macro-step differ by $10^{-5}\text{–}10^{-4}$, which `(r - mean) / max(std, 1e-4)` amplifies into noisy $\pm 2.5$ advantages without a learned critic baseline `V(S)` or proper finite-horizon rollout truncation. Additionally, `features.py` leaves `q_g` unnormalized, `warmup_ep=48` resets `best_val_cos` right at the early peak while training continues unstopped to 192 episodes, and training only samples small `16–28` grids.
3. **47x–61x Compute Overhead vs `FAB-DP` on Large & 2.5D Terrains**:
   Serial Python ant rollouts clone dense `(T, N)` matrices and perform full `0..T-1` forward/backward cache recomputations twice per ant plus full `eff_pad` marshaling and per-macro-step Python graph diffusion loops.

---

## 2. Core Design Principle ("Clean Separation of Labor")

Switch from **per-edge path prior injection** to **Decoupled Hierarchical Neural Large Neighborhood Search (`DyNA-LNS`)**:

- **Mathematical Execution Layer (`Numba + Exact Adjoint + DP + FBA-BSRR`)** owns **all trajectory generation and local effort allocation**:
  - `score_fov_neighbors_njit`, Corollary-1 water-filling, `dp_single_agent_pass`, and strictly feasible `fba_bsrr_window` / `heading_valid_mask` run purely mathematically—zero GNN logits added inside local step sampling.
  - Preserves `Theorem 1`, `Corollary 1`, monotone `FBA-BSRR` local improvement, and `100%` kinematic feasibility (`max_turn_deg` and `depot_cell`).
- **Neural Orchestration Layer (`NeuralLNSController`)** owns **the global combinatorial decisions that analytic adjoints cannot compute**:
  1. **Which operator** to apply next (`Local Window-FBA`, `Single-Agent Adjoint-DP Jump`, `Coupled Pair Destroy-Rebuild`, `Escape-Perturb`),
  2. **Which agent(s) & temporal neighborhood segment** (`(k, window_tier)` or coupled `(k1, k2)`),
  3. **What exploration intensity** (`intensify`, `balanced`, `explore`) to inject at the current search state.

---

## 3. Acceptance Criteria vs. Research Hypotheses

We explicitly separate **software engineering acceptance criteria** (required before progressing between stages) from **empirical research hypotheses** (tested objectively, allowing honest negative results):

### Engineering Acceptance Criteria (Must Pass)
1. Exact incremental window COS matches full recomputation within `< 1e-12` for both `discount == 1.0` and `discount < 1.0`, verified across single acceptance, rejection rollback, and repeated sequential acceptances.
2. Strict warmstart (`<= 15%`) and equal wall-clock cutoff enforcement (`stage_deadline` / `wall_budget_s`), logging `cos_at_budget`, `last_accept_s`, `returned_s`, and `budget_overrun_s = max(0.0, returned_s - wall_budget_s)`.
3. Zero double-subtraction inside `Op2` coupled-pair destruction/rebuilding; random alternating `(k1 -> k2)` and `(k2 -> k1)` orders verified 100% feasible (`max_turn_deg`, `depot_cell`).
4. Existing `43` unit tests pass alongside new `test_neural_lns.py` checks.

### Empirical Research Hypotheses (Falsifiable Experiments)
- **H1 (Learned vs Classical Adaptive Control)**: Does `Dynamic-GNN-PPO` beat `Random-LNS`, `Heuristic-ALNS`, and Ropke–Pisinger `Adaptive-ALNS` under matched equal wall-clock budgets?
- **H2 (GNN Topology vs Plain Feature Network)**: Does `Dynamic-GNN-PPO` outperform an identically trained `MLP-PPO` controller using only trajectory/scalar candidate descriptors (`u_c`) without GNN cell/edge message passing?
- **H3 (Dynamic Graph Refresh Value)**: Does `Dynamic-GNN-PPO (H_m)` outperform `Static-GNN-PPO (H_0)`?
- **H4 (Competitiveness vs `FAB-DP` & Reward Choice)**: Are shared LNS operators + `DyNA-LNS` competitive against `Classical FAB-DP` across `Vortex25 (2s)`, `DEM25 (2s)`, `Smooth64 (5s)`, and `Mapzen Real-A/B/C (2.0s / 4.0s)`, and does `FixedBudget-PPO` outperform `Eff-PPO` by avoiding short-myopic bias?

---

## 4. Revised Architectural & Experimental Contracts

### 4.1 Strict `<= 15%` Warmstart & Accounting (`dyna_search/solvers/absrr.py`, `dyna_lns.py`)
`construct_dp_warmstart_plan(..., max_sweeps=1, polish=False)` on `main` only checks `eff_dl` *before* launching `dp_single_agent_pass`, allowing a `0.31s` pass to be accepted past a `0.30s` limit (`dp_deadline`). We fix this cleanly:
- Add optional `accept_deadline: Optional[float] = None` to `WallClockBudget.try_accept(...)` (or check `time.perf_counter() <= eff_dl` strictly after `dp_single_agent_pass` returns before committing `cand` to warmstart `best`).
- When `wall_budget_s` is set, time the entire solve (initial plan, 1-sweep DP warmstart capped at `0.15 * wall_budget_s`, feature extraction, GNN inference, LNS operators, feasibility checks, and cache updates) from one `t_start`.
- Before dispatching high-cost operators (`Op1`, `Op2`, `Op3`), check remaining budget against an exponential/min per-op runtime estimate (or mask in policy / fallback to fast `Op0`) to prevent severe budget overrun from non-preemptive Numba kernels.
- Track and export both **strict deadline-cut `cos_at_budget`** (anytime score recorded strictly at `elapsed <= wall_budget_s`), `last_accept_s`, `returned_s`, and `budget_overrun_s`.

### 4.2 Exact Incremental Window COS & `Op2` Coupled-Pair Cache Semantics (`dyna_search/solvers/_numba_kernels.py`, `lns_ops.py`)
- **Incremental COS Identity**:
  For any operator modifying only `[t_a, t_b]`, `b[0..t_a]` and `q[t_b..T-1]` are invariant. Syncing `b` forward strictly across `[t_a..t_b]` yields exact global COS:
  - `discount == 1.0`: `1.0 - np.dot(S[t_b] * b[t_b], q[t_b])`
  - `discount < 1.0`: `prefix_cos[t_a] + sum_{t=t_a}^{t_b} c_t <1 - S_t, b_t> + np.dot(S[t_b] * b[t_b], c[t_b] - q[t_b])`
  - **Cache Consistency Rule**: Before running `fba_bsrr_window(..., sync_full_cache=False)` inside `[t_a, t_b]`, ensure `q[t_a..t_b]` and `b[t_a..t_b]` match the candidate's stripped/modified `S[t_a..t_b]`! Upon accepting any modified plan into `current_plan`/`best_plan`, execute full `b[t_b..T-1]` forward and `q[t_a..0]` backward synchronization (`sync_window_to_full_cache`) so subsequent windows always read exact synced `b, q, prefix_cos`.
- **Exact `Op2` (`Coupled-Pair Destroy & Rebuild`) Contract** (avoiding `dp_single_agent_pass` double-subtraction):
  1. Clone/work inside `ws` (`LNSWorkspace`) on `(k1, k2)` over `W_pair_full` (`[0, T-1]`) or `W_pair_overlap_window` (`[t_a, t_b]`):
     - For **`W_pair_full`**:
       1. Strip **both** `k1` and `k2` survival contributions from `neg_log_S` AND **zero out both `efforts[k1]` and `efforts[k2]` completely** in the working `PlanState` so subsequent `dp_single_agent_pass` calls never double-subtract prior efforts (`absrr.py:1586-1594`).
       2. Recompute working `S`, `b`, `q` for `W_pair_full`.
       3. Randomly pick reconstruction order `(first, second)` $\in \{(k_1, k_2), (k_2, k_1)\}$ (with 50/50 or step-alternating balance to eliminate agent-index bias).
       4. Rebuild `first` via `dp_single_agent_pass` (updating `paths[first]`, `efforts[first]`, `S`, `b`, `q`).
       5. Rebuild `second` via `dp_single_agent_pass` conditioned on `first`'s newly committed path and effort.
     - For **`W_pair_overlap_window`** (`t_a > 0` or `t_b < T-1`, also depot-safe):
       1. Strip `k1` and `k2` within `(t_a, last_sample_step]` and **zero `efforts[k1][t_a+1..last_sample_step]` and `efforts[k2][t_a+1..last_sample_step]`**, retreating `q` across `[q_start..t_a+1]` to obtain pure teammate-excluding `q_{-{k1,k2}}`.
       2. Run sequential depot/turn-feasible bridge rollouts (`first` then `second`, randomly ordered `(k1, k2)` / `(k2, k1)`) using generalized `_bounded_turn_reachable` / `dist_to_end` and exact live `b`, `q`, `eta_vis`, placing optimal Corollary-1 efforts along the bridge.
  2. Synchronize `b[t_a..t_b]` and `q[t_b..t_a]` on candidate `S` BEFORE calling joint `[k1, k2]` `fba_bsrr_window(..., sync_full_cache=False)`.
  3. Validate `check_trajectory_feasibility`, effort budgets, and exact COS; perform complete rollback to `work_backup` if rejected by the acceptance criterion.

### 4.3 Shared Acceptance Criterion & Explicit `Adaptive-ALNS` Specification (`dyna_search/solvers/dyna_lns.py`)
All 6 controllers (`Random-LNS`, `Heuristic-ALNS`, `Adaptive-ALNS`, `MLP-PPO`, `Static-GNN-PPO`, `Dynamic-GNN-PPO`) share the **identical candidate generator, `Op0..Op3` executor, feasibility check, and two-state acceptance criterion**:
- Maintain both **`current_plan`** (search trajectory anchor, allowing controlled bounded non-improving transitions for diversification) and **`best_plan`** (strictly monotonic best feasible plan ever found).
- **Unified Acceptance Rule (`LNSAcceptanceCriterion`, Record-to-Record / Threshold Accepting)**:
  - Accept into `current_plan` if:
    - `cand.cos > current_plan.cos + 1e-12` (strict improvement over current or best), OR
    - **Controlled exploration**: `temp_tier >= balanced` AND `cand.cos >= best_plan.cos - tol(progress)` where linear threshold slack `tol(progress) = tol_max * (1 - progress)` (`tol_max ≈ 0.004 * (1 - cos_0)` or tuned on validation, decaying to `0` at budget end). Note: if we alternatively evaluate strict hill-climbing (`tol_max = 0.0`) vs Record-to-Record on Stage 3 validation, the exact choice is shared identically by all 6 controllers and explicitly documented!
  - `best_plan` updates strictly whenever `cand.cos > best_plan.cos + 1e-12` (subject to `budget.try_accept`).
- **`Adaptive-ALNS` (Ropke–Pisinger 2006 Roulette-Wheel) Parameterization**:
  - Operators `Op0, Op1, Op2` (plus stagnation-gated `Op3`) start with equal weights $w_i = 1.0$.
  - Segment length $N_{\text{seg}} = 8$ macro-steps (`5–10` range); reaction factor $\rho_{\text{alns}} = 0.2$; outcome scores $\sigma_1 = 10$ (new global best), $\sigma_2 = 5$ (improves `current_plan`), $\sigma_3 = 1$ (accepted worse solution), $\sigma_4 = 0$ (rejected), optionally normalized by operator step frequency inside the segment; minimum selection probability floor $p_{\min} = 0.03$. `Op3` weight activates cleanly when `stag_cnt >= 3` (capped at floor `0.03` otherwise). Window tiers & exploration tiers follow matching Ropke–Pisinger roulette weights.
- **6-Controller Experimental Ladder (Answering R1/R2/R3)**:
  1. **`Random-LNS`**: uniform random valid `(op, target, temp_tier)` (`Op3` gated to `0.03` outside stagnation or equal ablation).
  2. **`Heuristic-ALNS`**: fixed non-adaptive domain priors (`[0.55 Op0, 0.25 Op1, 0.17 Op2, 0.03 Op3]`, rising `Op3` on stagnation).
  3. **`Adaptive-ALNS`**: Ropke–Pisinger adaptive roulette-wheel ALNS.
  4. **`MLP-PPO`**: identical PPO training, `V(S_m)`, candidate vectors `u_c` + direct trajectory summary stats (mean/max segment `phi`, `q`, `b`, `neg_log_S` **without GNN message passing**), self-attention/MLP actor-critic. Isolates **GNN necessity** vs plain RL over scalar features!
  5. **`Static-GNN-PPO (H_0)`**: evaluates GNN cell encoder **once** at `m=0` to freeze spatial cell embeddings `H_0`; `m > 0` pools candidate trajectories over frozen `H_0` + live `u_c`.
  6. **`Dynamic-GNN-PPO (H_m, DyNA-LNS)`**: full closed-loop spatiotemporal GNN re-encoding whenever `current_plan` / `incumbent` updates.

### 4.4 PPO Reward Revision & 16-Step Bootstrapped Rollouts (`dyna_search/training/lns_ppo.py`)
- **Primary Objective: `FixedBudget-PPO`** ($\gamma_{\text{rl}} = 1.0$, finite-horizon within fixed training wall budget `wall_budget_train(n, K, T)`):
  $$r_m = \frac{\mathrm{COS}_{m+1}^{\text{best}} - \mathrm{COS}_m^{\text{best}}}{\max(1 - \mathrm{COS}_0, 10^{-3})}$$
  Notice $\sum_{m=0}^{M-1} r_m = (\mathrm{COS}_{\text{final}}^{\text{best}} - \mathrm{COS}_0) / \max(1 - \mathrm{COS}_0, 10^{-3})$ exactly—with **zero** action-dependent matched-time baseline subtraction inside $r_m$ (avoiding Tucker et al., ICML 2018 bias!).
- **Ablation Objective: `Eff-PPO`**:
  $$r_m^{\text{eff}} = \text{scale}_{\text{eff}} \cdot \frac{\mathrm{COS}_{m+1}^{\text{best}} - \mathrm{COS}_m^{\text{best}}}{\Delta t_m + 0.01}$$
  retained purely as a controlled ablation to verify whether per-second shaping hurts higher-latency `Op1/Op2` selection.
- **16-Step Chunked Rollout with Critic Value Bootstrapping**:
  - Each training episode runs for the **full scaled wall-clock budget `wall_budget_train(n, K, T)`** (matching inference dynamics from warmstart through late stagnation).
  - Every `16` macro-steps (`rollout_chunk = 16`), if the wall-clock budget has NOT expired, evaluate Critic `V(S_{16})` to compute GAE ($\gamma_{\text{rl}} = 1.0$ for `FixedBudget-PPO`, $\lambda_{\text{gae}} = 0.92$) with `done=False` bootstrap, yield the chunk into the PPO update buffer, and **resume the exact same search state `(current_plan, best_plan, pheromone, rem_budget)`** into the next chunk until true budget expiration (`done=True`, bootstrap `0.0`).
- **Validation & Early Stopping**: Independent held-out validation checks `mean(COS_controller - COS_adaptive_alns)` at equal fixed budgets (`2s`) cleanly without artificial `warmup_ep=48` resets; early stopping + best checkpoint selection prevents post-peak collapse.

---

## 5. Phased Development & Validation Plan

Implementation executes strictly in this 5-stage sequence on `feat/neural-lns-controller`:
1. **Stage 1**: Incremental window COS evaluation, `LNSWorkspace`, strict `<= 15%` warmstart enforcement & wall-clock timing counters, exact `<1e-12` parity tests.
2. **Stage 2**: `Op0..Op3` (with clean `Op2` dual-strip & symmetric ordering), unified `LNSAcceptanceCriterion`, `Random-LNS`, `Heuristic-ALNS`, and `Adaptive-ALNS`.
3. **Stage 3 (Non-Neural Gate)**: Benchmark non-neural LNS (`Adaptive-ALNS`, `Heuristic-ALNS`, `Random-LNS`) vs `Classical FAB-DP` on `Vortex25 (2s)`, `DEM25 (2s)`, `Smooth64 (5s)`, and `Mapzen Real-A/B/C (2s/4s)` BEFORE building/training neural controllers. Tune/optimize operator efficiency if base operators lag `FAB-DP`.
4. **Stage 4**: Normalized `lns_features.py`, `MLP-PPO`, `Static-GNN-PPO (H_0)`, `Dynamic-GNN-PPO (H_m)`, 16-step bootstrapped `lns_ppo.py` (`FixedBudget-PPO` + `Eff-PPO`), and full `43+` unit tests (`pytest`).
5. **Stage 5**: Multi-seed (`4` seeds) training, strict equal-time `P1` & `Mapzen Real-A/B/C` (`2.0s` & `4.0s`), `100x100` zero-shot scale transfer, and complete 6-controller + operator ablation tables under `runs/lns_branch/`.
