# DyNA-Search (ADG-Search): Adjoint-Guided Dynamic Neural ACO for Large-Scale Multi-Agent Dynamic Target Search

Implementation of the C1 research framework targeting **IEEE TEVC / ESWA / IEEE T-ASE**.

## Key Components

- **$O(N)$ Sparse Environment, 2.5D DEM Occlusion & Kinematic Heading Continuity** (`dyna_search/env/instance.py`, `dyna_search/env/generators.py`):
  CSR local Markov drift stencils ($\text{nnz}(M) \le 9N$) and sparse accessibility/visibility tables supporting 2D drifting target search, 2.5D uneven-terrain DEM 3D ray-cast LoS occlusion, and optional per-step heading turn bounds (`max_turn_deg`).
- **Exact Forward–Backward Adjoint Engine** (`dyna_search/env/adjoint.py`):
  - **Theorem 1**: Exact global horizon-$T$ single-step sensitivity $\Delta\text{COS}$ in $O(|V_k|)$.
  - **Corollary 1**: Horizon-$T$ optimal Adjoint-Weighted Water-Filling for discrete ($e \in \mathbb{Z}_{\ge 0}$) and continuous ($e \ge 0$) scan effort allocation.
- **Solvers & Baselines** (`dyna_search/solvers/`):
  - `absrr.py` & `_numba_kernels.py`: Stage-1 fast Numba Adjoint Horizon-DP (`dp_single_agent_pass`, `construct_dp_warmstart_plan`, precomputed visibility decay & active-frontier turn-constrained `solve_turn_dp_active_njit`), exact adjoint-cache-synchronized `perturb_and_repair`, FBA-BSRR strictly monotone local repair, time-stratified pheromones, linear-time line-graph remaining-horizon feasibility (`d_max`), DFS infeasible-candidate rollback, backward turn-reachable bridge planner (`_bounded_turn_reachable`), and Numba-compiled `max_turn_deg` feasibility checks; plus `solve_random_perturb_repair` & `solve_heuristic_perturb_repair`.
  - `feasibility.py`: Independent solver-agnostic trajectory & effort feasibility checker (`check_trajectory_feasibility`, `check_plan_feasibility`).
  - `dyna_solver.py`: Closed-loop neural-guided `solve_dyna_search` (with alternating biased-DP & coupled joint neural+pheromone escape under `dp_escape_every` and `wall_budget_s` anytime support) and recalibrated `solve_ngasp` (`NGASP (TEVC'26)`).
  - `baselines.py`: `PDG`, `CMV (ESWA'26)`, `Greedy-Vis`, `ACS`, `DACS`, `Classical FAB-Pointwise` (`solve_fab_pointwise`), and `Classical FAB-DP` (`solve_fab_dp`) — all supporting `max_turn_deg` and `wall_budget_s` anytime budgeting.
  - `exact_milp.py`: Tight McCormick HiGHS MILP solver for Table I exact optimality gaps.
- **Sparse Spatiotemporal GNN & Semi-MDP PPO** (`dyna_search/models/`, `dyna_search/training/ppo.py`):
  16-dim node / 8-dim edge features (`DynamicSearchGNN`), KL-anchored per-decision clipped PPO (`PPOConfig`, `kl_base_coef`, `entropy_coef`), and `StaticNGASPNet` REINFORCE trainer.

## Directory Layout

```text
dyna_search/
├── dyna_search/                 # Core Python package
│   ├── env/                     # SparseSearchInstance, generators, exact adjoints
│   ├── models/                  # Spatiotemporal features & SparseEdgeGatedGNN
│   ├── solvers/                 # A-BSRR, Numba DP/FBA kernels, DyNA/NGASP, FAB baselines, HiGHS MILP
│   └── training/                # Stabilized Semi-MDP Clipped PPO & NGASP REINFORCE
├── scripts/
│   ├── run_v4_journal.py        # Canonical multi-GPU MILP, Suite 1-5B & 8-variant ablation runner
│   ├── run_p1_experiments.py    # P1 critical suites (Equal Wall-Clock, Classical FAB, Random-Perturb, 4-Seed, Unseen OOD)
│   └── render_trajectory_gifs.py# Smooth Catmull-Rom 64x64 / 100x100 3-way GIF/PNG renderer
├── tests/                       # 37 unit tests (adjoint theorems, MILP, Numba DP/FBA parity, PPO, ablations, feasibility, strict wall-clock cutoff)
└── runs/
    ├── final_journal/           # Refreshed 4-GPU outputs synced with remote server
    │   ├── dyna_best.pt         # Seed-0 best DP-warmstarted GNN checkpoint
    │   ├── dyna_final.pt        # Final Seed-0 GNN checkpoint
    │   ├── ngasp.pt             # Recalibrated StaticNGASPNet baseline
    │   ├── ppo_logs.json        # Stabilized PPO trajectory log
    │   ├── worker_{0..3}.json   # Raw 4-GPU per-worker suite metrics
    │   ├── worker_{0..3}.log    # Worker stdout logs
    │   ├── journal_summary.json # Merged raw per-instance scores, gaps & statistics
    │   ├── journal_tables.md    # Final Friedman + Holm-Wilcoxon markdown tables
    │   └── visuals_smooth/      # 64x64 & 100x100 smooth-kinematic 3-way GIFs & PNGs
    └── p1_journal/              # Complete P1 multi-seed, equal wall-clock, FAB & OOD results
        ├── seeds/seed_{0..3}/   # 4 independent PPO + NGASP checkpoints & logs (seeds 101, 202, 303, 404)
        ├── p1_worker_{0..3}.json# Raw P1 per-worker metrics, strict anytime logs & per-instance records
        ├── wallclock_per_instance.csv # Full per-instance strict-budget & anytime CSV (1,012 runs)
        ├── p1_summary.json      # Merged P1 training & evaluation statistics
        └── p1_tables.md         # Complete P1 markdown comparison tables & anytime curves
```

## Quickstart & Reproduction

```bash
# 1. Run full verification suite (37 tests)
pytest -v

# 2. P1 Multi-seed training (run --seed-idx 0..3 across GPUs)
python -u scripts/run_p1_experiments.py --stage train-seed --seed-idx 0 --gpu 0 --episodes 192 --ngasp-episodes 280 --out-dir runs/p1_journal

# 3. P1 4-GPU evaluation (equal wall-clock, Classical FAB, Random-Perturb, OOD & multi-seed) + aggregate
python -u scripts/run_p1_experiments.py --stage eval-worker --worker-id 0 --gpu 0 --out-dir runs/p1_journal
python -u scripts/run_p1_experiments.py --stage aggregate --out-dir runs/p1_journal

# 4. Canonical journal suites (MILP, Suite 1-5B, 8-variant ablations) + aggregate
python -u scripts/run_v4_journal.py --stage eval-worker --worker-id 0 --gpu 0 --out-dir runs/final_journal
python -u scripts/run_v4_journal.py --stage aggregate --out-dir runs/final_journal

# 5. Render smooth large-scale trajectory GIFs & final-frame PNGs
python -u scripts/render_trajectory_gifs.py
```
