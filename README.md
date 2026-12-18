# DyNA-Search (ADG-Search): Adjoint-Guided Dynamic Neural ACO for Large-Scale Multi-Agent Dynamic Target Search

Implementation of the C1 research framework targeting **IEEE TEVC / ESWA / IEEE T-ASE**.

## Key Components

- **$O(N)$ Sparse Environment, 2.5D DEM Occlusion & Kinematic Heading Continuity** (`dyna_search/env/instance.py`, `dyna_search/env/generators.py`, `dyna_search/env/real_dem.py`):
  CSR local Markov drift stencils ($\text{nnz}(M) \le 9N$) and sparse accessibility/visibility tables supporting 2D drifting target search, 2.5D uneven-terrain DEM 3D ray-cast LoS occlusion, Mapzen Skadi elevation patches on a nominal 30 m grid (`dyna_search/data/`), and optional per-step heading turn bounds (`max_turn_deg`).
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
│   ├── data/                    # Mapzen Skadi (nominal 30 m) 40x40 patches (.npz & manifest JSON)
│   ├── env/                     # SparseSearchInstance, generators, real_dem, exact adjoints
│   ├── models/                  # Spatiotemporal features & SparseEdgeGatedGNN
│   ├── solvers/                 # A-BSRR, Numba DP/FBA kernels, DyNA/NGASP, FAB baselines, HiGHS MILP
│   └── training/                # Stabilized Semi-MDP Clipped PPO & NGASP REINFORCE
├── scripts/
│   ├── build_real_dem_patches.py# Resample Skadi HGT tiles to nominal 30 m grids
│   ├── run_v4_journal.py        # Canonical multi-GPU MILP, Suite 1-5B & 8-variant ablation runner
│   ├── run_p1_experiments.py    # P1 critical suites (Equal Wall-Clock, Classical FAB, Random-Perturb, 4-Seed, Unseen OOD)
│   ├── run_real_dem_experiments.py # Real-DEM (Real-A/B/C) zero-shot eval, flat-terrain comparisons & visuals
│   └── render_trajectory_gifs.py# Smooth Catmull-Rom 64x64 / 100x100 3-way GIF/PNG renderer
├── tests/                       # Unit tests (adjoint theorems, MILP, Numba DP/FBA parity, PPO, ablations, feasibility, strict wall-clock, Real-DEM)
└── runs/
    ├── final_journal/           # Main experiments and ablations
    │   ├── dyna_best.pt         # Seed-0 best DP-warmstarted GNN checkpoint
    │   ├── ngasp.pt             # Recalibrated StaticNGASPNet baseline
    │   ├── ppo_logs.json        # Stabilized PPO trajectory log
    │   ├── worker_{0..3}.json   # Raw 4-GPU per-worker suite metrics
    │   ├── journal_summary.json # Merged raw per-instance scores, gaps & statistics
    │   ├── journal_tables.md    # Final Friedman + Holm-Wilcoxon markdown tables
    │   └── visuals_smooth/      # Final-frame PNGs for illustration
    ├── p1_journal/              # Complete P1 multi-seed, equal wall-clock, FAB & OOD results
    │   ├── seeds/seed_{0..3}/   # 4 independent PPO + NGASP checkpoints & logs (seeds 101, 202, 303, 404)
    │   ├── p1_worker_{0..3}.json# Raw P1 per-worker metrics, strict anytime logs & per-instance records
    │   ├── wallclock_per_instance.csv # Full per-instance strict-budget & anytime CSV (1,012 runs)
    │   ├── p1_summary.json      # Merged P1 training & evaluation statistics
    │   └── p1_tables.md         # Complete P1 markdown comparison tables & anytime curves
    └── real_dem/                # Mapzen DEM experiments (Real-A Canyon, Real-B Hills, Real-C Alpine)
        ├── real_dem_worker_Real-{A,B,C}.json # Per-group evaluation & counterfactual records
        ├── real_dem_per_instance.csv # Full per-instance CSV (1,350 runs)
        ├── real_dem_summary.json# Merged Real-DEM metrics, terrain comparisons & coordination statistics
        ├── real_dem_tables.md   # Complete Real-DEM markdown comparison & counterfactual tables
        └── visuals/             # Final-frame Real-DEM PNGs for illustration
```

## Real-DEM data and interpretation

The [manifest](dyna_search/data/real_dem_manifest.json) records the AWS URLs, SHA-256 digests of the compressed tiles, crop windows and coordinates. The tiles are [Mapzen Terrain Tiles, Skadi HGT](https://github.com/tilezen/joerd/blob/master/docs/use-service.md#skadi) from `elevation-tiles-prod/skadi`. Mapzen combines [multiple elevation sources](https://github.com/tilezen/joerd/blob/master/docs/data-sources.md). The specific upstream product for each crop is unverified. Mapzen credits the U.S. Geological Survey for the 3DEP (formerly NED), GMTED2010 and SRTM inputs. See [Mapzen’s attribution guidance](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) when reusing the data or maps.

Grand Canyon (N36W113), Blue Ridge (N35W083) and the Colorado Rockies (N39W106) contribute five fixed crops each. Bilinear resampling uses the tile midpoint latitude to approximate 30 m grid spacing on a 40 × 40 grid. The legacy name `real_dem_srtm_patches.npz` is retained for compatibility. To rebuild separately from the source tiles, run `python -m scripts.build_real_dem_patches --out-dir ../dyna_dem_check` and compare the manifest hashes and decompressed arrays. Evaluation uses the bundled arrays offline.

### What the comparison measures

Target priors, drift, aircraft motion and sensing are simulated. DyNA with flat-terrain planning uses zero elevations for planning but retains the same prior, terrain-dependent motion model, starting positions and turn limits. Both plans are scored with the DEM. Terrain changes ray visibility, field of view, slant range and detection weights together. Isolating ray occlusion would require a separate experiment that switches off only ray blocking while keeping the DEM geometry.

The [paired results](runs/real_dem/real_dem_tables.md) report net changes in positive-weight link counts and the share of flat-planned effort unsupported on the DEM. The fixed-path diagnostic reallocates effort for three sweeps. It supplies neither an optimal allocation nor a causal estimate of the effect of changing paths. Flat-plan timings include rescoring and reallocation. Use the P1 wall-clock tables for time-limited comparisons.

### How to report the results

The archived evaluation has **15 terrain crops** from three tiles, 45 crop–scenario pairs and 90 runs per method (two solver seeds per pair). The 1,350 CSV rows cover 15 methods. The [summary](runs/real_dem/real_dem_summary.json) stores crop means in `terrain_analysis.crop_means`, averaging seeds first and scenarios second. DEM-based DyNA exceeded flat-planned DyNA on 14 of 15 crop means (74 of 90 paired runs). Unguided A-BSRR exceeded DEM-based DyNA on 14 of 15 crop means. These observations support the usefulness of modeling terrain in this comparison. They do not establish a general advantage for neural guidance.

Within each group, the detailed method tables use 15 seed-averaged crop–scenario pairs. Holm adjustment covers the 14 one-sided comparisons against DyNA in that group. Shared crops limit independence, so treat the Friedman and Wilcoxon results as exploratory. The three PNGs illustrate crop 0 and scenario 0 with solver seed 101, outside the evaluation runs.

## Reproduce the paper tables

Run from the repository root. The aggregation commands rebuild the [main tables](runs/final_journal/journal_tables.md), [P1 tables](runs/p1_journal/p1_tables.md), [Real-DEM tables](runs/real_dem/real_dem_tables.md), summary JSON files, and per-instance timing/evaluation CSVs ([timing CSV](runs/p1_journal/wallclock_per_instance.csv), [Real-DEM CSV](runs/real_dem/real_dem_per_instance.csv)) from the worker JSON files and five PPO logs. They require no training or GPU evaluation.

```bash
python -m pytest -q
python -m scripts.run_v4_journal --stage aggregate --out-dir runs/final_journal
python -m scripts.run_p1_experiments --stage aggregate --out-dir runs/p1_journal
python -m scripts.run_real_dem_experiments --stage aggregate --out-dir runs/real_dem
```

## Rerun experiments

Both main/P1 and Real-DEM evaluation scripts load `dyna_best.pt` and `ngasp.pt`. Keep the main checkpoints and all four P1 seed directories in their original locations. The main and Real-DEM zero-shot evaluations use the seed 0 checkpoints. Each worker writes a different subset of suites, so run workers 0 through 3 (and `Real-A`, `Real-B`, `Real-C`) before aggregating a fresh evaluation. The example below uses a separate output directory and one visible GPU.

```bash
set -e
export CUDA_VISIBLE_DEVICES=0
out=$(mktemp -d)
echo "Evaluation directory: $out"
mkdir "$out/main" "$out/p1" "$out/real_dem"
cp runs/final_journal/{dyna_best.pt,ngasp.pt,ppo_logs.json} "$out/main/"
cp -R runs/p1_journal/seeds "$out/p1/"
for worker in 0 1 2 3; do
    python -u -m scripts.run_v4_journal --stage eval-worker --worker-id "$worker" --gpu 0 --out-dir "$out/main"
    python -u -m scripts.run_p1_experiments --stage eval-worker --worker-id "$worker" --gpu 0 --out-dir "$out/p1"
done
for group in Real-A Real-B Real-C; do
    python -u -m scripts.run_real_dem_experiments --stage eval-worker --group "$group" --gpu 0 --ckpt-dir runs/final_journal --out-dir "$out/real_dem"
done
python -m scripts.run_v4_journal --stage aggregate --out-dir "$out/main"
python -m scripts.run_p1_experiments --stage aggregate --out-dir "$out/p1"
python -m scripts.run_real_dem_experiments --stage aggregate --out-dir "$out/real_dem"
```

To train a fresh set of P1 models, run the following in a separate directory. The seed indices correspond to training seeds 101, 202, 303 and 404.

```bash
training=$(mktemp -d)
echo "Training directory: $training"
for seed in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_p1_experiments --stage train-seed --seed-idx "$seed" --gpu 0 --episodes 192 --ngasp-episodes 280 --out-dir "$training"
done
```

The tracked snapshot omits stdout logs, last-epoch `dyna_final.pt` files and presentation GIFs. Older synthetic and P1 outputs remain available at commit `afe5d2e`. To regenerate the synthetic animations, run `python -m scripts.render_trajectory_gifs`; to regenerate the Real-DEM animations and final frames, run `python -m scripts.run_real_dem_experiments --stage visuals --out-dir runs/real_dem --ckpt-dir runs/final_journal`. Each command also rewrites its corresponding PNGs. The 100×100 synthetic animation illustrates six agents, while Suite 3B evaluates eight.
