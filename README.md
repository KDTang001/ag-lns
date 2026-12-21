# DyNA-LNS: Adjoint-Guided Large Neighborhood Search for Cooperative Detection of a Moving Target

DyNA-LNS plans where a team of UAVs should fly and how they should divide sensing effort to find a moving target. Its central operation is to **score a local trajectory change against the entire mission** by propagating target probabilities only through the modified time window. The paper’s reference configuration uses uniform neighborhood selection and runs on a CPU without a trained model.

[Run a small example](#installation-and-reproduction) · [Browse the benchmark tables](runs/paper_final/paper_tables.md) · [Read the manuscript draft](paper_eswa/main.pdf)

## Problem formulation

A target moves on a grid according to a sparse Markov transition model. At each step, every UAV chooses a reachable cell and allocates a limited sensing budget across visible ground cells. A flight plan can also impose a maximum heading change and a required destination.

An observation with a high immediate detection probability can add little to the mission if another UAV is likely to detect the same target later. DyNA-LNS accounts for both overlapping observations and future opportunities. For a horizon of $T$ steps, the objective is

$$
J = \sum_{t=0}^{T-1} \gamma^t \sum_r b_t(r)\,[1-S_t(r)].
$$

Here $b_t(r)$ is the joint probability that the target is in cell $r$ and has escaped detection before step $t$. The factor $S_t(r)$ is the probability that all UAVs miss it at step $t$ given its location. With $\gamma=1$, $J$ is the probability of detection by the end of the mission. Smaller discount factors reward earlier detection.

[Target dynamics](dyna_search/env/generators.py) · [Motion and sensing constraints](dyna_search/env/instance.py) · [Feasibility checks](dyna_search/solvers/feasibility.py)

## Proposed method

![DyNA-LNS search loop, an example of trajectory repair on a terrain map, and the forward and backward computations for a modified time window](paper_eswa/figures/fig1_framework_mechanism.png)

1. **Initialize a feasible plan.** A greedy construction is followed by a budgeted dynamic programming warm start. A directed edge representation retains the incoming heading for turn checks.
2. **Choose a neighborhood.** The reference configuration samples uniformly from eligible operators and targets. It combines local window repair, single-agent dynamic programming and coupled two-agent updates.
3. **Repair trajectories and sensing effort.** A backward adjoint measures the value of detecting the target now relative to later opportunities. For a fixed agent, time, position and remaining plan, marginal-gain allocation solves the discrete effort problem and water-filling solves its continuous counterpart.
4. **Evaluate and retain improvements.** Synchronized forward beliefs and backward adjoints let the solver check each inner repair against the global objective. The reference experiments accept strict improvements and retain the best feasible plan found within the time budget.

[Solver](dyna_search/solvers/dyna_lns.py) · [Neighborhood operators](dyna_search/solvers/lns_ops.py) · [Adjoint and effort allocation](dyna_search/env/adjoint.py)

## Exact incremental evaluation

Consider a change confined to steps $[a,b]$ with $L=b-a+1$. The unchanged past fixes the entry belief $b_a$ and the accumulated reward $J_{<a}$. The unchanged future fixes the exit adjoint $q_b$. For the undiscounted objective, one forward sweep through the window gives

$$
J(\widetilde S)=1-\left\langle \widetilde S_b \odot \widetilde b_b,\ q_b\right\rangle .
$$

The inner product is the probability of surviving the window **and** escaping every later observation. The discounted calculation also includes the cached prefix reward and the rewards earned inside the window.

| Operation | Time | When it is needed |
| --- | --- | --- |
| Score a candidate window | $O(LNd_M)$ | $L-1$ sparse forward transitions, with no backward sweep |
| Refresh interior adjoints | $O(LNd_M)$ | Before further local repair when later decisions have changed |
| Synchronize the accepted plan | $O(TNd_M)$ | After accepting an incremental window update |

$N$ is the cell count and $d_M$ is the mean number of nonzero transitions per cell. These bounds cover the named operations. A full neighborhood call also includes candidate construction, state copying, repair and feasibility checks.

[Window evaluation](dyna_search/solvers/absrr.py) · [Sparse kernels](dyna_search/solvers/_numba_kernels.py) · [Equivalence tests](tests/test_neural_lns.py)

## Experimental results

The reference method is labeled **Frozen DyNA-LNS (UU)** in the results. UU denotes uniform operator and target selection. The suite comparisons use matched wall-clock limits.

| Comparison | Result |
| --- | --- |
| Isolated window scoring vs. full recomputation | **5.64–11.77×** faster across four scales, with maximum absolute objective discrepancy below $3\times10^{-15}$ |
| Complete local repair call (Op0) | **1.65–2.97×** faster with incremental evaluation |
| Uniform DyNA-LNS vs. sparse FAB-DP | Higher mean detection probability on **10 of 12** suites |
| Six synthetic suites vs. FAB-DP | Three Holm-significant wins and one significant loss on the $100\times100$ grid |
| Small instances with discrete effort and no turn limit | Mean gaps to certified optima of **0.00%** for one UAV and **0.09%** for two UAVs on the two $5\times5$ suites |

The six terrain suites reuse three regions at two time budgets. Each region contributes five crops. The primary paired analysis averages scenarios within each crop. With five pairs, the minimum exact two-sided Wilcoxon $p$-value is 0.0625. The terrain comparisons therefore support descriptive mean differences, with limited power for significance testing.

[Full results](runs/paper_final/paper_tables.md) · [Per-instance records](runs/paper_final/unified_per_instance.csv) · [Component ablations](runs/paper_final/stage1_2/core_ablation_report.md) · [Timing measurements](runs/paper_final/stage1_2/inc_microbench.json) · [MILP bounds](runs/paper_final/stage3/milp_verified_bounds.json)

## Installation and reproduction

Run the commands from the repository root. The example and checks below were tested with Python 3.13, NumPy 2.1, SciPy 1.15, Numba 0.61 and PyTorch 2.9 (CPU). The shared environment imports PyTorch even when the selector is uniform. A GPU and model checkpoints are optional for this workflow.

```bash
git clone https://github.com/KDTang001/dyna_search.git
cd dyna_search
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy numba torch matplotlib pytest
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` in place of the `source` command.

### Run a three-UAV example

Run this snippet in Python from the repository root. It uses a fixed number of search iterations for a quick check. The explicit settings select the paper's uniform policy. The solver's default policy is adaptive.

```python
from dyna_search.env.generators import generate_ma_ospv_instance
from dyna_search.solvers.dyna_lns import solve_dyna_lns
from dyna_search.solvers.feasibility import check_plan_feasibility

inst = generate_ma_ospv_instance(
    grid_h=12, grid_w=12, horizon=18, num_agents=3,
    heterogeneous=True, effort_budget=3, max_turn_deg=60.0,
    discount=1.0, seed=1033,
)
plan, history, info = solve_dyna_lns(
    inst, mode="factorized_alns",
    op_sel="uniform", tgt_sel="uniform", temp_sel="uniform",
    op3_mode="disable", tol_max=0.0, dp_warmstart_frac=0.15,
    max_macro_steps=18, seed=42,
)
assert check_plan_feasibility(inst, plan).feasible
print(f"Cumulative detection probability: {plan.cos:.6f}")
```

### Verify the scoring and repair routines

```bash
python -m pytest -q tests/test_neural_lns.py::test_incremental_window_cos_exact_parity
python -m pytest -q tests/test_neural_lns.py::test_incremental_vs_full_eval_exact_equivalence
python -m pytest -q tests/test_solvers.py::test_fba_bsrr_exact_cos_and_monotonicity
```

The checks cover discounted and undiscounted objectives, single-step and full-horizon windows, rollback, successive accepted updates and agreement with full recomputation.

### Rebuild results from the recorded runs

```bash
python -m scripts.build_journal_paper_assets --out_dir runs/reproduced
```

This reads [ablation and timing records](runs/paper_final/stage1_2), [evaluation records](runs/paper_final/stage3) and the [archived summary used for the MILP comparison](runs/final_journal/journal_summary.json). It writes Markdown, JSON, CSV and figures to `runs/reproduced/`. The bundled inputs support offline aggregation without retraining.

### Run fresh measurements

```bash
python -m scripts.run_journal_stage1_2 --stage inc_microbench --out_dir runs/reproduced/stage1_2
python -m scripts.run_journal_stage3_final --stage nonneural --method_idx 8 --reps 3 --out_dir runs/reproduced/stage3
```

The second command runs the uniform solver on the full suite matrix. Use `--method_idx 3` for FAB-DP or add `--smoke` for a smaller check. Keep fresh runs separate from the archived inputs. Compilation warm-up, hardware and system load affect timing and how many search iterations fit in a fixed budget.

The [paper/eswa branch](https://github.com/KDTang001/dyna_search/tree/paper/eswa) tracks manuscript work. The [earlier DyNA-Search documentation](https://github.com/KDTang001/dyna_search/blob/a4cca6095daa6553369929c74cda50b4b9cd9163/README.md) covers the neural ACO experiments and their reproduction commands.

## Optional learning-based controllers

The outer selector can use a learned policy while keeping the same analytical repair operators. The experiments compare an MLP, a graph encoder computed once at initialization and a graph encoder refreshed during search. These policies use semi-Markov PPO. Under matched time budgets, neither the adaptive selector nor the tested learned selectors showed a statistically significant gain over uniform selection in the primary comparisons.

[Controller models](dyna_search/models/lns_controller.py) · [PPO training](dyna_search/training/lns_ppo.py) · [Training script](scripts/run_lns_hybrid_train.py) · [Checkpoints and logs](runs/lns_branch/hybrid_specialist/checkpoints)

## Data sources and acknowledgements

The terrain experiments use [Mapzen Terrain Tiles, Skadi HGT](https://github.com/tilezen/joerd/blob/master/docs/use-service.md#skadi) from AWS Open Data. The [manifest](dyna_search/data/real_dem_manifest.json) records source URLs, checksums, crop coordinates and resampling details. Five crops each from the Grand Canyon, Blue Ridge and Colorado Rockies are sampled on $40\times40$ grids with nominal 30 m spacing.

Mapzen combines [multiple elevation sources](https://github.com/tilezen/joerd/blob/master/docs/data-sources.md), including USGS products. The [bundled archive](dyna_search/data/real_dem_srtm_patches.npz) retains a legacy filename. The upstream elevation product for each crop has not been verified. Please follow [Mapzen's attribution guidance](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) when reusing these data or maps.

The elevation data are real. Target motion, UAV trajectories and sensing are simulated. Both terrain-aware and flat-terrain plans are evaluated on the DEM. Their difference reflects the combined effects of elevation, field of view, slant range and line of sight. The hatched area in the framework figure marks cells visible only under the flat model.

To rebuild the terrain patches from source tiles in a separate directory, run `python -m scripts.build_real_dem_patches --out-dir ../dyna_dem_check`. This optional step requires network access.
