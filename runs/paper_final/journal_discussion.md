# Objective Assessment, Limitations & Journal Positioning (`feat/neural-lns-controller`)

## 1. Evidence-Backed Core Contributions

1. **Exact Sparse Forward-Backward Adjoint Sensitivity & Incremental Window Evaluation**: Machine-precision exactness (`0` to `2.89e-15`), `5.64×–11.77×` pure evaluation speedup, `1.65×–2.97×` end-to-end `Op0` speedup, and `5/5` Holm-significant equal-wall-clock wins (`0/1/81` vs non-incremental).

2. **Adjoint-Guided Multi-Neighborhood Search**: Removing backward adjoint guidance `q_t` drops COS by `103–547 bp` (`0/0/82`, `5/5` Holm-significant); restricting to `Single-DP Only` drops COS by `30–163 bp` (`4/5` Holm-significant). In the single-batch 12-suite benchmark (Table 1 & Table 4), all LNS variants beat `Classical FAB-DP` on `10–11/12` suites by mean and `6–10/12` Holm-significantly at instance level (`Heuristic-ALNS` `10/12`, `Random-LNS` `8/12`, `Adaptive-ALNS` `7/12`, `Frozen DyNA-LNS (UU)` `6/12`), while beating all external baselines (`CMV`, `DACS`, `NGASP`, `FAB-Pointwise`) `12/12` Holm-significantly.

3. **Turn-Constrained Multi-Agent Kinematics, MILP Near-Optimality & Real-DEM Evaluation**: `100.0%` trajectory & effort feasibility across all 12 unified suites, `0.00%` gap on `Table 1A` (`15/15` proven optimal) and `0.03%` mean gap on `Table 1B` (`13/15` proven optimal) for `Frozen DyNA-LNS (UU)`, and consistent same-batch DEM-aware vs flat-blind occlusion gains (`Real-A`: `20.1–21.7%` wasted effort, `+282.7 to +335.5 bp` vs raw; `Real-C`: `10.0–11.3%` wasted effort, `+125.7 to +176.3 bp` vs raw; `Real-B`: `5.4–5.6%` wasted effort, `+21.9 to +96.2 bp` vs raw).


## 2. Claims That Must Remain Strictly Qualified (Honest Boundaries)

- **Adaptive Operator/Target Bandits, Heuristics & PPO/GNN Controllers**: Stage-1 2×2 ablation (`UU/AU/UA/AA`, `R=3`, CRN) finds no statistically significant equal-time advantage for adaptive operator weighting, conflict-weighted targeting, or temperature adaptation over zero-hyperparameter `UU` (and fixed-step weighted targeting trends slightly negative). In Stage 3, although `Heuristic-ALNS (No-Op3)` achieves slightly more Holm wins vs `FAB-DP` (`10/12` vs `6/12` for `UU`), **no LNS variant (`Random-LNS`, `Heuristic-ALNS`, `Adaptive-ALNS`) or Hybrid neural controller (`MLP`, `Static-GNN`, `Dynamic-GNN`) achieves a single Holm-significant win over `Frozen DyNA-LNS (UU)` or `Random-LNS (No-Op3)` (`0/12`)**; in fact, `Hybrid-Spec-GNN` loses `1/12` Holm-significantly to `UU` (`Real-B_2s`: `-54.7 bp`, `Holm-p=0.0336`). Thus, the gains originate from the shared adjoint-guided multi-neighborhood + incremental evaluation engine, not the outer adaptive or neural policy.

- **Coupled-Pair Operator (`Op2`)**: Substantially beneficial on tightly coupled suites (`Vortex25 -52.4 bp`, `DEM25 -30.8 bp`, `Real-A -23.1 bp`), yet neutral on sparse/tightly constrained `Smooth64` (`+4.9 bp`) and `Real-C` (`-1.0 bp`). Report strictly as a scene-dependent coupling mechanism.

- **Large-Scale `100×100` (`K=8, 8s`) & Legacy `DyNA-Search` Heavy Warmstart**: All LNS variants (`UU`, `Random-LNS`, `Heuristic-ALNS`, `Adaptive-ALNS`, `Hybrid-Spec-*`) lose Holm-significantly to `Classical FAB-DP` on `ZeroShot_100x100_8s` (`-81.1` to `-126.0 bp`), where multi-sweep DP warmstart (`dp_warmstart_frac=0.58`) scales more efficiently under tight per-step time budgets. Notably, legacy `DyNA-Search` ranks #1 on `ZeroShot_100x100_8s` (`0.26216`, `+10.2 bp` vs `FAB-DP`, `Holm-p=0.0273`) and `Vortex25_Fresh_2s` (`0.61722`, `+77.1 bp` vs `FAB-DP`, `Holm-p=9.54e-5`), but loses Holm-significantly to `UU` on `6/12` suites (`Real-A/B/C`, `Vortex25_2s`, `-52` to `-149 bp`) and incurs large non-preemptive tail overruns (`p95=556 ms`, `max=721 ms`; `Static-Prior` `p95=1017 ms`, `max=1656 ms`).

- **Real-DEM Statistical Power & Simulation Scope**: Each Mapzen group uses 5 crops from a single HGT tile (`n=5` crops -> minimum exact two-sided Wilcoxon `p=0.0625`, so `0/6` Real-DEM crop-level tests reach `<0.05`; spatial correlation remains). Target priors, Markov drift, sensing weights, and UAV kinematics are simulated.

- **Non-Preemptive Return Times**: Equal-time COS strictly scores the last accepted feasible plan before `wall_budget_s`; actual return times carry non-preemptive Numba tail overruns reported explicitly in Table 5 (`LNS` variants: median `5.0–5.3 ms`, `p95=32.9–40.7 ms`, `max=181.9–331.2 ms`; `FAB-DP`: `p95=84.6 ms`, `max=323.2 ms`).

- **Non-Independent Suite Tally**: The 12 suites include repeated Real-DEM tiles at 2s/4s and both original and fresh synthetic suites; they are not 12 independent geographic regions.


## 3. Target Journal Recommendation

- **Primary Fit (`ESWA` / `ASOC` / `EAAI`)**: Strong fit for exact adjoint sensitivity + incremental window evaluation + turn-constrained multi-neighborhood optimization + real-DEM counterfactual + rigorous negative-result study of adaptive bandits and neural LNS controllers.

- **Secondary Fit (`SWEVO` / `IEEE T-ASE`)**: Feasible after emphasizing search-operator mechanics and adding multiple independent geographic DEM tiles if reviewers require broader geospatial generalization.

- **`IEEE TEVC`**: Higher risk without either closing the `100×100` gap against `FAB-DP`/`DyNA-Search` (e.g., coarse/hierarchical screening, paused Plan B) or demonstrating a clear learning-based advantage.

