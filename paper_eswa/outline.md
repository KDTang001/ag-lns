# Pre-Submission Final Audit Report & *ESWA* Manuscript Blueprint

> [AG-LNS](https://github.com/KDTang001/ag-lns) uses `main` for the solver and `paper/eswa` for the manuscript.
> **Target Journal**: *Expert Systems with Applications* (`ESWA`, Elsevier) — Primary; `ASOC` / `EAAI` / `SWEVO` / `IEEE T-ASE` — Secondary  
> **Core Framing**: **Exact sparse forward-backward adjoint sensitivity, machine-precision incremental window evaluation, and turn-constrained multi-neighborhood optimization** for multi-agent moving-target search over 2.5D occluded terrain — paired with a rigorously controlled negative-result investigation of adaptive bandit and neural (MLP/GNN-PPO) outer controllers.  
> **Freeze Status**: Algorithm code and all main benchmark data (`Stage 1–3`) are frozen; only the small-scale `5×5` MILP certification (`verify_milp_bounds.py`, 58 s) and post-hoc statistical aggregation (`build_journal_paper_assets.py`, 14 s) were added to close all five audit items.

---

## Part I. Final Pre-Submission Audit Report (Items 1–5 Resolved)

### Audit Item (1): Table 6 MILP Statistical Parity — **RESOLVED (15/15 Proven Optimal on Both Tables)**
- **Issue**: Archived `final_journal` reported `Proven Gap` on `13/15` certified optimal instances in `Table 1B`, whereas Stage-3 `milp_supplement.json` computed gaps over all `15` instances against the `30 s` time-limited MILP incumbent (where instance `13` stopped at `0.220362`, causing negative gaps against heuristics).
- **Resolution**: Executed [`verify_milp_bounds.py`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/scripts/verify_milp_bounds.py) (`time_limit=180s`, `mip_rel_gap=1e-6`, 15 parallel remote workers, **58 s total**). Saved per-instance optima, dual upper bounds `UB_i`, statuses, and runtimes in [`milp_verified_bounds.json`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/stage3/milp_verified_bounds.json).
  - **`Table1A_MILP_5x5_K1_T5_Q2`**: **15/15 proven optimal** (`max |diff vs archived| = 0.0`, `mean OPT = mean UB = 0.194342`, `mean_t = 13.29 s`).
  - **`Table1B_MILP_5x5_K2_T4_Q1`**: **15/15 proven optimal** (`14/15` match archived to `< 1e-7`; instance `13` resolved from `0.220362` → **`0.222278`** in `30.6 s`; `mean OPT = mean UB = 0.205072`, `mean_t = 14.63 s`).
- **Unified Definitions Across All Methods (Archived & Stage-3)** in [`paper_tables.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/paper_tables.md#L339-L375):
  - `Proven Gap (%)` = mean of `100 * (OPT_i - x_i) / OPT_i` over certified optimal instances (`15/15`).
  - `Dual Gap (%)` = mean of `100 * (UB_i - x_i) / UB_i` over all `15` instances against HiGHS dual upper bounds `UB_i`.
  - **Key unified gaps (`Table 1A` / `Table 1B`)**: `Exact MILP (Verified 15/15)`: `0.00% / 0.00%`; `Exact MILP (arch. 30s)`: `0.00% / 0.06%`; `Unguided A-BSRR`: `0.00% / 0.01%`; `Adaptive-ALNS (Full)`: `0.00% / 0.03%`; `AG-LNS (UU)`: `0.00% / 0.09%`; `Static-Prior DyNA`: `0.00% / 0.31%`; `DACS`: `0.25% / 0.33%`; `NGASP (TEVC'26)`: `0.23% / 0.37%`; `Classical FAB-DP`: `0.00% / 0.61%`; `PDG`: `0.52% / 1.00%`; `CMV (ESWA'26)`: `11.41% / 16.24%`.

### Audit Item (2): External Baseline Significance Verification — **RESOLVED (`Table 4B` Added)**
- **Issue**: Earlier `paired_contrasts.csv` only used `Classical FAB-DP`, `Random-LNS (No-Op3)`, and `AG-LNS (UU)` as reference families, so claims against `CMV`, `DACS`, `NGASP`, and `FAB-Pointwise` were not directly backed by paired Holm-Wilcoxon tests.
- **Resolution**: Computed direct two-sided paired Wilcoxon + Holm (13 comparators per `(suite, unit, external_ref)` family) + 95% bootstrap CIs (`B=20,000`) + `d_z` + Cliff's `δ` for all 4 external baselines directly from existing Stage-3 per-instance data (zero large-scale reruns). Exported to [`paired_contrasts.csv`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/paired_contrasts.csv) and summarized in **`Table 4B`** ([`paper_tables.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/paper_tables.md#L305-L317)):
  - All **7 LNS variants** (`Adaptive-ALNS`, `Random-LNS`, `Heuristic-ALNS`, `AG-LNS (UU)`, `Hybrid-Spec-{MLP, Static, GNN}`):
    - **6 synthetic suites (`instance`-level)**: **`6/6` Holm-significant wins** against each of `CMV`, `DACS`, `NGASP`, and `FAB-Pointwise`.
    - **6 Real-DEM suites (`crop`-level, `n=5`, PRIMARY)**: **`5/0/0` W/T/L on every pairing (`max raw p = 0.0625`, `0/6` Holm `<0.05` solely because `n=5` imposes an exact two-sided Wilcoxon floor of `0.0625`)**.
    - **6 Real-DEM suites (`instance`-level, `n=15`, supplementary)**: **`6/6` Holm-significant wins** against each of the 4 external baselines.

### Audit Item (3): Adjoint Ablation `W/T/L`, `Single-DP Only` & `Op2` Qualification — **RESOLVED (Auto-Computed)**
- Programmatically audited [`core_ablation_summary.json`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/stage1_2/core_ablation_summary.json) (now auto-inserted in [`journal_discussion.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/journal_discussion.md) rather than hand-typed):

| Ablation Variant vs `Full AG-LNS (UU)` | Cumulative `W/T/L` (82 pairs) | `Holm < 0.05` | Per-Suite `Holm-p` (`Vortex25 / DEM25 / Smooth64 / Real-A / Real-C`) | Proper Claim Boundary |
| :--- | :---: | :---: | :---: | :--- |
| `w/o Adjoint Guidance` | **`1/0/81`** *(corrected from `0/0/82`)* | **`5/5`** | `2e-5 / 1.5e-4 / 3.91e-3 / 4.9e-4 / 4.9e-4` | Core essential pillar (`-547.3` to `-103.2 bp`) |
| `w/o Incremental Eval` | **`0/1/81`** | **`5/5`** | `2e-5 / 9.2e-4 / 3.91e-3 / 4.9e-4 / 4.9e-4` | Core essential pillar (`-12.8` to `-5.0 bp`; `5.64×–11.77×` eval speedup) |
| `Single-DP Only` | **`13/0/69`** | **`3/5`** *(corrected from `4/5`)* | `2e-5 / 1.93e-3 / 0.205 / 2.56e-3 / 0.192` | Core multi-neighborhood gain (`-162.8` to `-30.4 bp`) |
| `w/o Op0` (`Local-FBA`) | `20/0/62` | `3/5` | `1.31e-3 / 0.990 / 1.0 / 0.0452 / 5.8e-3` | Primary local-refinement operator |
| `with Op3` (`Escape`) | `25/0/57` | `1/5` *(worse)* | `0.777 / 0.990 / 1.0 / 2.56e-3 / 0.375` | Hurts short wall-clock budgets |
| `w/o Op1` (`Single-DP`) | `38/0/44` | `0/5` | `0.777 / 0.990 / 1.0 / 0.804 / 0.250` | Redundant marginally alongside `Op0+Op2` |
| **`w/o Op2` (`Coupled-Pair`)** | **`35/0/47`** | **`0/5`** | **`0.0515 / 0.194 / 1.0 / 0.606 / 0.762`** | **Do NOT overclaim standalone Holm significance; report strictly as an exploratory, scene-dependent dual-agent extension** |
| `Classical FAB-DP` | `17/0/65` | `4/5` | `0.0194 / 5.08e-3 / 1.0 / 0.0410 / 1.10e-3` | Strongest classical OR benchmark |

### Audit Item (4): `AG-LNS (UU)` vs `Random-LNS (No-Op3)` Equivalence — **RESOLVED**
- Verified directly in [`ag_lns.py`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/ag_lns/solvers/ag_lns.py#L209-L237) (`FactorizedALNSPolicy`) vs [`ag_lns.py`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/ag_lns/solvers/ag_lns.py#L283-L313) (`RandomLNSPolicy`): under `op3_mode="disable"` and `temp_sel="uniform"`, **both policies induce identical uniform marginal and joint sampling distributions** over valid operators `{Op0, Op1, Op2}`, valid candidate windows, and temperature tiers `{0, 1, 2}`. The sole difference is PRNG draw mechanics (`_cdf_pick` on `rng.random(3)` vs `rng.choice`/`rng.integers`).
- **Manuscript Positioning**: Explicitly state that `AG-LNS (UU)` is our single zero-hyperparameter canonical solver, and `Random-LNS (No-Op3)` is retained purely as an **implementation-consistency / CRN-parity control** — NOT presented as a separate algorithm or innovation.

### Audit Item (5): Real-DEM Crop-Level (`n=5`) as Primary Inference + Negative Results — **RESOLVED**
- Updated `Table 1.4–1.9`, `Table 1B`, `Table 4`, `Table 4B`, `fig2_paired_forest.{pdf,png}`, and `journal_discussion.md` so **crop-aggregated inference (`n=5` crops per tile, min exact two-sided Wilcoxon `p=0.0625`) is PRIMARY**, and instance-level (`n=15`, spatially correlated within 1 HGT tile) is labeled **supplementary**.
- **Retained Objective Limitations**:
  - `ZeroShot_100x100_8s`: All LNS variants lose Holm-significantly to `Classical FAB-DP` (`-81.1` to `-126.0 bp`).
  - **Adaptive Bandits & Neural (MLP/GNN-PPO) Outer Controllers**: `Stage-1` 2×2 ablation shows no significant equal-time main effect or interaction; `Stage-3` shows **`0/12` Holm-significant wins** over `UU` or `Random-LNS` for every adaptive, heuristic, and Hybrid neural controller on primary units (and `Hybrid-Spec-GNN` loses `-54.7 bp`, `Holm-p=0.0302` at supplementary instance level on `Real-B_2s`).

---

## Part II. Literature Review & Novelty Matrix (*ESWA* Positioning)

### Verified Reference Set (Checked Metadata / DOIs)
1. **Brown, S. S. (1980)**. Optimal Search for a Moving Target in Discrete Time and Space. *Operations Research*, 28(6), 1275–1289. DOI: `10.1287/opre.28.6.1275`.
2. **Washburn, A. R. (1983)**. Search for a Moving Target: The FAB Algorithm. *Operations Research*, 31(4), 739–751. DOI: `10.1287/opre.31.4.739`.
3. **Eagle, J. N. (1984)**. The Optimal Search for a Moving Target When the Search Path Is Constrained. *Operations Research*, 32(5), 1107–1115.
4. **Trummel, K. E., & Weisinger, J. R. (1986)**. Technical Note—The Complexity of the Optimal Searcher Path Problem. *Operations Research*, 34(2), 324–327. DOI: `10.1287/opre.34.2.324`.
5. **Eagle, J. N., & Yee, J. R. (1990)**. An Optimal Branch-and-Bound Procedure for the Constrained Path, Moving Target Search Problem. *Operations Research*, 38(1), 110–114.
6. **Ropke, S., & Pisinger, D. (2006)**. An Adaptive Large Neighborhood Search Heuristic for the Pickup and Delivery Problem with Time Windows. *Transportation Science*, 40(4), 455–472. DOI: `10.1287/trsc.1050.0135`.
7. **Holm, S. (1979)**. A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
8. **Demšar, J. (2006)**. Statistical Comparisons of Classifiers over Multiple Data Sets. *Journal of Machine Learning Research*, 7, 1–30.
9. **Raap, M., Preuß, M., & Meyer-Nieberg, S. (2019)**. Moving target search optimization – A literature review. *Computers & Operations Research*. *(Verify exact vol./pp./DOI from Crossref before submission.)*
10. **Hottung, A., & Tierney, K. (2020)**. Neural Large Neighborhood Search for the Capacitated Vehicle Routing Problem. *ECAI 2020*. *(Verify proceedings pp./DOI before submission.)*
11. **Wen, H., Wang, S., Luo, X., Liang, X., Shi, Y., Liang, X., & Yang, L. (2026)**. Cooperative mission planning for heterogeneous unmanned swarms based on probabilistic field evolution in maritime search and rescue. *Expert Systems with Applications*, 325, 132699. DOI: `10.1016/j.eswa.2026.132699`. *(Benchmark: `CMV`)*
12. **Gao, Y., Chen, H., Yang, Q., Yang, K., Yang, Z., Li, J., & Wang, R. (2026)**. Neural-Guided Ant Colony Optimization for Dynamic Target Search Planning in Maritime Search and Rescue. *IEEE Transactions on Evolutionary Computation*. DOI: `10.1109/TEVC.2026.3762172`. *(Benchmark: `NGASP`)*
13. **Tran, D. T., Vu, V. K., & Ma, Y. (2026)**. Beyond Static Priors: Dynamic Neural Guidance for Large-Scale Ant Colony Optimization. *ACM SIGKDD (KDD 2026)*. *(DyNACO reference; note SRR locality breaks under Markov drift.)*
14. **Truck-UAV Collaborative Large-Area Search (`MAAGLNS`, 2026)**. Path planning for large-area search by a collaborative truck-UAVs system. *Expert Systems with Applications*, 2026. *(Verify exact authors/vol./DOI before citing.)*
15. **Multi-UAV Terrain-Aware Search / Surveillance**: *Multi-UAV Navigation for Surveillance of Moving Ground Vehicles on Uneven Terrains via Beam-Search MPC* (MDPI, 2026); *Reinforcement-Learning-Based Multi-UAV Cooperative Search for Moving Targets in 3D Scenarios* (Drones, 2024). *(Verify exact citations; avoid citing unverified/flagged PDFs such as `LODBO` or `DHA-GNN` as strong baselines.)*

### Novelty & Positioning Matrix

| Method / Lineage | Moving Markov Target | Path + Effort Joint Opt. | Exact Global Adjoint `q_t` | Incremental Window Eval | Heterogeneous `K≥2` + Turn Limits | 2.5D DEM Ray-Cast LoS | Exact MILP Gap Check | Honest Neural/ALNS Control |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Brown (1980) / Washburn FAB (1983) | Yes | Effort / Pointwise | Yes (unconstrained / pointwise) | No | No / Limited | No | No | N/A |
| Eagle (1984) / Eagle & Yee (1990) | Yes | Single-cell look | No (POMDP / B&B) | No | Single agent, no turn | No | Exact B&B (small) | N/A |
| `CMV` (Wen et al., *ESWA* 2026) | Modelled *(drift untested)* | No (myopic) | No | No | Multi-agent, no turn | No (2D flat) | No | N/A |
| `NGASP` (Gao et al., *TEVC* 2026) | Yes | No (omitted in alg.) | No | No | Single agent, `O(N²)` | No (2D flat) | No | Static GNN only |
| `DyNACO` (Tran et al., *KDD* 2026) | No (static TSP/OP) | No | No | SRR *(static only)* | CVRP only | No | No | Dynamic GNN |
| `MAAGLNS` (*ESWA* 2026) | No (static area) | No (coverage) | No | No | Truck+UAV | No | Gurobi | LNS |
| **Ours (`AG-LNS`, Frozen `UU`)** | **Yes (drift + discount)** | **Yes (exact KKT & discrete)** | **Yes (sparse `O(T·|E_M|)`)** | **Yes (`5.64×–11.77×`, `<3e-15`)** | **Yes (`100%` feasible)** | **Yes (Mapzen DEM)** | **Yes (`15/15` certified)** | **Yes (2×2 CRN + Hybrid-PPO)** |

> **Sharp *ESWA* Contribution Statement (Zero Overclaiming)**: We bridge classical search-theoretic adjoint optimality (Brown/Washburn) with scalable, turn-feasible, terrain-occluded multi-agent path planning via (i) exact sparse forward-backward adjoint sensitivity and incremental window evaluation, (ii) a zero-hyperparameter multi-neighborhood search engine (`FBA-BSRR` + single-agent DP + optional scene-dependent dual-agent coupling) strictly enforcing heading-turn feasibility, and (iii) a transparent 2×2 factorized and learned-controller study demonstrating *when and why* uniform selection over exact mathematical operators matches or beats adaptive bandits and GNN/MLP-PPO under equal wall-clock budgets.

---

## Part III. Detailed English Paper Outline (*ESWA*)

### Title Options (Recommend Option 1)
1. **Adjoint-Guided Incremental Large Neighborhood Search for Multi-Agent Moving-Target Search Over Occluded 2.5D Terrain** *(concise, accurate, zero neural hype)*
2. **Exact Sparse Adjoint Sensitivity and Incremental Window Evaluation for Turn-Constrained Multi-Agent Dynamic Target Search**
3. **Do Adaptive or Neural Outer Controllers Help? Adjoint-Guided Large Neighborhood Search for Dynamic Target Search Over 2.5D Terrain**

### Highlights (Elsevier *ESWA*, 3–5 bullets, ≤85 chars each)
- Sparse forward-backward adjoint yields exact single-step sensitivity in `O(|V_k|)`.
- Incremental window evaluation achieves `5.64×–11.77×` speedup (`|ΔCOS| < 3e-15`).
- Strict turn-feasibility pruning guarantees 100% valid trajectories across 12 suites.
- Certified 15/15 exact MILP optima show `0.00%` (`Table 1A`) and `0.09%` (`1B`) gaps.
- Adaptive bandits and PPO/GNN controllers add no significant gain over uniform `UU`.

### Abstract Skeleton (~220 words, structured)
- **Context & Gap**: Heterogeneous multi-UAV search for Markov-drifting targets under heading-turn limits and 2.5D DEM occlusion suffers from historical belief coupling, rendering static-graph local-repair and myopic heuristics suboptimal, while full-horizon re-evaluations bottleneck anytime planning.
- **Methodology**: Sparse `O(T·|E_M|)` forward-backward adjoint formulation (`γ ∈ (0, 1]`), exact `O(|V_k|)` single-step sensitivity (Theorem 1), exact discrete greedy and closed-form KKT water-filling effort allocation (Corollary 1), machine-precision incremental window evaluation (Theorem 2), strict bounded-turn feasibility pruning (Proposition 2), and a unified multi-neighborhood search engine (`FBA-BSRR`, single-agent Adjoint-DP, and scene-dependent dual-agent coupling) plus a tight Big-M MILP verifier (Proposition 3).
- **Controlled Empirical Protocol**: Single-batch equal-wall-clock evaluation across 12 synthetic and Mapzen 2.5D DEM suites (14 methods, `R=3`, 4 neural training seeds, primary crop-level `n=5` Real-DEM inference, verified 15/15 MILP bounds), plus a strict 2×2 CRN factorized ablation and stagnation-triggered Hybrid MLP/GNN-PPO study.
- **Key Quantitative Findings & Honest Boundaries**: `100.0%` feasibility; `5/5` Holm-significant wins for adjoint guidance (`1/0/81`) and incremental evaluation (`0/1/81`); `6/6` synthetic Holm wins vs all four external baselines; mean leads over `FAB-DP` on `10/12` suites (`4/6` synthetic Holm, `0/6` Real-DEM crop-level due to `p=0.0625` floor); `0.00%/0.09%` verified MILP gaps; `20.1%–21.7%` wasted effort avoided on canyon terrain (`Real-A`). We explicitly report `100×100` (`K=8`) degradation vs `FAB-DP` and `0/12` Holm wins for adaptive bandits and learned outer controllers over uniform selection.

### Section-by-Section Outline
1. **Section 1. Introduction** (~1.5 pages)
   - Operational motivation: wilderness/maritime drifting target search over uneven DEM terrain with heterogeneous UAV sensors and turn-rate limits.
   - Technical challenges: (C1) global temporal coupling under Markov drift (breaking static SRR); (C2) joint path–effort–occlusion optimization; (C3) kinematic dead-ends under finite-horizon turn limits; (C4) evaluation cost vs anytime budget; (C5) conflating outer adaptive/neural complexity with core mathematical operator gains.
   - Explicit 4-item Contributions list (matching audit boundaries — no overclaim on `Op2` or PPO/GNN!).
2. **Section 2. Related Work** (~1.5 pages)
   - 2.1 Classical Optimal Search Theory (Brown 1980, Washburn 1983, Eagle 1984, Trummel & Weisinger 1986, Eagle & Yee 1990, Raap et al. 2019).
   - 2.2 Terrain-Aware Multi-UAV Search & Swarm Heuristics (`CMV` Wen et al. *ESWA* 2026; `NGASP` Gao et al. *TEVC* 2026; DEM/LoS MPC & DRL).
   - 2.3 LNS, ALNS, and Learning-Guided Combinatorial Optimization (Ropke & Pisinger 2006, Hottung & Tierney 2020, `DyNACO` Tran et al. 2026, `MAAGLNS` *ESWA* 2026) — contrasting empirical reality vs neural expectations.
   - Insert **Novelty Matrix Table**.
3. **Section 3. Problem Formulation and Exact Sparse Adjoint Theory** (~2.5 pages)
   - 3.1 Sparse Multi-Agent Dynamic Target Search with 2.5D Occlusion (`MA-OSPV-DEM`), heading-turn feasibility, discrete/continuous effort budgets, and discounted/undiscounted COS.
   - 3.2 Sparse Forward Belief and Backward Adjoint Recursions (`M`, `M^T`, `g_t`, `q_t = c_t 1 - g_t`).
   - 3.3 **Theorem 1** (Exact Single-Step Sensitivity), **Corollary 1** (Exact Discrete Greedy & Closed-Form KKT Water-Filling Effort), **Theorem 2** (Exact Incremental Window Evaluation & Backward Adjoint Retreat), **Proposition 1** (Local Monotonicity Invariant & Stale-Cache Counterexample).
   - 3.4 **Proposition 3** (Tight Big-M Exact MILP Formulation with `B̄_t(r)` and `Q_k!` Symmetry Breaking).
4. **Section 4. Turn-Constrained Adjoint-Guided Multi-Neighborhood Search (`AG-LNS`)** (~2.5 pages)
   - 4.1 Strict Kinematic Feasibility Pruning (**Proposition 2**: `d_max(e)`, depot turn-reachability, DFS rollback without turn relaxation).
   - 4.2 Decoupled Multi-Neighborhood Operator Library: `Op0` (`Local-FBA` incremental bridge/tail + `FBA-BSRR`), `Op1` (`Single-DP` full-horizon adjoint DP), optional `Op2` (`Coupled-Pair` symmetric dual-strip & alternating rebuild), `Op3` (`Escape`, evaluated and disabled in canonical solver).
   - 4.3 Canonical Zero-Hyperparameter Selection (`UU`), `Random-LNS` Consistency Control, and `Adaptive-ALNS` / Stagnation-Triggered Hybrid Neural Controls (`MLP`, `Static-GNN`, `Dynamic-GNN`, SMDP telescoping PPO — concise summary with full architecture/hyperparameters in Appendix).
   - 4.4 Pseudocode (Algorithms 1–3), Strict Wall-Clock Anytime Acceptance (`accept_deadline`, post-verification timestamping), and **Complexity Analysis Table**.
5. **Section 5. Experimental Setup and Statistical Protocol** (~1.5 pages)
   - 5.1 Benchmarks: 12 single-batch suites (`Vortex25`, `DEM25`, `Smooth64`, `Real-A/B/C` × `{2s, 4s}`, `ZeroShot_100x100_8s`, unseen `Vortex25_Fresh`, `DEM25_Fresh`), 3 fresh dev suites (`Stage 1`), 5 core ablation suites (`Stage 2`), 2 certified MILP suites (`Table 1A/1B`), Mapzen DEM provenance (`1` HGT tile × `5` crops × `3` scenarios per group; simulated target/sensor physics).
   - 5.2 Baselines (15 total grouped cleanly: External, Strong OR, Legacy Repo, LNS Controls, Hybrid Neural) + fairness (`OMP_NUM_THREADS=1`, Numba/CUDA warmup, `R=3`, CRN, `15%` DP warmstart vs legacy `58%` noted explicitly).
   - 5.3 Pre-Specified Statistical Protocol: Primary (`vs FAB-DP`), External (`vs CMV/DACS/NGASP/FAB-Pointwise`), Secondary (`vs UU` & `Random-LNS`); two-sided Wilcoxon + Holm + `B=20,000` bootstrap CIs + `d_z` + Cliff's `δ`; `n=5` crops PRIMARY on Real-DEM (`n=15` supplementary); `SeedStd` separated from `InstSD`.
6. **Section 6. Results and Analysis** (~3.5 pages)
   - 6.1 Small-Scale Exact MILP Optimality Verification (`Table 6`, `15/15` certified).
   - 6.2 Incremental Window Evaluation Microbenchmark (`Fig. 3B`, `inc_microbench.json`).
   - 6.3 Strict 2×2 Factorized Ablation (`Stage 1`, `UU/AU/UA/AA`, diversity & unit-time `bps/s`).
   - 6.4 Core Component Ablation Under Frozen `UU` (`Table 2`, `Fig. 3A`, honest `1/0/81`, `0/1/81`, `3/5`, `0/5` `Op2`).
   - 6.5 Unified 12×15 Equal-Wall-Clock Benchmark, Anytime Curves & Return-Time Tails (`Table 1`, `Table 4`, `Table 4B`, `Table 5`, `Fig. 1`, `Fig. 2`).
   - 6.6 Real-DEM Terrain Occlusion Counterfactual (`Table 1B`, `Fig. 4`: `Real-A/B/C` trajectories & wasted effort).
   - 6.7 Why Outer Adaptive Bandits and Neural Controllers Did Not Outperform `UU` (mechanistic discussion: strong analytic inner solver, residual headroom collapse, step-count vs inference overhead).
7. **Section 7. Discussion, Limitations, and Conclusion** (~1.2 pages)
   - Managerial/operational takeaways for SAR planners; 5 explicit limitations (single-tile DEM `n=5` power floor, simulated physics, `100×100` scaling gap vs `FAB-DP`, non-preemptive Numba tail overruns, non-independent suite tally); concrete future work (multi-tile DEM benchmarks, hierarchical coarse-to-fine DP screening for `≥100×100`, continuous-time trajectory smoothing, field validation).
- **Appendices**: (A) Detailed Proofs (if page-limited), (B) Hybrid-PPO / GNN Feature & SMDP Training Specification, (C) Per-Suite Detailed `InstSD`, `SeedStd`, `Cliff's δ`, and `n=15` Supplementary Real-DEM Tables, (D) Complete Reproducibility Manifest & Scripts.

---

## Part IV. Mathematical Formulation, Theorems & Complete Proofs

*(Every symbol and equation matches [`instance.py`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/ag_lns/env/instance.py), [`adjoint.py`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/ag_lns/env/adjoint.py), [`absrr.py`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/ag_lns/solvers/absrr.py), and [`exact_milp.py`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/ag_lns/solvers/exact_milp.py).)*

### Notation
- Grid cells `r ∈ {1,…,N}` (`N = H·W`, cell size `ℓ`), horizon `t ∈ {0,…,T-1}`, discount factor `γ ∈ (0,1]`, step weights `c_t = γ^t`.
- Initial target belief (POC) `b_0 ∈ ℝ^N_{≥0}`, `1^T b_0 = 1`, zero on obstacles `O`.
- Sparse column-stochastic Markov drift-diffusion matrix `M ∈ ℝ^{N×N}_{≥0}` (`nnz(M) ≤ 9N`, `M^T 1 = 1`).
- Heterogeneous fleet `k ∈ {0,…,K-1}`: position `p_{k,t}`, accessible out-neighbors `A_k(p)` (edges `E_{A,k}`), visible cells `V_k(p)` with ray-cast DEM-occluded detection weights `W_k(p, r) > 0`, per-step effort budget `Q_k > 0`, effort vector `e_{k,t} ∈ ℝ^{|V_k(p_{k,t})|}_{≥0}` (integer `e_{k,t} ∈ ℤ_{≥0}` or continuous) with `∑_{r ∈ V_k(p_{k,t})} e_{k,t}(r) ≤ Q_k`, optional depot `d_k`, optional heading-turn limit `θ_max`.
- Survival factor: `S_t(r) = exp(-∑_{k=0}^{K-1} W_k(p_{k,t}, r) e_{k,t}(r)) ∈ (0, 1]`, with `S_{-k,t}(r) = exp(-∑_{j≠k} W_j(p_{j,t}, r) e_{j,t}(r))`.
- Forward belief recursion: `b_t^+ = S_t ⊙ b_t`, `b_{t+1} = M b_t^+`.
- Objective (optionally discounted Cumulative Probability of Success, COS):
  $$J(S) = \sum_{t=0}^{T-1} c_t \mathbf{1}^\top \big((1 - S_t) \odot b_t\big).$$
  When `γ = 1` (`c_t ≡ 1`), telescoping via `1^T b_{t+1} = 1^T b_t^+` yields `J(S) = 1 - 1^T b_{T-1}^+`.
- Backward adjoint recursion: set `g_{T-1} = 0`, `g_{t-1} = M^T (c_t (1 - S_t) + S_t ⊙ g_t)`, and define **`q_t := c_t 1 - g_t`**. Note when `γ = 1`, `q_{T-1} = 1` and `q_{t-1} = M^T (S_t ⊙ q_t)`.

---

### Lemma 1 (Positivity of Backward Adjoint `q_t`)
For every `t ∈ {0,…,T-1}` and `r ∈ {1,…,N}`, `q_t(r) > 0` whenever `γ ∈ (0, 1]`.

*Proof.* By backward induction, first show `0 ≤ g_t(r) ≤ c_t`. At `t = T-1`, `g_{T-1} = 0 ≤ c_{T-1}`. Assume `0 ≤ g_t ≤ c_t` componentwise. Then `u_t(r) = c_t(1 - S_t(r)) + S_t(r) g_t(r)` is a convex combination of `c_t` and `g_t(r)` (as `S_t(r) ∈ (0, 1]`), so `0 ≤ u_t(r) ≤ c_t`. Since `M^T` is non-negative and row-stochastic (`M^T 1 = 1`), `0 ≤ g_{t-1}(r) = (M^T u_t)(r) ≤ c_t = γ c_{t-1} ≤ c_{t-1}`.  
If `γ < 1`, then `q_{t-1}(r) = c_{t-1} - g_{t-1}(r) ≥ (1 - γ) c_{t-1} > 0`. If `γ = 1`, `q_{T-1} = 1 > 0` and by induction `q_{t-1} = M^T (S_t ⊙ q_t) > 0` because `S_t > 0` and every row of `M^T` contains a strictly positive entry. $\square$

---

### Theorem 1 (Exact Single-Step Global Horizon-`T` Sensitivity)
Fix all decisions except `(p_{k,t}, e_{k,t})` of agent `k` at step `t`. Given exact `b_t`, `q_t`, and `S_{-k,t}` for the incumbent plan, replacing `(p_old, e_old)` with any feasible `(p_new, e_new)` changes the **exact global horizon-`T` objective** by
$$\Delta J = G_{k,t}(p_{\text{new}}, e_{\text{new}}) - G_{k,t}(p_{\text{old}}, e_{\text{old}}),$$
where $\phi_{-k,t}(r) := b_t(r)\, q_t(r)\, S_{-k,t}(r) \ge 0$ and
$$G_{k,t}(p, e) := \sum_{r \in V_k(p)} \phi_{-k,t}(r)\,\big(1 - e^{-W_k(p,r)\,e(r)}\big),$$
which is evaluable in **`O(|V_k(p_old)| + |V_k(p_new)|)`** time.

*Proof.* First show by backward induction that for every `t`, $g_{t-1}^\top b_{t-1}^+ = \sum_{\tau=t}^{T-1} c_\tau \mathbf{1}^\top ((1 - S_\tau)\odot b_\tau)$. At `t = T`, both sides equal `0`. Assuming true for `t+1`,
$$g_{t-1}^\top b_{t-1}^+ = \big(M^\top (c_t(1 - S_t) + S_t \odot g_t)\big)^\top b_{t-1}^+ = c_t(1 - S_t)^\top (M b_{t-1}^+) + g_t^\top (S_t \odot b_t) = c_t(1 - S_t)^\top b_t + g_t^\top b_t^+,$$
completing the induction. Splitting `J(S)` at step `t` therefore yields
$$J(S) = \underbrace{\sum_{\tau=0}^{t-1} c_\tau(1-S_\tau)^\top b_\tau + c_t \mathbf{1}^\top b_t}_{C_{<t},\text{ independent of }S_t} - \sum_{r=1}^N \underbrace{(c_t - g_t(r))}_{q_t(r)} b_t(r) S_t(r).$$
Since changing `(p_{k,t}, e_{k,t})` alters `S_t` only while leaving `b_0,…,b_t`, `S_{0..t-1}`, and `q_t` (which depends only on `S_{t+1..T-1}`) invariant,
$$\Delta J = \sum_{r=1}^N b_t(r) q_t(r) \big(S_t^{\text{old}}(r) - S_t^{\text{new}}(r)\big) = \sum_{r=1}^N \phi_{-k,t}(r)\Big[\big(1 - e^{-W_k(p_{\text{new}},r)e_{\text{new}}(r)}\big) - \big(1 - e^{-W_k(p_{\text{old}},r)e_{\text{old}}(r)}\big)\Big].$$
Cells outside `V_k(p_old) ∪ V_k(p_new)` contribute identically `0`, proving exactness and `O(|V_k|)` complexity. $\square$

---

### Corollary 1 (Exact Global Horizon-`T` Single-Step Effort Allocation)
For fixed `(k, t, p)` and `φ_r = φ_{-k,t}(r) ≥ 0`, `w_r = W_k(p, r) > 0`, maximizing `J(S)` over `e ∈ E(Q_k)` reduces identically to maximizing `∑_{r ∈ V_k(p)} φ_r (1 - e^{-w_r e_r})`.
1. **Discrete (`e_r ∈ ℤ_{≥0}`, `∑ e_r ≤ Q_k`)**: Greedy allocation of `Q_k` unit increments by largest marginal gain `Δ_r(m) = φ_r e^{-w_r m}(1 - e^{-w_r})` is **globally optimal** in `O(|V_k| + Q_k |V_k|)` (or `O(|V_k| + Q_k log |V_k|)` with a heap).
2. **Continuous (`e_r ∈ ℝ_{≥0}`, `∑ e_r ≤ Q_k`)**: Let `a_r = φ_r w_r`. Sorting positive indices so `a_(1) ≥ … ≥ a_(M) > 0`, let `m^*` be the largest index `m ∈ {1,…,M}` satisfying
   $$\ln \mu_m := \frac{\sum_{i=1}^{m} w_{(i)}^{-1}\ln a_{(i)} - Q_k}{\sum_{i=1}^{m} w_{(i)}^{-1}} < \ln a_{(m)}.$$
   Then the unique global optimum is $e_{(i)}^* = w_{(i)}^{-1}(\ln a_{(i)} - \ln \mu_{m^*})$ for `i ≤ m^*` and `0` otherwise, computed in **exact closed form in `O(|V_k| log |V_k|)`** (zero root-finding tolerance).

*Proof.* (1) Each summand `f_r(m) = φ_r(1 - e^{-w_r m})` is strictly increasing (if `φ_r > 0`) and has strictly decreasing increments `Δ_r(m+1) = e^{-w_r} Δ_r(m) < Δ_r(m)`. Thus the set of `Q_k` largest marginal gains across all `(r, m)` is downward-closed in `m` and maximizes the separable sum by standard exchange argument.  
(2) Each `f_r` is concave, differentiable, and increasing on `ℝ_{≥0}`; the simplex constraint satisfies Slater's condition for `Q_k > 0`. KKT optimality conditions with multiplier `μ > 0` require `a_r e^{-w_r e_r^*} = μ` if `e_r^* > 0` and `a_r ≤ μ` if `e_r^* = 0`, yielding `e_r^* = max(0, w_r^{-1} ln(a_r / μ))` and `∑ e_r^* = Q_k`. Since `h(μ) = ∑_{a_r > μ} w_r^{-1} ln(a_r / μ)` is strictly decreasing and continuous on `(0, a_(1)]` with `h(a_(1)) = 0` and `h(0^+) = +∞`, a unique active prefix `{1,…,m^*}` exists with `a_(m^*) > μ ≥ a_(m^*+1)` (interpreting `a_(M+1) = 0`), and `m^*` is identically the largest `m` such that `ln μ_m < ln a_(m)`. Substituting back yields the closed-form solution. $\square$

*(Exact implementation: [`adjoint.py`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/ag_lns/env/adjoint.py#L196-L280), matching `test_corollary1_discrete_exact_vs_bruteforce` and `test_corollary1_continuous_exact_vs_scipy`.)*

---

### Theorem 2 (Exact Incremental Window Evaluation & Backward Adjoint Retreat)
Suppose an operator modifies `S_τ` only on a contiguous window `τ ∈ [t_a, t_b] ⊆ [0, T-1]`, leaving `S_{0..t_a-1}` and `S_{t_b+1..T-1}` unchanged. Given exact cached `prefix_cos[t_a] = ∑_{τ=0}^{t_a-1} c_τ (1 - S_τ)^T b_τ`, `b_{t_a}`, and `q_{t_b}`:
1. Propagating forward `b_{τ+1} = M(S_τ ⊙ b_τ)` for `τ = t_a, …, t_b - 1` yields the **exact global horizon-`T` objective**
   $$J(S') = \mathrm{prefix\_cos}[t_a] + \sum_{\tau=t_a}^{t_b} c_\tau (1 - S'_\tau)^\top b'_\tau + (S'_{t_b} \odot b'_{t_b})^\top (c_{t_b}\mathbf{1} - q_{t_b}),$$
   which simplifies for `γ = 1` to $J(S') = 1 - (S'_{t_b} \odot b'_{t_b})^\top q_{t_b}$, in **`O((t_b - t_a)·nnz(M))`** time instead of `O(T·nnz(M))`.
2. Retreating backward `q_{τ-1} = c_{τ-1} 1 - M^T (c_τ(1 - S'_τ) + S'_τ ⊙ (c_τ 1 - q_τ))` for `τ = t_b, …, t_a + 1` restores exact `q` throughout `[t_a, t_b]`.

*Proof.* Because `S'_{0..t_a-1} = S_{0..t_a-1}`, both `b'_{0..t_a} = b_{0..t_a}` and `prefix_cos[t_a]` remain exact; forward propagation restores exact `b'_{t_a..t_b}`. Because `S'_{t_b+1..T-1} = S_{t_b+1..T-1}`, the backward recursion yields exact `g'_{t_b} = g_{t_b} = c_{t_b}1 - q_{t_b}`. By the tail identity proven in Theorem 1, `∑_{τ=t_b+1}^{T-1} c_τ (1 - S'_τ)^T b'_τ = g_{t_b}^T (S'_{t_b} ⊙ b'_{t_b})`. Summing prefix, window, and tail gives the exact global `J(S')`. When `γ = 1`, `prefix_cos[t_a] + ∑_{τ=t_a}^{t_b} (1 - S'_τ)^T b'_τ + 1^T (S'_{t_b} ⊙ b'_{t_b}) = 1^T b_0 = 1`, leaving `1 - (S'_{t_b} ⊙ b'_{t_b})^T q_{t_b}`. Part (2) follows directly from the definition of `g_{τ-1}`. $\square$

*(Empirical parity: `0` to `2.89e-15` max `|ΔCOS|` across `25×25` to `100×100` in [`inc_microbench.json`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/stage1_2/inc_microbench.json).)*

---

### Proposition 1 (Local Monotonicity Invariant of `FBA-BSRR` & Stale-Cache Warning)
Starting from exact cached `(b_{t_a}, q_{t_b})` and synchronized `b` on `[t_a, t_b]` and `q` on `[t_a, t_b]`, every single-agent step update `(p_{k,t}, e_{k,t})` inside a forward sweep (`t_a → t_b`, updating `b_{t+1}` after step `t`) or backward sweep (`t_b → t_a`, updating `q_{t-1}` after step `t`) **strictly never decreases exact global `J`** (and strictly increases it whenever accepted with `ΔJ > 10^{-13}`).  
*Remark (Stale-Cache Pitfall)*: If a perturbation modifies `S` on `[t_a+1, t_b]` without retreating `q` backward from `t_b` prior to entering the forward repair sweep, Theorem 1's premise (`exact q_t`) is violated and individual local moves can decrease exact global `J` (as verified experimentally in our audit prior to fixing `sync/retreat_window_q`: `7/101` local drops vs `0/79` after refresh).

*Proof.* By induction across micro-steps: before optimizing `(k, t)` during the forward sweep, all changes prior to `t` have been propagated to `b_t` via `M`, and no step `> t` has been modified yet, so `q_t` remains exact. By Theorem 1 and Corollary 1, choosing `(p^*, e^*) = argmax_{C_{k,t}×E(Q_k)} G_{k,t}` guarantees `ΔJ ≥ 0`. Symmetric invariance holds on the backward sweep because `b_t` depends only on `0..t-1` (unmodified) and `q_t` is updated via `M^T` from `t+1`. $\square$

---

### Proposition 2 (Exact Bounded Turn-Feasible Survival & Dead-End-Free Pruning)
Let `G_turn` be the directed edge-state graph whose vertices are accessible non-stalling edges `e = (u → v)` with directed arcs `(u → v) → (v → w)` whenever `∠(v-u, w-v) ≤ θ_max` and `w ≠ v`. Precomputing `d_max(e) ∈ ℤ_{≥0} ∪ {∞}` as the longest directed walk starting from `e` in `G_turn` (with `∞` if `e` can reach a cycle), filtering candidate step `t-1 → t` along `e = (p_{t-1} → p_t)` by `d_max(e) ≥ (T - 1) - t` (and, when a depot `d_k` is active, intersecting with backward turn-feasible reachability sets `can_reach[(T-1)-t]`) is **necessary and sufficient** for the existence of a valid turn-feasible completion to horizon `T-1`.

*Proof.* Immediate from the Markov property of the second-order state `(p_{t-1}, p_t)` on the finite graph `G_turn`: a walk of length `T - 1 - t` from `e` exists iff the longest walk from `e` has length at least `T - 1 - t`. Reverse BFS/reachability from `{ (u, d_k) }` yields exact necessity and sufficiency for fixed-depot return. $\square$

*(Implementation: `compute_edge_max_horizon` and `_bounded_turn_reachable` in [`absrr.py`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/ag_lns/solvers/absrr.py#L495-L520), plus independent post-hoc checker in [`feasibility.py`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/ag_lns/solvers/feasibility.py).)*

---

### Proposition 3 (Tight Big-`M` Exact MILP Linearization & Non-Negative Objective)
For discrete effort `e ∈ ℤ_{≥0}`, introducing binary position flows `x_{t,k,s} ∈ {0,1}` over pruned reachable sets `R_k(t)`, ordered unit-effort binaries `y_{t,k,q,r} ∈ {0,1}` (`q = 0,…,Q_k-1`) with symmetry-breaking constraints `∑_r y_{q+1,r} ≤ ∑_r y_{q,r}` and `∑_r (r+1) y_{q,r} + ∑_r (N-r) y_{q+1,r} ≤ N+1`, tight belief upper bounds `B̄_{t,r} = (M^t b_0)_r`, McCormick variables `v_r = β_{prev} y_r`, and the four exact lower-bounding cuts on sequential belief-depletion variables `β_{new}` (code lines [`exact_milp.py:265–309`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/ag_lns/solvers/exact_milp.py#L265-L309)), minimizing
$$\min\; \sum_{t=0}^{T-2} (c_t - c_{t+1})\mathbf{1}^\top b_t^+ + c_{T-1}\mathbf{1}^\top b_{T-1}^+$$
has non-negative objective coefficients (`c_t - c_{t+1} = c_t(1-γ) ≥ 0`, `c_{T-1} > 0`) and equals `c_0 - J(S)` exactly at every integer feasible solution.

*Proof Sketch.* (i) *Objective*: By summation by parts with `1^T b_{t+1} = 1^T b_t^+` and `1^T b_0 = 1`, `∑_{t=0}^{T-1} c_t(1^T b_t - 1^T b_t^+) = c_0 - ∑_{t=0}^{T-2}(c_t-c_{t+1})1^T b_t^+ - c_{T-1}1^T b_{T-1}^+`.  
(ii) *Symmetry breaking*: The integer-order constraint removes `Q_k!` duplicate permutations of unit slots at each `(t, k)` without eliminating any optimal effort sum `e_{k,t}(r) = ∑_q y_{t,k,q,r}`.  
(iii) *Exactness*: Suppose `x_{t,k,s^*} = 1` and `β_{prev} ∈ [0, B̄_{t,r}]` with `d_s = e^{-W_k(s,r)} ∈ (0, 1]`. If `y_{t,k,q,r} = 0`, then `v_r = 0` and cut (1) enforces `β_{new} ≥ β_{prev}`. If `y_{t,k,q,r} = 1`, cut (4) reads `β_{new} ≥ d_s β_{prev} - (d_s - d_{min}) B̄_{t,r} (1 - x_s)`, which at `s = s^*` enforces `β_{new} ≥ d_{s^*} β_{prev}` and for `s ≠ s^*` relaxes to `d_{min} β_{prev} - (d_s - d_{min})(B̄_{t,r} - β_{prev}) ≤ d_{min} β_{prev}` (valid since `d_s ≥ d_{min}` and `β_{prev} ≤ B̄_{t,r}`), while cuts (2)–(3) tighten the LP relaxation without removing any integer solution. Non-negative objective weights drive `β_{new}` tightly to its true lower bound, matching exact brute-force enumeration (`test_exact_milp_matches_bruteforce_*`) and certifying `15/15` optima on `Table 1A/1B`. $\square$

---

## Part V. Algorithm Pseudocode

### Algorithm 1: Exact Incremental Window Evaluation & Retreat
- **Input**: Instance `(M, M^T, c_0..T-1, γ)`, plan `(S, b, q)`, `prefix_cos[0..T]`, dirty window `[t_a, t_b]`.
- **Eval(`t_a, t_b`)**:
  1. For `τ = t_a` to `t_b - 1`: `b'_{τ+1} ← M (S'_τ ⊙ b'_τ)`.
  2. If `γ = 1`: return `1 - (S'_{t_b} ⊙ b'_{t_b})^T q_{t_b}`.
  3. Else: return `prefix_cos[t_a] + ∑_{τ=t_a}^{t_b} c_τ (1 - S'_τ)^T b'_τ + (S'_{t_b} ⊙ b'_{t_b})^T (c_{t_b} 1 - q_{t_b})`.
- **Retreat(`t_a, t_b`)**: For `τ = t_b` down to `t_a + 1`: update `q_{τ-1}` via `M^T` from `S'_τ, q_τ`.
- **Commit(`t_a, t_b`)**: Propagate `b` on `[t_a, T-1]`, retreat `q` on `[t_b, 0]`, update `prefix_cos[t_a+1..T]`.

### Algorithm 2: `FBA-BSRR(plan, [t_a, t_b], A_sub, S_max)`
- **Input**: Plan with exact `(b, q)` on `[t_a, t_b]`, active agent subset `A_sub`, max sweeps `S_max = 2`.
- For `s = 1` to `S_max`:
  1. **Forward sweep** `t = t_a … t_b`: shuffle `A_sub`; for each `k ∈ A_sub`, remove `k`'s `t`-step effort from `neg_log_S[t]`, compute feasible candidates `C_{k,t}` (Proposition 2 + bridging to `p_{k,t-1}, p_{k,t+1}`), solve Corollary 1 at each `p ∈ C_{k,t}` using `φ_{-k,t} = b_t ⊙ q_t ⊙ S_{-k,t}`, commit argmax if `ΔJ > 10^{-13}`, then update `b_{t+1} ← M(S_t ⊙ b_t)` if `t < t_b`.
  2. **Backward sweep** `t = t_b … t_a`: shuffle `A_sub`; optimize each `(k, t)` via Theorem 1 + Corollary 1, then retreat `q_{t-1}` if `t > t_a`.
  3. If no move accepted in sweep `s`, `break`.

### Algorithm 3: Turn-Constrained `AG-LNS` (Canonical Frozen `UU`)
- **Input**: Instance `I`, wall-clock budget `B`, warmstart fraction `0.15`, window length `L_w = 12`, `op_sel=tgt_sel=temp_sel=uniform`, `op3_mode=disable`.
1. **Warmstart (`t_dp = 0.15 B`)**: Run 1-sweep sequential Adjoint-DP (`construct_dp_warmstart_plan`) with independent `accept_deadline = t_0 + 0.15 B`; verify feasibility and initialize `best`, `cur`, `prefix_cos`, pheromone `τ`.
2. **While `now < t_0 + B`**:
   - Enumerate scale-invariant candidate windows `C` (single hotspot/tail/full, pair window/full).
   - Filter valid actions by `enabled_ops = {Op0, Op1, Op2}`, kinematic availability, and `est_op_dt[op] ≤ remaining_s`.
   - Sample `(op, w, τ_tier)` uniformly (`UU`).
   - Execute operator on a cloned working buffer (without mutating `cur`):
     - **`Op0 (Local-FBA)`**: Strip agent `k` in window, retreat `q`, soft bridge/tail rollout + Corollary 1, run `FBA-BSRR`, score via **Algorithm 1 (Eval)**; 2–3 trials with `±2` window jitter; restore snapshot on reject.
     - **`Op1 (Single-DP)`**: Full-horizon turn-feasible Adjoint-DP (`edge_bias`/`rew_noise` if `τ_tier ≥ 1`) + 1–2 `FBA-BSRR` polish sweeps.
     - **`Op2 (Coupled-Pair, scene-dependent)`**: Simultaneously strip **both** `k_1, k_2` and zero **both** effort tensors; randomize order `(k_1→k_2)` vs `(k_2→k_1)`; sequential DP (`pair_full`) or bridge rollout (`pair_window`) + joint `FBA-BSRR`.
   - **Strict Post-Verification Accept**: Verify `check_trajectory_feasibility` → re-check `now ≤ t_0 + B` → if `cand.cos > best.cos + 10^{-12}`, commit via **Algorithm 1 (Commit)**, update `best`, `cur`, `τ`, and `anytime_log`; update `est_op_dt[op]` EMA.
3. Return `best` (strict pre-deadline snapshot `cos_at_budget`) and end-to-end timing/overrun telemetry.

---

## Part VI. Complexity Comparison Table

Let `N = H·W`, `T` horizon, `K` agents, `d_A = max |A_k|`, `d_V = max |V_k|`, `d_M = nnz(M)/N ≤ 9`, `L_w ≤ T` window length, `Q = max Q_k`, `C_step = |C_{k,t}| ≤ d_A`.

| Component / Algorithm | Per-Iteration Time Complexity | Memory Complexity | Key Bottleneck / Scaling Note |
| :--- | :--- | :--- | :--- |
| Full `evaluate_cos` (naive) | `O(T · N · d_M)` | `O(T · N)` | Recomputes unchanged prefix & suffix |
| **Algorithm 1 (Incremental Window Eval)** | **`O(L_w · N · d_M)`** | `O(T · N)` | **`5.64×–11.77×` measured speedup (`L_w ≪ T`)** |
| Single-step sensitivity + Discrete Effort | `O(d_V · Q)` (or `O(d_V + Q log d_V)`) | `O(N · d_V)` | Exact via Theorem 1 + Corollary 1 |
| Single-step sensitivity + Continuous KKT | `O(d_V log d_V)` | `O(N · d_V)` | Zero iterative root-finding error |
| **`FBA-BSRR` window sweep (`Op0`)** | `O(S_max · L_w · (K_sub C_step d_V Q + N d_M))` | `O(T · N + K T d_V)` | Linear in `N`, `L_w`, `K_sub` |
| **`Single-DP` (`Op1`, turn-constrained)** | `O(T · |E_A| · d_A)` *(with Numba pruning)* | `O(T · |E_A|)` | Bottleneck on `100×100, K=8` (8s) |
| `TimeStratifiedPheromone` | `O(K · T)` update | `O(G · |E_A|)` (`G=4`) | Eliminates `NGASP`'s `O(N²)` dense table |
| `NGASP` (*TEVC* 2026) | `O(N² + A · K · T · d_A)` | `O(N²)` | Dense bottleneck + static GNN prior |
| `CMV` (*ESWA* 2026) | `O(K · T · d_A)` | `O(N)` | Fast (`<0.01 s`), strictly myopic |
| `Exact MILP` (HiGHS, Prop. 3) | Exponential in `K·T·N` | `O(K·T·N·Q)` | Reference certifier only (`5×5`) |

---

## Part VII. Experimental Tables & Figures Ready for *ESWA*

All verified outputs live under [`runs/paper_final/`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/):
- **Main Table 1 (12 Suites × 14 Methods, Primary `n=5` crops on Real-DEM)**: [`paper_tables.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/paper_tables.md#L5-L263)
- **Table 1B (Real-DEM Occlusion Counterfactual)**: [`paper_tables.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/paper_tables.md#L265-L282)
- **Table 2 (Core Ablation under Frozen `UU`, `1/0/81`, `0/1/81`, `3/5`, `0/5` `Op2`)**: [`core_ablation_report.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/stage1_2/core_ablation_report.md)
- **Table 3 (Strict 2×2 CRN Factorized Ablation `UU/AU/UA/AA` & Diversity)**: [`factor_2x2_report.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/stage1_2/factor_2x2_report.md)
- **Table 4 & Table 4B (Primary `FAB-DP` / `UU` / `Random` + Direct External Baselines)**: [`paper_tables.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/paper_tables.md#L284-L317)
- **Table 5 (Non-Preemptive Return-Time Overrun `p50/p95/max`)**: [`paper_tables.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/paper_tables.md#L319-L337)
- **Table 6 (Unified Certified `15/15` Exact MILP `Proven Gap` & `Dual Gap`)**: [`paper_tables.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/paper_tables.md#L339-L375)
- **Incremental Window Microbenchmark**: [`inc_microbench.json`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/stage1_2/inc_microbench.json)
- **Publication Figures (Vector PDF + 300 DPI PNG)**:
  - `Fig. 1`: [`fig1_anytime_curves.png`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/figures/fig1_anytime_curves.png)
  - `Fig. 2`: [`fig2_paired_forest.png`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/figures/fig2_paired_forest.png) *(subtitle explicitly marks `Primary: n=5 crops on Real-DEM`)*
  - `Fig. 3`: [`fig3_component_ablation.png`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/figures/fig3_component_ablation.png) *(diverging at `0`, legible contrast)*
  - `Fig. 4`: [`fig4_real_dem_occlusion.png`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/figures/fig4_real_dem_occlusion.png)
- **Raw Machine-Readable Audit Artifacts**: [`unified_per_instance.csv`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/unified_per_instance.csv), [`paired_contrasts.csv`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/paired_contrasts.csv), [`paper_summary.json`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/paper_summary.json), [`milp_verified_bounds.json`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/stage3/milp_verified_bounds.json), [`journal_discussion.md`](https://github.com/KDTang001/ag-lns/blob/paper/eswa/runs/paper_final/journal_discussion.md).

---

## Pre-Submission Confirmation Checklist (Awaiting User Sign-Off)
- [ ] Approve manuscript title option (recommend Option 1) and *ESWA* framing (exact adjoint + incremental window + turn-constrained LNS + honest negative-result study).
- [ ] Confirm we do **not** add new experiments or neural retraining prior to drafting (remaining future work: multi-tile DEMs, hierarchical `≥100×100` DP screening, camera-ready BibTeX DOI verification for `Raap 2019`, `Hottung 2020`, `MAAGLNS 2026`).
- [ ] Confirm permission to proceed to drafting full English LaTeX/Markdown manuscript (`Section 1`–`Section 7` + Appendices) once outline is approved.
