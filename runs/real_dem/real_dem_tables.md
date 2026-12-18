# Real-World NASA SRTM 30m DEM Verification (`Real-A`, `Real-B`, `Real-C`)

> **Terrain Provenance & Simulation Boundary Note**: Elevation heightfields $z_T(r)$ are genuine NASA/USGS SRTMGL1 v003 (~30m) measurements (Grand Canyon `N36W113`, Blue Ridge `N35W083`, Colorado Rockies `N39W106`) resampled to isotropic `30.0m` metric grids with `0` voids, governing true 3D ray-cast LoS terrain self-occlusion and terrain downhill slope gradients. Target existence priors $\mathrm{POC}_0$, Markov drift transitions $M$, UAV kinematic heading limits, and Poisson-exponential conical FoV detection $W(s,r)$ remain simulated (without Gazebo or physical UAV hardware).

## 1. Real SRTM Terrain Patches & Occlusion Summary

| Group | Region (SRTM Tile) | Terrain Type | Validation Purpose | Crops | Relief Range (m) | Mean LoS Occl (Scout / Fine) | UAV Turn Cap |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Real-A** | Grand Canyon, Arizona, USA (`N36W113`) | Mountain Canyon | 3D LoS Terrain Occlusion | 5 crops x 3 scenarios (`n=15`) | 531.8–820.0 | 57.6% / 52.0% | 60° |
| **Real-B** | Blue Ridge Mountains, North Carolina, USA (`N35W083`) | Rolling Hills & Ridges | Multi-Agent Spatial Coordination | 5 crops x 3 scenarios (`n=15`) | 248.8–299.9 | 40.9% / 27.9% | 60° |
| **Real-C** | Rocky Mountains (Sawatch/Mosquito Range), Colorado, USA (`N39W106`) | Complex Alpine Mountain | Joint Heading-Turn & Effort Optimization | 5 crops x 3 scenarios (`n=15`) | 531.6–566.3 | 49.5% / 37.1% | 55° |

## 2. Occlusion-Aware Gains (Same DyNA-Search Solver Planned With vs Without 3D Terrain LoS)

| Group | Blind Raw COS | Blind Wasted Q (%) | Blind Path + Oracle Effort COS | Occl-Aware DyNA COS | Total Occl Gain | Path-Level Occl Gain | DyNA > Blind |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real-A** | 0.62933 | 20.5% | 0.65313 | **0.65864** | +0.02931 (+4.66%) | +0.00551 (+0.84%) | 26/30 |
| **Real-B** | 0.63102 | 5.5% | 0.63503 | **0.63995** | +0.00893 (+1.41%) | +0.00491 (+0.77%) | 22/30 |
| **Real-C** | 0.57073 | 10.3% | 0.58067 | **0.58588** | +0.01515 (+2.66%) | +0.00521 (+0.90%) | 26/30 |

## Real-A: Real-A_Canyon_GrandCanyon (`n=15`, $K=3$, $T=28$, Turn $\le 60^\circ$, Friedman $\chi^2=184.69$, $p=7.22e-32$)

| Method | Mean COS ± Std | Max Turn (°) | Feas Rate | Pair Dist (m) | FoV Ovl (%) | Time (s) | Rank | W/T/L | Holm-p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Greedy-Vis | 0.53207 ± 0.11397 | 45.00° | 100.0% (30/30) | 574.7 | 10.0% | 0.030 | 11.93 | 15/0/0 | 0.0004 |
| CMV (ESWA'26) | 0.56919 ± 0.09012 | 45.00° | 100.0% (30/30) | 502.6 | 12.4% | 0.016 | 10.87 | 15/0/0 | 0.0004 |
| PDG | 0.50506 ± 0.12770 | 45.00° | 100.0% (30/30) | 579.2 | 8.0% | 0.249 | 13.13 | 15/0/0 | 0.0004 |
| ACS | 0.56264 ± 0.11851 | 45.00° | 100.0% (30/30) | 596.3 | 8.3% | 2.058 | 10.47 | 15/0/0 | 0.0004 |
| DACS | 0.53147 ± 0.12536 | 45.00° | 100.0% (30/30) | 624.8 | 7.2% | 2.018 | 12.53 | 15/0/0 | 0.0004 |
| NGASP (TEVC'26) | 0.57521 ± 0.11779 | 45.00° | 100.0% (30/30) | 575.4 | 8.5% | 2.306 | 9.73 | 15/0/0 | 0.0004 |
| Classical FAB-Pointwise | 0.62094 ± 0.10887 | 45.00° | 100.0% (30/30) | 530.5 | 10.4% | 0.077 | 6.87 | 14/0/1 | 0.0005 |
| Classical FAB-DP | 0.64466 ± 0.09176 | 45.00° | 100.0% (30/30) | 585.0 | 8.7% | 0.510 | 5.60 | 15/0/0 | 0.0004 |
| DyNA (Occlusion-Blind) | 0.62933 ± 0.10065 | 45.00° | 100.0% (30/30) | 563.6 | 7.9% | 43.446 | 6.27 | 13/0/2 | 0.0134 |
| Random-Perturb + FBA | 0.65899 ± 0.09523 | 45.00° | 100.0% (30/30) | 586.2 | 8.5% | 29.148 | 3.53 | 8/0/7 | 1.0000 |
| DyNA w/o Water-Filling | 0.41035 ± 0.12817 | 45.00° | 100.0% (30/30) | 546.4 | 15.9% | 29.152 | 14.33 | 15/0/0 | 0.0004 |
| DyNA w/o Adjoint-q | 0.61975 ± 0.09962 | 45.00° | 100.0% (30/30) | 548.4 | 9.9% | 33.307 | 7.53 | 15/0/0 | 0.0004 |
| Unguided A-BSRR | 0.66506 ± 0.09444 | 45.00° | 100.0% (30/30) | 580.0 | 9.0% | 28.113 | 1.73 | 1/0/14 | 1.0000 |
| Static-Prior DyNA | 0.66479 ± 0.09524 | 45.00° | 100.0% (30/30) | 587.3 | 8.2% | 27.985 | 1.87 | 0/0/15 | 1.0000 |
| DyNA-Search (Ours) | 0.65864 ± 0.09524 | 45.00° | 100.0% (30/30) | 583.1 | 9.2% | 31.115 | 3.60 | — | — |

## Real-B: Real-B_Hills_BlueRidge (`n=15`, $K=4$, $T=30$, Turn $\le 60^\circ$, Friedman $\chi^2=191.98$, $p=2.38e-33$)

| Method | Mean COS ± Std | Max Turn (°) | Feas Rate | Pair Dist (m) | FoV Ovl (%) | Time (s) | Rank | W/T/L | Holm-p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Greedy-Vis | 0.50424 ± 0.11516 | 45.00° | 100.0% (30/30) | 569.3 | 22.7% | 0.035 | 12.67 | 15/0/0 | 0.0004 |
| CMV (ESWA'26) | 0.53563 ± 0.08373 | 45.00° | 100.0% (30/30) | 501.0 | 28.8% | 0.020 | 11.40 | 15/0/0 | 0.0004 |
| PDG | 0.49933 ± 0.10712 | 45.00° | 100.0% (30/30) | 595.3 | 13.7% | 0.298 | 12.60 | 15/0/0 | 0.0004 |
| ACS | 0.55173 ± 0.10009 | 45.00° | 100.0% (30/30) | 586.7 | 17.3% | 2.414 | 9.80 | 15/0/0 | 0.0004 |
| DACS | 0.52133 ± 0.09800 | 45.00° | 100.0% (30/30) | 599.9 | 13.8% | 2.363 | 12.27 | 15/0/0 | 0.0004 |
| NGASP (TEVC'26) | 0.55871 ± 0.09732 | 45.00° | 100.0% (30/30) | 592.3 | 18.3% | 2.640 | 9.40 | 15/0/0 | 0.0004 |
| Classical FAB-Pointwise | 0.57375 ± 0.09273 | 45.00° | 100.0% (30/30) | 541.9 | 27.2% | 0.078 | 8.73 | 15/0/0 | 0.0004 |
| Classical FAB-DP | 0.63089 ± 0.09320 | 45.00° | 100.0% (30/30) | 591.1 | 16.0% | 0.793 | 5.47 | 15/0/0 | 0.0004 |
| DyNA (Occlusion-Blind) | 0.63102 ± 0.09103 | 45.00° | 100.0% (30/30) | 587.9 | 18.2% | 50.057 | 4.73 | 11/0/4 | 0.1460 |
| Random-Perturb + FBA | 0.64320 ± 0.08779 | 45.00° | 100.0% (30/30) | 583.4 | 15.0% | 37.645 | 3.00 | 5/0/10 | 1.0000 |
| DyNA w/o Water-Filling | 0.34012 ± 0.06790 | 45.00° | 100.0% (30/30) | 566.5 | 27.1% | 32.062 | 14.80 | 15/0/0 | 0.0004 |
| DyNA w/o Adjoint-q | 0.60466 ± 0.09000 | 45.00° | 100.0% (30/30) | 578.5 | 20.3% | 33.638 | 7.27 | 15/0/0 | 0.0004 |
| Unguided A-BSRR | 0.64546 ± 0.08814 | 45.00° | 100.0% (30/30) | 578.2 | 17.2% | 36.911 | 1.73 | 3/0/12 | 1.0000 |
| Static-Prior DyNA | 0.64280 ± 0.09000 | 45.00° | 100.0% (30/30) | 579.0 | 17.6% | 33.747 | 2.47 | 1/0/14 | 1.0000 |
| DyNA-Search (Ours) | 0.63995 ± 0.09056 | 45.00° | 100.0% (30/30) | 583.5 | 16.8% | 37.145 | 3.67 | — | — |

## Real-C: Real-C_Alpine_Rockies (`n=15`, $K=4$, $T=28$, Turn $\le 55^\circ$, Friedman $\chi^2=194.71$, $p=6.61e-34$)

| Method | Mean COS ± Std | Max Turn (°) | Feas Rate | Pair Dist (m) | FoV Ovl (%) | Time (s) | Rank | W/T/L | Holm-p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Greedy-Vis | 0.47765 ± 0.11988 | 45.00° | 100.0% (30/30) | 531.6 | 21.8% | 0.030 | 10.87 | 15/0/0 | 0.0004 |
| CMV (ESWA'26) | 0.47493 ± 0.10173 | 45.00° | 100.0% (30/30) | 432.5 | 31.2% | 0.017 | 11.07 | 15/0/0 | 0.0004 |
| PDG | 0.42061 ± 0.10898 | 45.00° | 100.0% (30/30) | 560.8 | 14.2% | 0.278 | 13.60 | 15/0/0 | 0.0004 |
| ACS | 0.47804 ± 0.11168 | 45.00° | 100.0% (30/30) | 533.6 | 16.2% | 2.309 | 11.07 | 15/0/0 | 0.0004 |
| DACS | 0.45438 ± 0.11338 | 45.00° | 100.0% (30/30) | 569.8 | 14.6% | 2.353 | 12.47 | 15/0/0 | 0.0004 |
| NGASP (TEVC'26) | 0.49256 ± 0.10683 | 45.00° | 100.0% (30/30) | 528.7 | 18.2% | 2.735 | 10.07 | 15/0/0 | 0.0004 |
| Classical FAB-Pointwise | 0.54535 ± 0.10863 | 45.00° | 100.0% (30/30) | 475.8 | 28.2% | 0.079 | 7.73 | 15/0/0 | 0.0004 |
| Classical FAB-DP | 0.58125 ± 0.10451 | 45.00° | 100.0% (30/30) | 527.6 | 19.9% | 0.584 | 5.13 | 15/0/0 | 0.0004 |
| DyNA (Occlusion-Blind) | 0.57073 ± 0.10466 | 45.00° | 100.0% (30/30) | 526.7 | 19.8% | 46.784 | 5.53 | 13/0/2 | 0.0006 |
| Random-Perturb + FBA | 0.58717 ± 0.10503 | 45.00° | 100.0% (30/30) | 524.6 | 20.2% | 35.945 | 2.73 | 5/0/10 | 1.0000 |
| DyNA w/o Water-Filling | 0.32409 ± 0.12865 | 45.00° | 100.0% (30/30) | 484.5 | 27.1% | 34.045 | 14.67 | 15/0/0 | 0.0004 |
| DyNA w/o Adjoint-q | 0.55659 ± 0.10084 | 45.00° | 100.0% (30/30) | 529.2 | 21.0% | 36.825 | 7.27 | 15/0/0 | 0.0004 |
| Unguided A-BSRR | 0.58910 ± 0.10480 | 45.00° | 100.0% (30/30) | 523.0 | 20.0% | 37.707 | 1.53 | 1/0/14 | 1.0000 |
| Static-Prior DyNA | 0.58800 ± 0.10446 | 45.00° | 100.0% (30/30) | 523.8 | 19.9% | 36.060 | 2.53 | 0/0/15 | 1.0000 |
| DyNA-Search (Ours) | 0.58588 ± 0.10464 | 45.00° | 100.0% (30/30) | 524.9 | 20.2% | 35.249 | 3.73 | — | — |