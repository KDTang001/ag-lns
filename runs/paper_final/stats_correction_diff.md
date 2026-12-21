# Statistical Correction Report (Friedman Analysis Unit & Average-Tie Ranking)

## 1. Suite-Level Friedman Test Corrections (12 Suites)

| Suite | Primary Unit | Old Friedman chi2 (n) | Old p | New Primary chi2 (n) | New Asymp p | New Perm p (B=100,000) | Supp. Inst chi2 (n=15) | Tied Rows (Prim/Inst) |
|---|---|---|---|---|---|---|---|---|
| Vortex25_2s | instance (n=20) | 188.44 (n=20) | 1.25e-32 | 188.44 (n=20) | 1.25e-32 | 1.00e-05 | — | 0 |
| DEM25_2s | instance (n=20) | 184.80 (n=20) | 6.87e-32 | 184.80 (n=20) | 6.87e-32 | 1.00e-05 | — | 0 |
| Smooth64_5s | instance (n=12) | 101.30 (n=12) | 2.67e-15 | 101.30 (n=12) | 2.67e-15 | 1.00e-05 | — | 2 |
| Real-A_2s | crop (n=5) | 161.69 (n=15) | 3.25e-27 | 59.58 (n=5) | 1.39e-07 | 1.00e-05 | 161.69 (p=3.25e-27) | 0/3 |
| Real-A_4s | crop (n=5) | 170.21 (n=15) | 6.20e-29 | 62.12 (n=5) | 4.97e-08 | 1.00e-05 | 170.21 (p=6.20e-29) | 0/0 |
| Real-B_2s | crop (n=5) | 141.80 (n=15) | 3.11e-23 | 54.38 (n=5) | 1.11e-06 | 1.00e-05 | 141.80 (p=3.11e-23) | 0/3 |
| Real-B_4s | crop (n=5) | 155.67 (n=15) | 5.27e-26 | 63.60 (n=5) | 2.72e-08 | 1.00e-05 | 155.67 (p=5.27e-26) | 0/0 |
| Real-C_2s | crop (n=5) | 161.33 (n=15) | 3.83e-27 | 62.36 (n=5) | 4.51e-08 | 1.00e-05 | 161.33 (p=3.83e-27) | 0/4 |
| Real-C_4s | crop (n=5) | 174.93 (n=15) | 6.89e-30 | 61.60 (n=5) | 6.14e-08 | 1.00e-05 | 174.93 (p=6.89e-30) | 0/3 |
| ZeroShot_100x100_8s | instance (n=10) | 121.24 (n=10) | 3.59e-19 | 121.24 (n=10) | 3.59e-19 | 1.00e-05 | — | 3 |
| Vortex25_Fresh_2s | instance (n=20) | 185.81 (n=20) | 4.28e-32 | 185.81 (n=20) | 4.28e-32 | 1.00e-05 | — | 0 |
| DEM25_Fresh_2s | instance (n=20) | 183.37 (n=20) | 1.34e-31 | 183.37 (n=20) | 1.34e-31 | 1.00e-05 | — | 0 |

## 2. Average-Tie Rank Corrections (Affected Methods / Suites)

| Suite | Method | Old Rank (n=inst, argsort) | New Primary Rank (avg ties) | Supp. Inst Rank (avg ties) | Delta (New Prim - Old) | Delta (Inst Avg - Old) |
|---|---|---|---|---|---|---|
| Smooth64_5s | Classical FAB-Pointwise | 11.3333 | 11.3750 | 11.3750 | +0.0417 | +0.0417 |
| Smooth64_5s | Static-Prior DyNA | 7.2500 | 7.2083 | 7.2083 | -0.0417 | -0.0417 |
| Real-A_2s | CMV (ESWA'26) | 13.9333 | 14.0000 | 13.9333 | +0.0667 | +0.0000 |
| Real-A_2s | DACS | 14.0000 | 14.4000 | 14.0000 | +0.4000 | +0.0000 |
| Real-A_2s | NGASP (TEVC'26) | 14.0667 | 13.6000 | 14.0667 | -0.4667 | +0.0000 |
| Real-A_2s | Classical FAB-Pointwise | 10.9333 | 12.0000 | 10.9333 | +1.0667 | +0.0000 |
| Real-A_2s | Classical FAB-DP | 8.2000 | 7.4000 | 8.2000 | -0.8000 | +0.0000 |
| Real-A_2s | Adaptive-ALNS (Full) | 3.8000 | 4.2000 | 3.8000 | +0.4000 | +0.0000 |
| Real-A_2s | Unguided A-BSRR | 8.9333 | 9.8000 | 8.9333 | +0.8667 | +0.0000 |
| Real-A_2s | Static-Prior DyNA | 9.5333 | 9.4000 | 9.6333 | -0.1333 | +0.1000 |
| Real-A_2s | DyNA-Search | 9.1333 | 9.2000 | 9.0333 | +0.0667 | -0.1000 |
| Real-A_2s | Random-LNS (No-Op3) | 4.2000 | 3.6000 | 4.2000 | -0.6000 | +0.0000 |
| Real-A_2s | Heuristic-ALNS (No-Op3) | 2.9333 | 2.0000 | 2.9333 | -0.9333 | +0.0000 |
| Real-A_2s | Frozen DyNA-LNS (UU) | 5.0000 | 5.2000 | 5.0000 | +0.2000 | +0.0000 |
| Real-A_2s | Hybrid-Spec-MLP | 4.2667 | 4.2000 | 4.3000 | -0.0667 | +0.0333 |
| Real-A_2s | Hybrid-Spec-Static | 4.6667 | 4.4000 | 4.6667 | -0.2667 | +0.0000 |
| Real-A_2s | Hybrid-Spec-GNN | 6.4000 | 6.6000 | 6.3667 | +0.2000 | -0.0333 |
| Real-A_4s | CMV (ESWA'26) | 14.1333 | 14.4000 | 14.1333 | +0.2667 | +0.0000 |
| Real-A_4s | DACS | 14.5333 | 14.4000 | 14.5333 | -0.1333 | +0.0000 |
| Real-A_4s | NGASP (TEVC'26) | 13.3333 | 13.2000 | 13.3333 | -0.1333 | +0.0000 |
| Real-A_4s | Classical FAB-Pointwise | 11.0667 | 12.0000 | 11.0667 | +0.9333 | +0.0000 |
| Real-A_4s | Classical FAB-DP | 8.0667 | 7.8000 | 8.0667 | -0.2667 | +0.0000 |
| Real-A_4s | Adaptive-ALNS (Full) | 4.0000 | 4.6000 | 4.0000 | +0.6000 | +0.0000 |
| Real-A_4s | Unguided A-BSRR | 8.4000 | 9.0000 | 8.4000 | +0.6000 | +0.0000 |
| Real-A_4s | DyNA-Search | 9.9333 | 10.2000 | 9.9333 | +0.2667 | +0.0000 |
| Real-A_4s | Random-LNS (No-Op3) | 3.8000 | 3.6000 | 3.8000 | -0.2000 | +0.0000 |
| Real-A_4s | Heuristic-ALNS (No-Op3) | 3.3333 | 2.8000 | 3.3333 | -0.5333 | +0.0000 |
| Real-A_4s | Frozen DyNA-LNS (UU) | 4.9333 | 4.6000 | 4.9333 | -0.3333 | +0.0000 |
| Real-A_4s | Hybrid-Spec-MLP | 3.9333 | 3.4000 | 3.9333 | -0.5333 | +0.0000 |
| Real-A_4s | Hybrid-Spec-Static | 4.5333 | 4.2000 | 4.5333 | -0.3333 | +0.0000 |
| Real-A_4s | Hybrid-Spec-GNN | 5.6000 | 5.4000 | 5.6000 | -0.2000 | +0.0000 |
| Real-B_2s | CMV (ESWA'26) | 13.9333 | 14.2000 | 13.9333 | +0.2667 | +0.0000 |
| Real-B_2s | DACS | 13.6000 | 13.4000 | 13.6000 | -0.2000 | +0.0000 |
| Real-B_2s | NGASP (TEVC'26) | 14.4667 | 14.4000 | 14.4667 | -0.0667 | +0.0000 |
| Real-B_2s | Classical FAB-Pointwise | 11.7333 | 12.0000 | 11.7333 | +0.2667 | +0.0000 |
| Real-B_2s | Classical FAB-DP | 6.9333 | 7.8000 | 7.0000 | +0.8667 | +0.0667 |
| Real-B_2s | Adaptive-ALNS (Full) | 4.8667 | 4.6000 | 4.8667 | -0.2667 | +0.0000 |
| Real-B_2s | Unguided A-BSRR | 7.4667 | 8.8000 | 7.4000 | +1.3333 | -0.0667 |
| Real-B_2s | Static-Prior DyNA | 7.4667 | 8.2000 | 7.5333 | +0.7333 | +0.0667 |
| Real-B_2s | DyNA-Search | 6.7333 | 7.4000 | 6.6667 | +0.6667 | -0.0667 |
| Real-B_2s | Random-LNS (No-Op3) | 4.5333 | 3.8000 | 4.5333 | -0.7333 | +0.0000 |
| Real-B_2s | Heuristic-ALNS (No-Op3) | 2.9333 | 1.6000 | 2.9333 | -1.3333 | +0.0000 |
| Real-B_2s | Frozen DyNA-LNS (UU) | 4.4667 | 4.2000 | 4.4667 | -0.2667 | +0.0000 |
| Real-B_2s | Hybrid-Spec-MLP | 6.8000 | 5.8000 | 6.8000 | -1.0000 | +0.0000 |
| Real-B_2s | Hybrid-Spec-Static | 7.0667 | 7.0000 | 7.0667 | -0.0667 | +0.0000 |
| Real-B_2s | Hybrid-Spec-GNN | 7.0000 | 6.8000 | 7.0000 | -0.2000 | +0.0000 |
| Real-B_4s | CMV (ESWA'26) | 14.1333 | 14.4000 | 14.1333 | +0.2667 | +0.0000 |
| Real-B_4s | DACS | 14.0000 | 14.2000 | 14.0000 | +0.2000 | +0.0000 |
| Real-B_4s | NGASP (TEVC'26) | 13.8667 | 13.4000 | 13.8667 | -0.4667 | +0.0000 |
| Real-B_4s | Classical FAB-Pointwise | 11.8667 | 12.0000 | 11.8667 | +0.1333 | +0.0000 |
| Real-B_4s | Classical FAB-DP | 7.5333 | 7.2000 | 7.5333 | -0.3333 | +0.0000 |
| Real-B_4s | Adaptive-ALNS (Full) | 4.4667 | 4.6000 | 4.4667 | +0.1333 | +0.0000 |
| Real-B_4s | Unguided A-BSRR | 8.6667 | 10.2000 | 8.6667 | +1.5333 | +0.0000 |
| Real-B_4s | Static-Prior DyNA | 8.5333 | 9.6000 | 8.5333 | +1.0667 | +0.0000 |
| Real-B_4s | DyNA-Search | 8.7333 | 10.2000 | 8.7333 | +1.4667 | +0.0000 |
| Real-B_4s | Random-LNS (No-Op3) | 5.0667 | 3.8000 | 5.0667 | -1.2667 | +0.0000 |
| Real-B_4s | Heuristic-ALNS (No-Op3) | 3.2667 | 2.4000 | 3.2667 | -0.8667 | +0.0000 |
| Real-B_4s | Frozen DyNA-LNS (UU) | 3.6000 | 2.2000 | 3.6000 | -1.4000 | +0.0000 |
| Real-B_4s | Hybrid-Spec-MLP | 5.2000 | 5.4000 | 5.2000 | +0.2000 | +0.0000 |
| Real-B_4s | Hybrid-Spec-Static | 5.2000 | 4.8000 | 5.2000 | -0.4000 | +0.0000 |
| Real-B_4s | Hybrid-Spec-GNN | 5.8667 | 5.6000 | 5.8667 | -0.2667 | +0.0000 |
| Real-C_2s | DACS | 13.7333 | 13.8000 | 13.7333 | +0.0667 | +0.0000 |
| Real-C_2s | NGASP (TEVC'26) | 14.4667 | 14.4000 | 14.4667 | -0.0667 | +0.0000 |
| Real-C_2s | Classical FAB-DP | 8.8667 | 8.2000 | 8.8333 | -0.6667 | -0.0333 |
| Real-C_2s | Adaptive-ALNS (Full) | 5.0000 | 4.4000 | 5.0000 | -0.6000 | +0.0000 |
| Real-C_2s | Unguided A-BSRR | 8.6667 | 9.8000 | 8.7000 | +1.1333 | +0.0333 |
| Real-C_2s | Static-Prior DyNA | 8.8667 | 10.6000 | 8.9000 | +1.7333 | +0.0333 |
| Real-C_2s | DyNA-Search | 8.2000 | 9.4000 | 8.1667 | +1.2000 | -0.0333 |
| Real-C_2s | Random-LNS (No-Op3) | 3.8667 | 4.2000 | 3.8667 | +0.3333 | +0.0000 |
| Real-C_2s | Heuristic-ALNS (No-Op3) | 3.9333 | 3.6000 | 3.9333 | -0.3333 | +0.0000 |
| Real-C_2s | Frozen DyNA-LNS (UU) | 4.9333 | 4.0000 | 4.9333 | -0.9333 | +0.0000 |
| Real-C_2s | Hybrid-Spec-MLP | 5.0667 | 4.4000 | 5.0667 | -0.6667 | +0.0000 |
| Real-C_2s | Hybrid-Spec-Static | 3.7333 | 3.2000 | 3.7333 | -0.5333 | +0.0000 |
| Real-C_2s | Hybrid-Spec-GNN | 4.8667 | 4.2000 | 4.8667 | -0.6667 | +0.0000 |
| Real-C_4s | CMV (ESWA'26) | 14.0000 | 14.4000 | 14.0000 | +0.4000 | +0.0000 |
| Real-C_4s | DACS | 14.2667 | 14.2000 | 14.2667 | -0.0667 | +0.0000 |
| Real-C_4s | NGASP (TEVC'26) | 13.7333 | 13.4000 | 13.7333 | -0.3333 | +0.0000 |
| Real-C_4s | Classical FAB-DP | 8.9333 | 8.0000 | 8.9000 | -0.9333 | -0.0333 |
| Real-C_4s | Adaptive-ALNS (Full) | 4.6000 | 4.4000 | 4.6000 | -0.2000 | +0.0000 |
| Real-C_4s | Unguided A-BSRR | 9.2000 | 9.6000 | 9.2333 | +0.4000 | +0.0333 |
| Real-C_4s | Static-Prior DyNA | 9.7333 | 10.6000 | 9.6667 | +0.8667 | -0.0667 |
| Real-C_4s | DyNA-Search | 8.6667 | 9.4000 | 8.7333 | +0.7333 | +0.0667 |
| Real-C_4s | Random-LNS (No-Op3) | 4.4667 | 4.6000 | 4.4667 | +0.1333 | +0.0000 |
| Real-C_4s | Heuristic-ALNS (No-Op3) | 3.3333 | 3.4000 | 3.3333 | +0.0667 | +0.0000 |
| Real-C_4s | Frozen DyNA-LNS (UU) | 4.4667 | 3.8000 | 4.4667 | -0.6667 | +0.0000 |
| Real-C_4s | Hybrid-Spec-MLP | 4.2000 | 3.8000 | 4.2000 | -0.4000 | +0.0000 |
| Real-C_4s | Hybrid-Spec-Static | 3.2667 | 3.6000 | 3.2667 | +0.3333 | +0.0000 |
| Real-C_4s | Hybrid-Spec-GNN | 5.1333 | 4.8000 | 5.1333 | -0.3333 | +0.0000 |
| ZeroShot_100x100_8s | Hybrid-Spec-MLP | 7.4000 | 7.5500 | 7.5500 | +0.1500 | +0.1500 |
| ZeroShot_100x100_8s | Hybrid-Spec-GNN | 8.8000 | 8.6500 | 8.6500 | -0.1500 | -0.1500 |

## 3. Stage-2 Core Ablation Average-Tie Rank Corrections

| Suite | Method | Old Rank (argsort) | New Rank (avg ties) | Delta |
|---|---|---|---|---|
| DEM25_2s | Full DyNA-LNS | 2.9500 | 2.9750 | +0.0250 |
| DEM25_2s | w/o Incremental Eval | 4.6500 | 4.6250 | -0.0250 |
