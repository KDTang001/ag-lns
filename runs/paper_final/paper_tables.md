# Final Unified Journal Evaluation Tables & Statistical Synthesis

> **Single-Batch Protocol**: All 14 methods evaluated on the same host (`OMP_NUM_THREADS=1`, explicit Numba+CUDA warmup, identical instance-seed pairing `seed=5000+1000*rep+idx`, `R=3` solve seeds for stochastic non-neural baselines, `R=1` deterministic `CMV`, `4` independent training seeds for neural models). Paired two-sided Wilcoxon tests + Holm correction are computed separately for **Primary Family (vs `Classical FAB-DP`)**, **External Verification Family (vs `CMV`, `DACS`, `NGASP`, `FAB-Pointwise`)**, and **Secondary Family (vs `Random-LNS (No-Op3)` & vs `AG-LNS (UU)`)**. **Real-DEM inference**: crop-aggregated tests (`n=5` crops per tile, minimum exact two-sided Wilcoxon `p=0.0625`) are **PRIMARY**; instance-level tests (`n=15`, spatially correlated within a single HGT tile) are **supplementary**. `AG-LNS (UU)` and `Random-LNS (No-Op3)` share identical uniform sampling distributions under `op3_mode=disable` (differing only in `_cdf_pick` on `rng.random(3)` vs `rng.choice`/`rng.integers`) and serve as an **implementation-consistency / CRN-parity control**, not two distinct algorithms. `SeedStd` is `—` for non-neural methods (not estimated).

## Table 1. Unified Single-Batch Equal-Wall-Clock Benchmark (12 Suites × 14 Methods)

### Table 1.1 Vortex25_2s (n=20, budget=2.0s, Friedman χ²=182.02, p=6.558e-32, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (instance: bp, 95% CI, Holm-p) | $d_z$ | vs UU (instance: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.48686 ± 0.08571 | — | -1461.7 [-1709.4,-1222.6] (2.48e-05) | -2.55 | -1539.5 (2.48e-05) | 0.0 | 100.0% | 13.40 |
| DACS | 0.51795 ± 0.10147 | — | -1150.9 [-1274.0,-1020.2] (2.48e-05) | -3.89 | -1228.7 (2.48e-05) | 0.0 | 100.0% | 13.20 |
| NGASP (TEVC'26) | 0.52822 ± 0.09716 | 0.01209 | -1048.2 [-1190.4,-898.9] (2.48e-05) | -3.10 | -1126.0 (2.48e-05) | 0.0 | 100.0% | 12.40 |
| Classical FAB-Pointwise | 0.61313 ± 0.10150 | — | -199.0 [-291.6,-114.7] (0.00147) | -0.96 | -276.8 (2.48e-05) | 0.0 | 100.0% | 10.80 |
| Classical FAB-DP | 0.63303 ± 0.10560 | — | — | — | -77.8 (0.000944) | 0.0 | 100.0% | 8.75 |
| Adaptive-ALNS (Full) | 0.64105 ± 0.10814 | — | +80.2 [+44.0,+123.5] (0.000566) | +0.86 | +2.4 (1) | 150.9 | 100.0% | 4.30 |
| Unguided A-BSRR | 0.64014 ± 0.10738 | — | +71.1 [+35.4,+111.4] (0.00234) | +0.80 | -6.8 (1) | 0.0 | 100.0% | 4.95 |
| Static-Prior DyNA | 0.63402 ± 0.10704 | 0.00128 | +9.9 [-32.8,+46.8] (0.277) | +0.11 | -67.9 (0.0389) | 0.0 | 100.0% | 6.95 |
| Random-LNS (No-Op3) | 0.64027 ± 0.10641 | — | +72.4 [+42.9,+111.5] (2.48e-05) | +0.89 | -5.4 (1) | 152.2 | 100.0% | 4.80 |
| Heuristic-ALNS (No-Op3) | 0.63988 ± 0.10778 | — | +68.5 [+35.6,+108.7] (0.00147) | +0.79 | -9.4 (1) | 147.6 | 100.0% | 4.50 |
| AG-LNS (UU) | 0.64081 ± 0.10818 | — | +77.8 [+42.8,+121.3] (0.000839) | +0.84 | — | 151.8 | 100.0% | 4.20 |
| Hybrid-Spec-MLP | 0.63941 ± 0.10772 | 0.00050 | +63.8 [+28.8,+103.9] (0.00305) | +0.73 | -14.0 (0.455) | 160.2 | 100.0% | 5.40 |
| Hybrid-Spec-Static | 0.63986 ± 0.10735 | 0.00068 | +68.3 [+36.9,+104.8] (0.00147) | +0.86 | -9.6 (1) | 153.5 | 100.0% | 5.35 |
| Hybrid-Spec-GNN | 0.63905 ± 0.10769 | 0.00076 | +60.2 [+26.0,+102.6] (0.00305) | +0.67 | -17.6 (0.107) | 144.4 | 100.0% | 6.00 |

### Table 1.2 DEM25_2s (n=20, budget=2.0s, Friedman χ²=178.47, p=3.474e-31, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (instance: bp, 95% CI, Holm-p) | $d_z$ | vs UU (instance: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.56893 ± 0.14727 | — | -1184.8 [-1533.9,-870.0] (2.48e-05) | -1.53 | -1212.4 (2.48e-05) | 0.0 | 100.0% | 12.90 |
| DACS | 0.55982 ± 0.15897 | — | -1275.9 [-1715.4,-926.6] (2.48e-05) | -1.39 | -1303.5 (2.48e-05) | 0.0 | 100.0% | 13.20 |
| NGASP (TEVC'26) | 0.55936 ± 0.15360 | 0.00416 | -1280.5 [-1726.8,-924.9] (2.48e-05) | -1.38 | -1308.1 (2.48e-05) | 0.0 | 100.0% | 12.85 |
| Classical FAB-Pointwise | 0.61780 ± 0.12109 | — | -696.1 [-889.9,-506.1] (2.48e-05) | -1.55 | -723.7 (2.48e-05) | 0.0 | 100.0% | 11.05 |
| Classical FAB-DP | 0.68741 ± 0.09688 | — | — | — | -27.6 (0.000944) | 0.0 | 100.0% | 8.65 |
| Adaptive-ALNS (Full) | 0.69031 ± 0.09760 | — | +29.0 [+14.3,+47.7] (0.00193) | +0.74 | +1.4 (1) | 133.8 | 100.0% | 4.85 |
| Unguided A-BSRR | 0.68847 ± 0.09840 | — | +10.5 [-14.5,+31.7] (0.0592) | +0.20 | -17.1 (1) | 0.0 | 100.0% | 4.90 |
| Static-Prior DyNA | 0.68757 ± 0.09756 | 0.00037 | +1.5 [-30.8,+22.6] (0.0592) | +0.02 | -26.1 (0.213) | 0.0 | 100.0% | 6.45 |
| Random-LNS (No-Op3) | 0.69003 ± 0.09762 | — | +26.1 [+12.3,+42.0] (0.00193) | +0.75 | -1.5 (1) | 149.7 | 100.0% | 4.95 |
| Heuristic-ALNS (No-Op3) | 0.68988 ± 0.09754 | — | +24.7 [+12.9,+37.8] (0.00255) | +0.84 | -2.9 (1) | 144.4 | 100.0% | 5.00 |
| AG-LNS (UU) | 0.69017 ± 0.09726 | — | +27.6 [+15.0,+42.7] (0.000839) | +0.85 | — | 148.0 | 100.0% | 4.65 |
| Hybrid-Spec-MLP | 0.68996 ± 0.09762 | 0.00041 | +25.5 [+13.4,+40.7] (0.000566) | +0.80 | -2.1 (1) | 147.5 | 100.0% | 5.05 |
| Hybrid-Spec-Static | 0.68977 ± 0.09756 | 0.00033 | +23.5 [+12.0,+37.5] (0.00193) | +0.79 | -4.1 (1) | 146.9 | 100.0% | 5.45 |
| Hybrid-Spec-GNN | 0.69039 ± 0.09797 | 0.00041 | +29.8 [+13.8,+50.1] (0.00147) | +0.70 | +2.2 (1) | 136.3 | 100.0% | 5.05 |

### Table 1.3 Smooth64_5s (n=12, budget=5.0s, Friedman χ²=97.80, p=4.431e-15, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (instance: bp, 95% CI, Holm-p) | $d_z$ | vs UU (instance: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.41345 ± 0.12539 | — | -1019.6 [-1464.7,-662.1] (0.00635) | -1.36 | -1011.5 (0.00635) | 0.0 | 100.0% | 12.17 |
| DACS | 0.36923 ± 0.12805 | — | -1461.9 [-1780.3,-1150.1] (0.00635) | -2.50 | -1453.7 (0.00635) | 0.0 | 100.0% | 13.33 |
| NGASP (TEVC'26) | 0.36110 ± 0.11312 | 0.00994 | -1543.2 [-1806.3,-1271.6] (0.00635) | -3.10 | -1535.0 (0.00635) | 0.0 | 100.0% | 13.50 |
| Classical FAB-Pointwise | 0.46940 ± 0.13751 | — | -460.2 [-726.3,-274.6] (0.00977) | -1.06 | -452.0 (0.00977) | 0.0 | 100.0% | 10.38 |
| Classical FAB-DP | 0.51542 ± 0.15374 | — | — | — | +8.2 (1) | 0.0 | 100.0% | 5.67 |
| Adaptive-ALNS (Full) | 0.51415 ± 0.15053 | — | -12.7 [-47.7,+18.9] (1) | -0.21 | -4.5 (1) | 29.2 | 100.0% | 6.58 |
| Unguided A-BSRR | 0.51360 ± 0.15217 | — | -18.2 [-40.1,-0.7] (1) | -0.50 | -10.0 (1) | 0.0 | 100.0% | 6.00 |
| Static-Prior DyNA | 0.51346 ± 0.15255 | 0.00015 | -19.6 [-39.7,-1.7] (1) | -0.56 | -11.4 (1) | 0.0 | 100.0% | 6.38 |
| Random-LNS (No-Op3) | 0.51661 ± 0.15357 | — | +11.9 [-26.6,+51.1] (1) | +0.17 | +20.1 (1) | 31.8 | 100.0% | 5.58 |
| Heuristic-ALNS (No-Op3) | 0.51752 ± 0.15220 | — | +21.1 [-10.1,+51.3] (1) | +0.37 | +29.2 (1) | 35.8 | 100.0% | 4.08 |
| AG-LNS (UU) | 0.51460 ± 0.14961 | — | -8.2 [-48.9,+29.0] (1) | -0.11 | — | 32.5 | 100.0% | 5.92 |
| Hybrid-Spec-MLP | 0.51588 ± 0.15083 | 0.00081 | +4.7 [-32.7,+41.9] (1) | +0.07 | +12.8 (1) | 34.4 | 100.0% | 5.00 |
| Hybrid-Spec-Static | 0.51632 ± 0.15088 | 0.00086 | +9.0 [-29.0,+46.7] (1) | +0.13 | +17.2 (1) | 34.2 | 100.0% | 4.92 |
| Hybrid-Spec-GNN | 0.51541 ± 0.15117 | 0.00077 | -0.0 [-40.4,+41.4] (1) | -0.00 | +8.1 (1) | 34.2 | 100.0% | 5.50 |

### Table 1.4 Real-A_2s (PRIMARY: n=5 crops, budget=2.0s, Friedman χ²=54.94, p=4.135e-07, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (crop: bp, 95% CI, Holm-p) | $d_z$ | vs UU (crop: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.56919 ± 0.09012 | — | -850.8 [-900.7,-800.2] (0.812) | -13.66 | -930.6 (0.812) | 0.0 | 100.0% | 13.00 |
| DACS | 0.56007 ± 0.11743 | — | -942.0 [-1206.0,-729.9] (0.812) | -3.16 | -1021.8 (0.812) | 0.0 | 100.0% | 13.40 |
| NGASP (TEVC'26) | 0.56194 ± 0.10989 | 0.01027 | -923.3 [-1112.5,-774.5] (0.812) | -4.23 | -1003.1 (0.812) | 0.0 | 100.0% | 12.60 |
| Classical FAB-Pointwise | 0.62902 ± 0.10965 | — | -252.5 [-406.8,-98.2] (0.812) | -1.28 | -332.4 (0.812) | 0.0 | 100.0% | 11.00 |
| Classical FAB-DP | 0.65427 ± 0.09638 | — | — | — | -79.8 (1) | 0.0 | 100.0% | 7.20 |
| Adaptive-ALNS (Full) | 0.66351 ± 0.09080 | — | +92.3 [+32.7,+144.1] (1) | +1.30 | +12.5 (1) | 53.3 | 100.0% | 4.20 |
| Unguided A-BSRR | 0.65164 ± 0.09071 | — | -26.3 [-55.5,+3.2] (1) | -0.69 | -106.1 (0.812) | 0.0 | 100.0% | 9.20 |
| Static-Prior DyNA | 0.65220 ± 0.09180 | 0.00169 | -20.8 [-66.2,+41.4] (1) | -0.30 | -100.6 (1) | 0.0 | 100.0% | 8.80 |
| Random-LNS (No-Op3) | 0.66488 ± 0.09003 | — | +106.1 [+46.3,+160.1] (1) | +1.43 | +26.3 (1) | 55.8 | 100.0% | 3.60 |
| Heuristic-ALNS (No-Op3) | 0.66644 ± 0.09084 | — | +121.6 [+47.4,+193.6] (0.812) | +1.28 | +41.8 (1) | 62.6 | 100.0% | 2.00 |
| AG-LNS (UU) | 0.66226 ± 0.09056 | — | +79.8 [+24.7,+145.9] (1) | +0.98 | — | 55.9 | 100.0% | 5.00 |
| Hybrid-Spec-MLP | 0.66313 ± 0.08947 | 0.00276 | +88.6 [+27.0,+140.9] (1) | +1.17 | +8.7 (1) | 56.8 | 100.0% | 4.20 |
| Hybrid-Spec-Static | 0.66405 ± 0.09082 | 0.00126 | +97.8 [+33.4,+171.2] (1) | +1.09 | +17.9 (1) | 56.8 | 100.0% | 4.40 |
| Hybrid-Spec-GNN | 0.65927 ± 0.08938 | 0.00205 | +50.0 [+1.4,+98.6] (1) | +0.81 | -29.9 (1) | 55.0 | 100.0% | 6.40 |

> *Real-DEM inference note*: Primary crop-level (`n=5`, min exact two-sided Wilcoxon `p=0.0625`, Friedman `χ²=54.94`, asymp `p=4.135e-07`, perm `p=1.000e-05` across `B=100000` block permutations) `UU vs FAB-DP` = **`+79.8 bp`**, CI `[+24.7, +145.9]`, W/T/L `4/0/1`, raw p=`0.125`, Holm-p=`1`. *Supplementary instance-level (`n=15`, spatially correlated within 1 tile)*: Friedman `χ²=149.39` (`p=2.741e-25`, perm `p=1.000e-05`), `UU vs FAB-DP` = `+79.8 bp`, CI `[+19.5, +142.7]`, W/T/L `12/0/3`, raw p=`0.01245`, Holm-p=`0.07471`.


### Table 1.5 Real-A_4s (PRIMARY: n=5 crops, budget=4.0s, Friedman χ²=56.36, p=2.329e-07, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (crop: bp, 95% CI, Holm-p) | $d_z$ | vs UU (crop: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.56919 ± 0.09012 | — | -919.0 [-997.2,-854.6] (0.812) | -9.82 | -1001.0 (0.812) | 0.0 | 100.0% | 13.40 |
| DACS | 0.56750 ± 0.11406 | — | -936.0 [-1109.8,-772.3] (0.812) | -4.30 | -1018.0 (0.812) | 0.0 | 100.0% | 13.40 |
| NGASP (TEVC'26) | 0.58418 ± 0.10986 | 0.01490 | -769.2 [-952.9,-618.9] (0.812) | -3.56 | -851.2 (0.812) | 0.0 | 100.0% | 12.20 |
| Classical FAB-Pointwise | 0.62990 ± 0.10991 | — | -312.0 [-463.7,-160.3] (0.812) | -1.61 | -394.0 (0.812) | 0.0 | 100.0% | 11.00 |
| Classical FAB-DP | 0.66110 ± 0.09721 | — | — | — | -82.0 (0.812) | 0.0 | 100.0% | 7.80 |
| Adaptive-ALNS (Full) | 0.66975 ± 0.09092 | — | +86.6 [+40.2,+132.9] (0.812) | +1.43 | +4.6 (1) | 114.5 | 100.0% | 4.60 |
| Unguided A-BSRR | 0.65711 ± 0.09062 | — | -39.9 [-66.1,-13.7] (0.812) | -1.14 | -121.9 (0.812) | 0.0 | 100.0% | 8.80 |
| Static-Prior DyNA | 0.65390 ± 0.09161 | 0.00178 | -72.0 [-95.1,-45.3] (0.812) | -2.24 | -154.0 (0.812) | 0.0 | 100.0% | 9.80 |
| Random-LNS (No-Op3) | 0.67027 ± 0.09064 | — | +91.7 [+40.8,+149.3] (0.812) | +1.41 | +9.7 (1) | 114.6 | 100.0% | 3.60 |
| Heuristic-ALNS (No-Op3) | 0.67082 ± 0.09036 | — | +97.2 [+54.5,+141.5] (0.812) | +1.69 | +15.2 (1) | 130.5 | 100.0% | 2.80 |
| AG-LNS (UU) | 0.66930 ± 0.09082 | — | +82.0 [+32.8,+154.0] (0.812) | +0.99 | — | 113.8 | 100.0% | 4.60 |
| Hybrid-Spec-MLP | 0.66870 ± 0.09061 | 0.00239 | +76.0 [+45.9,+103.6] (0.812) | +2.13 | -6.0 (1) | 127.2 | 100.0% | 3.40 |
| Hybrid-Spec-Static | 0.66947 ± 0.09172 | 0.00082 | +83.7 [+47.1,+121.4] (0.812) | +1.72 | +1.7 (1) | 127.7 | 100.0% | 4.20 |
| Hybrid-Spec-GNN | 0.66535 ± 0.09073 | 0.00188 | +42.5 [+3.4,+78.8] (0.812) | +0.86 | -39.5 (1) | 123.2 | 100.0% | 5.40 |

> *Real-DEM inference note*: Primary crop-level (`n=5`, min exact two-sided Wilcoxon `p=0.0625`, Friedman `χ²=56.36`, asymp `p=2.329e-07`, perm `p=1.000e-05` across `B=100000` block permutations) `UU vs FAB-DP` = **`+82.0 bp`**, CI `[+32.8, +154.0]`, W/T/L `5/0/0`, raw p=`0.0625`, Holm-p=`0.8125`. *Supplementary instance-level (`n=15`, spatially correlated within 1 tile)*: Friedman `χ²=154.09` (`p=3.092e-26`, perm `p=1.000e-05`), `UU vs FAB-DP` = `+82.0 bp`, CI `[+16.5, +150.0]`, W/T/L `12/0/3`, raw p=`0.01245`, Holm-p=`0.07471`.


### Table 1.6 Real-B_2s (PRIMARY: n=5 crops, budget=2.0s, Friedman χ²=52.47, p=1.115e-06, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (crop: bp, 95% CI, Holm-p) | $d_z$ | vs UU (crop: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.53563 ± 0.08373 | — | -1017.1 [-1123.2,-880.1] (0.812) | -6.48 | -1079.0 (0.812) | 0.0 | 100.0% | 13.20 |
| DACS | 0.54080 ± 0.10014 | — | -965.4 [-1095.4,-863.1] (0.812) | -6.49 | -1027.2 (0.812) | 0.0 | 100.0% | 12.40 |
| NGASP (TEVC'26) | 0.53012 ± 0.10100 | 0.00980 | -1072.2 [-1166.9,-978.1] (0.812) | -8.69 | -1134.0 (0.812) | 0.0 | 100.0% | 13.40 |
| Classical FAB-Pointwise | 0.59067 ± 0.09080 | — | -466.7 [-525.7,-407.7] (0.812) | -6.30 | -528.5 (0.812) | 0.0 | 100.0% | 11.00 |
| Classical FAB-DP | 0.63734 ± 0.09036 | — | — | — | -61.8 (1) | 0.0 | 100.0% | 7.40 |
| Adaptive-ALNS (Full) | 0.64288 ± 0.08718 | — | +55.4 [+11.4,+99.4] (0.875) | +0.96 | -6.4 (1) | 38.6 | 100.0% | 4.20 |
| Unguided A-BSRR | 0.63390 ± 0.09167 | — | -34.4 [-87.7,+1.6] (1) | -0.57 | -96.3 (1) | 0.0 | 100.0% | 8.20 |
| Static-Prior DyNA | 0.63307 ± 0.09207 | 0.00115 | -42.7 [-95.4,+6.3] (1) | -0.66 | -104.6 (1) | 0.0 | 100.0% | 7.60 |
| Random-LNS (No-Op3) | 0.64390 ± 0.08577 | — | +65.6 [+26.7,+98.1] (0.875) | +1.46 | +3.8 (1) | 41.9 | 100.0% | 3.60 |
| Heuristic-ALNS (No-Op3) | 0.64545 ± 0.08622 | — | +81.1 [+41.3,+118.1] (0.812) | +1.69 | +19.3 (1) | 48.4 | 100.0% | 1.60 |
| AG-LNS (UU) | 0.64352 ± 0.08590 | — | +61.8 [+18.7,+110.9] (0.875) | +1.03 | — | 41.8 | 100.0% | 4.00 |
| Hybrid-Spec-MLP | 0.63909 ± 0.08988 | 0.00061 | +17.5 [+2.5,+44.8] (0.812) | +0.58 | -44.3 (1) | 42.9 | 100.0% | 5.40 |
| Hybrid-Spec-Static | 0.63901 ± 0.08998 | 0.00083 | +16.7 [-5.2,+42.8] (1) | +0.55 | -45.2 (1) | 43.9 | 100.0% | 6.60 |
| Hybrid-Spec-GNN | 0.63806 ± 0.09008 | 0.00028 | +7.2 [-12.4,+29.9] (1) | +0.27 | -54.7 (1) | 42.2 | 100.0% | 6.40 |

> *Real-DEM inference note*: Primary crop-level (`n=5`, min exact two-sided Wilcoxon `p=0.0625`, Friedman `χ²=52.47`, asymp `p=1.115e-06`, perm `p=1.000e-05` across `B=100000` block permutations) `UU vs FAB-DP` = **`+61.8 bp`**, CI `[+18.7, +110.9]`, W/T/L `4/0/1`, raw p=`0.125`, Holm-p=`0.875`. *Supplementary instance-level (`n=15`, spatially correlated within 1 tile)*: Friedman `χ²=136.76` (`p=9.360e-23`, perm `p=1.000e-05`), `UU vs FAB-DP` = `+61.8 bp`, CI `[+22.5, +107.4]`, W/T/L `12/0/3`, raw p=`0.01025`, Holm-p=`0.08203`.


### Table 1.7 Real-B_4s (PRIMARY: n=5 crops, budget=4.0s, Friedman χ²=58.05, p=1.169e-07, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (crop: bp, 95% CI, Holm-p) | $d_z$ | vs UU (crop: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.53563 ± 0.08373 | — | -1055.1 [-1155.1,-932.6] (0.812) | -7.23 | -1138.4 (0.812) | 0.0 | 100.0% | 13.40 |
| DACS | 0.55059 ± 0.09634 | — | -905.5 [-1028.2,-811.7] (0.812) | -6.30 | -988.7 (0.812) | 0.0 | 100.0% | 13.20 |
| NGASP (TEVC'26) | 0.55312 ± 0.09808 | 0.01193 | -880.2 [-1019.2,-769.3] (0.812) | -5.56 | -963.5 (0.812) | 0.0 | 100.0% | 12.40 |
| Classical FAB-Pointwise | 0.59319 ± 0.09138 | — | -479.5 [-557.3,-392.7] (0.812) | -4.46 | -562.7 (0.812) | 0.0 | 100.0% | 11.00 |
| Classical FAB-DP | 0.64114 ± 0.08808 | — | — | — | -83.2 (0.812) | 0.0 | 100.0% | 7.20 |
| Adaptive-ALNS (Full) | 0.64819 ± 0.08582 | — | +70.5 [+24.8,+117.0] (0.812) | +1.18 | -12.8 (1) | 84.3 | 100.0% | 4.60 |
| Unguided A-BSRR | 0.63570 ± 0.09118 | — | -54.4 [-98.9,-22.7] (0.812) | -1.09 | -137.6 (0.812) | 0.0 | 100.0% | 9.60 |
| Static-Prior DyNA | 0.63483 ± 0.09180 | 0.00127 | -63.1 [-100.2,-26.0] (0.812) | -1.31 | -146.4 (0.812) | 0.0 | 100.0% | 9.40 |
| Random-LNS (No-Op3) | 0.64811 ± 0.08531 | — | +69.7 [+31.2,+115.1] (0.812) | +1.27 | -13.6 (1) | 90.8 | 100.0% | 3.80 |
| Heuristic-ALNS (No-Op3) | 0.64980 ± 0.08518 | — | +86.6 [+48.0,+133.4] (0.812) | +1.58 | +3.4 (1) | 103.7 | 100.0% | 2.40 |
| AG-LNS (UU) | 0.64946 ± 0.08616 | — | +83.2 [+24.0,+150.6] (0.812) | +1.00 | — | 91.5 | 100.0% | 2.20 |
| Hybrid-Spec-MLP | 0.64624 ± 0.08814 | 0.00134 | +51.0 [+6.8,+106.4] (0.812) | +0.80 | -32.2 (0.812) | 98.6 | 100.0% | 5.40 |
| Hybrid-Spec-Static | 0.64687 ± 0.08877 | 0.00089 | +57.3 [+12.9,+114.2] (0.812) | +0.88 | -26.0 (0.812) | 98.2 | 100.0% | 4.80 |
| Hybrid-Spec-GNN | 0.64545 ± 0.08938 | 0.00203 | +43.1 [+7.4,+84.9] (0.812) | +0.88 | -40.1 (0.812) | 95.5 | 100.0% | 5.60 |

> *Real-DEM inference note*: Primary crop-level (`n=5`, min exact two-sided Wilcoxon `p=0.0625`, Friedman `χ²=58.05`, asymp `p=1.169e-07`, perm `p=1.000e-05` across `B=100000` block permutations) `UU vs FAB-DP` = **`+83.2 bp`**, CI `[+24.0, +150.6]`, W/T/L `4/0/1`, raw p=`0.125`, Holm-p=`0.8125`. *Supplementary instance-level (`n=15`, spatially correlated within 1 tile)*: Friedman `χ²=146.07` (`p=1.273e-24`, perm `p=1.000e-05`), `UU vs FAB-DP` = `+83.2 bp`, CI `[+36.0, +143.8]`, W/T/L `14/0/1`, raw p=`0.00116`, Holm-p=`0.009277`.


### Table 1.8 Real-C_2s (PRIMARY: n=5 crops, budget=2.0s, Friedman χ²=56.75, p=1.989e-07, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (crop: bp, 95% CI, Holm-p) | $d_z$ | vs UU (crop: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.47493 ± 0.10173 | — | -1106.7 [-1282.0,-881.2] (0.812) | -4.17 | -1149.1 (0.812) | 0.0 | 100.0% | 12.80 |
| DACS | 0.46984 ± 0.11158 | — | -1157.6 [-1324.4,-1015.6] (0.812) | -5.63 | -1200.0 (0.812) | 0.0 | 100.0% | 12.80 |
| NGASP (TEVC'26) | 0.46300 ± 0.11259 | 0.00808 | -1226.0 [-1353.7,-1104.4] (0.812) | -7.60 | -1268.4 (0.812) | 0.0 | 100.0% | 13.40 |
| Classical FAB-Pointwise | 0.54994 ± 0.10715 | — | -356.6 [-429.0,-297.6] (0.812) | -4.16 | -398.9 (0.812) | 0.0 | 100.0% | 11.00 |
| Classical FAB-DP | 0.58560 ± 0.10450 | — | — | — | -42.4 (0.812) | 0.0 | 100.0% | 8.00 |
| Adaptive-ALNS (Full) | 0.58841 ± 0.10443 | — | +28.1 [+16.3,+37.5] (0.812) | +2.09 | -14.3 (1) | 50.4 | 100.0% | 4.40 |
| Unguided A-BSRR | 0.58356 ± 0.10515 | — | -20.4 [-48.9,-3.2] (0.812) | -0.65 | -62.8 (0.812) | 0.0 | 100.0% | 9.20 |
| Static-Prior DyNA | 0.58259 ± 0.10450 | 0.00057 | -30.1 [-61.3,-6.5] (0.812) | -0.84 | -72.5 (0.812) | 0.0 | 100.0% | 9.80 |
| Random-LNS (No-Op3) | 0.58986 ± 0.10458 | — | +42.6 [+28.0,+57.4] (0.812) | +2.21 | +0.2 (1) | 55.2 | 100.0% | 4.20 |
| Heuristic-ALNS (No-Op3) | 0.59056 ± 0.10374 | — | +49.6 [+26.0,+75.2] (0.812) | +1.58 | +7.2 (1) | 61.5 | 100.0% | 3.60 |
| AG-LNS (UU) | 0.58984 ± 0.10467 | — | +42.4 [+32.5,+53.3] (0.812) | +3.15 | — | 55.9 | 100.0% | 4.00 |
| Hybrid-Spec-MLP | 0.59022 ± 0.10448 | 0.00072 | +46.2 [+23.2,+71.9] (0.812) | +1.49 | +3.8 (1) | 56.1 | 100.0% | 4.40 |
| Hybrid-Spec-Static | 0.59070 ± 0.10424 | 0.00099 | +51.0 [+22.8,+79.1] (0.812) | +1.40 | +8.6 (1) | 55.8 | 100.0% | 3.20 |
| Hybrid-Spec-GNN | 0.59006 ± 0.10431 | 0.00085 | +44.6 [+16.8,+72.4] (0.812) | +1.25 | +2.2 (1) | 55.0 | 100.0% | 4.20 |

> *Real-DEM inference note*: Primary crop-level (`n=5`, min exact two-sided Wilcoxon `p=0.0625`, Friedman `χ²=56.75`, asymp `p=1.989e-07`, perm `p=1.000e-05` across `B=100000` block permutations) `UU vs FAB-DP` = **`+42.4 bp`**, CI `[+32.5, +53.3]`, W/T/L `5/0/0`, raw p=`0.0625`, Holm-p=`0.8125`. *Supplementary instance-level (`n=15`, spatially correlated within 1 tile)*: Friedman `χ²=150.91` (`p=1.354e-25`, perm `p=1.000e-05`), `UU vs FAB-DP` = `+42.4 bp`, CI `[+29.7, +55.5]`, W/T/L `14/0/1`, raw p=`0.0001221`, Holm-p=`0.0009766`.


### Table 1.9 Real-C_4s (PRIMARY: n=5 crops, budget=4.0s, Friedman χ²=55.90, p=2.804e-07, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (crop: bp, 95% CI, Holm-p) | $d_z$ | vs UU (crop: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.47493 ± 0.10173 | — | -1119.7 [-1303.1,-891.8] (0.812) | -4.08 | -1182.5 (0.812) | 0.0 | 100.0% | 13.40 |
| DACS | 0.47637 ± 0.11436 | — | -1105.3 [-1285.5,-943.4] (0.812) | -5.24 | -1168.2 (0.812) | 0.0 | 100.0% | 13.20 |
| NGASP (TEVC'26) | 0.48601 ± 0.11200 | 0.01328 | -1008.8 [-1124.1,-921.7] (0.812) | -7.61 | -1071.7 (0.812) | 0.0 | 100.0% | 12.40 |
| Classical FAB-Pointwise | 0.55076 ± 0.10657 | — | -361.4 [-432.2,-303.6] (0.812) | -4.33 | -424.2 (0.812) | 0.0 | 100.0% | 11.00 |
| Classical FAB-DP | 0.58690 ± 0.10554 | — | — | — | -62.9 (0.812) | 0.0 | 100.0% | 7.80 |
| Adaptive-ALNS (Full) | 0.59174 ± 0.10518 | — | +48.4 [+30.9,+64.0] (0.812) | +2.31 | -14.5 (1) | 106.5 | 100.0% | 4.40 |
| Unguided A-BSRR | 0.58478 ± 0.10518 | — | -21.2 [-34.9,-7.4] (0.812) | -1.18 | -84.0 (0.812) | 0.0 | 100.0% | 9.20 |
| Static-Prior DyNA | 0.58325 ± 0.10441 | 0.00053 | -36.5 [-62.8,-13.9] (0.812) | -1.14 | -99.3 (0.812) | 0.0 | 100.0% | 9.60 |
| Random-LNS (No-Op3) | 0.59321 ± 0.10507 | — | +63.1 [+36.2,+91.3] (0.812) | +1.71 | +0.2 (1) | 113.5 | 100.0% | 4.60 |
| Heuristic-ALNS (No-Op3) | 0.59410 ± 0.10445 | — | +72.1 [+32.0,+112.8] (0.812) | +1.41 | +9.2 (1) | 122.5 | 100.0% | 3.40 |
| AG-LNS (UU) | 0.59318 ± 0.10507 | — | +62.9 [+38.9,+82.4] (0.812) | +2.22 | — | 113.5 | 100.0% | 3.80 |
| Hybrid-Spec-MLP | 0.59372 ± 0.10450 | 0.00133 | +68.2 [+29.6,+106.8] (0.812) | +1.37 | +5.3 (1) | 125.6 | 100.0% | 3.80 |
| Hybrid-Spec-Static | 0.59393 ± 0.10441 | 0.00121 | +70.3 [+32.1,+103.7] (0.812) | +1.50 | +7.5 (1) | 125.7 | 100.0% | 3.60 |
| Hybrid-Spec-GNN | 0.59264 ± 0.10425 | 0.00113 | +57.4 [+15.9,+93.5] (0.812) | +1.16 | -5.5 (1) | 108.7 | 100.0% | 4.80 |

> *Real-DEM inference note*: Primary crop-level (`n=5`, min exact two-sided Wilcoxon `p=0.0625`, Friedman `χ²=55.90`, asymp `p=2.804e-07`, perm `p=1.000e-05` across `B=100000` block permutations) `UU vs FAB-DP` = **`+62.9 bp`**, CI `[+38.9, +82.4]`, W/T/L `5/0/0`, raw p=`0.0625`, Holm-p=`0.8125`. *Supplementary instance-level (`n=15`, spatially correlated within 1 tile)*: Friedman `χ²=161.66` (`p=9.083e-28`, perm `p=1.000e-05`), `UU vs FAB-DP` = `+62.9 bp`, CI `[+42.4, +85.9]`, W/T/L `15/0/0`, raw p=`6.104e-05`, Holm-p=`0.0007935`.


### Table 1.10 ZeroShot_100x100_8s (n=10, budget=8.0s, Friedman χ²=109.47, p=2.369e-17, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (instance: bp, 95% CI, Holm-p) | $d_z$ | vs UU (instance: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.19810 ± 0.04330 | — | -630.4 [-803.0,-472.7] (0.0254) | -2.24 | -549.3 (0.0254) | 0.0 | 100.0% | 12.00 |
| DACS | 0.09729 ± 0.02633 | — | -1638.6 [-1834.7,-1420.0] (0.0254) | -4.63 | -1557.5 (0.0254) | 0.0 | 100.0% | 13.60 |
| NGASP (TEVC'26) | 0.10003 ± 0.02852 | 0.00303 | -1611.2 [-1805.1,-1396.6] (0.0254) | -4.61 | -1530.1 (0.0254) | 0.0 | 100.0% | 13.40 |
| Classical FAB-Pointwise | 0.22558 ± 0.04934 | — | -355.7 [-523.2,-217.9] (0.0254) | -1.35 | -274.6 (0.0391) | 0.0 | 100.0% | 10.40 |
| Classical FAB-DP | 0.26114 ± 0.05310 | — | — | — | +81.1 (0.0391) | 0.0 | 100.0% | 2.20 |
| Adaptive-ALNS (Full) | 0.24949 ± 0.05049 | — | -116.6 [-162.2,-73.5] (0.0254) | -1.53 | -35.4 (0.42) | 18.5 | 100.0% | 7.30 |
| Unguided A-BSRR | 0.26049 ± 0.05276 | — | -6.6 [-13.1,-1.1] (0.0977) | -0.63 | +74.6 (0.0391) | 0.0 | 100.0% | 2.80 |
| Static-Prior DyNA | 0.26163 ± 0.05306 | 0.00037 | +4.9 [+0.9,+9.0] (0.105) | +0.70 | +86.0 (0.0391) | 0.0 | 100.0% | 1.60 |
| Random-LNS (No-Op3) | 0.25138 ± 0.04826 | — | -97.6 [-159.8,-47.9] (0.0254) | -1.02 | -16.5 (1) | 20.2 | 100.0% | 6.50 |
| Heuristic-ALNS (No-Op3) | 0.24855 ± 0.04853 | — | -126.0 [-170.8,-79.9] (0.0254) | -1.62 | -44.8 (0.117) | 22.3 | 100.0% | 8.30 |
| AG-LNS (UU) | 0.25303 ± 0.05114 | — | -81.1 [-124.9,-44.2] (0.0254) | -1.17 | — | 19.8 | 100.0% | 5.90 |
| Hybrid-Spec-MLP | 0.25069 ± 0.05038 | 0.00112 | -104.5 [-176.1,-43.7] (0.0254) | -0.92 | -23.4 (1) | 19.4 | 100.0% | 6.55 |
| Hybrid-Spec-Static | 0.25060 ± 0.05058 | 0.00069 | -105.5 [-178.3,-44.9] (0.0254) | -0.92 | -24.4 (1) | 18.7 | 100.0% | 6.80 |
| Hybrid-Spec-GNN | 0.24907 ± 0.04939 | 0.00062 | -120.8 [-206.2,-49.0] (0.0254) | -0.90 | -39.7 (1) | 18.4 | 100.0% | 7.65 |

### Table 1.11 Vortex25_Fresh_2s (n=20, budget=2.0s, Friedman χ²=176.66, p=8.153e-31, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (instance: bp, 95% CI, Holm-p) | $d_z$ | vs UU (instance: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.48011 ± 0.08711 | — | -1294.1 [-1527.0,-1088.4] (2.48e-05) | -2.53 | -1345.8 (2.48e-05) | 0.0 | 100.0% | 13.50 |
| DACS | 0.49454 ± 0.09622 | — | -1149.7 [-1329.5,-988.5] (2.48e-05) | -2.90 | -1201.4 (2.48e-05) | 0.0 | 100.0% | 13.15 |
| NGASP (TEVC'26) | 0.51061 ± 0.09505 | 0.00932 | -989.0 [-1140.1,-857.7] (2.48e-05) | -3.00 | -1040.7 (2.48e-05) | 0.0 | 100.0% | 12.35 |
| Classical FAB-Pointwise | 0.59211 ± 0.09678 | — | -174.0 [-239.3,-115.5] (2.48e-05) | -1.21 | -225.7 (2.48e-05) | 0.0 | 100.0% | 11.00 |
| Classical FAB-DP | 0.60951 ± 0.09793 | — | — | — | -51.7 (0.00355) | 0.0 | 100.0% | 8.45 |
| Adaptive-ALNS (Full) | 0.61475 ± 0.09782 | — | +52.4 [+24.9,+79.2] (0.00258) | +0.82 | +0.7 (1) | 71.5 | 100.0% | 5.05 |
| Unguided A-BSRR | 0.61415 ± 0.09953 | — | +46.4 [+22.4,+72.3] (0.00726) | +0.79 | -5.4 (1) | 0.0 | 100.0% | 5.75 |
| Static-Prior DyNA | 0.61580 ± 0.09785 | 0.00054 | +62.9 [+37.6,+89.6] (0.000944) | +1.04 | +11.1 (1) | 0.0 | 100.0% | 5.10 |
| Random-LNS (No-Op3) | 0.61391 ± 0.09747 | — | +44.0 [+19.3,+70.7] (0.0194) | +0.74 | -7.7 (1) | 76.5 | 100.0% | 5.65 |
| Heuristic-ALNS (No-Op3) | 0.61512 ± 0.09813 | — | +56.0 [+28.5,+83.5] (0.00726) | +0.87 | +4.3 (1) | 68.9 | 100.0% | 4.85 |
| AG-LNS (UU) | 0.61469 ± 0.09865 | — | +51.7 [+27.5,+76.6] (0.00276) | +0.89 | — | 72.4 | 100.0% | 5.55 |
| Hybrid-Spec-MLP | 0.61389 ± 0.09659 | 0.00055 | +43.8 [+10.4,+75.6] (0.0321) | +0.58 | -8.0 (1) | 74.9 | 100.0% | 5.10 |
| Hybrid-Spec-Static | 0.61382 ± 0.09639 | 0.00082 | +43.0 [+7.7,+75.5] (0.0321) | +0.54 | -8.7 (1) | 74.6 | 100.0% | 4.65 |
| Hybrid-Spec-GNN | 0.61401 ± 0.09706 | 0.00119 | +45.0 [+9.0,+79.6] (0.0321) | +0.54 | -6.7 (1) | 70.3 | 100.0% | 4.85 |

### Table 1.12 DEM25_Fresh_2s (n=20, budget=2.0s, Friedman χ²=178.21, p=3.931e-31, p_perm=1.00e-05)

| Method | Mean ± InstSD | SeedStd | vs FAB-DP (instance: bp, 95% CI, Holm-p) | $d_z$ | vs UU (instance: bp, Holm-p) | LNS Steps | Feas | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.57770 ± 0.13495 | — | -1141.2 [-1412.1,-895.0] (2.48e-05) | -1.86 | -1173.9 (2.48e-05) | 0.0 | 100.0% | 13.15 |
| DACS | 0.56487 ± 0.14859 | — | -1269.5 [-1629.9,-933.2] (2.48e-05) | -1.55 | -1302.3 (2.48e-05) | 0.0 | 100.0% | 13.25 |
| NGASP (TEVC'26) | 0.57872 ± 0.14541 | 0.01233 | -1131.0 [-1448.5,-827.8] (2.48e-05) | -1.55 | -1163.8 (2.48e-05) | 0.0 | 100.0% | 12.60 |
| Classical FAB-Pointwise | 0.63360 ± 0.13446 | — | -582.2 [-788.0,-401.4] (2.48e-05) | -1.27 | -614.9 (2.48e-05) | 0.0 | 100.0% | 11.00 |
| Classical FAB-DP | 0.69183 ± 0.11835 | — | — | — | -32.7 (0.123) | 0.0 | 100.0% | 8.60 |
| Adaptive-ALNS (Full) | 0.69591 ± 0.11785 | — | +40.8 [+16.7,+69.0] (0.00845) | +0.66 | +8.1 (1) | 64.6 | 100.0% | 5.10 |
| Unguided A-BSRR | 0.69264 ± 0.11768 | — | +8.2 [-8.4,+23.6] (0.106) | +0.22 | -24.5 (1) | 0.0 | 100.0% | 5.80 |
| Static-Prior DyNA | 0.69317 ± 0.11779 | 0.00069 | +13.5 [-10.2,+35.7] (0.106) | +0.25 | -19.3 (1) | 0.0 | 100.0% | 4.80 |
| Random-LNS (No-Op3) | 0.69614 ± 0.11758 | — | +43.1 [+22.7,+67.4] (0.000504) | +0.81 | +10.4 (1) | 75.6 | 100.0% | 4.40 |
| Heuristic-ALNS (No-Op3) | 0.69517 ± 0.11812 | — | +33.4 [+12.8,+58.5] (0.0108) | +0.61 | +0.7 (1) | 70.0 | 100.0% | 5.55 |
| AG-LNS (UU) | 0.69510 ± 0.11804 | — | +32.7 [+6.5,+61.0] (0.0408) | +0.51 | — | 72.8 | 100.0% | 5.50 |
| Hybrid-Spec-MLP | 0.69614 ± 0.11773 | 0.00024 | +43.1 [+19.2,+71.5] (0.000504) | +0.69 | +10.4 (1) | 70.7 | 100.0% | 4.45 |
| Hybrid-Spec-Static | 0.69585 ± 0.11774 | 0.00028 | +40.2 [+15.8,+69.1] (0.0029) | +0.63 | +7.5 (1) | 69.5 | 100.0% | 5.45 |
| Hybrid-Spec-GNN | 0.69585 ± 0.11801 | 0.00052 | +40.2 [+18.8,+65.8] (0.000429) | +0.72 | +7.5 (1) | 67.5 | 100.0% | 5.35 |

## Table 1B. Same-Batch Real-DEM Terrain Occlusion Counterfactual (`DEM-Aware` vs `Flat-Blind`)

> *Inference hierarchy*: Crop-level (`n=5`, exact two-sided Wilcoxon, min `p=0.0625`) is **PRIMARY**; instance-level (`n=15`, within-tile correlated) is **supplementary**.

| Suite | Method | DEM-Aware COS | Flat-Blind Raw | Flat-Blind Reopt | Wasted Effort (%) | Gain vs Raw: PRIMARY n=5 crops (bp, p) / supp. n=15 (bp, p) | Gain vs Reopt: n=5 crops / supp. n=15 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Real-A_2s | AG-LNS (UU) | 0.65812 | 0.62458 | 0.64830 | 20.4% | +335.5 (p=0.0625) / +335.5 (p=0.00201) | +98.2 (p=0.312) / +98.2 (p=0.073) |
| Real-A_2s | Classical FAB-DP | 0.65813 | 0.62716 | 0.64763 | 21.1% | +309.7 (p=0.0625) / +309.7 (p=0.00262) | +105.1 (p=0.438) / +105.1 (p=0.0413) |
| Real-A_4s | AG-LNS (UU) | 0.66488 | 0.63506 | 0.65750 | 20.1% | +298.2 (p=0.0625) / +298.2 (p=0.00116) | +73.8 (p=0.625) / +73.8 (p=0.135) |
| Real-A_4s | Classical FAB-DP | 0.66055 | 0.63228 | 0.65175 | 21.7% | +282.7 (p=0.0625) / +282.7 (p=0.00153) | +88.0 (p=0.312) / +88.0 (p=0.107) |
| Real-B_2s | AG-LNS (UU) | 0.64243 | 0.63281 | 0.63698 | 5.4% | +96.2 (p=0.188) / +96.2 (p=0.121) | +54.5 (p=0.312) / +54.5 (p=0.359) |
| Real-B_2s | Classical FAB-DP | 0.63734 | 0.63108 | 0.63465 | 5.4% | +62.6 (p=0.188) / +62.6 (p=0.0181) | +26.9 (p=0.312) / +26.9 (p=0.135) |
| Real-B_4s | AG-LNS (UU) | 0.64756 | 0.64537 | 0.64891 | 5.6% | +21.9 (p=0.625) / +21.9 (p=0.524) | -13.5 (p=0.812) / -13.5 (p=0.679) |
| Real-B_4s | Classical FAB-DP | 0.64339 | 0.63543 | 0.63875 | 5.4% | +79.7 (p=0.125) / +79.7 (p=0.0302) | +46.4 (p=0.312) / +46.4 (p=0.135) |
| Real-C_2s | AG-LNS (UU) | 0.58936 | 0.57635 | 0.58618 | 10.1% | +130.1 (p=0.0625) / +130.1 (p=0.000122) | +31.7 (p=0.0625) / +31.7 (p=0.073) |
| Real-C_2s | Classical FAB-DP | 0.58572 | 0.56809 | 0.57783 | 11.3% | +176.3 (p=0.0625) / +176.3 (p=0.000305) | +78.9 (p=0.0625) / +78.9 (p=0.00836) |
| Real-C_4s | AG-LNS (UU) | 0.59289 | 0.58032 | 0.58993 | 10.0% | +125.7 (p=0.0625) / +125.7 (p=0.000305) | +29.6 (p=0.0625) / +29.6 (p=0.0151) |
| Real-C_4s | Classical FAB-DP | 0.58743 | 0.57160 | 0.58043 | 10.7% | +158.3 (p=0.0625) / +158.3 (p=0.000122) | +70.0 (p=0.0625) / +70.0 (p=0.00061) |

## Table 4. Summary of Mean Leads vs Holm-Significant Leads Across 12 Suites (Primary vs `FAB-DP`, Secondary vs `UU` & `Random`)

> *Important*: 12 suites include repeated Real-DEM tiles at 2s/4s and both original & fresh synthetic suites; they are **not** 12 independent geographic regions. For Real-DEM, **crop-level (`n=5`, min exact two-sided `p=0.0625`) is PRIMARY**, so `0/6` Real-DEM crop-level contrasts can reach `<0.05`. `AG-LNS (UU)` and `Random-LNS (No-Op3)` have identical uniform sampling distributions under `op3_mode=disable` (implementation-consistency / CRN-parity control).

| Method | Mean > FAB-DP | Sig > FAB-DP (6 synth inst) | Sig > FAB-DP (6 Real crop, PRIMARY) | Sig > FAB-DP (6 Real inst, supp.) | Mean > UU | Sig > UU (primary unit) | Mean > Random | Sig > Random (primary unit) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CMV (ESWA'26) | 0/12 | 0/6 (loss 6) | 0/6 (loss 0) | 0/6 (loss 6) | 0/12 | 0/12 (loss 6) | 0/12 | 0/12 |
| DACS | 0/12 | 0/6 (loss 6) | 0/6 (loss 0) | 0/6 (loss 6) | 0/12 | 0/12 (loss 6) | 0/12 | 0/12 |
| NGASP (TEVC'26) | 0/12 | 0/6 (loss 6) | 0/6 (loss 0) | 0/6 (loss 6) | 0/12 | 0/12 (loss 6) | 0/12 | 0/12 |
| Classical FAB-Pointwise | 0/12 | 0/6 (loss 6) | 0/6 (loss 0) | 0/6 (loss 6) | 0/12 | 0/12 (loss 6) | 0/12 | 0/12 |
| Adaptive-ALNS (Full) | 10/12 | 4/6 (loss 1) | 0/6 (loss 0) | 3/6 (loss 0) | 6/12 | 0/12 (loss 0) | 4/12 | 0/12 |
| Unguided A-BSRR | 4/12 | 2/6 (loss 0) | 0/6 (loss 0) | 0/6 (loss 0) | 1/12 | 1/12 (loss 0) | 2/12 | 1/12 |
| Static-Prior DyNA | 5/12 | 1/6 (loss 0) | 0/6 (loss 0) | 0/6 (loss 0) | 2/12 | 1/12 (loss 1) | 2/12 | 1/12 |
| Random-LNS (No-Op3) | 11/12 | 4/6 (loss 1) | 0/6 (loss 0) | 4/6 (loss 0) | 7/12 | 0/12 (loss 0) | 0/12 | 0/12 |
| Heuristic-ALNS (No-Op3) | 11/12 | 4/6 (loss 1) | 0/6 (loss 0) | 6/6 (loss 0) | 9/12 | 0/12 (loss 0) | 8/12 | 0/12 |
| AG-LNS (UU) | 10/12 | 4/6 (loss 1) | 0/6 (loss 0) | 3/6 (loss 0) | 0/12 | 0/12 (loss 0) | 5/12 | 0/12 |
| Hybrid-Spec-MLP | 11/12 | 4/6 (loss 1) | 0/6 (loss 0) | 3/6 (loss 0) | 5/12 | 0/12 (loss 0) | 3/12 | 0/12 |
| Hybrid-Spec-Static | 11/12 | 4/6 (loss 1) | 0/6 (loss 0) | 2/6 (loss 0) | 6/12 | 0/12 (loss 0) | 2/12 | 0/12 |
| Hybrid-Spec-GNN | 10/12 | 4/6 (loss 1) | 0/6 (loss 0) | 2/6 (loss 0) | 4/12 | 0/12 (loss 0) | 3/12 | 0/12 |

## Table 4B. Verified Paired Significance Against All 4 External Baselines (`CMV`, `DACS`, `NGASP`, `FAB-Pointwise`)

> Each cell reports `(6 synth inst sig / 6 Real crop PRIMARY sig / 6 Real inst supp. sig)` and the minimum unadjusted/Holm-adjusted win counts using direct paired two-sided Wilcoxon tests from `paired_contrasts.csv` (Holm adjusted within each `(suite, unit, external_ref)` family of 13 comparators). For Real-DEM `n=5` crops, min exact two-sided `p=0.0625`, so the exact `Real crop` raw-p range is also noted.

| LNS Variant | vs CMV (synth / R-crop / R-inst) | vs DACS (synth / R-crop / R-inst) | vs NGASP (synth / R-crop / R-inst) | vs FAB-Pointwise (synth / R-crop / R-inst) | Real-crop all W/T/L=5/0/0? (max raw p) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Adaptive-ALNS (Full) | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | Yes (max p=0.0625) |
| Random-LNS (No-Op3) | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | Yes (max p=0.0625) |
| Heuristic-ALNS (No-Op3) | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | Yes (max p=0.0625) |
| AG-LNS (UU) | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | Yes (max p=0.0625) |
| Hybrid-Spec-MLP | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | Yes (max p=0.0625) |
| Hybrid-Spec-Static | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | Yes (max p=0.0625) |
| Hybrid-Spec-GNN | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | 6/6 / 0/6 / 6/6 | Yes (max p=0.0625) |

## Table 5. End-to-End Return-Time Overrun Summary Across All 12 Suites (Non-Preemptive Numba Tails)

| Method | Median Overrun (ms) | p95 Overrun (ms) | Max Overrun (ms) |
| :--- | :---: | :---: | :---: |
| CMV (ESWA'26) | 0.0 | 0.0 | 0.0 |
| DACS | 1.7 | 14.8 | 36.0 |
| NGASP (TEVC'26) | 2.2 | 13.0 | 30.8 |
| Classical FAB-Pointwise | 2.7 | 20.8 | 89.0 |
| Classical FAB-DP | 8.1 | 84.6 | 323.2 |
| Adaptive-ALNS (Full) | 5.2 | 32.9 | 269.6 |
| Unguided A-BSRR | 19.7 | 569.2 | 1204.8 |
| Static-Prior DyNA | 26.4 | 1016.6 | 1656.1 |
| Random-LNS (No-Op3) | 5.2 | 34.5 | 182.2 |
| Heuristic-ALNS (No-Op3) | 5.2 | 40.7 | 199.2 |
| AG-LNS (UU) | 5.3 | 37.8 | 331.2 |
| Hybrid-Spec-MLP | 5.0 | 33.5 | 181.9 |
| Hybrid-Spec-Static | 5.0 | 38.8 | 269.9 |
| Hybrid-Spec-GNN | 5.2 | 36.9 | 324.2 |

## Table 6. Small-Scale MILP Optimality Gap Verification (Unified Verified 15/15 Optima & Dual Upper Bounds)

> *Unified statistical definition*: Re-running `solve_exact_milp` (`time_limit=180s`, `mip_rel_gap=1e-6`) certifies **15/15 global optima on BOTH `Table 1A` and `Table 1B`** (resolving the prior `Table 1B` instance `13` incumbent `0.220362 → 0.222278`, proven in `30.6s`). Every method (archived and Stage-3) is now scored with **identical formulas**: `Proven Gap` averages `100*(OPT_i - x_i)/OPT_i` over certified optimal instances (`15/15`), and `Dual Gap` averages `100*(UB_i - x_i)/UB_i` over all `15` instances against HiGHS dual upper bounds `UB_i`.

### Table1A_MILP_5x5_K1_T5_Q2 (Verified 15/15 proven optimal, mean UB=0.19434)

| Method | Mean COS ± Std | Proven Gap (15/15) | Dual Gap (All 15) | Time (s) | Feasible | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact MILP (Verified 15/15) | 0.19434 ± 0.03788 | 0.00% | 0.00% | 13.292 | 100.0% | MILP-verify (180s) |
| Exact MILP (arch. 30s) | 0.19434 ± 0.03788 | 0.00% | 0.00% | 10.387 | 100.0% | archived `final_journal` |
| CMV (ESWA'26) | 0.17267 ± 0.03837 | 11.41% | 11.41% | 0.001 | 100.0% | archived `final_journal` |
| PDG | 0.19336 ± 0.03796 | 0.52% | 0.52% | 0.006 | 100.0% | archived `final_journal` |
| DACS | 0.19387 ± 0.03795 | 0.25% | 0.25% | 0.042 | 100.0% | archived `final_journal` |
| NGASP (TEVC'26) | 0.19392 ± 0.03794 | 0.23% | 0.23% | 0.056 | 100.0% | archived `final_journal` |
| Unguided A-BSRR | 0.19434 ± 0.03788 | 0.00% | 0.00% | 0.070 | 100.0% | archived `final_journal` |
| Static-Prior DyNA | 0.19434 ± 0.03788 | 0.00% | 0.00% | 0.077 | 100.0% | archived `final_journal` |
| Classical FAB-DP | 0.19434 ± 0.03788 | 0.00% | 0.00% | 0.001 | 100.0% | Stage-3 (`R=3`) |
| Adaptive-ALNS (Full) | 0.19434 ± 0.03788 | 0.00% | 0.00% | 0.026 | 100.0% | Stage-3 (`R=3`) |
| AG-LNS (UU) | 0.19434 ± 0.03788 | 0.00% | 0.00% | 0.023 | 100.0% | Stage-3 (`R=3`) |

### Table1B_MILP_5x5_K2_T4_Q1 (Verified 15/15 proven optimal, mean UB=0.20507)

| Method | Mean COS ± Std | Proven Gap (15/15) | Dual Gap (All 15) | Time (s) | Feasible | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact MILP (Verified 15/15) | 0.20507 ± 0.05695 | 0.00% | 0.00% | 14.630 | 100.0% | MILP-verify (180s) |
| Exact MILP (arch. 30s) | 0.20494 ± 0.05691 | 0.06% | 0.06% | 10.820 | 100.0% | archived `final_journal` |
| CMV (ESWA'26) | 0.17145 ± 0.04994 | 16.24% | 16.24% | 0.001 | 100.0% | archived `final_journal` |
| PDG | 0.20304 ± 0.05679 | 1.00% | 1.00% | 0.008 | 100.0% | archived `final_journal` |
| DACS | 0.20435 ± 0.05667 | 0.33% | 0.33% | 0.066 | 100.0% | archived `final_journal` |
| NGASP (TEVC'26) | 0.20427 ± 0.05671 | 0.37% | 0.37% | 0.091 | 100.0% | archived `final_journal` |
| Unguided A-BSRR | 0.20505 ± 0.05697 | 0.01% | 0.01% | 0.066 | 100.0% | archived `final_journal` |
| Static-Prior DyNA | 0.20435 ± 0.05664 | 0.31% | 0.31% | 0.075 | 100.0% | archived `final_journal` |
| Classical FAB-DP | 0.20370 ± 0.05650 | 0.61% | 0.61% | 0.002 | 100.0% | Stage-3 (`R=3`) |
| Adaptive-ALNS (Full) | 0.20502 ± 0.05695 | 0.03% | 0.03% | 0.027 | 100.0% | Stage-3 (`R=3`) |
| AG-LNS (UU) | 0.20485 ± 0.05681 | 0.09% | 0.09% | 0.023 | 100.0% | Stage-3 (`R=3`) |

## Tables 2 & 3 & Incremental Microbenchmark

- **Table 2 (Core Component Ablation under Frozen `UU`)**: see [core_ablation_report.md](stage1_2/core_ablation_report.md)
- **Table 3 (Strict 2×2 Factorized LNS Ablation `UU/AU/UA/AA` & Diversity)**: see [factor_2x2_report.md](stage1_2/factor_2x2_report.md)
- **Incremental Evaluation Microbenchmark**: see [inc_microbench.json](stage1_2/inc_microbench.json)

