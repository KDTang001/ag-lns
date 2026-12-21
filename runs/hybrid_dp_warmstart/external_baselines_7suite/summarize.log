# Streamlined Same-Batch External Baseline Comparison (7 Suites, 5 Methods)

- **Methods** (each retains its own configuration; zero cross-batch splicing): `Hybrid-DP-LNS` (frozen `F_sw1_f45_p1`, `R=3`), `Classical FAB-DP` (`R=3`), `CMV (ESWA'26)` (deterministic `R=1`), `DACS` (`R=3`), `NGASP (TEVC'26)` (4 training seeds `{101,202,303,404}` averaged per instance).
- **Protocol**: single-threaded (`OMP_NUM_THREADS=1`), explicit Numba+CUDA warmup, block-randomized order inside `(instance, rep)`, strict pre-deadline `COS`, independent post-solve feasibility audit.
- **Real-DEM primary unit**: `n=5` crops (min exact two-sided Wilcoxon `p=0.0625`); `n=15` instances reported in JSON as supplementary.

| Suite | Unit | `Hybrid-DP-LNS` | `FAB-DP` | `CMV` | `DACS` | `NGASP` | Friedman p | `H−FAB` (bp, hp) | `H−CMV` (bp, hp) | `H−DACS` (bp, hp) | `H−NGASP` (bp, hp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ZeroShot_100x100_8s | inst n=10 | **0.25910** | 0.26036 | 0.19926 | 0.09696 | 0.09278 | 1.12e-07 | -12.7 (0.0645) | +598.4 (0.00781) | +1621.4 (0.00781) | +1663.1 (0.00781) |
| Fresh_100x100_8s | inst n=15 | **0.23782** | 0.23782 | 0.17877 | 0.07352 | 0.06889 | 1.76e-11 | -0.1 (0.389) | +590.4 (0.000244) | +1642.9 (0.000244) | +1689.2 (0.000244) |
| Smooth64_5s | inst n=12 | **0.51368** | 0.51302 | 0.41329 | 0.35028 | 0.33754 | 1.42e-08 | +6.6 (0.424) | +1003.9 (0.00195) | +1634.0 (0.00195) | +1761.3 (0.00195) |
| Vortex25_2s | inst n=20 | **0.63584** | 0.63179 | 0.48654 | 0.50694 | 0.50216 | 1.56e-12 | +40.5 (0.0153) | +1493.0 (7.63e-06) | +1288.9 (7.63e-06) | +1336.8 (7.63e-06) |
| DEM25_2s | inst n=20 | **0.68822** | 0.68631 | 0.57137 | 0.54356 | 0.54004 | 4.34e-13 | +19.1 (0.00271) | +1168.5 (7.63e-06) | +1446.6 (7.63e-06) | +1481.8 (7.63e-06) |
| Real-A_2s | crop n=5 | **0.65902** | 0.65085 | 0.56919 | 0.53977 | 0.53631 | 0.00119 | +81.7 (0.25) | +898.3 (0.25) | +1192.5 (0.25) | +1227.1 (0.25) |
| Real-C_2s | crop n=5 | **0.58903** | 0.58412 | 0.47483 | 0.45161 | 0.44539 | 0.00159 | +49.1 (0.25) | +1142.0 (0.25) | +1374.2 (0.25) | +1436.4 (0.25) |

## Pooled Return-Time Overrun & Feasibility (7 Suites Pooled)

| Method | Median Overrun (ms) | p95 Overrun (ms) | Max Overrun (ms) | Feas% |
| :--- | :---: | :---: | :---: | :---: |
| Hybrid-DP-LNS | 12.3 | 135.4 | 322.2 | 100.0% |
| Classical FAB-DP | 18.0 | 211.9 | 357.9 | 100.0% |
| CMV (ESWA'26) | 0.0 | 0.0 | 0.0 | 100.0% |
| DACS | 3.1 | 26.0 | 33.7 | 100.0% |
| NGASP (TEVC'26) | 3.2 | 25.7 | 30.2 | 100.0% |
