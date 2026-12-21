# Isolated Paired Check: True `086d3e0` vs `F_sw1_f45_p1` (`d81c8c0`) vs `cur_f15_p0_naive` (`d81c8c0`)

- Order: block-randomized `[true_086d3e0, cur_f15_p0_naive, hybrid_f45_p1]` inside every `(instance, rep)`.
- Execution: persistent single-threaded workers (`OMP_NUM_THREADS=1`), one active solve at a time per suite coordinator.

| Suite | Unit | `086d3e0` COS | `cur_f15_p0_naive` | `Hybrid` (`F_sw1_f45_p1`) | `cur_naive − 086d3e0` (bp, p) | `Hybrid − 086d3e0` (bp, 95% CI, W/T/L, raw p, Holm p) | Feas% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ZeroShot_100x100_8s | inst n=10 | 0.25189 | 0.25144 | 0.25924 | -4.56 (p=0.2754) | +73.48 ([+40.7,+114.1], 10/0/0, p=0.001953, hp=0.01172) | 100.0% |
| Fresh_100x100_8s | inst n=15 | 0.22756 | 0.22798 | 0.23852 | +4.18 (p=0.06404) | +109.64 ([+77.0,+146.1], 15/0/0, p=6.104e-05, hp=0.0004272) | 100.0% |
| Smooth64_5s | inst n=12 | 0.51384 | 0.51233 | 0.51410 | -15.08 (p=0.1141) | +2.55 ([-17.3,+22.4], 6/0/6, p=0.791, hp=1) | 100.0% |
| Vortex25_2s | inst n=20 | 0.63753 | 0.63740 | 0.63708 | -1.31 (p=0.8405) | -4.53 ([-21.2,+11.0], 13/0/7, p=0.9854, hp=1) | 100.0% |
| DEM25_2s | inst n=20 | 0.68920 | 0.68913 | 0.68895 | -0.73 (p=0.6475) | -2.49 ([-11.7,+4.4], 7/0/13, p=0.6215, hp=1) | 100.0% |
| Real-A_2s | crop n=5 | 0.65867 | 0.65867 | 0.66067 | -0.01 (p=0.8125) | +19.95 ([-10.7,+54.5], 4/0/1, p=0.4375, hp=1) | 100.0% |
| Real-C_2s | crop n=5 | 0.58742 | 0.58737 | 0.59015 | -0.45 (p=0.625) | +27.35 ([+6.7,+54.6], 4/0/1, p=0.125, hp=0.625) | 100.0% |
