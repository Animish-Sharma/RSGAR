# Severity maps on real non-test pairs

Created 2026-11-12T22:29:41. Sets: held-out real fold (`realval`, 30 pairs of Nature-train / Zhang-train) and `openrr_dev` (100 pairs, OpenRR-5k val_0001..0100). No test set (SIR2, Real20, Nature-test, OpenRR 101-300, synthetic test) was read. Images at 512 px (longer side).

## Map quality against the real-pair target

Per-image means on the registration's fully valid interior box; recall and FP pooled over pixels. `pair_target` is the old reference `pair_severity_target(I, T)` scored against the new one.

| Set | Map | PLCC | SROCC | AUROC-high | RMSE | bias | recall-high (pooled) | FP_clean (pooled) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| realval | classical | 0.105 | 0.144 | 0.560 (n=28) | 0.363 | -0.213 | 0.174 | 0.051 |
| realval | synthetic | 0.211 | 0.233 | 0.644 (n=28) | 0.286 | -0.139 | 0.323 | 0.110 |
| realval | real_r1 | 0.296 | 0.297 | 0.697 (n=28) | 0.266 | -0.036 | 0.549 | 0.243 |
| realval | real_r2 | 0.300 | 0.329 | 0.686 (n=28) | 0.247 | -0.030 | 0.617 | 0.210 |
| realval | real_r3 | 0.326 | 0.342 | 0.709 (n=28) | 0.265 | -0.017 | 0.602 | 0.241 |
| realval | pair_target | 0.820 | 0.709 | 0.963 (n=28) | 0.094 | -0.006 | 0.936 | 0.053 |
| openrr_dev | classical | 0.370 | 0.344 | 0.722 (n=92) | 0.183 | -0.066 | 0.179 | 0.011 |
| openrr_dev | synthetic | 0.445 | 0.405 | 0.814 (n=92) | 0.204 | -0.000 | 0.117 | 0.108 |
| openrr_dev | real_r1 | 0.504 | 0.468 | 0.842 (n=92) | 0.200 | 0.058 | 0.295 | 0.187 |
| openrr_dev | real_r2 | 0.542 | 0.515 | 0.864 (n=92) | 0.211 | 0.067 | 0.338 | 0.166 |
| openrr_dev | real_r3 | 0.562 | 0.520 | 0.873 (n=92) | 0.202 | 0.059 | 0.437 | 0.156 |
| openrr_dev | pair_target | 0.939 | 0.764 | 0.998 (n=92) | 0.069 | -0.030 | 0.719 | 0.000 |

### Same maps against the old pair target (for comparison)

| Set | Map | PLCC | SROCC | AUROC-high | RMSE | bias | recall-high (pooled) | FP_clean (pooled) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| realval | classical | 0.039 | 0.061 | 0.556 (n=26) | 0.363 | -0.207 | 0.160 | 0.073 |
| realval | synthetic | 0.137 | 0.157 | 0.647 (n=26) | 0.294 | -0.133 | 0.313 | 0.147 |
| realval | real_r1 | 0.228 | 0.234 | 0.694 (n=26) | 0.282 | -0.030 | 0.519 | 0.288 |
| realval | real_r2 | 0.220 | 0.245 | 0.674 (n=26) | 0.263 | -0.024 | 0.585 | 0.263 |
| realval | real_r3 | 0.259 | 0.289 | 0.692 (n=26) | 0.281 | -0.011 | 0.567 | 0.283 |
| openrr_dev | classical | 0.342 | 0.353 | 0.723 (n=90) | 0.154 | -0.036 | 0.212 | 0.018 |
| openrr_dev | synthetic | 0.364 | 0.331 | 0.798 (n=90) | 0.193 | 0.029 | 0.127 | 0.125 |
| openrr_dev | real_r1 | 0.404 | 0.368 | 0.829 (n=90) | 0.207 | 0.088 | 0.302 | 0.219 |
| openrr_dev | real_r2 | 0.439 | 0.403 | 0.852 (n=90) | 0.219 | 0.097 | 0.345 | 0.198 |
| openrr_dev | real_r3 | 0.466 | 0.428 | 0.861 (n=90) | 0.211 | 0.089 | 0.453 | 0.186 |

## Restoration (RSGAR, learned maps at the existing learned operating point)

Operating point of the learned maps: {'severity_floor': 0.4, 'dcp_power': 2.0, 'high_operator': 'native'}. Classical arm at the base config's own operating point; `rsgar_classical_at_learned_op` is the classical map at the learned point. Oracle arms use the clean image (upper bounds). Masks: `masked` / `outside` = `|I - T| > 5/255`; `tgt_in` / `tgt_out` = real target >= 0.25.

| Set | Arm | n | PSNR | minus input | PSNR masked | minus input | PSNR outside | minus input | PSNR tgt_in | minus input | PSNR tgt_out | minus input | worse > 1 dB | better > 0.5 dB | within 0.05 dB | worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| realval | input | 30 | 20.45 | 0.00 | 19.40 | 0.00 | 40.42 | 0.00 | 16.71 | 0.00 | 25.92 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| realval | rsgar_classical | 30 | 20.00 | -0.45 | 19.24 | -0.16 | 35.73 | -4.69 | 16.30 | -0.41 | 25.34 | -0.58 | 0.10 | 0.03 | 0.63 | -8.72 |
| realval | rsgar_classical_at_learned_op | 30 | 20.02 | -0.43 | 19.25 | -0.15 | 36.09 | -4.33 | 16.29 | -0.41 | 25.39 | -0.53 | 0.10 | 0.00 | 0.70 | -8.71 |
| realval | rsgar_oracle_pair | 30 | 22.70 | 2.26 | 21.67 | 2.27 | 39.43 | -0.99 | 19.30 | 2.59 | 26.03 | 0.11 | 0.00 | 0.70 | 0.10 | -0.04 |
| realval | rsgar_oracle_real | 30 | 22.69 | 2.24 | 21.68 | 2.28 | 38.25 | -2.17 | 19.30 | 2.59 | 26.14 | 0.22 | 0.00 | 0.73 | 0.03 | -0.48 |
| realval | rsgar_real_r1 | 30 | 20.57 | 0.12 | 19.60 | 0.20 | 36.32 | -4.10 | 16.92 | 0.22 | 25.76 | -0.16 | 0.03 | 0.13 | 0.53 | -1.13 |
| realval | rsgar_real_r2 | 30 | 20.67 | 0.23 | 19.80 | 0.40 | 35.63 | -4.79 | 17.03 | 0.32 | 25.68 | -0.25 | 0.03 | 0.17 | 0.53 | -1.46 |
| realval | rsgar_real_r3 | 30 | 20.49 | 0.04 | 19.78 | 0.38 | 34.89 | -5.53 | 16.95 | 0.24 | 25.25 | -0.67 | 0.10 | 0.17 | 0.50 | -3.80 |
| realval | rsgar_synthetic | 30 | 20.49 | 0.04 | 19.46 | 0.06 | 38.49 | -1.93 | 16.75 | 0.04 | 25.94 | 0.02 | 0.00 | 0.03 | 0.80 | -0.14 |
| openrr_dev | input | 100 | 26.20 | 0.00 | 24.20 | 0.00 | 40.08 | 0.00 | 17.63 | 0.00 | 30.95 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| openrr_dev | rsgar_classical | 100 | 26.37 | 0.17 | 24.42 | 0.22 | 38.55 | -1.53 | 18.00 | 0.37 | 30.68 | -0.27 | 0.01 | 0.14 | 0.41 | -4.47 |
| openrr_dev | rsgar_classical_at_learned_op | 100 | 26.32 | 0.12 | 24.37 | 0.16 | 38.75 | -1.33 | 17.92 | 0.29 | 30.71 | -0.25 | 0.01 | 0.11 | 0.45 | -4.26 |
| openrr_dev | rsgar_oracle_pair | 100 | 27.69 | 1.49 | 25.71 | 1.51 | 39.37 | -0.71 | 19.94 | 2.31 | 30.86 | -0.09 | 0.00 | 0.63 | 0.12 | -0.22 |
| openrr_dev | rsgar_oracle_real | 100 | 27.61 | 1.41 | 25.64 | 1.44 | 38.73 | -1.35 | 19.82 | 2.19 | 30.86 | -0.10 | 0.01 | 0.62 | 0.10 | -1.74 |
| openrr_dev | rsgar_real_r1 | 100 | 26.16 | -0.04 | 24.34 | 0.14 | 37.52 | -2.56 | 17.85 | 0.22 | 30.55 | -0.40 | 0.06 | 0.13 | 0.27 | -8.34 |
| openrr_dev | rsgar_real_r2 | 100 | 25.03 | -1.17 | 24.06 | -0.15 | 35.29 | -4.79 | 18.02 | 0.40 | 29.12 | -1.84 | 0.15 | 0.17 | 0.22 | -22.53 |
| openrr_dev | rsgar_real_r3 | 100 | 25.71 | -0.49 | 24.28 | 0.08 | 35.72 | -4.36 | 18.23 | 0.60 | 29.69 | -1.27 | 0.12 | 0.26 | 0.17 | -22.83 |
| openrr_dev | rsgar_synthetic | 100 | 25.89 | -0.31 | 24.25 | 0.05 | 37.78 | -2.30 | 17.71 | 0.09 | 30.40 | -0.56 | 0.08 | 0.05 | 0.47 | -13.07 |

Paired PSNR difference to the input (bootstrap CI and Wilcoxon p of `rsgar.evaluation.statistical_tests.paired_comparison`):

| Set | Arm | mean diff (dB) | 95 % CI | p |
|---|---|---:|---|---:|
| realval | rsgar_classical | -0.45 | [-1.18, 0.00] | 0.8236 |
| realval | rsgar_classical_at_learned_op | -0.43 | [-1.16, 0.01] | 0.8872 |
| realval | rsgar_oracle_pair | 2.26 | [1.31, 3.37] | 0.0000 |
| realval | rsgar_oracle_real | 2.24 | [1.30, 3.33] | 0.0000 |
| realval | rsgar_real_r1 | 0.12 | [-0.05, 0.31] | 0.1094 |
| realval | rsgar_real_r2 | 0.23 | [-0.07, 0.57] | 0.8236 |
| realval | rsgar_real_r3 | 0.04 | [-0.40, 0.45] | 0.4522 |
| realval | rsgar_synthetic | 0.04 | [0.00, 0.09] | 0.0293 |
| openrr_dev | rsgar_classical | 0.17 | [0.01, 0.33] | 0.5405 |
| openrr_dev | rsgar_classical_at_learned_op | 0.12 | [-0.02, 0.27] | 0.4171 |
| openrr_dev | rsgar_oracle_pair | 1.49 | [1.20, 1.80] | 0.0000 |
| openrr_dev | rsgar_oracle_real | 1.41 | [1.10, 1.73] | 0.0000 |
| openrr_dev | rsgar_real_r1 | -0.04 | [-0.28, 0.14] | 0.0982 |
| openrr_dev | rsgar_real_r2 | -1.17 | [-2.08, -0.39] | 0.8581 |
| openrr_dev | rsgar_real_r3 | -0.49 | [-1.24, 0.10] | 0.2235 |
| openrr_dev | rsgar_synthetic | -0.31 | [-0.67, -0.04] | 0.0008 |
