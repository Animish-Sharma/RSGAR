# Learned severity estimator: evaluation

Created 2026-11-12T11:17:33. Model `models/severity_unet.pt` (SHA-256 `538797c634cc761d`), 2524217 parameters, best epoch 15. Base config `configs/estimator_upgrades_pair.yaml`. Training and every selection used `data/synthetic/calib` only; the sets below are evaluation-only.

## Headline

Mean over images. `RSGAR learned` is the learned map at its own operating point (chosen on the calibration split); the control column is the learned map at the classical arm's operating point; the oracle column uses the clean image and is an upper bound.

### PSNR (dB)

| Set | n | Input | RSGAR classical | RSGAR learned | RSGAR oracle | Learned at classical op. point (control) |
|---|---:|---:|---:|---:|---:|---:|
| synthetic test | 120 | 20.39 | 21.30 | 21.26 | 24.08 | 21.59 |
| sir2_objects | 67 | 23.62 | 23.13 | 23.58 | 24.81 | 23.53 |
| sir2_postcard | 67 | 20.93 | 20.21 | 20.88 | 22.50 | 20.81 |
| sir2_wild | 19 | 27.11 | 26.96 | 27.11 | 28.03 | 27.06 |
| real20 | 20 | 19.00 | 19.17 | 19.11 | 21.41 | 19.14 |
| nature | 20 | 20.66 | 20.49 | 20.74 | 23.22 | 20.70 |
| sir2 (pooled) | 153 | 22.87 | 22.33 | 22.83 | 24.20 | 22.77 |
| all real (pooled) | 193 | 22.24 | 21.81 | 22.23 | 23.81 | 22.18 |

### PSNR_masked (dB)

| Set | n | Input | RSGAR classical | RSGAR learned | RSGAR oracle | Learned at classical op. point (control) |
|---|---:|---:|---:|---:|---:|---:|
| synthetic test | 120 | 17.65 | 18.94 | 18.58 | 21.36 | 18.95 |
| sir2_objects | 67 | 23.17 | 22.75 | 23.14 | 24.36 | 23.10 |
| sir2_postcard | 67 | 20.41 | 19.77 | 20.37 | 21.98 | 20.32 |
| sir2_wild | 19 | 25.05 | 24.97 | 25.05 | 25.98 | 25.04 |
| real20 | 20 | 18.35 | 18.58 | 18.47 | 20.77 | 18.51 |
| nature | 20 | 19.94 | 19.94 | 20.05 | 22.52 | 20.06 |
| sir2 (pooled) | 153 | 22.19 | 21.72 | 22.16 | 23.52 | 22.12 |
| all real (pooled) | 193 | 21.56 | 21.21 | 21.56 | 23.13 | 21.53 |

### Learned minus classical RSGAR (paired, cluster bootstrap)

| Set | PSNR diff (dB) | 95 % CI | sign-flip p | PSNR_masked diff (dB) | 95 % CI | sign-flip p |
|---|---:|---|---:|---:|---|---:|
| synthetic test | -0.04 | [-0.93, +0.88] | 0.689 | -0.36 | [-1.15, +0.47] | 0.204 |
| sir2_objects | +0.45 | [+0.17, +0.78] | 0.006 | +0.39 | [+0.14, +0.67] | 0.005 |
| sir2_postcard | +0.66 | [+0.17, +1.33] | 0.016 | +0.61 | [+0.15, +1.22] | 0.019 |
| sir2_wild | +0.15 | [-0.01, +0.46] | 0.979 | +0.08 | [-0.01, +0.24] | 0.956 |
| real20 | -0.06 | [-0.37, +0.19] | 0.715 | -0.11 | [-0.40, +0.12] | 0.466 |
| nature | +0.25 | [-0.21, +0.91] | 0.573 | +0.10 | [-0.22, +0.47] | 0.642 |
| sir2 (pooled) | +0.51 | [+0.25, +0.83] | 1.2e-04 | +0.45 | [+0.21, +0.74] | 1.4e-04 |
| all real (pooled) | +0.42 | [+0.20, +0.68] | 0.003 | +0.35 | [+0.16, +0.59] | 0.007 |

### Against the unchanged input (PSNR, paired, cluster bootstrap)

| Set | Classical minus input (dB) | 95 % CI | sign-flip p | Learned minus input (dB) | 95 % CI | sign-flip p |
|---|---:|---|---:|---:|---|---:|
| synthetic test | +0.92 | [-0.24, +2.03] | 0.074 | +0.88 | [+0.61, +1.16] | 3.1e-05 |
| sir2_objects | -0.49 | [-0.83, -0.21] | 9.0e-04 | -0.04 | [-0.13, +0.03] | 0.412 |
| sir2_postcard | -0.71 | [-1.38, -0.21] | 0.012 | -0.05 | [-0.23, +0.06] | 0.875 |
| sir2_wild | -0.15 | [-0.47, +0.01] | 0.987 | -0.01 | [-0.01, -0.00] | 0.094 |
| real20 | +0.17 | [-0.05, +0.41] | 0.183 | +0.10 | [-0.22, +0.44] | 0.500 |
| nature | -0.17 | [-0.96, +0.35] | 0.857 | +0.08 | [-0.10, +0.27] | 0.509 |
| sir2 (pooled) | -0.55 | [-0.87, -0.28] | 4.0e-05 | -0.04 | [-0.13, +0.02] | 0.296 |
| all real (pooled) | -0.43 | [-0.69, -0.21] | 0.008 | -0.01 | [-0.09, +0.05] | 0.714 |

## Training runs

GPU training loops in total: 52.9 min (53.7 min including set-up and the final checks). Loss: BCE(z, y) + l1_weight * sum(w |sigmoid(z) - y|) / sum(w), w = 1 + tail_weight * y (soft-target binary cross-entropy plus a tail-weighted absolute error). Checkpoint selection inside a run: lowest validation balanced MAE = mean of the mean absolute errors inside the three target strata y < 0.25, 0.25 <= y < 0.60, y >= 0.60 (pixels pooled over the validation images of the calibration split). The variant is chosen by the operating-point rule below (promoted: `tw1`).

| Run | tail_weight | Epochs run | Best epoch | Loop (min) | Peak VRAM reserved (MB) | val balanced MAE | val PLCC | val SROCC | val AUROC-high | val recall_high | val FP_clean | val ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot | 4.0 | 6 | 6 | 3.3 | 1122 | 0.2510 | 0.541 | 0.504 | 0.833 | 0.511 | 0.398 | 0.080 |
| tw1 | 1.0 | 15 | 15 | 24.3 | 1122 | 0.2056 | 0.659 | 0.606 | 0.899 | 0.585 | 0.205 | 0.030 |
| tw4 | 4.0 | 23 | 21 | 25.3 | 1122 | 0.1911 | 0.676 | 0.618 | 0.909 | 0.720 | 0.240 | 0.071 |

## Calibration of the classical arms

| Part | SHA-256 of `default_calibration.json` | Status | Changed during the part |
|---|---|---|---|
| select | `e9e1f983eec9e08128a31350028789d07b52afaf736b3fcce199e4c9f073f6b9` | new (differs from git HEAD) | no |
| severity | `e9e1f983eec9e08128a31350028789d07b52afaf736b3fcce199e4c9f073f6b9` | new (differs from git HEAD) | no |
| sir2 | `e9e1f983eec9e08128a31350028789d07b52afaf736b3fcce199e4c9f073f6b9` | new (differs from git HEAD) | no |
| synthetic | `e9e1f983eec9e08128a31350028789d07b52afaf736b3fcce199e4c9f073f6b9` | new (differs from git HEAD) | no |
| real | `e9e1f983eec9e08128a31350028789d07b52afaf736b3fcce199e4c9f073f6b9` | new (differs from git HEAD) | no |

All parts used the same packaged calibration. The packaged files did not change during any part. Each part loads the classical estimator from a verified copy taken at its start.

Severity target the classical calibration was fitted to: pair. The base config's reference is `severity.target: pair`; the severity tables therefore give both references.

## Operating point of the learned map

Chosen on the validation sources of the calibration split (142 images, 67 sources; validation images with a reflection (meta.json clean == false), as stage 0 of scripts/run_rq_experiments.py selects them) with `rsgar.tuning.select_operating_point`: variant `tw1`, `severity_floor` 0.4, `dcp_power` 2.0, high operator `native` (admissible_max_psnr); validation PSNR 21.77 dB against 20.50 dB for the input.
The classical arm uses the base config's own operating point (`severity_floor` 0.2, `dcp_power` 2.0); it was not re-tuned.

| Map | Selected floor | Selected dcp_power | Rule outcome | Validation PSNR (dB) | Low-severity loss (dB) |
|---|---:|---:|---|---:|---:|
| tw4 | 0.4 | 2.0 | fallback_least_violation | 22.36 | 0.65 |
| tw1 | 0.4 | 2.0 | admissible_max_psnr | 21.77 | 0.16 |
| classical (record only) | 0.4 | 2.0 | fallback_least_violation | 22.39 | 1.36 |

For the record, the same rule on all validation images, reflection-free ones included (191 images, input 35.66 dB): variant `tw1`, `severity_floor` 0.4, `dcp_power` 2.0 (fallback_least_violation), PSNR 29.30 dB, low-severity loss 7.43 dB.

Grid on the rule's images, chosen learned variant against the classical estimate at the same setting (validation sources of the calibration split; the classical column is for the record):

| severity_floor | dcp_power | Learned PSNR | low | med | high | masked | low loss | admissible | Classical PSNR | low | med | high | masked | low loss | admissible |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 1.0 | 22.65 | 31.87 | 21.91 | 15.69 | 20.04 | 0.72 | no | 22.57 | 30.76 | 21.07 | 15.95 | 19.92 | 1.82 | no |
| 0.0 | 2.0 | 22.43 | 32.13 | 21.69 | 15.31 | 19.77 | 0.45 | no | 22.53 | 30.90 | 20.99 | 15.82 | 19.85 | 1.69 | no |
| 0.1 | 1.0 | 22.50 | 32.06 | 21.75 | 15.43 | 19.85 | 0.52 | no | 22.54 | 30.87 | 21.04 | 15.85 | 19.87 | 1.71 | no |
| 0.1 | 2.0 | 22.28 | 32.24 | 21.58 | 15.09 | 19.60 | 0.34 | no | 22.49 | 30.98 | 20.94 | 15.73 | 19.81 | 1.60 | no |
| 0.2 | 1.0 | 22.33 | 32.19 | 21.61 | 15.17 | 19.66 | 0.39 | no | 22.50 | 30.97 | 20.98 | 15.75 | 19.82 | 1.61 | no |
| 0.2 | 2.0 | 22.12 | 32.32 | 21.47 | 14.85 | 19.42 | 0.26 | no | 22.46 | 31.07 | 20.90 | 15.65 | 19.76 | 1.52 | no |
| 0.3 | 1.0 | 22.14 | 32.28 | 21.47 | 14.89 | 19.45 | 0.31 | no | 22.47 | 31.07 | 20.94 | 15.66 | 19.77 | 1.51 | no |
| 0.3 | 2.0 | 21.95 | 32.37 | 21.35 | 14.60 | 19.23 | 0.21 | no | 22.42 | 31.15 | 20.87 | 15.56 | 19.71 | 1.44 | no |
| 0.4 | 1.0 | 21.95 | 32.33 | 21.34 | 14.60 | 19.23 | 0.25 | no | 22.43 | 31.17 | 20.90 | 15.56 | 19.72 | 1.41 | no |
| 0.4 | 2.0 | 21.77 | 32.42 | 21.24 | 14.35 | 19.03 | 0.16 | yes | 22.39 | 31.22 | 20.85 | 15.47 | 19.67 | 1.36 | no |

## Severity-map quality, synthetic test split

120 images. Per-image means (n = images where the metric is defined); recall and FP are pooled over all pixels. `recall_high`: reference >= 0.60 and estimate >= 0.60. `FP_clean`: reference < 0.10 and estimate > 0.17.

### Reference: pair target

| Estimator | PLCC | SROCC | AUROC-high | RMSE | mean bias | recall_high (pooled) | FP_clean (pooled) |
|---|---:|---:|---:|---:|---:|---:|---:|
| classical | 0.595 (n=117) | 0.595 | 0.836 (n=116) | 0.290 | +0.019 | 0.663 | 0.182 |
| classical_floored | 0.568 (n=116) | 0.566 | 0.805 (n=116) | 0.299 | -0.020 | 0.618 | 0.123 |
| learned | 0.665 (n=120) | 0.609 | 0.904 (n=116) | 0.245 | -0.032 | 0.521 | 0.186 |
| learned_floored | 0.592 (n=112) | 0.543 | 0.802 (n=116) | 0.299 | -0.163 | 0.291 | 0.040 |

### Reference: legacy oracle (severity_rel / severity_abs)

| Estimator | PLCC | SROCC | AUROC-high | RMSE | mean bias | recall_high (pooled) | FP_clean (pooled) |
|---|---:|---:|---:|---:|---:|---:|---:|
| classical | 0.564 (n=117) | 0.572 | 0.829 (n=119) | 0.296 | -0.032 | 0.628 | 0.153 |
| classical_floored | 0.540 (n=116) | 0.529 | 0.793 (n=119) | 0.312 | -0.072 | 0.584 | 0.101 |
| learned | 0.645 (n=120) | 0.582 | 0.892 (n=119) | 0.259 | -0.083 | 0.480 | 0.160 |
| learned_floored | 0.586 (n=112) | 0.493 | 0.771 (n=119) | 0.335 | -0.214 | 0.263 | 0.032 |

Learned minus classical (pair reference, paired over images; cluster = source):

| Metric | Mean difference | 95 % cluster-bootstrap CI | Wilcoxon p (clusters) | n |
|---|---:|---|---:|---:|
| PLCC | +0.078 | [+0.023, +0.134] | 0.007 | 117 |
| SROCC | +0.021 | [-0.029, +0.075] | 0.265 | 117 |
| AUROC_high | +0.068 | [+0.031, +0.109] | 5.3e-04 | 116 |
| RMSE | -0.044 | [-0.070, -0.015] | 0.005 | 120 |
| recall_high | -0.104 | [-0.206, -0.027] | 0.043 | 116 |
| FP_clean | +0.008 | [-0.029, +0.043] | 1.000 | 119 |

## Severity-map quality on real pairs (reference: pair target of the pair)

| Set | Estimator | PLCC | SROCC | AUROC-high | RMSE | mean bias | recall_high (pooled) | FP_clean (pooled) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sir2 (pooled) | classical | 0.046 | 0.048 | 0.528 (n=146) | 0.350 | -0.105 | 0.133 | 0.165 |
| sir2 (pooled) | classical_floored | 0.044 | 0.048 | 0.526 (n=146) | 0.355 | -0.140 | 0.107 | 0.109 |
| sir2 (pooled) | learned | 0.220 | 0.260 | 0.676 (n=146) | 0.295 | -0.091 | 0.100 | 0.188 |
| sir2 (pooled) | learned_floored | 0.083 | 0.088 | 0.543 (n=146) | 0.339 | -0.207 | 0.038 | 0.038 |
| sir2_objects | classical | -0.062 | -0.099 | 0.487 (n=64) | 0.311 | -0.135 | 0.016 | 0.118 |
| sir2_objects | classical_floored | -0.049 | -0.083 | 0.499 (n=64) | 0.306 | -0.152 | 0.013 | 0.072 |
| sir2_objects | learned | 0.184 | 0.264 | 0.733 (n=64) | 0.261 | -0.092 | 0.021 | 0.126 |
| sir2_objects | learned_floored | 0.036 | 0.029 | 0.538 (n=64) | 0.287 | -0.170 | 0.004 | 0.021 |
| sir2_postcard | classical | 0.167 | 0.205 | 0.577 (n=67) | 0.430 | -0.075 | 0.185 | 0.329 |
| sir2_postcard | classical_floored | 0.144 | 0.185 | 0.559 (n=67) | 0.447 | -0.138 | 0.150 | 0.229 |
| sir2_postcard | learned | 0.284 | 0.295 | 0.638 (n=67) | 0.350 | -0.108 | 0.136 | 0.309 |
| sir2_postcard | learned_floored | 0.142 | 0.162 | 0.551 (n=67) | 0.431 | -0.273 | 0.054 | 0.077 |
| sir2_wild | classical | -0.022 | -0.004 | 0.489 (n=15) | 0.204 | -0.102 | 0.002 | 0.016 |
| sir2_wild | classical_floored | -0.008 | -0.006 | 0.496 (n=15) | 0.202 | -0.106 | 0.001 | 0.008 |
| sir2_wild | learned | 0.120 | 0.124 | 0.605 (n=15) | 0.222 | -0.028 | 0.003 | 0.147 |
| sir2_wild | learned_floored | 0.039 | 0.027 | 0.532 (n=15) | 0.201 | -0.102 | 0.000 | 0.019 |
| real20 | classical | 0.158 | 0.166 | 0.599 (n=20) | 0.444 | -0.275 | 0.093 | 0.080 |
| real20 | classical_floored | 0.139 | 0.133 | 0.572 (n=20) | 0.453 | -0.293 | 0.084 | 0.048 |
| real20 | learned | 0.281 | 0.270 | 0.669 (n=20) | 0.402 | -0.251 | 0.067 | 0.106 |
| real20 | learned_floored | 0.211 | 0.196 | 0.581 (n=20) | 0.454 | -0.329 | 0.032 | 0.017 |
| nature | classical | 0.171 | 0.165 | 0.581 (n=20) | 0.359 | -0.220 | 0.082 | 0.052 |
| nature | classical_floored | 0.175 | 0.165 | 0.553 (n=20) | 0.364 | -0.233 | 0.067 | 0.031 |
| nature | learned | 0.243 | 0.205 | 0.626 (n=20) | 0.340 | -0.124 | 0.101 | 0.190 |
| nature | learned_floored | 0.193 | 0.171 | 0.568 (n=20) | 0.360 | -0.223 | 0.016 | 0.047 |

## Correlation with the captured reflection layer (SIR2)

40 triplets; reference `G_sigma * ||R||_2 / sqrt(3)`, sigma = 4 px; per-image correlation over a 2-pixel grid. The pair target and the legacy oracle see the clean image and are shown for orientation.

| Scope | Map | PLCC mean | PLCC median | Spearman mean | Spearman median | n |
|---|---|---:|---:|---:|---:|---:|
| all | learned | 0.243 | 0.251 | 0.270 | 0.277 | 40 |
| all | classical | 0.094 | 0.044 | 0.098 | 0.048 | 35 |
| all | pair_target | 0.710 | 0.735 | 0.666 | 0.672 | 40 |
| all | legacy_oracle | 0.648 | 0.691 | 0.552 | 0.602 | 40 |
| sir2_objects | learned | 0.232 | 0.231 | 0.235 | 0.273 | 14 |
| sir2_objects | classical | 0.063 | 0.059 | 0.077 | 0.103 | 14 |
| sir2_objects | pair_target | 0.810 | 0.832 | 0.698 | 0.715 | 14 |
| sir2_objects | legacy_oracle | 0.777 | 0.830 | 0.637 | 0.668 | 14 |
| sir2_postcard | learned | 0.346 | 0.340 | 0.382 | 0.346 | 13 |
| sir2_postcard | classical | 0.143 | 0.049 | 0.147 | 0.047 | 13 |
| sir2_postcard | pair_target | 0.662 | 0.651 | 0.694 | 0.677 | 13 |
| sir2_postcard | legacy_oracle | 0.593 | 0.584 | 0.621 | 0.620 | 13 |
| sir2_wild | learned | 0.152 | 0.078 | 0.197 | 0.231 | 13 |
| sir2_wild | classical | 0.069 | 0.009 | 0.055 | 0.071 | 8 |
| sir2_wild | pair_target | 0.652 | 0.674 | 0.605 | 0.664 | 13 |
| sir2_wild | legacy_oracle | 0.564 | 0.660 | 0.391 | 0.511 | 13 |

Learned minus classical, plcc: +0.173 (cluster-bootstrap 95 % CI [+0.094, +0.255], Wilcoxon over scenes p = 2.6e-04).
Learned minus classical, spearman: +0.201 (cluster-bootstrap 95 % CI [+0.133, +0.273], Wilcoxon over scenes p = 2.3e-06).

## Restoration, synthetic test split (256 x 256)

### Global and masked

120 image(s), 120 with a non-empty reflection mask.

| Arm | PSNR | SSIM | PSNR_masked | SSIM_masked | PSNR_outside | SI | NCC | LMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Input unchanged | 20.39 | 0.8697 | 17.65 | 0.8155 | 42.85 | 0.9316 | 0.8201 | 0.0099 |
| RSGAR, classical estimator | 21.30 | 0.8612 | 18.94 | 0.8069 | 36.91 | 0.9204 | 0.8282 | 0.0128 |
| RSGAR, learned map | 21.26 | 0.8755 | 18.58 | 0.8243 | 41.93 | 0.9342 | 0.8471 | 0.0092 |
| RSGAR, oracle severity (pair target) | 24.08 | 0.8832 | 21.36 | 0.8371 | 42.87 | 0.9321 | 0.9092 | 0.0077 |
| RSGAR, oracle severity (legacy map) | 24.49 | 0.8871 | 21.77 | 0.8428 | 43.03 | 0.9348 | 0.9103 | 0.0071 |
| RSGAR, learned map, no classical feature pass | 21.26 | 0.8754 | 18.58 | 0.8242 | 41.93 | 0.9341 | 0.8471 | 0.0092 |
| RSGAR, learned map at the classical operating point | 21.59 | 0.8769 | 18.95 | 0.8268 | 41.32 | 0.9343 | 0.8543 | 0.0089 |

Learned minus classical RSGAR (paired):

| Metric | Mean diff | Median diff | Win rate | 95 % cluster-bootstrap CI | Sign-flip p (clusters) | n | clusters |
|---|---:|---:|---:|---|---:|---:|---:|
| PSNR | -0.04 | -0.49 | 0.36 | [-0.93, +0.88] | 0.689 | 120 | 18 |
| PSNR_masked | -0.36 | -0.50 | 0.36 | [-1.15, +0.47] | 0.204 | 120 | 18 |
| SSIM | +0.0143 | +0.0000 | 0.53 | [-0.0014, +0.0334] | 0.133 | 120 | 18 |
| SSIM_masked | +0.0174 | +0.0000 | 0.52 | [-0.0031, +0.0439] | 0.191 | 120 | 18 |
| PSNR_low | +2.83 | +0.24 | 0.68 | [+1.55, +4.11] | 7.6e-06 | 120 | 18 |
| PSNR_high | -1.23 | -0.85 | 0.25 | [-1.95, -0.48] | 7.9e-04 | 116 | 18 |
| PSNR_outside | +5.02 | +0.25 | 0.69 | [+3.12, +6.86] | 7.6e-06 | 119 | 18 |

Oracle gap (PSNR): oracle - classical = +2.78 dB, learned - classical = -0.04 dB, share closed -1 %.

### By severity stratum

Strata of the pair target (config reference) and, in the last three columns, of the legacy oracle `severity_abs` (comparable with the earlier project numbers).

| Arm | PSNR_low | PSNR_med | PSNR_high | SSIM_low | SSIM_high | PSNR_low (legacy) | PSNR_med (legacy) | PSNR_high (legacy) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Input unchanged | 31.96 | 20.66 | 12.77 | 0.9524 | 0.6375 | 35.43 | 22.84 | 13.31 |
| RSGAR, classical estimator | 28.99 | 20.05 | 15.12 | 0.9351 | 0.6548 | 31.34 | 21.68 | 15.49 |
| RSGAR, learned map | 31.82 | 21.02 | 13.90 | 0.9527 | 0.6581 | 35.06 | 23.12 | 14.36 |
| RSGAR, oracle severity (pair target) | 32.40 | 21.89 | 17.65 | 0.9534 | 0.6969 | 35.73 | 23.79 | 17.67 |
| RSGAR, oracle severity (legacy map) | 32.74 | 22.80 | 17.98 | 0.9535 | 0.7076 | 35.99 | 24.30 | 18.16 |
| RSGAR, learned map, no classical feature pass | 31.82 | 21.02 | 13.89 | 0.9526 | 0.6579 | 35.06 | 23.12 | 14.35 |
| RSGAR, learned map at the classical operating point | 31.71 | 21.23 | 14.35 | 0.9522 | 0.6644 | 34.82 | 23.26 | 14.78 |

## Restoration, real photographs

Longer side at most 512 px (area downscale), as in `scripts/run_real_eval.py`. Images: every 3-th pair (indices 0, 3, 6, ...) of the name-sorted list of each SIR2 sub-collection; Real20 and Nature complete. This is a SUBSET (193 of 494 pairs; 37 min with 2 workers, the complete set would take about 95 min); full run: `.venv-gpu/bin/python scripts/eval_learned_severity.py --parts real summary --workers 2`. The oracle arm uses the pair target of (mixture, transmission). Pooled lines are image-weighted.

### sir2_objects

67 image(s), 67 with a non-empty reflection mask.

| Arm | PSNR | SSIM | PSNR_masked | SSIM_masked | PSNR_outside | SSIM_outside | SI | NCC | LMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input unchanged | 23.62 | 0.8938 | 23.17 | 0.8849 | 39.12 | 0.9647 | 0.9586 | 0.9834 | 0.0035 |
| RSGAR, classical estimator | 23.13 | 0.8906 | 22.75 | 0.8819 | 36.16 | 0.9625 | 0.9562 | 0.9778 | 0.0039 |
| RSGAR, learned map | 23.58 | 0.8936 | 23.14 | 0.8847 | 38.19 | 0.9643 | 0.9584 | 0.9830 | 0.0035 |
| RSGAR, oracle severity (pair target) | 24.81 | 0.9016 | 24.36 | 0.8938 | 39.08 | 0.9648 | 0.9584 | 0.9895 | 0.0033 |
| RSGAR, learned map at the classical operating point | 23.53 | 0.8933 | 23.10 | 0.8845 | 37.67 | 0.9640 | 0.9582 | 0.9826 | 0.0036 |

Learned minus classical RSGAR (paired):

| Metric | Mean diff | Median diff | Win rate | 95 % cluster-bootstrap CI | Sign-flip p (clusters) | n | clusters |
|---|---:|---:|---:|---|---:|---:|---:|
| PSNR | +0.45 | +0.03 | 0.78 | [+0.17, +0.78] | 0.006 | 67 | 20 |
| PSNR_masked | +0.39 | +0.02 | 0.79 | [+0.14, +0.67] | 0.005 | 67 | 20 |
| SSIM | +0.0029 | +0.0003 | 0.70 | [+0.0013, +0.0050] | 8.7e-04 | 67 | 20 |
| SSIM_masked | +0.0028 | +0.0002 | 0.69 | [+0.0012, +0.0049] | 0.001 | 67 | 20 |
| PSNR_outside | +2.03 | +0.01 | 0.67 | [+0.34, +3.95] | 0.037 | 67 | 20 |

Oracle gap (PSNR): oracle - classical = +1.68 dB, learned - classical = +0.45 dB, share closed 27 %.

### sir2_postcard

67 image(s), 67 with a non-empty reflection mask.

| Arm | PSNR | SSIM | PSNR_masked | SSIM_masked | PSNR_outside | SSIM_outside | SI | NCC | LMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input unchanged | 20.93 | 0.8949 | 20.41 | 0.8851 | 39.32 | 0.9717 | 0.9102 | 0.9265 | 0.0060 |
| RSGAR, classical estimator | 20.21 | 0.8816 | 19.77 | 0.8716 | 32.35 | 0.9574 | 0.9022 | 0.8924 | 0.0078 |
| RSGAR, learned map | 20.88 | 0.8941 | 20.37 | 0.8844 | 37.57 | 0.9704 | 0.9098 | 0.9242 | 0.0059 |
| RSGAR, oracle severity (pair target) | 22.50 | 0.8927 | 21.98 | 0.8823 | 38.57 | 0.9718 | 0.9101 | 0.9583 | 0.0048 |
| RSGAR, learned map at the classical operating point | 20.81 | 0.8935 | 20.32 | 0.8838 | 36.45 | 0.9690 | 0.9093 | 0.9220 | 0.0059 |

Learned minus classical RSGAR (paired):

| Metric | Mean diff | Median diff | Win rate | 95 % cluster-bootstrap CI | Sign-flip p (clusters) | n | clusters |
|---|---:|---:|---:|---|---:|---:|---:|
| PSNR | +0.66 | +0.03 | 0.63 | [+0.17, +1.33] | 0.016 | 67 | 20 |
| PSNR_masked | +0.61 | +0.03 | 0.63 | [+0.15, +1.22] | 0.019 | 67 | 20 |
| SSIM | +0.0125 | +0.0032 | 0.76 | [+0.0050, +0.0226] | 1.9e-04 | 67 | 20 |
| SSIM_masked | +0.0129 | +0.0029 | 0.72 | [+0.0051, +0.0229] | 2.8e-04 | 67 | 20 |
| PSNR_outside | +5.21 | +0.68 | 0.88 | [+2.84, +7.86] | 1.9e-06 | 67 | 20 |

Oracle gap (PSNR): oracle - classical = +2.28 dB, learned - classical = +0.66 dB, share closed 29 %.

### sir2_wild

19 image(s), 19 with a non-empty reflection mask.

| Arm | PSNR | SSIM | PSNR_masked | SSIM_masked | PSNR_outside | SSIM_outside | SI | NCC | LMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input unchanged | 27.11 | 0.9107 | 25.05 | 0.8887 | 39.56 | 0.9621 | 0.9471 | 0.9392 | 0.0052 |
| RSGAR, classical estimator | 26.96 | 0.9106 | 24.97 | 0.8886 | 39.28 | 0.9620 | 0.9470 | 0.9385 | 0.0052 |
| RSGAR, learned map | 27.11 | 0.9106 | 25.05 | 0.8887 | 38.67 | 0.9617 | 0.9470 | 0.9389 | 0.0052 |
| RSGAR, oracle severity (pair target) | 28.03 | 0.9136 | 25.98 | 0.8926 | 39.18 | 0.9624 | 0.9457 | 0.9613 | 0.0049 |
| RSGAR, learned map at the classical operating point | 27.06 | 0.9104 | 25.04 | 0.8887 | 37.99 | 0.9611 | 0.9468 | 0.9386 | 0.0052 |

Learned minus classical RSGAR (paired):

| Metric | Mean diff | Median diff | Win rate | 95 % cluster-bootstrap CI | Sign-flip p (clusters) | n | clusters |
|---|---:|---:|---:|---|---:|---:|---:|
| PSNR | +0.15 | +0.00 | 0.42 | [-0.01, +0.46] | 0.979 | 19 | 19 |
| PSNR_masked | +0.08 | +0.00 | 0.37 | [-0.01, +0.24] | 0.956 | 19 | 19 |
| SSIM | +0.0000 | +0.0000 | 0.37 | [-0.0003, +0.0004] | 0.909 | 19 | 19 |
| SSIM_masked | +0.0001 | +0.0000 | 0.26 | [-0.0000, +0.0003] | 0.830 | 19 | 19 |
| PSNR_outside | -0.61 | +0.00 | 0.47 | [-2.30, +0.61] | 0.582 | 19 | 19 |

Oracle gap (PSNR): oracle - classical = +1.07 dB, learned - classical = +0.15 dB, share closed 14 %.

### real20

20 image(s), 20 with a non-empty reflection mask.

| Arm | PSNR | SSIM | PSNR_masked | SSIM_masked | PSNR_outside | SSIM_outside | SI | NCC | LMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input unchanged | 19.00 | 0.7598 | 18.35 | 0.7378 | 40.16 | 0.9242 | 0.8825 | 0.8338 | 0.0238 |
| RSGAR, classical estimator | 19.17 | 0.7594 | 18.58 | 0.7383 | 34.70 | 0.9197 | 0.8814 | 0.8275 | 0.0244 |
| RSGAR, learned map | 19.11 | 0.7608 | 18.47 | 0.7389 | 39.49 | 0.9241 | 0.8830 | 0.8404 | 0.0237 |
| RSGAR, oracle severity (pair target) | 21.41 | 0.7757 | 20.77 | 0.7560 | 38.34 | 0.9238 | 0.8829 | 0.8940 | 0.0210 |
| RSGAR, learned map at the classical operating point | 19.14 | 0.7613 | 18.51 | 0.7395 | 38.95 | 0.9238 | 0.8832 | 0.8422 | 0.0236 |

Learned minus classical RSGAR (paired):

| Metric | Mean diff | Median diff | Win rate | 95 % cluster-bootstrap CI | Sign-flip p (clusters) | n | clusters |
|---|---:|---:|---:|---|---:|---:|---:|
| PSNR | -0.06 | -0.00 | 0.45 | [-0.37, +0.19] | 0.715 | 20 | 20 |
| PSNR_masked | -0.11 | -0.00 | 0.45 | [-0.40, +0.12] | 0.466 | 20 | 20 |
| SSIM | +0.0014 | +0.0001 | 0.70 | [-0.0015, +0.0049] | 0.401 | 20 | 20 |
| SSIM_masked | +0.0007 | +0.0000 | 0.65 | [-0.0027, +0.0043] | 0.742 | 20 | 20 |
| PSNR_outside | +4.79 | +0.14 | 0.75 | [+2.08, +7.79] | 0.004 | 20 | 20 |

Oracle gap (PSNR): oracle - classical = +2.24 dB, learned - classical = -0.06 dB, share closed -3 %.

### nature

20 image(s), 20 with a non-empty reflection mask.

| Arm | PSNR | SSIM | PSNR_masked | SSIM_masked | PSNR_outside | SSIM_outside | SI | NCC | LMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input unchanged | 20.66 | 0.8112 | 19.94 | 0.7940 | 39.92 | 0.9004 | 0.8660 | 0.8720 | 0.0104 |
| RSGAR, classical estimator | 20.49 | 0.8100 | 19.94 | 0.7934 | 37.44 | 0.8968 | 0.8644 | 0.8698 | 0.0108 |
| RSGAR, learned map | 20.74 | 0.8112 | 20.05 | 0.7941 | 38.23 | 0.8998 | 0.8658 | 0.8719 | 0.0104 |
| RSGAR, oracle severity (pair target) | 23.22 | 0.8228 | 22.52 | 0.8074 | 37.24 | 0.8975 | 0.8628 | 0.9314 | 0.0094 |
| RSGAR, learned map at the classical operating point | 20.70 | 0.8108 | 20.06 | 0.7940 | 36.94 | 0.8984 | 0.8653 | 0.8701 | 0.0104 |

Learned minus classical RSGAR (paired):

| Metric | Mean diff | Median diff | Win rate | 95 % cluster-bootstrap CI | Sign-flip p (clusters) | n | clusters |
|---|---:|---:|---:|---|---:|---:|---:|
| PSNR | +0.25 | +0.00 | 0.45 | [-0.21, +0.91] | 0.573 | 20 | 20 |
| PSNR_masked | +0.10 | +0.00 | 0.45 | [-0.22, +0.47] | 0.642 | 20 | 20 |
| SSIM | +0.0012 | +0.0000 | 0.45 | [-0.0001, +0.0034] | 0.222 | 20 | 20 |
| SSIM_masked | +0.0007 | +0.0000 | 0.45 | [-0.0002, +0.0020] | 0.293 | 20 | 20 |
| PSNR_outside | +0.78 | +0.00 | 0.50 | [-0.79, +2.58] | 0.382 | 20 | 20 |

Oracle gap (PSNR): oracle - classical = +2.72 dB, learned - classical = +0.25 dB, share closed 9 %.

### sir2 (pooled)

153 image(s), 153 with a non-empty reflection mask.

| Arm | PSNR | SSIM | PSNR_masked | SSIM_masked | PSNR_outside | SSIM_outside | SI | NCC | LMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input unchanged | 22.87 | 0.8964 | 22.19 | 0.8855 | 39.26 | 0.9674 | 0.9360 | 0.9530 | 0.0048 |
| RSGAR, classical estimator | 22.33 | 0.8892 | 21.72 | 0.8782 | 34.88 | 0.9602 | 0.9314 | 0.9355 | 0.0058 |
| RSGAR, learned map | 22.83 | 0.8959 | 22.16 | 0.8851 | 37.98 | 0.9667 | 0.9357 | 0.9518 | 0.0048 |
| RSGAR, oracle severity (pair target) | 24.20 | 0.8992 | 23.52 | 0.8886 | 38.87 | 0.9676 | 0.9357 | 0.9723 | 0.0041 |
| RSGAR, learned map at the classical operating point | 22.77 | 0.8955 | 22.12 | 0.8847 | 37.17 | 0.9658 | 0.9354 | 0.9506 | 0.0048 |

Learned minus classical RSGAR (paired):

| Metric | Mean diff | Median diff | Win rate | 95 % cluster-bootstrap CI | Sign-flip p (clusters) | n | clusters |
|---|---:|---:|---:|---|---:|---:|---:|
| PSNR | +0.51 | +0.01 | 0.67 | [+0.25, +0.83] | 1.2e-04 | 153 | 59 |
| PSNR_masked | +0.45 | +0.01 | 0.67 | [+0.21, +0.74] | 1.4e-04 | 153 | 59 |
| SSIM | +0.0068 | +0.0004 | 0.69 | [+0.0032, +0.0113] | 1.0e-05 | 153 | 59 |
| SSIM_masked | +0.0069 | +0.0002 | 0.65 | [+0.0032, +0.0115] | 1.0e-05 | 153 | 59 |
| PSNR_outside | +3.10 | +0.11 | 0.74 | [+1.71, +4.56] | 7.4e-04 | 153 | 59 |

Oracle gap (PSNR): oracle - classical = +1.87 dB, learned - classical = +0.51 dB, share closed 27 %.

### all real (pooled)

193 image(s), 193 with a non-empty reflection mask.

| Arm | PSNR | SSIM | PSNR_masked | SSIM_masked | PSNR_outside | SSIM_outside | SI | NCC | LMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input unchanged | 22.24 | 0.8734 | 21.56 | 0.8607 | 39.42 | 0.9560 | 0.9232 | 0.9323 | 0.0074 |
| RSGAR, classical estimator | 21.81 | 0.8675 | 21.21 | 0.8549 | 35.13 | 0.9494 | 0.9193 | 0.9175 | 0.0082 |
| RSGAR, learned map | 22.23 | 0.8732 | 21.56 | 0.8605 | 38.16 | 0.9553 | 0.9230 | 0.9320 | 0.0073 |
| RSGAR, oracle severity (pair target) | 23.81 | 0.8785 | 23.13 | 0.8664 | 38.65 | 0.9558 | 0.9227 | 0.9600 | 0.0064 |
| RSGAR, learned map at the classical operating point | 22.18 | 0.8728 | 21.53 | 0.8603 | 37.33 | 0.9545 | 0.9227 | 0.9310 | 0.0073 |

Learned minus classical RSGAR (paired):

| Metric | Mean diff | Median diff | Win rate | 95 % cluster-bootstrap CI | Sign-flip p (clusters) | n | clusters |
|---|---:|---:|---:|---|---:|---:|---:|
| PSNR | +0.42 | +0.00 | 0.62 | [+0.20, +0.68] | 0.003 | 193 | 99 |
| PSNR_masked | +0.35 | +0.00 | 0.62 | [+0.16, +0.59] | 0.007 | 193 | 99 |
| SSIM | +0.0056 | +0.0002 | 0.66 | [+0.0027, +0.0093] | 3.0e-05 | 193 | 99 |
| SSIM_masked | +0.0056 | +0.0001 | 0.63 | [+0.0026, +0.0093] | 1.4e-04 | 193 | 99 |
| PSNR_outside | +3.03 | +0.07 | 0.72 | [+1.86, +4.30] | 2.0e-05 | 193 | 99 |

Oracle gap (PSNR): oracle - classical = +1.99 dB, learned - classical = +0.42 dB, share closed 21 %.

## Notes

* Arms differ in the severity map only (all pass severity=sev so that the structure maps are shared), except that the learned arm also uses its own operating point (floor applied to the map, dcp_power) chosen on the validation sources of the calibration split; the classical arm keeps the base config's operating point.
* The oracle arms use information from the clean image and are upper bounds, not methods.
* The network was trained on synthetic 256 x 256 calibration images only; the real sets measure transfer.
* Paired tests: image-level differences with the source photograph (synthetic) or the scene (real) as the cluster; CI = cluster bootstrap of the mean difference, p = exact / Monte-Carlo sign-flip test on the cluster means (rsgar.evaluation.statistical_tests). No multiplicity correction is applied.
* The synthetic test split shares the two procedural source generators (dead_leaves, smooth_procedural) with the calibration split by name; every procedural image is an independent random draw.
* runtime_s of rsgar_classical includes the classical severity estimate; runtime_s of rsgar_learned and rsgar_learned_base_op is the network (one CPU thread) plus the restoration and leaves out the classical feature pass these arms share through severity=sev; rsgar_learned_standalone (synthetic split) is the timing of a pipeline that never runs the classical estimator.
* rsgar_learned_base_op is a control (the learned map at the classical arm's operating point), not a selected setting: it separates the effect of the map from the effect of the operating point.
* The operating-point rule saw calibration images only; where the selected setting trades high-severity PSNR for low-severity preservation, that is the rule's doing (mean low-severity loss <= 1 dB and tail share <= the limit in every fold come before the mean PSNR).
* Part 'real': src/rsgar/severity/fusion.py and src/rsgar/calibration.py were edited by other work on the repository at 11:01:37 (XGBoost backend), while this part ran (10:35:15 - 11:12:27). The worker processes had imported the package at 10:35, so the rows were computed with the tree a06e634588ae9dfa (the one of the other parts); the field source_tree_sha256 of this record (bf11f72532f811dd) was hashed at the end of the part. Check made afterwards: a rerun of 7 of these images (5 arms, 280 values) and of 2 synthetic test images (7 arms) under the edited tree reproduced the stored values exactly (maximum absolute difference 0).

