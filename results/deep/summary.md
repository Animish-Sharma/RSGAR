# Deep reference baselines

Created 2026-11-12T09:08:52; torch 2.11.0+cu128 on NVIDIA GeForce RTX 3060 Laptop GPU; longer side at most 512 px (area downscale, `rsgar.real_data`).

Evaluation only: released networks with their published weights, nothing trained or tuned. Means over the images of a group; masked values over the images with a non-empty mask `|I - T| > 5/255`. `d` columns: mean paired difference to the unchanged input (same images). LMSE: lower is better.

## Methods

| Method | Description | Precision (images fp16 / fp32) | Pad multiple | Parameters (M) | Runtime per real image (s, mean) | Peak VRAM allocated / reserved (MB) | Maps |
|---|---|---|---:|---:|---:|---:|---|
| input | Input (mixture unchanged) | 0 / 614 | 32 | n/a | 0.004 | 8 / 24 | - |
| dsrnet | DSRNet (ICCV 2023, XReflection) | 614 / 0 | 32 | 135.4 | 3.012 | 1544 / 2228 | reflection |
| dong2021 | Dong et al. (ICCV 2021, location-aware) | 0 / 614 | 8 | 10.9 | 1.953 | 888 / 1466 | confidence, reflection |
| zhu2024 | Zhu et al. (CVPR 2024, RRW) | 0 / 614 | 32 | 28.0 | 1.020 | 415 / 768 | location |

## sir2_objects

200 image(s); mean mask fraction 0.896.

| Method | n | PSNR_masked | d PSNR_masked | PSNR | d PSNR | SSIM_masked | SSIM | d SSIM | SI | NCC | LMSE | PSNR_outside | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| input | 200 | 23.21 | +0.00 | 23.70 | +0.00 | 0.8856 | 0.8948 | +0.0000 | 0.9587 | 0.9837 | 0.0035 | 39.10 | 0 |
| dsrnet | 200 | 26.65 | +3.45 | 27.00 | +3.30 | 0.9308 | 0.9349 | +0.0401 | 0.9704 | 0.9902 | 0.0017 | 35.02 | 0 |
| dong2021 | 200 | 23.84 | +0.63 | 24.21 | +0.51 | 0.9059 | 0.9123 | +0.0175 | 0.9657 | 0.9874 | 0.0028 | 31.75 | 0 |
| zhu2024 | 200 | 26.57 | +3.37 | 26.83 | +3.13 | 0.9322 | 0.9357 | +0.0409 | 0.9665 | 0.9895 | 0.0018 | 32.97 | 0 |

Medians: input: PSNR_masked 22.82, PSNR 23.07, SSIM 0.9016; dsrnet: PSNR_masked 27.01, PSNR 27.54, SSIM 0.9374; dong2021: PSNR_masked 23.42, PSNR 23.61, SSIM 0.9203; zhu2024: PSNR_masked 26.88, PSNR 26.81, SSIM 0.9427.

## sir2_postcard

199 image(s); mean mask fraction 0.887.

| Method | n | PSNR_masked | d PSNR_masked | PSNR | d PSNR | SSIM_masked | SSIM | d SSIM | SI | NCC | LMSE | PSNR_outside | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| input | 199 | 20.46 | +0.00 | 20.99 | +0.00 | 0.8849 | 0.8951 | +0.0000 | 0.9103 | 0.9284 | 0.0060 | 39.31 | 0 |
| dsrnet | 199 | 24.16 | +3.70 | 24.55 | +3.56 | 0.9200 | 0.9264 | +0.0313 | 0.9405 | 0.9572 | 0.0033 | 31.61 | 0 |
| dong2021 | 199 | 22.85 | +2.39 | 23.14 | +2.15 | 0.8925 | 0.8989 | +0.0037 | 0.9186 | 0.9307 | 0.0070 | 26.82 | 0 |
| zhu2024 | 199 | 23.74 | +3.28 | 23.99 | +3.00 | 0.8974 | 0.9050 | +0.0099 | 0.9142 | 0.9397 | 0.0044 | 29.30 | 0 |

Medians: input: PSNR_masked 20.50, PSNR 21.14, SSIM 0.9030; dsrnet: PSNR_masked 24.11, PSNR 24.64, SSIM 0.9325; dong2021: PSNR_masked 23.02, PSNR 23.37, SSIM 0.9093; zhu2024: PSNR_masked 23.88, PSNR 24.09, SSIM 0.9148.

## sir2_wild

55 image(s); mean mask fraction 0.631.

| Method | n | PSNR_masked | d PSNR_masked | PSNR | d PSNR | SSIM_masked | SSIM | d SSIM | SI | NCC | LMSE | PSNR_outside | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| input | 55 | 24.04 | +0.00 | 26.08 | +0.00 | 0.8747 | 0.9045 | +0.0000 | 0.9443 | 0.9242 | 0.0051 | 39.51 | 0 |
| dsrnet | 55 | 25.48 | +1.43 | 26.46 | +0.38 | 0.9050 | 0.9201 | +0.0156 | 0.9544 | 0.9385 | 0.0049 | 32.14 | 0 |
| dong2021 | 55 | 24.22 | +0.18 | 25.51 | -0.57 | 0.8840 | 0.9070 | +0.0025 | 0.9474 | 0.9248 | 0.0050 | 33.37 | 0 |
| zhu2024 | 55 | 25.52 | +1.48 | 26.52 | +0.44 | 0.8998 | 0.9159 | +0.0114 | 0.9524 | 0.9375 | 0.0049 | 32.94 | 0 |

Medians: input: PSNR_masked 25.39, PSNR 26.28, SSIM 0.9258; dsrnet: PSNR_masked 26.35, PSNR 27.12, SSIM 0.9398; dong2021: PSNR_masked 24.88, PSNR 26.55, SSIM 0.9306; zhu2024: PSNR_masked 26.63, PSNR 27.33, SSIM 0.9307.

## sir2

454 image(s); mean mask fraction 0.860.

| Method | n | PSNR_masked | d PSNR_masked | PSNR | d PSNR | SSIM_masked | SSIM | d SSIM | SI | NCC | LMSE | PSNR_outside | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| input | 454 | 22.10 | +0.00 | 22.80 | +0.00 | 0.8840 | 0.8961 | +0.0000 | 0.9357 | 0.9523 | 0.0048 | 39.24 | 0 |
| dsrnet | 454 | 25.42 | +3.31 | 25.86 | +3.06 | 0.9230 | 0.9294 | +0.0333 | 0.9554 | 0.9695 | 0.0028 | 33.18 | 0 |
| dong2021 | 454 | 23.45 | +1.35 | 23.90 | +1.10 | 0.8974 | 0.9058 | +0.0097 | 0.9428 | 0.9550 | 0.0049 | 29.79 | 0 |
| zhu2024 | 454 | 25.20 | +3.10 | 25.55 | +2.75 | 0.9130 | 0.9198 | +0.0237 | 0.9419 | 0.9614 | 0.0033 | 31.36 | 0 |

Medians: input: PSNR_masked 21.34, PSNR 21.83, SSIM 0.9031; dsrnet: PSNR_masked 25.37, PSNR 25.74, SSIM 0.9355; dong2021: PSNR_masked 23.35, PSNR 23.55, SSIM 0.9156; zhu2024: PSNR_masked 25.20, PSNR 25.39, SSIM 0.9304.

## real20

20 image(s); mean mask fraction 0.867.

| Method | n | PSNR_masked | d PSNR_masked | PSNR | d PSNR | SSIM_masked | SSIM | d SSIM | SI | NCC | LMSE | PSNR_outside | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| input | 20 | 18.35 | +0.00 | 19.00 | +0.00 | 0.7378 | 0.7598 | +0.0000 | 0.8825 | 0.8338 | 0.0238 | 40.16 | 0 |
| dsrnet | 20 | 23.70 | +5.34 | 24.08 | +5.08 | 0.8262 | 0.8371 | +0.0773 | 0.9145 | 0.9146 | 0.0152 | 29.46 | 0 |
| dong2021 | 20 | 24.36 | +6.01 | 24.77 | +5.77 | 0.8473 | 0.8560 | +0.0963 | 0.9202 | 0.9289 | 0.0151 | 30.42 | 0 |
| zhu2024 | 20 | 22.89 | +4.53 | 23.00 | +3.99 | 0.8080 | 0.8189 | +0.0592 | 0.8955 | 0.9021 | 0.0185 | 30.64 | 0 |

Medians: input: PSNR_masked 17.44, PSNR 18.01, SSIM 0.7809; dsrnet: PSNR_masked 23.54, PSNR 24.23, SSIM 0.8728; dong2021: PSNR_masked 24.32, PSNR 24.50, SSIM 0.8592; zhu2024: PSNR_masked 22.34, PSNR 23.14, SSIM 0.8269.

## nature

20 image(s); mean mask fraction 0.849.

| Method | n | PSNR_masked | d PSNR_masked | PSNR | d PSNR | SSIM_masked | SSIM | d SSIM | SI | NCC | LMSE | PSNR_outside | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| input | 20 | 19.94 | +0.00 | 20.66 | +0.00 | 0.7940 | 0.8112 | +0.0000 | 0.8660 | 0.8720 | 0.0104 | 39.92 | 0 |
| dsrnet | 20 | 24.93 | +4.99 | 25.47 | +4.81 | 0.8563 | 0.8656 | +0.0544 | 0.8908 | 0.9466 | 0.0072 | 30.95 | 0 |
| dong2021 | 20 | 23.31 | +3.37 | 23.96 | +3.30 | 0.8423 | 0.8534 | +0.0422 | 0.8851 | 0.9184 | 0.0081 | 33.67 | 0 |
| zhu2024 | 20 | 25.71 | +5.77 | 26.25 | +5.58 | 0.8598 | 0.8680 | +0.0568 | 0.8898 | 0.9491 | 0.0075 | 32.61 | 0 |

Medians: input: PSNR_masked 19.75, PSNR 20.48, SSIM 0.8204; dsrnet: PSNR_masked 24.74, PSNR 25.48, SSIM 0.8925; dong2021: PSNR_masked 23.77, PSNR 24.14, SSIM 0.8852; zhu2024: PSNR_masked 25.61, PSNR 25.88, SSIM 0.8952.

## real_all

494 image(s); mean mask fraction 0.860.

| Method | n | PSNR_masked | d PSNR_masked | PSNR | d PSNR | SSIM_masked | SSIM | d SSIM | SI | NCC | LMSE | PSNR_outside | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| input | 494 | 21.86 | +0.00 | 22.56 | +0.00 | 0.8744 | 0.8872 | +0.0000 | 0.9308 | 0.9442 | 0.0058 | 39.30 | 0 |
| dsrnet | 494 | 25.33 | +3.46 | 25.77 | +3.21 | 0.9163 | 0.9231 | +0.0359 | 0.9511 | 0.9663 | 0.0035 | 32.94 | 0 |
| dong2021 | 494 | 23.48 | +1.62 | 23.94 | +1.38 | 0.8931 | 0.9016 | +0.0145 | 0.9396 | 0.9524 | 0.0054 | 29.97 | 0 |
| zhu2024 | 494 | 25.13 | +3.27 | 25.47 | +2.91 | 0.9066 | 0.9137 | +0.0265 | 0.9379 | 0.9585 | 0.0041 | 31.38 | 0 |

Medians: input: PSNR_masked 21.25, PSNR 21.74, SSIM 0.9008; dsrnet: PSNR_masked 25.19, PSNR 25.65, SSIM 0.9331; dong2021: PSNR_masked 23.39, PSNR 23.65, SSIM 0.9122; zhu2024: PSNR_masked 25.19, PSNR 25.37, SSIM 0.9263.

## synthetic_test

120 image(s); mean mask fraction 0.595.

| Method | n | PSNR_masked | d PSNR_masked | PSNR | d PSNR | SSIM_masked | SSIM | d SSIM | SI | NCC | LMSE | PSNR_outside | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| input | 120 | 17.65 | +0.00 | 20.39 | +0.00 | 0.8155 | 0.8697 | +0.0000 | 0.9316 | 0.8201 | 0.0099 | 42.85 | 0 |
| dsrnet | 120 | 22.68 | +5.03 | 24.60 | +4.21 | 0.8827 | 0.9091 | +0.0393 | 0.9531 | 0.8861 | 0.0052 | 34.40 | 0 |
| dong2021 | 120 | 23.13 | +5.49 | 24.78 | +4.39 | 0.8781 | 0.9021 | +0.0324 | 0.9515 | 0.8766 | 0.0062 | 32.04 | 0 |
| zhu2024 | 120 | 22.71 | +5.06 | 24.60 | +4.21 | 0.8726 | 0.9037 | +0.0340 | 0.9486 | 0.9030 | 0.0061 | 35.03 | 0 |

Medians: input: PSNR_masked 17.43, PSNR 19.73, SSIM 0.8919; dsrnet: PSNR_masked 23.65, PSNR 25.32, SSIM 0.9351; dong2021: PSNR_masked 24.94, PSNR 26.93, SSIM 0.9535; zhu2024: PSNR_masked 24.01, PSNR 25.25, SSIM 0.9220.

Severity strata (legacy oracle `severity_abs`; thresholds 0.25 / 0.60):

| Method | PSNR_low | PSNR_med | PSNR_high | SSIM_low | SSIM_med | SSIM_high |
|---|---:|---:|---:|---:|---:|---:|
| input | 35.43 | 22.84 | 13.31 | 0.9593 | 0.8784 | 0.6634 |
| dsrnet | 32.86 | 27.01 | 19.31 | 0.9602 | 0.9258 | 0.8032 |
| dong2021 | 30.94 | 25.78 | 20.40 | 0.9495 | 0.9062 | 0.8038 |
| zhu2024 | 32.87 | 26.33 | 19.53 | 0.9578 | 0.9184 | 0.7857 |

Severity strata (pair target; thresholds 0.25 / 0.60):

| Method | PSNR_low_pair | PSNR_med_pair | PSNR_high_pair | SSIM_low_pair | SSIM_med_pair | SSIM_high_pair |
|---|---:|---:|---:|---:|---:|---:|
| input | 31.96 | 20.66 | 12.77 | 0.9524 | 0.8477 | 0.6375 |
| dsrnet | 31.62 | 25.56 | 18.89 | 0.9569 | 0.9122 | 0.7902 |
| dong2021 | 29.99 | 24.72 | 20.27 | 0.9458 | 0.8942 | 0.7955 |
| zhu2024 | 31.35 | 24.86 | 19.40 | 0.9539 | 0.9004 | 0.7756 |

## Maps against the oracle severity (synthetic test split)

`severity_metrics(map, s_rel, s_abs)`; means over the images where the value is defined. PLCC, SROCC and AUROC do not depend on the scale of the map; RMSE, IoU and FP_clean compare an uncalibrated network output with an absolute severity and are listed for completeness only.

| Map | Oracle | n | PLCC | SROCC | AUROC_high | RMSE | mIoU | FP_clean | map mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dsrnet (reflection) | legacy | 120 | +0.392 | +0.536 | 0.850 | 0.411 | 0.202 | 0.018 | 0.052 |
| dsrnet (reflection) | pair | 120 | +0.385 | +0.547 | 0.856 | 0.378 | 0.227 | 0.017 | 0.052 |
| dong2021 (confidence) | legacy | 120 | +0.475 | +0.449 | 0.793 | 0.311 | 0.225 | 0.874 | 0.384 |
| dong2021 (confidence) | pair | 120 | +0.474 | +0.451 | 0.796 | 0.332 | 0.203 | 0.893 | 0.384 |
| dong2021_reflection (reflection) | legacy | 120 | +0.679 | +0.589 | 0.891 | 0.297 | 0.284 | 0.389 | 0.242 |
| dong2021_reflection (reflection) | pair | 120 | +0.642 | +0.591 | 0.896 | 0.292 | 0.306 | 0.426 | 0.242 |
| zhu2024 (location) | legacy | 120 | +0.235 | +0.117 | 0.601 | 0.407 | 0.231 | 0.044 | 0.067 |
| zhu2024 (location) | pair | 120 | +0.237 | +0.122 | 0.613 | 0.376 | 0.258 | 0.048 | 0.067 |

## Maps against the blurred captured reflection (SIR2)

Per image: PLCC and Spearman between the map and `G_4 * ||R||_2 / sqrt(3)` on a stride-2 grid (the reference of `scripts/validate_severity_target.py`).

| Map | Group | n | PLCC mean | PLCC median | Spearman mean | Spearman median | PLCC mean (sigma 2 / 8) | between-image Spearman of means |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dsrnet (reflection) | all | 454 | +0.285 | +0.270 | +0.319 | +0.334 | +0.294 / +0.269 | +0.625 |
| dsrnet (reflection) | sir2_objects | 200 | +0.324 | +0.313 | +0.322 | +0.329 | +0.331 / +0.308 | +0.683 |
| dsrnet (reflection) | sir2_postcard | 199 | +0.257 | +0.248 | +0.344 | +0.369 | +0.268 / +0.242 | +0.444 |
| dsrnet (reflection) | sir2_wild | 55 | +0.240 | +0.148 | +0.219 | +0.169 | +0.250 / +0.224 | +0.371 |
| dong2021 (confidence) | all | 454 | +0.202 | +0.183 | +0.162 | +0.145 | +0.215 / +0.183 | +0.736 |
| dong2021 (confidence) | sir2_objects | 200 | +0.164 | +0.172 | +0.097 | +0.109 | +0.171 / +0.150 | +0.302 |
| dong2021 (confidence) | sir2_postcard | 199 | +0.276 | +0.281 | +0.266 | +0.271 | +0.295 / +0.251 | +0.129 |
| dong2021 (confidence) | sir2_wild | 55 | +0.075 | +0.057 | +0.019 | +0.028 | +0.082 / +0.059 | -0.366 |
| dong2021_reflection (reflection) | all | 454 | +0.460 | +0.482 | +0.431 | +0.457 | +0.470 / +0.443 | +0.841 |
| dong2021_reflection (reflection) | sir2_objects | 200 | +0.433 | +0.479 | +0.363 | +0.425 | +0.438 / +0.422 | +0.354 |
| dong2021_reflection (reflection) | sir2_postcard | 199 | +0.525 | +0.542 | +0.533 | +0.546 | +0.542 / +0.501 | +0.267 |
| dong2021_reflection (reflection) | sir2_wild | 55 | +0.322 | +0.301 | +0.307 | +0.276 | +0.330 / +0.305 | +0.618 |
| zhu2024 (location) | all | 454 | +0.013 | -0.014 | -0.013 | -0.051 | +0.013 / +0.012 | -0.662 |
| zhu2024 (location) | sir2_objects | 200 | +0.076 | +0.085 | +0.056 | +0.062 | +0.076 / +0.075 | +0.489 |
| zhu2024 (location) | sir2_postcard | 199 | -0.084 | -0.074 | -0.113 | -0.118 | -0.083 / -0.083 | -0.248 |
| zhu2024 (location) | sir2_wild | 55 | +0.131 | +0.110 | +0.096 | +0.094 | +0.132 / +0.126 | +0.041 |

## Failures

0 failed image(s).

