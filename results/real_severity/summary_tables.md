### Data folders after de-duplication

| Folder | Candidates | Written | Dropped |
|---|---:|---:|---:|
| `nature_train` | 200 | 129 | 71 |
| `zhang_train_pairs` | 24 | 24 | 0 |
| `openrr_dev` | 100 | 100 | 0 |
| `openrr_gatecal` | 100 | 100 | 0 |
| `openrr_test` | 100 | 100 | 0 |

### Target recipe, before / after each step (check set, synthetic calibration pairs)

| Perturbation | Step | PLCC | SROCC | RMSE | AUROC-high | FP_clean | bias |
|---|---|---:|---:|---:|---:|---:|---:|
| none | 0_naive_pair_target | 1.000 | 1.000 | 0.0000 | 1.000 | 0.000 | 0.0000 |
| none | 1_registration | 1.000 | 1.000 | 0.0000 | 1.000 | 0.000 | -0.0000 |
| none | 2_photometric | 0.983 | 0.970 | 0.0316 | 0.997 | 0.000 | -0.0202 |
| none | 3_tolerant_residual | 0.983 | 0.970 | 0.0318 | 0.997 | 0.000 | -0.0202 |
| none | 4_gradient_test | 0.983 | 0.970 | 0.0318 | 0.997 | 0.000 | -0.0202 |
| none | **final recipe** | 0.983 | 0.970 | 0.0317 | 0.997 | 0.000 | -0.0202 |
| geo | 0_naive_pair_target | 0.757 | 0.656 | 0.2233 | 0.968 | 0.429 | 0.1483 |
| geo | 1_registration | 0.988 | 0.958 | 0.0120 | 1.000 | 0.003 | 0.0013 |
| geo | 2_photometric | 0.967 | 0.922 | 0.0449 | 0.997 | 0.009 | -0.0145 |
| geo | 3_tolerant_residual | 0.968 | 0.932 | 0.0437 | 0.997 | 0.007 | -0.0155 |
| geo | 4_gradient_test | 0.968 | 0.932 | 0.0437 | 0.997 | 0.007 | -0.0155 |
| geo | **final recipe** | 0.968 | 0.932 | 0.0436 | 0.997 | 0.007 | -0.0155 |
| photo | 0_naive_pair_target | 0.967 | 0.910 | 0.0669 | 0.998 | 0.086 | 0.0190 |
| photo | 1_registration | 0.967 | 0.910 | 0.0669 | 0.998 | 0.086 | 0.0190 |
| photo | 2_photometric | 0.974 | 0.937 | 0.0398 | 0.997 | 0.004 | -0.0158 |
| photo | 3_tolerant_residual | 0.974 | 0.937 | 0.0398 | 0.997 | 0.004 | -0.0159 |
| photo | 4_gradient_test | 0.974 | 0.937 | 0.0398 | 0.997 | 0.004 | -0.0159 |
| photo | **final recipe** | 0.974 | 0.937 | 0.0398 | 0.997 | 0.004 | -0.0159 |
| both | 0_naive_pair_target | 0.727 | 0.612 | 0.2540 | 0.962 | 0.548 | 0.1727 |
| both | 1_registration | 0.950 | 0.868 | 0.0838 | 0.998 | 0.126 | 0.0307 |
| both | 2_photometric | 0.962 | 0.905 | 0.0510 | 0.997 | 0.013 | -0.0109 |
| both | 3_tolerant_residual | 0.963 | 0.916 | 0.0481 | 0.997 | 0.009 | -0.0129 |
| both | 4_gradient_test | 0.963 | 0.916 | 0.0481 | 0.997 | 0.009 | -0.0129 |
| both | **final recipe** | 0.963 | 0.916 | 0.0481 | 0.997 | 0.009 | -0.0129 |

### The real target on the real pairs

| Folder | n | registration accepted | median accepted shift (px) | median gain R/G/B | mean S | S >= 0.25 | S >= 0.60 | s / pair |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `nature_train` | 129 | 0.98 | 0.81 | 0.93 / 0.95 / 0.93 | 0.178 | 0.240 | 0.095 | 8.7 |
| `zhang_train_pairs` | 24 | 0.71 | 0.42 | 0.92 / 0.98 / 0.99 | 0.371 | 0.461 | 0.306 | 3.7 |
| `openrr_dev` | 100 | 0.00 |  | 0.85 / 0.85 / 0.87 | 0.093 | 0.116 | 0.052 | 10.2 |

Per evaluation set (`pairs_per_image.csv`): share of pixels flagged by the old pair target vs the real target, and by the reflection mask `|I - T| > 5/255`:

| Set | n | mask fraction | pair target mean | pair target >= 0.6 | real target mean | real target >= 0.6 |
|---|---:|---:|---:|---:|---:|---:|
| realval | 30 | 0.796 | 0.295 | 0.230 | 0.303 | 0.223 |
| openrr_dev | 100 | 0.725 | 0.063 | 0.039 | 0.093 | 0.052 |

### Training runs

| Run | key settings | steps | loop (min) | stop | peak VRAM reserved (MB) | nvidia-smi (MB) | peak RSS (MB) | best step | sel score | realval balMAE | realval PLCC | dev balMAE | dev PLCC | syn balMAE | syn PLCC |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1 | lr 0.0005, real_weight 0.5, tail 1.0, crops 256->384, jitter 1.2 | 3216 | 38.0 | time budget of 38.0 min | 1154 | 1312 | 1947 | 900 | 0.2600 | 0.2673 | 0.296 | 0.2527 | 0.504 | 0.2187 | 0.615 |
| r2 | lr 0.0005, real_weight 0.5, tail 4.0, crops 256->384, jitter 1.2 | 2250 | 38.2 | time budget of 38.0 min | 1154 | 1312 | 1959 | 1800 | 0.2519 | 0.2483 | 0.300 | 0.2556 | 0.541 | 0.2128 | 0.621 |
| r3 | lr 0.0005, real_weight 0.5, tail 4.0, crops 256->384, jitter 1.2, EMA 0.998, BN momentum 0.01 | 5351 | 38.0 | time budget of 38.0 min | 1104 | 1262 | 1959 | 3900 | 0.2467 | 0.2531 | 0.326 | 0.2402 | 0.562 | 0.2103 | 0.638 |
| start (`models/severity_unet.pt`) | synthetic-only | 0 | | | | | | | 0.3126 | 0.3158 | 0.211 | 0.3093 | 0.445 | 0.2086 | 0.637 |
