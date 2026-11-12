# Real-pair severity target: tuning and check on synthetic calibration pairs

Created 2026-11-12T19:56:26. Truth: `pair_severity_target(I, T)` of the unperturbed pair. Tuning set 150 calibration images (53 reflection-free), check set 150 other images (43 reflection-free) with their own perturbation draws. Objective of every choice: mean per-image RMSE on the 'both' perturbation of the tuning set (lower is better). An 8 px border is excluded.

Chosen recipe: register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=signed, maxrf_tolerance=0.

## Before / after each step, check set

| Perturbation | Step | PLCC | SROCC | RMSE | AUROC-high | recall-high | FP_clean | bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| none | 0_naive_pair_target | 1.000 | 1.000 | 0.0000 | 1.000 | 1.000 | 0.000 | 0.0000 |
| none | 1_registration | 1.000 | 1.000 | 0.0000 | 1.000 | 1.000 | 0.000 | -0.0000 |
| none | 2_photometric | 0.983 | 0.970 | 0.0316 | 0.997 | 0.917 | 0.000 | -0.0202 |
| none | 3_tolerant_residual | 0.983 | 0.970 | 0.0318 | 0.997 | 0.917 | 0.000 | -0.0202 |
| none | 4_gradient_test | 0.983 | 0.970 | 0.0318 | 0.997 | 0.917 | 0.000 | -0.0202 |
| geo | 0_naive_pair_target | 0.757 | 0.656 | 0.2233 | 0.968 | 0.940 | 0.429 | 0.1483 |
| geo | 1_registration | 0.988 | 0.958 | 0.0120 | 1.000 | 0.988 | 0.003 | 0.0013 |
| geo | 2_photometric | 0.967 | 0.922 | 0.0449 | 0.997 | 0.918 | 0.009 | -0.0145 |
| geo | 3_tolerant_residual | 0.968 | 0.932 | 0.0437 | 0.997 | 0.918 | 0.007 | -0.0155 |
| geo | 4_gradient_test | 0.968 | 0.932 | 0.0437 | 0.997 | 0.918 | 0.007 | -0.0155 |
| photo | 0_naive_pair_target | 0.967 | 0.910 | 0.0669 | 0.998 | 0.882 | 0.086 | 0.0190 |
| photo | 1_registration | 0.967 | 0.910 | 0.0669 | 0.998 | 0.882 | 0.086 | 0.0190 |
| photo | 2_photometric | 0.974 | 0.937 | 0.0398 | 0.997 | 0.922 | 0.004 | -0.0158 |
| photo | 3_tolerant_residual | 0.974 | 0.937 | 0.0398 | 0.997 | 0.922 | 0.004 | -0.0159 |
| photo | 4_gradient_test | 0.974 | 0.937 | 0.0398 | 0.997 | 0.922 | 0.004 | -0.0159 |
| both | 0_naive_pair_target | 0.727 | 0.612 | 0.2540 | 0.962 | 0.891 | 0.548 | 0.1727 |
| both | 1_registration | 0.950 | 0.868 | 0.0838 | 0.998 | 0.895 | 0.126 | 0.0307 |
| both | 2_photometric | 0.962 | 0.905 | 0.0510 | 0.997 | 0.919 | 0.013 | -0.0109 |
| both | 3_tolerant_residual | 0.963 | 0.916 | 0.0481 | 0.997 | 0.918 | 0.009 | -0.0129 |
| both | 4_gradient_test | 0.963 | 0.916 | 0.0481 | 0.997 | 0.918 | 0.009 | -0.0129 |

## Before / after each step, tuning set

| Perturbation | Step | PLCC | SROCC | RMSE | AUROC-high | recall-high | FP_clean | bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| none | 0_naive_pair_target | 1.000 | 1.000 | 0.0000 | 1.000 | 1.000 | 0.000 | 0.0000 |
| none | 1_registration | 1.000 | 1.000 | 0.0002 | 1.000 | 1.000 | 0.000 | 0.0000 |
| none | 2_photometric | 0.965 | 0.955 | 0.0279 | 0.997 | 0.928 | 0.001 | -0.0161 |
| none | 3_tolerant_residual | 0.965 | 0.954 | 0.0280 | 0.997 | 0.927 | 0.000 | -0.0162 |
| none | 4_gradient_test | 0.965 | 0.954 | 0.0280 | 0.997 | 0.927 | 0.000 | -0.0162 |
| geo | 0_naive_pair_target | 0.751 | 0.660 | 0.2114 | 0.975 | 0.950 | 0.397 | 0.1417 |
| geo | 1_registration | 0.976 | 0.943 | 0.0148 | 1.000 | 0.985 | 0.007 | 0.0023 |
| geo | 2_photometric | 0.945 | 0.893 | 0.0442 | 0.997 | 0.921 | 0.013 | -0.0088 |
| geo | 3_tolerant_residual | 0.947 | 0.905 | 0.0414 | 0.997 | 0.921 | 0.008 | -0.0109 |
| geo | 4_gradient_test | 0.947 | 0.905 | 0.0414 | 0.997 | 0.921 | 0.008 | -0.0109 |
| photo | 0_naive_pair_target | 0.949 | 0.896 | 0.0670 | 0.998 | 0.877 | 0.091 | 0.0225 |
| photo | 1_registration | 0.949 | 0.896 | 0.0670 | 0.998 | 0.877 | 0.091 | 0.0225 |
| photo | 2_photometric | 0.956 | 0.914 | 0.0354 | 0.997 | 0.928 | 0.003 | -0.0126 |
| photo | 3_tolerant_residual | 0.955 | 0.914 | 0.0354 | 0.997 | 0.928 | 0.003 | -0.0127 |
| photo | 4_gradient_test | 0.955 | 0.914 | 0.0354 | 0.997 | 0.928 | 0.003 | -0.0127 |
| both | 0_naive_pair_target | 0.751 | 0.661 | 0.2399 | 0.969 | 0.904 | 0.470 | 0.1668 |
| both | 1_registration | 0.936 | 0.852 | 0.0713 | 0.998 | 0.916 | 0.105 | 0.0305 |
| both | 2_photometric | 0.947 | 0.886 | 0.0489 | 0.997 | 0.924 | 0.012 | -0.0062 |
| both | 3_tolerant_residual | 0.950 | 0.899 | 0.0460 | 0.997 | 0.924 | 0.008 | -0.0084 |
| both | 4_gradient_test | 0.950 | 0.899 | 0.0460 | 0.997 | 0.924 | 0.008 | -0.0084 |

## Every setting tried (tuning set, `both` perturbation)

### 1_registration

| Setting | PLCC | RMSE | AUROC-high | FP_clean | bias | s / image |
|---|---:|---:|---:|---:|---:|---:|
| register=False, photometric=none, terms=pair | 0.751 | 0.2399 | 0.969 | 0.470 | 0.1668 | 0.19 |
| register=True, registration_method=ecc, motion=affine, photometric=none, terms=pair **(chosen)** | 0.936 | 0.0713 | 0.998 | 0.105 | 0.0305 | 0.26 |
| register=True, registration_method=ecc, motion=euclidean, photometric=none, terms=pair | 0.933 | 0.0733 | 0.998 | 0.107 | 0.0316 | 0.25 |
| register=True, registration_method=auto, motion=euclidean, photometric=none, terms=pair | 0.935 | 0.0724 | 0.998 | 0.106 | 0.0308 | 0.44 |

### 2_photometric

| Setting | PLCC | RMSE | AUROC-high | FP_clean | bias | s / image |
|---|---:|---:|---:|---:|---:|---:|
| register=True, registration_method=ecc, motion=affine, photometric=none, terms=pair | 0.936 | 0.0713 | 0.998 | 0.105 | 0.0305 | 0.32 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.2, terms=pair | 0.947 | 0.0506 | 0.998 | 0.024 | 0.0039 | 0.33 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=pair **(chosen)** | 0.947 | 0.0489 | 0.997 | 0.012 | -0.0062 | 0.30 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=pair | 0.945 | 0.0532 | 0.995 | 0.007 | -0.0205 | 0.31 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.7, terms=pair | 0.930 | 0.0659 | 0.993 | 0.006 | -0.0331 | 0.31 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.9, terms=pair | 0.911 | 0.0846 | 0.990 | 0.006 | -0.0458 | 0.30 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=encoded, trim_hi=0.2, terms=pair | 0.936 | 0.0652 | 0.997 | 0.052 | 0.0175 | 0.28 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=encoded, trim_hi=0.3, terms=pair | 0.942 | 0.0577 | 0.996 | 0.026 | -0.0001 | 0.29 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=encoded, trim_hi=0.5, terms=pair | 0.938 | 0.0599 | 0.993 | 0.018 | -0.0207 | 0.30 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=encoded, trim_hi=0.7, terms=pair | 0.918 | 0.0749 | 0.988 | 0.017 | -0.0361 | 0.30 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=encoded, trim_hi=0.9, terms=pair | 0.889 | 0.0971 | 0.980 | 0.023 | -0.0504 | 0.30 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=linear, trim_hi=0.2, terms=pair | 0.901 | 0.0969 | 0.991 | 0.069 | 0.0107 | 0.33 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=linear, trim_hi=0.5, terms=pair | 0.908 | 0.0926 | 0.986 | 0.013 | -0.0463 | 0.30 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=linear, trim_hi=0.9, terms=pair | 0.801 | 0.1508 | 0.940 | 0.046 | -0.0840 | 0.30 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=encoded, trim_hi=0.2, terms=pair | 0.899 | 0.0903 | 0.979 | 0.140 | 0.0330 | 0.28 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=encoded, trim_hi=0.5, terms=pair | 0.924 | 0.0728 | 0.987 | 0.078 | -0.0095 | 0.28 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=encoded, trim_hi=0.9, terms=pair | 0.862 | 0.1137 | 0.968 | 0.135 | -0.0067 | 0.30 |

### 3_tolerant_residual

| Setting | PLCC | RMSE | AUROC-high | FP_clean | bias | s / image |
|---|---:|---:|---:|---:|---:|---:|
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=pair | 0.947 | 0.0489 | 0.997 | 0.012 | -0.0062 | 0.41 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=0, veil_mode=signed, maxrf_tolerance=0 | 0.947 | 0.0489 | 0.997 | 0.012 | -0.0062 | 0.20 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=0, veil_mode=positive, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.915 | 0.0974 | 0.986 | 0.058 | 0.0480 | 0.07 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=0, veil_mode=positive, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.947 | 0.0486 | 0.996 | 0.013 | -0.0048 | 0.07 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=0, veil_mode=positive, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.915 | 0.0974 | 0.986 | 0.058 | 0.0480 | 0.07 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=0, veil_mode=positive, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.947 | 0.0486 | 0.996 | 0.013 | -0.0048 | 0.07 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=0, veil_mode=min, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.947 | 0.0489 | 0.997 | 0.012 | -0.0062 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=0, veil_mode=min, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.947 | 0.0489 | 0.997 | 0.012 | -0.0062 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=0, veil_mode=min, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.947 | 0.0489 | 0.997 | 0.012 | -0.0062 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=0, veil_mode=min, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.947 | 0.0489 | 0.997 | 0.012 | -0.0062 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=1, veil_mode=signed, maxrf_tolerance=0 | 0.950 | 0.0460 | 0.997 | 0.009 | -0.0083 | 0.55 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=1, veil_mode=positive, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.924 | 0.0762 | 0.986 | 0.018 | 0.0078 | 0.17 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=1, veil_mode=positive, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.936 | 0.0685 | 0.993 | 0.001 | -0.0378 | 0.11 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=1, veil_mode=positive, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.924 | 0.0778 | 0.987 | 0.024 | 0.0177 | 0.17 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=1, veil_mode=positive, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.942 | 0.0605 | 0.994 | 0.002 | -0.0304 | 0.11 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=1, veil_mode=min, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.948 | 0.0502 | 0.995 | 0.004 | -0.0192 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=1, veil_mode=min, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.936 | 0.0687 | 0.993 | 0.001 | -0.0381 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=1, veil_mode=min, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.950 | 0.0470 | 0.996 | 0.005 | -0.0141 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=1, veil_mode=min, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.942 | 0.0609 | 0.995 | 0.002 | -0.0309 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=2, veil_mode=signed, maxrf_tolerance=0 | 0.950 | 0.0460 | 0.997 | 0.009 | -0.0084 | 1.31 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=2, veil_mode=positive, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.911 | 0.0831 | 0.984 | 0.011 | -0.0098 | 0.35 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=2, veil_mode=positive, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.907 | 0.0913 | 0.990 | 0.001 | -0.0532 | 0.21 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=2, veil_mode=positive, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.919 | 0.0794 | 0.985 | 0.018 | 0.0038 | 0.36 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=2, veil_mode=positive, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.926 | 0.0785 | 0.992 | 0.001 | -0.0431 | 0.22 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=2, veil_mode=min, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.934 | 0.0646 | 0.992 | 0.002 | -0.0300 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=2, veil_mode=min, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.907 | 0.0914 | 0.990 | 0.001 | -0.0533 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=2, veil_mode=min, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.943 | 0.0561 | 0.994 | 0.004 | -0.0212 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=2, veil_mode=min, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.926 | 0.0787 | 0.992 | 0.001 | -0.0433 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=signed, maxrf_tolerance=0 **(chosen)** | 0.950 | 0.0460 | 0.997 | 0.008 | -0.0084 | 2.52 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=positive, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.896 | 0.0922 | 0.982 | 0.009 | -0.0220 | 0.61 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=positive, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.883 | 0.1067 | 0.988 | 0.001 | -0.0634 | 0.34 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=positive, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.909 | 0.0847 | 0.983 | 0.015 | -0.0069 | 0.62 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=positive, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.909 | 0.0923 | 0.989 | 0.001 | -0.0524 | 0.37 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=min, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.918 | 0.0775 | 0.989 | 0.002 | -0.0386 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=min, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.883 | 0.1067 | 0.988 | 0.001 | -0.0635 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=min, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.933 | 0.0659 | 0.992 | 0.003 | -0.0278 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=min, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.909 | 0.0924 | 0.989 | 0.001 | -0.0526 | 0.06 |

### 4_gradient_test

| Setting | PLCC | RMSE | AUROC-high | FP_clean | bias | s / image |
|---|---:|---:|---:|---:|---:|---:|
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=signed, maxrf_tolerance=0 **(chosen)** | 0.950 | 0.0460 | 0.997 | 0.008 | -0.0084 | 3.01 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=signed, maxrf_tolerance=1 | 0.950 | 0.0460 | 0.997 | 0.008 | -0.0085 | 0.11 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=signed, maxrf_tolerance=2 | 0.950 | 0.0460 | 0.997 | 0.008 | -0.0085 | 0.11 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=3, veil_mode=signed, maxrf_tolerance=3 | 0.950 | 0.0460 | 0.997 | 0.008 | -0.0085 | 0.11 |


## Final recipe: register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.3, terms=tolerant, shift_radius=2, veil_mode=signed, maxrf_tolerance=0

Overrides of the greedy choice: {'shift_radius': 2}.

| Set | Perturbation | PLCC | SROCC | RMSE | AUROC-high | recall-high | FP_clean | bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| check | none | 0.983 | 0.970 | 0.0317 | 0.997 | 0.917 | 0.000 | -0.0202 |
| check | geo | 0.968 | 0.932 | 0.0436 | 0.997 | 0.918 | 0.007 | -0.0155 |
| check | photo | 0.974 | 0.937 | 0.0398 | 0.997 | 0.922 | 0.004 | -0.0159 |
| check | both | 0.963 | 0.916 | 0.0481 | 0.997 | 0.918 | 0.009 | -0.0129 |
| tune | none | 0.965 | 0.955 | 0.0280 | 0.997 | 0.928 | 0.000 | -0.0162 |
| tune | geo | 0.947 | 0.905 | 0.0414 | 0.997 | 0.921 | 0.008 | -0.0109 |
| tune | photo | 0.955 | 0.914 | 0.0354 | 0.997 | 0.928 | 0.003 | -0.0127 |
| tune | both | 0.950 | 0.899 | 0.0460 | 0.997 | 0.924 | 0.009 | -0.0084 |
