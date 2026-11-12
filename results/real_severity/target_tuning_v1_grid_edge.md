# Real-pair severity target: tuning and check on synthetic calibration pairs

Created 2026-11-12T19:42:38. Truth: `pair_severity_target(I, T)` of the unperturbed pair. Tuning set 150 calibration images (53 reflection-free), check set 150 other images (43 reflection-free) with their own perturbation draws. Objective of every choice: mean per-image RMSE on the 'both' perturbation of the tuning set (lower is better). An 8 px border is excluded.

Chosen recipe: register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=signed, maxrf_tolerance=0.

## Before / after each step, check set

| Perturbation | Step | PLCC | SROCC | RMSE | AUROC-high | recall-high | FP_clean | bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| none | 0_naive_pair_target | 1.000 | 1.000 | 0.0000 | 1.000 | 1.000 | 0.000 | 0.0000 |
| none | 1_registration | 1.000 | 1.000 | 0.0000 | 1.000 | 1.000 | 0.000 | -0.0000 |
| none | 2_photometric | 0.976 | 0.965 | 0.0458 | 0.996 | 0.874 | 0.000 | -0.0311 |
| none | 3_tolerant_residual | 0.976 | 0.966 | 0.0459 | 0.996 | 0.873 | 0.000 | -0.0312 |
| none | 4_gradient_test | 0.976 | 0.966 | 0.0459 | 0.996 | 0.873 | 0.000 | -0.0312 |
| geo | 0_naive_pair_target | 0.757 | 0.656 | 0.2233 | 0.968 | 0.940 | 0.429 | 0.1483 |
| geo | 1_registration | 0.988 | 0.958 | 0.0120 | 1.000 | 0.988 | 0.003 | 0.0013 |
| geo | 2_photometric | 0.964 | 0.925 | 0.0553 | 0.996 | 0.870 | 0.004 | -0.0298 |
| geo | 3_tolerant_residual | 0.966 | 0.939 | 0.0539 | 0.996 | 0.869 | 0.002 | -0.0310 |
| geo | 4_gradient_test | 0.966 | 0.939 | 0.0539 | 0.996 | 0.869 | 0.002 | -0.0310 |
| photo | 0_naive_pair_target | 0.967 | 0.910 | 0.0669 | 0.998 | 0.882 | 0.086 | 0.0190 |
| photo | 1_registration | 0.967 | 0.910 | 0.0669 | 0.998 | 0.882 | 0.086 | 0.0190 |
| photo | 2_photometric | 0.971 | 0.944 | 0.0507 | 0.996 | 0.878 | 0.001 | -0.0286 |
| photo | 3_tolerant_residual | 0.971 | 0.944 | 0.0507 | 0.996 | 0.877 | 0.001 | -0.0287 |
| photo | 4_gradient_test | 0.971 | 0.944 | 0.0507 | 0.996 | 0.877 | 0.001 | -0.0287 |
| both | 0_naive_pair_target | 0.727 | 0.612 | 0.2540 | 0.962 | 0.891 | 0.548 | 0.1727 |
| both | 1_registration | 0.950 | 0.868 | 0.0838 | 0.998 | 0.895 | 0.126 | 0.0307 |
| both | 2_photometric | 0.956 | 0.906 | 0.0593 | 0.995 | 0.869 | 0.006 | -0.0267 |
| both | 3_tolerant_residual | 0.959 | 0.922 | 0.0562 | 0.995 | 0.868 | 0.003 | -0.0290 |
| both | 4_gradient_test | 0.959 | 0.922 | 0.0562 | 0.995 | 0.868 | 0.003 | -0.0290 |

## Before / after each step, tuning set

| Perturbation | Step | PLCC | SROCC | RMSE | AUROC-high | recall-high | FP_clean | bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| none | 0_naive_pair_target | 1.000 | 1.000 | 0.0000 | 1.000 | 1.000 | 0.000 | 0.0000 |
| none | 1_registration | 1.000 | 1.000 | 0.0002 | 1.000 | 1.000 | 0.000 | 0.0000 |
| none | 2_photometric | 0.965 | 0.960 | 0.0381 | 0.995 | 0.892 | 0.001 | -0.0248 |
| none | 3_tolerant_residual | 0.965 | 0.960 | 0.0382 | 0.995 | 0.892 | 0.000 | -0.0248 |
| none | 4_gradient_test | 0.965 | 0.960 | 0.0382 | 0.995 | 0.892 | 0.000 | -0.0248 |
| geo | 0_naive_pair_target | 0.751 | 0.660 | 0.2114 | 0.975 | 0.950 | 0.397 | 0.1417 |
| geo | 1_registration | 0.976 | 0.943 | 0.0148 | 1.000 | 0.985 | 0.007 | 0.0023 |
| geo | 2_photometric | 0.943 | 0.900 | 0.0496 | 0.995 | 0.882 | 0.008 | -0.0219 |
| geo | 3_tolerant_residual | 0.949 | 0.920 | 0.0464 | 0.995 | 0.882 | 0.003 | -0.0243 |
| geo | 4_gradient_test | 0.949 | 0.920 | 0.0464 | 0.995 | 0.882 | 0.003 | -0.0243 |
| photo | 0_naive_pair_target | 0.949 | 0.896 | 0.0670 | 0.998 | 0.877 | 0.091 | 0.0225 |
| photo | 1_registration | 0.949 | 0.896 | 0.0670 | 0.998 | 0.877 | 0.091 | 0.0225 |
| photo | 2_photometric | 0.959 | 0.933 | 0.0425 | 0.995 | 0.890 | 0.002 | -0.0232 |
| photo | 3_tolerant_residual | 0.959 | 0.933 | 0.0425 | 0.995 | 0.890 | 0.002 | -0.0233 |
| photo | 4_gradient_test | 0.959 | 0.933 | 0.0425 | 0.995 | 0.890 | 0.002 | -0.0233 |
| both | 0_naive_pair_target | 0.751 | 0.661 | 0.2399 | 0.969 | 0.904 | 0.470 | 0.1668 |
| both | 1_registration | 0.936 | 0.852 | 0.0713 | 0.998 | 0.916 | 0.105 | 0.0305 |
| both | 2_photometric | 0.945 | 0.886 | 0.0532 | 0.995 | 0.885 | 0.007 | -0.0205 |
| both | 3_tolerant_residual | 0.950 | 0.905 | 0.0493 | 0.995 | 0.885 | 0.003 | -0.0231 |
| both | 4_gradient_test | 0.950 | 0.905 | 0.0493 | 0.995 | 0.885 | 0.003 | -0.0231 |

## Every setting tried (tuning set, `both` perturbation)

### 1_registration

| Setting | PLCC | RMSE | AUROC-high | FP_clean | bias | s / image |
|---|---:|---:|---:|---:|---:|---:|
| register=False, photometric=none, terms=pair | 0.751 | 0.2399 | 0.969 | 0.470 | 0.1668 | 0.21 |
| register=True, registration_method=ecc, motion=affine, photometric=none, terms=pair **(chosen)** | 0.936 | 0.0713 | 0.998 | 0.105 | 0.0305 | 0.28 |
| register=True, registration_method=ecc, motion=euclidean, photometric=none, terms=pair | 0.933 | 0.0733 | 0.998 | 0.107 | 0.0316 | 0.26 |
| register=True, registration_method=auto, motion=euclidean, photometric=none, terms=pair | 0.935 | 0.0724 | 0.998 | 0.106 | 0.0308 | 0.45 |

### 2_photometric

| Setting | PLCC | RMSE | AUROC-high | FP_clean | bias | s / image |
|---|---:|---:|---:|---:|---:|---:|
| register=True, registration_method=ecc, motion=affine, photometric=none, terms=pair | 0.936 | 0.0713 | 0.998 | 0.105 | 0.0305 | 0.30 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=pair **(chosen)** | 0.945 | 0.0532 | 0.995 | 0.007 | -0.0205 | 0.30 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.7, terms=pair | 0.930 | 0.0659 | 0.993 | 0.006 | -0.0331 | 0.27 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.9, terms=pair | 0.911 | 0.0846 | 0.990 | 0.006 | -0.0458 | 0.27 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=encoded, trim_hi=0.5, terms=pair | 0.938 | 0.0599 | 0.993 | 0.018 | -0.0207 | 0.25 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=encoded, trim_hi=0.7, terms=pair | 0.918 | 0.0749 | 0.988 | 0.017 | -0.0361 | 0.26 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=encoded, trim_hi=0.9, terms=pair | 0.889 | 0.0971 | 0.980 | 0.023 | -0.0504 | 0.27 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=linear, trim_hi=0.5, terms=pair | 0.908 | 0.0926 | 0.986 | 0.013 | -0.0463 | 0.29 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=linear, trim_hi=0.7, terms=pair | 0.868 | 0.1161 | 0.971 | 0.022 | -0.0664 | 0.28 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=linear, trim_hi=0.9, terms=pair | 0.801 | 0.1508 | 0.940 | 0.046 | -0.0840 | 0.28 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=encoded, trim_hi=0.5, terms=pair | 0.924 | 0.0728 | 0.987 | 0.078 | -0.0095 | 0.26 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=encoded, trim_hi=0.7, terms=pair | 0.909 | 0.0899 | 0.984 | 0.079 | -0.0186 | 0.26 |
| register=True, registration_method=ecc, motion=affine, photometric=gain_offset, photometric_space=encoded, trim_hi=0.9, terms=pair | 0.862 | 0.1137 | 0.968 | 0.135 | -0.0067 | 0.28 |

### 3_tolerant_residual

| Setting | PLCC | RMSE | AUROC-high | FP_clean | bias | s / image |
|---|---:|---:|---:|---:|---:|---:|
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=pair | 0.945 | 0.0532 | 0.995 | 0.007 | -0.0205 | 0.35 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=0, veil_mode=signed, maxrf_tolerance=0 | 0.945 | 0.0532 | 0.995 | 0.007 | -0.0205 | 0.16 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=0, veil_mode=positive, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.920 | 0.0864 | 0.987 | 0.037 | 0.0295 | 0.07 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=0, veil_mode=positive, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.944 | 0.0523 | 0.995 | 0.007 | -0.0187 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=0, veil_mode=positive, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.920 | 0.0864 | 0.987 | 0.037 | 0.0295 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=0, veil_mode=positive, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.944 | 0.0523 | 0.995 | 0.007 | -0.0187 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=0, veil_mode=min, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.945 | 0.0532 | 0.995 | 0.007 | -0.0205 | 0.05 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=0, veil_mode=min, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.945 | 0.0532 | 0.995 | 0.007 | -0.0205 | 0.05 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=0, veil_mode=min, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.945 | 0.0532 | 0.995 | 0.007 | -0.0205 | 0.05 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=0, veil_mode=min, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.945 | 0.0532 | 0.995 | 0.007 | -0.0205 | 0.05 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=1, veil_mode=signed, maxrf_tolerance=0 | 0.950 | 0.0493 | 0.995 | 0.003 | -0.0230 | 0.43 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=1, veil_mode=positive, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.924 | 0.0743 | 0.986 | 0.011 | -0.0033 | 0.15 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=1, veil_mode=positive, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.924 | 0.0772 | 0.992 | 0.001 | -0.0466 | 0.09 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=1, veil_mode=positive, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.927 | 0.0732 | 0.987 | 0.015 | 0.0045 | 0.16 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=1, veil_mode=positive, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.933 | 0.0683 | 0.993 | 0.001 | -0.0404 | 0.09 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=1, veil_mode=min, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.946 | 0.0565 | 0.994 | 0.001 | -0.0306 | 0.05 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=1, veil_mode=min, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.924 | 0.0776 | 0.992 | 0.001 | -0.0470 | 0.05 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=1, veil_mode=min, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.949 | 0.0521 | 0.995 | 0.002 | -0.0270 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=1, veil_mode=min, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.933 | 0.0689 | 0.993 | 0.001 | -0.0410 | 0.05 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=signed, maxrf_tolerance=0 **(chosen)** | 0.950 | 0.0493 | 0.995 | 0.003 | -0.0231 | 1.02 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=positive, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.908 | 0.0839 | 0.984 | 0.007 | -0.0191 | 0.32 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=positive, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.896 | 0.0992 | 0.989 | 0.001 | -0.0605 | 0.14 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=positive, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.920 | 0.0775 | 0.985 | 0.011 | -0.0078 | 0.32 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=positive, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.915 | 0.0860 | 0.990 | 0.001 | -0.0516 | 0.16 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=min, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.927 | 0.0711 | 0.991 | 0.001 | -0.0396 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=min, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.896 | 0.0993 | 0.989 | 0.001 | -0.0606 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=min, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.941 | 0.0616 | 0.993 | 0.001 | -0.0328 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=min, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.915 | 0.0863 | 0.990 | 0.001 | -0.0519 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=3, veil_mode=signed, maxrf_tolerance=0 | 0.950 | 0.0493 | 0.995 | 0.002 | -0.0231 | 1.91 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=3, veil_mode=positive, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.892 | 0.0940 | 0.982 | 0.006 | -0.0306 | 0.54 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=3, veil_mode=positive, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.874 | 0.1138 | 0.987 | 0.001 | -0.0701 | 0.23 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=3, veil_mode=positive, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.909 | 0.0841 | 0.983 | 0.009 | -0.0175 | 0.57 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=3, veil_mode=positive, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.898 | 0.0992 | 0.988 | 0.001 | -0.0600 | 0.28 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=3, veil_mode=min, residual_sigma=1.0, residual_channel=max, maxrf_tolerance=0 | 0.911 | 0.0838 | 0.989 | 0.001 | -0.0473 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=3, veil_mode=min, residual_sigma=1.0, residual_channel=luma, maxrf_tolerance=0 | 0.874 | 0.1139 | 0.987 | 0.001 | -0.0701 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=3, veil_mode=min, residual_sigma=2.0, residual_channel=max, maxrf_tolerance=0 | 0.930 | 0.0713 | 0.991 | 0.001 | -0.0384 | 0.06 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=3, veil_mode=min, residual_sigma=2.0, residual_channel=luma, maxrf_tolerance=0 | 0.898 | 0.0994 | 0.988 | 0.001 | -0.0602 | 0.06 |

### 4_gradient_test

| Setting | PLCC | RMSE | AUROC-high | FP_clean | bias | s / image |
|---|---:|---:|---:|---:|---:|---:|
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=signed, maxrf_tolerance=0 **(chosen)** | 0.950 | 0.0493 | 0.995 | 0.003 | -0.0231 | 1.69 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=signed, maxrf_tolerance=1 | 0.950 | 0.0493 | 0.995 | 0.002 | -0.0232 | 0.10 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=signed, maxrf_tolerance=2 | 0.950 | 0.0493 | 0.995 | 0.002 | -0.0232 | 0.10 |
| register=True, registration_method=ecc, motion=affine, photometric=gain, photometric_space=linear, trim_hi=0.5, terms=tolerant, shift_radius=2, veil_mode=signed, maxrf_tolerance=3 | 0.950 | 0.0494 | 0.995 | 0.002 | -0.0233 | 0.10 |

