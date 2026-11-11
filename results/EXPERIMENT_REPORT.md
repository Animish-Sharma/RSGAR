# RSGAR – Automated Experiment Report

*Reflection-Severity-Guided Adaptive Restoration for Single-Image Reflection Removal* — Swati Y & Animish Sharma

> Generated automatically by `scripts/generate_report_assets.py` from the result files in `results/`. All numbers below are read from disk; statements about wins/losses are computed, not hand-written.

## 1. Setup

* **Data.** Physically based synthetic benchmark at 256×256 px (Fresnel double-surface ghosting, spatially varying defocus, heterogeneous attenuation masks, soft saturation, Poisson–Gaussian noise in low light). Splits: `calib`=120, `test`=120, `clean`=24, `rq4/glass_double`=48, `rq4/glass_single`=48, `rq4/lighting_daylight`=48, `rq4/lighting_lowlight`=48, `rq4/reflection_diffuse`=48, `rq4/reflection_specular`=48, `rq4/texture_smooth`=48, `rq4/texture_textured`=48. Source scenes for calibration and test splits are disjoint (Kodak 1–12 + 2 scikit-image photos vs Kodak 13–24 + 4 other photos; procedural scenes use different seeds).
* **Real-world data.** 0 real images were found under `data/real` (SIR2/Real20/Nature are supported by the loader but are not redistributable and were not available). **All quantitative results are therefore on synthetic data**; see Limitations.
* **Calibration.** Feature normalisation and the supervised gradient-boosted fusion (chosen over L1-logistic by source-grouped cross-validation) (and the 32 L1-logistic RQ3 subset models) were fitted on the calibration split only. Restoration operating point: severity dead-zone = 0.4, veil DCP power = 1.0, high-severity operator = `native`, selected on the calibration split by the rule *max mean global PSNR subject to, in every one of 3 source-grouped folds of the calibration split (worst fold), a mean low-severity PSNR loss <= 1 dB and a share of images losing more than 1 dB in low-severity regions <= 0.1; if no setting qualifies, the setting with the smallest summed relative excess over the two limits*. Data-driven simplification on the same split: no variational track (track_mix = 0) adopted (Section 7).
* **Fusion learner of the main pipeline.** Gradient-boosted (HistGradientBoosting) fusion (`severity.fusion_model: auto`); see Section 4 for the learner comparison.
* **Published baseline.** Li & Brown, *Single Image Layer Separation using Relative Smoothness* (CVPR 2014), implemented after the authors' released MATLAB code (`septRelSmo.m`; `rsgar/restoration/baseline_li_brown.py`) with λ = 50.0, β₀ = 20.0, η = 2.0, 3 iterations, threshold rule `released`, srgb RGB, normalisation `released`. It was compared with a line-by-line NumPy transliteration of that code, not with a MATLAB run. The same settings give the high-severity branch of the hybrid operator (`restoration.high_operator: li_brown`).
* **Runtime.** Mean RSGAR time 1.40 s / image (severity + restoration, single core) vs 0.58 s for the uniform baseline and 0.16 s for Li & Brown. Python 3.12.13, NumPy 2.5.4, SciPy 1.18.1, OpenCV 5.0.0.

## 2. RQ1 – Can local reflection severity be estimated reliably from a single image?

On 120 held-out test images the full estimator reaches a mean per-image PLCC of **0.550** (SROCC 0.533) against the specified oracle map $\mathcal{S}_{GT}$, an AUROC of **0.844** for detecting high-severity pixels, RMSE 0.267 against the absolute oracle and a mean regime IoU of 0.355. Pooled over all pixels: PLCC 0.579 against the per-image relative oracle (the per-image statistics use this one) and 0.660 against the absolute oracle shown in Fig. 3a; AUROC 0.866.
The low-severity regime is segmented best (IoU 0.629) and the med-severity regime worst (IoU 0.160).
Per-image PLCC correlates with the amount of contamination (Spearman ρ = 0.17, p = 0.0628).
Across glass thickness the PLCC ranges 0.480–0.606; across defocus blur 0.488–0.586 (Table `rq1_strata`).

**Answer.** Severity is moderately reliable: well above chance (AUROC 0.84) and moderately good at ranking regions within an image (per-image SROCC 0.53), but far from the oracle. On reflection-free images the largest false-positive responses occur on kodim23 (min 30.2 dB; 1 of the 6 lowest clean crops) and kodim13 (min 38.2 dB; 4 of the 6 lowest clean crops); in development these were defocused backgrounds and hazy/low-texture content, which local cues cannot tell apart from a blurred reflection layer.

| Statistic | PLCC ↑ | SROCC ↑ | RMSE ↓ | AUROC(high) ↑ | IoU low ↑ | IoU med ↑ | IoU high ↑ | mIoU ↑ |
|---|---|---|---|---|---|---|---|---|
| per-image | 0.550 ± 0.271 | 0.533 ± 0.288 | 0.267 ± 0.091 | 0.844 ± 0.131 | 0.629 ± 0.227 | 0.160 ± 0.092 | 0.275 ± 0.269 | 0.355 ± 0.124 |
| pooled (rel. oracle) | 0.579 | 0.589 | 0.283 | 0.866 | – | – | – | – |

| Stratum | n | PLCC | SROCC | RMSE | AUROC | mIoU |
|---|---|---|---|---|---|---|
| Glass thickness: 2–4 mm | 32 | 0.606 | 0.625 | 0.255 | 0.868 | 0.365 |
| Glass thickness: 4–7 mm | 65 | 0.548 | 0.514 | 0.274 | 0.835 | 0.354 |
| Glass thickness: 7–10 mm | 23 | 0.480 | 0.460 | 0.265 | 0.837 | 0.343 |
| Defocus σr: 2.5–4 | 60 | 0.586 | 0.553 | 0.293 | 0.864 | 0.353 |
| Defocus σr: σr>4 | 29 | 0.544 | 0.574 | 0.268 | 0.838 | 0.359 |
| Defocus σr: σr<2.5 | 31 | 0.488 | 0.457 | 0.219 | 0.812 | 0.357 |
| Reflection strength: strong | 48 | 0.605 | 0.631 | 0.318 | 0.853 | 0.357 |
| Reflection strength: weak | 28 | 0.443 | 0.383 | 0.194 | 0.826 | 0.343 |
| Reflection strength: moderate | 44 | 0.559 | 0.523 | 0.259 | 0.846 | 0.361 |
| Glass type: double | 44 | 0.599 | 0.582 | 0.273 | 0.866 | 0.388 |
| Glass type: single | 76 | 0.522 | 0.505 | 0.265 | 0.832 | 0.336 |
| Mask type: diffuse | 33 | 0.529 | 0.525 | 0.292 | 0.822 | 0.342 |
| Mask type: sheet | 27 | 0.598 | 0.613 | 0.306 | 0.870 | 0.354 |
| Mask type: specular | 24 | 0.515 | 0.460 | 0.220 | 0.815 | 0.372 |
| Mask type: mixed | 36 | 0.558 | 0.530 | 0.248 | 0.864 | 0.357 |

## 3. RQ2 – Does severity-guided restoration preserve structure better than uniform restoration?

* **Against the classical uniform baseline** (λ_med): RSGAR changes global PSNR by +1.98 dB (win rate 93%, Holm-corrected p = <1e-4), EPI by +0.0046 (p = <1e-4) and low-severity PSNR by +8.68 dB (p = <1e-4).
* **Against the untouched input:** global PSNR +0.75 dB (win rate 86%, p = <1e-4); low-severity PSNR -0.71 dB (p = 0.2944); high-severity PSNR +0.99 dB (p = <1e-4).
* **Against the same operators applied uniformly** (S ≡ 0.5, the fairest control): global PSNR +0.20 dB (win rate 40%, p = 1.0000); low-severity PSNR +3.73 dB (p = <1e-4); high-severity PSNR -0.30 dB (p = 0.0175).
* **Against a published classical method** (Li & Brown 2014, relative smoothness): it reaches 18.53 dB global PSNR (-1.86 dB vs the input), 20.09 dB in low-severity and 17.68 dB in high-severity regions. RSGAR − Li & Brown: global PSNR +2.60 dB (win rate 60%, p = 0.0003), low-severity PSNR +14.64 dB (p = <1e-4), high-severity PSNR -3.38 dB (p = <1e-4), SSIM +0.051 (p = <1e-4), EPI +0.0007 (p = 0.0005).
  With the gradient threshold exactly as printed in the paper's Eq. 7 the same method reaches 11.86 dB (-6.66 dB relative to the variant used above), so the comparison uses the stronger of the two variants in global PSNR.
* **High-severity operator.** RSGAR in this result set uses its native high-severity operator. With the Li & Brown layer separation as the high-severity operator at the same operating point (*RSGAR + Li & Brown high operator*), PSNR in high-severity regions is 14.26 dB against 14.30 dB for RSGAR (Li & Brown alone: 17.68 dB); low-severity PSNR is 34.50 against 34.73 dB and global PSNR 21.03 against 21.13 dB. RSGAR − hybrid: high-severity PSNR +0.04 dB (p = 1.0000; source-level p = 1.0000), medium-severity PSNR +0.08 dB (p = 0.3114; source-level p = 1.0000), low-severity PSNR +0.23 dB (p = 1.0000; source-level p = 1.0000), global PSNR +0.10 dB (p = 1.0000; source-level p = 1.0000). With the oracle severity map the hybrid reaches 17.36 dB in high-severity regions and 24.07 dB globally, against 18.36 dB and 24.71 dB for the native operator.
* **Oracle upper bound:** with the oracle severity map the same pipeline reaches 24.71 dB (+4.33 dB over input) while keeping low-severity PSNR at 36.16 dB (input 35.43 dB) — the adaptive mechanism itself breaks the uniform trade-off; the gap to RSGAR is entirely due to severity-estimation error.
* **Uniform trade-off.** Increasing the classical λ from low to high moves low-severity PSNR 29.04 → 23.38 dB and high-severity PSNR 13.79 → 14.32 dB. The constant-S sweep of the RSGAR operators shows the same dilemma: S≡0.25 → S≡1 moves low-severity PSNR 35.56 → 17.33 dB while high-severity PSNR goes 13.50 → 17.88 dB.
* **Simultaneous superiority across regimes.** RSGAR is at least as good as a uniform setting in *all three* regimes for 2 of 7 uniform settings; it does not dominate: Uniform classical λ_high, Uniform RSGAR-ops S≡0.25, Uniform RSGAR-ops S≡0.5, Uniform RSGAR-ops S≡0.75, Uniform RSGAR-ops S≡1.0.
* **Position relative to the constant-strength trade-off** (fig2a). At RSGAR's low-severity PSNR (34.73 dB) the interpolated constant-S curve reaches 13.70 dB in high-severity regions vs RSGAR's 14.30 dB (+0.60 dB); at RSGAR's high-severity PSNR it keeps only 32.24 dB in low-severity regions (+2.49 dB for RSGAR). 5 of 5 RSGAR operating points (severity floors) lie above the curve. This compares aggregate operating points rather than testing per image; the oracle point lies far beyond both (36.16 / 18.36 dB).

| Method | PSNR ↑ | SSIM ↑ | FSIM ↑ | FSIMc ↑ | GMSD ↓ | EPI ↑ | RSR ↑ |
|---|---|---|---|---|---|---|---|
| Input | 20.39 ± 5.68 | 0.8697 ± 0.1059 | 0.9339 | 0.9275 | 0.0899 | 0.8681 | 0.000 |
| Uniform classical λ_low | 19.81 ± 4.96 | 0.8556 ± 0.1045 | – | – | 0.0855 | 0.8688 | -0.207 |
| Uniform classical λ_med | 19.15 ± 4.43 | 0.8381 ± 0.1041 | 0.9163 | 0.9098 | 0.0971 | 0.8651 | -0.567 |
| Uniform classical λ_high | 18.30 ± 3.94 | 0.8102 ± 0.1048 | – | – | 0.1220 | 0.8577 | -1.239 |
| Li & Brown 2014 | 18.53 ± 4.11 | 0.8220 ± 0.1177 | 0.9372 | 0.9247 | 0.0822 | 0.8691 | -3.252 |
| Li & Brown 2014 (Eq. 7 threshold) | 11.86 ± 2.54 | 0.5233 ± 0.0894 | – | – | 0.2074 | 0.8280 | -23.919 |
| Uniform RSGAR-ops S≡0.25 | 20.58 ± 5.69 | 0.8705 ± 0.1054 | – | – | 0.0890 | 0.8685 | 0.043 |
| Uniform RSGAR-ops S≡0.5 | 20.93 ± 4.88 | 0.8711 ± 0.1045 | 0.9345 | 0.9283 | 0.0880 | 0.8675 | -0.010 |
| Uniform RSGAR-ops S≡0.75 | 19.96 ± 3.74 | 0.8614 ± 0.0969 | – | – | 0.0969 | 0.8633 | -2.081 |
| Uniform RSGAR-ops S≡1.0 | 16.75 ± 4.98 | 0.7461 ± 0.1669 | – | – | 0.1335 | 0.8335 | -12.690 |
| RSGAR | 21.13 ± 5.26 | 0.8735 ± 0.1024 | 0.9346 | 0.9282 | 0.0894 | 0.8698 | 0.121 |
| RSGAR (oracle S) | 24.71 ± 4.73 | 0.8894 ± 0.0996 | 0.9426 | 0.9369 | 0.0828 | 0.8666 | 0.553 |
| RSGAR + Li & Brown high operator | 21.03 ± 5.19 | 0.8744 ± 0.1015 | 0.9365 | 0.9302 | 0.0865 | 0.8691 | 0.067 |
| RSGAR + Li & Brown high operator (oracle S) | 24.07 ± 5.62 | 0.8862 ± 0.0987 | 0.9404 | 0.9349 | 0.0830 | 0.8637 | 0.495 |

| Method | PSNR low | PSNR med | PSNR high | SSIM low | SSIM high | EPI low | EPI high | RSR high |
|---|---|---|---|---|---|---|---|---|
| Input | 35.43 | 22.84 | 13.31 | 0.9593 | 0.6634 | 0.8960 | 0.8036 | 0.000 |
| Uniform classical λ_low | 29.04 | 21.28 | 13.79 | 0.9388 | 0.6781 | 0.8963 | 0.8050 | 0.088 |
| Uniform classical λ_med | 26.05 | 20.22 | 14.11 | 0.9163 | 0.6798 | 0.8919 | 0.8040 | 0.121 |
| Uniform classical λ_high | 23.38 | 19.05 | 14.32 | 0.8826 | 0.6707 | 0.8830 | 0.7997 | 0.115 |
| Li & Brown 2014 | 20.09 | 21.80 | 17.68 | 0.8627 | 0.7221 | 0.8970 | 0.8038 | 0.464 |
| Li & Brown 2014 (Eq. 7 threshold) | 11.00 | 12.57 | 14.62 | 0.5097 | 0.5308 | 0.8533 | 0.7605 | -0.201 |
| Uniform RSGAR-ops S≡0.25 | 35.56 | 23.11 | 13.50 | 0.9593 | 0.6662 | 0.8962 | 0.8039 | 0.042 |
| Uniform RSGAR-ops S≡0.5 | 30.99 | 24.61 | 14.60 | 0.9531 | 0.6819 | 0.8939 | 0.8034 | 0.250 |
| Uniform RSGAR-ops S≡0.75 | 23.39 | 24.49 | 17.03 | 0.9229 | 0.7123 | 0.8853 | 0.8024 | 0.547 |
| Uniform RSGAR-ops S≡1.0 | 17.33 | 19.45 | 17.88 | 0.7676 | 0.6987 | 0.8487 | 0.7819 | 0.405 |
| RSGAR | 34.73 | 22.97 | 14.30 | 0.9594 | 0.6750 | 0.8968 | 0.8043 | 0.172 |
| RSGAR (oracle S) | 36.16 | 24.91 | 18.36 | 0.9601 | 0.7314 | 0.8968 | 0.7909 | 0.602 |
| RSGAR + Li & Brown high operator | 34.50 | 22.90 | 14.26 | 0.9589 | 0.6777 | 0.8970 | 0.8033 | 0.158 |
| RSGAR + Li & Brown high operator (oracle S) | 36.05 | 25.66 | 17.36 | 0.9595 | 0.7163 | 0.8968 | 0.7905 | 0.517 |

| Baseline | Metric | mean Δ | 95% CI | win rate | p (Wilcoxon) | p (Holm) | r_rb | d_z | 95% CI (source) | p (source) | p (source, Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Uniform classical λ_med | PSNR | 1.980 | [1.640, 2.349] | 93% | <1e-4 | <1e-4 | 0.97 | 1.00 | [1.487, 2.490] | <1e-4 | 0.0009 |
| Uniform classical λ_med | SSIM | 0.035 | [0.030, 0.041] | 90% | <1e-4 | <1e-4 | 0.90 | 1.20 | [0.023, 0.047] | <1e-4 | 0.0044 |
| Uniform classical λ_med | EPI | 0.005 | [0.001, 0.008] | 78% | <1e-4 | <1e-4 | 0.51 | 0.25 | [0.000, 0.009] | 0.1187 | 1.0000 |
| Uniform classical λ_med | PSNR_low | 8.678 | [7.912, 9.442] | 98% | <1e-4 | <1e-4 | 0.99 | 2.07 | [7.684, 9.631] | <1e-4 | 0.0009 |
| Uniform classical λ_med | PSNR_high | 0.191 | [-0.182, 0.561] | 61% | 0.0608 | 1.0000 | 0.20 | 0.09 | [-0.302, 0.647] | 0.5226 | 1.0000 |
| Uniform classical λ_med | EPI_low | 0.005 | [0.001, 0.009] | 80% | <1e-4 | <1e-4 | 0.53 | 0.22 | [-0.000, 0.010] | 0.2288 | 1.0000 |
| Uniform classical λ_high | PSNR | 2.831 | [2.382, 3.320] | 98% | <1e-4 | <1e-4 | 0.99 | 1.08 | [2.195, 3.513] | <1e-4 | 0.0009 |
| Uniform classical λ_high | SSIM | 0.063 | [0.055, 0.071] | 92% | <1e-4 | <1e-4 | 0.94 | 1.42 | [0.044, 0.082] | <1e-4 | 0.0020 |
| Uniform classical λ_high | EPI | 0.012 | [0.007, 0.018] | 84% | <1e-4 | <1e-4 | 0.68 | 0.40 | [0.006, 0.020] | 0.0040 | 0.2523 |
| Uniform classical λ_high | PSNR_low | 11.345 | [10.531, 12.158] | 99% | <1e-4 | <1e-4 | 1.00 | 2.55 | [10.291, 12.324] | <1e-4 | 0.0009 |
| Uniform classical λ_high | PSNR_high | -0.023 | [-0.466, 0.430] | 56% | 0.3888 | 1.0000 | 0.09 | -0.01 | [-0.705, 0.612] | 1.0000 | 1.0000 |
| Uniform classical λ_high | EPI_low | 0.014 | [0.007, 0.021] | 86% | <1e-4 | <1e-4 | 0.68 | 0.37 | [0.006, 0.023] | 0.0056 | 0.3360 |
| Uniform RSGAR-ops S≡0.5 | PSNR | 0.205 | [-0.117, 0.566] | 40% | 0.4214 | 1.0000 | -0.08 | 0.11 | [-0.250, 0.706] | 1.0000 | 1.0000 |
| Uniform RSGAR-ops S≡0.5 | SSIM | 0.002 | [0.001, 0.004] | 59% | 0.0095 | 0.3114 | 0.27 | 0.26 | [0.000, 0.005] | 0.0599 | 1.0000 |
| Uniform RSGAR-ops S≡0.5 | EPI | 0.002 | [0.001, 0.003] | 63% | <1e-4 | 0.0015 | 0.44 | 0.40 | [0.001, 0.004] | 0.0005 | 0.0411 |
| Uniform RSGAR-ops S≡0.5 | PSNR_low | 3.734 | [2.905, 4.596] | 79% | <1e-4 | <1e-4 | 0.78 | 0.79 | [2.258, 5.312] | 0.0002 | 0.0153 |
| Uniform RSGAR-ops S≡0.5 | PSNR_high | -0.302 | [-0.509, -0.073] | 31% | 0.0004 | 0.0175 | -0.38 | -0.25 | [-0.533, -0.043] | 0.0066 | 0.3814 |
| Uniform RSGAR-ops S≡0.5 | EPI_low | 0.003 | [0.002, 0.004] | 90% | <1e-4 | <1e-4 | 0.86 | 0.52 | [0.002, 0.004] | <1e-4 | 0.0014 |
| Uniform RSGAR-ops S≡1.0 | PSNR | 4.385 | [3.063, 5.687] | 64% | <1e-4 | <1e-4 | 0.55 | 0.60 | [1.875, 7.108] | 0.0003 | 0.0256 |
| Uniform RSGAR-ops S≡1.0 | SSIM | 0.127 | [0.099, 0.158] | 85% | <1e-4 | <1e-4 | 0.88 | 0.78 | [0.059, 0.211] | <1e-4 | 0.0020 |
| Uniform RSGAR-ops S≡1.0 | EPI | 0.036 | [0.028, 0.045] | 97% | <1e-4 | <1e-4 | 0.94 | 0.78 | [0.023, 0.054] | <1e-4 | 0.0009 |
| Uniform RSGAR-ops S≡1.0 | PSNR_low | 17.399 | [16.093, 18.724] | 100% | <1e-4 | <1e-4 | 1.00 | 2.35 | [14.921, 20.129] | <1e-4 | 0.0009 |
| Uniform RSGAR-ops S≡1.0 | PSNR_high | -3.578 | [-4.334, -2.812] | 13% | <1e-4 | <1e-4 | -0.75 | -0.85 | [-4.810, -1.646] | 0.0019 | 0.1255 |
| Uniform RSGAR-ops S≡1.0 | EPI_low | 0.048 | [0.038, 0.060] | 97% | <1e-4 | <1e-4 | 0.96 | 0.78 | [0.031, 0.072] | <1e-4 | 0.0009 |
| Li & Brown 2014 | PSNR | 2.605 | [1.752, 3.514] | 60% | <1e-4 | 0.0003 | 0.48 | 0.53 | [1.225, 4.409] | 0.0013 | 0.0915 |
| Li & Brown 2014 | SSIM | 0.051 | [0.036, 0.070] | 81% | <1e-4 | <1e-4 | 0.79 | 0.54 | [0.025, 0.091] | <1e-4 | 0.0009 |
| Li & Brown 2014 | EPI | 0.001 | [-0.001, 0.002] | 70% | <1e-4 | 0.0005 | 0.47 | 0.09 | [-0.001, 0.002] | 0.0342 | 1.0000 |
| Li & Brown 2014 | PSNR_low | 14.636 | [13.486, 15.815] | 100% | <1e-4 | <1e-4 | 1.00 | 2.26 | [13.037, 16.511] | <1e-4 | 0.0009 |
| Li & Brown 2014 | PSNR_high | -3.385 | [-4.041, -2.729] | 13% | <1e-4 | <1e-4 | -0.82 | -0.92 | [-4.478, -1.742] | 0.0008 | 0.0629 |
| Li & Brown 2014 | EPI_low | -0.000 | [-0.002, 0.001] | 70% | 0.0054 | 0.1931 | 0.29 | -0.04 | [-0.002, 0.001] | 0.6705 | 1.0000 |
| Input | PSNR | 0.748 | [0.519, 0.997] | 86% | <1e-4 | <1e-4 | 0.83 | 0.55 | [0.405, 1.122] | 0.0010 | 0.0753 |
| Input | SSIM | 0.004 | [0.002, 0.006] | 72% | <1e-4 | <1e-4 | 0.57 | 0.39 | [0.002, 0.006] | 0.0013 | 0.0915 |
| Input | EPI | 0.002 | [0.001, 0.002] | 72% | <1e-4 | <1e-4 | 0.54 | 0.45 | [0.001, 0.002] | 0.0008 | 0.0629 |
| Input | PSNR_low | -0.706 | [-1.208, -0.283] | 67% | 0.0087 | 0.2944 | 0.28 | -0.27 | [-1.760, -0.060] | 0.3038 | 1.0000 |
| Input | PSNR_high | 0.992 | [0.764, 1.251] | 95% | <1e-4 | <1e-4 | 0.98 | 0.73 | [0.618, 1.462] | <1e-4 | 0.0009 |
| Input | EPI_low | 0.001 | [0.000, 0.001] | 66% | 0.0010 | 0.0396 | 0.35 | 0.36 | [0.000, 0.001] | 0.0077 | 0.4384 |
| RSGAR + Li & Brown high operator | PSNR | 0.099 | [-0.051, 0.267] | 28% | 0.7749 | 1.0000 | -0.04 | 0.11 | [-0.097, 0.364] | 0.5798 | 1.0000 |
| RSGAR + Li & Brown high operator | SSIM | -0.001 | [-0.002, 0.000] | 35% | 0.8551 | 1.0000 | -0.02 | -0.12 | [-0.002, 0.000] | 0.3247 | 1.0000 |
| RSGAR + Li & Brown high operator | EPI | 0.001 | [-0.000, 0.001] | 52% | <1e-4 | <1e-4 | 0.64 | 0.16 | [-0.000, 0.002] | 0.0034 | 0.2153 |
| RSGAR + Li & Brown high operator | PSNR_low | 0.227 | [0.060, 0.420] | 23% | 0.6695 | 1.0000 | -0.05 | 0.22 | [-0.048, 0.627] | 0.9323 | 1.0000 |
| RSGAR + Li & Brown high operator | PSNR_high | 0.043 | [-0.114, 0.224] | 24% | 0.1978 | 1.0000 | -0.16 | 0.05 | [-0.130, 0.289] | 0.2462 | 1.0000 |
| RSGAR + Li & Brown high operator | EPI_low | -0.000 | [-0.001, 0.000] | 28% | 0.5881 | 1.0000 | 0.07 | -0.06 | [-0.001, 0.000] | 0.1674 | 1.0000 |

**Source-level check (pseudo-replication).** The 120 test images are crops of 18 source photographs, so the image-level tests overstate the number of independent observations. The paired differences were therefore averaged within each source and the 18 source means tested with a Wilcoxon signed-rank test (Holm-corrected over the same family); the 95% CI of the mean difference comes from a cluster bootstrap that resamples sources.

Of 115 comparisons, 76 are significant at 0.05 at image level and 40 at source level; 36 lose significance at source level (Uniform classical λ_low / EPI, Uniform classical λ_low / PSNR_high, Uniform classical λ_low / EPI_low, Uniform classical λ_med / EPI, Uniform classical λ_med / FSIM, Uniform classical λ_med / EPI_low and 30 more) and 0 gain it. The cluster-bootstrap CI excludes zero in 70 of 115 comparisons.

Headline comparisons — vs Uniform RSGAR-ops S≡0.5 (PSNR): Δ +0.20, image-level p = 1.0000, source-level p = 1.0000, source-bootstrap CI [-0.25, 0.71]; vs Uniform RSGAR-ops S≡0.5 (PSNR_low): Δ +3.73, image-level p = <1e-4, source-level p = 0.0153, source-bootstrap CI [2.26, 5.31]; vs Input (PSNR): Δ +0.75, image-level p = <1e-4, source-level p = 0.0753, source-bootstrap CI [0.41, 1.12]; vs Input (PSNR_low): Δ -0.71, image-level p = 0.2944, source-level p = 1.0000, source-bootstrap CI [-1.76, -0.06]; vs Uniform classical λ_med (PSNR): Δ +1.98, image-level p = <1e-4, source-level p = 0.0009, source-bootstrap CI [1.49, 2.49]; vs Li & Brown 2014 (PSNR): Δ +2.60, image-level p = 0.0003, source-level p = 0.0915, source-bootstrap CI [1.23, 4.41]; vs Li & Brown 2014 (PSNR_low): Δ +14.64, image-level p = <1e-4, source-level p = 0.0009, source-bootstrap CI [13.04, 16.51]. **2 of these 7 headline conclusions change at source level** (Input / PSNR, Li & Brown 2014 / PSNR).

| Variant | PSNR | SSIM | EPI | PSNR low | PSNR high | EPI low |
|---|---|---|---|---|---|---|
| veil subtraction only | 21.12 | 0.8708 | 0.8675 | 34.71 | 14.29 | 0.8963 |
| w/o Track 1 (variational) (component already off in the tuned pipeline: row = full RSGAR) | 21.13 | 0.8735 | 0.8698 | 34.73 | 14.30 | 0.8968 |
| w/o pyramid blending (per-pixel mix) | 21.12 | 0.8730 | 0.8696 | 34.62 | 14.30 | 0.8968 |
| full RSGAR | 21.13 | 0.8735 | 0.8698 | 34.73 | 14.30 | 0.8968 |

**Component contributions to global PSNR** (ablated variant − full RSGAR, test split). Removing Laplacian-pyramid blending (replaced by a per-pixel mix) changes global PSNR by -0.016 dB; everything beyond veil subtraction (the variational solver together with the medium-regime band smoothing and the high-regime gradient attenuation) changes global PSNR by -0.016 dB — below 0.05 dB, so these components do not measurably contribute to global PSNR on this benchmark. Already switched off in the tuned pipeline, so the ablation row equals the RSGAR row and measures nothing on the test split: the Track-1 variational solver (row − RSGAR = +0.000 dB).

**Answer.** *Versus classical uniform restoration* (λ_med), RSGAR shows a significant gain (+8.68 dB, p = <1e-4) in low-severity PSNR, a significant gain (+0.035, p = <1e-4) in SSIM and a significant gain (+0.0046, p = <1e-4) in EPI — clean regions are preserved far better, while the edge-preservation index moves only slightly. *Versus the same operators at a constant strength* (S ≡ 0.5), the global PSNR shows no significant change (+0.20 dB, p = 1.0000), low-severity PSNR shows a significant gain (+3.73 dB, p = <1e-4) and high-severity PSNR a significant loss (-0.30 dB, p = 0.0175). *Versus the input*, low-severity PSNR shows no significant change (-0.71 dB, p = 0.2944); the median image is unchanged (+0.01 dB), but 13 of 119 images (11%) lose more than 1 dB there (worst -16.4 dB) — false positives affect a minority of images but are costly when they occur. With the oracle map the same pipeline improves every regime at once, so the adaptive mechanism works; the estimated map recovers 17% of the oracle's global gain (Pareto plots `fig2a`/`fig2b`).

## 4. RQ3 – Which feature combination estimates severity most reliably?

* Best configuration by PLCC: **All 5, gradient boosting** (PLCC 0.550); the full model scores 0.526 (rank 2 of 41).
* Best single family: **Edge/Structural** (0.445); worst single family: Spatial/Ghosting (0.325).
* Greedy forward selection order: Edge/Structural (0.445) → Local Contrast (0.481) → Spatial/Ghosting (0.495) → Colour/Luminance (0.520) → Frequency (0.526).
* Leave-one-out: removing Edge/Structural costs the most PLCC (+0.033).
* Full vs *All 5, no gate*: ΔPLCC +0.000 (p = 0.9000), ΔPSNR +0.084 dB (p = 0.2178).
* Full vs *All 5, no GF*: ΔPLCC +0.005 (p = <1e-4), ΔPSNR +0.003 dB (p = 0.0002).
* Full vs *All 5, no gate, no GF*: ΔPLCC +0.006 (p = 0.4877), ΔPSNR +0.084 dB (p = 0.3405).
* Full vs *All 5, entropy fusion (unsup.)*: ΔPLCC +0.100 (p = 0.0004), ΔPSNR +0.349 dB (p = 0.0009).
* Full vs *Edge/Structural*: ΔPLCC +0.080 (p = 0.0024), ΔPSNR +0.352 dB (p = 0.0005).
* Fusion strategy: supervised L1-logistic 0.526 vs unsupervised entropy–variance 0.426 PLCC.

**Fusion learner (gradient boosting vs L1-logistic, all five families, gate + guided filter).** On the test split the gradient-boosted model reaches a mean per-image PLCC of 0.550 against 0.526 for the logistic model (paired Δ +0.025, p = 0.4429; source-level p = 0.1964, CI [-0.015, 0.073]); its clean-pixel false-positive rate (oracle < 0.1, estimate > 0.17) is 29.3% against 50.5% (paired Δ -0.212, p = <1e-4; source-level p = 0.0019, CI [-0.321, -0.101]). Downstream PSNR: 21.13 vs 21.01 dB (paired Δ +0.12 dB, p = 0.1827; source-level p = 0.5226, CI [-0.07, 0.36]); low-severity PSNR 34.73 vs 34.23 dB (paired Δ +0.50 dB, p = <1e-4; source-level p = 0.0040, CI [0.07, 1.05]).

On the test split gradient boosting is better on PLCC and better on clean-pixel FP rate.

Calibration-split model selection (3 folds grouped by transmission source; score = log-loss + 1 × clean-pixel FP rate): gradient boosting 0.788 (log-loss 0.485, FP rate 30.3%, pooled PLCC 0.656) vs logistic 1.138 (log-loss 0.615, FP rate 52.4%, pooled PLCC 0.537); calibration selected gradient boosting.

The main pipeline of this run (RQ1, RQ2, RQ4) used the gradient-boosted fusion (`severity.fusion_model: auto`); every row of the RQ3 subset study, including *Full RSGAR (all 5 + gate + GF)*, uses the L1-logistic learner so that subsets are compared with one learner.

| Learner | PLCC ↑ | SROCC ↑ | RMSE ↓ | AUROC ↑ | FP clean ↓ | PSNR | PSNR low | PSNR high | CV log-loss ↓ | CV FP clean ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| L1-logistic | 0.526 | 0.520 | 0.278 | 0.834 | 0.505 | 21.01 | 34.23 | 14.26 | 0.615 | 0.524 |
| Gradient boosting (HGB) | 0.550 | 0.533 | 0.267 | 0.844 | 0.293 | 21.13 | 34.73 | 14.30 | 0.485 | 0.303 |

| Rank | Configuration | #fam | PLCC | SROCC | AUROC | mIoU | FP clean ↓ | PSNR | SSIM | EPI | PSNR low | PSNR high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | All 5, gradient boosting | 5 | 0.550 | 0.533 | 0.844 | 0.355 | 0.293 | 21.13 | 0.8735 | 0.8698 | 34.73 | 14.30 |
| 2 | Full RSGAR (all 5 + gate + GF) | 5 | 0.526 | 0.520 | 0.834 | 0.329 | 0.505 | 21.01 | 0.8723 | 0.8690 | 34.23 | 14.26 |
| 3 | All 5, no gate | 5 | 0.525 | 0.511 | 0.829 | 0.315 | 0.592 | 20.93 | 0.8684 | 0.8684 | 33.99 | 14.20 |
| 4 | All 5, no GF | 5 | 0.521 | 0.512 | 0.832 | 0.331 | 0.493 | 21.01 | 0.8717 | 0.8687 | 34.13 | 14.28 |
| 5 | Spatial/Ghosting + Edge/Structural + Local Contrast + Colour/Luminance | 4 | 0.520 | 0.517 | 0.833 | 0.327 | 0.486 | 20.97 | 0.8719 | 0.8688 | 34.26 | 14.21 |
| 6 | All 5, no gate, no GF | 5 | 0.520 | 0.503 | 0.827 | 0.317 | 0.579 | 20.93 | 0.8678 | 0.8681 | 33.89 | 14.22 |
| 7 | Spatial/Ghosting + Edge/Structural + Local Contrast + Frequency | 4 | 0.504 | 0.484 | 0.815 | 0.301 | 0.552 | 20.94 | 0.8728 | 0.8690 | 34.39 | 14.18 |
| 8 | Edge/Structural + Local Contrast + Frequency + Colour/Luminance | 4 | 0.499 | 0.495 | 0.816 | 0.316 | 0.528 | 21.01 | 0.8721 | 0.8691 | 34.13 | 14.29 |
| 9 | Spatial/Ghosting + Edge/Structural + Frequency + Colour/Luminance | 4 | 0.496 | 0.490 | 0.813 | 0.305 | 0.537 | 20.65 | 0.8696 | 0.8685 | 34.27 | 13.87 |
| 10 | Spatial/Ghosting + Edge/Structural + Local Contrast | 3 | 0.495 | 0.476 | 0.812 | 0.295 | 0.562 | 20.88 | 0.8724 | 0.8689 | 34.45 | 14.11 |
| 11 | Edge/Structural + Frequency + Colour/Luminance | 3 | 0.495 | 0.491 | 0.814 | 0.304 | 0.544 | 20.69 | 0.8700 | 0.8688 | 34.27 | 13.89 |
| 12 | Edge/Structural + Local Contrast + Colour/Luminance | 3 | 0.493 | 0.491 | 0.814 | 0.310 | 0.504 | 20.93 | 0.8717 | 0.8689 | 34.23 | 14.19 |
| 13 | Spatial/Ghosting + Local Contrast + Frequency + Colour/Luminance | 4 | 0.493 | 0.495 | 0.817 | 0.322 | 0.558 | 21.03 | 0.8723 | 0.8690 | 34.15 | 14.26 |
| 14 | Edge/Structural + Local Contrast + Frequency | 3 | 0.486 | 0.466 | 0.803 | 0.298 | 0.571 | 20.95 | 0.8727 | 0.8692 | 34.36 | 14.20 |
| 15 | Edge/Structural + Local Contrast | 2 | 0.481 | 0.460 | 0.801 | 0.296 | 0.569 | 20.85 | 0.8722 | 0.8689 | 34.48 | 14.07 |
| 16 | Spatial/Ghosting + Local Contrast + Colour/Luminance | 3 | 0.476 | 0.479 | 0.812 | 0.318 | 0.551 | 20.89 | 0.8720 | 0.8688 | 34.38 | 14.09 |
| 17 | Spatial/Ghosting + Edge/Structural + Colour/Luminance | 3 | 0.475 | 0.476 | 0.799 | 0.296 | 0.533 | 20.67 | 0.8699 | 0.8686 | 34.49 | 13.82 |
| 18 | Edge/Structural + Colour/Luminance | 2 | 0.475 | 0.476 | 0.801 | 0.293 | 0.540 | 20.71 | 0.8702 | 0.8689 | 34.49 | 13.83 |
| 19 | Spatial/Ghosting + Edge/Structural + Frequency | 3 | 0.461 | 0.431 | 0.778 | 0.277 | 0.695 | 20.69 | 0.8714 | 0.8686 | 34.54 | 13.87 |
| 20 | Spatial/Ghosting + Local Contrast + Frequency | 3 | 0.460 | 0.450 | 0.794 | 0.292 | 0.590 | 20.94 | 0.8727 | 0.8691 | 34.45 | 14.14 |
| 21 | Local Contrast + Frequency + Colour/Luminance | 3 | 0.457 | 0.469 | 0.800 | 0.312 | 0.581 | 20.92 | 0.8716 | 0.8690 | 34.18 | 14.15 |
| 22 | Edge/Structural + Frequency | 2 | 0.457 | 0.427 | 0.785 | 0.270 | 0.783 | 20.70 | 0.8719 | 0.8687 | 34.83 | 13.82 |
| 23 | Spatial/Ghosting + Frequency + Colour/Luminance | 3 | 0.448 | 0.452 | 0.783 | 0.279 | 0.544 | 20.64 | 0.8702 | 0.8687 | 34.54 | 13.77 |
| 24 | Frequency + Colour/Luminance | 2 | 0.448 | 0.449 | 0.785 | 0.274 | 0.563 | 20.68 | 0.8709 | 0.8687 | 34.65 | 13.78 |
| 25 | Spatial/Ghosting + Edge/Structural | 2 | 0.446 | 0.426 | 0.770 | 0.268 | 0.701 | 20.72 | 0.8718 | 0.8689 | 34.79 | 13.82 |
| 26 | Spatial/Ghosting + Local Contrast | 2 | 0.446 | 0.436 | 0.790 | 0.293 | 0.627 | 20.87 | 0.8722 | 0.8688 | 34.53 | 14.05 |
| 27 | Edge/Structural | 1 | 0.445 | 0.418 | 0.777 | 0.262 | 0.786 | 20.66 | 0.8716 | 0.8687 | 35.01 | 13.70 |
| 28 | Local Contrast + Colour/Luminance | 2 | 0.440 | 0.452 | 0.789 | 0.304 | 0.577 | 20.86 | 0.8718 | 0.8689 | 34.50 | 14.03 |
| 29 | Local Contrast + Frequency | 2 | 0.431 | 0.434 | 0.775 | 0.292 | 0.590 | 20.87 | 0.8721 | 0.8690 | 34.52 | 14.06 |
| 30 | All 5, entropy fusion (unsup.) | 5 | 0.426 | 0.335 | 0.750 | 0.257 | 0.403 | 20.66 | 0.8711 | 0.8686 | 34.24 | 13.83 |
| 31 | Local Contrast | 1 | 0.420 | 0.425 | 0.771 | 0.284 | 0.589 | 20.79 | 0.8718 | 0.8688 | 34.67 | 13.93 |
| 32 | Spatial/Ghosting + Frequency | 2 | 0.415 | 0.401 | 0.760 | 0.261 | 0.722 | 20.68 | 0.8713 | 0.8686 | 34.78 | 13.79 |
| 33 | Frequency | 1 | 0.356 | 0.337 | 0.728 | 0.230 | 0.872 | 20.60 | 0.8711 | 0.8683 | 35.02 | 13.65 |
| 34 | Spatial/Ghosting + Colour/Luminance | 2 | 0.349 | 0.377 | 0.730 | 0.246 | 0.613 | 20.67 | 0.8707 | 0.8688 | 35.18 | 13.66 |
| 35 | Edge/Structural only (unsup. map) | 1 | 0.346 | 0.283 | 0.713 | 0.265 | 0.593 | 20.85 | 0.8721 | 0.8685 | 34.93 | 13.96 |
| 36 | Colour/Luminance | 1 | 0.342 | 0.374 | 0.724 | 0.241 | 0.594 | 20.65 | 0.8705 | 0.8689 | 35.22 | 13.64 |
| 37 | Frequency only (unsup. map) | 1 | 0.328 | 0.272 | 0.697 | 0.260 | 0.450 | 20.35 | 0.8646 | 0.8678 | 32.98 | 13.86 |
| 38 | Spatial/Ghosting | 1 | 0.325 | 0.329 | 0.714 | 0.231 | 0.888 | 20.64 | 0.8712 | 0.8687 | 35.38 | 13.58 |
| 39 | Local Contrast only (unsup. map) | 1 | 0.323 | 0.294 | 0.717 | 0.233 | 0.356 | 20.12 | 0.8608 | 0.8667 | 31.44 | 13.93 |
| 40 | Spatial/Ghosting only (unsup. map) | 1 | 0.322 | 0.234 | 0.699 | 0.247 | 0.368 | 20.13 | 0.8651 | 0.8663 | 30.40 | 14.24 |
| 41 | Colour/Luminance only (unsup. map) | 1 | 0.288 | 0.250 | 0.683 | 0.238 | 0.461 | 20.62 | 0.8675 | 0.8678 | 34.33 | 13.77 |

| Step / family | Families | PLCC | PSNR | LOO ΔPLCC | LOO ΔPSNR |
|---|---|---|---|---|---|
| +Edge/Structural | Edge/Structural | 0.445 | 20.66 | 0.033 | -0.014 |
| +Local Contrast | Edge/Structural, Local Contrast | 0.481 | 20.85 | 0.030 | 0.365 |
| +Spatial/Ghosting | Edge/Structural, Local Contrast, Spatial/Ghosting | 0.495 | 20.88 | 0.027 | 0.004 |
| +Colour/Luminance | Edge/Structural, Local Contrast, Spatial/Ghosting, Colour/Luminance | 0.520 | 20.97 | 0.022 | 0.072 |
| +Frequency | Edge/Structural, Local Contrast, Spatial/Ghosting, Colour/Luminance, Frequency | 0.526 | 21.01 | 0.006 | 0.044 |

## 5. RQ4 – Generalisation across glass and lighting conditions

* **glass_double**: RSGAR 18.97 dB vs uniform 17.31 dB (Δ +1.66, p = <1e-4), constant-S control 18.51 dB (Δ +0.46, p = 0.7411) and input 17.75 dB (Δ +1.21, p = <1e-4); severity PLCC 0.629.
* **glass_single**: RSGAR 22.54 dB vs uniform 20.64 dB (Δ +1.90, p = <1e-4), constant-S control 22.15 dB (Δ +0.39, p = 0.6509) and input 22.09 dB (Δ +0.45, p = <1e-4); severity PLCC 0.515.
* **lighting_daylight**: RSGAR 21.81 dB vs uniform 19.68 dB (Δ +2.13, p = <1e-4), constant-S control 21.37 dB (Δ +0.44, p = 0.8909) and input 21.36 dB (Δ +0.46, p = <1e-4); severity PLCC 0.496.
* **lighting_lowlight**: RSGAR 20.74 dB vs uniform 19.25 dB (Δ +1.49, p = <1e-4), constant-S control 20.67 dB (Δ +0.07, p = 0.9878) and input 19.79 dB (Δ +0.94, p = <1e-4); severity PLCC 0.573.
* **reflection_diffuse**: RSGAR 19.09 dB vs uniform 17.45 dB (Δ +1.63, p = <1e-4), constant-S control 19.16 dB (Δ -0.07, p = 0.3304) and input 18.17 dB (Δ +0.92, p = <1e-4); severity PLCC 0.533.
* **reflection_specular**: RSGAR 24.34 dB vs uniform 22.47 dB (Δ +1.87, p = <1e-4), constant-S control 24.14 dB (Δ +0.20, p = 0.8668) and input 23.98 dB (Δ +0.36, p = <1e-4); severity PLCC 0.570.
* **texture_smooth**: RSGAR 21.59 dB vs uniform 20.06 dB (Δ +1.52, p = <1e-4), constant-S control 20.32 dB (Δ +1.26, p = 0.0008) and input 20.16 dB (Δ +1.42, p = <1e-4); severity PLCC 0.688.
* **texture_textured**: RSGAR 20.42 dB vs uniform 18.85 dB (Δ +1.56, p = <1e-4), constant-S control 20.71 dB (Δ -0.29, p = 0.0008) and input 19.79 dB (Δ +0.62, p = <1e-4); severity PLCC 0.549.

**Summary.** RSGAR is significantly better (uncorrected Wilcoxon p < 0.05) than the classical uniform baseline in 8/8 conditions, than the input in 8/8 and than the constant-S control in 1/8; its mean PSNR is below the constant-S control in reflection_diffuse, texture_textured. 3 of the 4 factor contrasts of the PSNR gain below are significant at 0.05 (48+ images per level).

* Factor *glass*: PSNR gain +1.21 vs +0.45 dB (Mann–Whitney p = 0.0406); PLCC 0.629 vs 0.515 (p = 0.0686).
* Factor *lighting*: PSNR gain +0.46 vs +0.94 dB (Mann–Whitney p = 0.0612); PLCC 0.496 vs 0.573 (p = 0.0756).
* Factor *reflection*: PSNR gain +0.92 vs +0.36 dB (Mann–Whitney p = 0.0006); PLCC 0.533 vs 0.570 (p = 0.4395).
* Factor *texture*: PSNR gain +1.42 vs +0.62 dB (Mann–Whitney p = 0.0007); PLCC 0.688 vs 0.549 (p = 0.0030).

| Condition | Input | Uniform | Const. S | RSGAR | Oracle | ΔPSNR low | PLCC | p vs uniform | p vs input |
|---|---|---|---|---|---|---|---|---|---|
| glass_double | 17.75 | 17.31 | 18.51 | 18.97 | 23.31 | -0.20 | 0.629 | <1e-4 | <1e-4 |
| glass_single | 22.09 | 20.64 | 22.15 | 22.54 | 26.27 | -0.63 | 0.515 | <1e-4 | <1e-4 |
| lighting_daylight | 21.36 | 19.68 | 21.37 | 21.81 | 26.10 | -1.34 | 0.496 | <1e-4 | <1e-4 |
| lighting_lowlight | 19.79 | 19.25 | 20.67 | 20.74 | 24.43 | -0.03 | 0.573 | <1e-4 | <1e-4 |
| reflection_diffuse | 18.17 | 17.45 | 19.16 | 19.09 | 22.76 | -0.56 | 0.533 | <1e-4 | <1e-4 |
| reflection_specular | 23.98 | 22.47 | 24.14 | 24.34 | 27.81 | -1.08 | 0.570 | <1e-4 | <1e-4 |
| texture_smooth | 20.16 | 20.06 | 20.32 | 21.59 | 23.16 | -1.13 | 0.688 | <1e-4 | <1e-4 |
| texture_textured | 19.79 | 18.85 | 20.71 | 20.42 | 25.09 | -0.25 | 0.549 | <1e-4 | <1e-4 |

| Factor | Levels | mean gain (dB) | p (gain) | mean PLCC | p (PLCC) |
|---|---|---|---|---|---|
| glass | glass_double vs glass_single | 1.21 / 0.45 | 0.0406 | 0.629 / 0.515 | 0.0686 |
| lighting | lighting_daylight vs lighting_lowlight | 0.46 / 0.94 | 0.0612 | 0.496 / 0.573 | 0.0756 |
| reflection | reflection_diffuse vs reflection_specular | 0.92 / 0.36 | 0.0006 | 0.533 / 0.570 | 0.4395 |
| texture | texture_smooth vs texture_textured | 1.42 / 0.62 | 0.0007 | 0.688 / 0.549 | 0.0030 |

## 6. Identity preservation on reflection-free images

With S ≡ 0 the RSGAR operators return the input to within 45.3 dB PSNR (minimum) and EPI ≥ 0.9976, i.e. the adaptive design is identity-preserving by construction. End-to-end with the *estimated* severity, the median PSNR is 89.26 dB and 92% of clean images exceed 42 dB (minimum 30.16 dB); the uniform baseline reaches a median of 29.46 dB (0% > 42 dB).

| Method | median PSNR | min PSNR | mean EPI | min EPI | % PSNR > 42 dB |
|---|---|---|---|---|---|
| RSGAR (estimated S) | 89.26 | 30.16 | 0.9997 | 0.9976 | 92 |
| RSGAR operators with S ≡ 0 | 89.92 | 45.27 | 0.9997 | 0.9976 | 100 |
| Uniform classical λ_med | 29.46 | 22.17 | 0.9867 | 0.9584 | 0 |

## 7. Operating-point selection (calibration split)

Rule: *max mean global PSNR subject to, in every one of 3 source-grouped folds of the calibration split (worst fold), a mean low-severity PSNR loss <= 1 dB and a share of images losing more than 1 dB in low-severity regions <= 0.1; if no setting qualifies, the setting with the smallest summed relative excess over the two limits*. Selected: severity floor 0.4, veil DCP power 1.0, high-severity operator `native` (mean PSNR 21.81 dB, pooled low-severity loss -0.01 dB on 60 calibration images).

The 60 calibration images come from 16 sources and were split into 3 source-grouped folds of 20, 20, 20 images. Low-severity loss of the selected setting per fold: -0.05 dB, 0.12 dB, -0.09 dB (worst fold 0.12 dB, limit 1 dB).

Tail share of the selected setting (share of a fold's images that lose more than 1 dB in low-severity regions) per fold: 0%, 5%, 0% (worst fold 5%, limit `max_tail_share` = 10%).

3 of 40 settings satisfy both limits in every fold; 17 more satisfy the mean-loss limit but exceed the tail-share limit.

High-severity operator: the search covered `li_brown` and `native`; `native` was selected. The best admissible `li_brown` setting (severity floor 0.4, DCP power 2.0) reaches a mean PSNR of 21.65 dB (-0.16 dB relative to the selected setting).

The earlier pooled-mean rule would have selected severity floor 0.2, DCP power 1.0, high-severity operator `li_brown` (mean PSNR 22.72 dB, pooled loss 0.85 dB), whose worst-fold loss is 1.37 dB and worst-fold tail share 30%.

| severity_floor | dcp_power | high operator | medium mix | PSNR | PSNR low | PSNR high | low loss vs input | loss fold 1 | loss fold 2 | loss fold 3 | worst fold | tail fold 1 | tail fold 2 | tail fold 3 | worst tail | admissible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 1.0 | native | – | 22.72 | 34.69 | 16.05 | 0.58 | 0.29 | 1.05 | 0.41 | 1.05 | 30% | 30% | 15% | 30% | no |
| 0.0 | 2.0 | native | – | 22.42 | 34.96 | 15.65 | 0.30 | 0.07 | 0.71 | 0.13 | 0.71 | 15% | 25% | 10% | 25% | no |
| 0.1 | 1.0 | native | – | 22.49 | 34.88 | 15.77 | 0.39 | 0.14 | 0.77 | 0.27 | 0.77 | 15% | 25% | 10% | 25% | no |
| 0.1 | 2.0 | native | – | 22.23 | 35.10 | 15.41 | 0.17 | 0.01 | 0.47 | 0.02 | 0.47 | 10% | 25% | 5% | 25% | no |
| 0.2 | 1.0 | native | – | 22.27 | 35.04 | 15.48 | 0.23 | 0.08 | 0.52 | 0.10 | 0.52 | 10% | 25% | 10% | 25% | no |
| 0.2 | 2.0 | native | – | 22.03 | 35.20 | 15.17 | 0.06 | -0.01 | 0.28 | -0.08 | 0.28 | 0% | 15% | 5% | 15% | no |
| 0.3 | 1.0 | native | – | 22.04 | 35.18 | 15.20 | 0.09 | 0.01 | 0.30 | -0.02 | 0.30 | 0% | 20% | 5% | 20% | no |
| 0.3 | 2.0 | native | – | 21.83 | 35.28 | 14.94 | -0.01 | -0.04 | 0.14 | -0.12 | 0.14 | 0% | 15% | 0% | 15% | no |
| 0.4 | 1.0 | native | – | 21.81 | 35.28 | 14.93 | -0.01 | -0.05 | 0.12 | -0.09 | 0.12 | 0% | 5% | 0% | 5% | yes |
| 0.4 | 2.0 | native | – | 21.63 | 35.32 | 14.72 | -0.05 | -0.06 | 0.02 | -0.12 | 0.02 | 0% | 0% | 0% | 0% | yes |
| 0.0 | 1.0 | li_brown | 0 | 22.66 | 34.43 | 15.99 | 0.84 | 0.59 | 1.40 | 0.52 | 1.40 | 25% | 30% | 15% | 30% | no |
| 0.0 | 2.0 | li_brown | 0 | 22.52 | 34.56 | 15.79 | 0.71 | 0.45 | 1.24 | 0.43 | 1.24 | 15% | 30% | 10% | 30% | no |
| 0.1 | 1.0 | li_brown | 0 | 22.43 | 34.64 | 15.69 | 0.62 | 0.37 | 1.10 | 0.40 | 1.10 | 15% | 25% | 10% | 25% | no |
| 0.1 | 2.0 | li_brown | 0 | 22.30 | 34.75 | 15.52 | 0.52 | 0.29 | 0.94 | 0.32 | 0.94 | 15% | 20% | 10% | 20% | no |
| 0.2 | 1.0 | li_brown | 0 | 22.20 | 34.83 | 15.40 | 0.44 | 0.21 | 0.83 | 0.27 | 0.83 | 15% | 20% | 10% | 20% | no |
| 0.2 | 2.0 | li_brown | 0 | 22.09 | 34.92 | 15.26 | 0.35 | 0.15 | 0.72 | 0.20 | 0.72 | 10% | 15% | 10% | 15% | no |
| 0.3 | 1.0 | li_brown | 0 | 21.98 | 35.01 | 15.13 | 0.26 | 0.05 | 0.60 | 0.14 | 0.60 | 5% | 15% | 10% | 15% | no |
| 0.3 | 2.0 | li_brown | 0 | 21.87 | 35.08 | 15.00 | 0.19 | 0.00 | 0.52 | 0.06 | 0.52 | 0% | 15% | 5% | 15% | no |
| 0.4 | 1.0 | li_brown | 0 | 21.74 | 35.17 | 14.86 | 0.09 | -0.05 | 0.35 | -0.02 | 0.35 | 0% | 15% | 0% | 15% | no |
| 0.4 | 2.0 | li_brown | 0 | 21.65 | 35.23 | 14.74 | 0.04 | -0.07 | 0.28 | -0.08 | 0.28 | 0% | 10% | 0% | 10% | yes |
| 0.0 | 1.0 | li_brown | 0.5 | 23.30 | 33.40 | 17.10 | 1.87 | 1.13 | 2.71 | 1.78 | 2.71 | 40% | 35% | 45% | 45% | no |
| 0.0 | 2.0 | li_brown | 0.5 | 23.27 | 33.59 | 17.00 | 1.68 | 0.95 | 2.51 | 1.58 | 2.51 | 35% | 35% | 45% | 45% | no |
| 0.1 | 1.0 | li_brown | 0.5 | 23.02 | 34.12 | 16.61 | 1.15 | 0.67 | 1.76 | 1.01 | 1.76 | 20% | 30% | 35% | 35% | no |
| 0.1 | 2.0 | li_brown | 0.5 | 22.99 | 34.23 | 16.53 | 1.04 | 0.59 | 1.64 | 0.88 | 1.64 | 20% | 30% | 30% | 30% | no |
| 0.2 | 1.0 | li_brown | 0.5 | 22.72 | 34.42 | 16.11 | 0.85 | 0.66 | 1.37 | 0.52 | 1.37 | 20% | 30% | 15% | 30% | no |
| 0.2 | 2.0 | li_brown | 0.5 | 22.69 | 34.50 | 16.04 | 0.76 | 0.60 | 1.27 | 0.42 | 1.27 | 20% | 25% | 15% | 25% | no |
| 0.3 | 1.0 | li_brown | 0.5 | 22.42 | 34.71 | 15.68 | 0.56 | 0.45 | 0.99 | 0.25 | 0.99 | 20% | 20% | 10% | 20% | no |
| 0.3 | 2.0 | li_brown | 0.5 | 22.39 | 34.78 | 15.62 | 0.49 | 0.39 | 0.90 | 0.17 | 0.90 | 20% | 20% | 10% | 20% | no |
| 0.4 | 1.0 | li_brown | 0.5 | 22.14 | 34.97 | 15.32 | 0.30 | 0.13 | 0.65 | 0.12 | 0.65 | 10% | 20% | 10% | 20% | no |
| 0.4 | 2.0 | li_brown | 0.5 | 22.10 | 35.03 | 15.26 | 0.24 | 0.09 | 0.59 | 0.05 | 0.59 | 10% | 15% | 5% | 15% | no |
| 0.0 | 1.0 | li_brown | 1 | 23.08 | 30.80 | 17.76 | 4.47 | 3.59 | 5.46 | 4.36 | 5.46 | 55% | 70% | 60% | 70% | no |
| 0.0 | 2.0 | li_brown | 1 | 23.08 | 30.80 | 17.76 | 4.47 | 3.59 | 5.46 | 4.36 | 5.46 | 55% | 70% | 60% | 70% | no |
| 0.1 | 1.0 | li_brown | 1 | 23.10 | 32.76 | 17.21 | 2.51 | 1.60 | 3.33 | 2.61 | 3.33 | 30% | 45% | 50% | 50% | no |
| 0.1 | 2.0 | li_brown | 1 | 23.10 | 32.76 | 17.21 | 2.51 | 1.60 | 3.33 | 2.61 | 3.33 | 30% | 45% | 50% | 50% | no |
| 0.2 | 1.0 | li_brown | 1 | 22.89 | 33.55 | 16.63 | 1.72 | 1.41 | 2.30 | 1.43 | 2.30 | 20% | 30% | 35% | 35% | no |
| 0.2 | 2.0 | li_brown | 1 | 22.89 | 33.55 | 16.63 | 1.72 | 1.41 | 2.30 | 1.43 | 2.30 | 20% | 30% | 35% | 35% | no |
| 0.3 | 1.0 | li_brown | 1 | 22.63 | 34.05 | 16.11 | 1.22 | 1.16 | 1.78 | 0.71 | 1.78 | 20% | 30% | 15% | 30% | no |
| 0.3 | 2.0 | li_brown | 1 | 22.63 | 34.05 | 16.11 | 1.22 | 1.16 | 1.78 | 0.71 | 1.78 | 20% | 30% | 15% | 30% | no |
| 0.4 | 1.0 | li_brown | 1 | 22.38 | 34.49 | 15.68 | 0.78 | 0.57 | 1.30 | 0.46 | 1.30 | 15% | 25% | 10% | 25% | no |
| 0.4 | 2.0 | li_brown | 1 | 22.38 | 34.49 | 15.68 | 0.78 | 0.57 | 1.30 | 0.46 | 1.30 | 15% | 25% | 10% | 25% | no |

**Data-driven simplification** (calibration split, 60 images, at the selected operating point). Variants, simplest first, with their mean PSNR: no variational track and per-pixel blending (21.797 dB); no variational track (track_mix = 0) (21.791 dB); per-pixel blending instead of the Laplacian pyramid (pyramid_levels = 1) (21.817 dB); full pipeline (21.812 dB). Rule: *first variant in simplicity order whose mean global PSNR is within 0.05 dB of the best variant and which, in every one of 3 source-grouped folds, has a mean low-severity PSNR loss <= 1 dB and a share of images losing more than 1 dB <= 0.1; if none qualifies, the reference variant 'full'*.

Adopted: **no variational track (track_mix = 0)**. Its mean calibration PSNR is 21.791 dB against 21.817 dB for the best variant (per-pixel blending instead of the Laplacian pyramid (pyramid_levels = 1)), a difference of -0.025 dB (tolerance 0.05 dB); its worst-fold low-severity loss is 0.10 dB (limit 1.00 dB) and its worst-fold tail share 0% (limit 10%).

Rejected simpler variants: no variational track and per-pixel blending (worst-fold tail share 15% above the limit).

The tuned configuration therefore sets `restoration.track_mix = 0.0`; the RQ2 ablation row of a component that is switched off this way equals the RSGAR row.

| Variant | PSNR | Δ best | PSNR low | PSNR high | low loss | worst-fold loss | worst-fold tail | within tolerance | meets fold rule | adopted |
|---|---|---|---|---|---|---|---|---|---|---|
| no variational track and per-pixel blending | 21.797 | -0.020 | 35.23 | 14.93 | 0.04 | 0.17 | 15% | yes | no |  |
| no variational track (track_mix = 0) | 21.791 | -0.025 | 35.29 | 14.91 | -0.02 | 0.10 | 0% | yes | yes | yes |
| per-pixel blending instead of the Laplacian pyramid (pyramid_levels = 1) | 21.817 | 0.000 | 35.21 | 14.95 | 0.06 | 0.20 | 15% | yes | no |  |
| full pipeline | 21.812 | -0.005 | 35.28 | 14.93 | -0.01 | 0.12 | 5% | yes | yes |  |

## 8. Figures

* `figures/fig1_pipeline_grid.png`
* `figures/fig7_regime_memberships.png`
* `figures/fig2a_pareto_psnr.png`
* `figures/fig2b_pareto_ssim_rsr.png`
* `figures/fig3a_rq1_severity_scatter.png`
* `figures/fig3b_rq1_strata.png`
* `figures/fig4a_rq2_regional_psnr.png`
* `figures/fig4b_rq2_regional_epi.png`
* `figures/fig4c_rq2_regional_ssim.png`
* `figures/fig5a_rq3_ablation_plcc.png`
* `figures/fig5b_rq3_ablation_psnr.png`
* `figures/fig6_rq4_boxplots.png`
* `figures/fig8_identity_clean.png`

## 9. Limitations (computed + known)

* All quantitative evidence is synthetic; the generator and the features were designed by the same team, so results are in-distribution. No real paired benchmark (SIR2/Real20/Nature) was available in this environment.
* Severity estimation is the bottleneck: the estimated-S pipeline recovers 17% of the oracle's PSNR gain over the input.
* Local cues cannot separate a defocused reflection from defocused or hazy transmission content (bokeh, clouds); such clean regions are sometimes processed (see identity table, minimum PSNR).
* The classical uniform baseline (Laplacian fidelity + gradient sparsity) is not a state-of-the-art SIRR method; it is the conventional uniform-strength formulation requested for Deliverable 5. The constant-S control isolates the effect of adaptivity with identical operators.
* The published baseline (Li & Brown 2014) was implemented after the authors' released MATLAB code (`septRelSmo.m`; `rsgar/restoration/baseline_li_brown.py`). It was compared with a line-by-line NumPy transliteration of that code, not with a MATLAB run. Its gradient-threshold rule is documented in the module, and no learned SIRR method was compared.
* The test images are crops of 18 source photographs; image-level p-values overstate the evidence, and the source-level columns should be preferred.
