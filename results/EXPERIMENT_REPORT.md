# RSGAR – Automated Experiment Report

*Reflection-Severity-Guided Adaptive Restoration for Single-Image Reflection Removal* — Swati Y & Animish Sharma

> Generated automatically by `scripts/generate_report_assets.py` from the result files in `results/`. All numbers below are read from disk; statements about wins/losses are computed, not hand-written.

## 1. Setup

* **Data.** Physically based synthetic benchmark at 256×256 px (Fresnel double-surface ghosting, spatially varying defocus, heterogeneous attenuation masks, soft saturation, Poisson–Gaussian noise in low light). Splits: `calib`=1500, `test`=120, `clean`=24, `rq4/glass_double`=48, `rq4/glass_single`=48, `rq4/lighting_daylight`=48, `rq4/lighting_lowlight`=48, `rq4/reflection_diffuse`=48, `rq4/reflection_specular`=48, `rq4/texture_smooth`=48, `rq4/texture_textured`=48, `test_negatives`=120, `heldout/focus_sharp`=120. Source scenes for calibration and test splits are disjoint (Kodak 1–12 + 2 scikit-image photos vs Kodak 13–24 + 4 other photos; procedural scenes use different seeds).
* **Real photographs.** A real-photo summary (`/home/xeclipse/extra-2/Sem 5/DIP/Project/rsgar/results/real/summary.json`: 494 photographs in 5 subsets) is part of this report, see Section 10. The research questions RQ1–RQ4 (Sections 2–5) are answered on synthetic data.
* **Frozen evaluation plan** (`docs/EVALUATION_PLAN.md`, 2026-11-12: masked PSNR / SSIM inside the reflection mask `|I − T| > 5/255` as primary metrics, the source photograph as the unit of analysis, an exact sign-flip test with Holm correction inside pre-defined families, TOST margins of 0.5 dB PSNR and 0.01 SSIM). Present in this result set: masked PSNR / SSIM (primary metrics); the input-unchanged row; the Yang 2019 baseline row; exact sign-flip tests over source photographs with Holm families (RQ2: A–D); the TOST for 'no harm in clean regions' (family E); the RQ3 families F / G; the RQ4 families H / I; the `test_negatives` false-positive analysis.
* **Severity target.** `severity.target: pair` – the estimated severity map is evaluated against `rsgar.severity_target.pair_severity_target(mixture, transmission)`, used for every severity metric, for the low / medium / high strata and for the oracle rows. The calibration file used for the run records the target `pair`.
* **Calibration.** Feature normalisation and the supervised gradient-boosted fusion (chosen over L1-logistic by source-grouped cross-validation) (and the 32 L1-logistic RQ3 subset models) were fitted on the calibration split only. Restoration operating point: severity dead-zone = 0.4, veil DCP power = 2.0, high-severity operator = `li_brown`, selected on the calibration split by the rule *max mean global PSNR subject to, in every one of 3 source-grouped folds of the calibration split (worst fold), a mean low-severity PSNR loss <= 1 dB and a share of images losing more than 1 dB in low-severity regions <= 0.1; if no setting qualifies, the setting with the smallest summed relative excess over the two limits*. Data-driven simplification on the same split: full pipeline adopted (Section 7).
* **Fusion learner of the main pipeline.** Gradient-boosted (HistGradientBoosting) fusion (`severity.fusion_model: hgb`); see Section 4 for the learner comparison.
* **Published baseline.** Li & Brown, *Single Image Layer Separation using Relative Smoothness* (CVPR 2014), implemented after the authors' released MATLAB code (`septRelSmo.m`; `rsgar/restoration/baseline_li_brown.py`) with λ = 50.0, β₀ = 20.0, η = 2.0, 3 iterations, threshold rule `released`, srgb RGB, normalisation `released`. It was compared with a line-by-line NumPy transliteration of that code, not with a MATLAB run. The same settings give the high-severity branch of the hybrid operator (`restoration.high_operator: li_brown`).
* **Runtime.** Mean RSGAR time 4.62 s / image (severity + restoration, single core) vs 0.31 s for the uniform baseline and 0.11 s for Li & Brown and 0.012 s for Yang 2019. Python 3.12.13, NumPy 2.5.4, SciPy 1.18.1, OpenCV 5.0.0.

## 2. RQ1 – Can local reflection severity be estimated reliably from a single image?

Reference of this section (`severity.target: pair`): rsgar.severity_target.pair_severity_target(mixture, transmission) for every severity metric and for the strata. RQ1 is descriptive: per-image means, no hypothesis test and no Holm family.

On 120 held-out test images the full estimator reaches a mean per-image PLCC of **0.595** (SROCC 0.595) against the pair-based severity target, an AUROC of **0.836** for detecting high-severity pixels, RMSE 0.290 and a mean regime IoU of 0.394. Pooled over all pixels: PLCC 0.648 (Fig. 3a); AUROC 0.862. Wherever this report says 'oracle' (oracle map, oracle strata, oracle rows), the reference of this result set is the pair-based target.
The low-severity regime is segmented best (IoU 0.692) and the med-severity regime worst (IoU 0.114).
Per-image PLCC correlates with the amount of contamination (Spearman ρ = 0.30, p = 0.0012).
Across glass thickness the PLCC ranges 0.514–0.682; across defocus blur 0.516–0.641 (Table `rq1_strata`).

**Answer.** Severity is moderately reliable: well above chance (AUROC 0.84) and moderately good at ranking regions within an image (per-image SROCC 0.59), but far from the oracle. On reflection-free images the largest false-positive responses occur on kodim23 (min 28.4 dB; 1 of the 6 lowest clean crops) and kodim15 (min 30.5 dB; 1 of the 6 lowest clean crops); in development these were defocused backgrounds and hazy/low-texture content, which local cues cannot tell apart from a blurred reflection layer.

| Statistic | PLCC ↑ | SROCC ↑ | RMSE ↓ | AUROC(high) ↑ | IoU low ↑ | IoU med ↑ | IoU high ↑ | mIoU ↑ |
|---|---|---|---|---|---|---|---|---|
| per-image | 0.595 ± 0.279 | 0.595 ± 0.276 | 0.290 ± 0.135 | 0.836 ± 0.160 | 0.692 ± 0.227 | 0.114 ± 0.085 | 0.375 ± 0.259 | 0.394 ± 0.130 |
| pooled (pair target) | 0.648 | 0.636 | 0.319 | 0.862 | – | – | – | – |

| Stratum | n | PLCC | SROCC | RMSE | AUROC | mIoU |
|---|---|---|---|---|---|---|
| Glass thickness: 2–4 mm | 32 | 0.682 | 0.702 | 0.252 | 0.897 | 0.429 |
| Glass thickness: 4–7 mm | 65 | 0.580 | 0.576 | 0.296 | 0.815 | 0.389 |
| Glass thickness: 7–10 mm | 23 | 0.514 | 0.496 | 0.325 | 0.811 | 0.361 |
| Defocus σr: 2.5–4 | 60 | 0.641 | 0.632 | 0.316 | 0.859 | 0.399 |
| Defocus σr: σr>4 | 29 | 0.580 | 0.586 | 0.301 | 0.814 | 0.396 |
| Defocus σr: σr<2.5 | 31 | 0.516 | 0.528 | 0.229 | 0.811 | 0.385 |
| Reflection strength: strong | 35 | 0.657 | 0.670 | 0.342 | 0.838 | 0.403 |
| Reflection strength: moderate | 40 | 0.655 | 0.663 | 0.307 | 0.856 | 0.422 |
| Reflection strength: weak | 45 | 0.486 | 0.466 | 0.233 | 0.815 | 0.363 |
| Glass type: double | 44 | 0.671 | 0.678 | 0.298 | 0.862 | 0.409 |
| Glass type: single | 76 | 0.550 | 0.546 | 0.285 | 0.820 | 0.386 |
| Mask type: diffuse | 33 | 0.570 | 0.571 | 0.330 | 0.805 | 0.379 |
| Mask type: sheet | 27 | 0.676 | 0.701 | 0.310 | 0.874 | 0.424 |
| Mask type: specular | 24 | 0.536 | 0.546 | 0.238 | 0.845 | 0.393 |
| Mask type: mixed | 36 | 0.595 | 0.565 | 0.272 | 0.830 | 0.388 |

## 3. RQ2 – Does severity-guided restoration preserve structure better than uniform restoration?

### 3.1 Primary analysis: masked PSNR / SSIM, exact test over source photographs

**Primary result (masked PSNR / SSIM, 120 images with a reflection mask out of 120).** Inside the mask RSGAR reaches 19.13 dB masked PSNR and 0.8233 masked SSIM; the unchanged input has 17.65 dB and 0.8155 (+1.48 dB, +0.0078 SSIM). With the oracle severity map (an upper bound, not a method) the same pipeline reaches 20.91 dB.

Below the input-unchanged row on masked PSNR: Uniform classical λ_low (-0.15 dB); Uniform classical λ_med (-0.39 dB); Uniform classical λ_high (-0.83 dB); Li & Brown 2014 (Eq. 7 threshold) (-4.86 dB).

| Method | masked PSNR ↑ | Δ vs input | masked SSIM ↑ | Δ vs input | images with mask | PSNR (global) | SSIM (global) |
|---|---|---|---|---|---|---|---|
| Input (unchanged) | 17.65 ± 4.35 | 0.00 | 0.8155 ± 0.1061 | 0.0000 | 120 | 20.39 | 0.8697 |
| Uniform classical λ_low | 17.50 ± 4.04 | -0.15 | 0.8060 ± 0.1092 | -0.0096 | 120 | 19.81 | 0.8556 |
| Uniform classical λ_med | 17.26 ± 3.87 | -0.39 | 0.7913 ± 0.1112 | -0.0242 | 120 | 19.15 | 0.8381 |
| Uniform classical λ_high | 16.82 ± 3.70 | -0.83 | 0.7662 ± 0.1139 | -0.0493 | 120 | 18.30 | 0.8102 |
| Li & Brown 2014 | 18.74 ± 4.15 | 1.09 | 0.8033 ± 0.1156 | -0.0122 | 120 | 18.53 | 0.8220 |
| Li & Brown 2014 (Eq. 7 threshold) | 12.79 ± 2.74 | -4.86 | 0.5279 ± 0.0989 | -0.2876 | 120 | 11.86 | 0.5233 |
| Yang 2019 | 18.25 ± 4.52 | 0.60 | 0.8100 ± 0.1049 | -0.0055 | 120 | 20.62 | 0.8592 |
| Uniform RSGAR-ops S≡0.25 | 17.79 ± 4.39 | 0.15 | 0.8167 ± 0.1058 | 0.0012 | 120 | 20.52 | 0.8704 |
| Uniform RSGAR-ops S≡0.5 | 18.52 ± 4.36 | 0.87 | 0.8202 ± 0.1060 | 0.0047 | 120 | 20.84 | 0.8707 |
| Uniform RSGAR-ops S≡0.75 | 18.74 ± 4.15 | 1.09 | 0.8033 ± 0.1156 | -0.0122 | 120 | 18.53 | 0.8220 |
| Uniform RSGAR-ops S≡1.0 | 18.74 ± 4.15 | 1.09 | 0.8033 ± 0.1156 | -0.0122 | 120 | 18.53 | 0.8220 |
| RSGAR | 19.13 ± 4.22 | 1.48 | 0.8233 ± 0.1061 | 0.0078 | 120 | 21.52 | 0.8746 |
| RSGAR (oracle S) | 20.91 ± 4.18 | 3.26 | 0.8389 ± 0.0991 | 0.0234 | 120 | 23.62 | 0.8845 |
| RSGAR (native high operator) | 18.85 ± 4.26 | 1.21 | 0.8064 ± 0.1152 | -0.0091 | 120 | 21.24 | 0.8611 |
| RSGAR + Yang high operator | 19.12 ± 4.23 | 1.47 | 0.8126 ± 0.1126 | -0.0030 | 120 | 21.51 | 0.8648 |
| RSGAR + Yang high operator (oracle S) | 21.75 ± 3.24 | 4.10 | 0.8412 ± 0.1064 | 0.0257 | 120 | 24.47 | 0.8851 |

**Family A (confirmatory; 5 test(s) corrected together, 5 planned).** RSGAR against each comparator on masked PSNR, unit of analysis: the source photograph (18 of them), two-sided sign-flip test on the per-source mean differences, Holm-corrected within the family: vs Input: Δ +1.48 dB (95% CI [0.88, 2.05]; 16 of 18 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0005); vs Uniform RSGAR-ops S≡0.5: Δ +0.61 dB (95% CI [-0.13, 1.16]; 15 of 18 sources favour RSGAR; exact sign-flip p = 0.0311, Holm-corrected p = 0.0622); vs Li & Brown 2014: Δ +0.39 dB (95% CI [-0.36, 1.36]; 7 of 18 sources favour RSGAR; exact sign-flip p = 0.3745, Holm-corrected p = 0.3745); vs Yang 2019: Δ +0.88 dB (95% CI [0.14, 1.48]; 16 of 18 sources favour RSGAR; exact sign-flip p = 0.0058, Holm-corrected p = 0.0174); vs Uniform classical λ_med: Δ +1.87 dB (95% CI [1.02, 2.50]; 17 of 18 sources favour RSGAR; exact sign-flip p = 0.0002, Holm-corrected p = 0.0006).

At α = 0.05 after the Holm correction, on masked PSNR: RSGAR is significantly better than Input, Yang 2019 and Uniform classical λ_med; not significantly different from Uniform RSGAR-ops S≡0.5 and Li & Brown 2014.

**Family B (secondary; 15 test(s) corrected together, 15 planned).** The same comparators on masked SSIM, global PSNR and global SSIM: 6 of 15 tests are significant after the Holm correction (Li & Brown 2014 / masked SSIM +0.0200; Li & Brown 2014 / global PSNR +2.99; Li & Brown 2014 / global SSIM +0.0525; Uniform classical λ_med / masked SSIM +0.0320; Uniform classical λ_med / global PSNR +2.36; Uniform classical λ_med / global SSIM +0.0364).

**Family C (confirmatory; 3 test(s) corrected together, 3 planned): is the benefit adaptive?** RSGAR against the same operators at constant strength (S ≡ 0.5): high-severity PSNR: Δ +1.26 dB (95% CI [0.68, 1.80]; 17 of 18 sources favour RSGAR; exact sign-flip p = 0.0002, Holm-corrected p = 0.0007); low-severity PSNR: Δ -0.37 dB (95% CI [-1.48, 0.62]; 8 of 18 sources favour RSGAR; exact sign-flip p = 0.5935, Holm-corrected p = 0.5935); high-minus-low PSNR contrast: Δ +1.71 dB (95% CI [0.70, 2.82]; 14 of 18 sources favour RSGAR; exact sign-flip p = 0.0088, Holm-corrected p = 0.0176).

| Family | Comparison | Metric | mean Δ (images) | mean Δ (sources) | 95% CI (sources resampled) | sources favouring the first | p (sign-flip) | p (Holm, family) |
|---|---|---|---|---|---|---|---|---|
| A | RSGAR vs Input | masked PSNR | 1.48 | 1.61 | [0.88, 2.05] | 89% of 18 | <1e-4 | 0.0005 |
| A | RSGAR vs Uniform RSGAR-ops S≡0.5 | masked PSNR | 0.61 | 0.70 | [-0.13, 1.16] | 83% of 18 | 0.0311 | 0.0622 |
| A | RSGAR vs Li & Brown 2014 | masked PSNR | 0.39 | 0.39 | [-0.36, 1.36] | 39% of 18 | 0.3745 | 0.3745 |
| A | RSGAR vs Yang 2019 | masked PSNR | 0.88 | 0.98 | [0.14, 1.48] | 89% of 18 | 0.0058 | 0.0174 |
| A | RSGAR vs Uniform classical λ_med | masked PSNR | 1.87 | 1.91 | [1.02, 2.50] | 94% of 18 | 0.0002 | 0.0006 |
| B | RSGAR vs Input | masked SSIM | 0.0078 | 0.0101 | [-0.0045, 0.0167] | 83% of 18 | 0.0408 | 0.2448 |
| B | RSGAR vs Input | global PSNR | 1.13 | 1.22 | [0.33, 1.82] | 89% of 18 | 0.0132 | 0.1048 |
| B | RSGAR vs Input | global SSIM | 0.0048 | 0.0059 | [-0.0017, 0.0102] | 83% of 18 | 0.0555 | 0.2775 |
| B | RSGAR vs Uniform RSGAR-ops S≡0.5 | masked SSIM | 0.0030 | 0.0048 | [-0.0095, 0.0112] | 83% of 18 | 0.3481 | 0.3481 |
| B | RSGAR vs Uniform RSGAR-ops S≡0.5 | global PSNR | 0.68 | 0.72 | [-0.15, 1.36] | 83% of 18 | 0.0979 | 0.2936 |
| B | RSGAR vs Uniform RSGAR-ops S≡0.5 | global SSIM | 0.0039 | 0.0045 | [-0.0024, 0.0086] | 83% of 18 | 0.1046 | 0.2936 |
| B | RSGAR vs Li & Brown 2014 | masked SSIM | 0.0200 | 0.0216 | [0.0046, 0.0429] | 67% of 18 | 0.0031 | 0.0344 |
| B | RSGAR vs Li & Brown 2014 | global PSNR | 2.99 | 2.97 | [2.05, 4.11] | 100% of 18 | <1e-4 | 0.0001 |
| B | RSGAR vs Li & Brown 2014 | global SSIM | 0.0525 | 0.0530 | [0.0284, 0.0888] | 100% of 18 | <1e-4 | 0.0001 |
| B | RSGAR vs Yang 2019 | masked SSIM | 0.0133 | 0.0186 | [-0.0122, 0.0310] | 89% of 18 | 0.0695 | 0.2780 |
| B | RSGAR vs Yang 2019 | global PSNR | 0.90 | 1.00 | [0.15, 1.55] | 78% of 18 | 0.0131 | 0.1048 |
| B | RSGAR vs Yang 2019 | global SSIM | 0.0154 | 0.0190 | [-0.0006, 0.0278] | 83% of 18 | 0.0101 | 0.0908 |
| B | RSGAR vs Uniform classical λ_med | masked SSIM | 0.0320 | 0.0333 | [0.0072, 0.0508] | 89% of 18 | 0.0039 | 0.0386 |
| B | RSGAR vs Uniform classical λ_med | global PSNR | 2.36 | 2.39 | [1.61, 3.02] | 94% of 18 | <1e-4 | 0.0003 |
| B | RSGAR vs Uniform classical λ_med | global SSIM | 0.0364 | 0.0374 | [0.0207, 0.0502] | 94% of 18 | 0.0001 | 0.0017 |
| C | RSGAR vs Uniform RSGAR-ops S≡0.5 | high-severity PSNR | 1.26 | 1.41 | [0.68, 1.80] | 94% of 18 | 0.0002 | 0.0007 |
| C | RSGAR vs Uniform RSGAR-ops S≡0.5 | low-severity PSNR | -0.37 | -0.36 | [-1.48, 0.62] | 44% of 18 | 0.5935 | 0.5935 |
| C | RSGAR vs Uniform RSGAR-ops S≡0.5 | high-minus-low PSNR contrast | 1.71 | 1.85 | [0.70, 2.82] | 78% of 18 | 0.0088 | 0.0176 |

**No harm in clean regions (family E, confirmatory; TOST over 18 source photographs, no correction because both conditions must hold).** RSGAR minus input in the oracle low-severity stratum – low-severity PSNR: Δ -1.715 dB against the input (90% CI [-2.960, -0.688], margin ± 0.5; p_lower = 0.9813, p_upper = <1e-4) – not shown; low-severity SSIM: Δ -0.00438 against the input (90% CI [-0.00772, -0.00149], margin ± 0.01; p_lower = 0.0049, p_upper = <1e-4) – equivalent within the margin. **The claim 'does no harm in clean regions' is not supported** (not shown for low-severity PSNR).

Descriptive (not part of the family, no claim): the same two tests for the baselines – Uniform RSGAR-ops S≡0.5: low-severity PSNR Δ -1.354 (not shown), low-severity SSIM Δ -0.00317 (equivalent within the margin); Uniform classical λ_med: low-severity PSNR Δ -7.135 (not shown), low-severity SSIM Δ -0.04511 (not shown); Li & Brown 2014: low-severity PSNR Δ -11.954 (not shown), low-severity SSIM Δ -0.09639 (not shown); Yang 2019: low-severity PSNR Δ -2.998 (not shown), low-severity SSIM Δ -0.01809 (not shown).

| Family | Comparison | Metric (clean regions) | margin | mean Δ (sources) | 90% CI | p lower (not worse) | p upper (not better) | verdict (bootstrap) | t-based p lower / upper | verdict (t-based) | sources |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E | RSGAR vs Input | low-severity PSNR | ± 0.5 | -1.715 | [-2.960, -0.688] | 0.9813 | <1e-4 | not shown | 0.9485 / 0.0030 | not shown | 18 |
| E | RSGAR vs Input | low-severity SSIM | ± 0.01 | -0.00438 | [-0.00772, -0.00149] | 0.0049 | <1e-4 | equivalent within the margin | 0.0051 / <1e-4 | equivalent within the margin | 18 |
| descriptive | Uniform RSGAR-ops S≡0.5 vs Input | low-severity PSNR | ± 0.5 | -1.354 | [-1.946, -0.781] | 0.9942 | <1e-4 | not shown | 0.9836 / <1e-4 | not shown | 18 |
| descriptive | Uniform RSGAR-ops S≡0.5 vs Input | low-severity SSIM | ± 0.01 | -0.00317 | [-0.00406, -0.00235] | <1e-4 | <1e-4 | equivalent within the margin | <1e-4 / <1e-4 | equivalent within the margin | 18 |
| descriptive | Uniform classical λ_med vs Input | low-severity PSNR | ± 0.5 | -7.135 | [-7.819, -6.475] | 1.0000 | <1e-4 | not shown | 1.0000 / <1e-4 | not shown | 18 |
| descriptive | Uniform classical λ_med vs Input | low-severity SSIM | ± 0.01 | -0.04511 | [-0.05496, -0.03540] | 1.0000 | <1e-4 | not shown | 1.0000 / <1e-4 | not shown | 18 |
| descriptive | Li & Brown 2014 vs Input | low-severity PSNR | ± 0.5 | -11.954 | [-13.603, -10.410] | 1.0000 | <1e-4 | not shown | 1.0000 / <1e-4 | not shown | 18 |
| descriptive | Li & Brown 2014 vs Input | low-severity SSIM | ± 0.01 | -0.09639 | [-0.13130, -0.06927] | 1.0000 | <1e-4 | not shown | 0.9998 / <1e-4 | not shown | 18 |
| descriptive | Yang 2019 vs Input | low-severity PSNR | ± 0.5 | -2.998 | [-3.662, -2.439] | 1.0000 | <1e-4 | not shown | 1.0000 / <1e-4 | not shown | 18 |
| descriptive | Yang 2019 vs Input | low-severity SSIM | ± 0.01 | -0.01809 | [-0.02627, -0.01006] | 0.9512 | <1e-4 | not shown | 0.9325 / <1e-4 | not shown | 18 |

### 3.2 Secondary analyses: global and region-stratified metrics, image-level tests

The statements of this subsection use global and oracle-stratum metrics and the image-level Wilcoxon test with one Holm family over all RQ2 comparisons, as in earlier versions of this report. Under the frozen evaluation plan they are secondary: they support no claim on their own, and the image-level p-values treat crops of one photograph as independent.

* **Against the classical uniform baseline** (λ_med): RSGAR changes global PSNR by +2.36 dB (win rate 92%, Holm-corrected p = <1e-4), EPI by +0.0020 (p = 1.0000) and low-severity PSNR by +5.18 dB (p = <1e-4).
* **Against the untouched input:** global PSNR +1.13 dB (win rate 82%, p = <1e-4); low-severity PSNR -1.82 dB (p = 0.8207); high-severity PSNR +2.17 dB (p = <1e-4).
* **Against the same operators applied uniformly** (S ≡ 0.5, the fairest control): global PSNR +0.68 dB (win rate 68%, p = 0.0013); low-severity PSNR -0.37 dB (p = 1.0000); high-severity PSNR +1.26 dB (p = <1e-4).
* **Against a published classical method** (Li & Brown 2014, relative smoothness): it reaches 18.53 dB global PSNR (-1.86 dB vs the input), 20.11 dB in low-severity and 17.32 dB in high-severity regions. RSGAR − Li & Brown: global PSNR +2.99 dB (win rate 72%, p = <1e-4), low-severity PSNR +10.02 dB (p = <1e-4), high-severity PSNR -2.37 dB (p = <1e-4), SSIM +0.053 (p = <1e-4), EPI -0.0020 (p = 0.0008).
  With the gradient threshold exactly as printed in the paper's Eq. 7 the same method reaches 11.86 dB (-6.66 dB relative to the variant used above), so the comparison uses the stronger of the two variants in global PSNR.
* **Against Yang et al. 2019** (*Fast Single Image Reflection Suppression via Convex Optimization*, CVPR 2019; `rsgar/restoration/baseline_yang.py` with its fixed defaults: defaults of rsgar.restoration.baseline_yang (h = 0.03, eps = 1e-6)): masked PSNR 18.25 dB (+0.60 dB vs the input, RSGAR 19.13 dB); global PSNR 20.62 dB, low-severity PSNR 29.11 dB (input 31.96 dB), high-severity PSNR 13.90 dB (input 12.77 dB). As RSGAR's high-severity operator at the same operating point (*RSGAR + Yang high operator*, severity-weighted threshold) it gives 15.26 dB in high-severity regions against 14.94 dB for RSGAR (masked PSNR 19.12 vs 19.13 dB); with the oracle severity map 18.18 dB against 16.83 dB.
* **High-severity operator.** RSGAR in this result set is the hybrid: the Li & Brown layer separation is its high-severity operator. With the native operator at the same operating point (*RSGAR (native high operator)*), PSNR in high-severity regions is 14.98 dB against 14.94 dB for RSGAR (Li & Brown alone: 17.32 dB); low-severity PSNR is 29.15 against 30.14 dB and global PSNR 21.24 against 21.52 dB. RSGAR − native: high-severity PSNR -0.04 dB (p = 1.0000; source-level p = 1.0000), medium-severity PSNR +1.04 dB (p = <1e-4; source-level p = 0.0107), low-severity PSNR +0.99 dB (p = 0.0019; source-level p = 0.3297), global PSNR +0.28 dB (p = 1.0000; source-level p = 1.0000).
* **Oracle upper bound:** with the oracle severity map the same pipeline reaches 23.62 dB (+3.24 dB over input) while keeping low-severity PSNR at 32.63 dB (input 31.96 dB) — the adaptive mechanism itself breaks the uniform trade-off; the gap to RSGAR is entirely due to severity-estimation error.
* **Uniform trade-off.** Increasing the classical λ from low to high moves low-severity PSNR 27.48 → 22.61 dB and high-severity PSNR 13.34 → 14.09 dB. The constant-S sweep of the RSGAR operators shows the same dilemma: S≡0.25 → S≡1 moves low-severity PSNR 32.09 → 20.11 dB while high-severity PSNR goes 12.91 → 17.32 dB.
* **Simultaneous superiority across regimes.** RSGAR is at least as good as a uniform setting in *all three* regimes for 3 of 7 uniform settings; it does not dominate: Uniform RSGAR-ops S≡0.25, Uniform RSGAR-ops S≡0.5, Uniform RSGAR-ops S≡0.75, Uniform RSGAR-ops S≡1.0.
* **Position relative to the constant-strength trade-off** (fig2a). At RSGAR's low-severity PSNR (30.14 dB) the interpolated constant-S curve reaches 13.81 dB in high-severity regions vs RSGAR's 14.94 dB (+1.13 dB); at RSGAR's high-severity PSNR it keeps only 26.90 dB in low-severity regions (+3.23 dB for RSGAR). 5 of 5 RSGAR operating points (severity floors) lie above the curve. This compares aggregate operating points rather than testing per image; the oracle point lies far beyond both (32.63 / 16.83 dB).

| Method | PSNR ↑ | SSIM ↑ | FSIM ↑ | FSIMc ↑ | GMSD ↓ | EPI ↑ | RSR ↑ |
|---|---|---|---|---|---|---|---|
| Input | 20.39 ± 5.68 | 0.8697 ± 0.1059 | 0.9339 | 0.9275 | 0.0899 | 0.8681 | 0.000 |
| Uniform classical λ_low | 19.81 ± 4.96 | 0.8556 ± 0.1045 | – | – | 0.0855 | 0.8688 | -0.207 |
| Uniform classical λ_med | 19.15 ± 4.43 | 0.8381 ± 0.1041 | 0.9163 | 0.9098 | 0.0971 | 0.8651 | -0.567 |
| Uniform classical λ_high | 18.30 ± 3.94 | 0.8102 ± 0.1048 | – | – | 0.1220 | 0.8577 | -1.239 |
| Li & Brown 2014 | 18.53 ± 4.11 | 0.8220 ± 0.1177 | 0.9372 | 0.9247 | 0.0822 | 0.8691 | -3.252 |
| Li & Brown 2014 (Eq. 7 threshold) | 11.86 ± 2.54 | 0.5233 ± 0.0894 | – | – | 0.2074 | 0.8280 | -23.919 |
| Yang 2019 | 20.62 ± 5.51 | 0.8592 ± 0.0995 | 0.9267 | 0.9207 | 0.0884 | 0.8640 | 0.010 |
| Uniform RSGAR-ops S≡0.25 | 20.52 ± 5.70 | 0.8704 ± 0.1054 | – | – | 0.0892 | 0.8686 | 0.030 |
| Uniform RSGAR-ops S≡0.5 | 20.84 ± 5.17 | 0.8707 ± 0.1046 | 0.9346 | 0.9284 | 0.0878 | 0.8679 | 0.043 |
| Uniform RSGAR-ops S≡0.75 | 18.53 ± 4.11 | 0.8220 ± 0.1177 | – | – | 0.0822 | 0.8691 | -3.252 |
| Uniform RSGAR-ops S≡1.0 | 18.53 ± 4.11 | 0.8220 ± 0.1177 | – | – | 0.0822 | 0.8691 | -3.252 |
| RSGAR | 21.52 ± 5.16 | 0.8746 ± 0.0992 | 0.9353 | 0.9282 | 0.0890 | 0.8671 | 0.001 |
| RSGAR (oracle S) | 23.62 ± 5.39 | 0.8845 ± 0.0995 | 0.9406 | 0.9349 | 0.0832 | 0.8651 | 0.448 |
| RSGAR (native high operator) | 21.24 ± 5.20 | 0.8611 ± 0.1111 | 0.9223 | 0.9150 | 0.1079 | 0.8629 | -0.278 |
| RSGAR + Yang high operator | 21.51 ± 5.16 | 0.8648 ± 0.1104 | 0.9291 | 0.9218 | 0.0991 | 0.8584 | -0.197 |
| RSGAR + Yang high operator (oracle S) | 24.47 ± 4.42 | 0.8851 ± 0.1057 | 0.9447 | 0.9390 | 0.0785 | 0.8627 | 0.529 |

| Method | PSNR low | PSNR med | PSNR high | SSIM low | SSIM high | EPI low | EPI high | RSR high |
|---|---|---|---|---|---|---|---|---|
| Input | 31.96 | 20.66 | 12.77 | 0.9524 | 0.6375 | 0.8891 | 0.7958 | 0.000 |
| Uniform classical λ_low | 27.48 | 19.77 | 13.34 | 0.9311 | 0.6585 | 0.8895 | 0.7977 | 0.108 |
| Uniform classical λ_med | 24.96 | 19.10 | 13.76 | 0.9083 | 0.6648 | 0.8852 | 0.7970 | 0.161 |
| Uniform classical λ_high | 22.61 | 18.27 | 14.09 | 0.8745 | 0.6599 | 0.8764 | 0.7934 | 0.180 |
| Li & Brown 2014 | 20.11 | 21.50 | 17.32 | 0.8568 | 0.7035 | 0.8901 | 0.7956 | 0.476 |
| Li & Brown 2014 (Eq. 7 threshold) | 11.15 | 12.77 | 14.66 | 0.5118 | 0.5238 | 0.8474 | 0.7519 | -0.088 |
| Yang 2019 | 29.11 | 20.48 | 13.90 | 0.9368 | 0.6556 | 0.8842 | 0.7705 | 0.197 |
| Uniform RSGAR-ops S≡0.25 | 32.09 | 20.79 | 12.91 | 0.9528 | 0.6398 | 0.8896 | 0.7962 | 0.031 |
| Uniform RSGAR-ops S≡0.5 | 30.51 | 21.65 | 13.68 | 0.9490 | 0.6521 | 0.8882 | 0.7957 | 0.185 |
| Uniform RSGAR-ops S≡0.75 | 20.11 | 21.50 | 17.32 | 0.8568 | 0.7035 | 0.8901 | 0.7956 | 0.476 |
| Uniform RSGAR-ops S≡1.0 | 20.11 | 21.50 | 17.32 | 0.8568 | 0.7035 | 0.8901 | 0.7956 | 0.476 |
| RSGAR | 30.14 | 21.07 | 14.94 | 0.9477 | 0.6681 | 0.8880 | 0.7934 | 0.274 |
| RSGAR (oracle S) | 32.63 | 22.79 | 16.83 | 0.9531 | 0.6935 | 0.8893 | 0.7860 | 0.516 |
| RSGAR (native high operator) | 29.15 | 20.03 | 14.98 | 0.9362 | 0.6524 | 0.8801 | 0.7880 | 0.260 |
| RSGAR + Yang high operator | 29.37 | 20.20 | 15.26 | 0.9386 | 0.6633 | 0.8786 | 0.7781 | 0.285 |
| RSGAR + Yang high operator (oracle S) | 32.41 | 21.97 | 18.18 | 0.9533 | 0.7111 | 0.8898 | 0.7732 | 0.638 |

| Baseline | Metric | mean Δ | 95% CI | win rate | p (Wilcoxon) | p (Holm) | r_rb | d_z | 95% CI (source) | p (source) | p (source, Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Uniform classical λ_med | PSNR_masked | 1.871 | [1.396, 2.324] | 87% | <1e-4 | <1e-4 | 0.80 | 0.72 | [1.020, 2.503] | 0.0007 | 0.0833 |
| Uniform classical λ_med | SSIM_masked | 0.032 | [0.020, 0.042] | 83% | <1e-4 | <1e-4 | 0.78 | 0.51 | [0.007, 0.051] | 0.0034 | 0.3297 |
| Uniform classical λ_med | PSNR | 2.364 | [1.870, 2.846] | 92% | <1e-4 | <1e-4 | 0.87 | 0.86 | [1.605, 3.023] | <1e-4 | 0.0033 |
| Uniform classical λ_med | SSIM | 0.036 | [0.030, 0.043] | 90% | <1e-4 | <1e-4 | 0.86 | 1.01 | [0.021, 0.050] | 0.0003 | 0.0335 |
| Uniform classical λ_med | EPI | 0.002 | [-0.002, 0.006] | 63% | 0.0278 | 1.0000 | 0.23 | 0.10 | [-0.003, 0.008] | 1.0000 | 1.0000 |
| Uniform classical λ_med | PSNR_low | 5.177 | [4.197, 6.072] | 88% | <1e-4 | <1e-4 | 0.85 | 0.97 | [3.690, 6.543] | <1e-4 | 0.0055 |
| Uniform classical λ_med | PSNR_high | 1.186 | [0.654, 1.702] | 70% | <1e-4 | 0.0002 | 0.50 | 0.40 | [0.456, 1.834] | 0.0008 | 0.0999 |
| Uniform classical λ_med | EPI_low | 0.003 | [-0.001, 0.007] | 71% | 0.0001 | 0.0076 | 0.41 | 0.13 | [-0.001, 0.007] | 0.4683 | 1.0000 |
| Uniform classical λ_high | PSNR_masked | 2.311 | [1.771, 2.823] | 87% | <1e-4 | <1e-4 | 0.83 | 0.77 | [1.281, 3.080] | 0.0002 | 0.0263 |
| Uniform classical λ_high | SSIM_masked | 0.057 | [0.043, 0.069] | 87% | <1e-4 | <1e-4 | 0.84 | 0.76 | [0.025, 0.083] | 0.0016 | 0.1753 |
| Uniform classical λ_high | PSNR | 3.215 | [2.650, 3.775] | 97% | <1e-4 | <1e-4 | 0.90 | 1.01 | [2.388, 3.954] | <1e-4 | 0.0023 |
| Uniform classical λ_high | SSIM | 0.064 | [0.055, 0.073] | 91% | <1e-4 | <1e-4 | 0.91 | 1.30 | [0.042, 0.084] | <1e-4 | 0.0055 |
| Uniform classical λ_high | EPI | 0.009 | [0.004, 0.015] | 77% | <1e-4 | <1e-4 | 0.55 | 0.29 | [0.002, 0.018] | 0.0539 | 1.0000 |
| Uniform classical λ_high | PSNR_low | 7.528 | [6.490, 8.489] | 94% | <1e-4 | <1e-4 | 0.90 | 1.32 | [5.951, 8.954] | <1e-4 | 0.0012 |
| Uniform classical λ_high | PSNR_high | 0.856 | [0.228, 1.440] | 69% | 0.0003 | 0.0170 | 0.39 | 0.25 | [-0.104, 1.646] | 0.0139 | 1.0000 |
| Uniform classical λ_high | EPI_low | 0.012 | [0.006, 0.018] | 82% | <1e-4 | <1e-4 | 0.64 | 0.32 | [0.005, 0.019] | 0.0182 | 1.0000 |
| Uniform RSGAR-ops S≡0.5 | PSNR_masked | 0.610 | [0.170, 1.023] | 61% | 0.0002 | 0.0139 | 0.39 | 0.26 | [-0.133, 1.161] | 0.0104 | 0.8117 |
| Uniform RSGAR-ops S≡0.5 | SSIM_masked | 0.003 | [-0.006, 0.010] | 68% | <1e-4 | 0.0019 | 0.44 | 0.07 | [-0.009, 0.011] | 0.0120 | 0.9264 |
| Uniform RSGAR-ops S≡0.5 | PSNR | 0.681 | [0.191, 1.150] | 68% | <1e-4 | 0.0013 | 0.45 | 0.25 | [-0.149, 1.357] | 0.0304 | 1.0000 |
| Uniform RSGAR-ops S≡0.5 | SSIM | 0.004 | [-0.000, 0.007] | 76% | <1e-4 | 0.0001 | 0.51 | 0.18 | [-0.002, 0.009] | 0.0304 | 1.0000 |
| Uniform RSGAR-ops S≡0.5 | EPI | -0.001 | [-0.002, 0.000] | 41% | 0.0250 | 0.9491 | -0.24 | -0.13 | [-0.002, 0.000] | 0.1415 | 1.0000 |
| Uniform RSGAR-ops S≡0.5 | PSNR_low | -0.369 | [-1.138, 0.365] | 49% | 0.6867 | 1.0000 | -0.04 | -0.09 | [-1.485, 0.618] | 0.8317 | 1.0000 |
| Uniform RSGAR-ops S≡0.5 | PSNR_high | 1.260 | [0.786, 1.713] | 66% | <1e-4 | <1e-4 | 0.57 | 0.49 | [0.675, 1.798] | 0.0003 | 0.0433 |
| Uniform RSGAR-ops S≡0.5 | EPI_low | -0.000 | [-0.002, 0.002] | 63% | 0.0413 | 1.0000 | 0.21 | -0.02 | [-0.002, 0.002] | 0.7660 | 1.0000 |
| Uniform RSGAR-ops S≡1.0 | PSNR_masked | 0.388 | [-0.070, 0.892] | 45% | 0.6059 | 1.0000 | 0.05 | 0.14 | [-0.364, 1.362] | 0.7660 | 1.0000 |
| Uniform RSGAR-ops S≡1.0 | SSIM_masked | 0.020 | [0.011, 0.030] | 61% | 0.0002 | 0.0122 | 0.39 | 0.39 | [0.005, 0.043] | 0.0139 | 1.0000 |
| Uniform RSGAR-ops S≡1.0 | PSNR | 2.988 | [2.302, 3.704] | 72% | <1e-4 | <1e-4 | 0.72 | 0.76 | [2.048, 4.106] | <1e-4 | 0.0012 |
| Uniform RSGAR-ops S≡1.0 | SSIM | 0.053 | [0.039, 0.069] | 85% | <1e-4 | <1e-4 | 0.85 | 0.63 | [0.028, 0.089] | <1e-4 | 0.0012 |
| Uniform RSGAR-ops S≡1.0 | EPI | -0.002 | [-0.003, -0.001] | 37% | <1e-4 | 0.0008 | -0.46 | -0.38 | [-0.003, -0.001] | 0.0004 | 0.0537 |
| Uniform RSGAR-ops S≡1.0 | PSNR_low | 10.024 | [9.072, 11.021] | 97% | <1e-4 | <1e-4 | 0.99 | 1.82 | [8.722, 11.602] | <1e-4 | 0.0012 |
| Uniform RSGAR-ops S≡1.0 | PSNR_high | -2.375 | [-2.918, -1.826] | 12% | <1e-4 | <1e-4 | -0.84 | -0.81 | [-3.233, -1.338] | 0.0002 | 0.0263 |
| Uniform RSGAR-ops S≡1.0 | EPI_low | -0.002 | [-0.004, -0.000] | 45% | 0.0179 | 0.7702 | -0.25 | -0.20 | [-0.005, 0.000] | 0.0237 | 1.0000 |
| Li & Brown 2014 | PSNR_masked | 0.388 | [-0.070, 0.892] | 45% | 0.6059 | 1.0000 | 0.05 | 0.14 | [-0.364, 1.362] | 0.7660 | 1.0000 |
| Li & Brown 2014 | SSIM_masked | 0.020 | [0.011, 0.030] | 61% | 0.0002 | 0.0122 | 0.39 | 0.39 | [0.005, 0.043] | 0.0139 | 1.0000 |
| Li & Brown 2014 | PSNR | 2.988 | [2.302, 3.704] | 72% | <1e-4 | <1e-4 | 0.72 | 0.76 | [2.048, 4.106] | <1e-4 | 0.0012 |
| Li & Brown 2014 | SSIM | 0.053 | [0.039, 0.069] | 85% | <1e-4 | <1e-4 | 0.85 | 0.63 | [0.028, 0.089] | <1e-4 | 0.0012 |
| Li & Brown 2014 | EPI | -0.002 | [-0.003, -0.001] | 37% | <1e-4 | 0.0008 | -0.46 | -0.38 | [-0.003, -0.001] | 0.0004 | 0.0537 |
| Li & Brown 2014 | PSNR_low | 10.024 | [9.072, 11.021] | 97% | <1e-4 | <1e-4 | 0.99 | 1.82 | [8.722, 11.602] | <1e-4 | 0.0012 |
| Li & Brown 2014 | PSNR_high | -2.375 | [-2.918, -1.826] | 12% | <1e-4 | <1e-4 | -0.84 | -0.81 | [-3.233, -1.338] | 0.0002 | 0.0263 |
| Li & Brown 2014 | EPI_low | -0.002 | [-0.004, -0.000] | 45% | 0.0179 | 0.7702 | -0.25 | -0.20 | [-0.005, 0.000] | 0.0237 | 1.0000 |
| Input | PSNR_masked | 1.481 | [1.068, 1.867] | 88% | <1e-4 | <1e-4 | 0.82 | 0.67 | [0.876, 2.047] | 0.0001 | 0.0201 |
| Input | SSIM_masked | 0.008 | [-0.001, 0.014] | 78% | <1e-4 | <1e-4 | 0.65 | 0.17 | [-0.004, 0.017] | 0.0034 | 0.3297 |
| Input | PSNR | 1.132 | [0.645, 1.601] | 82% | <1e-4 | <1e-4 | 0.68 | 0.43 | [0.325, 1.824] | 0.0077 | 0.6383 |
| Input | SSIM | 0.005 | [0.001, 0.009] | 75% | <1e-4 | <1e-4 | 0.55 | 0.22 | [-0.002, 0.010] | 0.0304 | 1.0000 |
| Input | EPI | -0.001 | [-0.002, -0.000] | 37% | 0.0009 | 0.0531 | -0.35 | -0.21 | [-0.002, -0.000] | 0.0665 | 1.0000 |
| Input | PSNR_low | -1.825 | [-2.640, -1.102] | 49% | 0.0210 | 0.8207 | -0.24 | -0.42 | [-3.184, -0.641] | 0.0090 | 0.7261 |
| Input | PSNR_high | 2.174 | [1.713, 2.612] | 97% | <1e-4 | <1e-4 | 0.92 | 0.87 | [1.685, 2.700] | <1e-4 | 0.0012 |
| Input | EPI_low | -0.001 | [-0.003, 0.001] | 45% | 0.2159 | 1.0000 | -0.13 | -0.11 | [-0.003, 0.001] | 0.4423 | 1.0000 |
| RSGAR (native high operator) | PSNR_masked | 0.274 | [-0.119, 0.644] | 53% | 0.0911 | 1.0000 | 0.19 | 0.13 | [-0.218, 0.761] | 0.2121 | 1.0000 |
| RSGAR (native high operator) | SSIM_masked | 0.017 | [0.008, 0.027] | 52% | 0.0085 | 0.4185 | 0.30 | 0.30 | [0.002, 0.035] | 0.0483 | 1.0000 |
| RSGAR (native high operator) | PSNR | 0.277 | [-0.116, 0.654] | 52% | 0.1275 | 1.0000 | 0.17 | 0.13 | [-0.230, 0.786] | 0.2462 | 1.0000 |
| RSGAR (native high operator) | SSIM | 0.013 | [0.006, 0.023] | 51% | 0.0151 | 0.6949 | 0.27 | 0.27 | [0.001, 0.028] | 0.0599 | 1.0000 |
| RSGAR (native high operator) | EPI | 0.004 | [-0.001, 0.010] | 32% | 0.1837 | 1.0000 | -0.15 | 0.14 | [-0.002, 0.015] | 0.8650 | 1.0000 |
| RSGAR (native high operator) | PSNR_low | 0.992 | [0.590, 1.445] | 62% | <1e-4 | 0.0019 | 0.48 | 0.41 | [0.409, 1.641] | 0.0034 | 0.3297 |
| RSGAR (native high operator) | PSNR_high | -0.036 | [-0.458, 0.342] | 48% | 0.9960 | 1.0000 | -0.00 | -0.02 | [-0.532, 0.464] | 0.6705 | 1.0000 |
| RSGAR (native high operator) | EPI_low | 0.008 | [0.002, 0.015] | 52% | 0.0032 | 0.1709 | 0.34 | 0.21 | [0.001, 0.018] | 0.0987 | 1.0000 |
| Yang 2019 | PSNR_masked | 0.876 | [0.413, 1.319] | 72% | <1e-4 | <1e-4 | 0.53 | 0.36 | [0.140, 1.482] | 0.0028 | 0.2920 |
| Yang 2019 | SSIM_masked | 0.013 | [0.001, 0.023] | 77% | <1e-4 | <1e-4 | 0.54 | 0.21 | [-0.012, 0.031] | 0.0047 | 0.4129 |
| Yang 2019 | PSNR | 0.902 | [0.425, 1.345] | 72% | <1e-4 | <1e-4 | 0.55 | 0.36 | [0.155, 1.554] | 0.0182 | 1.0000 |
| Yang 2019 | SSIM | 0.015 | [0.009, 0.022] | 78% | <1e-4 | <1e-4 | 0.60 | 0.42 | [-0.001, 0.028] | 0.0034 | 0.3297 |
| Yang 2019 | EPI | 0.003 | [-0.003, 0.011] | 66% | 0.0274 | 1.0000 | 0.23 | 0.08 | [-0.002, 0.009] | 0.3038 | 1.0000 |
| Yang 2019 | PSNR_low | 1.028 | [0.259, 1.721] | 79% | <1e-4 | 0.0001 | 0.51 | 0.25 | [-0.045, 2.020] | 0.0432 | 1.0000 |
| Yang 2019 | PSNR_high | 1.046 | [0.527, 1.539] | 66% | <1e-4 | 0.0019 | 0.45 | 0.37 | [0.318, 1.703] | 0.0019 | 0.2123 |
| Yang 2019 | EPI_low | 0.004 | [-0.004, 0.013] | 63% | 0.0170 | 0.7499 | 0.25 | 0.08 | [-0.002, 0.011] | 0.3465 | 1.0000 |
| RSGAR + Yang high operator | PSNR_masked | 0.006 | [-0.371, 0.357] | 50% | 0.7605 | 1.0000 | 0.03 | 0.00 | [-0.522, 0.502] | 0.8986 | 1.0000 |
| RSGAR + Yang high operator | SSIM_masked | 0.011 | [0.003, 0.020] | 49% | 0.0650 | 1.0000 | 0.21 | 0.22 | [-0.002, 0.026] | 0.1674 | 1.0000 |
| RSGAR + Yang high operator | PSNR | 0.012 | [-0.369, 0.375] | 48% | 0.9148 | 1.0000 | 0.01 | 0.01 | [-0.531, 0.533] | 0.9661 | 1.0000 |
| RSGAR + Yang high operator | SSIM | 0.010 | [0.003, 0.019] | 49% | 0.0851 | 1.0000 | 0.19 | 0.22 | [-0.001, 0.023] | 0.1540 | 1.0000 |
| RSGAR + Yang high operator | EPI | 0.009 | [0.003, 0.016] | 48% | 0.0272 | 1.0000 | 0.25 | 0.25 | [0.001, 0.021] | 0.0208 | 1.0000 |
| RSGAR + Yang high operator | PSNR_low | 0.765 | [0.386, 1.182] | 62% | 0.0004 | 0.0222 | 0.40 | 0.34 | [0.208, 1.399] | 0.0599 | 1.0000 |
| RSGAR + Yang high operator | PSNR_high | -0.317 | [-0.741, 0.060] | 42% | 0.0995 | 1.0000 | -0.19 | -0.14 | [-0.872, 0.235] | 0.3247 | 1.0000 |
| RSGAR + Yang high operator | EPI_low | 0.009 | [0.003, 0.018] | 55% | <1e-4 | 0.0015 | 0.49 | 0.22 | [0.001, 0.020] | 0.0028 | 0.2920 |

**Source-level check (pseudo-replication).** The 120 test images are crops of 18 source photographs, so the image-level tests overstate the number of independent observations. The paired differences were therefore averaged within each source and the 18 source means tested with a Wilcoxon signed-rank test (Holm-corrected over the same family); the 95% CI of the mean difference comes from a cluster bootstrap that resamples sources.

Of 163 comparisons, 106 are significant at 0.05 at image level and 35 at source level; 71 lose significance at source level (Uniform classical λ_low / PSNR_masked, Uniform classical λ_low / SSIM_masked, Uniform classical λ_low / PSNR, Uniform classical λ_low / SSIM, Uniform classical λ_low / PSNR_low, Uniform classical λ_low / PSNR_med and 65 more) and 0 gain it. The cluster-bootstrap CI excludes zero in 98 of 163 comparisons.

Headline comparisons — vs Uniform RSGAR-ops S≡0.5 (PSNR): Δ +0.68, image-level p = 0.0013, source-level p = 1.0000, source-bootstrap CI [-0.15, 1.36]; vs Uniform RSGAR-ops S≡0.5 (PSNR_low): Δ -0.37, image-level p = 1.0000, source-level p = 1.0000, source-bootstrap CI [-1.48, 0.62]; vs Input (PSNR): Δ +1.13, image-level p = <1e-4, source-level p = 0.6383, source-bootstrap CI [0.33, 1.82]; vs Input (PSNR_low): Δ -1.82, image-level p = 0.8207, source-level p = 0.7261, source-bootstrap CI [-3.18, -0.64]; vs Uniform classical λ_med (PSNR): Δ +2.36, image-level p = <1e-4, source-level p = 0.0033, source-bootstrap CI [1.61, 3.02]; vs Li & Brown 2014 (PSNR): Δ +2.99, image-level p = <1e-4, source-level p = 0.0012, source-bootstrap CI [2.05, 4.11]; vs Li & Brown 2014 (PSNR_low): Δ +10.02, image-level p = <1e-4, source-level p = 0.0012, source-bootstrap CI [8.72, 11.60]. **2 of these 7 headline conclusions change at source level** (Uniform RSGAR-ops S≡0.5 / PSNR, Input / PSNR).

| Variant | PSNR | SSIM | EPI | PSNR low | PSNR high | EPI low |
|---|---|---|---|---|---|---|
| veil subtraction only | 21.16 | 0.8555 | 0.8559 | 29.06 | 14.90 | 0.8762 |
| w/o Track 1 (variational) | 21.52 | 0.8746 | 0.8671 | 30.15 | 14.94 | 0.8880 |
| w/o pyramid blending (per-pixel mix) | 21.22 | 0.8672 | 0.8580 | 29.44 | 14.81 | 0.8795 |
| full RSGAR | 21.52 | 0.8746 | 0.8671 | 30.14 | 14.94 | 0.8880 |
| Input (unchanged) | 20.39 | 0.8697 | 0.8681 | 31.96 | 12.77 | 0.8891 |

**Component contributions to global PSNR** (ablated variant − full RSGAR, test split). Removing the Track-1 variational solver changes global PSNR by -0.000 dB — below 0.05 dB, so this component does not measurably contribute to global PSNR on this benchmark. Above the threshold: Laplacian-pyramid blending (replaced by a per-pixel mix) (-0.297 dB); everything beyond veil subtraction (the variational solver, the medium-regime band smoothing and the Li & Brown high-severity operator) (-0.361 dB).

**Answer.** *Versus classical uniform restoration* (λ_med), RSGAR shows a significant gain (+5.18 dB, p = <1e-4) in low-severity PSNR, a significant gain (+0.036, p = <1e-4) in SSIM and no significant change (+0.0020, p = 1.0000) in EPI — clean regions are preserved far better, while the edge-preservation index moves only slightly. *Versus the same operators at a constant strength* (S ≡ 0.5), the global PSNR shows a significant gain (+0.68 dB, p = 0.0013), low-severity PSNR shows no significant change (-0.37 dB, p = 1.0000) and high-severity PSNR a significant gain (+1.26 dB, p = <1e-4). *Versus the input*, low-severity PSNR shows no significant change (-1.82 dB, p = 0.8207); the median image is unchanged (-0.00 dB), but 35 of 120 images (29%) lose more than 1 dB there (worst -21.4 dB) — false positives affect a minority of images but are costly when they occur. With the oracle map the same pipeline improves every regime at once, so the adaptive mechanism works; the estimated map recovers 35% of the oracle's global gain (Pareto plots `fig2a`/`fig2b`).

### 3.3 Exploratory family D

**Family D (exploratory; RSGAR against the other uniform settings, the operator variants and the component ablations on masked, global and stratum metrics; 132 test(s) corrected together; 8 dropped (RSGAR vs RSGAR veil-only; RSGAR vs RSGAR w/o pyramid; RSGAR vs RSGAR w/o variational; RSGAR vs Uniform RSGAR-ops S≡0.25; RSGAR vs Uniform RSGAR-ops S≡0.75; RSGAR vs Uniform RSGAR-ops S≡1.0 and 2 more: no paired data: the metric was not computed in this run or is undefined for every image)).** 44 of 132 tests are significant at α = 0.05 after the Holm correction within the family (18 sources per test): RSGAR vs Uniform classical λ_low / masked PSNR: Δ +1.63 dB (95% CI [0.93, 2.17]; 17 of 18 sources favour RSGAR; exact sign-flip p = 0.0001, Holm-corrected p = 0.0127); RSGAR vs Uniform classical λ_low / global PSNR: Δ +1.71 dB (95% CI [0.95, 2.34]; 16 of 18 sources favour RSGAR; exact sign-flip p = 0.0004, Holm-corrected p = 0.0368); RSGAR vs Uniform classical λ_low / high-severity PSNR: Δ +1.60 dB (95% CI [1.03, 2.16]; 17 of 18 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0048); RSGAR vs Uniform classical λ_high / masked PSNR: Δ +2.31 dB (95% CI [1.28, 3.08]; 17 of 18 sources favour RSGAR; exact sign-flip p = 0.0001, Holm-corrected p = 0.0123); RSGAR vs Uniform classical λ_high / global PSNR: Δ +3.21 dB (95% CI [2.39, 3.95]; 17 of 18 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0017); RSGAR vs Uniform classical λ_high / global SSIM: Δ +0.0644 (95% CI [0.0423, 0.0842]; 17 of 18 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0033); RSGAR vs Uniform classical λ_high / low-severity PSNR: Δ +7.53 dB (95% CI [5.95, 8.95]; 18 of 18 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0010); RSGAR vs Uniform classical λ_high / medium-severity PSNR: Δ +2.79 dB (95% CI [1.34, 3.92]; 17 of 18 sources favour RSGAR; exact sign-flip p = 0.0004, Holm-corrected p = 0.0344); RSGAR vs Uniform classical λ_high / low-severity SSIM: Δ +0.0732 (95% CI [0.0524, 0.0926]; 17 of 18 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0017); RSGAR vs Uniform RSGAR-ops S≡0.25 / masked PSNR: Δ +1.33 dB (95% CI [0.72, 1.90]; 16 of 18 sources favour RSGAR; exact sign-flip p = 0.0002, Holm-corrected p = 0.0225); RSGAR vs Uniform RSGAR-ops S≡0.25 / high-severity PSNR: Δ +2.04 dB (95% CI [1.54, 2.56]; 17 of 18 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0017); RSGAR vs Uniform RSGAR-ops S≡0.25 / high-severity SSIM: Δ +0.0283 (95% CI [0.0142, 0.0410]; 17 of 18 sources favour RSGAR; exact sign-flip p = 0.0002, Holm-corrected p = 0.0192); and 32 more.

| Family | Comparison | Metric | mean Δ (images) | mean Δ (sources) | 95% CI (sources resampled) | sources favouring the first | p (sign-flip) | p (Holm, family) |
|---|---|---|---|---|---|---|---|---|
| D | RSGAR vs Uniform classical λ_low | masked PSNR | 1.63 | 1.71 | [0.93, 2.17] | 94% of 18 | 0.0001 | 0.0127 |
| D | RSGAR vs Uniform classical λ_low | masked SSIM | 0.0173 | 0.0190 | [-0.0014, 0.0311] | 83% of 18 | 0.0157 | 0.8619 |
| D | RSGAR vs Uniform classical λ_low | global PSNR | 1.71 | 1.76 | [0.95, 2.34] | 89% of 18 | 0.0004 | 0.0368 |
| D | RSGAR vs Uniform classical λ_low | global SSIM | 0.0189 | 0.0199 | [0.0078, 0.0283] | 94% of 18 | 0.0008 | 0.0702 |
| D | RSGAR vs Uniform classical λ_low | EPI | -0.0017 | -0.0026 | [-0.0045, 0.0014] | 33% of 18 | 0.0929 | 1.0000 |
| D | RSGAR vs Uniform classical λ_low | GMSD | 0.0035 | 0.0038 | [-0.0031, 0.0113] | 33% of 18 | 0.2543 | 1.0000 |
| D | RSGAR vs Uniform classical λ_low | low-severity PSNR | 2.65 | 2.86 | [1.26, 3.95] | 83% of 18 | 0.0013 | 0.1069 |
| D | RSGAR vs Uniform classical λ_low | medium-severity PSNR | 1.30 | 1.48 | [0.11, 2.22] | 89% of 18 | 0.0060 | 0.3694 |
| D | RSGAR vs Uniform classical λ_low | high-severity PSNR | 1.60 | 1.75 | [1.03, 2.16] | 94% of 18 | <1e-4 | 0.0048 |
| D | RSGAR vs Uniform classical λ_low | low-severity SSIM | 0.0165 | 0.0175 | [0.0081, 0.0247] | 89% of 18 | 0.0006 | 0.0537 |
| D | RSGAR vs Uniform classical λ_low | high-severity SSIM | 0.0096 | 0.0122 | [-0.0097, 0.0249] | 78% of 18 | 0.1177 | 1.0000 |
| D | RSGAR vs Uniform classical λ_low | EPI_low | -0.0015 | -0.0020 | [-0.0038, 0.0006] | 39% of 18 | 0.1951 | 1.0000 |
| D | RSGAR vs Uniform classical λ_low | EPI_high | -0.0043 | -0.0053 | [-0.0068, -0.0020] | 11% of 18 | 0.0012 | 0.1001 |
| D | RSGAR vs Uniform classical λ_high | masked PSNR | 2.31 | 2.31 | [1.28, 3.08] | 94% of 18 | 0.0001 | 0.0123 |
| D | RSGAR vs Uniform classical λ_high | masked SSIM | 0.0571 | 0.0582 | [0.0250, 0.0827] | 89% of 18 | 0.0007 | 0.0624 |
| D | RSGAR vs Uniform classical λ_high | global PSNR | 3.21 | 3.22 | [2.39, 3.95] | 94% of 18 | <1e-4 | 0.0017 |
| D | RSGAR vs Uniform classical λ_high | global SSIM | 0.0644 | 0.0654 | [0.0423, 0.0842] | 94% of 18 | <1e-4 | 0.0033 |
| D | RSGAR vs Uniform classical λ_high | EPI | 0.0094 | 0.0070 | [0.0024, 0.0180] | 78% of 18 | 0.0464 | 1.0000 |
| D | RSGAR vs Uniform classical λ_high | GMSD | -0.0330 | -0.0328 | [-0.0484, -0.0155] | 89% of 18 | 0.0010 | 0.0817 |
| D | RSGAR vs Uniform classical λ_high | low-severity PSNR | 7.53 | 7.80 | [5.95, 8.95] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs Uniform classical λ_high | medium-severity PSNR | 2.79 | 2.97 | [1.34, 3.92] | 94% of 18 | 0.0004 | 0.0344 |
| D | RSGAR vs Uniform classical λ_high | high-severity PSNR | 0.86 | 0.97 | [-0.10, 1.65] | 78% of 18 | 0.0300 | 1.0000 |
| D | RSGAR vs Uniform classical λ_high | low-severity SSIM | 0.0732 | 0.0750 | [0.0524, 0.0926] | 94% of 18 | <1e-4 | 0.0017 |
| D | RSGAR vs Uniform classical λ_high | high-severity SSIM | 0.0082 | 0.0092 | [-0.0249, 0.0355] | 72% of 18 | 0.5090 | 1.0000 |
| D | RSGAR vs Uniform classical λ_high | EPI_low | 0.0117 | 0.0098 | [0.0048, 0.0188] | 72% of 18 | 0.0124 | 0.7054 |
| D | RSGAR vs Uniform classical λ_high | EPI_high | 0.0000 | -0.0007 | [-0.0034, 0.0029] | 56% of 18 | 0.7693 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | masked PSNR | 1.33 | 1.46 | [0.72, 1.90] | 89% of 18 | 0.0002 | 0.0225 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | masked SSIM | 0.0066 | 0.0088 | [-0.0059, 0.0155] | 83% of 18 | 0.0719 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | global PSNR | 1.00 | 1.08 | [0.19, 1.69] | 89% of 18 | 0.0236 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | global SSIM | 0.0041 | 0.0051 | [-0.0025, 0.0095] | 83% of 18 | 0.0910 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | EPI | -0.0015 | -0.0016 | [-0.0024, -0.0006] | 22% of 18 | 0.0021 | 0.1585 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | GMSD | -0.0001 | -0.0008 | [-0.0041, 0.0036] | 67% of 18 | 0.6996 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | low-severity PSNR | -1.96 | -1.83 | [-3.32, -0.76] | 28% of 18 | 0.0019 | 0.1475 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | medium-severity PSNR | 0.27 | 0.44 | [-0.77, 1.11] | 83% of 18 | 0.2910 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | high-severity PSNR | 2.04 | 2.20 | [1.54, 2.56] | 94% of 18 | <1e-4 | 0.0017 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | low-severity SSIM | -0.0051 | -0.0048 | [-0.0089, -0.0016] | 28% of 18 | 0.0035 | 0.2231 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | high-severity SSIM | 0.0283 | 0.0319 | [0.0142, 0.0410] | 94% of 18 | 0.0002 | 0.0192 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | EPI_low | -0.0015 | -0.0013 | [-0.0037, 0.0001] | 22% of 18 | 0.1556 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.25 | EPI_high | -0.0028 | -0.0034 | [-0.0048, -0.0009] | 11% of 18 | 0.0029 | 0.1995 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | masked PSNR | 0.39 | 0.39 | [-0.36, 1.36] | 39% of 18 | 0.3745 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | masked SSIM | 0.0200 | 0.0216 | [0.0046, 0.0429] | 67% of 18 | 0.0031 | 0.2096 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | global PSNR | 2.99 | 2.97 | [2.05, 4.11] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | global SSIM | 0.0525 | 0.0530 | [0.0284, 0.0888] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | EPI | -0.0020 | -0.0021 | [-0.0032, -0.0010] | 22% of 18 | 0.0004 | 0.0344 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | GMSD | 0.0068 | 0.0056 | [0.0011, 0.0156] | 28% of 18 | 0.0184 | 0.9929 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | low-severity PSNR | 10.02 | 10.24 | [8.72, 11.60] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | medium-severity PSNR | -0.43 | -0.37 | [-1.49, 0.95] | 39% of 18 | 0.4974 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | high-severity PSNR | -2.37 | -2.36 | [-3.23, -1.34] | 6% of 18 | 0.0001 | 0.0123 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | low-severity SSIM | 0.0909 | 0.0920 | [0.0566, 0.1434] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | high-severity SSIM | -0.0354 | -0.0333 | [-0.0536, -0.0153] | 17% of 18 | 0.0012 | 0.0968 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | EPI_low | -0.0021 | -0.0018 | [-0.0053, 0.0002] | 22% of 18 | 0.1440 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡0.75 | EPI_high | -0.0022 | -0.0027 | [-0.0038, -0.0006] | 17% of 18 | 0.0028 | 0.1993 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | masked PSNR | 0.39 | 0.39 | [-0.36, 1.36] | 39% of 18 | 0.3745 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | masked SSIM | 0.0200 | 0.0216 | [0.0046, 0.0429] | 67% of 18 | 0.0031 | 0.2096 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | global PSNR | 2.99 | 2.97 | [2.05, 4.11] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | global SSIM | 0.0525 | 0.0530 | [0.0284, 0.0888] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | EPI | -0.0020 | -0.0021 | [-0.0032, -0.0010] | 22% of 18 | 0.0004 | 0.0344 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | GMSD | 0.0068 | 0.0056 | [0.0011, 0.0156] | 28% of 18 | 0.0184 | 0.9929 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | low-severity PSNR | 10.02 | 10.24 | [8.72, 11.60] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | medium-severity PSNR | -0.43 | -0.37 | [-1.49, 0.95] | 39% of 18 | 0.4974 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | high-severity PSNR | -2.37 | -2.36 | [-3.23, -1.34] | 6% of 18 | 0.0001 | 0.0123 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | low-severity SSIM | 0.0909 | 0.0920 | [0.0566, 0.1434] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | high-severity SSIM | -0.0354 | -0.0333 | [-0.0536, -0.0153] | 17% of 18 | 0.0012 | 0.0968 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | EPI_low | -0.0021 | -0.0018 | [-0.0053, 0.0002] | 22% of 18 | 0.1440 | 1.0000 |
| D | RSGAR vs Uniform RSGAR-ops S≡1.0 | EPI_high | -0.0022 | -0.0027 | [-0.0038, -0.0006] | 17% of 18 | 0.0028 | 0.1993 |
| D | RSGAR vs RSGAR (native high operator) | masked PSNR | 0.27 | 0.22 | [-0.22, 0.76] | 61% of 18 | 0.3486 | 1.0000 |
| D | RSGAR vs RSGAR (native high operator) | masked SSIM | 0.0169 | 0.0147 | [0.0019, 0.0347] | 67% of 18 | 0.0280 | 1.0000 |
| D | RSGAR vs RSGAR (native high operator) | global PSNR | 0.28 | 0.20 | [-0.23, 0.79] | 61% of 18 | 0.4030 | 1.0000 |
| D | RSGAR vs RSGAR (native high operator) | global SSIM | 0.0135 | 0.0109 | [0.0013, 0.0284] | 61% of 18 | 0.0315 | 1.0000 |
| D | RSGAR vs RSGAR (native high operator) | EPI | 0.0042 | 0.0030 | [-0.0019, 0.0148] | 44% of 18 | 0.7008 | 1.0000 |
| D | RSGAR vs RSGAR (native high operator) | GMSD | -0.0188 | -0.0172 | [-0.0318, -0.0080] | 89% of 18 | 0.0002 | 0.0212 |
| D | RSGAR vs RSGAR (native high operator) | FSIM | 0.0130 | 0.0117 | [0.0046, 0.0228] | 72% of 18 | 0.0023 | 0.1722 |
| D | RSGAR vs RSGAR (native high operator) | low-severity PSNR | 0.99 | 0.84 | [0.41, 1.64] | 78% of 18 | 0.0030 | 0.2049 |
| D | RSGAR vs RSGAR (native high operator) | medium-severity PSNR | 1.04 | 1.03 | [0.57, 1.54] | 94% of 18 | <1e-4 | 0.0071 |
| D | RSGAR vs RSGAR (native high operator) | high-severity PSNR | -0.04 | -0.04 | [-0.53, 0.46] | 56% of 18 | 0.9026 | 1.0000 |
| D | RSGAR vs RSGAR (native high operator) | low-severity SSIM | 0.0115 | 0.0083 | [0.0027, 0.0252] | 83% of 18 | 0.0020 | 0.1548 |
| D | RSGAR vs RSGAR (native high operator) | high-severity SSIM | 0.0157 | 0.0171 | [-0.0061, 0.0438] | 67% of 18 | 0.1082 | 1.0000 |
| D | RSGAR vs RSGAR (native high operator) | EPI_low | 0.0080 | 0.0055 | [0.0005, 0.0180] | 61% of 18 | 0.0595 | 1.0000 |
| D | RSGAR vs RSGAR (native high operator) | EPI_high | 0.0054 | 0.0064 | [0.0016, 0.0108] | 67% of 18 | 0.0554 | 1.0000 |
| D | RSGAR vs RSGAR + Yang high operator | masked PSNR | 0.01 | -0.05 | [-0.52, 0.50] | 56% of 18 | 0.8289 | 1.0000 |
| D | RSGAR vs RSGAR + Yang high operator | masked SSIM | 0.0107 | 0.0095 | [-0.0021, 0.0257] | 61% of 18 | 0.1148 | 1.0000 |
| D | RSGAR vs RSGAR + Yang high operator | global PSNR | 0.01 | -0.07 | [-0.53, 0.53] | 56% of 18 | 0.7609 | 1.0000 |
| D | RSGAR vs RSGAR + Yang high operator | global SSIM | 0.0098 | 0.0080 | [-0.0013, 0.0230] | 61% of 18 | 0.1175 | 1.0000 |
| D | RSGAR vs RSGAR + Yang high operator | EPI | 0.0087 | 0.0080 | [0.0012, 0.0211] | 72% of 18 | 0.0137 | 0.7648 |
| D | RSGAR vs RSGAR + Yang high operator | GMSD | -0.0101 | -0.0090 | [-0.0208, -0.0010] | 67% of 18 | 0.0297 | 1.0000 |
| D | RSGAR vs RSGAR + Yang high operator | FSIM | 0.0062 | 0.0055 | [-0.0004, 0.0137] | 56% of 18 | 0.0799 | 1.0000 |
| D | RSGAR vs RSGAR + Yang high operator | low-severity PSNR | 0.76 | 0.61 | [0.21, 1.40] | 67% of 18 | 0.0251 | 1.0000 |
| D | RSGAR vs RSGAR + Yang high operator | medium-severity PSNR | 0.86 | 0.84 | [0.41, 1.35] | 83% of 18 | 0.0004 | 0.0371 |
| D | RSGAR vs RSGAR + Yang high operator | high-severity PSNR | -0.32 | -0.33 | [-0.87, 0.23] | 39% of 18 | 0.3005 | 1.0000 |
| D | RSGAR vs RSGAR + Yang high operator | low-severity SSIM | 0.0091 | 0.0064 | [0.0018, 0.0208] | 78% of 18 | 0.0025 | 0.1829 |
| D | RSGAR vs RSGAR + Yang high operator | high-severity SSIM | 0.0048 | 0.0078 | [-0.0152, 0.0294] | 44% of 18 | 0.4521 | 1.0000 |
| D | RSGAR vs RSGAR + Yang high operator | EPI_low | 0.0094 | 0.0069 | [0.0014, 0.0202] | 78% of 18 | 0.0033 | 0.2157 |
| D | RSGAR vs RSGAR + Yang high operator | EPI_high | 0.0152 | 0.0199 | [0.0080, 0.0265] | 94% of 18 | <1e-4 | 0.0025 |
| D | RSGAR vs RSGAR veil-only | masked PSNR | 0.36 | 0.31 | [-0.13, 0.86] | 61% of 18 | 0.1835 | 1.0000 |
| D | RSGAR vs RSGAR veil-only | masked SSIM | 0.0248 | 0.0229 | [0.0064, 0.0466] | 72% of 18 | 0.0086 | 0.5055 |
| D | RSGAR vs RSGAR veil-only | global PSNR | 0.36 | 0.29 | [-0.14, 0.88] | 61% of 18 | 0.2149 | 1.0000 |
| D | RSGAR vs RSGAR veil-only | global SSIM | 0.0191 | 0.0168 | [0.0048, 0.0361] | 72% of 18 | 0.0074 | 0.4510 |
| D | RSGAR vs RSGAR veil-only | EPI | 0.0112 | 0.0102 | [0.0024, 0.0257] | 72% of 18 | 0.0048 | 0.3043 |
| D | RSGAR vs RSGAR veil-only | GMSD | -0.0249 | -0.0238 | [-0.0400, -0.0127] | 94% of 18 | <1e-4 | 0.0033 |
| D | RSGAR vs RSGAR veil-only | low-severity PSNR | 1.07 | 0.93 | [0.49, 1.73] | 83% of 18 | 0.0013 | 0.1069 |
| D | RSGAR vs RSGAR veil-only | medium-severity PSNR | 1.14 | 1.14 | [0.66, 1.66] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs RSGAR veil-only | high-severity PSNR | 0.04 | 0.05 | [-0.46, 0.56] | 56% of 18 | 0.8547 | 1.0000 |
| D | RSGAR vs RSGAR veil-only | low-severity SSIM | 0.0130 | 0.0099 | [0.0039, 0.0266] | 83% of 18 | 0.0005 | 0.0462 |
| D | RSGAR vs RSGAR veil-only | high-severity SSIM | 0.0284 | 0.0315 | [-0.0010, 0.0668] | 67% of 18 | 0.0462 | 1.0000 |
| D | RSGAR vs RSGAR veil-only | EPI_low | 0.0118 | 0.0087 | [0.0017, 0.0257] | 89% of 18 | 0.0015 | 0.1184 |
| D | RSGAR vs RSGAR veil-only | EPI_high | 0.0149 | 0.0179 | [0.0081, 0.0255] | 94% of 18 | <1e-4 | 0.0063 |
| D | RSGAR vs RSGAR w/o variational | masked PSNR | 0.00 | 0.00 | [-0.00, 0.00] | 83% of 18 | 0.2489 | 1.0000 |
| D | RSGAR vs RSGAR w/o variational | masked SSIM | -0.0001 | -0.0000 | [-0.0003, 0.0001] | 56% of 18 | 0.7509 | 1.0000 |
| D | RSGAR vs RSGAR w/o variational | global PSNR | 0.00 | 0.00 | [-0.00, 0.00] | 78% of 18 | 0.6169 | 1.0000 |
| D | RSGAR vs RSGAR w/o variational | global SSIM | -0.0000 | -0.0000 | [-0.0001, 0.0000] | 56% of 18 | 0.4621 | 1.0000 |
| D | RSGAR vs RSGAR w/o variational | EPI | 0.0000 | 0.0000 | [-0.0000, 0.0001] | 89% of 18 | 0.0773 | 1.0000 |
| D | RSGAR vs RSGAR w/o variational | GMSD | 0.0002 | 0.0002 | [0.0000, 0.0004] | 28% of 18 | 0.0082 | 0.4903 |
| D | RSGAR vs RSGAR w/o variational | low-severity PSNR | -0.01 | -0.01 | [-0.02, -0.01] | 17% of 18 | <1e-4 | 0.0086 |
| D | RSGAR vs RSGAR w/o variational | medium-severity PSNR | -0.00 | -0.00 | [-0.01, -0.00] | 33% of 18 | 0.0316 | 1.0000 |
| D | RSGAR vs RSGAR w/o variational | high-severity PSNR | 0.00 | 0.01 | [-0.00, 0.01] | 89% of 18 | 0.0327 | 1.0000 |
| D | RSGAR vs RSGAR w/o variational | low-severity SSIM | -0.0001 | -0.0001 | [-0.0001, -0.0000] | 33% of 18 | 0.0014 | 0.1115 |
| D | RSGAR vs RSGAR w/o variational | high-severity SSIM | 0.0000 | 0.0000 | [-0.0002, 0.0002] | 67% of 18 | 0.8994 | 1.0000 |
| D | RSGAR vs RSGAR w/o variational | EPI_low | 0.0000 | 0.0000 | [-0.0000, 0.0000] | 83% of 18 | 0.5681 | 1.0000 |
| D | RSGAR vs RSGAR w/o variational | EPI_high | 0.0001 | 0.0001 | [0.0001, 0.0001] | 89% of 18 | 0.0024 | 0.1766 |
| D | RSGAR vs RSGAR w/o pyramid | masked PSNR | 0.29 | 0.28 | [0.13, 0.51] | 94% of 18 | <1e-4 | 0.0017 |
| D | RSGAR vs RSGAR w/o pyramid | masked SSIM | 0.0111 | 0.0112 | [0.0060, 0.0190] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs RSGAR w/o pyramid | global PSNR | 0.30 | 0.28 | [0.15, 0.52] | 94% of 18 | <1e-4 | 0.0017 |
| D | RSGAR vs RSGAR w/o pyramid | global SSIM | 0.0073 | 0.0076 | [0.0044, 0.0116] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs RSGAR w/o pyramid | EPI | 0.0091 | 0.0073 | [0.0012, 0.0250] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs RSGAR w/o pyramid | GMSD | -0.0132 | -0.0130 | [-0.0215, -0.0073] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs RSGAR w/o pyramid | low-severity PSNR | 0.70 | 0.75 | [0.50, 0.93] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs RSGAR w/o pyramid | medium-severity PSNR | 0.59 | 0.60 | [0.42, 0.83] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs RSGAR w/o pyramid | high-severity PSNR | 0.14 | 0.12 | [-0.03, 0.42] | 56% of 18 | 0.3239 | 1.0000 |
| D | RSGAR vs RSGAR w/o pyramid | low-severity SSIM | 0.0055 | 0.0057 | [0.0031, 0.0085] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs RSGAR w/o pyramid | high-severity SSIM | 0.0106 | 0.0110 | [0.0037, 0.0219] | 100% of 18 | <1e-4 | 0.0010 |
| D | RSGAR vs RSGAR w/o pyramid | EPI_low | 0.0085 | 0.0065 | [0.0006, 0.0228] | 83% of 18 | 0.0119 | 0.6899 |
| D | RSGAR vs RSGAR w/o pyramid | EPI_high | 0.0086 | 0.0101 | [0.0052, 0.0136] | 100% of 18 | <1e-4 | 0.0010 |

## 4. RQ3 – Which feature combination estimates severity most reliably?

* Best configuration by PLCC: **All 5, gradient boosting** (PLCC 0.595); the full model scores 0.551 (rank 4 of 41).
* Best single family: **Edge/Structural** (0.463); worst single family: Spatial/Ghosting (0.335).
* Greedy forward selection order: Edge/Structural (0.463) → Local Contrast (0.547) → Spatial/Ghosting (0.553) → Colour/Luminance (0.557) → Frequency (0.551).
* Leave-one-out: removing Edge/Structural costs the most PLCC (+0.072).
* Full vs *All 5, no gate*: ΔPLCC +0.003 (p = 0.5823), ΔPSNR -0.050 dB (p = 0.8972).
* Full vs *All 5, no GF*: ΔPLCC +0.003 (p = 0.0001), ΔPSNR -0.029 dB (p = <1e-4).
* Full vs *All 5, no gate, no GF*: ΔPLCC +0.006 (p = 0.8381), ΔPSNR -0.081 dB (p = 0.0035).
* Full vs *All 5, entropy fusion (unsup.)*: ΔPLCC +0.140 (p = <1e-4), ΔPSNR +0.298 dB (p = 0.0002).
* Full vs *Edge/Structural*: ΔPLCC +0.088 (p = <1e-4), ΔPSNR +0.373 dB (p = <1e-4).
* Fusion strategy: supervised L1-logistic 0.551 vs unsupervised entropy–variance 0.411 PLCC.

The p-values in the bullets above are image-level Wilcoxon tests (secondary). Primary inference:

**Family F (confirmatory; the full logistic model against the variants without gate, without guided filter, without both, with entropy fusion and against the best single family, on PLCC and on masked PSNR; 10 test(s) corrected together, 10 planned).** 6 of 10 tests are significant at α = 0.05 after the Holm correction within the family (18 sources per test): Full RSGAR (all 5 + gate + GF) vs All 5, no GF / PLCC: Δ +0.003 (95% CI [0.001, 0.004]; 12 of 18 sources favour Full RSGAR (all 5 + gate + GF); exact sign-flip p = 0.0056, Holm-corrected p = 0.0393); Full RSGAR (all 5 + gate + GF) vs All 5, no GF / masked PSNR: Δ -0.04 dB (95% CI [-0.05, -0.02]; 0 of 18 sources favour Full RSGAR (all 5 + gate + GF); exact sign-flip p = <1e-4, Holm-corrected p = <1e-4); Full RSGAR (all 5 + gate + GF) vs All 5, entropy fusion (unsup.) / PLCC: Δ +0.140 (95% CI [0.066, 0.214]; 13 of 18 sources favour Full RSGAR (all 5 + gate + GF); exact sign-flip p = 0.0048, Holm-corrected p = 0.0383); Full RSGAR (all 5 + gate + GF) vs All 5, entropy fusion (unsup.) / masked PSNR: Δ +0.20 dB (95% CI [0.03, 0.36]; 14 of 18 sources favour Full RSGAR (all 5 + gate + GF); exact sign-flip p = 0.0083, Holm-corrected p = 0.0486); Full RSGAR (all 5 + gate + GF) vs Edge/Structural / PLCC: Δ +0.088 (95% CI [0.034, 0.147]; 13 of 18 sources favour Full RSGAR (all 5 + gate + GF); exact sign-flip p = 0.0081, Holm-corrected p = 0.0486); Full RSGAR (all 5 + gate + GF) vs Edge/Structural / masked PSNR: Δ +0.42 dB (95% CI [0.29, 0.58]; 18 of 18 sources favour Full RSGAR (all 5 + gate + GF); exact sign-flip p = <1e-4, Holm-corrected p = <1e-4).

**Family G (secondary; gradient boosting against the L1-logistic full model; 7 test(s) corrected together, 7 planned).** 3 of 7 tests are significant at α = 0.05 after the Holm correction within the family (18 sources per test): All 5, gradient boosting vs Full RSGAR (all 5 + gate + GF) / FP_clean: Δ -0.130 (95% CI [-0.193, -0.063]; 15 of 18 sources favour All 5, gradient boosting; exact sign-flip p = 0.0005, Holm-corrected p = 0.0029); All 5, gradient boosting vs Full RSGAR (all 5 + gate + GF) / masked PSNR: Δ +0.97 dB (95% CI [0.41, 1.45]; 16 of 18 sources favour All 5, gradient boosting; exact sign-flip p = 0.0012, Holm-corrected p = 0.0059); All 5, gradient boosting vs Full RSGAR (all 5 + gate + GF) / high-severity PSNR: Δ +1.54 dB (95% CI [1.09, 1.94]; 17 of 18 sources favour All 5, gradient boosting; exact sign-flip p = <1e-4, Holm-corrected p = 0.0001).

Masked PSNR of the downstream restoration: 18.16 dB with the full logistic model against 17.65 dB for the unchanged input; 0 of 41 configurations are below the input-unchanged row.

| Family | Comparison | Metric | mean Δ (images) | mean Δ (sources) | 95% CI (sources resampled) | sources favouring the first | p (sign-flip) | p (Holm, family) |
|---|---|---|---|---|---|---|---|---|
| F | Full RSGAR (all 5 + gate + GF) vs All 5, no gate | PLCC | 0.003 | 0.002 | [-0.015, 0.027] | 44% of 18 | 0.8688 | 1.0000 |
| F | Full RSGAR (all 5 + gate + GF) vs All 5, no gate | masked PSNR | -0.03 | -0.04 | [-0.11, 0.03] | 56% of 18 | 0.3605 | 1.0000 |
| F | Full RSGAR (all 5 + gate + GF) vs All 5, no GF | PLCC | 0.003 | 0.002 | [0.001, 0.004] | 67% of 18 | 0.0056 | 0.0393 |
| F | Full RSGAR (all 5 + gate + GF) vs All 5, no GF | masked PSNR | -0.04 | -0.04 | [-0.05, -0.02] | 0% of 18 | <1e-4 | <1e-4 |
| F | Full RSGAR (all 5 + gate + GF) vs All 5, no gate, no GF | PLCC | 0.006 | 0.004 | [-0.013, 0.030] | 44% of 18 | 0.6893 | 1.0000 |
| F | Full RSGAR (all 5 + gate + GF) vs All 5, no gate, no GF | masked PSNR | -0.07 | -0.07 | [-0.15, -0.01] | 28% of 18 | 0.0356 | 0.1423 |
| F | Full RSGAR (all 5 + gate + GF) vs All 5, entropy fusion (unsup.) | PLCC | 0.140 | 0.110 | [0.066, 0.214] | 72% of 18 | 0.0048 | 0.0383 |
| F | Full RSGAR (all 5 + gate + GF) vs All 5, entropy fusion (unsup.) | masked PSNR | 0.20 | 0.23 | [0.03, 0.36] | 78% of 18 | 0.0083 | 0.0486 |
| F | Full RSGAR (all 5 + gate + GF) vs Edge/Structural | PLCC | 0.088 | 0.077 | [0.034, 0.147] | 72% of 18 | 0.0081 | 0.0486 |
| F | Full RSGAR (all 5 + gate + GF) vs Edge/Structural | masked PSNR | 0.42 | 0.47 | [0.29, 0.58] | 100% of 18 | <1e-4 | <1e-4 |
| G | All 5, gradient boosting vs Full RSGAR (all 5 + gate + GF) | PLCC | 0.029 | 0.041 | [-0.013, 0.073] | 67% of 18 | 0.0641 | 0.1924 |
| G | All 5, gradient boosting vs Full RSGAR (all 5 + gate + GF) | FP_clean | -0.130 | -0.137 | [-0.193, -0.063] | 83% of 18 | 0.0005 | 0.0029 |
| G | All 5, gradient boosting vs Full RSGAR (all 5 + gate + GF) | RMSE | 0.013 | 0.012 | [-0.014, 0.040] | 44% of 18 | 0.4836 | 0.9673 |
| G | All 5, gradient boosting vs Full RSGAR (all 5 + gate + GF) | AUROC_high | -0.002 | 0.001 | [-0.032, 0.027] | 44% of 18 | 0.9602 | 0.9673 |
| G | All 5, gradient boosting vs Full RSGAR (all 5 + gate + GF) | masked PSNR | 0.97 | 1.05 | [0.41, 1.45] | 89% of 18 | 0.0012 | 0.0059 |
| G | All 5, gradient boosting vs Full RSGAR (all 5 + gate + GF) | low-severity PSNR | -1.54 | -1.27 | [-2.61, -0.53] | 33% of 18 | 0.0276 | 0.1102 |
| G | All 5, gradient boosting vs Full RSGAR (all 5 + gate + GF) | high-severity PSNR | 1.54 | 1.63 | [1.09, 1.94] | 94% of 18 | <1e-4 | 0.0001 |

**Fusion learner (gradient boosting vs L1-logistic, all five families, gate + guided filter).** On the test split the gradient-boosted model reaches a mean per-image PLCC of 0.595 against 0.551 for the logistic model (paired Δ +0.029, p = 0.0329; source-level p = 0.0987, CI [-0.013, 0.073]); its clean-pixel false-positive rate (oracle < 0.1, estimate > 0.17) is 19.3% against 32.3% (paired Δ -0.130, p = <1e-4; source-level p = 0.0008, CI [-0.193, -0.063]). Downstream PSNR: 21.52 vs 20.83 dB (paired Δ +0.68 dB, p = <1e-4; source-level p = 0.0208, CI [-0.02, 1.28]); low-severity PSNR 30.14 vs 31.68 dB (paired Δ -1.54 dB, p = 0.0086; source-level p = 0.0432, CI [-2.61, -0.53]).

On the test split gradient boosting is better on PLCC and better on clean-pixel FP rate.

Calibration-split model selection (3 folds grouped by transmission source; score = log-loss + 1 × clean-pixel FP rate): gradient boosting 0.536 (log-loss 0.371, FP rate 16.5%, pooled PLCC 0.636) vs logistic 0.652 (log-loss 0.396, FP rate 25.5%, pooled PLCC 0.577); calibration selected gradient boosting.

The main pipeline of this run (RQ1, RQ2, RQ4) used the gradient-boosted fusion (`severity.fusion_model: hgb`); every row of the RQ3 subset study, including *Full RSGAR (all 5 + gate + GF)*, uses the L1-logistic learner so that subsets are compared with one learner.

| Learner | PLCC ↑ | SROCC ↑ | RMSE ↓ | AUROC ↑ | FP clean ↓ | PSNR | PSNR low | PSNR high | CV log-loss ↓ | CV FP clean ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| L1-logistic | 0.551 | 0.512 | 0.276 | 0.838 | 0.323 | 20.83 | 31.68 | 13.41 | 0.396 | 0.255 |
| Gradient boosting (HGB) | 0.595 | 0.595 | 0.290 | 0.836 | 0.193 | 21.52 | 30.14 | 14.94 | 0.371 | 0.165 |
| Input (unchanged) | – | – | – | – | – | 20.39 | 31.96 | 12.77 | – | – |

| Rank | Configuration | #fam | PLCC | SROCC | AUROC | mIoU | FP clean ↓ | masked PSNR | PSNR | SSIM | EPI | PSNR low | PSNR high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | All 5, gradient boosting | 5 | 0.595 | 0.595 | 0.836 | 0.394 | 0.193 | 19.13 | 21.52 | 0.8746 | 0.8671 | 30.14 | 14.94 |
| 2 | Spatial/Ghosting + Edge/Structural + Local Contrast + Colour/Luminance | 4 | 0.557 | 0.521 | 0.846 | 0.319 | 0.293 | 17.91 | 20.62 | 0.8719 | 0.8693 | 31.80 | 13.13 |
| 3 | Spatial/Ghosting + Edge/Structural + Local Contrast | 3 | 0.553 | 0.509 | 0.849 | 0.313 | 0.233 | 17.91 | 20.62 | 0.8721 | 0.8692 | 31.76 | 13.12 |
| 4 | Full RSGAR (all 5 + gate + GF) | 5 | 0.551 | 0.512 | 0.838 | 0.340 | 0.323 | 18.16 | 20.83 | 0.8732 | 0.8691 | 31.68 | 13.41 |
| 5 | Spatial/Ghosting + Edge/Structural + Local Contrast + Frequency | 4 | 0.549 | 0.508 | 0.845 | 0.332 | 0.266 | 18.10 | 20.78 | 0.8732 | 0.8692 | 31.64 | 13.34 |
| 6 | All 5, no GF | 5 | 0.548 | 0.508 | 0.837 | 0.342 | 0.317 | 18.19 | 20.86 | 0.8733 | 0.8692 | 31.66 | 13.45 |
| 7 | Edge/Structural + Local Contrast + Frequency + Colour/Luminance | 4 | 0.548 | 0.513 | 0.836 | 0.337 | 0.329 | 18.15 | 20.83 | 0.8730 | 0.8691 | 31.71 | 13.39 |
| 8 | All 5, no gate | 5 | 0.548 | 0.507 | 0.839 | 0.337 | 0.338 | 18.18 | 20.88 | 0.8734 | 0.8690 | 31.77 | 13.43 |
| 9 | Edge/Structural + Local Contrast | 2 | 0.547 | 0.511 | 0.849 | 0.308 | 0.229 | 17.90 | 20.60 | 0.8718 | 0.8691 | 31.77 | 13.10 |
| 10 | Edge/Structural + Local Contrast + Colour/Luminance | 3 | 0.545 | 0.512 | 0.845 | 0.308 | 0.303 | 17.89 | 20.61 | 0.8716 | 0.8691 | 31.87 | 13.08 |
| 11 | All 5, no gate, no GF | 5 | 0.545 | 0.502 | 0.837 | 0.339 | 0.331 | 18.22 | 20.92 | 0.8735 | 0.8690 | 31.76 | 13.47 |
| 12 | Edge/Structural + Local Contrast + Frequency | 3 | 0.545 | 0.509 | 0.844 | 0.333 | 0.266 | 18.09 | 20.77 | 0.8729 | 0.8692 | 31.68 | 13.32 |
| 13 | Edge/Structural + Colour/Luminance | 2 | 0.506 | 0.483 | 0.822 | 0.301 | 0.362 | 17.88 | 20.59 | 0.8714 | 0.8690 | 31.86 | 13.05 |
| 14 | Edge/Structural + Frequency + Colour/Luminance | 3 | 0.505 | 0.481 | 0.818 | 0.313 | 0.386 | 17.99 | 20.70 | 0.8719 | 0.8690 | 31.78 | 13.21 |
| 15 | Spatial/Ghosting + Edge/Structural + Frequency + Colour/Luminance | 4 | 0.504 | 0.480 | 0.818 | 0.319 | 0.386 | 18.00 | 20.68 | 0.8721 | 0.8693 | 31.63 | 13.25 |
| 16 | Spatial/Ghosting + Edge/Structural + Colour/Luminance | 3 | 0.503 | 0.480 | 0.819 | 0.305 | 0.365 | 17.87 | 20.57 | 0.8714 | 0.8691 | 31.77 | 13.07 |
| 17 | Spatial/Ghosting + Edge/Structural + Frequency | 3 | 0.491 | 0.461 | 0.813 | 0.302 | 0.329 | 17.90 | 20.56 | 0.8717 | 0.8692 | 31.59 | 13.12 |
| 18 | Spatial/Ghosting + Edge/Structural | 2 | 0.484 | 0.455 | 0.807 | 0.294 | 0.298 | 17.85 | 20.53 | 0.8715 | 0.8692 | 31.68 | 13.05 |
| 19 | Spatial/Ghosting + Local Contrast + Frequency + Colour/Luminance | 4 | 0.479 | 0.463 | 0.817 | 0.291 | 0.417 | 17.92 | 20.62 | 0.8710 | 0.8689 | 31.68 | 13.11 |
| 20 | Local Contrast + Frequency + Colour/Luminance | 3 | 0.470 | 0.466 | 0.805 | 0.293 | 0.431 | 17.92 | 20.62 | 0.8710 | 0.8688 | 31.70 | 13.10 |
| 21 | Edge/Structural + Frequency | 2 | 0.463 | 0.433 | 0.795 | 0.287 | 0.371 | 17.77 | 20.50 | 0.8708 | 0.8688 | 31.90 | 12.91 |
| 22 | Edge/Structural | 1 | 0.463 | 0.433 | 0.795 | 0.278 | 0.346 | 17.73 | 20.46 | 0.8706 | 0.8688 | 31.92 | 12.87 |
| 23 | Spatial/Ghosting + Local Contrast + Colour/Luminance | 3 | 0.460 | 0.450 | 0.813 | 0.273 | 0.372 | 17.83 | 20.56 | 0.8708 | 0.8689 | 31.92 | 13.01 |
| 24 | Spatial/Ghosting + Local Contrast + Frequency | 3 | 0.458 | 0.439 | 0.810 | 0.283 | 0.384 | 17.93 | 20.61 | 0.8713 | 0.8689 | 31.70 | 13.13 |
| 25 | Spatial/Ghosting + Local Contrast | 2 | 0.454 | 0.432 | 0.808 | 0.274 | 0.317 | 17.86 | 20.56 | 0.8711 | 0.8690 | 31.86 | 13.03 |
| 26 | Local Contrast + Colour/Luminance | 2 | 0.449 | 0.455 | 0.798 | 0.268 | 0.381 | 17.80 | 20.53 | 0.8706 | 0.8688 | 31.98 | 12.95 |
| 27 | Local Contrast + Frequency | 2 | 0.438 | 0.434 | 0.790 | 0.276 | 0.397 | 17.90 | 20.58 | 0.8710 | 0.8688 | 31.69 | 13.09 |
| 28 | Frequency + Colour/Luminance | 2 | 0.435 | 0.439 | 0.781 | 0.271 | 0.448 | 17.82 | 20.55 | 0.8708 | 0.8687 | 31.86 | 12.97 |
| 29 | Spatial/Ghosting + Frequency + Colour/Luminance | 3 | 0.431 | 0.429 | 0.787 | 0.267 | 0.440 | 17.83 | 20.53 | 0.8708 | 0.8688 | 31.71 | 12.99 |
| 30 | Local Contrast | 1 | 0.429 | 0.433 | 0.790 | 0.260 | 0.331 | 17.80 | 20.52 | 0.8707 | 0.8689 | 31.90 | 12.97 |
| 31 | All 5, entropy fusion (unsup.) | 5 | 0.411 | 0.365 | 0.785 | 0.267 | 0.380 | 17.96 | 20.54 | 0.8711 | 0.8692 | 31.32 | 13.22 |
| 32 | Spatial/Ghosting + Frequency | 2 | 0.408 | 0.387 | 0.771 | 0.264 | 0.400 | 17.82 | 20.50 | 0.8708 | 0.8689 | 31.70 | 13.00 |
| 33 | Edge/Structural only (unsup. map) | 1 | 0.382 | 0.331 | 0.738 | 0.307 | 0.348 | 18.27 | 20.80 | 0.8721 | 0.8683 | 31.31 | 13.56 |
| 34 | Spatial/Ghosting + Colour/Luminance | 2 | 0.363 | 0.369 | 0.749 | 0.245 | 0.454 | 17.73 | 20.45 | 0.8704 | 0.8688 | 31.90 | 12.86 |
| 35 | Frequency | 1 | 0.360 | 0.345 | 0.736 | 0.243 | 0.564 | 17.67 | 20.41 | 0.8702 | 0.8688 | 31.95 | 12.80 |
| 36 | Colour/Luminance | 1 | 0.355 | 0.366 | 0.723 | 0.245 | 0.482 | 17.70 | 20.44 | 0.8703 | 0.8688 | 31.99 | 12.83 |
| 37 | Spatial/Ghosting | 1 | 0.335 | 0.321 | 0.730 | 0.239 | 0.380 | 17.70 | 20.44 | 0.8704 | 0.8689 | 31.96 | 12.83 |
| 38 | Frequency only (unsup. map) | 1 | 0.317 | 0.282 | 0.717 | 0.274 | 0.317 | 17.92 | 20.42 | 0.8703 | 0.8685 | 31.11 | 13.25 |
| 39 | Spatial/Ghosting only (unsup. map) | 1 | 0.283 | 0.255 | 0.724 | 0.259 | 0.400 | 18.40 | 20.76 | 0.8709 | 0.8670 | 30.46 | 13.71 |
| 40 | Local Contrast only (unsup. map) | 1 | 0.280 | 0.302 | 0.732 | 0.240 | 0.390 | 18.02 | 20.40 | 0.8676 | 0.8693 | 30.06 | 13.34 |
| 41 | Colour/Luminance only (unsup. map) | 1 | 0.275 | 0.270 | 0.696 | 0.236 | 0.510 | 17.89 | 20.57 | 0.8692 | 0.8686 | 31.78 | 13.06 |
| – | Input (unchanged) | – | – | – | – | – | – | 17.65 | 20.39 | 0.8697 | 0.8681 | 31.96 | 12.77 |

| Step / family | Families | PLCC | PSNR | LOO ΔPLCC | LOO ΔPSNR |
|---|---|---|---|---|---|
| +Edge/Structural | Edge/Structural | 0.463 | 20.46 | 0.072 | 0.219 |
| +Local Contrast | Edge/Structural, Local Contrast | 0.547 | 20.60 | 0.046 | 0.151 |
| +Spatial/Ghosting | Edge/Structural, Local Contrast, Spatial/Ghosting | 0.553 | 20.62 | 0.003 | 0.000 |
| +Colour/Luminance | Edge/Structural, Local Contrast, Spatial/Ghosting, Colour/Luminance | 0.557 | 20.62 | 0.002 | 0.052 |
| +Frequency | Edge/Structural, Local Contrast, Spatial/Ghosting, Colour/Luminance, Frequency | 0.551 | 20.83 | -0.006 | 0.215 |
| Input (unchanged) | – | – | 20.39 | – | – |

## 5. RQ4 – Generalisation across glass and lighting conditions

**Primary result (masked PSNR).** RSGAR minus the unchanged input ranges from +0.98 dB (glass_single) to +2.36 dB (glass_double) over the 8 conditions; RSGAR is below the input-unchanged row in none of them.

**Family H (confirmatory; RSGAR vs input, uniform classical and constant S in every condition, masked PSNR; 24 test(s) corrected together, 24 planned).** 10 of 24 tests are significant at α = 0.05 after the Holm correction within the family (8–18 sources per test): RSGAR vs Input [glass_double] / masked PSNR: Δ +2.36 dB (95% CI [1.59, 3.02]; 17 of 18 sources favour RSGAR; exact sign-flip p = 0.0001, Holm-corrected p = 0.0023); RSGAR vs Uniform (classical) [glass_double] / masked PSNR: Δ +2.38 dB (95% CI [1.58, 3.08]; 17 of 18 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0019); RSGAR vs Input [lighting_daylight] / masked PSNR: Δ +1.82 dB (95% CI [1.17, 2.47]; 16 of 18 sources favour RSGAR; exact sign-flip p = 0.0001, Holm-corrected p = 0.0025); RSGAR vs Uniform (classical) [lighting_daylight] / masked PSNR: Δ +2.43 dB (95% CI [1.64, 3.18]; 17 of 18 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0005); RSGAR vs Input [lighting_lowlight] / masked PSNR: Δ +1.37 dB (95% CI [1.10, 1.64]; 16 of 16 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0007); RSGAR vs Uniform (classical) [lighting_lowlight] / masked PSNR: Δ +1.69 dB (95% CI [1.43, 1.95]; 16 of 16 sources favour RSGAR; exact sign-flip p = <1e-4, Holm-corrected p = 0.0007); RSGAR vs Uniform (classical) [reflection_diffuse] / masked PSNR: Δ +2.02 dB (95% CI [1.21, 2.57]; 16 of 17 sources favour RSGAR; exact sign-flip p = 0.0019, Holm-corrected p = 0.0291); RSGAR vs Input [texture_textured] / masked PSNR: Δ +2.03 dB (95% CI [1.67, 2.49]; 13 of 13 sources favour RSGAR; exact sign-flip p = 0.0002, Holm-corrected p = 0.0044); RSGAR vs Uniform (classical) [texture_textured] / masked PSNR: Δ +2.34 dB (95% CI [2.01, 2.75]; 13 of 13 sources favour RSGAR; exact sign-flip p = 0.0002, Holm-corrected p = 0.0044); RSGAR vs Uniform (RSGAR ops, const. S) [texture_textured] / masked PSNR: Δ +1.15 dB (95% CI [0.84, 1.58]; 11 of 13 sources favour RSGAR; exact sign-flip p = 0.0012, Holm-corrected p = 0.0195).

**Family I (secondary; Mann-Whitney contrasts between the two levels of a factor on the masked-PSNR gain and on PLCC; unpaired, image level; 8 test(s) corrected together, 8 planned).** 1 of 8 tests are significant at α = 0.05 after the Holm correction within the family: lighting / PLCC (p = 0.0313).

| Condition | Input (unchanged) | Uniform | Const. S | RSGAR | Oracle (upper bound) | images with mask | sources | Δ vs input (Holm p) | Δ vs uniform (Holm p) | Δ vs const. S (Holm p) |
|---|---|---|---|---|---|---|---|---|---|---|
| glass_double | 15.31 | 15.29 | 16.34 | 17.67 | 19.10 | 48 | 18 | 2.36 (p = 0.0023) | 2.38 (p = 0.0019) | 1.33 (p = 0.1972) |
| glass_single | 18.92 | 18.55 | 19.78 | 19.89 | 22.31 | 48 | 18 | 0.98 (p = 0.2519) | 1.34 (p = 0.1647) | 0.11 (p = 1.0000) |
| lighting_daylight | 18.24 | 17.63 | 19.09 | 20.06 | 22.44 | 48 | 18 | 1.82 (p = 0.0025) | 2.43 (p = 0.0005) | 0.97 (p = 0.2344) |
| lighting_lowlight | 18.18 | 17.87 | 19.04 | 19.56 | 20.76 | 48 | 16 | 1.37 (p = 0.0007) | 1.69 (p = 0.0007) | 0.52 (p = 0.2344) |
| reflection_diffuse | 16.74 | 16.23 | 17.60 | 18.25 | 20.27 | 48 | 17 | 1.51 (p = 0.2344) | 2.02 (p = 0.0291) | 0.65 (p = 1.0000) |
| reflection_specular | 17.93 | 18.37 | 18.91 | 19.61 | 21.79 | 48 | 17 | 1.67 (p = 0.1647) | 1.24 (p = 0.2654) | 0.69 (p = 1.0000) |
| texture_smooth | 17.50 | 18.36 | 18.98 | 18.69 | 20.90 | 48 | 8 | 1.19 (p = 0.1875) | 0.33 (p = 0.2344) | -0.28 (p = 0.3125) |
| texture_textured | 16.97 | 16.66 | 17.84 | 19.00 | 20.19 | 48 | 13 | 2.03 (p = 0.0044) | 2.34 (p = 0.0044) | 1.15 (p = 0.0195) |

| Factor | Quantity | Levels | means | p (Mann–Whitney) | p (Holm, family) |
|---|---|---|---|---|---|
| glass | masked PSNR gain over the input | glass_double vs glass_single | 2.365 / 0.975 | 0.0174 | 0.1219 |
| glass | PLCC | glass_double vs glass_single | 0.668 / 0.533 | 0.0312 | 0.1869 |
| lighting | masked PSNR gain over the input | lighting_daylight vs lighting_lowlight | 1.818 / 1.375 | 0.8289 | 1.0000 |
| lighting | PLCC | lighting_daylight vs lighting_lowlight | 0.436 / 0.624 | 0.0039 | 0.0313 |
| reflection | masked PSNR gain over the input | reflection_diffuse vs reflection_specular | 1.511 / 1.673 | 0.7835 | 1.0000 |
| reflection | PLCC | reflection_diffuse vs reflection_specular | 0.521 / 0.593 | 0.1889 | 0.9446 |
| texture | masked PSNR gain over the input | texture_smooth vs texture_textured | 1.190 / 2.026 | 0.9562 | 1.0000 |
| texture | PLCC | texture_smooth vs texture_textured | 0.708 / 0.706 | 0.9296 | 1.0000 |

Secondary (global PSNR, image-level Wilcoxon tests without correction, as in earlier versions):

* **glass_double**: RSGAR 19.88 dB vs uniform 17.31 dB (Δ +2.57, p = <1e-4), constant-S control 18.39 dB (Δ +1.49, p = <1e-4) and input 17.75 dB (Δ +2.12, p = <1e-4); severity PLCC 0.668.
* **glass_single**: RSGAR 22.63 dB vs uniform 20.64 dB (Δ +1.99, p = <1e-4), constant-S control 22.27 dB (Δ +0.36, p = 0.0400) and input 22.09 dB (Δ +0.54, p = 0.0016); severity PLCC 0.533.
* **lighting_daylight**: RSGAR 22.50 dB vs uniform 19.68 dB (Δ +2.82, p = <1e-4), constant-S control 21.37 dB (Δ +1.12, p = 0.0039) and input 21.36 dB (Δ +1.14, p = 0.0002); severity PLCC 0.436.
* **lighting_lowlight**: RSGAR 21.09 dB vs uniform 19.25 dB (Δ +1.84, p = <1e-4), constant-S control 20.51 dB (Δ +0.58, p = <1e-4) and input 19.79 dB (Δ +1.30, p = <1e-4); severity PLCC 0.624.
* **reflection_diffuse**: RSGAR 19.46 dB vs uniform 17.45 dB (Δ +2.01, p = <1e-4), constant-S control 18.88 dB (Δ +0.58, p = 0.0048) and input 18.17 dB (Δ +1.29, p = <1e-4); severity PLCC 0.521.
* **reflection_specular**: RSGAR 25.18 dB vs uniform 22.47 dB (Δ +2.71, p = <1e-4), constant-S control 24.28 dB (Δ +0.90, p = 0.0203) and input 23.98 dB (Δ +1.20, p = 0.0005); severity PLCC 0.593.
* **texture_smooth**: RSGAR 21.13 dB vs uniform 20.06 dB (Δ +1.07, p = 0.0166), constant-S control 20.73 dB (Δ +0.40, p = 0.1567) and input 20.16 dB (Δ +0.97, p = 0.0192); severity PLCC 0.708.
* **texture_textured**: RSGAR 21.76 dB vs uniform 18.85 dB (Δ +2.91, p = <1e-4), constant-S control 20.42 dB (Δ +1.34, p = <1e-4) and input 19.79 dB (Δ +1.97, p = <1e-4); severity PLCC 0.706.

**Summary.** RSGAR is significantly better (uncorrected Wilcoxon p < 0.05) than the classical uniform baseline in 8/8 conditions, than the input in 8/8 and than the constant-S control in 7/8. 1 of the 4 factor contrasts of the PSNR gain below are significant at 0.05 (48+ images per level).

* Factor *glass*: PSNR gain +2.12 vs +0.54 dB (Mann–Whitney p = 0.0282); PLCC 0.668 vs 0.533 (p = 0.0312).
* Factor *lighting*: PSNR gain +1.14 vs +1.30 dB (Mann–Whitney p = 0.5651); PLCC 0.436 vs 0.624 (p = 0.0039).
* Factor *reflection*: PSNR gain +1.29 vs +1.20 dB (Mann–Whitney p = 0.4750); PLCC 0.521 vs 0.593 (p = 0.1889).
* Factor *texture*: PSNR gain +0.97 vs +1.97 dB (Mann–Whitney p = 0.6157); PLCC 0.708 vs 0.706 (p = 0.9296).

| Condition | Input | Uniform | Const. S | RSGAR | Oracle | ΔPSNR low | PLCC | p vs uniform | p vs input |
|---|---|---|---|---|---|---|---|---|---|
| glass_double | 17.75 | 17.31 | 18.39 | 19.88 | 21.51 | -1.68 | 0.668 | <1e-4 | <1e-4 |
| glass_single | 22.09 | 20.64 | 22.27 | 22.63 | 25.44 | -2.90 | 0.533 | <1e-4 | 0.0016 |
| lighting_daylight | 21.36 | 19.68 | 21.37 | 22.50 | 25.53 | -2.81 | 0.436 | <1e-4 | 0.0002 |
| lighting_lowlight | 19.79 | 19.25 | 20.51 | 21.09 | 22.34 | -0.31 | 0.624 | <1e-4 | <1e-4 |
| reflection_diffuse | 18.17 | 17.45 | 18.88 | 19.46 | 21.69 | -2.97 | 0.521 | <1e-4 | <1e-4 |
| reflection_specular | 23.98 | 22.47 | 24.28 | 25.18 | 27.79 | -2.72 | 0.593 | <1e-4 | 0.0005 |
| texture_smooth | 20.16 | 20.06 | 20.73 | 21.13 | 23.50 | -3.63 | 0.708 | 0.0166 | 0.0192 |
| texture_textured | 19.79 | 18.85 | 20.42 | 21.76 | 22.99 | -0.27 | 0.706 | <1e-4 | <1e-4 |

| Factor | Levels | mean gain (dB) | p (gain) | mean PLCC | p (PLCC) |
|---|---|---|---|---|---|
| glass | glass_double vs glass_single | 2.12 / 0.54 | 0.0282 | 0.668 / 0.533 | 0.0312 |
| lighting | lighting_daylight vs lighting_lowlight | 1.14 / 1.30 | 0.5651 | 0.436 / 0.624 | 0.0039 |
| reflection | reflection_diffuse vs reflection_specular | 1.29 / 1.20 | 0.4750 | 0.521 / 0.593 | 0.1889 |
| texture | texture_smooth vs texture_textured | 0.97 / 1.97 | 0.6157 | 0.708 / 0.706 | 0.9296 |

## 6. Identity preservation on reflection-free images

With S ≡ 0 the RSGAR operators return the input to within 45.3 dB PSNR (minimum) and EPI ≥ 0.9976, i.e. the adaptive design is identity-preserving by construction. End-to-end with the *estimated* severity, the median PSNR is 88.52 dB and 88% of clean images exceed 42 dB (minimum 28.37 dB); the uniform baseline reaches a median of 29.46 dB (0% > 42 dB).

| Method | median PSNR | min PSNR | mean EPI | min EPI | % PSNR > 42 dB |
|---|---|---|---|---|---|
| RSGAR (estimated S) | 88.52 | 28.37 | 0.9996 | 0.9976 | 88 |
| RSGAR operators with S ≡ 0 | 89.92 | 45.27 | 0.9997 | 0.9976 | 100 |
| Uniform classical λ_med | 29.46 | 22.17 | 0.9867 | 0.9584 | 0 |
| Input (unchanged) | 100.00 | 100.00 | 1.0000 | 1.0000 | 100 |

False positives on the clean split: on average 4.7% of the pixels of a reflection-free image get an estimated severity above 0.17 and 1.5% reach the High regime; 1.8% of the pixels are processed.

**Hard negatives (`test_negatives`, 120 reflection-free images from 18 source photographs; kinds: blur_matched (24), bokeh (24), glare (24), haze (24), haze_matched (24)).** RSGAR's output against the input: median PSNR 62.15 dB, minimum 13.16 dB, 63% of the images above 42 dB (clean split: median 88.52 dB, 88% above 42 dB). On average 17.7% of the pixels get an estimated severity above 0.17 and 7.3% reach the High regime; 8.9% of the pixels are processed.

By kind, the false-positive pixel share is highest for `glare` (38.1%) and lowest for `haze` (0.5%).

Inside the degraded area (bokeh, haze, glare or blur) the false-positive pixel share is 29.1%, elsewhere 15.1% (each a mean over the images in which that area has at least 16 pixels).

| Split / kind | n | median PSNR vs input | min PSNR vs input | % PSNR > 42 dB | mean S | false-positive pixel share | High-regime pixel share | share of pixels processed | FP share inside degraded area | FP share elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| clean split (all) | 24 | 88.52 | 28.37 | 88 | 0.026 | 4.7% | 1.5% | 1.8% | – | – |
| test_negatives (all) | 120 | 62.15 | 13.16 | 63 | 0.106 | 17.7% | 7.3% | 8.9% | 29.1% | 15.1% |
| test_negatives: blur_matched | 24 | 62.15 | 13.16 | 62 | 0.105 | 16.5% | 8.1% | 9.6% | 20.4% | 11.7% |
| test_negatives: bokeh | 24 | 56.57 | 22.34 | 71 | 0.105 | 19.7% | 6.0% | 7.8% | 21.3% | 11.5% |
| test_negatives: glare | 24 | 27.06 | 13.28 | 17 | 0.237 | 38.1% | 17.6% | 21.1% | 77.3% | 29.0% |
| test_negatives: haze | 24 | 93.48 | 82.68 | 100 | 0.002 | 0.5% | 0.0% | 0.0% | 0.5% | – |
| test_negatives: haze_matched | 24 | 55.81 | 24.16 | 67 | 0.079 | 13.9% | 4.7% | 6.0% | 25.9% | 7.8% |

## 7. Operating-point selection (calibration split)

Rule: *max mean global PSNR subject to, in every one of 3 source-grouped folds of the calibration split (worst fold), a mean low-severity PSNR loss <= 1 dB and a share of images losing more than 1 dB in low-severity regions <= 0.1; if no setting qualifies, the setting with the smallest summed relative excess over the two limits*. Selected: severity floor 0.4, veil DCP power 2.0, high-severity operator `li_brown` with Li & Brown medium-regime mix 0 (mean PSNR 22.87 dB, pooled low-severity loss 0.78 dB on 60 calibration images).

The 60 calibration images come from 50 sources and were split into 3 source-grouped folds of 20, 20, 20 images. Low-severity loss of the selected setting per fold: -0.02 dB, 1.42 dB, 0.93 dB (worst fold 1.42 dB, limit 1 dB).

Tail share of the selected setting (share of a fold's images that lose more than 1 dB in low-severity regions) per fold: 5%, 20%, 20% (worst fold 20%, limit `max_tail_share` = 10%).

No setting satisfies both limits in every fold, so the least-violating setting (smallest summed relative excess over the two limits) was taken as a fallback: its worst-fold loss is 1.42 dB (limit 1 dB) and its worst-fold tail share 20% (limit 10%).

High-severity operator: the search covered `li_brown`, `native` and `yang`; `li_brown` was selected.

The earlier pooled-mean rule would have selected severity floor 0.2, DCP power 2.0, high-severity operator `yang` (mean PSNR 23.46 dB, pooled loss 0.94 dB), whose worst-fold loss is 1.40 dB and worst-fold tail share 30%.

| severity_floor | dcp_power | high operator | medium mix | PSNR | PSNR low | PSNR high | masked PSNR | low loss vs input | loss fold 1 | loss fold 2 | loss fold 3 | worst fold | tail fold 1 | tail fold 2 | tail fold 3 | worst tail | admissible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 1.0 | native | – | 23.33 | 32.10 | 15.95 | 20.16 | 1.63 | 1.00 | 2.65 | 1.25 | 2.65 | 20% | 50% | 25% | 50% | no |
| 0.0 | 2.0 | native | – | 23.24 | 32.27 | 15.80 | 20.04 | 1.47 | 0.87 | 2.28 | 1.26 | 2.28 | 20% | 40% | 25% | 40% | no |
| 0.1 | 1.0 | native | – | 23.27 | 32.24 | 15.84 | 20.07 | 1.50 | 0.88 | 2.36 | 1.25 | 2.36 | 20% | 40% | 25% | 40% | no |
| 0.1 | 2.0 | native | – | 23.19 | 32.39 | 15.70 | 19.96 | 1.35 | 0.77 | 2.03 | 1.26 | 2.03 | 15% | 35% | 25% | 35% | no |
| 0.2 | 1.0 | native | – | 23.21 | 32.39 | 15.73 | 19.99 | 1.35 | 0.76 | 2.04 | 1.25 | 2.04 | 15% | 35% | 25% | 35% | no |
| 0.2 | 2.0 | native | – | 23.13 | 32.51 | 15.61 | 19.89 | 1.23 | 0.67 | 1.77 | 1.25 | 1.77 | 15% | 35% | 25% | 35% | no |
| 0.3 | 1.0 | native | – | 23.14 | 32.53 | 15.63 | 19.91 | 1.21 | 0.64 | 1.75 | 1.25 | 1.75 | 15% | 30% | 25% | 30% | no |
| 0.3 | 2.0 | native | – | 23.07 | 32.61 | 15.52 | 19.83 | 1.12 | 0.58 | 1.55 | 1.24 | 1.55 | 15% | 30% | 25% | 30% | no |
| 0.4 | 1.0 | native | – | 23.08 | 32.65 | 15.53 | 19.83 | 1.09 | 0.55 | 1.49 | 1.23 | 1.49 | 15% | 30% | 25% | 30% | no |
| 0.4 | 2.0 | native | – | 23.01 | 32.70 | 15.44 | 19.76 | 1.04 | 0.53 | 1.37 | 1.21 | 1.37 | 10% | 30% | 25% | 30% | no |
| 0.0 | 1.0 | li_brown | 0 | 23.06 | 32.16 | 15.77 | 19.96 | 1.58 | 0.65 | 2.81 | 1.28 | 2.81 | 20% | 40% | 20% | 40% | no |
| 0.0 | 2.0 | li_brown | 0 | 23.05 | 32.27 | 15.71 | 19.92 | 1.47 | 0.56 | 2.59 | 1.25 | 2.59 | 20% | 40% | 20% | 40% | no |
| 0.1 | 1.0 | li_brown | 0 | 23.04 | 32.39 | 15.66 | 19.88 | 1.35 | 0.45 | 2.45 | 1.15 | 2.45 | 20% | 40% | 20% | 40% | no |
| 0.1 | 2.0 | li_brown | 0 | 23.03 | 32.50 | 15.61 | 19.85 | 1.24 | 0.36 | 2.24 | 1.13 | 2.24 | 15% | 35% | 20% | 35% | no |
| 0.2 | 1.0 | li_brown | 0 | 23.00 | 32.61 | 15.55 | 19.80 | 1.13 | 0.25 | 2.08 | 1.05 | 2.08 | 15% | 35% | 20% | 35% | no |
| 0.2 | 2.0 | li_brown | 0 | 22.99 | 32.71 | 15.51 | 19.77 | 1.03 | 0.15 | 1.90 | 1.04 | 1.90 | 15% | 30% | 20% | 30% | no |
| 0.3 | 1.0 | li_brown | 0 | 22.95 | 32.79 | 15.45 | 19.73 | 0.95 | 0.09 | 1.75 | 0.99 | 1.75 | 15% | 25% | 20% | 25% | no |
| 0.3 | 2.0 | li_brown | 0 | 22.93 | 32.86 | 15.41 | 19.70 | 0.87 | 0.02 | 1.62 | 0.99 | 1.62 | 15% | 25% | 20% | 25% | no |
| 0.4 | 1.0 | li_brown | 0 | 22.89 | 32.92 | 15.34 | 19.66 | 0.82 | 0.01 | 1.50 | 0.94 | 1.50 | 10% | 20% | 20% | 20% | no |
| 0.4 | 2.0 | li_brown | 0 | 22.87 | 32.96 | 15.31 | 19.63 | 0.78 | -0.02 | 1.42 | 0.93 | 1.42 | 5% | 20% | 20% | 20% | no |
| 0.0 | 1.0 | li_brown | 0.5 | 23.14 | 31.60 | 16.13 | 20.18 | 2.13 | 1.17 | 3.66 | 1.57 | 3.66 | 20% | 55% | 35% | 55% | no |
| 0.0 | 2.0 | li_brown | 0.5 | 23.16 | 31.69 | 16.11 | 20.18 | 2.04 | 1.09 | 3.52 | 1.52 | 3.52 | 20% | 50% | 35% | 50% | no |
| 0.1 | 1.0 | li_brown | 0.5 | 23.13 | 31.89 | 15.99 | 20.11 | 1.85 | 0.94 | 3.21 | 1.39 | 3.21 | 20% | 50% | 30% | 50% | no |
| 0.1 | 2.0 | li_brown | 0.5 | 23.14 | 31.96 | 15.97 | 20.11 | 1.77 | 0.88 | 3.09 | 1.36 | 3.09 | 20% | 50% | 25% | 50% | no |
| 0.2 | 1.0 | li_brown | 0.5 | 23.10 | 32.17 | 15.84 | 20.01 | 1.57 | 0.75 | 2.73 | 1.24 | 2.73 | 20% | 40% | 20% | 40% | no |
| 0.2 | 2.0 | li_brown | 0.5 | 23.11 | 32.23 | 15.82 | 20.01 | 1.51 | 0.69 | 2.63 | 1.21 | 2.63 | 20% | 40% | 20% | 40% | no |
| 0.3 | 1.0 | li_brown | 0.5 | 23.06 | 32.41 | 15.69 | 19.91 | 1.32 | 0.56 | 2.29 | 1.12 | 2.29 | 20% | 35% | 20% | 35% | no |
| 0.3 | 2.0 | li_brown | 0.5 | 23.06 | 32.46 | 15.67 | 19.90 | 1.27 | 0.52 | 2.21 | 1.10 | 2.21 | 20% | 35% | 20% | 35% | no |
| 0.4 | 1.0 | li_brown | 0.5 | 23.01 | 32.66 | 15.54 | 19.81 | 1.08 | 0.30 | 1.92 | 1.02 | 1.92 | 15% | 35% | 20% | 35% | no |
| 0.4 | 2.0 | li_brown | 0.5 | 23.00 | 32.69 | 15.53 | 19.80 | 1.05 | 0.27 | 1.87 | 1.01 | 1.87 | 15% | 30% | 20% | 30% | no |
| 0.0 | 1.0 | li_brown | 1 | 22.85 | 30.47 | 16.16 | 19.98 | 3.27 | 2.18 | 5.08 | 2.54 | 5.08 | 30% | 55% | 40% | 55% | no |
| 0.0 | 2.0 | li_brown | 1 | 22.85 | 30.47 | 16.16 | 19.98 | 3.27 | 2.18 | 5.08 | 2.54 | 5.08 | 30% | 55% | 40% | 55% | no |
| 0.1 | 1.0 | li_brown | 1 | 22.93 | 30.96 | 16.08 | 20.01 | 2.78 | 1.79 | 4.41 | 2.12 | 4.41 | 20% | 55% | 35% | 55% | no |
| 0.1 | 2.0 | li_brown | 1 | 22.93 | 30.96 | 16.08 | 20.01 | 2.78 | 1.79 | 4.41 | 2.12 | 4.41 | 20% | 55% | 35% | 55% | no |
| 0.2 | 1.0 | li_brown | 1 | 22.98 | 31.42 | 15.98 | 20.01 | 2.32 | 1.47 | 3.68 | 1.80 | 3.68 | 20% | 50% | 35% | 50% | no |
| 0.2 | 2.0 | li_brown | 1 | 22.98 | 31.42 | 15.98 | 20.01 | 2.32 | 1.47 | 3.68 | 1.80 | 3.68 | 20% | 50% | 35% | 50% | no |
| 0.3 | 1.0 | li_brown | 1 | 23.01 | 31.82 | 15.85 | 19.97 | 1.92 | 1.13 | 3.07 | 1.55 | 3.07 | 20% | 50% | 35% | 50% | no |
| 0.3 | 2.0 | li_brown | 1 | 23.01 | 31.82 | 15.85 | 19.97 | 1.92 | 1.13 | 3.07 | 1.55 | 3.07 | 20% | 50% | 35% | 50% | no |
| 0.4 | 1.0 | li_brown | 1 | 23.02 | 32.22 | 15.70 | 19.89 | 1.52 | 0.65 | 2.54 | 1.36 | 2.54 | 20% | 40% | 30% | 40% | no |
| 0.4 | 2.0 | li_brown | 1 | 23.02 | 32.22 | 15.70 | 19.89 | 1.52 | 0.65 | 2.54 | 1.36 | 2.54 | 20% | 40% | 30% | 40% | no |
| 0.0 | 1.0 | yang | – | 23.74 | 32.43 | 16.37 | 20.56 | 1.31 | 0.74 | 2.26 | 0.92 | 2.26 | 15% | 45% | 25% | 45% | no |
| 0.0 | 2.0 | yang | – | 23.64 | 32.58 | 16.21 | 20.43 | 1.15 | 0.65 | 1.89 | 0.92 | 1.89 | 10% | 40% | 25% | 40% | no |
| 0.1 | 1.0 | yang | – | 23.65 | 32.55 | 16.22 | 20.44 | 1.18 | 0.65 | 1.97 | 0.93 | 1.97 | 10% | 40% | 25% | 40% | no |
| 0.1 | 2.0 | yang | – | 23.55 | 32.69 | 16.08 | 20.32 | 1.05 | 0.57 | 1.65 | 0.93 | 1.65 | 10% | 35% | 25% | 35% | no |
| 0.2 | 1.0 | yang | – | 23.55 | 32.68 | 16.08 | 20.32 | 1.05 | 0.55 | 1.67 | 0.93 | 1.67 | 10% | 35% | 25% | 35% | no |
| 0.2 | 2.0 | yang | – | 23.46 | 32.80 | 15.95 | 20.22 | 0.94 | 0.49 | 1.40 | 0.93 | 1.40 | 10% | 30% | 25% | 30% | no |
| 0.3 | 1.0 | yang | – | 23.45 | 32.81 | 15.95 | 20.21 | 0.93 | 0.47 | 1.39 | 0.94 | 1.39 | 10% | 25% | 25% | 25% | no |
| 0.3 | 2.0 | yang | – | 23.37 | 32.89 | 15.83 | 20.11 | 0.85 | 0.43 | 1.19 | 0.93 | 1.19 | 10% | 20% | 25% | 25% | no |
| 0.4 | 1.0 | yang | – | 23.35 | 32.91 | 15.81 | 20.10 | 0.83 | 0.40 | 1.16 | 0.93 | 1.16 | 10% | 15% | 25% | 25% | no |
| 0.4 | 2.0 | yang | – | 23.28 | 32.96 | 15.71 | 20.02 | 0.78 | 0.39 | 1.02 | 0.92 | 1.02 | 5% | 15% | 25% | 25% | no |
| Input (unchanged) | – | – | – | 20.94 | 33.74 | 12.86 | 17.66 | 0.00 | – | – | – | – | – | – | – | – | – |

**Data-driven simplification** (calibration split, 60 images, at the selected operating point). Variants, simplest first, with their mean PSNR: no variational track and per-pixel blending (22.507 dB); no variational track (track_mix = 0) (22.871 dB); per-pixel blending instead of the Laplacian pyramid (pyramid_levels = 1) (22.513 dB); full pipeline (22.874 dB). Rule: *first variant in simplicity order whose mean global PSNR is within 0.05 dB of the best variant and which, in every one of 3 source-grouped folds, has a mean low-severity PSNR loss <= 1 dB and a share of images losing more than 1 dB <= 0.1; if none qualifies, the reference variant 'full'*.

No variant, the full pipeline included, meets the rule, so the **full pipeline** is kept (fallback). Its mean calibration PSNR is 22.874 dB against 22.874 dB for the best variant (full pipeline), a difference of +0.000 dB (tolerance 0.05 dB); its worst-fold low-severity loss is 1.42 dB (limit 1.00 dB) and its worst-fold tail share 20% (limit 10%).

Rejected simpler variants: no variational track and per-pixel blending (mean PSNR -0.367 dB relative to the best variant, outside the tolerance; worst-fold low-severity loss 1.87 dB above the limit; worst-fold tail share 30% above the limit); no variational track (track_mix = 0) (worst-fold low-severity loss 1.41 dB above the limit; worst-fold tail share 20% above the limit); per-pixel blending instead of the Laplacian pyramid (pyramid_levels = 1) (mean PSNR -0.361 dB relative to the best variant, outside the tolerance; worst-fold low-severity loss 1.89 dB above the limit; worst-fold tail share 40% above the limit).

| Variant | PSNR | Δ best | PSNR low | PSNR high | low loss | worst-fold loss | worst-fold tail | within tolerance | meets fold rule | adopted |
|---|---|---|---|---|---|---|---|---|---|---|
| no variational track and per-pixel blending | 22.507 | -0.367 | 32.40 | 15.02 | 1.34 | 1.87 | 30% | no | no |  |
| no variational track (track_mix = 0) | 22.871 | -0.003 | 32.97 | 15.31 | 0.77 | 1.41 | 20% | yes | no |  |
| per-pixel blending instead of the Laplacian pyramid (pyramid_levels = 1) | 22.513 | -0.361 | 32.40 | 15.03 | 1.34 | 1.89 | 40% | no | no |  |
| full pipeline | 22.874 | 0.000 | 32.96 | 15.31 | 0.78 | 1.42 | 20% | yes | no | yes |
| Input (unchanged) | 20.94 | – | 33.74 | 12.86 | 0.00 | – | – | – | – | – |

## 8. Inference families of the frozen evaluation plan

The result files hold 9 families of `docs/EVALUATION_PLAN.md` (section 6); the confirmatory ones are A, C, E, F and H. The Holm correction is applied within a family and never across families; a comparator or a metric that is not part of the run was removed before the correction, and the table gives the family size that was used.

| Family | Question | Status | Test | planned size | size used | dropped | result at 0.05 |
|---|---|---|---|---|---|---|---|
| A | RQ2: does RSGAR improve the contaminated region? (masked PSNR) | confirmatory | exact sign-flip test on per-source mean differences (cluster_sign_flip_test, two-sided) | 5 | 5 | 0 | 3 of 5 significant |
| B | RQ2, secondary metrics (masked SSIM, global PSNR, global SSIM) | secondary | exact sign-flip test on per-source mean differences (cluster_sign_flip_test, two-sided) | 15 | 15 | 0 | 6 of 15 significant |
| C | RQ2: is the benefit adaptive (method by regime)? | confirmatory | exact sign-flip test on per-source mean differences (cluster_sign_flip_test, two-sided) | 3 | 3 | 0 | 2 of 3 significant |
| D | RQ2, exploratory sweep (other uniform settings, operator variants, component ablations) | exploratory | exact sign-flip test on per-source mean differences (cluster_sign_flip_test, two-sided) | all | 132 | 8 | 44 of 132 significant |
| E | RQ2: no harm in clean regions (TOST, oracle low-severity stratum) | confirmatory | two one-sided tests (tost_equivalence, cluster bootstrap over sources, statistic cluster_mean) | 2 | 2 | 0 | claim not supported |
| F | RQ3: do the components of the severity estimator matter? | confirmatory | exact sign-flip test on per-source mean differences (cluster_sign_flip_test, two-sided) | 10 | 10 | 0 | 6 of 10 significant |
| G | RQ3: fusion learner (gradient boosting vs L1-logistic) | secondary | exact sign-flip test on per-source mean differences (cluster_sign_flip_test, two-sided) | 7 | 7 | 0 | 3 of 7 significant |
| H | RQ4: robustness across conditions (masked PSNR) | confirmatory | exact sign-flip test on per-source mean differences (cluster_sign_flip_test, two-sided) | 24 | 24 | 0 | 10 of 24 significant |
| I | RQ4: factor contrasts (Mann-Whitney U, unpaired, image level) | secondary | Mann-Whitney U between the two levels of a factor (unpaired, image level) | 8 | 8 | 0 | 1 of 8 significant |

## 9. Diagnostics

Read from `/home/xeclipse/extra-2/Sem 5/DIP/Project/rsgar/results/diagnostics`: `oracle_gap.json`, `severity_target_validation.json`.

**Oracle-gap diagnostic** (`oracle_gap.json`, written by `scripts/diagnose_oracle_gap.py` on 2026-11-12T00:48:20+05:30; calibration split `data/synthetic/calib`, 40 images from 13 source photographs; config `results/tuned_config.yaml`: severity floor 0.4, DCP power 1.0, high-severity operator `native`). It is a diagnostic on the calibration split, not a test-split result.

Global PSNR: input 21.32 dB, RSGAR with the estimated map 22.68 dB, with the oracle map 26.87 dB – an oracle gap of 4.19 dB (95% CI [3.62, 4.90]); masked PSNR: 19.82 vs 24.05 dB, gap 4.22 dB (95% CI [3.66, 4.92]); high-severity stratum: gap 5.29 dB.

Share of the global-PSNR gap closed when one factor is replaced by its oracle counterpart (the shares are measured separately and need not add up to 100%): regime assignment (estimated S with oracle memberships): +0.13 dB = 3% of the gap (95% CI 2–4%); operator strength (oracle S with estimated memberships): +1.47 dB = 35% of the gap (95% CI 23–52%); calibration (per-image isotonic map of the estimate onto the oracle): +2.64 dB = 63% of the gap (95% CI 57–70%); calibration with one isotonic map for all images: +1.68 dB = 40% of the gap (95% CI 32–51%); what remains after the per-image isotonic map (ranking / spatial error): +1.55 dB = 37% of the gap (95% CI 30–43%).

Spatial precision – global PSNR lost against the unblurred oracle map when the oracle map is blurred with a Gaussian (a positive value is a loss): σ = 2 px: 0.04 dB, σ = 4 px: 0.15 dB, σ = 8 px: 0.41 dB, σ = 16 px: 0.89 dB.

| Severity input | PSNR global | PSNR low | PSNR medium | PSNR high | PSNR masked | low vs input |
|---|---|---|---|---|---|---|
| - Input unchanged | 21.32 | 35.37 | 22.91 | 14.12 | 18.45 | 0.00 |
| (a) RSGAR, estimated S | 22.68 | 35.37 | 23.36 | 15.61 | 19.82 | 0.01 |
| (b) RSGAR, oracle S | 26.87 | 36.15 | 25.63 | 20.90 | 24.05 | 0.78 |
| (c) estimated S, oracle regime memberships | 22.81 | 35.48 | 23.42 | 15.73 | 19.95 | 0.11 |
| (c') oracle S, estimated regime memberships | 24.15 | 35.55 | 23.72 | 17.29 | 21.29 | 0.18 |
| (d) isotonic recalibration of the estimate (per image) | 25.32 | 35.11 | 24.49 | 18.45 | 22.48 | -0.25 |
| (d') isotonic recalibration of the estimate (one map, all images) | 24.36 | 33.91 | 24.15 | 17.99 | 21.72 | -1.45 |
| (e, sigma=2) oracle S blurred, sigma = 2 px | 26.83 | 36.14 | 25.62 | 20.78 | 24.01 | 0.78 |
| (e, sigma=4) oracle S blurred, sigma = 4 px | 26.72 | 36.13 | 25.61 | 20.52 | 23.89 | 0.76 |
| (e, sigma=8) oracle S blurred, sigma = 8 px | 26.46 | 36.14 | 25.56 | 20.03 | 23.62 | 0.77 |
| (e, sigma=16) oracle S blurred, sigma = 16 px | 25.98 | 36.21 | 25.38 | 19.27 | 23.13 | 0.84 |

**Pair-based severity target, validation** (`severity_target_validation.json`, written by `scripts/validate_severity_target.py` on 2026-11-12T01:45:17+05:30; target `rsgar.severity_target.pair_severity_target`). A measurement of the target itself; it involves no restoration result.

On 40 SIR2 triplets (40 scenes; reference: G_sigma * ||R||_2 / sqrt(3) of the captured reflection layer (sRGB values)), the per-image correlation of the pair target with the reference is PLCC 0.710 (median 0.735) and Spearman 0.666; the legacy map reaches PLCC 0.648 and Spearman 0.552.

Per collection (pair / legacy PLCC mean): sir2_objects (14 images) 0.810 / 0.777; sir2_postcard (13 images) 0.662 / 0.593; sir2_wild (13 images) 0.652 / 0.564.

On 40 images of the synthetic calibration split the pair target and the legacy map correlate with PLCC 0.964 (median 0.978, minimum 0.838) and Spearman 0.862; mean severity 0.224 (pair) vs 0.271 (legacy), share of pixels above 0.60: 17.7% vs 19.8%.

## 10. Real photographs

Read from `/home/xeclipse/extra-2/Sem 5/DIP/Project/rsgar/results/real/summary.json` (created 2026-11-12T09:53:07, status `complete`): 494 photographs in 5 subsets (sir2_objects: 200, sir2_postcard: 199, sir2_wild: 55, real20: 20, nature: 20), config `results/tuned_config.yaml`, longer side <= 512 px, area interpolation. Protocol: docs/EVALUATION_PLAN.md, section 7 (evaluation only). Evaluation only: nothing was fitted or selected on these photographs. Masked metrics: mean over the images with a non-empty mask; the 'outside' columns are the complement of the mask (the 'no harm' quantity on real photographs).

*sir2_objects* – 200 images, 200 with a non-empty mask.

| Method | PSNR masked | SSIM masked | PSNR | SSIM | SI | NCC | LMSE | PSNR outside | SSIM outside |
|---|---|---|---|---|---|---|---|---|---|
| Input (unchanged) | 23.21 | 0.8856 | 23.70 | 0.8948 | 0.9587 | 0.9837 | 0.0035 | 39.10 | 0.9649 |
| RSGAR | 23.07 | 0.8847 | 23.51 | 0.8937 | 0.9579 | 0.9820 | 0.0036 | 37.24 | 0.9641 |
| Uniform RSGAR-ops S≡0.5 | 22.82 | 0.8832 | 23.13 | 0.8915 | 0.9550 | 0.9812 | 0.0040 | 31.24 | 0.9577 |
| Li & Brown 2014 | 18.96 | 0.7729 | 18.76 | 0.7817 | 0.9551 | 0.9734 | 0.0054 | 18.17 | 0.8091 |
| Yang 2019 | 22.48 | 0.8570 | 22.79 | 0.8639 | 0.9405 | 0.9824 | 0.0052 | 28.41 | 0.9173 |

sir2_objects: RSGAR 23.07 dB masked PSNR against 23.21 dB for the unchanged input (-0.13 dB); outside the mask 37.24 vs 39.10 dB (-1.86 dB); below the input-unchanged row on masked PSNR: RSGAR, Uniform RSGAR-ops S≡0.5, Li & Brown 2014 and Yang 2019.

*sir2_postcard* – 199 images, 199 with a non-empty mask.

| Method | PSNR masked | SSIM masked | PSNR | SSIM | SI | NCC | LMSE | PSNR outside | SSIM outside |
|---|---|---|---|---|---|---|---|---|---|
| Input (unchanged) | 20.46 | 0.8849 | 20.99 | 0.8951 | 0.9103 | 0.9284 | 0.0060 | 39.31 | 0.9705 |
| RSGAR | 19.90 | 0.8765 | 20.36 | 0.8869 | 0.9073 | 0.8859 | 0.0064 | 31.68 | 0.9622 |
| Uniform RSGAR-ops S≡0.5 | 20.86 | 0.8843 | 21.26 | 0.8937 | 0.9077 | 0.9219 | 0.0060 | 28.40 | 0.9626 |
| Li & Brown 2014 | 14.38 | 0.7908 | 14.14 | 0.7994 | 0.9144 | 0.9221 | 0.0077 | 12.63 | 0.8614 |
| Yang 2019 | 20.37 | 0.8646 | 20.87 | 0.8743 | 0.8969 | 0.9322 | 0.0064 | 32.49 | 0.9499 |

sir2_postcard: RSGAR 19.90 dB masked PSNR against 20.46 dB for the unchanged input (-0.55 dB); outside the mask 31.68 vs 39.31 dB (-7.63 dB); below the input-unchanged row on masked PSNR: RSGAR, Li & Brown 2014 and Yang 2019.

*sir2_wild* – 55 images, 55 with a non-empty mask.

| Method | PSNR masked | SSIM masked | PSNR | SSIM | SI | NCC | LMSE | PSNR outside | SSIM outside |
|---|---|---|---|---|---|---|---|---|---|
| Input (unchanged) | 24.04 | 0.8747 | 26.08 | 0.9045 | 0.9443 | 0.9242 | 0.0051 | 39.51 | 0.9606 |
| RSGAR | 24.02 | 0.8747 | 26.01 | 0.9045 | 0.9443 | 0.9239 | 0.0051 | 39.09 | 0.9605 |
| Uniform RSGAR-ops S≡0.5 | 23.33 | 0.8733 | 24.65 | 0.9019 | 0.9403 | 0.9190 | 0.0055 | 31.86 | 0.9550 |
| Li & Brown 2014 | 18.92 | 0.7638 | 18.71 | 0.7587 | 0.9404 | 0.8970 | 0.0136 | 19.20 | 0.7535 |
| Yang 2019 | 23.16 | 0.8558 | 24.48 | 0.8777 | 0.9309 | 0.9192 | 0.0066 | 30.67 | 0.9183 |

sir2_wild: RSGAR 24.02 dB masked PSNR against 24.04 dB for the unchanged input (-0.02 dB); outside the mask 39.09 vs 39.51 dB (-0.42 dB); below the input-unchanged row on masked PSNR: RSGAR, Uniform RSGAR-ops S≡0.5, Li & Brown 2014 and Yang 2019.

*real20* – 20 images, 20 with a non-empty mask.

| Method | PSNR masked | SSIM masked | PSNR | SSIM | SI | NCC | LMSE | PSNR outside | SSIM outside |
|---|---|---|---|---|---|---|---|---|---|
| Input (unchanged) | 18.35 | 0.7378 | 19.00 | 0.7598 | 0.8825 | 0.8338 | 0.0238 | 40.16 | 0.9242 |
| RSGAR | 18.68 | 0.7389 | 19.31 | 0.7605 | 0.8818 | 0.8346 | 0.0238 | 36.11 | 0.9215 |
| Uniform RSGAR-ops S≡0.5 | 18.62 | 0.7399 | 19.23 | 0.7612 | 0.8821 | 0.8355 | 0.0239 | 34.25 | 0.9206 |
| Li & Brown 2014 | 18.33 | 0.7117 | 18.44 | 0.7169 | 0.8762 | 0.8097 | 0.0281 | 19.80 | 0.7465 |
| Yang 2019 | 17.97 | 0.7089 | 18.56 | 0.7285 | 0.8593 | 0.8280 | 0.0271 | 30.31 | 0.8590 |

real20: RSGAR 18.68 dB masked PSNR against 18.35 dB for the unchanged input (+0.33 dB); outside the mask 36.11 vs 40.16 dB (-4.05 dB); below the input-unchanged row on masked PSNR: Li & Brown 2014 and Yang 2019.

*nature* – 20 images, 20 with a non-empty mask.

| Method | PSNR masked | SSIM masked | PSNR | SSIM | SI | NCC | LMSE | PSNR outside | SSIM outside |
|---|---|---|---|---|---|---|---|---|---|
| Input (unchanged) | 19.94 | 0.7940 | 20.66 | 0.8112 | 0.8660 | 0.8720 | 0.0104 | 39.92 | 0.9004 |
| RSGAR | 19.98 | 0.7932 | 20.68 | 0.8103 | 0.8646 | 0.8726 | 0.0105 | 38.50 | 0.8997 |
| Uniform RSGAR-ops S≡0.5 | 20.11 | 0.7935 | 20.66 | 0.8096 | 0.8626 | 0.8697 | 0.0108 | 30.71 | 0.8927 |
| Li & Brown 2014 | 17.33 | 0.7199 | 17.40 | 0.7226 | 0.8576 | 0.8359 | 0.0163 | 17.59 | 0.7271 |
| Yang 2019 | 19.55 | 0.7718 | 20.17 | 0.7869 | 0.8494 | 0.8596 | 0.0126 | 29.81 | 0.8668 |

nature: RSGAR 19.98 dB masked PSNR against 19.94 dB for the unchanged input (+0.04 dB); outside the mask 38.50 vs 39.92 dB (-1.42 dB); below the input-unchanged row on masked PSNR: Li & Brown 2014 and Yang 2019.

*pooled: sir2* – 454 images, 454 with a non-empty mask.

| Method | PSNR masked | SSIM masked | PSNR | SSIM | SI | NCC | LMSE | PSNR outside | SSIM outside |
|---|---|---|---|---|---|---|---|---|---|
| Input (unchanged) | 22.10 | 0.8840 | 22.80 | 0.8961 | 0.9357 | 0.9523 | 0.0048 | 39.24 | 0.9668 |
| RSGAR | 21.80 | 0.8799 | 22.43 | 0.8920 | 0.9341 | 0.9328 | 0.0050 | 35.02 | 0.9628 |
| Uniform RSGAR-ops S≡0.5 | 22.02 | 0.8825 | 22.50 | 0.8937 | 0.9325 | 0.9477 | 0.0050 | 30.07 | 0.9595 |
| Li & Brown 2014 | 16.95 | 0.7797 | 16.73 | 0.7867 | 0.9355 | 0.9416 | 0.0074 | 15.87 | 0.8253 |
| Yang 2019 | 21.64 | 0.8602 | 22.15 | 0.8702 | 0.9202 | 0.9528 | 0.0059 | 30.47 | 0.9318 |

pooled: sir2: RSGAR 21.80 dB masked PSNR against 22.10 dB for the unchanged input (-0.30 dB); outside the mask 35.02 vs 39.24 dB (-4.21 dB); below the input-unchanged row on masked PSNR: RSGAR, Uniform RSGAR-ops S≡0.5, Li & Brown 2014 and Yang 2019.

*pooled: all* – 494 images, 494 with a non-empty mask.

| Method | PSNR masked | SSIM masked | PSNR | SSIM | SI | NCC | LMSE | PSNR outside | SSIM outside |
|---|---|---|---|---|---|---|---|---|---|
| Input (unchanged) | 21.86 | 0.8744 | 22.56 | 0.8872 | 0.9308 | 0.9442 | 0.0058 | 39.30 | 0.9624 |
| RSGAR | 21.60 | 0.8707 | 22.24 | 0.8834 | 0.9292 | 0.9264 | 0.0060 | 35.21 | 0.9586 |
| Uniform RSGAR-ops S≡0.5 | 21.81 | 0.8731 | 22.29 | 0.8850 | 0.9276 | 0.9400 | 0.0060 | 30.27 | 0.9552 |
| Li & Brown 2014 | 17.02 | 0.7745 | 16.83 | 0.7813 | 0.9299 | 0.9320 | 0.0086 | 16.10 | 0.8181 |
| Yang 2019 | 21.40 | 0.8505 | 21.93 | 0.8611 | 0.9149 | 0.9439 | 0.0070 | 30.44 | 0.9262 |

pooled: all: RSGAR 21.60 dB masked PSNR against 21.86 dB for the unchanged input (-0.26 dB); outside the mask 35.21 vs 39.30 dB (-4.10 dB); below the input-unchanged row on masked PSNR: RSGAR, Uniform RSGAR-ops S≡0.5, Li & Brown 2014 and Yang 2019.

Inference on real photographs (families J and K of the plan): absent – the summary file holds per-subset means only and no test, so no claim about real photographs is made here.

## 11. Figures

* `figures/fig1_pipeline_grid.png`
* `figures/fig7_regime_memberships.png`
* `figures/fig2a_pareto_psnr.png`
* `figures/fig2b_pareto_ssim_rsr.png`
* `figures/fig3a_rq1_severity_scatter.png`
* `figures/fig3b_rq1_strata.png`
* `figures/fig4d_rq2_masked_psnr.png`
* `figures/fig4a_rq2_regional_psnr.png`
* `figures/fig4b_rq2_regional_epi.png`
* `figures/fig4c_rq2_regional_ssim.png`
* `figures/fig5a_rq3_ablation_plcc.png`
* `figures/fig5b_rq3_ablation_psnr.png`
* `figures/fig6b_rq4_boxplots_masked.png`
* `figures/fig6_rq4_boxplots.png`
* `figures/fig8_identity_clean.png`

## 12. Limitations (computed + known)

* RQ1–RQ4 are answered on synthetic data; the generator and the features were designed by the same team, so those results are in-distribution. The real-photo numbers of Section 10 are an evaluation-only check.
* The masked metrics are undefined for an image without a reflection mask: 0 of 120 test images are left out of every masked mean and test.
* Severity estimation is the bottleneck: the estimated-S pipeline recovers 35% of the oracle's PSNR gain over the input.
* Local cues cannot separate a defocused reflection from defocused or hazy transmission content (bokeh, clouds); such clean regions are sometimes processed (see identity table, minimum PSNR).
* The classical uniform baseline (Laplacian fidelity + gradient sparsity) is not a state-of-the-art SIRR method; it is the conventional uniform-strength formulation requested for Deliverable 5. The constant-S control isolates the effect of adaptivity with identical operators.
* The published baseline (Li & Brown 2014) was implemented after the authors' released MATLAB code (`septRelSmo.m`; `rsgar/restoration/baseline_li_brown.py`). It was compared with a line-by-line NumPy transliteration of that code, not with a MATLAB run. Its gradient-threshold rule is documented in the module, and no learned SIRR method was compared.
* The test images are crops of 18 source photographs; image-level p-values overstate the evidence, and the source-level columns should be preferred.
