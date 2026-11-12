# RSGAR evaluation plan

**Date frozen: 2026-11-12.** Status: frozen before the next full run (data generation, calibration,
`scripts/run_rq_experiments.py`, real-photo evaluation, report).

This file fixes what will be measured, on which data, with which tests and which thresholds, before the
numbers exist. It implements step 2 of `reports/Making RSGAR substantially better.md`. Anything decided
after this date goes into the deviation log in section 10 with its date and reason, and results that depend
on a deviation are labelled exploratory.

## 1. What is frozen

| Item | Frozen choice |
|---|---|
| Primary metric | Masked PSNR inside the reflection mask `\|I - T\| > 5/255` |
| Co-primary metric | Masked SSIM inside the same mask |
| Reference row | An input-unchanged row in every table of restoration quality |
| Unit of analysis | The source photograph (18 in the synthetic test split), not the crop |
| Primary test | Exact sign-flip permutation test on per-source mean differences, two-sided, alpha = 0.05 |
| Equivalence margins | 0.5 dB PSNR and 0.01 SSIM (TOST, alpha = 0.05) for "does no harm in clean regions" |
| Multiplicity | Holm correction inside the families listed in section 6, and only there |
| Real photos | SIR2, Real20 and Nature test sets, evaluation only, protocol of section 7 |
| Tuning data | Calibration split only. The synthetic test split and all real photos are never used for tuning, model selection, thresholds or early looks |

## 2. Data and unit of analysis

- **Synthetic test split** (`data/synthetic/test`): 120 crops of 256 x 256 px from 18 source photographs
  (`meta.transmission_source`), none of them used for calibration. Crops of one photograph are
  pseudo-replicates, so the photograph is the unit of every confirmatory test. If the split is regenerated
  with a different number of sources, the same rules apply with that number.
- **RQ4 conditions** (`data/synthetic/rq4/*`): 8 conditions of 48 images; the unit is again the source
  photograph within a condition.
- **Clean images** (`data/synthetic/clean`): mixture = transmission. Their reflection mask is empty, so
  masked metrics are undefined there (section 3); they are analysed by the identity check of the experiment
  script (PSNR and EPI against the input) and reported descriptively.
- **Calibration split** (`data/synthetic/calib`): everything that is fitted or chosen (severity model,
  operating point, thresholds, any new estimator or operator setting) uses this split only, with folds
  grouped by source photograph. Diagnostics that use the oracle map, such as
  `scripts/diagnose_oracle_gap.py`, also run on this split only.
- **Real photographs**: section 7.

## 3. Metrics

All images are sRGB in `[0, 1]`; `I` is the mixture (input), `T` the transmission (ground truth) and `T^`
the restored image. Functions are in `src/rsgar/evaluation/metrics.py`.

### 3.1 Primary: masked PSNR and masked SSIM

Global PSNR and SSIM reward doing nothing: Gen-SIRR (Li et al., "Rectifying Latent Space for Generative
Single-Image Reflection Removal", arXiv 2512.06358) reports that on OpenRR the unprocessed input has the
highest SSIM and the second-highest PSNR of all methods. Following its Sec. 4.2, the metrics are computed
where the input actually differs from the ground truth.

- **Mask.** `M = { x : max_c |I_c(x) - T_c(x)| > 5/255 }` (`reflection_mask`). Gen-SIRR states the
  threshold and nothing else; this plan fixes the remaining details: the mask is per pixel (any colour
  channel above the threshold), strict (a difference of exactly 5 grey levels is outside), not dilated and
  not smoothed. It depends only on `I` and `T`, so every method is scored on the same pixels.
- **Masked PSNR** (`masked_psnr(restored, target, mixture, threshold=5/255)`):
  `10 log10(1 / MSE_M)` with `MSE_M` the mean squared error over the pixels of `M` and all colour channels
  (floored at 1e-10).
- **Masked SSIM** (`masked_ssim(restored, target, mixture, threshold=5/255)`): the SSIM map of the whole
  image (11 x 11 Gaussian window, sigma 1.5, mean over channels) averaged over the pixels of `M`.
- **Empty mask.** Both return NaN. Such images are left out of the mean of the masked metrics and of the
  tests on them, and the number of images with a mask is printed beside every masked mean.
- Masked PSNR is the metric on which the main claim of each research question is tested. Masked SSIM is
  reported beside it in every table and tested in the secondary family.

### 3.2 Secondary metrics

| Metric | Function | Direction | Use |
|---|---|---|---|
| PSNR, SSIM (global) | `psnr`, `ssim` | higher | Comparability with the literature |
| PSNR / SSIM in the oracle low, medium and high strata (S_GT < 0.25, 0.25 to 0.60, >= 0.60) | `regime_masks`, `regional_metrics` | higher | Where a method helps or harms; synthetic data only |
| PSNR / SSIM outside the mask (`psnr(x, T, mask=~M)`, SSIM map averaged over `~M`) | `psnr`, `ssim`, `reflection_mask` | higher | "No harm" on real photographs, where no oracle strata exist |
| Structure index, SI | `structure_index` | higher | SIR2 metric: `(2 s_xy + c) / (s_x^2 + s_y^2 + c)`, local Gaussian statistics, `c = 9e-4` |
| Normalised cross-correlation, NCC | `ncc` | higher | SIR2 metric, zero-mean, on luminance |
| Local MSE, LMSE | `lmse` | lower | SIR2 metric (Grosse et al. 2009): 20 x 20 windows, stride 10, least-squares gain per window; tables may also print sLMSE = 1 - LMSE |
| EPI, GMSD, FSIM, RSR | `epi`, `gmsd`, `fsim`, `reflection_suppression_ratio` | as documented | Structure preservation, descriptive |
| Severity-map metrics: PLCC, SROCC, RMSE, AUROC (high), mIoU, clean-pixel false-positive rate | `severity_metrics` | as documented | RQ1, descriptive with intervals |

SI, NCC and LMSE follow Wan et al., "Benchmarking Single-Image Reflection Removal Algorithms" (ICCV 2017);
they are computed on Rec.709 luminance. No-reference and learned metrics (NIQE, BRISQUE, LPIPS, DISTS) are
not part of this plan.

### 3.3 Reporting

Means over images, PSNR in dB with two decimals, SSIM / SI / NCC / LMSE with four. Every table states the
number of images and of source photographs. Oracle-severity rows are upper bounds: they are printed, never
tested against, and never called a method.

## 4. Input-unchanged row

Every table of restoration quality (synthetic test, each RQ4 condition, each real subset, each ablation
table) contains the row **Input (unchanged)**: the mixture scored against the transmission by the same code
as every method. Each method row also gives its difference to that row on the primary metric. A method that
is below the input on masked PSNR in a table is named in the text accompanying the table.

## 5. Inference

### 5.1 Primary analysis: exact sign-flip test over source photographs

For a comparison of method A against method B on a metric, the per-image differences `d = A - B` are
averaged within each source photograph and tested with
`cluster_sign_flip_test(diffs, clusters, n_monte_carlo=100000, seed=0)`
(`src/rsgar/evaluation/statistical_tests.py`):

- statistic: the mean of the per-source means;
- null distribution: all `2^n` sign patterns of the per-source means (exact for `n <= 20` sources, so exact
  for the 18 test sources: 262 144 patterns, smallest two-sided p = 7.6e-6); with more than 20 clusters,
  100 000 Monte Carlo patterns with seed 0, `p = (1 + count) / (1 + B)`;
- two-sided, alpha = 0.05 after the Holm correction of its family (section 6).

Reported with every test: the mean difference, the number of sources, the share of sources that favour A,
the cluster-bootstrap 95% interval of the mean difference (`cluster_bootstrap_ci`, 5000 resamples of
sources, seed 0) and whether the p-value is exact. Effect size and interval come first in the text; a
p-value alone is never the result.

Missing values: an image whose metric is NaN for either method (empty mask, stratum with fewer than 16
pixels) is dropped from that comparison; a source with no image left is dropped and the number of sources
used is printed.

### 5.2 Secondary analyses

The image-level Wilcoxon signed-rank test, the paired t-test, the rank-biserial correlation, Cohen's d_z and
the source-level Wilcoxon test that `paired_comparison(..., clusters=)` already produces stay in the result
files. They are labelled secondary, are not used to support a claim, and an image-level p-value is never
quoted without the source-level one.

### 5.3 Equivalence: "does no harm in clean regions"

A non-significant difference is not evidence of no difference. The claim is tested with two one-sided
tests, `tost_equivalence(diffs, clusters, margin, alpha=0.05, n_boot=10000, seed=0)`, statistic
`cluster_mean`, sources resampled.

| Quantity | Margin |
|---|---|
| PSNR difference to the input, clean regions | +/- 0.5 dB |
| SSIM difference to the input, clean regions | +/- 0.01 |

- **Clean regions** are the oracle low-severity stratum (`S_GT < 0.25`: `PSNR_low`, `SSIM_low`) on synthetic
  data and the complement of the reflection mask on real photographs.
- **Comparison**: RSGAR minus input-unchanged (and, where a table makes the same claim for another method,
  that method minus input).
- **Decision**: "does no harm in clean regions" is claimed only if the TOST declares equivalence for PSNR
  *and* for SSIM (both conditions must hold, so no multiplicity correction is applied between the two). If
  the lower test rejects (`p_lower < 0.05`, not worse than the margin) but the upper one does not because
  the method is *better* than the input by more than the margin, the result is reported as "non-inferior
  and better", which also supports the claim; this case is fixed here so that it cannot be chosen after the
  fact. In every other case the claim is not made.
- Reported: mean difference, the 90% bootstrap interval, `p_lower`, `p_upper`, and the t-based sensitivity
  values `p_lower_t`, `p_upper_t`. With 18 sources the percentile bootstrap is slightly liberal; if the
  bootstrap and the t-based decision disagree, the text says so.
- **Why these margins.** No field-standard margin exists (Lakens 2017), so both are stipulated here rather
  than derived. 0.5 dB is half of the 1 dB low-severity loss that the operating-point rule tolerates on the
  calibration split, and it is at the lower end of the 0.3 to 2 dB by which published numbers for the same
  released weights differ between papers (see the report). 0.01 SSIM is the smallest SSIM difference this
  project will interpret; smaller differences are treated as none. Both were fixed on 2026-11-12, before any
  result under this plan existed.

## 6. Families for the Holm correction

The Holm step-down correction (`holm_bonferroni`) is applied to the source-level sign-flip p-values within
each family below and never across families. Families A, C, E, F and H carry the confirmatory claims; the
others are secondary or exploratory and are labelled so. Method names are the row names of
`scripts/run_rq_experiments.py`. A comparator that is not part of a run is removed from its family before
the correction, and the report states the family size that was used.

| Family | Research question | Comparisons (A vs B, metric) | Size | Status |
|---|---|---|---|---|
| A | RQ2: does RSGAR improve the contaminated region? | `RSGAR` vs each of `Input`, `Uniform RSGAR-ops S≡0.5` (constant strength), `Li & Brown 2014`, `Yang 2019`, `Uniform classical λ_med`; masked PSNR | 5 | Confirmatory |
| B | RQ2, secondary metrics | The five comparisons of A on masked SSIM, global PSNR and global SSIM | 15 | Secondary |
| C | RQ2: is the benefit adaptive (method by regime)? | `RSGAR` vs `Uniform RSGAR-ops S≡0.5` on `PSNR_high`, on `PSNR_low`, and on the per-image contrast `PSNR_high` difference minus `PSNR_low` difference | 3 | Confirmatory |
| D | RQ2, exploratory sweep | `RSGAR` vs every other comparison target of `rq2_comparison_targets` (classical λ_low / λ_high, constant S = 0.25 / 0.75 / 1.0, the operator variant that tuning did not select) and the component ablations, on masked PSNR, masked SSIM, PSNR, SSIM, EPI, GMSD, FSIM and the stratum metrics | all of them, one family | Exploratory |
| E | RQ2: no harm in clean regions | TOST of section 5.3 on `PSNR_low` and `SSIM_low`, `RSGAR` vs `Input` | 2, both must pass | Confirmatory (no correction: intersection of two conditions) |
| F | RQ3: do the components of the severity estimator matter? | `Full RSGAR (all 5 + gate + GF)` vs each of `All 5, no gate`, `All 5, no GF`, `All 5, no gate, no GF`, `All 5, entropy fusion (unsup.)` and the best single-family map; on PLCC and on masked PSNR | 10 | Confirmatory |
| G | RQ3: fusion learner | `All 5, gradient boosting` vs the logistic full model on PLCC, clean-pixel false-positive rate, RMSE, AUROC (high), masked PSNR, `PSNR_low`, `PSNR_high` | 7 | Secondary |
| H | RQ4: robustness across conditions | In each of the 8 conditions: `RSGAR` vs `Input`, vs `Uniform (classical)` and vs `Uniform (RSGAR ops, const. S)`; masked PSNR | 24 | Confirmatory |
| I | RQ4: factor contrasts | Mann-Whitney U between the two levels of glass, lighting, reflection type and texture, on the masked-PSNR gain over the input and on PLCC | 8 | Secondary (unpaired, image level; stated as such) |
| J | Real photographs | In each subset (SIR2 Objects, SIR2 Postcard, SIR2 Wild, Real20, Nature): `RSGAR` vs `Input`, constant S = 0.5, `Li & Brown 2014`, `Yang 2019`; masked PSNR | 20 | Confirmatory for real data |
| K | Real photographs: no harm outside the mask | TOST of section 5.3 per subset (PSNR and SSIM outside the mask, `RSGAR` vs `Input`); Holm over the five subset-level `p_tost` values, each the larger of the PSNR and SSIM values | 5 | Confirmatory for real data |

RQ1 (reliability of the severity map: PLCC, SROCC, RMSE, AUROC, IoU, false-positive rate) is descriptive.
It is reported as per-image means with cluster-bootstrap intervals and has no hypothesis test and no family.
Oracle rows (`RSGAR (oracle S)` and the oracle operator variants) are in no family.

## 7. Real-photograph protocol

- **Datasets, test sets only.** SIR2 (Wan et al., ICCV 2017; the 454 pairs used by most papers: Objects 200,
  Postcard 199, Wild 55), Real20 (Zhang et al., CVPR 2018; 20 test pairs) and Nature (Li et al., IBCLN,
  CVPR 2020; 20 test pairs).
- **Evaluation only.** Nothing is fitted, tuned, thresholded or selected on these images, and no training
  images of these datasets are used. The pipeline is the one frozen for the synthetic run: the tuned config
  (`results/tuned_config.yaml`) and the calibration fitted on the synthetic calibration split. The config
  file and the calibration file are recorded (path and hash) in the result file before the first image is
  processed. The real-photo script has no option that changes a method parameter per dataset.
- **Resolution.** Native resolution. A `--max-side N` option may downscale mixture and transmission
  identically (area interpolation) before any method runs, when memory or time requires it; the value is
  printed in every table that used it, and native-resolution numbers are the primary ones whenever both
  exist. Pairs whose mixture and transmission differ in size are skipped and counted; no cropping,
  registration or colour correction is applied.
- **Methods (rows of every real-photo table).**
  1. Input unchanged
  2. RSGAR (estimated severity)
  3. RSGAR operators with constant severity S = 0.5
  4. Li & Brown 2014 (released settings, as in the synthetic experiments)
  5. Yang et al. 2019 ("Fast Single Image Reflection Suppression via Convex Optimization", CVPR 2019), with
     the fixed default settings of `src/rsgar/restoration/baseline_yang.py`

  Li & Brown 2014 is "Single Image Layer Separation using Relative Smoothness" (CVPR 2014). No baseline
  setting is chosen on the real photographs.
- **Metrics, per subset.** PSNR, SSIM, masked PSNR, masked SSIM, SI, NCC and LMSE, each as the mean over
  the images of one subset: SIR2 Objects, SIR2 Postcard, SIR2 Wild, Real20, Nature. The image-weighted
  average over the subsets is printed as an extra line for comparison with the literature and is not the
  basis of any claim. The number of images with a non-empty mask is printed per subset.
- **Inference.** Families J and K of section 6. The unit is the scene: where a subset contains several
  captures of one scene (SIR2 Objects and Postcard) and the scene can be read from the file name, captures
  are clustered by scene; otherwise every image is its own cluster and the table says so. With more than 20
  clusters the sign-flip test is the Monte Carlo version of section 5.1.
- **Known limits, stated with the results.** References taken after removing the glass carry a refraction
  shift and sometimes a colour difference, so `|I - T| > 5/255` also marks misaligned edges, and a one-pixel
  shift changes PSNR and SSIM noticeably. RSGAR's features and operating point come from a synthetic
  generator. A result below the input-unchanged row is reported as measured.

## 8. What is deliberately not done

- No test-split or real-photo result is looked at before the code and this plan are fixed, and no setting is
  changed afterwards in response to them. A change made after seeing them is a deviation (section 10).
- No selection of the metric, the subset, the comparator or the margin after the fact: every comparison of
  section 6 is reported whether or not it favours RSGAR.
- No pooling of crops as independent samples in a confirmatory test.
- No one-sided confirmatory tests, apart from the two one-sided tests that make up the TOST.

## 9. Implementation reference

| Purpose | Function | Returns |
|---|---|---|
| Reflection mask | `metrics.reflection_mask(mixture, target, threshold=5/255)` | boolean H x W array |
| Masked PSNR | `metrics.masked_psnr(restored, target, mixture, threshold=5/255, min_pixels=1)` | float, NaN for an empty mask |
| Masked SSIM | `metrics.masked_ssim(restored, target, mixture, threshold=5/255, min_pixels=1)` | float, NaN for an empty mask |
| Structure index | `metrics.structure_index(x, ref, mask=None, local=True, sigma=1.5, c=9e-4)` | float |
| NCC | `metrics.ncc(x, ref, mask=None)` | float |
| LMSE | `metrics.lmse(x, ref, window=20, step=10)` | float, lower is better |
| Exact sign-flip test | `statistical_tests.cluster_sign_flip_test(diffs, clusters, n_monte_carlo=100000, seed=0)` | dict: `p_value`, `p_greater`, `p_less`, `statistic`, `n_clusters`, `exact`, `n_permutations` |
| TOST | `statistical_tests.tost_equivalence(diffs, clusters, margin, alpha=0.05, n_boot=10000, seed=0, statistic="cluster_mean")` | dict: `mean_diff`, `ci`, `ci_level`, `p_lower`, `p_upper`, `p_tost`, `equivalent`, plus the t-based sensitivity values |
| Cluster bootstrap interval | `statistical_tests.cluster_bootstrap_ci(d, clusters, n_boot=5000, alpha=0.05, seed=0)` | `(lo, hi)` |
| Holm correction | `statistical_tests.holm_bonferroni(pvals)` | adjusted p-values |

Seeds: 0 for every bootstrap and Monte Carlo draw. All of the above run on NumPy, SciPy and scikit-image.

## 10. Deviation log

None as of 2026-11-12.

| Date | Section | Change | Reason | Results affected |
|---|---|---|---|---|
| | | | | |
