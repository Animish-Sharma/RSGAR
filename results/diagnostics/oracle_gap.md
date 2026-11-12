# Oracle-gap diagnostic

Generated 2026-11-12T00:48:20+05:30 by `scripts/diagnose_oracle_gap.py`. 40 contaminated images of the **calibration** split (`data/synthetic/calib`), 13 source photographs, config `results/tuned_config.yaml` (severity_floor 0.4, dcp_power 1.0, high_operator native, track_mix 0.0), 4 worker process(es). The test split was not read.

Strata are the oracle's: low S < 0.25, medium 0.25 <= S < 0.60, high S >= 0.60 (`regime_masks(severity_abs)`); a stratum with fewer than 16 pixels in an image is skipped for that image. Masked PSNR is computed inside |I - T| > 5/255 (`masked_psnr`). All values are means over images in dB.

## PSNR per severity input

| | Severity input | Operators driven by | Memberships from | Global | Low | Medium | High | Masked | Global vs (a) | Low vs input | Images losing > 1 dB in low |
|---|---|---|---|---|---|---|---|---|---|---|---|
| - | Input unchanged | - | - | 21.32 | 35.37 | 22.91 | 14.12 | 18.45 | -1.36 | +0.00 | 0% |
| (a) | RSGAR, estimated S | estimate (floored) | estimate (floored) | 22.68 | 35.37 | 23.36 | 15.61 | 19.82 | +0.00 | +0.01 | 2% |
| (b) | RSGAR, oracle S | oracle | oracle | 26.87 | 36.15 | 25.63 | 20.90 | 24.05 | +4.19 | +0.78 | 0% |
| (c) | estimated S, oracle regime memberships | estimate (floored) | oracle | 22.81 | 35.48 | 23.42 | 15.73 | 19.95 | +0.13 | +0.11 | 2% |
| (c') | oracle S, estimated regime memberships | oracle | estimate (floored) | 24.15 | 35.55 | 23.72 | 17.29 | 21.29 | +1.47 | +0.18 | 0% |
| (d) | isotonic recalibration of the estimate (per image) | isotonic(estimate) | isotonic(estimate) | 25.32 | 35.11 | 24.49 | 18.45 | 22.48 | +2.64 | -0.25 | 18% |
| (d') | isotonic recalibration of the estimate (one map, all images) | global isotonic(estimate) | global isotonic(estimate) | 24.36 | 33.91 | 24.15 | 17.99 | 21.72 | +1.68 | -1.45 | 42% |
| (e, sigma=2) | oracle S blurred, sigma = 2 px | oracle * G_2 | oracle * G_2 | 26.83 | 36.14 | 25.62 | 20.78 | 24.01 | +4.15 | +0.78 | 0% |
| (e, sigma=4) | oracle S blurred, sigma = 4 px | oracle * G_4 | oracle * G_4 | 26.72 | 36.13 | 25.61 | 20.52 | 23.89 | +4.04 | +0.76 | 0% |
| (e, sigma=8) | oracle S blurred, sigma = 8 px | oracle * G_8 | oracle * G_8 | 26.46 | 36.14 | 25.56 | 20.03 | 23.62 | +3.77 | +0.77 | 0% |
| (e, sigma=16) | oracle S blurred, sigma = 16 px | oracle * G_16 | oracle * G_16 | 25.98 | 36.21 | 25.38 | 19.27 | 23.13 | +3.30 | +0.84 | 0% |

Images contributing: global 40, low 40, medium 40, high 40, masked 40. "Low vs input" is the mean of PSNR_low(variant) - PSNR_low(input), negative when clean regions are damaged; the last column is the share of images where that loss exceeds 1 dB (the operating-point rule of the tuning stage admits a mean loss of 1 dB and a 10% share, per fold).

## Share of the oracle gap explained

Gap = PSNR(b) - PSNR(a). Each cell: share of that column's gap (difference in dB) [95% cluster-bootstrap interval of the share, source photographs resampled]. `n/a` where the column's gap is below 0.05 dB.

| Factor | Definition | Global | Low | Medium | High | Masked |
|---|---|---|---|---|---|---|
| Oracle gap (dB) | PSNR(b) - PSNR(a) | +4.19 | +0.78 | +2.27 | +5.29 | +4.22 |
| Regime assignment | (PSNR(c) - PSNR(a)) / gap | 3% (+0.13 dB) [2%, 4%] | 14% (+0.11 dB) [1%, 23%] | 2% (+0.06 dB) [0%, 4%] | 2% (+0.12 dB) [2%, 3%] | 3% (+0.13 dB) [2%, 4%] |
| Operator strength (complement) | (PSNR(c') - PSNR(a)) / gap | 35% (+1.47 dB) [23%, 52%] | 22% (+0.17 dB) [6%, 40%] | 16% (+0.36 dB) [10%, 27%] | 32% (+1.68 dB) [21%, 48%] | 35% (+1.47 dB) [23%, 52%] |
| Calibration (per-image map) | (PSNR(d) - PSNR(a)) / gap | 63% (+2.64 dB) [57%, 70%] | -33% (-0.26 dB) [-134%, 57%] | 50% (+1.13 dB) [32%, 75%] | 54% (+2.84 dB) [49%, 62%] | 63% (+2.65 dB) [57%, 70%] |
| Calibration (one global map) | (PSNR(d') - PSNR(a)) / gap | 40% (+1.68 dB) [32%, 51%] | -188% (-1.46 dB) [-286%, -69%] | 35% (+0.79 dB) [1%, 72%] | 45% (+2.38 dB) [35%, 55%] | 45% (+1.90 dB) [38%, 55%] |
| Ranking residual | (PSNR(b) - PSNR(d)) / gap | 37% (+1.55 dB) [30%, 43%] | 133% (+1.04 dB) [43%, 234%] | 50% (+1.14 dB) [25%, 68%] | 46% (+2.45 dB) [38%, 51%] | 37% (+1.57 dB) [30%, 43%] |
| Lost by blur, sigma = 2 | (PSNR(b) - PSNR(e_2)) / gap | 1% (+0.04 dB) [1%, 1%] | 1% (+0.01 dB) [0%, 2%] | 0% (+0.01 dB) [-0%, 1%] | 2% (+0.12 dB) [1%, 3%] | 1% (+0.04 dB) [1%, 1%] |
| Lost by blur, sigma = 4 | (PSNR(b) - PSNR(e_4)) / gap | 4% (+0.15 dB) [3%, 5%] | 2% (+0.02 dB) [1%, 5%] | 1% (+0.02 dB) [-1%, 3%] | 7% (+0.37 dB) [4%, 10%] | 4% (+0.16 dB) [3%, 5%] |
| Lost by blur, sigma = 8 | (PSNR(b) - PSNR(e_8)) / gap | 10% (+0.41 dB) [7%, 12%] | 1% (+0.01 dB) [-3%, 6%] | 3% (+0.07 dB) [-3%, 8%] | 16% (+0.87 dB) [12%, 21%] | 10% (+0.42 dB) [8%, 13%] |
| Lost by blur, sigma = 16 | (PSNR(b) - PSNR(e_16)) / gap | 21% (+0.89 dB) [17%, 26%] | -8% (-0.06 dB) [-26%, 8%] | 11% (+0.24 dB) [-1%, 20%] | 31% (+1.63 dB) [24%, 37%] | 22% (+0.92 dB) [17%, 27%] |

## The estimated map on these images

| Quantity (mean over images) | Value |
|---|---|
| SROCC of the estimate against the oracle (per image) | 0.665 |
| RMSE of the raw estimate | 0.225 |
| RMSE after the severity floor (what the operators see) | 0.321 |
| RMSE after per-image isotonic recalibration | 0.163 |
| RMSE after the global isotonic recalibration | 0.217 |
| Mean bias of the raw estimate / after the floor | -0.049 / -0.221 |
| Hard regime label agreement, (a) memberships vs oracle | 66% |
| Recall of oracle-high pixels as high by (a) | 20% |
| Share of pixels: low / medium / high / inside the mask | 57% / 17% / 26% / 60% |

## Interpretation

- **Size of the gap.** The oracle map gives 26.87 dB and the estimated map 22.68 dB (input 21.32 dB): a gap of 4.19 dB, against a gain of +1.36 dB of the estimated-map pipeline over the unchanged input. By stratum the gap is +0.78 dB (low), +2.27 dB (medium) and +5.29 dB (high); on masked PSNR it is +4.22 dB.
- **Regime assignment.** Oracle memberships with operators still driven by the estimate, (c), recover 3% of the gap (+0.13 dB). The complement (c'), oracle-driven operators blended with the estimated memberships, recovers 35% (+1.47 dB). The two single swaps together account for 38%; the other 62% appears only when memberships and operator strengths are corrected together, so the gap is mostly an interaction: a pixel has to be sent to the right branch and that branch has to be driven with the right strength at that pixel.
- **Calibration against ranking.** A per-image monotone recalibration of the estimate onto the oracle, (d), recovers 63% of the gap (+2.64 dB); the remaining 37% (+1.55 dB) cannot be reached by any monotone remapping and is a ranking error (the estimate orders pixels differently from the oracle; mean per-image SROCC 0.665). The recalibration lowers the severity RMSE from 0.225 (raw estimate; 0.321 after the floor) to 0.163. (d) is fitted on each image's own oracle, so it is an upper bound for calibration fixes, not something an estimator can do at test time. One monotone map fitted on all images together, (d'), changes the global PSNR by +1.68 dB relative to (a) (40% of the gap; severity RMSE 0.217) and the low-stratum PSNR by -1.46 dB (-1.45 dB against the input, 42% of the images losing more than 1 dB there; (a): +0.01 dB, 2%). So a fixed remapping of the estimate does recover a sizeable part of the gap, but it pays for it in clean regions: the tuned severity floor gives that part up to protect the low stratum. Getting it without the damage needs an estimate that separates clean from contaminated pixels better, not a different monotone map. In the low stratum (d) is -0.26 dB relative to (a): a map that is right on average still puts non-zero severity on clean pixels that the estimate cannot tell from contaminated ones.
- **Spatial precision.** Blurring the oracle loses 1% at sigma = 2 px (0.04 dB), 4% at sigma = 4 px (0.15 dB), 10% at sigma = 8 px (0.41 dB), 21% at sigma = 16 px (0.89 dB) of the gap. The oracle blurred at sigma = 16 px is +3.30 dB relative to the estimated map: a coarse map with the right values keeps most of the oracle's advantage, so pixel-accurate boundaries are not the main thing the estimate lacks.
- **Reading.** Shares of the gap, largest first: calibration, per-image monotone map (d) 63%; calibration, one global monotone map (d') 40%; ranking error left after (d) 37%; operator strength alone (c') 35%; lost by blurring the oracle at sigma = 16 px 21%; regime assignment alone (c) 3%. They come from separate interventions and overlap, so they do not add up to 100%.

## Checks and caveats

- Mechanism check (largest absolute difference of the restored image over all images, range 0-1): estimated memberships through the override vs (a) 0.00e+00; oracle memberships with oracle-driven operators vs (b) 0.00e+00; (c) vs an independent pyramid blend of its kept branches with the oracle memberships 5.75e-05 (the kept branches are clipped sRGB copies, so this one is not exactly zero); severity map driving the operators of (c) vs (a) 0.00e+00.
- The severity model and the operating point (severity_floor, dcp_power) were fitted on this same calibration split, so the estimate is in-sample here and may be better than on unseen images. The gap is not comparable with the 3.6 dB of the RQ2 experiment: that one is the mean over the 120 test images, this one over a subset of the calibration images from which clean images are excluded.
- 40 images from 13 source photographs; the intervals resample the sources and are approximate with so few of them. Treat shares as rough sizes, not as estimates to two digits.
- (c), (c'), (d), (d') and (e) all use the oracle and are diagnostics, not methods. (d') is one monotone map fitted on the pooled pixels of these same images.
