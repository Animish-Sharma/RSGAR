# Deep fusion, frozen application: zhu2024__apply_openrr_test

Mode `apply`, method `zhu2024`, severity `results/replication/openrr_test/maps` + `dong2021_reflection`, data `data/real_train [openrr_test]` (subset `synthetic_calib`), 100 images in 100 groups.

## Images with a non-empty reflection mask (primary scope)

| Variant | n | PSNR | PSNR in mask | PSNR outside | SSIM | ΔPSNR vs input | harm (>1 dB) | worse | pooled PSNR | Δ vs raw [95% source CI] | Δ vs const [95% source CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| input | 100 | 31.58 | 24.43 | 42.68 | 0.9721 | +0.00 | 0.0% | 0.0% | 28.93 | – | – |
| raw | 100 | 29.87 | 25.81 | 32.81 | 0.9666 | -1.71 | 48.0% | 57.0% | 27.53 | – | -2.42 [-2.96, -1.92] |
| const | 100 | 32.29 | 26.28 | 38.81 | 0.9750 | +0.71 | 20.0% | 30.0% | 30.46 | +2.42 [+1.92, +2.96] | – |
| iso2d | 100 | 32.16 | 25.77 | 39.48 | 0.9732 | +0.58 | 15.0% | 27.0% | 29.99 | +2.29 [+1.63, +3.01] | -0.13 [-0.51, +0.27] |

Consistency: raw-output PSNR from the 8-bit PNG vs the baseline CSV: mean |Δ| 0.0082 dB over 100 images; input PSNR mean |Δ| 0.0000 dB.

