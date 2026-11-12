# Deep fusion, frozen application: zhu2024__apply_real20

Mode `apply`, method `zhu2024`, severity `results/second_look/replication/real20/maps` + `dong2021_reflection`, data `data/real [real20]` (subset `synthetic_calib`), 20 images in 20 groups.

## Images with a non-empty reflection mask (primary scope)

| Variant | n | PSNR | PSNR in mask | PSNR outside | SSIM | ΔPSNR vs input | harm (>1 dB) | worse | pooled PSNR | Δ vs raw [95% source CI] | Δ vs const [95% source CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| input | 20 | 19.00 | 18.35 | 40.16 | 0.7598 | +0.00 | 0.0% | 0.0% | 17.57 | – | – |
| raw | 20 | 22.99 | 22.88 | 30.63 | 0.8183 | +3.99 | 5.0% | 5.0% | 20.72 | – | +1.79 [+0.34, +3.33] |
| const | 20 | 21.20 | 20.68 | 36.05 | 0.7913 | +2.20 | 0.0% | 0.0% | 19.50 | -1.79 [-3.33, -0.34] | – |
| iso2d | 20 | 22.27 | 21.76 | 35.67 | 0.7968 | +3.27 | 0.0% | 0.0% | 20.34 | -0.72 [-1.79, +0.34] | +1.07 [+0.13, +2.07] |

Consistency: raw-output PSNR from the 8-bit PNG vs the baseline CSV: mean |Δ| 0.0025 dB over 20 images; input PSNR mean |Δ| 0.0000 dB.

