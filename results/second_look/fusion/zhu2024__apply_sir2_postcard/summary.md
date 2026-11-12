# Deep fusion, frozen application: zhu2024__apply_sir2_postcard

Mode `apply`, method `zhu2024`, severity `results/second_look/replication/sir2_postcard/maps` + `dong2021_reflection`, data `data/real [sir2_postcard]` (subset `synthetic_calib`), 199 images in 20 groups.

## Images with a non-empty reflection mask (primary scope)

| Variant | n | PSNR | PSNR in mask | PSNR outside | SSIM | ΔPSNR vs input | harm (>1 dB) | worse | pooled PSNR | Δ vs raw [95% source CI] | Δ vs const [95% source CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| input | 199 | 20.99 | 20.46 | 39.31 | 0.8951 | +0.00 | 0.0% | 0.0% | 20.70 | – | – |
| raw | 199 | 23.99 | 23.73 | 29.29 | 0.9044 | +3.00 | 6.0% | 7.0% | 23.34 | – | +0.99 [+0.40, +1.50] |
| const | 199 | 23.00 | 22.53 | 35.16 | 0.9066 | +2.01 | 1.5% | 2.0% | 22.64 | -0.99 [-1.50, -0.40] | – |
| iso2d | 199 | 23.75 | 23.35 | 32.61 | 0.9043 | +2.76 | 2.0% | 4.0% | 23.21 | -0.24 [-0.73, +0.18] | +0.75 [+0.23, +1.24] |

Consistency: raw-output PSNR from the 8-bit PNG vs the baseline CSV: mean |Δ| 0.0015 dB over 199 images; input PSNR mean |Δ| 0.0000 dB.

