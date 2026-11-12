# Deep fusion, frozen application: zhu2024__apply_sir2_objects

Mode `apply`, method `zhu2024`, severity `results/second_look/replication/sir2_objects/maps` + `dong2021_reflection`, data `data/real [sir2_objects]` (subset `synthetic_calib`), 200 images in 20 groups.

## Images with a non-empty reflection mask (primary scope)

| Variant | n | PSNR | PSNR in mask | PSNR outside | SSIM | ΔPSNR vs input | harm (>1 dB) | worse | pooled PSNR | Δ vs raw [95% source CI] | Δ vs const [95% source CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| input | 200 | 23.70 | 23.21 | 39.10 | 0.8948 | +0.00 | 0.0% | 0.0% | 22.91 | – | – |
| raw | 200 | 26.83 | 26.57 | 32.96 | 0.9349 | +3.13 | 4.5% | 7.0% | 25.88 | – | +1.44 [+0.72, +2.09] |
| const | 200 | 25.39 | 24.95 | 37.70 | 0.9163 | +1.69 | 0.0% | 0.0% | 24.60 | -1.44 [-2.09, -0.72] | – |
| iso2d | 200 | 24.16 | 23.67 | 38.73 | 0.9002 | +0.46 | 0.0% | 10.0% | 23.43 | -2.67 [-3.47, -1.79] | -1.23 [-1.48, -0.98] |

Consistency: raw-output PSNR from the 8-bit PNG vs the baseline CSV: mean |Δ| 0.0032 dB over 200 images; input PSNR mean |Δ| 0.0000 dB.

