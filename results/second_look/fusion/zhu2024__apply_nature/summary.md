# Deep fusion, frozen application: zhu2024__apply_nature

Mode `apply`, method `zhu2024`, severity `results/second_look/replication/nature/maps` + `dong2021_reflection`, data `data/real [nature]` (subset `synthetic_calib`), 20 images in 20 groups.

## Images with a non-empty reflection mask (primary scope)

| Variant | n | PSNR | PSNR in mask | PSNR outside | SSIM | ΔPSNR vs input | harm (>1 dB) | worse | pooled PSNR | Δ vs raw [95% source CI] | Δ vs const [95% source CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| input | 20 | 20.66 | 19.94 | 39.92 | 0.8112 | +0.00 | 0.0% | 0.0% | 18.59 | – | – |
| raw | 20 | 26.24 | 25.70 | 32.60 | 0.8673 | +5.58 | 5.0% | 5.0% | 23.81 | – | +3.18 [+1.86, +4.53] |
| const | 20 | 23.06 | 22.37 | 37.66 | 0.8411 | +2.40 | 0.0% | 5.0% | 21.17 | -3.18 [-4.53, -1.86] | – |
| iso2d | 20 | 23.84 | 23.13 | 38.46 | 0.8393 | +3.18 | 0.0% | 0.0% | 22.17 | -2.40 [-3.70, -1.19] | +0.78 [-0.13, +1.82] |

Consistency: raw-output PSNR from the 8-bit PNG vs the baseline CSV: mean |Δ| 0.0036 dB over 20 images; input PSNR mean |Δ| 0.0000 dB.

