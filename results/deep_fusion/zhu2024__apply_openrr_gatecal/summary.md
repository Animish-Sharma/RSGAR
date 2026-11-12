# Deep fusion, frozen application: zhu2024__apply_openrr_gatecal

Mode `apply`, method `zhu2024`, severity `results/replication/openrr_gatecal/maps` + `dong2021_reflection`, data `data/real_train [openrr_gatecal]` (subset `synthetic_calib`), 100 images in 100 groups.

## Images with a non-empty reflection mask (primary scope)

| Variant | n | PSNR | PSNR in mask | PSNR outside | SSIM | ΔPSNR vs input | harm (>1 dB) | worse | pooled PSNR | Δ vs raw [95% source CI] | Δ vs const [95% source CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| input | 100 | 30.06 | 25.68 | 41.79 | 0.9687 | +0.00 | 0.0% | 0.0% | 27.45 | – | – |
| raw | 100 | 28.67 | 26.89 | 31.49 | 0.9577 | -1.39 | 43.0% | 59.0% | 26.23 | – | – |
| iso2d | 100 | 31.63 | 27.91 | 38.31 | 0.9712 | +1.57 | 6.0% | 11.0% | 29.52 | +2.95 [+2.13, +3.84] | – |

Consistency: raw-output PSNR from the 8-bit PNG vs the baseline CSV: mean |Δ| 0.0067 dB over 100 images; input PSNR mean |Δ| 0.0000 dB.

