# Deep fusion, frozen application: zhu2024__apply_confirm

Mode `apply`, method `zhu2024`, severity `results/replication/confirm/maps` + `dong2021_reflection`, data `data/synthetic/confirm` (subset `synthetic_confirm`), 750 images in 150 groups.

## Images with a non-empty reflection mask (primary scope)

| Variant | n | PSNR | PSNR in mask | PSNR outside | SSIM | ΔPSNR vs input | harm (>1 dB) | worse | pooled PSNR | Δ vs raw [95% source CI] | Δ vs const [95% source CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| input | 655 | 20.68 | 17.81 | 42.75 | 0.8525 | +0.00 | 0.0% | 0.0% | 16.41 | – | – |
| raw | 655 | 24.54 | 22.26 | 36.43 | 0.8907 | +3.86 | 7.6% | 13.6% | 19.78 | – | +0.30 [+0.22, +0.39] |
| const | 655 | 24.24 | 21.84 | 37.63 | 0.8884 | +3.56 | 6.7% | 12.5% | 19.58 | -0.30 [-0.39, -0.22] | – |
| iso | 655 | 24.34 | 21.71 | 40.19 | 0.8862 | +3.66 | 4.9% | 10.5% | 19.88 | -0.20 [-0.41, +0.02] | +0.10 [-0.08, +0.29] |
| colour_iso | 655 | 24.54 | 21.94 | 38.97 | 0.8857 | +3.85 | 5.5% | 7.0% | 19.78 | -0.01 [-0.24, +0.25] | +0.30 [+0.09, +0.52] |

## Identity images (empty mask, I = T; input PSNR is capped at 100 dB)

| Variant | n | mean PSNR | pooled PSNR | SSIM | mean weight |
|---|---:|---:|---:|---:|---:|
| input | 95 | 100.00 | 100.00 | 1.0000 | 0.000 |
| raw | 95 | 29.18 | 16.78 | 0.9260 | 1.000 |
| const | 95 | 30.91 | 18.50 | 0.9493 | 0.820 |
| iso | 95 | 38.07 | 27.60 | 0.9897 | 0.371 |
| colour_iso | 95 | 39.43 | 30.26 | 0.9888 | 0.666 |

Consistency: raw-output PSNR from the 8-bit PNG vs the baseline CSV: mean |Δ| 0.0043 dB over 655 images; input PSNR mean |Δ| 0.0000 dB.

