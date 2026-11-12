# Deep fusion, frozen application: zhu2024__apply_dev2

Mode `apply`, method `zhu2024`, severity `results/replication/dev2/maps` + `dong2021_reflection`, data `data/synthetic/dev2` (subset `synthetic_dev2`), 750 images in 150 groups.

## Images with a non-empty reflection mask (primary scope)

| Variant | n | PSNR | PSNR in mask | PSNR outside | SSIM | ΔPSNR vs input | harm (>1 dB) | worse | pooled PSNR | Δ vs raw [95% source CI] | Δ vs const [95% source CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| input | 646 | 20.89 | 17.91 | 42.85 | 0.8548 | +0.00 | 0.0% | 0.0% | 16.60 | – | – |
| raw | 646 | 25.16 | 22.73 | 36.38 | 0.8957 | +4.27 | 7.0% | 13.9% | 20.43 | – | +0.38 [+0.29, +0.47] |
| const | 646 | 24.78 | 22.22 | 37.61 | 0.8924 | +3.89 | 6.5% | 12.7% | 20.17 | -0.38 [-0.47, -0.29] | – |
| iso | 646 | 24.72 | 21.94 | 40.30 | 0.8902 | +3.83 | 5.3% | 12.1% | 20.45 | -0.44 [-0.62, -0.25] | -0.06 [-0.23, +0.12] |
| colour_iso | 646 | 25.09 | 22.34 | 38.87 | 0.8902 | +4.20 | 4.0% | 7.3% | 20.32 | -0.07 [-0.29, +0.15] | +0.31 [+0.11, +0.51] |

## Identity images (empty mask, I = T; input PSNR is capped at 100 dB)

| Variant | n | mean PSNR | pooled PSNR | SSIM | mean weight |
|---|---:|---:|---:|---:|---:|
| input | 104 | 100.00 | 100.00 | 1.0000 | 0.000 |
| raw | 104 | 30.16 | 19.36 | 0.9491 | 1.000 |
| const | 104 | 31.88 | 21.08 | 0.9657 | 0.820 |
| iso | 104 | 39.51 | 28.07 | 0.9911 | 0.338 |
| colour_iso | 104 | 39.01 | 29.32 | 0.9880 | 0.648 |

Consistency: raw-output PSNR from the 8-bit PNG vs the baseline CSV: mean |Δ| 0.0050 dB over 646 images; input PSNR mean |Δ| 0.0000 dB.

