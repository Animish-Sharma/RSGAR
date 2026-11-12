# Deep fusion, frozen application: zhu2024__apply_sir2_wild

Mode `apply`, method `zhu2024`, severity `results/second_look/replication/sir2_wild/maps` + `dong2021_reflection`, data `data/real [sir2_wild]` (subset `synthetic_calib`), 55 images in 55 groups.

## Images with a non-empty reflection mask (primary scope)

| Variant | n | PSNR | PSNR in mask | PSNR outside | SSIM | ΔPSNR vs input | harm (>1 dB) | worse | pooled PSNR | Δ vs raw [95% source CI] | Δ vs const [95% source CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| input | 55 | 26.08 | 24.04 | 39.51 | 0.9045 | +0.00 | 0.0% | 0.0% | 22.02 | – | – |
| raw | 55 | 26.51 | 25.52 | 32.93 | 0.9151 | +0.44 | 32.7% | 40.0% | 22.87 | – | -0.14 [-0.93, +0.66] |
| const | 55 | 26.65 | 24.97 | 37.69 | 0.9171 | +0.57 | 7.3% | 23.6% | 22.80 | +0.14 [-0.66, +0.93] | – |
| iso2d | 55 | 26.04 | 24.12 | 38.48 | 0.9082 | -0.03 | 5.5% | 27.3% | 22.37 | -0.47 [-1.51, +0.56] | -0.61 [-1.00, -0.22] |

Consistency: raw-output PSNR from the 8-bit PNG vs the baseline CSV: mean |Δ| 0.0046 dB over 55 images; input PSNR mean |Δ| 0.0000 dB.

