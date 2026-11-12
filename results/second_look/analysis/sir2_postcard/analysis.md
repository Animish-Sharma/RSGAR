# Replication analysis: SECOND LOOK (not confirmatory): sir2_postcard

Run 2026-11-13T03:15:30; analysis script SHA-256 `f4677e4f78db0e11…`; family level α = 0.01 (0.05 / 5), fixed sequence inside each family.

| ID | Hypothesis (alternative) | Units | Estimate | Bound / 95% CI | p | Decision |
|---|---|---:|---:|---|---:|---|
| P1 | RSGAR > uniform S≡0.5, masked PSNR | | | | | missing input |
| P2 | RSGAR > uniform S≡0.5, full-image PSNR | | | | | not tested |
| P3 | RSGAR > input, masked PSNR | | | | | not tested |
| P4 | RSGAR > uniform S≡0.25 (constant chosen by the tuning rule), masked PSNR | | | | | not tested |
| P5 | RSGAR > uniform S≡0.75, full-image PSNR | | | | | not tested |
| S1 | harm rate of gated RSGAR < 0.075 | | | | | missing input |
| S2 | gated RSGAR > input, full-image PSNR | | | | | not tested |
| S3 | harm rate gated RSGAR < ungated RSGAR | | | | | not tested |
| S4 | harm rate gated RSGAR < uniform S≡0.5 | | | | | not tested |
| F1 | guided fusion > constant-weight fusion, full-image PSNR (composites + hard negatives) | | | | | missing input |
| F2 | harm rate guided fusion < raw network | | | | | not tested |
| F3 | guided fusion > raw network, PSNR outside the reflection mask (all images) | | | | | not tested |
| F4 | guided fusion > raw network, full-image PSNR (all images) | | | | | not tested |
| G1 | harm rate of the gated deep pipeline < 0.075 | | | | | missing input |
| G2 | gated deep pipeline > input, full-image PSNR | | | | | not tested |
| G3 | gated deep pipeline > gated RSGAR, full-image PSNR | | | | | not tested |
| R1 | RSGAR > uniform S≡0.5, full-image PSNR (openrr_test) | 20 | -0.901 | [-1.394, -0.409] | 9.99e-01 | not rejected |
| R2 | harm rate of gated RSGAR < 0.15 (openrr_test) | | | | | not tested |
| R3 | harm rate of the gated deep pipeline < 0.15 (openrr_test) | | | | | not tested |
| R4 | harm rate guided fusion < raw network (openrr_test) | | | | | not tested |
| R5 | gated deep pipeline > input, full-image PSNR (openrr_test) | | | | | not tested |

## Descriptive

```
{}
```
