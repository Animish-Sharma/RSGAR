# Replication analysis: SECOND LOOK (not confirmatory): all494

Run 2026-11-13T03:16:24; analysis script SHA-256 `f4677e4f78db0e11…`; family level α = 0.01 (0.05 / 5), fixed sequence inside each family.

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
| R1 | RSGAR > uniform S≡0.5, full-image PSNR (openrr_test) | 135 | 0.491 | [0.163, 0.819] | 1.81e-03 | **rejected H0** |
| R2 | harm rate of gated RSGAR < 0.15 (openrr_test) | 135 | 0.0326 (26/494) | upper 0.0650 | – | **rejected H0** |
| R3 | harm rate of the gated deep pipeline < 0.15 (openrr_test) | 135 | 0.0252 (7/494) | upper 0.0559 | – | **rejected H0** |
| R4 | harm rate guided fusion < raw network (openrr_test) | 135 | 0.108 | [0.056, 0.160] | 3.25e-05 | **rejected H0** |
| R5 | gated deep pipeline > input, full-image PSNR (openrr_test) | 135 | 0.693 | [0.386, 1.000] | 8.59e-06 | **rejected H0** |

## Descriptive

```
{}
```
