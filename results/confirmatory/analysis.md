# Replication analysis: confirm

Run 2026-11-13T02:14:00; analysis script SHA-256 `f4677e4f78db0e11…`; family level α = 0.01 (0.05 / 5), fixed sequence inside each family.

| ID | Hypothesis (alternative) | Units | Estimate | Bound / 95% CI | p | Decision |
|---|---|---:|---:|---|---:|---|
| P1 | RSGAR > uniform S≡0.5, masked PSNR | 150 | 0.781 | [0.610, 0.952] | 4.25e-16 | **rejected H0** |
| P2 | RSGAR > uniform S≡0.5, full-image PSNR | 150 | 1.070 | [0.920, 1.219] | 1.19e-29 | **rejected H0** |
| P3 | RSGAR > input, masked PSNR | 150 | 1.612 | [1.453, 1.771] | 1.72e-44 | **rejected H0** |
| P4 | RSGAR > uniform S≡0.25 (constant chosen by the tuning rule), masked PSNR | 150 | 1.466 | [1.304, 1.628] | 3.41e-39 | **rejected H0** |
| P5 | RSGAR > uniform S≡0.75, full-image PSNR | 150 | 1.472 | [0.971, 1.973] | 1.86e-08 | **rejected H0** |
| S1 | harm rate of gated RSGAR < 0.075 | 150 | 0.0480 (36/750) | upper 0.0662 | – | **rejected H0** |
| S2 | gated RSGAR > input, full-image PSNR | 150 | 0.861 | [0.711, 1.012] | 4.45e-22 | **rejected H0** |
| S3 | harm rate gated RSGAR < ungated RSGAR | 150 | 0.063 | [0.045, 0.080] | 1.35e-11 | **rejected H0** |
| S4 | harm rate gated RSGAR < uniform S≡0.5 | 150 | 0.201 | [0.179, 0.223] | 8.46e-40 | **rejected H0** |
| F1 | guided fusion > constant-weight fusion, full-image PSNR (composites + hard negatives) | 150 | 1.339 | [1.079, 1.600] | 4.24e-19 | **rejected H0** |
| F2 | harm rate guided fusion < raw network | 150 | 0.056 | [0.040, 0.072] | 1.39e-10 | **rejected H0** |
| F3 | guided fusion > raw network, PSNR outside the reflection mask (all images) | 150 | 3.528 | [3.161, 3.895] | 6.60e-42 | **rejected H0** |
| F4 | guided fusion > raw network, full-image PSNR (all images) | 150 | 1.293 | [1.011, 1.575] | 3.42e-16 | **rejected H0** |
| G1 | harm rate of the gated deep pipeline < 0.075 | 150 | 0.0480 (36/750) | upper 0.0650 | – | **rejected H0** |
| G2 | gated deep pipeline > input, full-image PSNR | 150 | 4.010 | [3.610, 4.409] | 5.70e-44 | **rejected H0** |
| G3 | gated deep pipeline > gated RSGAR, full-image PSNR | 150 | 3.148 | [2.775, 3.521] | 3.42e-36 | **rejected H0** |
| R1 | RSGAR > uniform S≡0.5, full-image PSNR (openrr_test) | 100 | 2.253 | [1.248, 3.257] | 1.14e-05 | **rejected H0** |
| R2 | harm rate of gated RSGAR < 0.15 (openrr_test) | 100 | 0.1600 (16/100) | upper 0.2635 | – | not rejected |
| R3 | harm rate of the gated deep pipeline < 0.15 (openrr_test) | | | | | not tested |
| R4 | harm rate guided fusion < raw network (openrr_test) | | | | | not tested |
| R5 | gated deep pipeline > input, full-image PSNR (openrr_test) | | | | | not tested |

## Descriptive

```
{
 "mean_PSNR_masked": {
  "Input": 16.354034590341154,
  "RSGAR": 17.9658674735562,
  "RSGAR (oracle S)": 19.687632013645864,
  "Uniform RSGAR-ops S\u22610.25": 16.500092467491292,
  "Uniform RSGAR-ops S\u22610.5": 17.184837541776492,
  "Uniform RSGAR-ops S\u22610.75": 18.703911100522387
 },
 "mean_PSNR": {
  "Input": 19.205134983207792,
  "RSGAR": 20.59429547656667,
  "RSGAR (oracle S)": 22.51642001788446,
  "Uniform RSGAR-ops S\u22610.25": 19.334496457191488,
  "Uniform RSGAR-ops S\u22610.5": 19.52474447735091,
  "Uniform RSGAR-ops S\u22610.75": 19.12206978187552
 },
 "mean_PSNR_low": {
  "Input": 32.8535325533336,
  "RSGAR": 31.17584049902635,
  "RSGAR (oracle S)": 33.778933596921334,
  "Uniform RSGAR-ops S\u22610.25": 32.930444511866476,
  "Uniform RSGAR-ops S\u22610.5": 30.301897494565257,
  "Uniform RSGAR-ops S\u22610.75": 21.96967895174954
 },
 "mean_PSNR_high": {
  "Input": 12.212331229144125,
  "RSGAR": 14.13602843731407,
  "RSGAR (oracle S)": 16.035186093600796,
  "Uniform RSGAR-ops S\u22610.25": 12.340306837204912,
  "Uniform RSGAR-ops S\u22610.5": 13.065255627222186,
  "Uniform RSGAR-ops S\u22610.75": 16.479333073684746
 },
 "RSGAR_minus_C75_PSNR_masked": {
  "estimate": -0.7380436269661836,
  "ci95": [
   -1.1186507608646,
   -0.35743649306776737
  ]
 },
 "RSGAR_minus_C75_PSNR_low": {
  "estimate": 9.208399970253222,
  "ci95": [
   8.616667717275071,
   9.800132223231373
  ]
 },
 "negatives_changed_beyond_eps_RSGAR": 0.6533333333333333,
 "fusion_composites_only_V_minus_const_PSNR": {
  "estimate": -0.06523227387672191,
  "ci95": [
   -0.2170906419969823,
   0.08662609424353847
  ]
 },
 "fusion_composites_only_V_minus_raw_PSNR": {
  "estimate": -0.48841870686050043,
  "ci95": [
   -0.6608691187525548,
   -0.31596829496844603
  ]
 },
 "fusion_mean_PSNR_by_kind": {
  "identity": {
   "input": 100.0,
   "raw": 29.182610427556014,
   "const": 30.90513020223818,
   "V": 39.42512770483547
  },
  "negative": {
   "input": 36.82445153135511,
   "raw": 28.31648662902818,
   "const": 29.321495812545997,
   "V": 33.58236170857507
  },
  "reflection": {
   "input": 19.205134983207792,
   "raw": 24.197337504122224,
   "const": 23.774151071138444,
   "V": 23.70891879726172
  }
 }
}
```
