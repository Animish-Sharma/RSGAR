# Confirmatory replication: results

The protocol is `docs/PROTOCOL_V2.md`, frozen 2026-11-13 00:53 +05:30 with freeze SHA-256 `78768907…45e0c`
(`docs/PROTOCOL_V2_FREEZE.json`). The single run is `scripts/run_confirmatory.sh`, 00:55–02:14. Every step ran once,
and `scripts/freeze_protocol.py --check` passed before each one. There were no deviations.

The full output, with every hypothesis, the sensitivity analyses and the descriptive block, is in `analysis.md` and
`analysis.json`. This file summarises and interprets it.

## Outcome

| Family | Claim | Hypotheses | Result |
|---|---|---|---|
| P guidance | estimated severity beats constant strength | P1–P5 | **5 of 5 confirmed** |
| S no harm | gated RSGAR has a certified harm rate and still helps | S1–S4 | **4 of 4 confirmed** |
| F deep fusion | RSGAR's map as blend weight improves a deep network | F1–F4 | **4 of 4 confirmed** |
| G gated deep pipeline | the gate makes the deep network safe and keeps its gain | G1–G3 | **3 of 3 confirmed** |
| R real photographs | guidance and certified harm on 100 untouched pairs | R1–R5 | **R1 confirmed, R2 failed**, so R3–R5 were not tested |

17 of the 21 hypotheses were confirmed at family level α = 0.01 (family-wise error rate ≤ 0.05). One failed (R2), and
three (R3–R5) were not tested because of the fixed sequence.

## Synthetic confirm split

150 new COCO sources × 5 images, generated after the freeze; the unit is the source.

**Guidance (positives, n = 600 composites).**

| ID | Comparison | Mean difference [95 % CI] | p (one-sided) |
|---|---|---|---|
| P1 | RSGAR − S≡0.5, masked PSNR (v1's comparator) | **+0.78 dB** [0.61, 0.95] | 4.3e-16 |
| P2 | RSGAR − S≡0.5, full-image PSNR | +1.07 dB [0.92, 1.22] | 1.2e-29 |
| P3 | RSGAR − input, masked PSNR | +1.61 dB [1.45, 1.77] | 1.7e-44 |
| P4 | RSGAR − S≡0.25 (the tuning rule's constant), masked PSNR | +1.47 dB [1.30, 1.63] | 3.4e-39 |
| P5 | RSGAR − S≡0.75, full-image PSNR | +1.47 dB [0.97, 1.97] | 1.9e-08 |

- Sensitivity checks for P1 agree with the t-test:
  - sign-flip test p < 1e-5, at the Monte-Carlo floor;
  - Wilcoxon on source means p = 2.5e-16;
  - cluster-bootstrap CI [0.60, 0.94];
  - RSGAR wins on 81 % of the sources.
- The trade-off against S≡0.75 is as pre-registered. RSGAR is 0.74 dB lower in masked PSNR [−1.12, −0.36], and
  9.2 dB higher in low-severity regions [8.6, 9.8].
- The oracle severity map is still 1.72 dB above RSGAR in masked PSNR (19.69 vs 17.97 dB), so the estimator remains
  the bottleneck.

**No harm (all 750 images).** Harm means more than 1 dB worse than the input, or, for an image that needs no
change, changed beyond 42 dB.
- **S1:** gated RSGAR restored-and-harmful rate 4.8 % (36/750), certified upper bound 0.066 < 0.075.
  - Coverage is 74 %.
  - The ungated harm rate is 11.1 %.
- **S2:** gated RSGAR − input +0.86 dB on positives (ungated RSGAR +1.39 dB full-image).
- **S3:** harm is 6.3 points lower than ungated RSGAR.
- **S4:** harm is 20.1 points lower than S≡0.5.

Sensitivity of the S1 bound to the harm definition:

| Harm definition | Upper bound | Below the 0.075 margin? |
|---|---:|---|
| δ = 1 dB (pre-registered) | 0.066 | yes |
| δ = 0.5 dB | 0.073 | yes |
| any loss (δ = 0) | 0.094 | no |
| ε = 35 dB | 0.037 | yes |

The certificate is therefore specific to the 1 dB definition, as pre-registered.

**Deep fusion (Zhu et al. 2024, guide = RSGAR's map, `colour_iso`, all 750 images).**
- **F1:** guided − constant blend +1.34 dB [1.08, 1.60].
- **F2:** 5.6 points less harm than the raw network.
- **F3:** guided − raw network +3.53 dB outside the reflection mask.
- **F4:** guided − raw network +1.29 dB full-image.

The gain is entirely on reflection-free images. Mean PSNR by kind:

| Image kind | Raw network | Guided fusion |
|---|---:|---:|
| identity images | 29.2 dB | 39.4 dB |
| hard negatives | 28.3 dB | 33.6 dB |
| composites | 24.20 dB | 23.71 dB |

On composites alone, guided fusion is −0.07 dB against the constant blend [−0.22, +0.09] and −0.49 dB against the
raw network [−0.66, −0.32]. This is the cost that dev1 had shown, reported as pre-registered.

**Gated deep pipeline (Zhu raw output, gated on RSGAR's severity features with DSRNet as a second opinion).**
- **G1:** restored-and-harmful rate 4.8 % (36/750), bound 0.065 < 0.075.
  - Coverage is 70 %.
  - The raw network harms 17.3 %.
- **G2:** gated pipeline − input +4.01 dB on positives.
- **G3:** gated pipeline − gated RSGAR +3.15 dB on positives.

## Real photographs (`openrr_test`, OpenRR-5k val 201–300, never read before the run)

- **R1 confirmed.** RSGAR − S≡0.5, full-image PSNR: **+2.25 dB** [1.25, 3.26], p = 1.1e-5. The guidance claim holds
  on real photographs: the constant strength harms 79 % of them by more than 1 dB.
- **R2 failed.** Gated RSGAR, with τ recalibrated on `openrr_gatecal`, restored and harmed 16 of 100 photographs.
  The 99 % upper bound is 0.26, against a margin of 0.15. The real no-harm claim is **not** confirmed.
- **R3–R5 were not tested** (fixed sequence).

## Why R2 failed (exploratory, after the run)

`exploratory_after_R2.json`; nothing here changes a decision.

- **The test block is easier, so any change harms more often.** `openrr_test` has much lighter reflections than the
  two calibration blocks: mean input PSNR 31.6 dB, against 30.1 dB (`openrr_gatecal`) and 26.2 dB (`openrr_dev`).
  As a result, ungated RSGAR harms 24 % of the test photographs, against 11 % and 1 %, at −1.82 dB on average.
  Harm grows with how light the reflection is:

  | Input PSNR tercile | Range | Ungated harm | Restored and harmful |
  |---|---|---:|---:|
  | strong reflection | 21–29 dB | 9 % | 6 % |
  | middle | 29–33 dB | 27 % | 15 % |
  | light reflection | 34–55 dB | 36 % | 27 % |

- **The gate worked as a filter, but its threshold did not transfer.** It cut harmful outputs from 24 to 16. Its
  score distribution on test matched calibration (median −2.4 vs −1.7). The conformal guarantee assumes that the
  calibration and test photographs are exchangeable. Consecutive blocks of OpenRR's validation list are not.
- **Exploratory values of the untested hypotheses:**
  - R3: gated deep pipeline restored-and-harmful 11/100, bound 0.20 (would fail).
  - R4: guided fusion cuts the raw network's harm from 42 % to 12 % (would pass).
  - R5: gated deep pipeline − input +0.45 dB, p = 0.031 (would not pass at 0.01).
- **Lesson for a next protocol:**
  - calibrate τ on real photographs drawn from the same distribution as the test set (random, not consecutive,
    splits), or use a conditional guarantee stratified by reflection strength (Learn-then-Test, already in
    `rsgar.safety_gate.ltt_conditional_gate`);
  - pre-register real certificates per stratum.

## What this establishes

1. **The central claim is confirmed.** On 150 new sources, estimated severity beats constant strength. This holds
   against the pre-registered comparator S≡0.5 (masked and full-image), against the constant the tuning rule
   selects, and on full-image PSNR against S≡0.75. It holds on real photographs against S≡0.5.
2. **"No harm" is fixed on synthetic data.** It is now a certified rate (≤ 6.6 % at 99 % confidence, 1 dB harm)
   rather than a TOST, and the gated output still gains +0.86 dB over the input.
3. **RSGAR's severity map improves deep networks, and the gate makes them safe.** On synthetic data, guided fusion
   protects reflection-free images, at a 0.5 dB cost on composites. The gated deep pipeline gains 4.0 dB with a
   certified harm rate of at most 6.5 %.
4. **Real-photo safety is not established.** A gate calibrated on one block of OpenRR did not hold on another with
   lighter reflections. The real no-harm certificate needs distribution-matched calibration.

## Second look (not confirmatory)

`results/second_look/RESULTS.md`. The same frozen real pipelines were run on the 494 SIR2 / Real20 / Nature pairs,
which had been seen before.
- **RSGAR − S≡0.5:** +0.49 dB (p = 0.002). It is uneven across subsets, with −0.90 dB on SIR2 postcard.
- **Gated RSGAR:** 3.3 % restored and harmful, bound 0.065.
- **Gated deep pipeline:** 1.4 % restored and harmful, bound 0.056, at +0.69 dB over the input.
- **Raw network:** +2.91 dB with 7.3 % harm, so the OpenRR-fitted blend gives up most of the network's gain on these
  sets.

The real gates thus hold on these sets and failed on `openrr_test`: a real certificate is a property of the
calibration distribution, not of the method.
