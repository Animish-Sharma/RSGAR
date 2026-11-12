# Severity maps for real photos: real-pair target and fine-tuning

Created 2026-11-12. Everything here was trained, tuned and selected on real **non-test** pairs only. No file of SIR2, Real20, Nature-test, OpenRR val 101–300 or the synthetic test split was read. The one exception: the prepare script hashed the `openrr_gatecal` and `openrr_test` files (SHA-256 and dHash) for the de-duplication check.

Detailed tables are in `summary_tables.md` and `eval_summary.md`, per-image numbers in `severity_per_image.csv`, `restoration_per_image.csv` and `pairs_per_image.csv`, and training logs in `r1/`, `r2/` and `r3/`.

## Outcome

- **Severity estimator for real photos: `models/severity_unet_real_r3.pt`.** It wins the selection rule fixed before training (score 0.247, against 0.252 for r2 and 0.260 for r1). It is also best on every ranking metric on both validation sets.
- **Its PLCC against the real target** rises from 0.211 to 0.326 on the held-out fold and from 0.445 to 0.562 on `openrr_dev`, compared with the synthetic-only network. The classical map scores 0.105 and 0.370.
- **The map is better, but restoration with it is not yet safe.** At the old operating point (floor 0.4, `dcp_power` 2), r3 is −0.49 dB against the input on `openrr_dev`. The fine-tuned maps flag more clean pixels and have lost the negative bias that the old floor relied on.
- The damage comes from 2–4 nearly reflection-free images, with input PSNR 31–43 dB, that lose 19–23 dB. Per-image medians are about 0 dB. Without its 3 worst images, r3 averages +0.01 dB.
- **This is an operating-point and gating problem, not a localisation problem.** Where the real target is ≥ 0.25, the fine-tuned maps gain +0.22 to +0.60 dB on `openrr_dev`, against +0.09 for the synthetic-only map.
- **Before any test-set run:**
  1. Choose r3's operating point again on non-test data.
  2. Calibrate the input-fallback safety gate on `openrr_gatecal`.

## Data (`data/real_train/`, `scripts/prepare_real_train.py`)

| Folder | Pairs | Role |
|---|---:|---|
| `nature_train` | 129 of 200 | training (block-held-out fold) |
| `zhang_train_pairs` | 24 | training (same fold) |
| `openrr_dev` | 100 | validation and selection |
| `openrr_gatecal` | 100 | reserved: gate calibration |
| `openrr_test` | 100 | reserved: one confirmatory look |

**De-duplication rule:** a pair is dropped if its mixture or transmission matches any of the 1,442 test files, by SHA-256 or by a 64-bit dHash within Hamming distance 6.
- 71 Nature-train pairs were dropped. All were dHash near-copies of Nature-test frames; none matched by SHA-256.
- Only 24 Zhang pairs were complete when the folders were built. Re-running the prepare script adds the pairs downloaded since.
- Nature-train holds many near-copies of its own frames. The validation fold therefore holds out contiguous blocks of 6 pairs (every 5th block), giving 123 training and 30 validation pairs.

## Real-pair severity target (`src/rsgar/real_severity_target.py`)

The target is built in four steps:
1. ECC affine registration on band-passed grey images, falling back to the identity.
2. Per-channel gain fit in linear RGB by trimmed least squares.
3. Structure (SSIM) term maximised over shifts within ±2 px.
4. The pair target's own formula, `S = max(A·L, V)`.

With all corrections off, it returns `pair_severity_target` exactly. The recipe was tuned greedily on 150 synthetic calibration pairs with simulated capture errors, then checked on 150 other pairs:

| Step (all capture errors at once) | PLCC | RMSE | FP_clean | bias |
|---|---:|---:|---:|---:|
| naive pair target | 0.727 | 0.254 | 0.548 | +0.17 |
| + registration | 0.950 | 0.084 | 0.126 | +0.03 |
| + gain fit | 0.962 | 0.051 | 0.013 | −0.01 |
| + shift-tolerant SSIM (final) | 0.963 | 0.048 | 0.009 | −0.01 |

As an oracle guide, the real target matches the old pair target: +2.24 vs +2.26 dB on the fold, and +1.41 vs +1.49 dB on `openrr_dev`.

## Fine-tuning (`scripts/train_severity_net_real.py`)

All runs start from `models/severity_unet.pt` and train on half-synthetic, half-real batches.

| Run | Change | Best step | Selection score | Fold PLCC | Dev PLCC | Dev AUROC-high |
|---|---|---:|---:|---:|---:|---:|
| synthetic-only | – | – | 0.313 | 0.211 | 0.445 | 0.814 |
| r1 | tail weight 1 | 900 | 0.260 | 0.296 | 0.504 | 0.842 |
| r2 | tail weight 4 | 1800 | 0.252 | 0.300 | 0.542 | 0.864 |
| r3 | tail 4 + EMA 0.998 + BN momentum 0.01 | 3900 | **0.247** | **0.326** | **0.562** | **0.873** |

## Restoration at the old operating point (Δ vs input, dB)

| Arm | Held-out fold | `openrr_dev` | Dev share > 1 dB worse | Dev worst image |
|---|---:|---:|---:|---:|
| classical (own operating point) | −0.45 | +0.17 | 1 % | −4.5 |
| synthetic-only | +0.04 | −0.31 | 8 % | −13.1 |
| r1 | +0.12 | −0.04 | 6 % | −8.3 |
| r2 | +0.23 | −1.17 | 15 % | −22.5 |
| r3 | +0.04 | −0.49 | 12 % | −22.8 |
| oracle, real target | +2.24 | +1.41 | 1 % | −1.7 |

## Limits

- The target was tuned on synthetic reflections, which are mostly defocused, so the structure term is barely exercised.
- The gain fit absorbs part of a uniform veil.
- OpenRR's ground truth is edited and globally brighter, so the target flags somewhat more there than the old pair target does.
- The held-out fold has only 30 pairs and is only approximately grouped by scene.
