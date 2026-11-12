# Severity-guided fusion of deep outputs with the input

Released reflection-removal networks (DSRNet, Dong et al. 2021, Zhu et al. 2024) gain 1.4 to 3.2 dB PSNR on
real photographs. They also lose 6 to 9 dB in the pixels that need no change (|I − T| ≤ 5/255), and they make
9 to 29 % of real images worse than the input. The fusion step blends each network's output back with the
input under the control of a severity map:

    out = I + g(S) ⊙ (D − I) = (1 − g(S)) I + g(S) D,     g : [0,1] → [0,1] monotone non-decreasing

- Library: `src/rsgar/deep_fusion.py` (derivations in the module docstring)
- Script: `scripts/fit_deep_fusion.py` (`fit` and `apply` modes)
- Tests: `tests/test_deep_fusion.py` (about 6 s, no GPU outputs needed)
- Results: `results/deep_fusion/<run-name>/`

## Closed form

At a pixel, let d = D − I and e = T − I. Then ‖g d − e‖² = ‖d‖² (g − w*)² + const, with w* = ⟨e,d⟩/‖d‖².
Per severity bin (256 bins by default, centred on k/255 so that 8-bit maps are binned exactly), the sums
A = Σ‖d‖², B = Σ⟨e,d⟩, C = Σ‖e‖² and N are sufficient statistics (`FusionStats`). They give:

| Fit | Function | What it solves |
|---|---|---|
| best constant | `fit_constant` | clip(ΣB/ΣA, 0, 1) |
| isotonic g(S) | `fit_isotonic` | weighted isotonic regression of B/A on the bin centres, weights A, solution clipped to [0,1] |
| logistic g(S) = σ(a + bS), b ≥ 0 | `fit_logistic` | the exact binned quadratic loss, solved with L-BFGS-B from multiple starts |
| asymmetric isotonic / logistic | `fit_isotonic(..., asym_lambda, asym_tau)` | adds λ Σ A ρ(S) g², with ρ(S) = max(0, 1 − S/τ); this is still an isotonic regression (targets y/(1+λρ), weights A(1+λρ)) |
| 2-D monotone g(S1, S2) | `fit_isotonic_2d` | isotonic regression on a coarse grid under the product order (Dykstra), applied bilinearly |

The oracles need T and are for reporting only:
- `oracle_image_constant`: the best constant for each image;
- `oracle_pixel_weights`: clip(w*, 0, 1) at every pixel, the upper bound of any per-pixel blend;
- `oracle_image_gate`: the better of I and D for each image.

The fit script also reports `oracle_mask`, which keeps D inside the true mask and I outside it.

## Variants (`FusionVariant`, no ground truth at application time)

| Name in the script | Rule |
|---|---|
| `raw`, `input` | the network output, the input |
| `const`, `iso`, `logistic`, `iso_asym` | curve on S1 |
| `iso_smooth` | isotonic weights guided-filtered with the input's luminance as guide (radius 8, ε = 1e-3) |
| `colour_only`, `colour_iso`, `colour_iso_smooth` | per image, a robust per-channel affine map D→I fitted on the pixels with S1 < τ, applied to D before blending |
| `freq_low`, `freq_iso` | the Gaussian low-pass (σ = 16 px) of D − I is applied everywhere, and only the high-pass is gated |
| `s2_iso`, `max_iso`, `mean_iso`, `iso2d` | with `--severity2`: the second map alone, the pixel-wise max or mean of both maps, or the 2-D monotone fit |

The thresholds τ of the colour correction and of the asymmetric fit default to `q0.2`, the 20 % quantile of the
pixel distribution of S1 over all calibration images. It is computed from the maps alone (no ground truth),
resolved once, and frozen into the fit file. A fixed number in S units does not transfer between sources: Dong's
reflection map almost never goes below 0.05, while Zhu's location map has its median at 0.03.

Each variant's curve is fitted with the same closed form on its own gated change and target. For the frequency
split these are d ← high-pass and e ← e − low-pass.

## Protocol

1. `fit` runs on calibration data only, for example the synthetic calibration split (`data/deep_outputs/calib`,
   subset `synthetic_calib`, split `data/synthetic/calib`). It uses GroupKFold, grouped by the source photograph
   (`transmission_source`), or by `<subset>/<scene>` for real pairs. It reports out-of-fold per-image metrics
   with source-level paired differences and cluster-bootstrap CIs. It then writes `final_fit.json`, which holds
   every variant fitted on all images.
2. Freeze one variant (protocol freeze).
3. `apply --fit final_fit.json --variants <name>` runs once on each test set. It fits nothing: the network,
   severity source(s), curves and options all come from the fit file.

The summary's primary scope is `masked`, meaning the images with a non-empty mask. Identity images (I = T) are
reported separately, because their input PSNR is capped at 100 dB. Harm means a PSNR more than 1 dB below the
input's.

RSGAR's own severity maps can be passed as a folder (`--severity path/to/maps`, with files `<id>.npy` or
`<id>.png`). Do not fit them on `data/synthetic/calib`: RSGAR's estimator was calibrated on that split, so its
maps are in-sample there.

```bash
.venv/bin/python scripts/fit_deep_fusion.py fit --root data/deep_outputs/calib --subset synthetic_calib \
    --method dsrnet --severity dong2021_reflection --severity2 dsrnet --synthetic-split data/synthetic/calib
```

## Development results (dev1, out-of-fold) and the confirmatory choice

The guide is `S` = RSGAR's severity map (`results/replication/dev1/maps`); the per-kind tables are in
`results/deep_fusion/dev1_selection.md`.

**Composites only.** A severity-guided blend is not better than a constant blend for Zhu et al. (−0.06 dB, iso).
It costs about 0.4–0.5 dB against the raw network, because the networks also remove reflection where RSGAR's map
is low.

**All images.** When the 150 reflection-free hard negatives are included, the blend protects them:
- identity images go from 30.4 to 37.9 dB;
- all-image PSNR is +0.9 to +2.0 dB over the raw network;
- the harm rate falls from 17.6 % to 10.7 % (Zhu), 21.5 % to 16.0 % (DSRNet) and 30.4 % to 16.9 % (Dong).

**Choice of guide.** RSGAR's map is a better guide than Dong et al.'s reflection estimate. For Zhu, the all-image
gain over the raw network is +0.89 dB with RSGAR's map (`iso`) and +0.04 dB with Dong's map (`s2_iso`).

**Confirmatory choice.**
- Network: Zhu et al. 2024, the best all-image PSNR on dev1.
- Variant: `colour_iso`, the higher all-image PSNR of the two pre-planned variants `iso` and `colour_iso`.
- Tests: on the all-image population (`docs/PROTOCOL_V2.md`, family F). The composite-only numbers are reported
  descriptively.
