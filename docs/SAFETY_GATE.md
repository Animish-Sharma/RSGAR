# Safety gate: the math behind `rsgar.safety_gate`

RSGAR always has an action that cannot harm: returning the input `x`. The gate decides per image, per source, per
pixel, or through one global blend strength whether to use the restoration `r` or fall back to `x`.
Conformal risk control (CRC) and Learn-then-Test (LTT) turn that fallback into finite-sample guarantees. The
harm score only has to rank the images: a weak score lowers coverage (the fraction of images restored) but never
breaks validity.

Notation: `ΔPSNR = PSNR(out, t) − PSNR(x, t)`. *Harm at margin δ* means `ΔPSNR < −δ`. Every threshold gate
restores **iff `score < τ`** (larger score = more harmful). So `τ = −∞` never restores, which is the safe end.

## 1. Conformal risk control (`crc_calibrate`)

Angelopoulos et al., *Conformal Risk Control*, ICLR 2024, [arXiv 2208.02814](https://arxiv.org/abs/2208.02814),
eq. 4 and Thm. 1. Take n calibration units with losses `L_i(λ) ≤ B`, each non-increasing in λ (larger λ = safer),
with `L_i(λ_max) ≤ α`. Set

    λ̂ = inf{ λ : n/(n+1) · R̂_n(λ) + B/(n+1) ≤ α },   λ̂ = λ_max if the set is empty.

Then `E[L_{n+1}(λ̂)] ≤ α`, jointly over the calibration set and the test unit, whenever the units are
**exchangeable**. The bound is tight to `2B/(n+1)` (Thm. 2).

- **Grid convention.** Loss-matrix columns run from the most permissive parameter to the safe end. For a
  threshold gate, pass the thresholds in descending order, ending with `−∞`.
- **Monotonicity comes from the fallback.** The input never harms, so every harm loss is 0 at the safe end
  ("exact-safe fallback", Joshi et al., [arXiv 2605.06479](https://arxiv.org/abs/2605.06479)). Non-monotone rows
  are replaced by their running maximum toward the safe end (CRC Corollary 1).
- **Any grid is valid.** For monotone losses, the CRC solution on a grid that contains the safe end is at least
  as conservative as the continuum solution, so its test loss is pointwise smaller. A coarse or data-dependent
  grid therefore costs coverage, not validity.

## 2. The concrete gates

| function | unit loss | guarantee |
|---|---|---|
| `crc_gate` | `1{s_i < τ}·1{harm_i}` | P(restored ∧ harmful) ≤ α (images exchangeable) |
| `crc_gate_clustered` | fraction of a source's images restored and harmful | E[per-source harmful fraction] ≤ α (only **sources** exchangeable) |
| `crc_gate_db` | `1{s_i<τ}·min((−ΔPSNR_i)₊, B_max)/B_max` | E[restored clipped dB loss] ≤ α_dB (image or source level) |
| `crc_beta`, `crc_beta_clustered` | `1{β > β*_i}` | P(harm at the global strength β̂) ≤ α |
| `crc_pixel_gate` | fraction of truly clean pixels restored and damaged (> ε) | E[fraction of clean pixels damaged] ≤ α |

- **Closed form of the image gate.** With `k = ⌊(n+1)α − 1⌋`, τ̂ is the (k+1)-th smallest score among the
  harmful calibration images. It is `−∞` if `k < 0` and `+∞` if fewer than k+1 images are harmful. At n = 1309,
  α = 0.05/0.02/0.01 gives k = 64/25/12.
- **dB-loss slack.** The dB-loss gate has slack `B_max/(n+1)` dB, which is 0.0076 dB at n = 1309.

**Blend strength β.** Let `out(β) = x + β·M⊙(r − x)`, `d = M⊙(r − x)` and `e = t − x`. The squared error is then
`SSE(β) = aβ² − 2bβ + c`, with `a = ‖d‖²`, `b = ⟨e, d⟩` and `c = ‖e‖²`. The harm event
`PSNR(out) < PSNR(x) − δ` is equivalent to `SSE(β) > c·10^{δ/10}`.

- **The harm set is an up-ray.** SSE is convex and `SSE(0) = c`, so the harm set on β ≥ 0 is the ray `β > β*`.
  The root is `β* = (b + √(b² + aε))/a` with `ε = c(10^{δ/10} − 1)`; for b < 0 the code uses the stable form
  `ε/(√(b²+aε) − b)`. β* is `+∞` if a = 0, or if the root lies outside `[0, β_max]`.
- **What the guarantee needs.** It requires an MSE-type loss on a fixed pixel set (not SSIM or LPIPS), and a
  restoration `r` and map `M` that do not depend on β.

## 3. Conditional harm rate: Learn-then-Test (`ltt_conditional_gate`)

`P(harm | restored)` is not monotone in τ, so CRC does not apply. LTT (Angelopoulos et al.,
[arXiv 2110.01052](https://arxiv.org/abs/2110.01052)) tests `H_τ: R(τ) > α` at each threshold. The p-value is
the exact binomial `P(Bin(n_τ, α) ≤ e_τ)` on the accepted subsample, which is ≤ δ exactly when the (1−δ)
Clopper–Pearson upper bound is ≤ α. The thresholds are tested in a fixed sequence from the most conservative,
stopping at the first non-rejection. Then `P(every certified τ has R(τ) ≤ α) ≥ 1 − δ` over the i.i.d.
calibration draw.

- **Fixed grid.** This is exact LTT. The grid must be fixed in advance, e.g. score quantiles of the fitting
  split.
- **Default rank grid.** The thresholds are calibration order statistics at fixed coverage ranks, never fewer
  than `ltt_min_accepted(α, δ)` = ⌈log δ / log(1−α)⌉ images. This is also exact if the scores are continuous and
  the too-risky thresholds form an up-ray. Given `N₁ = #{s ≤ τ*}`, the first false null is fixed, and its
  accepted labels stochastically dominate `Bin(r, α)`. The function docstring has the proof sketch.

## 4. Certificates and reporting

- `clopper_pearson_upper(e, n)` = `Beta⁻¹(conf; e+1, n−e)` (1 if e = n), the certification rule of SafeRestore
  ([arXiv 2609.03475](https://arxiv.org/abs/2609.03475)). At n = 120 it gives 2.47 %, 3.89 %, 5.15 %, 13.7 % and
  24.2 % for e = 0, 1, 2, 10, 21. It is valid only for a gate frozen before the certification images were seen.
- `noninferiority_mean` replaces TOST with a one-sided non-inferiority test: `H0: mean ΔPSNR ≤ −m`. With
  `groups`, the primary test is the source-level t test on the per-source means (K − 1 df). It also reports
  bootstrap bounds (from `evaluation.statistical_tests`) and a shifted cluster sign-flip p-value.
- `harm_rate_certificate` reports the image-level count, rate and CP bound. With `groups` it adds the mean of
  per-source harm fractions with t and bootstrap upper bounds, and the CP bound on "a source has any harm".
- `resplit_validity` repeats random calibration/validation splits inside the calibration pool, by source when
  `groups` is given. The mean realised risk must be ≤ α up to Monte-Carlo error. This holds exactly in
  expectation for a uniformly random split of any fixed pool, so it checks the implementation; it is the
  validation used by Angelopoulos et al., [arXiv 2202.05265](https://arxiv.org/abs/2202.05265).
- `risk_coverage_curve` / `augrc` give the generalized risk P(restored ∧ harmful) against coverage and its area
  (Traub et al., NeurIPS 2024, [arXiv 2407.01032](https://arxiv.org/abs/2407.01032)). The area equals
  `(1−AUROC)·p(1−p) + p²/2`, so the random gate scores p/2 and the oracle p²/2; `random_gate_curve` and
  `oracle_gate_curve` give these baselines.

## 5. Harm score

`harm_features(x, out, S, deep_out)` computes features that need no ground truth:

- severity percentiles, area fractions and largest connected component;
- change magnitude overall and in low-S regions;
- low-S change energy relative to gradient energy;
- correlation of S with 7×7 local texture;
- disagreement with a deep network.

`HarmScorer` fits either class-balanced logistic regression on `ΔPSNR < −δ` or boosted 10 %-quantile regression
of ΔPSNR. Its scores are rankings, not probabilities. Fit it on about 60 % of the calibration **sources** and
calibrate the gate on the other 40 %.

## Caveats

- **No transfer across domains.** No guarantee crosses from synthetic to real photographs: that is not covariate
  shift. Recalibrate on reserved real data.
- **One calibration per data split.** Running two calibrations in sequence on the same data, e.g. β and then τ,
  is not covered. Use disjoint sub-splits, or LTT with Bonferroni over a small joint grid.
- **Assumptions per level.** Image-level guarantees assume exchangeable images; with shared sources use the
  `*_clustered` / `groups` variants.

## 6. Scripts: fitting, recalibrating and applying a gate

`scripts/fit_safety_gate.py` works on *replication folders*: `per_image.csv` (rows `Input` and the gated method,
with `RMSE`, `PSNR`, `source`, `negative`), `outputs/rsgar/<id>.png` (the output to gate) and `maps/<id>.npy` (the
severity map behind the harm features).

| Mode | What it does |
|---|---|
| `fit --fit dev1 --cal dev2` | harm scorer on `--fit` (logistic or quantile, chosen by source-grouped CV AUGRC), τ by source-level CRC on `--cal`, resplit validity check |
| `recalibrate --gate G --cal X` | keeps the scorer of `G`, recomputes τ by CRC on `X` (e.g. the real pairs `openrr_gatecal`), writes a new gate file; the guarantee then refers to photographs exchangeable with `X` |
| `apply --gate G --split X` | applies a frozen gate, writes per-image rows; fits nothing |

- `--method` selects the gated output row (`RSGAR`, or `Fused` for a deep pipeline).
- A folder named `<split>__<tag>` reads the mixtures of `<split>`. For example, `dev1__zhu2024_colour_iso` is built by
  `scripts/fused_to_replication.py` from a fusion run with saved images.
- `--real-root` reads the mixtures of real-pair folders, downscaled with `--max-side` like the runs that made the outputs.
- `scripts/run_replication_real.py` writes the replication folder of RSGAR on real pairs.
