# No-harm guarantees for RSGAR: risk-controlled gating, abstention and non-inferiority testing for image restoration

Scope: how to give a restoration pipeline a provable or well-supported "do no harm" property using per-image and per-region gating with distribution-free risk control. Covers how to choose the guarantee, how to state it, how to test it, and which signals can drive the gate. Project context (from the brief): per-pixel severity map S in [0,1]; output blended with input according to S; TOST no-harm test on low-severity-region PSNR fails (mean −1.7 dB); 21/120 synthetic test images get worse, 10 by >1 dB (worst −10 dB); 494 real photos slightly below input; 1309-image synthetic calibration split available; test split must never be used for tuning.

Notation used below: x = input, r = RSGAR candidate restoration, y = ground truth, ΔPSNR_i = PSNR(out_i, y_i) − PSNR(x_i, y_i), "harm at margin δ" = ΔPSNR_i < −δ. "Identity" = returning the input unchanged.

Method of verification: primary PDFs (CRC, LTT, RCPS, image-to-image RCPS, K-RCPS, PUQ, Wen et al., SafeRestore, Selective CRC, non-monotone CRC, risk-controlled post-processing, Quantile Risk Control, Pareto Testing, conformal selection, SGR, weighted conformal) were downloaded from arXiv and read as text; formulas below are transcribed from them. Numbers marked "computed" were computed in this session with scipy in the project venv.

---

## 1. Conformal risk control, Learn-then-Test and RCPS: exact procedures, assumptions, finite-sample guarantees, and how to pick λ for a per-image gate, a blend strength, or several λ at once

### Takeaway
Three tools cover everything needed. Conformal risk control (CRC) gives E[loss] ≤ α in expectation over calibration and test, for any bounded loss that is monotone in λ; it is a single formula. Learn-then-Test (LTT) gives P(risk ≤ α) ≥ 1−δ over the calibration draw for any loss, monotone or not, and any number of λ dimensions, via p-values plus family-wise error control. RCPS is the earlier monotone, high-probability special case. For RSGAR, returning the input is an "exact-safe fallback": it never harms. Because of that, the natural no-harm losses are monotone in a gate threshold. They are also monotone in a global blend strength, since MSE is convex in the blend weight (derived below). So the simplest valid gate is a few lines of numpy.

### Cited Findings

**Conformal risk control (Angelopoulos, Bates, Fisch, Lei, Schuster; arXiv 2208.02814 v4, 2025; ICLR 2024)**
- Setup: an exchangeable collection of random loss functions L_i: Λ → (−∞, B], i = 1..n+1, non-increasing in λ, where larger λ means more conservative output. λ_max = sup Λ must belong to Λ. — [CRC](https://arxiv.org/abs/2208.02814)
- Algorithm (eq. 4): with R̂_n(λ) = (L_1(λ)+…+L_n(λ))/n, choose λ̂ = inf{λ : (n/(n+1))·R̂_n(λ) + B/(n+1) ≤ α}, and set λ̂ = λ_max if the set is empty. — [CRC](https://arxiv.org/abs/2208.02814)
- Theorem 1: if L_i(λ) is non-increasing, right-continuous, L_i(λ_max) ≤ α, and sup_λ L_i(λ) ≤ B < ∞ almost surely, then E[L_{n+1}(λ̂)] ≤ α. — [CRC](https://arxiv.org/abs/2208.02814)
- The probability or expectation is over all n+1 points jointly (calibration and test), so the guarantee is marginal, not conditional on the calibration set. — [CRC](https://arxiv.org/abs/2208.02814)
- Theorem 2 (tightness): if the L_i are i.i.d., L_i ≥ 0 and continuous, then E[L_{n+1}(λ̂)] ≥ α − 2B/(n+1). The method is therefore tight up to O(1/n). — [CRC](https://arxiv.org/abs/2208.02814)
- Non-monotone losses (Sec. 2.4): Proposition 1 says that for any ε there is a non-monotone loss with E[L_{n+1}(λ̂)] ≥ B − ε. Corollary 1 restores validity by monotonizing, L̃_i(λ) = sup_{λ' ≥ λ} L_i(λ'), but this is "only powerful if the loss is near-monotone". — [CRC](https://arxiv.org/abs/2208.02814)
- Quantile risk control (Sec. 4.2): Quantile_β(L_{n+1}(λ̂_β)) ≤ α is equivalent to E[1{L_{n+1} > α}] ≤ 1−β. It is achieved by λ̂_β = inf{λ : (1/(n+1)) Σ 1{L_i(λ) > α} + 1/(n+1) ≤ 1−β} (Proposition 4). Unconditional control of CVaR is stated as an open problem. — [CRC](https://arxiv.org/abs/2208.02814)
- Multiple risks (Sec. 4.3, Proposition 5): to control E[L(λ; γ)] ≤ α(γ) for all γ simultaneously, take λ̂ = sup_γ λ̂_γ, the most conservative of the per-risk CRC thresholds. — [CRC](https://arxiv.org/abs/2208.02814)
- Adversarial risks (Sec. 4.4, Proposition 6): run CRC on L̃_i(λ) = sup_γ L_i(λ; γ). — [CRC](https://arxiv.org/abs/2208.02814)
- CRC differs from prior high-probability risk control (RCPS, LTT): "it has a guarantee in expectation". It also avoids loose uniform-concentration arguments. — [CRC](https://arxiv.org/abs/2208.02814)

**Learn then Test (Angelopoulos, Bates, Candès, Jordan, Lei; arXiv 2110.01052)**
- Definition 1: T_λ̂ is an (α, δ)-risk-controlling prediction if P(R(T_λ̂) ≤ α) ≥ 1−δ. The probability is over the i.i.d. calibration sample. "The reader can think of 10% as a representative value of δ." If the risk cannot be controlled at level α, the procedure abstains from returning a λ. — [LTT](https://arxiv.org/abs/2110.01052)
- Procedure: (1) take a finite grid Λ = {λ_1..λ_N}, with null hypotheses H_j: R(λ_j) > α; (2) compute a valid p-value p_j for each; (3) return Λ̂ = A(p_1..p_N) for an algorithm A that controls the family-wise error rate (FWER) at δ. — [LTT](https://arxiv.org/abs/2110.01052)
- Theorem 1: P(sup_{λ∈Λ̂} R(λ) ≤ α) ≥ 1−δ. Any λ ∈ Λ̂ can then be picked, including by maximizing another metric on the same data, "without concern about double-dipping". — [LTT](https://arxiv.org/abs/2110.01052)
- Proposition 1 (Hoeffding–Bentkus p-value for losses in [0,1]): p_j^HB = min( exp{−n·h1(R̂_j ∧ α, α)}, e·P(Bin(n, α) ≤ ⌈n R̂_j⌉) ), where h1(a,b) = a log(a/b) + (1−a) log((1−a)/(1−b)). For a binary loss, the paper uses "the exact binomial tail bound (the HB bound without the extra factor e)". — [LTT](https://arxiv.org/abs/2110.01052)
- FWER procedures:
  - Bonferroni rejects p_j ≤ δ/|Λ|.
  - Fixed-sequence testing orders hypotheses a priori (for example from most to least conservative λ), tests each at δ, and stops at the first non-rejection, with no multiplicity correction. A multi-start variant tests at δ/|J|.
  - Sequential graphical testing generalizes this.
  - For high-dimensional Λ, the ordering can be learned on a separate data split ("split fixed sequence testing", Appendix D). — [LTT](https://arxiv.org/abs/2110.01052)
- Multiple simultaneous risks (Proposition 6): use p_j = max_l p_{j,l} for H_j: "R_l(λ_j) > α_l for some l". — [LTT](https://arxiv.org/abs/2110.01052)
- Selective classification example (Sec. 3.2): predict only if confidence > λ. The risk is the error conditional on predicting, computed on the accepted subsample with the exact binomial tail p-value. — [LTT](https://arxiv.org/abs/2110.01052)
- Selective regression example (Sec. 3.3): a second model r̂(x) estimates the residual magnitude, and the method abstains when r̂(x) > λ. It controls MSE conditional on not abstaining, on MEPS (15,784 points) at α = δ = 0.1. — [LTT](https://arxiv.org/abs/2110.01052)

**RCPS (Bates, Angelopoulos, Lei, Malik, Jordan; arXiv 2101.02703) as used for images**
- Image-valued RCPS (Algorithm 2 of the image-to-image paper) handles monotone losses. Start at λ_max and decrease λ until the upper confidence bound exceeds α. The Hoeffding UCB is R̂⁺(λ) = (1/n) Σ L_i(λ) + sqrt(log(1/δ)/(2n)), and λ̂ = min{λ : R̂⁺(λ') ≤ α ∀ λ' ≥ λ}. The UCB "can [be] replace[d] with any valid upper-confidence bound". — [Image-to-image RCPS](https://arxiv.org/abs/2202.05265); original framework [RCPS](https://arxiv.org/abs/2101.02703)

**Several λ dimensions**
- Pareto Testing (Laufer-Goldshtein, Fisch, Barzilay, Jaakkola) has two stages. It splits calibration into D_opt and D_testing. Multi-objective optimization on D_opt finds a Pareto front of configurations, and LTT-style fixed-sequence testing on D_testing then runs along that front. This certifies (α, δ) control of several constraints while optimizing unconstrained objectives over many thresholds. — [Pareto Testing](https://arxiv.org/abs/2210.07913)
- K-RCPS controls risk with a K-dimensional λ (one per pixel group, K = 32 in experiments). It splits S_cal into S_opt, which solves a convex relaxation minimizing mean interval length, and S_RCPS, which certifies a 1-D scaling of that solution. — [K-RCPS](https://arxiv.org/abs/2302.03791)
- Non-monotone CRC on a finite grid (2026): plain CRC can still be valid when n is large relative to the grid size m. Excess risk above α scales as O(sqrt(log(m)/n)), which is minimax optimal. The analysis extends to importance weighting under distribution shift. — [CRC under non-monotone losses](https://arxiv.org/abs/2604.01502)

**Exact-safe fallback (directly relevant to "return the input")**
- Joshi, Wang, Hassani, Dobriban (2026) post-process a baseline policy. The new policy switches to a fallback where needed and maximizes agreement with the baseline subject to a risk constraint. A fallback is "exact-safe" if the violation event never occurs, ℓ(π_safe(x), y) < c for all x, y. Theorem 4.4 then gives E[L(Z_{n+1}; τ̂)] ≤ ε under exchangeability alone, because exact-safety restores monotonicity. For general fallbacks the expected excess risk is O(log n / n) under regularity conditions. — [Risk-controlled post-processing](https://arxiv.org/abs/2605.06479)

**Quantile and tail-type risks**
- Quantile Risk Control (Snell, Zollo, Deng, Pitassi, Zemel) bounds quantile-based risk measures of the loss distribution with high probability: expected loss, β-VaR, β-CVaR (the mean loss of the worst 1−β fraction) and VaR-intervals. It uses order statistics of the calibration losses rather than the mean alone. — [Quantile Risk Control](https://arxiv.org/abs/2212.13629)

### Inferences

**Why identity makes no-harm losses monotone.** All harm losses below are 0 when the input is returned, so L_i(λ_max) = 0 ≤ α holds trivially, satisfying CRC Theorem 1's condition. This is the "exact-safe fallback" situation of [Joshi et al.](https://arxiv.org/abs/2605.06479).

**(A) Per-image gate, joint harm rate (CRC).** Let g(x) be any harm score, with low meaning safe. Restore if g(x) < τ, otherwise return x. Use strict "<" so that L is right-continuous in λ = −τ. Define L_i(τ) = 1{g_i < τ}·1{ΔPSNR_i < −δ}; it is non-decreasing in τ.
- CRC (with λ = −τ and B = 1) reduces to: allowed harmful-and-restored calibration images k = ⌊(n+1)α − 1⌋. Set τ̂ = the (k+1)-th smallest score among harmful calibration images, or +∞ if there are ≤ k harmful images. If k < 0, never restore.
- Guarantee: P(restored ∧ ΔPSNR < −δ) ≤ α, marginally over calibration and test.
- With n = 1309 (computed): α = 0.05 allows k = 64 harmful-and-accepted calibration images; α = 0.02 allows 25; α = 0.01 allows 12.
- Non-harmful calibration images do not move the threshold. Only harmful ones do, plus n.

  ```python
  def crc_gate(score_cal, harm_cal, alpha):          # harm_cal: bool array, ΔPSNR < -δ
      n = len(score_cal); k = int(np.floor((n + 1) * alpha - 1))
      if k < 0: return -np.inf                       # never restore
      hs = np.sort(score_cal[harm_cal])
      return hs[k] if k < len(hs) else np.inf        # restore test image iff score < tau
  ```

**(B) Expected harm in dB (CRC with bounded loss).** Use L_i(τ) = 1{g_i < τ}·min(h_i, B), with h_i = max(0, −ΔPSNR_i) and B a clip such as 10 dB. Then τ̂ = sup{τ : Σ_i 1{g_i<τ} min(h_i,B) + B ≤ (n+1)ε}, and the guarantee is E[dB lost] ≤ ε. Because the B/(n+1) slack scales with B, a large clip costs coverage. With n = 1309 and B = 10 dB the slack is about 0.0076 dB, which is negligible.

**(C) Global blend strength β (CRC).** Let out(β) = x + β·M⊙(r − x) for a fixed weight map M (for example M = S). Then the error (x − y) + β·d is affine in β, so MSE_i(β) is a convex quadratic a_iβ² + 2b_iβ + c_i with c_i = MSE_in.
- Harm at margin δ means MSE_i(β) > c_i·10^{δ/10}, a threshold strictly above MSE_i(0).
- For a convex f with f(0) below a threshold, {β ≥ 0 : f(β) > threshold} is an upward ray. Proof: if f(β1) exceeds the threshold and β2 > β1 did not, convexity on [0, β2] gives a contradiction.
- So 1{harm_i(β)} = 1{β > β*_i}, with closed-form root β*_i = (−b_i + sqrt(b_i² + a_i ε_i))/a_i, where ε_i = c_i(10^{δ/10} − 1). Treat β*_i = +∞ if a_i = 0.
- CRC (λ = −β) gives β̂ = the (k+1)-th smallest β*_i (inclusive), with the same k as in (A).
- This holds for any convex per-image error (MSE, L1, region-restricted MSE). It does not hold for SSIM or LPIPS.
- It also fails if the restoration operator r itself depends on β. r must be computed once, with only the blend varying.

**(D) Per-region, per-pixel harm (CRC).** Restore pixel p only if Ŝ_p > τ_pix, using the fixed candidate value there. As τ_pix decreases, the restored set only grows, so any per-pixel harm indicator, or positive-part excess error, summed over a fixed pixel set is monotone.
- Example loss: L_i(τ) = (1/|C_i|) Σ_{p∈C_i} 1{Ŝ_p > τ}·1{|out_p − y_p| > |x_p − y_p| + ε}, where C_i is the set of truly low-severity pixels (known from the synthetic reflection layer).
- This is bounded by 1 and non-increasing in τ, so CRC gives "expected fraction of clean pixels damaged by more than ε ≤ α". It is the same structure as the false-negative-rate example in [CRC](https://arxiv.org/abs/2208.02814).
- Region-level MSE or PSNR (rather than a positive-part sum) is not monotone in τ_pix, because adding pixels can also improve the region.

**(E) Selective (conditional) harm rate, P(harm | restored) ≤ α.** This is not monotone in τ, so CRC does not apply directly.
- Use LTT: compute p_j = binom.cdf(e_j, n_acc,j, α) on the accepted subsample, then fixed-sequence test from the most conservative τ upward, stopping at the first p_j > δ. The guarantee is P(true conditional harm rate ≤ α) ≥ 1−δ.
- SGR (Section 3) is an equivalent older recipe.

**Which guarantee to choose.**
- The joint rate (A) matches the "do no harm on the deployed population" story and is the easiest to prove.
- The conditional rate (E) is what a user reads as "when it touches my photo, it rarely hurts". It needs more data, since its denominator is only the accepted images.
- The expected dB loss (B) is sensitive to the −10 dB tail. That is desirable here, because the brief says worst cases drive the failure.
- The pixel loss (D) answers the low-severity-region failure (−1.7 dB) directly.
- Reasonable primary choice: (A) + (D) with CRC at α = 0.05, δ = 1 dB, pre-registered. Report (E) and an LTT/PAC version (δ_conf = 0.1) as secondary.

**Several λ at once** (τ_img, β, τ_pix):
- Either fix β and τ_pix first on one calibration sub-split, then run CRC for τ_img on a disjoint sub-split.
- Or run LTT with Bonferroni or fixed-sequence testing over a small grid (for example 5×5×5 = 125 configurations, δ/125 per test with binomial p-values; n = 1309 is enough). The ordering can be learned on a sub-split, as in Pareto Testing or split fixed-sequence testing.
- Running two CRC calibrations sequentially on the same data is not covered by Theorem 1. Use disjoint splits.

### Gaps
- No paper was found that applies CRC or LTT specifically to single-image reflection removal.
- The convexity argument in (C) is my own derivation, not taken from a paper. It is elementary, but it should be stated as a lemma with proof in the report.
- Unconditional CRC for CVaR-type risks is listed as open in [CRC](https://arxiv.org/abs/2208.02814) Sec. 4.2. The high-probability version exists in [QRC](https://arxiv.org/abs/2212.13629).
- The exact Berk–Jones construction used by QRC was not transcribed; see the paper if a tail-quantile guarantee is wanted.

---

## 2. Applications to image-to-image problems (2022–2026): pixel intervals, diffusion models, masks, PSNR bounds, selective restoration

### Takeaway
Image restoration UQ has moved from per-pixel intervals (2022) to multi-dimensional or semantic risk control (2023–2025), conformal masks of trustworthy regions (2023–2025), and conformal bounds on PSNR and SSIM themselves (TMLR 2025). The closest analogue to an abstaining enhancer is SafeRestore (2026), a selective-restoration protocol: rank candidate outputs including the raw input, tune a gate on one split, certify it on a disjoint split with Clopper–Pearson bounds. It honestly reports that simple policies pass more often than the adaptive one, and that removing the raw-input action eliminates all passes.

### Cited Findings
- **Image-to-image regression with distribution-free UQ** (Angelopoulos, Kohli, Bates, Jordan, Malik, Alshaabi, Upadhyayula, Romano, 2022):
  - Per-pixel intervals T_λ(X)_(m,n) = [f̂ − λ·l̃, f̂ + λ·ũ], with an (α, δ)-RCPS guarantee that at least 1−α of ground-truth pixels fall inside with probability 1−δ.
  - Four heuristics compared: quantile regression, MC dropout, residual magnitude, softmax. "Quantile regression consistently leads to the best performance … often by a large amount."
  - Setup: α = δ = 0.1, 1000-value λ grid, 8-layer U-Net. Applications: quantitative phase microscopy, accelerated MRI, super-resolution TEM. Also introduces "size-stratified risk" to detect intervals that fail systematically on hard pixels. Code: github.com/aangelopoulos/im2im-uq.
  - [Source](https://arxiv.org/abs/2202.05265)
- **K-RCPS** (Teneggi, Tivnan, Stayman, Sulam, ICML 2023): entrywise-calibrated intervals for samples from any diffusion model, plus control of a risk relative to the ground truth with minimal mean interval length. It is a convex-optimization generalization of RCPS for multidimensional λ, demonstrated on face denoising and abdominal CT. — [K-RCPS](https://arxiv.org/abs/2302.03791)
- **PUQ** (Belhasin, Romano, Freedman, Rivlin, Elad, TPAMI 2024): uncertainty regions along principal components of the empirical posterior, capturing spatial correlation, with guaranteed inclusion at user-set confidence. Uncertainty volumes are reported as about ×10 smaller in super-resolution and inpainting, and about ×100 in colorization, versus im2im-uq and Conffusion. — [PUQ](https://arxiv.org/abs/2305.10124)
- **Conformal prediction masks** (Kutiel, Cohen, Elad, Freedman, Rivlin; TML4H/ICLR 2023 workshop; arXiv version "What's Behind the Mask"): given any recovery model, compute a mask such that a chosen divergence between the masked reconstruction and the masked truth is below a risk level with high probability. The mask marks reliable regions, and the method is agnostic to the distance used (LPIPS possible). — [arXiv 2211.15211](https://arxiv.org/abs/2211.15211); [workshop listing](https://mlanthology.org/iclrw/2023/kutiel2023iclrw-conformal)
- **Conformal bounds on full-reference IQ** (Wen, Ahmad, Schniter, TMLR 2025):
  - Combines conformal prediction with approximate posterior sampling to bound PSNR, SSIM, LPIPS and DISTS of a recovery when the truth is unknown, holding with probability ≥ 1−α under exchangeability.
  - Gives a non-adaptive bound (calibration only) and adaptive "quantile" and "regression" bounds. Tested on FFHQ denoising and fastMRI knee. Code: github.com/jwen307/quality_uq.
  - [Wen et al.](https://arxiv.org/abs/2505.09528); venue: [TMLR 2025](https://mlanthology.org/tmlr/2025/wen2025tmlr-conformal)
  - A secondary summary reports adaptive bounds tighter than non-adaptive, with the quantile bound comparable to the regression bound. — [Moonlight review](https://www.themoonlight.io/review/conformal-bounds-on-full-reference-image-quality-for-imaging-inverse-problems) (secondary)
- **SafeRestore** (Yang & Wang, arXiv Sept 2026), the closest "abstaining restoration" precedent:
  - Actions are the measured raw display, five restorations, and review. Class-balanced logistic models give two ranking scores per action: evidence-loss risk and excess-activation risk. These are ranking scores, not calibrated probabilities.
  - Calibration inventory split about 30% tuning and 70% certification by identifier hash. On tuning, the largest score prefix with ≥ 15 accepted images, ≥ 15 accepted positives, and empirical risk ≤ 0.5·α is chosen. The half-target margin "is a heuristic … it has no coverage guarantee".
  - The fixed gate is certified once with one-sided Clopper–Pearson upper bounds, U(e, n; γ) = Beta⁻¹(1−γ; e+1, n−e) and U = 1 if n = 0. It uses a Bonferroni split δ/2 across two endpoints, with α_loss = α_act = 0.15 and δ = 0.10.
  - Proposition 1 bounds false certification by δ for one policy fixed before certification, under an image-level i.i.d. working model.
  - "Policy-family boundary": choosing whichever of five separately certified seeds passes would give 5δ = 0.50, not 0.10.
  - Results (4,591 Carinthia-S images): the primary all-action policy passes 1/5 repetitions (12.0% ± 26.9% pass-gated test coverage). Fixed bicubic and reduced variants pass more often. "Removing raw eliminates all passes." Removing a forward-consistency feature raises passes from 1/5 to 3/5.
  - On reserved morphologies (shift), evidence-loss incidence rises to 81.1–90.3%. Stated contribution: "an auditable … framework … not a claim that adaptive routing outperforms simpler policies".
  - [SafeRestore](https://arxiv.org/abs/2609.03475)
- **Sem-CRC** (Teneggi, Stayman, Sulam, MICCAI 2025): conformal risk control for CT reconstruction with semantically structured (per-organ) risk control. It reports tighter intervals with valid coverage on real CT. — [MICCAI 2025](https://papers.miccai.org/miccai-2025/0170-Paper2001.html); [arXiv 2503.00136](https://arxiv.org/html/2503.00136)
- **Image super-resolution with guarantees via conformalized generative models** (Adame, Csillag, Goedert, NeurIPS 2025): conformal "confidence masks" showing where a black-box generative SR output can be trusted, with guarantees on fidelity error control. Seen via the OpenReview page and search snippet only; not read in full. — [OpenReview](https://openreview.net/forum?id=cl4PCrKrc5)
- **Selective Conformal Risk Control** (Xu, Guo, Wei, 2025/2026): a two-stage approach that abstains on low-confidence inputs and applies CRC to the accepted subset. SCRC-T (transductive) is exact finite-sample; SCRC-I (inductive) is PAC-style, slightly more conservative but more practical. — [SCRC](https://arxiv.org/abs/2512.12844)

### Inferences
- For RSGAR the two most transferable templates are:
  - SafeRestore's rank → tune → certify protocol (per-image gate, raw input in the action set, Clopper–Pearson certification on a disjoint split).
  - Kutiel-style conformal masks, i.e., per-region abstention. Restore only inside a mask whose clean-region damage is risk-controlled, which is loss (D) in Section 1.
- Wen et al.'s "non-adaptive bound" is a one-line baseline for ΔPSNR rather than PSNR: the conformal lower quantile of calibration ΔPSNR. If even that is below −δ, an always-on RSGAR cannot claim no-harm at level α, and a gate is required.
- SafeRestore's negative result is a useful precedent for honest reporting in a course project. A gate that rarely passes, or passes only with low coverage, is a legitimate finding. Keeping the identity action is essential.

### Gaps
- Conffusion (Horwitz & Hoshen, 2022) is mentioned only as a PUQ baseline; not read.
- No 2024–2026 paper was found on conformal or risk-controlled reflection removal, dehazing or deraining specifically.
- "Occupancy-based Quantile Risk Control" (arXiv 2609.03104) appeared in search but was not read.

---

## 3. Selective prediction and selective regression (Geifman & El-Yaniv and successors), confidence-based abstention, and reporting risk–coverage curves

### Takeaway
Selective prediction gives a ready-made vocabulary: coverage (fraction of inputs acted on), selective risk (risk among accepted inputs), the risk–coverage curve, and a guaranteed-risk calibration step. Geifman & El-Yaniv's SGR algorithm already provides "selective risk ≤ r* with probability 1−δ" through an exact binomial bound, and LTT generalizes it. For reporting, AURC has known flaws. AUGRC (NeurIPS 2024), the area under the generalized risk–coverage curve, measures the average rate of undetected failures. That matches the joint-harm guarantee (A) in Section 1.

### Cited Findings
- Risk–coverage view: coverage is the probability mass accepted, selective risk is the risk on accepted examples, and "the entire performance profile … can be specified by its risk-coverage curve". — [Geifman & El-Yaniv 2017](https://arxiv.org/abs/1705.08500)
- SGR algorithm (Algorithm 1):
  - Sort the calibration set by the confidence κ_f.
  - Binary-search the threshold over k = ⌈log₂ m⌉ iterations. At each candidate, compute the empirical selective risk and the bound b* = B*(r̂, δ/⌈log₂ m⌉, accepted set).
  - B* solves Σ_{j=0}^{m·r̂} C(m,j) b^j (1−b)^{m−j} = δ, an exact binomial inversion due to Gascuel & Caraux (1992), "the tightest possible".
  - Theorem 3.2: P(∃i: R(f|P_gi) > b*_i) < δ.
  - [SGR](https://arxiv.org/abs/1705.08500)
- Headline SGR result: 2% top-5 ImageNet error guaranteed with probability 99.9% at almost 60% coverage. — [SGR](https://arxiv.org/abs/1705.08500)
- LTT reframes selective classification and selective regression (abstain when the predicted residual is large) as risk control with exact binomial or HB p-values on the accepted subsample (Sections 3.2 and 3.3). — [LTT](https://arxiv.org/abs/2110.01052)
- Traub et al. (NeurIPS 2024):
  - AURC "rests on selective risk, which is not suitable for aggregation over rejection thresholds".
  - The proposed AUGRC "can be directly interpreted as the average risk of undetected failures".
  - Across 6 datasets and 13 confidence scoring functions, it changes metric rankings on 5 of 6 datasets.
  - [Traub et al.](https://arxiv.org/abs/2407.01032); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/047c84ec50bd8ea29349b996fc64af4b-Abstract.html)
- SafeRestore reports risk–coverage curves on the certification role, with coverage reported separately per population and the endpoint denominators kept distinct. — [SafeRestore](https://arxiv.org/abs/2609.03475)
- Conformal selection (Jin & Candès, "Selection by prediction with conformal p-values"):
  - Screens test units whose unobserved outcome exceeds a threshold c_j, controlling the FDR (expected proportion of false selections).
  - Uses a monotone score V (for example V(x,y) = y − μ̂(x)) and conformal p-values p_j = [Σ_i 1{V_i < V̂_{n+j}} + (1 + Σ_i 1{V_i = V̂_{n+j}})·U_j]/(n+1), with V̂_{n+j} = V(X_{n+j}, c_j). It then applies Benjamini–Hochberg at level q.
  - Theorem 2.3 gives FDR ≤ q under i.i.d. calibration and test data.
  - [Jin & Candès](https://arxiv.org/abs/2210.01408)

### Inferences
- **Mapping for RSGAR.**
  - Coverage = fraction of images (or of pixels) where RSGAR's output is used.
  - Selective harm rate = harm among restored images.
  - Generalized risk (Traub) = harm among all images = P(restored ∧ harm), exactly CRC loss (A).
  - Conformal selection (cfBH) with outcome ΔPSNR, threshold c = −δ and score V = ΔPSNR − μ̂(x) gives "expected fraction of restored images that are harmed ≤ q" for a batch of test images. That is a selective guarantee in expectation, an alternative to LTT's PAC version.
- **Report three curves on held-out data:**
  1. Harm-rate–coverage, for both selective and generalized harm.
  2. Mean-ΔPSNR–coverage.
  3. The same curves under the oracle ordering (sorted by true ΔPSNR) and under a random gate.

  The gap between the learned gate and the oracle shows predictor quality; the gap to random shows whether the gate does anything. Mark the certified operating point and its Clopper–Pearson bound.
- **CPU feasibility.** SGR, LTT-binomial and CRC are all O(n log n) on per-image scalars (sort plus scipy.stats.binom). cfBH is about 20 lines of numpy. None needs a GPU.

### Gaps
- I did not find a selective-regression paper that targets image quality gain specifically, beyond SafeRestore and Wen et al.
- The exact AUGRC formula was not transcribed; see [Traub et al.](https://arxiv.org/abs/2407.01032).

---

## 4. Signals that predict harm per image (and per region) without ground truth, and how to train a harm predictor on calibration data

### Takeaway
The guarantee does not depend on how good the harm predictor is. Calibration (CRC, LTT or Clopper–Pearson) makes any score valid, and a weak score simply yields low coverage. The predictor's job is to rank images by risk. The best-supported pattern is a low-capacity model on a few interpretable features, fitted on one calibration sub-split and certified on another:
- class-balanced logistic regression, as in SafeRestore;
- or quantile regression of the gain, as in Angelopoulos et al. and Wen et al.

For reflection removal I found no validated no-reference IQA (NR-IQA) metric that predicts harm. The only reflection-specific number found is a self-reported correlation for a new metric.

### Cited Findings
- Abstention scores used in risk-controlled selective regression: a second model r̂(x) estimates the residual magnitude of the main model, and the method abstains when r̂(x) > λ. — [LTT](https://arxiv.org/abs/2110.01052)
- Among per-pixel uncertainty heuristics (quantile regression, MC dropout, residual magnitude, softmax), quantile regression gave the best calibrated intervals, "often by a large amount". — [Image-to-image RCPS](https://arxiv.org/abs/2202.05265)
- SafeRestore's harm predictor:
  - Class-balanced logistic models on six detector and consistency features per (image, action) produce ranking scores that are explicitly "not calibrated probabilities". Validity comes only from certification.
  - The action with the smallest score is returned only below the fixed gate.
  - Removing the forward-consistency feature raised certificate passes from 1/5 to 3/5, and restricting the action pool to interpolation also helped. Lower-capacity policies were more robust.
  - [SafeRestore](https://arxiv.org/abs/2609.03475)
- Wen et al. obtain adaptive (per-image) FRIQ bounds by drawing approximate posterior samples, computing the metric between the recovery and each sample, and conformalizing that estimate (quantile or regression bound). The conformal step keeps the bound valid even when the estimate is biased. — [Wen et al.](https://arxiv.org/abs/2505.09528)
- Conformal selection works with any monotone score built from a fitted predictor μ̂(x) of the outcome (for example V = y − μ̂(x)), so a regression of ΔPSNR on features can be plugged in directly. — [Jin & Candès](https://arxiv.org/abs/2210.01408)
- Reflection-removal metric evidence:
  - A diffusion-based SIRR paper reports its own no-reference "RAM" score at Pearson 0.85 with human judgments on SIR², versus PSNR 0.76, SSIM 0.79 and LPIPS 0.81. This is self-reported, from a search snippet, and not verified in full text. — [arXiv 2412.20466](https://arxiv.org/abs/2412.20466)
  - The NTIRE 2026 in-the-wild SIRR challenge relied on a user study by five experienced practitioners rather than an NR metric (snippet). — [NTIRE 2026 SIRR](https://arxiv.org/abs/2604.10321)

### Inferences
- **Candidate features.** All are computable on CPU from x, r, Ŝ and the output. They are proposals, not validated in the literature for SIRR.
  - Severity-map statistics: mean, 50th/90th/99th percentile of Ŝ, area fraction with Ŝ > 0.3/0.5, spatial entropy, and the largest connected component.
  - Texture/false-positive indicators, given the brief's finding that false positives occur on textured or smooth scenes: correlation between Ŝ and local gradient magnitude or local variance, the fraction of Ŝ mass on high-texture pixels, and global gradient energy.
  - Change magnitude: ‖out − x‖²/‖x‖² overall, and inside Ŝ < 0.2 ("residual energy in supposedly clean areas"). Also high-frequency energy removed: the difference in Laplacian energy between x and out.
  - Method disagreement: ‖RSGAR(x) − DSRNet(x)‖, ideally restricted to Ŝ-low regions, and disagreement across RSGAR strengths or operators.
  - NR-IQA deltas: BRISQUE or NIQE of the output minus that of the input. These are optional; implementations are in OpenCV-contrib or pyiqa, which is torch-based but CPU-capable. Treat them as weak features, given the lack of SIRR validation.
- **Targets.**
  - (i) Binary harm_i = 1{ΔPSNR_i < −δ}, with sklearn LogisticRegression(class_weight='balanced') as in SafeRestore.
  - (ii) ΔPSNR_i via HistGradientBoostingRegressor(loss='quantile', quantile=0.1), or linear quantile regression (sklearn QuantileRegressor), conformalized to a lower bound LB_i. Restore if LB_i ≥ −δ. This gives P(restored ∧ ΔPSNR < LB) ≤ α by split-conformal coverage, and it is the gain-space analogue of Wen et al.
  - (iii) Region-level: the per-pixel harm map 1{|out_p−y_p| > |x_p−y_p| + ε} regressed on local features gives a per-pixel risk score for gate (D).
- **Splitting the 1309 calibration images.** Use roughly 60% (785) for fitting features and the model, and 40% (524) for CRC or LTT calibration. If β or τ_pix are also tuned, use a third split. Group-split by source background or reflection image if the synthetic generator reuses layers; otherwise exchangeability is optimistic.
- **Avoid two traps.** First, do not choose features, models or seeds by looking at certification-split results; SafeRestore's "policy-family boundary". Second, do not reuse the per-image PLCC-0.53 severity estimator's training images as calibration data.

### Gaps
- No primary source found that validates NIQE, BRISQUE, MUSIQ or CLIP-IQA as predictors of harm for reflection removal or other restoration outputs. The PIPAL dataset (Gu et al., ECCV 2020) is commonly cited for NR-IQA failures on GAN-restored images, but it was not verified in this session.
- No paper found on "learned harm predictors" for SIRR specifically; feature choices above are inferences.

---

## 5. Distribution shift (synthetic calibration → real photos): weighted conformal, covariate shift, recalibration, and what can honestly be claimed on real photos

### Takeaway
A distribution-free guarantee holds only for test data exchangeable with the calibration data. Synthetic-to-real is not covariate shift: the reflection formation model differs, so P(harm | features) differs. Weighted conformal or CRC therefore has no formal justification there. Honest options, in order of strength:
1. Recalibrate or certify on a held-out real subset, for a guarantee about real photos from the same pool, under an image- or scene-level i.i.d. assumption.
2. Report the real-photo harm rate descriptively, with a Clopper–Pearson bound, and explicitly say no guarantee transfers.
3. Treat weighted CRC or a total-variation (TV) bound as a sensitivity analysis only.

### Cited Findings
- **Weighted CRC.** If P_test ≪ P_train with known bounded w = dP_test/dP_train, running CRC on w·L controls test risk (Sec. 4.1). Under pure covariate shift, P(Y|X) unchanged, use λ̂(x) = inf{λ : [Σ_i w(X_i)L_i(λ) + w(x)B]/[Σ_i w(X_i) + w(x)] ≤ α}, with Proposition 2 giving validity even for unbounded w. An unknown w "can be estimated, up to a multiplicative factor … by any probabilistic classification algorithm", but "the full investigation of weighted conformal risk control with an estimated covariate shift" is left for future work. — [CRC](https://arxiv.org/abs/2208.02814)
- **TV bound** (Proposition 3): for arbitrary shifts, unweighted CRC satisfies E[L_{n+1}(λ̂)] ≤ α + B·Σ_i TV(Z_i, Z_{n+1}), with the risk stated as degrading through total variation. — [CRC](https://arxiv.org/abs/2208.02814)
- **Weighted conformal prediction** (Tibshirani, Barber, Candès, Ramdas 2019):
  - Weight each calibration point's conformity score by the likelihood ratio w(X_i) = dP̃_X/dP_X (Corollary 1); a w known only up to proportionality suffices (Remark 3).
  - In experiments w is estimated by a classifier (logistic regression or random forest) distinguishing train from test covariates, using the odds P(C=1|x)/P(C=0|x).
  - Weighting reduces the effective sample size, and the paper discusses the heuristic ESS formula.
  - [Weighted CP](https://arxiv.org/abs/1904.06019)
- **Non-monotone CRC theory** also extends to importance-weighted shift. — [arXiv 2604.01502](https://arxiv.org/abs/2604.01502)
- **Wen et al., distribution-shift study in MRI.**
  - Setup: calibration on centre knee slices, testing at slice offsets l = 0..10, 70/30 random splits, 10,000 Monte Carlo trials, α = 0.1. Coverage was met at l = 0. For l > 0 it varied by metric (LPIPS coverage decreased slightly), and the bounds were "quite robust to small distributional shifts with only a minor loss in coverage for certain metrics".
  - They recommend recalibrating when the domain changes (for example knee → brain, or another scanner manufacturer). One "could select a more conservative α" under small shifts. Distributionally robust CP (Tibshirani 2019; Barber et al. 2023; Cauchois et al. 2024) works largely through that mechanism.
  - [Wen et al.](https://arxiv.org/abs/2505.09528)
- **SafeRestore's "sampling and transport boundary".** The certificate is a repeated-sampling statement under an image-level i.i.d. working model whose physical independence "cannot be audited". On reserved (shifted) morphologies, evidence-loss incidence rose to 81.1–90.3%. On another dataset (KolektorSDD) certification was impossible for lack of competence and positives. — [SafeRestore](https://arxiv.org/abs/2609.03475)

### Inferences
- **Why weighting is not justified here.** Weighted CP and CRC assume P(harm | X) is the same in both domains. Synthetic SIRR data (alpha-blended or physically simulated reflections) and real glass photos differ in the mechanism linking features to harm: ghosting, refraction, colour of the reflection, and real-world misalignment of ground truth. So the covariate-shift assumption is likely violated, and weights estimated by a synthetic-vs-real classifier would be extreme. Real photos are easy to tell apart, so ESS would collapse. Use weighting only as a sensitivity analysis.
- **Recalibrate on real data.** Of the 494 real pairs, randomly or scene-group-split about half (≈247) to calibrate the gate (CRC or LTT) and half (≈247) to certify. The claim then reads: "for real photos drawn like those in {datasets}, P(restored ∧ ΔPSNR < −δ) ≤ α".
  - Computed: with n = 247, CRC at α = 0.05 allows k = 11 harmful-accepted images; at α = 0.02, k = 3.
  - Certification with 0/247 harmful gives a one-sided 95% Clopper–Pearson upper bound of 1.21%; 5/247 gives 4.21%; 10/247 gives 6.77%.
  - If the real sets contain several photos per scene or glass pane, split by scene, or the i.i.d. assumption is wrong.
- **Fallback if no real recalibration is wanted.** State: "The gate is calibrated on synthetic data; its guarantee covers the synthetic test distribution only. On 494 real photos we observe e harmful restorations (one-sided 95% Clopper–Pearson upper bound U); this is an empirical check, not a guarantee." Computed reference bounds for n = 494: 0 → 0.60%, 5 → 2.12%, 10 → 3.41%, 20 → 5.83%.
- **Conservative α as a heuristic.** Calibrating at a stricter α on synthetic data (for example 0.02 to target 0.05 on real) is in the spirit of Wen et al.'s remark, but it carries no guarantee unless a TV or f-divergence radius is assumed.

### Gaps
- No paper found that studies conformal or risk-controlled guarantees for synthetic-to-real transfer in reflection removal or other restoration.
- Barber et al. 2023 ("beyond exchangeability") and Cauchois et al. 2024 (f-divergence-robust conformal) were seen only as citations inside Wen et al.; their exact procedures were not read.
- Whether the project's 494 real photos have scene-level duplication was not checked here.

---

## 6. How to phrase and statistically test a non-inferiority or no-harm claim: one-sided non-inferiority vs TOST, choosing the margin δ in dB, and per-image harm rate with an exact binomial (Clopper–Pearson) bound

### Takeaway
"Do no harm" is a one-sided non-inferiority question, not an equivalence question. TOST also requires the method to be "not better", which a restoration method should not need to show. Test it two ways.
- Per-image harm rate: certify P(ΔPSNR < −δ) ≤ α with an exact one-sided Clopper–Pearson bound on the untouched test split.
- Mean difference: a paired one-sided non-inferiority test, mean ΔPSNR > −δ, using a lower confidence bound.

The margin δ must be pre-specified. Regulatory guidance sets the margin as a fraction of the established benefit (M1/M2). Here the reference is the identity, whose benefit is zero by definition. So δ should be justified by perceptibility or by a fraction of RSGAR's own in-reflection gain, and reported at several values.

### Cited Findings
- FDA's final guidance "Non-Inferiority Clinical Trials to Establish Effectiveness" (Nov 2016):
  - M1 is the entire effect of the active control versus placebo.
  - M2, the margin actually used, is the largest clinically acceptable loss, a fraction of M1. Choosing M2 < M1 is generally desirable.
  - Industry criticized the M2 definition as vague, and FDA kept it in the final version.
  - [FDA guidance (copy hosted by BIDMC)](https://anesthesia.bidmc.harvard.edu/CARE/Documents/CARE_articles/FDA%20Guidance/Non-inferiority%20trials.pdf); commentary: [Pink Sheet](https://pink.pharmaintelligence.informa.com/PS119534/Final-Guidance-On-NonInferiority-Studies-Lacks-IndustrySought-Changes), [Rho](https://www.rhoworld.com/?p=2681)
- A vendor summary (less authoritative) describes M1 as the lower 95% confidence bound of the historical effect, with a preserved fraction often f = 0.5 for serious endpoints. — [MetricGate](https://metricgate.com/docs/non-inferiority-margin-fda/)
- One-sided Clopper–Pearson upper bound as used for image-restoration certification: U(e, n; γ) = Beta⁻¹(1−γ; e+1, n−e), with U = 1 when n = 0 or e = n. Pass if U ≤ α. Split δ by Bonferroni across endpoints. A certificate is valid only for a policy fixed before certification. — [SafeRestore](https://arxiv.org/abs/2609.03475)
- Exact binomial inversion as the tightest bound for an error rate from n i.i.d. samples. — [Geifman & El-Yaniv (citing Gascuel & Caraux 1992)](https://arxiv.org/abs/1705.08500)
- TOST: equivalence is concluded when two one-sided tests against the lower and upper equivalence bounds both reject, equivalently when the (1−2α) CI lies inside the bounds. — [Lakens 2017, "Equivalence Tests: A Practical Primer"](https://doi.org/10.1177/1948550617697177)
- Repeated-split validation of conformal guarantees is standard practice:
  - Angelopoulos et al. plot histograms of realized risk over several calibration/test resamplings. — [Image-to-image RCPS](https://arxiv.org/abs/2202.05265)
  - Wen et al. use 10,000 Monte Carlo trials. — [Wen et al.](https://arxiv.org/abs/2505.09528)
- Computed this session (scipy.stats.beta / binomtest(...).proportion_ci(method='exact'), project venv), one-sided 95% Clopper–Pearson upper bounds:
  - n = 120 test images: 0 harmful → 2.47%; 1 → 3.89%; 2 → 5.15%; 3 → 6.33%; 5 → 8.56%; 10 → 13.73%; 21 → 24.21%. The current RSGAR's 21/120 (any loss) and 10/120 (>1 dB loss) therefore give upper bounds of 24.2% and 13.7%.
  - Minimum n with zero failures to certify ≤ 10% / 5% / 2% / 1% at 95%: 29 / 59 / 149 / 299 images.
  - n = 1309: 13 → 1.57%; 30 → 3.10%; 50 → 4.81%.

### Inferences
- **Why TOST fails as the no-harm test.** TOST at ±δ tests |mean Δ| < δ. A method that helps a lot in some low-severity regions is penalized, which is the wrong question. The one-sided non-inferiority test fixes that.
  - Hypotheses: H0: μ_ΔPSNR ≤ −δ versus H1: μ_ΔPSNR > −δ. Reject H0 if the lower one-sided 95% bound of the paired mean ΔPSNR (t-test, or BCa bootstrap given the heavy −10 dB tail) exceeds −δ.
  - Report the region-level version on low-severity pixels the same way.
- **Mean versus rate.** A mean-based non-inferiority test can pass while a few images lose 10 dB. The per-image harm rate with a Clopper–Pearson bound is the claim that matches "do no harm". Report both, plus the worst-case ΔPSNR.
- **Why region-level dB losses look large.** PSNR is a ratio metric. In low-severity regions the input MSE is small, so tiny absolute changes produce large dB drops. Pair dB harm in clean regions with an absolute criterion, such as ΔRMSE > 1/255 or a pixel-harm fraction (loss D). This avoids over- or under-stating harm.
- **Choosing δ, which must be pre-registered before looking at test results.**
  - Options: (a) a perceptibility-motivated margin, commonly 0.5 dB or 1 dB, for which I found no primary source (see Gaps); (b) an M2-style fraction, for example 25–50% of RSGAR's median in-reflection gain on calibration data. The project's own earlier results (+1.9 dB in clean regions versus constant-S) come from the test split, so they must not be used to pick δ.
  - Report δ ∈ {0 (any loss), 0.5, 1.0} dB with α = 0.05 and one-sided 95% confidence. Fix the primary pair (δ = 1 dB, α = 0.05) in advance.
- **Statement templates.** These are guarantee statements and should not be called proofs; the proof is CRC Theorem 1 plus the monotonicity lemma.
  - Synthetic, guarantee: "Calibrated on 1309 synthetic images (never the test split), the gate satisfies E[1{restored ∧ ΔPSNR < −1 dB}] ≤ 0.05 for test images exchangeable with calibration images (conformal risk control, Angelopoulos et al. 2024, Thm 1; monotonicity because returning the input is never harmful)."
  - Synthetic, empirical check: "On the 120 held-out synthetic test images, e were restored and harmed; one-sided 95% Clopper–Pearson upper bound U."
  - Real photos: either the recalibrated real-split guarantee, or "descriptive only; no guarantee transfers from synthetic calibration" (Section 5).
- **Testing protocol.**
  1. Inside the calibration split only, repeat random calibration/validation splits about 1000 times and plot the realized harm rate against α. CRC should average ≤ α, and LTT should exceed α in at most δ of splits. This tests the implementation.
  2. Run exactly one certification on the test split, with the gate frozen.
  3. Do not iterate on features or models after seeing step 2. If you do, the test split becomes a tuning split and must be reported as such.
- **What is achievable with 120 test images.** Certifying a ≤5% harm rate requires at most 1 harmful image among the 120. Certifying ≤10% is feasible with a few harmful images. Expect a modest certified bound and say so.

### Gaps
- I did not find a primary source establishing a just-noticeable PSNR difference (for example 0.5 dB or 1 dB) for natural images. Any δ justified by perceptibility is a convention, not an established threshold.
- The EMA guideline on choosing a non-inferiority margin (CPMP/EWP/2158/99) was not retrieved in this session.
- The FDA guidance text was seen through a hosted copy and secondary commentary, not via fda.gov directly.
- MAPIE implements LTT-based risk control (`mapie.risk_control.BinaryClassificationController`, with custom `BinaryRisk` metrics of the form Σ occurrence·condition / Σ condition; [MAPIE docs](https://mapie.readthedocs.io/en/latest/generated/mapie.risk_control.BinaryClassificationController.html), [custom-risk example](https://mapie.readthedocs.io/en/latest/generated/risk_control/2-advanced-analysis/plot_risk_control_custom_risk/)). Its exact p-value options and API changes across v1.1–v1.4 were not verified. For this project, direct numpy/scipy implementation (Sections 1 and 3) is simpler than adapting MAPIE's classification-oriented API. Crepes (Mondrian conformal regressors) was not checked.
