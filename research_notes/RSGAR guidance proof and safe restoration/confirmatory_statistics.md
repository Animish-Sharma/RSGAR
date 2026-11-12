# Confirmatory statistics for "severity guidance beats constant strength" (RSGAR, clustered synthetic test data)

Scope note: the "local analysis" citations below are computations I ran on the project's own exploratory per-image results (`results/rq2_per_image.csv`: 120 images, 18 source photographs, 23 methods) to get planning values (variance components, ICC, power). They are planning inputs only. They are not confirmatory evidence, because these data were used to form the hypothesis. Method: one-way random-effects ANOVA on the paired per-image difference d_ij = PSNR_masked(RSGAR) − PSNR_masked(control) for image j of source i (unbalanced n0 correction); a t-test on source means; an exact 2^18 cluster sign-flip test; analytic power from the noncentral t; a Monte-Carlo power check that resamples the empirical within-source residuals. The scripts were in the session scratchpad and are re-derivable from the formulas given here.

## 1. Confirmatory vs exploratory: pre-registration, and whether a fresh test set is legitimate

### Takeaway
The current 120-image result is an exploratory study by the standard definition: the hypothesis was chosen after seeing the data, and it cannot itself be "the proof." Generating a new, independent test set after seeing results is the textbook route to a confirmatory test, and it is legitimate. The conditions are that everything that could be tuned (method, calibration, comparator, endpoint, estimand, test, α, sample size, source list, seeds, exclusion rules) is frozen and timestamped before the new data exist, and that the new data are analysed exactly once.

### Cited Findings
- ICH E9 §2.1.2 defines a confirmatory trial as "an adequately controlled trial in which the hypotheses are stated in advance and evaluated"; the key hypothesis "is always pre-defined, and is the hypothesis that is subsequently tested when the trial is complete"; "Each trial should address only a limited number of questions"; and "unavoidable changes should be explained and documented, and their effect examined." — [ICH E9 Statistical Principles for Clinical Trials](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- ICH E9 §2.1.3 says that in exploratory trials "the choice of hypothesis may be data dependent. Such trials cannot be the basis of the formal proof of efficacy, although they may contribute to the total body of relevant evidence." It adds that confirmatory designs "nearly always" rest on earlier exploratory studies. — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- ICH E9 §2.2.2 says "it is critical to specify in the protocol the precise definition of the primary variable as it will be used in the statistical analysis", and "Redefinition of the primary variable after unblinding will almost always be unacceptable." When an effect can be measured several ways, one measure should be named primary. — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- ICH E9 §3.5: in confirmatory trials, sample-size assumptions "should normally be based on published data or on the results of earlier trials". The protocol should state the variance and effect estimates used, give their basis, and show the sensitivity of N to deviations ("a range of sample sizes"). Type II error is "conventionally set at 10% to 20%." — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- ICH E9 §5.4: "Transformations (e.g. square root, logarithm) should be specified in the protocol"; §5.5 says the primary analysis of the primary variable "should be clearly distinguished from supporting analyses" and that estimates with confidence intervals should be given in addition to tests. — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- Nosek et al. (PNAS 2018) argue that "mistaking generation of postdictions with testing of predictions reduces the credibility of research findings" and that preregistration increases the distinctiveness between hypothesis generation and hypothesis testing. They also describe blinding the data so outcomes stay unknown until the plan is fixed. — [Nosek et al., The preregistration revolution](https://doi.org/10.1073/pnas.1708274114) (copy: [PDF](https://errorstatistics.com/wp-content/uploads/2017/07/nosek-et-al-preregistration-revolution.pdf))
- ML has run formal pre-registration experiments: NeurIPS 2020 ("The pre-registration experiment") and NeurIPS 2021 ("The pre-registration workshop") reviewed papers on their protocol before results existed, with proceedings in PMLR vols 148 and 181. — [NeurIPS 2020 workshop](https://neurips.cc/virtual/2020/public/workshop_16158.html); [NeurIPS 2021 workshop](https://neurips.cc/virtual/2021/workshop/21885); [PMLR v148 preface](https://proceedings.mlr.press/v148/bertinetto21a.html); [PMLR v181](https://proceedings.mlr.press/v181)
- A 2023 paper on pre-registration for predictive modeling pairs preregistration with a train/validate/test split. In its framing, the untouched test split gives the out-of-sample confirmatory evaluation. — [Pre-registration for Predictive Modeling (arXiv 2311.18807)](https://arxiv.org/abs/2311.18807)
- The registered-report model (peer review of the protocol before data collection) is documented by the Center for Open Science. — [COS Registered Reports](https://www.cos.io/initiatives/registered-reports)
- Dwork et al. (Science 2015) explain why the existing test split is spent: once an analyst changes a model based on an observed holdout score, "they create a dependency between the model and the holdout data that invalidates the assumption of the classic holdout method." Their fix routes holdout access through a differentially private mechanism ("Thresholdout"/Ladder). The number of safe adaptive reuses grows roughly with the square of the holdout size. — [Google Research blog by the authors](https://research.google/blog/the-reusable-holdout-preserving-validity-in-adaptive-data-analysis/); [arXiv 1506.02629](https://arxiv.org/abs/1506.02629); [Science 349:636](https://www.science.org/doi/10.1126/science.aaa9375)
- Building a new test set by re-running the original data-generation process is established practice in vision. Recht et al. rebuilt CIFAR-10 and ImageNet test sets "by closely following the original dataset creation processes" and found accuracy drops of 3–15% (CIFAR-10) and 11–14% (ImageNet). They attributed the drops to the new images being slightly harder rather than to adaptive overfitting, which shows that a fresh set can shift results. — [Recht et al., ICML 2019](https://proceedings.mlr.press/v97/recht19a.html); [arXiv 1902.10811](https://arxiv.org/abs/1902.10811)
- Bouthillier et al. find that data sampling (bootstrapping the data) "stands out as the most important source of variance" in ML benchmarks, more than weight initialization. They recommend resampling over a single fixed held-out test set. — [Bouthillier et al., MLSys 2021 (arXiv 2103.03098)](https://arxiv.org/abs/2103.03098)
- Simmons, Nelson & Simonsohn (2011) showed that undisclosed flexibility (optional stopping, choosing among dependent variables, covariates, dropping conditions) can push false-positive rates far above 5%: about 61% when all are combined, in their simulations. — [False-Positive Psychology](https://journals.sagepub.com/doi/10.1177/0956797611417632) (figure from the paper's Table 1, recalled rather than re-fetched in this session)

### Inferences
- **Legitimacy:** a fresh test set built from new source photographs, using the same generator, is the direct analogue of a new confirmatory trial after a Phase-II study. It is legitimate even though the idea came from looking at the old test set, because the new data cannot have influenced any choice. The old 120-image split now has the status of development data: it can be used for planning (variance components, effect-size guess), and freezing the comparator and endpoint from it is fine as long as that is disclosed.
- **What must be frozen, with a hashed and timestamped record (git commit hash, or an OSF/pre-registration document), before any confirmatory image is generated:**
  1. Method: code commit, `tuned_config.yaml`, calibration snapshot hash (models/calibration_snapshot), and the severity estimator. No recalibration after this point.
  2. Comparator(s): the exact control (e.g. "Uniform RSGAR-ops S≡0.5", same operators), plus any secondary comparators.
  3. Primary endpoint: masked PSNR in dB. Fix the mask definition (`reflection_mask` with the fixed `REFLECTION_MASK_THR`, computed from ground truth, so it is identical for both arms), the colour space and data range, and a rule for images whose mask is empty or tiny.
  4. Estimand and aggregation: e.g. "the mean over source photographs of the within-source mean paired ΔPSNR". This choice matters. In the exploratory data the source-weighted cluster sign-flip test gives p = 0.031, while the image-weighted version gives p = 0.086 ([local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)). A balanced design (equal images per source) makes the two estimands coincide.
  5. Test, sidedness and α, the decision rule, the multiplicity strategy for secondaries (Section 2), and the sample size K × m with its power justification (Section 4).
  6. Data: the list of new source photographs (disjoint from both the calibration bank and the exploratory test bank), the generator settings and distribution, the seeds, and the exclusion and failure-handling rules.
  7. A statement that the confirmatory set will be generated once, analysed once with the frozen script, never used for tuning, and not pooled with the exploratory 120 images in the primary analysis.
- **Forbidden after seeing confirmatory results:** regenerating or "topping up" images until p < 0.05 (optional stopping), switching the endpoint (masked → full PSNR, PSNR → SSIM), switching the control constant, switching tests (t → Wilcoxon), switching aggregation (image-weighted → source-weighted), or switching the multiplicity procedure. Each of these is one of the flexibilities Simmons et al. and ICH E9 warn about.
- **Scope of the claim:** the confirmatory population is "synthetic composites from the declared generator applied to the declared source-photo population." If the new sources come from a different family than the old ones (e.g. BSDS500 vs Kodak and scikit-image), state the family mix in advance. Consider stratifying (equal K per family) so the estimand is well defined. Recht et al. show that a "same process" new set can still be harder.

### Gaps
- I did not find an image-restoration-specific pre-registration template. The clinical (ICH E9, FDA) and ML-workshop formats were the closest primary sources.
- I could not verify from the code whether BSDS500 photographs already appear in the calibration bank (`data/manifest.json` shows a `calib` bank with 14 built-in photos and a separate `test` bank). This must be checked before choosing the confirmatory sources.

## 2. Multiplicity: alternatives to Holm (single primary, fixed sequence, gatekeeping)

### Takeaway
The clean solution is ICH E9's first preference: avoid multiplicity by naming one primary hypothesis (one endpoint, one comparator, one contrast) tested at full α = 0.05. Any secondary claims are tested afterwards in a pre-specified fixed sequence or gatekeeping structure. Everything else is labelled exploratory and is not adjusted. The exploratory Holm result (adjusted p = 0.062) must stay reported as is: switching to a different multiplicity procedure after the fact to reach p < 0.05 is not allowed.

### Cited Findings
- ICH E9 §5.6 lists multiplicity sources (multiple primary variables, multiple comparisons, repeated evaluation, interim analyses). It says "Methods to avoid or reduce multiplicity are sometimes preferable when available, such as the identification of the key primary variable ... the choice of a critical treatment contrast". In confirmatory analyses, remaining multiplicity "should be identified in the protocol", with the adjustment, or a reason for none, "set out in the analysis plan." — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- The FDA guidance Multiple Endpoints in Clinical Trials (final, October 2022, CDER/CBER) groups endpoints into primary, secondary and exploratory families: "Exploratory endpoints do not need multiplicity adjustment because they are generally not used to support conclusions." It also warns that many secondary endpoints mean "the important hypotheses further down the hierarchy might never get tested." — [FDA guidance PDF](https://www.fda.gov/media/162416/download); [FDA guidance page](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/multiple-endpoints-clinical-trials)
- FDA fixed-sequence method: it "tests endpoints in a predefined order, all at the same significance level alpha (e.g., α = 0.05), moving to the next endpoint only after a success on the previous endpoint". It "requires (1) prospective specification of the testing sequence and (2) no further testing once the sequence breaks". "The appeal ... is that it does not require any alpha adjustment of the individual tests." FDA's example: if the first p = 0.59 and the second p = 0.001, the second "is not considered statistically significant"; ignoring this "recreates the multiplicity problem". — [FDA guidance PDF](https://www.fda.gov/media/162416/download)
- FDA serial gatekeeping: the second family is tested only if all primary-family hypotheses are rejected, then within that family by any α-controlling method (Holm, fixed sequence, ...). Parallel gatekeeping opens the second family if at least one primary is rejected, which requires a separable method such as Bonferroni or truncated Holm. The guidance also covers graphical approaches (Bretz et al. 2009) and mixture gatekeeping (Dmitrienko et al. 2008), and describes Holm as step-down and assumption-free. — [FDA guidance PDF](https://www.fda.gov/media/162416/download)
- The final guidance added text on the relationship between primary, secondary and exploratory endpoints, and states that multiplicity methods for endpoints also apply to other sources (doses, time points, other estimand attributes). — [RAPS summary of the final guidance](https://raps.org/News-and-Articles/News-Articles/2022/10/FDA-finalizes-multiple-endpoints-guidance)
- In ML practice, Demšar recommends one test for one pairwise comparison (Wilcoxon signed-rank for two classifiers), and Friedman plus post-hoc tests only when many classifiers are compared. — [Demšar 2006, JMLR 7](https://jmlr.org/papers/v7/demsar06a.html)
- Recent image-restoration and bio-imaging papers that do test usually apply paired Wilcoxon with Holm-Bonferroni across many comparisons, treating images as independent. Examples: a 2026 zebrafish INR benchmark and a 2026 volumetric restoration paper (Holm, plus BH for per-structure tests). — [arXiv 2603.26811](https://arxiv.org/abs/2603.26811); [arXiv 2606.15967](https://arxiv.org/abs/2606.15967) (seen only through search summaries; not fully read)

### Inferences
- **Recommended hierarchy for RSGAR (all prospectively fixed):**
  - **H1 (sole primary, α = 0.05 two-sided):** RSGAR > the pre-declared constant-strength control on masked PSNR (source-level mean ΔdB > 0).
  - **H2 (key secondary, fixed sequence, full α, tested only if H1 is rejected):** RSGAR > the strongest constant on the same endpoint (see Section 4: in the exploratory data that is S≡0.75 or S≡1.0, not S≡0.5).
  - **H3 (fixed sequence):** RSGAR > the same control on full-image PSNR (the trade-off claim).
  - **Family F2 (serial gatekeeper):** only if H1–H3 all pass, a Holm-adjusted family of supporting endpoints (SSIM_masked, clean-region PSNR, and so on).
  - **Everything else exploratory and unadjusted:** oracle-S, ablations, floor variants, deep baselines, real-image sets.
- **Ordering trade-off:** RSGAR > Input is nearly certain (exploratory cluster-level p ≈ 1e-4). Putting it first in a fixed sequence costs essentially nothing and is legal, but it adds no evidence about guidance. Putting the guidance claim first makes the decisive test unambiguous. Either order is valid if pre-specified. Choose by scientific priority, never by the observed p-values.
- **Re-analysing the old data is not a fix.** Re-running the exploratory 120 images under fixed-sequence instead of Holm would give unadjusted p = 0.031 < 0.05. That would be a post-hoc procedure switch, which the FDA's prospective-specification requirement forbids. Report the exploratory result honestly: "suggestive, not significant after the pre-chosen Holm adjustment."
- **Why the confirmatory study needs no Holm:** with only one primary hypothesis, there is no family at the primary level. This is the main power gain of the confirmatory design: Holm with k = 2 halved the effective α for the smaller p-value.

### Gaps
- I found no ML/CV paper that formally adopts clinical-style gatekeeping for benchmark claims. The transfer to RSGAR is my inference from the regulatory documents.

## 3. Clustered paired data: unit of analysis, cluster tests, mixed models, design effect

### Takeaway
The independent unit is the source photograph, not the synthetic image. With 18 sources, the honest analysis works on 18 source-level mean differences (equivalently, a random-intercept LMM). That analysis gives p ≈ 0.03 for RSGAR vs S≡0.5, whereas treating the 120 images as independent gives a spurious p ≈ 0.0002. In simulation, image-level tests on this structure reject a true null about 18–19% of the time at nominal 5%. For the confirmatory study, use a balanced design (the same m images per source). The primary test is then a one-sample t-test on K source means (identical to a balanced random-intercept LMM), with an exact or Monte-Carlo cluster sign-flip test as the pre-specified sensitivity analysis.

### Cited Findings
- Dror et al. flag exactly this problem: "while most significance tests assume the test set consists of independent observations, most NLP datasets consist of dependent data points", e.g. sentences "coming from the same source ... or document". They note that "the nature of these dependencies is hard to characterize, let alone to quantify." — [Dror et al., ACL 2018](https://aclanthology.org/P18-1128/)
- Design effect for equal cluster size m: DE = 1 + (m − 1)ρ, where ρ is the intracluster correlation coefficient, so n_eff = n / DE. — [Kerry & Bland, BMJ 1998, "The intracluster correlation coefficient in cluster randomisation"](https://www.bmj.com/content/316/7142/1455.1)
- Eldridge, Ashby & Kerry (IJE 2006) extend the design effect to variable cluster sizes using the mean cluster size and the coefficient of variation (CV) of cluster size. The adjustment is negligible when CV < 0.23, and the extra inflation grows with CV². — [Eldridge et al. 2006 (record)](https://scilit.com/publications/9711b00aea5f242806334893ca065936); formula form DE = 1 + ((CV² + 1)·m̄ − 1)·ρ
- Rosner, Glynn & Lee (Biometrics 2006) built a clustered Wilcoxon signed-rank test (randomization at the cluster level, ranks at the pair level). In simulations it kept appropriate type-I error with ≥ 20 clusters and had more power than the ordinary signed-rank test on cluster-average differences. Datta & Satten (2008) handle informative cluster size. Both are implemented in the R package `clusrank`. — [Rosner et al. 2006, DOI](https://doi.org/10.1111/j.1541-0420.2005.00389.x); [clusrank paper, arXiv 1706.03409](https://arxiv.org/abs/1706.03409)
- Canay, Romano & Shaikh (Econometrica 2017) prove that randomization tests using the group of sign changes are valid with a fixed, small number of clusters, each with many observations, under only approximate symmetry of the cluster-level statistics. Clusters may be heterogeneous. — [Econometrica record](https://tesnewdev.econometricsociety.org/publications/econometrica/2017/05/01/randomization-tests-under-approximate-symmetry-assumption); [DOI 10.3982/ECTA13081](https://doi.org/10.3982/ECTA13081)
- Cai shows that the sign test over-rejects when within-unit correlation is ignored, and argues that randomization and sign tests must account for that correlation. — [Cai, "Some finite sample properties of the sign test" (arXiv 2103.01412)](https://arxiv.org/abs/2103.01412)
- Cluster-robust inference (sandwich standard errors, cluster bootstrap) assumes the number of clusters goes to infinity, so "few clusters" is a known failure mode. Wild-cluster-bootstrap and small-sample corrections are the standard remedies. — [Cameron & Miller, J. Human Resources 2015](https://ideas.repec.org/a/uwp/jhriss/v50y2015i2p317-372.html) ([PDF](https://escholarship.org/content/qt1jq5d0pq/qt1jq5d0pq.pdf)). A "fewer than ~40 clusters" rule of thumb is attributed to this paper by secondary sources, but I did not verify it.
- For LMMs, Luke (2017) found type-I error closest to .05 when models are fit by REML and tested with Kenward-Roger or Satterthwaite degrees of freedom. Likelihood-ratio tests and t-as-z tests were anti-conservative in small samples. — [Luke 2017, Behavior Research Methods](https://doi.org/10.3758/s13428-016-0809-y); [afex documentation citing it](https://rdrr.io/cran/afex/man/mixed.html)
- Benavoli et al. note that the Wilcoxon signed-rank test assumes i.i.d. observations from a symmetric distribution and "is miscalibrated if the distribution is not symmetric." — [Benavoli et al., JMLR 2017](https://jmlr.org/papers/v18/16-305.html)
- **Local analysis (exploratory data, RSGAR − S≡0.5, masked PSNR):** N = 120 images, K = 18 sources, cluster sizes 2–11 (mean 6.67, CV 0.41). Image-mean Δ = 0.610 dB (SD 2.39, median 0.44, 61% of images positive). σ_between = 1.04 dB, σ_within = 2.17 dB, ICC = 0.19. DE = 2.06 by the equal-size formula and 2.27 with Eldridge's CV correction, so n_eff ≈ 53–58 images, not 120. Source-mean Δ = 0.704 dB (SD 1.26, 15/18 = 83% of sources positive). t-test on source means p = 0.030, 95% CI (0.08, 1.33). Exact 2^18 sign-flip on source means p = 0.031. Image-weighted sign-flip p = 0.086. Wilcoxon on source means p = 0.010. Naive image-level t p = 0.006 and naive Wilcoxon p = 0.0002, both invalid. RSGAR − Input: σ_b = 0.93, σ_w = 2.03, ICC = 0.17, source-mean t p < 1e-4. — [local analysis of results/rq2_per_image.csv](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)
- **Local simulation (null true, K = 18, m = 7, empirical within residuals, σ_b = 1.04):** type-I error at α = .05 was 0.178 for the image-level t-test, 0.194 for the image-level Wilcoxon and 0.048 for the source-mean t-test. Within-source residuals are skewed (−0.53) and heavy-tailed (excess kurtosis 2.6). — [local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)

### Inferences
- **Unit of analysis:** the source photograph. The 120 images are subsamples (pseudo-replicates) of 18 independent units. The project's reported Wilcoxon p = 0.031 matches the source-level sign-flip and t-tests, not the image-level Wilcoxon. Confirm which test the code ran, and keep it source-level.
- **Primary test for the confirmatory study:** with a balanced design, the one-sample t-test on K source means, df = K − 1, is exactly the REML random-intercept LMM d_ij = μ + b_i + e_ij with Kenward-Roger df. It is simple, has exact small-sample theory under normality of source means, and averaging m images makes source means close to normal. Pre-specify one of the following as the sensitivity analysis:
  - (a) an exact or Monte-Carlo cluster sign-flip test on source means. It is valid under symmetry (Canay et al.), and for an intercept-only model it is the same as a Rademacher wild cluster bootstrap under the null.
  - (b) the Rosner–Glynn–Lee clustered signed-rank test, valid for ≥ 20 clusters.
  - (c) a cluster (source-level) percentile bootstrap CI. It tends to be too narrow when K is small, so use it only as a description.
- **Avoid the Wilcoxon-on-source-means test as primary unless chosen in advance.** It tests a different null (pseudo-median / symmetry) and gave the smallest p-value here (0.010). Picking it now would be test shopping.
- **Balanced design (equal m) removes three problems:** the image-weighted vs source-weighted ambiguity (p = 0.031 vs 0.086 above), informative cluster size, and the Eldridge CV inflation (CV 0.41 > 0.23 threshold).
- **The design effect uses the ICC of the paired difference, not of PSNR itself.** Both arms are applied to the same image, so between-image PSNR level variance cancels. Only how much the gain varies across sources (σ_b of the difference) creates clustering. This is a within-cluster (split-plot-like) comparison, not a cluster-randomized one.

### Gaps
- I did not read Canay–Romano–Shaikh or Cameron–Miller in full. The few-cluster thresholds are therefore cited from abstracts and secondary sources.
- The ICC is estimated from only 18 clusters, so its uncertainty is large (Section 4 uses a conservative inflation).

## 4. Power and sample size for ~0.5 dB with clustering

### Takeaway
Between-source variation in the gain sets a hard floor. Even with unlimited images per source, detecting 0.5 dB at 90% power needs about 48 new source photographs (point estimates), or about 85 under conservative variances. The current 18-source study had only about 33% power for a true 0.5 dB effect. A practical, robust design is K ≈ 150 new sources × m = 4 images (N = 600, balanced). For the headline contrast it gives about 98% power at 0.5 dB and 90% at 0.40 dB (point estimates), and about 91% at 0.5 dB under conservative variances. If the claim must also beat the strongest constant (≈0.39 dB observed, more heterogeneous), K ≈ 250 sources is needed.

### Cited Findings
- ICH E9 §3.5 requires the protocol to state the primary variable, the test statistic, H0, the working alternative (the difference to detect), type I and type II error, and the variance estimates used, with their basis and a sensitivity range. The difference may be the "minimal effect which has clinical relevance" or "the anticipated effect ... where this is larger". — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- Kumle, Võ & Draschkow describe the simulation approach to power for (G)LMMs: "simulate new data sets, analyze each data set and test for statistical significance, and calculate the proportion of significant to all simulations". It is needed because mixed models lack feasible analytic power formulas in general, and can reuse a model fitted to pilot or published data. `simr` (Green & MacLeod 2016) automates this for lme4 models. — [Kumle et al. 2021 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8613146); [simr CRAN manual](https://search.r-project.org/CRAN/packages/simr/simr.pdf)
- Bouthillier et al.'s power analysis for the probability-of-outperforming criterion: γ = 0.75 "leads to a reasonable sample size of 29", while detecting P(A > B) < 0.6 needs more than 500 samples. They recommend β = 0.05. — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- **Formulas (balanced, random-intercept model for the paired difference):** Var(μ̂) = (σ_b² + σ_w²/m)/K = σ²[1 + (m − 1)ρ]/(K·m), with σ² = σ_b² + σ_w² and ρ = σ_b²/σ². The required number of sources is K ≈ (z₁₋α/₂ + z₁₋β)²·(σ_b² + σ_w²/m)/δ², plus 1–2 for t (exact: noncentral t with df = K − 1). Equivalently, K·m = n_iid·DE. As m → ∞, the floor is K_min = (z₁₋α/₂ + z₁₋β)²σ_b²/δ². The DE formula is from [Kerry & Bland 1998](https://www.bmj.com/content/316/7142/1455.1); the numbers are [local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv).
- **Local analytic power (two-sided α = .05, noncentral t, RSGAR − S≡0.5 masked PSNR), required K by images per source m:**

  | δ, power | σ_b, σ_w | m=1 | 2 | 4 | 5 | 8 | 10 | 20 | ∞ |
  |---|---|---|---|---|---|---|---|---|---|
  | 0.5 dB, 80% | 1.04, 2.17 (point) | 183 | 110 | 73 | 66 | 55 | 51 | 44 | 37 |
  | 0.5 dB, 90% | 1.04, 2.17 (point) | 245 | 146 | 97 | 87 | 72 | 68 | 58 | 48 |
  | 0.5 dB, 80% | 1.4, 2.4 (conservative) | 245 | 154 | 109 | 100 | 87 | 82 | 73 | 64 |
  | 0.5 dB, 90% | 1.4, 2.4 (conservative) | 327 | 206 | 145 | 133 | 115 | 109 | 97 | 85 |
  | 0.6 dB, 90% | 1.04, 2.17 (point) | 171 | 102 | 68 | 61 | 51 | 48 | 41 | 34 |

  Conservative values: the 80% and 90% upper confidence limits of the source-mean SD are 1.50 and 1.64 vs the point estimate 1.26 (ratio about 1.2–1.3), and σ_b for the other contrasts is 1.42–1.56. — [local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)
- **Local power at fixed designs (point estimates; columns are true δ = 0.3 / 0.4 / 0.5 / 0.6 dB):**
  - K = 18, m = 7 (the current study): 0.15 / 0.23 / 0.33 / 0.44
  - K = 60, m = 5: 0.36 / 0.57 / 0.77 / 0.90
  - K = 100, m = 5: 0.55 / 0.80 / 0.94 / 0.99
  - K = 150, m = 4: 0.68 / 0.90 / 0.98 / 1.00
  - K = 200, m = 3: 0.74 / 0.93 / 0.99 / 1.00
  - Minimum detectable effect at 90% power: 0.47 dB for (100, 5) and 0.40 dB for (150, 4).
  - Source: [local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)
- **Local Monte-Carlo check** (empirical skewed/heavy-tailed within residuals; source effects normal or t₃; δ = 0.5; columns are t-test on source means / Wilcoxon on source means):
  - K = 18, m = 7: 0.34 / 0.32
  - K = 60, m = 5: 0.76 / 0.76
  - K = 80, m = 5: 0.87 / 0.87
  - K = 90, m = 5: 0.91 / 0.91
  - K = 100, m = 4: 0.91 / 0.92
  - K = 120, m = 3: 0.91 / 0.93
  - With t₃ source effects, Wilcoxon gains about 4 points of power.
  - The simulation matches the analytic formula within about 1–2 points. — [local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)
- **Comparator and endpoint sensitivity (local, exploratory data, source-level).** The effect size to plan for depends on which control and endpoint are frozen:

  | Contrast | Exploratory Δ | σ_b | σ_w | ICC | Source-level t-test p | K for 90% power at m = 5 |
  |---|---|---|---|---|---|---|
  | RSGAR − S≡0.5, masked PSNR | +0.70 dB (source-mean) | 1.04 | 2.16 | 0.19 | 0.030 | 45 at the observed Δ; 87 at 0.5 dB; 238 at 0.3 dB |
  | RSGAR − S≡0.75 (strongest constant on masked PSNR; S≡1.0 gives identical numbers), masked PSNR | +0.39 dB | 1.56 | 2.24 | 0.33 | 0.36 | 246 at 0.39 dB |
  | RSGAR − S≡0.5 (best constant on full PSNR), full-image PSNR | +0.72 dB (source-mean) | 1.42 | 2.30 | 0.28 | 0.098 | 64 at the observed Δ; 362 at 0.3 dB |

  Mean masked PSNR by method: Input 17.65, S≡0.25 17.79, S≡0.5 18.52, S≡0.75 18.74, S≡1.0 18.74, RSGAR 19.13, oracle-S 20.91. Mean full-image PSNR: S≡0.5 20.84, S≡0.75 18.53, RSGAR 21.52. — [local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)

### Inferences
- **The 18-source study could not have settled the question:** about 33% power at 0.5 dB. A non-significant Holm result is therefore what one would expect even if the effect is real, and it is not evidence of no effect.
- **Plan for less than the observed effect.** The 0.61–0.70 dB estimate was selected for attention after the fact (winner's curse) and its 95% CI is 0.08–1.33. Planning at δ = 0.5 dB with conservative variances (or at 0.4 dB with point estimates) is the defensible choice. ICH E9 asks for a range of N under deviations; the tables above provide it.
- **Many sources beat many images per source.** Minimizing (σ_b² + σ_w²/m)/K under a budget K(c_s + m·c_i) gives the optimal m* = (σ_w/σ_b)·√(c_s/c_i) ≈ 2.1·√(c_s/c_i). A new source photo costs little: it only needs to be disjoint from the existing banks, and BSDS500 alone has 500. So m = 3–5 with K ≥ 100 is efficient. Going beyond m ≈ 8 is wasted, because K cannot drop below the σ_b floor.
- **Concrete recommendation:** K = 150 new source photographs × m = 4 composites each (N = 600), balanced, ideally stratified by source family.
  - H1 (vs S≡0.5, masked): about 98% power at 0.5 dB and 90% at 0.40 dB (point), about 91% at 0.5 dB (conservative).
  - Fixed-sequence H2 (vs the strongest constant at about 0.39 dB): only about 70% power.
  - If the "beats any constant" claim (H2) matters, raise K to about 250 sources (m = 4–5, N ≈ 1000–1250).
  - Compute cost scales with N × (number of arms). Only 2–4 arms are needed in the confirmatory run, not 23, so this is likely in the same range as the existing roughly 47-minute run. This is my estimate from the earlier run time, not a measurement.
- **Comparator choice is the biggest threat to honesty here.** S≡0.5 is not the strongest constant on masked PSNR (S≡0.75 and S≡1.0 are 0.22 dB better). A reviewer could call S≡0.5 a weak control. On the other hand, the strong constants lose 2.3 dB of full-image PSNR, which is exactly the trade-off severity guidance is meant to escape. The defensible fix is to state the claim precisely and freeze it before generating data:
  - (a) "RSGAR beats the mid-strength constant S≡0.5", keeping the masked endpoint, as the primary; or
  - (b) "RSGAR beats the best constant chosen on non-confirmatory data for this endpoint" as the primary or as H2; or
  - (c) use full-image PSNR, where S≡0.5 is the best constant, as the primary.
  - Then report all three contrasts on the confirmatory set, labelled primary, secondary or exploratory as pre-registered.
- **Optional:** a group-sequential design (e.g. one interim look at K = 75 with O'Brien–Fleming boundaries) could save compute, but it adds complexity and must be pre-specified (ICH E9 counts interim analyses as a multiplicity source). Because synthetic data are cheap, a single fixed-N analysis is simpler and preferred.

### Gaps
- There is no external source for the variance components of PSNR gains across source photos in reflection removal; the planning values come only from this project's 18 sources.
- I did not run a full simr-style LMM power simulation (statsmodels is not installed in the venv). The balanced-design t-test equivalence makes this unnecessary for the primary test.

## 5. How CV/ML papers test per-image PSNR, and whether to test in dB or MSE

### Takeaway
ML evaluation methodology recommends paired tests on matched per-example scores: a t-test when approximately normal, otherwise Wilcoxon, sign, permutation or paired bootstrap. It also recommends reporting effect sizes and confidence intervals, and accounting for data-sampling variance. Restoration papers rarely test at all, and when they do they treat images as independent, which is wrong for clustered synthetic data. Test the per-image PSNR difference in dB. It equals 10·log₁₀ of the MSE ratio, so it is a pre-specifiable log transformation that is scale-free and less dominated by a few high-error images than raw MSE.

### Cited Findings
- Dror et al. give a decision tree: check normality (e.g. Shapiro–Wilk), use the paired t-test when its assumptions hold, otherwise non-parametric tests (sign, Wilcoxon signed-rank) or sampling-based tests (Pitman permutation / approximate randomization, paired bootstrap). The paired bootstrap "is less effective for small test sets". Their survey of ACL and TACL 2017 papers found that "a large portion ... do not test the significance of their results, or use incorrect tests." — [Dror et al. 2018](https://aclanthology.org/P18-1128/)
- Demšar recommends "simple, yet safe and robust non-parametric tests", namely Wilcoxon signed-rank for two classifiers over multiple data sets. The independent unit is the dataset, which is the analogue of the source photo here. — [Demšar 2006](https://jmlr.org/papers/v7/demsar06a.html)
- Bouthillier et al. recommend:
  1. randomizing as many sources of variation as possible;
  2. not deciding "solely on comparing average performance", but requiring P(A > B) ≥ γ = 0.75 together with statistical significance (bootstrap CI on P(A > B));
  3. resampling rather than a single fixed test set.

  They define "statistically meaningful" as H1: P(A > B) = γ, against H0: P(A > B) = 0.5. — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- Medical-imaging AI: Christodoulou et al. (MICCAI 2024) found that only one reviewed paper (about 0.5%) reported confidence intervals for performance. El Jurdi et al. (2023) estimate that a 1%-wide CI in 3D segmentation needs roughly 100–200 test cases, and more than 1,000 for hard tasks. — [Christodoulou et al. 2024 (arXiv 2409.17763)](https://arxiv.org/abs/2409.17763); [El Jurdi et al. 2023 (arXiv 2307.10926)](https://arxiv.org/abs/2307.10926)
- Recent restoration papers that test do so per image with paired methods:
  - a 2026 all-in-one restoration paper uses a 10,000-resample paired bootstrap of per-image ΔPSNR/ΔSSIM, noting it captures test-set significance, not training-run variability;
  - others use paired Wilcoxon with Holm.
  - None that I found accounts for images sharing a source. — [arXiv 2605.06127](https://arxiv.org/abs/2605.06127); [arXiv 2603.26811](https://arxiv.org/abs/2603.26811) (search summaries only)
- Keleş et al.: there is no agreed convention for PSNR over a set. The mean of per-image PSNR equals the PSNR of the geometric mean of per-image MSEs. The PSNR of the arithmetic-mean MSE is always ≤ the mean PSNR, and the gap is larger in restoration, where MSE is roughly exponentially distributed, than in compression. — [Keleş et al., "On the Computation of PSNR for a Set of Images or Video" (arXiv 2104.14868)](https://arxiv.org/abs/2104.14868)
- ICH E9 §5.4: transformations such as the logarithm should be pre-specified with a rationale. — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)

### Inferences
- **Test in dB:**
  - Per image, ΔPSNR = PSNR_RSGAR − PSNR_ctrl = 10·log₁₀(MSE_ctrl/MSE_RSGAR), because the peak term cancels. The mean ΔdB therefore estimates the log geometric-mean MSE ratio. The exploratory 0.61 dB corresponds to a geometric-mean MSE ratio of 1.151, i.e. about 13% lower MSE.
  - Raw MSE differences would be dominated by the hardest, highest-MSE images, which are heavy-tailed. Their sign could disagree with the per-image majority.
  - Primary: mean per-image ΔdB, aggregated to source level. Secondary or descriptive: pooled-MSE PSNR per arm (Keleş's arithmetic-MSE convention), so readers using either convention can compare.
- **Masked PSNR caveats:** compute the mask from ground truth and the mixture only, never from the estimated S, so it is identical for both arms. Pre-specify a minimum mask size or an exclusion rule. Masked PSNR on a few dozen pixels is very noisy and can produce extreme differences.
- **Report Bouthillier-style probability of outperforming as a secondary descriptor.** Exploratory P(RSGAR > S≡0.5) is 0.61 per image and 0.83 per source. The source-level value exceeds γ = 0.75, the image-level value does not. Pre-specify which level is meant: the source level is the natural one here.
- **What to report for the primary contrast:** the estimate and 95% CI (source-level t), the p-value, the sign-flip p, the LMM estimate with σ_b, σ_w and ICC, the share of sources with positive mean, and a per-source forest plot. This exceeds current restoration practice, which is cheap insurance with reviewers.

### Gaps
- I did not find a 2023–2026 paper on statistical testing specifically for image-restoration benchmarks with clustered test images. The closest are the medical-imaging CI papers and the ML/NLP methodology papers.
- I did not find an accepted "just noticeable" PSNR difference in dB to anchor a smallest effect size of interest. Any ROPE or SESOI in dB (e.g. 0.1–0.25 dB) is a judgement call and must be justified in the protocol.

## 6. Bayesian alternatives (hierarchical model, ROPE)

### Takeaway
A Bayesian hierarchical model d_ij ~ N(μ + b_i, σ_w²), b_i ~ N(0, σ_b²), with an HDI+ROPE or posterior-probability decision rule, fits this clustered problem naturally. It gives directly interpretable statements such as P(μ > 0.25 dB). It does not remove the need for pre-specification: the priors, ROPE, decision threshold and N must still be fixed in advance. With few sources, the σ_b posterior is prior-sensitive. For a course project it is best used as a pre-specified secondary or sensitivity analysis next to the frequentist primary.

### Cited Findings
- Benavoli, Corani, Demšar & Zaffalon ("Time for a change", JMLR 2017) argue that ML should abandon NHST for comparing classifiers. They propose:
  - a Bayesian correlated t-test;
  - a Bayesian signed-rank test based on the Dirichlet process, which unlike the frequentist signed-rank test does not require symmetry;
  - a hierarchical model across datasets.

  They define a ROPE of ±1% accuracy ("[−0.01, 0.01]") and decide by posterior probabilities of left, ROPE and right, with threshold P > 0.95. They criticize NHST for saying nothing about effect magnitude, uncertainty or the probability of the null. — [Benavoli et al. 2017](https://jmlr.org/papers/v18/16-305.html)
- Kruschke (AMPPS 2018), HDI+ROPE rule: if the entire 95% HDI falls inside the ROPE, accept the null value for practical purposes; if it falls entirely outside, reject it; otherwise withhold a decision. ROPE limits "depend on the practical purpose". — [Kruschke 2018 (IU ScholarWorks)](https://scholarworks.iu.edu/dspace/items/bada026d-fe1b-4f53-ad5b-db6e8bf99711); [author's blog announcement](https://doingbayesiandataanalysis.blogspot.com/2018/05/just-published-rejecting-or-accepting.html)
- The bayestestR implementation defaults to an 89% HDI and suggests a default ROPE of ±0.1 standardized units. This shows that software defaults differ from Kruschke's 95%, which is a further reason to pre-specify. — [bayestestR ROPE vignette](https://easystats.github.io/bayestestR/articles/region_of_practical_equivalence.html)
- **Local illustration** (exploratory data only, flat prior, t posterior on the source-mean effect, df = 17): P(μ > 0) = 0.985, P(μ > 0.1) = 0.97, P(μ > 0.25) = 0.93, P(μ > 0.5) = 0.75, 95% interval (0.08, 1.33) dB. — [local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)

### Inferences
- The flat-prior posterior above is not confirmatory evidence: these data generated the hypothesis. It shows that the evidence is "probably positive, magnitude very uncertain."
- **If a Bayesian analysis is used on the confirmatory set, pre-register:**
  - the model above, fit with brms/PyMC;
  - priors, e.g. μ ~ N(0, 1 dB), σ_b ~ half-N(0, 1.5), σ_w ~ half-N(0, 3), all weakly informative on the dB scale;
  - a ROPE, e.g. ±0.1 dB (with justification);
  - the rule, e.g. "claim superiority if 95% HDI of μ lies entirely above +0.1 dB", or P(μ > 0) > 0.975 to mirror two-sided α = .05;
  - and still a sample size based on assurance or power.
- A HDI-above-ROPE rule is a superiority-by-margin claim. It needs more data than plain superiority: roughly K for (δ − ROPE) instead of δ. With K = 150, m = 4 and a 0.1 dB ROPE, the effective target is about 0.4 dB, which is still about 90% powered at point estimates (Section 4 table).
- For a course project, the frequentist source-level t-test is simpler to defend and mirrors clinical practice. A Bayesian hierarchical model is a good secondary because it reports σ_b (how much the gain varies by scene) and P(μ > SESOI).

### Gaps
- I did not find a published Bayesian-hierarchical analysis of per-image PSNR in image restoration to use as a template.
- The ROPE width in dB has no field consensus (see Section 5 gaps).

## 7. What a minimal, defensible "proof" looks like for this course project

### Takeaway
One pre-registered primary hypothesis, one test, one α, one decision rule, on a fresh balanced dataset of about 150 new source photographs × 4 composites, analysed once at source level. Secondary claims follow in a fixed sequence; everything else is exploratory. The exploratory result (+0.61 dB, Holm p = 0.062) is reported unchanged as the motivation.

### Cited Findings
- Confirmatory: hypotheses stated in advance, a limited number of questions, deviations documented. — [ICH E9 §2.1.2](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- Avoid multiplicity by choosing a key primary variable and a critical contrast; adjust or justify any remaining multiplicity in the plan. — [ICH E9 §5.6](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- Fixed-sequence testing at full α with prospective order and stop-at-first-failure; exploratory endpoints need no adjustment. — [FDA Multiple Endpoints guidance 2022](https://www.fda.gov/media/162416/download)
- ICH E9 prefers one-sided tests at half the two-sided α in regulatory settings ("setting type I errors for one-sided tests at half the conventional type I error used in two-sided tests is preferable"), and one-sided use must be justified prospectively. — [ICH E9 §5.5](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- Report effect sizes with CIs, not just p-values. — [ICH E9 §5.5](https://database.ich.org/sites/default/files/E9_Guideline.pdf); [Christodoulou et al. 2024](https://arxiv.org/abs/2409.17763)
- Fresh test data from the same generation process is accepted practice. — [Recht et al. 2019](https://proceedings.mlr.press/v97/recht19a.html)

### Inferences
**Pre-registration document (commit and hash before generating any image):**
1. **Claim and estimand.** "Over the population of natural source photographs [declared families], with composites drawn from generator configuration X, the mean (over sources) of the within-source mean ΔPSNR_masked (dB) between RSGAR (frozen commit/config/calibration hash) and Uniform RSGAR-ops S≡0.5 is > 0." If you choose the stronger "best constant" claim, name that constant here, chosen on non-confirmatory data.
2. **Data.** K = 150 source photographs not used in any calibration, tuning or exploratory test bank, listed by file name. m = 4 composites per source with fixed seeds, for N = 600. State the family stratification, the mask threshold and the minimum mask fraction, and the exclusion rule (e.g. exclude composites with < 1% masked pixels; replace using a pre-listed reserve source, never by looking at outcomes).
3. **Primary analysis.** Per source, compute d̄_i = mean_j(PSNR_masked,RSGAR − PSNR_masked,ctrl). Run a one-sample t-test of d̄_1..d̄_K against 0, two-sided α = 0.05 (equivalently one-sided 0.025). Report μ̂ with its 95% t-CI.
4. **Decision rule.** "The central claim is supported iff p < 0.05 and μ̂ > 0. Otherwise we report that the confirmatory study did not support it." There is no second look and no top-up.
5. **Pre-specified sensitivity analyses (not decision-making).**
   - exact or Monte-Carlo (≥ 100,000) cluster sign-flip test on d̄_i;
   - REML random-intercept LMM with Kenward-Roger df, reporting σ_b, σ_w and ICC;
   - source-level bootstrap CI;
   - P(RSGAR > ctrl) at the source level against γ = 0.75;
   - optionally, the Bayesian hierarchical model with the pre-declared priors and ROPE.
6. **Secondary hypotheses, fixed sequence at α = 0.05, each only if all earlier ones are rejected.**
   - H2: RSGAR > the strongest constant on masked PSNR (S≡0.75).
   - H3: RSGAR > S≡0.5 on full-image PSNR.
   - H4: RSGAR > Input on masked PSNR. Alternatively place H4 first; decide now.
   - Then a Holm family (SSIM_masked, clean-region PSNR).
7. **Exploratory, no inference claims:** oracle-S, ablations, deep baselines, real images.
8. **Power statement.**
   - Planning values from the exploratory study: σ_b = 1.04, σ_w = 2.17 dB (ICC 0.19); conservative 1.4 / 2.4.
   - K = 150, m = 4 gives 98% (point) / 91% (conservative) power at δ = 0.5 dB, and 90% at 0.40 dB (point).
   - H2 is underpowered (about 70%) at its exploratory effect of 0.39 dB unless K is about 250.
9. **Honesty clauses.**
   - The exploratory 120-image result is reported as is (+0.61 dB; source-level p = 0.031; Holm-adjusted 0.062) and is never pooled into the primary test.
   - Any deviation (a bug fix, a crashed image) is documented with its effect, per ICH E9.
   - Results are reported whichever way they come out.

**Interpreting outcomes:**
- p < 0.05: "confirmed on independent data", with the CI as the magnitude.
- p ≥ 0.05 with a CI excluding effects ≥ 0.5 dB: "no evidence of a practically relevant benefit at this power."
- p ≥ 0.05 with a wide CI: "inconclusive."

Do not re-run with more data to rescue a failed primary. A new, separately pre-registered study would be needed.

**Minimal fallback if compute is very tight:** K = 100 × m = 4 (N = 400). This gives about 90% power at 0.5 dB with point estimates and about 77% under conservative variances. Below about 60 sources, the study cannot reliably detect 0.5 dB whatever m is.

### Gaps
- Whether the instructors expect frequentist or Bayesian framing is unknown. Both are documented above.
- The correct comparator (S≡0.5 vs best constant) is a scientific definition of "constant strength" that the authors must make. The statistics only show that the conclusion depends on it: exploratory +0.70 dB (p = 0.03) vs +0.39 dB (p = 0.36).
