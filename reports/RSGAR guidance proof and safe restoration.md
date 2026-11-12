# Replicate the guidance claim, then certify safety

RSGAR cannot prove "severity guidance beats the same restoration at constant strength" with the data it already has. The 120-image synthetic test set generated the hypothesis, its crops come from only 18 independent source photographs, and the result it produced (**+0.70 dB masked PSNR over the S≡0.5 control at source level, sign-flip p = 0.031, Holm-adjusted p = 0.062**) came from a study with about **33% power** for a true 0.5 dB effect. The proof has to be a pre-registered replication on new source photographs. That means freezing the method, comparator, endpoint and test, generating about **150 new sources × 4 composites**, and running one source-level t-test, which then has **98% power at 0.5 dB**. The "does no harm" claim fails today for two reasons: TOST asks the wrong question, and 21 of 120 test images get worse. It becomes provable by wrapping RSGAR in a conformal-risk-controlled gate whose fallback is the unchanged input. That fallback makes every harm loss monotone, so the 1309-image calibration split alone yields a finite-sample guarantee. Real photographs and deep networks are where the method has to improve, and the project's own numbers set honest expectations. On real benchmark pairs the learned severity map is safe mainly because it does almost nothing (76% of images stay within 0.05 dB of the input), while the same operators driven by oracle severity gain **+1.57 dB**. DSRNet gains +3.2 dB, but it loses 6.4 dB in pixels that need no change and makes 9% of images worse. Severity-gated fusion of a network with the input is a gap in the literature, but perfectly repairing those clean pixels is worth only about +0.2 dB of full-image PSNR on average (+1.0 to +1.5 dB on SIR2-Wild), so its claim should be harm reduction rather than a large PSNR gain. The order of work follows from validity: build the gates, the real-pair targets and the fusion on calibration and real training data, freeze everything, and then use each test set exactly once.

Statements with a web link come from the cited source. Statements linked to a local `results/` file are the project's own measurements or computations made on those files for this report. Statements marked as inference are reasoning that has not been run on RSGAR.

## The 120-image result motivates the claim but cannot prove it

### An exploratory study with a spent test set

ICH E9, the standard reference on confirmatory statistics, says that in exploratory studies "the choice of hypothesis may be data dependent. Such trials cannot be the basis of the formal proof of efficacy" ([ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)). RSGAR's synthetic test split is exactly that kind of study. The severity floor, operator choices and comparator were adjusted over several runs while its numbers were visible. Dwork et al. explain the consequence: once an analyst changes a model based on an observed holdout score, "they create a dependency between the model and the holdout data that invalidates the assumption of the classic holdout method" ([Dwork et al., via the authors' blog](https://research.google/blog/the-reusable-holdout-preserving-validity-in-adaptive-data-analysis/)). The 120 images are now development data. They can supply planning values, but they cannot supply proof.

The statistics also need correcting. The independent unit is the source photograph, not the crop. In the exploratory data, the paired RSGAR − S≡0.5 gain has a between-source SD of 1.04 dB, a within-source SD of 2.17 dB and an **intracluster correlation of 0.19**. The design effect is therefore **2.06 to 2.27**, and the 120 crops carry the information of about 53 to 58 independent images ([local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)). Treating crops as independent gives a spurious image-level Wilcoxon p = 0.0002. In simulation on this structure, image-level t and Wilcoxon tests **reject a true null 18 to 19% of the time at nominal 5%**, against 4.8% for a t-test on source means ([local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)). This matches Dror et al.'s warning that "most significance tests assume the test set consists of independent observations" while real benchmarks rarely satisfy that ([Dror et al., ACL 2018](https://aclanthology.org/P18-1128/)). The project's frozen evaluation plan already uses the source-level sign-flip test. That is the right test, and it gave p = 0.031 before Holm correction across the five-comparator family ([EXPERIMENT_REPORT](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/EXPERIMENT_REPORT.md)).

Non-significance was the expected outcome even if the effect is real. At 18 sources and about 7 images each, power is 0.15, 0.23, 0.33 and 0.44 for true gains of 0.3, 0.4, 0.5 and 0.6 dB ([local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)). The 95% interval of the source-level gain runs from 0.08 to 1.33 dB, and the point estimate was singled out for attention after the fact, so it overstates the true effect.

### What must not be done with the old result

Three tempting rescues are invalid:

- **Switching to fixed-sequence testing.** Re-analysing the 120 images that way would turn p = 0.031 into a pass. It is a post-hoc change of procedure. FDA guidance requires a fixed sequence to be specified prospectively, and ignoring that "recreates the multiplicity problem" ([FDA Multiple Endpoints guidance](https://www.fda.gov/media/162416/download)).
- **Switching to an image-weighted estimand.** That estimand gives p = 0.086, while the source-weighted one gives 0.031.
- **Switching to a Wilcoxon test on source means.** It gives p = 0.010, but it tests a different null, so adopting it now would be test shopping ([local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)).

Simmons et al. showed that combining such flexibilities can push false-positive rates to about 61% ([False-Positive Psychology](https://journals.sagepub.com/doi/10.1177/0956797611417632)). The honest sentence for the report is: **"suggestive (source-level p = 0.031), not significant after the pre-chosen Holm correction (p = 0.062), at roughly one-third power."**

### "Constant strength" needs a precise, fair definition

The comparator is the largest threat to honesty. S≡0.5 is not the strongest constant on masked PSNR. S≡0.75 and S≡1.0 reach 18.74 dB against 18.52, and RSGAR's lead over them shrinks to **+0.39 dB (p = 0.36)** ([local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)). Those strong constants are destructive, though:

- S≡0.75 falls to 18.53 dB full-image PSNR, against 20.84 for S≡0.5.
- It makes **57 of 120 images worse than the input (51 by more than 1 dB)**.
- It loses 11.9 dB in the low-severity stratum ([rq2_per_image.csv](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)).

A constant chosen to maximise one endpoint while wrecking the image is a weak control. Inference: the fair control gets the same tuning budget as RSGAR. That means the constant S selected on the calibration split by the same rule and objective that selected RSGAR's operating point, frozen before any confirmatory data exist. The "beats even the strongest masked-PSNR constant" claim then becomes a pre-registered secondary hypothesis.

The exploratory data do show adaptivity where theory predicts it. Against S≡0.5, RSGAR gains **+1.26 dB in high-severity regions (Holm p = 0.0007)**, and the high-minus-low regime contrast is +1.71 dB (Holm p = 0.018) ([EXPERIMENT_REPORT](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/EXPERIMENT_REPORT.md)). The aggregate masked gain is diluted by what happens in low-severity regions. That is a reason to expect the replication to succeed, not a substitute for it.

## A 150-source pre-registered replication gives 98% power at 0.5 dB

### Freeze everything that could be tuned, then generate the data once

A fresh test set built by re-running the same generator on new source photographs is the direct analogue of a confirmatory trial after a pilot. It is legitimate even though the idea came from the old data, because the new data cannot have influenced any choice. Recht et al. rebuilt CIFAR-10 and ImageNet test sets "by closely following the original dataset creation processes" ([Recht et al., ICML 2019](https://proceedings.mlr.press/v97/recht19a.html)). They also found the new sets slightly harder, so a same-process replication can shift results, and the claim's scope has to be declared in advance.

Before any confirmatory image exists, a dated protocol (call it protocol v2, superseding the 2026-11-12 evaluation plan for this study) must be committed with its hash. It fixes:

- the method commit, `tuned_config.yaml`, and the calibration-snapshot and U-Net hashes;
- the control: the calibration-selected constant, with its operating point;
- the endpoint: masked PSNR in dB, with the mask |I − T| > 5/255 computed from ground truth so that it is identical for both arms;
- the minimum mask share (for example 1% of pixels) and the replacement rule, which draws from a pre-listed reserve of sources and never from outcomes;
- the estimand: the mean over sources of the within-source mean paired ΔPSNR;
- the test, sidedness and α;
- the source list by filename and hash;
- the seeds;
- a statement that the set is generated once, analysed once, and never pooled with the old 120.

ICH E9 says redefining the primary variable after unblinding "will almost always be unacceptable" ([ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)).

The source pool needs care, because the obvious candidate is already used. All **500 BSDS500 photographs feed the calibration bank**, Kodak images 1–12 are calibration sources and 13–24 are test sources, and the test bank is frozen ([data/external/SOURCES.md](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/data/external/SOURCES.md)). The confirmatory sources must therefore come from a collection no bank has touched. One example is the PASCAL VOC images that the DSRNet recipe already uses for synthesis ([DSRNet README](https://github.com/mingcv/DSRNet)). Disjointness against both banks should be verified by perceptual hash, and the family declared as the claim's population.

Inference: give each source one reflection-free negative in addition to its four reflection composites. The negatives play no part in the masked-PSNR primary test, but they let the no-harm certification (below) cover clean images on the same data.

### Sources, not crops, buy power

For a balanced random-intercept model of the paired difference, Var(μ̂) = (σ_b² + σ_w²/m)/K. Between-source variation therefore sets a floor that more crops per source cannot break. Even with unlimited crops, 90% power at 0.5 dB needs about 48 sources at the point estimates and about 85 under conservative variances (σ_b = 1.4, σ_w = 2.4 dB). The cost-optimal number of crops is m* = (σ_w/σ_b)·√(c_s/c_i). Because new source photos are cheap, m = 3 to 5 with many sources is efficient ([local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv), using the design effect of [Kerry & Bland](https://www.bmj.com/content/316/7142/1455.1)).

| Design (sources K × composites m) | N | Power at a true gain of 0.3 / 0.4 / 0.5 / 0.6 dB |
|---|---:|---|
| 18 × 7 (current study) | 126 | 0.15 / 0.23 / 0.33 / 0.44 |
| 60 × 5 | 300 | 0.36 / 0.57 / 0.77 / 0.90 |
| 100 × 5 | 500 | 0.55 / 0.80 / 0.94 / 0.99 |
| **150 × 4 (recommended)** | **600** | **0.68 / 0.90 / 0.98 / 1.00** |
| 200 × 3 | 600 | 0.74 / 0.93 / 0.99 / 1.00 |

These are analytic values (noncentral t, two-sided α = 0.05) at the exploratory point estimates. A Monte-Carlo check that resampled the skewed, heavy-tailed empirical residuals agreed within 1 to 2 points ([local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)).

Under conservative variances, 150 × 4 still gives **91% at 0.5 dB**. Plan at 0.5 dB rather than the observed 0.70, because the observed value is inflated by selection. The minimal fallback is 100 × 4: about 90% at point estimates and 77% conservatively. Below about 60 sources, no number of crops detects 0.5 dB reliably. Compute is not the obstacle: only three or four arms are needed, not 23. A 20-image pilot drawn from a non-confirmatory source should time the run before committing.

### One primary test, a fixed sequence, and pre-written interpretations

ICH E9's first preference is to avoid multiplicity by naming a single primary variable and contrast ([ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)). The exploratory Holm family of five comparators cost the guidance contrast half its α or more. The confirmatory study should test one primary hypothesis at full α and put every secondary claim in a prospectively fixed sequence. That sequence tests "at the same significance level alpha … moving to the next endpoint only after a success on the previous endpoint", with "no further testing once the sequence breaks" ([FDA guidance](https://www.fda.gov/media/162416/download)).

| Order | Hypothesis | Endpoint | Power at K = 150, m = 4 |
|---|---|---|---|
| H1 (sole primary) | RSGAR > calibration-selected constant (expected S≡0.5) | masked PSNR, source-mean t-test, two-sided α = 0.05 | 98% at 0.5 dB; 90% at 0.4 dB |
| H2 | RSGAR > strongest masked-PSNR constant (S≡0.75) | masked PSNR | 70% at 0.39 dB; 89% at K = 250 |
| H3 | RSGAR > the H1 control | full-image PSNR | 91% at 0.5 dB |
| H4 | RSGAR > unchanged input | masked PSNR | near-certain |
| Gatekeeper family (Holm) | SSIM_masked, clean-region PSNR | as named | opens only if H1 to H4 all pass |

Power for H1 and H2 at K = 150 comes from the analytic power calculation above ([local analysis](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)). The K = 250 and H3 figures were computed for this report with the same formula and the exploratory variance components of those contrasts.

If H2 matters to the course narrative, raise K to about 250 (N ≈ 1,000). Everything else is labelled exploratory and left unadjusted: oracle severity, ablations, deep baselines and real images. FDA states that exploratory endpoints "do not need multiplicity adjustment because they are generally not used to support conclusions" ([FDA guidance](https://www.fda.gov/media/162416/download)).

The primary analysis takes each source's mean of ΔPSNR_masked and runs a one-sample t-test on the K means against 0. With equal m per source this is the REML random-intercept model with Kenward-Roger degrees of freedom. Luke found that combination keeps type-I error near .05 in small samples ([Luke 2017](https://doi.org/10.3758/s13428-016-0809-y)). A balanced design also removes three problems at once: the image- versus source-weighted ambiguity, informative cluster size, and the cluster-size inflation that the current CV of 0.41 causes.

The pre-specified sensitivity analyses, none of which decides the outcome, are:

- an exact or Monte-Carlo sign-flip test on source means, which is valid with few heterogeneous clusters under approximate symmetry ([Canay, Romano & Shaikh](https://doi.org/10.3982/ECTA13081));
- the LMM, reporting σ_b, σ_w and the ICC;
- the Rosner–Glynn–Lee clustered signed-rank test, valid with 20 or more clusters ([clusrank](https://arxiv.org/abs/1706.03409));
- Bouthillier et al.'s probability of outperforming at source level against γ = 0.75 ([Bouthillier et al.](https://arxiv.org/abs/2103.03098));
- optionally, a Bayesian hierarchical model with declared priors and a ±0.1 dB region of practical equivalence, following the HDI+ROPE rule ([Kruschke 2018](https://scholarworks.iu.edu/dspace/items/bada026d-fe1b-4f53-ad5b-db6e8bf99711); [Benavoli et al.](https://jmlr.org/papers/v18/16-305.html)).

Test in dB. Per image, ΔPSNR = 10·log₁₀(MSE_control/MSE_RSGAR), so the mean estimates a log geometric-mean MSE ratio. The exploratory 0.61 dB corresponds to about 13% lower MSE. Raw MSE differences would instead be dominated by the highest-error images ([Keleş et al.](https://arxiv.org/abs/2104.14868)).

Two design decisions keep the contrast clean (inference). First, the primary arms are the ungated severity-guided pipeline and the ungated constant pipeline. The safety gate described later changes coverage for both arms and is tested in its own family. Second, the interpretations are written down before the run:

- p < 0.05 means "confirmed on independent data", with the confidence interval as the magnitude;
- p ≥ 0.05 with an interval excluding 0.5 dB means "no evidence of a practically relevant benefit";
- otherwise, "inconclusive".

A failed primary is never rescued by topping up images. That would require a new, separately registered study.

The real test sets need the same discipline. The 494 SIR2, Real20 and Nature pairs have already been evaluated. Any improvement motivated by those results makes a rerun a second look, not a clean test. Within SIR2, Objects and Postcard reuse 20 scenes each across apertures and glass thicknesses ([SIR2 paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)), so real-photo tests must also cluster by scene. Inference: designate OpenRR-1k's `test_100`, which RSGAR has never seen, as the untouched real test set, optionally alongside 20 to 40 self-captured scenes following the project's capture protocol. Pre-register a real-photo hypothesis on them as a secondary claim.

## Real photographs expose a map that is safe only by inaction

### The operators help real photos; the map cannot find where

The real-photo picture is stark:

- **Classical estimator.** On all 494 real pairs, RSGAR with the classical estimator averages **−0.32 dB against the input**. It makes 50.6% of images worse, 13% by more than 1 dB, and its worst image loses 5.95 dB ([results/real](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/real/summary.md); per-image counts computed from the subset CSVs).
- **Learned U-Net map.** On the 193-pair evaluation subset it averages −0.01 dB. It keeps **75.6% of images within ±0.05 dB of the input**, improves only 2.6% by more than 0.5 dB, and harms 1.6% by more than 1 dB.
- **Oracle severity.** The same operators gain **+1.57 dB** on that subset ([learned_severity summary](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/learned_severity/summary.md)).

The learned map is safe because it barely acts. The restoration operators are not the bottleneck on real photos; localisation is.

The map metrics agree:

- Learned-map PLCC falls from **0.665 on synthetic test images to 0.22 to 0.28 on real pairs**.
- High-severity recall falls to 0.07 to 0.10.
- Against SIR2's physically captured reflection layer, the learned map correlates at 0.24, while the pair-based target reaches 0.71 ([learned_severity summary](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/learned_severity/summary.md)).

On real pairs, |I − T| > 5/255 covers 85 to 90% of pixels. That is consistent with three documented effects:

- Zhu et al.'s "global reflection resulting from ambient light, causing attenuation of the color and contrast" ([Zhu et al. 2024](https://arxiv.org/abs/2311.17320));
- capture imperfections, namely "pixel-level misalignment caused by factors such as glass refraction, equipment vibrations, or environmental influences like wind" and residual colour inconsistencies ([OpenRR-5k](https://arxiv.org/abs/2506.05482));
- slight pixel shifts between input and ground truth, which WindowSeat names as the remaining error source on Nature ([WindowSeat](https://arxiv.org/html/2512.05000v1)).

Inference: the synthetic generator has no analogue of that world, so the estimator learned a mapping that does not transfer.

### Train on real pairs with a target that tolerates real capture errors

Real paired data outweighs every synthesis improvement reported. In ERRNet's study, adding 90 aligned real pairs raised a synthetic-only model from 19.79 to **22.89 dB** ([ERRNet](https://arxiv.org/abs/1904.00637)). Fine-tuning on OpenRR-1k raised a baseline by +0.65 dB on Nature, +1.04 dB on Real and +1.78 dB on SIR2, and DSRNet by +1.15 dB on Real. The same step dropped RDNet-RRNet on SIR2 (25.49 to 24.57) and ERRNet on Nature, so fine-tuning on a different real domain can hurt ([OpenRR-1k paper](https://arxiv.org/html/2506.08299v1)). Location guidance alone is worth +0.4 to +1.1 dB inside networks ([Zhu et al. 2024](https://arxiv.org/pdf/2311.17320v1)). All of these are transmission-PSNR gains for networks. No source reports severity-map gains from real fine-tuning, so the size of RSGAR's improvement is unknown, and the **1.57 dB real-photo oracle gap is its ceiling**.

| Dataset | Pairs | Download size | Licence | Role in RSGAR | Leakage to guard against |
|---|---|---|---|---|---|
| Zhang et al. 2018 "Real" train | 90 (sources say 89 to 109) | under 1 GB together with Nature | Apache-2.0 (repository only) | training, 20% scene-held-out fold | the same download holds Real20; drop the published test indices, then check by SHA-256 and perceptual hash against `data/real/*/index.csv` ([Zhang README](https://github.com/ceciliavision/perceptual-reflection-removal)) |
| Nature train (IBCLN) | 200 | already local (`data/real_train/_archives/ibcln_dataset.zip`) | BSD-2-Clause (repository) | training, held-out fold | contains Nature-test ([IBCLN](https://arxiv.org/abs/1911.06634)) |
| OpenRR-1k | 800 / 100 / 100, with ground truth | Hugging Face, automatic gate | CC BY-NC-SA 4.0 | `train_800` training; `val_100` selection; `test_100` untouched real test | ground truth is an OPPO AI-remover output plus manual retouching, not a physical capture ([HF API](https://huggingface.co/api/datasets/qiuzhangTiTi/OpenRR-1k), [paper](https://arxiv.org/html/2506.08299v1)) |
| OpenRR-5k `val_300` | 300 | 0.13 + 0.28 GB | CC BY-NC-SA 4.0 | real gate calibration after a hash check | overlap with OpenRR-1k test is undocumented ([HF](https://huggingface.co/datasets/qiuzhangTiTi/OpenRR-5k)) |
| RRW subset | 2 to 3 of 14 zips | smallest 0.80 / 0.87 / 1.02 GB; 33 GB total | MIT on the HF card; no repository licence | training; hold out whole video clips | about 150 source videos, so frames from one clip are near-duplicates ([HF API](https://huggingface.co/api/datasets/zhuyr/RRW)) |
| Avoid | DRR (about 270 GB), SIR2+ (same scenes as the SIR2 test set), CDR (dead link), any bundle's `test/` folder | | | | ([DRR](https://huggingface.co/api/datasets/sjtu-deepvision/DRR_data), [SIR2+](https://sir2data.github.io/)) |

Inference: the severity target for real pairs should combine four published ingredients that have never been put together this way:

1. Register the pair with SIFT or ORB plus RANSAC, or with ECC, as DRR and SIR2 do for glass-removed captures ([DAI](https://arxiv.org/html/2503.17347v2)).
2. Fit a robust per-channel affine or 3×3 colour map from T to I on pixels where the gradients agree, preferably in linearised RGB. CDR shows that RGB and gamma-space subtraction leave residuals ([CDR](https://arxiv.org/abs/2108.03380)).
3. Compute a shift-tolerant positive residual, the minimum over 2 to 3 px offsets of max(I − T′, 0).
4. Intersect it with Zhu's MaxRF test, Sobel(I) > Sobel(T), with G_T max-filtered so that a one-pixel edge shift does not fire ([Zhu et al.](https://arxiv.org/abs/2311.17320)).

The fitted gain and offset become a separate scalar "veil" rather than part of the local map. The blur, shift and threshold parameters should be chosen on synthetic pairs with simulated misalignment and colour jitter. ERRNet's ±10 px shifts are a precedent ([ERRNet](https://arxiv.org/abs/1904.00637)). That way the target is tuned only against known ground truth.

The fine-tuning recipe follows the NTIRE 2026 winners at a scale that fits the GPU:

- Batches are roughly half real and half synthetic. The synthetic half keeps exact reflection supervision.
- The loss tolerates misalignment: L1 on blurred maps, or BCE on a dilated MaxRF target, plus TV. On shifted pairs, a plain pixel loss scored 21.85 dB, below the 22.00 dB of the aligned-only baseline ([ERRNet](https://arxiv.org/abs/1904.00637)).
- Patch size grows from 256 to 384–512 px.
- Only flip test-time augmentation is used, because one team found multi-scale TTA "catastrophically harmful (−2.48 dB)" ([NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)).

The current 2.5 M-parameter U-Net trains in about **25 minutes per run at 1.1 GB of reserved VRAM** ([learned_severity summary](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/learned_severity/summary.md)), so several variants fit in a day on the RTX 3060. DSRNet's estimated reflection layer on unlabelled training-domain photos can serve as a soft pseudo-label. Teachers are never run on test images except for final reporting.

### Synthesis changes help less than real pairs, and validation must avoid the test sets

On synthesis, physically based rendering has the clearest real-image evidence, and alternatives often fail:

- **Rendering works.** Fine-tuning Zhang et al.'s model on path-traced images reached 23.18 dB on SIR2-Wild, against 21.34 dB with Wen-style synthesis ([Kim et al. 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kim_Single_Image_Reflection_Removal_With_Physically-Based_Training_Images_CVPR_2020_paper.pdf)). WindowSeat's Blender renders beat alpha blending by about 1.8 dB on Postcard ([WindowSeat](https://arxiv.org/html/2512.05000v1)).
- **Non-linear synthesis hurt.** Wen et al.'s non-linear synthesis lowered SIR2 and Zhang performance when used for fine-tuning ([Wen et al. 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wen_Single_Image_Reflection_Removal_Beyond_Linearity_CVPR_2019_paper.pdf)).
- **Extra synthetic data hurt.** One 2026 challenge team lost 0.83 dB of validation PSNR by adding synthetic data ([NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)).

The cheap changes are therefore the ones that mimic real capture:

- mix in linear light and re-encode, as Kee et al. do with scene-referred images ([Kee et al.](https://arxiv.org/abs/2404.14414));
- add a global veil with transmission attenuation in [0.8, 1], matching the γ₁ term of the DSRNet-style model ([DAI](https://arxiv.org/html/2503.17347v2));
- keep a share of sharp reflections;
- apply few-pixel shifts and exposure jitter between I and T.

None of these changes has an isolated published gain on Real20, Nature or SIR2. Kim et al.'s table carries a deeper lesson: the unchanged input scored **25.89 dB on SIR2-Wild, above every method including the physically trained ones**. The authors state that none of the existing methods "outperforms the unseparated input in both error metrics" on their real test sets ([Kim et al. 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kim_Single_Image_Reflection_Removal_With_Physically-Based_Training_Images_CVPR_2020_paper.pdf)). Abstention is part of good reflection removal, not a defeat.

Operating points must be chosen without the test sets. The selection pool can include:

- OpenRR-1k `val_100`;
- a fixed 20% scene-grouped fold of Zhang-train and Nature-train;
- whole held-out RRW clips;
- a leave-one-dataset-out loop in the style of AdaNEC ([AdaNEC](https://arxiv.org/abs/2204.01505)).

Inference: the objective should maximise mean gain over the input subject to a worst-domain gain of at least 0, which favours settings that transfer. Per-domain validation deltas belong next to the final test numbers, so readers can see whether the test sets behave like the validation domains.

## Deep networks gain 3 dB on real photos and damage the pixels they should leave alone

### The measured damage, and how much a gate can recover

RSGAR already runs three released networks on its GPU, under one evaluation script at 512 px. Its DSRNet result (25.77 dB on the 494-pair average) sits within 0.1 dB of DPIT's re-evaluation (25.84 dB), which makes the setup credible ([deep summary](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/deep/summary.md); [DPIT Table I](https://arxiv.org/html/2505.12641v3)). The networks share one failure: they rewrite pixels where the target equals the input.

| Network (real, 494 pairs) | ΔPSNR vs input | PSNR outside mask (input 39.30) | Images worse than input / by > 1 dB | Worst image | SIR2-Wild: Δ, images worse | Ceiling: perfect outside-mask repair | Ceiling: per-image oracle gate | Peak VRAM allocated / reserved, runtime |
|---|---:|---:|---|---:|---|---|---|---|
| DSRNet (ICCV 2023) | +3.21 dB | 32.94 dB | 8.9% / 4.7% | −9.48 dB | +0.38 dB, 45% | +0.23 dB (Wild +1.02) | +0.18 dB (Wild +1.29) | 1.5 / 2.2 GB, 3.0 s |
| Zhu et al. (CVPR 2024) | +2.91 dB | 31.38 dB | 10.5% / 8.1% | −15.58 dB | +0.44 dB, 40% | +0.34 dB (Wild +1.02) | +0.32 dB (Wild +1.47) | 0.4 / 0.8 GB, 1.0 s |
| Dong et al. (ICCV 2021) | +1.38 dB | 29.97 dB | 29.1% / 15.4% | −9.04 dB | −0.57 dB, 55% | +0.24 dB (Wild +0.78) | +0.38 dB (Wild +1.08) | 0.9 / 1.5 GB, 2.0 s |

Sources: [deep summary](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/deep/summary.md). The harm rates and both ceilings were computed for this report from [real_per_image.csv](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/deep/real_per_image.csv). The mask decomposition of full-image MSE reproduces the stored PSNR exactly.

The two ceilings bound what any severity gate can achieve with these networks on real photos:

- **Outside-mask repair** keeps the input wherever |I − T| ≤ 5/255, which requires knowing the ground truth.
- **The per-image oracle gate** picks the better of input and network for each image.

Both are small on average because the mask covers 86% of real pixels and the outside region has low error. Both are large on SIR2-Wild, where reflections are mild and the networks often lose to the input. On the synthetic test split, perfect outside repair is worth +0.77 dB for DSRNet and +1.07 dB for Dong ([synthetic_per_image.csv](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/deep/synthetic_per_image.csv)).

Inference: the defensible claim for severity-guided fusion with deep networks is threefold. It restores fidelity outside the reflection (where 6 to 9 dB is lost), it cuts the per-image harm rate, and it helps substantially on mildly contaminated scenes. It should not promise a large average PSNR gain. A per-pixel blend could exceed the per-image ceiling by also damping over-corrections inside the mask, so the per-pixel oracle should be reported as the true upper bound.

### Precedent supports every ingredient, but no SIRR paper blends the output back

Each ingredient of the form "output = I + g(S)⊙(D(I) − I)" has precedent outside SIRR:

- **Identity-capable residual control.** CResMD's controllable residual adds α·residual to the input, and α = 0 gives the identity ([CResMD](https://arxiv.org/abs/1912.05293)).
- **Spatial strength maps.** FFDNet's spatially variant noise map beat a uniform map by **30.08 versus 27.45 dB** on non-uniform noise, because the uniform map "fails to remove strong noise in high-noise regions while smoothing out details in low-noise regions" ([FFDNet](https://arxiv.org/pdf/1710.04026)).
- **Severity gating inside a diffusion network.** In FUMO, a severity-driven spatial gate (26.94 dB) beat feeding the same prior as an input (26.87 dB), and both beat no gate (26.55 dB) ([FUMO Table 2](https://arxiv.org/pdf/2603.19036)).

Ensembling evidence argues against expecting much from network-to-network fusion. EnsIR's training-free ensemble gains at most 0.015 dB on super-resolution and deblurring and up to 0.54 dB on deraining. Plain averaging was sometimes worse than the best single model ([EnsIR](https://arxiv.org/html/2410.22959)). The research notes found no SIRR paper that blends a network's output back with the input using a severity map. The nearest analogue is Heydecker et al.'s classical method, which restricts suppression to user-marked regions and warns that naive regional processing "produces noticeable colour shifts at the boundary" ([Heydecker et al.](https://arxiv.org/pdf/1805.11589)).

The literature also documents why networks alter clean regions:

- the training targets themselves require global tone changes, Zhu's ambient veil ([Zhu et al.](https://arxiv.org/html/2311.17320));
- batch normalisation caused colour attenuation and shifting in ERRNet ([ERRNet](https://arxiv.org/html/1904.00637));
- latent compression causes colour drift in diffusion methods ([CLEAR](https://arxiv.org/html/2611.05969));
- confidence maps trained on hard masks "damage non-reflection regions", which cost Dong et al. 2 dB on Real20 (23.34 down to 21.30) ([Dong et al.](https://ar5iv.labs.arxiv.org/html/2012.07131)).

CLEAR found that post-hoc global colour fixes (wavelet and AdaIN) scored below no correction ([CLEAR](https://arxiv.org/html/2611.05969)). Shadow removal points to a better variant. Le and Samaras fitted a per-channel linear map on the non-shadow pixels only, which cut the colour mismatch of the ISTD ground truth from 6.83 to 2.6 ([ISTD+ analysis](https://arxiv.org/pdf/2012.13018)). Inference: fit the network-to-input colour map on low-severity pixels of calibration images, apply it, and then blend. This is an untested SIRR ablation.

### Calibrating the blend curve has a closed form

Write d = D(I) − I and e = T − I at a pixel. The error of I + g·d is then ‖g·d − e‖² = ‖d‖²(g − w*)² + const, with **w* = ⟨e, d⟩/‖d‖²**, which follows from expanding the square. Minimising total pixel MSE over a monotone g(S) is therefore exactly a weighted isotonic regression of w* on S, with weights ‖d‖² ([scikit-learn isotonic regression](https://scikit-learn.org/stable/modules/isotonic.html)). The same identity gives the fair constant baseline, w_c = Σ⟨e, d⟩/Σ‖d‖². It also gives the per-image oracle constant and the per-pixel oracle, which together bracket what any g(S) can achieve. A two-parameter logistic curve is the low-capacity alternative. Both should be compared by GroupKFold cross-validation grouped by source photo ([GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)), reported with bootstrap bands, and frozen before any test image is processed.

CBDNet penalised the more damaging error direction in its noise-level map ([CBDNet](https://arxiv.org/pdf/1807.04686)). Here the direction reverses: over-applying the network in clean regions costs 6 to 9 dB, so an asymmetric fit that leans toward g ≈ 0 at low S is defensible. The weight map should be smoothed with a guided filter that uses the input as guide, as FUMO does for its severity map and Monte-Carlo denoising ensembles do for their weight maps ([FUMO](https://arxiv.org/pdf/2603.19036)).

The choice of S matters more than the curve. Dong's reflection-channel output correlates with oracle severity at **0.68 on synthetic data and 0.46 against SIR2's captured reflection**. RSGAR's learned map reaches 0.22 to 0.28 on real photos, and Zhu's location map 0.01 ([deep summary](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/deep/summary.md)). Inference: gate DSRNet and Zhu with Dong's reflection map, or with a monotone two-input combination of Dong's and RSGAR's maps. This separates "where is the reflection" from "which network removes it best", and stops a network from grading itself.

The calibration data must be clean in two senses. Synthetic calibration images are clean because none of the three networks trained on RSGAR's generator. On real data, Zhang-train and Nature-train are poor calibration sources, because all three networks trained on them and look optimistically good there:

- Dong et al. trained on Nature-200, Zhang-90 and ERRNet's unaligned set ([Dong et al.](https://ar5iv.labs.arxiv.org/html/2012.07131)).
- The DSRNet/RDNet "w/ Nature" setting adds Nature-200 to Zhang-90 ([RDNet Table 1](https://arxiv.org/html/2410.08063v2)).
- Zhu et al. trained on "data used in previous methods" plus RRW ([Zhu et al.](https://arxiv.org/html/2311.17320)).

OpenRR-1k was released in 2025, after all three networks, and is the cleaner real source ([OpenRR-1k paper](https://arxiv.org/html/2506.08299v1)). RRW is clean for Dong and DSRNet but not for Zhu.

On real pairs the network's global tone change is often correct. Calibrating g against e = T − I lets the data decide how much low-S change to keep. Inference: a frequency-split variant, which applies the network's low-frequency change everywhere and gates only its high-frequency change by S, is a worthwhile untested ablation.

The fusion claim needs its own pre-registered secondary family. Per test image, it compares the raw network, the best-constant blend and the severity-guided blend. The tests are paired and scene-clustered within each dataset, and they report in-mask and outside-mask PSNR separately.

A stronger base network also fits within 4 GB:

- **Feasible upgrades.** RDNet and DSIT ship as Apache-2.0 checkpoints in the XReflection toolbox ([XReflection](https://github.com/hainuo-wang/XReflection)). DPIT's table puts them at 26.72 and 26.71 dB on the 494-pair average, against DSRNet's 25.84 ([DPIT](https://arxiv.org/html/2505.12641v3)). Estimate: RDNet's 316 M parameters need about 0.63 GB in fp16, so it should fit with tiling.
- **Out of reach.** DAI (1.74 B parameters), CLEAR (2.27 B), WindowSeat (12.4 B) and FUMO (which also needs Qwen2.5-VL-7B for its priors) are not realistic on this GPU ([CLEAR](https://arxiv.org/html/2611.05969), [WindowSeat](https://arxiv.org/html/2512.05000v1), [FUMO repository](https://github.com/Lucious-Desmon/FUMO)).

Two protocol discrepancies should be stated in the report. RSGAR measures Dong at 24.77 dB on Real20, against 23.08 to 23.34 dB published. CLEAR's Real20 numbers for RDNet and DSIT sit 2 dB below DPIT's. Both show how sensitive Real20 is to resizing.

## A conformal gate with the input as fallback makes "no harm" provable

### Replace TOST with non-inferiority and a certified harm rate

The current confirmatory no-harm family failed. In the oracle low-severity stratum, RSGAR is **−1.715 dB** against the input (90% CI −2.96 to −0.69 dB), outside the ±0.5 dB margin, although low-severity SSIM passed equivalence ([EXPERIMENT_REPORT](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/EXPERIMENT_REPORT.md)). Globally, **21 of 120 test images are worse than the input, 10 by more than 1 dB, and the worst loses 10.3 dB** ([rq2_per_image.csv](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/rq2_per_image.csv)). The one-sided 95% Clopper–Pearson upper bounds on those rates are 24.2% and 13.7%. These were computed with scipy using U(e, n) = Beta⁻¹(0.95; e + 1, n − e), the certification rule of [SafeRestore](https://arxiv.org/abs/2609.03475).

TOST is the wrong instrument. Equivalence requires both one-sided tests to reject ([Lakens 2017](https://doi.org/10.1177/1948550617697177)), so a method that improves some clean regions is penalised for being better. "Do no harm" is a one-sided non-inferiority question. It needs two tests:

- **Mean non-inferiority.** H0: mean ΔPSNR ≤ −δ, rejected when the lower one-sided 95% bound exceeds −δ.
- **Certified harm rate.** P(ΔPSNR < −δ) ≤ α, certified with an exact Clopper–Pearson bound.

The mean test alone can pass while a few images lose 10 dB, so the harm rate is the claim that matches the words.

Clean-region dB losses look large partly because PSNR is a ratio metric, and tiny absolute changes over a near-zero error produce big dB drops. Pair them with an absolute criterion, such as an RMSE increase above 1/255 or the fraction of pixels damaged by more than ε.

No primary source establishes a just-noticeable PSNR difference. FDA's non-inferiority logic sets the margin as a fraction of an established benefit ([FDA non-inferiority guidance](https://anesthesia.bidmc.harvard.edu/CARE/Documents/CARE_articles/FDA%20Guidance/Non-inferiority%20trials.pdf)), and the identity's benefit is zero by definition. The margin is therefore a declared convention. Pre-register δ = 1 dB and α = 0.05 as primary, and also report δ ∈ {0, 0.5}. Do not pick δ from the old test split's numbers.

The old 120 images cannot certify much. With zero harmed images the upper bound is 2.47%, a ≤5% claim tolerates at most one harmed image, and certifying 5% with zero failures needs at least 59 images (same Clopper–Pearson rule, computed with scipy). The 600-image confirmatory set is far more informative. Computed for this report: 0 of 600 harmed gives a 0.50% bound, 12 of 600 (2%) gives 3.22%, and 30 of 600 (5%) gives 6.72%. Image-level bounds assume independent images. A source-level bound over the 150 sources' harm fractions is the honest companion.

### Conformal risk control turns the identity fallback into a guarantee

Conformal risk control (CRC) guarantees E[L_{n+1}(λ̂)] ≤ α for any bounded loss that is monotone in λ. The probability is taken jointly over the calibration and test points, and the bound is tight to within O(1/n) ([Angelopoulos et al., CRC](https://arxiv.org/abs/2208.02814)). RSGAR's key asset is that returning the input never harms, so every harm loss is zero at the conservative end. Joshi et al. call such a fallback "exact-safe" and show that it restores monotonicity, so the guarantee holds under exchangeability alone ([risk-controlled post-processing](https://arxiv.org/abs/2605.06479)).

For a per-image gate that restores only if a harm score g(x) is below τ, CRC reduces to a few lines. With n = 1309 calibration images it tolerates **64 harmful-and-restored calibration images at α = 0.05**, 25 at α = 0.02, and 12 at α = 0.01. Only harmful calibration images move the threshold.

```python
def crc_gate(score_cal, harm_cal, alpha):          # harm_cal: bool, ΔPSNR < -δ on calibration images
    n = len(score_cal); k = int(np.floor((n + 1) * alpha - 1))
    if k < 0: return -np.inf                       # never restore
    hs = np.sort(score_cal[harm_cal])
    return hs[k] if k < len(hs) else np.inf        # restore a test image iff score < tau
```

The guarantee reads: P(restored and ΔPSNR < −1 dB) ≤ 0.05 for test images exchangeable with the calibration images.

The same machinery covers the other harm definitions. Each follows from CRC's monotonicity condition; the β case uses the convexity argument stated with it:

- **Expected dB loss.** The loss is the restored-image dB loss clipped at B = 10 dB, and the guarantee bounds the expected dB loss. The clip adds only 0.008 dB of slack at n = 1309.
- **Global blend strength β.** With out(β) = x + β·M⊙(r − x), the per-image error is affine in β, so MSE is a convex quadratic. The harm event is then an upward ray β > β*_i with a closed-form root, and CRC returns the (k+1)-th smallest β*_i. This holds for MSE-type losses, not SSIM, and only when r does not depend on β.
- **Per-pixel gate.** The loss is the fraction of truly clean pixels damaged by more than ε. It is monotone in the pixel threshold and answers the low-severity failure directly.
- **Conditional harm rate.** P(harm | restored) is not monotone, so it goes through Learn-then-Test (LTT): binomial p-values on the accepted subsample, tested in a fixed sequence from the most conservative threshold. The result holds with probability 1 − δ over the calibration draw ([LTT](https://arxiv.org/abs/2110.01052)).
- **Several parameters at once.** Use disjoint calibration sub-splits, or LTT with Bonferroni over a small grid. Running two CRC calibrations on the same data is not covered by the theorem.

Inference: synthetic calibration images share source photographs, so exchangeability is credible only at source level. Running CRC over source clusters, with the loss defined as the fraction of a source's images harmed, keeps the guarantee valid under clustering.

### The harm predictor only sets coverage; certification sets validity

Validity does not depend on how good the harm score is. A weak score yields low coverage, not a broken guarantee. SafeRestore, the closest abstaining-restoration precedent, ranks images with class-balanced logistic models on a few detector and consistency features. Those scores are explicitly "not calibrated probabilities". SafeRestore tunes a gate on about 30% of its calibration data and certifies it once with Clopper–Pearson bounds on the other 70%. Its results are a useful warning:

- the adaptive policy passed certification in only 1 of 5 repetitions;
- simpler policies passed more often;
- "Removing raw eliminates all passes";
- under distribution shift, evidence-loss incidence rose to 81 to 90% ([SafeRestore](https://arxiv.org/abs/2609.03475)).

For RSGAR, inference suggests these candidate features:

- severity-map statistics (percentiles, area above thresholds, largest component);
- the correlation of S with local texture, which targets the known false positives on bokeh and smooth scenes;
- change energy inside low-S regions;
- disagreement between RSGAR and DSRNet in low-S regions;
- optionally, NR-IQA deltas, treated as weak signals because none is validated for SIRR harm.

The model can be logistic, or a conformalised lower-quantile regression of ΔPSNR in the style of Wen et al.'s adaptive quality bounds ([Wen et al.](https://arxiv.org/abs/2505.09528)). It is fitted on about 60% of calibration sources and calibrated on the other 40%.

Before touching any test image, repeat random calibration/validation splits about 1,000 times inside the calibration data and check that realised harm averages at or below α. Angelopoulos et al. validate their image intervals by repeated resampling in the same way ([image-to-image RCPS](https://arxiv.org/abs/2202.05265)). Report harm–coverage curves for the learned gate, the oracle ordering and a random gate. Mark the certified operating point. Summarise the curves with AUGRC, which reads as the average rate of undetected failures ([Traub et al.](https://arxiv.org/abs/2407.01032)).

### Guarantees do not cross from synthetic to real; recalibrate on real non-test data

Weighted conformal methods correct pure covariate shift, where P(harm | features) is unchanged ([CRC Sec. 4.1](https://arxiv.org/abs/2208.02814); [weighted CP](https://arxiv.org/abs/1904.06019)). Synthetic-to-real is not that kind of shift, because the reflection formation mechanism itself differs. A synthetic-calibrated guarantee therefore says nothing formal about real photos. In MRI, Wen et al. recommend recalibrating when the domain changes ([Wen et al.](https://arxiv.org/abs/2505.09528)).

An obvious shortcut is to split the 494 real test pairs into calibration and certification halves. That would violate the project's rule against tuning on test data, and on SIR2 a random split would also leak scenes, so this report recommends a different route. Calibrate the real-photo gate on a reserved real pool of about 250 pairs that no training or selection step used: OpenRR-5k `val_300` after a hash check against OpenRR-1k `test_100`, or OpenRR-1k `val_100` plus held-out Zhang and Nature folds. At n = 247, CRC tolerates 11 harmful-and-restored images at α = 0.05.

Then certify once on the 494 test pairs and OpenRR-1k `test_100` with Clopper–Pearson bounds. For n = 494 those are 0.60% with zero harmed images, 2.12% with 5, 3.41% with 10 and 5.83% with 20 (same rule, computed with scipy). The statement must say what it covers. It is a guarantee for photos exchangeable with the reserved pool, plus an empirical check with a stated bound on the public benchmarks. Harm measured against OpenRR's retouched ground truth inherits that tool's biases.

## Spend each test set once: the order of work

The sequence below puts validity bookkeeping first, method development on calibration and real training data in the middle, and a single pass over each test set at the end. Every row's impact is an inference unless the row cites a measurement. The machine constraints shape the schedule:

- 14 GB of RAM limits RSGAR to 6 to 8 worker processes.
- 4 GB of VRAM allows one GPU job at a time.
- Any edit to a feature module requires the 12-minute recalibration before experiments.

| Step (indicative days) | Work | Data | Compute on this machine | Validity guard | Expected impact |
|---|---|---|---|---|---|
| 0 (day 1) | Write dated protocol v2. Relabel the 120-image and 494-image results as exploratory or seen. Choose the confirmatory source pool, 150–250 sources plus reserves, and the δ, α and comparator rule. | none new | minutes | hash committed before any confirmatory image exists | Makes every later number credible; the old Holm p = 0.062 is reported unchanged |
| 1 (days 1–3) | CRC and LTT gates on synthetic calibration: harm labels, harm score, β roots, per-pixel gate, risk–coverage curves, 1,000-resplit check | existing synthetic calibration split (1309) | CPU, minutes | source-grouped 60/40 split; test sets untouched | Guarantee E[restored ∧ loss > 1 dB] ≤ 0.05 on synthetic data; coverage cost unknown until run |
| 2 (days 2–7) | Real-pair severity target; mixed-batch U-Net fine-tuning with progressive patches; operating point by leave-one-dataset-out | Zhang-train, Nature-train (local), OpenRR-1k train/val, 2–3 RRW zips | GPU, about 25 min per run at 1.1 GB ([measured](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/learned_severity/summary.md)) | hash dedup against test sets; scene and clip folds | Moves real photos from about 0 dB toward the 1.57 dB oracle ceiling; magnitude unknown |
| 3 (interleaved with 2) | Synthesis upgrades: linear light, global veil, capture-error jitter, sharp share; regenerate calibration data and recalibrate | synthetic | CPU, under an hour to generate plus 12 min to recalibrate | recalibrate after any feature edit | Supports step 2; published evidence is mixed |
| 4 (days 5–9) | Severity-gated fusion: run DSRNet, Zhu and Dong on calibration data and OpenRR train/val; fit g by weighted isotonic regression, against the best constant and the oracles; masked colour map; guided-filter weights; optional RDNet | same, plus XReflection checkpoints | GPU, 1–3 s per image ([measured](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/deep/summary.md)) | GroupKFold by source; never fitted on test data | Recovers much of the 6–9 dB outside-mask loss; global gain bounded by +0.18 to +0.38 dB per-image ceilings (+1.0 to +1.5 dB on SIR2-Wild-like scenes); lower harm rate; RDNet adds about +0.9 dB over DSRNet per [DPIT](https://arxiv.org/html/2505.12641v3) |
| 5 (days 9–10) | Calibrate the real-photo gate on the reserved real pool; freeze all hashes into protocol v2 | about 250 reserved real pairs | minutes | disjoint from training and selection | Real-photo guarantee for that pool |
| 6 (days 10–12) | Confirmatory synthetic run, analysed once by the frozen script, after a 20-image timing pilot on non-confirmatory sources | 600 (or 1,000) new composites plus negatives | 3–4 arms only; time the pilot first | no second look, no top-up | 98% power at 0.5 dB for H1; decisive either way |
| 7 (days 11–13) | Final single pass on the 494 real pairs, OpenRR-1k `test_100` and any captured scenes; Clopper–Pearson certification; scene-clustered tests | test sets | about 95 min with 2 workers for the full classical, learned and oracle evaluation of the 494 (the project's [own estimate](file:///home/xeclipse/extra-2/Sem%205/DIP/Project/rsgar/results/learned_severity/summary.md)); networks under 30 min each | results reported whatever they show | Honest real-photo and no-harm statements |
| 8 (optional) | Capture 20–40 scenes with the glass kept in place; blind two-alternative forced-choice study with 15–20 observers | own captures | days | fresh data never seen during development | Untouched real evidence and human judgement ([Perez-Ortiz & Mantiuk](https://arxiv.org/html/1712.03686v2)) |

The dependencies are real. The no-harm gate (step 1) is part of the method, so it must exist before the freeze. Steps 2 and 4 both change what "RSGAR" is, so the confirmatory run (step 6) has to come after them. Running it now would confirm a method that is about to change. Step 4 can gate with Dong's map even if step 2 underdelivers, which protects the deep-fusion result from the real-map risk. If time runs short, drop steps 3 and 8 first. The parts that carry the scientific argument are the protocol, the gate, the confirmatory run and the single real pass. Steps 2 and 4 are where the method improves.

## Conclusion

The decisive experiment is cheap. Source photographs cost nothing, and a 150-source replication needs only three or four arms. What RSGAR lacks is a frozen claim, not compute. The hardest scientific choice is the definition of "constant strength". The strongest masked-PSNR constant makes nearly half of all images worse, so the fair control is the constant selected by the same rule and budget as RSGAR. The "beats any constant" claim belongs in a pre-registered secondary test with about 250 sources. The same logic reframes safety. "No harm" is achieved by construction, with an identity fallback and conformal risk control, rather than by hoping a mean difference stays inside a margin. A course project that certifies a low harm rate at modest coverage, and reports honestly when certification fails, is following the SafeRestore standard rather than falling short of it.

The project's own measurements narrow the expectations for the two improvement fronts. On real photos the operators are not the problem: oracle severity gains +1.57 dB while the learned map gains nothing. The leverage is in a real-pair severity target and real training pairs, not in new restoration operators. With deep networks, severity guidance pays off in the tails rather than the mean. Perfect repair of clean pixels is worth a few tenths of a dB on average but over a dB on mildly contaminated scenes, and it removes most of the 9% of images that DSRNet makes worse. Reporting those oracle ceilings beside the results keeps the claims honest, and it marks out a contribution no published SIRR paper has made: measuring and certifying what a network does to the parts of a photograph that should not change.

## Outcome of the implemented plan (2026-11-13)

The plan above was implemented and run once under `docs/PROTOCOL_V2.md`, frozen before the confirmatory data
existed. Details are in `results/confirmatory/RESULTS.md`; the outcome record is in `docs/PROTOCOL_V2_OUTCOME.md`.

- **Replication (150 sources).** The guidance claim replicated at every pre-registered comparator:
  - +0.78 dB masked PSNR over S≡0.5, p = 4e-16;
  - +1.47 dB over the tuning rule's S≡0.25;
  - +1.47 dB full-image over S≡0.75;
  - on real photographs, +2.25 dB over S≡0.5.
- **No harm (synthetic).** The conformal gate with the input as fallback certified a restored-and-harmful rate of
  at most 6.6 % (4.8 % observed) and kept +0.86 dB. This replaces the TOST.
- **Deep networks.** On synthetic data, RSGAR's map as a closed-form blend weight for Zhu et al. (2024) gave +1.29 dB
  over the raw network and 5.6 points less harm on all images. The gain comes from reflection-free images; on
  composites the blend costs 0.49 dB. The gated network gained 4.0 dB with certified harm of at most 6.5 %.
- **Real-photo safety did not replicate.** The gate's τ was recalibrated on OpenRR val 101–200 and failed on val
  201–300, which has lighter reflections (16/100 restored and harmful, bound 0.26 against a margin of 0.15). The
  section above warned that guarantees do not cross distributions. This result shows they do not even cross
  consecutive blocks of one real dataset: real calibration must be drawn from the test distribution, or the
  guarantee made conditional on reflection strength.
