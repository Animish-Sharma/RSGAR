# Evaluation practices for single-image reflection removal (SIRR) and severity-adaptive restoration

Notes compiled 2026-11-11. Conventions used below:

- **[fetched]** = I read the page/paper text this session. **[snippet]** = seen only in a search-result excerpt. **[memory]** = stated from prior knowledge, URL given for the canonical source but NOT opened this session; treat as unverified until checked.
- The primary SIR2 benchmark PDFs (ICCV 2017 open-access PDF and the TPAMI author copy) could not be fetched (HTTP 403 / TLS error), so SIR2 metric definitions rest on snippets and secondary papers. This is the biggest verification hole in these notes.

## 1. Which metrics do recent SIRR papers report, and which correlate with human judgement?

### Takeaway
The de-facto 2024-2026 standard is PSNR + SSIM (+ LPIPS) against the ground-truth transmission layer on Real20 / Nature / SIR2, with DISTS, NIQE, MUSIQ and CLIP-IQA appearing as add-ons; the classic SIR2 set (SSIM, SI, NCC, LMSE, regional variants) survives mainly in classical/non-learning papers. Evidence on which metric tracks human judgement for reflection removal is thin and weak: one self-interested table, and one strong demonstration that global PSNR/SSIM can rank the untouched input above real methods.

### Cited Findings
- FUMO (Xu, Zhang, Zhai, Liu; arXiv 2603.19036) evaluates on Nature (20 images), Real (20) and SIR2 (500), 540 images in total, with PSNR/SSIM "to measure fidelity with respect to the ground truth transmission", LPIPS, and CLIPIQA + MUSIQ as "complementary no-reference quality indicators". It does not state colour space, metric library, or LPIPS backbone. [fetched] — [FUMO](https://arxiv.org/html/2603.19036)
- OpenRR-1k reports PSNR, SSIM and LPIPS on 20 Real images, 20 Nature images and the three SIR2 subsets, 454 images total. [snippet] — [OpenRR-1k](https://arxiv.org/pdf/2506.08299)
- SIRR-LMM uses PSNR and SSIM on Real, Nature and SIR2, adds LPIPS, and notes RDNet won the NTIRE 2025 in-the-wild reflection removal challenge. [snippet] — [SIRR-LMM](https://arxiv.org/pdf/2601.07209)
- NTIRE 2026 SIRR-in-the-wild challenge (Cai, Yang, Li, Vasluianu, Timofte et al.; OpenRR-5k: 5,000 training pairs, 300 validation pairs, 100 input-only test images): "we adopt several standard metrics, including PSNR, SSIM, LPIPS, DISTS, and NIQE" on validation, but "the final challenge ranking was determined solely based on the subjective scores achieved on the test set." Colour space not specified. [fetched] — [NTIRE 2026 report](https://arxiv.org/html/2604.10321)
- Gen-SIRR ("Rectifying Latent Space for Generative Single-Image Reflection Removal", Li, Hu, Wang, Hu, Wang, Guo; arXiv 2512.06358) calls PSNR and SSIM "the two most common metrics in SIRR" and reports that on OpenRR-val "the unprocessed, reflection-corrupted input images often achieve the highest SSIM and the second-highest PSNR scores." Input baseline: PSNR 26.64, SSIM 0.941, masked PSNR 22.09, masked SSIM 0.949; their method: 27.76 / 0.843 / 27.19 / 0.984. [fetched] — [Gen-SIRR](https://arxiv.org/html/2512.06358)
- Gen-SIRR's fix is masked metrics: compute "the difference map between the input and the ground truth to generate a reflection mask" (threshold > 5/255) and "calculate metrics specifically within these masked regions." [fetched] — [Gen-SIRR](https://arxiv.org/html/2512.06358)
- Lu, Wang, Guo, Wang ("Single Image Reflection Removal via Self-Supervised Diffusion Models", arXiv 2412.20466) propose a Fourier-domain "Reflection Artifact Measure" RAM = (1/N) Σ |F⁻¹(F(T̂) − F(T))|₁ / |T|₁ (lower is better; it needs ground truth) and report "human correlation" on SIR2 of PSNR 0.76, SSIM 0.79, LPIPS 0.81, RAM 0.85 (Pearson, per the text). The number of raters and images is not given, and the paper describes SIR2 as 500 pairs. [fetched] — [Lu et al.](https://arxiv.org/html/2412.20466)
- "Learned Dual-View Reflection Removal" shows two results with similar PSNR where human examiners strongly preferred one, and runs a 20-participant A/B study. [snippet] — [Niklaus et al.](https://arxiv.org/pdf/2010.00702)
- A 2026 classical (non-learning) SIRR paper (Arif, Khurshid, Gul, J. Imaging 12(9):439, doi 10.3390/jimaging12090439) evaluates on SIR2+ with PSNR, SSIM, global NCC, local NCC, SI, LMSE, MSE and the no-reference BRISQUE, NIQE, PIQE. This is the closest published precedent to RSGAR's setting (classical method, no training). [fetched] — [Arif et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13608750)
- A position paper (Yu, Hu, You, Yin, An, Lin, Li, Dong, Gu; arXiv 2603.00643) tabulates metric adoption in restoration papers: PSNR 96.2%, SSIM 84.6%, LPIPS 50.0%, CLIP-IQA 75.0%, MANIQA 66.7%, MUSIQ 54.5%, NIQE 15.4%, FID 14.3%, user studies 19.2% (denominators differ by metric group; check the table before quoting). It states learned NR metrics "strongly favor images containing abundant high-frequency content", so sharpening raises scores, and some NR metrics score outputs above ground truth. [fetched] — [Yu et al.](https://arxiv.org/html/2603.00643)
- LiveMoments (a different restoration task) reports Spearman correlations of roughly 0.41-0.60 between NIQE/MUSIQ-type scores and human preference, i.e. only moderate. [snippet] — [LiveMoments](https://arxiv.org/pdf/2604.12286)
- LPIPS: Zhang, Isola, Efros, Shechtman, Wang, "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric", CVPR 2018. [memory] — [arXiv 1801.03924](https://arxiv.org/abs/1801.03924)

### Inferences
- Report an **"input (do nothing)" row** in every table. Gen-SIRR shows the identity mapping is a strong baseline on global SSIM; a method that does little will look good. RSGAR's constant-strength control and identity tests are in the same spirit, but the plain mixed input as a scored baseline is the standard sanity anchor.
- RSGAR's region-stratified PSNR/SSIM by oracle severity is the same idea as Gen-SIRR's masked PSNR/SSIM. Adding the exact Gen-SIRR mask (|I − T| > 5/255) as a second, literature-backed definition makes the numbers comparable and citable.
- The RAM human-correlation table is weak evidence (no rater count, no image count, authors' own metric, a table column the text never discusses). It supports at most "LPIPS ≥ SSIM ≥ PSNR in agreement with people", not a quantitative claim.
- No-reference IQA models score naturalness/sharpness. A residual reflection is itself a natural-looking image layer, so NR scores are not designed to detect it, and an over-smoothing remover may be penalised while an untouched input scores well. NR metrics should be reported as "did we damage the image" checks, not as reflection-removal scores. (My reasoning; no source tests this directly.)
- The EPI being non-discriminative in RSGAR is consistent with the SIR2 design choice of adding SI (structure-only) and regional variants rather than a global edge index.

### Gaps
- Colour space and crop conventions are rarely stated. From memory, the widely reused ERRNet/DSRNet evaluation code computes PSNR and SSIM on 8-bit RGB with scikit-image (multichannel SSIM), not on the Y channel as in super-resolution; I did not verify this in any repository this session. State your own convention explicitly (RGB vs Y, data range, SSIM window, border crop) whatever you choose.
- No dedicated public dataset of human quality ratings for reflection-removal outputs was found, so no trustworthy metric-vs-human ranking exists for SIRR. One search only; absence is not proven.
- SIR2 size is reported inconsistently (454 by OpenRR-1k, 500 by FUMO and Lu et al.). From memory the usual split is Objects 200 / Postcard 199 / Wild 55 = 454; unverified here.

## 2. Is there a standard SIR2 evaluation protocol, and what metrics / regional analysis does it use?

### Takeaway
Yes: Wan et al. define a benchmark with global metrics (SSIM-family, NCC, LMSE), a structure-only index SI, and regional versions computed on manually labelled reflection-dominated regions. I could confirm this only from abstracts, snippets and secondary papers, not from the primary PDFs.

### Cited Findings
- Wan, Shi, Duan, Tan, Kot, "Benchmarking Single-Image Reflection Removal Algorithms", ICCV 2017, doi 10.1109/ICCV.2017.423: first captured SIRR dataset "SIR2" with 40 controlled and 100 wild scenes and ground truth for both background and reflection; quantitative and visual comparison of four algorithms "using four error metrics". [snippet] — [ICCV open access PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf); [IEEE Xplore](https://ieeexplore.ieee.org/document/8237685/)
- Journal extension: same title, IEEE TPAMI vol. 45 no. 2, pp. 1424-1441 (2023), introducing "SIR2+" with in-the-wild scenes and glass of diverse colour and non-planar shape. [snippet] — [HKBU record](https://scholars.hkbu.edu.hk/en/publications/benchmarking-single-image-reflection-removal-algorithms/); [author PDF](https://www.comp.hkbu.edu.hk/~renjiewan/renjie_files/tpami.pdf)
- The benchmark uses SI "to put more weight on structural similarity, by removing the components for luminance and contrast in SSIM", adopts "the local MSE (LMSE)" from the intrinsic-images literature, and the authors "manually label reflection-dominated regions and evaluate SSIM values at these regions". [snippet, wording from search excerpts of the paper] — [ResearchGate copy, ICCV version](https://www.researchgate.net/publication/320545711_Benchmarking_Single-Image_Reflection_Removal_Algorithms)
- NCC is described as correlation between predicted and ground-truth transmission after normalising overall intensity; LMSE as local-patch error that exposes spatially concentrated artefacts. [snippet, secondary] — [LowAux-RDNet](https://arxiv.org/pdf/2607.22707)
- Secondary definitions: SI "discards luminance and contrast to focus exclusively on object boundaries"; global NCC "measures the macro-level linear correlation between the restored image and ground truth"; local NCC "performs this correlation within localized regions"; LMSE "localizes the evaluation to specific image regions". SIR2+ subsets as used there: Indoor (40 scenes), Outdoor (100 triplets), In-The-Wild. [fetched] — [Arif et al., J. Imaging 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13608750)
- LMSE originates in Grosse, Johnson, Adelson, Freeman, "Ground truth dataset and baseline evaluations for intrinsic image algorithms", ICCV 2009 (scale-invariant MSE over overlapping local windows). [memory] — [MIT project page](https://www.cs.toronto.edu/~rgrosse/intrinsic/)

### Inferences
- The SIR2 design maps directly onto RSGAR's needs: (a) intensity-invariant metrics (NCC, SI, scale-invariant LMSE) because reflection removal legitimately changes global brightness, which punishes PSNR; (b) regional scores on reflection-dominated areas. Adding SI, NCC and LMSE costs a few dozen lines of NumPy (SI = the structure term of SSIM, i.e. (σxy + c)/(σxσy + c) averaged over windows) and needs no new dependency.
- "SSIMr"/"SIr" in the SIR2 tables are almost certainly SSIM/SI restricted to the labelled reflection regions; no source I read states this explicitly.
- For a classical CPU method, running on SIR2 (or its Wild/Postcard/Object subsets), Real20 and Nature is cheap and is the single most credible upgrade: it is real-photo evaluation *with* ground truth, on the sets every paper uses.

### Gaps
- Exact formulas (window sizes, whether images are intensity-aligned before LMSE/NCC, which of the metrics are the "four"), the list of evaluated methods, and the benchmark's conclusions were not read from the primary source. Read Section "Evaluation" of the ICCV PDF before implementing SI/LMSE to match.
- Whether the TPAMI version includes a human/perceptual study: not verified.
- Dataset access terms (SIR2 is distributed on request via the ROSE lab, from memory) and licences were not checked.

## 3. How are reflection localization/detection maps and severity-adaptive behaviour evaluated?

### Takeaway
There is no SIRR-specific standard for scoring reflection maps; the practical conventions come from glass/mirror/shadow segmentation (IoU, F-measure with β² = 0.3, MAE, BER) and from masked restoration metrics that separate reflection regions from reflection-free ones.

### Cited Findings
- Glass-surface detection papers report IoU = TP/(TP+FP+FN), maximum or weighted F-measure with β² = 0.3 (precision-weighted), MAE between the predicted probability map and ground truth, and balance error rate (BER); some argue the weighted F-measure is more reliable than plain F-beta. [snippet] — [GlassNet](https://arxiv.org/pdf/2108.11117); [RGB-D glass detection](https://arxiv.org/pdf/2206.11250); [Progressive Glass Segmentation](https://arxiv.org/pdf/2209.02280)
- Gen-SIRR derives a reflection ground-truth mask from data rather than annotation: threshold the input-vs-ground-truth difference at 5/255, then score inside the mask. [fetched] — [Gen-SIRR](https://arxiv.org/html/2512.06358)
- Lu et al. report, alongside human correlation, a "Reflection Detection Rate" and "False Positive Rate" for each metric (RAM 89.5% / 6.5%, LPIPS 75.8% / 8.2%, SSIM 71.2% / 9.8%, PSNR 68.4% / 12.3%), i.e. they evaluate a *metric's* ability to flag residual reflection. Protocol details are not given. [fetched] — [Lu et al.](https://arxiv.org/html/2412.20466)
- The SIR2 benchmark's manual labelling of reflection-dominated regions is the earliest regional protocol. [snippet] — [Wan et al. ICCV 2017](https://www.researchgate.net/publication/320545711_Benchmarking_Single-Image_Reflection_Removal_Algorithms)
- Gen-SIRR's human raters classify each output as Success, Incomplete removal, Content deletion, or Artifacts, which separates under-correction from damage to clean content. [fetched] — [Gen-SIRR](https://arxiv.org/html/2512.06358)

### Inferences
- RSGAR's PLCC/SROCC/AUROC/IoU against an oracle map is already richer than typical practice. Worth adding: (a) a precision-recall curve and average precision (threshold-free, robust to class imbalance where reflections cover a small area); (b) MAE and max-F(β² = 0.3) for comparability with the segmentation literature; (c) a calibration/reliability plot, since the map is used as a continuous control signal rather than a mask.
- The oracle map depends on how it is defined. Reporting map quality against two oracle definitions (e.g. RSGAR's own and the |I − T| > 5/255 mask, or relative |I − T|/T) shows the conclusion is not an artefact of the oracle.
- Severity-adaptive behaviour is best shown as a 2×2 decomposition per image: error **inside** the reflection mask (did we remove it) and error **outside** (did we preserve clean content), each versus the input baseline. The outside-mask change relative to the input is a direct "do no harm" score; pairing it with the identity test on clean images covers both the regional and whole-image cases.
- A downstream-utility test of the map is more persuasive than correlation alone: replace the predicted map with (i) the oracle, (ii) a constant, (iii) a spatially shuffled or blurred version of itself. RSGAR has (i) and (ii); (iii) shows whether *spatial* accuracy, not just the mean level, drives the gain.

### Gaps
- I did not find the evaluation section of Dong et al., "Location-aware Single Image Reflection Removal" (ICCV 2021), the main SIRR paper with an explicit reflection confidence map; whether they score the map quantitatively is unknown.
- No paper was found that validates a continuous *severity* map (as opposed to a binary mask) against human-annotated severity.

## 4. How to evaluate on real photos without ground truth?

### Takeaway
Current SIRR practice on ground-truth-free photos is human judgement, with NR-IQA as a secondary indicator: NTIRE 2026 ranks entries purely on three rated criteria, and papers use small pairwise or categorical studies (5-20 raters). A blind two-alternative forced-choice study with around 15-20 observers, scaled with Thurstone/Bradley-Terry and bootstrapped over observers, is the defensible low-cost option.

### Cited Findings
- NTIRE 2026: five experienced practitioners rated test outputs on Reflection Removal Cleanliness (C), Artifacts (A) and Overall Image Quality (Q; colour fidelity, texture, sharpness, detail, exposure, contrast), combined as S = 0.25C + 0.25A + 0.5Q. The rating scale and how raters were aggregated are not stated. [fetched] — [NTIRE 2026 report](https://arxiv.org/html/2604.10321)
- Gen-SIRR: 5 evaluators, categorical judgement against ground truth (Success / Incomplete removal / Content deletion / Artifacts); reports average success rate, a consensus rate (all evaluators agree) and an any-rater rate, e.g. 96.6% average success vs 41.2% (DAI) and 30.4% (RDNet) on OpenRR-val. [fetched] — [Gen-SIRR](https://arxiv.org/html/2512.06358)
- Zhang, Ng, Chen (CVPR 2018, "Single Image Reflection Separation with Perceptual Losses") ran an Amazon Mechanical Turk pairwise study: 80 real images, raters pick the result closer to a reflection-free image; 84.2% preference over CEILNet and 87.8% over Li and Brown. The supplement describes 160 comparisons in two HITs of 80, 5 sentinel (attention-check) pairs per HIT, discarding users who fail more than one. [snippet] — [paper](https://arxiv.org/pdf/1806.05376); [supplement](https://mail.cqf.io/papers/Reflection_Separation_Supplementary_Material_CVPR2018.pdf)
- Dual-view reflection removal: 20-participant A/B study. [snippet] — [Niklaus et al.](https://arxiv.org/pdf/2010.00702)
- OpenRR-5k includes a 100-image real test set without ground truth; NIQE is reported alongside full-reference metrics. [snippet] — [OpenRR-5k](https://arxiv.org/html/2506.05482v1)
- FUMO reports CLIP-IQA and MUSIQ only on the benchmarks with ground truth; for its in-the-wild images it gives qualitative results only. [fetched] — [FUMO](https://arxiv.org/html/2603.19036)
- Perez-Ortiz and Mantiuk, "A practical guide and software for analysing pairwise comparison experiments" (arXiv 1712.03686): recommends "two-alternative-force-choice experiments without ties"; vote counts are only ordinal; scale with Thurstone Case V by maximum likelihood into JOD units where "the difference of 1 JOD indicates that 75% of observers selected one condition as better than the other"; RMSE and confidence intervals "can be very large if the number of observers is less than 20"; each observer should repeat comparisons at least 3 times for outlier screening; 95% CIs by bootstrap resampling of participants (usually more than 500 resamples); a distance prior improves small-sample estimates; incomplete designs comparing neighbouring conditions are efficient. Matlab code: github.com/mantiuk/pwcmp. [fetched] — [guide](https://arxiv.org/html/1712.03686v2); [software](https://github.com/mantiuk/pwcmp)
- Thurstone and Bradley-Terry "present very similar solutions" in practice. [snippet] — [Mikhailiuk et al.](https://www.cl.cam.ac.uk/~rkm38/pdfs/mikhailiuk2018tid_psych_scaling.pdf)
- ITU-R guidance: at least 15 observers after screening. [snippet; BT.500-15 text itself not read] — [ITU-R BT.1788](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1788-0-200701-W!!PDF-E.pdf); [BT.500-15 contents](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.500-15-202305-I!!TOC-HTM-E.htm)
- PROVE (object-removal benchmark): 20 participants rank outputs, aggregated by Borda count; metric agreement measured with Kendall's tau and Spearman's rho. [snippet] — [PROVE](https://arxiv.org/pdf/2605.14534)
- Learned NR metrics can be inflated by sharpening and sometimes rate outputs above ground truth. [fetched] — [Yu et al.](https://arxiv.org/html/2603.00643)

### Inferences
- A feasible student-scale protocol, in three tiers of evidence:
  1. **Real photos with ground truth** (SIR2 subsets, Real20, Nature): full-reference metrics plus masked metrics. Strongest evidence, no humans needed.
  2. **Own real photos without ground truth** (suggest 30-40 scenes, each a distinct scene so scene = cluster; include some reflection-free controls): blind randomised 2AFC between RSGAR, the uniform/constant-strength control and the Li-Brown baseline, with the input shown as reference. Two questions per pair, mirroring NTIRE's C and A criteria: "which has less reflection?" and "which has fewer artefacts / better preserves the scene?". Target 15-20 observers; include 3-5 sentinel pairs (e.g. input vs. obviously degraded) and repeat a subset to measure self-consistency.
  3. **Rater classification** of each RSGAR output with the Gen-SIRR taxonomy (success / incomplete / content deletion / artefacts) by 3-5 raters, reporting per-category rates and inter-rater agreement. This gives failure-mode evidence that preference scores hide.
- With three methods the full design is only 3 pairs per image; 35 images × 3 pairs × 2 questions is about 210 judgements, roughly 15-20 minutes per observer.
- Analysis: per-pair preference proportion with a CI that treats the observer (and image) as the resampling unit, not the individual vote; Thurstone/Bradley-Terry scale values with bootstrap over observers; a mixed-effects logistic model with random intercepts for observer and image is the model-based alternative.
- No-reference metrics on these photos should be framed as *non-inferiority* checks versus the input (e.g. NIQE/BRISQUE/MUSIQ not worse by more than a pre-set margin), plus a report of how often NR metrics agree with the human 2AFC outcome. That agreement number is itself a small contribution, since the literature has no such study for SIRR.
- A reference-free "reflection residue" score can be built from RSGAR's own severity map (mean severity before vs. after), but it is circular for RSGAR: the method optimises the quantity being measured. Use it only with an *independent* detector, or report it clearly as a self-consistency diagnostic.

### Gaps
- No published, validated no-reference reflection-residue metric was found.
- No SIRR paper found reports NR-IQA together with a user study on the same ground-truth-free set, so NR/human agreement for this task is unknown.
- Sample-size justification in SIRR user studies is essentially absent; the 15-20 observer guidance comes from general IQA methodology, not from SIRR work.
- Fleiss' kappa / Krippendorff's alpha for rater agreement: standard, but no source was consulted here.
- Course/institution rules on collecting ratings from classmates (consent, anonymity) were not researched.

## 5. Statistics for clustered images, multiple comparisons, effect sizes, equivalence tests and pre-registration

### Takeaway
RSGAR's existing statistics (paired tests, Holm, cluster-level Wilcoxon, cluster bootstrap) are already well above what SIRR papers report; the gaps are effect sizes with intervals as the headline, equivalence (TOST) tests for the "does no harm" claims, a clustered-data-aware primary test, and a written plan fixed before the final run. With 18 source photos, the effective sample size is closer to 18 than 120.

### Cited Findings
- Rosner, Glynn, Lee (Biometrics 2006) extend the Wilcoxon signed-rank test to clustered paired data by adjusting the variance, with the cluster as the unit of randomisation; the large-sample approximation is valid for 20 or more clusters, and ignoring clustering gives invalid type I error and underestimated variance. Datta and Satten's within-cluster-resampling variant stays valid when cluster size is informative. The effective sample size of clustered data differs from the number of observations. [snippet, via the clusrank paper] — [Jiang et al., clusrank](https://arxiv.org/pdf/1706.03409)
- Demšar (JMLR 2006) recommends the Wilcoxon signed-ranks test for two methods and the Friedman test with post-hoc tests for more than two, and introduced critical-difference diagrams. [snippet] — [Demšar 2006](https://jmlr.org/papers/v7/demsar06a.html)
- Pairwise Wilcoxon tests are typically paired with a familywise correction such as Holm; Corani et al. warn the signed-rank test readily rejects for practically negligible differences when many datasets are used. [snippet] — [stable multiple-comparison benchmarks](https://arxiv.org/pdf/2305.11921); [Benavoli, Corani, Mangili](https://ar5iv.arxiv.org/html/1505.02288)
- Equivalence testing: the two one-sided tests (TOST) procedure (Schuirmann 1987) tests whether an effect lies within bounds set by a smallest effect size of interest (SESOI). Lakens 2017 (doi 10.1177/1948550617697177) and Lakens, Scheel, Isager 2018 (doi 10.1177/2515245918770963) are the standard tutorials; setting bounds from the effect one happens to have power for has been criticised as circular. [snippet] — [Lakens 2017, PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906)
- Example of mixed-effects modelling in restoration evaluation: a 2026 underwater-reconstruction study fits linear mixed-effects models with a random grouping term over 626 groups and reports Wald tests and fixed-effect contrasts. [snippet] — [arXiv 2608.11425](https://arxiv.org/pdf/2608.11425)
- Uncertainty reporting is inconsistent in the restoration literature (a paper's own checklist answers "No" to reporting error bars/significance); the position paper argues single-score leaderboards should give way to scenario-aware reporting by content and degradation type. [snippet / fetched] — [EnsIR](https://arxiv.org/pdf/2410.22959); [Yu et al.](https://arxiv.org/html/2603.00643)
- For pairwise human data, significance between conditions must account for correlated scale values (variance of a difference v_ij = Σ_ii + Σ_jj − 2Σ_ij), and CIs come from resampling participants. [fetched] — [Perez-Ortiz and Mantiuk](https://arxiv.org/html/1712.03686v2)

### Inferences
- **Unit of analysis.** 120 crops from 18 photos are pseudo-replicates. Make the cluster-level analysis the *primary* one (per-source mean of paired differences, then an exact Wilcoxon signed-rank or sign-flip permutation test over 18 sources) and demote the image-level tests to secondary. Eighteen clusters is below the 20 at which the Rosner-Glynn-Lee asymptotic approximation is stated to hold, which is another reason to use exact/permutation tests at the cluster level. With n = 18 the smallest achievable two-sided exact p is 2/2^18, so power is not the issue; generalisation across scenes is.
- **More clusters beats more crops.** Adding source photos (or real benchmark scenes) raises the effective sample size; adding crops per photo mostly does not. Report the intraclass correlation of per-image differences to quantify this.
- **Headline = effect size + interval.** Report the mean paired difference (dB, SSIM units) with a cluster-bootstrap 95% CI, plus a standardised paired effect (d_z) or a rank effect (matched-pairs rank-biserial / probability of superiority) and the win/tie/loss count over sources. P-values second.
- **Equivalence claims.** "Clean images are left unchanged" and "reflection-free regions are preserved" are equivalence claims; a non-significant difference does not support them. Use TOST with a pre-stated margin, e.g. |ΔPSNR| in reflection-free regions < 0.5 dB or ΔSSIM < 0.01. These margins are my suggestion, not literature values; justify them (e.g. below a just-noticeable change, or a fraction of the between-method gap) and fix them in advance. Non-inferiority (one-sided) is enough for "not worse than input".
- **Multiplicity.** Define families explicitly (e.g. primary family = RSGAR vs each baseline on one primary metric; secondary families per metric group) and apply Holm within family. Name ONE primary metric and ONE primary comparison beforehand; everything else is exploratory and labelled so.
- **Model-based alternative.** A linear mixed model `metric ~ method * severity_regime + (1 | source) + (1 | source:image)` tests the adaptivity claim directly as a method × regime interaction, which is the actual scientific claim of the project.
- **Friedman + Nemenyi/critical-difference diagram** over sources is a compact way to show the ranking of all methods (RSGAR, uniform control, Li-Brown, oracle, input).

#### Recommended evaluation plan (consolidated; to be frozen in a dated `EVAL_PLAN.md` committed before the final run)
1. Hypotheses: H1 RSGAR > constant-strength control on masked (reflection-region) PSNR; H2 RSGAR equivalent to input outside the mask and on clean images (TOST); H3 predicted map closes a stated fraction of the constant-to-oracle gap.
2. Data: existing synthetic set (cluster = source photo); a real ground-truth set (Real20 / Nature / SIR2 subset); 30-40 own real photos without ground truth. All tuning/calibration on data disjoint at the *source* level from every test set.
3. Metrics: primary = masked PSNR. Secondary = global PSNR/SSIM (convention stated), LPIPS, SI, NCC, LMSE, outside-mask ΔPSNR vs input. Drop or footnote EPI. Map metrics: SROCC, AUROC, AP/PR curve, IoU, MAE. Ground-truth-free: 2AFC preference, failure-category rates, NR-IQA non-inferiority.
4. Baselines in every table: input (identity), constant strength, Li-Brown, oracle severity.
5. Statistics: cluster-level exact tests, Holm within pre-declared families, effect sizes with cluster-bootstrap CIs, TOST margins stated, analysis code and seeds fixed.
6. Reporting: per-dataset and per-severity tables, failure cases shown, deviations from the plan listed.

### Gaps
- No source was found (in one search) that gives best-practice guidance specifically for clustered test images in image restoration, or a primary citation for the cluster bootstrap; from memory, Field and Welsh, "Bootstrapping clustered data" (JRSS-B 2007) and Davison and Hinkley (1997) are the usual references. Unverified.
- No evidence was found that pre-registration is practised in image-restoration papers; the recommendation is borrowed from psychology/ML-reproducibility practice. A formal registry is unnecessary for a course project; a timestamped plan in git serves the purpose.
- Holm (1979) and effect-size references (Cohen's d_z, rank-biserial) were not looked up.
- No field-standard equivalence margin for PSNR/SSIM exists that I could find.

## 6. Which Python packages implement these metrics on CPU, and what do they depend on?

### Takeaway
PSNR, SSIM, SI, NCC, LMSE and all the statistics need only NumPy/SciPy/scikit-image, which the project already has. LPIPS, DISTS and every learned NR metric (MUSIQ, MANIQA, CLIP-IQA, TOPIQ) require PyTorch via `pyiqa` or `piq`; even pyiqa's classical NIQE/BRISQUE/PIQE come through its PyTorch code path. The project environment currently has no PyTorch.

### Cited Findings
- Local environment check (this session): the project `.venv` is Python 3.12.13 with numpy 2.5.4, scipy 1.18.1, scikit-image 0.26.0, scikit-learn and OpenCV; no torch, pyiqa, piq, lpips, pandas or statsmodels; no `pip` inside the venv (`uv` is at `/home/xeclipse/.local/bin/uv`). System Python is 3.14.4. `requirements.txt` / `pyproject.toml` list numpy, scipy, scikit-image, opencv-python-headless, matplotlib, pyyaml, tqdm, scikit-learn, joblib. — local inspection of `/home/xeclipse/extra-2/Sem 5/DIP/Project/rsgar`
- `pyiqa` (IQA-PyTorch; Chen and Mo, 2022): `pip install pyiqa`; usage `pyiqa.create_metric('lpips', device=torch.device('cpu'))`, inputs (N,3,H,W) RGB in [0,1] or file paths; `metric.lower_better` gives the direction; `pyiqa.list_models()` lists metrics; weights are downloaded from Hugging Face into `~/.cache/torch/hub/pyiqa/` (needs network on first use); results calibrated against official MATLAB/Python implementations; benchmark tables report CPU and GPU time on 1080×800 inputs. [fetched] — [README](https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/README.md)
- pyiqa metric names confirmed in its model card: FR `psnr`, `psnry`, `ssim`, `ssimc`, `ms_ssim`, `cw_ssim`, `fsim`, `gmsd`, `vif`, `vsi`, `nlpd`, `mad`, `lpips`, `lpips-vgg`, `dists`, `pieapp`, `topiq_fr`, `ahiq`, `ckdn`; NR `niqe`, `niqe_matlab`, `ilniqe`, `brisque`, `brisque_matlab`, `piqe`, `pi`, `nrqm`, `musiq` (KonIQ default; `-spaq`, `-paq2piq`, `-ava`), `maniqa` (`-kadid`, `-pipal`), `clipiqa` (RN50 default), `clipiqa+`, `topiq_nr`, `arniqa`, `liqe`, `qalign`, `dbcnn`, `hyperiqa`, `nima`. [fetched] — [ModelCard](https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/docs/ModelCard.md)
- Older pyiqa releases list requirements of Python >= 3.8 and PyTorch >= 1.10; current exact pins not confirmed. [snippet] — [PyPI pyiqa 0.1.6.1](https://pypi.org/project/pyiqa/0.1.6.1)
- `piq` (Kastryulin, Zakirov, Prokopenko, Dylov; arXiv 2208.14818): "pure PyTorch with bare minima of additional dependencies"; FR: PSNR, SSIM, MS-SSIM, IW-SSIM, VIFp, FSIM, SR-SIM, GMSD, MS-GMSD, VSI, DSS, HaarPSI, MDSI, LPIPS, PieAPP, DISTS; NR: TV, BRISQUE, CLIP-IQA; README states support for Python 3.7-3.10. [fetched] — [piq README](https://raw.githubusercontent.com/photosynthesis-team/piq/master/README.rst)
- Rosner-Glynn-Lee clustered Wilcoxon tests are implemented in the R package `clusrank`. [snippet] — [clusrank paper](https://arxiv.org/pdf/1706.03409)
- Pairwise-comparison scaling software `pwcmp` is Matlab. [fetched] — [pwcmp](https://github.com/mantiuk/pwcmp)

### Inferences
- **No new dependency needed** for: PSNR/SSIM (`skimage.metrics`), masked PSNR/SSIM (use `structural_similarity(..., full=True)` and average the SSIM map inside the mask), SI, NCC, LMSE, PR/AP/AUROC (`sklearn.metrics`), Wilcoxon/Friedman/permutation/bootstrap (`scipy.stats`), TOST (two one-sided paired tests by hand with `scipy.stats.ttest_rel(..., alternative=...)` on shifted differences, or Wilcoxon equivalents), Bradley-Terry/Thurstone (a 20-line maximum-likelihood fit with `scipy.optimize`).
- **Optional extra group** (suggest `[project.optional-dependencies] perceptual = ["torch", "pyiqa"]`, installed CPU-only, e.g. `uv pip install torch --index-url https://download.pytorch.org/whl/cpu` then `uv pip install pyiqa`): LPIPS, DISTS, NIQE, BRISQUE, MUSIQ, CLIP-IQA. Keeping it optional preserves the classical, lightweight core and lets tests skip when torch is absent. The CPU-only torch wheel is on the order of 200 MB plus downloaded weights (my estimate, not checked).
- Prefer pyiqa over piq: broader NR coverage (NIQE, MUSIQ, MANIQA), MATLAB-calibrated results, and piq's README only claims Python up to 3.10 while the project runs 3.12.
- **Approximate CPU cost (my estimates, NOT measured or sourced; verify with a 5-image timing run):** PSNR/SSIM/SI/NCC/LMSE/GMSD/FSIM: milliseconds to tens of milliseconds per image. NIQE/BRISQUE/PIQE: around 0.1-1 s. LPIPS-AlexNet: around 0.05-0.3 s; LPIPS-VGG and DISTS: around 0.5-2 s. MUSIQ, CLIP-IQA: around 1-5 s. MANIQA (ViT, multi-crop) and TOPIQ: several seconds. Q-Align and other large vision-language metrics: impractical on CPU. For 120 synthetic + roughly 500 real images and 4-5 methods, the LPIPS/DISTS/NIQE/MUSIQ/CLIP-IQA set should finish in tens of minutes on the 16-core, 14 GB machine; pyiqa's own benchmark CSVs give reference timings at 1080×800.
- Suggested minimal perceptual set: **LPIPS (AlexNet) + DISTS** for full-reference, **NIQE + MUSIQ + CLIP-IQA** for no-reference. This matches NTIRE 2026 (LPIPS, DISTS, NIQE) and FUMO (MUSIQ, CLIP-IQA), so each choice has a citable precedent. Record package version, metric variant names and weights, since scores are not comparable across variants.
- Learned metrics resize or crop internally and expect 3-channel sRGB in [0,1]; feed full images (not tiny crops) and the same resolution for every method.

### Gaps
- Current pyiqa/torch version pins and whether pyiqa installs cleanly on Python 3.12 in this venv were not tested (nothing was installed).
- No sourced CPU timings; all cost figures above are estimates.
- From memory and unverified: the standalone `lpips` package (Zhang et al.) also needs PyTorch; `opencv-contrib-python` ships a BRISQUE implementation (`cv2.quality`) that needs model files and conflicts with `opencv-python-headless`; `statsmodels` provides mixed models (`mixedlm`) and `ttost_paired`; `choix` provides Bradley-Terry fitting; `pingouin` provides effect sizes. None were checked this session.
- A torch-free NIQE exists in principle (it is a classical natural-scene-statistics model) but I did not identify a maintained NumPy-only package.
