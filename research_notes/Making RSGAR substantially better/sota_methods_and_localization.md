# State-of-the-art single-image reflection removal (SIRR) and explicit reflection localization, 2015-2026

Research date: 2026-11-11. All numbers are author-reported or third-party re-evaluations as cited; none were reproduced here. "Real20" = Zhang et al. 2018 test set (20), "Nature" = IBCLN/Li et al. 2020 test set (20), SIR2 = Objects (200) / Postcard (199) / Wild (55).

Naming hazard for the report writer: "RDNet" means two different things. In Zhu et al. CVPR 2024 it is the *Reflection Detection Network* (a location-map predictor). In Zhao et al. CVPR 2025 it is the *Reversible Decoupling Network* (a full SIRR model, no location map). Likewise "RRW" is used by later papers as the method name for Zhu et al. 2024, and "LANet" / "Dong et al." both mean Dong et al. ICCV 2021.

## Which methods predict reflection location / confidence / strength maps, and how are those maps defined, supervised, and used?

### Takeaway
Four distinct map definitions exist in the literature: (1) Dong et al. 2021's sigmoid "reflection confidence map" learned *implicitly* through a composition loss, (2) Zhu et al. 2024's binary "MaxRF" map computed *explicitly* from a (mixture, transmission) pair as "Sobel gradient of I exceeds Sobel gradient of T", regressed by a detector and concatenated to the removal network's input, (3) FUMO 2026's VLM-scored patch-level "reflection intensity prior" described by its authors as a "pixel-level soft severity map", and (4) Han et al.'s learned patch reflectance/intensity prior. In every case the map is fed to a learned restorer (concatenation or gating); none drives hand-designed, severity-adaptive operators as RSGAR does, and the reported gains from adding the map are modest (roughly 0.4-1.1 dB PSNR).

### Cited Findings

**Dong et al., "Location-aware Single Image Reflection Removal", ICCV 2021, pp. 5017-5026, arXiv:2012.07131 (a.k.a. LANet / LASIRR)**
- Authors: Zheng Dong, Ke Xu, Yin Yang, Hujun Bao, Weiwei Xu, Rynson W.H. Lau. The network "has a reflection detection module to regress a probabilistic reflection confidence map" that "tells if a region is reflection-dominated or transmission-dominated", used as a cue to control feature flow; the design is recurrent — [arXiv abstract](https://arxiv.org/abs/2012.07131), [CVF page](https://openaccess.thecvf.com/content/ICCV2021/html/Dong_Location-Aware_Single_Image_Reflection_Removal_ICCV_2021_paper.html)
- Map head: input X_in = [I, previous transmission estimate]; a 3x3 conv initialised to the Laplacian kernel [0,-1,0;-1,4,-1;0,-1,0] and fine-tuned (gradient clipping 0.25 keeps it near the Laplacian); applied at scales 1, 1/2, 1/4, 1/8, upsampled and concatenated; then three SE-ResBlocks + PReLU, conv, sigmoid gives the map C — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2012.07131)
- Supervision is implicit, with no ground-truth reflection mask: the composed image is I_hat = (1 - C) * T + R (ground-truth T and R, gamma-corrected), and the map loss is a recurrence-weighted MSE between I and I_hat (theta = 0.85, N = 3 iterations) — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2012.07131)
- The paper also tested a directly supervised alternative (BCE against thresholded ground-truth masks); per its Table 3 this performed *worse* than the implicit composition loss — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2012.07131) (as summarised by the fetch tool; I did not read Table 3's numbers myself)
- Size/cost: 10.926 M parameters; 111.63 G FLOPs per iteration (vs 130.88 G for IBCLN); about 0.068 s for a 400x540 image (GPU) — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2012.07131). A later independent table gives 10.93 M params and 256.11 G FLOPs at 224x224 — [DPIT, arXiv:2505.12641v3](https://arxiv.org/html/2505.12641v3). The two FLOP figures are not directly comparable (different input sizes / iteration counting); treat as conflicting.
- Training data: ~13,700 synthetic 256x256 pairs (Fan et al. data, alpha in [0.8, 1.0]) plus 540 real pairs (200 Nature, 90 Zhang et al., 250 unaligned ERRNet) — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2012.07131)
- Own reported results (PSNR/SSIM): Postcard 23.724/0.903, Objects 24.361/0.898, Wild 25.731/0.902, Real20 23.338/0.812, Nature 23.451/0.808, average over 494 images 24.179/0.893 — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2012.07131)
- Code and one pretrained `model.pth` (Google Drive) are public; README says tested on Python 3.7.3 / PyTorch 1.2.0 and that it runs on CPU or GPU (GPU optional); inference via `python3 inference.py`; no licence stated on the repo page; README does not say whether the confidence map is saved — [GitHub zdlarr/Location-aware-SIRR](https://github.com/zdlarr/Location-aware-SIRR)

**Zhu et al., "Revisiting Single Image Reflection Removal In the Wild", CVPR 2024, pp. 25468-25478, arXiv:2311.17320**
- Maximum Reflection Filter (MaxRF): compute Sobel gradient maps G_I and G_T of the reflection-contaminated image I and the transmission image T; M_local(i,j) = 1 if G_I(i,j) > G_T(i,j), else 0. Rationale given: global ambient reflection *reduces* the gradients of the original transmission content, so what survives the comparison "are the gradients indicative of the local reflection contents" — [arXiv PDF, Sec. 3-4.1, Eq. 1](https://arxiv.org/pdf/2311.17320v1)
- The paper distinguishes two reflection components: global ambient reflection (attenuates colour/contrast) and local reflections (virtual images of camera-side objects, occupying part of the image); MaxRF targets only the local component — [arXiv PDF](https://arxiv.org/pdf/2311.17320v1)
- Cascaded framework: a Reflection Detection Network ("RDNet": pretrained backbone + residual blocks + interpolation) predicts M_local from I alone; loss is L1(M_local, M_hat) + gamma * TV(M_hat). The Reflection Removal Network ("RRNet", a standard restoration backbone) takes Concat([I, M_hat]) and is trained with L1 + VGG-19 perceptual loss — [arXiv PDF, Eq. 2-5](https://arxiv.org/pdf/2311.17320v1)
- Ablation (PSNR, Nature / Real / SIR2): detector + remover without extra data 25.37 / 22.65 / 24.93; remover + RRW data but no detector 25.49 / 23.38 / 24.82; full 25.96 / 23.82 / 25.45. So the location map adds about +0.47 / +0.44 / +0.63 dB on top of the same data — [arXiv PDF, Table 3](https://arxiv.org/pdf/2311.17320v1)
- Bolting the detector in front of older networks also helps: Zhang et al. 2018 22.31/20.16/23.07 -> 23.02/20.76/23.46; ERRNet 22.57/20.67/22.97 -> 23.64/21.15/23.57 (Nature/Real/SIR2 PSNR) — [arXiv PDF, Table 4](https://arxiv.org/pdf/2311.17320v1)
- The paper contrasts itself with Dong et al.: "LANet employs the linear composition loss to implicitly deduce the reflection confidence maps", whereas MaxRF gives an explicit target; a stated failure case is saturated reflections — [arXiv PDF, Sec. 5.4, Fig. 7-8](https://arxiv.org/pdf/2311.17320v1)
- RRW dataset: 14,952 real pairs, average 2580x1460, from ~150 video clips (iPhone 13 and Canon EOS 200D II), transmission captured by blocking camera-side light with black velvet cloth — [arXiv PDF, Table 1 and Sec. 4.3](https://arxiv.org/pdf/2311.17320v1); dataset at [HuggingFace zhuyr/RRW](https://huggingface.co/datasets/zhuyr/RRW)
- Cost per an independent table: 19.67 M trainable parameters and 12.33 G FLOPs at 224x224, by far the lightest of the modern networks listed there (DSRNet 276.59 G, DSIT 233.09 G, RDNet-2025 183.90 G) — [DPIT, arXiv:2505.12641v3, Table II](https://arxiv.org/html/2505.12641v3)
- Repo: code and dataset links are public; the repo contains a `ckpt` folder, `testing.py` and `command.txt`, but the README does not describe weights, licence or requirements — [GitHub zhuyr97/Reflection_RemoVal_CVPR2024](https://github.com/zhuyr97/Reflection_RemoVal_CVPR2024). Later papers evaluate it "with official pretrained weights", implying weights exist — [DPIT](https://arxiv.org/html/2505.12641v3)

**FUMO: Xu et al., "FUMO: Prior-Modulated Diffusion for Single Image Reflection Removal", arXiv:2603.19036 (March 2026)**
- Extracts two priors from the mixed image: "an intensity prior that estimates spatial reflection severity and a high-frequency prior that captures detail-sensitive responses" — [arXiv:2603.19036](https://arxiv.org/abs/2603.19036)
- Intensity prior P_int in [0,1]^(HxW) is called "a pixel-level soft severity map". Construction: split the image into non-overlapping patches; query a frozen vision-language model for an ordinal label in {None, Minor, Mid, Major, Critical}; take a temperature softmax over only those five token logits and the ordinal expectation with weights 1-5 as the patch score; additionally prompt the VLM for bounding boxes of reflection-dominated regions and multiplicatively boost those; densify with an edge-aware guided filter (guide = blurred grayscale input); clamp and rescale to [0,1] — [arXiv PDF, Sec. 3.1, Eq. 1-3](https://arxiv.org/pdf/2603.19036)
- The only accuracy figure given for the localization itself: the VLM box-grounding step achieves 0.65 mIoU on 100 real images with annotated reflection-dominant regions, described as "a coarse localization cue" — [arXiv PDF, Sec. 3.1](https://arxiv.org/pdf/2603.19036)
- High-frequency prior: sum of multi-scale smoothing residuals of the mixture (dilated-convolution smoothing, wavelet-colour-correction style); the authors note it contains high frequencies from *both* layers and is used only as structure-sensitive guidance — [arXiv PDF, Sec. 3.1, Eq. 4](https://arxiv.org/pdf/2603.19036)
- Use: the two priors form a spatial gate that modulates conditional residual injection in a one-step diffusion restorer, followed by a refinement stage — [arXiv PDF, Sec. 3.2](https://arxiv.org/pdf/2603.19036)
- Ablation on the 540-image average (PSNR/SSIM/LPIPS): no gate 26.55/0.897/0.076; priors merely concatenated 26.87/0.906/0.072; intensity-only gate 26.94/0.905/0.073; HF-only gate 26.78/0.906/0.071; full 27.15/0.918/0.069. The severity map alone is worth about +0.4 dB — [arXiv PDF, Table 2](https://arxiv.org/pdf/2603.19036)
- Code link given in the abstract: [github.com/Lucious-Desmon/FUMO](https://github.com/Lucious-Desmon/FUMO)

**Han et al., "Single Image Reflection Removal with Patch Reflectance Prior" (arXiv:2312.03798; v1 Dec 2023, v2 May 2026; earlier circulated as a "reflection intensity prior" paper)**
- Proposes "a general reflection intensity prior that captures the intensity of the reflection phenomenon"; a Reflection Prior Extraction Network (RPEN) learns a non-uniform prior by "segmenting images into regional patches", and a transformer-U-Net Prior-based Reflection Removal Network (PRRN) consumes it — [arXiv:2312.03798](https://arxiv.org/abs/2312.03798)
- No venue, numbers or code link are shown on the abstract page — [arXiv:2312.03798](https://arxiv.org/abs/2312.03798)

**Older localization-flavoured work**
- Wan, Shi, Tan, Kot, "Depth of field guided reflection removal", ICIP 2016, pp. 21-25, DOI 10.1109/ICIP.2016.7532311 — [dblp](https://dblp.org/rec/conf/icip/WanSHK16). A later review characterises multi-scale depth-of-field analysis methods as separating layers "by detecting the reflection-dominated regions" — [CRRN, arXiv:1805.11802](https://www.alphaxiv.org/abs/1805.11802)

### Inferences
- MaxRF is directly computable on RSGAR's synthetic set because both I and T are available; it would give a second, literature-backed binary "local reflection" target alongside the current oracle severity map. It is a *presence-of-new-edges* target, not a strength target, so it complements rather than replaces a severity regression target.
- Zhu et al.'s global/local split maps closely onto RSGAR's own design (veil subtraction for the global component, regime operators for the local component), which is useful framing for the report.
- Dong et al.'s Laplacian-pyramid head (Laplacian responses at 4 scales of the input, concatenated) is essentially a hand-crafted multi-scale edge feature followed by a small learned classifier; multi-scale Laplacian responses would be a cheap additional feature family for the gradient-boosting fusion.
- FUMO's pipeline (coarse patch scores, then guided-filter densification with the image as guide) is a model-agnostic post-processing recipe that could be applied to RSGAR's own patch/pixel severity predictions.
- Evidence on how much a location map buys a *learned* restorer is consistent across papers: about +0.4 to +1.1 dB. RSGAR's oracle gap (21.13 -> 24.71 dB) is larger, which is expected because its operators depend on the map far more strongly than a CNN that can re-derive location internally.
- Dong et al.'s finding that BCE on thresholded masks underperformed an implicit composition loss suggests hard-thresholded mask targets are a poor training signal; a continuous target or a composition-consistency objective may be preferable. This is an extrapolation from one ablation.

### Gaps
- None of these papers reports a stand-alone accuracy metric for the predicted map (IoU / correlation against ground truth) except FUMO's 0.65 mIoU for coarse boxes. There is no published benchmark of reflection-localization accuracy that RSGAR's 0.55 Pearson could be compared against.
- Could not confirm whether the Zhu et al. repo ships the detector weights separately or whether Dong et al.'s inference script can dump the confidence map; both need a look at the code.
- I could not verify whether FUMO's weights are released or which VLM it uses; the VLM dependency makes it impractical on a CPU-only 14 GB machine in any case (inference, not a cited fact).
- The CVF PDF of Dong et al. returned HTTP 403; details come from the ar5iv rendering of the arXiv version, summarised by a fetch tool.

## What are the current state-of-the-art SIRR networks and their reported PSNR/SSIM on Real20, SIR2 (Objects/Postcard/Wild), Nature, RRW?

### Takeaway
As of late 2026 the strongest reported fidelity numbers come from foundation-model adaptations (WindowSeat, Dec 2025: about 26.3-26.6 dB Real20, 28.7-29.4 dB on SIR2 subsets), followed by one-step diffusion methods (DAI, FUMO, about 25.2-26.0 dB Real20) and the best discriminative networks (DPIT, RDNet-2025, DSIT, about 25.2-25.7 dB Real20, about 26.7-27.2 dB average). The 2015-2021 generation (ERRNet, IBCLN, YTMT, Dong et al.) sits around 23.5-24.4 dB average, and the unprocessed input is about 22.5 dB on the same average, so the whole deep-learning era spans only about 4-6 dB over "do nothing".

### Cited Findings

**Reference point: the unprocessed input**
- Input image scores (PSNR/SSIM): Nature 20.44/0.785, Real20 18.96/0.733, SIR2 (454) 22.76/0.885, average (494) 22.51/0.884 — [Zhu et al. 2024, Table 2](https://arxiv.org/pdf/2311.17320v1)

**Table A — discriminative networks, from RDNet (Zhao, Li, Hu, Guo, "Reversible Decoupling Network for Single Image Reflection Removal", CVPR 2025, pp. 26430-26439, arXiv:2410.08063v2), Table 1.** PSNR/SSIM — [arXiv:2410.08063v2](https://arxiv.org/html/2410.08063v2)

| Training | Method | Real20 | Objects | Postcard | Wild | Avg |
|---|---|---|---|---|---|---|
| w/o Nature | ERRNet (CVPR 2019) | 22.89/0.803 | 24.87/0.896 | 22.04/0.876 | 24.25/0.853 | 23.53/0.879 |
| w/o Nature | IBCLN (CVPR 2020) | 21.86/0.762 | 24.87/0.893 | 23.39/0.875 | 24.71/0.886 | 24.10/0.879 |
| w/o Nature | RAGNet | 22.95/0.793 | 26.15/0.903 | 23.67/0.879 | 25.53/0.880 | 24.90/0.886 |
| w/o Nature | YTMT (NeurIPS 2021) | 23.26/0.806 | 24.87/0.896 | 22.91/0.884 | 25.48/0.890 | 24.05/0.886 |
| w/o Nature | DSRNet (ICCV 2023) | 24.23/0.820 | 26.28/0.914 | 24.56/0.908 | 25.68/0.896 | 25.40/0.905 |
| w/o Nature | RDNet | 24.43/0.835 | 25.76/0.905 | 25.95/0.920 | 27.20/0.910 | 25.95/0.908 |
| w/ Nature | Dong et al. (ICCV 2021) | 23.34/0.812 | 24.36/0.898 | 23.72/0.903 | 25.73/0.902 | 24.21/0.897 |
| w/ Nature | DSRNet | 23.91/0.818 | 26.74/0.920 | 24.83/0.911 | 26.11/0.906 | 25.75/0.910 |
| w/ Nature | Zhu et al. (CVPR 2024) | 21.83/0.801 | 26.67/0.931 | 24.04/0.903 | 26.49/0.915 | 25.34/0.912 |
| w/ Nature | RDNet | 25.58/0.846 | 26.78/0.921 | 26.33/0.922 | 27.70/0.915 | 26.65/0.917 |

- RDNet training: 90 real pairs (Zhang et al.) + 7,643 synthetic pairs from PASCAL VOC, optionally + 200 Nature pairs; 20 epochs, Adam, lr 1e-4, batch 2, one RTX 3090; uses a pretrained FocalNet hierarchy extractor and a ConvNeXt-based transmission-rate estimator predicting six per-channel alpha/beta parameters — [arXiv:2410.08063v2](https://arxiv.org/html/2410.08063v2)
- RDNet's abstract claims it "achieves the best performance in the NTIRE 2025 Single Image Reflection Removal in the Wild Challenge in both fidelity and perceptual comparison" — [arXiv:2410.08063v2](https://arxiv.org/html/2410.08063v2); the RDNet README repeats that it won — [GitHub lime-j/RDNet](https://github.com/lime-j/RDNet)
- A search-engine summary attributes Nature 26.21/0.842 to RDNet; the main paper table has no Nature column (results are in its supplement), so treat that number as unverified — [search summary of hyper.ai listing](https://vercel.hyper.ai/en/papers/2410.08063)

**Table B — official-weights re-evaluation including Nature, from DPIT ("Single Image Reflection Removal via Dual-Prior Interaction Transformer", arXiv:2505.12641v3), Table I.** PSNR/SSIM — [arXiv:2505.12641v3](https://arxiv.org/html/2505.12641v3)

| Method | Real20 | Objects | Postcard | Wild | Nature | Avg (494) |
|---|---|---|---|---|---|---|
| IBCLN / Li et al. (CVPR 2020) | 21.85/0.777 | 24.95/0.899 | 23.45/0.879 | 24.35/0.886 | 24.03/0.798 | 24.11/0.881 |
| Dong et al. (ICCV 2021) | 23.08/0.826 | 24.16/0.899 | 24.27/0.907 | 26.03/0.900 | 23.66/0.819 | 24.35/0.896 |
| DSRNet (ICCV 2023) | 23.85/0.809 | 26.88/0.923 | 24.72/0.915 | 27.04/0.915 | 25.27/0.836 | 25.84/0.910 |
| HGNet (TNNLS 2023) | 23.78/0.818 | 25.11/0.902 | 23.85/0.900 | 27.05/0.900 | 25.51/0.827 | 24.78/0.895 |
| Zhu et al. (CVPR 2024) | 21.93/0.788 | 26.89/0.925 | 24.29/0.887 | 26.82/0.910 | 26.14/0.846 | 25.60/0.899 |
| DSIT (NeurIPS 2024) | 25.19/0.834 | 26.87/0.925 | 26.38/0.925 | 27.90/0.923 | 26.68/0.847 | 26.71/0.918 |
| RDNet (CVPR 2025) | 25.71/0.850 | 26.95/0.926 | 26.33/0.922 | 27.84/0.917 | 26.31/0.846 | 26.72/0.917 |
| DPIT | 25.46/0.844 | 27.38/0.931 | 26.98/0.932 | 28.11/0.926 | 27.15/0.860 | 27.21/0.924 |

- DSIT: Hu, Wang, Guo, "Single Image Reflection Separation via Dual-Stream Interactive Transformers", NeurIPS 2024; dual-stream self-attention plus layer-aware dual-stream cross-attention — [NeurIPS poster page](https://neurips.cc/virtual/2024/poster/95086)

**Table C — Zhu et al. CVPR 2024's own table (RRW-trained).** PSNR/SSIM on Nature / Real20 / SIR2(454) / average(494) — [arXiv:2311.17320, Table 2](https://arxiv.org/pdf/2311.17320v1)
- ERRNet 22.57/0.807, 20.67/0.781, 22.97/0.885, 22.85/0.877; IBCLN 23.90/0.787, 21.42/0.769, 24.05/0.888, 23.94/0.878; YTMT 20.69/0.777, 22.94/0.815, 23.57/0.889, 23.43/0.882; LANet (Dong) 23.51/0.810, 23.40/0.826, 23.04/0.898, 23.07/0.891; DSRNet 21.24/0.789, 22.32/0.806, 24.91/0.902, 24.65/0.893; Zhu et al. 25.96/0.843, 23.82/0.817, 25.45/0.910, 25.40/0.904 — [arXiv:2311.17320, Table 2](https://arxiv.org/pdf/2311.17320v1)
- Conflict: Zhu et al. report 23.82 dB on Real20 for their own method, but three later papers measuring the released weights get 21.83 ([RDNet](https://arxiv.org/html/2410.08063v2)), 21.93 ([DPIT](https://arxiv.org/html/2505.12641v3)), 21.51 ([DAI](https://arxiv.org/html/2503.17347v2)) and 21.85 ([FUMO](https://arxiv.org/pdf/2603.19036)). The roughly 2 dB discrepancy is unexplained in the sources.

**Table D — diffusion / foundation-model methods**
- DAI: Hu et al., "Dereflection Any Image with Diffusion Priors and Diversified Data", arXiv:2503.17347 (Mar 2025, v2 Nov 2025). One-step diffusion with ControlNet, initialised from Stable Diffusion v2.1; new 4K DRR dataset; about 1 s per 768-resolution image on an RTX 3090. Reported PSNR/SSIM: Nature 27.05/0.846, Real20 25.24/0.840, SIR2 (500) 27.32/0.931. Same table (official weights): DSIT 26.25/0.833, 24.54/0.814, 26.34/0.922; RDNet 25.94/0.835, 25.10/0.833, 26.38/0.924; DSRNet 24.86/0.823, 23.31/0.791, 25.65/0.919; L-DiffER (ECCV 2024) 23.95/0.831, 23.77/0.821, 25.18/0.911; RobustSIRR (CVPR 2023) 20.94/0.770, 22.71/0.787, 22.61/0.872 — [arXiv:2503.17347v2, Table 4](https://arxiv.org/html/2503.17347v2)
- Conflict: other papers quote DAI at Nature 26.81, Real20 25.21, SIR2 27.19-27.35 (probably the v1 numbers) — [WindowSeat](https://arxiv.org/html/2512.05000v1), [FUMO](https://arxiv.org/pdf/2603.19036)
- WindowSeat: Zakarin, Wandel, Obukhov, Dai, "Reflection Removal through Efficient Adaptation of Diffusion Transformers", arXiv:2512.05000 (Dec 2025). LoRA adaptation of a pretrained image-editing diffusion transformer, single forward pass in VAE latent space, trained on 25,000 Blender physically-based-rendered samples plus Nature and Real train splits — [arXiv:2512.05000v1](https://arxiv.org/html/2512.05000v1), [project page](https://huawei-bayerlab-windowseat-reflection-removal-web.static.hf.space/index.html)
- WindowSeat PSNR/SSIM: Nature 27.12/0.849, Real20 26.28/0.856, Objects 28.81/0.944, Postcard 29.17/0.934, Wild 28.97/0.935, SIR2(454) 28.99/0.939. Apache-2.0 variant (Qwen-Image-Edit-2509 base): 27.57/0.855, 26.60/0.864, 28.85/0.938, 28.70/0.933, 29.44/0.936, 28.84/0.936. Same table quotes DSIT setting II at Nature 26.77/0.847, Real20 25.22/0.836, Objects 27.27/0.932, Postcard 25.58/0.922, Wild 27.40/0.918, and "Huang et al." at 27.03/0.853, 25.12/0.828, 27.07/0.930, 26.43/0.931, 27.96/0.922 — [arXiv:2512.05000v1, Table 1](https://arxiv.org/html/2512.05000v1)
- WindowSeat stated limitations: it also removes secondary/higher-order reflections and "Overshooting with removal may lead to loss of realism"; strong-reflection regions rely on inpainting inherited from the base model; some Nature ground-truth pairs have slight pixel shifts that cap measurable gains — [arXiv:2512.05000v1](https://arxiv.org/html/2512.05000v1)
- FUMO (arXiv:2603.19036, Mar 2026) PSNR/SSIM/LPIPS: Nature 26.93/0.840/0.088, Real20 25.95/0.852/0.097, SIR2(500) 27.22/0.925/0.067, average(540) 27.15/0.918/0.069. Same table: IBCLN avg 23.79/0.877/0.131, Dong et al. 24.17/0.895/0.102, YTMT 23.57/0.882/0.123, DSRNet 25.39/0.905/0.098, Zhu et al. 25.24/0.896/0.114, RDNet 26.36/0.914/0.083, DAI 27.24/0.916/0.100. FUMO does not compare against WindowSeat — [arXiv PDF, Table 1](https://arxiv.org/pdf/2603.19036)

**NTIRE challenges**
- NTIRE 2025 SIRR in the Wild (Yang, Cai, et al., CVPR 2025 Workshops, pp. 1301-1311): more than 200 registrations, 11 teams in the final phase; top methods were endorsed by five experts — [CVF page](https://openaccess.thecvf.com/content/CVPR2025W/NTIRE/html/Yang_NTIRE_2025_Challenge_on_Single_Image_Reflection_Removal_in_the_CVPRW_2025_paper.html). Dataset OpenRR-1k: 800 train / 100 val / 100 test pairs — [GitHub challenge repo](https://github.com/caijie0620/Reflection-Removal-in-the-Wild), [HF dataset](https://huggingface.co/datasets/qiuzhangTiTi/NTIRE2025-SIRR). The winning entry was the RDNet / XReflection team per their own statements — [GitHub hainuo-wang/XReflection](https://github.com/hainuo-wang/XReflection), [GitHub lime-j/RDNet](https://github.com/lime-j/RDNet)
- NTIRE 2026 SIRR in the Wild (arXiv:2604.10321, Apr 2026): dataset OpenRR-5k with 5,300 real pairs (5,000 train / 300 val / 100 blind test); ground truth produced by an OPPO AI reflection remover then manually retouched; official ranking by subjective expert score only — [arXiv:2604.10321](https://arxiv.org/html/2604.10321)
- NTIRE 2026 top results (validation PSNR/SSIM/LPIPS; subjective score): 1st RRay 36.17/0.9758/0.0235 (4.45); 2nd Xreflect Master 36.05/0.9776/0.0210 (4.31) and AIIALab 35.38/0.9750/0.0231 (4.23); 3rd VIP Lab 34.69/0.9766/0.0231 (3.85), YuFans 34.91/0.9738/0.0257 (3.59), KLETech-CEVI 34.54/0.9748/0.0242 (3.57); OPPO baseline 31.62/0.9229/0.0566 — [arXiv:2604.10321](https://arxiv.org/html/2604.10321)
- NTIRE 2026 method pattern: RRay = RDNet backbone cascaded with a NAFNet refiner; Xreflect Master = RDNet (FocalNet-XL) with diffusion distillation from WindowSeat and DAI teachers; AIIALab = RDNet with adversarial fine-tuning and model merging; YuFans = RDNet with FocalNet-Large, NAFBlock decoders, 8x test-time augmentation; KLETech-CEVI predicts a reflection residual and subtracts it — [arXiv:2604.10321](https://arxiv.org/html/2604.10321)

### Inferences
- Cross-paper numbers for the same method differ by 0.3-2 dB depending on checkpoint, training setting and evaluation code (e.g. RDNet Real20: 25.58 own, 25.71 DPIT, 25.10 DAI, 24.81 FUMO). Any comparison RSGAR makes against literature numbers should cite one table and state which.
- NTIRE 2026 PSNRs (34-36 dB) are not comparable with Real20/SIR2/Nature numbers: the ground truth was derived from a reflection remover's output plus retouching, so inputs and targets are far closer than in optically captured pairs. This is my reading of the dataset description, not a statement in the report.
- In 2026 the competitive recipe is "RDNet backbone + more data + a refiner or diffusion-teacher distillation"; no top team used an explicit reflection location or severity map. Explicit localization remains a minority approach (Dong 2021, Zhu 2024, FUMO 2026).
- RSGAR's own results (input 20.39 dB -> 21.13 dB; oracle 24.71 dB) are on a private synthetic 256x256 set and cannot be placed on these tables; the only fair route is running a released network on RSGAR's test set.

### Gaps
- NTIRE 2025 final ranking table (team names, PSNR/SSIM): the CVF PDF/HTML returned HTTP 403 or timed out and the GitHub page embeds the ranking as an image. Only the winner (RDNet/XReflection team, self-reported) is established.
- No results on the RRW dataset as a *test* benchmark were found; RRW is a training set in its own paper (Table 1 lists usage "Train").
- DSIT's own-paper table and RDNet's supplementary Nature numbers were not read directly; DSIT numbers above are from third-party tables.
- "Huang et al." and "F2T2-HiT" appear in WindowSeat's table but I did not identify or verify those papers.
- DPIT's venue is not stated on its arXiv page; whether any post-March-2026 paper surpasses WindowSeat was not established. Papers with Code leaderboards were not consulted (search results pointed only to mirror/aggregator sites flagged as unverified).

## Which methods have public code and pretrained weights, under what licence, with what size/cost, and how could they be used (baseline, teacher, high-severity operator)?

### Takeaway
The practical options on a CPU-only 14 GB machine are Dong et al. 2021 (10.9 M params, weights on Google Drive, README explicitly says CPU works, but no licence) and Zhu et al. 2024 (19.7 M params, 12.3 G FLOPs at 224x224, the lightest modern network, but README undocumented). The XReflection toolbox (Apache-2.0) gives DSRNet / DSIT / RDNet checkpoints in one place but these are 124-316 M-parameter models at 180-280 G FLOPs per 224x224 image; WindowSeat (Apache-2.0) is about 12.4 B parameters and was only tested on a 24 GB CUDA GPU, so it is not feasible here.

### Cited Findings

**Parameter / FLOP table (FLOPs at 224x224 input)** — [DPIT, arXiv:2505.12641v3, Table II](https://arxiv.org/html/2505.12641v3)

| Method | Trainable params (M) | FLOPs (G) | Avg PSNR/SSIM (494 imgs) |
|---|---|---|---|
| IBCLN (CVPR 2020) | 21.61 | 300.35 | 24.11/0.881 |
| Dong et al. (ICCV 2021) | 10.93 | 256.11 | 24.35/0.896 |
| HGNet (TNNLS 2023) | 14.50 | 303.75 | 24.78/0.895 |
| DSRNet (ICCV 2023) | 123.67 | 276.59 | 25.84/0.910 |
| Zhu et al. (CVPR 2024) | 19.67 | 12.33 | 25.60/0.899 |
| DSIT (NeurIPS 2024) | 131.76 | 233.09 | 26.71/0.918 |
| RDNet (CVPR 2025) | 315.89 | 183.90 | 26.72/0.917 |
| LLCN (DPIT's light variant) | 99.44 | 24.10 | 26.12/0.899 |
| DPIT | 131.54 | 191.35 | 27.21/0.924 |

**Per-method availability**
- Dong et al. 2021: code + `model.pth` via Google Drive; Python 3.7.3 / PyTorch 1.2.0 tested; "CPU or NVIDIA GPU" supported; `python3 inference.py` reads `./test_images/blend`, writes `./results`; no licence stated — [GitHub zdlarr/Location-aware-SIRR](https://github.com/zdlarr/Location-aware-SIRR)
- Zhu et al. 2024: code, `ckpt` folder, `testing.py`, `command.txt`; RRW dataset on Baidu and [HuggingFace](https://huggingface.co/datasets/zhuyr/RRW); README gives no licence, requirements or weight description — [GitHub zhuyr97/Reflection_RemoVal_CVPR2024](https://github.com/zhuyr97/Reflection_RemoVal_CVPR2024)
- RDNet 2025: weights at checkpoints.mingjia.li (`rdnet.pth`, `cls_model.pth`, `focal.pth`); needs torch >= 2.0, timm, einops, etc.; test via `python3 test_sirs.py --icnn_path <ckpt> --resume`; an `inference_simple.py` exists; no licence stated; repo archived 26 Oct 2025 and marked deprecated in favour of XReflection — [GitHub lime-j/RDNet](https://github.com/lime-j/RDNet)
- XReflection toolbox: Apache-2.0; model zoo with checkpoints for DSRNet (25.89 dB), DSIT (26.70 dB), RDNet (26.48 dB) (single PSNR figure each, dataset averaging not specified on the page); bundled test sets (CEILNet 45, Real20, Nature 20, SIR2 454) as one archive; test via `python tools/train.py --config configs/train_config.yaml --test_only pretrained.ckpt`; page describes multi-GPU/TPU/NPU support and does not mention CPU — [GitHub hainuo-wang/XReflection](https://github.com/hainuo-wang/XReflection)
- DSIT: weights on Google Drive / Baidu (`dist-large-setting1-epoch20.pth`, `dist-large-setting2-epoch66.pth`), needs a Swin-Large Objects365 backbone checkpoint for which the README gives no link; Python 3.9; no licence stated — [GitHub mingcv/DSIT](https://github.com/mingcv/DSIT)
- DAI: paper says dataset, code and checkpoints "will be released"; project page [abuuu122.github.io/DAI.github.io](https://abuuu122.github.io/DAI.github.io); a third-party listing points to github.com/Abuuu122/Dereflection-Any-Image (not opened) — [arXiv:2503.17347v2](https://arxiv.org/html/2503.17347v2), [sotaverified listing](https://sotaverified.org/papers/dereflection-any-image-with-diffusion-priors)
- WindowSeat: code and models Apache-2.0; base Qwen-Image-Edit-2509 + LoRA from Hugging Face; "tested on a CUDA GPU with 24 GB VRAM"; `python windowseat_inference.py` (`--input-dir`, `--output-dir`, `--more-tiles`); a reproducibility script evaluates Nature / Real / SIR2 — [GitHub huawei-bayerlab/windowseat-reflection-removal](https://github.com/huawei-bayerlab/windowseat-reflection-removal), [weights](https://hf.co/huawei-bayerlab/windowseat-reflection-removal-v1-0). About 12.4 B total parameters, about 450 M in the LoRA, 608x608 tiles — [arXiv:2512.05000v1](https://arxiv.org/html/2512.05000v1). A hosted demo exists — [HF Space](https://hf.co/spaces/toshas/windowseat-reflection-removal)
- FUMO: code link in abstract — [github.com/Lucious-Desmon/FUMO](https://github.com/Lucious-Desmon/FUMO)
- NTIRE baselines: the OpenRR-1k repo contains baseline folders for ERRNet, DSRNet, RAGNet and "RDNetRRNet" models; no licence stated — [GitHub challenge repo](https://github.com/caijie0620/Reflection-Removal-in-the-Wild)
- Classical, CPU-native: Yang et al. (full author list not verified here), "Fast Single Image Reflection Suppression via Convex Optimization", CVPR 2019, arXiv:1903.03889: convex model, closed-form solve via DCT with gradient thresholding, reported 1.15 s for a 1080x1440 image, code at github.com/yyhz76/reflectSuppress — [arXiv:1903.03889](https://arxiv.org/pdf/1903.03889.pdf), [CVF paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Yang_Fast_Single_Image_Reflection_Suppression_via_Convex_Optimization_CVPR_2019_paper.pdf)

### Inferences
(All of the following are my engineering judgments; none of the sources reports CPU timings.)
- (a) Stronger baseline. Cheapest credible deep baseline: Zhu et al. 2024 (12 G FLOPs at 224x224 implies well under a second per 256x256 image on 16 cores) or Dong et al. 2021 (README confirms CPU; hundreds of G FLOPs implies seconds per image, fine for 120 images). RDNet/DSIT via XReflection are plausible on CPU for 120 images of 256x256 (roughly 200-300 G FLOPs each, so on the order of several seconds to tens of seconds per image, and 0.5-1.3 GB of weights in RAM), but expect dependency friction. Yang et al. 2019 is a second classical baseline next to Li and Brown 2014 that needs only a DCT and is trivially CPU-feasible.
- (b) Teacher / detector. Two distinct routes: (i) pseudo-labels from a strong remover: run RDNet/DSIT on *unlabelled real* images and use |I - T_hat| (or its gradient-domain version, MaxRF applied to (I, T_hat)) as a severity/location target to extend training beyond the synthetic set; (ii) take a predicted map directly, from Dong et al.'s confidence head or Zhu et al.'s detection network, and use it as an extra feature channel for the gradient-boosting fusion or as a replacement map. Route (ii) depends on being able to extract the intermediate map from released code, which is unverified.
- Domain-gap warning: all released weights were trained on real captures plus VOC/COCO-style synthetic blends at larger resolutions; behaviour on RSGAR's own 256x256 synthetic generator is unknown and could be worse than on the public benchmarks. A deep baseline that underperforms on RSGAR's synthetic data would not be evidence that RSGAR is competitive on real data.
- (c) High-severity operator. A pretrained remover applied only where severity is high, then pyramid-blended with the hand-crafted output, is architecturally compatible with RSGAR. The NTIRE 2026 KLETech entry (predict reflection residual, subtract) and WindowSeat's note that strong-reflection regions are effectively inpainted both indicate that high-severity regions need generative/learned content recovery rather than subtraction. For a DIP course project, using a network as the operator changes the nature of the contribution, so it is better presented as an upper-bound or hybrid ablation.
- Licence: only XReflection and WindowSeat state a licence (Apache-2.0). Dong, Zhu, RDNet (original repo), DSIT and the NTIRE baselines show none on their pages, which is acceptable for academic comparison but should be noted.
- Installing CPU-only PyTorch (about 200 MB wheel) is the only prerequisite for all of the above; 14 GB RAM is sufficient for everything except WindowSeat / FUMO / DAI-class diffusion models.

### Gaps
- No source reports CPU inference time for any deep SIRR model; all feasibility statements above are estimates from FLOPs.
- Zhu et al. weights/licence/requirements and whether Dong's old PyTorch 1.2 code runs unmodified on a current PyTorch are unverified.
- DAI and FUMO weight availability unverified (repos not opened).
- Yang et al. 2019's 1.15 s timing hardware and the licence of its code were not checked; the code is MATLAB as far as I recall, which I did not verify.
- ERRNet, IBCLN, YTMT, DSRNet original repositories were not opened in this pass; their weights are known to be used by later papers ("we directly employ the pre-trained weights publically provided by their authors" — [Zhu et al. 2024](https://arxiv.org/pdf/2311.17320v1)) but licences and sizes for ERRNet/YTMT were not collected.

## Classical cue-based localization: what does the literature say about separating reflection from defocused / hazy background content?

### Takeaway
Classical single-image methods localize reflections through exactly the cues RSGAR uses (ghosting, relative blur, gradient sparsity), and the literature repeatedly acknowledges that these cues are assumptions that break: ghosting requires thick/double-pane glass and spatially invariant shift, and "reflection is the blurrier layer" fails for in-focus reflections. I found no paper that directly analyses the converse failure RSGAR suffers from (defocused or hazy *background* being flagged as reflection); the closest relevant ideas are MaxRF's "new edges that do not belong to the transmission" definition and the global-versus-local reflection split, both of which avoid treating low contrast or blur as evidence of reflection.

### Cited Findings
- Shih, Krishnan, Durand, Freeman, "Reflection Removal Using Ghosting Cues", CVPR 2015, pp. 3193-3201: models the observation as transmission plus a ghosted reflection, where the reflection is convolved with a double-impulse (two-pulse) kernel; the method automatically estimates the kernel's spatial separation and relative attenuation; ghosting arises in double-pane windows and from the two surfaces of a single thick pane — [MIT DSpace record](https://dspace.mit.edu/handle/1721.1/113822), [author PDF](https://people.csail.mit.edu/yichangshih/mywebsite/reflection.pdf)
- Stated limitations of Shih et al. (as summarised by the search tool from the paper): it assumes spatially invariant ghosting, and performance suffers when the transmission layer itself contains repeated/double features — [author PDF](https://people.csail.mit.edu/yichangshih/mywebsite/reflection.pdf) (wording not verified verbatim)
- Li and Brown, "Single Image Layer Separation Using Relative Smoothness", CVPR 2014 (RSGAR's existing baseline) is the canonical relative-blur method; Arvanitopoulos, Achanta, Süsstrunk, "Single Image Reflection Suppression", CVPR 2017, pp. 4498-4506, uses an L0 gradient-sparsity prior with a Laplacian data-fidelity term, under the assumption that the camera focuses on the background so reflection edges are weaker — [CVF paper](https://openaccess.thecvf.com/content_cvpr_2017/papers/Arvanitopoulos_Single_Image_Reflection_CVPR_2017_paper.pdf), [EPFL poster](https://www.epfl.ch/labs/ivrl/wp-content/uploads/2018/08/cvpr17_poster_reflection_suppression.pdf)
- Yang et al., CVPR 2019: gradient-thresholding convex model solved by DCT; the authors note prior separation methods contain misclassified content "especially when the reflection is sharp and strong" (as quoted by the search tool) — [arXiv:1903.03889](https://arxiv.org/pdf/1903.03889.pdf)
- Han et al. state that the blur assumption has limited real-world applicability, giving in-focus reflections as the counter-example where the image looks like a plain blend of two sharp layers — [arXiv:2312.03798](https://arxiv.org/abs/2312.03798) (via search-tool summary of the full text)
- Wan et al., ICIP 2016, "Depth of field guided reflection removal": uses a depth-of-field (focus) map to label reflection-dominated regions, i.e. it relies on reflection being out of focus relative to the background — [dblp](https://dblp.org/rec/conf/icip/WanSHK16), [CRRN review text](https://www.alphaxiv.org/abs/1805.11802)
- Zhu et al. 2024 explicitly separate "global reflection resulting from ambient light, causing attenuation of the color and contrast" from local reflections that form virtual content, and note that earlier methods located local reflections only indirectly (gradient priors) or implicitly — [arXiv:2311.17320, Sec. 3](https://arxiv.org/pdf/2311.17320v1)
- Zhu et al.'s MaxRF defines reflection location by gradients in the mixture that *exceed* those of the transmission, i.e. added structure, not reduced sharpness — [arXiv:2311.17320, Eq. 1](https://arxiv.org/pdf/2311.17320v1)
- FUMO's authors caution that a high-frequency map extracted from the mixture "contains high-frequency components from both the transmission and reflection layers", so they use it only as auxiliary guidance beside a semantic severity prior — [arXiv:2603.19036, Sec. 3.1](https://arxiv.org/pdf/2603.19036)
- FUMO's authors describe hand-crafted layer-separation priors (edge annotations, ghosting cues, etc.) as "often brittle", motivating learned or semantic location cues — [arXiv:2603.19036, Sec. 1-2](https://arxiv.org/pdf/2603.19036)

### Inferences
- Blur, low local contrast and reduced high-frequency energy are *shared* by three different phenomena: out-of-focus reflections, defocused background, and haze/veiling. A feature set built on those cues cannot separate them in principle; this matches RSGAR's observed false positives. The literature's answer since 2018 has been to stop using blur as the label and instead learn from pairs.
- The MaxRF definition suggests a discriminative principle usable with hand-crafted features: reflection adds *extra, incoherent structure* (edges whose orientation/colour statistics do not agree with the dominant local structure), whereas defocus and haze only *remove* structure. Candidate features in that spirit: local gradient-orientation multimodality, cross-channel gradient inconsistency, and double-edge/ghost evidence, rather than blur magnitude. This is my extrapolation, not a claim made by the papers.
- Zhu et al.'s global/local split implies haze-like veiling should be routed to the global (veil-subtraction) branch and excluded from the local severity map; training the severity estimator on a MaxRF-style target computed after veil removal would encode that separation.
- Ghosting cues are high-precision but low-recall: they only fire for thick or double glazing with a consistent shift, and Shih et al.'s own limitation (repetitive transmission texture) is a known false-positive source for cepstral ghost detectors.

### Gaps
- No source found that quantifies false positives of reflection detectors on defocused or hazy backgrounds, or proposes a dedicated test for telling defocus blur from reflection blur in a single image. This appears to be an open gap rather than a search failure, but only about four queries targeted it.
- Li and Brown 2014 and Wan et al. 2016 were not read in full; statements about them come from secondary descriptions. Exact quotes attributed to Shih et al., Yang et al. and Han et al. came through search-tool summaries and should be re-checked against the PDFs before being quoted verbatim.
- Polarization, flash/no-flash and multi-image methods were excluded by scope.
