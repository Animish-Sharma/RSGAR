# Synthetic-to-real transfer for RSGAR: real training pairs, real severity targets, better synthesis, low-compute adaptation, and test-free tuning

Context (from the assignment, not from sources): RSGAR's severity U-Net and blend settings were fitted on 1309 synthetic 256×256 images. On real test pairs (SIR2 454, Real20 20, Nature 20, test-only), PLCC falls from 0.665 to 0.22–0.28, high-severity recall is ≤ 0.13, and RSGAR is 0.03–0.3 dB below the unchanged input. On real pairs |I−T| > 5/255 covers 85–90% of pixels. Compute is an RTX 3060 laptop GPU (≤ 4 GB VRAM), 16 cores and 14 GB RAM. All facts below were checked on 2026-11-12 against the cited pages, repository READMEs, the GitHub API and the HuggingFace API.

## Q1. Real paired training data: what to download, sizes, licences, overlap with SIR2/Real20/Nature, and who trains on what

### Takeaway
The most practical sets on this machine are, in order:
1. **The standard real training split:** Zhang et al. 2018 "Real" (90 train pairs) plus Nature (200 train pairs). DSRNet, DSIT, XReflection and ERRNet train on this split. Both are small. Real20 and Nature-test sit in the same downloads, so drop them by index and by hash.
2. **OpenRR-1k:** 800/100/100 pairs with ground truth, pixel-aligned, CC BY-NC-SA 4.0, behind an automatic HF gate. Use it as both a real training set and a real validation set.
3. **A subset of RRW:** 14,952 pairs, about 33 GB in 14 zips. The HF card says MIT; the GitHub repo has no licence file.

Avoid or treat with caution:
- **CDR:** its download page is dead.
- **SIR2/SIR2+:** test sets, and their licence forbids derived datasets.
- **DRR:** about 270 GB.
- **Most "all-in-one" bundles:** they include the test sets.

### Cited Findings

**Zhang et al. 2018 ("Real", the source of Real20)**
- Code and data are in the [repo](https://github.com/ceciliavision/perceptual-reflection-removal), and the data is on [Google Drive](https://drive.google.com/drive/folders/1oGo4R4rZi_9VSgFFLG_WOrHFZtO3-AKw?usp=sharing).
- The real data has blended images and ground-truth transmission, but "NO ground truth reflection layer".
- The test images are indices [3, 4, 9, 12, 15, 22, 23, 25, 29, 39, 46, 47, 58, 86, 87, 89, 93, 103, 107, 110]. The rest are training images. — [Zhang README](https://github.com/ceciliavision/perceptual-reflection-removal)
- The repository licence is Apache-2.0 per the [GitHub API](https://api.github.com/repos/ceciliavision/perceptual-reflection-removal). No separate data licence is stated.
- Capture: a Canon 600D on a tripod with a portable glass in front of the lens. The GT transmission was shot after removing the glass, and "each image pair was taken with the same exposure setting". The split is random: 90 training and 20 test images, and training used "500 patches from 90 training images". — [Zhang et al. 2018, arXiv 1806.05376](https://arxiv.org/abs/1806.05376)
- Sources disagree on the counts:
  - The RRW paper's Table 1 lists "Real 2018 Train/Test 89/20, avg 1152×930". — [Zhu et al. 2024](https://arxiv.org/abs/2311.17320)
  - AdaNEC says Zhang captured 109 pairs. — [AdaNEC, arXiv 2204.01505](https://arxiv.org/abs/2204.01505)
  - DSRNet and ERRNet say 90 training pairs. — [DSRNet README](https://github.com/mingcv/DSRNet), [ERRNet README](https://github.com/Vandermode/ERRNet)

**Nature (IBCLN, Li et al. CVPR 2020)**
- 220 real pairs from a Canon EOS 750D, with GT captured after removing a portable glass. The random split is 200 train / 20 test.
- Capture variables were glass thickness 3 and 8 mm, glass–camera distance 3–15 cm, exposure value 8.0–16.0, and aperture f/4.0–f/16.
- IBCLN itself trained on "290 real-world training images (200 Nature + 90 Zhang)". — [IBCLN paper, arXiv 1911.06634](https://arxiv.org/abs/1911.06634)
- The dataset is on [Google Drive](https://drive.google.com/file/d/1YWkm80jWsjX6XwLTHOsa8zK3pSRalyCg/view?usp=sharing). The repo licence is BSD-2-Clause. — [IBCLN repo](https://github.com/JHL-HUST/IBCLN), [GitHub API](https://api.github.com/repos/JHL-HUST/IBCLN)
- RRW Table 1 gives Nature an average resolution of 598×398. — [Zhu et al. 2024](https://arxiv.org/abs/2311.17320)

**The standard training recipe (DSRNet, ICCV 2023; DSIT, NeurIPS 2024; XReflection)**
- Training data is 7,643 PASCAL VOC images center-cropped to 224×224 for synthesis, plus 90 Zhang real pairs, plus 200 Nature pairs (the last only in "Setting II").
- Testing uses CEILNet 45, Real20, Nature20 and SIR2 454 (Objects 200, Postcard 199, Wild 55).
- An "all in one" bundle is on [Google Drive](https://drive.google.com/file/d/1hFZItZAzAt-LnfNj-2phBRwqplDUasQy/view?usp=sharing) and Baidu. It contains the test sets too.
- Sources: [DSRNet README](https://github.com/mingcv/DSRNet) (Apache-2.0), [DSIT README](https://github.com/mingcv/DSIT) (no licence file per the GitHub API)
- XReflection, the toolbox that replaced RDNet, ships the same recipe as one download, https://checkpoints.mingjia.li/sirs.zip. It is Apache-2.0. — [XReflection README](https://github.com/hainuo-wang/XReflection)
- The project's own notes put that bundle at 3,629,209,907 bytes, with the test folder first in the archive. — local file `rsgar/data/real/SOURCES.md`
- ERRNet uses the same recipe without Nature: 7,643 VOC crops plus 90 "Berkeley real" images. — [ERRNet README](https://github.com/Vandermode/ERRNet) (MIT)

**ERRNet unaligned set (Wei et al. CVPR 2019)**
- 450 unaligned pairs from a DSLR and a phone with a portable glass, split 400 train / 50 test.
- It is on [OneDrive](https://1drv.ms/f/s!AqddfvhavTRih3n3W0P29cxVIlfM).
- It needs the alignment-invariant loss, not a pixel loss. — [ERRNet paper](https://arxiv.org/abs/1904.00637), [ERRNet README](https://github.com/Vandermode/ERRNet)

**RRW (Zhu et al. CVPR 2024)**
- 14,952 pairs, average 2580×1460, captured with an iPhone 13 and a Canon EOS 200DII. About 150 video clips were sampled.
- T is captured with "black velvet cloth to block reflective lights on the camera side". The glass is never removed. The cloth is removed to record reflection frames, and the reflection-side content is varied during the video.
- Alignment relies on a tripod and a remote shutter. — [Zhu et al. 2024, arXiv 2311.17320](https://arxiv.org/abs/2311.17320), [CVF page](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Revisiting_Single_Image_Reflection_Removal_In_the_Wild_CVPR_2024_paper.html)
- Downloads are on [HuggingFace](https://huggingface.co/datasets/zhuyr/RRW) and [Baidu, code "cvpr"](https://pan.baidu.com/s/1PAnGuCv65VzV0qve9RXlOg?pwd=cvpr). — [RRW repo](https://github.com/zhuyr97/Reflection_RemoVal_CVPR2024)
- **Licence:** the HF card says `license: mit`. The GitHub repo has no licence file. — [HF API](https://huggingface.co/api/datasets/zhuyr/RRW), [GitHub API](https://api.github.com/repos/zhuyr97/Reflection_RemoVal_CVPR2024)
- **Size:** 14 zips, about 33 GB in total. — [HF API](https://huggingface.co/api/datasets/zhuyr/RRW)
  - Smallest: `ref_hf3.zip` 0.80 GB, `ref_hz3.zip` 0.87 GB, `ref_hf4.zip` 1.02 GB.
  - Largest: `refD_vivo1.zip` 8.9 GB.
- Zhu et al. trained on "data used in previous methods [LANet, YTMT, DSRNet, IBCLN]" plus RRW, and tested on Real, Nature and SIR2. They describe SIR2 as one that "inherently serves as the test dataset". — [Zhu et al. 2024](https://arxiv.org/abs/2311.17320)
- **Count conflict:** the NTIRE 2026 winner (RRay) reports training on "29,771 pairs from RRW". That differs from the paper's 14,952. — [NTIRE 2026 report, arXiv 2604.10321](https://arxiv.org/html/2604.10321v3)

**OpenRR-1k (Yang et al., ICIP 2025; the NTIRE 2025 SIRR data)**
- 1,000 pairs split 800/100/100 (`train_800.zip`, `val_100.zip`, `test_100.zip`). All three include GT. — [OpenRR-1k README](https://github.com/caijie0620/OpenRR-1k)
- Average resolution is 922×917.
- Inputs were captured freely or taken from Flickr and Instagram. GT comes from "a proven off-the-shelf tool" (OPPO's AI reflection remover) followed by manual Photoshop/MeituPic refinement. It is therefore "perfectly aligned" by construction, but it is not a physical capture. — [OpenRR-1k paper, arXiv 2506.08299](https://arxiv.org/html/2506.08299v1)
- **HF access:** dataset `qiuzhangTiTi/OpenRR-1k` (the old name `NTIRE2025-SIRR` redirects there). `gated: "auto"`, so you log in and accept, and approval is automatic. Licence is **CC BY-NC-SA 4.0**. — [HF API](https://huggingface.co/api/datasets/qiuzhangTiTi/OpenRR-1k)

**OpenRR-5k (Cai et al., MIPR 2025; NTIRE 2026)**
- 5,000 train pairs, 300 val pairs, and 100 test inputs without GT. — [OpenRR-5k paper, arXiv 2506.05482](https://arxiv.org/abs/2506.05482)
- GT uses the same OPPO tool plus Photoshop/MeituPic protocol. — [OpenRR-5k paper](https://arxiv.org/abs/2506.05482), [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)
- HF files: `trian_5k.zip` (sic) 4.33 GB, `val_300_blended.zip` 0.13 GB, `val_300_transmission.zip` 0.28 GB. Licence is **CC BY-NC-SA 4.0** and the set is not gated. — [HF dataset](https://huggingface.co/datasets/qiuzhangTiTi/OpenRR-5k), [HF API](https://huggingface.co/api/datasets/qiuzhangTiTi/OpenRR-5k)

**CDR (Lei et al. CVPRW 2022)**
- 1,063 {M, R, T} triplets from a Canon EOS 50D, a Nikon Z6 and a Huawei Mate30.
- T = M − R is computed in RAW space, giving "perfect alignment". RAW files are provided.
- Reflection-type categories: SRST / BRST / BRBT (sharp or blurry reflection and transmission), relative intensity, and ghosting vs non-ghosting. — [CDR paper, arXiv 2108.03380](https://arxiv.org/abs/2108.03380)
- The paper's dataset URL, https://alexzhao-hugga.github.io/Real-World-ReflectionRemoval/, now returns GitHub Pages "Site not found", and the GitHub user `alexzhao-hugga` returns "Not Found" (checked 2026-11-12). The variant with a hyphen also returns 404.

**SIR2 and SIR2+ (Wan et al. ICCV 2017)**
- 500 triplets in total, about 186 MB. — [ROSE Lab page](https://rose1.ntu.edu.sg/dataset/sir2Benchmark/)
- Capture: (1) mixture through the glass; (2) "the ground truth of the reflection LR with a sheet of black paper behind the glass"; (3) background with the glass removed. Images are registered (their Fig. 4). Camera: Nikon D5300 with a 300 mm lens, fully manual. — [SIR2 paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- **Licence:** "academic research only", non-commercial. "Redistribution, derivation or generation of a new dataset from this dataset" is illegal without ROSE Lab permission. — [ROSE Lab page](https://rose1.ntu.edu.sg/dataset/sir2Benchmark/)
- SIR2+ (released 7 Apr 2022) adds "the original file for the postcard and solid-object data", so it **covers the same scenes as the SIR2 test set**. — [sir2data.github.io](https://sir2data.github.io/)
- Within SIR2, the Wild subset "is the only subset without overlapped images" (Wen et al. picked it for testing). — [Wen et al. CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wen_Single_Image_Reflection_Removal_Beyond_Linearity_CVPR_2019_paper.pdf)
- Wen et al. used SIR2 for *training*, the opposite of RSGAR's rule. — [Wen et al. 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wen_Single_Image_Reflection_Removal_Beyond_Linearity_CVPR_2019_paper.pdf)

**DRR (Dereflection Any Image, arXiv 2503.17347; AAAI 2026)**
- Training: 217 scenes, 23,303 pairs at 4K. Test: 40 scenes, 400 pairs (DRR-S and DRR-C).
- Capture rotates glass slabs of 3 and 8 mm. GT is shot with the glass removed and aligned with SIFT + RANSAC. — [DAI paper](https://arxiv.org/html/2503.17347v2)
- It is released at [HF sjtu-deepvision/DRR_data](https://huggingface.co/datasets/sjtu-deepvision/DRR_data) as 126 tar parts of 2 GiB each, **about 270 GB**, with no licence tag. Its `train/` folder holds nature/real/DRR/Syn, and its `test/` folder holds real20/Nature/SIR2/DRR. — [HF API](https://huggingface.co/api/datasets/sjtu-deepvision/DRR_data), [DAI repo](https://github.com/Abuuu122/Dereflection-Any-Image)

**Other sets**
- UHDRR4K/8K (Zhang et al. 2023) is *synthetic*: 2,999 train and 168 test quadruplets (T, R, mask, blend). — [arXiv 2308.00265](https://arxiv.org/abs/2308.00265)
- The NTIRE 2026 second-place team used "RR4K (1,230 pairs)". I could not identify that dataset. — [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)

**What the 2026 challenge winners trained on** — [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)

| Team | Training data | Training resolution / schedule |
|---|---|---|
| RRay (1st) | OpenRR-5k + 289 Real/Nature pairs + 29,771 RRW pairs + 42,736 on-the-fly synthetic images | 384 for 100k iterations, then 768 |
| Xreflect Master | OpenRR-5k, RR4K 1,230, RRW 3,000, Zhang 109, DRR 3,000, plus 1,000 hard cases with pseudo-GT from WindowSeat and DAI | — |
| AIIALab | OpenRR-5k pretraining | Then fine-tuned on 200 Nature pairs |
| VIP Lab | Stage 1: VOC synthetic + 90 Zhang + 200 Nature | Stage 1 at 384 patches; stage 2 on OpenRR-5k at 768 |

The report notes "leading methods typically leverage additional external training data".

**Licence summary**
- **Non-commercial:** OpenRR-1k and OpenRR-5k (CC BY-NC-SA 4.0); SIR2 (academic only, no derived datasets).
- **Permissive:** RRW (MIT on HF); the Zhang and IBCLN repos (Apache-2.0 and BSD-2-Clause, repository licences only).
- **No licence stated:** DRR, DSIT and RDNet repos. Sources as above.

### Inferences
- **Disjointness.** None of RRW, OpenRR-1k/5k, CDR, ERRNet-unaligned or DRR-train is built from SIR2, Real20 or Nature images. They are independent captures by different groups and cameras, so they are scene-disjoint from the RSGAR test sets as far as the sources show. Two sets need filtering:
  - The Zhang and IBCLN downloads contain Real20 and Nature-test. Remove those by the published indices, and then check SHA-256 and a perceptual hash against `data/real/*/index.csv`. The hash check matters because the 89/90/109 count discrepancy means the indices alone cannot be trusted.
  - Any bundle (DSRNet Drive, XReflection `sirs.zip`, DRR) must be used through its `train/` folder only.
- **What to download first** for a 4 GB GPU and a few hours of training:
  1. Zhang-train (90) and Nature-train (200), together under 1 GB.
  2. OpenRR-1k (1k pairs).
  3. Two or three small RRW zips (about 0.8–1.3 GB each).
- **Avoid:** DRR (270 GB) and SIR2+ (test-scene overlap).
- OpenRR's GT is an AI tool's output plus retouching. Its I − T is "what the editor removed", which is a cleaner and pixel-exact severity target, but it is biased towards what OPPO's remover detects. Physically captured sets (RRW, Zhang, Nature) are more faithful but noisier. A mix of both is safest.
- Using OpenRR (NC-SA) is fine for an academic course project. Do not redistribute derived crops or labels except under the same NC-SA terms. Never redistribute anything derived from SIR2.

### Gaps
- No working CDR mirror was found. Asking Chenyang Lei (HKUST) for the data is the only lead.
- No dataset-specific licence was found for the Zhang or Nature data; only the repository licences exist. The DSIT, RDNet and DRR repos carry no licence file.
- Why RRW is 14,952 pairs in the paper but 29,771 in the NTIRE 2026 report is unexplained. It may reflect several reflection frames per T, as in the paper's Fig. 5.
- The per-image resolution of RRW zips and the internal folder layout were not inspected. Download one small zip first.
- Whether the Zhang Drive folder holds 109 or 110 real pairs, and which one was dropped, could not be confirmed without downloading.

## Q2. Severity and reflection targets on real pairs: alignment, photometric normalisation, residual models, MaxRF, and SIR2's reflection layer

### Takeaway
No published real dataset except SIR2 (black paper) and CDR (RAW subtraction) ships a measured reflection layer. Zhu et al. 2024 avoid photometric differences altogether. They define a binary **local-reflection location map from gradients, M = [Sobel(I) > Sobel(T)] (MaxRF)**, and supervise a detector with L1 + TV. Real pairs differ by refraction shifts, wind or vibration, colour shifts from imperfect cloth blocking, and (in RGB) non-linearity. So a trustworthy RSGAR target should do four things:
1. Register the pair.
2. Fit a global or low-frequency colour transform.
3. Compute a positive residual that tolerates small shifts.
4. Combine that residual with a MaxRF-style gradient test.

The target's parameters can be tuned on synthetic pairs with simulated misalignment, never on the test sets.

### Cited Findings

**MaxRF (Zhu et al. 2024)** — [Zhu et al. 2024](https://arxiv.org/abs/2311.17320)
- Definition: "we apply the Sobel operator to compute gradient maps for both the reflection and reflection-free images. Secondly, we perform maximum comparisons in the corresponding gradient domain". So M_local(i,j) = 1 if G_I(i,j) > G_T(i,j), else 0.
- Rationale: "due to the influence of global ambient light reflection, the intensity of gradients associated with the original transmissions is also reduced… what remains mainly are the gradients indicative of the local reflection contents".
- The detector (RDNet, a pretrained backbone plus residual blocks) is trained with L = ‖M − M̂‖₁ + γ₁·TV(M̂), γ₁ = 0.00005. The removal network takes concat(I, M̂).
- **The location map adds measurable gain:**
  - Their framework, Table 3: the three configurations score 25.37/22.65/24.93, 25.49/23.38/24.82 and 25.96/23.82/25.45 dB (Nature/Real/SIR2). The last is the full model with RDNet, RRNet and RRW. The checkmark-to-row mapping could not be recovered reliably from the PDF text.
  - Zhang et al. + RDNet: Nature 22.31→23.02, Real 20.16→20.76, SIR2 23.07→23.46.
  - Zhang et al. + RDNet + RRW: 23.57 / 21.40 / 23.79.
  - ERRNet + RDNet: 22.57→23.64 / 20.67→21.15 / 22.97→23.57.
  - ERRNet + RDNet + RRW: 24.15 / 21.73 / 23.93 (Table 4).
- **Reflection taxonomy:** a "global reflection resulting from ambient light, causing attenuation of the color and contrast", and "virtual contents formed after the reflection from objects on the camera side" (local reflections).
- **Collection pipelines:**
  - Glass placement or removal (Zhang, Nature, ERRNet) "fails to consider the refraction effect and color of the glasses… thick or colored [glass] can lead to noticeable pixel misalignment or color distortion".
  - RAW subtraction T = I − R (Lei et al.) "frequently retain[s] subtle reflection remnants".

**SIR2** — [SIR2 paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- R is captured "with a sheet of black paper behind the glass". The background is captured with the glass removed. The paper shows "images before and after registration" (Fig. 4).
- For aperture variation, exposure time was changed with aperture "to make the brightness of each picture approximately constant".
- The thickness series is 3, 5 and 10 mm at F32 and 3 s.
- So SIR2's R is a physical measurement of reflected light, not I − T, and SIR2 is test-only for RSGAR (licence and protocol).

**CDR** — [CDR paper](https://arxiv.org/abs/2108.03380)
- T = M − R is computed on raw data. Negative values are set to 0 and the black level is added back. Then one custom ISP renders M, R and T identically.
- Their Fig. 6 shows that "If M − R is applied other than the raw data space, undesirable residuals will appear". This holds both for RGB M − R and for gamma-linearised M^2.2 − R^2.2.
- They state that "a single pixel shift" matters and that models "trained on misaligned paired data often generate blurry images".
- Refraction causes "spatial shift and intensity difference… between B and T".

**OpenRR-1k/5k** — [OpenRR-5k paper](https://arxiv.org/abs/2506.05482), [OpenRR-1k paper](https://arxiv.org/html/2506.08299v1)
- They name the failure modes of captured pairs: "pixel-level misalignment caused by factors such as glass refraction, equipment vibrations, or environmental influences like wind", and "blocking reflections using black cloth rarely achieves perfect isolation, resulting in residual reflections and color inconsistencies".

**WindowSeat (arXiv 2512.05000)** — [WindowSeat](https://arxiv.org/html/2512.05000v1)
- It attributes the remaining errors on Nature to "slight pixel-shifts present between input and GT". It says real pairs carry pixel-level misalignment from refraction, object motion or camera motion (wind-blown foliage, tripod shifts).

**DRR** — [DAI paper](https://arxiv.org/html/2503.17347v2)
- It corrects refraction shifts between glass and no-glass captures with SIFT feature detection and RANSAC alignment, "inspired by" Wan et al. 2017.

**ERRNet** — [ERRNet paper](https://arxiv.org/abs/1904.00637)
- Used random translations within [−10, 10] px to simulate misalignment.
- Its alignment-invariant loss l_inv is a deep-feature loss (a conv5_2-level VGG feature was chosen experimentally). It "can handle shifts of up to 20 pixels".
- Training 40 shifted images with a pixel loss *degrades* results below the 50-aligned-only baseline: 21.85 vs 22.00 dB. With l_inv or the contextual loss it improves them to 22.38–22.47 dB.

**Residual model used by recent synthesis**
- M = γ₁T + γ₂R − γ₁γ₂(T∘R), with γ₁ ∈ [0.8, 1.0] and γ₂ ∈ [0.4, 1.0], following DSRNet. — [DAI paper](https://arxiv.org/html/2503.17347v2)
- This implies a multiplicative attenuation of T plus a screen-like reflection term, not I = T + R.

**Zhang real data**
- Ships no reflection layer at all, with the reason given in the paper. — [Zhang README](https://github.com/ceciliavision/perceptual-reflection-removal)

**RSGAR's own measurement**
- The project's finding that |I−T| > 5/255 covers 85–90% of pixels is consistent with the global-attenuation component described by Zhu et al. and with the misalignment and colour shifts named by OpenRR and WindowSeat (sources above).

### Inferences

**A target recipe for RSGAR**
These are my design choices built from the cited pieces; none is a published method in this form.
1. **Geometric step.** Run global registration: SIFT/ORB + RANSAC homography as in DRR and SIR2, or OpenCV ECC. Do it on Zhang/Nature pairs, which were captured with the glass removed. RRW and OpenRR should need none or only a check.
2. **Photometric step.** For each channel, fit T′ = a·T + b robustly (Huber or trimmed least squares), or fit a low-order polynomial or 3×3 colour matrix. Fit it on pixels where |∇I| ≈ |∇T|, which are likely reflection-free. This absorbs the "global ambient" attenuation and exposure or colour differences that otherwise light up 85–90% of the mask. Ideally do the fit in linearised RGB (apply the sRGB inverse), since CDR shows residuals in gamma space.
3. **Residual step.** Compute R̂ = max(I − T′, 0) after a small Gaussian blur (σ ≈ 1–2 px at 512 px). Make it shift-tolerant by taking R̂_tol(x) = min over |δ| ≤ k of max(I(x) − T′(x+δ), 0), with k ≈ 2–3 px.
4. **Structure step.** Intersect or weight with a MaxRF-style test, G_I > G_{T′} + τ, where G_{T′} is max-filtered over 3×3–5×5 so edges shifted by a pixel do not fire. This keeps local reflections and drops the global component, which matches the "location" target that gave +0.4–1.1 dB in Zhu et al.'s Table 4.

**How to make the target trustworthy without the test sets**
- Synthesize pairs with *known* R, then apply ERRNet-style random shifts (a few px), exposure gain/offset, and colour-matrix perturbations.
- Choose σ, k, τ and the fit method so that the recovered map has the highest PLCC or IoU against the true R mask. This uses synthetic ground truth only.
- Then report how well the RSGAR estimator agrees with this target on held-out *training-set* real pairs (Zhang/Nature/OpenRR/RRW validation).

**Practical simplifications**
- On OpenRR-1k, I − T is pixel-exact, so steps 1 and 3's shift tolerance can be skipped. The colour fit is still advisable, because the editing tools may change tone globally.
- Severity should be defined per pixel on the *local* component. A separate scalar "global veil" (the fitted a, b) can drive a different, global correction, rather than being folded into the local map.

### Gaps
- No paper found reports a quantitative comparison of severity or location targets on real pairs (raw |I−T| vs registered vs MaxRF). The recipe above is untested.
- The exact registration used by Zhang and Nature (if any) is not described in their papers. Only "same exposure setting" (Zhang) is stated.
- RRW's GitHub repo does not show (from the README) whether a MaxRF map generator script is released. The README lists only dataset links.

## Q3. Synthesis that transfers: physically based, non-linear, absorption, ghosting/defocus, 2024–2026 rendering, and measured synthetic→real gains

### Takeaway
Among reported numbers, physically based rendering is the synthesis change with the clearest real-image gain:
- Kim et al. 2020 fine-tuning raised SIR2-Wild by about 2 dB over a linear-synthesis model.
- WindowSeat 2025's Blender PBR gave +1–1.8 dB on SIR2 subsets over alpha blending.

Other options do worse:
- Non-linear alpha-mask synthesis (Wen 2019) *reduced* SIR2 and Real performance when used for fine-tuning.
- Absorption modelling (Zheng 2021) gives mixed, small SSIM changes.

Adding even 90 real pairs (+3.1 dB in ERRNet) beats every synthesis improvement reported. In 2026 challenge settings, extra synthetic data sometimes *hurt* (−0.83 dB). Synthesis should therefore complement real pairs, not replace them.

### Cited Findings

**Kim et al. CVPR 2020 (physically based training images)** — [Kim et al. 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kim_Single_Image_Reflection_Removal_With_Physically-Based_Training_Images_CVPR_2020_paper.pdf)
- Meshes are estimated from RGBD/RGB images, with the depth channel used as a Blender displacement map. Light transport between meshes, glass and lens is then path-traced (Mitsuba), reproducing "spatially variant anisotropic" glass reflection. Glass effects include ghosting, blurring and attenuation; the lens adds defocus. Glass has refractive index 1.6.
- In Table 2, fine-tuning on their rendered data (FR) is compared with Wen's synthesis (FW) using the same source images:

| Model | SIR Wild (dB) | Real-100 (dB) |
|---|---|---|
| Zhang, pre-trained | 21.15 | 18.66 |
| Zhang-FW (Wen synthesis) | 21.34 | 18.88 |
| Zhang-FR (rendered) | 23.18 | 20.44 |
| CEILNet | 20.89 | 19.24 |
| CEILNet-FW | 19.23 | 17.82 |
| CEILNet-FR | 22.51 | 20.35 |
| Unchanged input | **25.89** | **21.53** |

- The authors: "for both real reflection testset, none of the existing methods, no matter how they are trained by classic synthesized dataset or our rendered dataset, outperforms the unseparated input in both error metrics".

**Wen et al. CVPR 2019 (beyond linearity)** — [Wen et al. 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wen_Single_Image_Reflection_Removal_Beyond_Linearity_CVPR_2019_paper.pdf)
- A network predicts a non-linear alpha blending mask, enabling "a free combination of different blurry kernels".
- "Surprisingly, fine-tuned with our synthetic data decreases the performance on the datasets of SIR2 and Zhang et al." The authors' explanation is that these datasets share one reflection type.

**Zheng et al. CVPR 2021 (absorption effect)** — [Zheng et al. 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Zheng_Single_Image_Reflection_Removal_With_Absorption_Effect_CVPR_2021_paper.pdf)
- Training data: 18,224 T from Places365 and 5,552 R. Monte-Carlo-simulated {Ω, Φ} (refractive amplitude maps) and absorption A are drawn from glass orientation, FoV, refractive index, glass width, distance (0.2–5 m), thickness and attenuation coefficient.
- Absorption is approximated by the mean of the refractive amplitude map. A coloured-glass test set (BLD-COLOR) was rendered with Cycles.
- Their Table 1 reports SSIM differences (×10⁻³) between models re-trained on their data and the pre-trained ones. Most entries are positive (up to +65.4), but some are negative (−12.4, −13.3), so the effect is small and dataset-dependent.
- Code: `q-zh/absorption`, per [search results](https://mlanthology.org/cvpr/2021/zheng2021cvpr-single). The repository was not opened.

**Kee et al. CVPR 2025 (RAW photos)** — [Kee et al. 2025, arXiv 2404.14414](https://arxiv.org/abs/2404.14414)
- Reflections are simulated "photometrically by summing pairs of scene-referred images, which are linear with respect to scene luminance". Most prior work mixed display-referred, tone-mapped 8-bit images, an inaccuracy that pushed others to non-linear models.
- This agrees with CDR's finding that subtraction is only clean in RAW space. — [CDR paper](https://arxiv.org/abs/2108.03380)

**WindowSeat (Dec 2025)** — [WindowSeat](https://arxiv.org/html/2512.05000v1)
- Blender PBR with the Principled BSDF: IoR 1.25–1.75, roughness 0–0.05 (blur), thickness 0–5 cm (ghosting). Camera–glass spacing and thickness are controlled to avoid refractive shifts. GT is rendered with IoR 1.0.
- Sources: 924 Poly Haven HDR panoramas (public domain) plus COCO; 25,000 renders.
- Trained on COCO sources only, PBR-only data scored Postcard 29.17, Objects 28.81, Nature 27.12, Real 26.28. Alpha-blended-only data scored Postcard 27.39 and Objects 27.80, and was slightly *better* on Nature (27.25).
- The text also cites "a 1.36 dB gain in Postcard". That conflicts slightly with the 1.78 dB difference implied by the table.

**DAI / DRR (2025)** — [DAI paper](https://arxiv.org/html/2503.17347v2)
- Synthesis uses the DSRNet formula with γ₁ ∈ [0.8, 1], γ₂ ∈ [0.4, 1]. Pairs are CLIP-filtered against "image with glass reflection", from 69,443 to 20,833.
- Adding their *real* DRR set gave Real20 23.99→24.81, SIR2 25.98→26.78, Nature 26.70→26.71 dB.

**SIRR-LMM (WACVW 2026)** — [arXiv 2601.07209](https://arxiv.org/abs/2601.07209)
- It "path-traces 3D glass models over real background imagery" and fine-tunes a large multimodal model with LoRA. The abstract gives no comparison against linear synthesis.

**APSIPA 2025**
- A paper also proposes PBR to narrow the gap. Only the snippet was seen. — [APSIPA 2025 P561](https://webdev.apsipa.org/proceedings/2025/papers/APSIPA2025_P561.pdf)

**Evidence that real data outweighs synthesis**
- ERRNet Table 2: "Synthetic only" 19.79 dB, "+50 aligned" real 22.00 dB, "+90 aligned" 22.89 dB. — [ERRNet paper](https://arxiv.org/abs/1904.00637)
- NTIRE 2026: YuFans reports "adding synthetic SIRS data degrades performance (val PSNR drops from 32.77 to 31.94) due to domain gap". MixUp also hurts "because it breaks the physical blended-transmission relationship". — [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)
- CDR: "Kim et al. synthesized physically-based data for training, they also achieve good performance on real-world data". Models trained on real data do better on general real scenes. Most methods "perform well on blurry reflection but fail" on other types. — [CDR paper](https://arxiv.org/abs/2108.03380)
- 2025 survey: constant-weight blending of two images "doesn't capture the complexities of real-world reflections". It lists CEIL, RID, SIR2, Nature, CDR and RRW as public datasets. — [Survey, arXiv 2502.08836](https://arxiv.org/abs/2502.08836)

### Inferences
**Synthesis changes for RSGAR**, cheapest first. All stay within a CPU-only, few-hour budget. Ranked by evidence:
1. **Mix in linear light, then re-encode.** Do the mixing in linearised RGB, I_lin = a·T_lin + β·K∗R_lin, then apply the sRGB gamma. This follows Kee 2025 and CDR. Add a **global veil** (a uniform or low-frequency additive term plus attenuation a ∈ [0.8, 1]), matching Zhu's "global ambient" reflection and the DSRNet γ₁ term. Without it, the synthetic world has no analogue of the 85–90% low-level |I−T| seen on real pairs.
2. **Spatially varying strength.** Use an angle-dependent (Fresnel-like) gradient across the frame and local reflections confined to regions. This is a cheap proxy for what PBR gains, the "spatially variant anisotropic" effect.
3. **Ghosting with a thickness-dependent offset and attenuation**, plus defocus kernels. SIR2 and CDR both stratify by thickness or ghosting, and CDR shows methods fail on sharp (SRST) reflections. So keep a share of *sharp* reflections.
4. **Simulate the capture imperfections of real pairs** in the *training targets*: sub-pixel to few-pixel shifts and exposure or colour jitter between I and T. The estimator then learns to ignore them, which ERRNet's ±10 px simulation shows is feasible.
5. **Full PBR** (Blender/Mitsuba à la Kim or WindowSeat) gives the best synthetic numbers but costs hours to days of rendering. It is probably out of scope. Poly Haven HDRIs are public domain if attempted.

Even PBR-trained models did not beat the unchanged input on SIR2-Wild in Kim 2020. That supports RSGAR's "safe restoration" design (abstain where severity is low) rather than expecting synthesis alone to fix the −0.03 to −0.3 dB deficit.

### Gaps
- No paper isolates the gain from a "global veil" or linear-light mixing term on Real20, Nature or SIR2. Kee 2025's ablations were not read in full.
- Zheng 2021's Table 1 column-to-dataset mapping could not be parsed reliably from the PDF text, so only the range of SSIM differences is reported.
- No synthetic→real numbers were found for SIRR-LMM or the APSIPA 2025 PBR paper. Only abstracts or snippets were available.

## Q4. Low-compute adaptation: fine-tuning on a few hundred real pairs, synthetic+real mixing, test-time adaptation, colour augmentation, multi-resolution training, teacher pseudo-labels

### Takeaway
The best-supported low-compute step is to **fine-tune (or co-train) on a few hundred real pairs** with a misalignment-tolerant loss:
- ERRNet: 90 real pairs give +3.1 dB over synthetic-only.
- OpenRR-1k fine-tuning: +0.65 to +1.8 dB for a baseline.
- Location guidance + RRW on older models (Zhang et al., ERRNet): +0.7 to +1.6 dB. Location guidance alone gives +0.4 to +1.1 dB.

Further practice from 2025–2026 challenge winners:
- **Progressive patch size**, 384 → 512/768, to close the 256-train / 512-test gap.
- Flip-TTA averaging is safe; multi-scale TTA hurt badly.
- Pseudo-labels from strong diffusion teachers work, but those teachers do not fit in 4 GB VRAM. Smaller CNN teachers (DSRNet, ERRNet) are the realistic option.

### Cited Findings

**Gains from small real sets**
- ERRNet Table 2: synthetic-only 19.79 → +50 real 22.00 → +90 real 22.89 dB PSNR (SSIM 0.741 → 0.785 → 0.803).
- With 50 aligned plus 40 shifted pairs, a pixel loss reached 21.85 dB. The alignment-invariant loss l_inv reached 22.38, contextual loss 22.47, and both together 22.43. — [ERRNet paper](https://arxiv.org/abs/1904.00637)
- OpenRR-1k (S1 = existing training, S2 = fine-tuned on OpenRR-1k), PSNR/SSIM:

| Model | Nature | Real | SIR2 |
|---|---|---|---|
| Baseline, S1 → S2 | 25.44/0.844 → 26.09/0.851 | 23.25/0.824 → 24.29/0.834 | 22.93/0.882 → 24.71/0.915 |
| DSRNet, S1 → S2 | — | 23.85 → 25.00 | — |
| RDNet-RRNet, S1 → S2 | — | — | 25.49 → 24.57 (drop) |
| ERRNet, S1 → S2 | 20.56 → 20.41 (drop) | — | — |

  Fine-tuning on a different real domain can therefore hurt. — [OpenRR-1k paper](https://arxiv.org/html/2506.08299v1)
- RRW Table 3, their own framework: the full model (location detector + removal net + RRW) reaches Nature 25.96, Real 23.82, SIR2 25.45 dB, against 25.37–25.49 / 22.65–23.38 / 24.82–24.93 for the reduced configurations. The checkmark mapping was unclear in the extracted text.
- RRW Table 4 is unambiguous. Adding RRW on top of location guidance gives Zhang et al. +0.55/+0.64/+0.33 dB and ERRNet +0.51/+0.58/+0.36 dB (Nature/Real/SIR2). — [Zhu et al. 2024](https://arxiv.org/abs/2311.17320)
- **Training cost** in Zhu et al.: one GTX 1080Ti, batch 4, 320×320 random crops, Adam with lr 6e-4 and cosine annealing.
- Zhang 2018 used only 500 patches from its 90 real training images. — [Zhang et al. 2018](https://arxiv.org/abs/1806.05376)

**Multi-resolution and progressive training** — [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)

| Team | Schedule |
|---|---|
| RRay (winner) | 384×384 for 100k iterations, then 768×768 (with adversarial loss) for 50k |
| Xreflect Master | 384, then 512, then 768 (200/200/100 epochs) |
| AIIALab | 512 crops, then 784 |
| VIP Lab | 384 patches (stage 1), then 768 on OpenRR-5k (stage 2) |

- YuFans: "Multi-scale TTA was 'catastrophically harmful (−2.48 dB)'". Flip TTA (2–8 views) was used by most top teams.

**Mixing synthetic and real**
- RRay mixed 42,736 on-the-fly synthetic images with real sets. YuFans found adding synthetic data hurt on OpenRR-5k (32.77 → 31.94). — [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)
- The DSRNet/DSIT "Setting I/II" recipes mix 7,643 synthetic images with 90 or 290 real pairs. — [DSRNet README](https://github.com/mingcv/DSRNet), [DSIT README](https://github.com/mingcv/DSIT)

**Teachers and pseudo-labels**
- Xreflect Master generated "hard-case pseudo-GT" with the diffusion models WindowSeat and DAI. They passed inputs through the VAE encode–decode loop "to mitigate reconstruction artifacts and domain gaps", then ran a 20-epoch distillation stage. — [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)
- **WindowSeat:** about 12.5B parameters (450M trainable LoRA, 4-bit quantised base). Training peaked at 21 GB at 608 px. — [WindowSeat](https://arxiv.org/html/2512.05000v1)
- Its HF model card lists Apache-2.0, built on Qwen-Image-Edit-2509. — [HF model](https://huggingface.co/huawei-bayerlab/windowseat-reflection-removal-v1-0)
- DAI weights are on [HF](https://huggingface.co/sjtu-deepvision/dereflection-any-image-v0) and Google Drive. — [DAI repo](https://github.com/Abuuu122/Dereflection-Any-Image)
- DSRNet (Apache-2.0) predicts both T and R and advertises "Impressive Restoration Quality of Reflection Layers". Trained weights are on [Google Drive](https://drive.google.com/drive/folders/1AIS9-EgBN3_q-TCq7W0j5OeWMgLO_de0?usp=sharing). — [DSRNet README](https://github.com/mingcv/DSRNet)
- RDNet weights: https://checkpoints.mingjia.li/rdnet.pth (no licence file in the repo). — [RDNet README](https://github.com/lime-j/RDNet)

**Test-time and domain adaptation**
- PNACR (ACM MM 2023) does per-image adaptation via meta-learning plus self-supervision. RRW's Table 2 lists PNACR at Nature 23.93, Real 22.57, SIR2 24.14 dB. — [search result for PNACR](https://unpaywall.org/10.1145%2F3581783.3612271), [Zhu et al. 2024](https://arxiv.org/abs/2311.17320)
- ReLo-IRR (arXiv 2607.02957) is a "reflection-guided LoRA" preprint. Its adaptation mechanism was not verified. — [ReLo-IRR](https://arxiv.org/pdf/2607.02957)
- AdaNEC trains one expert per source dataset and predicts expert weights with a reflection-type-aware module, combined by output fusion or network interpolation. — [AdaNEC](https://arxiv.org/abs/2204.01505)

**Other augmentation notes**
- YuFans used Focal Frequency Loss and SWA over the top-5 checkpoints. MixUp hurts. — [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)
- AIIALab selected checkpoints with "depth-consistency scoring" and merged models. — [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)

### Inferences

**A concrete low-compute plan for RSGAR (≤ 4 GB VRAM, a few hours)**
1. Build the Q2 severity target on Zhang-train (90), Nature-train (200), OpenRR-1k train (800), and optionally one or two RRW zips (a few thousand pairs).
2. Fine-tune the existing severity U-Net from its synthetic weights, with mixed batches of roughly 50% real and 50% synthetic. Keeping some synthetic data preserves the exact-R supervision; real data supplies realism.
3. On real samples use a tolerant loss: L1 on blurred maps, or a gradient/MaxRF BCE with a dilated target, plus TV. This mirrors ERRNet's finding that pixel losses on shifted pairs hurt.
4. Train first at 256 px crops, then continue at 384–512 crops so receptive-field statistics match the 512 px evaluation. A small U-Net at 512² with batch 2–4 and mixed precision should fit in 4 GB; this is my estimate, not a measured figure.
5. Use flip-TTA only; do not use multi-scale TTA.

**Colour, exposure and histogram augmentation**
- Apply per-channel gain and offset, gamma 0.8–1.25, and a mild white-balance jitter *jointly* to I and T. Also apply an *independent* small exposure or colour jitter between I and T, mirroring real capture differences, while the target is recomputed through the Q2 normalisation.
- This is inferred from the failure modes OpenRR names; no paper above isolates its gain for SIRR.

**Teacher distillation that fits the hardware**
- Run DSRNet (Apache-2.0) or ERRNet (MIT) inference on *training-set* real images and on unlabelled real photos. Use their |I − T̂| or R̂ as soft pseudo-labels, combined with the Q2 target where GT exists.
- WindowSeat and DAI are too large for 4 GB VRAM by the published figures (21 GB training peak for WindowSeat). The NTIRE use of them is an upper bound, not a recipe for this machine.
- Never run teachers on SIR2, Real20 or Nature-test for anything except final reporting.

**Test-time adaptation** is the least supported option here: there is no established, cheap, verified SIRR method. Deprioritise it below real-pair fine-tuning and target cleaning.

### Gaps
- No source reports severity-map (as opposed to transmission) fine-tuning gains from real data. The estimates above are transfer by analogy from transmission PSNR results.
- The VRAM needed for DSRNet or RDNet inference at 512 px was not found. It must be measured locally.
- No published ablation of colour or exposure augmentation for SIRR was found.
- PNACR and ReLo-IRR adaptation procedures and costs were not verified beyond search snippets.

## Q5. Tuning pipeline thresholds on real data without touching the test sets: validation protocols in SIRR papers

### Takeaway
SIRR papers keep SIR2 strictly as a test set and Real20/Nature-test as held-out splits. The cleanest options for RSGAR:
- Validate on **OpenRR-1k `val_100`** (a released real validation split with GT) or OpenRR-5k `val_300`.
- Validate on a **held-out fold of the real *training* sets** (Zhang-train, Nature-train, RRW). VIP Lab held out 50 of the 5,000 OpenRR-5k pairs this way.
- Use a **leave-one-dataset-out** scheme (AdaNEC) so thresholds are chosen on data from different domains than the one evaluated.

Because published methods often fail to beat the input on SIR2-Wild, thresholds should be chosen to maximise *gain over input* with an abstain option.

### Cited Findings
- **DSRNet/DSIT protocol.** Setting I trains on synthetic data plus 90 Zhang pairs, "w/o Nature". Setting II adds 200 Nature-train pairs ("w/ Nature"). Nature-test numbers are only comparable within Setting II. — [DSRNet README](https://github.com/mingcv/DSRNet), [DSIT README](https://github.com/mingcv/DSIT)
- **Fine-tuning comparability.** IBCLN fine-tunes baselines "on our training dataset and report[s] the best result of the original pre-trained model and finetuned version (-F)". Zhu et al. likewise fine-tune older models on Nature-train for fairness. — [IBCLN paper](https://arxiv.org/abs/1911.06634), [Zhu et al. 2024](https://arxiv.org/abs/2311.17320)
- **Released validation splits:**
  - OpenRR-1k ships `val_100.zip` with GT, separate from `test_100.zip`. — [OpenRR-1k README](https://github.com/caijie0620/OpenRR-1k)
  - OpenRR-5k ships `val_300_blended.zip` and `val_300_transmission.zip`. — [HF OpenRR-5k](https://huggingface.co/datasets/qiuzhangTiTi/OpenRR-5k)
  - VIP Lab used "4,950 training pairs and 50 held out for validation". — [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)
- **AdaNEC's leave-one-domain-out.** "For images from one source set, RTAW only predicts expert-wise weights of other domain experts, and this source set serves as a pseudo target set". — [AdaNEC](https://arxiv.org/abs/2204.01505)
- **Splitting SIR2 leaks.** In SIR2, Objects and Postcards reuse the same scenes across 7 apertures and 3 thicknesses (20 scenes × variations; postcards are 2 × C(5,2) = 20 pairings). Wild "is the only subset without overlapped images". Any split of SIR2 would leak scenes, and its licence forbids derived datasets anyway. — [SIR2 paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf), [Wen et al. 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wen_Single_Image_Reflection_Removal_Beyond_Linearity_CVPR_2019_paper.pdf), [ROSE Lab terms](https://rose1.ntu.edu.sg/dataset/sir2Benchmark/)
- **Duplicates in the local copy.** It notes 11 duplicated object triplets and 1 duplicated postcard triplet inside the standard 454-pair set. — local `rsgar/data/real/SOURCES.md`
- **The do-nothing baseline is strong:**
  - ERRNet: on SIR2-Wild "no method could outperform the naive baseline 'Input'". — [ERRNet paper](https://arxiv.org/abs/1904.00637)
  - Kim 2020: none of the methods beat the input on SIR-Wild or their Real-100 in both metrics. — [Kim et al. 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kim_Single_Image_Reflection_Removal_With_Physically-Based_Training_Images_CVPR_2020_paper.pdf)
  - RRW's Table 2 lists Input at SIR2 22.76 dB and Real 18.96 dB, so recent methods gain about 2–3 dB there. — [Zhu et al. 2024](https://arxiv.org/abs/2311.17320)
- **Metric choice.** The NTIRE 2026 organisers note subjective rankings track PSNR only weakly (a "perception–distortion trade-off"). — [NTIRE 2026 report](https://arxiv.org/html/2604.10321v3)

### Inferences

**Proposed RSGAR protocol (no test data touched)**

*Training pool:*
- Zhang-train (90 pairs, after hash-deduplication against Real20).
- Nature-train (200 pairs, deduplicated against Nature-test).
- OpenRR-1k `train_800`.
- Optionally an RRW subset.

*Validation pool:*
- OpenRR-1k `val_100`.
- A fixed 20% fold of Zhang-train and Nature-train. Split by scene where scene IDs can be inferred: consecutive indices from the same capture session should stay together.
- One RRW zip not used for training. Hold out whole video clips, because RRW pairs come from about 150 videos and frames from one clip are near-duplicates.

*Selection:*
- Choose thresholds, blend weights and the abstain margin by leave-one-dataset-out over {Zhang, Nature, OpenRR, RRW}.
- Pick settings that maximise mean ΔPSNR over the input with a constraint on the worst-domain ΔPSNR (for example ≥ 0). This favours safe settings that transfer.
- Only then run SIR2, Real20 and Nature-test once.

**Reporting.** Report per-domain validation deltas next to the test numbers, so readers can see whether the test set behaves like the validation domains. Report OpenRR-1k `test_100` separately as an extra real test. It is disjoint from the official three, but it is not a physical capture.

**Severity metrics on validation** (PLCC and high-severity recall against the Q2 target) can be computed on all four training-domain validation folds. The same target definition must then be applied, unchanged, on the test sets for the final PLCC numbers.

### Gaps
- No SIRR paper found states a formal threshold-tuning or validation protocol beyond "train on X, test on Y", plus VIP Lab's 50-image holdout. The protocol above is assembled from those practices.
- Scene grouping inside the Zhang and Nature training sets is not documented, so a scene-disjoint fold cannot be guaranteed.
- Whether OpenRR-1k `test_100` overlaps OpenRR-5k images, given the same group and protocol, is not documented.
