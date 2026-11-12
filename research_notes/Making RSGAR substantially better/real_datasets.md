# Real-world datasets and benchmarks for single-image reflection removal (SIRR), and how a student project can obtain or build one

Link checks were made on 2026-11-11 (HTTP HEAD / page fetch / Hugging Face API). "Responded 200" means the page or share link answered; no archive was downloaded or opened, so contents are as described by the hosting page, not inspected.

Notation: M = mixture (image with reflection, also called I or "blended"), T = transmission / background ground truth, R = reflection layer.

## Key question 1: Which real (and semi-real) SIRR datasets exist, what do they contain, and how are they downloaded?

### Takeaway
The de-facto evaluation standard is still the small trio Real20 (20 pairs), Nature (20 pairs) and SIR2 (454 used of 500 triplets; Objects 200 / Postcard 199 / Wild 55), all obtainable in one bundle (3.6 GB `sirs.zip`, or the DSRNet Google Drive/Baidu bundle) or individually; SIR2 is the only openly reachable set that ships a captured reflection layer. Larger recent sets are RRW (14,952 pairs, HF, MIT), DRR (23,303/400 pairs, HF), and OpenRR-1k/5k (NTIRE 2025/2026, HF, CC BY-NC-SA) — but OpenRR "ground truth" is AI-removed plus hand-retouched, not optically captured, and the CDR download page is dead.

### Cited Findings

#### Summary table

| Dataset | Year / venue | Size | Resolution | Ground truth | Split | Licence | Access status (2026-11-11) |
|---|---|---|---|---|---|---|---|
| SIR2 | ICCV 2017 | 500 triplets official (Postcard 200, Solid object 200, Wild 100); 454 used by most papers | captured 1726x1234; distributed avg approx. 540x400 | M, T and R | test only | ROSE Lab academic-only agreement | Live: Dropbox link on project page; ROSE Lab request form |
| SIR2+ | TPAMI 2023 | not stated on page | not stated | T and R | not stated | none stated | Live: Dropbox link on project page |
| Real / "Real20" (Zhang et al.) | CVPR 2018 | 110 pairs collected; 89 or 90 train / 20 test | avg 1152x930 | M, T only | 90/20 (random) | none stated for data (repo Apache-2.0) | Live: Google Drive folder |
| Nature (IBCLN) | CVPR 2020 | 220 pairs | avg 598x398 | M, T only | 200/20 (random) | none stated (repo BSD-2) | Live: Google Drive file |
| ERRNet unaligned | CVPR 2019 | 450 pairs | not stated | M, unaligned T | 400/50 | none stated | OneDrive share link responded 200 |
| CEILNet real 45 | ICCV 2017 | 45 images | - | none (no GT) | qualitative only | - | via CEILNet repo |
| CDR | CVPRW 2022 | 1,063 triplets | not stated | M, R, T (+ RAW) | none specified in paper | not found | Project page 404 (dead) |
| RRW | CVPR 2024 | 14,952 pairs from approx. 150 video clips | avg 2580x1460 | M, T only | train only | MIT (HF tag) | Live: HF (ungated, 31.8 GB) + Baidu |
| DRR | arXiv 2025 | 23,303 train / 400 test pairs | 3840x2160 | M, T only | 217 / 40 scenes | none stated | Live: HF (ungated) |
| OpenRR-1k = NTIRE 2025 data | ICIP 2025 / CVPRW 2025 | 1,000 pairs | avg 922x917 | M, pseudo-T | 800/100/100 | CC BY-NC-SA 4.0 | HF, gated (accept conditions), 8.27 GB |
| OpenRR-5k = NTIRE 2026 data | arXiv 2025/2026 | 5,000 train + 300 val + 100 test | not confirmed | M, pseudo-T (no test GT) | 5000/300/100 | CC BY-NC-SA 4.0 | Live: HF (ungated) |

#### SIR2 (Wan, Shi, Duan, Tan, Kot, "Benchmarking Single-Image Reflection Removal Algorithms", ICCV 2017)
- Described by its authors as the first captured SIRR dataset, with 40 controlled and 100 wild scenes and ground truth for both background and reflection — [Wan et al. ICCV 2017 PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- Capture: Nikon D5300 with a 300 mm lens, fully manual mode, all images 1726x1234. Three steps per triplet: (1) mixture through the glass, (2) reflection ground truth with a sheet of black paper behind the glass, (3) background ground truth with the glass removed — [Wan et al. ICCV 2017 PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- Controlled scenes: 20 solid-object scenes (mugs, plush toys, fruit) and 20 postcard scenes (five postcards used pairwise as background and reflection). Seven apertures {F11, F13, F16, F19, F22, F27, F32} with matched exposure times {1/3 s ... 3 s} using 5 mm glass, and three glass thicknesses {3, 5, 10 mm} at F32 / 3 s — [Wan et al. ICCV 2017 PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- Official distribution: Postcard 200 triplets (600 images, approx. 174 MB), Solid Object 200 triplets (approx. 13.5 MB), Wild Scene 100 triplets (approx. 4.2 MB); total 500 triplets / 1,500 images / approx. 186 MB — [ROSE Lab SIR2 page](https://rose1.ntu.edu.sg/dataset/sir2Benchmark/)
- What papers actually evaluate on is 454 pairs: Objects 200, Postcard 199, Wild 55 — [DSRNet README](https://github.com/mingcv/DSRNet); [XReflection README](https://github.com/hainuo-wang/XReflection)
- Average resolution of the distributed files is listed as 540x400 — [RRW paper, Table 1](https://arxiv.org/abs/2311.17320)
- Download route A (no form): the project page links a Dropbox archive `SIR2.zip`: `https://www.dropbox.com/scl/fi/qgg1whla1jb3a9cgis18l/SIR2.zip?rlkey=kmhrc2uk63be2s9hzr43gc3hm&st=cfsh8sol&dl=0` (responded 200) — [sir2data.github.io](https://sir2data.github.io/)
- Download route B (formal): register an account at ROSE Lab, submit the request form, accept the Release Agreement, wait for approval — [ROSE Lab SIR2 page](https://rose1.ntu.edu.sg/dataset/sir2Benchmark/)
- Licence: academic, non-commercial research only; redistribution, deriving a new dataset from it, and commercial use are prohibited without ROSE Lab permission; publications must acknowledge the ROSE Lab and cite the ICCV 2017 paper — [ROSE Lab SIR2 page](https://rose1.ntu.edu.sg/dataset/sir2Benchmark/)
- The alternative address `https://reflectionremoval.github.io/sir2data/` responded 200 with a 353-byte body (likely a redirect stub) — checked directly; canonical page is [sir2data.github.io](https://sir2data.github.io/)

#### SIR2+ (Wan et al., TPAMI 2023 extension)
- SIR2+ exists. It is listed on the same project page with its own Dropbox link `https://www.dropbox.com/scl/fi/obzm6lo8vzlklh9xemhib/SIR2.zip?rlkey=0kv78ipe99i4pxnyx3tu6sb3c&st=8aslm4hn&dl=0` (the file is also named `SIR2.zip`). First version released 7 April 2022; contains controlled (solid objects, postcards) and wild outdoor scenes with ground truth for both background and reflection. The page gives no image counts and no licence — [sir2data.github.io](https://sir2data.github.io/)
- The same page also links a "CVPR2021" set (Google Drive `https://drive.google.com/file/d/134D5rkv2iP1uGQte65iAyJjB13__IW-A/view`) and "RID", reflection-only images captured with a black sheet behind glass (Dropbox `https://www.dropbox.com/scl/fi/855sxdlzv6l6uit9dm84f/RID.zip?rlkey=evsoh8fkxna513ws2ejpki66f&st=jzkjs5k9&dl=0`); FIRR (faces) and CID (coloured glass) are named but have no link — [sir2data.github.io](https://sir2data.github.io/)

#### Real / Real20 (Zhang, Ng, Chen, "Single Image Reflection Separation with Perceptual Losses", CVPR 2018)
- 110 real pairs (mixture + ground-truth transmission) captured with a Canon 600D on a tripod with a portable glass in front of the camera; T captured after removing the glass; each pair shot with the same exposure setting; indoor and outdoor; skylight, sunlight and incandescent lighting; front and oblique views; apertures f/2.0 to f/16 — [Zhang et al., arXiv 1806.05376](https://arxiv.org/abs/1806.05376)
- Random split: 90 images for training, 20 for quantitative evaluation — [Zhang et al., arXiv 1806.05376](https://arxiv.org/abs/1806.05376). Later tables list it as 89/20 at average 1152x930 — [RRW paper, Table 1](https://arxiv.org/abs/2311.17320)
- The 20 test indices are 3, 4, 9, 12, 15, 22, 23, 25, 29, 39, 46, 47, 58, 86, 87, 89, 93, 103, 107, 110. No ground-truth reflection layer is provided for the real data — [perceptual-reflection-removal README](https://github.com/ceciliavision/perceptual-reflection-removal)
- Download: Google Drive folder `https://drive.google.com/drive/folders/1oGo4R4rZi_9VSgFFLG_WOrHFZtO3-AKw?usp=sharing` (responded 200). The repository is Apache-2.0; no separate data licence is stated — [perceptual-reflection-removal README](https://github.com/ceciliavision/perceptual-reflection-removal)

#### Nature (Li, Yang, He, Lin, Hopcroft, "Single Image Reflection Removal through Cascaded Refinement" / IBCLN, CVPR 2020)
- 220 real pairs, Canon EOS 750D, T captured with the portable glass removed; random split 200 train / 20 test; indoor and outdoor; glass slabs 3 mm and 8 mm; glass-to-camera distance 3 to 15 cm; front and oblique views; exposure value 8.0 to 16.0; apertures f/4.0 to f/16 — [IBCLN paper, arXiv 1911.06634](https://arxiv.org/abs/1911.06634)
- Average resolution 598x398 — [RRW paper, Table 1](https://arxiv.org/abs/2311.17320); the DRR paper counts 68 distinct scenes — [DAI/DRR paper](https://arxiv.org/html/2503.17347v2)
- Download: Google Drive `https://drive.google.com/file/d/1YWkm80jWsjX6XwLTHOsa8zK3pSRalyCg/view?usp=sharing` (responded 200); a second folder with the Zhang et al. images is at `https://drive.google.com/drive/folders/1NYGL3wQ2pRkwfLMcV2zxXDV8JRSoVxwA`. Repo licence BSD-2-Clause; no data licence stated — [IBCLN README](https://github.com/JHL-HUST/IBCLN)

#### One-stop bundles of the standard test sets
- DSRNet offers all training and test data in one archive: Google Drive `https://drive.google.com/file/d/1hFZItZAzAt-LnfNj-2phBRwqplDUasQy/view?usp=sharing` (responded 200) or Baidu `https://pan.baidu.com/s/15zlk5o_-kx3ruKj4KfOvtA?pwd=1231`. Contents: Real20, Nature 20, CEILNet 45 unpaired real images, SIR2 454 pairs, plus VOC 7,643 synthetic sources, 90 Zhang and 200 IBCLN training pairs — [DSRNet README](https://github.com/mingcv/DSRNet)
- XReflection (successor toolbox to DSRNet/DSIT/RDNet) gives a direct bundle `https://checkpoints.mingjia.li/sirs.zip` with the same test sets; the server reported `application/zip`, content-length 3,629,209,907 bytes (approx. 3.6 GB) — [XReflection README](https://github.com/hainuo-wang/XReflection)
- The DRR Hugging Face repository also ships test folders `real20_420`, `Nature`, `SIR2`, `DRR-S`, `DRR-C` under `dataset_root/test/` — [Dereflection-Any-Image README](https://github.com/Abuuu122/Dereflection-Any-Image)

#### ERRNet unaligned set (Wei, Yang, Fu, Wipf, Huang, CVPR 2019)
- 450 unaligned pairs captured with a DSLR and a smartphone and a portable glass, hand-held with freely adjusted pose (no tripod needed); random split 400 train / 50 test — [ERRNet paper, arXiv 1904.00637](https://arxiv.org/abs/1904.00637)
- Download: OneDrive `https://1drv.ms/f/s!AqddfvhavTRih3n3W0P29cxVIlfM` (responded 200). The README also lists the other sets ERRNet uses: VOC2012 crops, Zhang's 90 training pairs, 100 CEILNet synthetic test images, Real20 and SIR2 — [ERRNet README](https://github.com/Vandermode/ERRNet)

#### CDR (Lei, Huang, Qi, Zhao, Sun, Yan, Chen, "A Categorized Reflection Removal Dataset with Diverse Real-world Scenes", CVPRW 2022)
- 1,063 {M, R, T} triplets captured with a Canon EOS 50D, Nikon Z6 and Huawei Mate30. R is shot with a black cloth behind the glass, M with the cloth removed, on a tripod in manual mode with fixed ISO and exposure; T is computed as M minus R on raw data; RGB and RAW are both provided; glass is never removed. Categorised by relative reflection strength (weak / moderate / strong), smoothness (BRST, SRST, BRBT) and ghosting; almost 50% of mixtures are SRST — [CDR paper, ar5iv](https://ar5iv.labs.arxiv.org/html/2108.03380)
- The only published dataset URL is `https://alexzhao-hugga.github.io/Real-World-Reflection-Removal/` — [CDR arXiv abstract](https://arxiv.org/abs/2108.03380). On 2026-11-11 that page returned 404, as did `https://github.com/alexzhao-hugga` (the hosting account appears to be gone).

#### RRW (Zhu et al., "Revisiting Single Image Reflection Removal In the Wild", CVPR 2024)
- 14,952 high-resolution pairs sampled from nearly 150 video clips, captured with an Apple iPhone 13 and a Canon EOS 200D II on a tripod with a remote shutter. T is captured first with a black velvet cloth blocking light on the camera side of the glass; the cloth is then removed and reflection content is varied while recording; glass is never removed. Covers building glass, car windows, display glass, framing glass and self-prepared glass — [RRW paper, arXiv 2311.17320](https://arxiv.org/abs/2311.17320)
- Listed as training-only, average 2580x1460 — [RRW paper, Table 1](https://arxiv.org/abs/2311.17320)
- Download: Hugging Face `https://huggingface.co/datasets/zhuyr/RRW` or Baidu `https://pan.baidu.com/s/1PAnGuCv65VzV0qve9RXlOg?pwd=cvpr` (code `cvpr`) — [RRW repo](https://github.com/zhuyr97/Reflection_RemoVal_CVPR2024)
- The HF repo is ungated, tagged MIT, about 31.8 GB, with an empty README. HF API lists 14 zips (`refD_vivo1.zip`, `ref_hf3.zip`, `ref_hz2.zip`, `reflection_camera1.zip`, `reflection_vivo2.zip`, ...); the dataset viewer shows only 3,000 rows with folder labels such as `0GT_HZ1` — [HF zhuyr/RRW](https://huggingface.co/datasets/zhuyr/RRW)

#### DRR (Hu et al., "Dereflection Any Image with Diffusion Priors and Diversified Data", arXiv 2503.17347)
- 257 scenes each with 3 mm and 8 mm glass; 23,303 training pairs (217 scenes) and 400 test pairs; 4K (3840x2160); Nikon Z50 plus three phones on a tripod; a portable glass slab is rotated during video capture to vary reflection angle and intensity; T captured after removing the glass; SIFT + RANSAC alignment following Wan et al. — [DAI/DRR paper](https://arxiv.org/html/2503.17347v2)
- Download: Hugging Face `https://huggingface.co/datasets/sjtu-deepvision/DRR_data` or the repo's `download_merge.sh`; no data licence stated — [Dereflection-Any-Image README](https://github.com/Abuuu122/Dereflection-Any-Image). HF API on 2026-11-11: ungated, 127 files, split tar parts `drr.tar.part000`..., last modified 2025-11-20.
- The paper is internally inconsistent about the test set (400 pairs from 40 scenes vs. from 20 scenes) — [DAI/DRR paper](https://arxiv.org/html/2503.17347v2)

#### NTIRE 2025 SIRR challenge data = OpenRR-1k
- The NTIRE 2025 "SIRR in the Wild" data is hosted at `https://huggingface.co/datasets/qiuzhangTiTi/NTIRE2025-SIRR` with challenge home `https://github.com/caijie0620/Reflection-Removal-in-the-Wild` — [NTIRE 2025 report, CVF](https://openaccess.thecvf.com/content/CVPR2025W/NTIRE/html/Yang_NTIRE_2025_Challenge_on_Single_Image_Reflection_Removal_in_the_CVPRW_2025_paper.html)
- The OpenRR-1k repo points to that same HF dataset: `train_800.zip`, `val_100.zip`, `test_100.zip`, each described as containing inputs and GT (so test GT appears to be released) — [OpenRR-1k repo](https://github.com/caijie0620/OpenRR-1k)
- The HF repo is gated (conditions must be accepted while logged in), 8.27 GB, CC BY-NC-SA 4.0 — [HF NTIRE2025-SIRR](https://huggingface.co/datasets/qiuzhangTiTi/NTIRE2025-SIRR)
- 1,000 pairs, 80/10/10 split, average 922x917, five content groups — [OpenRR-1k paper, arXiv 2506.08299](https://arxiv.org/abs/2506.08299)
- Critical caveat: the "ground truth" is not optically captured. Initial results come from an OPPO smartphone's AI reflection-removal software and are then manually refined in editing tools (Photoshop, MeituPic) against cleanliness-type criteria — [OpenRR-1k paper](https://arxiv.org/abs/2506.08299); the same protocol is described for OpenRR-5k — [OpenRR-5k paper, arXiv 2506.05482](https://arxiv.org/abs/2506.05482)

#### NTIRE 2026 data = OpenRR-5k
- 5,000 training pairs, 300 validation pairs and 100 test inputs without ground truth — [OpenRR-5k paper](https://arxiv.org/abs/2506.05482)
- Files: `train_5000.zip` (the HF API shows it spelled `trian_5k.zip`), `val_300_blended.zip`, `val_300_transmission.zip`, `test_100_blended.zip`, top-team results, and an `evaluate.py` — [OpenRR-5k repo](https://github.com/caijie0620/OpenRR-5k); HF `https://huggingface.co/datasets/qiuzhangTiTi/OpenRR-5k` (API: ungated, CC BY-NC-SA 4.0, last modified 2026-05-11)
- The NTIRE 2026 challenge drew 100+ registrations and 11 final teams — [NTIRE 2026 report, arXiv 2604.10321](https://arxiv.org/abs/2604.10321)

### Inferences
- For a CPU-only course project the practical minimum is: SIR2 via the Dropbox link (official distribution is only approx. 186 MB) plus Real20 and Nature-20, i.e. 494 real pairs. If one download is preferred, `sirs.zip` (3.6 GB) contains all of them in the folder layout modern codebases expect, though most of its bulk is training data.
- The "454 vs 500" discrepancy for SIR2 means results should state which count is used; using the 454-pair DSRNet/XReflection packaging makes numbers comparable with recent papers. I did not find a primary source explaining why 46 triplets (mostly 45 Wild and 1 Postcard) are dropped.
- Third-party bundles (DSRNet, XReflection, DRR HF) redistribute SIR2, which the ROSE Lab terms nominally forbid without permission; a report should cite the original dataset and treat ROSE terms as governing.
- `real20_420` in the DRR bundle suggests a resized Real20 variant (name only; not verified), so it should not be mixed with full-resolution Real20 numbers.
- OpenRR-1k/5k are best used as an extra "in-the-wild" stress test, not as physically faithful ground truth, because T is produced by an AI tool plus retouching.
- CDR would be the ideal set for RSGAR (aligned R and T, strength categories) but is currently unobtainable from its official page; emailing the authors is the only route I can suggest.

### Gaps
- The NTIRE 2025 challenge report PDF could not be parsed (CVF returned 403 to the fetch tool and the direct download was corrupted), so the challenge's exact ranking metrics and baseline scores are not documented here. The OpenRR papers report PSNR, SSIM, LPIPS, DISTS and NIQE, but I did not confirm which were used for ranking.
- RRW author list was not verified beyond first author Zhu (repo `zhuyr97`); check the CVF page before citing.
- Whether the Baidu links are still live was not checked (Baidu requires a client/login).
- No Hugging Face or Kaggle mirror dedicated to SIR2, Real20 or Nature was found; a Papers with Code dataset page was not checked (the site's status in 2026 is uncertain).
- SIR2+ image counts and licence are not stated on its page; the TPAMI PDF could not be fetched (certificate error).
- No working mirror of CDR was found.
- The 100 "wild" SIR2 scenes' camera settings and the exact reason only 55 are commonly used are not documented in sources I could read.

## Key question 2: Which datasets support computing a reflection-severity / location map, and how reliable is that?

### Takeaway
No real dataset found provides human-annotated reflection masks or strength maps; severity must be derived. SIR2 (and SIR2+) give a separately captured R layer, which is the most direct source; for T-only sets (Real20, Nature, RRW, DRR) the options are the residual M minus T or the RRW paper's gradient-domain MaxRF mask, and both are compromised by refraction shift, glass attenuation and global brightness offsets.

### Cited Findings
- SIR2 captures R directly by placing black paper behind the glass, so each triplet has M, T and R — [Wan et al. ICCV 2017 PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- SIR2+ also provides ground truth for both background and reflection, and RID provides reflection-only images — [sir2data.github.io](https://sir2data.github.io/)
- CDR provides M, R and T with T = M minus R computed in raw space, and labels each triplet weak / moderate / strong by the mean intensity ratio of R to T — an existing per-image severity definition — [CDR paper, ar5iv](https://ar5iv.labs.arxiv.org/html/2108.03380)
- Zhang et al.'s real data has no ground-truth reflection layer — [perceptual-reflection-removal README](https://github.com/ceciliavision/perceptual-reflection-removal); the CDR comparison table likewise lists Zhang et al. and Nature as having no reflection image, and Nature as misaligned — [CDR paper, ar5iv](https://ar5iv.labs.arxiv.org/html/2108.03380)
- RRW argues that a plain difference of the pair cannot directly give local reflection locations because of global ambient-light reflection, and proposes the Maximum Reflection Filter: Sobel gradients of M and T, then a binary mask that is 1 where the gradient of M exceeds the gradient of T — [RRW paper](https://arxiv.org/abs/2311.17320)
- RRW also notes that light passing through glass is refracted and partly absorbed, so the glass-free background B differs from the through-glass transmission T; datasets that remove the glass (Zhang, Nature, SIR2) therefore have B, not T, as reference, with misalignment that grows with glass thickness and colour distortion for tinted glass — [RRW paper](https://arxiv.org/abs/2311.17320)
- SIR2's authors observed that estimated and ground-truth backgrounds sometimes differ in overall intensity, motivating mean-subtracting metrics such as NCC — [Wan et al. ICCV 2017 PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- CDR states that a one-pixel shift can noticeably change PSNR and SSIM — [CDR paper, ar5iv](https://ar5iv.labs.arxiv.org/html/2108.03380)
- OpenRR T images are AI-generated and retouched, so M minus T there measures what the tool and retoucher changed — [OpenRR-1k paper](https://arxiv.org/abs/2506.08299)
- A search for 2024-2026 datasets with reflection-mask annotations returned only derived masks (RRW's MaxRF) and unannotated pairs — [RRW paper](https://arxiv.org/abs/2311.17320); [OpenRR-5k paper](https://arxiv.org/abs/2506.05482)

### Inferences
- Reliability ranking for deriving a severity map (my assessment): (1) SIR2 / SIR2+ R layer — real captured reflection, though shot as a separate exposure and in non-linear sRGB, so R is not exactly M minus T; (2) RRW and CDR-style pairs where the glass stays in place — residual is free of refraction shift but still includes global veiling; (3) Real20 / Nature / DRR residuals — contaminated by sub-pixel to multi-pixel shift, which produces false "severity" along every strong edge; (4) OpenRR — not physically meaningful.
- A defensible proxy for RSGAR on T-only sets: low-pass both images (Gaussian blur, a few pixels) before taking a luminance residual, subtract or regress out a global gain/offset, clip negatives, and normalise per image; report it as a "pseudo-severity" map. Complement it with a MaxRF-style gradient mask for location. On SIR2, validate the proxy against the true R layer (e.g. rank correlation) and report that validation, which turns the weakness into a measured quantity.
- CDR's weak/moderate/strong rule (mean R-to-T intensity ratio) can be recomputed on SIR2 to stratify results by severity even without CDR itself.
- Because severity targets are noisy, threshold-free and shift-tolerant scores (rank correlation, AUROC after dilating the mask by a couple of pixels) are safer than pixel-exact IoU or MSE.

### Gaps
- No quantitative study was found of how well M minus T approximates the true reflection layer on real data.
- Whether SIR2's R images are registered to M with the same homography as T is not stated in the paper sections read.
- I did not find a dataset with per-pixel reflection-strength annotation; absence in searches is not proof none exists.

## Key question 3: What preprocessing and protocol do papers use before computing PSNR/SSIM on these sets?

### Takeaway
The mainstream protocol is simple: one pretrained model, evaluated at native resolution on Real20, Nature-20 and the three SIR2 subsets, PSNR and SSIM in RGB, per-set averages; the only routine preprocessing is resizing so height and width are multiples of 32. Alignment is done once by dataset creators (homography via feature matching + RANSAC), not by evaluating papers, and no colour correction is standard.

### Cited Findings
- RRW evaluates a single pretrained model on Real, Nature and SIR2 using PSNR and SSIM computed in RGB colour space; Real and Nature have train and test parts while SIR2 is test-only — [RRW paper](https://arxiv.org/abs/2311.17320)
- IBCLN reports PSNR and SSIM on five real sets: the three SIR2 subsets, Zhang et al. and Nature — [IBCLN paper](https://arxiv.org/abs/1911.06634)
- DSRNet's test loader reads `blended/`, `transmission_layer/` and (for SIR2) `reflection_layer/` folders; the `if_align` option rounds height and width down to multiples of 32 and resizes (not crops) all layers to that size; no other test-time resizing — [DSRNet `data/sirs_dataset.py`](https://raw.githubusercontent.com/mingcv/DSRNet/main/data/sirs_dataset.py)
- ERRNet reports PSNR, SSIM, NCC and LMSE — [ERRNet paper](https://arxiv.org/abs/1904.00637)
- The original SIR2 benchmark used four error metrics: sLMSE, NCC, SSIM and a structure index (SI); NCC was included because intensity offsets exist between estimate and ground truth — [Wan et al. ICCV 2017 PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- SIR2's creators aligned M to T with SURF features and a RANSAC-estimated homography, noting that a global projective transform was adequate despite refraction — [Wan et al. ICCV 2017 PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf); DRR used SIFT + RANSAC likewise — [DAI/DRR paper](https://arxiv.org/html/2503.17347v2)
- Zhang et al. include a trivial baseline that returns the input as the output — [Zhang et al.](https://arxiv.org/abs/1806.05376); OpenRR-1k observes that off-the-shelf methods often score below the unprocessed input — [OpenRR-1k paper](https://arxiv.org/abs/2506.08299)
- DRR's evaluation uses Nature (20), Real (20), SIR2 (500), DRR-S (200), DRR-C (200) with PSNR and SSIM, all methods run with the same scripts — [DAI/DRR paper](https://arxiv.org/html/2503.17347v2)
- OpenRR-5k reports PSNR, SSIM, LPIPS, DISTS and NIQE and ships an `evaluate.py` — [OpenRR-5k paper](https://arxiv.org/abs/2506.05482); [HF OpenRR-5k](https://huggingface.co/datasets/qiuzhangTiTi/OpenRR-5k)

### Inferences
- For RSGAR: evaluate at native resolution (SIR2 and Nature are roughly 540x400 and 598x398, which is cheap on CPU); for Real20 (roughly 1152x930) either run full size or state any downscale explicitly. Do not crop to 256x256 as in the synthetic benchmark without saying so, since numbers would not be comparable to the literature.
- Always report the "input as output" row. On real sets, classical methods frequently fail to beat it, and showing that RSGAR does (or where it does not) is more credible than absolute PSNR.
- Because references carry brightness/shift error, adding NCC (or PSNR after a least-squares gain/offset fit) alongside plain PSNR/SSIM is justified by the SIR2 authors' own reasoning; label any such compensated number clearly as non-standard.
- Published tables differ on SIR2 size (454 vs 500) and on the SSIM implementation (not stated in the READMEs read), so cross-paper comparisons to the second decimal are unsafe; re-running baselines under one script is the fair approach.

### Gaps
- Exact SSIM settings (window, channel handling, data range) used by DSRNet/ERRNet codebases were not read from source.
- Whether any paper applies colour or exposure correction to references before scoring was not found; I found no evidence that it is standard.
- NTIRE 2025's official scoring formula is unverified (report unreadable).

## Key question 4: How could a student capture a small real paired dataset, and what pitfalls do dataset papers report?

### Takeaway
Two capture recipes are documented: "remove the glass" (Zhang, Nature, SIR2, DRR), which is simplest but introduces refraction shift and colour/attenuation differences, and "keep the glass, block the light with black cloth" (RRW for T, CDR/SIR2 for R), which avoids misalignment. For a severity-focused project, a hybrid giving M, T and R per scene is achievable with a phone or DSLR on a tripod, a pane of glass and black cloth.

### Cited Findings
- Remove-the-glass recipe: camera on a tripod, portable glass in front, capture M, remove glass, capture T, same exposure setting for the pair; vary environment, lighting, view angle and aperture (f/2.0 to f/16) — [Zhang et al.](https://arxiv.org/abs/1806.05376)
- Nature varied glass thickness (3 mm, 8 mm), glass-to-camera distance (3 to 15 cm), view angle, exposure value and aperture (f/4.0 to f/16) — [IBCLN paper](https://arxiv.org/abs/1911.06634)
- SIR2 used fully manual mode, objects on a solid platform, and camera triggering from a remote computer to avoid motion; spatial shifts still remained because of glass refraction, worst for thick glass, and were corrected with a SURF + RANSAC homography — [Wan et al. ICCV 2017 PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- SIR2 reflection ground truth: black paper behind the glass — [Wan et al. ICCV 2017 PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- SIR2 found thicker glass (10 mm) gives the largest spatial shift of reflections (ghosting) and F32 gives the sharpest reflections while F11 gives the blurriest — [Wan et al. ICCV 2017 PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wan_Benchmarking_Single-Image_Reflection_ICCV_2017_paper.pdf)
- Keep-the-glass recipe (RRW): cover the camera side with non-transmissive, non-reflective black velvet cloth to block reflected light and capture clean T; remove the cloth to capture M; tripod plus remote shutter; record in video mode and vary the reflected content to get many M per T — [RRW paper](https://arxiv.org/abs/2311.17320)
- Keep-the-glass recipe (CDR): black cloth behind the glass to capture R, remove it to capture M, tripod, manual mode with fixed ISO and exposure, long exposure and low ISO; reflected objects must stay static between M and R; T = M minus R in raw space, negatives clipped; triplets discarded if extra glass is behind the covered glass — [CDR paper, ar5iv](https://ar5iv.labs.arxiv.org/html/2108.03380)
- Pitfalls reported: removing glass invariably induces pixel misalignment through refraction, worse for thick glass, and colour distortion with tinted glass; the removal pipeline cannot be applied to fixed everyday glass (windows, cars) — [RRW paper](https://arxiv.org/abs/2311.17320)
- Pitfalls reported: misaligned pairs make evaluation less accurate and can blur trained models' outputs; SIR2's controlled scenes are flat or small objects under controlled lighting — [CDR paper, ar5iv](https://ar5iv.labs.arxiv.org/html/2108.03380)
- Pitfalls reported: wind and environmental changes cause pixel-level misalignment between shots; manual glass removal can leave residual reflection or colour shift — [OpenRR-5k paper](https://arxiv.org/abs/2506.05482)
- Unaligned capture (hand-held, no tripod) is far easier but only usable for training with alignment-invariant losses, not for pixel metrics — [ERRNet paper](https://arxiv.org/abs/1904.00637)

### Inferences
- Suggested student protocol (assembled from the above; not a published recipe): tripod, 2 s self-timer or remote, a pane of clear 3 to 5 mm glass (a picture-frame pane works) clamped at a fixed angle, black cloth or matte black card. Lock ISO, shutter, aperture, focus and white balance (manual/pro mode or AE/AF lock; shoot RAW/DNG if available). Per scene shoot: (a) T with black cloth on the camera side shading the glass from reflected light, glass in place; (b) M with cloth removed; (c) R with black card directly behind the glass; (d) optionally B with the glass removed, to quantify the refraction shift for the report. Using (a) rather than (d) as reference removes the shift problem.
- Subtraction-based checks (M approximately T + R) only hold in linear intensity; if using JPEG/sRGB, linearise (inverse gamma) first or shoot RAW, following CDR's reasoning.
- Indoor static scenes with constant artificial lighting avoid the two commonest failures: moving content (leaves, people, clouds) and drifting daylight between shots. Take a repeat of the first frame at the end of each scene and discard the scene if the two differ.
- If the glass-removal recipe is used anyway, register M to T with ORB/SIFT + RANSAC homography in OpenCV (CPU-friendly), crop the valid overlap, and report the residual shift; thin glass held perpendicular to the optical axis minimises shift.
- Vary severity deliberately (brighter or dimmer reflected object, wide vs narrow aperture for blurry vs sharp reflections, glass angle) so the set spans weak to strong reflections; 20 to 40 scenes would match the size of Real20 or Nature-20 test splits, which the community already accepts as benchmarks.
- A self-captured set with a real R layer directly yields a measured severity map, which none of the T-only public sets can offer; that would address RSGAR's credibility gap more directly than any downloadable dataset except SIR2.

### Gaps
- No source gives a quantitative magnitude for the refraction shift as a function of glass thickness and angle; it would need to be measured.
- No dataset paper read discusses phone-specific issues (auto HDR, multi-frame fusion, lens switching); the advice to disable them is general photographic practice, not sourced.
- How well the "black cloth on the camera side" T approximates a true reflection-free image when reflections come from large bright areas (sky) is not quantified in the RRW paper sections read.
