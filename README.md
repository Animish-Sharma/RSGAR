# RSGAR — Reflection-Severity-Guided Adaptive Restoration for Single-Image Reflection Removal

**Authors:** Swati Y & Animish Sharma

RSGAR estimates *where* and *how strongly* a photograph taken through glass is
contaminated by reflections — a continuous severity field
$\mathcal{S}(\mathbf{x})\in[0,1]$ built from five physics-informed feature
families — and uses it to modulate restoration strength pixel by pixel: clean
regions are passed through untouched, moderately contaminated regions get veil
removal and mild anisotropic smoothing, and heavily contaminated regions get
strong suppression with structure-tensor edge protection. A spatially varying
ADMM/PCG variational solver (Track 1) and three explicit regime operators
(Track 2) are fused with a 5-level Laplacian pyramid.

Everything is classical DIP / variational optimisation (NumPy, SciPy, OpenCV,
scikit-image); the only learned component is the fusion of the feature maps,
calibrated on synthetic pairs: an interpretable L1-regularised logistic model
with fewer than 100 weights, and — for the full five-family feature set only —
an optional gradient-boosted alternative (scikit-learn
`HistGradientBoostingRegressor`) that is used when source-grouped
cross-validation on the calibration split prefers it
(`severity.fusion_model: auto`).

**Course:** CS7.404 Digital Image Processing, IIIT Hyderabad · Instructor: Prof. Raghvendra GS

### Start here: the notebook

[`notebooks/rsgar_real_photos.ipynb`](notebooks/rsgar_real_photos.ipynb) runs the finished pipeline on real
photographs and goes through every deliverable of our proposal: severity maps and regimes, the uniform baseline
against RSGAR, a check on a photo with no reflection, the comparison of feature families, and the measured results
on real benchmark photos. It is saved with its outputs, so it can be read on GitHub without running anything. The
six photos in `examples/real_photos/` are public domain or CC BY (credits in
[`ATTRIBUTION.md`](examples/real_photos/ATTRIBUTION.md)).

```bash
pip install -e . jupyter          # plus PyTorch for the deep mode, see below
jupyter notebook notebooks/rsgar_real_photos.ipynb
```

### How we used AI

The research design is ours. Our proposal (August 2026) set out the problem, the idea of a per-pixel reflection
severity map that sets the restoration strength, the five kinds of image cues to study, the research questions and
the evaluation plan. We then wrote a detailed specification of the modules, equations and experiments. We used
Claude Code (Anthropic) as an assistant to implement and test that specification, run the experiments, point out
weak points and suggest fixes when we asked, and draft the report and slides. The complete chat history, with every
prompt we wrote, is part of our course submission.

---

## Pipeline

```
I (sRGB) ─► inverse-gamma linearisation, L*a*b*/HSV/opponent, bilateral pre-filter
          ─► 5 feature families ──────────────────────────────────────────────┐
             F1 spatial/ghosting   (windowed power cepstrum, multi-scale opening) │
             F2 edge/structural    (Zhuo–Sim blur scale, gradient kurtosis,     │
                                    structure-tensor coherence breakdown)       │
             F3 local contrast     (dark-channel elevation, RMS/Michelson,      │
                                    gradient entropy)                           │
             F4 frequency          (ST-DCT spectral slope, mid/high ratio,      │
                                    OTF mid-band anomaly)                       │
             F5 colour/luminance   (RGB covariance det., Lab decorrelation,     │
                                    specular saturation depression)             │
          ─► sky/texture gate ─► L1-logistic fusion ─► multi-scale guided filter ─► S(x)
          ─► raised-cosine memberships w_low + w_med + w_high = 1 (τ1 = 0.25, τ2 = 0.60)
          ─► per-channel guided dark-channel veil  R̂_veil(S)
          ─► Low: pass-through │ Medium: veil + anisotropic smoothing │ High: veil + de-echo + gradient sparsity
             + Track 1: spatially varying ADMM/PCG solver
          ─► 5-level Laplacian-pyramid blend ─► T̂ (sRGB)
```

## Repository layout

```
rsgar/
├── configs/default_config.yaml        all hyper-parameters (tuned values marked)
├── configs/ablation_configs.yaml      named ablation presets
├── src/rsgar/
│   ├── physics_synthesis.py           Fresnel + ghosting + defocus synthesis, oracle S_GT, dataset loaders
│   ├── preprocessing.py               IEC 61966-2-1 linearisation, colour spaces, bilateral pre-filter
│   ├── features/                      five feature families (+ calibrated normalisation)
│   ├── severity/                      sky/texture gate, fusion (entropy / L1-logistic / gradient boosting),
│   │                                  guided filter, regimes
│   ├── restoration/                   uniform baseline, Li & Brown (CVPR 2014) baseline, regime operators,
│   │                                  ADMM/PCG solver, pyramid blender
│   ├── evaluation/                    PSNR/SSIM/FSIM/GMSD/EPI/regional metrics, Wilcoxon/t-tests/Holm,
│   │                                  source-level (cluster) tests and cluster bootstrap
│   ├── visualization/dashboard.py     300-DPI publication figures
│   ├── calibration.py                 feature normalisation + supervised fusion fitting
│   ├── tuning.py                      operating-point rule (worst fold + tail share) and simplification
│   ├── pipeline.py                    end-to-end RSGAR class
│   ├── photo.py                       real photos of any size: deep and classical modes, full-size output
│   └── cli.py                         the `rsgar` command
├── scripts/
│   ├── generate_benchmark_data.py     synthetic benchmark + calibration (calibration split only)
│   ├── run_pipeline.py                CLI for single images / folders
│   ├── run_rq_experiments.py          tuning + RQ1–RQ4 experiments (parallel)
│   └── generate_report_assets.py      figures, LaTeX/Markdown tables, EXPERIMENT_REPORT.md
├── notebooks/rsgar_real_photos.ipynb  the project on real photos, deliverable by deliverable
├── examples/real_photos/              six freely licensed real photos for the notebook (+ ATTRIBUTION.md)
├── tests/                             pytest suite
├── data/                              generated benchmark, calibration, real datasets (not versioned)
└── results/                           CSV/JSON results, figures/, tables.tex, EXPERIMENT_REPORT.md;
                                       results/photo_tool/ has the per-photo scores of the rsgar command
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Python ≥ 3.10 (tested with 3.12)
pip install -r requirements.txt
pip install -e .                                        # optional: import rsgar from anywhere
```

## Using RSGAR on your own photos (the `rsgar` command)

```bash
# once: an environment with the exact versions (the saved models are scikit-learn 1.9.1 pickles)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .                                                         # installs the `rsgar` command
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu   # optional: the deep mode

rsgar --check                            # what is installed and which mode will run
rsgar photo.jpg                          # -> rsgar_output/photo_rsgar.png
rsgar photo.jpg -o clean.png             # one photo, named output
rsgar my_photos/ -o cleaned/ --compare   # a whole folder, plus before | after | map pictures
rsgar photo.jpg --reference clean.jpg    # also PSNR / SSIM against a reflection-free photo of the scene
```

`python -m rsgar …` does the same as `rsgar …`. Other options: `--maps` (save the severity map, and in deep
mode the blend weights, as heat maps), `--mode deep|classical|auto`, `--device cpu|cuda`, `--no-gate`, `-q`.
A folder run also writes `report.json` (size, mode, time, gate decision and, with `--reference`, the metrics of
every photo).

**Two modes.** `auto` (the default) picks `deep` when it can run, otherwise `classical`.

| Mode | What it does | Needs |
|---|---|---|
| `deep` | The network of Zhu et al. (2024) removes the reflection, and the frozen 2-D isotonic curve blends its output into the photo pixel by pixel, using RSGAR's severity map and Dong et al.'s (2021) reflection map: `out = I + g(S_rsgar, S_dong)(D − I)`. This is the `iso2d` fused pipeline of the confirmatory run, without the DSRNet-based gate (DSRNet needs more than 4 GB at 512 px, and on openrr_test the gate changed one harmful image out of 100). | PyTorch, plus the released weights in `third_party/zhu2024/ckpt/` and `third_party/dong2021/model/` (not in git for licence reasons: `third_party/SOURCES.md` gives the sources and hashes) |
| `classical` | The frozen RSGAR pipeline, plus the safety gate recalibrated on real photos (`models/safety_gate_rsgar_real_v1.joblib`). When the gate expects harm, the photo is returned unchanged. | only the packages above |

**Any photo size.** Everything was calibrated at 512 px on the longer side, so the photo is restored at that
size (area downscaling, the same rule as the real-photo evaluations). The change the method made is then
upsampled and added to the full-size photo (`X + up(r − x)`), so the output keeps the photo's own size and fine
detail. On the 100 openrr_dev photos (1024 px, development split), upscaling the 512 px result itself cost 2–3
dB against the reference, while adding the upsampled change kept the gain (deep: +1.80 dB at 512 px, +1.72 dB
at full size). EXIF orientation is applied, so phone photos come out upright. 8- and 16-bit PNG, JPEG, TIFF,
BMP and WebP are read.

**Speed and memory.** Deep mode on a laptop CPU takes 11–19 s per photo, whatever the photo's size; most of it
is Dong et al.'s network (three recurrent passes, about 11 s). With a GPU it takes a few seconds. Peak memory
was 1.9 GB for an 8-megapixel photo. Classical mode takes about 4 s per photo.

**Does it work on real photos?** We ran the command on the 95 real benchmark photos that have a
reflection-free reference: SIR2 wild (55), Real20 (20) and Nature (20). Each was scored at its own resolution
against the reference (`rsgar <folder> --reference <folder>`). None of these photos was used to fit anything
in either mode. The numbers are descriptive: they were measured after the design was fixed, not as a
pre-registered test.

| Photos | Mode | Mean PSNR gain over the input | Median | Improved (> 0.1 dB) | Worse by > 1 dB |
|---|---|---:|---:|---:|---:|
| Real20 (20) | deep | +3.12 dB | +2.04 dB | 19 | 0 |
| Nature (20) | deep | +2.99 dB | +2.36 dB | 17 | 0 |
| SIR2 wild (55) | deep | −0.03 dB | +0.05 dB | 22 | 3 |
| all 95 | deep | **+1.27 dB** | +0.24 dB | 58 | 3 |
| all 95 | classical | 0.00 dB | 0.00 dB | 9 | 2 |

The deep mode helps clearly on Real20 and Nature and is roughly neutral on SIR2 wild, whose reflections are
mostly faint. The classical mode is safe (the gate kept 6 photos unchanged) but rarely helps, as in the
confirmatory run.

The deep mode reproduces the evaluated pipeline exactly. On openrr_dev photos, the CPU run matches the stored
GPU outputs to within one 8-bit step, and the fused images agree to about 80 dB PSNR.

## Reproducing every result

```bash
# 1. benchmark (592 images, ~30 s) + calibration: 32 logistic fusion models and the gradient-boosted
#    alternative of the two full five-family models (~10–15 min on 16 cores)
python scripts/generate_benchmark_data.py
# 2. operating-point tuning on the calibration split + RQ1–RQ4 on the test splits
python scripts/run_rq_experiments.py --workers 15
# 3. figures, tables and the automated report
python scripts/generate_report_assets.py
# 4. unit tests
pytest
```

`generate_benchmark_data.py` downloads the public Kodak suite (24 PNGs) as a
source of natural scenes; pass `--no-download` to use only images bundled with
scikit-image / matplotlib and procedural (dead-leaves, smooth-sky) scenes.

Calibration writes `data/calibration/severity_calibration.json` plus one
`severity_calibration.hgb-*.joblib` file per gradient-boosted model, and
installs the JSON **and** the joblib files in `src/rsgar/severity/` (the JSON
refers to them by file name, so they must stay together). The joblib files are
scikit-learn pickles: they load with the scikit-learn version that wrote them,
and if one is missing or unreadable the pipeline warns and uses the logistic
model. Set `severity.hgb.enabled: false` to calibrate logistic models only, and
`severity.fusion_model` to `logistic`, `hgb` or `auto` (default) to choose the
learner at run time.

`generate_report_assets.py --results DIR` builds the report for any results
folder, including folders written before the Li & Brown baseline, the
source-level statistics, the per-fold tuning rule or the gradient-boosted
fusion existed; pieces that a folder does not contain are reported as absent.

### Real-world images

To simply clean photos, use the `rsgar` command (see [Using RSGAR on your own photos](#using-rsgar-on-your-own-photos-the-rsgar-command)).
`scripts/run_pipeline.py` is the research script. It runs the classical pipeline only, keeps the downscaled size
(at most 768 px), and also saves the regime maps and branch outputs.

Put SIR2 (Solid/Postcard/Wild), Real20, Nature, or any folder of photos under
`data/real/`. Paired layouts (`blended/` + `transmission_layer/`) are detected
automatically and evaluated with full-reference metrics; unpaired photos are
processed only.

```bash
python scripts/run_pipeline.py path/to/photo.jpg -o out/ --baseline --branches
python scripts/run_pipeline.py data/real/ -o out/real/ --baseline
```

Outputs per image: `*_rsgar.png`, `*_severity.png` (inferno heat-map),
`*_regimes.png` (low/medium/high memberships), optional `*_uniform.png` and
branch outputs, and `summary.json`.

### Python API

```python
from rsgar import RSGAR
from rsgar.physics_synthesis import read_image

model = RSGAR()                       # loads the packaged calibration
res = model.restore(read_image("photo.png"), keep_branches=True)
res.restored, res.S, res.regimes.w_high, res.branches["variational"]
```

## Experimental protocol (summary)

* **Data:** physically based synthesis — Fresnel reflectance, double-surface
  ghosting $R_0+\rho R_0(\mathbf{x}-\Delta\mathbf{x}(d,\theta))$ (single and
  double-pane glass), spatially varying Gaussian/disk defocus,
  heterogeneous attenuation masks, soft saturation, and low-light sensor noise.
  Source scenes for calibration and testing are disjoint.
* **Oracle severity:** the specified max-normalised
  $\mathcal{S}_{GT}$ (used for PLCC/SROCC) and an absolute variant with a fixed
  constant $\kappa$ (used for RMSE, AUROC and regime IoU, because the
  estimator outputs absolute severity so that clean images map to ≈0).
* **Baselines:** (i) classical uniform Laplacian-fidelity + gradient-sparsity
  restoration at three strengths; (ii) the *same RSGAR operators* driven by a
  constant severity (S ≡ 0.25 … 1), which isolates the effect of
  adaptivity; (iii) RSGAR with the oracle map as an upper bound; (iv) a
  published classical method, Li & Brown's relative-smoothness layer separation
  (CVPR 2014), ported from the authors' released MATLAB code
  (`septRelSmo.m` in li_cvpr14_layer.zip: λ = 50, three β steps, the
  cross-channel gradient threshold and the released normalisation loop).
  `src/rsgar/restoration/baseline_li_brown.py` quotes the code it follows; the
  paper's printed Eq. 7 threshold is reported as a separate row.
* **Operating point:** severity floor × veil DCP power × high-severity
  operator (RSGAR's own, or Li & Brown's layer separation used inside the
  high regime, with its share of the medium regime in {0, 0.5, 1}), chosen on
  the calibration split. The calibration images are split into three folds
  grouped by source photograph; a setting is admissible only if, in every fold,
  the mean low-severity PSNR loss is at most 1 dB **and** at most 10 % of the
  images lose more than 1 dB there. The admissible setting with the highest
  mean PSNR is taken. A second pass then switches off pipeline components
  (variational track, pyramid blending) whenever the simpler pipeline stays
  within 0.05 dB and still meets both limits.
* **Statistics:** paired Wilcoxon signed-rank and t-tests, rank-biserial and
  Cohen's d effect sizes, bootstrap CIs, Holm–Bonferroni correction;
  Mann–Whitney U between RQ4 conditions. Because the test images are crops of
  a small number of source photographs, every paired comparison is also made at
  source level: Wilcoxon signed-rank on the per-source mean differences and a
  cluster bootstrap CI that resamples sources.

See `results/EXPERIMENT_REPORT.md` for all numbers, `results/tables.tex` for
LaTeX tables and `results/figures/` for the figures.

## Results at a glance

From the full run of 2026-11-11 with the code in this repository. The setup:
- **Severity fusion:** gradient-boosted, chosen over L1-logistic on the calibration split.
- **Tuning:** the worst-fold + tail-share rule, which selected severity floor 0.4, veil DCP power 1, RSGAR's native high-severity operator, and no variational track.
- **Li & Brown:** the authors' released settings.
- **RQ4:** 48 images per condition.

`results/EXPERIMENT_REPORT.md` holds every number, test and figure.

Synthetic test split: 120 images at 256×256 px, crops of 18 source photos never
used in calibration.

| Method | PSNR (dB) | SSIM | PSNR low-severity | PSNR high-severity |
|---|---|---|---|---|
| Input (no processing) | 20.39 | 0.8697 | 35.43 | 13.31 |
| Uniform classical (λ_med) | 19.15 | 0.8381 | 26.05 | 14.11 |
| Li & Brown 2014 (authors' released settings) | 18.53 | 0.8220 | 20.09 | 17.68 |
| RSGAR operators, constant S ≡ 0.5 | 20.93 | 0.8711 | 30.99 | 14.60 |
| **RSGAR (estimated severity)** | **21.13** | **0.8735** | 34.73 | 14.30 |
| RSGAR + Li & Brown high-severity operator | 21.03 | 0.8744 | 34.50 | 14.26 |
| RSGAR with oracle severity (upper bound) | 24.71 | 0.8894 | 36.16 | 18.36 |

* **RSGAR vs the input:** +0.75 dB (source-level bootstrap CI [0.41, 1.12] dB,
  source-level Wilcoxon p = 0.075). In clean regions it loses 0.71 dB, which
  is within the 1 dB limit and not significant.
* **RSGAR vs the same operators at constant strength:** +0.20 dB overall, not
  significant (source-level CI [−0.25, 0.71] dB). It is +3.7 dB in clean
  regions (source-level p = 0.015) and −0.3 dB in high-severity regions.
* **RSGAR vs Li & Brown:** +2.6 dB overall and +14.6 dB in clean regions, but
  −3.4 dB in high-severity regions.
* **Li & Brown as RSGAR's high-severity operator** gives no measurable gain
  with the estimated severity map. Even with the oracle map, RSGAR's native
  operator is better there (18.4 vs 17.4 dB).
* **Clean images:** 92 % of reflection-free images come back unchanged (PSNR
  > 42 dB against the input); the worst drops to 30.2 dB.
* **Severity fusion:** gradient boosting halves the clean-pixel false-positive
  rate against L1-logistic fusion (29 % vs 50 %). Per-image PLCC is 0.55 vs
  0.53, which is not significant.
* **RQ4** (8 conditions, 48 images each): RSGAR beats the uniform baseline and
  the input in 8/8 conditions, but the constant-S control in only 1/8. 3 of
  the 4 factor contrasts are significant.
* **Tuning trade-off:** the tail rule made tuning conservative. The previous
  run, tuned without it, reached 21.53 dB overall but lost 1.34 dB in clean
  regions and left only 79 % of clean images unchanged.

## Confirmatory replication (protocol v2, 2026-11-13)

The 120-image result above was exploratory. It had 18 sources, a source-level p of 0.031 (0.062 after Holm), and
33 % power at 0.5 dB. The claims were therefore tested again under a pre-registered protocol, `docs/PROTOCOL_V2.md`,
frozen with SHA-256 hashes of every artefact before the confirmatory data existed. The data were 150 new COCO source
photographs × 5 images (`data/synthetic/confirm`, generated after the freeze) and 100 never-read real pairs
(OpenRR-5k val 201–300). Everything was run once by `scripts/run_confirmatory.sh` and analysed by
`scripts/analyse_replication.py`, with five families each at α = 0.01 and a fixed sequence inside each family.

The exact code that ran is the git tag `protocol-v2-frozen` (commit `772acd0`). After the run we added the `rsgar`
command and removed code comments from `src/rsgar`, so at later commits `python scripts/freeze_protocol.py --check`
reports `src/rsgar` as changed. The frozen scripts and every other frozen file are still byte-identical. Check out
the tag to verify the full freeze. The protocol documents (`docs/`, including `PROTOCOL_V2.md` and the freeze record)
are only in that tag, not in later commits.

Full results: `results/confirmatory/RESULTS.md`. In short:

| Claim | Result |
|---|---|
| Estimated severity beats constant strength | **confirmed**: +0.78 dB masked PSNR over S≡0.5 (p = 4e-16), +1.47 dB over the tuning rule's constant S≡0.25, +1.47 dB full-image over S≡0.75; on real photos +2.25 dB over S≡0.5 (p = 1e-5) |
| No harm (input-fallback gate, conformal risk control) | **confirmed on synthetic data**: certified restored-and-harmful rate ≤ 6.6 % (4.8 % observed), gated output +0.86 dB over the input |
| RSGAR's map as blend weight for a deep network (Zhu et al. 2024) | **confirmed**: +1.34 dB over a constant blend and +1.29 dB over the raw network on all images, 5.6 points less harm; on composites alone −0.49 dB against the raw network |
| Gated deep pipeline | **confirmed**: +4.01 dB over the input on reflection images, certified harm ≤ 6.5 % |
| Certified harm on real photos | **not confirmed**: 16/100 restored and harmful, against a 15 % margin. The test block has lighter reflections than the calibration block, so the conformal guarantee did not transfer |
| *Second look, not confirmatory* (494 SIR2 / Real20 / Nature pairs, seen before) | real gates hold there (3.3 % and 1.4 % restored and harmful, bounds 0.065 and 0.056); RSGAR +0.49 dB over S≡0.5; gated deep pipeline +0.69 dB, against +2.91 dB for the raw network (`results/second_look/RESULTS.md`) |

New pieces:
- `rsgar.safety_gate` (conformal risk control, certificates);
- `rsgar.deep_fusion` (closed-form severity-guided blending);
- `rsgar.balanced_synthesis` (the replication splits);
- `rsgar.real_severity_target` and `models/severity_unet_real_r3.pt` (a real-pair severity target and fine-tuned map);
- the scripts named in the protocol.

## Limitations

* The confirmatory real-photo harm certificate failed (see above). The real-photo gates need calibration data from
  the same distribution as the photographs they protect.

* The main tables are synthetic and in-distribution (generator and features
  designed by the same team). The real paired benchmarks (SIR2, Real20, Nature,
  OpenRR-5k) are used for evaluation, and the classical RSGAR is not better than
  the input on them; its gain on real photographs is over constant strength.
* Local cues cannot always tell a defocused reflection from defocused or hazy
  *transmission* content (bokeh, clouds), so such clean regions are sometimes
  processed.
* The classical uniform baseline is the conventional formulation requested in
  the proposal, not a state-of-the-art deep SIRR network. The one published
  method in the comparison (Li & Brown 2014) is a port of the authors' released
  MATLAB code, checked against a line-by-line transliteration but not run in
  MATLAB. Three released deep networks (DSRNet, Dong et al. 2021, Zhu et al.
  2024) are evaluated and fused with RSGAR's map (`docs/DEEP_BASELINES.md`,
  `docs/DEEP_FUSION.md`); they are not retrained.
* Severity estimation is the bottleneck: with the oracle map the same pipeline
  gains about +4.3 dB over the input, with the estimated map about a quarter of
  that, and only about a third of truly high-severity pixels reach the high
  regime, which also limits what the Li & Brown high-severity operator can add.
* The 120 test images are drawn from only 18 source photos plus procedural
  scenes, so images within the test set are not independent of each other.
  The source-level tests account for this, at the price of low power with 18
  sources.

## References

Li & Brown, *Single image layer separation using relative smoothness*, CVPR 2014 ·
Arvanitopoulos, Achanta & Süsstrunk, *Single image reflection suppression*, CVPR 2017 ·
Shih et al., *Reflection removal using ghosting cues*, CVPR 2015 ·
He, Sun & Tang, *Single image haze removal using dark channel prior*, CVPR 2009/TPAMI 2010 ·
He, Sun & Tang, *Guided image filtering*, TPAMI 2013 ·
Zhuo & Sim, *Defocus map estimation from a single image*, Pattern Recognition 2011 ·
Zhang et al., *FSIM: a feature similarity index for image quality assessment*, TIP 2011 ·
Xue et al., *Gradient magnitude similarity deviation*, TIP 2014 ·
Sattar et al., *Image enhancement based on a nonlinear multiscale method*, TIP 1997 (EPI) ·
Burt & Adelson, *A multiresolution spline with application to image mosaics*, TOG 1983 ·
Lee, Mumford & Huang, *Occlusion models for natural images*, IJCV 2001 (dead leaves) ·
Wan et al., *Benchmarking single-image reflection removal algorithms (SIR²)*, ICCV 2017.
