# Deep reference baselines (plan step 8)

Three released single-image reflection-removal networks, run with their published weights and scored with
the project's own metric code. They are **evaluation-only references**: nothing was trained, fine-tuned or
selected here.

- Script: `scripts/run_deep_baselines.py` (run with `.venv-gpu`, see `docs/GPU_SETUP.md`)
- Tests: `tests/test_deep_baselines.py` (skipped in the torch-free `.venv`)
- Results: `results/deep/`
- Code and weights: `third_party/<method>/` (git-ignored; the record there is `third_party/SOURCES.md`, and
  this file repeats it because that folder is not tracked)

Full run: 2026-11-12, torch 2.11.0+cu128, RTX 3060 Laptop GPU, longer image side at most 512 px.

## 1. Methods and sources

| Key | Method | Repository and commit | Weights | Size (bytes) | Licence |
|---|---|---|---|---:|---|
| `dsrnet` | DSRNet, Hu & Guo, ICCV 2023, via XReflection | https://github.com/hainuo-wang/XReflection @ `38512e1e9854a497122142d012fce01bfaa93b4d` (2026-06-04) | https://checkpoints.mingjia.li/dsr-25.8915.ckpt (README model zoo) | 1,657,092,053 | README says Apache-2.0; no licence file exists at this commit |
| `dong2021` | Dong et al., "Location-aware Single Image Reflection Removal", ICCV 2021 | https://github.com/zdlarr/Location-aware-SIRR @ `a7d25924b67b7dff1fa21a169223a946f34aa2a7` (2020-12-19) | Google Drive file `1TjH5YUBC-cDt09tDXhE5GbeO5FuO7FVZ`, linked from the README | 43,747,294 | none stated |
| `zhu2024` | Zhu et al., "Revisiting Single Image Reflection Removal in the Wild", CVPR 2024 | https://github.com/zhuyr97/Reflection_RemoVal_CVPR2024 @ `a03dac9bcf80656656ceb08693aff5d97ac7aa81` (2024-05-15) | in the repository: `ckpt/RR.pth` (remover), `ckpt/RD.pth` (detector) | 68,890,705 and 43,995,109 | none stated |

SHA-256 of the weight files (recomputed on 2026-11-12 after the full run):

| File | SHA-256 |
|---|---|
| `third_party/dsrnet/weights/dsr-25.8915.ckpt` | `337e23a63fd93fc154330a6bbe21894ebd030fe9b8fa68ea7a6c8173e90f83aa` |
| `third_party/dong2021/model/model.pth` | `fd5b5cc0ed9c3a9ca82911d3bcb799c8e5f750b2084f7a6011791ed502026ab1` |
| `third_party/zhu2024/ckpt/RR.pth` | `364ee855b2466d9f7acfe03c4d2c989914df512633c082101394a2fe8e680903` |
| `third_party/zhu2024/ckpt/RD.pth` | `85627d1ca3b90b506b4c74b1a921375fa83516ebdee7422206b5f3054b83c3a1` |

Total weights used: 1,813,725,161 bytes (1.69 GiB). No substitution was needed: all three preferred methods
were obtained and run.

Other facts:

- **Load mode.** Every weight file loads with `torch.load(..., weights_only=True, map_location="cpu")`
  (DSRNet additionally with `mmap=True`). `weights_only=False` was never used.
- **Extra packages installed into `.venv-gpu`: none.** `uv pip list` is identical to the list recorded when
  the environment was created. The repositories' `requirements.txt` files were not installed.
- **Licences.** Dong et al. and Zhu et al. publish no licence, so default copyright applies: the code and
  weights are used locally for evaluation and must not be redistributed (they are git-ignored). The
  XReflection README declares Apache-2.0 but the linked licence file is missing at this commit.
- **Not loaded.** `third_party/zhu2024/networks/efficientB3/efficientnet-b3-5fb5a3c3.pth` (49,388,949
  bytes, the ImageNet initialisation of the detector backbone) ships with the repository but is not read:
  `RD.pth` holds the whole backbone and is loaded strictly.
- **Untrusted-code handling.** Repositories were shallow-cloned only. No setup, install or shell script from
  them was run. The model files that the adapters import were read first; they contain no network, process
  or file-writing calls at import or inference time. The 33 compiled `.pyc` files that the Zhu repository
  ships were deleted before the first import. No repository source file was modified (`git status` in each
  clone shows no modified file).

### Re-obtaining the files

```bash
cd "<root>"
git clone --depth 1 https://github.com/hainuo-wang/XReflection third_party/dsrnet
mkdir -p third_party/dsrnet/weights
curl -L -o third_party/dsrnet/weights/dsr-25.8915.ckpt https://checkpoints.mingjia.li/dsr-25.8915.ckpt
git clone --depth 1 https://github.com/zdlarr/Location-aware-SIRR third_party/dong2021
mkdir -p third_party/dong2021/model      # then save the Google Drive file as third_party/dong2021/model/model.pth
git clone --depth 1 https://github.com/zhuyr97/Reflection_RemoVal_CVPR2024 third_party/zhu2024
find third_party/zhu2024 -name '*.pyc' -delete
sha256sum third_party/dsrnet/weights/dsr-25.8915.ckpt third_party/dong2021/model/model.pth third_party/zhu2024/ckpt/R?.pth
```

`--depth 1` fetches the current head; compare `git rev-parse HEAD` with the commits above, and the hashes
with the table, before running. These are the commands to reproduce the folders; the original downloads
were made by an earlier session and only their result (commits, sizes, hashes) was re-verified.

## 2. How each network is run

All adapters take a float RGB image in `[0,1]` and return the transmission in `[0,1]` plus maps in `[0,1]`.
Images whose sides are not multiples of the network's stride are reflect-padded at the bottom and right and
the outputs are cropped back. Nothing is resized beyond the loader's `--max-side`, so outputs are
pixel-aligned with the project's other evaluations.

| Key | Code used | Inference path | Pad multiple | Precision | Parameters |
|---|---|---|---:|---|---:|
| `input` | none | mixture returned unchanged, through the same pad, tensor, crop and scoring path | 32 | fp32 | 0 |
| `dsrnet` | `xreflection/archs/dsrnet_arch.py`, `archs/dsrnet/lrm.py`, `utils/registry.py` | as `DSRNetModel.testing`: `t, r, rr = net_g(x, vgg(x))`, RGB in `[0,1]`, no normalisation | 32 | fp16 | 135.4 M |
| `dong2021` | `location_aware_sirr_model.py` (class `LRM`) | as `LocationAwareSIRR.forward`: three iterations from `T_0 = I`, zero LSTM state, output clamped | 8 | fp32 | 10.9 M |
| `zhu2024` | `networks/NAFNet_arch.py`, `networks/network_RefDet.py`, bundled `efficientnet_pytorch` | as `testing.test`: `sparse = net_Det(x)`, `out = net(x, sparse)`, arguments of `command.txt` | 32 | fp32 | 28.0 M |

Deviations from the released code, all recorded in the adapter docstrings:

- **DSRNet, package imports.** The package `__init__` files are not executed, because they import
  Lightning and other training dependencies. The VGG-19 feature extractor is rebuilt from torchvision with
  `weights=None` and filled from the `vgg.*` tensors of the checkpoint, so no ImageNet file is downloaded.
- **DSRNet, residue module skipped.** `net_g.lrm` is replaced by a no-op after the strict weight load. Its
  output `rr` is the last value computed in `DSRNet.forward`, feeds neither `t` nor `r`, and is used only by
  the training loss. Its full-resolution 512-channel blocks are the memory peak of the network: with the
  module in place the fp16 pass at 512 px peaks at 2269 MB, right at the 2.5 GB cap, and an early smoke run
  lost one Real20 image to an out-of-memory error. Without it the peak is 1544 MB.
- **DSRNet, fp16.** Weights are kept in half precision and the forward pass runs under `torch.autocast`. In
  fp32 the network exceeds the 2.5 GB cap at 512 px. Because of that, an fp32 rerun is not possible for this
  method; a non-finite fp16 output would be recorded as a failed image (none occurred).
- **Dong and Zhu, padding instead of resizing.** The released loaders resize to multiples of 8 and 16; here
  the image is reflect-padded instead, to keep pixel alignment.
- **Zhu, backbone initialisation.** `use_pretrained=False`, see "Not loaded" above.

### fp16 against fp32

`results/deep/precision_check.json`, 4 images of the synthetic **calibration** split at 256 px and enlarged
to 512 px, outputs compared with each other (no ground truth involved):

| Method | Compared | Minimum PSNR(fp16, fp32) | Maximum abs. difference | Peak VRAM fp32 / fp16 (MB) | Used in the run |
|---|---:|---:|---:|---:|---|
| dsrnet | 4 (256 px only; fp32 ran out of memory at 512 px on all 4) | 69.2 dB | 0.0020 | 1089 (256 px) / 2269 | fp16 |
| dong2021 | 8 | 53.7 dB | 0.0427 | 900 / 707 | fp32 |
| zhu2024 | 8 | 56.1 dB | 0.0068 | 425 / 454 | fp32 |

The two small networks run in fp32, the published computation, because fp16 saves no meaningful memory for
them. For DSRNet the fp16 output could be compared with fp32 only at 256 px; at 512 px it is checked for
finiteness only. The check ran with the residue module in place and fp32 weights under autocast, which is
why its fp16 peak (2269 MB) is higher than in the evaluation run (1544 MB allocated).

### Map rules

Fixed before any test image was scored. "Primary" maps are saved under `maps/<method>/`.

| Map | Rule |
|---|---|
| `dsrnet` (kind `reflection`, primary) | channel maximum of the absolute predicted reflection residual, `clip(max_c abs(R_c), 0, 1)` |
| `dong2021` (kind `confidence`, primary) | `1 - c_map` of the last of the three iterations |
| `dong2021_reflection` (kind `reflection`, secondary) | `clip(max_c R_c, 0, 1)` of the predicted reflection image |
| `zhu2024` (kind `location`, primary) | `clip(sparse_out, 0, 1)` of the detector, exactly what the released `testing.py` saves |

No map is rescaled; each keeps the network's absolute scale.

**Polarity of the Dong map.** In the released code `c_map` multiplies features as `(1 - c_map) * lap` under
the comment "suppress transmission features", so `c_map` is high where the transmission dominates and
`1 - c_map` is the reflection confidence. This was checked on 24 evenly spaced images of the
**calibration** split (18 with a reflection), not on test data: `1 - c_map` against the legacy oracle gives
mean PLCC +0.445 (positive in 16 of 18 images), mean SROCC +0.401, mean AUROC_high 0.788. The same probe
shows a limit of this map: its mean is 0.390 on the reflection images and 0.433 on the 6 clean images, so
it does not indicate whether an image has a reflection at all.

## 3. Usage

```bash
cd "<root>"
.venv-gpu/bin/python scripts/run_deep_baselines.py --limit 2 --out-dir /some/scratch/dir   # smoke run, about 70 s
.venv-gpu/bin/python scripts/run_deep_baselines.py                                         # everything
.venv-gpu/bin/python scripts/run_deep_baselines.py --methods dsrnet --datasets sir2        # one part
.venv-gpu/bin/python scripts/run_deep_baselines.py --assemble-only                         # rebuild summary files
.venv-gpu/bin/python scripts/run_deep_baselines.py --precision-check 4                     # fp16 against fp32
.venv-gpu/bin/python -m pytest tests/test_deep_baselines.py -q                             # 18 tests, no weights needed
```

| Option | Default | Meaning |
|---|---|---|
| `--methods` | `input` plus every method whose files exist | any of `input`, `dsrnet`, `dong2021`, `zhu2024` |
| `--datasets` | all four | any of `sir2`, `real20`, `nature`, `synthetic` |
| `--limit N` | 0 (all) | first N images per subset |
| `--max-side` | 512 | longer side of real photographs, as `scripts/run_real_eval.py`; 0 = native |
| `--out-dir` | `results/deep` | output folder |
| `--device` | `auto` | `auto`, `cuda`, `cuda:0` or `cpu` |
| `--no-save-maps` | off | do not write the map PNGs |
| `--save-outputs` | off | also write the restored images |
| `--precision` | `auto` | `auto` (per-method default), `fp16`, `fp32` |
| `--min-free-mb` | 2000 | wait in 60 s steps while `MemAvailable` is lower, before every model load and dataset |
| `--vram-cap-mb` | 2500 | cap of the process's CUDA memory |

Each (method, dataset) pair writes `parts/<method>__<dataset>.json`; the CSV, JSON and Markdown summaries
are rebuilt from all parts after every run, so methods can be run as separate processes. The script uses at
most 4 CPU threads and no DataLoader workers.

### Commands of the full run

Reconstructed from `results/deep/logs/chain.log` and the per-method logs (07:59 to 09:10, one process per
method, all four datasets each):

```bash
.venv-gpu/bin/python scripts/run_deep_baselines.py --methods input     > results/deep/logs/run_input.log
.venv-gpu/bin/python scripts/run_deep_baselines.py --methods zhu2024   > results/deep/logs/run_zhu2024.log
.venv-gpu/bin/python scripts/run_deep_baselines.py --methods dsrnet    > results/deep/logs/run_dsrnet.log
.venv-gpu/bin/python scripts/run_deep_baselines.py --methods dong2021  > results/deep/logs/run_dong2021.log
.venv-gpu/bin/python scripts/run_deep_baselines.py --precision-check 4 > results/deep/logs/precision_check.log
```

The script's SHA-256 at the start of that run (`logs/script_sha256.txt`) equals the current file.

## 4. Evaluation protocol

- **Real photographs** through `rsgar.real_data` (`list_pairs`, `load_pair(entry, 512)`): SIR2 454 images
  (objects 200, postcard 199, wild 55), Real20 20, Nature 20. Metrics are a copy of
  `run_real_eval.score`: `PSNR`, `SSIM`, `PSNR_masked`, `SSIM_masked` (inside the mask
  `|I - T| > 5/255`, `rsgar.evaluation.metrics.reflection_mask`), `SI`, `NCC`, `LMSE`, `PSNR_outside`,
  `SSIM_outside`.
- **Synthetic test split** `data/synthetic/test` (120 images, 256 x 256): the same nine values, plus
  `full_reference_metrics` and `regional_metrics(out, T, regime_masks(severity), I)`. The strata are
  computed twice: from the stored legacy oracle `severity_abs` (columns `PSNR_low` ...) and from
  `pair_severity_target(I, T)` (columns with the suffix `_pair`). These are the two cases of
  `run_rq_experiments.severity_reference`.
- **Maps on the synthetic test split**: `severity_metrics(map, s_rel, s_abs)` for both oracles
  (`legacy`: stored `severity_rel` / `severity_abs`; `pair`: `pair_severity_target` for both).
- **Maps on SIR2** (all 454 images have a captured reflection layer): PLCC and Spearman against
  `G_4 * ||R||_2 / sqrt(3)` on a stride-2 pixel grid, with sigma 2 and 8 as sensitivity columns. The two
  functions are copied from `scripts/validate_severity_target.py`.

### Output files in `results/deep/`

| File | Content |
|---|---|
| `real_per_image.csv` | 1,976 rows: 4 methods x 494 photographs |
| `synthetic_per_image.csv` | 480 rows: 4 methods x 120 images |
| `map_metrics_synthetic.csv` | 960 rows: 4 maps x 2 oracles x 120 images |
| `map_metrics_sir2.csv` | 1,816 rows: 4 maps x 454 images |
| `summary.json` | per method and group: mean, median and n of every metric, paired delta against `input`, runtime, precision counts, peak VRAM, torch version, device, max side, image counts, failures |
| `summary.md` | the same as tables, masked PSNR first |
| `precision_check.json` | fp16 against fp32 |
| `maps/<map>/<subset>/<image>.png` | 8-bit single-channel maps, 2,456 files (4 maps x 614 images) |
| `parts/`, `logs/` | per-part JSON files and run logs |

Column names:

- `real_per_image.csv`: `method, dataset, subset, image_id, collection, image, scene, PSNR, SSIM,
  PSNR_masked, SSIM_masked, SI, NCC, LMSE, PSNR_outside, SSIM_outside, H, W, native_H, native_W, scale,
  has_reflection, mask_pixels, mask_fraction, runtime_s, precision, status, error`
- `synthetic_per_image.csv`: `method, dataset, subset, image_id, image, source, clean, PSNR_masked,
  SSIM_masked, PSNR, SSIM, GMSD, EPI, FSIM, FSIMc, RSR, SI, NCC, LMSE, PSNR_outside, SSIM_outside`, then
  `{PSNR,SSIM,EPI,NCC,RSR}_{low,med,high}` (15 columns, legacy strata), the same 15 with the suffix `_pair`,
  then `H, W, mask_pixels, mask_fraction, frac_low, frac_med, frac_high, frac_low_pair, frac_med_pair,
  frac_high_pair, runtime_s, precision, status, error`
- `map_metrics_synthetic.csv`: `method, dataset, subset, image_id, map_kind, primary, oracle, source, clean,
  PLCC, SROCC, RMSE, AUROC_high, IoU_low, IoU_med, IoU_high, mIoU, FP_clean, map_mean, oracle_abs_mean,
  plcc_reflection, spearman_reflection`
- `map_metrics_sir2.csv`: `method, dataset, subset, image_id, map_kind, primary, collection, scene, plcc,
  spearman, plcc_sigma2, spearman_sigma2, plcc_sigma8, spearman_sigma8, map_mean, reflection_mean, H, W,
  blur_sigma, stride`

Notes for joining with other result files:

- The pseudo-method is named `input` here and `Input` in `results/real/*.csv` and `results/rq2_per_image.csv`.
- `image_id` equals `image`. `subset` is `sir2_objects`, `sir2_postcard`, `sir2_wild`, `real20`, `nature`
  or `synthetic_test`; `dataset` is `sir2`, `real20`, `nature` or `synthetic`.
- `results/rq2_per_image.csv` as written by the running pair-target experiment uses the pair strata in its
  unsuffixed `PSNR_low` ... columns; they correspond to the `_pair` columns here.
- An empty cell is an undefined value (for example an empty stratum).

### Consistency checks done

- The `input` rows equal the `Input` rows of `results/real/*.csv` on all 25 photographs present there
  (5 per subset): maximum absolute difference 0.0 for all nine metrics, `mask_pixels`, `H` and `W`.
- The `input` rows of the synthetic split equal the `Input` rows of `results/rq2_per_image.csv` on all 120
  images: difference 0.0 for `PSNR_masked`, `SSIM_masked`, `PSNR`, `SSIM`, `GMSD`, `EPI`, `FSIM`, `FSIMc`,
  `RSR`, and 0.0 between its 15 regional columns and the `_pair` columns here.
- A fresh `--limit 2` run (40 real rows, 8 synthetic rows, 40 map rows) reproduces the corresponding rows
  of the full run with difference 0.0 for every method.

## 5. Results

Means over images; `d` = mean paired difference to the unchanged input on the same images. All 614 images
were evaluated for every method: no failed image, no fp32 fallback, no out-of-memory retry.

### Restoration

| Dataset (n) | Method | PSNR_masked | d PSNR_masked | PSNR | d PSNR | SSIM | d SSIM | PSNR_outside |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SIR2 (454) | input | 22.10 | | 22.80 | | 0.8961 | | 39.24 |
| | dsrnet | 25.42 | +3.31 | 25.86 | +3.06 | 0.9294 | +0.0333 | 33.18 |
| | dong2021 | 23.45 | +1.35 | 23.90 | +1.10 | 0.9058 | +0.0097 | 29.79 |
| | zhu2024 | 25.20 | +3.10 | 25.55 | +2.75 | 0.9198 | +0.0237 | 31.36 |
| SIR2 objects (200) | input | 23.21 | | 23.70 | | 0.8948 | | 39.10 |
| | dsrnet | 26.65 | +3.45 | 27.00 | +3.30 | 0.9349 | +0.0401 | 35.02 |
| | dong2021 | 23.84 | +0.63 | 24.21 | +0.51 | 0.9123 | +0.0175 | 31.75 |
| | zhu2024 | 26.57 | +3.37 | 26.83 | +3.13 | 0.9357 | +0.0409 | 32.97 |
| SIR2 postcard (199) | input | 20.46 | | 20.99 | | 0.8951 | | 39.31 |
| | dsrnet | 24.16 | +3.70 | 24.55 | +3.56 | 0.9264 | +0.0313 | 31.61 |
| | dong2021 | 22.85 | +2.39 | 23.14 | +2.15 | 0.8989 | +0.0037 | 26.82 |
| | zhu2024 | 23.74 | +3.28 | 23.99 | +3.00 | 0.9050 | +0.0099 | 29.30 |
| SIR2 wild (55) | input | 24.04 | | 26.08 | | 0.9045 | | 39.51 |
| | dsrnet | 25.48 | +1.43 | 26.46 | +0.38 | 0.9201 | +0.0156 | 32.14 |
| | dong2021 | 24.22 | +0.18 | 25.51 | **-0.57** | 0.9070 | +0.0025 | 33.37 |
| | zhu2024 | 25.52 | +1.48 | 26.52 | +0.44 | 0.9159 | +0.0114 | 32.94 |
| Real20 (20) | input | 18.35 | | 19.00 | | 0.7598 | | 40.16 |
| | dsrnet | 23.70 | +5.34 | 24.08 | +5.08 | 0.8371 | +0.0773 | 29.46 |
| | dong2021 | 24.36 | +6.01 | 24.77 | +5.77 | 0.8560 | +0.0963 | 30.42 |
| | zhu2024 | 22.89 | +4.53 | 23.00 | +3.99 | 0.8189 | +0.0592 | 30.64 |
| Nature (20) | input | 19.94 | | 20.66 | | 0.8112 | | 39.92 |
| | dsrnet | 24.93 | +4.99 | 25.47 | +4.81 | 0.8656 | +0.0544 | 30.95 |
| | dong2021 | 23.31 | +3.37 | 23.96 | +3.30 | 0.8534 | +0.0422 | 33.67 |
| | zhu2024 | 25.71 | +5.77 | 26.25 | +5.58 | 0.8680 | +0.0568 | 32.61 |
| All real (494) | input | 21.86 | | 22.56 | | 0.8872 | | 39.30 |
| | dsrnet | 25.33 | +3.46 | 25.77 | +3.21 | 0.9231 | +0.0359 | 32.94 |
| | dong2021 | 23.48 | +1.62 | 23.94 | +1.38 | 0.9016 | +0.0145 | 29.97 |
| | zhu2024 | 25.13 | +3.27 | 25.47 | +2.91 | 0.9137 | +0.0265 | 31.38 |
| Synthetic test (120) | input | 17.65 | | 20.39 | | 0.8697 | | 42.85 |
| | dsrnet | 22.68 | +5.03 | 24.60 | +4.21 | 0.9091 | +0.0393 | 34.40 |
| | dong2021 | 23.13 | +5.49 | 24.78 | +4.39 | 0.9021 | +0.0324 | 32.04 |
| | zhu2024 | 22.71 | +5.06 | 24.60 | +4.21 | 0.9037 | +0.0340 | 35.03 |

Synthetic test split by severity stratum (mean PSNR in dB):

| Method | low (legacy) | med (legacy) | high (legacy) | low (pair) | med (pair) | high (pair) |
|---|---:|---:|---:|---:|---:|---:|
| input | 35.43 | 22.84 | 13.31 | 31.96 | 20.66 | 12.77 |
| dsrnet | 32.86 | 27.01 | 19.31 | 31.62 | 25.56 | 18.89 |
| dong2021 | 30.94 | 25.78 | 20.40 | 29.99 | 24.72 | 20.27 |
| zhu2024 | 32.87 | 26.33 | 19.53 | 31.35 | 24.86 | 19.40 |

Where the networks are worse than doing nothing:

- **Outside the reflection mask** every network lowers PSNR by 4 to 12 dB on every dataset
  (`PSNR_outside` 39 to 43 dB for the input, 27 to 35 dB for the networks). They change pixels that were
  already correct.
- **Low-severity stratum** of the synthetic split: all three are below the input (legacy strata: 35.43 dB
  for the input against 32.86, 30.94 and 32.87 dB).
- **SIR2 wild**: Dong et al. lowers the full-image PSNR by 0.57 dB on average, and DSRNet and Zhu et al.
  gain only about 0.4 dB.
- **LMSE on SIR2 postcard**: Dong et al. is worse than the input (0.0070 against 0.0060).
- **Per image**, number of images with a lower full-image PSNR than the input:

| Method | SIR2 objects | SIR2 postcard | SIR2 wild | Real20 | Nature | All real | Synthetic test |
|---|---:|---:|---:|---:|---:|---:|---:|
| dsrnet | 10 / 200 | 4 / 199 | 25 / 55 | 2 / 20 | 3 / 20 | 44 / 494 | 4 / 120 |
| dong2021 | 84 / 200 | 24 / 199 | 30 / 55 | 1 / 20 | 5 / 20 | 144 / 494 | 28 / 120 |
| zhu2024 | 14 / 200 | 14 / 199 | 22 / 55 | 1 / 20 | 1 / 20 | 52 / 494 | 8 / 120 |

  For masked PSNR the counts over all real photographs are 25 (dsrnet), 134 (dong2021) and 38 (zhu2024) of
  494.

### Map quality

Synthetic test split, `severity_metrics` against the oracle severity, means over 120 images:

| Map | Oracle | PLCC | SROCC | AUROC_high | Map mean |
|---|---|---:|---:|---:|---:|
| dsrnet (abs. reflection) | legacy | +0.392 | +0.536 | 0.850 | 0.052 |
| dsrnet (abs. reflection) | pair | +0.385 | +0.547 | 0.856 | 0.052 |
| dong2021 (confidence, `1 - c_map`) | legacy | +0.475 | +0.449 | 0.793 | 0.384 |
| dong2021 (confidence, `1 - c_map`) | pair | +0.474 | +0.451 | 0.796 | 0.384 |
| dong2021_reflection | legacy | +0.679 | +0.589 | 0.891 | 0.242 |
| dong2021_reflection | pair | +0.642 | +0.591 | 0.896 | 0.242 |
| zhu2024 (location) | legacy | +0.235 | +0.117 | 0.601 | 0.067 |
| zhu2024 (location) | pair | +0.237 | +0.122 | 0.613 | 0.067 |

RMSE, IoU and FP_clean are in the CSV and `summary.md` but compare an uncalibrated network output with an
absolute severity, so they say little.

SIR2, per-image correlation with the blurred captured reflection `G_4 * ||R||_2 / sqrt(3)`:

| Map | Images | PLCC mean | PLCC median | Spearman mean | Spearman median | PLCC mean at sigma 2 / 8 |
|---|---:|---:|---:|---:|---:|---:|
| dsrnet (abs. reflection) | 454 | +0.285 | +0.270 | +0.319 | +0.334 | +0.294 / +0.269 |
| dong2021 (confidence) | 454 | +0.202 | +0.183 | +0.162 | +0.145 | +0.215 / +0.183 |
| dong2021_reflection | 454 | +0.460 | +0.482 | +0.431 | +0.457 | +0.470 / +0.443 |
| zhu2024 (location) | 454 | +0.013 | -0.014 | -0.013 | -0.051 | +0.013 / +0.012 |

Per collection (PLCC mean): dsrnet 0.324 / 0.257 / 0.240, dong2021 confidence 0.164 / 0.276 / 0.075,
dong2021_reflection 0.433 / 0.525 / 0.322, zhu2024 0.076 / -0.084 / 0.131 for objects / postcard / wild.

Reading:

- The best severity-like signal of the three networks is the reflection **image** predicted by Dong et al.
  (AUROC_high 0.89 on the synthetic split, PLCC 0.46 on SIR2), not its confidence map.
- The location map of Zhu et al. is essentially uncorrelated with the blurred reflection magnitude on SIR2
  and only weakly related to the oracle on the synthetic split. It is a sparse map of the strongest
  reflection spots (mean value 0.03 to 0.09), which is a different quantity from a dense severity.
- All three networks are applied here outside their training distribution on the synthetic split and at a
  reduced resolution on the real sets, so these are properties of the released models under this protocol,
  not of the methods in general.

### Resources

| Method | Runtime per real image (s, mean) | Runtime per synthetic image (s, mean) | Peak VRAM allocated / reserved (MB) |
|---|---:|---:|---:|
| input | 0.004 | 0.003 | 8 / 24 |
| dsrnet | 3.01 | 0.62 | 1544 / 2228 |
| dong2021 | 1.95 | 0.27 | 888 / 1466 |
| zhu2024 | 1.02 | 0.43 | 415 / 768 |

The GPU was shared with a training job during the full run, so these runtimes are upper bounds. In a later
`--limit 2` smoke run without that job the means over the 6 SIR2 images were 1.10 s (dsrnet), 0.49 s
(dong2021) and 0.16 s (zhu2024), first-size warm-up included. Runtime covers padding, transfer, the network
and transfer back, not metric computation.

## 6. Caveats for interpreting the numbers

- **The DSRNet checkpoint is XReflection's retrained model, and it was selected on these benchmarks.** It
  is not the original authors' weight file: the XReflection README says its model zoo was retrained with
  its own training pipeline. That training configuration (`options/train_dsrnet.yml`) validates on Real20,
  the three SIR2 collections and Nature and keeps the checkpoints with the best average validation PSNR;
  the README lists 25.8915 dB for this file, the number in its name. Its results on exactly these sets are
  therefore optimistic. No selection of any kind was done here.
- **Training data was not audited.** DSRNet's configuration trains on the "real" and "nature" training
  folders and on VOC-based synthetic pairs. The training data of the other two models is described in their
  papers and could not be checked from the repositories, so overlap between any model's training images and
  these test sets cannot be ruled out from here.
- **Resolution.** Real photographs are area-downscaled to a longer side of 512 px, as in
  `scripts/run_real_eval.py`. Published numbers for these methods use other resolutions and other SSIM
  implementations, so they are not directly comparable. As a plausibility check only: DSRNet's mean PSNR
  here is 25.77 dB over the 494 real images (25.51 dB as the mean of the five subset means), against the
  25.89 dB in its checkpoint name.
- **Synthetic split.** The project's synthetic images come from its own physics-based generator; none of
  the networks was trained on it.
- **Small sets.** Real20 and Nature have 20 images each; differences of a few tenths of a dB between
  methods there are not meaningful.
