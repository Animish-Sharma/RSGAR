# GPU environment (.venv-gpu)

This is a separate uv virtual environment for GPU work; the project venv `.venv` was not modified.

## Hardware

```
name, driver_version, memory.total [MiB], memory.used [MiB]
NVIDIA GeForce RTX 3060 Laptop GPU, 595.99.02, 6144 MiB, 1353 MiB
```

## Setup commands

```bash
ROOT="/home/xeclipse/extra-2/Sem 5/DIP/Project/rsgar"
SCRATCH="/tmp/claude-1000/-home-xeclipse-extra-2-Sem-5-DIP-Project/f552bea5-f120-4640-855c-04b6f33ce00a/scratchpad/gpu"

# Step 1: recreate the venv
mkdir -p "$SCRATCH"
rm -rf "$ROOT/.venv-gpu"
uv venv --python 3.12 "$ROOT/.venv-gpu"

# Step 2 (read-only): versions in the project venv
uv pip list --python "$ROOT/.venv/bin/python" | grep -i -E '^(numpy|scipy|scikit-image|scikit-learn|opencv-python-headless|pyyaml|joblib|tqdm|matplotlib) '
#   joblib 1.6.0, matplotlib 3.11.2, numpy 2.5.4, opencv-python-headless 5.0.0.93,
#   pyyaml 6.0.3, scikit-image 0.26.0, scikit-learn 1.9.1, scipy 1.18.1, tqdm 4.70.1

# Step 3: CUDA PyTorch (cu128 index worked; cu126 fallback not needed)
uv pip install --python "$ROOT/.venv-gpu/bin/python" torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Step 4: other packages, pinned to project venv versions (pinned install succeeded; no unpinned fallback)
uv pip install --python "$ROOT/.venv-gpu/bin/python" numpy==2.5.4 scipy==1.18.1 scikit-image==0.26.0 scikit-learn==1.9.1 opencv-python-headless==5.0.0.93 pyyaml==6.0.3 joblib==1.6.0 tqdm==4.70.1 matplotlib==3.11.2 pytest

# Step 5: directories
mkdir -p "$ROOT/models" "$ROOT/third_party" "$ROOT/docs"

# Step 6: .gitignore (append missing lines only)
[ -n "$(tail -c1 "$ROOT/.gitignore")" ] && echo >> "$ROOT/.gitignore"
for p in '.venv-gpu/' 'third_party/' 'models/*.pt'; do grep -qxF -- "$p" "$ROOT/.gitignore" || printf '%s\n' "$p" >> "$ROOT/.gitignore"; done
```

## Installed versions

```
$ uv --version
uv 0.12.2 (x86_64-unknown-linux-gnu)

$ uv pip list --python "$ROOT/.venv-gpu/bin/python"
Using Python 3.12.13 environment at: .venv-gpu
Package                  Version
------------------------ ------------
cloudpickle              3.1.2
contourpy                1.4.0
cuda-bindings            12.9.7
cuda-pathfinder          1.6.0
cuda-toolkit             12.8.1
cycler                   0.12.1
filelock                 4.2.4
fonttools                4.68.0
fsspec                   2026.9.0
imageio                  2.38.1
iniconfig                2.3.1
jinja2                   3.1.6
joblib                   1.6.0
kiwisolver               1.5.1
lazy-loader              0.6
markupsafe               3.0.3
matplotlib               3.11.2
mpmath                   1.3.0
narwhals                 2.28.0
networkx                 3.7
numpy                    2.5.4
nvidia-cublas-cu12       12.8.4.1
nvidia-cuda-cupti-cu12   12.8.90
nvidia-cuda-nvrtc-cu12   12.8.93
nvidia-cuda-runtime-cu12 12.8.90
nvidia-cudnn-cu12        9.19.0.56
nvidia-cufft-cu12        11.3.3.83
nvidia-cufile-cu12       1.13.1.3
nvidia-curand-cu12       10.3.9.90
nvidia-cusolver-cu12     11.7.3.90
nvidia-cusparse-cu12     12.5.8.93
nvidia-cusparselt-cu12   0.7.1
nvidia-nccl-cu12         2.28.9
nvidia-nvjitlink-cu12    12.8.93
nvidia-nvshmem-cu12      3.4.5
nvidia-nvtx-cu12         12.8.90
opencv-python-headless   5.0.0.93
packaging                26.3
pillow                   13.0.0
pluggy                   1.7.0
pygments                 2.21.0
pyparsing                3.3.3
pytest                   9.2.0
python-dateutil          4.0.0
pyyaml                   6.0.3
scikit-image             0.26.0
scikit-learn             1.9.1
scipy                    1.18.1
setuptools               78.1.0
sympy                    1.14.0
threadpoolctl            3.8.0
tifffile                 2026.11.8
torch                    2.11.0+cu128
torchvision              0.26.0+cu128
tqdm                     4.70.1
triton                   3.6.0
typing-extensions        4.16.0
tzdata                   2026.6
```

## Verification

Command:

```bash
"$ROOT/.venv-gpu/bin/python" "$ROOT/scripts/check_gpu_env.py"
```

Output (verbatim):

```
python 3.12.13
torch 2.11.0+cu128 torchvision 0.26.0+cu128 cuda_build 12.8
cuda_available True
device NVIDIA GeForce RTX 3060 Laptop GPU
vram_free_mb 4313 vram_total_mb 5780
fp16_matmul_2048_x50_seconds 0.0424
fp16_conv3x3_32ch_4x256x256_x50_seconds 0.0381
peak_vram_allocated_mb 104
import_rsgar_ok /home/xeclipse/extra-2/Sem 5/DIP/Project/rsgar/src/rsgar/__init__.py
```

## Notes

- `.venv-gpu/`, `third_party/` and `models/*.pt` are git-ignored (verified with `git check-ignore`).
- Fallbacks: none used. The cu128 index succeeded (cu126 not tried), and the pinned install succeeded (no unpinned rerun).

## XGBoost backend for recalibration (main `.venv`)

Fitting the boosted severity fusion took 7,220 s of the 2 h 02 min v4 recalibration (CPU, scikit-learn).  The
optional backend `severity.hgb.backend: xgboost` fits the same models with XGBoost `hist` trees on the GPU
(`rsgar.severity.fusion.XGBoostTrees`; parameter mapping in its docstring).

```bash
uv pip install --python .venv/bin/python --no-deps "xgboost==3.4.1"   # CUDA build; NCCL is only needed for multi-GPU
```

`--no-deps` skips the ~200 MB `nvidia-nccl-cu13` wheel, which XGBoost 3.4 loads with dlopen only for
multi-GPU training (`build_info()`: `USE_DLOPEN_NCCL: True`).  numpy and scipy are already in the venv.

Enable it in the calibration config:

```yaml
severity:
  hgb:
    backend: xgboost
    device: cuda      # or cpu
    n_jobs: 4         # CPU threads for histogram building and CPU prediction
```

Measured on this machine (400 000 rows x 60 columns, 400 rounds, 15 leaves): training 2.4 s on the GPU,
6.9 s with XGBoost on the CPU, 9.7 s with scikit-learn; prediction of a 256 x 256 map 0.06 s (GPU) against
0.23 s (scikit-learn).

- **Default unchanged:** without the key, nothing changes: scikit-learn, and the shipped calibration loads and
  predicts exactly as before.
- **Recorded in the calibration:** the backend, device and XGBoost version are stored in each boosted model's
  record (`boost_backend`).
- **No GPU needed to load:** saved models predict on the CPU (`SeverityCalibration.to_json`).  The experiments
  therefore run with any number of workers and on machines without a GPU, but loading needs `xgboost`.
- **Not interchangeable:** models are close to scikit-learn's but not identical (binning and the intercept
  estimate differ).  A calibration fitted with one backend is a different calibration, so rerun the
  experiments after switching backends.
- **Tests:** `tests/test_xgboost_backend.py` (skipped without `xgboost`; the GPU cases skip without a usable
  CUDA device).

