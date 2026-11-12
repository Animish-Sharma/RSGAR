#!/usr/bin/env python3
r"""Deep reference baselines (plan step 8): released single-image reflection-removal networks, evaluation only.

Runs pretrained third-party networks on the project's real-photo sets and on the synthetic test split and
scores them with the project's own metric functions, so that the numbers sit beside the classical pipeline's
(``scripts/run_real_eval.py``, ``scripts/run_rq_experiments.py``) under one evaluation code path.  **Nothing is
trained, fine-tuned, fitted or selected here.**  Run with the GPU environment (``docs/GPU_SETUP.md``)::

    .venv-gpu/bin/python scripts/run_deep_baselines.py --limit 2 --out-dir /tmp/x        # smoke run
    .venv-gpu/bin/python scripts/run_deep_baselines.py                                   # everything
    .venv-gpu/bin/python scripts/run_deep_baselines.py --methods dsrnet --datasets sir2  # one part
    .venv-gpu/bin/python scripts/run_deep_baselines.py --assemble-only                   # rebuild the summary

Methods (code and weights under ``third_party/<method>/``, git-ignored; sources, hashes and licences in
``third_party/SOURCES.md`` and ``docs/DEEP_BASELINES.md``):

============  ========================================================================================
``input``     the mixture, unchanged (pseudo-method; goes through the same pad / tensor / crop / score
              path as the networks, so its rows can be checked against other result files)
``dsrnet``    DSRNet (Hu & Guo, ICCV 2023), XReflection checkpoint ``dsr-25.8915.ckpt``; outputs the
              transmission and a signed reflection residual
``dong2021``  Dong et al., "Location-aware Single Image Reflection Removal" (ICCV 2021); outputs the
              transmission, a reflection confidence map and a reflection image
``zhu2024``   Zhu et al., "Revisiting Single Image Reflection Removal in the Wild" (CVPR 2024); outputs
              the transmission and a reflection location map
============  ========================================================================================

Every adapter takes a float RGB image in ``[0,1]`` (``H x W x 3``) and returns the predicted transmission in
``[0,1]`` plus maps in ``[0,1]``.  A network that needs sizes that are multiples of *k* gets a reflect-padded
image (bottom / right) and its outputs are cropped back; nothing is resized beyond the loader's ``--max-side``,
so all outputs are pixel-aligned with the project's other evaluations.

Map rules (fixed before any image was scored; "primary" = saved under ``maps/<method>/``):

* ``dsrnet``   – ``reflection`` (primary): channel maximum of the absolute predicted reflection residual,
  ``clip(max_c |R_c|, 0, 1)``.
* ``dong2021`` – ``confidence`` (primary): ``1 - c_map`` of the last of the three iterations, where ``c_map``
  is the sigmoid output of the released code.  The released ``c_map`` is the paper's ``1 - C`` (the code
  suppresses features with ``1 - c_map`` where the paper uses ``C``, and feeds ``c_map`` to the second stage
  where the paper feeds ``1 - C``), so ``1 - c_map`` is the paper's reflection confidence ``C``; see
  ``docs/DEEP_BASELINES.md`` for the check on the calibration split.  ``reflection`` (secondary, saved under
  ``maps/dong2021_reflection/``): ``clip(max_c R_c, 0, 1)`` of the predicted reflection image.
* ``zhu2024``  – ``location`` (primary): ``clip(sparse_out, 0, 1)`` of the detector, exactly what the released
  ``testing.py`` saves as the location image.

Evaluation
==========
(i) **Real photographs** through ``rsgar.real_data`` (SIR2 objects / postcard / wild, Real20, Nature) at
``--max-side`` (default 512, as ``run_real_eval.py``).  Per image the metrics of ``run_real_eval.score``:
``PSNR``, ``SSIM``, ``PSNR_masked``, ``SSIM_masked`` (inside the mask ``|I - T| > 5/255``,
``rsgar.evaluation.metrics.reflection_mask``), ``SI``, ``NCC``, ``LMSE``, ``PSNR_outside``, ``SSIM_outside``.

(ii) **Synthetic test split** ``data/synthetic/test``: the same nine values, plus
``full_reference_metrics`` (PSNR, SSIM, GMSD, EPI, FSIM, FSIMc, RSR) and ``regional_metrics`` over the
severity strata ``regime_masks(severity)`` – once for the stored legacy oracle ``severity_abs`` (columns
``PSNR_low`` ...; the strata of ``results/rq2_per_image.csv``) and once for the pair-based target
``pair_severity_target(I, T)`` (columns with the suffix ``_pair``).

(iii) **Maps.**  Saved as 8-bit single-channel PNGs under ``<out-dir>/maps/<method>/<subset>/<image>.png``.
On the synthetic test split: ``severity_metrics(map, s_rel, s_abs)`` for both oracles (``oracle`` =
``legacy``: the stored ``severity_rel`` / ``severity_abs``; ``pair``: ``pair_severity_target`` for both, the
two cases of ``run_rq_experiments.severity_reference``).  On SIR2 images with a captured reflection layer:
PLCC and Spearman against the blurred reflection magnitude ``G_4 * ||R||_2 / sqrt(3)`` on a stride-2 grid,
with sigma 2 and 8 as sensitivity columns – the reference and statistics of
``scripts/validate_severity_target.py`` (functions copied below).

Outputs in ``--out-dir`` (default ``results/deep``): ``real_per_image.csv``, ``synthetic_per_image.csv``,
``map_metrics_synthetic.csv``, ``map_metrics_sir2.csv``, ``summary.json``, ``summary.md``, ``maps/`` and
``parts/`` (one JSON per method and dataset; the summary files are rebuilt from all parts after every run, so
the methods can be run as separate processes).

Resources: at most 4 CPU threads; waits while ``MemAvailable`` is below ``--min-free-mb`` (default 2000)
before every model load and dataset; the process's CUDA memory is capped at ``--vram-cap-mb`` (default 2500).
Precision (``--precision auto``): DSRNet runs under ``torch.autocast`` fp16 (in fp32 it exceeds the cap at
512 px); the two small networks run in fp32, the published computation.  An image whose fp16 output is not
finite is rerun in fp32 and counted; an out-of-memory error is retried once after emptying the cache.  A
failed image is kept as a row with ``status = failed`` and listed in the summary.  ``--precision-check N``
compares fp16 with fp32 on calibration images (``precision_check.json``).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import gc
import hashlib
import importlib
import importlib.machinery
import importlib.util
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

THIRD_PARTY = ROOT / "third_party"
DEFAULT_OUT = ROOT / "results" / "deep"
DEFAULT_MAX_SIDE = 512                 # the setting of scripts/run_real_eval.py
DEFAULT_MIN_FREE_MB = 2000
DEFAULT_VRAM_CAP_MB = 2500
MAX_CPU_THREADS = 4
BLUR_SIGMA = 4.0                       # scripts/validate_severity_target.py: DEFAULT_BLUR_SIGMA
SENSITIVITY_SIGMAS = (2.0, 8.0)        # ... SENSITIVITY_SIGMAS
CORR_STRIDE = 2                        # ... --stride default
INPUT = "input"
REAL_DATASETS = ("sir2", "real20", "nature")
SYNTHETIC = "synthetic"
SYNTHETIC_SUBSET = "synthetic_test"
DATASETS = REAL_DATASETS + (SYNTHETIC,)
ORACLES = ("legacy", "pair")

# ---- column names -------------------------------------------------------------------------------------------------
KEY_FIELDS = ("method", "dataset", "subset", "image_id")
REAL_METRICS = ("PSNR", "SSIM", "PSNR_masked", "SSIM_masked", "SI", "NCC", "LMSE")       # run_real_eval.METRICS
REAL_EXTRA = ("PSNR_outside", "SSIM_outside")                                            # run_real_eval.EXTRA_METRICS
RUN_FIELDS = ("runtime_s", "precision", "status", "error")
REAL_FIELDS = (KEY_FIELDS + ("collection", "image", "scene") + REAL_METRICS + REAL_EXTRA
               + ("H", "W", "native_H", "native_W", "scale", "has_reflection", "mask_pixels", "mask_fraction")
               + RUN_FIELDS)
FULL_REF = ("PSNR", "SSIM", "GMSD", "EPI", "FSIM", "FSIMc", "RSR")                       # full_reference_metrics
REGIMES = ("low", "med", "high")
REGIONAL = tuple(f"{m}_{r}" for r in REGIMES for m in ("PSNR", "SSIM", "EPI", "NCC", "RSR"))
REGIONAL_PAIR = tuple(f"{c}_pair" for c in REGIONAL)
SYN_FIELDS = (KEY_FIELDS + ("image", "source", "clean", "PSNR_masked", "SSIM_masked") + FULL_REF
              + ("SI", "NCC", "LMSE") + REAL_EXTRA + REGIONAL + REGIONAL_PAIR
              + ("H", "W", "mask_pixels", "mask_fraction")
              + tuple(f"frac_{r}" for r in REGIMES) + tuple(f"frac_{r}_pair" for r in REGIMES) + RUN_FIELDS)
SEVERITY_COLS = ("PLCC", "SROCC", "RMSE", "AUROC_high", "IoU_low", "IoU_med", "IoU_high", "mIoU", "FP_clean")
MAP_SYN_FIELDS = (KEY_FIELDS + ("map_kind", "primary", "oracle", "source", "clean") + SEVERITY_COLS
                  + ("map_mean", "oracle_abs_mean", "plcc_reflection", "spearman_reflection"))
MAP_SIR2_FIELDS = (KEY_FIELDS + ("map_kind", "primary", "collection", "scene", "plcc", "spearman")
                   + tuple(f"{s}_sigma{g:g}" for g in SENSITIVITY_SIGMAS for s in ("plcc", "spearman"))
                   + ("map_mean", "reflection_mean", "H", "W", "blur_sigma", "stride"))
LOWER_IS_BETTER = ("LMSE", "GMSD", "RMSE", "FP_clean")
DELTA_METRICS = ("PSNR", "PSNR_masked", "SSIM", "SSIM_masked")


# ====================================================================================================================
# Pure helpers (no torch)
# ====================================================================================================================
def available_memory_mb() -> Optional[float]:
    """``MemAvailable`` of ``/proc/meminfo`` in MB (``None`` when it cannot be read)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def wait_for_memory(min_free_mb: float = DEFAULT_MIN_FREE_MB, poll_s: float = 60.0, what: str = "",
                    _read=available_memory_mb, _sleep=time.sleep) -> float:
    """Sleep ``poll_s`` seconds at a time while ``MemAvailable`` is below ``min_free_mb``.

    Returns the seconds waited (0 when memory was sufficient, the limit is not positive, or the value cannot
    be read)."""
    waited = 0.0
    if not min_free_mb or min_free_mb <= 0:
        return waited
    while True:
        free = _read()
        if free is None or free >= min_free_mb:
            return waited
        print(f"[deep] MemAvailable {free:.0f} MB < {min_free_mb:.0f} MB; waiting {poll_s:.0f} s"
              + (f" before {what}" if what else ""), flush=True)
        _sleep(poll_s)
        waited += poll_s


def pad_amounts(h: int, w: int, multiple: int) -> Tuple[int, int]:
    """Rows / columns to add so that both sides are multiples of ``multiple``."""
    k = max(1, int(multiple))
    return (-int(h)) % k, (-int(w)) % k


def pad_to_multiple(img: np.ndarray, multiple: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Reflect-pad ``H x W [x C]`` at the bottom / right to multiples of ``multiple``.

    Returns ``(padded, (H, W))``; :func:`crop_to` with that size undoes it exactly.  ``reflect`` (no edge
    repeat) is used; a pad that is not smaller than the side falls back to ``symmetric`` and then ``edge``."""
    h, w = img.shape[:2]
    ph, pw = pad_amounts(h, w, multiple)
    if ph == 0 and pw == 0:
        return img, (h, w)
    widths = ((0, ph), (0, pw)) + ((0, 0),) * (img.ndim - 2)
    if ph < h and pw < w:
        mode = "reflect"
    elif ph <= h and pw <= w:
        mode = "symmetric"
    else:
        mode = "edge"
    return np.pad(img, widths, mode=mode), (h, w)


def crop_to(img: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    """Top-left ``H x W`` crop (the inverse of :func:`pad_to_multiple`)."""
    return img[:hw[0], :hw[1]]


def normalise_map(m: np.ndarray) -> np.ndarray:
    """A map as ``H x W`` float32 in ``[0,1]``: a leading or trailing singleton channel axis is dropped
    (``1 x H x W`` or ``H x W x 1``), non-finite values are set to 0 (``+inf`` to 1), the rest is clipped.

    No rescaling: a network's confidence keeps its absolute scale."""
    a = np.asarray(m, dtype=np.float32)
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    while a.ndim > 2 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"a map must be H x W, 1 x H x W or H x W x 1, got shape {np.asarray(m).shape}")
    return np.clip(np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def reflection_to_map(reflection: np.ndarray) -> np.ndarray:
    """Map of a predicted reflection image ``H x W x C`` (or ``H x W``): the channel maximum of the absolute
    value, clipped to ``[0,1]`` (the rule stated in the module docstring)."""
    r = np.abs(np.nan_to_num(np.asarray(reflection, dtype=np.float32), nan=0.0, posinf=1.0, neginf=1.0))
    if r.ndim == 3:
        r = r.max(axis=2)
    return np.clip(r, 0.0, 1.0)


def map_to_uint8(m: np.ndarray) -> np.ndarray:
    """``[0,1]`` map -> 8-bit (round to nearest)."""
    return np.round(normalise_map(m) * 255.0).astype(np.uint8)


def reflection_magnitude(reflection: np.ndarray, sigma: float) -> np.ndarray:
    """Blurred reflection magnitude ``G_sigma * ||R||_2 / sqrt(3)`` – copy of
    ``scripts/validate_severity_target.reflection_magnitude``."""
    from rsgar.utils import gaussian
    r = np.asarray(reflection, np.float32)
    mag = np.abs(r) if r.ndim == 2 else np.sqrt(np.sum(r * r, axis=-1) / r.shape[-1])
    return gaussian(mag.astype(np.float32), float(sigma))


def correlations(a: np.ndarray, b: np.ndarray, stride: int = CORR_STRIDE) -> Tuple[float, float]:
    """``(PLCC, Spearman)`` of two maps over the pixels of a ``stride`` grid; NaN when either is constant –
    copy of ``scripts/validate_severity_target.correlations``."""
    from scipy.stats import pearsonr, spearmanr
    x = np.asarray(a, np.float64)[::stride, ::stride].ravel()
    y = np.asarray(b, np.float64)[::stride, ::stride].ravel()
    if x.size < 16 or float(x.std()) < 1e-9 or float(y.std()) < 1e-9:
        return float("nan"), float("nan")
    return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])


def score(out: np.ndarray, target: np.ndarray, mixture: np.ndarray) -> Dict[str, float]:
    """The seven metrics of the plan plus the two outside-mask values – copy of ``run_real_eval.score``
    (mask ``|I - T| > 5/255`` from ``rsgar.evaluation.metrics.reflection_mask``)."""
    from rsgar.evaluation import metrics as M
    mask = M.reflection_mask(mixture, target)
    smap = M.ssim_map(out, target)
    n_in, n_out = int(mask.sum()), int((~mask).sum())
    return {
        "PSNR": M.psnr(out, target),
        "SSIM": float(smap.mean()),
        "PSNR_masked": M.masked_psnr(out, target, mixture),
        "SSIM_masked": float(smap[mask].mean()) if n_in >= 1 else float("nan"),
        "SI": M.structure_index(out, target),
        "NCC": M.ncc(out, target),
        "LMSE": M.lmse(out, target),
        "PSNR_outside": M.psnr(out, target, ~mask),
        "SSIM_outside": float(smap[~mask].mean()) if n_out >= 16 else float("nan"),
    }


def _finite(v) -> bool:
    try:
        return v is not None and v != "" and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def stats(values: Iterable) -> Dict[str, Any]:
    """Mean and median over the finite values, ``n`` = their number, ``n_nan`` = the rest."""
    vals = list(values)
    ok = np.asarray([float(v) for v in vals if _finite(v)], np.float64)
    if ok.size == 0:
        return {"mean": None, "median": None, "n": 0, "n_nan": len(vals)}
    return {"mean": float(ok.mean()), "median": float(np.median(ok)), "n": int(ok.size),
            "n_nan": int(len(vals) - ok.size)}


def paired_delta(rows: Sequence[Mapping], base_rows: Sequence[Mapping], metric: str) -> Dict[str, Any]:
    """Statistics of ``metric(row) - metric(base row)`` over the images present and finite in both lists
    (paired by ``(subset, image_id)``)."""
    base = {(r["subset"], r["image_id"]): r for r in base_rows}
    d = []
    for r in rows:
        b = base.get((r["subset"], r["image_id"]))
        if b is not None and _finite(r.get(metric)) and _finite(b.get(metric)):
            d.append(float(r[metric]) - float(b[metric]))
    return stats(d)


def _clean_json(o):
    """NaN / inf -> None, numpy scalars -> Python, so the files are strict JSON."""
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(_clean_json(obj), f, indent=1, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def write_csv(path: Path, rows: Sequence[Mapping], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(r.get(k), float) and not math.isfinite(r[k])) or r.get(k) is None
                            else r.get(k)) for k in fields})


def sha256_file(path: os.PathLike) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: os.PathLike) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


# ====================================================================================================================
# Adapters
# ====================================================================================================================
def _stub_package(name: str, path: Path) -> None:
    """Register an empty package ``name`` whose sub-modules are found under ``path``.

    The package's own ``__init__.py`` is **not** executed: the third-party ``__init__`` files import training
    dependencies (Lightning, wandb, ...) that inference does not need."""
    if name in sys.modules:
        return
    spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
    spec.submodule_search_locations = [str(path)]
    sys.modules[name] = importlib.util.module_from_spec(spec)


def _load_state(path: Path, mmap: bool = False):
    """``torch.load`` restricted to tensors and plain containers (``weights_only=True``), on the CPU."""
    import torch
    kwargs = {"mmap": True} if mmap else {}
    return torch.load(str(path), map_location="cpu", weights_only=True, **kwargs)


class Adapter:
    """One method.  ``forward`` gets a ``1 x 3 x H x W`` tensor in ``[0,1]`` with sides that are multiples of
    ``multiple`` and returns ``(transmission 1x3xHxW, {map kind: 1x1xHxW or 1xCxHxW tensor})``; the map
    tensors are turned into ``[0,1]`` maps by :meth:`finish_maps` after cropping."""
    name = ""
    label = ""
    multiple = 1
    default_precision = "fp16"
    map_kinds: Tuple[str, ...] = ()          # the first one is the primary map
    files: Tuple[Path, ...] = ()
    weights_only = True
    allow_fp32_fallback = True               # rerun an image in fp32 when its fp16 output is not finite

    def set_precision(self, precision: str) -> None:
        """Called once after :meth:`load` with the precision of the run (``fp16`` or ``fp32``)."""

    def unavailable_reason(self) -> Optional[str]:
        missing = [str(_rel(p)) for p in self.files if not Path(p).exists()]
        return f"missing {', '.join(missing)}" if missing else None

    def load(self, device) -> None:          # pragma: no cover - overridden
        pass

    def forward(self, x):                    # pragma: no cover - overridden
        raise NotImplementedError

    def finish_maps(self, raw: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {k: normalise_map(v) for k, v in raw.items()}

    def n_params(self) -> Optional[int]:
        mods = [m for m in getattr(self, "modules_", []) if m is not None]
        return int(sum(p.numel() for m in mods for p in m.parameters())) if mods else None

    def describe(self) -> Dict[str, Any]:
        return {"label": self.label, "pad_multiple": self.multiple, "default_precision": self.default_precision,
                "map_kinds": list(self.map_kinds), "weights_only": self.weights_only,
                "weights": {str(_rel(p)): {"bytes": Path(p).stat().st_size if Path(p).exists() else None}
                            for p in self.files}}


class InputAdapter(Adapter):
    """The mixture, unchanged.  ``multiple = 32`` on purpose: the row then exercises pad and crop."""
    name = INPUT
    label = "Input (mixture unchanged)"
    multiple = 32
    default_precision = "fp32"

    def forward(self, x):
        return x, {}


class DSRNetAdapter(Adapter):
    """DSRNet (Hu & Guo, ICCV 2023) from the XReflection model zoo.

    Network built from ``xreflection/archs/dsrnet_arch.py`` with the ``network_g`` settings stored in the
    checkpoint (= ``options/train_dsrnet.yml``); weights ``net_g.*`` of the Lightning checkpoint (it holds no
    EMA copy).  The VGG-19 feature extractor that conditions the network is rebuilt from torchvision without
    downloading ImageNet weights – its weights are the ``vgg.*`` tensors of the same checkpoint – and it is
    called as in ``xreflection/losses/vgg.py`` (inputs in ``[0,1]``, no normalisation, features after layers
    2, 7, 12, 21, 30).  Inference as ``DSRNetModel.testing``: ``t, r, rr = net_g(x, vgg(x))``.

    One deviation that does not change ``t`` or ``r``: the learnable residue module (``net_g.lrm``) is replaced
    by a no-op after the weights are loaded.  Its output ``rr`` is the last value computed in
    ``DSRNet.forward``, feeds nothing else and is used by the training loss only, but its 512-channel
    full-resolution blocks are the memory peak of the network (out of memory at 512 px under the 2.5 GB cap
    of this project's shared GPU)."""
    name = "dsrnet"
    label = "DSRNet (ICCV 2023, XReflection)"
    multiple = 32
    default_precision = "fp16"               # 125 M parameters: fp32 exceeds the 2.5 GB cap at 512 px
    map_kinds = ("reflection",)
    root = THIRD_PARTY / "dsrnet"
    ckpt = root / "weights" / "dsr-25.8915.ckpt"
    files = (root / "xreflection" / "archs" / "dsrnet_arch.py", ckpt)
    net_cfg = dict(width=64, middle_blk_num=12, enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2],
                   lrm_blk_nums=[2, 4])
    vgg_indices = (2, 7, 12, 21, 30)

    def load(self, device) -> None:
        import torch
        import torchvision
        pkg = self.root / "xreflection"
        for name, path in (("xreflection", pkg), ("xreflection.utils", pkg / "utils"),
                           ("xreflection.archs", pkg / "archs"), ("xreflection.archs.dsrnet", pkg / "archs" / "dsrnet")):
            _stub_package(name, path)
        arch = importlib.import_module("xreflection.archs.dsrnet_arch")
        ck = _load_state(self.ckpt, mmap=True)
        cfg = dict(ck.get("hyper_parameters", {}).get("opt", {}).get("network_g", {}))
        cfg.pop("type", None)
        if cfg and cfg != self.net_cfg:
            raise RuntimeError(f"checkpoint network_g {cfg} differs from the expected {self.net_cfg}")
        sd = ck["state_dict"]
        net = arch.DSRNet(**self.net_cfg)
        net.load_state_dict({k[len("net_g."):]: v for k, v in sd.items() if k.startswith("net_g.")}, strict=True)
        feats = torchvision.models.vgg19(weights=None).features
        pre = "vgg.vgg_pretrained_features."
        feats.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}, strict=True)
        self.epoch, self.global_step = ck.get("epoch"), ck.get("global_step")
        del ck, sd

        class _SkipLRM(torch.nn.Module):
            def forward(self, *_):
                return None
        net.lrm = _SkipLRM()                  # after the strict load; see the class docstring
        self.net = net.eval().to(device)
        self.vgg = torch.nn.Sequential(*list(feats.children())[:self.vgg_indices[-1]]).eval().to(device)
        self.modules_ = [self.net, self.vgg]
        self._dtype = torch.float32

    def set_precision(self, precision: str) -> None:
        """fp16 runs keep the weights in half precision on the GPU (about 270 MB less than fp32 weights under
        autocast, with the same arithmetic: autocast casts the weights to fp16 for every convolution anyway).
        The weights then cannot serve an fp32 rerun, which would not fit the memory cap at 512 px in any
        case, so a non-finite fp16 output is a recorded failure for this method."""
        import torch
        if precision == "fp16":
            self.net.half()
            self.vgg.half()
            self._dtype = torch.float16
            self.allow_fp32_fallback = False

    def forward(self, x):
        x = x.to(self._dtype)
        feats, h = [], x
        for i, layer in enumerate(self.vgg):
            h = layer(h)
            if (i + 1) in self.vgg_indices:
                feats.append(h)
        t, r, _rr = self.net(x, feats)
        return t, {"reflection": r}

    def finish_maps(self, raw):
        return {"reflection": reflection_to_map(np.moveaxis(raw["reflection"], 0, -1))}


class Dong2021Adapter(Adapter):
    """Dong et al. (ICCV 2021), "Location-aware Single Image Reflection Removal".

    ``LRM`` of the released ``location_aware_sirr_model.py`` and the loop of ``LocationAwareSIRR.forward``:
    three iterations from ``T_0 = I`` with zero LSTM state; the output is the clamped ``T_3``.  The released
    data loader resizes to multiples of 8; here the image is reflect-padded to a multiple of 8 instead."""
    name = "dong2021"
    label = "Dong et al. (ICCV 2021, location-aware)"
    multiple = 8
    default_precision = "fp32"               # 10.9 M parameters, 0.9 GB at 512 px: no need for fp16
    map_kinds = ("confidence", "reflection")
    root = THIRD_PARTY / "dong2021"
    weights = root / "model" / "model.pth"
    files = (root / "location_aware_sirr_model.py", weights)
    iterations = 3

    def load(self, device) -> None:
        spec = importlib.util.spec_from_file_location("rsgar_third_party_dong2021", self.files[0])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        net = mod.LRM(str(device))
        net.load_state_dict(_load_state(self.weights), strict=True)
        self.net = net.eval().to(device)
        self.modules_ = [self.net]

    def forward(self, x):
        import torch
        b, _, h, w = x.shape
        hid = torch.zeros(b, 64, h, w, device=x.device, dtype=x.dtype)
        cell = torch.zeros(b, 64, h, w, device=x.device, dtype=x.dtype)
        t = x
        c_map = refl = None
        for _ in range(self.iterations):
            hid, cell, c_map, refl, _t4, _t2, t = self.net(x, t, hid, cell)
        return t, {"confidence": 1.0 - c_map.float(), "reflection": refl}

    def finish_maps(self, raw):
        return {"confidence": normalise_map(raw["confidence"]),
                "reflection": reflection_to_map(np.moveaxis(raw["reflection"], 0, -1))}


class Zhu2024Adapter(Adapter):
    """Zhu et al. (CVPR 2024), "Revisiting Single Image Reflection Removal in the Wild".

    Detector ``RefDet`` (EfficientNet-B3 backbone, ``ckpt/RD.pth``) and remover ``NAFNet_wDetHead``
    (``ckpt/RR.pth``) with the arguments of the released ``command.txt`` / ``testing.py``
    (``enc_blks 1 1 1 28``, ``middle_blk_num 1``, ``dec_blks 1 1 1 1``, ``concat True``, ``merge_manner 0``).
    ``use_pretrained=False``: the ImageNet initialisation is not loaded because ``RD.pth`` holds the whole
    backbone (strict load).  Inference as ``testing.test``: ``sparse = net_Det(x)``, ``out = net(x, sparse)``.
    The released loader resizes to multiples of 16; here the image is reflect-padded to a multiple of 32."""
    name = "zhu2024"
    label = "Zhu et al. (CVPR 2024, RRW)"
    multiple = 32
    default_precision = "fp32"               # 28 M parameters, 0.4 GB at 512 px; fp16 saves no memory here
    map_kinds = ("location",)
    root = THIRD_PARTY / "zhu2024"
    files = (root / "networks" / "NAFNet_arch.py", root / "networks" / "network_RefDet.py",
             root / "ckpt" / "RR.pth", root / "ckpt" / "RD.pth")

    def load(self, device) -> None:
        _stub_package("networks", self.root / "networks")
        before = list(sys.path)
        with contextlib.redirect_stdout(io.StringIO()):       # the modules print sys.path and parameter counts
            naf = importlib.import_module("networks.NAFNet_arch")
            det_mod = importlib.import_module("networks.network_RefDet")
            sys.path[:] = before                              # the modules append the authors' home directories
            net = naf.NAFNet_wDetHead(img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28],
                                      dec_blk_nums=[1, 1, 1, 1], global_residual=False, drop_flag=False,
                                      drop_rate=0.4, concat=True, merge_manner=0)
            det = det_mod.RefDet(backbone="efficientnet-b3", proj_planes=16, pred_planes=32, use_pretrained=False,
                                 fix_backbone=False, has_se=False, num_of_layers=6, expansion=4)
        net.load_state_dict(_load_state(self.root / "ckpt" / "RR.pth"), strict=True)
        det.load_state_dict(_load_state(self.root / "ckpt" / "RD.pth"), strict=True)
        self.net, self.det = net.eval().to(device), det.eval().to(device)
        self._det_mod = det_mod
        self.modules_ = [self.net, self.det]

    def forward(self, x):
        sparse = self.det(x)
        out = self.net(x, sparse)
        self._det_mod.ml_features = []                        # the detector keeps its hooked features in a global
        return out, {"location": sparse}


ADAPTERS = {a.name: a for a in (InputAdapter, DSRNetAdapter, Dong2021Adapter, Zhu2024Adapter)}
METHOD_ORDER = tuple(ADAPTERS)


def map_label(method: str, kind: str, primary: bool) -> str:
    """Folder / label of a map: ``<method>`` for the primary map, ``<method>_<kind>`` otherwise."""
    return method if primary else f"{method}_{kind}"


# ====================================================================================================================
# Inference
# ====================================================================================================================
def resolve_device(name: Optional[str]):
    import torch
    if name in (None, "", "auto"):
        name = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def resolve_precision(adapter: Adapter, requested: str, device) -> str:
    if device.type != "cuda" or adapter.name == INPUT:
        return "fp32"
    return adapter.default_precision if requested == "auto" else requested


def infer(adapter: Adapter, image: np.ndarray, device, precision: str) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict]:
    """Run one image.  Returns ``(transmission H x W x 3 float32 in [0,1], {kind: H x W map}, info)``;
    ``info`` has ``runtime_s`` (pad, transfer, network, transfer back; synchronised) and ``precision`` (the
    one that produced the output – ``fp32`` when an fp16 result was not finite and the image was rerun)."""
    import torch
    img = np.ascontiguousarray(image, dtype=np.float32)
    t0 = time.perf_counter()
    padded, hw = pad_to_multiple(img, adapter.multiple)
    x = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1)[None].to(device)

    def once(prec: str):
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=(prec == "fp16" and device.type == "cuda")):
            t, maps = adapter.forward(x)
        t = t.float()
        ok = bool(torch.isfinite(t).all()) and all(bool(torch.isfinite(m.float()).all()) for m in maps.values())
        return t, maps, ok

    used = precision
    t, maps, ok = once(precision)
    if not ok and precision == "fp16":
        del t, maps
        if not adapter.allow_fp32_fallback:
            raise FloatingPointError("non-finite output under fp16 (no fp32 rerun for this method)")
        used = "fp32"
        t, maps, ok = once("fp32")
    out = t[0].permute(1, 2, 0).float().cpu().numpy()
    raw = {k: m[0].float().cpu().numpy() for k, m in maps.items()}             # C x H x W
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    out = np.clip(np.nan_to_num(crop_to(out, hw), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    raw = {k: v[:, :hw[0], :hw[1]] for k, v in raw.items()}
    return out, adapter.finish_maps(raw), {"runtime_s": dt, "precision": used, "finite": ok,
                                           "fp32_fallback": used != precision}


def save_map(path: Path, m: np.ndarray) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), map_to_uint8(m)):
        raise OSError(f"cannot write {path}")


def save_rgb(path: Path, img: np.ndarray) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.round(np.clip(img, 0, 1) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR))


# ====================================================================================================================
# Per-image evaluation
# ====================================================================================================================
def real_row(method: str, rec, out: np.ndarray) -> Dict[str, Any]:
    """One row of ``real_per_image.csv`` (without the run columns)."""
    from rsgar.evaluation import metrics as M
    mask = M.reflection_mask(rec.mixture, rec.transmission)
    h, w = rec.mixture.shape[:2]
    return {"method": method, "dataset": rec.dataset, "subset": rec.subset, "image_id": rec.name,
            "collection": rec.collection, "image": rec.name, "scene": rec.scene,
            **score(out, rec.transmission, rec.mixture),
            "H": h, "W": w, "native_H": rec.native_shape[0], "native_W": rec.native_shape[1],
            "scale": round(float(rec.scale), 6), "has_reflection": int(rec.reflection is not None),
            "mask_pixels": int(mask.sum()), "mask_fraction": float(mask.mean())}


def sir2_map_rows(method: str, rec, maps: Mapping[str, np.ndarray], kinds: Sequence[str]) -> List[Dict[str, Any]]:
    """Rows of ``map_metrics_sir2.csv`` for one photograph with a captured reflection layer."""
    if rec.reflection is None or not maps:
        return []
    ref = reflection_magnitude(rec.reflection, BLUR_SIGMA)
    alt = {sg: reflection_magnitude(rec.reflection, sg) for sg in SENSITIVITY_SIGMAS}
    rows = []
    for kind in kinds:
        m = maps[kind]
        row = {"method": method, "dataset": rec.dataset, "subset": rec.subset, "image_id": rec.name,
               "map_kind": kind, "primary": int(kind == kinds[0]), "collection": rec.collection, "scene": rec.scene,
               "map_mean": float(m.mean()), "reflection_mean": float(ref.mean()), "H": m.shape[0], "W": m.shape[1],
               "blur_sigma": BLUR_SIGMA, "stride": CORR_STRIDE}
        row["plcc"], row["spearman"] = correlations(m, ref, CORR_STRIDE)
        for sg in SENSITIVITY_SIGMAS:
            row[f"plcc_sigma{sg:g}"], row[f"spearman_sigma{sg:g}"] = correlations(m, alt[sg], CORR_STRIDE)
        rows.append(row)
    return rows


def synthetic_references(sample: Mapping) -> Dict[str, Any]:
    """Oracles and strata of one synthetic sample: ``legacy`` = the stored ``severity_rel`` / ``severity_abs``,
    ``pair`` = ``pair_severity_target(I, T)`` for both (``run_rq_experiments.severity_reference``)."""
    from rsgar.evaluation import metrics as M
    from rsgar.severity_target import pair_severity_target
    pair = pair_severity_target(sample["mixture"], sample["transmission"])
    refs = {"legacy": (sample["severity_rel"], sample["severity_abs"]), "pair": (pair, pair)}
    return {"oracle": refs, "masks": {k: M.regime_masks(v[1]) for k, v in refs.items()}}


def synthetic_row(method: str, sample: Mapping, out: np.ndarray, refs: Mapping) -> Dict[str, Any]:
    """One row of ``synthetic_per_image.csv`` (without the run columns)."""
    from rsgar.evaluation import metrics as M
    t, i = sample["transmission"], sample["mixture"]
    mask = M.reflection_mask(i, t)
    row = {"method": method, "dataset": SYNTHETIC, "subset": SYNTHETIC_SUBSET, "image_id": sample["id"],
           "image": sample["id"], "source": str(sample["meta"].get("transmission_source", sample["id"])),
           "clean": int(bool(sample["meta"].get("clean", False)))}
    sc = score(out, t, i)
    row.update({"PSNR_masked": sc["PSNR_masked"], "SSIM_masked": sc["SSIM_masked"]})
    row.update(M.full_reference_metrics(out, t, i, with_fsim=True))
    row.update({k: sc[k] for k in ("SI", "NCC", "LMSE") + REAL_EXTRA})
    row.update(M.regional_metrics(out, t, refs["masks"]["legacy"], i))
    row.update({f"{k}_pair": v for k, v in M.regional_metrics(out, t, refs["masks"]["pair"], i).items()})
    row.update({"H": i.shape[0], "W": i.shape[1], "mask_pixels": int(mask.sum()), "mask_fraction": float(mask.mean())})
    row.update({f"frac_{r}": float(refs["masks"]["legacy"][r].mean()) for r in REGIMES})
    row.update({f"frac_{r}_pair": float(refs["masks"]["pair"][r].mean()) for r in REGIMES})
    return row


def synthetic_map_rows(method: str, sample: Mapping, maps: Mapping[str, np.ndarray], kinds: Sequence[str],
                       refs: Mapping, reflection: Optional[np.ndarray]) -> List[Dict[str, Any]]:
    """Rows of ``map_metrics_synthetic.csv``: ``severity_metrics`` against both oracles."""
    from rsgar.evaluation import metrics as M
    rows = []
    ref_r = reflection_magnitude(reflection, BLUR_SIGMA) if reflection is not None else None
    for kind in kinds:
        m = maps[kind]
        pr, sr = correlations(m, ref_r, CORR_STRIDE) if ref_r is not None else (float("nan"), float("nan"))
        for oracle in ORACLES:
            s_rel, s_abs = refs["oracle"][oracle]
            rows.append({"method": method, "dataset": SYNTHETIC, "subset": SYNTHETIC_SUBSET, "image_id": sample["id"],
                         "map_kind": kind, "primary": int(kind == kinds[0]), "oracle": oracle,
                         "source": str(sample["meta"].get("transmission_source", sample["id"])),
                         "clean": int(bool(sample["meta"].get("clean", False))),
                         **M.severity_metrics(m, s_rel, s_abs),
                         "map_mean": float(m.mean()), "oracle_abs_mean": float(np.mean(s_abs)),
                         "plcc_reflection": pr, "spearman_reflection": sr})
    return rows


# ====================================================================================================================
# One (method, dataset) part
# ====================================================================================================================
def _failed(base: Mapping, err: BaseException, fields: Sequence[str]) -> Dict[str, Any]:
    row = {k: float("nan") for k in fields if k not in KEY_FIELDS + RUN_FIELDS}
    row.update(base)
    row.update({"runtime_s": float("nan"), "precision": "", "status": "failed",
                "error": f"{type(err).__name__}: {str(err).splitlines()[0][:120] if str(err) else ''}"})
    return row


def _is_oom(err: BaseException) -> bool:
    return "out of memory" in str(err).lower() or type(err).__name__ == "OutOfMemoryError"


def run_part(adapter: Adapter, dataset: str, args, device) -> Dict[str, Any]:
    """Evaluate one method on one dataset; returns ``{"meta", "rows", "map_rows"}``."""
    import torch
    from rsgar import real_data as RD
    precision = resolve_precision(adapter, args.precision, device)
    kinds = adapter.map_kinds
    out_dir = Path(args.out_dir)
    rows: List[Dict] = []
    map_rows: List[Dict] = []
    skipped: List[Dict] = []
    retried = {"n": 0}
    wait_for_memory(args.min_free_mb, what=f"{adapter.name} on {dataset}")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    def one(base: Mapping, mixture: np.ndarray, fields: Sequence[str], subset: str, name: str, evaluate):
        result = failure = None
        for attempt in (0, 1):
            try:
                result = infer(adapter, mixture, device, precision)
                failure = None
                break
            except Exception as err:                             # recorded below, never dropped
                failure = _failed(base, err, fields)
                oom = device.type == "cuda" and _is_oom(err)
            # outside the except block: the traceback (and the tensors of the failed call) is released
            if not oom:
                break
            gc.collect()
            torch.cuda.empty_cache()                             # one retry on an emptied pool
            if attempt == 0:
                retried["n"] += 1
        if failure is not None:
            rows.append(failure)
            print(f"[deep] {adapter.name} {subset}/{name}: FAILED {failure['error'][:60]}", flush=True)
            return
        out, maps, info = result
        row, mrows = evaluate(out, maps)
        row.update({"runtime_s": round(info["runtime_s"], 4), "precision": info["precision"], "status": "ok",
                    "error": ""})
        rows.append(row)
        map_rows.extend(mrows)
        if not args.no_save_maps:
            for kind in kinds:
                save_map(out_dir / "maps" / map_label(adapter.name, kind, kind == kinds[0]) / subset / f"{name}.png",
                         maps[kind])
        if args.save_outputs and adapter.name != INPUT:
            save_rgb(out_dir / "outputs" / adapter.name / subset / f"{name}.png", out)

    if dataset == SYNTHETIC:
        from rsgar.physics_synthesis import SyntheticReflectionDataset
        ds = SyntheticReflectionDataset(args.data_synthetic)
        n = len(ds) if not args.limit else min(len(ds), args.limit)
        listed = n
        for idx in range(n):
            sample = ds[idx]
            refs = synthetic_references(sample)
            rp = Path(args.data_synthetic) / sample["id"] / "reflection.png"
            refl = RD.read_rgb(rp) if (kinds and rp.exists()) else None
            base = {"method": adapter.name, "dataset": SYNTHETIC, "subset": SYNTHETIC_SUBSET,
                    "image_id": sample["id"], "image": sample["id"],
                    "source": str(sample["meta"].get("transmission_source", sample["id"])),
                    "clean": int(bool(sample["meta"].get("clean", False)))}
            one(base, sample["mixture"], SYN_FIELDS, SYNTHETIC_SUBSET, sample["id"],
                lambda out, maps: (synthetic_row(adapter.name, sample, out, refs),
                                   synthetic_map_rows(adapter.name, sample, maps, kinds, refs, refl)))
            if (idx + 1) % 40 == 0 or idx + 1 == n:
                print(f"[deep] {adapter.name} {dataset}: {idx + 1}/{n}", flush=True)
    else:
        entries = RD.list_pairs(args.data_real, [dataset], args.limit or None)
        listed = len(entries)
        for idx, entry in enumerate(entries, 1):
            try:
                rec = RD.load_pair(entry, args.max_side or None)
            except RD.SizeMismatch as err:
                skipped.append({"subset": entry.subset, "image_id": entry.name, "reason": str(err)})
                continue
            base = {"method": adapter.name, "dataset": rec.dataset, "subset": rec.subset, "image_id": rec.name,
                    "collection": rec.collection, "image": rec.name, "scene": rec.scene}
            one(base, rec.mixture, REAL_FIELDS, rec.subset, rec.name,
                lambda out, maps: (real_row(adapter.name, rec, out),
                                   sir2_map_rows(adapter.name, rec, maps, kinds)))
            if idx % 50 == 0 or idx == listed:
                print(f"[deep] {adapter.name} {dataset}: {idx}/{listed}", flush=True)
            del rec

    ok = [r for r in rows if r["status"] == "ok"]
    meta = {"method": adapter.name, "dataset": dataset, "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "limit": int(args.limit or 0), "max_side": int(args.max_side or 0), "device": str(device),
            "precision_requested": precision,
            "precision_used": {p: sum(1 for r in ok if r["precision"] == p) for p in ("fp16", "fp32")},
            "n_fp32_fallback": sum(1 for r in ok if r["precision"] != precision),
            "n_oom_retries": retried["n"],
            "n_listed": listed, "n_ok": len(ok), "n_failed": len(rows) - len(ok),
            "failed": [{"subset": r["subset"], "image_id": r["image_id"], "error": r["error"]}
                       for r in rows if r["status"] != "ok"],
            "skipped_size_mismatch": skipped,
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "peak_vram_allocated_mb": (round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
                                       if device.type == "cuda" else None),
            "peak_vram_reserved_mb": (round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)
                                      if device.type == "cuda" else None),
            "maps_saved": bool(kinds) and not args.no_save_maps, "adapter": adapter.describe(),
            "n_params": adapter.n_params()}
    return {"meta": meta, "rows": rows, "map_rows": map_rows}


def part_path(out_dir: Path, method: str, dataset: str) -> Path:
    return Path(out_dir) / "parts" / f"{method}__{dataset}.json"


# ====================================================================================================================
# Summary
# ====================================================================================================================
def _order(names: Iterable[str], first: Sequence[str]) -> List[str]:
    names = list(dict.fromkeys(names))
    return [n for n in first if n in names] + sorted(n for n in names if n not in first)


def load_parts(out_dir: Path) -> List[Dict[str, Any]]:
    parts = []
    for p in sorted((Path(out_dir) / "parts").glob("*__*.json")):
        with open(p) as f:
            parts.append(json.load(f))
    return parts


def groups_of(rows: Sequence[Mapping]) -> Dict[str, List[Mapping]]:
    """Reporting groups: every subset, plus ``sir2`` (its three collections) and ``real_all`` (all real
    photographs) when they hold more than one subset."""
    out: Dict[str, List[Mapping]] = {}
    for r in rows:
        out.setdefault(r["subset"], []).append(r)
    real = [r for r in rows if r["dataset"] != SYNTHETIC]
    sir2 = [r for r in real if r["dataset"] == "sir2"]
    if len({r["subset"] for r in sir2}) > 1:
        out["sir2"] = sir2
    if len({r["subset"] for r in real}) > 1:
        out["real_all"] = real
    order = ["sir2_objects", "sir2_postcard", "sir2_wild", "sir2", "real20", "nature", "real_all", SYNTHETIC_SUBSET]
    return {k: out[k] for k in _order(out, order)}


def summarise(parts: Sequence[Mapping], header: Optional[Mapping] = None) -> Tuple[Dict[str, Any], Dict[str, List]]:
    """Build ``summary.json`` and the four row lists from the parts."""
    methods = _order((p["meta"]["method"] for p in parts), METHOD_ORDER)
    ds_rank = {d: i for i, d in enumerate(DATASETS)}
    m_rank = {m: i for i, m in enumerate(methods)}
    parts = sorted(parts, key=lambda p: (ds_rank.get(p["meta"]["dataset"], 99), m_rank[p["meta"]["method"]]))
    real = [r for p in parts if p["meta"]["dataset"] != SYNTHETIC for r in p["rows"]]
    syn = [r for p in parts if p["meta"]["dataset"] == SYNTHETIC for r in p["rows"]]
    map_syn = [r for p in parts if p["meta"]["dataset"] == SYNTHETIC for r in p["map_rows"]]
    map_sir2 = [r for p in parts if p["meta"]["dataset"] != SYNTHETIC for r in p["map_rows"]]

    def method_block(rs: Sequence[Mapping], base: Sequence[Mapping], metric_names: Sequence[str]) -> Dict[str, Any]:
        ok = [r for r in rs if r.get("status") == "ok"]
        return {"n_images": len(ok), "n_failed": len(rs) - len(ok),
                "n_with_mask": sum(1 for r in ok if int(r.get("mask_pixels") or 0) > 0),
                "metrics": {k: stats(r.get(k) for r in ok) for k in metric_names},
                "delta_vs_input": {k: paired_delta(ok, base, k) for k in DELTA_METRICS},
                "runtime_s": stats(r.get("runtime_s") for r in ok),
                "precision": {p: sum(1 for r in ok if r.get("precision") == p) for p in ("fp16", "fp32")}}

    groups: Dict[str, Any] = {}
    for name, rs in groups_of(real + syn).items():
        synthetic = name == SYNTHETIC_SUBSET
        names = (("PSNR_masked", "SSIM_masked") + FULL_REF + ("SI", "NCC", "LMSE") + REAL_EXTRA + REGIONAL
                 + REGIONAL_PAIR) if synthetic else REAL_METRICS + REAL_EXTRA
        base = [r for r in rs if r["method"] == INPUT and r.get("status") == "ok"]
        blk = {"n_images_listed": len({(r["subset"], r["image_id"]) for r in rs}),
               "mean_mask_fraction": stats(r.get("mask_fraction") for r in base)["mean"], "methods": {}}
        for m in methods:
            mr = [r for r in rs if r["method"] == m]
            if mr:
                blk["methods"][m] = method_block(mr, base, names)
                if synthetic:
                    blk["methods"][m]["delta_vs_input"].update(
                        {k: paired_delta([r for r in mr if r.get("status") == "ok"], base, k)
                         for k in ("PSNR_low", "PSNR_med", "PSNR_high", "PSNR_high_pair")})
        groups[name] = blk

    def label_of(r):
        return map_label(r["method"], r["map_kind"], bool(int(r["primary"])))
    maps_syn: Dict[str, Any] = {}
    for lab in dict.fromkeys(label_of(r) for r in map_syn):
        rs = [r for r in map_syn if label_of(r) == lab]
        maps_syn[lab] = {"method": rs[0]["method"], "map_kind": rs[0]["map_kind"], "primary": bool(int(rs[0]["primary"])),
                         "n_images": len({r["image_id"] for r in rs}),
                         "map_mean": stats(r["map_mean"] for r in rs if r["oracle"] == ORACLES[0])["mean"],
                         "vs_blurred_synthetic_reflection": {
                             "plcc": stats(r["plcc_reflection"] for r in rs if r["oracle"] == ORACLES[0]),
                             "spearman": stats(r["spearman_reflection"] for r in rs if r["oracle"] == ORACLES[0])},
                         "oracles": {o: {k: stats(r.get(k) for r in rs if r["oracle"] == o) for k in SEVERITY_COLS}
                                     for o in ORACLES}}
    maps_sir2: Dict[str, Any] = {}
    for lab in dict.fromkeys(label_of(r) for r in map_sir2):
        rs = [r for r in map_sir2 if label_of(r) == lab]

        def block(q: Sequence[Mapping]) -> Dict[str, Any]:
            b = {"n_images": len(q), "n_scenes": len({(r["subset"], r["scene"]) for r in q}),
                 "plcc": stats(r["plcc"] for r in q), "spearman": stats(r["spearman"] for r in q),
                 "other_sigma": {f"{sg:g}": {"plcc": stats(r[f"plcc_sigma{sg:g}"] for r in q),
                                             "spearman": stats(r[f"spearman_sigma{sg:g}"] for r in q)}
                                 for sg in SENSITIVITY_SIGMAS},
                 "map_mean": stats(r["map_mean"] for r in q)["mean"],
                 "reflection_mean": stats(r["reflection_mean"] for r in q)["mean"]}
            if len(q) >= 4:
                from scipy.stats import spearmanr
                a, c = [float(r["map_mean"]) for r in q], [float(r["reflection_mean"]) for r in q]
                rho = float(spearmanr(a, c)[0]) if (np.std(a) > 0 and np.std(c) > 0) else float("nan")
                b["between_image_spearman_of_means"] = rho
            return b
        maps_sir2[lab] = {"method": rs[0]["method"], "map_kind": rs[0]["map_kind"],
                          "primary": bool(int(rs[0]["primary"])), "overall": block(rs),
                          "per_collection": {s: block([r for r in rs if r["subset"] == s])
                                             for s in _order((r["subset"] for r in rs),
                                                             ["sir2_objects", "sir2_postcard", "sir2_wild"])}}

    per_method: Dict[str, Any] = {}
    for m in methods:
        mp = [p["meta"] for p in parts if p["meta"]["method"] == m]
        ok = [r for r in real + syn if r["method"] == m and r.get("status") == "ok"]
        peak = [x["peak_vram_allocated_mb"] for x in mp if x.get("peak_vram_allocated_mb") is not None]
        peak_r = [x["peak_vram_reserved_mb"] for x in mp if x.get("peak_vram_reserved_mb") is not None]
        per_method[m] = {**mp[0].get("adapter", {}), "n_params": mp[0].get("n_params"),
                         "precision_requested": sorted({x["precision_requested"] for x in mp}),
                         "precision_used": {p: sum(1 for r in ok if r.get("precision") == p) for p in ("fp16", "fp32")},
                         "n_fp32_fallback": sum(x.get("n_fp32_fallback", 0) for x in mp),
                         "n_oom_retries": sum(x.get("n_oom_retries", 0) for x in mp),
                         "peak_vram_allocated_mb": max(peak) if peak else None,
                         "peak_vram_reserved_mb": max(peak_r) if peak_r else None,
                         "runtime_s_per_image": {
                             "real": stats(r["runtime_s"] for r in ok if r["dataset"] != SYNTHETIC),
                             "synthetic": stats(r["runtime_s"] for r in ok if r["dataset"] == SYNTHETIC)},
                         "datasets": [x["dataset"] for x in mp]}
    counts = {g: {m: b["methods"][m]["n_images"] for m in b["methods"]} for g, b in groups.items()}
    failures = [{"method": p["meta"]["method"], "dataset": p["meta"]["dataset"], **f}
                for p in parts for f in p["meta"].get("failed", [])]
    skipped = [{"method": p["meta"]["method"], "dataset": p["meta"]["dataset"], **s}
               for p in parts for s in p["meta"].get("skipped_size_mismatch", [])]
    limits = sorted({int(p["meta"].get("limit") or 0) for p in parts})
    summary = {**dict(header or {}),
               "script": "scripts/run_deep_baselines.py",
               "note": "Evaluation only: pretrained third-party networks, nothing trained, fitted or selected.",
               "max_side": sorted({int(p["meta"].get("max_side") or 0) for p in parts}),
               "limit_per_subset": limits, "complete": limits == [0],
               "mask": "|I - T| > 5/255, any channel (rsgar.evaluation.metrics.reflection_mask)",
               "lower_is_better": list(LOWER_IS_BETTER),
               "map_reference_sir2": f"G_{BLUR_SIGMA:g} * ||R||_2 / sqrt(3), stride {CORR_STRIDE} "
                                     "(scripts/validate_severity_target.py)",
               "oracles_synthetic": {"legacy": "stored severity_rel / severity_abs",
                                     "pair": "rsgar.severity_target.pair_severity_target(I, T)"},
               "methods": per_method, "image_counts": counts, "groups": groups,
               "maps": {"synthetic": maps_syn, "sir2": maps_sir2},
               "failures": failures, "skipped_size_mismatch": skipped,
               "parts": [p["meta"] for p in parts]}
    return summary, {"real": real, "synthetic": syn, "map_synthetic": map_syn, "map_sir2": map_sir2}


def _f(v, digits: int = 2, sign: bool = False) -> str:
    if not _finite(v):
        return "n/a"
    return f"{float(v):+.{digits}f}" if sign else f"{float(v):.{digits}f}"


def summary_markdown(summary: Mapping) -> str:
    """Readable tables; the masked PSNR comes first."""
    side = (summary.get("max_side") or [0])
    lines = ["# Deep reference baselines", "",
             f"Created {summary.get('created', '')}; torch {summary.get('torch', {}).get('version', '?')} on "
             f"{summary.get('torch', {}).get('device_name', '?')}; longer side at most "
             f"{', '.join(str(s) if s else 'native' for s in side)} px (area downscale, `rsgar.real_data`).", "",
             "Evaluation only: released networks with their published weights, nothing trained or tuned. "
             "Means over the images of a group; masked values over the images with a non-empty mask "
             "`|I - T| > 5/255`. `d` columns: mean paired difference to the unchanged input (same images). "
             "LMSE: lower is better.", ""]
    if not summary.get("complete", False):
        lines += [f"**Partial run** (`--limit` values of the parts: {summary.get('limit_per_subset')}).", ""]
    lines += ["## Methods", "",
              "| Method | Description | Precision (images fp16 / fp32) | Pad multiple | Parameters (M) | "
              "Runtime per real image (s, mean) | Peak VRAM allocated / reserved (MB) | Maps |",
              "|---|---|---|---:|---:|---:|---:|---|"]
    for m, e in summary.get("methods", {}).items():
        pu = e.get("precision_used", {})
        lines.append(f"| {m} | {e.get('label', '')} | {pu.get('fp16', 0)} / {pu.get('fp32', 0)} | "
                     f"{e.get('pad_multiple', '')} | {_f((e.get('n_params') or float('nan')) / 1e6, 1)} | "
                     f"{_f(e.get('runtime_s_per_image', {}).get('real', {}).get('mean'), 3)} | "
                     f"{_f(e.get('peak_vram_allocated_mb'), 0)} / {_f(e.get('peak_vram_reserved_mb'), 0)} | "
                     f"{', '.join(e.get('map_kinds', [])) or '-'} |")
    lines.append("")
    for name, blk in summary.get("groups", {}).items():
        synthetic = name == SYNTHETIC_SUBSET
        lines += [f"## {name}", "",
                  f"{blk.get('n_images_listed')} image(s); mean mask fraction {_f(blk.get('mean_mask_fraction'), 3)}.", ""]
        cols = ["n", "PSNR_masked", "d PSNR_masked", "PSNR", "d PSNR", "SSIM_masked", "SSIM", "d SSIM", "SI", "NCC",
                "LMSE", "PSNR_outside", "failed"]
        lines += ["| Method | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
        for m, e in blk["methods"].items():
            mt, d = e["metrics"], e["delta_vs_input"]
            lines.append(f"| {m} | {e['n_images']} | {_f(mt['PSNR_masked']['mean'])} | "
                         f"{_f(d['PSNR_masked']['mean'], 2, True)} | {_f(mt['PSNR']['mean'])} | "
                         f"{_f(d['PSNR']['mean'], 2, True)} | {_f(mt['SSIM_masked']['mean'], 4)} | "
                         f"{_f(mt['SSIM']['mean'], 4)} | {_f(d['SSIM']['mean'], 4, True)} | {_f(mt['SI']['mean'], 4)} | "
                         f"{_f(mt['NCC']['mean'], 4)} | {_f(mt['LMSE']['mean'], 4)} | "
                         f"{_f(mt['PSNR_outside']['mean'])} | {e['n_failed']} |")
        lines.append("")
        lines += ["Medians: " + "; ".join(
            f"{m}: PSNR_masked {_f(e['metrics']['PSNR_masked']['median'])}, PSNR {_f(e['metrics']['PSNR']['median'])}, "
            f"SSIM {_f(e['metrics']['SSIM']['median'], 4)}" for m, e in blk["methods"].items()) + ".", ""]
        if synthetic:
            for suffix, title in (("", "legacy oracle `severity_abs`"), ("_pair", "pair target")):
                cols = [f"PSNR_{r}{suffix}" for r in REGIMES] + [f"SSIM_{r}{suffix}" for r in REGIMES]
                lines += [f"Severity strata ({title}; thresholds 0.25 / 0.60):", "",
                          "| Method | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
                for m, e in blk["methods"].items():
                    lines.append(f"| {m} | " + " | ".join(
                        _f(e["metrics"][c]["mean"], 2 if c.startswith("PSNR") else 4) for c in cols) + " |")
                lines.append("")
    ms = summary.get("maps", {})
    if ms.get("synthetic"):
        lines += ["## Maps against the oracle severity (synthetic test split)", "",
                  "`severity_metrics(map, s_rel, s_abs)`; means over the images where the value is defined. PLCC, "
                  "SROCC and AUROC do not depend on the scale of the map; RMSE, IoU and FP_clean compare an "
                  "uncalibrated network output with an absolute severity and are listed for completeness only.", "",
                  "| Map | Oracle | n | PLCC | SROCC | AUROC_high | RMSE | mIoU | FP_clean | map mean |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for lab, e in ms["synthetic"].items():
            for o, q in e["oracles"].items():
                lines.append(f"| {lab} ({e['map_kind']}) | {o} | {q['PLCC']['n']} | {_f(q['PLCC']['mean'], 3, True)} | "
                             f"{_f(q['SROCC']['mean'], 3, True)} | {_f(q['AUROC_high']['mean'], 3)} | "
                             f"{_f(q['RMSE']['mean'], 3)} | {_f(q['mIoU']['mean'], 3)} | {_f(q['FP_clean']['mean'], 3)} | "
                             f"{_f(e['map_mean'], 3)} |")
        lines.append("")
    if ms.get("sir2"):
        lines += ["## Maps against the blurred captured reflection (SIR2)", "",
                  f"Per image: PLCC and Spearman between the map and `G_{BLUR_SIGMA:g} * ||R||_2 / sqrt(3)` on a "
                  f"stride-{CORR_STRIDE} grid (the reference of `scripts/validate_severity_target.py`).", "",
                  "| Map | Group | n | PLCC mean | PLCC median | Spearman mean | Spearman median | "
                  "PLCC mean (sigma 2 / 8) | between-image Spearman of means |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for lab, e in ms["sir2"].items():
            for g, b in [("all", e["overall"])] + list(e["per_collection"].items()):
                lines.append(f"| {lab} ({e['map_kind']}) | {g} | {b['plcc']['n']} | {_f(b['plcc']['mean'], 3, True)} | "
                             f"{_f(b['plcc']['median'], 3, True)} | {_f(b['spearman']['mean'], 3, True)} | "
                             f"{_f(b['spearman']['median'], 3, True)} | "
                             f"{_f(b['other_sigma']['2']['plcc']['mean'], 3, True)} / "
                             f"{_f(b['other_sigma']['8']['plcc']['mean'], 3, True)} | "
                             f"{_f(b.get('between_image_spearman_of_means'), 3, True)} |")
        lines.append("")
    fails = summary.get("failures", [])
    lines += ["## Failures", "", f"{len(fails)} failed image(s)."
              + ("" if not fails else " " + "; ".join(f"{f['method']} {f['subset']}/{f['image_id']}: {f['error']}"
                                                      for f in fails[:40])), ""]
    sk = summary.get("skipped_size_mismatch", [])
    if sk:
        lines += [f"{len(sk)} listed pair(s) skipped because mixture and transmission differ in size.", ""]
    return "\n".join(lines)


def torch_header(device=None) -> Dict[str, Any]:
    import torch
    import torchvision
    h = {"version": torch.__version__, "torchvision": torchvision.__version__, "cuda_build": torch.version.cuda,
         "cuda_available": bool(torch.cuda.is_available()), "device": str(device) if device is not None else None,
         "device_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
         "cpu_threads": torch.get_num_threads()}
    return h


def assemble(out_dir: Path, device=None) -> Dict[str, Any]:
    """Rebuild the CSV, JSON and Markdown files of ``out_dir`` from all its parts."""
    import scipy
    import skimage
    parts = load_parts(out_dir)
    if not parts:
        raise SystemExit(f"no parts under {Path(out_dir) / 'parts'}")
    header = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "torch": torch_header(device),
              "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                           "skimage": skimage.__version__}}
    summary, rows = summarise(parts, header)
    out_dir = Path(out_dir)
    write_csv(out_dir / "real_per_image.csv", rows["real"], REAL_FIELDS)
    write_csv(out_dir / "synthetic_per_image.csv", rows["synthetic"], SYN_FIELDS)
    write_csv(out_dir / "map_metrics_synthetic.csv", rows["map_synthetic"], MAP_SYN_FIELDS)
    write_csv(out_dir / "map_metrics_sir2.csv", rows["map_sir2"], MAP_SIR2_FIELDS)
    write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(summary_markdown(summary) + "\n")
    return summary


# ====================================================================================================================
# fp16 against fp32 (calibration split only; no ground truth involved)
# ====================================================================================================================
def precision_check(adapter: Adapter, device, calib_root: os.PathLike, n_images: int) -> Dict[str, Any]:
    """Outputs under fp16 autocast against fp32 on ``n_images`` evenly spaced images of the synthetic
    **calibration** split, at 256 px and bicubically enlarged to 512 px (the real-photo tensor size).

    Only the agreement of the two outputs is measured (no reference image), so nothing is selected on a
    score.  ``ok`` = every fp16 output finite, PSNR(fp16, fp32) >= 45 dB and maximum absolute difference of
    the transmission <= 0.05."""
    import cv2
    import torch
    from rsgar.physics_synthesis import SyntheticReflectionDataset
    ds = SyntheticReflectionDataset(calib_root)
    k = min(len(ds), max(1, int(n_images)))
    idx = sorted({int(round(i * (len(ds) - 1) / max(1, k - 1))) for i in range(k)}) if k > 1 else [0]
    rows = []
    for i in idx:
        img = ds[i]["mixture"]
        for side in (img.shape[0], 512):
            im = img if side == img.shape[0] else np.clip(cv2.resize(img, (side, side), interpolation=cv2.INTER_CUBIC),
                                                          0, 1).astype(np.float32)
            res = {}
            for prec in ("fp16", "fp32"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                padded, hw = pad_to_multiple(im, adapter.multiple)
                x = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1)[None].to(device)
                t0 = time.perf_counter()
                try:
                    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                         enabled=(prec == "fp16")):
                        t, maps = adapter.forward(x)
                    torch.cuda.synchronize()
                    res[prec] = {"t": t.float().cpu().numpy(),
                                 "maps": {q: v.float().cpu().numpy() for q, v in maps.items()},
                                 "s": time.perf_counter() - t0, "vram": torch.cuda.max_memory_allocated() / 2 ** 20}
                    del t, maps
                except Exception as err:
                    if not _is_oom(err):
                        raise
                    res[prec] = None
                del x
            row = {"image": ds.ids[i], "side": side, "oom_fp16": res["fp16"] is None, "oom_fp32": res["fp32"] is None}
            for prec in ("fp16", "fp32"):
                if res[prec] is not None:
                    row[f"seconds_{prec}"] = round(res[prec]["s"], 4)
                    row[f"peak_vram_mb_{prec}"] = round(res[prec]["vram"], 1)
                    row[f"finite_{prec}"] = bool(np.isfinite(res[prec]["t"]).all()) and all(
                        bool(np.isfinite(v).all()) for v in res[prec]["maps"].values())
            if res["fp16"] is not None and res["fp32"] is not None:
                ac = np.clip(np.nan_to_num(res["fp32"]["t"]), 0, 1)
                bc = np.clip(np.nan_to_num(res["fp16"]["t"]), 0, 1)
                mse = float(np.mean((ac - bc) ** 2))
                row.update({"max_abs_diff": float(np.max(np.abs(ac - bc))), "mean_abs_diff": float(np.mean(np.abs(ac - bc))),
                            "psnr_fp16_vs_fp32": float(10 * np.log10(1.0 / max(mse, 1e-12))),
                            "map_max_abs_diff": {q: float(np.max(np.abs(np.nan_to_num(res["fp32"]["maps"][q])
                                                                        - np.nan_to_num(res["fp16"]["maps"][q]))))
                                                 for q in res["fp32"]["maps"]}})
            rows.append(row)
    both = [r for r in rows if "psnr_fp16_vs_fp32" in r]
    ok = (bool(both) and not any(r["oom_fp16"] for r in rows) and all(r.get("finite_fp16", False) for r in rows)
          and all(r["psnr_fp16_vs_fp32"] >= 45.0 and r["max_abs_diff"] <= 0.05 for r in both))

    def peak(prec):
        v = [r[f"peak_vram_mb_{prec}"] for r in rows if f"peak_vram_mb_{prec}" in r]
        return max(v) if v else None
    return {"method": adapter.name, "split": _rel(calib_root), "n_images": len(idx), "ok": ok,
            "criterion": "fp16 never out of memory and always finite; where fp32 also ran: PSNR(fp16, fp32) >= 45 dB "
                         "and max |diff| <= 0.05 (clipped transmissions)",
            "n_compared": len(both), "n_oom_fp32": sum(r["oom_fp32"] for r in rows),
            "n_oom_fp16": sum(r["oom_fp16"] for r in rows),
            "min_psnr_fp16_vs_fp32": min((r["psnr_fp16_vs_fp32"] for r in both), default=None),
            "max_abs_diff": max((r["max_abs_diff"] for r in both), default=None),
            "max_peak_vram_mb": {"fp32": peak("fp32"), "fp16": peak("fp16")}, "per_image": rows}


# ====================================================================================================================
# Main
# ====================================================================================================================
def available_methods() -> Dict[str, Optional[str]]:
    """``{method: None or the reason it cannot run}``."""
    return {name: cls().unavailable_reason() for name, cls in ADAPTERS.items()}


def parse_args(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=None, choices=list(ADAPTERS),
                    help="methods to run (default: input and every method whose files are present)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    help=f"datasets to run: {', '.join(DATASETS)}, or the name of any other pair folder under "
                         "--data-real (e.g. openrr_dev under data/real_train)")
    ap.add_argument("--limit", type=int, default=0, help="first N images per subset (0 = all); for smoke runs")
    ap.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE,
                    help="real photographs: longer side at most N px (0 = native), as scripts/run_real_eval.py")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="auto", help="auto, cuda, cuda:0 or cpu")
    ap.add_argument("--no-save-maps", action="store_true", help="do not write the map PNGs")
    ap.add_argument("--save-outputs", action="store_true", help="also write the restored images (8-bit PNG)")
    ap.add_argument("--precision", default="auto", choices=("auto", "fp16", "fp32"),
                    help="auto = the method's default (fp16 unless its adapter says fp32)")
    ap.add_argument("--data-real", default=str(ROOT / "data" / "real"))
    ap.add_argument("--data-synthetic", default=str(ROOT / "data" / "synthetic" / "test"))
    ap.add_argument("--min-free-mb", type=float, default=DEFAULT_MIN_FREE_MB,
                    help="wait while MemAvailable is below this before every model load and dataset (0 = off)")
    ap.add_argument("--vram-cap-mb", type=float, default=DEFAULT_VRAM_CAP_MB,
                    help="cap of this process's CUDA memory (0 = no cap)")
    ap.add_argument("--assemble-only", action="store_true", help="only rebuild the summary files from the parts")
    ap.add_argument("--precision-check", type=int, default=0, metavar="N",
                    help="only compare fp16 with fp32 on N images of the calibration split "
                         "(writes precision_check.json)")
    ap.add_argument("--data-calib", default=str(ROOT / "data" / "synthetic" / "calib"))
    ap.add_argument("--synthetic-subset", default=SYNTHETIC_SUBSET,
                    help="subset label of the synthetic rows and output folders (e.g. synthetic_calib when "
                         "--data-synthetic points at the calibration split)")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    global SYNTHETIC_SUBSET
    SYNTHETIC_SUBSET = args.synthetic_subset
    out_dir = Path(args.out_dir)
    import torch
    torch.set_num_threads(min(MAX_CPU_THREADS, torch.get_num_threads()))
    try:
        import cv2
        cv2.setNumThreads(2)
    except Exception:
        pass
    if args.assemble_only:
        summary = assemble(out_dir)
        print(summary_markdown(summary))
        return 0
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        if args.vram_cap_mb and args.vram_cap_mb > 0:
            total = torch.cuda.get_device_properties(device).total_memory / 2 ** 20
            torch.cuda.set_per_process_memory_fraction(min(1.0, float(args.vram_cap_mb) / total), device)
    avail = available_methods()
    methods = args.methods or [m for m, why in avail.items() if why is None]
    for m in methods:
        if avail[m] is not None:
            raise SystemExit(f"method '{m}' is not available: {avail[m]} (see docs/DEEP_BASELINES.md)")
    methods = _order(methods, METHOD_ORDER)
    for m, why in avail.items():
        if why is not None:
            print(f"[deep] method '{m}' not available: {why}", flush=True)

    checks = {}
    for m in methods:
        adapter = ADAPTERS[m]()
        wait_for_memory(args.min_free_mb, what=f"loading {m}")
        t0 = time.perf_counter()
        adapter.load(device)
        if not args.precision_check:                                   # the check needs fp32 weights for both runs
            adapter.set_precision(resolve_precision(adapter, args.precision, device))
        if device.type == "cuda" and m != INPUT:                       # warm-up, not timed
            infer(adapter, np.zeros((64, 64, 3), np.float32), device, resolve_precision(adapter, args.precision, device))
        print(f"[deep] {m}: loaded in {time.perf_counter() - t0:.1f} s "
              f"({(adapter.n_params() or 0) / 1e6:.1f} M parameters)", flush=True)
        if args.precision_check:
            if device.type != "cuda" or m == INPUT:
                continue
            checks[m] = precision_check(adapter, device, args.data_calib, args.precision_check)
            c = checks[m]
            print(f"[deep] {m}: fp16 vs fp32 ok={c['ok']} compared {c['n_compared']} (fp32 OOM {c['n_oom_fp32']}, "
                  f"fp16 OOM {c['n_oom_fp16']}), min PSNR {_f(c['min_psnr_fp16_vs_fp32'], 1)} dB, max |diff| "
                  f"{_f(c['max_abs_diff'], 4)}, peak VRAM {c['max_peak_vram_mb']}", flush=True)
        else:
            for dataset in args.datasets:
                part = run_part(adapter, dataset, args, device)
                write_json(part_path(out_dir, m, dataset), part)
                meta = part["meta"]
                print(f"[deep] {m} {dataset}: {meta['n_ok']} ok, {meta['n_failed']} failed, {meta['elapsed_s']:.0f} s, "
                      f"peak VRAM {meta['peak_vram_allocated_mb']} MB", flush=True)
        del adapter
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.precision_check:
        path = out_dir / "precision_check.json"
        old = {}
        if path.is_file():
            with open(path) as f:
                old = json.load(f).get("methods", {})
        write_json(path, {"created": datetime.datetime.now().isoformat(timespec="seconds"),
                          "torch": torch_header(device), "methods": {**old, **checks}})
        print(f"[deep] wrote {_rel(path)}")
        return 0
    summary = assemble(out_dir, device)
    print(summary_markdown(summary))
    print(f"[deep] wrote {_rel(out_dir)}/ (real_per_image.csv, synthetic_per_image.csv, map_metrics_synthetic.csv, "
          f"map_metrics_sir2.csv, summary.json, summary.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
