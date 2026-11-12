#!/usr/bin/env python3
r"""Train the learned severity estimator (plan step 10) – ``rsgar.learned_severity.SeverityUNet``.

Run with the GPU environment (``docs/GPU_SETUP.md``)::

    .venv-gpu/bin/python scripts/train_severity_net.py                       # the real run
    .venv-gpu/bin/python scripts/train_severity_net.py --epochs 2 --limit 48 --out /tmp/smoke   # smoke run

Data hygiene
============
The only data this script reads is ``data/synthetic/calib`` (it refuses any other ``--data`` folder).  The
test split, the test negatives, the held-out families and the real photographs are never opened.

Target
======
``rsgar.severity_target.pair_severity_target(mixture, transmission)`` with its documented defaults, computed
once per calibration pair and cached under ``models/severity_calib_cache/`` (uint8 mixtures, uint16 targets;
about 0.5 GB).

Split
=====
15 % of the *sources* (``transmission_source`` of ``meta.json``, equal to ``source_id``) are held out for
validation with ``rsgar.learned_severity.source_grouped_split`` (seed ``--seed``); no source is in both
parts.  The split is written to ``split.json``.  Limitation that the split cannot remove: the *reflection*
layer of a training image may come from a photograph that is the transmission of a validation image.

Loss (fixed before training)
============================
With the logit ``z``, ``p = sigmoid(z)`` and the target ``y`` in ``[0, 1]``::

    L = BCE(z, y)  +  l1_weight * sum(w(y) * |p - y|) / sum(w(y)),        w(y) = 1 + tail_weight * y

* The soft-target binary cross-entropy is a proper scoring rule: its minimiser is the conditional mean of
  the target, i.e. a map that is calibrated in absolute value (the oracle-gap diagnostic attributes most of
  the gap of the classical estimator to calibration, ``results/diagnostics/oracle_gap.md``).
* The second term is the tail-aware one: an absolute error weighted by ``1 + tail_weight * y`` (default
  ``tail_weight = 4``: a pixel of severity 0.6 counts 3.4 times, a saturated one 5 times as much as a clean
  pixel).  High-severity pixels are a small share of the data; without the weight a regressor is free to
  compress the upper tail.  The weight depends on the target only and is continuous, so it introduces no
  threshold artefact at the regime boundaries.

Two values of ``tail_weight`` were trained (run of 2026-11-12): 4, the value fixed first, and 1.  A six-epoch
pilot with ``tail_weight = 4`` showed what the weight costs: the weighted absolute error pulls the prediction
towards the upper part of the conditional distribution, and on the validation sources a predicted 0.55 went
with a mean target of 0.36.  Recall and calibration cannot both be had from an uncertain estimate, so the
milder weight was trained as a second variant, with the same seed, split, schedule and time budget, and the
choice between the two is made downstream, by the project's operating-point rule on the validation sources
of the calibration split (``scripts/eval_learned_severity.py --parts select --candidates ...``: an
admissible setting before a fallback, then the higher mean validation PSNR).  Both runs are kept under
``results/learned_severity/variants/``.

Augmentation: random ``--crop`` x ``--crop`` crop of the 256 x 256 image and a random element of the
dihedral group (horizontal / vertical flip, transposition), applied identically to image and target (the
target is built from isotropic filters, so it commutes with these operations).  No photometric change: the
target is defined on encoded values.

Model selection (fixed before training)
=======================================
After every epoch the model is run on the full 256 x 256 validation images.  The checkpoint that is kept
is the one with the **lowest validation balanced MAE**::

    balanced MAE = (MAE_low + MAE_med + MAE_high) / 3

where the three strata are those of ``rsgar.evaluation.metrics.regime_masks`` applied to the target
(``y < 0.25``, ``0.25 <= y < 0.60``, ``y >= 0.60``) and each MAE is the mean absolute error over all
validation pixels of the stratum.  Reason: unlike PLCC / SROCC it is not invariant to a monotone rescaling,
so it rewards calibration in absolute value, and unlike the plain MAE it is not dominated by the clean
pixels.  PLCC, SROCC and AUROC-high are logged every epoch but do not enter the selection.  Nothing outside
the calibration split takes part.

Outputs
=======
Default locations (``--out DIR`` puts *everything*, including the model, into ``DIR`` instead):

* ``models/severity_unet.pt`` – state dict + JSON config (``rsgar.learned_severity.load_severity_model``);
* ``results/learned_severity/split.json``, ``train_log.csv``, ``training_curves.png``, ``train_config.json``.

Resource limits built in: ``torch.set_num_threads(4)``, no data-loader workers, a cap on the CUDA memory
this process may allocate (``--vram-cap-gb``), a time budget that the learning-rate schedule follows (``--max-minutes``) and a wait while
``MemAvailable`` is below 2000 MB before the heavy steps.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CALIB_DIR = ROOT / "data" / "synthetic" / "calib"
DEFAULT_MODEL = ROOT / "models" / "severity_unet.pt"
DEFAULT_RESULTS = ROOT / "results" / "learned_severity"
DEFAULT_CACHE = ROOT / "models" / "severity_calib_cache"
MIN_AVAILABLE_MB = 2000
TAU1, TAU2 = 0.25, 0.60               # regime thresholds of the default config (regime_masks)
SELECTION_CRITERION = ("lowest validation balanced MAE = mean of the mean absolute errors inside the three "
                       "target strata y < 0.25, 0.25 <= y < 0.60, y >= 0.60 (pixels pooled over the validation "
                       "images of the calibration split)")
LOSS_DESCRIPTION = ("BCE(z, y) + l1_weight * sum(w |sigmoid(z) - y|) / sum(w), w = 1 + tail_weight * y "
                    "(soft-target binary cross-entropy plus a tail-weighted absolute error)")
LOG_FIELDS = ("epoch", "lr", "train_loss", "train_bce", "train_tail_l1", "val_loss", "val_bce", "val_tail_l1",
              "val_balanced_mae", "val_mae_low", "val_mae_med", "val_mae_high", "val_rmse", "val_plcc",
              "val_srocc", "val_auroc_high", "val_auroc_high_pooled", "val_recall_high", "val_fp_clean",
              "val_bias_low", "val_bias_med", "val_bias_high", "val_n_plcc", "val_n_auroc", "epoch_seconds",
              "is_best")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def available_mb() -> Optional[float]:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def wait_for_memory(what: str, min_mb: float = MIN_AVAILABLE_MB, poll_s: float = 60.0) -> float:
    """Block while ``MemAvailable`` is below ``min_mb`` (checked every ``poll_s`` seconds).  Returns the
    seconds waited."""
    waited = 0.0
    while True:
        mb = available_mb()
        if mb is None or mb >= min_mb:
            return waited
        print(f"[memory] {mb:.0f} MB available < {min_mb:.0f} MB before '{what}'; sleeping {poll_s:.0f} s",
              flush=True)
        time.sleep(poll_s)
        waited += poll_s


def _clean_json(o):
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_clean_json(obj), f, indent=1)


def _rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def gpu_process_mb() -> Optional[float]:
    """Memory of this process as ``nvidia-smi`` reports it (CUDA context included), in MiB."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            pid, mem = [x.strip() for x in line.split(",")[:2]]
            if int(pid) == os.getpid():
                return float(mem)
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------
# data: calibration split only
# --------------------------------------------------------------------------
def check_calibration_dir(data: os.PathLike) -> Path:
    """The training data folder; anything but ``data/synthetic/calib`` of this project is refused."""
    p = Path(data).resolve()
    if p != CALIB_DIR.resolve():
        raise SystemExit(f"refusing to train on {p}: training and model selection use {CALIB_DIR} only")
    if not p.is_dir():
        raise SystemExit(f"calibration split not found: {p}")
    return p


def list_calibration(data: Path) -> List[Dict]:
    """Index of the calibration split from the ``meta.json`` files (no image is decoded)."""
    rows = []
    for d in sorted(q for q in data.iterdir() if (q / "meta.json").exists()):
        with open(d / "meta.json") as f:
            meta = json.load(f)
        src = meta.get("transmission_source", meta.get("source_id"))
        if src is None:
            raise SystemExit(f"{d}: meta.json has neither transmission_source nor source_id")
        rows.append({"id": d.name, "source": str(src), "source_id": str(meta.get("source_id", src)),
                     "clean": bool(meta.get("clean", False)), "negative_kind": str(meta.get("negative_kind") or ""),
                     "reflection_source": str(meta.get("reflection_source") or "")})
    if not rows:
        raise SystemExit(f"no samples under {data}")
    return rows


def build_or_load_cache(data: Path, index: Sequence[Dict], cache_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """``(mixtures uint8 N x H x W x 3, targets uint16 N x H x W)`` of the whole calibration split.

    The target is ``pair_severity_target(mixture, transmission)`` (defaults), stored as ``round(65535 * S)``.
    The cache is rebuilt when the list of sample ids or the target parameters differ from the stored ones."""
    from rsgar.physics_synthesis import read_image
    from rsgar.severity_target import DEFAULT_PARAMS, pair_severity_target
    ids = [r["id"] for r in index]
    fp = {"ids": ids, "target": "rsgar.severity_target.pair_severity_target", "params": dict(DEFAULT_PARAMS),
          "data": _rel(data)}
    meta_path = cache_dir / "index.json"
    if meta_path.exists() and (cache_dir / "mixtures.npy").exists() and (cache_dir / "targets.npy").exists():
        with open(meta_path) as f:
            old = json.load(f)
        if old.get("ids") == ids and old.get("params") == _clean_json(fp["params"]) and old.get("data") == fp["data"]:
            # memory-mapped: the pages are file-backed and shared, not private memory of this process
            return (np.load(cache_dir / "mixtures.npy", mmap_mode="r"),
                    np.load(cache_dir / "targets.npy", mmap_mode="r"))
        print("[cache] stale cache, rebuilding", flush=True)
    wait_for_memory("building the target cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    first = read_image(data / ids[0] / "mixture.png")
    h, w = first.shape[:2]
    mix = np.zeros((len(ids), h, w, 3), np.uint8)
    tgt = np.zeros((len(ids), h, w), np.uint16)
    t0 = time.perf_counter()
    for i, name in enumerate(ids):
        m = read_image(data / name / "mixture.png")
        t = read_image(data / name / "transmission.png")
        if m.shape != (h, w, 3) or t.shape != m.shape:
            raise SystemExit(f"{name}: unexpected image shape {m.shape} / {t.shape}")
        s = pair_severity_target(m, t)
        mix[i] = np.clip(np.rint(m * 255.0), 0, 255).astype(np.uint8)
        tgt[i] = np.clip(np.rint(s.astype(np.float64) * 65535.0), 0, 65535).astype(np.uint16)
        if (i + 1) % 250 == 0:
            print(f"[cache] {i + 1}/{len(ids)} targets ({time.perf_counter() - t0:.0f} s)", flush=True)
    np.save(cache_dir / "mixtures.npy", mix)
    np.save(cache_dir / "targets.npy", tgt)
    write_json(meta_path, {**fp, "n": len(ids), "shape": [h, w], "created": datetime.datetime.now().isoformat(
        timespec="seconds"), "mixtures": "uint8 RGB", "targets": "uint16 = round(65535 * S)"})
    return mix, tgt


def augment_batch(mix: np.ndarray, tgt: np.ndarray, idx: np.ndarray, crop: int, rng: np.random.Generator
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Random crop + random dihedral transform per sample.  Returns ``(uint8 B x crop x crop x 3,
    uint16 B x crop x crop)``."""
    h, w = mix.shape[1:3]
    c = min(int(crop), h, w)
    xs = np.empty((len(idx), c, c, 3), np.uint8)
    ys = np.empty((len(idx), c, c), np.uint16)
    for b, i in enumerate(idx):
        y0 = int(rng.integers(0, h - c + 1))
        x0 = int(rng.integers(0, w - c + 1))
        x = mix[i, y0:y0 + c, x0:x0 + c]
        y = tgt[i, y0:y0 + c, x0:x0 + c]
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        if rng.random() < 0.5:
            x, y = x[::-1], y[::-1]
        if rng.random() < 0.5:
            x, y = x.transpose(1, 0, 2), y.transpose(1, 0)
        xs[b], ys[b] = x, y
    return xs, ys


# --------------------------------------------------------------------------
# validation metrics (NumPy; the same definitions as the evaluation script)
# --------------------------------------------------------------------------
def validation_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """``pred`` / ``target``: float32 ``N x H x W``.  Per-image PLCC / SROCC / AUROC-high / RMSE from
    ``rsgar.evaluation.metrics.severity_metrics`` (mean over the images where they are defined) and the
    pooled-pixel quantities of the selection rule."""
    from rsgar.evaluation import metrics as M
    per = [M.severity_metrics(p, t, t, TAU1, TAU2) for p, t in zip(pred, target)]

    def mean(key):
        v = np.asarray([r[key] for r in per], np.float64)
        v = v[np.isfinite(v)]
        return (float(v.mean()) if v.size else float("nan")), int(v.size)
    plcc, n_plcc = mean("PLCC")
    srocc, _ = mean("SROCC")
    auroc, n_auroc = mean("AUROC_high")
    err = pred - target
    strata = {"low": target < TAU1, "med": (target >= TAU1) & (target < TAU2), "high": target >= TAU2}
    out = {"val_plcc": plcc, "val_srocc": srocc, "val_auroc_high": auroc, "val_n_plcc": n_plcc,
           "val_n_auroc": n_auroc, "val_rmse": float(np.sqrt(np.mean(err.astype(np.float64) ** 2)))}
    maes = []
    for k, m in strata.items():
        n = int(m.sum())
        out[f"val_mae_{k}"] = float(np.abs(err[m]).mean()) if n else float("nan")
        out[f"val_bias_{k}"] = float(err[m].mean()) if n else float("nan")
        if n:
            maes.append(out[f"val_mae_{k}"])
    out["val_balanced_mae"] = float(np.mean(maes))
    hi = strata["high"]
    out["val_recall_high"] = float((pred[hi] >= TAU2).mean()) if hi.any() else float("nan")
    out["val_fp_clean"] = M.clean_fp_rate(pred, target)
    sub = (slice(None), slice(None, None, 4), slice(None, None, 4))
    out["val_auroc_high_pooled"] = M.auroc(pred[sub], target[sub] >= TAU2)
    return out


def reliability_table(pred: np.ndarray, target: np.ndarray, bins: int = 10) -> Dict:
    """Calibration of the absolute value: per bin of the prediction, the mean prediction and the mean target."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(pred.ravel(), edges[1:-1]), 0, bins - 1)
    p, t = pred.ravel().astype(np.float64), target.ravel().astype(np.float64)
    n = np.bincount(which, minlength=bins).astype(np.float64)
    mp = np.bincount(which, weights=p, minlength=bins) / np.maximum(n, 1)
    mt = np.bincount(which, weights=t, minlength=bins) / np.maximum(n, 1)
    rows = [{"bin": f"[{edges[b]:.1f}, {edges[b + 1]:.1f}{']' if b == bins - 1 else ')'}", "n_pixels": int(n[b]),
             "mean_prediction": float(mp[b]) if n[b] else None, "mean_target": float(mt[b]) if n[b] else None}
            for b in range(bins)]
    ece = float(np.sum(n / n.sum() * np.abs(mp - mt)))
    return {"bins": rows, "expected_calibration_error": ece, "mean_prediction": float(p.mean()),
            "mean_target": float(t.mean()),
            "definition": "pixels of the validation images binned by the predicted severity; ECE = sum over bins "
                          "of (pixel share) * |mean prediction - mean target|"}


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------
def plot_curves(rows: Sequence[Dict], best_epoch: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surface, ink, muted, grid = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3de"
    c1, c2, c3, c4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"       # categorical slots 1-4, fixed order
    ep = [r["epoch"] for r in rows]

    def col(k):
        return [float("nan") if r.get(k) is None else float(r[k]) for r in rows]
    panels = [
        ("Loss (BCE + tail-weighted L1)", [("train", "train_loss", c1), ("validation", "val_loss", c2)], False),
        ("Validation MAE by target stratum (selection: balanced)",
         [("balanced", "val_balanced_mae", c1), ("low (y < 0.25)", "val_mae_low", c2),
          ("medium", "val_mae_med", c3), ("high (y >= 0.60)", "val_mae_high", c4)], False),
        ("Validation ranking (per-image mean)",
         [("PLCC", "val_plcc", c1), ("SROCC", "val_srocc", c2), ("AUROC-high", "val_auroc_high", c3)], True),
        ("Validation high-regime recall and clean-pixel FP rate (pooled pixels)",
         [("recall, y >= 0.60 and p >= 0.60", "val_recall_high", c1),
          ("FP, y < 0.10 and p > 0.17", "val_fp_clean", c2)], True),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=surface)
    for ax, (title, series, unit) in zip(axes.ravel(), panels):
        ax.set_facecolor(surface)
        for label, key, color in series:
            ax.plot(ep, col(key), color=color, lw=2, label=label)
        ax.axvline(best_epoch, color=muted, lw=1, ls=(0, (4, 3)))
        ax.annotate(f"selected epoch {best_epoch}", (best_epoch, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(4, -12), textcoords="offset points", color=muted, fontsize=8)
        ax.set_title(title, color=ink, fontsize=10, loc="left")
        ax.set_xlabel("epoch", color=muted, fontsize=9)
        if unit:
            ax.set_ylim(-0.02, 1.02)
        ax.grid(True, color=grid, lw=0.8)
        ax.tick_params(colors=muted, labelsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
        leg = ax.legend(frameon=False, fontsize=8, labelcolor=ink)
        leg.set_zorder(5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=surface)
    plt.close(fig)


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def train(args) -> Dict:
    import torch
    import torch.nn.functional as F

    from rsgar import learned_severity as LS

    t_start = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False

    data = check_calibration_dir(args.data)
    if args.out:
        out_dir = Path(args.out)
        model_path = out_dir / "severity_unet.pt"
    else:
        out_dir, model_path = DEFAULT_RESULTS, DEFAULT_MODEL
    if args.model:
        model_path = Path(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    index = list_calibration(data)
    mix, tgt = build_or_load_cache(data, index, Path(args.cache))
    if args.limit and args.limit > 0:
        index, mix, tgt = index[:args.limit], mix[:args.limit], tgt[:args.limit]
    sources = [r["source"] for r in index]
    split = LS.source_grouped_split(sources, args.val_fraction, args.seed)
    tr_idx, va_idx = np.asarray(split["train_idx"]), np.asarray(split["val_idx"])
    overlap = sorted(set(split["train_sources"]) & set(split["val_sources"]))
    assert not overlap, f"source overlap: {overlap}"
    refl_cross = sorted({index[i]["reflection_source"] for i in tr_idx} & set(split["val_sources"]) - {""})
    write_json(out_dir / "split.json", {
        "data": _rel(data), "n_images": len(index), "grouping_key": "transmission_source (== source_id)",
        "seed": args.seed, "val_fraction_of_sources": args.val_fraction, "limit": args.limit or None,
        "n_sources": split["n_sources"], "n_train_sources": len(split["train_sources"]),
        "n_val_sources": len(split["val_sources"]), "n_train_images": int(len(tr_idx)),
        "n_val_images": int(len(va_idx)), "source_overlap": overlap,
        "n_train_clean": int(sum(index[i]["clean"] for i in tr_idx)),
        "n_val_clean": int(sum(index[i]["clean"] for i in va_idx)),
        "note": "sources are permuted with numpy.random.default_rng(seed) and the first round(fraction * n) are "
                "held out (rsgar.learned_severity.source_grouped_split); every image follows its source",
        "limitation": f"{len(refl_cross)} validation source(s) also occur as the reflection layer of a training "
                      "image (reflection_source); the grouping is by transmission source only",
        "train_sources": split["train_sources"], "val_sources": split["val_sources"],
        "train_ids": [index[i]["id"] for i in tr_idx], "val_ids": [index[i]["id"] for i in va_idx]})
    print(f"[split] {len(tr_idx)} train images / {len(split['train_sources'])} sources, {len(va_idx)} validation "
          f"images / {len(split['val_sources'])} sources", flush=True)

    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise SystemExit("--device cuda requested but CUDA is not available")
    total_gb = None
    if device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(args.vram_cap_gb) / total_gb))
        torch.cuda.reset_peak_memory_stats()

    mcfg = LS.model_config()
    model = LS.build_model(mcfg).to(device)
    n_params = LS.count_parameters(model)
    if n_params > LS.MAX_PARAMETERS:
        raise SystemExit(f"model has {n_params} parameters, above the limit of {LS.MAX_PARAMETERS}")
    y_mean = float(tgt[tr_idx].mean() / 65535.0)
    with torch.no_grad():                                 # start at the mean severity of the training targets
        model.head.bias.fill_(math.log(max(y_mean, 1e-4) / (1.0 - min(y_mean, 1.0 - 1e-4))))

    steps_per_epoch = max(1, len(tr_idx) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warm = min(total_steps // 10, 3 * steps_per_epoch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    budget_s = float(args.max_minutes) * 60.0
    clock = {"t0": None}

    def progress(step: int) -> float:
        """Share of the run that is over: by steps, or by wall time when the machine is slower than planned
        (the GPU is shared), whichever is larger.  The cosine decay follows it, so the learning rate has
        reached its floor when the time budget ends."""
        q = (step - warm) / max(1, total_steps - warm)
        if clock["t0"] is not None and budget_s > 0:
            q = max(q, (time.perf_counter() - clock["t0"]) / budget_s)
        return float(min(1.0, max(0.0, q)))

    def lr_at(step: int) -> float:
        if step < warm:
            return args.lr * (step + 1) / max(1, warm)
        return args.lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress(step))))
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def loss_terms(logits, y):
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, y)
        w = 1.0 + args.tail_weight * y
        l1 = (w * (torch.sigmoid(logits) - y).abs()).sum() / w.sum()
        return bce + args.l1_weight * l1, bce, l1

    def to_device(xs: np.ndarray, ys: np.ndarray):
        x = torch.from_numpy(np.ascontiguousarray(xs)).to(device, non_blocking=True)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        y = torch.from_numpy(np.ascontiguousarray(ys).astype(np.float32)).to(device, non_blocking=True)
        return x, y.div_(65535.0)[:, None]

    val_target = tgt[va_idx].astype(np.float32) / 65535.0

    @torch.no_grad()
    def validate():
        model.eval()
        preds, sums, n = [], np.zeros(3), 0
        for s in range(0, len(va_idx), args.val_batch_size):
            b = va_idx[s:s + args.val_batch_size]
            x, y = to_device(mix[b], tgt[b])
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss, bce, l1 = loss_terms(logits, y)
            sums += np.array([loss.item(), bce.item(), l1.item()]) * len(b)
            n += len(b)
            preds.append(torch.sigmoid(logits.float())[:, 0].cpu().numpy())
        pred = np.concatenate(preds).astype(np.float32)
        return pred, {"val_loss": sums[0] / n, "val_bce": sums[1] / n, "val_tail_l1": sums[2] / n,
                      **validation_metrics(pred, val_target)}

    wait_for_memory("training")
    rng = np.random.default_rng(args.seed)
    rows: List[Dict] = []
    best = {"value": float("inf"), "epoch": 0, "metrics": None}
    stopped_early = None
    t_train = time.perf_counter()
    clock["t0"] = t_train
    step = 0
    log_path = out_dir / "train_log.csv"
    with open(log_path, "w", newline="") as f_log:
        writer = csv.DictWriter(f_log, fieldnames=LOG_FIELDS)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            order = rng.permutation(tr_idx)
            sums, n = np.zeros(3), 0
            for s in range(steps_per_epoch):
                b = order[s * args.batch_size:(s + 1) * args.batch_size]
                xs, ys = augment_batch(mix, tgt, b, args.crop, rng)
                x, y = to_device(xs, ys)
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(x)
                loss, bce, l1 = loss_terms(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                step += 1
                sums += np.array([loss.item(), bce.item(), l1.item()]) * len(b)
                n += len(b)
            _, vm = validate()
            is_best = vm["val_balanced_mae"] < best["value"]
            row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": sums[0] / n, "train_bce": sums[1] / n,
                   "train_tail_l1": sums[2] / n, **vm, "epoch_seconds": time.perf_counter() - t_ep,
                   "is_best": int(is_best)}
            rows.append(row)
            writer.writerow({k: row.get(k) for k in LOG_FIELDS})
            f_log.flush()
            if is_best:
                best = {"value": vm["val_balanced_mae"], "epoch": epoch, "metrics": dict(vm)}
                LS.save_severity_model(model_path, model, {**mcfg, "n_parameters": n_params,
                                                           "selected_epoch": epoch, "seed": args.seed,
                                                           "target": "rsgar.severity_target.pair_severity_target",
                                                           "trained_on": _rel(data)})
            print(f"[{epoch:3d}/{args.epochs}] loss {row['train_loss']:.4f} | val loss {vm['val_loss']:.4f} "
                  f"balMAE {vm['val_balanced_mae']:.4f} PLCC {vm['val_plcc']:.3f} SROCC {vm['val_srocc']:.3f} "
                  f"AUROC-hi {vm['val_auroc_high']:.3f} recall-hi {vm['val_recall_high']:.3f} "
                  f"FP {vm['val_fp_clean']:.3f} | {row['epoch_seconds']:.1f} s{' *' if is_best else ''}",
                  flush=True)
            if epoch < args.epochs and (time.perf_counter() - t_train) >= budget_s > 0:
                stopped_early = (f"time budget of {args.max_minutes} min used up after epoch {epoch} of "
                                 f"{args.epochs}; the learning-rate decay follows the wall time and had finished")
                print(f"[stop] {stopped_early}", flush=True)
                break
    train_seconds = time.perf_counter() - t_train
    peak_alloc = peak_reserved = smi_mb = None
    if device.type == "cuda":
        peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
        peak_reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
        smi_mb = gpu_process_mb()

    # the selected checkpoint, re-read from disk exactly as a user would read it
    model, saved_cfg = LS.load_severity_model(model_path, device)
    pred, vm = validate()
    assert abs(vm["val_balanced_mae"] - best["value"]) < 5e-3, "reloaded checkpoint does not reproduce the best epoch"
    rel = reliability_table(pred, val_target)

    bench = {}
    img = mix[va_idx[0]].astype(np.float32) / 255.0
    if device.type == "cuda":
        LS.predict_severity(img, model, device, amp=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            LS.predict_severity(img, model, device, amp=True)
        torch.cuda.synchronize()
        bench["gpu_fp16_256x256_ms"] = (time.perf_counter() - t0) / 20 * 1000
        gpu_fp32 = LS.predict_severity(img, model, device, amp=False)
    cpu_model, _ = LS.load_severity_model(model_path, "cpu")
    cpu_out = LS.predict_severity(img, cpu_model, "cpu")
    t0 = time.perf_counter()
    for _ in range(3):
        LS.predict_severity(img, cpu_model, "cpu")
    bench["cpu_4threads_256x256_ms"] = (time.perf_counter() - t0) / 3 * 1000
    if device.type == "cuda":
        bench["max_abs_diff_cpu_vs_gpu_fp32"] = float(np.abs(cpu_out - gpu_fp32).max())

    plot_curves(rows, best["epoch"], out_dir / "training_curves.png")
    record = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/train_severity_net.py", "argv": sys.argv[1:],
        "data": _rel(data), "data_note": "training and model selection use data/synthetic/calib only",
        "target": "rsgar.severity_target.pair_severity_target(mixture, transmission), default parameters",
        "seed": args.seed, "limit": args.limit or None,
        "model": {**mcfg, "n_parameters": n_params, "output_stride": model.stride, "file": _rel(model_path)},
        "hyperparameters": {"epochs": args.epochs, "epochs_run": len(rows), "batch_size": args.batch_size,
                            "crop": args.crop, "optimizer": "AdamW", "lr": args.lr,
                            "weight_decay": args.weight_decay, "schedule": "linear warm-up, then cosine to 1 % over max(step share, wall-time share "
                                        "of --max-minutes)", "max_minutes": args.max_minutes,
                            "warmup_steps": warm, "steps_per_epoch": steps_per_epoch, "grad_clip_norm": 5.0,
                            "amp_fp16": use_amp, "tail_weight": args.tail_weight, "l1_weight": args.l1_weight,
                            "val_fraction_of_sources": args.val_fraction,
                            "head_bias_init": "logit of the mean training target",
                            "augmentation": "random crop + random dihedral transform (h-flip, v-flip, transpose)"},
        "loss": LOSS_DESCRIPTION,
        "selection_criterion": SELECTION_CRITERION,
        "selection_data": "validation sources of the calibration split (split.json)",
        "split": {"n_train_images": int(len(tr_idx)), "n_val_images": int(len(va_idx)),
                  "n_train_sources": len(split["train_sources"]), "n_val_sources": len(split["val_sources"]),
                  "train_target_mean": y_mean},
        "best_epoch": best["epoch"], "best_validation": best["metrics"],
        "final_epoch_validation": {k: rows[-1][k] for k in rows[-1] if k.startswith("val_")},
        "validation_reliability": rel,
        "stopped_early": stopped_early,
        "wall_time_s": {"total": time.perf_counter() - t_start, "training_loop": train_seconds,
                        "mean_epoch": float(np.mean([r["epoch_seconds"] for r in rows]))},
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "vram": {"cap_gb": args.vram_cap_gb if device.type == "cuda" else None,
                 "peak_allocated_mb": peak_alloc, "peak_reserved_mb": peak_reserved,
                 "process_mb_nvidia_smi_end_of_training": smi_mb, "gpu_total_gb": total_gb},
        "inference_benchmark": bench,
        "versions": {"torch": torch.__version__, "cuda_build": torch.version.cuda, "numpy": np.__version__,
                     "python": sys.version.split()[0]},
        "files": {"model": _rel(model_path), "split": _rel(out_dir / "split.json"),
                  "log": _rel(log_path), "curves": _rel(out_dir / "training_curves.png"),
                  "cache": _rel(args.cache)},
    }
    write_json(out_dir / "train_config.json", record)
    print(f"[done] best epoch {best['epoch']} (validation balanced MAE {best['value']:.4f}); {n_params} "
          f"parameters; training loop {train_seconds / 60:.1f} min; peak VRAM reserved "
          f"{peak_reserved if peak_reserved is not None else float('nan'):.0f} MB; wrote {_rel(model_path)} and "
          f"{_rel(out_dir)}/", flush=True)
    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", default=str(CALIB_DIR), help="calibration split (no other folder is accepted)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N calibration images (0 = all)")
    ap.add_argument("--out", default=None,
                    help="write the model and every other output into this folder (default: models/severity_unet.pt "
                         "and results/learned_severity/)")
    ap.add_argument("--model", default=None,
                    help="path of the model file (default: <out>/severity_unet.pt with --out, else "
                         "models/severity_unet.pt); *.pt under models/ is git-ignored")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE), help="folder of the mixture / target cache")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-fraction", type=float, default=0.15, help="share of the sources held out")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--val-batch-size", type=int, default=16)
    ap.add_argument("--crop", type=int, default=224, help="training crop (a multiple of 16)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--tail-weight", type=float, default=4.0, help="w(y) = 1 + tail_weight * y in the L1 term")
    ap.add_argument("--l1-weight", type=float, default=1.0)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 autocast")
    ap.add_argument("--vram-cap-gb", type=float, default=1.1,
                    help="upper limit of the CUDA memory this process may allocate (the context adds ~0.3 GB)")
    ap.add_argument("--max-minutes", type=float, default=24.0,
                    help="time budget of the training loop: the cosine decay follows max(step share, time share) "
                         "and the loop ends after the epoch in which the budget is used up")
    a = ap.parse_args(argv)
    if a.crop % 16:
        raise SystemExit("--crop must be a multiple of 16")
    train(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
