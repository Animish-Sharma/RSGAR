#!/usr/bin/env python3
r"""Fine-tune the severity U-Net on real + synthetic pairs (``rsgar.learned_severity.SeverityUNet``).

Run with the GPU environment::

    .venv-gpu/bin/python -I scripts/train_severity_net_real.py --build-cache-only        # real targets (CPU)
    .venv-gpu/bin/python -I scripts/train_severity_net_real.py --run-name r1             # one fine-tuning run
    .venv-gpu/bin/python -I scripts/train_severity_net_real.py --run-name smoke --max-minutes 1 --steps 20

Data (and what is never read)
=============================
* **Synthetic**: the calibration cache of ``scripts/train_severity_net.py`` (``models/severity_calib_cache``:
  ``data/synthetic/calib`` mixtures and their ``pair_severity_target``), training ids of
  ``results/learned_severity/split.json`` only; its validation ids are monitored (retention), not selected on.
* **Real training pairs**: ``data/real_train/nature_train`` and ``data/real_train/zhang_train_pairs`` (built and
  de-duplicated against the test sets by ``scripts/prepare_real_train.py``), loaded with
  ``rsgar.real_data.load_pair(..., max_side=512)`` - the evaluation scale of the project - and labelled with
  ``rsgar.real_severity_target.real_severity_target`` (``DEFAULT_REAL_PARAMS``), cached under
  ``models/real_target_cache/``.
* **Real validation**: a fixed 20 % fold of the real training pairs, held out by contiguous index blocks
  (approximate scene grouping: consecutive captures of one session have neighbouring indices), plus
  ``data/real_train/openrr_dev`` (OpenRR-5k ``val_0001..val_0100``).
* Never read: ``data/real/{sir2,real20,nature}`` (test sets), ``openrr_gatecal`` / ``openrr_test`` (OpenRR
  indices 101-300), the synthetic test split.  :func:`guard_folder` refuses them.

Validation fold
===============
Per dataset the pairs are sorted in natural order of their name (Nature-train: ``<session>_<index>`` sorted by
session, then index; Zhang: by index), cut into blocks of ``--block-size`` consecutive pairs (default 6), and
every fifth block starting with the third is held out (blocks 2, 7, 12, ...): about 20 %, spread over the index
range.  Written to ``<out>/real_split.json``.

Training
========
Starts from ``--init`` (default ``models/severity_unet.pt``, the synthetic-only model).  Every step makes one
forward / backward pass on a **synthetic sub-batch** (``--batch-syn`` crops of 256 x 256, the size of the
calibration images) and one on a **real sub-batch** (``--batch-real`` crops in stage 1, ``--batch-real2`` in stage 2) and adds the two losses with weights
``1 - real_weight`` and ``real_weight`` (default 0.5: half real, half synthetic).  **Progressive crops**: real crops
are ``--crop1`` (256) for the first ``--stage1-share`` of the time budget, then ``--crop2`` (384; at most the
image size, floored to a multiple of 16, the same shape for the whole sub-batch).  Augmentation: a random element
of the dihedral group on every crop (image, target and mask alike) and, on real crops, a joint exposure / white
balance jitter of the mixture in linear light (gain log-uniform in [``1/jitter``, ``jitter``], white balance
U(0.95, 1.05) per channel).  The target is not recomputed under the jitter: for a joint gain ``g`` on ``I`` and
``T`` the encoded lift scales by about ``g^(1/2.4)`` (<= 4 % for ``jitter = 1.2``), the SSIM term is nearly gain
invariant, so the label error is small; synthetic crops are not jittered (``--jitter-synthetic`` to change).

Loss: the one of ``scripts/train_severity_net.py`` - ``BCE(z, y) + l1_weight * sum(w |p - y|) / sum(w)`` with
``w = 1 + tail_weight * y`` - with every pixel weighted by the registration's valid mask on real crops (pixels that
the warp of the registration invented do not count).  The real target is already tolerant to misalignment (it is
low-passed and shift-tolerant), so no further blur is applied.

``--ema D`` (opt-in, default off): an exponential moving average of the weights (decay ``min(D, (1 + t) / (10 + t))``
at step ``t``; BatchNorm statistics copied from the trained network) is what is validated, selected and saved.
``--bn-momentum M`` (opt-in) sets the momentum of the BatchNorm running statistics (PyTorch default 0.1); the
synthetic and the real sub-batch pass through the network one after the other, so a small momentum averages the
statistics over many steps of both domains.

Checkpoint selection (fixed before training)
============================================
Every ``--val-every`` steps the model runs on the full validation images (512 px) of the **real fold** and of
**openrr_dev**.  The kept checkpoint has the lowest mean of the two **balanced MAEs** (per set: the mean of the
mean absolute errors inside the target strata ``y < 0.25``, ``0.25 <= y < 0.60``, ``y >= 0.60``, pixels pooled
over the set's images, invalid registration pixels excluded) - the criterion of the synthetic-only run, on real
data.  PLCC / SROCC / AUROC-high / recall-high / FP_clean of both sets and of the synthetic validation sources are
logged but do not enter the selection.

Resources: ``torch.set_num_threads(4)``, no data-loader workers, a CUDA allocation cap (``--vram-cap-gb``, the
CUDA context adds about 0.3 GB), a time budget (``--max-minutes``) that the cosine schedule follows, and a wait
while ``MemAvailable`` is below 2000 MB.  Outputs: ``models/severity_unet_real_<run>.pt`` (never an existing
file), ``<out>/<run>/{train_log.csv, train_config.json, training_curves.png}`` and ``<out>/real_split.json``.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

REAL_TRAIN_ROOT = ROOT / "data" / "real_train"
TRAIN_FOLDERS = ("nature_train", "zhang_train_pairs")
DEV_FOLDER = "openrr_dev"
FORBIDDEN_FOLDERS = ("openrr_gatecal", "openrr_test")
TEST_ROOT = ROOT / "data" / "real"
SYN_CACHE = ROOT / "models" / "severity_calib_cache"
SYN_SPLIT = ROOT / "results" / "learned_severity" / "split.json"
REAL_CACHE = ROOT / "models" / "real_target_cache"
DEFAULT_INIT = ROOT / "models" / "severity_unet.pt"
DEFAULT_OUT = ROOT / "results" / "real_severity"
MAX_SIDE = 512
MIN_AVAILABLE_MB = 2000
TAU1, TAU2 = 0.25, 0.60
LOG_FIELDS = ("step", "stage", "crop_real", "lr", "train_loss", "train_loss_syn", "train_loss_real", "seconds",
              "sel_score", "realval_balanced_mae", "realval_plcc", "realval_srocc", "realval_auroc_high",
              "realval_recall_high", "realval_fp_clean", "realval_rmse", "dev_balanced_mae", "dev_plcc", "dev_srocc",
              "dev_auroc_high", "dev_recall_high", "dev_fp_clean", "dev_rmse", "synval_balanced_mae", "synval_plcc",
              "synval_auroc_high", "synval_recall_high", "rss_mb", "is_best")


# --------------------------------------------------------------------------
# helpers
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


def wait_for_memory(what: str, min_mb: float = MIN_AVAILABLE_MB) -> None:
    while True:
        mb = available_mb()
        if mb is None or mb >= min_mb:
            return
        print(f"[memory] {mb:.0f} MB available < {min_mb:.0f} MB before '{what}'; sleeping 60 s", flush=True)
        time.sleep(60)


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
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(_clean_json(obj), f, indent=1)
    tmp.replace(path)


def _rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guard_folder(folder: str) -> str:
    if folder in FORBIDDEN_FOLDERS:
        raise SystemExit(f"refusing to read {folder}: reserved (OpenRR indices 101-300)")
    if folder not in TRAIN_FOLDERS + (DEV_FOLDER,):
        raise SystemExit(f"unknown real folder {folder!r}")
    return folder


# --------------------------------------------------------------------------
# real pairs, target cache, split
# --------------------------------------------------------------------------
def real_entries(folders: Sequence[str]):
    from rsgar import real_data as RD
    for f in folders:
        guard_folder(f)
    root = REAL_TRAIN_ROOT.resolve()
    assert TEST_ROOT.resolve() not in root.parents and root != TEST_ROOT.resolve()
    present = [x[0] for x in RD.discover(root)]
    want = [f for f in folders if f in present]
    return RD.list_pairs(root, want) if want else []


def _cache_key(entry) -> str:
    return f"{entry.subset}__{entry.name}"


def target_source_sha() -> str:
    h = hashlib.sha256()
    for p in (ROOT / "src" / "rsgar" / "real_severity_target.py", ROOT / "src" / "rsgar" / "severity_target.py"):
        h.update(p.read_bytes())
    return h.hexdigest()


def _build_one(args) -> Dict[str, Any]:
    entry, out_path, params = args
    import cv2
    cv2.setNumThreads(1)
    from rsgar import real_data as RD
    from rsgar.real_severity_target import real_severity_target
    t0 = time.perf_counter()
    rec = RD.load_pair(entry, MAX_SIDE)
    s, comps = real_severity_target(rec.mixture, rec.transmission, return_components=True, **params)
    mix = np.clip(np.rint(rec.mixture * 255.0), 0, 255).astype(np.uint8)
    tgt = np.clip(np.rint(s.astype(np.float64) * 65535.0), 0, 65535).astype(np.uint16)
    valid = np.asarray(comps["valid"], np.uint8)
    tmp = Path(str(out_path) + ".tmp.npz")
    np.savez(tmp, mixture=mix, target=tgt, valid=valid)
    tmp.replace(out_path)
    reg, pho = comps["registration"], comps["photometric"]
    naive_hi = None
    return {"key": _cache_key(entry), "subset": entry.subset, "name": entry.name, "H": int(mix.shape[0]),
            "W": int(mix.shape[1]), "registration_accepted": bool(reg.get("accepted")),
            "registration_reason": str(reg.get("reason")), "warp": reg.get("warp"),
            "gain": pho.get("gain"), "valid_fraction": float(valid.mean()), "target_mean": float(s.mean()),
            "target_high_fraction": float((s >= TAU2).mean()), "target_low_fraction": float((s < TAU1).mean()),
            "naive": naive_hi, "seconds": time.perf_counter() - t0,
            "mixture_sha256": sha256_file(Path(entry.mixture_path)),
            "transmission_sha256": sha256_file(Path(entry.transmission_path))}


def build_target_cache(folders: Sequence[str], workers: int = 4, cache_dir: Path = REAL_CACHE) -> Dict[str, Any]:
    """Compute (or reuse) the real target of every pair of ``folders``; returns the cache index."""
    from rsgar.real_severity_target import DEFAULT_REAL_PARAMS
    entries = real_entries(folders)
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_path = cache_dir / "index.json"
    params = dict(DEFAULT_REAL_PARAMS)
    src_sha = target_source_sha()
    index = {}
    if idx_path.exists():
        with open(idx_path) as f:
            old = json.load(f)
        if old.get("params") == _clean_json(params) and old.get("target_source_sha256") == src_sha \
                and old.get("max_side") == MAX_SIDE:
            index = old.get("items", {})
    todo = []
    for e in entries:
        k = _cache_key(e)
        p = cache_dir / f"{k}.npz"
        it = index.get(k)
        if it is None or not p.exists() or it.get("mixture_sha256") != sha256_file(Path(e.mixture_path)) \
                or it.get("transmission_sha256") != sha256_file(Path(e.transmission_path)):
            todo.append((e, p, params))
    if todo:
        wait_for_memory("building the real target cache")
        print(f"[cache] computing {len(todo)} real targets with {workers} workers ...", flush=True)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
            for j, r in enumerate(pool.map(_build_one, todo, chunksize=1), 1):
                index[r["key"]] = r
                if j % 25 == 0 or j == len(todo):
                    print(f"[cache] {j}/{len(todo)} ({time.perf_counter() - t0:.0f} s)", flush=True)
                    write_json(idx_path, {"params": params, "target_source_sha256": src_sha, "max_side": MAX_SIDE,
                                          "target": "rsgar.real_severity_target.real_severity_target",
                                          "items": index})
    write_json(idx_path, {"params": params, "target_source_sha256": src_sha, "max_side": MAX_SIDE,
                          "target": "rsgar.real_severity_target.real_severity_target", "items": index,
                          "updated": datetime.datetime.now().isoformat(timespec="seconds")})
    return {k: v for k, v in index.items() if any(k == _cache_key(e) for e in entries)}


def load_cached(entries, cache_dir: Path = REAL_CACHE) -> List[Dict[str, np.ndarray]]:
    out = []
    for e in entries:
        with np.load(cache_dir / f"{_cache_key(e)}.npz") as z:
            out.append({"key": _cache_key(e), "mixture": z["mixture"], "target": z["target"],
                        "valid": z["valid"].astype(bool)})
    return out


def block_split(entries, block_size: int = 6, every: int = 5, offset: int = 2) -> Dict[str, Any]:
    """Hold out every ``every``-th block (starting at ``offset``) of ``block_size`` consecutive pairs, per dataset."""
    from rsgar.real_data import natural_key
    train, val, blocks = [], [], {}
    for subset in sorted({e.subset for e in entries}):
        es = sorted((e for e in entries if e.subset == subset), key=lambda e: natural_key(e.name))
        nb = int(math.ceil(len(es) / block_size))
        held = [b for b in range(nb) if b % every == offset % every]
        blocks[subset] = {"n_pairs": len(es), "n_blocks": nb, "held_out_blocks": held}
        for j, e in enumerate(es):
            (val if (j // block_size) in held else train).append(e)
    return {"train": train, "val": val, "blocks": blocks, "block_size": block_size, "every": every, "offset": offset}


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def valid_box(valid: np.ndarray) -> Tuple[slice, slice]:
    """The rows / columns that are entirely valid (the interior box of an affine warp)."""
    rows = np.where(valid.all(axis=1))[0]
    cols = np.where(valid.all(axis=0))[0]
    if rows.size < 16 or cols.size < 16:
        return slice(None), slice(None)
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)


class SetMetrics:
    """Streaming version of the validation metrics (one image at a time, nothing kept but sums).

    Per image: PLCC / SROCC / AUROC-high / RMSE of ``rsgar.evaluation.metrics.severity_metrics`` on the valid box
    (mean over the images where defined).  Pooled over the valid pixels of all images: the MAE inside the target
    strata ``y < 0.25``, ``0.25 <= y < 0.60``, ``y >= 0.60`` and their mean (balanced MAE), recall-high, FP_clean
    and RMSE."""

    def __init__(self):
        self.per: List[Dict[str, float]] = []
        self.abs_sum = {"low": 0.0, "med": 0.0, "high": 0.0}
        self.count = {"low": 0, "med": 0, "high": 0}
        self.n_hi = self.n_hit = self.n_cl = self.n_fp = self.npx = 0
        self.sq = 0.0

    def add(self, p: np.ndarray, t: np.ndarray, v: np.ndarray) -> None:
        from rsgar.evaluation import metrics as M
        b = valid_box(v)
        self.per.append(M.severity_metrics(p[b], t[b], t[b], TAU1, TAU2))
        e = (p - t)[v].astype(np.float64)
        tt, pp = t[v], p[v]
        for k, m in (("low", tt < TAU1), ("med", (tt >= TAU1) & (tt < TAU2)), ("high", tt >= TAU2)):
            self.abs_sum[k] += float(np.abs(e[m]).sum())
            self.count[k] += int(m.sum())
        hi = tt >= TAU2
        self.n_hi += int(hi.sum())
        self.n_hit += int((pp[hi] >= TAU2).sum())
        cl = tt < M.CLEAN_ORACLE_THR
        self.n_cl += int(cl.sum())
        self.n_fp += int((pp[cl] > M.CLEAN_FP_THR).sum())
        self.sq += float((e ** 2).sum())
        self.npx += int(e.size)

    def result(self) -> Dict[str, float]:
        def mean(k):
            v = np.asarray([r[k] for r in self.per], np.float64)
            v = v[np.isfinite(v)]
            return float(v.mean()) if v.size else float("nan")
        maes = {k: (self.abs_sum[k] / self.count[k] if self.count[k] else float("nan")) for k in self.abs_sum}
        fin = [x for x in maes.values() if math.isfinite(x)]
        return {"balanced_mae": float(np.mean(fin)) if fin else float("nan"), "mae_low": maes["low"],
                "mae_med": maes["med"], "mae_high": maes["high"], "plcc": mean("PLCC"), "srocc": mean("SROCC"),
                "auroc_high": mean("AUROC_high"), "recall_high": self.n_hit / self.n_hi if self.n_hi else float("nan"),
                "fp_clean": self.n_fp / self.n_cl if self.n_cl else float("nan"),
                "rmse": math.sqrt(self.sq / max(self.npx, 1)), "n_images": len(self.per)}


def set_metrics(preds: Sequence[np.ndarray], targets: Sequence[np.ndarray], valids: Sequence[np.ndarray]
                ) -> Dict[str, float]:
    """:class:`SetMetrics` over lists of maps."""
    acc = SetMetrics()
    for p, t, v in zip(preds, targets, valids):
        acc.add(p, t, v)
    return acc.result()


class SynStore:
    """The synthetic calibration cache, read through a short-lived memory map per call, so that the pages of
    the 0.5 GB cache do not stay mapped (and counted) in this process."""

    def __init__(self, cache_dir: Path):
        self.mix_path, self.tgt_path = cache_dir / "mixtures.npy", cache_dir / "targets.npy"
        m = np.load(self.mix_path, mmap_mode="r")
        self.shape = m.shape
        del m

    def get(self, idx) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.asarray(idx)
        order = np.argsort(idx)
        m = np.load(self.mix_path, mmap_mode="r")
        t = np.load(self.tgt_path, mmap_mode="r")
        xs, ys = np.array(m[idx[order]]), np.array(t[idx[order]])
        del m, t
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return xs[inv], ys[inv]


def trim_heap() -> None:
    """Return freed heap pages to the OS (glibc ``malloc_trim``); the validation pass allocates and frees many
    image-sized buffers, which otherwise stay in the resident set."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def rss_mb() -> Optional[float]:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


# --------------------------------------------------------------------------
# batches
# --------------------------------------------------------------------------
def _dihedral(rng, *arrs):
    out = list(arrs)
    if rng.random() < 0.5:
        out = [a[:, ::-1] for a in out]
    if rng.random() < 0.5:
        out = [a[::-1] for a in out]
    if rng.random() < 0.5:
        out = [a.transpose((1, 0) + tuple(range(2, a.ndim))) for a in out]
    return out


def syn_batch(store: "SynStore", idx, crop, rng):
    mix, tgt = store.get(idx)
    h, w = mix.shape[1:3]
    c = min(int(crop), h, w)
    xs = np.empty((len(idx), c, c, 3), np.uint8)
    ys = np.empty((len(idx), c, c), np.uint16)
    for b in range(len(idx)):
        y0, x0 = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
        x, y = _dihedral(rng, mix[b, y0:y0 + c, x0:x0 + c], tgt[b, y0:y0 + c, x0:x0 + c])
        xs[b], ys[b] = x, y
    return xs, ys, np.ones(ys.shape, np.float32)


def real_batch(items, idx, crop, rng):
    """Crops of the same shape for the whole sub-batch: ``min(crop, smallest side in the batch)`` floored to 16."""
    ch = min([int(crop)] + [min(items[i]["mixture"].shape[:2]) for i in idx])
    ch = max(16, ch - ch % 16)
    xs = np.empty((len(idx), ch, ch, 3), np.uint8)
    ys = np.empty((len(idx), ch, ch), np.uint16)
    ws = np.empty((len(idx), ch, ch), np.float32)
    for b, i in enumerate(idx):
        it = items[i]
        h, w = it["mixture"].shape[:2]
        y0, x0 = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - ch + 1))
        x, y, v = _dihedral(rng, it["mixture"][y0:y0 + ch, x0:x0 + ch], it["target"][y0:y0 + ch, x0:x0 + ch],
                            it["valid"][y0:y0 + ch, x0:x0 + ch])
        xs[b], ys[b], ws[b] = x, y, v
    return xs, ys, ws, ch


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def train(args) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from rsgar import learned_severity as LS
    t_start = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_root = Path(args.out)
    run_dir = out_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model) if args.model else ROOT / "models" / f"severity_unet_real_{args.run_name}.pt"
    if model_path.exists() and not args.overwrite_own:
        raise SystemExit(f"{model_path} exists; choose another --run-name (existing models are never overwritten)")
    if model_path.resolve() in {(ROOT / "models" / n).resolve() for n in ("severity_unet.pt", "severity_unet_tw1.pt",
                                                                            "severity_unet_tw4.pt")}:
        raise SystemExit("refusing to overwrite a synthetic-only model")

    # ---- data
    build_target_cache(TRAIN_FOLDERS + (DEV_FOLDER,), args.cache_workers)
    tr_entries = real_entries(TRAIN_FOLDERS)
    split = block_split(tr_entries, args.block_size)
    dev_entries = real_entries((DEV_FOLDER,))
    write_json(out_root / "real_split.json", {
        "rule": f"per dataset, natural order of the names, blocks of {args.block_size} consecutive pairs, every 5th "
                "block starting with block index 2 held out",
        "blocks": split["blocks"], "n_train": len(split["train"]), "n_val": len(split["val"]),
        "train": [_cache_key(e) for e in split["train"]], "val": [_cache_key(e) for e in split["val"]],
        "dev": [_cache_key(e) for e in dev_entries]})
    real_tr = load_cached(split["train"])                 # in memory (about 1 MB per pair)
    real_va, dev = list(split["val"]), list(dev_entries)   # validation pairs are read from the cache when used
    print(f"[data] real train {len(real_tr)} ({', '.join(f'{k}: {v['n_pairs']}' for k, v in split['blocks'].items())}"
          f" before the split), real val {len(real_va)}, openrr_dev {len(dev)}", flush=True)
    with open(SYN_SPLIT) as f:
        syn_split = json.load(f)
    with open(SYN_CACHE / "index.json") as f:
        syn_ids = json.load(f)["ids"]
    pos = {s: i for i, s in enumerate(syn_ids)}
    syn_tr = np.asarray(sorted(pos[s] for s in syn_split["train_ids"]))
    syn_va = np.asarray(sorted(pos[s] for s in syn_split["val_ids"]))
    store = SynStore(SYN_CACHE)
    if args.syn_val_limit:
        syn_va = syn_va[:: max(1, len(syn_va) // args.syn_val_limit)][:args.syn_val_limit]

    # ---- model
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    total_gb = None
    if device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(args.vram_cap_gb) / total_gb))
        torch.cuda.reset_peak_memory_stats()
    model, init_cfg = LS.load_severity_model(args.init, device)
    mcfg = {k: init_cfg[k] for k in ("arch", "in_channels", "input", "extra_channels", "widths", "context",
                                     "context_reduction") if k in init_cfg}
    n_params = LS.count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.bn_momentum is not None:     # slower BatchNorm running statistics (two domains alternate in every step)
        for mod in model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.momentum = float(args.bn_momentum)
    ema = None
    if args.ema > 0:                     # exponential moving average of the weights (validated and saved instead)
        import copy
        ema = copy.deepcopy(model).eval()
        for q in ema.parameters():
            q.requires_grad_(False)

    def eval_net():
        return ema if ema is not None else model

    @torch.no_grad()
    def ema_update(step_no: int) -> None:
        d = min(float(args.ema), (1.0 + step_no) / (10.0 + step_no))
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(d).add_(pm.detach(), alpha=1.0 - d)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    budget = float(args.max_minutes) * 60.0
    warm = int(args.warmup_steps)

    def loss_terms(logits, y, w):
        logits = logits.float()
        bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
        ww = (1.0 + args.tail_weight * y) * w
        l1 = (ww * (torch.sigmoid(logits) - y).abs()).sum() / ww.sum().clamp_min(1e-6)
        return bce + args.l1_weight * l1

    def to_dev(xs, ys, ws, jitter: bool):
        x = torch.from_numpy(np.ascontiguousarray(xs)).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        if jitter and args.jitter > 1.0:
            n = x.shape[0]
            g = torch.exp(torch.empty(n, 1, 1, 1, device=device).uniform_(-math.log(args.jitter), math.log(args.jitter)))
            wb = torch.empty(n, 3, 1, 1, device=device).uniform_(0.95, 1.05)
            lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) * g * wb
            lin = lin.clamp(0.0, 1.0)
            x = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp_min(1e-12) ** (1 / 2.4) - 0.055)
        y = torch.from_numpy(np.ascontiguousarray(ys).astype(np.float32)).to(device).div_(65535.0)[:, None]
        w = torch.from_numpy(np.ascontiguousarray(ws, dtype=np.float32)).to(device)[:, None]
        return x, y, w

    @torch.no_grad()
    def predict_one(mixture_u8: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(mixture_u8)).to(device).permute(2, 0, 1)[None].float() / 255.0
        x, (h, w) = LS.pad_to_stride(x, model.stride)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            z = eval_net()(x)
        return torch.sigmoid(z.float())[0, 0, :h, :w].cpu().numpy()

    @torch.no_grad()
    def validate() -> Dict[str, float]:
        model.eval()
        res = {}
        for name, entries in (("realval", real_va), ("dev", dev)):
            acc = SetMetrics()
            for e in entries:
                it = load_cached([e])[0]
                acc.add(predict_one(it["mixture"]), it["target"].astype(np.float32) / 65535.0, it["valid"])
            res.update({f"{name}_{k}": v for k, v in acc.result().items()})
        acc = SetMetrics()
        for s0 in range(0, len(syn_va), 16):
            b = syn_va[s0:s0 + 16]
            xm, tm = store.get(b)
            x = torch.from_numpy(np.ascontiguousarray(xm)).to(device).permute(0, 3, 1, 2).float() / 255.0
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                z = eval_net()(x)
            ps = torch.sigmoid(z.float())[:, 0].cpu().numpy()
            for p_, t_ in zip(ps, tm):
                acc.add(p_, t_.astype(np.float32) / 65535.0, np.ones(t_.shape, bool))
        res.update({f"synval_{k}": v for k, v in acc.result().items()})
        res["sel_score"] = 0.5 * (res["realval_balanced_mae"] + res["dev_balanced_mae"])
        trim_heap()
        res["rss_mb"] = rss_mb()
        model.train()
        return res

    # ---- the starting point
    wait_for_memory("training")
    v0 = validate()
    print(f"[init] sel {v0['sel_score']:.4f} | realval balMAE {v0['realval_balanced_mae']:.4f} PLCC "
          f"{v0['realval_plcc']:.3f} | dev balMAE {v0['dev_balanced_mae']:.4f} PLCC {v0['dev_plcc']:.3f} | synval "
          f"balMAE {v0['synval_balanced_mae']:.4f} PLCC {v0['synval_plcc']:.3f}", flush=True)
    rows = [{"step": 0, "stage": 0, **v0}]
    best = {"score": float("inf"), "step": -1, "metrics": None}
    log_path = run_dir / "train_log.csv"
    f_log = open(log_path, "w", newline="")
    writer = csv.DictWriter(f_log, fieldnames=LOG_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerow({**rows[0], "is_best": 0})
    f_log.flush()

    model.train()
    t0 = time.perf_counter()
    step, sums, nsum = 0, np.zeros(3), 0
    stop_reason = "step limit"
    order_r, order_s = [], []
    while True:
        el = time.perf_counter() - t0
        if el >= budget:
            stop_reason = f"time budget of {args.max_minutes} min"
            break
        if args.steps and step >= args.steps:
            break
        q = el / budget if budget > 0 else 0.0
        if args.steps:
            q = max(q, step / args.steps)
        stage = 1 if q < args.stage1_share else 2
        crop_r = args.crop1 if stage == 1 else args.crop2
        lr = args.lr * (step + 1) / max(1, warm) if step < warm else \
            args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, q))))
        for g in opt.param_groups:
            g["lr"] = lr
        if len(order_r) < max(args.batch_real, args.batch_real2 or 0):
            order_r = list(rng.permutation(len(real_tr))) + order_r
        if len(order_s) < args.batch_syn:
            order_s = list(rng.permutation(syn_tr)) + order_s
        nb_r = args.batch_real if stage == 1 else (args.batch_real2 or args.batch_real)
        br = [order_r.pop() for _ in range(nb_r)]
        bs = [order_s.pop() for _ in range(args.batch_syn)]
        opt.zero_grad(set_to_none=True)
        xs, ys, ws = syn_batch(store, bs, 256, rng)
        x, y, w = to_dev(xs, ys, ws, args.jitter_synthetic)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            z = model(x)
        ls = loss_terms(z, y, w) * (1.0 - args.real_weight)
        scaler.scale(ls).backward()
        del x, y, w, z
        xr, yr, wr, ch = real_batch(real_tr, br, crop_r, rng)
        x, y, w = to_dev(xr, yr, wr, True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            z = model(x)
        lr_ = loss_terms(z, y, w) * args.real_weight
        scaler.scale(lr_).backward()
        del x, y, w, z
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            ema_update(step)
        step += 1
        sums += np.array([ls.item() + lr_.item(), ls.item(), lr_.item()])
        nsum += 1
        if step % args.val_every == 0:
            vm = validate()
            is_best = vm["sel_score"] < best["score"]
            row = {"step": step, "stage": stage, "crop_real": ch, "lr": lr, "train_loss": sums[0] / nsum,
                   "train_loss_syn": sums[1] / nsum, "train_loss_real": sums[2] / nsum,
                   "seconds": time.perf_counter() - t0, **vm, "is_best": int(is_best)}
            rows.append(row)
            writer.writerow(row)
            f_log.flush()
            sums, nsum = np.zeros(3), 0
            if is_best:
                best = {"score": vm["sel_score"], "step": step, "metrics": dict(vm)}
                LS.save_severity_model(model_path, eval_net(), {
                    **mcfg, "n_parameters": n_params, "selected_step": step, "seed": args.seed,
                    "init": _rel(args.init), "run": args.run_name,
                    "target_real": "rsgar.real_severity_target.real_severity_target (DEFAULT_REAL_PARAMS)",
                    "target_synthetic": "rsgar.severity_target.pair_severity_target",
                    "trained_on": ["data/synthetic/calib (train ids)", "data/real_train/nature_train",
                                   "data/real_train/zhang_train_pairs"],
                    "selection": "mean balanced MAE of real validation fold and openrr_dev"})
            print(f"[{step:5d} s{stage} c{ch}] lr {lr:.2e} loss {row['train_loss']:.4f} | sel {vm['sel_score']:.4f} | "
                  f"realval balMAE {vm['realval_balanced_mae']:.4f} PLCC {vm['realval_plcc']:.3f} rec "
                  f"{vm['realval_recall_high']:.3f} | dev balMAE {vm['dev_balanced_mae']:.4f} PLCC {vm['dev_plcc']:.3f} "
                  f"rec {vm['dev_recall_high']:.3f} | syn balMAE {vm['synval_balanced_mae']:.4f} PLCC "
                  f"{vm['synval_plcc']:.3f} | RSS {vm['rss_mb']:.0f} MB | {row['seconds'] / 60:.1f} min{' *' if is_best else ''}",
                  flush=True)
    f_log.close()
    train_s = time.perf_counter() - t0
    peak_alloc = peak_res = smi = None
    if device.type == "cuda":
        peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
        peak_res = torch.cuda.max_memory_reserved() / 1024 ** 2
        try:
            import subprocess
            o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout
            for line in o.splitlines():
                pid, mem = [s.strip() for s in line.split(",")[:2]]
                if int(pid) == os.getpid():
                    smi = float(mem)
        except Exception:
            pass
    peak_rss = None
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    peak_rss = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    plot_curves(rows, best["step"], run_dir / "training_curves.png")
    record = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"), "script": "scripts/train_severity_net_real.py",
        "argv": sys.argv[1:], "run": args.run_name, "init": _rel(args.init), "model": _rel(model_path),
        "n_parameters": n_params, "seed": args.seed,
        "data": {"synthetic_train_images": int(len(syn_tr)), "synthetic_val_images_monitored": int(len(syn_va)),
                 "real_train_pairs": len(real_tr), "real_val_pairs": len(real_va), "openrr_dev_pairs": len(dev),
                 "real_split": _rel(out_root / "real_split.json")},
        "hyperparameters": {k: getattr(args, k) for k in ("lr", "weight_decay", "warmup_steps", "batch_syn",
                                                          "batch_real", "batch_real2", "crop1", "crop2", "stage1_share",
                                                          "real_weight", "tail_weight", "l1_weight", "jitter",
                                                          "jitter_synthetic", "ema", "bn_momentum", "val_every", "max_minutes", "steps",
                                                          "vram_cap_gb")},
        "selection_criterion": "lowest mean of the balanced MAE on the real validation fold and on openrr_dev",
        "initial_validation": v0, "best_step": best["step"], "best_validation": best["metrics"],
        "final_validation": {k: rows[-1].get(k) for k in rows[-1] if k.startswith(("realval_", "dev_", "synval_"))},
        "steps_run": step, "stop_reason": stop_reason, "training_loop_s": train_s,
        "total_s": time.perf_counter() - t_start, "device": str(device),
        "vram": {"peak_allocated_mb": peak_alloc, "peak_reserved_mb": peak_res, "nvidia_smi_process_mb_end": smi,
                 "cap_gb": args.vram_cap_gb, "gpu_total_gb": total_gb},
        "ram_peak_rss_mb": peak_rss,
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]},
        "files": {"log": _rel(log_path), "curves": _rel(run_dir / "training_curves.png")}}
    write_json(run_dir / "train_config.json", record)
    print(f"[done] best step {best['step']} (sel {best['score']:.4f}); {step} steps in {train_s / 60:.1f} min; peak "
          f"VRAM reserved {peak_res if peak_res else float('nan'):.0f} MB (nvidia-smi {smi}); peak RSS "
          f"{peak_rss if peak_rss else float('nan'):.0f} MB; wrote {_rel(model_path)}", flush=True)
    return record


def plot_curves(rows: Sequence[Mapping], best_step: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surface, ink, muted, grid = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3de"
    c1, c2, c3 = "#2a78d6", "#eb6834", "#1baf7a"
    st = [r["step"] for r in rows]

    def col(k):
        return [float("nan") if r.get(k) is None else float(r[k]) for r in rows]
    panels = [("Balanced MAE (selection: mean of real fold and openrr_dev)",
               [("real fold", "realval_balanced_mae", c1), ("openrr_dev", "dev_balanced_mae", c2),
                ("synthetic val (monitored)", "synval_balanced_mae", c3)], False),
              ("PLCC (per-image mean)", [("real fold", "realval_plcc", c1), ("openrr_dev", "dev_plcc", c2),
                                         ("synthetic val", "synval_plcc", c3)], True),
              ("High-severity recall (pooled)", [("real fold", "realval_recall_high", c1),
                                                  ("openrr_dev", "dev_recall_high", c2),
                                                  ("synthetic val", "synval_recall_high", c3)], True),
              ("Training loss (weighted halves)", [("synthetic", "train_loss_syn", c3), ("real", "train_loss_real", c1)],
               False)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=surface)
    for ax, (title, series, unit) in zip(axes.ravel(), panels):
        ax.set_facecolor(surface)
        for label, key, color in series:
            ax.plot(st, col(key), color=color, lw=2, label=label, marker="o", ms=3)
        if best_step >= 0:
            ax.axvline(best_step, color=muted, lw=1, ls=(0, (4, 3)))
        ax.set_title(title, color=ink, fontsize=10, loc="left")
        ax.set_xlabel("step", color=muted, fontsize=9)
        if unit:
            ax.set_ylim(-0.02, 1.02)
        ax.grid(True, color=grid, lw=0.8)
        ax.tick_params(colors=muted, labelsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.legend(frameon=False, fontsize=8, labelcolor=ink)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=surface)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--build-cache-only", action="store_true", help="compute the real targets and stop (CPU only)")
    ap.add_argument("--cache-workers", type=int, default=4)
    ap.add_argument("--run-name", default="r1")
    ap.add_argument("--init", default=str(DEFAULT_INIT))
    ap.add_argument("--model", default=None, help="output model (default models/severity_unet_real_<run>.pt)")
    ap.add_argument("--overwrite-own", action="store_true", help="allow replacing this run's own model file")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--batch-syn", type=int, default=4)
    ap.add_argument("--batch-real", type=int, default=4)
    ap.add_argument("--batch-real2", type=int, default=3, help="real sub-batch in stage 2 (larger crops)")
    ap.add_argument("--crop1", type=int, default=256)
    ap.add_argument("--crop2", type=int, default=384)
    ap.add_argument("--stage1-share", type=float, default=0.5)
    ap.add_argument("--real-weight", type=float, default=0.5)
    ap.add_argument("--tail-weight", type=float, default=1.0, help="tail weight of the promoted synthetic model")
    ap.add_argument("--l1-weight", type=float, default=1.0)
    ap.add_argument("--jitter", type=float, default=1.2)
    ap.add_argument("--jitter-synthetic", action="store_true")
    ap.add_argument("--bn-momentum", type=float, default=None,
                    help="BatchNorm momentum during fine-tuning (default: unchanged, 0.1)")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="decay of an exponential moving average of the weights; > 0 validates and saves the average")
    ap.add_argument("--val-every", type=int, default=150)
    ap.add_argument("--syn-val-limit", type=int, default=96, help="synthetic validation images monitored (0 = all)")
    ap.add_argument("--steps", type=int, default=0, help="step limit (0 = time budget only)")
    ap.add_argument("--max-minutes", type=float, default=38.0)
    ap.add_argument("--vram-cap-gb", type=float, default=1.15)
    ap.add_argument("--device", choices=("auto", "cpu"), default="auto")
    ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args(argv)
    if a.crop1 % 16 or a.crop2 % 16:
        raise SystemExit("crops must be multiples of 16")
    if a.build_cache_only:
        idx = build_target_cache(TRAIN_FOLDERS + (DEV_FOLDER,), a.cache_workers)
        print(f"[cache] {len(idx)} pairs cached under {_rel(REAL_CACHE)}", flush=True)
        return 0
    train(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
