#!/usr/bin/env python3
r"""Real-photograph evaluation (SIR2, Real20, Nature, captured subsets) – plan step 3.

Protocol: ``docs/EVALUATION_PLAN.md``, section 7.  **Evaluation only**: the pipeline is the one frozen on the
synthetic calibration split (tuned config + severity calibration); this script has no option that changes a
method parameter, and nothing is fitted, tuned or selected on the photographs.

Methods (the rows of every table), each applied to the mixture :math:`I` of a pair :math:`(I, T)`:

==========================  ==================================================================================
``Input``                   the mixture, unchanged
``RSGAR``                   ``RSGAR(cfg).restore(I)`` with the estimated severity map
``Uniform RSGAR-ops S≡0.5`` the same operators with the constant map :math:`S \equiv 0.5` (``severity_override``)
``Li & Brown 2014``         ``li_brown_restore(I, **cfg["li_brown"])`` – the settings of the synthetic experiments
``Yang 2019``               ``yang_reflection_suppression(I)`` – the module defaults (h = 0.03, eps = 1e-6)
==========================  ==================================================================================

Metrics per image, all against :math:`T`: ``PSNR``, ``SSIM``, ``PSNR_masked``, ``SSIM_masked`` (inside the
reflection mask :math:`|I-T| > 5/255`; NaN when the mask is empty), ``SI``, ``NCC``, ``LMSE`` (lower is
better), plus ``PSNR_outside`` / ``SSIM_outside`` on the complement of the mask (the "no harm" quantity of
the plan; NaN when the complement has fewer than 16 pixels), the mask size and the run time.

Outputs in ``--out`` (default ``results/real``):

* ``<subset>.csv`` – one row per image and method, for every reporting subset (``sir2_objects``,
  ``sir2_postcard``, ``sir2_wild``, ``real20``, ``nature``, and any further folder under ``--data``);
* ``summary.json`` – per subset and method: the mean of every metric over the images where it is finite,
  the number of images, the number of NaN values per metric (``n_nan``), the pooled ``sir2`` and ``all``
  lines (image-weighted), the config, calibration (path and SHA-256) and ``max_side`` that were used;
* ``summary.md`` – the same means as tables.

Resolution.  ``--max-side N`` downscales mixture, transmission and reflection identically (area
interpolation, aspect preserved) before any method runs, and the metrics are computed at that size;
``--max-side 0`` is the native resolution.  ``--resolution-check`` compares the two on at most three images
per subset and writes ``resolution_check.json`` (see :func:`resolution_check`); the default of ``--max-side``
is the setting recommended there.

Memory: the parent process only holds file paths and result rows; every worker decodes one photograph at a
time and drops it before the next one.  At most four worker processes.

    .venv/bin/python scripts/run_real_eval.py --max-images 5 --workers 2          # smoke run
    .venv/bin/python scripts/run_real_eval.py --workers 4                         # all 494 pairs
    .venv/bin/python scripts/run_real_eval.py --max-side 0 --workers 2            # native resolution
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
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsgar import real_data as RD  # noqa: E402
from rsgar.config import load_config  # noqa: E402
from rsgar.evaluation import metrics as M  # noqa: E402

MAX_WORKERS_CAP = 4
RESOLUTION_CHECK_IMAGES = 3      # per subset, hard limit of --resolution-check
RESOLUTION_CHECK_SIDE = 512
#: Default of ``--max-side`` = the recommendation of ``results/real/resolution_check.json`` (0 = native).
DEFAULT_MAX_SIDE = 512
CONST_S = 0.5
#: Peak resident memory of one worker, from the resolution check of 2026-11-12 (``resolution_check.json``,
#: ``evidence``): about 0.12 GB for the loaded pipeline plus up to 1.4 GB per megapixel of the photograph.
WORKER_BASE_GB = 0.12
WORKER_GB_PER_MEGAPIXEL = 1.4
MEMORY_SCAN_ABOVE = 768          # the sizes are only scanned for native runs and caps above this many pixels

INPUT, RSGAR_MAIN, CONST, LI_BROWN, YANG = ("Input", "RSGAR", "Uniform RSGAR-ops S≡0.5", "Li & Brown 2014",
                                            "Yang 2019")
METHODS = (INPUT, RSGAR_MAIN, CONST, LI_BROWN, YANG)
METRICS = ("PSNR", "SSIM", "PSNR_masked", "SSIM_masked", "SI", "NCC", "LMSE")       # the seven of the plan
EXTRA_METRICS = ("PSNR_outside", "SSIM_outside")                                    # "no harm" outside the mask
LOWER_IS_BETTER = ("LMSE",)
ID_FIELDS = ("subset", "dataset", "collection", "image", "scene", "method")
INFO_FIELDS = ("H", "W", "native_H", "native_W", "scale", "has_reflection", "mask_pixels", "mask_fraction",
               "runtime_s")
CSV_FIELDS = ID_FIELDS + METRICS + EXTRA_METRICS + INFO_FIELDS


# ==========================================================================
# Per-image work
# ==========================================================================
def score(out: np.ndarray, target: np.ndarray, mixture: np.ndarray) -> Dict[str, float]:
    """The seven metrics of the plan plus the two outside-mask values for one output.

    ``PSNR_masked`` / ``SSIM_masked`` equal :func:`rsgar.evaluation.metrics.masked_psnr` /
    :func:`~rsgar.evaluation.metrics.masked_ssim` (NaN for an empty mask); the SSIM map is computed once and
    shared by ``SSIM``, ``SSIM_masked`` and ``SSIM_outside``.
    """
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


def run_methods(model, cfg: Mapping, mixture: np.ndarray, methods: Sequence[str] = METHODS):
    """Yield ``(method, output, seconds)`` for one mixture, one method at a time.

    ``RSGAR`` is timed with its severity estimate.  The constant-strength control is the row of the same name
    in ``run_rq_experiments.py``: ``restore(I, severity=sev, severity_override=0.5)``, i.e. the constant map
    drives the operators and the regime memberships while the preprocessing and the edge-blur feature behind
    the structure maps are those of the estimate ``sev``; its time is the restoration alone."""
    from rsgar.restoration.baseline_li_brown import li_brown_restore
    from rsgar.restoration.baseline_yang import yang_reflection_suppression
    sev = None
    for name in methods:
        t0 = time.perf_counter()
        if name == INPUT:
            out = mixture
        elif name == RSGAR_MAIN:
            sev = model.estimate_severity(mixture)
            out = model.restore(mixture, severity=sev).restored
        elif name == CONST:
            if sev is None:
                sev = model.estimate_severity(mixture)
                t0 = time.perf_counter()
            out = model.restore(mixture, severity=sev,
                                severity_override=np.full(mixture.shape[:2], CONST_S, np.float32)).restored
        elif name == LI_BROWN:
            out = li_brown_restore(mixture, **dict(cfg.get("li_brown", {})))
        elif name == YANG:
            out = yang_reflection_suppression(mixture)
        else:
            raise ValueError(f"unknown method '{name}'")
        yield name, np.clip(np.asarray(out, np.float32), 0.0, 1.0), time.perf_counter() - t0


def evaluate_record(model, cfg: Mapping, rec: RD.RealRecord, methods: Sequence[str] = METHODS) -> List[Dict]:
    """Rows (one per method) of one photograph."""
    mask = M.reflection_mask(rec.mixture, rec.transmission)
    h, w = rec.mixture.shape[:2]
    base = {"subset": rec.subset, "dataset": rec.dataset, "collection": rec.collection, "image": rec.name,
            "scene": rec.scene}
    info = {"H": h, "W": w, "native_H": rec.native_shape[0], "native_W": rec.native_shape[1],
            "scale": round(float(rec.scale), 6), "has_reflection": int(rec.reflection is not None),
            "mask_pixels": int(mask.sum()), "mask_fraction": float(mask.mean())}
    rows = []
    for name, out, dt in run_methods(model, cfg, rec.mixture, methods):
        rows.append({**base, "method": name, **score(out, rec.transmission, rec.mixture), **info,
                     "runtime_s": round(dt, 4)})
        del out
    return rows


# ==========================================================================
# Workers
# ==========================================================================
_STATE: Dict[str, object] = {}


def build_model(cfg: Mapping, cal_path: Optional[str]):
    from rsgar.pipeline import RSGAR
    from rsgar.severity.fusion import SeverityCalibration
    cal = SeverityCalibration.from_json(cal_path) if cal_path else None
    return RSGAR(cfg, cal)


def _init_worker(cfg: Mapping, cal_path: Optional[str]):
    os.environ["RSGAR_FFT_WORKERS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings

    import cv2
    cv2.setNumThreads(1)
    warnings.filterwarnings("ignore")
    try:                                   # BLAS / OpenMP pools were sized before the fork: one thread per worker
        from threadpoolctl import threadpool_limits
        _STATE["thread_limit"] = threadpool_limits(limits=1)
    except Exception:
        pass
    _STATE["cfg"] = cfg
    _STATE["model"] = build_model(cfg, cal_path)


def _task(args) -> Dict:
    """One photograph: decode, run every method, score, forget.  Returns rows or a skip record."""
    entry, max_side, methods = args
    try:
        rec = RD.load_pair(entry, max_side)
    except RD.SizeMismatch as err:
        return {"subset": entry.subset, "image": entry.name, "skipped": str(err), "rows": []}
    rows = evaluate_record(_STATE["model"], _STATE["cfg"], rec, methods)
    return {"subset": entry.subset, "image": entry.name, "skipped": None, "rows": rows}


def _peak_rss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0     # Linux: kilobytes


def _task_resolution(args) -> Dict:
    """Input and RSGAR on one photograph at one resolution, in a process of its own (peak memory per task)."""
    entry, max_side, cfg, cal_path = args
    _init_worker(cfg, cal_path)
    rss0 = _peak_rss_mb()
    rec = RD.load_pair(entry, max_side)
    rows = evaluate_record(_STATE["model"], cfg, rec, (INPUT, RSGAR_MAIN))
    return {"subset": entry.subset, "image": entry.name, "max_side": int(max_side or 0), "rows": rows,
            "peak_rss_mb": round(_peak_rss_mb(), 1), "rss_before_image_mb": round(rss0, 1)}


# ==========================================================================
# Aggregation
# ==========================================================================
def _finite(v) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def aggregate_rows(rows: Sequence[Mapping], methods: Optional[Sequence[str]] = None,
                   metrics: Sequence[str] = METRICS + EXTRA_METRICS) -> Dict[str, Dict]:
    """Per method: ``n`` (images), the mean of every metric over its finite values, ``n_nan`` (how many values
    of each metric are NaN / missing) and the mean run time.

    A metric that is NaN for every image has the mean ``None`` (JSON ``null``).  ``n_nan["PSNR_masked"]`` is
    the number of images with an empty reflection mask."""
    names = list(methods) if methods is not None else list(dict.fromkeys(r["method"] for r in rows))
    out: Dict[str, Dict] = {}
    for name in names:
        rs = [r for r in rows if r["method"] == name]
        if not rs:
            continue
        entry: Dict[str, object] = {"n": len(rs), "n_nan": {}}
        for k in metrics:
            vals = [float(r[k]) for r in rs if _finite(r.get(k))]
            entry[k] = float(np.mean(vals)) if vals else None
            entry["n_nan"][k] = len(rs) - len(vals)
        rt = [float(r["runtime_s"]) for r in rs if _finite(r.get("runtime_s"))]
        entry["runtime_s"] = float(np.mean(rt)) if rt else None
        out[name] = entry
    return out


def aggregate(rows: Sequence[Mapping], methods: Optional[Sequence[str]] = None) -> Dict[str, Dict]:
    """``{"subsets": {subset: {...}}, "pooled": {dataset or "all": {...}}}``.

    Every block has ``n_images``, ``n_with_mask`` (images with a non-empty reflection mask),
    ``mean_mask_fraction`` and ``methods`` (:func:`aggregate_rows`).  ``pooled`` holds one image-weighted line
    per dataset that has more than one subset (``sir2``) and the line ``all``; they are printed for comparison
    with the literature and are not the basis of any claim."""
    def block(rs: Sequence[Mapping]) -> Dict:
        first = {}
        for r in rs:
            first.setdefault((r["subset"], r["image"]), r)
        return {"n_images": len(first),
                "n_with_mask": sum(1 for r in first.values() if int(r.get("mask_pixels", 0)) > 0),
                "mean_mask_fraction": float(np.mean([float(r.get("mask_fraction", 0.0)) for r in first.values()]))
                if first else None,
                "methods": aggregate_rows(rs, methods)}
    subsets = list(dict.fromkeys(r["subset"] for r in rows))
    out = {"subsets": {s: block([r for r in rows if r["subset"] == s]) for s in subsets}, "pooled": {}}
    datasets = list(dict.fromkeys(r.get("dataset", r["subset"]) for r in rows))
    for d in datasets:
        members = list(dict.fromkeys(r["subset"] for r in rows if r.get("dataset", r["subset"]) == d))
        if len(members) > 1:
            out["pooled"][d] = {**block([r for r in rows if r.get("dataset", r["subset"]) == d]), "subsets": members}
    if rows:
        out["pooled"]["all"] = {**block(rows), "subsets": subsets}
    return out


def _fmt(v, digits: int) -> str:
    return "n/a" if not _finite(v) else f"{float(v):.{digits}f}"


def summary_markdown(summary: Mapping) -> str:
    """Tables of the per-subset means (one table per subset, then the pooled lines)."""
    side = summary.get("max_side") or 0
    lines = ["# Real-photograph evaluation", "",
             f"Created {summary.get('created', '')}; config `{summary.get('config', {}).get('path', '')}`; "
             f"resolution: {'native' if not side else f'longer side at most {side} px (area downscale)'}; "
             f"at most {summary.get('max_images') or 'all'} image(s) per subset.", "",
             "Means over the images of a subset. Masked values: mean over the images with a non-empty mask "
             "`|I - T| > 5/255`. LMSE: lower is better; everything else: higher is better.", ""]
    digits = {"PSNR": 2, "PSNR_masked": 2, "PSNR_outside": 2, "runtime_s": 2}
    cols = list(METRICS) + list(EXTRA_METRICS) + ["runtime_s"]

    def table(title: str, block: Mapping):
        lines.extend([f"## {title}", "",
                      f"{block['n_images']} image(s), {block['n_with_mask']} with a non-empty mask, "
                      f"mean mask fraction {_fmt(block.get('mean_mask_fraction'), 3)}.", "",
                      "| Method | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)])
        for name, e in block["methods"].items():
            lines.append(f"| {name} | " + " | ".join(_fmt(e.get(c), digits.get(c, 4)) for c in cols) + " |")
        lines.append("")
    for s, b in summary.get("subsets", {}).items():
        table(s, b)
    for s, b in summary.get("pooled", {}).items():
        table(f"pooled: {s} ({', '.join(b.get('subsets', []))})", b)
    return "\n".join(lines)


# ==========================================================================
# Run
# ==========================================================================
def sha256_file(path: os.PathLike) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_calibration(calibration: Optional[os.PathLike]) -> Tuple[Optional[str], Dict]:
    """Calibration handed to ``RSGAR`` and its record: ``calibration`` when given, else
    ``data/calibration/severity_calibration.json`` when it exists, else the packaged default."""
    from rsgar.severity.fusion import DEFAULT_CALIBRATION
    if calibration is not None:
        if not Path(calibration).is_file():
            raise SystemExit(f"calibration file not found: {calibration}")
        path, used = Path(calibration), str(calibration)
    else:
        cand = ROOT / "data" / "calibration" / "severity_calibration.json"
        path, used = (cand, str(cand)) if cand.is_file() else (Path(DEFAULT_CALIBRATION), None)
    try:                                   # the tree models are stored next to the JSON, referenced by file name
        with open(path) as f:
            names = sorted({str(m["file"]) for m in (json.load(f).get("hgb_models") or {}).values()
                            if isinstance(m, Mapping) and m.get("file")})
    except (OSError, ValueError, AttributeError):
        names = []
    return used, {"path": _rel(path), "sha256": sha256_file(path), "packaged_default": used is None,
                  "model_files": {n: sha256_file(path.parent / n) for n in names}}


def _rel(path: os.PathLike) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def clamp_workers(workers: int) -> int:
    return max(1, min(int(workers), MAX_WORKERS_CAP))


def estimate_peak_memory_gb(megapixels: Sequence[float], workers: int) -> float:
    """Worst-case resident memory of a run: the ``workers`` largest photographs processed at the same time,
    each at ``WORKER_BASE_GB + WORKER_GB_PER_MEGAPIXEL * megapixels``."""
    top = sorted((float(m) for m in megapixels), reverse=True)[:max(1, int(workers))]
    return float(sum(WORKER_BASE_GB + WORKER_GB_PER_MEGAPIXEL * m for m in top))


def _approx_megapixels(path: os.PathLike, max_side: int) -> float:
    """Megapixels of an image after the ``max_side`` rule, from a 1/8-scale decode (within a few percent)."""
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if im is None:
        return 0.0
    h, w = RD.scaled_size(im.shape[0] * 8, im.shape[1] * 8, max_side)
    return h * w / 1e6


def _available_memory_gb() -> Optional[float]:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0 ** 2
    except OSError:
        pass
    return None


def memory_warning(entries: Sequence[RD.PairEntry], max_side: int, workers: int) -> Optional[str]:
    """A warning text when the estimated peak memory of the run exceeds 80 % of the available memory
    (``None`` otherwise, for capped runs up to ``MEMORY_SCAN_ABOVE`` px, or when the memory is unknown)."""
    if 0 < int(max_side or 0) <= MEMORY_SCAN_ABOVE:
        return None
    avail = _available_memory_gb()
    if avail is None:
        return None
    mp = [_approx_megapixels(e.mixture_path, max_side) for e in entries]
    need = estimate_peak_memory_gb(mp, workers)
    if need <= 0.8 * avail:
        return None
    return (f"WARNING: estimated peak memory {need:.1f} GB ({workers} worker(s), largest photograph "
            f"{max(mp):.1f} MP at about {WORKER_GB_PER_MEGAPIXEL} GB per megapixel) against {avail:.1f} GB "
            f"available. Use fewer workers, restrict --subsets, or set --max-side.")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def _clean_json(o):
    """NaN / inf -> None so the files are strict JSON."""
    if isinstance(o, dict):
        return {k: _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    return o


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_clean_json(obj), f, indent=1, default=_json_default)


def _header(config: os.PathLike, cfg: Mapping, cal_record: Mapping, data: os.PathLike, max_side: int,
            max_images: Optional[int], workers: int, methods: Sequence[str]) -> Dict:
    import cv2
    import scipy
    import skimage
    import sklearn
    return {"created": datetime.datetime.now().isoformat(timespec="seconds"),
            "protocol": "docs/EVALUATION_PLAN.md, section 7 (evaluation only)",
            "config": {"path": _rel(config), "sha256": sha256_file(config)},
            "calibration": dict(cal_record),
            "data": _rel(data), "max_side": int(max_side or 0),
            "resolution": "native" if not max_side else f"longer side <= {int(max_side)} px, area interpolation",
            "max_images": int(max_images) if max_images else None, "workers": int(workers),
            "methods": list(methods), "metrics": list(METRICS), "extra_metrics": list(EXTRA_METRICS),
            "lower_is_better": list(LOWER_IS_BETTER), "const_severity": CONST_S,
            "mask": "|I - T| > 5/255, any channel (rsgar.evaluation.metrics.reflection_mask)",
            "method_settings": {"li_brown": dict(cfg.get("li_brown", {})),
                                "yang": {"h": 0.03, "eps": 1e-6, "note": "defaults of baseline_yang.py"},
                                "restoration": cfg.get("restoration")},
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                         "skimage": skimage.__version__, "opencv": cv2.__version__, "sklearn": sklearn.__version__},
            "config_resolved": cfg}


def run(config: os.PathLike = ROOT / "results" / "tuned_config.yaml", data: os.PathLike = ROOT / "data" / "real",
        out: Optional[os.PathLike] = ROOT / "results" / "real", max_images: Optional[int] = None,
        workers: int = 2, max_side: Optional[int] = DEFAULT_MAX_SIDE, subsets: Optional[Sequence[str]] = None,
        calibration: Optional[os.PathLike] = None, methods: Sequence[str] = METHODS, quiet: bool = False) -> Dict:
    """Evaluate every listed pair and (when ``out`` is given) write the CSV / JSON / Markdown files.

    Returns the summary dictionary (with the per-image rows under ``"rows"``, which are not written to
    ``summary.json``)."""
    workers = clamp_workers(workers)
    max_side = int(max_side or 0)
    if not Path(config).is_file():
        raise SystemExit(f"config file not found: {config}")
    cfg = load_config(str(config))
    cal_path, cal_record = resolve_calibration(calibration)
    entries = RD.list_pairs(data, subsets, max_images)
    if not entries:
        raise SystemExit(f"no (mixture, transmission) pairs found under {data}"
                         + (f" for subsets {list(subsets)}" if subsets else ""))
    available = {k: v["pairs"] for k, v in RD.count_files(data).items()}
    warn = memory_warning(entries, max_side, workers)
    if warn:
        print(warn, file=sys.stderr, flush=True)
    header = _header(config, cfg, cal_record, data, max_side, max_images, workers, methods)
    order = list(dict.fromkeys(e.subset for e in entries))
    out = Path(out) if out is not None else None
    if out is not None:                      # config and calibration are on record before the first image
        write_json(out / "summary.json", {**header, "status": "running", "subsets": {}, "pooled": {}})

    files, writers = {}, {}
    if out is not None:
        for s in order:
            files[s] = open(out / f"{s}.csv", "w", newline="")
            writers[s] = csv.DictWriter(files[s], fieldnames=CSV_FIELDS, extrasaction="ignore")
            writers[s].writeheader()
    rows: List[Dict] = []
    skipped: Dict[str, List[str]] = {s: [] for s in order}
    t0 = time.perf_counter()
    tasks = [(e, max_side, tuple(methods)) for e in entries]

    def consume(results):
        for i, res in enumerate(results, 1):
            if res["skipped"]:
                skipped[res["subset"]].append(res["image"])
            for r in res["rows"]:
                rows.append(r)
                if out is not None:
                    writers[r["subset"]].writerow(r)
            if out is not None:
                files[res["subset"]].flush()
            if not quiet:
                print(f"[{i}/{len(tasks)}] {res['subset']}/{res['image']}"
                      + (" skipped (size mismatch)" if res["skipped"] else ""), flush=True)
    try:
        if workers == 1:
            _init_worker(cfg, cal_path)
            consume(map(_task, tasks))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                     initargs=(cfg, cal_path)) as pool:
                consume(pool.map(_task, tasks, chunksize=1))
    finally:
        for f in files.values():
            f.close()

    agg = aggregate(rows, methods)
    for s in order:
        b = agg["subsets"].setdefault(s, {"n_images": 0, "n_with_mask": 0, "mean_mask_fraction": None, "methods": {}})
        b["n_listed"] = sum(1 for e in entries if e.subset == s)
        b["n_available"] = available.get(s)
        b["n_skipped_size_mismatch"] = len(skipped[s])
        b["skipped_images"] = skipped[s]
        b["n_empty_mask"] = b["n_images"] - b["n_with_mask"]
    summary = {**header, "status": "complete", "elapsed_s": round(time.perf_counter() - t0, 1),
               "subsets": {s: agg["subsets"][s] for s in order}, "pooled": agg["pooled"]}
    if out is not None:
        write_json(out / "summary.json", summary)
        (out / "summary.md").write_text(summary_markdown(summary) + "\n")
    return {**summary, "rows": rows}


# ==========================================================================
# Resolution check
# ==========================================================================
def resolution_check(config: os.PathLike, data: os.PathLike, out: os.PathLike, images_per_subset: int = 3,
                     subsets: Optional[Sequence[str]] = None, calibration: Optional[os.PathLike] = None,
                     side: int = RESOLUTION_CHECK_SIDE) -> Dict:
    """RSGAR at ``--max-side 512`` and at native resolution on at most three images per subset.

    Every (image, resolution) runs alone in a fresh process, so the peak resident memory is that of one
    image.  The outputs are scored against the equally scaled reference; because the two resolutions give
    different images, the comparable quantity is the *gain over the input-unchanged row at the same
    resolution*.  Writes ``<out>/resolution_check.json`` and returns it."""
    import multiprocessing as mp
    n = max(1, min(int(images_per_subset), RESOLUTION_CHECK_IMAGES))
    cfg = load_config(str(config))
    cal_path, cal_record = resolve_calibration(calibration)
    entries = RD.list_pairs(data, subsets, n)
    tasks = [(e, s, cfg, cal_path) for e in entries for s in (side, 0)]
    results = []
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool:
        for i, res in enumerate(pool.map(_task_resolution, tasks, chunksize=1), 1):
            results.append(res)
            print(f"[{i}/{len(tasks)}] {res['subset']}/{res['image']} max_side={res['max_side'] or 'native'} "
                  f"peak {res['peak_rss_mb']:.0f} MB", flush=True)

    keys = ("PSNR", "SSIM", "PSNR_masked", "SSIM_masked", "SI", "NCC", "LMSE", "PSNR_outside")
    per_image, per_subset = [], {}
    for res in results:
        r_in = next(r for r in res["rows"] if r["method"] == INPUT)
        r_rs = next(r for r in res["rows"] if r["method"] == RSGAR_MAIN)
        per_image.append({"subset": res["subset"], "image": res["image"],
                          "setting": "native" if not res["max_side"] else f"max_side_{res['max_side']}",
                          "H": r_rs["H"], "W": r_rs["W"], "megapixels": round(r_rs["H"] * r_rs["W"] / 1e6, 3),
                          "scale": r_rs["scale"], "runtime_s": r_rs["runtime_s"], "peak_rss_mb": res["peak_rss_mb"],
                          "rss_before_image_mb": res["rss_before_image_mb"], "mask_fraction": r_rs["mask_fraction"],
                          "input": {k: r_in[k] for k in keys}, "rsgar": {k: r_rs[k] for k in keys},
                          "gain": {k: (r_rs[k] - r_in[k]) if _finite(r_rs[k]) and _finite(r_in[k]) else None
                                   for k in keys}})

    def mean(vals):
        vals = [float(v) for v in vals if _finite(v)]
        return float(np.mean(vals)) if vals else None
    settings = (f"max_side_{side}", "native")
    for s in dict.fromkeys(p["subset"] for p in per_image):
        per_subset[s] = {}
        for st in settings:
            ps = [p for p in per_image if p["subset"] == s and p["setting"] == st]
            per_subset[s][st] = {"n": len(ps), "mean_megapixels": mean(p["megapixels"] for p in ps),
                                 "mean_runtime_s": mean(p["runtime_s"] for p in ps),
                                 "max_runtime_s": max(p["runtime_s"] for p in ps),
                                 "max_peak_rss_mb": max(p["peak_rss_mb"] for p in ps),
                                 "input": {k: mean(p["input"][k] for p in ps) for k in keys},
                                 "rsgar": {k: mean(p["rsgar"][k] for p in ps) for k in keys},
                                 "gain": {k: mean(p["gain"][k] for p in ps) for k in keys}}
        a, b = per_subset[s][settings[0]], per_subset[s][settings[1]]
        per_subset[s]["native_minus_max_side"] = {
            "gain_PSNR_db": None if a["gain"]["PSNR"] is None else b["gain"]["PSNR"] - a["gain"]["PSNR"],
            "gain_PSNR_masked_db": None if a["gain"]["PSNR_masked"] is None or b["gain"]["PSNR_masked"] is None
            else b["gain"]["PSNR_masked"] - a["gain"]["PSNR_masked"],
            "gain_SSIM": None if a["gain"]["SSIM"] is None else b["gain"]["SSIM"] - a["gain"]["SSIM"],
            "runtime_ratio": b["mean_runtime_s"] / a["mean_runtime_s"] if a["mean_runtime_s"] else None}
    report = {"created": datetime.datetime.now().isoformat(timespec="seconds"),
              "purpose": "RSGAR at max-side 512 versus native resolution; at most 3 images per subset; "
                         "descriptive, not a tuning step",
              "config": {"path": _rel(config), "sha256": sha256_file(config)}, "calibration": cal_record,
              "images_per_subset": n, "settings": list(settings),
              "note": "gain = RSGAR minus input-unchanged at the same resolution; metrics of the two settings are "
                      "computed on different images (scaled reference) and are not directly comparable",
              "recommendation": RECOMMENDATION, "evidence": resolution_evidence(per_image),
              "per_subset": per_subset, "per_image": per_image}
    write_json(Path(out) / "resolution_check.json", report)
    return report


#: Recommendation recorded in ``resolution_check.json``.  Written after the check of 2026-11-12 (15 images);
#: the numbers it rests on are in that file (``evidence``, ``per_subset``, ``per_image``).
RECOMMENDATION = {
    "max_side_default": DEFAULT_MAX_SIDE,
    "setting": f"max_side_{DEFAULT_MAX_SIDE}",
    "reasons": [
        "Memory: RSGAR at native resolution needs about 1.2 to 1.4 GB of resident memory per megapixel "
        "(evidence.native_rss_mb_per_megapixel). The 5.7 MP Real20 photograph peaked at 6.8 GB in one process "
        "and took 68 s; the largest Real20 photograph (2304 x 3456, 8.0 MP) would need about 9.5 GB or more, "
        "above the roughly 8 GB that are free on the project machine even with a single worker. At max-side "
        "512 the peak is below 0.5 GB per worker and an image takes 1.4 to 2.2 s.",
        "Scale: the feature windows, guided-filter radii and context sigmas of RSGAR are fixed pixel sizes that "
        "were set and calibrated on 256 x 256 crops; 512 px is within a factor of two of that scale, a 3000 px "
        "photograph is more than a factor of ten away.",
        "Cost on the small sets: every SIR2 photograph is 540 x 400 and every Nature photograph 600 x 400, so "
        "512 removes 10 to 27 % of their pixels; on the checked images the gain of RSGAR over the unchanged "
        "input differs by at most 0.07 dB (PSNR and masked PSNR, per-subset means) between the two settings.",
        "One setting for all subsets keeps the protocol free of per-dataset parameters.",
    ],
    "not_a_reason": "Which setting gives RSGAR the better score was not used: three images per subset cannot "
                    "show it (Real20 gains at native / 512: +0.03 / +0.50, +0.14 / +0.04, -0.60 / +0.12 dB) and "
                    "choosing a setting by its test score is excluded by docs/EVALUATION_PLAN.md.",
    "caveats": [
        "Area downscaling smooths the pair, so absolute values at 512 are not comparable with published "
        "native-resolution numbers (the input-unchanged PSNR of the 15 checked images is 0.02 to 0.51 dB higher "
        "at 512 than at native resolution).",
        "docs/EVALUATION_PLAN.md makes native-resolution numbers the primary ones whenever both exist. Native "
        "is feasible for SIR2 and Nature (about 0.45 GB and 2 s per image): run them additionally with "
        "'--max-side 0 --subsets sir2 nature --out results/real_native'. Real20 at native resolution does not "
        "fit this machine's memory for its largest photographs, so its numbers carry the 512 px cap.",
    ],
}


def resolution_evidence(per_image: Sequence[Mapping]) -> Dict:
    """Memory and time figures of the check that the recommendation quotes."""
    nat = [p for p in per_image if p["setting"] == "native"]
    cap = [p for p in per_image if p["setting"] != "native"]
    if not nat or not cap:
        return {}
    slope = [(p["peak_rss_mb"] - p["rss_before_image_mb"]) / p["megapixels"] for p in nat if p["megapixels"] > 0]
    big = max(nat, key=lambda p: p["megapixels"])
    return {"native_rss_mb_per_megapixel": {"min": round(min(slope)), "max": round(max(slope)),
                                             "definition": "(peak RSS - RSS before the image) / megapixels"},
            "rss_before_image_mb": round(float(np.mean([p["rss_before_image_mb"] for p in per_image])), 1),
            "largest_native_image": {k: big[k] for k in ("subset", "image", "H", "W", "megapixels", "runtime_s",
                                                         "peak_rss_mb")},
            "max_side_peak_rss_mb_max": max(p["peak_rss_mb"] for p in cap),
            "max_side_runtime_s_max": max(p["runtime_s"] for p in cap),
            "native_runtime_s_max": max(p["runtime_s"] for p in nat)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "results" / "tuned_config.yaml"), help="frozen pipeline config")
    ap.add_argument("--data", default=str(ROOT / "data" / "real"), help="root of the real-photo subsets")
    ap.add_argument("--out", default=str(ROOT / "results" / "real"), help="output folder")
    ap.add_argument("--max-images", type=int, default=0, help="first N pairs of every subset (0 = all)")
    ap.add_argument("--workers", type=int, default=2, help=f"worker processes (at most {MAX_WORKERS_CAP})")
    ap.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE,
                    help="downscale so that the longer side is at most N px (0 = native resolution)")
    ap.add_argument("--subsets", nargs="+", default=None,
                    help="subsets to run: reporting subsets (sir2_wild) or datasets (sir2); default all")
    ap.add_argument("--calibration", default=None,
                    help="severity calibration JSON (default: data/calibration/severity_calibration.json, "
                         "else the packaged one)")
    ap.add_argument("--resolution-check", action="store_true",
                    help=f"only compare --max-side {RESOLUTION_CHECK_SIDE} with native on at most "
                         f"{RESOLUTION_CHECK_IMAGES} images per subset and write resolution_check.json")
    a = ap.parse_args(argv)
    if a.resolution_check:
        rep = resolution_check(a.config, a.data, a.out, RESOLUTION_CHECK_IMAGES, a.subsets, a.calibration)
        print(json.dumps(_clean_json({k: {s: {q: v[q] for q in ("mean_megapixels", "mean_runtime_s",
                                                               "max_peak_rss_mb", "gain")}
                                          for s, v in b.items() if s != "native_minus_max_side"}
                                      for k, b in rep["per_subset"].items()}), indent=1))
        return 0
    summary = run(a.config, a.data, a.out, a.max_images or None, a.workers, a.max_side, a.subsets, a.calibration)
    print(summary_markdown(summary))
    print(f"wrote {_rel(Path(a.out))}/ ({', '.join(f'{s}.csv' for s in summary['subsets'])}, summary.json, "
          f"summary.md) in {summary['elapsed_s']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
