#!/usr/bin/env python3
r"""Severity-guided fusion of deep reflection-removal outputs with the input: fit (with grouped cross-validation)
and frozen application.  Library: ``rsgar.deep_fusion`` (model, closed form, variants); docs:
``docs/DEEP_FUSION.md``.

The output is :math:`\hat T = I + g(S)\odot(D - I)` with :math:`D` the saved output of a released network
(``scripts/run_deep_baselines.py --save-outputs``) and :math:`S` a severity map.  CPU only; nothing here touches
the GPU.

Modes
=====
``fit``  (calibration data only)::

    .venv/bin/python scripts/fit_deep_fusion.py fit --root data/deep_outputs/calib --subset synthetic_calib \
        --method zhu2024 --severity dong2021_reflection --severity2 zhu2024 --synthetic-split data/synthetic/calib

  1. streams the images once and accumulates the sufficient statistics of every variant per image;
  2. splits the images with ``GroupKFold`` (groups = the source photograph ``transmission_source`` for synthetic
     data, ``<subset>/<scene>`` for real pairs) and fits every variant on the training folds;
  3. streams the images a second time and scores the held-out images with the fits of their fold (out-of-fold
     metrics: PSNR, PSNR_masked, PSNR_outside, SSIM (+ masked / outside), the deltas against the input, and the
     squared-error sums for pooled PSNR), together with the input, the raw network output and the oracles;
  4. fits every variant on all images (``final_fit.json``, frozen for ``apply``), draws the curves with
     cluster-bootstrap bands and writes the summaries.

``apply``  (a frozen fit on another set; fits nothing)::

    .venv/bin/python scripts/fit_deep_fusion.py apply --fit results/deep_fusion/<run>/final_fit.json \
        --root data/deep_outputs/eval --subset synthetic_test --synthetic-split data/synthetic/test

  Network, severity source(s), curves and options all come from the fit file; only the data location is given.
  (Per-image colour correction is part of a variant's rule and uses no ground truth; the oracle rows use the
  ground truth and are reporting bounds only.)

Data layout (``scripts/run_deep_baselines.py``): ``<root>/outputs/<method>/<subset>/<id>.png`` (8-bit output),
``<root>/maps/<label>/<subset>/<id>.png``.  A severity source is a map label under ``<root>/maps`` (e.g.
``dong2021_reflection``, ``zhu2024``, ``dong2021``, ``dsrnet``) or a folder of maps (``<id>.npy`` / ``<id>.png``,
optionally under ``<subset>/``), e.g. RSGAR severity maps.  Synthetic pairs: ``--synthetic-split`` (loaded with
``rsgar.physics_synthesis.SyntheticReflectionDataset``); real pairs: ``--real-root`` + ``--real-subsets`` (loaded
with ``rsgar.real_data.load_pair`` at ``--max-side``, default 512 as the GPU job).

Metrics are those of ``run_deep_baselines.score`` (``rsgar.evaluation.metrics``; mask :math:`|I-T| > 5/255`).
The raw row is scored from the saved 8-bit PNG (the baseline CSV scored the float output; the difference is
reported in ``summary.json`` -> ``consistency``).  Image kinds: ``identity`` (empty mask, :math:`I = T`; input
PSNR capped at 100 dB, so its deltas are not meaningful), ``negative`` (synthetic reflection-free hard negative
with a non-empty mask), ``reflection`` (the rest).  The scope ``masked`` = every image with a non-empty mask is
the primary one.  Harm = PSNR more than 1 dB below the input's.

Outputs (``--out-dir``, default ``results/deep_fusion/<run-name>/``): ``per_image.csv`` (out-of-fold in ``fit``
mode), ``summary.json`` (per-scope means, harm rates, pooled PSNR, paired differences against the raw output,
the best constant and the input with image- and source-level 95 % bootstrap CIs from
``rsgar.evaluation.statistical_tests.paired_comparison``), ``summary.md``, ``final_fit.json`` and ``folds.json``
(``fit``), ``g_curves.png`` / ``g_variants.png`` / ``g_2d.png`` (``fit``), ``images/`` (``--save-images``).

Resources: ``--workers`` processes (default 4, one thread each), images streamed (a few MB per worker), waits
while ``MemAvailable`` < ``--min-free-mb`` (default 2000).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsgar import deep_fusion as F  # noqa: E402

DEFAULT_OUT_BASE = ROOT / "results" / "deep_fusion"
METHODS = ("dsrnet", "dong2021", "zhu2024")
OWN_MAP = {"dsrnet": "dsrnet", "dong2021": "dong2021", "zhu2024": "zhu2024"}
HARM_DB = 1.0
METRICS = ("PSNR", "PSNR_masked", "PSNR_outside", "SSIM", "SSIM_masked", "SSIM_outside")
DELTAS = ("dPSNR", "dPSNR_masked", "dPSNR_outside", "dSSIM")
PAIRED_METRICS = ("PSNR", "PSNR_masked", "PSNR_outside", "SSIM")
FIXED_ROWS = ("input", "raw")
ORACLE_ROWS = ("oracle_image_const", "oracle_image_gate", "oracle_mask", "oracle_pixel")
SCOPES = ("masked", "reflection", "negative", "identity", "all")
KINDS = ("reflection", "negative", "identity")
CSV_FIELDS = (("mode", "method", "severity", "severity2", "variant", "subset", "image_id", "group", "fold", "kind",
               "H", "W", "mask_fraction") + METRICS + DELTAS
              + ("worse_1dB", "mean_weight", "SSE", "SSE_masked", "SSE_outside", "n_values", "n_values_masked",
                 "n_values_outside"))


# ======================================================================================================================
# Resources
# ======================================================================================================================
def available_memory_mb() -> Optional[float]:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def wait_for_memory(min_free_mb: float, what: str = "", poll_s: float = 30.0) -> None:
    while True:
        free = available_memory_mb()
        if free is None or free >= min_free_mb:
            return
        print(f"[fusion] waiting for memory ({free:.0f} MB available < {min_free_mb:.0f} MB) {what}", flush=True)
        time.sleep(poll_s)


def _init_worker() -> None:
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:                                   # pragma: no cover - cv2 is a dependency
        pass


def run_parallel(fn, items: Sequence, workers: int, chunksize: int = 4) -> List:
    """``[fn(x) for x in items]``, in order, over ``workers`` forked processes (in-process when ``workers <= 1``)."""
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx, initializer=_init_worker) as ex:
        return list(ex.map(fn, items, chunksize=max(1, int(chunksize))))


# ======================================================================================================================
# Data
# ======================================================================================================================
@dataclass
class Item:
    """One image: where its pair, its network output and its maps live."""
    image_id: str
    subset: str
    group: str
    source: str                         # "synthetic" | "real"
    split: str = ""                     # synthetic split folder
    entry: Any = None                   # rsgar.real_data.PairEntry for real pairs
    clean: int = 0


def is_folder_source(spec: Optional[str]) -> bool:
    return bool(spec) and (os.sep in str(spec) or Path(str(spec)).is_dir())


def severity_label(spec: Optional[str]) -> str:
    if not spec:
        return ""
    return Path(str(spec)).name if is_folder_source(spec) else str(spec)


def severity_path(spec: str, root: Path, subset: str, image_id: str) -> Optional[Path]:
    """Path of the map of ``image_id`` for a source ``spec`` (map label under ``<root>/maps`` or a folder)."""
    if is_folder_source(spec):
        base = Path(spec)
        for d in (base / subset, base):
            for ext in (".npy", ".png"):
                p = d / f"{image_id}{ext}"
                if p.exists():
                    return p
        return None
    p = Path(root) / "maps" / spec / subset / f"{image_id}.png"
    return p if p.exists() else None


def output_path(root: Path, method: str, subset: str, image_id: str) -> Path:
    return Path(root) / "outputs" / method / subset / f"{image_id}.png"


def list_items(cfg: Mapping[str, Any]) -> Tuple[List[Item], List[Dict[str, str]]]:
    """Items with a network output and the severity map(s); the rest is returned as ``missing``."""
    root = Path(cfg["root"])
    items: List[Item] = []
    missing: List[Dict[str, str]] = []
    if cfg.get("synthetic_split"):
        from rsgar.physics_synthesis import SyntheticReflectionDataset
        split = Path(cfg["synthetic_split"])
        ds = SyntheticReflectionDataset(split)
        subset = cfg["subset"]
        for sid in ds.ids:
            with open(split / sid / "meta.json") as f:
                meta = json.load(f)
            it = Item(sid, subset, str(meta.get("transmission_source", sid)), "synthetic", str(split), None,
                      int(bool(meta.get("clean", False))))
            items.append(it)
    else:
        from rsgar import real_data as RD
        for e in RD.list_pairs(cfg["real_root"], cfg.get("real_subsets") or None):
            items.append(Item(e.name, e.subset, f"{e.subset}/{e.scene}", "real", "", e, 0))
    ok: List[Item] = []
    for it in items:
        why = []
        if not output_path(root, cfg["method"], it.subset, it.image_id).exists():
            why.append("output")
        for key in ("severity", "severity2"):
            if cfg.get(key) and severity_path(cfg[key], root, it.subset, it.image_id) is None:
                why.append(key)
        if why:
            missing.append({"subset": it.subset, "image_id": it.image_id, "missing": "+".join(why)})
        else:
            ok.append(it)
    if cfg.get("limit"):
        ok = ok[:int(cfg["limit"])]
    return ok, missing


def load_item(it: Item, cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """``I, T, D`` (float64 RGB in [0,1]), ``S1`` (and ``S2``), the reflection mask and the image kind."""
    from rsgar.evaluation import metrics as M
    from rsgar.real_data import read_rgb
    root = Path(cfg["root"])
    if it.source == "synthetic":
        from rsgar.physics_synthesis import read_image
        d = Path(it.split) / it.image_id
        I, T = read_image(d / "mixture.png"), read_image(d / "transmission.png")
    else:
        from rsgar.real_data import load_pair
        rec = load_pair(it.entry, cfg.get("max_side") or None)
        I, T = rec.mixture, rec.transmission
    D = read_rgb(output_path(root, cfg["method"], it.subset, it.image_id))
    if D.shape != I.shape:
        raise ValueError(f"{it.subset}/{it.image_id}: output {D.shape} vs input {I.shape}")
    out = {"I": I.astype(np.float64), "T": T.astype(np.float64), "D": D.astype(np.float64)}
    for key, name in (("severity", "S1"), ("severity2", "S2")):
        if cfg.get(key):
            S = F.read_severity_map(severity_path(cfg[key], root, it.subset, it.image_id))
            if S.shape != I.shape[:2]:
                raise ValueError(f"{it.subset}/{it.image_id}: {key} map {S.shape} vs image {I.shape[:2]}")
            out[name] = S
        else:
            out[name] = None
    mask = M.reflection_mask(I, T)
    out["mask"] = mask
    if not mask.any():
        out["kind"] = "identity"
    elif it.clean:
        out["kind"] = "negative"
    else:
        out["kind"] = "reflection"
    return out


# ======================================================================================================================
# Variants
# ======================================================================================================================
@dataclass
class Recipe:
    """How to fit one variant: its fitter, severity mode and options."""
    name: str
    fitter: str
    severity: str = "s1"
    smooth: Optional[Dict[str, Any]] = None
    colour: Optional[Dict[str, Any]] = None
    freq_sigma: Optional[float] = None

    def key(self, n_bins_1d: int, n_grid: int) -> str:
        return F.stats_key(self.severity, self.colour, self.freq_sigma, n_grid if self.severity == "2d" else n_bins_1d)


def parse_fit_kinds(spec: str) -> set:
    if not spec or spec.strip() == "all":
        return set(KINDS)
    out = {x.strip() for x in spec.split(",") if x.strip()}
    bad = out - set(KINDS)
    if bad:
        raise SystemExit(f"unknown image kind(s) {sorted(bad)}; use {KINDS}")
    return out


def _is_quantile(spec) -> bool:
    return isinstance(spec, str) and spec.strip().lower().startswith("q")


def _hist_job(it: Item, cfg: Mapping[str, Any], n_bins: int) -> Optional[np.ndarray]:
    """Histogram of the first severity map of one image (no ground truth involved)."""
    p = severity_path(cfg["severity"], Path(cfg["root"]), it.subset, it.image_id)
    try:
        return np.bincount(F.bin_index(F.read_severity_map(p), n_bins).ravel(), minlength=n_bins)
    except Exception:
        return None


def resolve_tau(spec, hist: Optional[np.ndarray]) -> float:
    """A threshold given as a number, or as ``q<p>`` = the ``p``-quantile of the pixel distribution of ``S1`` over
    the fit data (upper edge of the bin that reaches ``p``, so that ``S < tau`` keeps that bin)."""
    if not _is_quantile(spec):
        return float(spec)
    q = float(str(spec).strip()[1:])
    if not 0.0 < q < 1.0 or hist is None or hist.sum() <= 0:
        raise SystemExit(f"bad quantile threshold {spec!r}")
    n = len(hist)
    b = int(np.searchsorted(np.cumsum(hist) / hist.sum(), q))
    return float(min(1.0, (b + 0.5) / (n - 1)))


def default_recipes(args) -> List[Recipe]:
    smooth = {"radius": int(args.smooth_radius), "eps": float(args.smooth_eps)}
    colour = {"tau": float(args.colour_tau)}
    sig = float(args.freq_sigma)
    rs = [Recipe("const", "constant"),
          Recipe("iso", "isotonic"),
          Recipe("logistic", "logistic"),
          Recipe("iso_asym", "isotonic_asym"),
          Recipe("iso_smooth", "isotonic", smooth=smooth),
          Recipe("colour_only", "one", colour=colour),
          Recipe("colour_iso", "isotonic", colour=colour),
          Recipe("colour_iso_smooth", "isotonic", smooth=smooth, colour=colour),
          Recipe("freq_low", "zero", freq_sigma=sig),
          Recipe("freq_iso", "isotonic", freq_sigma=sig)]
    if args.severity2:
        rs += [Recipe("s2_iso", "isotonic", "s2"),
               Recipe("max_iso", "isotonic", "max"),
               Recipe("mean_iso", "isotonic", "mean"),
               Recipe("iso2d", "isotonic2d", "2d")]
    if args.variants:
        want = [v.strip() for v in args.variants.split(",") if v.strip()]
        known = {r.name for r in rs}
        bad = [w for w in want if w not in known]
        if bad:
            raise SystemExit(f"unknown variant(s) {bad}; available: {sorted(known)}")
        rs = [r for r in rs if r.name in want]
    return rs


def fit_recipe(r: Recipe, stats: F.FusionStats, args) -> F.FusionVariant:
    g = F.fit_curve(r.fitter, stats, asym_lambda=float(args.asym_lambda), asym_tau=float(args.asym_tau))
    return F.FusionVariant(r.name, g, r.severity, r.smooth, r.colour, r.freq_sigma, r.fitter)


def _cached_colour_map(cache: Dict[str, Any], v: F.FusionVariant, x: Mapping[str, Any]):
    """One colour map per image and parameter set, shared by the variants that use it."""
    if not v.colour:
        return None
    k = json.dumps(v.colour, sort_keys=True)
    if k not in cache:
        cache[k] = v.colour_map(x["I"], x["D"], x["S1"])
    return cache[k]


def _stats_job(it: Item, cfg: Mapping[str, Any], keys: Mapping[str, Tuple[str, Optional[dict], Optional[float], int]]
               ) -> Dict[str, Any]:
    """Pass 1: the statistics of every distinct fit key for one image."""
    try:
        x = load_item(it, cfg)
    except Exception as err:                                      # recorded, never dropped silently
        return {"error": f"{type(err).__name__}: {err}"}
    out = {"kind": x["kind"], "stats": {}}
    cmaps: Dict[str, Any] = {}
    for key, (sev, colour, freq, nb) in keys.items():
        v = F.FusionVariant("_", F.ConstantG(1.0), sev, None, colour, freq)
        cm = _cached_colour_map(cmaps, v, x)
        s = v.stats(x["I"], x["D"], x["T"], x["S1"], x["S2"], nb, colour_map=cm)
        out["stats"][key] = (s.A, s.B, s.C, s.N)
    return out


# ======================================================================================================================
# Scoring
# ======================================================================================================================
def score(O: np.ndarray, T: np.ndarray, I: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """The metrics of ``run_deep_baselines.score`` used here (same functions), plus squared-error sums."""
    from rsgar.evaluation import metrics as M
    smap = M.ssim_map(np.asarray(O, np.float32), np.asarray(T, np.float32))   # float32, as the baseline CSV
    n_in, n_out = int(mask.sum()), int((~mask).sum())
    err = np.sum((np.asarray(O, np.float64) - np.asarray(T, np.float64)) ** 2, axis=-1)
    c = O.shape[-1]
    return {"PSNR": M.psnr(O, T), "PSNR_masked": M.masked_psnr(O, T, I), "PSNR_outside": M.psnr(O, T, ~mask),
            "SSIM": float(smap.mean()), "SSIM_masked": float(smap[mask].mean()) if n_in >= 1 else float("nan"),
            "SSIM_outside": float(smap[~mask].mean()) if n_out >= 16 else float("nan"),
            "SSE": float(err.sum()), "SSE_masked": float(err[mask].sum()), "SSE_outside": float(err[~mask].sum()),
            "n_values": int(err.size * c), "n_values_masked": n_in * c, "n_values_outside": n_out * c}


def _delta(a: float, b: float) -> float:
    return float(a - b) if (math.isfinite(a) and math.isfinite(b)) else float("nan")


def _write_png(path: Path, img: np.ndarray) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.round(np.clip(img, 0, 1) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR))


def _eval_job(job: Tuple[Item, int, List[Dict[str, Any]]], cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Pass 2: score the input, the raw output, every variant (fitted without this image's fold) and the oracles."""
    it, fold, variant_json = job
    try:
        x = load_item(it, cfg)
    except Exception as err:
        return {"error": f"{type(err).__name__}: {err}", "rows": []}
    I, T, D, mask = x["I"], x["T"], x["D"], x["mask"]
    base = {"mode": cfg["mode"], "method": cfg["method"], "severity": severity_label(cfg.get("severity")),
            "severity2": severity_label(cfg.get("severity2")), "subset": it.subset, "image_id": it.image_id,
            "group": it.group, "fold": fold, "kind": x["kind"], "H": I.shape[0], "W": I.shape[1],
            "mask_fraction": float(mask.mean())}
    outputs: List[Tuple[str, np.ndarray, float]] = [("input", I, 0.0), ("raw", D, 1.0)]
    cmaps: Dict[str, Any] = {}
    for vj in variant_json:
        v = F.FusionVariant.from_json(vj)
        O, Wm = v.apply(I, D, x["S1"], x["S2"], return_weights=True, colour_map=_cached_colour_map(cmaps, v, x))
        outputs.append((v.name, O, float(Wm.mean())))
    if cfg.get("oracles", True):
        w_c = F.oracle_image_constant(I, D, T)
        outputs.append(("oracle_image_const", F.apply_fusion(I, D, np.zeros(I.shape[:2]), w_c), w_c))
        gate = F.oracle_image_gate(I, D, T)
        outputs.append(("oracle_image_gate", D if gate else I, gate))
        mw = mask.astype(np.float64)
        outputs.append(("oracle_mask", (1 - mw)[..., None] * I + mw[..., None] * D, float(mw.mean())))
        pw = F.oracle_pixel_weights(I, D, T)
        outputs.append(("oracle_pixel", (1 - pw)[..., None] * I + pw[..., None] * D, float(pw.mean())))
    rows, ref = [], None
    for name, O, mw_ in outputs:
        sc = score(O, T, I, mask)
        if name == "input":
            ref = sc
        row = dict(base, variant=name, **sc, mean_weight=mw_)
        row.update({"dPSNR": _delta(sc["PSNR"], ref["PSNR"]), "dPSNR_masked": _delta(sc["PSNR_masked"],
                                                                                     ref["PSNR_masked"]),
                    "dPSNR_outside": _delta(sc["PSNR_outside"], ref["PSNR_outside"]),
                    "dSSIM": _delta(sc["SSIM"], ref["SSIM"])})
        row["worse_1dB"] = int(math.isfinite(row["dPSNR"]) and row["dPSNR"] < -HARM_DB)
        rows.append(row)
        if cfg.get("save_images") and name not in ("input",) and (name in cfg.get("save_variants", ()) or
                                                                  not cfg.get("save_variants")):
            _write_png(Path(cfg["out_dir"]) / "images" / name / it.subset / f"{it.image_id}.png", O)
    return {"rows": rows}


# ======================================================================================================================
# Summaries
# ======================================================================================================================
def _finite(vals) -> np.ndarray:
    a = np.asarray([float(v) for v in vals], np.float64)
    return a[np.isfinite(a)]


def _pooled_psnr(sse: float, n: float) -> float:
    if n <= 0:
        return float("nan")
    return float(10.0 * np.log10(1.0 / max(sse / n, 1e-10)))


def scope_rows(rows: Sequence[Mapping], scope: str) -> List[Mapping]:
    if scope == "all":
        return list(rows)
    if scope == "masked":
        return [r for r in rows if r["kind"] != "identity"]
    return [r for r in rows if r["kind"] == scope]


def describe(rs: Sequence[Mapping]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(rs)}
    for m in METRICS + DELTAS + ("mean_weight",):
        v = _finite(r[m] for r in rs)
        out[m] = float(v.mean()) if v.size else None
    d = _finite(r["dPSNR"] for r in rs)
    out["median_dPSNR"] = float(np.median(d)) if d.size else None
    out["harm_rate"] = float(np.mean(d < -HARM_DB)) if d.size else None
    out["worse_rate"] = float(np.mean(d < -1e-9)) if d.size else None
    out["better_rate"] = float(np.mean(d > 1e-9)) if d.size else None
    out["worst_dPSNR"] = float(d.min()) if d.size else None
    for suf in ("", "_masked", "_outside"):
        out[f"pooled_PSNR{suf}"] = _pooled_psnr(sum(float(r[f"SSE{suf}"]) for r in rs),
                                                sum(float(r[f"n_values{suf}"]) for r in rs))
    return out


def _paired(a_rows: Sequence[Mapping], b_rows: Sequence[Mapping], metric: str) -> Dict[str, Any]:
    from rsgar.evaluation.statistical_tests import paired_comparison
    b = {(r["subset"], r["image_id"]): r for r in b_rows}
    pa, pb, cl = [], [], []
    for r in a_rows:
        q = b.get((r["subset"], r["image_id"]))
        if q is None:
            continue
        pa.append(float(r[metric]))
        pb.append(float(q[metric]))
        cl.append(r["group"])
    if not pa:
        return {"n": 0}
    pc = paired_comparison(pa, pb, higher_is_better=True, clusters=cl)
    keep = ("n", "mean_diff", "median_diff", "win_rate", "ci95_lo", "ci95_hi", "p_wilcoxon", "n_clusters",
            "mean_diff_cluster", "win_rate_cluster", "ci_cluster", "p_cluster")
    return {k: pc.get(k) for k in keep}


def summarise(rows: Sequence[Mapping], order: Sequence[str], paired_scopes: Sequence[str] = ("masked",),
              baselines: Sequence[str] = ("raw", "const", "input")) -> Dict[str, Any]:
    by_v: Dict[str, List[Mapping]] = {}
    for r in rows:
        by_v.setdefault(r["variant"], []).append(r)
    names = [v for v in order if v in by_v] + [v for v in by_v if v not in order]
    out: Dict[str, Any] = {"variants": names, "scopes": {}, "paired": {}}
    for sc in SCOPES:
        blk = {v: describe(scope_rows(by_v[v], sc)) for v in names}
        if blk and next(iter(blk.values()))["n"]:
            out["scopes"][sc] = blk
    for sc in paired_scopes:
        if sc not in out["scopes"]:
            continue
        pblk: Dict[str, Any] = {}
        for v in names:
            if v == "input":
                continue
            pblk[v] = {}
            for b in baselines:
                if b == v or b not in by_v:
                    continue
                pblk[v][f"vs_{b}"] = {m: _paired(scope_rows(by_v[v], sc), scope_rows(by_v[b], sc), m)
                                      for m in PAIRED_METRICS}
        out["paired"][sc] = pblk
    return out


def _f(v, d=2, sign=False) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def summary_markdown(summary: Mapping[str, Any], title: str) -> str:
    lines = [f"# {title}", ""]
    run = summary.get("run", {})
    lines += [f"Mode `{run.get('mode')}`, method `{run.get('method')}`, severity `{run.get('severity')}`"
              + (f" + `{run.get('severity2')}`" if run.get("severity2") else "")
              + f", data `{run.get('data')}` (subset `{run.get('subset')}`), {summary.get('data', {}).get('n_images')}"
              f" images in {summary.get('data', {}).get('n_groups')} groups"
              + (f", {run.get('n_folds')}-fold GroupKFold (out-of-fold numbers)" if run.get("mode") == "fit" else "")
              + ".", ""]
    res = summary["results"]
    sc = res["scopes"].get("masked")
    pr = res["paired"].get("masked", {})
    if sc:
        lines += ["## Images with a non-empty reflection mask (primary scope)", "",
                  "| Variant | n | PSNR | PSNR in mask | PSNR outside | SSIM | ΔPSNR vs input | harm (>1 dB) | worse "
                  "| pooled PSNR | Δ vs raw [95% source CI] | Δ vs const [95% source CI] |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for v in res["variants"]:
            if v not in sc:
                continue
            s = sc[v]

            def ci(key):
                q = pr.get(v, {}).get(key, {}).get("PSNR")
                if not q or not q.get("n"):
                    return "–"
                lo, hi = (q.get("ci_cluster") or [None, None])[:2]
                return f"{_f(q['mean_diff'], 2, True)} [{_f(lo, 2, True)}, {_f(hi, 2, True)}]"
            lines.append(f"| {v} | {s['n']} | {_f(s['PSNR'])} | {_f(s['PSNR_masked'])} | {_f(s['PSNR_outside'])} | "
                         f"{_f(s['SSIM'], 4)} | {_f(s['dPSNR'], 2, True)} | {_f(100 * (s['harm_rate'] or 0), 1)}% | "
                         f"{_f(100 * (s['worse_rate'] or 0), 1)}% | {_f(s['pooled_PSNR'])} | {ci('vs_raw')} | "
                         f"{ci('vs_const')} |")
        lines.append("")
    idn = res["scopes"].get("identity")
    if idn:
        lines += ["## Identity images (empty mask, I = T; input PSNR is capped at 100 dB)", "",
                  "| Variant | n | mean PSNR | pooled PSNR | SSIM | mean weight |", "|---|---:|---:|---:|---:|---:|"]
        for v in res["variants"]:
            if v in idn:
                s = idn[v]
                lines.append(f"| {v} | {s['n']} | {_f(s['PSNR'])} | {_f(s['pooled_PSNR'])} | {_f(s['SSIM'], 4)} | "
                             f"{_f(s['mean_weight'], 3)} |")
        lines.append("")
    cons = summary.get("consistency")
    if cons:
        lines += [f"Consistency: raw-output PSNR from the 8-bit PNG vs the baseline CSV: mean |Δ| "
                  f"{_f(cons.get('raw_psnr_mean_abs_diff'), 4)} dB over {cons.get('n_matched')} images; input "
                  f"PSNR mean |Δ| {_f(cons.get('input_psnr_mean_abs_diff'), 4)} dB.", ""]
    return "\n".join(lines) + "\n"


def consistency_check(rows: Sequence[Mapping], root: Path, method: str, synthetic: bool) -> Optional[Dict[str, Any]]:
    """Compare the raw / input PSNR computed here with the baseline CSV of ``run_deep_baselines.py``."""
    p = Path(root) / ("synthetic_per_image.csv" if synthetic else "real_per_image.csv")
    if not p.exists():
        return None
    ref: Dict[Tuple[str, str, str], float] = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("status", "ok") == "ok" and r.get("method") in (method, "input") and r.get("PSNR"):
                try:
                    ref[(r["method"], r["subset"], r["image_id"])] = float(r["PSNR"])
                except ValueError:
                    pass
    out: Dict[str, Any] = {"csv": str(p)}
    for name, key in (("raw", method), ("input", "input")):
        diffs = [abs(float(r["PSNR"]) - ref[(key, r["subset"], r["image_id"])]) for r in rows
                 if r["variant"] == name and (key, r["subset"], r["image_id"]) in ref and r["kind"] != "identity"]
        out[f"{name}_psnr_mean_abs_diff"] = float(np.mean(diffs)) if diffs else None
        out[f"{name}_psnr_max_abs_diff"] = float(np.max(diffs)) if diffs else None
        out[f"{name}_n_matched"] = len(diffs)
    out["n_matched"] = out.get("raw_n_matched", 0)
    return out


def write_csv(path: Path, rows: Sequence[Mapping], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(v, float) and not math.isfinite(v)) else v) for k, v in r.items()})


# ======================================================================================================================
# Plots
# ======================================================================================================================
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def plot_curves(path: Path, stats: F.FusionStats, final: Mapping[str, F.FusionVariant],
                bands: Mapping[str, np.ndarray], grid: np.ndarray, title: str, sev_label: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(7.0, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    c = stats.centres()
    y = stats.targets()
    ok = np.isfinite(y) & (stats.A > 0)
    wrel = stats.A[ok] / stats.A[ok].max() if ok.any() else np.array([])
    ax.scatter(c[ok], np.clip(y[ok], -0.25, 1.25), s=4 + 40 * wrel, color=INK2, alpha=0.35, linewidths=0,
               label="bin optimum w* = ΣB/ΣA (clipped to view)")
    curves = [("iso", "isotonic", SERIES[0], True), ("logistic", "logistic", SERIES[1], True),
              ("iso_asym", "isotonic, asymmetric", SERIES[2], False)]
    for name, label, col, band in curves:
        if name not in final:
            continue
        band = band and name in bands
        if band:
            lo, hi = np.percentile(bands[name], [2.5, 97.5], axis=0)
            ax.fill_between(grid, lo, hi, color=col, alpha=0.14, linewidth=0)
        ax.plot(grid, final[name].g(grid), color=col, linewidth=2.0,
                label=label + (" (band: 95% source bootstrap)" if band else ""))
    if "const" in final:
        ax.axhline(final["const"].g(np.zeros(1))[0], color=INK2, linewidth=1.5, linestyle="--",
                   label=f"best constant {final['const'].g(np.zeros(1))[0]:.3f}")
    ax.set_ylim(-0.27, 1.27)
    ax.set_ylabel("blend weight g(S)", color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    _style(ax)
    n = stats.N / max(stats.N.sum(), 1)
    a = stats.A / max(stats.A.sum(), 1e-300)
    width = 1.0 / (stats.n_bins - 1)
    axh.bar(c, n, width=width, color=SERIES[0], alpha=0.55, label="share of pixels", linewidth=0)
    axh.plot(c, a, color=SERIES[1], linewidth=1.5, label="share of Σ‖D−I‖² (fit weight)")
    axh.set_yscale("log")
    axh.set_ylabel("share", color=INK, fontsize=9)
    axh.set_xlabel(f"severity S ({sev_label})", color=INK, fontsize=9)
    axh.legend(fontsize=7.5, frameon=False, loc="upper right")
    _style(axh)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_variants(path: Path, final: Mapping[str, F.FusionVariant], bands: Mapping[str, np.ndarray],
                  grid: np.ndarray, title: str, sev_label: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    names = [("iso", "isotonic on D − I"), ("colour_iso", "isotonic on colour-corrected D − I"),
             ("freq_iso", "isotonic on high-pass of D − I"), ("max_iso", "isotonic on max(S1, S2)"),
             ("mean_iso", "isotonic on mean(S1, S2)")]
    k = 0
    for name, label in names:
        if name not in final:
            continue
        col = SERIES[k]
        k += 1
        if name in bands:
            lo, hi = np.percentile(bands[name], [2.5, 97.5], axis=0)
            ax.fill_between(grid, lo, hi, color=col, alpha=0.15, linewidth=0)
        ax.plot(grid, final[name].g(grid), color=col, linewidth=2.0, label=label)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(f"severity S ({sev_label})", color=INK, fontsize=9)
    ax.set_ylabel("blend weight g(S)", color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_2d(path: Path, variant: F.FusionVariant, title: str, s1: str, s2: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = np.asarray(variant.g.values, np.float64)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(v, origin="lower", extent=(0, 1, 0, 1), vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xlabel(f"S2 ({s2})", color=INK, fontsize=9)
    ax.set_ylabel(f"S1 ({s1})", color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("g(S1, S2)", fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# ======================================================================================================================
# Modes
# ======================================================================================================================
def _cfg(args, mode: str, method: str, severity: str, severity2: Optional[str], out_dir: Path) -> Dict[str, Any]:
    return {"mode": mode, "root": str(Path(args.root)), "subset": args.subset, "method": method,
            "severity": severity, "severity2": severity2 or None, "synthetic_split": args.synthetic_split,
            "real_root": args.real_root, "real_subsets": args.real_subsets, "max_side": int(args.max_side),
            "limit": int(args.limit or 0), "oracles": not args.no_oracles, "save_images": bool(args.save_images),
            "save_variants": tuple(v for v in (args.save_variants or "").split(",") if v),
            "out_dir": str(out_dir)}


def _data_desc(cfg: Mapping[str, Any]) -> str:
    if cfg.get("synthetic_split"):
        return str(cfg["synthetic_split"])
    return f"{cfg['real_root']} [{','.join(cfg.get('real_subsets') or ['all'])}]"


def _resolve_out(args, run_name: str) -> Path:
    out = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_BASE / run_name
    out.mkdir(parents=True, exist_ok=True)
    return out


def _check_data_args(args) -> None:
    if bool(args.synthetic_split) == bool(args.real_root):
        raise SystemExit("give exactly one of --synthetic-split and --real-root")


def run_fit(args) -> Dict[str, Any]:
    from sklearn.model_selection import GroupKFold
    _check_data_args(args)
    if args.method not in METHODS:
        raise SystemExit(f"--method must be one of {METHODS}")
    severity = args.severity or OWN_MAP[args.method]
    run_name = args.run_name or "__".join(x for x in (args.method, "S-" + severity_label(severity)
                                                      + (("+" + severity_label(args.severity2))
                                                         if args.severity2 else ""), args.subset) if x)
    out_dir = _resolve_out(args, run_name)
    cfg = _cfg(args, "fit", args.method, severity, args.severity2, out_dir)
    t0 = time.perf_counter()
    items, missing = list_items(cfg)
    if not items:
        raise SystemExit(f"no usable images (missing: {len(missing)})")
    groups = np.asarray([it.group for it in items])
    n_groups = len(set(groups.tolist()))
    k = min(int(args.n_folds), n_groups)
    if k < 2:
        raise SystemExit("need at least two groups for cross-validation")
    fold = np.empty(len(items), np.int64)
    for f_, (_, te) in enumerate(GroupKFold(n_splits=k).split(np.zeros(len(items)), groups=groups)):
        fold[te] = f_
    nb, ng = int(args.n_bins), int(args.n_grid)
    tau_specs = {"colour_tau": str(args.colour_tau), "asym_tau": str(args.asym_tau)}
    hist = None
    if any(_is_quantile(v) for v in tau_specs.values()):
        hs = run_parallel(functools.partial(_hist_job, cfg=cfg, n_bins=nb), items, args.workers, chunksize=16)
        hist = np.sum([h for h in hs if h is not None], axis=0)
    args.colour_tau = resolve_tau(tau_specs["colour_tau"], hist)
    args.asym_tau = resolve_tau(tau_specs["asym_tau"], hist)
    recipes = default_recipes(args)
    keys = {r.key(nb, ng): (r.severity, r.colour, r.freq_sigma, ng if r.severity == "2d" else nb) for r in recipes}
    print(f"[fusion] fit {args.method} S={severity_label(severity)}"
          f"{'+' + severity_label(args.severity2) if args.severity2 else ''}: {len(items)} images, {n_groups} groups, "
          f"{k} folds, {len(recipes)} variants, {len(keys)} statistic sets; missing {len(missing)}; colour tau "
          f"{args.colour_tau:.4f} ({tau_specs['colour_tau']}), asym tau {args.asym_tau:.4f} ({tau_specs['asym_tau']})",
          flush=True)

    # ---- pass 1: sufficient statistics -------------------------------------------------------------------------
    wait_for_memory(args.min_free_mb, "before pass 1")
    res1 = run_parallel(functools.partial(_stats_job, cfg=cfg, keys=keys), items, args.workers)
    bad = [(it, r["error"]) for it, r in zip(items, res1) if "error" in r]
    if bad:
        print(f"[fusion] {len(bad)} images failed to load, e.g. {bad[0][1]}", flush=True)
    keep = [i for i, r in enumerate(res1) if "error" not in r]
    items = [items[i] for i in keep]
    fold, groups = fold[keep], groups[keep]
    res1 = [res1[i] for i in keep]
    kinds = [r["kind"] for r in res1]
    stacks = {key: F.FusionStatsStack([F.FusionStats(*r["stats"][key]) for r in res1]) for key in keys}
    del res1
    fit_kinds = parse_fit_kinds(args.fit_kinds)
    in_fit = np.asarray([kd in fit_kinds for kd in kinds])
    if not in_fit.any():
        raise SystemExit(f"no images of the kinds {sorted(fit_kinds)} to fit on")
    fit_idx = np.where(in_fit)[0]
    t1 = time.perf_counter()
    print(f"[fusion] pass 1 done in {t1 - t0:.0f} s", flush=True)

    # ---- fold fits -------------------------------------------------------------------------------------------
    fold_variants: Dict[int, List[Dict[str, Any]]] = {}
    fold_curves: Dict[str, List[Dict[str, Any]]] = {}
    for f_ in range(k):
        train = np.where((fold != f_) & in_fit)[0]
        vs = []
        for r in recipes:
            v = fit_recipe(r, stacks[r.key(nb, ng)].total(train), args)
            vs.append(v.to_json())
            fold_curves.setdefault(r.name, []).append(v.g.to_json())
        fold_variants[f_] = vs

    # ---- pass 2: out-of-fold scoring -------------------------------------------------------------------------
    wait_for_memory(args.min_free_mb, "before pass 2")
    jobs = [(it, int(fold[i]), fold_variants[int(fold[i])]) for i, it in enumerate(items)]
    res2 = run_parallel(functools.partial(_eval_job, cfg=cfg), jobs, args.workers)
    rows = [row for r in res2 for row in r["rows"]]
    eval_errors = [{"image_id": it.image_id, "error": r["error"]} for it, r in zip(items, res2) if "error" in r]
    t2 = time.perf_counter()
    print(f"[fusion] pass 2 done in {t2 - t1:.0f} s ({len(rows)} rows)", flush=True)

    # ---- final fit on all images (frozen for apply) -----------------------------------------------------------
    final = {r.name: fit_recipe(r, stacks[r.key(nb, ng)].total(fit_idx), args) for r in recipes}
    fit_doc = {"format": "rsgar.deep_fusion/1", "frozen": True,
               "created": datetime.datetime.now().isoformat(timespec="seconds"),
               "method": args.method, "severity": severity, "severity2": args.severity2 or None,
               "severity_label": severity_label(severity), "severity2_label": severity_label(args.severity2),
               "n_bins": nb, "n_grid": ng,
               "options": {"asym_lambda": args.asym_lambda, "asym_tau": args.asym_tau,
                           "asym_tau_spec": tau_specs["asym_tau"], "colour_tau_spec": tau_specs["colour_tau"],
                           "smooth_radius": args.smooth_radius, "smooth_eps": args.smooth_eps,
                           "colour_tau": args.colour_tau, "freq_sigma": args.freq_sigma,
                           "fit_kinds": sorted(fit_kinds)},
               "fitted_on": {"root": cfg["root"], "subset": cfg["subset"], "data": _data_desc(cfg),
                             "fit_kinds": sorted(fit_kinds), "n_images": int(len(fit_idx)),
                             "n_groups": int(len(set(groups[fit_idx].tolist()))),
                             "n_images_listed": len(items)},
               "variants": {name: v.to_json() for name, v in final.items()}}
    F.save_json(out_dir / "final_fit.json", fit_doc)
    F.save_json(out_dir / "folds.json", {"n_folds": k, "folds": {it.image_id: int(fold[i])
                                                                 for i, it in enumerate(items)},
                                         "fold_curves": fold_curves})

    # ---- bootstrap bands and plots ----------------------------------------------------------------------------
    grid = np.linspace(0.0, 1.0, 101)
    bands: Dict[str, np.ndarray] = {}
    band_json: Dict[str, Any] = {}
    plots: List[str] = []
    if args.n_boot > 0:
        for r in recipes:
            if r.fitter in ("isotonic", "logistic", "isotonic_asym") and r.smooth is None and r.severity != "2d":
                sub = F.FusionStatsStack([stacks[r.key(nb, ng)][int(i)] for i in fit_idx])
                bands[r.name] = F.bootstrap_curves(sub, groups[fit_idx], r.fitter, grid, args.n_boot,
                                                   seed=0, asym_lambda=args.asym_lambda, asym_tau=args.asym_tau)
                lo, mid, hi = np.percentile(bands[r.name], [2.5, 50, 97.5], axis=0)
                band_json[r.name] = {"grid": grid.tolist(), "lo": lo.tolist(), "median": mid.tolist(),
                                     "hi": hi.tolist()}
    raw_key = F.stats_key("s1", None, None, nb)
    sev_lab = severity_label(severity)
    if not args.no_plots and raw_key in stacks:
        title = (f"{args.method}: blend curve fitted on {len(fit_idx)} images ({cfg['subset']}"
                 + ("" if fit_kinds == set(KINDS) else ", " + "+".join(sorted(fit_kinds))) + ")")
        plot_curves(out_dir / "g_curves.png", stacks[raw_key].total(fit_idx), final, bands, grid, title, sev_lab)
        plots.append("g_curves.png")
        plot_variants(out_dir / "g_variants.png", final, bands, grid, f"{args.method}: isotonic curves by variant",
                      sev_lab)
        plots.append("g_variants.png")
        if "iso2d" in final:
            plot_2d(out_dir / "g_2d.png", final["iso2d"], f"{args.method}: 2-D monotone g", sev_lab,
                    severity_label(args.severity2))
            plots.append("g_2d.png")

    # ---- summaries ----------------------------------------------------------------------------------------------
    order = list(FIXED_ROWS) + [r.name for r in recipes] + list(ORACLE_ROWS)
    write_csv(out_dir / "per_image.csv", rows, CSV_FIELDS)
    summary = {"run": {"mode": "fit", "method": args.method, "severity": severity,
                       "severity2": args.severity2 or None, "root": cfg["root"], "subset": cfg["subset"],
                       "data": _data_desc(cfg), "n_folds": k, "n_bins": nb, "n_grid": ng,
                       "options": fit_doc["options"], "n_boot": args.n_boot, "workers": args.workers,
                       "created": fit_doc["created"], "elapsed_s": round(time.perf_counter() - t0, 1)},
               "data": {"n_images": len(items), "n_groups": int(len(set(groups.tolist()))),
                        "n_by_kind": {kd: kinds.count(kd) for kd in sorted(set(kinds))},
                        "n_missing": len(missing), "missing": missing[:50],
                        "load_errors": [{"image_id": it.image_id, "error": e} for it, e in bad][:50],
                        "eval_errors": eval_errors[:50]},
               "consistency": consistency_check(rows, Path(cfg["root"]), args.method, bool(args.synthetic_split)),
               "final_fit": "final_fit.json", "final_curves": {n: v.g.to_json() for n, v in final.items()},
               "bootstrap_bands": band_json, "plots": plots,
               "results": summarise(rows, order)}
    F.save_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(summary_markdown(summary, f"Deep fusion fit: {run_name}"))
    print(f"[fusion] wrote {out_dir} in {time.perf_counter() - t0:.0f} s", flush=True)
    return summary


def run_apply(args) -> Dict[str, Any]:
    _check_data_args(args)
    fit_path = Path(args.fit)
    raw = fit_path.read_bytes()
    doc = json.loads(raw)
    if not doc.get("frozen"):
        raise SystemExit(f"{fit_path} is not a frozen fit file")
    method, severity, severity2 = doc["method"], doc["severity"], doc.get("severity2")
    # a fit whose guide is a folder of maps (e.g. RSGAR's maps of the fit split) is applied with the same kind of
    # map computed on the new split: --severity / --severity2 name that folder or label (the curves are unchanged)
    fit_severity, fit_severity2 = severity, severity2
    if getattr(args, "severity", None):
        severity = args.severity
    if getattr(args, "severity2", None):
        severity2 = args.severity2
    variants = [F.FusionVariant.from_json(v) for v in doc["variants"].values()]
    if args.variants:
        want = [v.strip() for v in args.variants.split(",") if v.strip()]
        bad = [w for w in want if w not in doc["variants"]]
        if bad:
            raise SystemExit(f"variant(s) {bad} not in the fit file; available: {sorted(doc['variants'])}")
        variants = [v for v in variants if v.name in want]
    needs2 = any(v.severity != "s1" for v in variants)
    run_name = args.run_name or f"apply__{fit_path.parent.name}__{args.subset}"
    out_dir = _resolve_out(args, run_name)
    cfg = _cfg(args, "apply", method, severity, severity2 if needs2 else None, out_dir)
    t0 = time.perf_counter()
    items, missing = list_items(cfg)
    if not items:
        raise SystemExit(f"no usable images (missing: {len(missing)})")
    print(f"[fusion] apply {fit_path} ({method}, S={severity_label(severity)}) to {len(items)} images", flush=True)
    wait_for_memory(args.min_free_mb, "before scoring")
    vj = [v.to_json() for v in variants]
    res = run_parallel(functools.partial(_eval_job, cfg=cfg), [(it, -1, vj) for it in items], args.workers)
    rows = [row for r in res for row in r["rows"]]
    errors = [{"image_id": it.image_id, "error": r["error"]} for it, r in zip(items, res) if "error" in r]
    order = list(FIXED_ROWS) + [v.name for v in variants] + list(ORACLE_ROWS)
    write_csv(out_dir / "per_image.csv", rows, CSV_FIELDS)
    kinds = [r["kind"] for r in rows if r["variant"] == "input"]
    groups = {r["group"] for r in rows}
    summary = {"run": {"mode": "apply", "fit": str(fit_path), "fit_sha256": hashlib.sha256(raw).hexdigest(),
                       "method": method, "severity": severity, "severity2": severity2,
                       "fit_severity": fit_severity, "fit_severity2": fit_severity2, "root": cfg["root"],
                       "subset": cfg["subset"], "data": _data_desc(cfg), "workers": args.workers,
                       "created": datetime.datetime.now().isoformat(timespec="seconds"),
                       "elapsed_s": round(time.perf_counter() - t0, 1)},
               "data": {"n_images": len(kinds), "n_groups": len(groups),
                        "n_by_kind": {kd: kinds.count(kd) for kd in sorted(set(kinds))},
                        "n_missing": len(missing), "missing": missing[:50], "errors": errors[:50]},
               "consistency": consistency_check(rows, Path(cfg["root"]), method, bool(args.synthetic_split)),
               "results": summarise(rows, order)}
    F.save_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(summary_markdown(summary, f"Deep fusion, frozen application: {run_name}"))
    print(f"[fusion] wrote {out_dir} in {time.perf_counter() - t0:.0f} s", flush=True)
    return summary


# ======================================================================================================================
# CLI
# ======================================================================================================================
def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--root", required=True, help="deep-output root (outputs/, maps/)")
    p.add_argument("--subset", default="synthetic_calib",
                   help="subset label of the synthetic outputs (real pairs use their own subset names)")
    p.add_argument("--synthetic-split", default=None, help="synthetic split folder (data/synthetic/<split>)")
    p.add_argument("--real-root", default=None, help="real-pair root (rsgar.real_data layout)")
    p.add_argument("--real-subsets", nargs="*", default=None, help="real subsets / datasets (default: all)")
    p.add_argument("--max-side", type=int, default=512, help="resize rule of real pairs (as the GPU job)")
    p.add_argument("--out-dir", default=None, help="output folder (default results/deep_fusion/<run-name>)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--variants", default=None, help="comma-separated subset of the variants")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="first N usable images (smoke runs)")
    p.add_argument("--no-oracles", action="store_true", help="skip the oracle rows")
    p.add_argument("--save-images", action="store_true", help="write the fused images (8-bit PNG)")
    p.add_argument("--save-variants", default=None, help="with --save-images: only these variants")
    p.add_argument("--min-free-mb", type=float, default=2000.0)


def parse_args(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    pf = sub.add_parser("fit", help="fit with grouped cross-validation (calibration data only)")
    _common(pf)
    pf.add_argument("--method", required=True, choices=METHODS)
    pf.add_argument("--severity", default=None,
                    help="severity source: map label under <root>/maps or a folder (default: the network's own map)")
    pf.add_argument("--severity2", default=None, help="second source (adds the combination variants)")
    pf.add_argument("--n-folds", type=int, default=5)
    pf.add_argument("--n-bins", type=int, default=F.DEFAULT_BINS)
    pf.add_argument("--n-grid", type=int, default=F.DEFAULT_GRID_2D, help="grid of the 2-D fit")
    pf.add_argument("--n-boot", type=int, default=200, help="cluster-bootstrap replicates of the curves")
    pf.add_argument("--asym-lambda", type=float, default=1.0)
    pf.add_argument("--asym-tau", default="q0.2",
                    help="ramp width of the asymmetric fit: a number, or q<p> = p-quantile of S1 over the fit data")
    pf.add_argument("--smooth-radius", type=int, default=8)
    pf.add_argument("--smooth-eps", type=float, default=1e-3)
    pf.add_argument("--colour-tau", default="q0.2",
                    help="colour correction fits on S1 < tau: a number, or q<p> = p-quantile of S1 over the fit data")
    pf.add_argument("--freq-sigma", type=float, default=16.0)
    pf.add_argument("--fit-kinds", default="all",
                    help="image kinds the curves are fitted on: 'all' or a comma list of reflection, negative, "
                         "identity (scoring always covers every image)")
    pf.add_argument("--no-plots", action="store_true")
    pa = sub.add_parser("apply", help="apply a frozen fit (fits nothing)")
    _common(pa)
    pa.add_argument("--fit", required=True, help="final_fit.json of a fit run")
    pa.add_argument("--severity", default=None,
                    help="guide map source of the new data (default: the fit's; a folder of RSGAR maps of the fit split "
                         "must be replaced by the folder of the new split)")
    pa.add_argument("--severity2", default=None, help="second guide map source (default: the fit's)")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.mode == "fit":
        run_fit(args)
    else:
        run_apply(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
