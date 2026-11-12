#!/usr/bin/env python3
r"""Validation of the pair-based severity target (plan step 4) – ``rsgar.severity_target.pair_severity_target``.

Nothing is fitted here.  The parameters of the target are its documented defaults; this script only measures
how the target relates to three references and writes the numbers as they come out.

(i) **SIR2, captured reflection layer** (real photographs, evaluation only).  At most ``--max-images`` triplets,
    spread evenly over the three sub-collections and, inside each, evenly over the name-sorted list (so that
    every scene and every aperture / thickness setting has a chance, not just the first scene).  Loaded with
    ``rsgar.real_data`` at ``--max-side`` (default 512, the setting of ``results/real/resolution_check.json``).
    Per image the pair target is correlated over the pixels with the Gaussian-blurred reflection magnitude

    .. math:: |R|_\sigma = G_\sigma * \lVert R \rVert_2 / \sqrt 3

    (``--blur-sigma``, default 4 px; 2 px and 8 px are reported as a sensitivity row).  Reported: mean and
    median Pearson (PLCC) and Spearman correlation, overall and per sub-collection.  For orientation the same
    correlations are given for the legacy oracle of the same pair (``oracle_severity(I, T, "absolute")``) and
    for the three terms of the target, and the between-image Spearman correlation of the image means (does
    the absolute scale order whole images?).  ``|R|`` is the reflected light itself, while the target is meant
    as visibility relative to the transmitted scene, so a perfect correlation is not expected.
    When SIR2 (or its reflection layer) is missing, the reason is recorded and the rest still runs.

(ii) **Synthetic calibration split, legacy oracle.**  At most ``--max-images`` images of
    ``data/synthetic/calib`` (never the test split), evenly spaced.  Per image: PLCC and Spearman between the
    pair target and the stored legacy map ``severity_abs``; the mean of each map; the share of pixels above
    the regime thresholds 0.25 and 0.60; the 3 x 3 regime confusion; and, for parity with (i), the
    correlation of both maps with the blurred synthetic reflection layer.

(iii) **Reflection-free perturbations** of the same calibration transmissions: the "mixture" is the
    transmission after a sub-pixel shift, sensor noise or a global gain.  No reflection exists, so all
    severity is false; reported for the pair target and the legacy oracle.

Limits: at most 40 images per set and 4 worker processes (larger values are clamped).

    .venv/bin/python scripts/validate_severity_target.py                    # writes the JSON below
    .venv/bin/python scripts/validate_severity_target.py --max-images 8 --workers 2 --out /tmp/x.json

Output: ``results/diagnostics/severity_target_validation.json``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # one thread per worker process
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MAX_IMAGES_CAP = 40
MAX_WORKERS_CAP = 4
DEFAULT_OUT = ROOT / "results" / "diagnostics" / "severity_target_validation.json"
DEFAULT_MAX_SIDE = 512          # recommendation of results/real/resolution_check.json (scripts/run_real_eval.py)
DEFAULT_BLUR_SIGMA = 4.0
SENSITIVITY_SIGMAS = (2.0, 8.0)
TAU1, TAU2 = 0.25, 0.60         # regime thresholds of the default config
TERMS = ("structure", "veil", "maxrf")
# reflection-free perturbations of part (iii): (label, shift in px (x; y is half of it), noise sigma, gain)
PERTURBATIONS: Tuple[Tuple[str, float, float, float], ...] = (
    ("shift_0.5px", 0.5, 0.0, 1.0), ("shift_1px", 1.0, 0.0, 1.0), ("shift_2px", 2.0, 0.0, 1.0),
    ("noise_0.01", 0.0, 0.01, 1.0), ("noise_0.02", 0.0, 0.02, 1.0),
    ("gain_0.95", 0.0, 0.0, 0.95), ("gain_1.05", 0.0, 0.0, 1.05),
    ("shift_1px+noise_0.01+gain_0.97", 1.0, 0.01, 0.97),
)


# --------------------------------------------------------------------------
# small statistics helpers
# --------------------------------------------------------------------------
def clamp_limits(max_images: int, workers: int) -> Tuple[int, int]:
    """The limits of this script: at most 40 images per set and 4 worker processes."""
    return max(1, min(int(max_images), MAX_IMAGES_CAP)), max(1, min(int(workers), MAX_WORKERS_CAP))


def even_indices(n: int, k: int) -> List[int]:
    """``min(n, k)`` distinct indices spread evenly over ``range(n)`` (first and last included when k > 1)."""
    k = min(int(n), int(k))
    if k <= 0:
        return []
    if k == 1:
        return [0]
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def split_quota(total: int, groups: Sequence[str]) -> Dict[str, int]:
    """``total`` images over the groups, as evenly as possible (earlier groups get the remainder)."""
    base, extra = divmod(int(total), len(groups))
    return {g: base + (1 if i < extra else 0) for i, g in enumerate(groups)}


def correlations(a: np.ndarray, b: np.ndarray, stride: int = 2) -> Tuple[float, float]:
    """``(PLCC, Spearman)`` of two maps over the pixels of a ``stride`` grid; NaN when either is constant."""
    from scipy.stats import pearsonr, spearmanr
    x = np.asarray(a, np.float64)[::stride, ::stride].ravel()
    y = np.asarray(b, np.float64)[::stride, ::stride].ravel()
    if x.size < 16 or float(x.std()) < 1e-9 or float(y.std()) < 1e-9:
        return float("nan"), float("nan")
    return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])


def summarise(values: Sequence[float]) -> Dict[str, Any]:
    """Mean and median over the finite values, with the counts (``n_nan``: constant maps)."""
    v = np.asarray(list(values), np.float64)
    ok = v[np.isfinite(v)]
    if ok.size == 0:
        return {"mean": None, "median": None, "min": None, "max": None, "n": 0, "n_nan": int(v.size)}
    return {"mean": float(ok.mean()), "median": float(np.median(ok)), "min": float(ok.min()),
            "max": float(ok.max()), "n": int(ok.size), "n_nan": int(v.size - ok.size)}


def corr_block(rows: Sequence[Dict], prefix: str) -> Dict[str, Any]:
    return {"plcc": summarise([r[f"{prefix}_plcc"] for r in rows]),
            "spearman": summarise([r[f"{prefix}_spearman"] for r in rows])}


def _clean(o):
    """JSON without NaN: non-finite floats become null."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def reflection_magnitude(reflection: np.ndarray, sigma: float) -> np.ndarray:
    """Blurred reflection magnitude ``G_sigma * ||R||_2 / sqrt(3)`` (grey-equivalent, in ``[0, 1]``)."""
    from rsgar.utils import gaussian
    r = np.asarray(reflection, np.float32)
    mag = np.abs(r) if r.ndim == 2 else np.sqrt(np.sum(r * r, axis=-1) / r.shape[-1])
    return gaussian(mag.astype(np.float32), float(sigma))


# --------------------------------------------------------------------------
# workers
# --------------------------------------------------------------------------
def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import cv2
    cv2.setNumThreads(1)


def sir2_image(task: Tuple[Any, Optional[int], float, int]) -> Dict[str, Any]:
    """Part (i) for one SIR2 triplet (``task`` = entry, max_side, blur sigma, pixel stride)."""
    entry, max_side, sigma, stride = task
    from rsgar.physics_synthesis import oracle_severity
    from rsgar.real_data import load_pair
    from rsgar.severity_target import pair_severity_target
    rec = load_pair(entry, max_side)
    if rec.reflection is None:
        return {"name": rec.name, "subset": rec.subset, "skipped": "no reflection layer of matching size"}
    s, comps = pair_severity_target(rec.mixture, rec.transmission, return_components=True)
    legacy = oracle_severity(rec.mixture, rec.transmission, mode="absolute")
    ref = reflection_magnitude(rec.reflection, sigma)
    row: Dict[str, Any] = {"name": rec.name, "subset": rec.subset, "scene": rec.scene,
                           "shape": [int(s.shape[0]), int(s.shape[1])], "scale": float(rec.scale),
                           "pair_mean": float(s.mean()), "legacy_mean": float(legacy.mean()),
                           "reflection_mean": float(ref.mean()),
                           "pair_share_above_0.25": float((s > TAU1).mean()),
                           "pair_share_above_0.60": float((s > TAU2).mean()),
                           "legacy_share_above_0.25": float((legacy > TAU1).mean()),
                           "legacy_share_above_0.60": float((legacy > TAU2).mean())}
    row["pair_plcc"], row["pair_spearman"] = correlations(s, ref, stride)
    row["legacy_plcc"], row["legacy_spearman"] = correlations(legacy, ref, stride)
    for k in TERMS:
        row[f"{k}_plcc"], row[f"{k}_spearman"] = correlations(comps[k], ref, stride)
        row[f"{k}_mean"] = float(comps[k].mean())
    for sg in SENSITIVITY_SIGMAS:
        alt = reflection_magnitude(rec.reflection, sg)
        row[f"pair_sigma{sg:g}_plcc"], row[f"pair_sigma{sg:g}_spearman"] = correlations(s, alt, stride)
    return row


def synthetic_image(task: Tuple[str, int, float, int]) -> Dict[str, Any]:
    """Parts (ii) and (iii) for one calibration sample (``task`` = split folder, index, blur sigma, stride)."""
    root, index, sigma, stride = task
    import cv2
    from rsgar.physics_synthesis import SyntheticReflectionDataset, oracle_severity
    from rsgar.real_data import read_rgb
    from rsgar.severity_target import pair_severity_target
    ds = SyntheticReflectionDataset(root)
    sample = ds[index]
    i, t, legacy = sample["mixture"], sample["transmission"], sample["severity_abs"]
    meta = sample["meta"]
    s, comps = pair_severity_target(i, t, return_components=True)
    row: Dict[str, Any] = {"id": sample["id"], "source": meta.get("transmission_source"),
                           "clean": bool(meta.get("clean", False)),
                           "pair_mean": float(s.mean()), "legacy_mean": float(legacy.mean()),
                           "pair_share_above_0.25": float((s > TAU1).mean()),
                           "pair_share_above_0.60": float((s > TAU2).mean()),
                           "legacy_share_above_0.25": float((legacy > TAU1).mean()),
                           "legacy_share_above_0.60": float((legacy > TAU2).mean()),
                           "rmse": float(np.sqrt(np.mean((s - legacy) ** 2))),
                           "n_pixels": int(s.size)}
    row["pair_plcc"], row["pair_spearman"] = correlations(s, legacy, stride)
    for k in TERMS:
        row[f"{k}_plcc"], row[f"{k}_spearman"] = correlations(comps[k], legacy, stride)
        row[f"{k}_mean"] = float(comps[k].mean())
    row["structure_decides_share"] = float((comps["structure_located"] > comps["veil"]).mean())
    # 3 x 3 regime confusion, rows = legacy regime, columns = pair regime (pixel counts)
    reg = lambda m: (m >= TAU1).astype(np.int64) + (m >= TAU2).astype(np.int64)     # noqa: E731
    conf = np.zeros((3, 3), np.int64)
    np.add.at(conf, (reg(legacy).ravel(), reg(s).ravel()), 1)
    row["regime_confusion"] = conf.tolist()
    # parity with part (i): both maps against the blurred synthetic reflection layer (sRGB-encoded, as stored)
    rp = Path(root) / sample["id"] / "reflection.png"
    if rp.exists():
        ref = reflection_magnitude(read_rgb(rp), sigma)
        row["pair_vs_reflection_plcc"], row["pair_vs_reflection_spearman"] = correlations(s, ref, stride)
        row["legacy_vs_reflection_plcc"], row["legacy_vs_reflection_spearman"] = correlations(legacy, ref, stride)
    else:
        for k in ("pair_vs_reflection", "legacy_vs_reflection"):
            row[f"{k}_plcc"] = row[f"{k}_spearman"] = float("nan")
    # part (iii): reflection-free perturbations of the transmission (seeded by the sample index)
    rng = np.random.default_rng(1000 + int(index))
    pert: Dict[str, Dict[str, float]] = {}
    h, w = t.shape[:2]
    for label, shift, noise, gain in PERTURBATIONS:
        m = t
        if shift:
            m = cv2.warpAffine(t, np.float32([[1, 0, shift], [0, 1, 0.5 * shift]]), (w, h),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = m * gain
        if noise:
            m = m + rng.normal(0.0, noise, t.shape).astype(np.float32)
        m = np.clip(m, 0, 1).astype(np.float32)
        ps = pair_severity_target(m, t)
        ls = oracle_severity(m, t, mode="absolute")
        pert[label] = {"pair_mean": float(ps.mean()), "pair_share_above_0.25": float((ps > TAU1).mean()),
                       "legacy_mean": float(ls.mean()), "legacy_share_above_0.25": float((ls > TAU1).mean())}
    row["perturbations"] = pert
    return row


# --------------------------------------------------------------------------
# the three parts
# --------------------------------------------------------------------------
def _pool_map(fn, tasks: List, workers: int) -> List:
    if workers <= 1 or len(tasks) <= 1:
        _init_worker()
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        return list(pool.map(fn, tasks))


def select_sir2(real_root: os.PathLike, max_images: int) -> Tuple[List, Dict[str, Any]]:
    """The SIR2 triplets of part (i), or an empty list with the reason."""
    from rsgar.real_data import list_pairs
    info: Dict[str, Any] = {"root": str(real_root)}
    try:
        entries = list_pairs(real_root, subsets=["sir2"])
    except ValueError as err:                       # no sir2 folder under the root
        info["reason"] = f"SIR2 not found under {real_root}: {err}"
        return [], info
    with_r = [e for e in entries if e.reflection_path is not None]
    info["pairs_found"] = len(entries)
    info["triplets_found"] = len(with_r)
    if not with_r:
        info["reason"] = (f"SIR2 not found under {real_root}" if not entries
                          else f"SIR2 under {real_root} has no reflection layer")
        return [], info
    groups: Dict[str, List] = {}
    for e in with_r:
        groups.setdefault(e.subset, []).append(e)
    quota = split_quota(max_images, list(groups))
    spare = 0                                       # a small collection passes its unused quota on
    chosen: List = []
    for g, es in groups.items():
        k = min(len(es), quota[g] + spare)
        spare = quota[g] + spare - k
        chosen += [es[j] for j in even_indices(len(es), k)]
    info["selection"] = ("evenly spaced over the name-sorted triplets of each sub-collection; "
                         "the image budget is split evenly over the sub-collections")
    info["available_per_collection"] = {g: len(es) for g, es in groups.items()}
    return chosen, info


def run_sir2(real_root: os.PathLike, max_images: int, workers: int, max_side: Optional[int], sigma: float,
             stride: int) -> Dict[str, Any]:
    chosen, info = select_sir2(real_root, max_images)
    out: Dict[str, Any] = {"available": bool(chosen), **info, "max_side": max_side or 0, "blur_sigma": sigma,
                           "pixel_stride": stride,
                           "reference": "G_sigma * ||R||_2 / sqrt(3) of the captured reflection layer (sRGB values)"}
    if not chosen:
        out["n_images"] = 0
        return out
    rows = _pool_map(sir2_image, [(e, max_side, sigma, stride) for e in chosen], workers)
    skipped = [r for r in rows if "skipped" in r]
    rows = [r for r in rows if "skipped" not in r]
    out["n_images"] = len(rows)
    out["skipped"] = skipped
    if not rows:
        out["available"] = False
        out["reason"] = "no selected triplet has a reflection layer of the mixture's size"
        return out
    subsets = list(dict.fromkeys(r["subset"] for r in rows))

    def block(rs: Sequence[Dict]) -> Dict[str, Any]:
        b: Dict[str, Any] = {"n_images": len(rs), "n_scenes": len({r["scene"] for r in rs}),
                             "pair_vs_reflection": corr_block(rs, "pair"),
                             "legacy_vs_reflection": corr_block(rs, "legacy"),
                             "terms_vs_reflection": {k: corr_block(rs, k) for k in TERMS},
                             "pair_vs_reflection_other_sigma": {f"{sg:g}": corr_block(rs, f"pair_sigma{sg:g}")
                                                                for sg in SENSITIVITY_SIGMAS},
                             "means": {k: float(np.mean([r[k] for r in rs])) for k in
                                       ("pair_mean", "legacy_mean", "reflection_mean", "pair_share_above_0.25",
                                        "pair_share_above_0.60", "legacy_share_above_0.25",
                                        "legacy_share_above_0.60", "structure_mean", "veil_mean", "maxrf_mean")}}
        if len(rs) >= 4:
            from scipy.stats import spearmanr
            ref = [r["reflection_mean"] for r in rs]
            b["between_image_spearman_of_means"] = {
                "pair": float(spearmanr([r["pair_mean"] for r in rs], ref)[0]),
                "legacy": float(spearmanr([r["legacy_mean"] for r in rs], ref)[0])}
        return b

    out["overall"] = block(rows)
    out["per_collection"] = {s: block([r for r in rows if r["subset"] == s]) for s in subsets}
    out["per_image"] = rows
    return out


def run_synthetic(calib_root: os.PathLike, max_images: int, workers: int, sigma: float, stride: int
                  ) -> Dict[str, Any]:
    from rsgar.physics_synthesis import SyntheticReflectionDataset
    ds = SyntheticReflectionDataset(calib_root)
    out: Dict[str, Any] = {"root": str(calib_root), "split": "calibration", "available": len(ds) > 0,
                           "images_in_split": len(ds), "pixel_stride": stride, "blur_sigma": sigma,
                           "selection": "evenly spaced over the sorted sample ids"}
    if len(ds) == 0:
        out["reason"] = f"no samples under {calib_root}"
        out["n_images"] = 0
        return out
    idx = even_indices(len(ds), max_images)
    rows = _pool_map(synthetic_image, [(str(calib_root), i, sigma, stride) for i in idx], workers)
    out["n_images"] = len(rows)
    out["n_clean_images"] = int(sum(r["clean"] for r in rows))
    out["n_sources"] = len({r["source"] for r in rows})
    out["pair_vs_legacy"] = corr_block(rows, "pair")
    out["pair_vs_legacy"]["rmse"] = summarise([r["rmse"] for r in rows])
    out["terms_vs_legacy"] = {k: corr_block(rows, k) for k in TERMS}
    means = lambda key: float(np.mean([r[key] for r in rows]))                       # noqa: E731
    out["pair"] = {"mean": means("pair_mean"), "share_above_0.25": means("pair_share_above_0.25"),
                   "share_above_0.60": means("pair_share_above_0.60")}
    out["legacy"] = {"mean": means("legacy_mean"), "share_above_0.25": means("legacy_share_above_0.25"),
                     "share_above_0.60": means("legacy_share_above_0.60")}
    out["term_means"] = {k: means(f"{k}_mean") for k in TERMS}
    out["structure_decides_share"] = means("structure_decides_share")
    conf = np.sum([np.asarray(r["regime_confusion"]) for r in rows], axis=0)
    out["regime_confusion"] = {"rows": "legacy low / medium / high", "columns": "pair low / medium / high",
                               "counts": conf.tolist(), "agreement": float(np.trace(conf) / conf.sum())}
    out["vs_synthetic_reflection_layer"] = {"pair": corr_block(rows, "pair_vs_reflection"),
                                            "legacy": corr_block(rows, "legacy_vs_reflection")}
    # part (iii)
    pert: Dict[str, Any] = {}
    for label, shift, noise, gain in PERTURBATIONS:
        cell = {"shift_px": [shift, 0.5 * shift], "noise_sigma": noise, "gain": gain}
        for k in ("pair_mean", "pair_share_above_0.25", "legacy_mean", "legacy_share_above_0.25"):
            cell[k] = float(np.mean([r["perturbations"][label][k] for r in rows]))
        pert[label] = cell
    out["reflection_free_perturbations"] = {
        "note": "mixture = perturbed transmission, no reflection: every value is false severity (lower is better)",
        "n_images": len(rows), "cases": pert}
    out["per_image"] = [{k: v for k, v in r.items() if k != "perturbations"} for r in rows]
    return out


def run(real_root: os.PathLike = ROOT / "data" / "real", calib_root: os.PathLike = ROOT / "data" / "synthetic" / "calib",
        max_images: int = MAX_IMAGES_CAP, workers: int = MAX_WORKERS_CAP, max_side: Optional[int] = DEFAULT_MAX_SIDE,
        blur_sigma: float = DEFAULT_BLUR_SIGMA, stride: int = 2) -> Dict[str, Any]:
    """Run the three parts and return the report (see the module docstring)."""
    from rsgar.severity_target import DEFAULT_PARAMS
    max_images, workers = clamp_limits(max_images, workers)
    if Path(calib_root).resolve().name == "test" or "synthetic/test" in str(Path(calib_root).resolve()):
        raise ValueError("the synthetic part runs on the calibration split, never on the test split")
    report: Dict[str, Any] = {
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": "scripts/validate_severity_target.py",
        "target": "rsgar.severity_target.pair_severity_target",
        "target_params": dict(DEFAULT_PARAMS),
        "note": ("Measurement only: the parameters are the documented defaults, fixed before any real "
                 "photograph was read; nothing is fitted or selected on these numbers."),
        "limits": {"max_images": max_images, "workers": workers, "max_images_cap": MAX_IMAGES_CAP,
                   "workers_cap": MAX_WORKERS_CAP},
        "regime_thresholds": [TAU1, TAU2],
    }
    report["sir2"] = run_sir2(real_root, max_images, workers, max_side if max_side and max_side > 0 else None,
                              float(blur_sigma), int(stride))
    report["synthetic_calibration"] = run_synthetic(calib_root, max_images, workers, float(blur_sigma), int(stride))
    return _clean(report)


def _fmt(b: Optional[Dict[str, Any]]) -> str:
    if not b or b.get("mean") is None:
        return "n/a"
    return f"mean {b['mean']:+.3f}, median {b['median']:+.3f} (n={b['n']}, nan={b['n_nan']})"


def print_summary(rep: Dict[str, Any]) -> None:
    s = rep["sir2"]
    if s.get("available"):
        print(f"[target] SIR2: {s['n_images']} triplets at max-side {s['max_side']}, |R| blurred with "
              f"sigma {s['blur_sigma']:g}")
        for name, b in [("overall", s["overall"])] + list(s["per_collection"].items()):
            print(f"  {name:14s} pair   PLCC {_fmt(b['pair_vs_reflection']['plcc'])}; "
                  f"Spearman {_fmt(b['pair_vs_reflection']['spearman'])}")
            print(f"  {'':14s} legacy PLCC {_fmt(b['legacy_vs_reflection']['plcc'])}; "
                  f"Spearman {_fmt(b['legacy_vs_reflection']['spearman'])}")
    else:
        print(f"[target] SIR2 part skipped: {s.get('reason')}")
    c = rep["synthetic_calibration"]
    if c.get("available"):
        print(f"[target] calibration split: {c['n_images']} images ({c['n_clean_images']} clean)")
        print(f"  pair vs legacy PLCC {_fmt(c['pair_vs_legacy']['plcc'])}; "
              f"Spearman {_fmt(c['pair_vs_legacy']['spearman'])}")
        for k in ("pair", "legacy"):
            print(f"  {k:6s} mean {c[k]['mean']:.3f}, share > 0.25: {c[k]['share_above_0.25']:.3f}, "
                  f"share > 0.60: {c[k]['share_above_0.60']:.3f}")
        print(f"  regime agreement {c['regime_confusion']['agreement']:.3f}; structure term decides "
              f"{100 * c['structure_decides_share']:.1f}% of the pixels")
        for label, cell in c["reflection_free_perturbations"]["cases"].items():
            print(f"  false severity, {label:32s} pair {cell['pair_mean']:.3f} / legacy {cell['legacy_mean']:.3f}")
    else:
        print(f"[target] synthetic part skipped: {c.get('reason')}")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--real-root", default=str(ROOT / "data" / "real"), help="root of the real-photo layout")
    ap.add_argument("--calib", default=str(ROOT / "data" / "synthetic" / "calib"),
                    help="synthetic calibration split (never the test split)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--max-images", type=int, default=MAX_IMAGES_CAP, help=f"images per set, at most {MAX_IMAGES_CAP}")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS_CAP, help=f"worker processes, at most {MAX_WORKERS_CAP}")
    ap.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE, help="longer side of the SIR2 images; 0 = native")
    ap.add_argument("--blur-sigma", type=float, default=DEFAULT_BLUR_SIGMA, help="Gaussian sigma of the |R| reference")
    ap.add_argument("--stride", type=int, default=2, help="pixel grid stride of the per-image correlations")
    args = ap.parse_args(argv)
    if args.max_images > MAX_IMAGES_CAP or args.workers > MAX_WORKERS_CAP:
        print(f"[target] limits: at most {MAX_IMAGES_CAP} images and {MAX_WORKERS_CAP} workers; clamping")
    rep = run(args.real_root, args.calib, args.max_images, args.workers, args.max_side, args.blur_sigma, args.stride)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(rep, f, indent=2, allow_nan=False)
        f.write("\n")
    print_summary(rep)
    print(f"[target] wrote {out}")
    return rep


if __name__ == "__main__":
    main()
