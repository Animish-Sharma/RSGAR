#!/usr/bin/env python3
r"""Oracle-gap diagnostic: why is RSGAR with the estimated severity map below RSGAR with the oracle map?

Step 1 of ``reports/Making RSGAR substantially better.md``.  On the **calibration** split (never the test
split) every image is restored with the *same* tuned pipeline under different severity inputs:

====  ==========================================================================================
(a)   the estimated map :math:`\hat S` (the pipeline as shipped, with its ``severity_floor``)
(b)   the oracle map :math:`S^{abs}_{GT}` (``severity_override``, no floor) – the upper bound
(c)   :math:`\hat S` drives the operators, only the regime memberships come from the oracle
(c')  the complement of (c): the oracle drives the operators, the memberships come from :math:`\hat S`
(d)   a per-image isotonic (monotone) recalibration of :math:`\hat S` onto the oracle – same ranking
      of the pixels, ideal calibration
(d')  one isotonic recalibration fitted on the pixels of all images together – the part of (d) that a
      fixed, image-independent remapping of the estimate could deliver
(e)   the oracle blurred with a Gaussian of sigma 2, 4, 8, 16 px – perfect values, coarse localisation
====  ==========================================================================================

and the input-unchanged row.  Per variant the script reports the mean global PSNR, the PSNR in the low /
medium / high severity strata of the oracle (:func:`rsgar.evaluation.metrics.regime_masks`) and the masked
PSNR of ``docs/EVALUATION_PLAN.md``.  With the oracle gap :math:`G = \mathrm{PSNR}(b) - \mathrm{PSNR}(a)`
the share of the gap that each factor explains is

* regime assignment: :math:`(\mathrm{PSNR}(c) - \mathrm{PSNR}(a)) / G`;
* calibration: :math:`(\mathrm{PSNR}(d) - \mathrm{PSNR}(a)) / G` – what is left, :math:`(\mathrm{PSNR}(b) -
  \mathrm{PSNR}(d)) / G`, is the ranking error that no monotone recalibration can remove; the same ratio
  for (d') separates a global miscalibration from what only a per-image fit provides;
* spatial precision: :math:`(\mathrm{PSNR}(b) - \mathrm{PSNR}(e_\sigma)) / G` is the share *lost* when the
  oracle is blurred with :math:`\sigma`.

The shares come from separate interventions and need not add up to one.

**Mechanism of (c) and (c').**  ``RSGAR.restore`` obtains its memberships from exactly one call,
``self.estimator.regimes_for(S)``.  :func:`regimes_override` replaces that method on the estimator instance
for the duration of one ``restore`` call (``pipeline.py`` is not edited), so the operators, the veil
estimate and the ghost estimate see one severity map while the Laplacian-pyramid blend (and the switches
that decide which branches are computed) sees the memberships of another.  The script checks on every image
that the estimated memberships fed through the mechanism reproduce (a) and that the oracle memberships with
oracle-driven operators reproduce (b), and it re-blends the kept branches of (c) with the oracle
memberships as an independent cross-check; the largest deviations are written to the JSON.

Outputs: ``<out>/oracle_gap.json`` (per-variant numbers, shares, per-image rows, image list, config) and
``<out>/oracle_gap.md`` (tables and a short interpretation).  At most 40 images and 4 worker processes.

    .venv/bin/python scripts/diagnose_oracle_gap.py --max-images 40 --workers 4
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsgar.config import load_config  # noqa: E402
from rsgar.evaluation import metrics as M  # noqa: E402
from rsgar.physics_synthesis import SyntheticReflectionDataset  # noqa: E402

MAX_IMAGES_CAP = 40          # hard limits of this diagnostic (memory: about 8 GB free on the project machine)
MAX_WORKERS_CAP = 4
BLUR_SIGMAS = (2, 4, 8, 16)
COLUMNS = ("PSNR", "PSNR_low", "PSNR_med", "PSNR_high", "PSNR_masked")
COLUMN_LABELS = {"PSNR": "global", "PSNR_low": "low", "PSNR_med": "medium", "PSNR_high": "high",
                 "PSNR_masked": "masked"}
MIN_GAP_DB = 0.05            # below this a gap is too small for its shares to mean anything
LOW_TAIL_DB = 1.0            # an image "loses" in the low stratum when its PSNR_low falls more than this below the
#                              input's (the tail_loss of the operating-point rule, rsgar.tuning)
N_BOOT = 2000

V_INPUT, V_EST, V_ORACLE, V_REGIMES, V_STRENGTH, V_ISO, V_ISO_GLOBAL = (
    "input", "a_estimated", "b_oracle", "c_oracle_regimes", "c2_oracle_strength", "d_isotonic", "d2_isotonic_global")
PAIR_STRIDE = 4              # pixel stride of the (estimate, oracle) pairs pooled for the global isotonic map


def blur_key(sigma: float) -> str:
    return f"e_blur_{sigma:g}"


def variant_table(sigmas: Sequence[float] = BLUR_SIGMAS) -> List[Dict[str, str]]:
    """Ordered rows of the report: ``key``, short ``tag``, ``label`` and what drives operators / memberships."""
    rows = [
        {"key": V_INPUT, "tag": "-", "label": "Input unchanged", "operators": "-", "memberships": "-"},
        {"key": V_EST, "tag": "(a)", "label": "RSGAR, estimated S", "operators": "estimate (floored)",
         "memberships": "estimate (floored)"},
        {"key": V_ORACLE, "tag": "(b)", "label": "RSGAR, oracle S", "operators": "oracle", "memberships": "oracle"},
        {"key": V_REGIMES, "tag": "(c)", "label": "estimated S, oracle regime memberships",
         "operators": "estimate (floored)", "memberships": "oracle"},
        {"key": V_STRENGTH, "tag": "(c')", "label": "oracle S, estimated regime memberships",
         "operators": "oracle", "memberships": "estimate (floored)"},
        {"key": V_ISO, "tag": "(d)", "label": "isotonic recalibration of the estimate (per image)",
         "operators": "isotonic(estimate)", "memberships": "isotonic(estimate)"},
        {"key": V_ISO_GLOBAL, "tag": "(d')", "label": "isotonic recalibration of the estimate (one map, all images)",
         "operators": "global isotonic(estimate)", "memberships": "global isotonic(estimate)"},
    ]
    for s in sigmas:
        rows.append({"key": blur_key(s), "tag": f"(e, sigma={s:g})", "label": f"oracle S blurred, sigma = {s:g} px",
                     "operators": f"oracle * G_{s:g}", "memberships": f"oracle * G_{s:g}"})
    return rows


# ==========================================================================
# Severity inputs
# ==========================================================================
@contextlib.contextmanager
def regimes_override(model, regimes) -> Iterator[None]:
    """Make ``model.restore`` use ``regimes`` as its memberships, whatever severity map drives the operators.

    ``RSGAR.restore`` calls ``self.estimator.regimes_for(S)`` once; inside the ``with`` block that method is
    shadowed on the estimator *instance* and returns ``regimes``.  The class and ``pipeline.py`` are untouched
    and the original method is back on exit, also after an exception.  Estimate the severity *before*
    entering (``restore(..., severity=sev)``): nothing else may ask the estimator for memberships meanwhile.
    """
    est = model.estimator
    had = "regimes_for" in vars(est)
    old = vars(est).get("regimes_for")
    est.regimes_for = lambda _s: regimes
    try:
        yield
    finally:
        if had:
            est.regimes_for = old
        else:
            del est.regimes_for


def restore_with_memberships(model, img: np.ndarray, sev, regimes, severity_override: Optional[np.ndarray] = None,
                             keep_branches: bool = False):
    """``model.restore`` with the operators driven by ``sev`` (or ``severity_override``) and the blend by ``regimes``."""
    with regimes_override(model, regimes):
        return model.restore(img, severity=sev, severity_override=severity_override, keep_branches=keep_branches)


def isotonic_recalibration(s_est: np.ndarray, s_oracle: np.ndarray) -> np.ndarray:
    """Monotone least-squares recalibration of ``s_est`` onto ``s_oracle``, fitted on this image's pixels.

    The result is a non-decreasing function of the estimate, so it never reverses the estimate's ordering of
    two pixels (it may tie them); among all such functions it has the smallest squared error to the oracle.
    What it cannot fix is the ranking: pixels the estimate orders wrongly stay wrong.
    """
    from sklearn.isotonic import IsotonicRegression
    x = np.asarray(s_est, np.float64).ravel()
    y = np.asarray(s_oracle, np.float64).ravel()
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    return iso.fit(x, y).predict(x).reshape(np.shape(s_est)).astype(np.float32)


def fit_global_isotonic(s_est: np.ndarray, s_oracle: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One monotone map for all images: isotonic regression of the pooled oracle values on the pooled estimates.

    Returns the knots ``(x, y)`` of the fitted non-decreasing piecewise-linear function; apply it with
    :func:`apply_monotone_map`.  Unlike :func:`isotonic_recalibration` it cannot use anything that is specific
    to one image (for example how strong that image's reflection is overall).
    """
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    iso.fit(np.asarray(s_est, np.float64).ravel(), np.asarray(s_oracle, np.float64).ravel())
    return np.asarray(iso.X_thresholds_, np.float64), np.asarray(iso.y_thresholds_, np.float64)


def apply_monotone_map(s: np.ndarray, knots: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Piecewise-linear map through ``knots`` (constant outside their range), as a float32 severity map."""
    x, y = knots
    return np.clip(np.interp(np.asarray(s, np.float64), x, y), 0, 1).astype(np.float32)


def blur_severity(s: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a severity map (reflected border), clipped to ``[0,1]``."""
    from scipy import ndimage as ndi
    return np.clip(ndi.gaussian_filter(np.asarray(s, np.float32), float(sigma), mode="reflect"), 0, 1).astype(np.float32)


def reblend_branches(branches: Mapping[str, np.ndarray], regimes, levels: int) -> np.ndarray:
    """Independent cross-check: Laplacian-pyramid blend of the kept (sRGB) branches with ``regimes``."""
    from rsgar.preprocessing import linear_to_srgb, srgb_to_linear
    from rsgar.restoration.pyramid_blender import pyramid_blend
    lin = [srgb_to_linear(branches[k]) for k in ("low", "medium", "high")]
    out = pyramid_blend(lin, [regimes.w_low, regimes.w_med, regimes.w_high], levels)
    return linear_to_srgb(np.clip(out, 0, 1))


def _srocc(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a).ravel()[::4], np.asarray(b).ravel()[::4]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(spearmanr(a, b)[0])


def diagnose_image(model, sample: Mapping, sigmas: Sequence[float] = BLUR_SIGMAS, verify: bool = True,
                   global_map: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Dict:
    """All variants of one image.  Returns ``{"image", "source", "variants": {key: {column: dB}}, "stats",
    "verification"}``; the strata of every variant are the oracle's (``regime_masks(severity_abs)``).
    Variant (d') is present only when ``global_map`` (:func:`fit_global_isotonic`) is given."""
    img, t, s_gt = sample["mixture"], sample["transmission"], sample["severity_abs"]
    masks = M.regime_masks(s_gt)
    sev = model.estimate_severity(img)                     # features and estimate, shared by every variant

    def score(out: np.ndarray) -> Dict[str, float]:
        row = {"PSNR": M.psnr(out, t)}
        row.update({f"PSNR_{k}": M.psnr(out, t, m) for k, m in masks.items()})
        row["PSNR_masked"] = M.masked_psnr(out, t, img)
        return row

    res_a = model.restore(img, severity=sev)                                   # (a) estimate, floor applied
    res_b = model.restore(img, severity=sev, severity_override=s_gt)           # (b) oracle, as in RQ2
    res_c = restore_with_memberships(model, img, sev, res_b.regimes, keep_branches=verify)       # (c)
    res_c2 = restore_with_memberships(model, img, sev, res_a.regimes, severity_override=s_gt)    # (c')
    s_iso = isotonic_recalibration(sev.S, s_gt)
    res_d = model.restore(img, severity=sev, severity_override=s_iso)          # (d)
    outs = {V_INPUT: img, V_EST: res_a.restored, V_ORACLE: res_b.restored, V_REGIMES: res_c.restored,
            V_STRENGTH: res_c2.restored, V_ISO: res_d.restored}
    s_iso_g = None
    if global_map is not None:                                                 # (d')
        s_iso_g = apply_monotone_map(sev.S, global_map)
        outs[V_ISO_GLOBAL] = model.restore(img, severity=sev, severity_override=s_iso_g).restored
    for s in sigmas:                                                           # (e)
        outs[blur_key(s)] = model.restore(img, severity=sev, severity_override=blur_severity(s_gt, s)).restored

    ver: Dict[str, float] = {}
    if verify:
        # 1. the mechanism with the memberships each run would have used anyway must change nothing
        va = restore_with_memberships(model, img, sev, res_a.regimes)
        vb = restore_with_memberships(model, img, sev, res_b.regimes, severity_override=s_gt)
        ver["reproduce_a_max_abs"] = float(np.abs(va.restored - res_a.restored).max())
        ver["reproduce_b_max_abs"] = float(np.abs(vb.restored - res_b.restored).max())
        # 2. (c) is the pyramid blend of its own branches with the oracle memberships ...
        levels = int(model.cfg["restoration"].get("pyramid_levels", 5))
        if float(res_b.regimes.w_med.max()) > 1e-4 or float(res_b.regimes.w_high.max()) > 1e-4:
            ver["reblend_c_max_abs"] = float(np.abs(reblend_branches(res_c.branches, res_b.regimes, levels)
                                                    - res_c.restored).max())
        # 3. ... and the severity map that drove its operators is the (floored) estimate of (a)
        ver["c_operator_S_max_abs"] = float(np.abs(res_c.S - res_a.S).max())
        ver["c2_operator_S_max_abs"] = float(np.abs(res_c2.S - res_b.S).max())

    s_floor = res_a.S
    stats = {
        "severity_abs_mean": float(s_gt.mean()),
        **{f"frac_{k}": float(m.mean()) for k, m in masks.items()},
        "frac_masked": float(M.reflection_mask(img, t).mean()),
        "srocc_est_oracle": _srocc(sev.S, s_gt),
        "rmse_est": float(np.sqrt(np.mean((sev.S - s_gt) ** 2))),
        "rmse_est_floored": float(np.sqrt(np.mean((s_floor - s_gt) ** 2))),
        "rmse_isotonic": float(np.sqrt(np.mean((s_iso - s_gt) ** 2))),
        "rmse_isotonic_global": (float(np.sqrt(np.mean((s_iso_g - s_gt) ** 2))) if s_iso_g is not None
                                 else float("nan")),
        "bias_est": float(np.mean(sev.S - s_gt)),
        "bias_est_floored": float(np.mean(s_floor - s_gt)),
        # hard-label agreement of the memberships that (a) uses with the oracle's
        "regime_agreement": float(np.mean(res_a.regimes.labels == res_b.regimes.labels)),
        "high_recall": (float(np.mean(res_a.regimes.labels[masks["high"]] == 2)) if masks["high"].any()
                        else float("nan")),
    }
    order = [v["key"] for v in variant_table(sigmas) if v["key"] in outs]
    return {"image": str(sample["id"]), "source": str(sample["meta"].get("transmission_source", sample["id"])),
            "variants": {k: score(outs[k]) for k in order}, "stats": stats, "verification": ver}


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
    except Exception:                      # threadpoolctl comes with scikit-learn; without it the env vars apply
        pass
    _STATE["model"] = build_model(cfg, cal_path)


def _task(args) -> Dict:
    split, idx, sigmas, verify, global_map = args
    return diagnose_image(_STATE["model"], SyntheticReflectionDataset(split)[idx], sigmas, verify, global_map)


def _task_pairs(args) -> Tuple[np.ndarray, np.ndarray]:
    """Subsampled (estimate, oracle) pixel pairs of one image, for the global isotonic map."""
    split, idx = args
    sample = SyntheticReflectionDataset(split)[idx]
    s_est = _STATE["model"].estimate_severity(sample["mixture"]).S
    return (np.ascontiguousarray(s_est[::PAIR_STRIDE, ::PAIR_STRIDE]).ravel(),
            np.ascontiguousarray(sample["severity_abs"][::PAIR_STRIDE, ::PAIR_STRIDE]).ravel())


def select_images(split_dir: os.PathLike, max_images: int) -> List[int]:
    """Indices of at most ``max_images`` contaminated images, evenly spaced over the split (clean images,
    whose oracle map is zero, have no gap to explain)."""
    ds = SyntheticReflectionDataset(split_dir)
    idx = []
    for i, name in enumerate(ds.ids):
        with open(ds.root / name / "meta.json") as f:
            if not json.load(f).get("clean", False):
                idx.append(i)
    n = min(len(idx), int(max_images))
    if n <= 0:
        return []
    pick = np.unique(np.round(np.linspace(0, len(idx) - 1, n)).astype(int))
    return [idx[p] for p in pick]


# ==========================================================================
# Aggregation
# ==========================================================================
def _nanmean(v: Sequence[float]) -> float:
    a = np.asarray(v, np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def _column(rows: Sequence[Mapping], key: str, col: str) -> np.ndarray:
    return np.asarray([r["variants"].get(key, {}).get(col, float("nan")) for r in rows], np.float64)


def share_of_gap(num: np.ndarray, gap: np.ndarray, clusters: Sequence[str], n_boot: int = N_BOOT,
                 seed: int = 0) -> Dict[str, object]:
    """``mean(num) / mean(gap)`` over the images where both are finite, with a cluster-bootstrap 95 % interval
    (sources resampled with replacement).  ``share`` is ``None`` when ``|mean(gap)|`` is below ``MIN_GAP_DB``."""
    num, gap = np.asarray(num, np.float64), np.asarray(gap, np.float64)
    ok = np.isfinite(num) & np.isfinite(gap)
    out: Dict[str, object] = {"n": int(ok.sum()), "delta_db": float("nan"), "gap_db": float("nan"), "share": None,
                              "share_ci95": None, "delta_ci95": None}
    if not ok.any():
        return out
    num, gap = num[ok], gap[ok]
    lab = np.asarray([str(c) for c, k in zip(clusters, ok) if k])
    out["delta_db"], out["gap_db"] = float(num.mean()), float(gap.mean())
    if abs(out["gap_db"]) >= MIN_GAP_DB:
        out["share"] = float(num.mean() / gap.mean())
    names, inv = np.unique(lab, return_inverse=True)
    k = len(names)
    if k >= 2:
        s_num, s_gap = np.bincount(inv, weights=num, minlength=k), np.bincount(inv, weights=gap, minlength=k)
        cnt = np.bincount(inv, minlength=k).astype(np.float64)
        pick = np.random.default_rng(seed).integers(0, k, size=(int(n_boot), k))
        b_num, b_gap, b_cnt = s_num[pick].sum(1), s_gap[pick].sum(1), cnt[pick].sum(1)
        out["delta_ci95"] = [float(x) for x in np.percentile(b_num / b_cnt, [2.5, 97.5])]
        if out["share"] is not None:
            good = np.abs(b_gap / b_cnt) >= 1e-6
            out["share_ci95"] = [float(x) for x in np.percentile(b_num[good] / b_gap[good], [2.5, 97.5])]
    return out


def summarise(rows: Sequence[Mapping], sigmas: Sequence[float] = BLUR_SIGMAS) -> Dict:
    """Per-variant means, the oracle gap and the share of it explained by each factor, per column."""
    present = {k for r in rows for k in r["variants"]}
    table = [v for v in variant_table(sigmas) if v["key"] in present]
    src = [r["source"] for r in rows]
    variants = {}
    low_in = _column(rows, V_INPUT, "PSNR_low")
    for v in table:
        low_delta = _column(rows, v["key"], "PSNR_low") - low_in        # negative = damage to clean regions
        ok = np.isfinite(low_delta)
        variants[v["key"]] = {**{k: v[k] for k in ("tag", "label", "operators", "memberships")},
                              **{c: _nanmean(_column(rows, v["key"], c)) for c in COLUMNS},
                              "low_vs_input_db": _nanmean(low_delta),
                              "low_tail_share": float(np.mean(low_delta[ok] < -LOW_TAIL_DB)) if ok.any() else float("nan")}
    n_per_col = {c: int(np.isfinite(_column(rows, V_EST, c)).sum()) for c in COLUMNS}
    gap, shares = {}, {"regime_assignment": {}, "operator_strength": {}, "calibration": {}, "calibration_global": {},
                       "ranking_residual": {}, "blur_loss": {f"{s:g}": {} for s in sigmas}}
    for c in COLUMNS:
        a, b = _column(rows, V_EST, c), _column(rows, V_ORACLE, c)
        g = b - a
        gs = share_of_gap(g, g, src)
        gap[c] = {"gap_db": gs["gap_db"], "ci95": gs["delta_ci95"], "n": gs["n"],
                  "input_to_estimated_db": _nanmean(a - _column(rows, V_INPUT, c))}
        shares["regime_assignment"][c] = share_of_gap(_column(rows, V_REGIMES, c) - a, g, src)
        shares["operator_strength"][c] = share_of_gap(_column(rows, V_STRENGTH, c) - a, g, src)
        shares["calibration"][c] = share_of_gap(_column(rows, V_ISO, c) - a, g, src)
        shares["calibration_global"][c] = share_of_gap(_column(rows, V_ISO_GLOBAL, c) - a, g, src)
        shares["ranking_residual"][c] = share_of_gap(b - _column(rows, V_ISO, c), g, src)
        for s in sigmas:
            shares["blur_loss"][f"{s:g}"][c] = share_of_gap(b - _column(rows, blur_key(s), c), g, src)
    stat_keys = sorted({k for r in rows for k in r["stats"]})
    ver_keys = sorted({k for r in rows for k in r.get("verification", {})})
    return {"n_images": len(rows), "n_sources": len(set(src)), "n_images_per_column": n_per_col,
            "variants": variants, "oracle_gap": gap, "shares": shares,
            "severity_stats": {k: _nanmean([r["stats"].get(k, float("nan")) for r in rows]) for k in stat_keys},
            "verification": {k: float(np.nanmax([r["verification"].get(k, float("nan")) for r in rows]))
                             for k in ver_keys}}


# ==========================================================================
# Report
# ==========================================================================
def _f(x, nd: int = 2, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def _pct(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.0f}%"


def _share_cell(s: Mapping) -> str:
    if s["share"] is None:
        return f"n/a ({_f(s['delta_db'], 2, True)} dB)"
    ci = s.get("share_ci95")
    txt = f"{_pct(s['share'])} ({_f(s['delta_db'], 2, True)} dB)"
    return txt + (f" [{_pct(ci[0])}, {_pct(ci[1])}]" if ci else "")


def interpretation(summary: Mapping, sigmas: Sequence[float] = BLUR_SIGMAS) -> List[str]:
    """Sentences that restate the measured numbers; nothing here is tuned to a particular outcome."""
    sh, gap, v = summary["shares"], summary["oracle_gap"], summary["variants"]
    g = gap["PSNR"]["gap_db"]
    out = []
    if not np.isfinite(g) or abs(g) < MIN_GAP_DB:
        return [f"The oracle gap is {_f(g, 2, True)} dB, too small to decompose."]
    out.append(f"**Size of the gap.** The oracle map gives {_f(v[V_ORACLE]['PSNR'])} dB and the estimated map "
               f"{_f(v[V_EST]['PSNR'])} dB (input {_f(v[V_INPUT]['PSNR'])} dB): a gap of {_f(g)} dB, against a gain "
               f"of {_f(gap['PSNR']['input_to_estimated_db'], 2, True)} dB of the estimated-map pipeline over the "
               f"unchanged input. By stratum the gap is {_f(gap['PSNR_low']['gap_db'], 2, True)} dB (low), "
               f"{_f(gap['PSNR_med']['gap_db'], 2, True)} dB (medium) and {_f(gap['PSNR_high']['gap_db'], 2, True)} dB "
               f"(high); on masked PSNR it is {_f(gap['PSNR_masked']['gap_db'], 2, True)} dB.")
    reg, stg = sh["regime_assignment"]["PSNR"], sh["operator_strength"]["PSNR"]
    joint = (1.0 - reg["share"] - stg["share"]) if reg["share"] is not None and stg["share"] is not None else None
    txt = (f"**Regime assignment.** Oracle memberships with operators still driven by the estimate, (c), recover "
           f"{_pct(reg['share'])} of the gap ({_f(reg['delta_db'], 2, True)} dB). The complement (c'), oracle-driven "
           f"operators blended with the estimated memberships, recovers {_pct(stg['share'])} "
           f"({_f(stg['delta_db'], 2, True)} dB). ")
    if joint is not None:
        txt += (f"The two single swaps together account for {_pct(reg['share'] + stg['share'])}; the other "
                f"{_pct(joint)} appears only when memberships and operator strengths are corrected together"
                + (", so the gap is mostly an interaction: a pixel has to be sent to the right branch and that "
                   "branch has to be driven with the right strength at that pixel."
                   if joint > 0.5 else "."))
    out.append(txt)
    cal, res = sh["calibration"]["PSNR"], sh["ranking_residual"]["PSNR"]
    calg = sh["calibration_global"]["PSNR"]
    st = summary["severity_stats"]
    txt = (f"**Calibration against ranking.** A per-image monotone recalibration of the estimate onto the oracle, "
           f"(d), recovers {_pct(cal['share'])} of the gap ({_f(cal['delta_db'], 2, True)} dB); the remaining "
           f"{_pct(res['share'])} ({_f(res['delta_db'], 2, True)} dB) cannot be reached by any monotone remapping "
           f"and is a ranking error (the estimate orders pixels differently from the oracle; mean per-image "
           f"SROCC {_f(st.get('srocc_est_oracle'), 3)}). The recalibration lowers the severity RMSE from "
           f"{_f(st.get('rmse_est'), 3)} (raw estimate; {_f(st.get('rmse_est_floored'), 3)} after the floor) to "
           f"{_f(st.get('rmse_isotonic'), 3)}. (d) is fitted on each image's own oracle, so it is an upper bound "
           f"for calibration fixes, not something an estimator can do at test time.")
    if calg["n"] > 0 and np.isfinite(calg["delta_db"]):
        vg = v[V_ISO_GLOBAL]
        low_g = sh["calibration_global"]["PSNR_low"]["delta_db"]
        txt += (f" One monotone map fitted on all images together, (d'), changes the global PSNR by "
                f"{_f(calg['delta_db'], 2, True)} dB relative to (a) ({_pct(calg['share'])} of the gap; severity RMSE "
                f"{_f(st.get('rmse_isotonic_global'), 3)}) and the low-stratum PSNR by {_f(low_g, 2, True)} dB "
                f"({_f(vg['low_vs_input_db'], 2, True)} dB against the input, {_pct(vg['low_tail_share'])} of the images "
                f"losing more than {LOW_TAIL_DB:g} dB there; (a): {_f(v[V_EST]['low_vs_input_db'], 2, True)} dB, "
                f"{_pct(v[V_EST]['low_tail_share'])}).")
        if cal["share"] is not None and calg["share"] is not None:
            if calg["share"] < 0.5 * cal["share"]:
                txt += (" So most of what (d) recovers is not a global miscalibration that a fixed remapping or "
                        "another operating point could remove: it comes from fitting the map to each image, i.e. "
                        "from knowing that image's own severity scale.")
            elif np.isfinite(low_g) and low_g < -0.25:
                txt += (" So a fixed remapping of the estimate does recover a sizeable part of the gap, but it pays "
                        "for it in clean regions: the tuned severity floor gives that part up to protect the low "
                        "stratum. Getting it without the damage needs an estimate that separates clean from "
                        "contaminated pixels better, not a different monotone map.")
            else:
                txt += (" So a sizeable part of what (d) recovers is a global miscalibration: one fixed remapping "
                        "of the estimate (or a different operating point) delivers it without damage to the low "
                        "stratum.")
    low_d = sh["calibration"]["PSNR_low"]["delta_db"]
    if np.isfinite(low_d) and low_d < 0:
        txt += (f" In the low stratum (d) is {_f(low_d, 2, True)} dB relative to (a): a map that is right on average "
                f"still puts non-zero severity on clean pixels that the estimate cannot tell from contaminated ones.")
    out.append(txt)
    bl = [(s, sh["blur_loss"][f"{s:g}"]["PSNR"]) for s in sigmas]
    last_s, last = bl[-1]
    above = v[blur_key(last_s)]["PSNR"] - v[V_EST]["PSNR"]
    txt = ("**Spatial precision.** Blurring the oracle loses "
           + ", ".join(f"{_pct(b['share'])} at sigma = {s:g} px ({_f(b['delta_db'])} dB)" for s, b in bl)
           + f" of the gap. The oracle blurred at sigma = {last_s:g} px is {_f(above, 2, True)} dB relative to the "
             f"estimated map")
    if last["share"] is not None:
        txt += (": a coarse map with the right values keeps most of the oracle's advantage, so pixel-accurate "
                "boundaries are not the main thing the estimate lacks." if last["share"] < 0.5 else
                ": most of the oracle's advantage needs fine localisation.")
    out.append(txt)
    ranked = sorted([("calibration, per-image monotone map (d)", cal["share"]),
                     ("calibration, one global monotone map (d')", calg["share"]),
                     ("ranking error left after (d)", res["share"]), ("regime assignment alone (c)", reg["share"]),
                     ("operator strength alone (c')", stg["share"]),
                     (f"lost by blurring the oracle at sigma = {last_s:g} px", last["share"])],
                    key=lambda kv: -(kv[1] if kv[1] is not None else -np.inf))
    out.append("**Reading.** Shares of the gap, largest first: " + "; ".join(f"{n} {_pct(x)}" for n, x in ranked)
               + ". They come from separate interventions and overlap, so they do not add up to 100%.")
    return out


def render_markdown(report: Mapping) -> str:
    s, sig = report["summary"], report["blur_sigmas"]
    v = s["variants"]
    lines = ["# Oracle-gap diagnostic", "",
             f"Generated {report['created']} by `scripts/diagnose_oracle_gap.py`. "
             f"{s['n_images']} contaminated images of the **calibration** split (`{report['split']}`), "
             f"{s['n_sources']} source photographs, config `{report['config_path']}` "
             f"(severity_floor {report['pipeline']['severity_floor']}, dcp_power {report['pipeline']['dcp_power']}, "
             f"high_operator {report['pipeline']['high_operator']}, track_mix {report['pipeline']['track_mix']}), "
             f"{report['workers']} worker process(es). The test split was not read.", "",
             "Strata are the oracle's: low S < 0.25, medium 0.25 <= S < 0.60, high S >= 0.60 "
             "(`regime_masks(severity_abs)`); a stratum with fewer than 16 pixels in an image is skipped for that "
             "image. Masked PSNR is computed inside |I - T| > 5/255 (`masked_psnr`). All values are means over "
             "images in dB.", "",
             "## PSNR per severity input", "",
             "| | Severity input | Operators driven by | Memberships from | Global | Low | Medium | High | Masked | "
             f"Global vs (a) | Low vs input | Images losing > {LOW_TAIL_DB:g} dB in low |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in variant_table(sig):
        if row["key"] not in v:
            continue
        r = v[row["key"]]
        lines.append(f"| {r['tag']} | {r['label']} | {r['operators']} | {r['memberships']} | "
                     + " | ".join(_f(r[c]) for c in COLUMNS)
                     + f" | {_f(r['PSNR'] - v[V_EST]['PSNR'], 2, True)} | {_f(r.get('low_vs_input_db'), 2, True)} | "
                       f"{_pct(r.get('low_tail_share'))} |")
    n = s["n_images_per_column"]
    lines += ["", "Images contributing: " + ", ".join(f"{COLUMN_LABELS[c]} {n[c]}" for c in COLUMNS) + ". "
              "\"Low vs input\" is the mean of PSNR_low(variant) - PSNR_low(input), negative when clean regions are "
              f"damaged; the last column is the share of images where that loss exceeds {LOW_TAIL_DB:g} dB (the "
              "operating-point rule of the tuning stage admits a mean loss of 1 dB and a 10% share, per fold).", "",
              "## Share of the oracle gap explained", "",
              "Gap = PSNR(b) - PSNR(a). Each cell: share of that column's gap (difference in dB) "
              "[95% cluster-bootstrap interval of the share, source photographs resampled]. "
              f"`n/a` where the column's gap is below {MIN_GAP_DB} dB.", "",
              "| Factor | Definition | " + " | ".join(COLUMN_LABELS[c].capitalize() for c in COLUMNS) + " |",
              "|---|---|" + "---|" * len(COLUMNS),
              "| Oracle gap (dB) | PSNR(b) - PSNR(a) | "
              + " | ".join(_f(s["oracle_gap"][c]["gap_db"], 2, True) for c in COLUMNS) + " |"]
    defs = [("Regime assignment", "(PSNR(c) - PSNR(a)) / gap", s["shares"]["regime_assignment"]),
            ("Operator strength (complement)", "(PSNR(c') - PSNR(a)) / gap", s["shares"]["operator_strength"]),
            ("Calibration (per-image map)", "(PSNR(d) - PSNR(a)) / gap", s["shares"]["calibration"]),
            ("Calibration (one global map)", "(PSNR(d') - PSNR(a)) / gap", s["shares"]["calibration_global"]),
            ("Ranking residual", "(PSNR(b) - PSNR(d)) / gap", s["shares"]["ranking_residual"])]
    defs += [(f"Lost by blur, sigma = {x:g}", f"(PSNR(b) - PSNR(e_{x:g})) / gap", s["shares"]["blur_loss"][f"{x:g}"])
             for x in sig]
    for name, d, sh in defs:
        lines.append(f"| {name} | {d} | " + " | ".join(_share_cell(sh[c]) for c in COLUMNS) + " |")
    st = s["severity_stats"]
    lines += ["", "## The estimated map on these images", "",
              "| Quantity (mean over images) | Value |", "|---|---|",
              f"| SROCC of the estimate against the oracle (per image) | {_f(st.get('srocc_est_oracle'), 3)} |",
              f"| RMSE of the raw estimate | {_f(st.get('rmse_est'), 3)} |",
              f"| RMSE after the severity floor (what the operators see) | {_f(st.get('rmse_est_floored'), 3)} |",
              f"| RMSE after per-image isotonic recalibration | {_f(st.get('rmse_isotonic'), 3)} |",
              f"| RMSE after the global isotonic recalibration | {_f(st.get('rmse_isotonic_global'), 3)} |",
              f"| Mean bias of the raw estimate / after the floor | {_f(st.get('bias_est'), 3, True)} / "
              f"{_f(st.get('bias_est_floored'), 3, True)} |",
              f"| Hard regime label agreement, (a) memberships vs oracle | {_pct(st.get('regime_agreement'))} |",
              f"| Recall of oracle-high pixels as high by (a) | {_pct(st.get('high_recall'))} |",
              f"| Share of pixels: low / medium / high / inside the mask | {_pct(st.get('frac_low'))} / "
              f"{_pct(st.get('frac_med'))} / {_pct(st.get('frac_high'))} / {_pct(st.get('frac_masked'))} |",
              "", "## Interpretation", ""]
    lines += [f"- {t}" for t in interpretation(s, sig)]
    ver = s["verification"]
    lines += ["", "## Checks and caveats", "",
              "- Mechanism check (largest absolute difference of the restored image over all images, range 0-1): "
              f"estimated memberships through the override vs (a) {ver.get('reproduce_a_max_abs', float('nan')):.2e}; "
              f"oracle memberships with oracle-driven operators vs (b) {ver.get('reproduce_b_max_abs', float('nan')):.2e}; "
              f"(c) vs an independent pyramid blend of its kept branches with the oracle memberships "
              f"{ver.get('reblend_c_max_abs', float('nan')):.2e} (the kept branches are clipped sRGB copies, so this "
              f"one is not exactly zero); severity map driving the operators of (c) vs (a) "
              f"{ver.get('c_operator_S_max_abs', float('nan')):.2e}." if ver else
              "- Mechanism check: not run (`--no-verify`).",
              "- The severity model and the operating point (severity_floor, dcp_power) were fitted on this same "
              "calibration split, so the estimate is in-sample here and may be better than on unseen images. The "
              "gap is not comparable with the 3.6 dB of the RQ2 experiment: that one is the mean over the 120 test "
              "images, this one over a subset of the calibration images from which clean images are excluded.",
              f"- {s['n_images']} images from {s['n_sources']} source photographs; the intervals resample the "
              "sources and are approximate with so few of them. Treat shares as rough sizes, not as estimates to "
              "two digits.",
              "- (c), (c'), (d), (d') and (e) all use the oracle and are diagnostics, not methods. (d') is one "
              "monotone map fitted on the pooled pixels of these same images.", ""]
    return "\n".join(lines)


# ==========================================================================
# Main
# ==========================================================================
def _rel(path: os.PathLike) -> str:
    """``path`` relative to the repository root when it lies inside it (keeps machine paths out of the report)."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def clamp_limits(max_images: int, workers: int) -> Tuple[int, int]:
    """``(max_images, workers)`` clamped to ``[1, 40]`` and ``[1, 4]`` – the hard limits of this diagnostic."""
    return max(1, min(int(max_images), MAX_IMAGES_CAP)), max(1, min(int(workers), MAX_WORKERS_CAP))


def run(config: os.PathLike, data: os.PathLike, max_images: int = MAX_IMAGES_CAP, workers: int = MAX_WORKERS_CAP,
        out: Optional[os.PathLike] = None, split: Optional[os.PathLike] = None,
        calibration: Optional[os.PathLike] = None, verify: bool = True,
        sigmas: Sequence[float] = BLUR_SIGMAS) -> Dict:
    """Run the diagnostic and (when ``out`` is given) write ``oracle_gap.json`` / ``oracle_gap.md`` there.

    ``split`` defaults to ``<data>/synthetic/calib`` and ``calibration`` to
    ``<data>/calibration/severity_calibration.json`` (the packaged default calibration when that file does
    not exist).  ``max_images`` and ``workers`` are clamped to 40 and 4.
    """
    max_images, workers = clamp_limits(max_images, workers)
    data = Path(data)
    split = Path(split) if split is not None else data / "synthetic" / "calib"
    if split.name == "test" or "test" in split.parts[-2:]:
        raise ValueError("the oracle-gap diagnostic runs on the calibration split, never on the test split")
    cal_path = Path(calibration) if calibration is not None else data / "calibration" / "severity_calibration.json"
    cal = str(cal_path) if cal_path.exists() else None
    cfg = load_config(str(config))
    idx = select_images(split, max_images)
    if not idx:
        raise SystemExit(f"no contaminated images found in {split}")
    pair_tasks = [(str(split), i) for i in idx]

    def both_passes(map_fn):
        # pass 1: pooled (estimate, oracle) pairs -> one isotonic map for all images, variant (d')
        pairs = map_fn(_task_pairs, pair_tasks)
        knots = fit_global_isotonic(np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs]))
        # pass 2: every variant of every image
        return knots, map_fn(_task, [(str(split), i, tuple(sigmas), bool(verify), knots) for i in idx])

    if workers == 1:
        _init_worker(cfg, cal)
        knots, rows = both_passes(lambda fn, tasks: [fn(t) for t in tasks])
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg, cal)) as pool:
            knots, rows = both_passes(lambda fn, tasks: list(pool.map(fn, tasks, chunksize=1)))
    rc = cfg["restoration"]
    report = {
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": "scripts/diagnose_oracle_gap.py",
        "split": _rel(split), "split_role": "calibration",
        "config_path": _rel(config), "calibration_path": _rel(cal) if cal else "packaged default",
        "workers": workers, "max_images": max_images, "blur_sigmas": [float(s) for s in sigmas],
        "strata": {"source": "oracle severity_abs", "low": "S < 0.25", "med": "0.25 <= S < 0.60", "high": "S >= 0.60",
                   "min_pixels": 16, "masked": "|I - T| > 5/255 (rsgar.evaluation.metrics.masked_psnr)"},
        "pipeline": {"severity_floor": rc.get("severity_floor"), "dcp_power": rc["veil"].get("dcp_power"),
                     "high_operator": rc.get("high_operator", "native"), "track_mix": rc.get("track_mix"),
                     "pyramid_levels": rc.get("pyramid_levels"), "regimes": dict(cfg["severity"].get("regimes", {}))},
        "images": [r["image"] for r in rows],
        "global_isotonic_map": {"fitted_on": f"every {PAIR_STRIDE}th pixel (both axes) of the {len(rows)} images",
                                "x": [float(v) for v in knots[0]], "y": [float(v) for v in knots[1]]},
        "summary": summarise(rows, sigmas),
        "per_image": rows,
        "config": cfg,
    }
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "oracle_gap.json", "w") as f:
            json.dump(report, f, indent=2, default=float)
        (out / "oracle_gap.md").write_text(render_markdown(report))
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "results" / "tuned_config.yaml"))
    ap.add_argument("--data", default=str(ROOT / "data"),
                    help="data root; the calibration split <data>/synthetic/calib is the only one read")
    ap.add_argument("--max-images", type=int, default=MAX_IMAGES_CAP, help=f"at most {MAX_IMAGES_CAP}")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS_CAP, help=f"worker processes, at most {MAX_WORKERS_CAP}")
    ap.add_argument("--out", default=str(ROOT / "results" / "diagnostics"))
    ap.add_argument("--no-verify", action="store_true", help="skip the per-image mechanism checks")
    args = ap.parse_args(argv)
    if args.max_images > MAX_IMAGES_CAP or args.workers > MAX_WORKERS_CAP:
        print(f"[oracle-gap] limits: at most {MAX_IMAGES_CAP} images and {MAX_WORKERS_CAP} workers; clamping")
    if not Path(args.config).exists():
        raise SystemExit(f"config not found: {args.config}")
    report = run(args.config, args.data, args.max_images, args.workers, args.out, verify=not args.no_verify)
    s = report["summary"]
    print(f"[oracle-gap] {s['n_images']} calibration images, {s['n_sources']} sources")
    for row in variant_table(report["blur_sigmas"]):
        if row["key"] not in s["variants"]:
            continue
        r = s["variants"][row["key"]]
        print(f"  {r['tag']:>16s} {r['label']:52s} " + "  ".join(f"{COLUMN_LABELS[c]} {_f(r[c])}" for c in COLUMNS))
    for name in ("regime_assignment", "operator_strength", "calibration", "calibration_global", "ranking_residual"):
        print(f"  share {name:20s} {_share_cell(s['shares'][name]['PSNR'])}")
    for k, d in s["shares"]["blur_loss"].items():
        print(f"  share lost, blur sigma {k:>3s}  {_share_cell(d['PSNR'])}")
    print(f"  verification (max abs deviation): {s['verification']}")
    print(f"[oracle-gap] wrote {Path(args.out) / 'oracle_gap.json'} and {Path(args.out) / 'oracle_gap.md'}")
    return report


if __name__ == "__main__":
    main()
