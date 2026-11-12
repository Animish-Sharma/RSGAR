"""Calibration of the severity estimator on synthetic pairs (never on test data).

:func:`calibrate` fits the normalisation table, the L1-logistic fusion models and, for the models that use all
five feature families, the gradient-boosted fusion.  Four optional upgrades of the gradient-boosted fusion are
switched by ``severity.hgb.<upgrade>.enabled`` (all off by default, which fits exactly what earlier versions
fitted) and are recorded in the calibration, so that prediction rebuilds what was fitted:

``filter_bank``
    multi-scale Laplacian / LoG columns (:mod:`rsgar.features.filter_bank`) appended to the first-stage design.
``stack``
    a second-stage regressor on the spatial context of the first-stage map (local means, maxima and gradient
    magnitudes at several scales, image-level statistics) plus selected first-stage columns.  Its training
    rows use **out-of-fold** first-stage maps: the map of an image comes from a first-stage model fitted
    without that image's source photograph.
``tail``
    a tail-aware objective for the High regime: a classifier of ``target >= tau2`` whose probability lifts the
    regressor output (``mode: classifier``, default), severity-weighted regressor fits (``mode: weights``) or
    both.  The clean-pixel weight of the existing objective is kept in every fit.
``quantile_map``
    a monotone map applied after the guided filter, fitted on out-of-fold pipeline output against the target
    distribution.

Out-of-fold protocol (source-grouped everywhere; every fold is logged in ``SeverityCalibration.cv_log``):

* outer folds ``f``: a complete pipeline (first stage, second stage, classifier) is fitted without the
  sources of fold ``f`` and applied to the images of fold ``f``.  These predictions give the out-of-fold
  quality report (``hgb[tag]["oof"]``) and the data of the quantile map.
* inside the training part of outer fold ``f``, inner folds ``g`` supply the second stage of that pipeline
  with first-stage maps from models fitted without fold ``f`` *and* without inner fold ``g`` (nested), so the
  held-out sources touch nothing that predicts them.  The deployed second stage is trained on the outer
  out-of-fold maps and paired with the first stage fitted on all data.
* the deployed quantile map is fitted on the outer out-of-fold output of all images.  For the report it is
  cross-fitted: the map applied to fold ``f`` is fitted on the out-of-fold output of the other folds.  Those
  outputs come from pipelines whose training data included fold ``f``, which is the one place where held-out
  sources reach (through a monotone 1-D map with about a hundred knots) something evaluated on them.
* hyper-parameters of the first stage are selected once by the source-grouped grid search of
  :func:`rsgar.severity.fusion.fit_hgb` on all calibration data and reused in the fold fits.

Memory: with ``severity.calibration_cache: memory`` the preprocessed images and feature maps of every image
are kept (about 17 MB per 256 x 256 image); ``stream`` keeps only the images and recomputes the features in
each of the two to four passes (in ``cv_jobs`` worker processes), so that per image only the sampled design
rows, the sampled out-of-fold outputs and a coarse grid of raw sub-features for the normalisation are kept;
``auto`` (default) streams when the in-memory cache would exceed ``severity.calibration_cache_gb`` (default
3 GB).  Both run the same computation; in one process they agree exactly, across worker processes to
floating-point rounding (multi-threaded BLAS and OpenCV filters differ in the last bits with the thread count).

Two caps keep what *is* kept independent of the number of calibration images (neither acts on the 120-image
split, for which the fit is what it was):

* ``severity.max_calibration_pixels`` (default 360 000; ``null`` = no cap) bounds the number of design rows:
  ``pixels_per_image`` is lowered to ``max_calibration_pixels // n_images`` when ``n_images * pixels_per_image``
  exceeds it (:func:`effective_pixels_per_image`).  Every model fit, logistic and boosted, works on these rows.
* ``severity.max_normalization_pixels`` (default 2 000 000; ``null`` = no cap) bounds the pixels read for the
  normalisation table: the sub-sampling step (3 without the cap) grows until the grid of all images fits
  (:func:`normalization_step`).

What was used is stored in ``SeverityCalibration.fit_info``.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .features import FAMILY_NAMES, FeatureResult, extract_all
from .features import filter_bank as fbank
from .features._base import finalize
from .preprocessing import preprocess
from .severity.fusion import (DEFAULT_HIGH_THR, GATED_FAMILIES_DEFAULT, HGB_PARAM_KEYS, SeverityCalibration,
                              _stack_design, apply_quantile_map, boost_backend, design_columns, enabled_upgrades, fit_hgb,
                              fit_normalization, fit_quantile_map, fit_supervised, fit_tail_classifier,
                              fit_weighted, grouped_cv_splits, hgb_design_matrix, hgb_options, hgb_predict,
                              make_hgb, model_tag, multiscale_guided_refine, severity_quality, stack_spec,
                              stage2_matrix, structure_guide, tail_weighting)
from .severity.sky_texture_gate import texture_gate
from .severity_target import pair_severity_target, severity_target_mode

CACHE_MODES = ("auto", "memory", "stream")
DEFAULT_MAX_CALIBRATION_PIXELS = 360_000      # design rows over all images (the 120-image split uses 180 000)
DEFAULT_MAX_NORMALIZATION_PIXELS = 2_000_000  # normalisation grid over all images (120 images at step 3: 887 520)
MIN_PIXELS_PER_IMAGE = 50
NORMALIZATION_STEP = 3
_CACHE_BYTES_PER_PIXEL = 4 * 64     # float32 x (colour representations + raw and normalised sub-features + gate)


def all_family_subsets(min_size: int = 1) -> List[Tuple[str, ...]]:
    """All :math:`2^5-1` non-empty subsets of the five families."""
    out = []
    for k in range(min_size, len(FAMILY_NAMES) + 1):
        out.extend(itertools.combinations(FAMILY_NAMES, k))
    return out


# ==========================================================================
# Feature cache (in memory, or recomputed per pass)
# ==========================================================================
def _compute_record(img: np.ndarray, cfg: Mapping, norm_table: Optional[Mapping], sub_weights: Optional[Mapping]):
    """``(pp, feats, gate)`` of one image; with a normalisation table the features come out normalised."""
    pp = preprocess(img, **cfg.get("preprocess", {}))
    feats = extract_all(pp, cfg.get("features", {}), norm_table if norm_table is not None else {}, sub_weights)
    return pp, feats, texture_gate(pp, cfg.get("gate", {}))


def _run_chunk(func: Callable, images: Sequence[np.ndarray], items: Sequence, shared: Any, cfg: Mapping,
               norm_table: Optional[Mapping], sub_weights: Optional[Mapping]) -> List:
    return [func(_compute_record(img, cfg, norm_table, sub_weights), item, shared)
            for img, item in zip(images, items)]


class FeatureCache:
    """Features + gate for a list of images.

    ``mode="memory"`` (default) computes everything once and keeps it (``pps``, ``feats``, ``gates``; cheap
    re-normalisation).  ``mode="stream"`` keeps only the images; :meth:`map` recomputes the record of each
    image when a pass needs it, in ``n_jobs`` worker processes.  Both modes run the same computation (equal
    up to floating-point rounding across worker processes).
    """

    def __init__(self, images: Sequence[np.ndarray], cfg: Optional[Mapping] = None, verbose: bool = False,
                 mode: str = "memory", n_jobs: int = 1):
        cfg = dict(cfg or {})
        if mode not in ("memory", "stream"):
            raise ValueError(f"FeatureCache mode must be 'memory' or 'stream', got {mode!r}")
        self.cfg, self.mode, self.verbose, self.n_jobs = cfg, mode, verbose, max(1, int(n_jobs))
        self.images = images
        self.norm_table: Optional[Mapping] = None
        self.sub_weights: Optional[Mapping] = None
        self.pps, self.feats, self.gates = [], [], []
        if mode == "stream":
            return
        it = images
        if verbose:
            from tqdm import tqdm
            it = tqdm(images, desc="features")
        for img in it:
            pp = preprocess(img, **cfg.get("preprocess", {}))
            self.pps.append(pp)
            self.feats.append(extract_all(pp, cfg.get("features", {}), {}, None))
            self.gates.append(texture_gate(pp, cfg.get("gate", {})))

    def __len__(self) -> int:
        return len(self.images)

    def raw_flat(self) -> List[Dict[str, np.ndarray]]:
        if self.mode != "memory":
            raise RuntimeError("raw_flat() needs the in-memory cache; use fit_normalization() in stream mode")
        return [{k: v for r in f.values() for k, v in r.raw.items()} for f in self.feats]

    def fit_normalization(self, targets: Sequence[np.ndarray], subsample: int = 3) -> Tuple[Dict, Dict]:
        """Normalisation table and sub-feature weights (:func:`rsgar.severity.fusion.fit_normalization`)."""
        if self.mode == "memory":
            return fit_normalization(self.raw_flat(), targets, subsample=subsample)
        keep_table, self.norm_table = self.norm_table, None
        try:
            subs = self.map(_pass_raw_subsampled, [subsample] * len(self), None, "features (normalisation)")
        finally:
            self.norm_table = keep_table
        return fit_normalization(subs, [t[::subsample, ::subsample] for t in targets], subsample=1)

    def renormalize(self, cal: SeverityCalibration) -> None:
        self.norm_table, self.sub_weights = cal.norm_table, cal.sub_weights
        for f in self.feats:
            for r in f.values():
                finalize(r, cal.norm_table, cal.sub_weights)

    def record(self, i: int):
        """``(pp, feats, gate)`` of image ``i``, normalised with the table of the last :meth:`renormalize`."""
        if self.mode == "memory":
            return self.pps[i], self.feats[i], self.gates[i]
        return _compute_record(self.images[i], self.cfg, self.norm_table, self.sub_weights)

    def map(self, func: Callable, items: Sequence, shared: Any = None, desc: Optional[str] = None) -> List:
        """``[func(record_i, items[i], shared) for i]``; ``func`` must be a module-level function."""
        n = len(self)
        if len(items) != n:
            raise ValueError("FeatureCache.map needs one item per image")
        idx = range(n)
        if self.mode == "memory" or self.n_jobs == 1:
            if self.verbose and desc:
                from tqdm import tqdm
                idx = tqdm(idx, desc=desc)
            return [func(self.record(i), items[i], shared) for i in idx]
        from joblib import Parallel, delayed
        chunks = [c for c in np.array_split(np.arange(n), max(1, int(np.ceil(n / 8)))) if len(c)]
        if self.verbose and desc:
            from tqdm import tqdm
            chunks = tqdm(chunks, desc=desc)
        res = Parallel(n_jobs=self.n_jobs)(
            delayed(_run_chunk)(func, [self.images[i] for i in c], [items[i] for i in c], shared, self.cfg,
                                self.norm_table, self.sub_weights) for c in chunks)
        return [r for chunk in res for r in chunk]


def resolve_cache_mode(images: Sequence[np.ndarray], scfg: Mapping) -> str:
    """``memory`` or ``stream`` from ``severity.calibration_cache`` (``auto``: by estimated cache size).

    The estimate is :data:`_CACHE_BYTES_PER_PIXEL` per pixel, plus one float32 per pixel and filter-bank column
    when ``severity.hgb.filter_bank`` is enabled (the in-memory cache keeps those maps too).
    """
    mode = str(scfg.get("calibration_cache", "auto")).lower()
    if mode not in CACHE_MODES:
        raise ValueError(f"severity.calibration_cache must be one of {CACHE_MODES}, got {mode!r}")
    if mode != "auto":
        return mode
    per_pixel = _CACHE_BYTES_PER_PIXEL
    hgb_opt = hgb_options(scfg.get("hgb"))
    if hgb_opt["enabled"] and hgb_opt["filter_bank"]["enabled"]:
        per_pixel += 4 * len(fbank.column_names(hgb_opt["filter_bank"]))
    pixels = sum(int(np.shape(im)[0]) * int(np.shape(im)[1]) for im in images)
    return "memory" if pixels * per_pixel <= float(scfg.get("calibration_cache_gb", 3.0)) * 2 ** 30 else "stream"


def effective_pixels_per_image(n_images: int, pixels_per_image: int, max_pixels: Optional[float]) -> int:
    """Calibration pixels sampled per image under the cap ``severity.max_calibration_pixels``.

    ``pixels_per_image`` when ``n_images * pixels_per_image <= max_pixels`` or ``max_pixels`` is ``None``;
    otherwise ``max_pixels // n_images``, but at least :data:`MIN_PIXELS_PER_IMAGE` (never more than requested).
    """
    ppi = int(pixels_per_image)
    if ppi < 1:
        raise ValueError(f"severity.pixels_per_image must be positive, got {pixels_per_image!r}")
    if max_pixels is None or n_images < 1:
        return ppi
    cap = int(max_pixels)
    if cap < 1:
        raise ValueError(f"severity.max_calibration_pixels must be positive or null, got {max_pixels!r}")
    if n_images * ppi <= cap:
        return ppi
    return min(ppi, max(MIN_PIXELS_PER_IMAGE, cap // n_images))


def normalization_step(shapes: Sequence[Tuple[int, ...]], base: int = NORMALIZATION_STEP,
                       max_pixels: Optional[float] = DEFAULT_MAX_NORMALIZATION_PIXELS) -> int:
    """Row / column step of the pixel grid the normalisation table is fitted on.

    ``base`` (3, the step of earlier versions) unless the grids of all images together would hold more than
    ``max_pixels`` pixels; then the smallest larger step that fits.  ``max_pixels=None`` always gives ``base``.
    """
    step = int(base)
    if step < 1:
        raise ValueError("the normalisation step must be at least 1")
    if max_pixels is None:
        return step
    cap = int(max_pixels)
    if cap < 1:
        raise ValueError(f"severity.max_normalization_pixels must be positive or null, got {max_pixels!r}")
    dims = [(int(s[0]), int(s[1])) for s in shapes]
    limit = max([max(h, w) for h, w in dims], default=1)

    def total(q: int) -> int:
        return sum(-(-h // q) * -(-w // q) for h, w in dims)

    while total(step) > cap and step < limit:
        step += 1
    return step


# ------------------------------------------------------------------ passes over the images (module level: picklable)
def _pass_raw_subsampled(rec, step, shared):
    _, feats, _ = rec
    return {k: np.ascontiguousarray(v[::step, ::step]) for r in feats.values() for k, v in r.raw.items()}


def _pass_design(rec, pix, shared):
    """Design columns at the calibration pixels: one set per gate setting (+ the filter-bank columns).

    ``shared["families"]`` maps ``use_gate`` to the families needed with that setting.  The columns of a
    family do not depend on which other families are present, so the design of every model with that gate
    setting is a selection of these columns (:func:`_select_design`).
    """
    pp, feats, gate = rec
    out = {}
    for use_gate, fams in shared["families"].items():
        cols = design_columns(feats, gate, fams, use_gate, shared["ctx"], shared["gated"])
        out[use_gate] = {k: v.ravel()[pix] for k, v in cols.items()}
        del cols
    bank = None
    if shared["filter_bank"] is not None:
        bank = {k: v.ravel()[pix] for k, v in fbank.extract(pp, shared["filter_bank"]).items()}
    return out, bank


def _select_design(cols: Mapping[str, np.ndarray], fams: Sequence[str]) -> Dict[str, np.ndarray]:
    """The columns ``design_columns`` returns for the families ``fams``, in its order."""
    return {k: v for k, v in cols.items() if k == "gate" or k.split(".", 1)[0] in fams}


def _pass_stack_rows(rec, item, shared):
    """Second-stage rows of one image for each requested first-stage (fold) model."""
    pp, feats, gate = rec
    pix, wants = item
    meta = shared["meta"]
    x1 = hgb_design_matrix(meta, feats, gate, pp, shared["families"], shared["use_gate"], shared["gated"])
    out = {}
    for key, model_key in wants:
        s1 = np.asarray(shared["models"][model_key].predict(x1), np.float32).reshape(gate.shape)
        out[key] = stage2_matrix(shared["stack"], s1, x1, meta["names"])[pix]
    return out


def _pass_oof(rec, item, shared):
    """Out-of-fold pipeline output of one image (fold models), raw parts and guided-filtered, at its pixels."""
    pp, feats, gate = rec
    pix, fold = item
    parts = hgb_predict(shared["metas"][fold], shared["models"][fold], feats, gate, pp, shared["families"],
                        shared["use_gate"], shared["gated"], parts=True)
    raw = np.clip(parts["final"], 0.0, 1.0).astype(np.float32)
    guided = raw
    if shared["guided"] is not None:
        guided = multiscale_guided_refine(raw, structure_guide(pp), tuple(shared["guided"]["radii"]),
                                          float(shared["guided"]["eps"]))
    out = {k: np.clip(v, 0.0, 1.0).ravel()[pix] for k, v in parts.items()}
    out["guided"] = guided.ravel()[pix]
    return out


# ==========================================================================
# Upgrades of the gradient-boosted fusion (stacking, tail, quantile map, out-of-fold report)
# ==========================================================================
def _fit_hgb_upgrades(cache: FeatureCache, cal: SeverityCalibration, tag: str, fams: Tuple[str, ...], use_gate: bool,
                      design: Sequence[Mapping[str, np.ndarray]], t_s: Sequence[np.ndarray], pix: Sequence[np.ndarray],
                      groups: Optional[Sequence], opt: Mapping, gated: Tuple[str, ...], guided: Optional[Mapping],
                      seed: int) -> None:
    """Fit the second stage / tail classifier / quantile map of model ``tag`` and its out-of-fold report."""
    meta, est = cal.hgb[tag], cal.hgb_estimators[tag]
    stack_on, tail_on = bool(opt["stack"]["enabled"]), bool(opt["tail"]["enabled"])
    qmap_on, report = bool(opt["quantile_map"]["enabled"]), bool(opt["oof_report"])
    tail_cls = tail_on and opt["tail"]["mode"] in ("classifier", "both")
    meta["upgrades"] = enabled_upgrades(opt)
    if not (stack_on or tail_cls or qmap_on or report):
        return
    names = list(meta["names"])
    x, y, img = _stack_design(design, t_s, names)
    n_img = len(design)
    grp = [str(g) for g in groups] if groups is not None else [f"image{i}" for i in range(n_img)]
    params1, cw = dict(meta["params"]), float(meta["clean_weight"])
    high_w, high_thr = tail_weighting(opt)
    base_meta = {k: meta[k] for k in ("names", "ctx_sigmas", "filter_bank") if k in meta}

    def rows_of(images_idx) -> np.ndarray:
        return np.isin(img, np.asarray(images_idx))

    boost = boost_backend(opt)

    def fit1(rows):
        return fit_weighted(make_hgb(params1, seed, boost=boost), x[rows], y[rows], cw, high_w, high_thr)

    outer = grouped_cv_splits(grp, int(opt["cv_folds"]), f"{tag}: outer folds of the out-of-fold pipeline", cal.cv_log)
    if len(outer) < 2:
        raise ValueError("the estimator upgrades need at least two source groups for out-of-fold predictions")
    k_outer = len(outer)
    fold_of = np.zeros(n_img, int)
    for f, (_, val) in enumerate(outer):
        fold_of[val] = f
    m1_outer = [fit1(rows_of(tr)) for tr, _ in outer]

    # ---------------------------------------------------------------- stacked second stage
    stack_meta, m2, m2_fold = None, None, [None] * k_outer
    last_final, last_fold = x, [None] * k_outer            # design of the last stage (input of the classifier)
    if stack_on:
        st = opt["stack"]
        stack_meta = stack_spec(st, names)
        params2 = {k: st[k] for k in HGB_PARAM_KEYS}
        models = {("outer", f): m for f, m in enumerate(m1_outer)}
        inner_of = np.full((k_outer, n_img), -1, int)
        inner_folds = []
        for f, (tr, _) in enumerate(outer):
            inner = grouped_cv_splits([grp[i] for i in tr], int(st["cv_folds"]),
                                      f"{tag}: inner folds of outer fold {f} (stacking)", cal.cv_log)
            if len(inner) < 2:
                raise ValueError("stacking needs at least two source groups in the training part of every outer "
                                 "fold (three or more sources overall)")
            inner_folds.append(len(inner))
            for g, (itr, iva) in enumerate(inner):
                models[("inner", f, g)] = fit1(rows_of(tr[itr]))
                inner_of[f, tr[iva]] = g
        items = []
        for i in range(n_img):
            wants = [("final", ("outer", int(fold_of[i])))]
            wants += [(f, ("inner", f, int(inner_of[f, i]))) for f in range(k_outer) if f != fold_of[i]]
            items.append((pix[i], wants))
        shared = {"meta": base_meta, "stack": stack_meta, "models": models, "families": fams, "use_gate": use_gate,
                  "gated": gated}
        rows = cache.map(_pass_stack_rows, items, shared, f"stacking rows ({tag})")
        z_final = np.concatenate([r["final"] for r in rows]).astype(np.float32)

        def fit2(z, yy):
            return fit_weighted(make_hgb(params2, seed, boost=boost), z, yy, cw, high_w, high_thr)

        m2 = fit2(z_final, y)
        for f, (tr, _) in enumerate(outer):
            last_fold[f] = np.concatenate([rows[i][f] for i in tr]).astype(np.float32)
            m2_fold[f] = fit2(last_fold[f], y[rows_of(tr)])
        last_final = z_final
        stack_meta.update({"params": params2, "clean_weight": cw, "cv_folds": inner_folds,
                           "training": "out-of-fold first-stage maps (source-grouped; nested inside the outer "
                                       "folds for the out-of-fold report)"})
    else:
        for f, (tr, _) in enumerate(outer):
            last_fold[f] = x[rows_of(tr)]

    # ---------------------------------------------------------------- tail classifier
    tail_meta, clf, clf_fold, tail_meta_fold = None, None, [None] * k_outer, [None] * k_outer
    if tail_cls:
        clf, tail_meta = fit_tail_classifier(last_final, y, opt["tail"], cw, seed, boost=boost)
        if clf is None:
            warnings.warn(f"RSGAR: too few High (or non-High) calibration pixels for the tail classifier of '{tag}'; "
                          "the tail upgrade is skipped")
        else:
            for f, (tr, _) in enumerate(outer):
                clf_fold[f], tail_meta_fold[f] = fit_tail_classifier(last_fold[f], y[rows_of(tr)], opt["tail"], cw, seed,
                                                                     boost=boost)
            tail_meta["input"] = "second-stage design" if stack_on else "first-stage design"
    elif tail_on:                                            # weights only: recorded, nothing to fit here
        tail_meta = {"mode": "weights", "threshold": high_thr, "high_weight": high_w}
    if tail_meta is not None and tail_on and opt["tail"]["mode"] == "both":
        tail_meta["high_weight"] = high_w
    del last_fold, last_final

    if stack_meta is not None:
        meta["stack"] = stack_meta
    if tail_meta is not None:
        meta["tail"] = tail_meta
    extra = {k: v for k, v in (("stage2", m2), ("tail", clf)) if v is not None}
    if extra:
        cal.hgb_extra[tag] = extra

    # ---------------------------------------------------------------- out-of-fold pipeline output
    if not (qmap_on or report):
        return
    metas, fold_models = [], []
    for f in range(k_outer):
        mf = dict(base_meta)
        if stack_meta is not None:
            mf["stack"] = stack_meta
        if tail_meta_fold[f] is not None:
            mf["tail"] = tail_meta_fold[f]
        metas.append(mf)
        fold_models.append({"stage1": m1_outer[f], "stage2": m2_fold[f], "tail": clf_fold[f]})
    shared = {"metas": metas, "models": fold_models, "families": fams, "use_gate": use_gate, "gated": gated,
              "guided": guided}
    res = cache.map(_pass_oof, [(pix[i], int(fold_of[i])) for i in range(n_img)], shared, f"out-of-fold maps ({tag})")
    tgt = [np.asarray(t, np.float64) for t in t_s]
    oof = {"protocol": "source-grouped outer folds; every image is predicted by a pipeline fitted without its source",
           "pixels": "calibration pixel sample of every image", "high_threshold": high_thr, "n_folds": k_outer,
           "guided_filter": guided}
    for key in ("stage1", "stacked", "tail", "final", "guided"):
        if all(key in r for r in res):
            oof[key] = severity_quality([r[key] for r in res], tgt, high_thr)
    g_img = [np.asarray(r["guided"], np.float64) for r in res]
    if qmap_on:
        qo = opt["quantile_map"]
        strength = float(qo.get("strength", 1.0))
        n_q = int(qo.get("n_quantiles", 101))
        qmap = fit_quantile_map(np.concatenate(g_img), np.concatenate(tgt), n_q)
        qmap.update({"strength": strength, "fitted_on": "out-of-fold pipeline output after the guided filter, pooled "
                                                        "over the calibration pixel sample (source-grouped folds)",
                     "guided_filter": guided})
        meta["quantile_map"] = qmap
        mapped = [None] * n_img
        for f, (tr, val) in enumerate(outer):               # cross-fit: the map of fold f never sees fold f's output
            cal.cv_log.append({"purpose": f"{tag}: quantile-map cross-fit (report only)", "fold": f,
                               "n_folds": k_outer, "n_train": int(len(tr)), "n_val": int(len(val)),
                               "train_groups": sorted({grp[i] for i in tr}), "val_groups": sorted({grp[i] for i in val})})
            qf = fit_quantile_map(np.concatenate([g_img[i] for i in tr]), np.concatenate([tgt[i] for i in tr]), n_q)
            for i in val:
                mapped[i] = apply_quantile_map(g_img[i], qf, strength)
        oof["quantile_mapped"] = severity_quality(mapped, tgt, high_thr)
    meta["oof"] = oof


def oof_summary(meta: Mapping) -> Optional[Dict[str, Any]]:
    """Out-of-fold quality of the last stage of the pipeline recorded in ``meta`` (``None`` without a report).

    The last stage is ``quantile_mapped`` when a quantile map was fitted, else ``guided`` (after the guided
    filter); the dict holds ``stage`` plus the fields of :func:`rsgar.severity.fusion.severity_quality`.
    """
    oof = meta.get("oof") or {}
    for stage in ("quantile_mapped", "guided", "final"):
        if stage in oof:
            return {"stage": stage, **oof[stage]}
    return None


def _report_hgb_upgrades(tag: str, meta: Mapping, verbose: bool) -> None:
    """Say what was fitted on top of the first stage, its out-of-fold quality, and whether ``auto`` will use it."""
    ups = list(meta.get("upgrades", []))
    q = oof_summary(meta)
    if verbose and (ups or q is not None):
        line = f"[calib] gradient boosting '{tag}': upgrades {ups or 'none'}"
        if q is not None:
            line += (f"; out-of-fold ({q['stage']}): per-image PLCC {q['plcc_image_mean']:.3f}, clean-pixel FP rate "
                     f"{q['fp_clean']:.3f}, High-regime recall {q['high_recall']:.3f}, precision "
                     f"{q['high_precision']:.3f}")
        print(line)
    if ups and not meta.get("selected", False):
        # the learner comparison (fit_hgb) judges the first stage only; `auto` follows it
        msg = (f"RSGAR: the gradient-boosted model of '{tag}' was fitted with the upgrades {ups} but was not selected "
               "over the logistic model (first-stage cross-validation), so severity.fusion_model 'auto' will use "
               "the logistic model and none of the upgrades; set severity.fusion_model: hgb to use them")
        if verbose:
            print(f"[calib] {msg}")
        else:
            warnings.warn(msg)


# ==========================================================================
# Calibration
# ==========================================================================
def resolve_targets(images: Sequence[np.ndarray], targets: Optional[Sequence[np.ndarray]], cfg: Mapping,
                    transmissions: Optional[Sequence[np.ndarray]] = None, target_kind: Optional[str] = None
                    ) -> Tuple[List[np.ndarray], str]:
    """Calibration targets and their kind (``legacy`` | ``pair``) as ``severity.target`` demands.

    ``legacy``: ``targets`` (the stored absolute oracle maps) are used unchanged.  ``pair``: with
    ``transmissions`` the targets are computed here, ``pair_severity_target(mixture, transmission)`` per image
    (``targets`` is then ignored); without them ``targets`` must already hold pair targets and the caller must
    say so with ``target_kind="pair"`` – legacy maps are never silently used as pair targets, or vice versa.
    """
    mode = severity_target_mode(cfg if "severity" in cfg else {"severity": dict(cfg)})
    kind = None if target_kind is None else str(target_kind).strip().lower()
    if kind not in (None, "legacy", "pair"):
        raise ValueError(f"target_kind must be 'legacy' or 'pair', got {target_kind!r}")
    if mode == "pair":
        if transmissions is not None:
            if len(transmissions) != len(images):
                raise ValueError("transmissions must have one image per calibration image")
            return [pair_severity_target(m, t) for m, t in zip(images, transmissions)], mode
        if targets is None or kind != "pair":
            raise ValueError("severity.target is 'pair': pass transmissions=..., or pair targets computed by the "
                             "caller together with target_kind='pair'")
        return list(targets), mode
    if targets is None:
        raise ValueError("severity.target is 'legacy': the legacy severity maps must be passed as targets")
    if kind == "pair":
        raise ValueError("severity.target is 'legacy' but the targets were declared as pair targets "
                         "(target_kind='pair'); set severity.target: pair to calibrate on them")
    return list(targets), mode


def calibrate(images: Sequence[np.ndarray], targets: Optional[Sequence[np.ndarray]] = None,
              cfg: Optional[Mapping] = None, subsets: Optional[Iterable[Tuple[str, ...]]] = None,
              gate_options: Sequence[bool] = (True,), extra_models: Iterable[Tuple[Tuple[str, ...], bool]] = (),
              cache: Optional[FeatureCache] = None, verbose: bool = True, seed: int = 0,
              groups: Optional[Sequence] = None, transmissions: Optional[Sequence[np.ndarray]] = None,
              target_kind: Optional[str] = None) -> Tuple[SeverityCalibration, FeatureCache]:
    """Fit normalisation + supervised fusion models for the requested family subsets.

    Every requested (subset, gate) pair gets an L1-logistic model.  The models
    that use **all five** families additionally get a gradient-boosted
    alternative (:func:`rsgar.severity.fusion.fit_hgb`) unless
    ``severity.hgb.enabled`` is false; subset models stay logistic so that the
    RQ3 ablation compares subsets with one learner.  ``groups`` gives one label
    per image (its transmission source); every cross-validation uses folds
    that never split a label (``severity.cv_grouping: image`` restores the
    image-grouped folds of the logistic ``C`` search of earlier versions).

    Targets follow ``severity.target`` (:func:`resolve_targets`): ``legacy``
    uses ``targets`` unchanged; ``pair`` computes them from ``images`` and
    ``transmissions``, or takes pair targets computed by the caller when
    ``target_kind="pair"``.  The kind is stored in the calibration.

    The upgrades of the gradient-boosted fusion (``severity.hgb.filter_bank``,
    ``stack``, ``tail``, ``quantile_map``; all off by default) and the
    out-of-fold report (``severity.hgb.oof_report``) are described in the
    module docstring.
    """
    cfg = dict(cfg or {})
    scfg = cfg.get("severity", cfg)
    targets, target_mode = resolve_targets(images, targets, cfg, transmissions, target_kind)
    if len(targets) != len(images):
        raise ValueError("targets must have one map per calibration image")
    n_jobs = int(scfg.get("cv_jobs", 4))
    cache = cache or FeatureCache(images, scfg, verbose, mode=resolve_cache_mode(images, scfg), n_jobs=n_jobs)
    norm_step = normalization_step([np.shape(t) for t in targets], NORMALIZATION_STEP,
                                   scfg.get("max_normalization_pixels", DEFAULT_MAX_NORMALIZATION_PIXELS))
    table, weights = cache.fit_normalization(targets, subsample=norm_step)
    cal = SeverityCalibration(table, weights, {}, target=target_mode)
    cache.renormalize(cal)
    subsets = list(subsets) if subsets is not None else [tuple(FAMILY_NAMES)]
    jobs, seen = [], set()
    for fams, use_gate in [(tuple(s), g) for s in subsets for g in gate_options] + [(tuple(s), g) for s, g in extra_models]:
        tag = model_tag(fams, use_gate)
        if tag not in seen:
            seen.add(tag)
            jobs.append((tag, fams, bool(use_gate)))
    ctx = tuple(scfg.get("context_sigmas", (8.0, 24.0)))
    gated = tuple(scfg.get("gated_families", GATED_FAMILIES_DEFAULT))
    ppi_requested = int(scfg.get("pixels_per_image", 1500))
    ppi = effective_pixels_per_image(len(targets), ppi_requested,
                                     scfg.get("max_calibration_pixels", DEFAULT_MAX_CALIBRATION_PIXELS))
    if ppi != ppi_requested or norm_step != NORMALIZATION_STEP:
        msg = (f"RSGAR calibration on {len(targets)} images: {ppi} pixels per image (configured {ppi_requested}; "
               f"severity.max_calibration_pixels), normalisation grid step {norm_step} (default "
               f"{NORMALIZATION_STEP}; severity.max_normalization_pixels)")
        if verbose:
            print(f"[calib] {msg}")
        else:
            warnings.warn(msg)
    hgb_opt = hgb_options(scfg.get("hgb"))
    if hgb_opt["tail"].get("threshold") is None:            # default: the High-regime threshold of the partition
        hgb_opt["tail"]["threshold"] = float((scfg.get("regimes", {}) or {}).get("tau2", DEFAULT_HIGH_THR))
    bank_cfg = fbank.settings(hgb_opt["filter_bank"]) if hgb_opt["filter_bank"]["enabled"] else None
    if groups is not None and len(groups) != len(targets):
        raise ValueError("groups must have one label per calibration image")
    grouping = str(scfg.get("cv_grouping", "source")).lower()
    if grouping not in ("source", "image"):
        raise ValueError(f"severity.cv_grouping must be 'source' or 'image', got {grouping!r}")
    logistic_groups = groups if grouping == "source" else None
    guided = None
    if bool(scfg.get("use_guided_filter", True)):
        guided = {"radii": [int(r) for r in scfg.get("guided_radii", (4, 8, 16))],
                  "eps": float(scfg.get("guided_eps", 1e-3))}
    rng = np.random.default_rng(seed)
    # fixed per-image pixel subsets: only the sampled rows of each design matrix are kept in
    # memory (full-resolution matrices for 120 images x 65 maps would need ~2 GB per model)
    pix = [rng.choice(t.size, size=min(ppi, t.size), replace=False) for t in targets]
    t_s = [t.ravel()[ix] for t, ix in zip(targets, pix)]
    cal.fit_info = {"n_images": len(targets),
                    "n_sources": len({str(g) for g in groups}) if groups is not None else None,
                    "pixels_per_image": ppi, "pixels_per_image_configured": ppi_requested,
                    "n_calibration_pixels": int(sum(len(ix) for ix in pix)), "normalization_step": norm_step,
                    "cache": cache.mode, "seed": int(seed)}

    def is_full(fams) -> bool:
        return bool(hgb_opt["enabled"]) and set(fams) == set(FAMILY_NAMES)

    # the in-memory cache builds one model's design at a time (as before); the streaming cache needs one pass
    # per batch, so it builds all of them in a single pass
    batches = [[j] for j in jobs] if cache.mode == "memory" else [jobs]
    if verbose and cache.mode == "memory":
        from tqdm import tqdm
        batches = tqdm(batches, desc="supervised fusion models")
    for batch in batches:
        need_bank = bank_cfg is not None and any(is_full(fams) for _, fams, _ in batch)
        by_gate = {g: tuple(f for f in FAMILY_NAMES if any(f in fams for _, fams, ug in batch if ug == g))
                   for g in sorted({ug for _, _, ug in batch})}
        shared = {"families": by_gate, "ctx": ctx, "gated": gated, "filter_bank": bank_cfg if need_bank else None}
        sampled = cache.map(_pass_design, pix, shared, None if cache.mode == "memory" else "design columns")
        for tag, fams, use_gate in batch:
            design = [_select_design(s[0][use_gate], fams) for s in sampled]
            cal.models[tag] = fit_supervised(design, t_s, ctx_sigmas=ctx, seed=seed,
                                             Cs=tuple(scfg.get("cv_Cs", (0.003, 0.01, 0.03, 0.1))),
                                             n_folds=int(scfg.get("cv_folds", 3)), pixels_per_image=ppi,
                                             n_jobs=n_jobs, groups=logistic_groups, cv_log=cal.cv_log,
                                             purpose=f"{tag}: logistic C")
            if not is_full(fams):
                continue
            n_groups = len(set(map(str, groups))) if groups is not None else len(design)
            if n_groups < 2:
                warnings.warn("RSGAR: fewer than two source groups – gradient-boosted fusion not fitted")
                continue
            names = None
            if bank_cfg is not None:                          # family columns followed by the filter-bank columns
                design = [{**d, **s[1]} for d, s in zip(design, sampled)]
                names = list(cal.models[tag]["names"]) + fbank.column_names(bank_cfg)
            meta, est = fit_hgb(design, t_s, groups, logistic=cal.models[tag], options=hgb_opt, ctx_sigmas=ctx,
                                seed=seed, n_jobs=n_jobs, names=names, cv_log=cal.cv_log,
                                purpose=f"{tag}: gradient-boosting grid")
            if bank_cfg is not None:
                meta["filter_bank"] = bank_cfg
            meta["target"] = target_mode
            cal.hgb[tag] = meta
            cal.hgb_estimators[tag] = est
            _fit_hgb_upgrades(cache, cal, tag, fams, use_gate, design, t_s, pix, groups, hgb_opt, gated, guided, seed)
            _report_hgb_upgrades(tag, cal.hgb[tag], verbose)
        del sampled
    return cal, cache
