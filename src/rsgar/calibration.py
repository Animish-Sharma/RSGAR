"""Calibration of the severity estimator on synthetic pairs (never on test data)."""

from __future__ import annotations

import itertools
import warnings
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .features import FAMILY_NAMES, FeatureResult, extract_all
from .features._base import finalize
from .preprocessing import preprocess
from .severity.fusion import (GATED_FAMILIES_DEFAULT, HGB_DEFAULTS, SeverityCalibration, design_columns,
                              fit_hgb, fit_normalization, fit_supervised, model_tag)
from .severity.sky_texture_gate import texture_gate


def all_family_subsets(min_size: int = 1) -> List[Tuple[str, ...]]:
    """All :math:`2^5-1` non-empty subsets of the five families."""
    out = []
    for k in range(min_size, len(FAMILY_NAMES) + 1):
        out.extend(itertools.combinations(FAMILY_NAMES, k))
    return out


class FeatureCache:
    """Raw features + gate for a list of images (computed once, re-normalised cheaply)."""

    def __init__(self, images: Sequence[np.ndarray], cfg: Optional[Mapping] = None, verbose: bool = False):
        cfg = dict(cfg or {})
        self.cfg = cfg
        self.pps, self.feats, self.gates = [], [], []
        it = images
        if verbose:
            from tqdm import tqdm
            it = tqdm(images, desc="features")
        for img in it:
            pp = preprocess(img, **cfg.get("preprocess", {}))
            self.pps.append(pp)
            self.feats.append(extract_all(pp, cfg.get("features", {}), {}, None))
            self.gates.append(texture_gate(pp, cfg.get("gate", {})))

    def raw_flat(self) -> List[Dict[str, np.ndarray]]:
        return [{k: v for r in f.values() for k, v in r.raw.items()} for f in self.feats]

    def renormalize(self, cal: SeverityCalibration) -> None:
        for f in self.feats:
            for r in f.values():
                finalize(r, cal.norm_table, cal.sub_weights)


def calibrate(images: Sequence[np.ndarray], targets: Sequence[np.ndarray], cfg: Optional[Mapping] = None,
              subsets: Optional[Iterable[Tuple[str, ...]]] = None, gate_options: Sequence[bool] = (True,),
              extra_models: Iterable[Tuple[Tuple[str, ...], bool]] = (), cache: Optional[FeatureCache] = None,
              verbose: bool = True, seed: int = 0, groups: Optional[Sequence] = None
              ) -> Tuple[SeverityCalibration, FeatureCache]:
    """Fit normalisation + supervised fusion models for the requested family subsets.

    Every requested (subset, gate) pair gets an L1-logistic model.  The models
    that use **all five** families additionally get a gradient-boosted
    alternative (:func:`rsgar.severity.fusion.fit_hgb`) unless
    ``severity.hgb.enabled`` is false; subset models stay logistic so that the
    RQ3 ablation compares subsets with one learner.  ``groups`` gives one label
    per image (its transmission source); the gradient-boosted model's
    hyper-parameters and the logistic-vs-boosting decision are cross-validated
    with folds that never split a label.
    """
    cfg = dict(cfg or {})
    scfg = cfg.get("severity", cfg)
    cache = cache or FeatureCache(images, scfg, verbose)
    table, weights = fit_normalization(cache.raw_flat(), targets)
    cal = SeverityCalibration(table, weights, {})
    cache.renormalize(cal)
    subsets = list(subsets) if subsets is not None else [tuple(FAMILY_NAMES)]
    jobs = [(tuple(s), g) for s in subsets for g in gate_options] + [(tuple(s), g) for s, g in extra_models]
    seen = set()
    ctx = tuple(scfg.get("context_sigmas", (8.0, 24.0)))
    gated = tuple(scfg.get("gated_families", GATED_FAMILIES_DEFAULT))
    it = jobs
    if verbose:
        from tqdm import tqdm
        it = tqdm(jobs, desc="supervised fusion models")
    ppi = int(scfg.get("pixels_per_image", 1500))
    hgb_opt = {**HGB_DEFAULTS, **dict(scfg.get("hgb", {}) or {})}
    if groups is not None and len(groups) != len(targets):
        raise ValueError("groups must have one label per calibration image")
    rng = np.random.default_rng(seed)
    # fixed per-image pixel subsets: only the sampled rows of each design matrix are kept in
    # memory (full-resolution matrices for 120 images x 65 maps would need ~2 GB per model)
    pix = [rng.choice(t.size, size=min(ppi, t.size), replace=False) for t in targets]
    t_s = [t.ravel()[ix] for t, ix in zip(targets, pix)]
    for fams, use_gate in it:
        tag = model_tag(fams, use_gate)
        if tag in seen:
            continue
        seen.add(tag)
        design = []
        for f, g, ix in zip(cache.feats, cache.gates, pix):
            cols = design_columns(f, g, fams, use_gate, ctx, gated)
            design.append({k: v.ravel()[ix] for k, v in cols.items()})
            del cols
        cal.models[tag] = fit_supervised(design, t_s, ctx_sigmas=ctx, seed=seed,
                                         Cs=tuple(scfg.get("cv_Cs", (0.003, 0.01, 0.03, 0.1))),
                                         n_folds=int(scfg.get("cv_folds", 3)), pixels_per_image=ppi,
                                         n_jobs=int(scfg.get("cv_jobs", 4)))
        if hgb_opt["enabled"] and set(fams) == set(FAMILY_NAMES):
            n_groups = len(set(map(str, groups))) if groups is not None else len(design)
            if n_groups < 2:
                warnings.warn("RSGAR: fewer than two source groups – gradient-boosted fusion not fitted")
                continue
            meta, est = fit_hgb(design, t_s, groups, logistic=cal.models[tag], options=hgb_opt, ctx_sigmas=ctx,
                                seed=seed, n_jobs=int(scfg.get("cv_jobs", 4)))
            cal.hgb[tag] = meta
            cal.hgb_estimators[tag] = est
    return cal, cache
