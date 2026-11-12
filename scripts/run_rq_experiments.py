#!/usr/bin/env python
"""Automated experiment runner answering RQ1–RQ4 (Deliverables 6 & 7).

Stages
------
0. **Operating-point tuning** (calibration split only): restoration dead-zone
   ``severity_floor`` × veil ``dcp_power`` × ``high_operator`` (native | li_brown | yang).
   The calibration images are split into 3 folds grouped by transmission source;
   a setting is admissible only if, in *every* fold, its mean low-severity PSNR
   loss w.r.t. the input is ≤ 1 dB and the share of images losing more than 1 dB
   there is ≤ ``tuning.max_tail_share``; among the admissible settings the best
   mean global PSNR wins (none admissible: least-violating setting, flagged).
   Then a **data-driven simplification** at the chosen operating point: the full
   pipeline, no variational track, per-pixel blending and both together are
   evaluated on the same images, and the simplest variant within 0.05 dB of the
   best that still meets the per-fold rule is adopted.  Per-fold numbers of both
   steps are written to ``tuning.json`` and the result to ``tuned_config.yaml``.
1. **RQ1** – severity-map reliability (PLCC, SROCC, RMSE, AUROC, regime IoU),
   stratified by glass thickness, defocus blur and reflection strength; clean-image
   false-positive analysis.
2. **RQ2** – adaptive vs uniform restoration and the published Li & Brown (CVPR
   2014) baseline: global PSNR/SSIM/FSIM/GMSD/EPI and region-stratified metrics,
   Pareto frontiers, restoration component ablation, the high-severity operator
   that tuning did *not* select (hybrid or native), paired Wilcoxon / t-tests
   with Holm correction at image level, and the same comparisons at *source*
   level (Wilcoxon on per-source means, cluster-bootstrap CI), because the test
   images are crops of a small number of source photographs.
3. **RQ3** – feature ablation over all 2^5-1 family subsets (+ gate / guided
   filter / fusion-strategy variants) with severity and downstream metrics.  All
   subset models use the L1-logistic learner; the gradient-boosted full model is
   an extra configuration when the calibration contains one.
4. **RQ4** – robustness across glass, lighting, reflection type and texture.

All per-image results are written as CSV (with a ``source`` column: the
transmission source photograph) and summaries as JSON under ``--results``; the
``--data`` folder is only read.

Frozen evaluation plan (``docs/EVALUATION_PLAN.md``, 2026-11-12)
----------------------------------------------------------------
* **Primary metrics**: masked PSNR and masked SSIM inside the reflection mask
  ``|I - T| > 5/255`` (columns ``PSNR_masked`` / ``SSIM_masked``; NaN for an image
  with an empty mask, ``*_n`` = images with a mask).  Global PSNR / SSIM and every
  earlier column stay as secondary metrics.
* **Input-unchanged row** in every table: ``Input`` (RQ2, RQ4), ``Input (unchanged)``
  (RQ3), ``input`` (tuning) and the ``input_*`` columns of the clean-image check.
* **Yang 2019** (``rsgar.restoration.baseline_yang``, module defaults) is an RQ2
  baseline row; ``yang`` is also a candidate ``high_operator`` of the tuning grid.
* **Primary inference**: exact sign-flip test over source photographs
  (``cluster_sign_flip_test``), Holm-corrected inside the families A–I of the plan
  (``families`` block of the RQ2 / RQ3 / RQ4 summaries).  Family E is the TOST
  (margins 0.5 dB PSNR, 0.01 SSIM) of "does no harm in clean regions".  The
  image-level Wilcoxon tests and the source-level Wilcoxon test of earlier
  versions are kept in ``comparisons`` and are secondary.
* ``severity.target`` (``legacy`` | ``pair``): with ``pair`` the severity-map
  metrics, the severity strata (low / medium / high masks) and the oracle rows use
  ``rsgar.severity_target.pair_severity_target(I, T)``; with ``legacy`` everything
  is as before.  The value is recorded in every summary and in ``run_info.json``.
* ``<data>/synthetic/test_negatives`` (reflection-free hard negatives) is added to
  the false-positive analysis of stage ``clean`` when it exists; its absence is
  recorded in ``identity_summary.json``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from rsgar.calibration import all_family_subsets  # noqa: E402
from rsgar.config import deep_update, load_config  # noqa: E402
from rsgar.evaluation import metrics as M  # noqa: E402
from rsgar.evaluation.statistical_tests import (cluster_bootstrap_ci, cluster_means,  # noqa: E402
                                                cluster_sign_flip_test, correlation, holm_bonferroni,
                                                mann_whitney, paired_comparison, tost_equivalence)
from rsgar.features import FAMILY_LABELS, FAMILY_NAMES  # noqa: E402
from rsgar.physics_synthesis import SyntheticReflectionDataset  # noqa: E402
from rsgar.severity.fusion import SeverityCalibration, model_tag  # noqa: E402
from rsgar.severity_target import pair_severity_target, severity_target_mode  # noqa: E402
from rsgar.tuning import (DEFAULT_MAX_TAIL_SHARE, HIGH_OPERATORS, operating_point_grid,  # noqa: E402
                          select_operating_point, select_simplest_variant, variant_tables_from_rows)

INPUT = "Input"
LI_BROWN = "Li & Brown 2014"
LI_BROWN_EQ7 = "Li & Brown 2014 (Eq. 7 threshold)"
YANG = "Yang 2019"                    # Yang et al., CVPR 2019, standalone, defaults of baseline_yang.py
UNIF_MED = "Uniform classical λ_med"
CONST_05 = "Uniform RSGAR-ops S≡0.5"
RQ3_INPUT = "Input (unchanged)"       # input-unchanged row of the RQ3 tables (config column)
RQ3_FULL = "Full RSGAR (all 5 + gate + GF)"
RQ3_HGB = "All 5, gradient boosting"
RSGAR_MAIN = "RSGAR"
RSGAR_ORACLE = "RSGAR (oracle S)"
# RQ2 rows for the high-severity operator that tuning did not select (see rq2_operator_methods)
RSGAR_HYBRID = "RSGAR + Li & Brown high operator"
RSGAR_HYBRID_ORACLE = "RSGAR + Li & Brown high operator (oracle S)"
RSGAR_NATIVE = "RSGAR (native high operator)"
# RQ2 rows for the severity-weighted Yang solve as the high-severity operator (see rq2_yang_operator_methods)
RSGAR_YANG = "RSGAR + Yang high operator"
RSGAR_YANG_ORACLE = "RSGAR + Yang high operator (oracle S)"

# ==========================================================================
# Frozen evaluation plan (docs/EVALUATION_PLAN.md): metrics, margins, families
# ==========================================================================
EVALUATION_PLAN = "docs/EVALUATION_PLAN.md (frozen 2026-11-12)"
PRIMARY_METRIC = "PSNR_masked"        # masked PSNR inside |I - T| > 5/255 (Gen-SIRR, arXiv 2512.06358)
CO_PRIMARY_METRIC = "SSIM_masked"
MASKED_METRICS = [PRIMARY_METRIC, CO_PRIMARY_METRIC]
ALPHA = 0.05
TOST_MARGINS = {"PSNR_low": 0.5, "SSIM_low": 0.01}     # dB / SSIM units: "does no harm in clean regions"
SIGN_FLIP_MC = 100_000                # Monte Carlo sign patterns when there are more than 20 clusters
BOOT_CI = 5000                        # cluster-bootstrap resamples of the 95 % interval
TOST_BOOT = 10_000
# family A / B comparators (RSGAR vs each); a comparator that is not part of a run is dropped from its family
FAMILY_A_TARGETS = (INPUT, CONST_05, LI_BROWN, YANG, UNIF_MED)
FAMILY_B_METRICS = (CO_PRIMARY_METRIC, "PSNR", "SSIM")
# family D: (metric, higher is better); FSIM exists only for the main rows and only without --no-fsim
FAMILY_D_METRICS = ((PRIMARY_METRIC, True), (CO_PRIMARY_METRIC, True), ("PSNR", True), ("SSIM", True),
                    ("EPI", True), ("GMSD", False), ("FSIM", True), ("PSNR_low", True), ("PSNR_med", True),
                    ("PSNR_high", True), ("SSIM_low", True), ("SSIM_high", True), ("EPI_low", True),
                    ("EPI_high", True))
FAMILY_G_METRICS = (("PLCC", True), ("FP_clean", False), ("RMSE", False), ("AUROC_high", True),
                    (PRIMARY_METRIC, True), ("PSNR_low", True), ("PSNR_high", True))
RQ4_COMPARATORS = (("RSGAR_vs_input", "Input"), ("RSGAR_vs_uniform", "Uniform (classical)"),
                   ("RSGAR_vs_const", "Uniform (RSGAR ops, const. S)"))
FAMILY_STATUS = {"A": "confirmatory", "B": "secondary", "C": "confirmatory", "D": "exploratory",
                 "E": "confirmatory", "F": "confirmatory", "G": "secondary", "H": "confirmatory",
                 "I": "secondary"}
FAMILY_QUESTION = {
    "A": "RQ2: does RSGAR improve the contaminated region? (masked PSNR)",
    "B": "RQ2, secondary metrics (masked SSIM, global PSNR, global SSIM)",
    "C": "RQ2: is the benefit adaptive (method by regime)?",
    "D": "RQ2, exploratory sweep (other uniform settings, operator variants, component ablations)",
    "E": "RQ2: no harm in clean regions (TOST, oracle low-severity stratum)",
    "F": "RQ3: do the components of the severity estimator matter?",
    "G": "RQ3: fusion learner (gradient boosting vs L1-logistic)",
    "H": "RQ4: robustness across conditions (masked PSNR)",
    "I": "RQ4: factor contrasts (Mann-Whitney U, unpaired, image level)",
}

# ==========================================================================
# Stage 0 (tuning) – grid, limits and the simplification variants
# ==========================================================================
TUNE_FOLDS = 3              # source-grouped folds of the calibration split used by the tuning rule
TUNE_MAX_LOW_LOSS = 1.0     # dB: admissible mean low-severity PSNR loss in every fold
TUNE_FLOORS = (0.0, 0.1, 0.2, 0.3, 0.4)
TUNE_POWERS = (1.0, 2.0)
TUNE_MEDIUM_MIXES = (0.0, 0.5, 1.0)   # li_brown_medium_mix values searched for the Li & Brown high operator
TUNE_HIGH_OPERATORS = tuple(HIGH_OPERATORS)   # native | li_brown | yang: every operator the grid can search
TUNE_SIMPLIFY_TOL = 0.05    # dB: a simpler variant may be this far below the best variant's mean PSNR
TUNE_PSNR_KEYS = ("PSNR", "PSNR_low", "PSNR_med", "PSNR_high")
TUNE_EXTRA_KEYS = (PRIMARY_METRIC,)   # reported beside the rule's numbers; the selection rule does not use them

SIMPLIFY_FULL = "full"
# variant → restoration override applied on top of the tuned operating point.  ``pyramid_levels: 1`` is the
# per-pixel mix of the regime branches, the switch of the RQ2 row "RSGAR w/o pyramid".
SIMPLIFY_VARIANTS: Dict[str, Dict] = {
    SIMPLIFY_FULL: {},
    "no_variational": {"track_mix": 0.0},
    "per_pixel_blend": {"pyramid_levels": 1},
    "no_variational_per_pixel_blend": {"track_mix": 0.0, "pyramid_levels": 1},
}
SIMPLIFY_LABELS = {
    SIMPLIFY_FULL: "full pipeline",
    "no_variational": "no variational track (track_mix = 0)",
    "per_pixel_blend": "per-pixel blending instead of the Laplacian pyramid (pyramid_levels = 1)",
    "no_variational_per_pixel_blend": "no variational track and per-pixel blending",
}
# simplest first; the reference (full pipeline) is last
SIMPLIFY_ORDER = ("no_variational_per_pixel_blend", "no_variational", "per_pixel_blend", SIMPLIFY_FULL)

# RQ2 restoration-component ablations: row → restoration override on top of the *tuned* pipeline.  Each row
# removes one component.  ``high_operator: native`` in the veil-only row keeps its meaning ("veil subtraction
# only") when the tuned pipeline is the hybrid; with a native pipeline it changes nothing.
RQ2_ABLATIONS: Dict[str, Dict] = {
    "RSGAR veil-only": {"track_mix": 0.0, "medium": {"kappa": 0.0}, "high": {"kappa": 0.0},
                        "high_operator": "native"},
    "RSGAR w/o variational": {"track_mix": 0.0},
    "RSGAR w/o pyramid": {"pyramid_levels": 1},
}


def high_operator_of(cfg: Mapping) -> str:
    """``restoration.high_operator`` of a full config (``native`` when the key is absent)."""
    return str((cfg.get("restoration") or {}).get("high_operator", "native"))


def tuning_max_tail_share(cfg: Mapping) -> float:
    """``tuning.max_tail_share`` of a full config; the rule's default (0.10) when the key is absent."""
    return float((cfg.get("tuning") or {}).get("max_tail_share", DEFAULT_MAX_TAIL_SHARE))


def needs_li_brown(cfg: Mapping, overrides: Sequence[Optional[Mapping]] = (None,)) -> bool:
    """Does ``cfg``, under any of the restoration ``overrides``, run the Li & Brown high-severity operator?"""
    base = high_operator_of(cfg)
    return any(str((o or {}).get("high_operator", base)) == "li_brown" for o in overrides)


def operating_point_override(setting: Mapping) -> Dict:
    """Restoration override of one grid setting: ``severity_floor``, ``veil.dcp_power``, ``high_operator``
    and, for a Li & Brown candidate, ``li_brown_medium_mix``."""
    over = {"severity_floor": float(setting["severity_floor"]),
            "veil": {"dcp_power": float(setting["veil"]["dcp_power"])},
            "high_operator": str(setting.get("high_operator", "native"))}
    if setting.get("li_brown_medium_mix") is not None:
        over["li_brown_medium_mix"] = float(setting["li_brown_medium_mix"])
    return over


def variant_override(name: str) -> Dict:
    """Restoration override of a simplification variant (a fresh copy; ``{}`` for the full pipeline)."""
    if name not in SIMPLIFY_VARIANTS:
        raise KeyError(f"unknown simplification variant '{name}' (known: {list(SIMPLIFY_VARIANTS)})")
    return copy.deepcopy(SIMPLIFY_VARIANTS[name])


def variant_config(cfg: Mapping, name: str) -> Dict:
    """Full config of a simplification variant: a deep copy of ``cfg`` with the variant's restoration override.

    Only the keys named by the override change (``restoration.track_mix`` and / or
    ``restoration.pyramid_levels``); the operating point and everything else are those of ``cfg``.
    """
    return deep_update(copy.deepcopy(dict(cfg)), {"restoration": variant_override(name)})


def rq2_operator_methods(cfg: Mapping) -> List[Dict]:
    """Extra RQ2 rows for the high-severity operator that the tuned config does *not* use.

    * tuned ``high_operator`` is ``native`` (or absent): the hybrid at the tuned operating point, with the
      estimated and with the oracle severity map – ``RSGAR + Li & Brown high operator`` and
      ``RSGAR + Li & Brown high operator (oracle S)``;
    * tuned ``high_operator`` is ``li_brown``: the main ``RSGAR`` row is the hybrid already, so only the
      native operator is added – ``RSGAR (native high operator)``.

    Each entry: ``name``, ``over`` (restoration override), ``oracle`` (use the oracle severity map) and
    ``high_operator``.
    """
    if high_operator_of(cfg) == "li_brown":
        return [{"name": RSGAR_NATIVE, "over": {"high_operator": "native"}, "oracle": False,
                 "high_operator": "native"}]
    return [{"name": RSGAR_HYBRID, "over": {"high_operator": "li_brown"}, "oracle": False,
             "high_operator": "li_brown"},
            {"name": RSGAR_HYBRID_ORACLE, "over": {"high_operator": "li_brown"}, "oracle": True,
             "high_operator": "li_brown"}]


def rq2_yang_operator_methods(cfg: Mapping) -> List[Dict]:
    """Extra RQ2 rows for the severity-weighted Yang solve as the high-severity operator.

    * tuned ``high_operator`` is ``native`` or ``li_brown``: the Yang operator at the tuned operating point,
      with the estimated and with the oracle severity map – ``RSGAR + Yang high operator`` and
      ``RSGAR + Yang high operator (oracle S)``;
    * tuned ``high_operator`` is ``yang``: the main ``RSGAR`` row is that pipeline already, so the native
      operator is added instead – ``RSGAR (native high operator)`` (:func:`rq2_operator_methods` then adds
      the two Li & Brown rows).

    Entries have the keys of :func:`rq2_operator_methods`; the two lists never share a row name.
    """
    if high_operator_of(cfg) == "yang":
        return [{"name": RSGAR_NATIVE, "over": {"high_operator": "native"}, "oracle": False,
                 "high_operator": "native"}]
    return [{"name": RSGAR_YANG, "over": {"high_operator": "yang"}, "oracle": False, "high_operator": "yang"},
            {"name": RSGAR_YANG_ORACLE, "over": {"high_operator": "yang"}, "oracle": True,
             "high_operator": "yang"}]


def rq2_all_operator_methods(cfg: Mapping) -> List[Dict]:
    """Every RQ2 row of a high-severity operator that the tuned config does not use (Li & Brown / native rows
    of :func:`rq2_operator_methods`, then the rows of :func:`rq2_yang_operator_methods`)."""
    return rq2_operator_methods(cfg) + rq2_yang_operator_methods(cfg)


def rq2_fsim_methods(cfg: Mapping) -> List[str]:
    """Methods that get FSIM/FSIMc (the main rows; the operator variants are treated like RSGAR / oracle)."""
    return ["Input", RSGAR_MAIN, RSGAR_ORACLE, "Uniform classical λ_med", "Uniform RSGAR-ops S≡0.5", LI_BROWN] \
        + [m["name"] for m in rq2_operator_methods(cfg)] + [YANG] \
        + [m["name"] for m in rq2_yang_operator_methods(cfg)]


def rq2_comparison_targets(cfg: Mapping) -> List[str]:
    """Methods RSGAR is compared against (paired tests, one Holm family); oracle rows are not targets."""
    return ["Uniform classical λ_low", "Uniform classical λ_med", "Uniform classical λ_high",
            "Uniform RSGAR-ops S≡0.25", "Uniform RSGAR-ops S≡0.5", "Uniform RSGAR-ops S≡0.75",
            "Uniform RSGAR-ops S≡1.0", LI_BROWN, "Input"] \
        + [m["name"] for m in rq2_operator_methods(cfg) if not m["oracle"]]


def rq2_extra_targets(cfg: Mapping) -> List[str]:
    """Comparison targets added with the frozen evaluation plan: the Yang 2019 baseline and the non-oracle
    row of the Yang high-severity operator (or the native row when the tuned pipeline is the Yang one)."""
    return [YANG] + [m["name"] for m in rq2_yang_operator_methods(cfg) if not m["oracle"]]


def rq2_all_targets(cfg: Mapping) -> List[str]:
    """:func:`rq2_comparison_targets` followed by :func:`rq2_extra_targets`."""
    return rq2_comparison_targets(cfg) + rq2_extra_targets(cfg)


def rq2_ablation_noops(cfg: Mapping) -> List[str]:
    """Ablation rows whose override changes nothing in ``cfg`` (the component is already switched off there,
    e.g. after the simplification step adopted a variant); such a row equals the main ``RSGAR`` row."""
    rc = copy.deepcopy(dict(cfg.get("restoration") or {}))
    rc.setdefault("high_operator", "native")
    return [name for name, over in RQ2_ABLATIONS.items() if deep_update(copy.deepcopy(rc), over) == rc]

# ==========================================================================
# Worker-side state
# ==========================================================================
_MODELS: Dict[str, object] = {}
_CAL = None


def _init_worker(cal_path: str):
    os.environ["RSGAR_FFT_WORKERS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    import cv2
    cv2.setNumThreads(1)
    import warnings
    warnings.filterwarnings("ignore")
    global _CAL
    from rsgar.severity.fusion import SeverityCalibration
    _CAL = SeverityCalibration.from_json(cal_path)


def _model(cfg: Mapping):
    from rsgar.pipeline import RSGAR
    key = hashlib.md5(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
    if key not in _MODELS:
        _MODELS[key] = RSGAR(cfg, _CAL)
    return _MODELS[key]


def _load(split_dir: str, idx: int):
    return SyntheticReflectionDataset(split_dir)[idx]


def severity_reference(sample: Dict, cfg: Optional[Mapping] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Reference severity maps ``(relative, absolute)`` of a sample under ``severity.target`` of ``cfg``.

    * ``legacy`` (default, also for ``cfg = None``): the stored oracle maps ``severity_rel`` /
      ``severity_abs`` of the generator, exactly as before;
    * ``pair``: :func:`rsgar.severity_target.pair_severity_target` of the sample's mixture and transmission
      for both (one map; PLCC / SROCC do not depend on a per-image scale).  It is computed once per sample
      and kept in the sample dict.

    The absolute map defines the severity strata (:func:`_region_masks`), is the reference of RMSE, AUROC,
    IoU and the clean-pixel false-positive rate, and is the map of the ``oracle S`` rows.
    """
    if severity_target_mode(cfg) == "pair":
        if "_pair_target" not in sample:
            sample["_pair_target"] = pair_severity_target(sample["mixture"], sample["transmission"])
        return sample["_pair_target"], sample["_pair_target"]
    return sample["severity_rel"], sample["severity_abs"]


def _region_masks(sample, cfg: Optional[Mapping] = None):
    """Low / medium / high strata of the reference severity map (:func:`severity_reference`)."""
    return M.regime_masks(severity_reference(sample, cfg)[1])


def _main_learner(estimator) -> str:
    """Learner behind the main pipeline's severity map: ``hgb`` / ``logistic`` for the supervised fusion,
    otherwise the name of the unsupervised fusion mode."""
    return estimator.resolve_fusion_model() if estimator.fusion_mode == "supervised" else estimator.fusion_mode


def _source(sample) -> str:
    """Transmission source photograph of a sample (the cluster label of the statistics)."""
    return str(sample["meta"].get("transmission_source", sample["id"]))


def masked_metrics(out, sample) -> Dict[str, float]:
    """Primary metrics of the frozen plan: PSNR and SSIM of ``out`` inside the reflection mask
    ``|mixture - transmission| > 5/255`` of the sample (NaN for an empty mask, e.g. a reflection-free image)."""
    t, i = sample["transmission"], sample["mixture"]
    return {PRIMARY_METRIC: M.masked_psnr(out, t, i), CO_PRIMARY_METRIC: M.masked_ssim(out, t, i)}


def mask_fraction(sample) -> float:
    """Share of the pixels of a sample inside its reflection mask."""
    return float(M.reflection_mask(sample["mixture"], sample["transmission"]).mean())


def _metric_row(out, sample, masks, with_fsim=True):
    t, i = sample["transmission"], sample["mixture"]
    row = masked_metrics(out, sample)                 # primary metrics first, then the earlier columns
    row.update(M.full_reference_metrics(out, t, i, with_fsim=with_fsim))
    row.update(M.regional_metrics(out, t, masks, i))
    return row


def _li_brown_once(model, img, overrides=(None,)):
    """Li & Brown output of ``img`` for the hybrid high-severity operator, computed once per image and handed
    to every ``restore`` call as ``li_brown_precomputed``; ``None`` when no call uses that operator."""
    return model.li_brown_output(img) if needs_li_brown(model.cfg, overrides) else None


def _rsgar_variant(model, sample, sev, over=None, oracle=False, const=None, lb=None):
    """``lb``: precomputed Li & Brown output of the mixture (ignored by the native high-severity operator)."""
    if const is not None:
        r = model.restore(sample["mixture"], severity=sev, severity_override=np.full(sev.S.shape, const, np.float32),
                          rcfg_override=over, li_brown_precomputed=lb)
    elif oracle:
        r = model.restore(sample["mixture"], severity=sev, severity_override=severity_reference(sample, model.cfg)[1],
                          rcfg_override=over, li_brown_precomputed=lb)
    else:
        r = model.restore(sample["mixture"], severity=sev, rcfg_override=over, li_brown_precomputed=lb)
    return r.restored


# ---------------------------------------------------------------- stage 0
def task_tune(args):
    """One calibration image under every restoration override of ``grid`` (rows: ``config`` = "input" or the
    index into ``grid``).  The severity map is estimated once and, when any override uses the Li & Brown
    high-severity operator, its layer separation is solved once and reused for all of them."""
    split, idx, cfg, grid = args
    s = _load(split, idx)
    model = _model(cfg)
    sev = model.estimate_severity(s["mixture"])
    masks = _region_masks(s, cfg)
    t = s["transmission"]
    lb = _li_brown_once(model, s["mixture"], grid)
    ident = {"image": s["id"], "source": _source(s)}
    # PSNR_masked is reported beside the rule's numbers (input-unchanged row included); the rule itself uses
    # PSNR and PSNR_low only
    rows = [{**ident, "config": "input", "PSNR": M.psnr(s["mixture"], t),
             **{f"PSNR_{k}": M.psnr(s["mixture"], t, m) for k, m in masks.items()},
             PRIMARY_METRIC: M.masked_psnr(s["mixture"], t, s["mixture"])}]
    for gi, over in enumerate(grid):
        out = _rsgar_variant(model, s, sev, over, lb=lb)
        rows.append({**ident, "config": gi, "PSNR": M.psnr(out, t),
                     **{f"PSNR_{k}": M.psnr(out, t, m) for k, m in masks.items()},
                     PRIMARY_METRIC: M.masked_psnr(out, t, s["mixture"])})
    return rows


def tuning_grid_table(grid: Sequence[Mapping], agg: Mapping, sel: Mapping) -> List[Dict]:
    """``grid`` entries of ``tuning.json``: the setting, its mean PSNRs and the per-fold statistics of the rule."""
    inp = agg["input"]
    table = []
    for gi, over in enumerate(grid):
        a, t = agg[gi], sel["table"][gi]
        table.append({"index": gi, **operating_point_override(over),
                      "PSNR": a["PSNR"], "PSNR_low": a["PSNR_low"], "PSNR_med": a["PSNR_med"],
                      "PSNR_high": a["PSNR_high"],
                      **{k: a[k] for k in TUNE_EXTRA_KEYS if k in a},       # masked PSNR, when the rows have it
                      "low_loss_vs_input": inp["PSNR_low"] - a["PSNR_low"],
                      "tail_share": t["tail_share"], "fold_PSNR": t["fold_PSNR"],
                      "fold_low_loss": t["fold_low_loss"], "fold_tail_share": t["fold_tail_share"],
                      "fold_n_low": t["fold_n_low"], "fold_n_tail": t["fold_n_tail"],
                      "worst_fold_low_loss": t["worst_fold_low_loss"],
                      "worst_fold_tail_share": t["worst_fold_tail_share"],
                      "admissible_mean_loss": t["admissible_mean_loss"], "admissible_tail": t["admissible_tail"],
                      "admissible": t["admissible"], "violation": t["violation"]})
    return table


def simplification_record(rows: Sequence[Mapping], n_folds: int = TUNE_FOLDS,
                          max_low_loss: float = TUNE_MAX_LOW_LOSS,
                          max_tail_share: float = DEFAULT_MAX_TAIL_SHARE, tol: float = TUNE_SIMPLIFY_TOL) -> Dict:
    """``simplification`` block of ``tuning.json`` from per-image calibration rows.

    ``rows`` are :func:`task_tune` rows whose ``config`` is ``"input"`` or a key of
    :data:`SIMPLIFY_VARIANTS`.  The decision is :func:`rsgar.tuning.select_simplest_variant` with the
    order :data:`SIMPLIFY_ORDER` and the full pipeline as reference; its record is returned with, per
    variant, a ``label``, the restoration ``override`` and the mean regional PSNRs added, plus
    ``chosen_label`` and ``adopted_override`` (the override written to ``tuned_config.yaml``).
    """
    tables = variant_tables_from_rows(rows)
    rec = select_simplest_variant(tables["variants"], SIMPLIFY_ORDER, SIMPLIFY_FULL, groups=tables["groups"],
                                  n_folds=n_folds, tol=tol, max_low_loss=max_low_loss,
                                  max_tail_share=max_tail_share)
    agg = aggregate(rows, "config", TUNE_PSNR_KEYS + TUNE_EXTRA_KEYS, count=TUNE_EXTRA_KEYS)
    for name, st in rec["variants"].items():
        st["label"] = SIMPLIFY_LABELS.get(name, name)
        st["override"] = variant_override(name)
        for k in TUNE_PSNR_KEYS[1:]:
            st[k] = agg[name].get(k, float("nan"))
        for k in TUNE_EXTRA_KEYS:
            if k in agg[name]:
                st[k] = agg[name][k]
    rec["chosen_stats"] = copy.deepcopy(rec["variants"][rec["chosen"]])
    rec["chosen_label"] = SIMPLIFY_LABELS.get(rec["chosen"], rec["chosen"])
    rec["adopted_override"] = variant_override(rec["chosen"])
    rec["input"] = agg["input"]
    return rec


def tune_stage(map_fn: Callable, split: str, idx: Sequence[int], cfg: Mapping,
               high_operators: Sequence[str] = TUNE_HIGH_OPERATORS) -> Tuple[Dict, Dict]:
    """Stage 0 on the calibration images ``idx`` of ``split``: ``(tuned config, tuning.json record)``.

    ``map_fn(task, tasks, desc)`` runs :func:`task_tune` (``Runner.map``, or a serial map for checks).

    1. Operating point: ``severity_floor`` × ``dcp_power`` × ``high_operator`` under the per-fold mean and
       tail rule (:func:`rsgar.tuning.select_operating_point`, limit ``tuning.max_tail_share`` of ``cfg``).
       ``high_operators`` are the operators searched (default: native, li_brown and yang, in this order,
       so ties go to the earlier one).
    2. Simplification at that operating point (:func:`simplification_record`).

    The tuned config is ``cfg`` with the chosen operating point (incl. ``restoration.high_operator``) and
    the adopted variant's settings.  The severity strata of the rule follow ``severity.target`` of ``cfg``
    (:func:`severity_reference`); the value is written to the record.
    """
    cfg = copy.deepcopy(dict(cfg))
    split = str(split)
    max_tail = tuning_max_tail_share(cfg)
    grid = operating_point_grid(TUNE_FLOORS, TUNE_POWERS, tuple(high_operators), TUNE_MEDIUM_MIXES)
    out = map_fn(task_tune, [(split, i, cfg, grid) for i in idx], "tune (calib)")
    rows = [r for o in out for r in o]
    agg = aggregate(rows, "config", TUNE_PSNR_KEYS + TUNE_EXTRA_KEYS, count=TUNE_EXTRA_KEYS)
    # worst-fold mean + tail rule over source-grouped folds (rsgar.tuning.select_operating_point)
    sel = select_operating_point(rows, len(grid), n_folds=TUNE_FOLDS, max_low_loss=TUNE_MAX_LOW_LOSS,
                                 max_tail_share=max_tail, candidates=grid)
    table = tuning_grid_table(grid, agg, sel)
    best = table[sel["selected"]]
    cfg_op = deep_update(copy.deepcopy(cfg), {"restoration": operating_point_override(best)})

    # data-driven simplification: same images, the chosen operating point, four variants
    names = list(SIMPLIFY_VARIANTS)
    out = map_fn(task_tune, [(split, i, cfg_op, [variant_override(n) for n in names]) for i in idx],
                 "simplify (calib)")
    vrows = [r if r["config"] == "input" else {**r, "config": names[r["config"]]} for o in out for r in o]
    simp = simplification_record(vrows, TUNE_FOLDS, TUNE_MAX_LOW_LOSS, max_tail, TUNE_SIMPLIFY_TOL)
    simp["operating_point"] = operating_point_override(best)
    full_psnr = simp["variants"][SIMPLIFY_FULL]["PSNR"]
    simp["reference_check"] = {"full_variant_PSNR": full_psnr, "operating_point_PSNR": best["PSNR"],
                               "abs_diff": abs(full_psnr - best["PSNR"])}     # same pipeline twice: ~0
    tuned = variant_config(cfg_op, simp["chosen"])
    rc = tuned["restoration"]
    record = {"rule": sel["rule"], "rule_id": sel["rule_id"], "max_low_loss_db": sel["max_low_loss_db"],
              "tail_loss_db": sel["tail_loss_db"], "max_tail_share": sel["max_tail_share"],
              "n_folds": sel["n_folds"], "folds": sel["folds"], "any_admissible": sel["any_admissible"],
              "fallback_used": sel["fallback_used"], "selection": sel["selection"],
              "search": {"severity_floor": list(TUNE_FLOORS), "dcp_power": list(TUNE_POWERS),
                         "high_operator": [str(o) for o in high_operators],
                         "li_brown_medium_mix": list(TUNE_MEDIUM_MIXES)},
              "input": agg["input"], "grid": table, "selected": best, "selected_index": sel["selected"],
              "selected_high_operator": best["high_operator"], "n_images": len(idx),
              "n_sources": len({r["source"] for r in rows}), "simplification": simp,
              "split": "calibration", "severity_target": severity_target_mode(cfg),
              "objective_metric": "PSNR", "reported_metrics": list(TUNE_PSNR_KEYS + TUNE_EXTRA_KEYS),
              "tuned_restoration": {"severity_floor": rc["severity_floor"], "dcp_power": rc["veil"]["dcp_power"],
                                    "high_operator": rc["high_operator"],
                                    "li_brown_medium_mix": rc.get("li_brown_medium_mix", 0.0),
                                    "track_mix": rc.get("track_mix"), "pyramid_levels": rc.get("pyramid_levels")}}
    return tuned, record


# ---------------------------------------------------------------- RQ1/RQ2
RQ2_CONST = (0.25, 0.5, 0.75, 1.0)
RQ2_FLOORS = (0.0, 0.1, 0.2, 0.3, 0.4)   # the tuned value itself is skipped (it is the main RSGAR entry)


def task_rq12(args):
    split, idx, cfg, with_fsim = args
    from rsgar.restoration.baseline_li_brown import li_brown_restore
    from rsgar.restoration.baseline_uniform import uniform_restore
    from rsgar.restoration.baseline_yang import yang_restore
    s = _load(split, idx)
    model = _model(cfg)
    t0 = time.perf_counter()
    sev = model.estimate_severity(s["mixture"])
    t_sev = time.perf_counter() - t0
    target = severity_target_mode(cfg)
    s_rel, s_abs = severity_reference(s, cfg)        # legacy: the stored oracle maps; pair: the pair-based target
    masks = _region_masks(s, cfg)
    sm = M.severity_metrics(sev.S, s_rel, s_abs)
    rng = np.random.default_rng(idx)
    pix = rng.choice(sev.S.size, 400, replace=False)
    pooled = np.stack([sev.S.ravel()[pix], s_rel.ravel()[pix], s_abs.ravel()[pix]], 1)

    # Li & Brown is solved once per image: it is the baseline row and, having the same `li_brown` settings as
    # the pipeline's high-severity operator, the precomputed branch of every hybrid restoration below.
    lcfg = dict(cfg.get("li_brown", {}))
    t3 = time.perf_counter()
    lb_out = li_brown_restore(s["mixture"], **lcfg)
    t_lb = time.perf_counter() - t3
    lb = lb_out if dict(model.cfg.get("li_brown") or {}) == lcfg else None      # None: the pipeline solves its own

    outs = {"Input": s["mixture"]}
    t1 = time.perf_counter()
    r_main = model.restore(s["mixture"], severity=sev, li_brown_precomputed=lb)
    t_rsgar = time.perf_counter() - t1 + t_sev
    if lb is not None and "li_brown" in r_main.timings:
        t_rsgar += t_lb                 # the hybrid used the layer separation: its solve is part of RSGAR's time
    outs[RSGAR_MAIN] = r_main.restored
    outs[RSGAR_ORACLE] = _rsgar_variant(model, s, sev, oracle=True, lb=lb)
    bcfg = {k: v for k, v in cfg["baseline"].items() if k != "sweep"}
    t_unif = None
    for lvl, lam in cfg["baseline"]["sweep"].items():
        t2 = time.perf_counter()
        outs[f"Uniform classical λ_{lvl}"] = uniform_restore(s["mixture"], **{**bcfg, "lam": lam})
        if lvl == "med":
            t_unif = time.perf_counter() - t2
    outs[LI_BROWN] = lb_out
    if lcfg.get("threshold", "magnitude") != "eq7":
        # transparency row: the gradient threshold exactly as printed in the paper (aggregate table only)
        outs[LI_BROWN_EQ7] = li_brown_restore(s["mixture"], **{**lcfg, "threshold": "eq7"})
    # Yang et al. 2019, standalone, with the fixed defaults of baseline_yang.py (h = 0.03, eps = 1e-6)
    t4 = time.perf_counter()
    outs[YANG] = yang_restore(s["mixture"])
    t_yang = time.perf_counter() - t4
    for c in RQ2_CONST:
        outs[f"Uniform RSGAR-ops S≡{c}"] = _rsgar_variant(model, s, sev, const=c, lb=lb)
    for f in RQ2_FLOORS:
        if abs(f - float(cfg["restoration"]["severity_floor"])) < 1e-9:
            continue
        outs[f"RSGAR floor={f}"] = _rsgar_variant(model, s, sev, over={"severity_floor": f}, lb=lb)
    # component ablations: each removes one component from the tuned pipeline (a component that the tuned
    # pipeline already has switched off gives a row equal to RSGAR; see rq2_ablation_noops)
    for name, over in RQ2_ABLATIONS.items():
        outs[name] = _rsgar_variant(model, s, sev, over=copy.deepcopy(over), lb=lb)
    # the high-severity operator that tuning did not select, at the tuned operating point
    # (Li & Brown / native rows, then the rows of the Yang high-severity operator)
    for spec in rq2_all_operator_methods(cfg):
        outs[spec["name"]] = _rsgar_variant(model, s, sev, over=dict(spec["over"]), oracle=spec["oracle"], lb=lb)
    main = set(rq2_fsim_methods(cfg))
    rows = []
    for name, out in outs.items():
        r = _metric_row(out, s, masks, with_fsim=with_fsim and name in main)
        r.update({"image": s["id"], "source": _source(s), "method": name})
        rows.append(r)
    meta = s["meta"]
    info = {"image": s["id"], "source": _source(s), **sm, "thickness_mm": meta["thickness_mm"],
            "glass": meta["glass_type"],
            "sigma_r_mean": meta["sigma_r_mean"], "strength": meta["strength"], "W_mean": meta["W_mean"],
            # mean of the reference severity map: the generator's value (legacy) or the pair target's mean
            "severity_abs_mean": meta["severity_abs_mean"] if target == "legacy" else float(s_abs.mean()),
            "mask_type": meta["mask_type"],
            "frac_high_gt": float(masks["high"].mean()), "frac_low_gt": float(masks["low"].mean()),
            "t_rsgar": t_rsgar, "t_uniform": t_unif, "t_li_brown": t_lb, "t_yang": t_yang,
            "fusion_model": _main_learner(model.estimator),
            "mask_frac": mask_fraction(s), "severity_target": target}
    return rows, info, pooled


# ---------------------------------------------------------------- RQ3
def rq3_configs(hgb_available: bool = False) -> List[Dict]:
    """RQ3 configurations.

    Every supervised configuration is pinned to the L1-logistic learner
    (``fusion_model: logistic``) so that the subset ablation compares feature
    sets with one learner, whatever the main pipeline's ``fusion_model`` is.
    ``All 5, gradient boosting`` is added only when the calibration holds a
    gradient-boosted model for the full gated feature set.
    """
    cfgs = []
    for sub in all_family_subsets():
        cfgs.append({"name": " + ".join(FAMILY_LABELS[f] for f in sub), "families": sub, "mode": "supervised",
                     "use_gate": True, "use_guided": True, "k": len(sub)})
    allf = tuple(FAMILY_NAMES)
    cfgs[-1]["name"] = RQ3_FULL
    cfgs += [
        {"name": "All 5, no gate, no GF", "families": allf, "mode": "supervised", "use_gate": False, "use_guided": False, "k": 5},
        {"name": "All 5, no gate", "families": allf, "mode": "supervised", "use_gate": False, "use_guided": True, "k": 5},
        {"name": "All 5, no GF", "families": allf, "mode": "supervised", "use_gate": True, "use_guided": False, "k": 5},
        {"name": "All 5, entropy fusion (unsup.)", "families": allf, "mode": "entropy", "use_gate": True, "use_guided": True, "k": 5},
    ]
    for c in cfgs:
        c["fusion_model"] = "logistic" if c["mode"] == "supervised" else None
    if hgb_available:
        cfgs.append({"name": RQ3_HGB, "families": allf, "mode": "supervised", "use_gate": True, "use_guided": True,
                     "k": 5, "fusion_model": "hgb"})
    for f in FAMILY_NAMES:
        cfgs.append({"name": f"{FAMILY_LABELS[f]} only (unsup. map)", "families": (f,), "mode": f"individual:{f}",
                     "use_gate": True, "use_guided": True, "k": 1, "fusion_model": None})
    return cfgs


def task_rq3(args):
    split, idx, cfg, configs = args
    s = _load(split, idx)
    model = _model(cfg)
    sev = model.estimate_severity(s["mixture"])
    masks = _region_masks(s, cfg)
    s_rel, s_abs = severity_reference(s, cfg)
    t = s["transmission"]
    lb = _li_brown_once(model, s["mixture"])       # hybrid pipeline: one layer separation for all configurations

    def quality(out):
        return {**masked_metrics(out, s), "PSNR": M.psnr(out, t), "SSIM": M.ssim(out, t), "EPI": M.epi(out, t),
                "PSNR_low": M.psnr(out, t, masks["low"]), "PSNR_high": M.psnr(out, t, masks["high"]),
                "EPI_low": M.epi(out, t, masks["low"])}

    rows = []
    for c in configs:
        S, S_raw, doms, w = model.estimator.fuse(sev.features, sev.gate, sev.pp, mode=c["mode"],
                                                 families=c["families"], use_gate=c["use_gate"],
                                                 use_guided=c["use_guided"], fusion_model=c.get("fusion_model"))
        sm = M.severity_metrics(S, s_rel, s_abs)
        sev_c = dataclasses.replace(sev, S=S)
        out = model.restore(s["mixture"], severity=sev_c, li_brown_precomputed=lb).restored
        rows.append({"image": s["id"], "source": _source(s), "config": c["name"], "k": c["k"], **sm,
                     **quality(out)})
    # input-unchanged row: the mixture scored by the same code as every configuration (no severity metrics)
    rows.append({"image": s["id"], "source": _source(s), "config": RQ3_INPUT, "k": 0, **quality(s["mixture"])})
    return rows


# ---------------------------------------------------------------- RQ4
def task_rq4(args):
    split, idx, cfg = args
    from rsgar.restoration.baseline_uniform import uniform_restore
    s = _load(split, idx)
    model = _model(cfg)
    sev = model.estimate_severity(s["mixture"])
    masks = _region_masks(s, cfg)
    sm = M.severity_metrics(sev.S, *severity_reference(s, cfg))
    bcfg = {k: v for k, v in cfg["baseline"].items() if k != "sweep"}
    lb = _li_brown_once(model, s["mixture"])       # hybrid pipeline: one layer separation for the three rows
    outs = {"Input": s["mixture"], "RSGAR": _rsgar_variant(model, s, sev, lb=lb),
            "RSGAR (oracle S)": _rsgar_variant(model, s, sev, oracle=True, lb=lb),
            "Uniform (classical)": uniform_restore(s["mixture"], **{**bcfg, "lam": cfg["baseline"]["sweep"]["med"]}),
            "Uniform (RSGAR ops, const. S)": _rsgar_variant(model, s, sev, const=0.5, lb=lb)}
    rows = []
    for name, out in outs.items():
        r = _metric_row(out, s, masks, with_fsim=False)
        r.update({"image": s["id"], "source": _source(s), "method": name, **{f"sev_{k}": v for k, v in sm.items()}})
        rows.append(r)
    return rows


# ---------------------------------------------------------------- identity
def task_clean(args):
    """One reflection-free image (split ``clean`` or ``test_negatives``): output against the *input*.

    Every pixel of such an image is a clean pixel, so any estimated severity is a false positive:
    ``S_fp_rate`` is the share of pixels whose estimate exceeds ``metrics.CLEAN_FP_THR`` (the threshold of
    the clean-pixel false-positive rate of RQ1) and ``S_high_rate`` the share that reaches the High regime
    (``regimes.tau2``).  ``input_*`` is the input-unchanged row (the input scored against itself by the same
    code: PSNR at the 100 dB cap).  A hard negative also gets its kind, the scores against the noise-free
    rendering (``*_psnr_T``) and the false-positive rate inside / outside the degraded area
    (``degradation`` map > 0.1; NaN when a side has fewer than 16 pixels).
    """
    split, idx, cfg = args
    from rsgar.restoration.baseline_uniform import uniform_restore
    s = _load(split, idx)
    model = _model(cfg)
    i = s["mixture"]
    r = model.restore(i)
    r0 = model.restore(i, severity=r.severity, severity_override=np.zeros(i.shape[:2], np.float32))
    bcfg = {k: v for k, v in cfg["baseline"].items() if k != "sweep"}
    u = uniform_restore(i, **{**bcfg, "lam": cfg["baseline"]["sweep"]["med"]})
    S = r.severity.S
    tau2 = float(((cfg.get("severity") or {}).get("regimes") or {}).get("tau2", 0.60))
    row = {"image": s["id"], "source": _source(s),
           "rsgar_psnr": M.psnr(r.restored, i), "rsgar_epi": M.epi(r.restored, i), "rsgar_ssim": M.ssim(r.restored, i),
           "s0_psnr": M.psnr(r0.restored, i), "s0_epi": M.epi(r0.restored, i),
           "uniform_psnr": M.psnr(u, i), "uniform_epi": M.epi(u, i), "uniform_ssim": M.ssim(u, i),
           "S_mean": float(S.mean()), "S_p99": float(np.percentile(S, 99)),
           "frac_processed": float((r.regimes.w_low < 0.999).mean()),
           "input_psnr": M.psnr(i, i), "input_epi": M.epi(i, i), "input_ssim": M.ssim(i, i),
           "S_fp_rate": float((S > M.CLEAN_FP_THR).mean()), "S_high_rate": float((S >= tau2).mean())}
    meta = s["meta"]
    if meta.get("negative_kind"):
        t = s["transmission"]
        row.update({"negative_kind": str(meta["negative_kind"]),
                    "lighting": str((meta.get("scenario") or {}).get("lighting", "")),
                    "input_psnr_T": M.psnr(i, t), "rsgar_psnr_T": M.psnr(r.restored, t),
                    "uniform_psnr_T": M.psnr(u, t)})
        deg = s.get("degradation")
        if deg is not None:
            inside = deg > 0.1
            fp = S > M.CLEAN_FP_THR
            row["degraded_frac"] = float(inside.mean())
            row["S_fp_rate_degraded"] = float(fp[inside].mean()) if inside.sum() >= 16 else float("nan")
            row["S_fp_rate_rest"] = float(fp[~inside].mean()) if (~inside).sum() >= 16 else float("nan")
    return row


# ==========================================================================
# Driver helpers
# ==========================================================================
def write_csv(path: Path, rows: Sequence[Mapping]):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def nanmean(v):
    v = np.asarray([x for x in v if x is not None], float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def nanstd(v):
    v = np.asarray([x for x in v if x is not None], float)
    v = v[np.isfinite(v)]
    return float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def n_finite(v) -> int:
    v = np.asarray([np.nan if x is None else x for x in v], float)
    return int(np.isfinite(v).sum())


def aggregate(rows: Sequence[Mapping], key: str, metrics: Sequence[str],
              count: Sequence[str] = ()) -> Dict[str, Dict[str, float]]:
    """Mean and std of ``metrics`` per value of ``key`` (non-finite values are left out of both).

    ``count``: metrics for which ``<metric>_n``, the number of finite values, is stored too – the masked
    metrics are NaN for an image with an empty reflection mask, and the plan prints the number of images
    with a mask beside every masked mean."""
    groups: Dict[str, List[Mapping]] = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    out = {}
    for g, rs in groups.items():
        out[g] = {"n": len(rs)}
        for m in metrics:
            if m in rs[0]:
                vals = [r.get(m) for r in rs]
                out[g][m] = nanmean(vals)
                out[g][m + "_std"] = nanstd(vals)
                if m in count:
                    out[g][m + "_n"] = n_finite(vals)
    return out


def pivot(rows, method, metric, key="method"):
    d = {r["image"]: r.get(metric) for r in rows if r[key] == method}
    return d


def paired(rows, a, b, metric, higher=True, key="method"):
    """Paired comparison of ``a`` vs ``b``; images are clustered by their ``source`` column when present."""
    da, db = pivot(rows, a, metric, key), pivot(rows, b, metric, key)
    ids = sorted(set(da) & set(db))
    src = {r["image"]: r.get("source") for r in rows if r[key] == a}
    clusters = [src.get(i) for i in ids]
    if not ids or any(c in (None, "") for c in clusters):
        clusters = None
    return paired_comparison([da[i] for i in ids], [db[i] for i in ids], higher_is_better=higher,
                             clusters=clusters)


def holm_all(comps: Sequence[Dict]) -> None:
    """Holm-correct the image-level and the cluster-level Wilcoxon p-values of a family of comparisons."""
    for c, p in zip(comps, holm_bonferroni([c["p_wilcoxon"] for c in comps])):
        c["p_holm"] = p
    if all("p_cluster" in c for c in comps):
        for c, p in zip(comps, holm_bonferroni([c["p_cluster"] for c in comps])):
            c["p_cluster_holm"] = p


# ==========================================================================
# Primary inference of the frozen plan: exact sign-flip test, TOST, Holm families
# ==========================================================================
def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def paired_diffs(rows: Sequence[Mapping], a: str, b: str, metric: str,
                 key: str = "method") -> Tuple[np.ndarray, List[str], str]:
    """Per-image differences ``a - b`` of ``metric`` with the cluster label of every image.

    Returns ``(d, clusters, cluster_key)``.  An image whose value is missing or not finite for either
    method is dropped (plan, section 5.1).  ``clusters`` is the ``source`` column (the transmission source
    photograph, ``cluster_key = "source"``); rows without it fall back to one cluster per image
    (``cluster_key = "image"``), which is stated wherever the test is reported.
    """
    da, db = pivot(rows, a, metric, key), pivot(rows, b, metric, key)
    ids = sorted(set(da) & set(db))
    src = {r["image"]: r.get("source") for r in rows if r[key] == a}
    lab = [src.get(i) for i in ids]
    by_source = bool(ids) and not any(c in (None, "") for c in lab)
    if not by_source:
        lab = list(ids)
    d = np.asarray([_num(da[i]) - _num(db[i]) for i in ids], dtype=np.float64)
    ok = np.isfinite(d)
    return d[ok], [str(c) for c, k in zip(lab, ok) if k], ("source" if by_source else "image")


def exact_test(d: Sequence[float], clusters: Sequence, higher: bool = True, cluster_key: str = "source") -> Dict:
    """Primary test of one comparison from its paired differences ``d = a - b`` (finite values only).

    * ``p_exact`` – two-sided :func:`cluster_sign_flip_test` on the per-cluster means (all sign patterns for
      at most 20 clusters, else 100 000 Monte Carlo patterns, seed 0); ``exact`` says which; ``p_greater`` /
      ``p_less`` are its one-sided values;
    * ``mean_diff_cluster`` – the test statistic, the mean of the per-cluster means; ``mean_diff`` – the
      mean over images, the quantity whose 95 % cluster-bootstrap interval is ``ci_cluster`` (5000
      resamples of clusters, seed 0);
    * ``win_rate_cluster`` – share of clusters whose mean favours ``a`` (``higher`` = a larger metric is
      better); ``n`` images, ``n_clusters`` clusters.
    """
    d = np.asarray(d, dtype=np.float64)
    nan = float("nan")
    t = cluster_sign_flip_test(d, clusters, n_monte_carlo=SIGN_FLIP_MC, seed=0)
    out = {"n": int(d.size), "n_clusters": int(t["n_clusters"]), "cluster_key": cluster_key,
           "higher_is_better": bool(higher), "mean_diff": float(d.mean()) if d.size else nan,
           "mean_diff_cluster": t["statistic"], "win_rate_cluster": nan, "ci_cluster": [nan, nan],
           "p_exact": t["p_value"], "p_greater": t["p_greater"], "p_less": t["p_less"], "exact": bool(t["exact"]),
           "n_permutations": int(t["n_permutations"])}
    if d.size:
        _, means, _ = cluster_means(d, clusters)
        out["win_rate_cluster"] = float(np.mean((means if higher else -means) > 0))
        out["ci_cluster"] = list(cluster_bootstrap_ci(d, clusters, n_boot=BOOT_CI, seed=0))
    return out


def exact_comparison(rows: Sequence[Mapping], a: str, b: str, metric: str, higher: bool = True,
                     key: str = "method", **extra) -> Dict:
    """:func:`exact_test` of ``a`` against ``b`` on ``metric`` (``extra`` is copied into the record)."""
    d, cl, ck = paired_diffs(rows, a, b, metric, key)
    return {"a": a, "b": b, "metric": metric, **extra, **exact_test(d, cl, higher, ck)}


def contrast_comparison(rows: Sequence[Mapping], a: str, b: str, metric_pos: str, metric_neg: str,
                        key: str = "method") -> Dict:
    """Method-by-regime interaction: per image ``(a - b on metric_pos) - (a - b on metric_neg)``, tested with
    :func:`exact_test` (images where any of the four values is missing are dropped)."""
    name = f"{metric_pos} - {metric_neg}"
    piv = {(m, k): pivot(rows, m, k, key) for m in (a, b) for k in (metric_pos, metric_neg)}
    ids = sorted(set.intersection(*(set(v) for v in piv.values()))) if piv else []
    src = {r["image"]: r.get("source") for r in rows if r[key] == a}
    lab = [src.get(i) for i in ids]
    by_source = bool(ids) and not any(c in (None, "") for c in lab)
    if not by_source:
        lab = list(ids)
    d = np.asarray([(_num(piv[(a, metric_pos)][i]) - _num(piv[(b, metric_pos)][i]))
                    - (_num(piv[(a, metric_neg)][i]) - _num(piv[(b, metric_neg)][i])) for i in ids], dtype=np.float64)
    ok = np.isfinite(d)
    return {"a": a, "b": b, "metric": name, "contrast": [metric_pos, metric_neg],
            **exact_test(d[ok], [str(c) for c, k in zip(lab, ok) if k], True, "source" if by_source else "image")}


def holm_family(fid: str, comps: Sequence[Dict], planned_size=None, dropped: Sequence[Mapping] = (),
                p_key: str = "p_exact", test: Optional[str] = None, note: Optional[str] = None) -> Dict:
    """One family of ``docs/EVALUATION_PLAN.md`` section 6 with its Holm correction.

    ``comps`` are the comparison records of the family.  A record without data (``n == 0``, e.g. a metric
    that the run did not compute) or without a finite p-value cannot be tested: it is moved to ``dropped``
    with the reason and does not count towards the family size.  The remaining p-values (``p_key``) are
    Holm-corrected together; every record gets ``p_holm`` and ``significant`` (``p_holm < 0.05``).  Records
    of other families are never part of the correction.

    Returns ``id``, ``question``, ``status`` (confirmatory / secondary / exploratory), ``test``,
    ``correction``, ``alpha``, ``planned_size`` (the size in the plan; ``None`` = "all of them"), ``size``
    (tests actually corrected together), ``n_significant``, ``dropped`` and ``comparisons``.
    """
    dropped = [dict(d) for d in dropped]
    tested = []
    for c in comps:
        p = c.get(p_key)
        if c.get("n", 1) == 0 or p is None or not np.isfinite(p):
            why = ("no paired data: the metric was not computed in this run or is undefined for every image"
                   if c.get("n", 1) == 0 else "no finite p-value: too few observations for the test")
            dropped.append({k: c[k] for k in ("a", "b", "metric", "condition", "factor", "quantity") if k in c}
                           | {"reason": why})
        else:
            tested.append(c)
    for c, ph in zip(tested, holm_bonferroni([c[p_key] for c in tested])):
        c["p_holm"] = float(ph)
        c["significant"] = bool(ph < ALPHA)
    rec = {"id": fid, "question": FAMILY_QUESTION.get(fid, ""), "status": FAMILY_STATUS.get(fid, ""),
           "test": test or ("exact sign-flip test on per-source mean differences (cluster_sign_flip_test, "
                            "two-sided)"),
           "correction": "Holm step-down within this family only", "alpha": ALPHA,
           "planned_size": planned_size, "size": len(tested),
           "n_significant": sum(1 for c in tested if c["significant"]), "dropped": dropped,
           "comparisons": tested}
    if note:
        rec["note"] = note
    return rec


def _exact_family(fid: str, rows: Sequence[Mapping], specs: Sequence[Tuple], key: str = "method",
                  planned_size=None, note: Optional[str] = None, extra: Optional[Callable] = None) -> Dict:
    """Family of sign-flip tests from ``specs`` = ``[(a, b, metric, higher_is_better), ...]``.

    A spec whose ``a`` or ``b`` has no row in this run is dropped before the correction (plan, section 6:
    "a comparator that is not part of a run is removed from its family")."""
    present = {r[key] for r in rows}
    comps, dropped, gone = [], [], []
    for a, b, metric, higher in specs:
        missing = [m for m in (a, b) if m not in present]
        if missing:
            if (a, b) not in gone:
                gone.append((a, b))
                dropped.append({"a": a, "b": b, "reason": f"not part of this run: {', '.join(missing)}"})
            continue
        comps.append(exact_comparison(rows, a, b, metric, higher, key, **(extra(a, b, metric) if extra else {})))
    return holm_family(fid, comps, planned_size, dropped, note=note)


def tost_verdict(t: Mapping, lower: str = "p_lower", upper: str = "p_upper", alpha: float = ALPHA) -> str:
    """Decision of plan section 5.3 for one metric (a higher value is better).

    * ``equivalent`` – both one-sided tests reject: the difference lies inside ``(-margin, +margin)``;
    * ``non_inferior_and_better`` – the lower test rejects (not worse than ``-margin``), the upper one does
      not, and the mean difference exceeds ``+margin``: better than the reference by more than the margin;
    * ``not_shown`` – every other case (the claim is not made)."""
    lo, hi, mean, margin = (_num(t.get(lower)), _num(t.get(upper)), _num(t.get("mean_diff")),
                            _num(t.get("margin")))
    lo_ok, hi_ok = np.isfinite(lo) and lo < alpha, np.isfinite(hi) and hi < alpha
    if lo_ok and hi_ok:
        return "equivalent"
    if lo_ok and not hi_ok and np.isfinite(mean) and mean > margin:
        return "non_inferior_and_better"
    return "not_shown"


def tost_comparison(rows: Sequence[Mapping], a: str, b: str, metric: str, margin: float,
                    key: str = "method") -> Dict:
    """TOST of ``a`` against ``b`` on ``metric`` with margin ``+/- margin`` (:func:`tost_equivalence`, sources
    resampled, statistic ``cluster_mean``), with the verdict of the bootstrap and of the t-based sensitivity
    check (``verdict`` / ``verdict_t``; ``verdicts_agree``)."""
    d, cl, ck = paired_diffs(rows, a, b, metric, key)
    t = tost_equivalence(d, cl, float(margin), alpha=ALPHA, n_boot=TOST_BOOT, seed=0, statistic="cluster_mean")
    rec = {"a": a, "b": b, "metric": metric, "cluster_key": ck, **t}
    rec["verdict"] = tost_verdict(t)
    rec["verdict_t"] = tost_verdict(t, "p_lower_t", "p_upper_t")
    rec["verdicts_agree"] = rec["verdict"] == rec["verdict_t"]
    return rec


NO_HARM_OK = ("equivalent", "non_inferior_and_better")


def no_harm_family(rows: Sequence[Mapping], method: str = RSGAR_MAIN, reference: str = INPUT,
                   others: Sequence[str] = (), key: str = "method") -> Dict:
    """Family E: "does no harm in clean regions" (oracle low-severity stratum), ``method`` against the input.

    The claim needs the TOST verdict ``equivalent`` or ``non_inferior_and_better`` on ``PSNR_low`` (margin
    0.5 dB) **and** on ``SSIM_low`` (margin 0.01); the two conditions form an intersection, so no
    multiplicity correction is applied.  ``claim_supported`` uses the cluster bootstrap, ``claim_supported_t``
    the t-based sensitivity check.  ``descriptive`` holds the same two tests for ``others`` (baselines of
    the table); they are not part of the family and support no claim of this project.
    """
    present = {r[key] for r in rows}
    comps = ([tost_comparison(rows, method, reference, m, margin, key) for m, margin in TOST_MARGINS.items()]
             if {method, reference} <= present else [])
    usable = bool(comps) and all(c["n_clusters"] >= 2 for c in comps)
    rec = {"id": "E", "question": FAMILY_QUESTION["E"], "status": FAMILY_STATUS["E"],
           "test": "two one-sided tests (tost_equivalence, cluster bootstrap over sources, statistic cluster_mean)",
           "correction": "none: the claim needs both conditions (intersection)", "alpha": ALPHA,
           "margins": dict(TOST_MARGINS), "planned_size": len(TOST_MARGINS), "size": len(comps),
           "comparisons": comps,
           "claim_supported": bool(usable and all(c["verdict"] in NO_HARM_OK for c in comps)),
           "claim_supported_t": bool(usable and all(c["verdict_t"] in NO_HARM_OK for c in comps)),
           "dropped": [] if comps else [{"a": method, "b": reference, "reason": "not part of this run"}],
           "descriptive": [tost_comparison(rows, o, reference, m, margin, key) for o in others
                           if o in present and reference in present for m, margin in TOST_MARGINS.items()]}
    if comps and not usable:
        rec["note"] = "fewer than two sources: the TOST cannot be computed and the claim is not made"
    return rec


def rq2_families(rows: Sequence[Mapping], cfg: Mapping) -> Dict[str, Dict]:
    """Families A–E of the frozen plan on the per-image RQ2 rows (see ``docs/EVALUATION_PLAN.md``, section 6).

    * **A** – ``RSGAR`` vs Input, constant S = 0.5, Li & Brown 2014, Yang 2019, uniform classical λ_med on
      masked PSNR (5, confirmatory);
    * **B** – the same comparators on masked SSIM, global PSNR and global SSIM (15, secondary);
    * **C** – ``RSGAR`` vs constant S = 0.5 on ``PSNR_high``, on ``PSNR_low`` and on the per-image contrast
      of the two differences (3, confirmatory);
    * **D** – every other comparison target and the component ablations on :data:`FAMILY_D_METRICS` (one
      exploratory family).  An ablation row that equals ``RSGAR`` because the tuned pipeline already has
      the component switched off stays in the family (``noop: true``; its p-value is 1);
    * **E** – :func:`no_harm_family` (TOST, no correction).

    Oracle rows are in no family.
    """
    a_specs = [(RSGAR_MAIN, b, PRIMARY_METRIC, True) for b in FAMILY_A_TARGETS]
    b_specs = [(RSGAR_MAIN, b, m, True) for b in FAMILY_A_TARGETS for m in FAMILY_B_METRICS]
    fam = {"A": _exact_family("A", rows, a_specs, planned_size=len(a_specs)),
           "B": _exact_family("B", rows, b_specs, planned_size=len(b_specs))}
    present = {r["method"] for r in rows}
    if {RSGAR_MAIN, CONST_05} <= present:
        c_comps = [exact_comparison(rows, RSGAR_MAIN, CONST_05, "PSNR_high", True),
                   exact_comparison(rows, RSGAR_MAIN, CONST_05, "PSNR_low", True),
                   contrast_comparison(rows, RSGAR_MAIN, CONST_05, "PSNR_high", "PSNR_low")]
        fam["C"] = holm_family("C", c_comps, 3)
    else:
        fam["C"] = holm_family("C", [], 3, [{"a": RSGAR_MAIN, "b": CONST_05, "reason": "not part of this run"}])
    noops = set(rq2_ablation_noops(cfg))
    d_targets = [t for t in rq2_all_targets(cfg) if t not in FAMILY_A_TARGETS] + list(RQ2_ABLATIONS)
    d_specs = [(RSGAR_MAIN, b, m, hib) for b in d_targets for m, hib in FAMILY_D_METRICS]
    fam["D"] = _exact_family("D", rows, d_specs, planned_size=None,
                             extra=lambda a, b, m: ({"noop": True} if b in noops else {}),
                             note="exploratory; ablation rows that equal RSGAR by construction are marked noop")
    fam["E"] = no_harm_family(rows, RSGAR_MAIN, INPUT, others=[CONST_05, UNIF_MED, LI_BROWN, YANG])
    return fam


def rq3_families(rows: Sequence[Mapping], best_single: Optional[str], hgb: bool) -> Dict[str, Dict]:
    """Families F and G on the per-image RQ3 rows (``config`` column).

    * **F** – the full logistic model vs ``All 5, no gate``, ``All 5, no GF``, ``All 5, no gate, no GF``,
      ``All 5, entropy fusion (unsup.)`` and the best single-family map (``best_single``), each on PLCC and
      on masked PSNR (10, confirmatory);
    * **G** – ``All 5, gradient boosting`` vs the full logistic model on :data:`FAMILY_G_METRICS`
      (7, secondary); dropped as a whole when the calibration holds no gradient-boosted model.
    """
    others = ["All 5, no gate", "All 5, no GF", "All 5, no gate, no GF", "All 5, entropy fusion (unsup.)"]
    if best_single:
        others.append(best_single)
    f_specs = [(RQ3_FULL, b, m, True) for b in others for m in ("PLCC", PRIMARY_METRIC)]
    fam = {"F": _exact_family("F", rows, f_specs, key="config", planned_size=10)}
    fam["F"]["best_single_family"] = best_single
    g_specs = [(RQ3_HGB, RQ3_FULL, m, hib) for m, hib in FAMILY_G_METRICS]
    if hgb:
        fam["G"] = _exact_family("G", rows, g_specs, key="config", planned_size=len(g_specs))
    else:
        fam["G"] = holm_family("G", [], len(g_specs),
                               [{"a": RQ3_HGB, "b": RQ3_FULL,
                                 "reason": "not part of this run: the calibration holds no gradient-boosted model"}])
    return fam


RQ4_AGG_METRICS = MASKED_METRICS + ["PSNR", "SSIM", "EPI", "GMSD", "RSR", "PSNR_low", "PSNR_high", "EPI_low",
                                    "sev_PLCC", "sev_AUROC_high", "sev_mIoU"]
RQ4_FACTORS = ("glass", "lighting", "reflection", "texture")


def rq4_summary(rows: Sequence[Mapping], conds: Sequence[str]) -> Dict:
    """``rq4_summary.json`` from the per-image RQ4 rows (columns ``condition``, ``method``, ``image``, ``source``).

    Per condition: per-method means (masked metrics first, input row included) and the image-level paired
    comparisons of earlier versions, extended by the masked metrics (secondary).  Per factor: the
    Mann-Whitney contrasts of earlier versions plus the one on the masked-PSNR gain over the input.
    ``families``: **H** – in every condition ``RSGAR`` vs Input, uniform classical and constant S on masked
    PSNR with the exact sign-flip test over the source photographs of the condition (24 with 8 conditions,
    confirmatory); **I** – the Mann-Whitney p-values of the factor contrasts on the masked-PSNR gain and on
    PLCC (8 with 4 factors; secondary, unpaired, image level).
    """
    summary = {"conditions": {}, "factors": {}, "primary_metrics": list(MASKED_METRICS), "input_row": INPUT}
    h_comps, h_dropped = [], []
    for c in conds:
        rs = [r for r in rows if r["condition"] == c]
        summary["conditions"][c] = {
            "aggregate": aggregate(rs, "method", RQ4_AGG_METRICS, count=MASKED_METRICS),
            "n_images": len({r["image"] for r in rs}),
            "n_sources": len({r.get("source") for r in rs if r.get("source") not in (None, "")}),
            "RSGAR_vs_uniform": {m: paired(rs, "RSGAR", "Uniform (classical)", m, m != "GMSD")
                                 for m in MASKED_METRICS + ["PSNR", "SSIM", "EPI", "PSNR_low", "PSNR_high"]},
            "RSGAR_vs_const": {m: paired(rs, "RSGAR", "Uniform (RSGAR ops, const. S)", m, True)
                               for m in MASKED_METRICS + ["PSNR", "SSIM", "EPI", "PSNR_low", "PSNR_high"]},
            "RSGAR_vs_input": {m: paired(rs, "RSGAR", "Input", m, True)
                               for m in MASKED_METRICS + ["PSNR", "SSIM", "EPI"]},
        }
        present = {r["method"] for r in rs}
        for label, b in RQ4_COMPARATORS:
            if {"RSGAR", b} <= present:
                h_comps.append(exact_comparison(rs, "RSGAR", b, PRIMARY_METRIC, True, condition=c, comparison=label))
            else:
                h_dropped.append({"a": "RSGAR", "b": b, "condition": c, "reason": "not part of this run"})
    i_comps = []
    for factor in RQ4_FACTORS:
        lv = [c for c in conds if c.startswith(factor + "_")]
        if len(lv) != 2:
            continue

        def gain(cond, metric="PSNR"):
            rs = [r for r in rows if r["condition"] == cond]
            a, b = pivot(rs, "RSGAR", metric), pivot(rs, "Input", metric)
            return [_num(a[k]) - _num(b[k]) for k in a if k in b]

        def plcc(cond):
            return [r["sev_PLCC"] for r in rows if r["condition"] == cond and r["method"] == "RSGAR"]

        mg = {l: gain(l, PRIMARY_METRIC) for l in lv}
        summary["factors"][factor] = {"levels": lv, "gain_MWU": mann_whitney(gain(lv[0]), gain(lv[1])),
                                      "plcc_MWU": mann_whitney(plcc(lv[0]), plcc(lv[1])),
                                      "masked_gain_MWU": mann_whitney(mg[lv[0]], mg[lv[1]]),
                                      "mean_gain": {l: nanmean(gain(l)) for l in lv},
                                      "mean_masked_gain": {l: nanmean(mg[l]) for l in lv},
                                      "n_masked": {l: n_finite(mg[l]) for l in lv},
                                      "mean_plcc": {l: nanmean(plcc(l)) for l in lv}}
        f = summary["factors"][factor]
        i_comps += [{"factor": factor, "quantity": "masked PSNR gain over the input", "levels": lv,
                     "means": f["mean_masked_gain"], "U": f["masked_gain_MWU"]["U"], "p": f["masked_gain_MWU"]["p"]},
                    {"factor": factor, "quantity": "PLCC", "levels": lv, "means": f["mean_plcc"],
                     "U": f["plcc_MWU"]["U"], "p": f["plcc_MWU"]["p"]}]
    summary["families"] = {
        "H": holm_family("H", h_comps, 3 * len(conds), h_dropped),
        "I": holm_family("I", i_comps, 2 * len(RQ4_FACTORS), p_key="p",
                         test="Mann-Whitney U between the two levels of a factor (unpaired, image level)")}
    return summary


def stat_block(rows: Sequence[Mapping], keys: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """``{key: {mean, min, median}}`` over ``rows`` for the keys that have at least one finite value."""
    out = {}
    for k in keys:
        v = np.asarray([_num(r.get(k)) for r in rows], dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size:
            out[k] = {"mean": float(v.mean()), "min": float(v.min()), "median": float(np.median(v))}
    return out


CLEAN_KEYS = ("rsgar_psnr", "rsgar_epi", "s0_psnr", "s0_epi", "uniform_psnr", "uniform_epi", "S_mean", "S_p99",
              "frac_processed")
CLEAN_EXTRA_KEYS = ("input_psnr", "input_epi", "S_fp_rate", "S_high_rate")
NEGATIVE_KEYS = ("input_psnr_T", "rsgar_psnr_T", "uniform_psnr_T", "degraded_frac", "S_fp_rate_degraded",
                 "S_fp_rate_rest")


def identity_summary(out: Sequence[Mapping]) -> Dict:
    """Summary of :func:`task_clean` rows (``identity_summary.json`` for the ``clean`` split; the same block,
    with ``by_kind``, for ``test_negatives``).  The keys of earlier versions are unchanged."""
    summ = stat_block(out, CLEAN_KEYS + CLEAN_EXTRA_KEYS + NEGATIVE_KEYS)
    summ["frac_rsgar_psnr_gt42"] = float(np.mean([o["rsgar_psnr"] > 42 for o in out]))
    summ["frac_rsgar_epi_gt098"] = float(np.mean([o["rsgar_epi"] > 0.98 for o in out]))
    summ["frac_uniform_psnr_gt42"] = float(np.mean([o["uniform_psnr"] > 42 for o in out]))
    summ["n"] = len(out)
    summ["n_sources"] = len({o.get("source") for o in out})
    kinds = sorted({str(o["negative_kind"]) for o in out if o.get("negative_kind")})
    if kinds:
        summ["by_kind"] = {}
        for kind in kinds:
            rs = [o for o in out if o.get("negative_kind") == kind]
            summ["by_kind"][kind] = {**stat_block(rs, ("rsgar_psnr", "uniform_psnr", "S_mean", "S_fp_rate",
                                                       "S_high_rate", "frac_processed", "S_fp_rate_degraded",
                                                       "S_fp_rate_rest")),
                                     "frac_rsgar_psnr_gt42": float(np.mean([o["rsgar_psnr"] > 42 for o in rs])),
                                     "n": len(rs)}
    return summ


class Runner:
    def __init__(self, workers: int, cal_path: Path):
        self.pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(cal_path),))

    def map(self, fn, tasks, desc):
        from tqdm import tqdm
        return list(tqdm(self.pool.map(fn, tasks, chunksize=1), total=len(tasks), desc=desc, ncols=90))

    def close(self):
        self.pool.shutdown()


GLOBAL_METRICS = ["PSNR", "SSIM", "FSIM", "FSIMc", "GMSD", "EPI", "RSR"]
REGION_METRICS = [f"{m}_{r}" for r in ("low", "med", "high") for m in ("PSNR", "SSIM", "EPI", "NCC", "RSR")]
SEV_METRICS = ["PLCC", "SROCC", "RMSE", "AUROC_high", "IoU_low", "IoU_med", "IoU_high", "mIoU", "FP_clean"]


def rq2_summary(rows: Sequence[Mapping], cfg: Mapping) -> Dict:
    """``rq2_summary.json`` from the per-image RQ2 rows.

    * ``aggregate`` – per-method means; the masked metrics (primary) with ``<metric>_n`` = images with a
      reflection mask, then the global and region-stratified metrics (secondary);
    * ``families`` – the primary inference (:func:`rq2_families`: exact sign-flip tests over source
      photographs with Holm inside the families A–D of the plan, and the TOST of family E);
    * ``comparisons`` – the secondary analysis of earlier versions: paired comparisons of RSGAR against
      every method of :func:`rq2_all_targets` that has rows (one Holm family, image and source level);
    * a description of the pipeline behind the ``RSGAR`` row, of the mask and of ``severity.target``."""
    n_mask = n_finite([r.get(PRIMARY_METRIC) for r in rows if r["method"] == INPUT])
    rq2 = {"aggregate": aggregate(rows, "method", MASKED_METRICS + GLOBAL_METRICS + REGION_METRICS,
                                  count=MASKED_METRICS),
           "comparisons": {},
           # frozen evaluation plan: what is primary, which row is the unchanged input, the reference maps
           "evaluation_plan": EVALUATION_PLAN, "primary_metrics": list(MASKED_METRICS),
           "secondary_metrics": GLOBAL_METRICS + REGION_METRICS, "input_row": INPUT,
           "mask": {"definition": "|I - T| > 5/255, any colour channel (rsgar.evaluation.metrics.reflection_mask)",
                    "n_images_with_mask": n_mask, "n_images": len({r["image"] for r in rows})},
           "severity_target": severity_target_mode(cfg),
           "clusters": {"key": "transmission_source", "n_sources": len({r["source"] for r in rows}),
                        "n_images": len({r["image"] for r in rows}),
                        "note": "p_cluster: Wilcoxon signed-rank on per-source means of the paired differences; "
                                "ci_cluster: cluster-bootstrap 95% CI of the mean difference (sources resampled); "
                                "p_cluster_holm: Holm correction over the same family as p_holm"},
           "li_brown": dict(cfg.get("li_brown", {})),
           # what the "RSGAR" row is, the rows for the operator that tuning did not select, and the
           # ablation rows that equal RSGAR because the tuned pipeline already lacks the component
           "pipeline": {"high_operator": high_operator_of(cfg),
                        "li_brown_medium_mix": cfg["restoration"].get("li_brown_medium_mix", 0.0),
                        "track_mix": cfg["restoration"].get("track_mix"),
                        "pyramid_levels": cfg["restoration"].get("pyramid_levels"),
                        "severity_floor": cfg["restoration"].get("severity_floor"),
                        "dcp_power": cfg["restoration"]["veil"].get("dcp_power")},
           "operator_variants": [{k: m[k] for k in ("name", "high_operator", "oracle")}
                                 for m in rq2_operator_methods(cfg)],
           "yang_operator_variants": [{k: m[k] for k in ("name", "high_operator", "oracle")}
                                      for m in rq2_yang_operator_methods(cfg)],
           "yang": {"row": YANG, "settings": "defaults of rsgar.restoration.baseline_yang (h = 0.03, eps = 1e-6)",
                    "present": any(r["method"] == YANG for r in rows)},
           "ablation_noops": rq2_ablation_noops(cfg)}
    # secondary analysis (as in earlier versions): image-level Wilcoxon / t-test and the source-level Wilcoxon
    # test, one Holm family over all of them.  The masked metrics come first; a target or a metric without a
    # row / column in this run is left out.
    comps = []
    fsim_targets = set(rq2_fsim_methods(cfg))
    present = {r["method"] for r in rows}
    columns = {k for r in rows for k in r}
    for b in rq2_all_targets(cfg):
        if b not in present:
            continue
        for m, hib in ((PRIMARY_METRIC, True), (CO_PRIMARY_METRIC, True),
                       ("PSNR", True), ("SSIM", True), ("EPI", True), ("GMSD", False), ("FSIM", True),
                       ("PSNR_low", True), ("PSNR_med", True), ("PSNR_high", True), ("EPI_low", True),
                       ("SSIM_low", True), ("SSIM_high", True), ("EPI_high", True)):
            if (m == "FSIM" and b not in fsim_targets) or (m in MASKED_METRICS and m not in columns):
                continue
            c = paired(rows, RSGAR_MAIN, b, m, hib)
            c.update({"a": RSGAR_MAIN, "b": b, "metric": m})
            comps.append(c)
    holm_all(comps)       # image-level p_holm and source-level p_cluster_holm over the same family
    rq2["comparisons"] = comps
    rq2["comparisons_status"] = ("secondary: image-level tests and the source-level Wilcoxon test; the primary "
                                 "inference is in 'families'")
    # primary inference: exact sign-flip tests over source photographs, Holm inside the plan's families; TOST
    rq2["families"] = rq2_families(rows, cfg)
    return rq2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default_config.yaml"))
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)),
                    help="parallel worker processes (each needs ~0.3 GB RAM)")
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--max-images", type=int, default=None, help="debug: limit images per split")
    ap.add_argument("--rq", nargs="*", default=["tune", "rq12", "rq3", "rq4", "clean"])
    ap.add_argument("--no-fsim", action="store_true")
    args = ap.parse_args()

    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    syn = data / "synthetic"
    cal_path = data / "calibration" / "severity_calibration.json"
    cfg = load_config(args.config)
    runner = Runner(args.workers, cal_path)
    timings = {}
    lim = (lambda n: n if args.max_images is None else min(n, args.max_images))
    # severity.target of the run (legacy | pair) and the target the calibration file was fitted on
    target = severity_target_mode(cfg)
    cal_target = None
    if cal_path.exists():
        with open(cal_path) as f:
            cal_target = json.load(f).get("target")
    print(f"[setup] severity.target = {target} (severity-map metrics, strata and oracle rows use "
          + ("the stored oracle maps of the generator" if target == "legacy" else
             "rsgar.severity_target.pair_severity_target(I, T)")
          + f"); calibration target: {cal_target or 'not recorded (file predates the key: legacy)'}")
    if (cal_target or "legacy") != target:
        print(f"[setup] WARNING: the calibration was fitted on the '{cal_target or 'legacy'}' target but the run "
              f"evaluates against '{target}'; recalibrate with the same config for a consistent run")
    neg_dir = syn / "test_negatives"

    # ------------------------------------------------------------ stage 0
    tuned_path = res / "tuned_config.yaml"
    if "tune" in args.rq and not args.no_tune:
        t0 = time.time()
        ds = SyntheticReflectionDataset(syn / "calib")
        idx = [i for i in range(len(ds)) if not json.load(open(ds.root / ds.ids[i] / "meta.json"))["clean"]]
        idx = idx[:lim(60)]
        # operating point (severity_floor × dcp_power × high_operator) and simplification, calibration split only
        cfg, record = tune_stage(runner.map, str(ds.root), idx, cfg)
        record["split_path"] = str(ds.root)
        best, simp = record["selected"], record["simplification"]
        with open(res / "tuning.json", "w") as f:
            json.dump(record, f, indent=2, default=float)
        with open(tuned_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        timings["tune"] = time.time() - t0
        print(f"[tune] selected severity_floor={best['severity_floor']} dcp_power={best['veil']['dcp_power']} "
              f"high_operator={best['high_operator']}"
              + (f" medium_mix={best['li_brown_medium_mix']:g}" if best.get("li_brown_medium_mix") is not None else "")
              + " "
              f"(PSNR {best['PSNR']:.2f}; low-severity loss per fold "
              f"{', '.join(f'{x:.2f}' for x in best['fold_low_loss'])} dB, worst {best['worst_fold_low_loss']:.2f} dB; "
              f"share of images losing > {record['tail_loss_db']:g} dB per fold "
              f"{', '.join(f'{100 * x:.0f}%' for x in best['fold_tail_share'])}, worst "
              f"{100 * best['worst_fold_tail_share']:.0f}% (limit {100 * record['max_tail_share']:.0f}%); "
              f"{'admissible' if best['admissible'] else 'NO admissible setting: least-violating setting (fallback)'})")
        cs = simp["chosen_stats"]
        print(f"[tune] simplification: adopted '{simp['chosen']}' ({simp['chosen_label']}; {simp['reason']}): "
              f"PSNR {cs['PSNR']:.3f} vs best {simp['best_PSNR']:.3f} ({simp['best_variant']}), worst-fold loss "
              f"{cs['worst_fold_low_loss']:.2f} dB, worst-fold tail share {100 * cs['worst_fold_tail_share']:.0f}%")
    elif tuned_path.exists():
        cfg = load_config(str(tuned_path))

    # ------------------------------------------------------------ RQ1 + RQ2
    if "rq12" in args.rq:
        t0 = time.time()
        ds = SyntheticReflectionDataset(syn / "test")
        n = lim(len(ds))
        out = runner.map(task_rq12, [(str(ds.root), i, cfg, not args.no_fsim) for i in range(n)], "RQ1+RQ2 (test)")
        rows = [r for o in out for r in o[0]]
        info = [o[1] for o in out]
        pooled = np.concatenate([o[2] for o in out])
        write_csv(res / "rq2_per_image.csv", rows)
        write_csv(res / "rq1_severity_per_image.csv", info)
        np.savez_compressed(res / "rq1_pooled_pixels.npz", S_est=pooled[:, 0], S_gt_rel=pooled[:, 1], S_gt_abs=pooled[:, 2])

        # RQ1 summary
        rq1 = {"per_image_mean": {m: nanmean([r[m] for r in info]) for m in SEV_METRICS},
               "per_image_std": {m: nanstd([r[m] for r in info]) for m in SEV_METRICS},
               "pooled": {"PLCC_rel": correlation(pooled[:, 0], pooled[:, 1])["pearson_r"],
                          "SROCC_rel": correlation(pooled[:, 0], pooled[:, 1])["spearman_rho"],
                          "PLCC_abs": correlation(pooled[:, 0], pooled[:, 2])["pearson_r"],
                          "SROCC_abs": correlation(pooled[:, 0], pooled[:, 2])["spearman_rho"],
                          "RMSE_abs": float(np.sqrt(np.mean((pooled[:, 0] - pooled[:, 2]) ** 2))),
                          "AUROC_high": M.auroc(pooled[:, 0], pooled[:, 2] >= 0.6)},
               "n_images": len(info), "strata": {}}
        for key, bins, labels in (("thickness_mm", [0, 4, 7, 100], ["2–4 mm", "4–7 mm", "7–10 mm"]),
                                  ("sigma_r_mean", [0, 2.5, 4.0, 100], ["σr<2.5", "2.5–4", "σr>4"]),
                                  ("severity_abs_mean", [0, 0.15, 0.35, 10], ["weak", "moderate", "strong"]),
                                  ("glass", None, None), ("mask_type", None, None)):
            strata = {}
            for r in info:
                if bins is None:
                    lab = str(r[key])
                else:
                    lab = labels[int(np.digitize(r[key], bins[1:-1]))]
                strata.setdefault(lab, []).append(r)
            rq1["strata"][key] = {lab: {"n": len(rs), **{m: nanmean([x[m] for x in rs]) for m in SEV_METRICS}}
                                  for lab, rs in strata.items()}
        corr_inp = correlation([r["severity_abs_mean"] for r in info], [r["PLCC"] for r in info])
        rq1["plcc_vs_contamination"] = corr_inp
        rq1["runtime_s"] = {"rsgar_mean": nanmean([r["t_rsgar"] for r in info]),
                            "uniform_med_mean": nanmean([r["t_uniform"] for r in info]),
                            "li_brown_mean": nanmean([r["t_li_brown"] for r in info])}
        rq1["runtime_s"]["yang_mean"] = nanmean([r["t_yang"] for r in info])
        rq1["fusion_model"] = info[0]["fusion_model"] if info else None
        rq1["n_sources"] = len({r["source"] for r in info})
        # which reference map the numbers above are measured against (RQ1 is descriptive: no test, no family)
        rq1["severity_target"] = target
        rq1["calibration_target"] = cal_target
        rq1["reference"] = ("stored oracle maps of the generator (severity_rel for PLCC / SROCC, severity_abs "
                            "for RMSE, AUROC, IoU, FP rate and the strata)" if target == "legacy" else
                            "rsgar.severity_target.pair_severity_target(mixture, transmission) for every "
                            "severity metric and for the strata")
        rq1["mask_frac_mean"] = nanmean([r["mask_frac"] for r in info])
        rq1["n_images_with_mask"] = int(sum(1 for r in info if r["mask_frac"] > 0))
        with open(res / "rq1_summary.json", "w") as f:
            json.dump(rq1, f, indent=2)

        # RQ2 summary
        rq2 = rq2_summary(rows, cfg)
        with open(res / "rq2_summary.json", "w") as f:
            json.dump(rq2, f, indent=2, default=float)
        timings["rq12"] = time.time() - t0
        a = rq2["aggregate"]
        print(f"[RQ1] per-image PLCC {rq1['per_image_mean']['PLCC']:.3f}  AUROC {rq1['per_image_mean']['AUROC_high']:.3f}")
        print(f"[RQ2] RSGAR high-severity operator: {rq2['pipeline']['high_operator']}"
              + (f"; ablation rows equal to RSGAR (component already off): {', '.join(rq2['ablation_noops'])}"
                 if rq2["ablation_noops"] else ""))
        print(f"[RQ2] primary metrics: masked PSNR / SSIM inside |I - T| > 5/255 "
              f"({rq2['mask']['n_images_with_mask']} of {rq2['mask']['n_images']} images have a mask); "
              f"severity.target = {target}")
        for k in ["Input", "Uniform classical λ_med", LI_BROWN, YANG, "Uniform RSGAR-ops S≡0.5", "RSGAR",
                  "RSGAR (oracle S)"] + [m["name"] for m in rq2_all_operator_methods(cfg)]:
            print(f"[RQ2] {k:44s} masked PSNR {a[k][PRIMARY_METRIC]:.2f}  masked SSIM {a[k][CO_PRIMARY_METRIC]:.4f}  "
                  f"PSNR {a[k]['PSNR']:.2f}  SSIM {a[k]['SSIM']:.4f}  EPI {a[k]['EPI']:.4f}  "
                  f"low {a[k]['PSNR_low']:.2f}  high {a[k]['PSNR_high']:.2f}")
        fam = rq2["families"]
        for c in fam["A"]["comparisons"]:
            print(f"[RQ2] family A  RSGAR vs {c['b']:28s} masked PSNR Δ {c['mean_diff']:+.2f} dB  "
                  f"p = {c['p_exact']:.4g} ({'exact' if c['exact'] else 'Monte Carlo'}, {c['n_clusters']} sources), "
                  f"Holm {c['p_holm']:.4g}")
        print(f"[RQ2] family E  no harm in clean regions (TOST, margins {TOST_MARGINS}): "
              + "; ".join(f"{c['metric']} Δ {c['mean_diff']:+.3f} -> {c['verdict']}" for c in fam["E"]["comparisons"])
              + f"; claim supported: {fam['E']['claim_supported']}")

    # ------------------------------------------------------------ RQ3
    if "rq3" in args.rq:
        t0 = time.time()
        ds = SyntheticReflectionDataset(syn / "test")
        n = lim(len(ds))
        cal = SeverityCalibration.from_json(cal_path)
        full_tag = model_tag(FAMILY_NAMES, True)
        hgb_ok = cal.has_hgb(full_tag) and cal.hgb_estimator(full_tag) is not None
        configs = rq3_configs(hgb_available=hgb_ok)
        if not hgb_ok:
            print(f"[RQ3] no gradient-boosted fusion model in {cal_path.name}: '{RQ3_HGB}' is skipped")
        out = runner.map(task_rq3, [(str(ds.root), i, cfg, configs) for i in range(n)], "RQ3 ablation (test)")
        rows = [r for o in out for r in o]
        write_csv(res / "rq3_per_image.csv", rows)
        quality = MASKED_METRICS + ["PSNR", "SSIM", "EPI", "PSNR_low", "PSNR_high", "EPI_low"]
        # the input-unchanged row is kept apart from the configurations (it has no severity map)
        input_agg = aggregate([r for r in rows if r["config"] == RQ3_INPUT], "config", quality,
                              count=MASKED_METRICS).get(RQ3_INPUT)
        agg = aggregate([r for r in rows if r["config"] != RQ3_INPUT], "config", SEV_METRICS + quality,
                        count=MASKED_METRICS)
        for c in configs:
            agg[c["name"]]["k"] = c["k"]
            agg[c["name"]]["families"] = list(c["families"])
            agg[c["name"]]["mode"] = c["mode"]
            agg[c["name"]]["use_gate"] = c["use_gate"]
            agg[c["name"]]["use_guided"] = c["use_guided"]
            agg[c["name"]]["fusion_model"] = c.get("fusion_model")
        full = RQ3_FULL
        tests = {}
        for name in ("All 5, no gate", "All 5, no GF", "All 5, no gate, no GF", "All 5, entropy fusion (unsup.)"):
            tests[name] = {m: paired(rows, full, name, m, True, key="config")
                           for m in ("PLCC", "PSNR", PRIMARY_METRIC)}
        # learner comparison (only when the calibration holds a gradient-boosted model): HGB − logistic
        from rsgar.severity.fusion import SeverityEstimator
        fusion = {"hgb_available": bool(hgb_ok), "hgb_selected_by_calibration": bool(cal.hgb_selected(full_tag)),
                  "main_pipeline": _main_learner(SeverityEstimator(cfg["severity"], cal)),
                  "config_fusion_model": str(cfg["severity"].get("fusion_model", "auto")),
                  "rq3_subset_learner": "logistic"}
        if hgb_ok:
            meta = cal.hgb[full_tag]
            fusion["calibration"] = {"params": meta.get("params"), "clean_weight": meta.get("clean_weight"),
                                     "cv": {k: v for k, v in meta.get("cv", {}).items()}}
            fusion["test"] = {m: paired(rows, RQ3_HGB, full, m, hib, key="config")
                              for m, hib in (("PLCC", True), ("FP_clean", False), ("RMSE", False),
                                             ("AUROC_high", True), ("PSNR", True), ("PSNR_low", True),
                                             ("PSNR_high", True), (PRIMARY_METRIC, True))}
        best_single = max([c for c in configs if c["k"] == 1 and c["mode"] == "supervised"],
                          key=lambda c: agg[c["name"]]["PLCC"])
        tests[best_single["name"]] = {m: paired(rows, full, best_single["name"], m, True, key="config")
                                      for m in ("PLCC", "PSNR", PRIMARY_METRIC)}
        # primary inference: families F and G of the plan (exact sign-flip tests, Holm inside each family)
        families = rq3_families(rows, best_single["name"], hgb_ok)
        # forward selection path (greedy on mean PLCC)
        chosen, path = [], []
        remaining = list(FAMILY_NAMES)
        name_of = {tuple(c["families"]): c["name"] for c in configs if c["mode"] == "supervised" and c["use_gate"]
                   and c["use_guided"] and c.get("fusion_model") != "hgb"}
        while remaining:
            cand = [(f, agg[name_of[tuple(x for x in FAMILY_NAMES if x in chosen + [f])]]["PLCC"]) for f in remaining]
            f, v = max(cand, key=lambda t: t[1])
            chosen.append(f)
            remaining.remove(f)
            path.append({"added": f, "families": list(chosen), "PLCC": v,
                         "PSNR": agg[name_of[tuple(x for x in FAMILY_NAMES if x in chosen)]]["PSNR"]})
        loo = {}
        for f in FAMILY_NAMES:
            rest = tuple(x for x in FAMILY_NAMES if x != f)
            loo[f] = {"PLCC_drop": agg[full]["PLCC"] - agg[name_of[rest]]["PLCC"],
                      "PSNR_drop": agg[full]["PSNR"] - agg[name_of[rest]]["PSNR"]}
        with open(res / "rq3_summary.json", "w") as f:
            json.dump({"aggregate": agg, "tests": tests, "forward_selection": path, "leave_one_out": loo,
                       "fusion_models": fusion, "input": input_agg, "input_row": RQ3_INPUT, "families": families,
                       "primary_metrics": list(MASKED_METRICS), "severity_target": target,
                       "tests_status": "secondary: image-level tests and the source-level Wilcoxon test; the "
                                       "primary inference is in 'families'",
                       "n_images": len({r["image"] for r in rows}),
                       "n_sources": len({r["source"] for r in rows})}, f, indent=2, default=float)
        timings["rq3"] = time.time() - t0
        print(f"[RQ3] full PLCC {agg[full]['PLCC']:.3f}  best single {best_single['name']} "
              f"{agg[best_single['name']]['PLCC']:.3f}; masked PSNR full {agg[full][PRIMARY_METRIC]:.2f} dB vs "
              f"input {input_agg[PRIMARY_METRIC]:.2f} dB; family F: {families['F']['n_significant']} of "
              f"{families['F']['size']} tests significant after Holm")
        if hgb_ok:
            print(f"[RQ3] gradient boosting: PLCC {agg[RQ3_HGB]['PLCC']:.3f} vs logistic {agg[full]['PLCC']:.3f}; "
                  f"clean-pixel FP rate {agg[RQ3_HGB]['FP_clean']:.3f} vs {agg[full]['FP_clean']:.3f} "
                  f"(main pipeline uses: {fusion['main_pipeline']})")

    # ------------------------------------------------------------ RQ4
    if "rq4" in args.rq:
        t0 = time.time()
        rows = []
        conds = sorted(p.name for p in (syn / "rq4").iterdir() if p.is_dir())
        tasks = []
        for c in conds:
            ds = SyntheticReflectionDataset(syn / "rq4" / c)
            tasks += [(str(ds.root), i, cfg) for i in range(lim(len(ds)))]
        out = runner.map(task_rq4, tasks, "RQ4 scenarios")
        for (split, _, _), o in zip(tasks, out):
            for r in o:
                r["condition"] = Path(split).name
                r["image"] = f"{Path(split).name}/{r['image']}"
                rows.append(r)
        write_csv(res / "rq4_per_image.csv", rows)
        summary = rq4_summary(rows, conds)
        summary["severity_target"] = target
        with open(res / "rq4_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=float)
        timings["rq4"] = time.time() - t0
        fh = summary["families"]["H"]
        print(f"[RQ4] {len(conds)} conditions evaluated; family H (RSGAR vs input / uniform / constant S, masked "
              f"PSNR): {fh['n_significant']} of {fh['size']} tests significant after Holm")

    # ------------------------------------------------------------ identity / clean
    if "clean" in args.rq:
        t0 = time.time()
        ds = SyntheticReflectionDataset(syn / "clean")
        out = runner.map(task_clean, [(str(ds.root), i, cfg) for i in range(lim(len(ds)))], "clean images")
        write_csv(res / "identity_clean.csv", out)
        summ = identity_summary(out)
        summ["input_row"] = "input_psnr / input_epi: the input scored against itself (PSNR capped at 100 dB)"
        summ["severity_target"] = target
        # hard negatives (reflection-free images with bokeh, haze, glare, ...): part of the false-positive
        # analysis when the split exists under --data; its absence is recorded
        ds_neg = SyntheticReflectionDataset(neg_dir)
        if neg_dir.is_dir() and len(ds_neg):
            neg = runner.map(task_clean, [(str(ds_neg.root), i, cfg) for i in range(lim(len(ds_neg)))],
                             "hard negatives")
            write_csv(res / "test_negatives_per_image.csv", neg)
            summ["test_negatives"] = {"present": True, "path": str(neg_dir), "n_in_split": len(ds_neg),
                                      "per_image_csv": "test_negatives_per_image.csv", **identity_summary(neg)}
        else:
            summ["test_negatives"] = {"present": False, "path": str(neg_dir),
                                      "note": "split not found under --data: the false-positive analysis uses the "
                                              "clean split only (generate it with scripts/"
                                              "generate_benchmark_data.py --n-test-negatives N)"}
        with open(res / "identity_summary.json", "w") as f:
            json.dump(summ, f, indent=2)
        timings["clean"] = time.time() - t0
        print(f"[clean] RSGAR median PSNR {summ['rsgar_psnr']['median']:.2f} dB, "
              f"{100 * summ['frac_rsgar_psnr_gt42']:.0f}% > 42 dB; uniform median {summ['uniform_psnr']['median']:.2f} dB")
        tn = summ["test_negatives"]
        if tn["present"]:
            print(f"[clean] test_negatives: {tn['n']} hard negatives ({', '.join(tn.get('by_kind', {}))}); RSGAR median "
                  f"PSNR {tn['rsgar_psnr']['median']:.2f} dB, {100 * tn['frac_rsgar_psnr_gt42']:.0f}% > 42 dB; mean "
                  f"false-positive pixel share {100 * tn['S_fp_rate']['mean']:.1f}%")
        else:
            print(f"[clean] test_negatives: absent ({neg_dir} does not exist); false-positive analysis on the clean "
                  f"split only")

    runner.close()
    import cv2, scipy, skimage, sklearn
    info = {"timings_s": timings, "workers": args.workers, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "skimage": skimage.__version__,
            "opencv": cv2.__version__, "sklearn": sklearn.__version__, "platform": platform.platform(),
            "config": cfg,
            # frozen evaluation plan: what this run measured against and with which settings
            "evaluation_plan": EVALUATION_PLAN, "primary_metrics": list(MASKED_METRICS),
            "severity_target": target, "calibration_target": cal_target,
            "calibration_path": str(cal_path), "data": str(data),
            "test_negatives": {"present": bool(neg_dir.is_dir() and len(SyntheticReflectionDataset(neg_dir))),
                               "path": str(neg_dir)},
            "inference": {"primary_test": "cluster_sign_flip_test over source photographs",
                          "alpha": ALPHA, "n_monte_carlo": SIGN_FLIP_MC, "ci_resamples": BOOT_CI,
                          "tost_margins": dict(TOST_MARGINS), "tost_resamples": TOST_BOOT, "seed": 0,
                          "families": dict(FAMILY_STATUS)},
            "tune_high_operators": list(TUNE_HIGH_OPERATORS), "max_images": args.max_images,
            "stages": list(args.rq), "fsim": not args.no_fsim}
    prev = {}
    if (res / "run_info.json").exists():
        prev = json.load(open(res / "run_info.json")).get("timings_s", {})
    info["timings_s"] = {**prev, **timings}
    with open(res / "run_info.json", "w") as f:
        json.dump(info, f, indent=2, default=str)


if __name__ == "__main__":
    main()
