r"""Multi-cue fusion and edge-aligned refinement of the reflection severity map
(Deliverables 2 & 3).

Four fusion strategies are provided (compared in RQ3):

1. **Individual** – :math:`\mathcal{S}_{raw} = F_k` for a single family ``k``.
2. **Unsupervised adaptive entropy–variance weighting** – for the (gated)
   domain maps :math:`F_k`

   .. math::
      w_k \propto \underbrace{\sigma(F_k)}_{\text{discriminative contrast}}
      \cdot \underbrace{\left(1 - \frac{H(F_k)}{\log B}\right)}_{\text{entropy weight}}
      \cdot \underbrace{\left(1 - \overline{|\mathrm{corr}(F_k, F_{j\ne k})|}\right)}_{\text{non-redundancy}},
      \qquad \mathcal{S}_{raw} = \sum_k w_k F_k,\ \sum_k w_k = 1 .
3. **Supervised L1-regularised logistic fusion** – a soft-label logistic model

   .. math::
      \mathcal{S}_{raw}(\mathbf{x}) = \sigma(\mathbf{w}^\top \phi(\mathbf{x}) + b),\quad
      \mathbf{w}^* = \arg\min_{\mathbf{w}} \sum_i \mathrm{CE}(\mathcal{S}^{abs}_{GT,i}, \sigma(\mathbf{w}^\top\phi_i + b))
      + \tfrac{1}{C}\|\mathbf{w}\|_1

   fitted on synthetic calibration pairs, with ``C`` chosen by grouped
   (image-level) cross-validation.  :math:`\phi` stacks every normalised
   sub-feature at several context scales plus its within-image elevation.
4. **Supervised gradient-boosted fusion** (full five-family models only) – a
   ``HistGradientBoostingRegressor`` on the same :math:`\phi` and soft targets,
   trained with squared error and a sample weight :math:`w_c \ge 1` on clean
   pixels (:math:`\mathcal{S}^{abs}_{GT} < 0.1`) so that predicting severity
   where there is none costs more.  Its hyper-parameters, and whether it
   replaces the logistic model, are decided by *source-grouped* cross-validation
   on the calibration split with the score

   .. math::
      J = \overline{\mathrm{CE}} + w_{FP}\cdot\mathrm{FPR}_{clean},\qquad
      \mathrm{FPR}_{clean} = P(\mathcal{S} > 0.17 \mid \mathcal{S}^{abs}_{GT} < 0.1)

   The score is compared only among grid points whose log-loss is within a
   small tolerance of the best one, and boosting replaces the logistic model
   only if its log-loss is not higher, so the FP term cannot buy a model that
   just predicts low severity everywhere (see :func:`fit_hgb`).  The estimators
   are stored as joblib files next to the calibration JSON, which references
   them (``hgb_models``).  ``severity.fusion_model`` selects the learner at run
   time: ``logistic``, ``hgb`` or ``auto`` (what calibration selected; logistic
   when no gradient-boosted model exists).

   Four optional upgrades of this model are fitted when
   ``severity.hgb.<name>.enabled`` is true and are recorded in the calibration
   (a calibration without them predicts exactly as before):

   * ``filter_bank`` – multi-scale Laplacian / LoG design columns
     (:mod:`rsgar.features.filter_bank`, after Dong et al., ICCV 2021);
   * ``stack`` – a second-stage regressor on the spatial context of the
     first-stage map (:func:`stack_context_columns`), trained on out-of-fold
     first-stage maps;
   * ``tail`` – a tail-aware objective.  A squared-error regressor predicts the
     conditional mean, which under noisy features lies between the regimes, so
     truly severe pixels rarely cross :math:`\tau_2`.  The default
     (``mode: classifier``) fits :math:`p = P(\mathcal{S}_{GT} \ge \tau_2)` with a
     log-loss classifier on the last-stage design and lifts the regressor,
     :math:`s' = s + w(p)\max(h - s, 0)` (:func:`combine_tail`): the operating
     point is explicit (``p_lo``, ``p_hi``), the estimate is untouched where
     the classifier is not confident, and the regressor keeps its calibration
     in the Low and Medium range.  ``mode: weights`` instead weighs pixels with
     target :math:`\ge \tau_2` by ``high_weight`` in every regressor fit, which
     shifts the fitted conditional mean upwards wherever High and other pixels
     share features – including on clean pixels – and gives no separate
     operating point; ``both`` combines them.  The clean-pixel weight
     :math:`w_c` stays in every fit, classifier included;
   * ``quantile_map`` – a monotone map :math:`F_T^{-1}\circ F_S` applied after
     the guided filter (:func:`fit_quantile_map`), fitted on out-of-fold output.

   Run-time switches (no effect on calibrations without the corresponding
   record): ``severity.use_stack``, ``severity.use_tail``,
   ``severity.use_quantile_map`` (default true) and
   ``severity.quantile_map_strength`` (default: the stored strength).  The
   quantile map is fitted on the guided-filtered output of the full pipeline;
   switching a stage off without refitting leaves it mismatched.

**Guided-filter edge alignment** (He et al. 2013): for guide ``I`` and input
``p`` in each window :math:`\omega_k`,
:math:`a_k = \mathrm{cov}_k(I,p)/(\mathrm{var}_k(I)+\varepsilon)`,
:math:`b_k = \bar p_k - a_k \bar I_k` and :math:`q = \bar a I + \bar b`.  The
multi-scale version averages radii ``{4, 8, 16}``; the guide is the
edge-preserving *structure* layer of the transmission candidate (bilateral
smoothed luma), which removes patch blockiness and snaps severity boundaries
to object contours.
"""

from __future__ import annotations

import copy
import itertools
import json
import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..evaluation.metrics import CLEAN_FP_THR, CLEAN_ORACLE_THR, clean_fp_rate
from ..features import FAMILIES, FAMILY_NAMES, SUBFEATURES, FeatureResult, extract_all
from ..features import filter_bank as fbank
from ..features._base import domain_map, normalize_subfeatures, sobel_xy
from ..preprocessing import PreprocessedImage, bilateral_prefilter, preprocess
from ..utils import EPS, box, gaussian, group_folds, luminance
from .regime_partition import RegimeMaps, partition
from .sky_texture_gate import texture_gate

DEFAULT_CALIBRATION = Path(__file__).with_name("default_calibration.json")
GATED_FAMILIES_DEFAULT = ("contrast", "frequency", "color")
FUSION_MODELS = ("logistic", "hgb", "auto")
HGB_DEFAULTS = {
    "enabled": True,
    # hyper-parameter grid searched by source-grouped cross-validation (calibration split only)
    "max_leaf_nodes": [4, 7, 15],
    "learning_rate": [0.1],
    "max_iter": [25, 50, 100, 200, 400], # evaluated from one fit per fold via staged predictions
    "min_samples_leaf": [100],
    "l2_regularization": [1.0],
    "clean_weight": [1, 2, 4, 8],        # sample weight of clean pixels (oracle severity < 0.1)
    "fp_weight": 1.0,                    # weight of the clean-pixel FP rate in the selection score
    "logloss_tolerance": 0.05,           # relative log-loss slack inside which the score decides (see fit_hgb)
    "cv_folds": 3,
    # ---- optional upgrades; with every ``enabled`` false the calibration is fitted exactly as before ----
    "oof_report": False,                 # out-of-fold PLCC / clean-pixel FP rate / High-regime recall of the pipeline
    "filter_bank": {"enabled": False, "sigmas": [1.0, 2.0, 4.0, 8.0], "ratios": True},
    "stack": {"enabled": False, "sigmas": [2.0, 4.0, 8.0, 16.0], "image_stats": True, "raw_columns": "base",
              "cv_folds": 3, "max_leaf_nodes": 7, "learning_rate": 0.1, "max_iter": 200, "min_samples_leaf": 100,
              "l2_regularization": 1.0},
    "tail": {"enabled": False, "mode": "classifier", "threshold": None, "high_weight": 3, "p_lo": 0.3, "p_hi": 0.7,
             "level": None, "max_leaf_nodes": 7, "learning_rate": 0.1, "max_iter": 200, "min_samples_leaf": 100,
             "l2_regularization": 1.0},
    "quantile_map": {"enabled": False, "n_quantiles": 101, "strength": 1.0},
}
HGB_UPGRADES = ("filter_bank", "stack", "tail", "quantile_map")
TAIL_MODES = ("classifier", "weights", "both")
DEFAULT_HIGH_THR = 0.60                  # tail.threshold when neither it nor regimes.tau2 is configured


def hgb_options(options: Optional[Mapping] = None) -> Dict:
    """:data:`HGB_DEFAULTS` overridden by ``options``; the per-upgrade sections are merged key by key."""
    opt = copy.deepcopy(HGB_DEFAULTS)
    for k, v in dict(options or {}).items():
        if k in HGB_UPGRADES and isinstance(v, Mapping):
            opt[k].update(copy.deepcopy(dict(v)))
        elif k in HGB_UPGRADES and isinstance(v, bool):
            opt[k]["enabled"] = v             # shorthand ``stack: true``
        elif k in HGB_UPGRADES and v is None:
            continue
        elif k in HGB_UPGRADES:
            raise ValueError(f"severity.hgb.{k} must be a mapping or a boolean, got {v!r}")
        else:
            opt[k] = copy.deepcopy(v)
    mode = str(opt["tail"].get("mode", "classifier")).lower()
    if mode not in TAIL_MODES:
        raise ValueError(f"severity.hgb.tail.mode must be one of {TAIL_MODES}, got {mode!r}")
    opt["tail"]["mode"] = mode
    return opt


def enabled_upgrades(opt: Mapping) -> List[str]:
    return [k for k in HGB_UPGRADES if bool(opt.get(k, {}).get("enabled", False))]


def grouped_cv_splits(groups: Sequence, n_folds: int = 3, purpose: str = "",
                      log: Optional[List[Dict]] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Source-grouped K-fold splits ``[(train_idx, val_idx), ...]`` over the items of ``groups``.

    Every cross-validation of the calibration (the logistic ``C``, the gradient-boosting grid, the outer folds
    of the out-of-fold pipeline, the inner folds of the stacking, the cross-fit of the quantile map) takes its
    folds from this function.  Folds come from :func:`rsgar.utils.group_folds`, so no group label (source
    photograph) is ever split; this is re-checked here and a violation raises.  With fewer than two distinct
    labels a single split with an empty training part is returned (callers must refuse it).  When ``log`` is
    given, one record per fold (purpose, train / validation labels and sizes) is appended.
    """
    labels = [str(g) for g in groups]
    fold_of = group_folds(labels, n_folds) if labels else np.zeros(0, int)
    k = int(fold_of.max()) + 1 if len(labels) else 0
    splits = []
    for f in range(k):
        val, train = np.flatnonzero(fold_of == f), np.flatnonzero(fold_of != f)
        tg, vg = {labels[i] for i in train}, {labels[i] for i in val}
        if tg & vg:
            raise RuntimeError(f"cross-validation fold {f} ({purpose}) splits the groups {sorted(tg & vg)}")
        splits.append((train, val))
        if log is not None:
            log.append({"purpose": str(purpose), "fold": f, "n_folds": k, "n_train": int(len(train)),
                        "n_val": int(len(val)), "train_groups": sorted(tg), "val_groups": sorted(vg)})
    return splits


# ==========================================================================
# Guided filter
# ==========================================================================
def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Grey-guide guided image filter (He, Sun & Tang, TPAMI 2013)."""
    mean_i = box(guide, radius)
    mean_p = box(src, radius)
    corr_ip = box(guide * src, radius)
    var_i = box(guide * guide, radius) - mean_i ** 2
    a = (corr_ip - mean_i * mean_p) / (var_i + eps)
    b = mean_p - a * mean_i
    return (box(a, radius) * guide + box(b, radius)).astype(np.float32)


def structure_guide(pp: PreprocessedImage) -> np.ndarray:
    """Edge-preserving structure layer of the transmission candidate."""
    s = bilateral_prefilter(pp.srgb_denoised, sigma_space=3.0, sigma_color=0.1, diameter=9)
    return luminance(s)


def multiscale_guided_refine(s_raw: np.ndarray, guide: np.ndarray, radii: Sequence[int] = (4, 8, 16),
                             eps: float = 1e-3) -> np.ndarray:
    outs = [guided_filter(guide, s_raw, r, eps) for r in radii]
    return np.clip(np.mean(outs, axis=0), 0.0, 1.0).astype(np.float32)


# ==========================================================================
# Calibration container
# ==========================================================================
@dataclass
class SeverityCalibration:
    """Normalisation table, sub-feature weights and fusion models.

    ``models`` holds the L1-logistic models (plain numbers, stored in the JSON).
    ``hgb`` holds the metadata of the gradient-boosted models (stored in the JSON
    under ``hgb_models``); the fitted estimators themselves live in joblib files
    *next to* the JSON, referenced by file name, and are loaded on first use.

    Optional estimator upgrades (all absent from calibrations written before they
    existed, which therefore load and predict exactly as before) are recorded per
    model tag inside ``hgb[tag]``:

    * ``filter_bank`` – settings of the multi-scale Laplacian columns; ``names`` then lists them too;
    * ``stack`` – the second-stage model (context settings, its column list, parameters);
    * ``tail`` – the tail-aware objective (High-regime classifier and/or severity weights);
    * ``quantile_map`` – the monotone map applied after the guided filter (knots ``x`` -> ``y``);
    * ``oof`` – out-of-fold quality of the pipeline; ``upgrades`` – the list of enabled upgrades.

    The second-stage model and the classifier are stored in the *same* joblib file
    as the first-stage estimator (a dict ``{"format": 2, "stage1", "stage2", "tail"}``;
    a calibration without them stores the bare first-stage estimator as before).
    ``target`` is the severity target the calibration was fitted on (``legacy`` or
    ``pair``; ``None`` for files that predate the key, i.e. legacy) and ``cv_log``
    lists every cross-validation fold of the fit with its train / validation sources.
    ``fit_info`` records how the calibration data were sampled (images, sources,
    pixels per image after the cap ``severity.max_calibration_pixels``, step of the
    normalisation grid, cache mode); it is informative only and empty for older files.
    """

    norm_table: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    sub_weights: Dict[str, float] = field(default_factory=dict)
    models: Dict[str, Dict] = field(default_factory=dict)  # key: model tag -> params
    hgb: Dict[str, Dict] = field(default_factory=dict)     # key: model tag -> metadata (incl. "file")
    hgb_estimators: Dict[str, object] = field(default_factory=dict, repr=False, compare=False)
    base_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    target: Optional[str] = None                           # "legacy" | "pair" (None: file predates the key)
    cv_log: List[Dict] = field(default_factory=list, repr=False, compare=False)
    # tag -> {"stage2": estimator, "tail": classifier} (only for calibrations with those upgrades)
    hgb_extra: Dict[str, Dict[str, object]] = field(default_factory=dict, repr=False, compare=False)
    fit_info: Dict = field(default_factory=dict, compare=False)

    # ------------------------------------------------------------ persistence
    def to_json(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        hgb_meta = {}
        for tag, meta in self.hgb.items():
            est = self.hgb_estimator(tag)
            if est is None:
                warnings.warn(f"RSGAR: gradient-boosted model for '{tag}' has no estimator; not saved")
                continue
            import joblib
            fname = f"{path.stem}.hgb-{tag.rsplit('|', 1)[-1]}.joblib"
            extra = {k: v for k, v in self.hgb_extra.get(tag, {}).items() if v is not None}
            cpu_models(est), cpu_models(extra)      # stored XGBoost models predict on the CPU (no GPU needed)
            # without upgrades the file holds the bare estimator, exactly as older versions wrote it
            joblib.dump({"format": 2, "stage1": est, **extra} if extra else est, path.parent / fname, compress=3)
            hgb_meta[tag] = {**meta, "file": fname}
        doc = {"norm_table": self.norm_table, "sub_weights": self.sub_weights,
               "models": self.models, "hgb_models": hgb_meta}
        if self.target is not None:
            doc["target"] = self.target
        if self.fit_info:
            doc["fit_info"] = self.fit_info
        if self.cv_log:
            # per fold: purpose, sizes and the validation sources (the training sources of a fold are the
            # validation sources of the other folds of the same purpose, so they are not repeated on disk)
            doc["cv_log"] = [{k: v for k, v in e.items() if k != "train_groups"} for e in self.cv_log]
        with open(path, "w") as f:
            json.dump(doc, f, indent=1)
        self.hgb, self.base_dir = hgb_meta, path.parent

    @classmethod
    def from_json(cls, path) -> "SeverityCalibration":
        with open(path) as f:
            d = json.load(f)
        return cls({k: tuple(v) for k, v in d["norm_table"].items()}, d.get("sub_weights", {}),
                   d.get("models", {}), d.get("hgb_models", {}) or {}, {}, Path(path).parent,
                   target=d.get("target"), cv_log=list(d.get("cv_log", []) or []),
                   fit_info=dict(d.get("fit_info", {}) or {}))

    # ------------------------------------------------------------ gradient-boosted models
    def hgb_path(self, tag: str) -> Optional[Path]:
        """Path of the joblib file of ``tag`` (only its base name is trusted), or ``None``."""
        meta = self.hgb.get(tag)
        if not meta or not meta.get("file") or self.base_dir is None:
            return None
        return Path(self.base_dir) / Path(str(meta["file"])).name

    def has_hgb(self, tag: str) -> bool:
        """True when a gradient-boosted model for ``tag`` is in memory or on disk."""
        if tag not in self.hgb:
            return False
        if tag in self.hgb_estimators:
            return self.hgb_estimators[tag] is not None
        p = self.hgb_path(tag)
        return p is not None and p.exists()

    def hgb_selected(self, tag: str) -> bool:
        """True when calibration preferred the gradient-boosted model over the logistic one."""
        return bool(self.hgb.get(tag, {}).get("selected", False)) and self.has_hgb(tag)

    def hgb_estimator(self, tag: str):
        """Fitted estimator for ``tag`` (lazy joblib load); ``None`` if missing or unreadable."""
        if tag in self.hgb_estimators:
            return self.hgb_estimators[tag]
        p = self.hgb_path(tag)
        est = None
        if tag in self.hgb and p is not None and p.exists():
            try:
                import joblib
                est = joblib.load(p)
            except Exception as e:  # e.g. pickled with an incompatible scikit-learn version
                warnings.warn(f"RSGAR: could not load gradient-boosted fusion model {p.name} ({e!r}); "
                              "falling back to the logistic model")
        if isinstance(est, dict):   # format 2: first stage plus the second-stage model and/or the tail classifier
            self.hgb_extra[tag] = {k: est[k] for k in ("stage2", "tail") if est.get(k) is not None}
            est = est.get("stage1")
        if est is not None:
            missing = [k for k in self.hgb_required_models(tag) if self.hgb_extra.get(tag, {}).get(k) is None]
            if missing:
                warnings.warn(f"RSGAR: gradient-boosted fusion model for '{tag}' lacks the fitted {missing} that "
                              "its calibration record requires; falling back to the logistic model")
                est = None
        self.hgb_estimators[tag] = est
        return est

    def hgb_required_models(self, tag: str) -> List[str]:
        """Estimators beyond the first stage that the record of ``tag`` needs (``stage2``, ``tail``)."""
        meta = self.hgb.get(tag, {})
        need = ["stage2"] if meta.get("stack") else []
        if meta.get("tail") and meta["tail"].get("mode") in ("classifier", "both"):
            need.append("tail")
        return need

    def hgb_models(self, tag: str) -> Optional[Dict[str, object]]:
        """All fitted estimators of ``tag``: ``{"stage1", ["stage2"], ["tail"]}``; ``None`` if unavailable."""
        est = self.hgb_estimator(tag)
        if est is None:
            return None
        return {"stage1": est, **self.hgb_extra.get(tag, {})}

    def hgb_files(self) -> List[Path]:
        return [p for p in (self.hgb_path(t) for t in self.hgb) if p is not None]


def install_calibration(src_json, dst_json) -> List[Path]:
    """Copy a calibration JSON *and the joblib files it references* next to ``dst_json``.

    The JSON refers to the gradient-boosted estimators by file name, so the
    joblib files keep their names and are placed in the destination folder.
    Returns the list of files written.
    """
    src_json, dst_json = Path(src_json), Path(dst_json)
    dst_json.parent.mkdir(parents=True, exist_ok=True)
    written = []
    cal = SeverityCalibration.from_json(src_json)
    for f in cal.hgb_files():
        if not f.exists():
            raise FileNotFoundError(f"calibration {src_json} references a missing model file: {f}")
        if f.resolve() != (dst_json.parent / f.name).resolve():
            shutil.copy(f, dst_json.parent / f.name)
        written.append(dst_json.parent / f.name)
    if src_json.resolve() != dst_json.resolve():
        shutil.copy(src_json, dst_json)
    written.append(dst_json)
    return written


def model_tag(families: Sequence[str], use_gate: bool) -> str:
    fams = [f for f in FAMILY_NAMES if f in families]
    return "+".join(fams) + ("|gate" if use_gate else "|nogate")


# ==========================================================================
# Design matrix for supervised fusion
# ==========================================================================
def design_columns(feats: Mapping[str, FeatureResult], gate: Optional[np.ndarray], families: Sequence[str],
                   use_gate: bool, ctx_sigmas: Sequence[float] = (8.0, 24.0),
                   gated_families: Sequence[str] = GATED_FAMILIES_DEFAULT,
                   extra: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """Feature vector :math:`\\phi(\\mathbf{x})` as a dict of named maps.

    ``extra`` appends further named maps after the family columns (the multi-scale
    Laplacian columns of :mod:`rsgar.features.filter_bank`); a name clash raises.
    """
    cols: Dict[str, np.ndarray] = {}
    for fam in FAMILY_NAMES:
        if fam not in families:
            continue
        g = gate if (use_gate and gate is not None and fam in gated_families) else None
        for name, m in feats[fam].normalized.items():
            v = m * g if g is not None else m
            key = f"{fam}.{name}"
            cols[key] = v
            for s in ctx_sigmas:
                cols[f"{key}@{int(s)}"] = gaussian(v, s)
            cols[f"{key}@rel"] = gaussian(v, ctx_sigmas[0]) - float(np.percentile(v, 10))
    if use_gate and gate is not None:
        cols["gate"] = gate
    if extra:
        clash = sorted(set(cols) & set(extra))
        if clash:
            raise ValueError(f"extra design columns clash with the family columns: {clash}")
        cols.update(extra)
    return cols


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# ==========================================================================
# Gradient-boosted pipeline: design matrix, stacked second stage, tail, quantile map
# ==========================================================================
def hgb_design_matrix(meta: Mapping, feats: Mapping[str, FeatureResult], gate: Optional[np.ndarray],
                      pp: Optional[PreprocessedImage], families: Sequence[str], use_gate: bool,
                      gated_families: Sequence[str] = GATED_FAMILIES_DEFAULT) -> np.ndarray:
    """First-stage design matrix (``n_pixels x n_columns``) in exactly the column order the model was fitted on.

    The record ``meta`` of the model decides what is built: its ``ctx_sigmas``, its ``filter_bank`` settings
    (absent for models without those columns) and its column list ``names``.  A column the record names but
    the current code cannot build raises ``KeyError`` with the missing names, so a calibration and the code
    that reads it cannot drift apart silently.
    """
    extra = None
    if meta.get("filter_bank"):
        if pp is None:
            raise ValueError("this gradient-boosted model uses filter-bank columns and needs the preprocessed image")
        extra = fbank.extract(pp, meta["filter_bank"])
    cols = design_columns(feats, gate, families, use_gate, tuple(meta["ctx_sigmas"]), gated_families, extra)
    missing = [n for n in meta["names"] if n not in cols]
    if missing:
        raise KeyError(f"the calibration lists design columns that cannot be built: {missing[:5]}"
                       f"{' ...' if len(missing) > 5 else ''}")
    return np.stack([cols[name].ravel() for name in meta["names"]], 1)


def stack_raw_columns(spec, names: Sequence[str]) -> List[str]:
    """First-stage columns handed to the second stage unchanged.

    ``spec`` is ``"base"`` (the point-wise sub-feature columns of the five families, i.e. without the
    ``@context`` suffix, plus ``gate``), ``"all"``, ``"none"`` or an explicit list of column names.
    """
    names = list(names)
    if spec is None or (isinstance(spec, str) and spec.lower() == "none"):
        return []
    if isinstance(spec, str) and spec.lower() == "all":
        return names
    if isinstance(spec, str) and spec.lower() == "base":
        return [n for n in names if n == "gate" or (n.split(".", 1)[0] in FAMILY_NAMES and "@" not in n)]
    if isinstance(spec, str):
        raise ValueError(f"severity.hgb.stack.raw_columns must be base, all, none or a list, got {spec!r}")
    unknown = [n for n in spec if n not in names]
    if unknown:
        raise ValueError(f"severity.hgb.stack.raw_columns names unknown first-stage columns: {unknown}")
    return [str(n) for n in spec]


def stack_context_names(sigmas: Sequence[float], image_stats: bool = True) -> List[str]:
    out = ["s1"]
    for s in sigmas:
        out += [f"s1@mean{float(s):g}", f"s1@max{float(s):g}", f"s1@grad{float(s):g}"]
    if image_stats:
        out += ["s1@image_mean", "s1@image_p90"]
    return out


def stack_context_columns(s1: np.ndarray, sigmas: Sequence[float] = (2.0, 4.0, 8.0, 16.0),
                          image_stats: bool = True) -> Dict[str, np.ndarray]:
    r"""Spatial context of a first-stage severity map – the inputs of the stacked second stage.

    For the clipped first-stage map :math:`s_1` and every scale :math:`\sigma`: the local mean
    :math:`G_\sigma * s_1`, the local maximum over a :math:`(2\lceil\sigma\rfloor + 1)^2` window and the gradient
    magnitude :math:`\|\nabla (G_\sigma * s_1)\|`; with ``image_stats`` also the image mean and 90th
    percentile of :math:`s_1` (is this picture contaminated at all?).  The per-pixel first-stage model sees
    one pixel's features; these columns tell the second stage what the first stage said around it.
    """
    s1 = np.ascontiguousarray(np.clip(np.asarray(s1, np.float32), 0.0, 1.0))
    if s1.ndim != 2:
        raise ValueError("stack_context_columns expects a 2-D severity map")
    cols: Dict[str, np.ndarray] = {"s1": s1}
    for s in sigmas:
        s = float(s)
        mean = gaussian(s1, s)
        r = max(1, int(round(s)))
        gx, gy = sobel_xy(mean)
        cols[f"s1@mean{s:g}"] = mean
        cols[f"s1@max{s:g}"] = cv2.dilate(s1, np.ones((2 * r + 1, 2 * r + 1), np.uint8), borderType=cv2.BORDER_REFLECT)
        cols[f"s1@grad{s:g}"] = np.sqrt(gx * gx + gy * gy)
    if image_stats:
        cols["s1@image_mean"] = np.full(s1.shape, float(s1.mean()), np.float32)
        cols["s1@image_p90"] = np.full(s1.shape, float(np.percentile(s1, 90)), np.float32)
    return cols


def stack_spec(options: Mapping, stage1_names: Sequence[str]) -> Dict:
    """Second-stage record (context settings, raw columns, full column list) from ``severity.hgb.stack``."""
    sig = [float(v) for v in options.get("sigmas", (2.0, 4.0, 8.0, 16.0))]
    if not sig or min(sig) <= 0:
        raise ValueError(f"severity.hgb.stack.sigmas must be positive, got {sig}")
    stats = bool(options.get("image_stats", True))
    raw = stack_raw_columns(options.get("raw_columns", "base"), stage1_names)
    return {"sigmas": sig, "image_stats": stats, "raw_columns": raw,
            "names": stack_context_names(sig, stats) + [f"raw:{n}" for n in raw]}


def stage2_matrix(stack: Mapping, s1: np.ndarray, x1: np.ndarray, stage1_names: Sequence[str]) -> np.ndarray:
    """Second-stage design matrix: context of the first-stage map ``s1`` plus the selected first-stage columns."""
    ctx = stack_context_columns(s1, stack["sigmas"], bool(stack.get("image_stats", True)))
    ctx_names = stack_context_names(stack["sigmas"], bool(stack.get("image_stats", True)))
    index = {n: i for i, n in enumerate(stage1_names)}
    raw = [index[n] for n in stack.get("raw_columns", [])]
    x2 = np.concatenate([np.stack([ctx[n].ravel() for n in ctx_names], 1), np.asarray(x1, np.float32)[:, raw]], 1)
    if x2.shape[1] != len(stack["names"]):
        raise ValueError("second-stage design does not match the column list stored in the calibration")
    return x2


def combine_tail(s: np.ndarray, p_high: np.ndarray, tail: Mapping) -> np.ndarray:
    r"""Raise the regressor output where the High-regime classifier is confident.

    .. math:: s' = s + w(p)\,\max(h - s, 0),\qquad
              w(p) = \operatorname{smoothstep}\left(\frac{p - p_{lo}}{p_{hi} - p_{lo}}\right)

    with ``h = tail["level"]`` (mean target of the High pixels of the training data).  ``s'`` never falls
    below ``s``, equals ``s`` where :math:`p \le p_{lo}` and reaches at least ``h`` where :math:`p \ge p_{hi}`.
    """
    s = np.asarray(s, np.float32)
    lo, hi = float(tail["p_lo"]), float(tail["p_hi"])
    t = np.clip((np.asarray(p_high, np.float32) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)
    return (s + w * np.maximum(float(tail["level"]) - s, 0.0)).astype(np.float32)


def hgb_predict(meta: Mapping, models: Mapping[str, object], feats: Mapping[str, FeatureResult],
                gate: np.ndarray, pp: Optional[PreprocessedImage], families: Sequence[str], use_gate: bool,
                gated_families: Sequence[str] = GATED_FAMILIES_DEFAULT, use_stack: bool = True,
                use_tail: bool = True, parts: bool = False):
    """Raw (pre-guided-filter, unclipped) severity of the gradient-boosted pipeline described by ``meta``.

    first stage -> [stacked second stage on the context of the first-stage map] -> [High-regime classifier
    combined with the regressor].  The steps in brackets run only when the record has them (``stack``,
    ``tail``); a record without them reproduces the single-model prediction of earlier versions exactly.
    Calibration uses this same function for its out-of-fold predictions, with fold models in ``models``.
    ``parts=True`` returns ``{"stage1", ["stacked"], ["tail"], "final"}`` instead of the final map.
    """
    x1 = hgb_design_matrix(meta, feats, gate, pp, families, use_gate, gated_families)
    s = np.asarray(models["stage1"].predict(x1), np.float32).reshape(gate.shape)
    out = {"stage1": s}
    stack, tail = meta.get("stack"), meta.get("tail")
    tail_cls = bool(tail) and tail.get("mode") in ("classifier", "both") and models.get("tail") is not None
    last = x1
    if stack and (use_stack or (tail_cls and use_tail)):
        last = stage2_matrix(stack, s, x1, meta["names"])
        if use_stack:
            s = np.asarray(models["stage2"].predict(last), np.float32).reshape(gate.shape)
            out["stacked"] = s
    if tail_cls and use_tail:
        p = models["tail"].predict_proba(last)[:, 1].reshape(gate.shape)
        s = combine_tail(np.clip(s, 0.0, 1.0), p, tail)
        out["tail"] = s
    out["final"] = s
    return out if parts else s


def fit_quantile_map(pred: np.ndarray, target: np.ndarray, n_quantiles: int = 101) -> Dict:
    r"""Monotone quantile map :math:`q = F_T^{-1} \circ F_S` from predictions to the target distribution.

    Knots are the matching quantiles of ``pred`` (:math:`x_k`) and ``target`` (:math:`y_k`) at
    ``n_quantiles`` evenly spaced probabilities; tied :math:`x_k` are merged (mean of their :math:`y_k`),
    the map is anchored at (0, 0) and (1, 1) and :math:`y` is made non-decreasing, so the map is monotone
    non-decreasing on [0, 1] and never changes the ranking of two pixels (only ties can be created).  It
    repairs the *calibration* of the estimate (the compressed High tail of a squared-error regressor after
    guided filtering), not its ranking.  ``pred`` must be out-of-fold predictions; in-sample predictions are
    less compressed than those on new images and would under-correct.
    """
    pred = np.clip(np.asarray(pred, np.float64).ravel(), 0.0, 1.0)
    target = np.clip(np.asarray(target, np.float64).ravel(), 0.0, 1.0)
    if pred.size != target.size or pred.size < 2:
        raise ValueError("fit_quantile_map needs matching prediction and target samples (at least two)")
    n = max(int(n_quantiles), 3)
    prob = np.linspace(0.0, 1.0, n)
    xq, yq = np.quantile(pred, prob), np.quantile(target, prob)
    xu, inv = np.unique(xq, return_inverse=True)
    yu = np.bincount(inv, weights=yq) / np.bincount(inv)
    if xu[0] > 0.0:
        xu, yu = np.concatenate([[0.0], xu]), np.concatenate([[0.0], yu])
    if xu[-1] < 1.0:
        xu, yu = np.concatenate([xu, [1.0]]), np.concatenate([yu, [1.0]])
    yu = np.clip(np.maximum.accumulate(yu), 0.0, 1.0)
    return {"x": [float(v) for v in xu], "y": [float(v) for v in yu], "n_quantiles": n, "n_pixels": int(pred.size)}


def apply_quantile_map(s: np.ndarray, qmap: Mapping, strength: Optional[float] = None) -> np.ndarray:
    """Apply a map of :func:`fit_quantile_map`; ``strength`` in [0, 1] blends it with the identity (still monotone)."""
    a = float(qmap.get("strength", 1.0) if strength is None else strength)
    if not 0.0 <= a <= 1.0:
        raise ValueError(f"quantile-map strength must lie in [0, 1], got {a}")
    s = np.clip(np.asarray(s, np.float32), 0.0, 1.0)
    if a == 0.0:
        return s
    mapped = np.interp(s, np.asarray(qmap["x"], np.float64), np.asarray(qmap["y"], np.float64))
    return np.clip((1.0 - a) * s + a * mapped, 0.0, 1.0).astype(np.float32)


def severity_quality(preds: Sequence[np.ndarray], targets: Sequence[np.ndarray], high_thr: float = DEFAULT_HIGH_THR
                     ) -> Dict[str, float]:
    """Quality of severity predictions given per image (matching flat arrays), as reported for out-of-fold data.

    ``plcc_image_mean`` / ``plcc_image_median`` – Pearson correlation per image against the calibration
    target, over the images where both vary (``n_plcc_images``); ``fp_clean`` – clean-pixel false-positive
    rate (target < 0.1 and estimate > 0.17), pooled over all pixels; ``high_recall`` – share of the pixels
    with target >= ``high_thr`` whose estimate is also >= ``high_thr`` (they reach the High regime), pooled;
    ``high_precision`` – share of the pixels estimated >= ``high_thr`` whose target is too; ``rmse`` pooled.
    """
    plcc = []
    for p, t in zip(preds, targets):
        p, t = np.asarray(p, np.float64).ravel(), np.asarray(t, np.float64).ravel()
        if p.std() > 1e-6 and t.std() > 1e-6:
            plcc.append(float(np.corrcoef(p, t)[0, 1]))
    p = np.clip(np.concatenate([np.asarray(v, np.float64).ravel() for v in preds]), 0.0, 1.0)
    t = np.concatenate([np.asarray(v, np.float64).ravel() for v in targets])
    high_t, high_p = t >= high_thr, p >= high_thr
    nan = float("nan")
    return {"plcc_image_mean": float(np.mean(plcc)) if plcc else nan,
            "plcc_image_median": float(np.median(plcc)) if plcc else nan, "n_plcc_images": len(plcc),
            "fp_clean": float(clean_fp_rate(p, t)),
            "high_recall": float(np.mean(high_p[high_t])) if high_t.any() else nan,
            "high_precision": float(np.mean(high_t[high_p])) if high_p.any() else nan,
            "rmse": float(np.sqrt(np.mean((p - t) ** 2))), "mean_estimate": float(p.mean()),
            "mean_target": float(t.mean()), "n_images": len(preds), "n_pixels": int(p.size)}


# ==========================================================================
# Estimator
# ==========================================================================
@dataclass
class SeverityResult:
    S: np.ndarray
    S_raw: np.ndarray
    domains: Dict[str, np.ndarray]
    gate: np.ndarray
    regimes: RegimeMaps
    features: Dict[str, FeatureResult]
    pp: PreprocessedImage
    weights: Dict[str, float] = field(default_factory=dict)


class SeverityEstimator:
    """Reflection Severity Field Estimator :math:`\\mathcal{S}(\\mathbf{x}) \\in [0,1]`."""

    def __init__(self, cfg: Optional[Mapping] = None, calibration: Optional[SeverityCalibration] = None):
        self.cfg = dict(cfg or {})
        if calibration is None and DEFAULT_CALIBRATION.exists():
            calibration = SeverityCalibration.from_json(DEFAULT_CALIBRATION)
        self.cal = calibration or SeverityCalibration()
        if not self.cal.norm_table:
            warnings.warn("RSGAR: no severity calibration found – falling back to per-image percentile "
                          "normalisation and entropy fusion (run scripts/generate_benchmark_data.py).")

    # ------------------------------------------------------------ settings
    @property
    def fusion_mode(self) -> str:
        return str(self.cfg.get("fusion", "supervised"))

    @property
    def families(self) -> Tuple[str, ...]:
        return tuple(self.cfg.get("families", FAMILY_NAMES))

    def _opt(self, key, default):
        return self.cfg.get(key, default)

    def resolve_fusion_model(self, families: Optional[Sequence[str]] = None, use_gate: Optional[bool] = None,
                             fusion_model: Optional[str] = None) -> str:
        """Learner the supervised fusion will use: ``"hgb"``, ``"logistic"`` or ``"none"``.

        ``fusion_model`` (default: config ``fusion_model``, itself defaulting to
        ``auto``) is ``logistic``, ``hgb`` (gradient boosting when a model exists
        for these families, else logistic) or ``auto`` (gradient boosting only
        when calibration selected it, else logistic).
        """
        fm = str(fusion_model or self._opt("fusion_model", "auto")).lower()
        if fm not in FUSION_MODELS:
            raise ValueError(f"unknown fusion_model '{fm}' (expected one of {FUSION_MODELS})")
        families = tuple(families or self.families)
        use_gate = bool(self._opt("use_gate", True) if use_gate is None else use_gate)
        tag = model_tag(families, use_gate)
        if fm == "hgb" or (fm == "auto" and self.cal.hgb_selected(tag)):
            if self.cal.hgb_estimator(tag) is not None:
                return "hgb"
        return "logistic" if tag in self.cal.models else "none"

    # ------------------------------------------------------------ features
    def compute_features(self, pp: PreprocessedImage) -> Tuple[Dict[str, FeatureResult], np.ndarray]:
        feats = extract_all(pp, self.cfg.get("features", {}), self.cal.norm_table, self.cal.sub_weights,
                            families=FAMILY_NAMES)
        gate = texture_gate(pp, self.cfg.get("gate", {}))
        return feats, gate

    # ------------------------------------------------------------ fusion
    def fuse(self, feats: Mapping[str, FeatureResult], gate: np.ndarray, pp: PreprocessedImage,
             mode: Optional[str] = None, families: Optional[Sequence[str]] = None,
             use_gate: Optional[bool] = None, use_guided: Optional[bool] = None,
             fusion_model: Optional[str] = None
             ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], Dict[str, float]]:
        mode = mode or self.fusion_mode
        families = tuple(families or self.families)
        use_gate = bool(self._opt("use_gate", True) if use_gate is None else use_gate)
        use_guided = bool(self._opt("use_guided_filter", True) if use_guided is None else use_guided)
        gated = tuple(self._opt("gated_families", GATED_FAMILIES_DEFAULT))
        qmap = None      # quantile map of the gradient-boosted model, applied after the guided filter
        domains = {}
        for fam in families:
            d = feats[fam].domain
            domains[fam] = d * gate if (use_gate and fam in gated) else d
        weights: Dict[str, float] = {}
        if mode.startswith("individual"):
            fam = mode.split(":", 1)[1] if ":" in mode else families[0]
            d = feats[fam].domain
            s_raw = d * gate if (use_gate and fam in gated) else d
            weights = {fam: 1.0}
        elif mode == "entropy":
            s_raw, weights = entropy_variance_fusion(domains)
        elif mode == "supervised":
            tag = model_tag(families, use_gate)
            model = self.cal.models.get(tag)
            learner = self.resolve_fusion_model(families, use_gate, fusion_model)
            requested = str(fusion_model or self._opt("fusion_model", "auto")).lower()
            if requested == "hgb" and learner != "hgb":
                warnings.warn(f"no gradient-boosted model for '{tag}', using the logistic model")
            if learner == "hgb":
                meta = self.cal.hgb[tag]
                # first stage, then (only when the calibration record has them) the stacked second stage and
                # the High-regime classifier; a record without upgrades is the single-model prediction
                s_raw = hgb_predict(meta, self.cal.hgb_models(tag), feats, gate, pp, families, use_gate, gated,
                                    use_stack=bool(self._opt("use_stack", True)),
                                    use_tail=bool(self._opt("use_tail", True)))
                if meta.get("quantile_map") and bool(self._opt("use_quantile_map", True)):
                    qmap = meta["quantile_map"]
                weights = {"hgb": 1.0}
            elif model is None:
                warnings.warn(f"no supervised model for '{tag}', using entropy fusion")
                s_raw, weights = entropy_variance_fusion(domains)
            else:
                cols = design_columns(feats, gate, families, use_gate, tuple(model["ctx_sigmas"]), gated)
                z = np.full(gate.shape, model["intercept"], np.float64)
                for name, mu, sd, w in zip(model["names"], model["mean"], model["std"], model["coef"]):
                    if w != 0.0:
                        z += w * (cols[name] - mu) / sd
                s_raw = _sigmoid(z).astype(np.float32)
                weights = {n: w for n, w in zip(model["names"], model["coef"]) if w != 0.0}
        else:
            raise ValueError(f"unknown fusion mode {mode}")
        s_raw = np.clip(s_raw, 0, 1).astype(np.float32)
        if use_guided:
            s = multiscale_guided_refine(s_raw, structure_guide(pp), tuple(self._opt("guided_radii", (4, 8, 16))),
                                         float(self._opt("guided_eps", 1e-3)))
        else:
            s = s_raw
        if qmap is not None:
            s = apply_quantile_map(s, qmap, self._opt("quantile_map_strength", None))
        return s, s_raw, domains, weights

    # ------------------------------------------------------------ public API
    def analyze(self, img: np.ndarray, pp: Optional[PreprocessedImage] = None, **fuse_kw) -> SeverityResult:
        pp = pp or preprocess(img, **self.cfg.get("preprocess", {}))
        feats, gate = self.compute_features(pp)
        s, s_raw, domains, weights = self.fuse(feats, gate, pp, **fuse_kw)
        rp = self.cfg.get("regimes", {})
        regimes = partition(s, float(rp.get("tau1", 0.25)), float(rp.get("tau2", 0.60)),
                            float(rp.get("delta", 0.08)), str(rp.get("transition", "raised_cosine")),
                            bool(rp.get("adaptive", False)))
        return SeverityResult(s, s_raw, domains, gate, regimes, feats, pp, weights)

    def regimes_for(self, s: np.ndarray) -> RegimeMaps:
        rp = self.cfg.get("regimes", {})
        return partition(s, float(rp.get("tau1", 0.25)), float(rp.get("tau2", 0.60)),
                         float(rp.get("delta", 0.08)), str(rp.get("transition", "raised_cosine")),
                         bool(rp.get("adaptive", False)))


def entropy_variance_fusion(domains: Mapping[str, np.ndarray], bins: int = 20
                            ) -> Tuple[np.ndarray, Dict[str, float]]:
    """Unsupervised adaptive entropy–variance weighting (see module docstring)."""
    names = list(domains.keys())
    if len(names) == 1:
        return domains[names[0]], {names[0]: 1.0}
    flat = np.stack([domains[n].ravel()[::4] for n in names], 0)
    std = flat.std(1)
    ent = np.zeros(len(names))
    for i, v in enumerate(flat):
        h, _ = np.histogram(v, bins=bins, range=(0, 1))
        p = h / max(h.sum(), 1)
        ent[i] = -(p[p > 0] * np.log(p[p > 0])).sum() / np.log(bins)
    corr = np.corrcoef(flat) if np.all(std > 1e-8) else np.eye(len(names))
    corr = np.nan_to_num(corr)
    red = (np.abs(corr).sum(1) - 1.0) / (len(names) - 1)
    w = std * (1.0 - ent + 0.05) * (1.0 - red + 0.05) + 1e-6
    w = w / w.sum()
    s = np.zeros_like(domains[names[0]])
    for wi, n in zip(w, names):
        s += wi * domains[n]
    return s.astype(np.float32), {n: float(wi) for n, wi in zip(names, w)}


# ==========================================================================
# Calibration fitting
# ==========================================================================
def fit_normalization(raw_samples: Sequence[Mapping[str, np.ndarray]], targets: Sequence[np.ndarray],
                      clean_thr: float = 0.05, severe_thr: float = 0.5, subsample: int = 3) -> Tuple[Dict, Dict]:
    """Fit absolute normalisation ``(lo, hi)`` and AUROC-based sub-feature weights.

    ``lo`` = median on clean pixels, ``hi`` = 85th (or 15th, if the cue is
    empirically anti-correlated) percentile on severe pixels.  The in-family
    weight of each sub-feature is :math:`\\max(\\mathrm{AUROC}-0.5, 0)`.
    Maps are read on every ``subsample``-th row and column; pass ``subsample=1``
    when the maps given were already subsampled (streaming calibration).
    """
    from sklearn.metrics import roc_auc_score
    keys = list(raw_samples[0].keys())
    q = int(subsample)
    y = np.concatenate([t[::q, ::q].ravel() for t in targets])
    table, weights = {}, {}
    for k in keys:
        v = np.concatenate([r[k][::q, ::q].ravel() for r in raw_samples])
        clean, severe = v[y < clean_thr], v[y > severe_thr]
        if len(clean) < 10 or len(severe) < 10:
            table[k] = (float(np.percentile(v, 5)), float(np.percentile(v, 95)))
            weights[k] = 1.0
            continue
        lo = float(np.median(clean))
        if np.median(severe) >= lo:
            hi = float(np.percentile(severe, 85))
        else:
            hi = float(np.percentile(severe, 15))
        table[k] = (lo, hi)
        auc = roc_auc_score(y > 0.25, v)
        weights[k] = float(max(abs(auc - 0.5), 0.0))
    return table, weights


def fit_supervised(design_samples: Sequence[Mapping[str, np.ndarray]], targets: Sequence[np.ndarray],
                   Cs: Sequence[float] = (0.003, 0.01, 0.03, 0.1), n_folds: int = 3,
                   pixels_per_image: int = 1500, seed: int = 0, ctx_sigmas=(8.0, 24.0),
                   n_jobs: int = -1, groups: Optional[Sequence] = None, cv_log: Optional[List[Dict]] = None,
                   purpose: str = "logistic C") -> Dict:
    """Soft-label L1 logistic regression with grouped cross-validation over ``C``.

    Pixels are sampled *uniformly* per image so that the fitted intercept is
    not biased towards contamination (stratified sampling inflates the
    predicted severity of clean regions, which the restoration then alters).

    ``groups`` gives one label per image (its source photograph); the folds of
    the ``C`` search then never split a label (:func:`grouped_cv_splits`).
    Without labels, or with fewer than two distinct ones, the folds are
    grouped by image as in earlier versions.
    """
    from joblib import Parallel, delayed
    rng = np.random.default_rng(seed)
    names = list(design_samples[0].keys())
    Xs, ys, gs = [], [], []
    for i, (cols, t) in enumerate(zip(design_samples, targets)):
        n = t.size
        idx = rng.choice(n, size=min(pixels_per_image, n), replace=False)
        Xs.append(np.stack([cols[k].ravel()[idx] for k in names], 1))
        ys.append(t.ravel()[idx])
        gs.append(np.full(len(idx), i))
    X = np.concatenate(Xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    g = np.concatenate(gs)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xn = (X - mu) / sd

    if groups is not None and len(groups) != len(design_samples):
        raise ValueError("groups must have one label per image")
    by_source = groups is not None and len({str(v) for v in groups}) >= 2
    if by_source:
        folds = [val for _, val in grouped_cv_splits(groups, n_folds, purpose, cv_log)]
    else:
        img_ids = np.unique(g)
        rng.shuffle(img_ids)
        folds = np.array_split(img_ids, n_folds)
    jobs = [(C, f) for C in Cs for f in folds]

    def cv_job(C, f):
        te = np.isin(g, f)
        m = _fit_soft_logistic(Xn[~te], y[~te], C)
        p = np.clip(m.predict_proba(Xn[te])[:, 1], 1e-6, 1 - 1e-6)
        return C, float(-np.mean(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)))

    res = Parallel(n_jobs=n_jobs)(delayed(cv_job)(C, f) for C, f in jobs)
    cv = {C: float(np.mean([l for c, l in res if c == C])) for C in Cs}
    best_c = min(cv, key=cv.get)
    m = _fit_soft_logistic(Xn, y, best_c)
    return {"names": names, "mean": mu.tolist(), "std": sd.tolist(), "coef": m.coef_[0].tolist(),
            "intercept": float(m.intercept_[0]), "C": float(best_c), "cv_logloss": {str(k): v for k, v in cv.items()},
            "ctx_sigmas": list(ctx_sigmas), "n_train_pixels": int(len(y)),
            "cv_grouping": "transmission source" if by_source else "image"}


def _fit_soft_logistic(Xa: np.ndarray, ya: np.ndarray, C: float):
    r"""Cross-entropy with continuous targets via the duplicated-sample identity
    :math:`\mathrm{CE}(s, p) = s\,\ell(1, p) + (1-s)\,\ell(0, p)`."""
    from sklearn.linear_model import LogisticRegression
    Xd = np.concatenate([Xa, Xa])
    yd = np.concatenate([np.ones(len(ya)), np.zeros(len(ya))])
    wd = np.concatenate([ya, 1 - ya]) + 1e-6
    m = LogisticRegression(l1_ratio=1.0, C=C, solver="saga", max_iter=400, tol=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xd, yd, sample_weight=wd)
    return m


# ==========================================================================
# Gradient-boosted fusion (full five-family models)
# ==========================================================================
def soft_logloss(y: np.ndarray, p: np.ndarray, eps: float = 1e-3) -> float:
    """Cross-entropy of predictions ``p`` against soft targets ``y`` (``p`` clipped to ``[eps, 1-eps]``).

    The clip is wider than the logistic model's own CV clip (1e-6) because a
    squared-error regressor may output exactly 0 or 1 after clipping to ``[0, 1]``.
    """
    p = np.clip(np.asarray(p, np.float64), eps, 1.0 - eps)
    y = np.asarray(y, np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fusion_cv_metrics(y: np.ndarray, p: np.ndarray, fp_weight: float = 1.0) -> Dict[str, float]:
    """Held-out metrics of a fusion model and the selection score ``logloss + fp_weight * fp_rate``.

    ``fp_rate`` is the clean-pixel false-positive rate (:func:`rsgar.evaluation.metrics.clean_fp_rate`):
    the fraction of pixels with oracle severity < 0.1 whose estimate exceeds 0.17.
    With no clean pixel in the fold it contributes 0 to the score.
    """
    p = np.clip(np.asarray(p, np.float64), 0.0, 1.0)
    y = np.asarray(y, np.float64)
    ll = soft_logloss(y, p)
    fp = clean_fp_rate(p, y)
    plcc = float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-9 and y.std() > 1e-9 else float("nan")
    return {"logloss": ll, "fp_rate": fp, "rmse": float(np.sqrt(np.mean((p - y) ** 2))), "plcc": plcc,
            "score": ll + float(fp_weight) * (fp if np.isfinite(fp) else 0.0)}


def _mean_metrics(per_fold: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    out = {}
    for k in per_fold[0]:
        v = np.asarray([f[k] for f in per_fold], np.float64)
        out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    return out


def _stack_design(design_samples: Sequence[Mapping[str, np.ndarray]], targets: Sequence[np.ndarray],
                  names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = [np.stack([np.asarray(cols[k]).ravel() for k in names], 1) for cols in design_samples]
    ys = [np.asarray(t).ravel() for t in targets]
    img = np.concatenate([np.full(len(y), i) for i, y in enumerate(ys)])
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float64), img


def tail_weighting(opt: Mapping) -> Tuple[float, float]:
    """``(high_weight, threshold)`` of the severity-weighted regressor fits; weight 1 when that is off."""
    tail = opt.get("tail", {}) or {}
    thr = float(tail["threshold"]) if tail.get("threshold") is not None else DEFAULT_HIGH_THR
    on = bool(tail.get("enabled", False)) and str(tail.get("mode", "classifier")).lower() in ("weights", "both")
    hw = float(tail.get("high_weight", 1.0)) if on else 1.0
    if hw <= 0:
        raise ValueError("severity.hgb.tail.high_weight must be positive")
    return hw, thr


def fit_weighted(model, x: np.ndarray, y: np.ndarray, clean_weight: float = 1.0, high_weight: float = 1.0,
                 high_thr: float = DEFAULT_HIGH_THR, labels: Optional[np.ndarray] = None):
    """Fit ``model`` on ``(x, labels or y)`` with the clean-pixel and High-pixel sample weights.

    Pixels with soft target ``y`` < 0.1 weigh ``clean_weight`` (predicting severity where there is none
    costs more), pixels with ``y >= high_thr`` weigh ``high_weight`` (missing a truly severe pixel costs
    more), all others 1.  Integer weights are applied by repeating rows, which gives the same weighted loss
    and avoids scikit-learn's weighted-quantile binning (measured at ~17x the fit time);
    ``min_samples_leaf`` then counts the repeated rows.  Non-integer weights use ``sample_weight``.
    ``labels`` replaces ``y`` as the fitted response (the 0/1 labels of the High-regime classifier).
    """
    cw, hw = float(clean_weight), float(high_weight)
    if cw <= 0 or hw <= 0:
        raise ValueError("clean_weight must be positive" if cw <= 0 else "high_weight must be positive")
    y = np.asarray(y)
    resp = y if labels is None else np.asarray(labels)
    w = np.where(y < CLEAN_ORACLE_THR, cw, 1.0)
    if hw != 1.0:
        w = np.where(y >= high_thr, hw, w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cw.is_integer() and hw.is_integer():
            rep = np.repeat(np.arange(len(y)), w.astype(int))
            model.fit(x[rep], resp[rep])
        else:
            model.fit(x, resp, sample_weight=w)
    return model


BOOST_BACKENDS = ("sklearn", "xgboost")


def boost_backend(options: Optional[Mapping] = None) -> Dict:
    """Gradient-boosting backend from ``severity.hgb`` (``backend``, ``device``, ``max_bin``, ``n_jobs``).

    ``sklearn`` (the default, and what every calibration before this option used) fits scikit-learn's
    ``HistGradientBoosting*``.  ``xgboost`` fits XGBoost ``hist`` trees with the same hyper-parameters
    (:class:`XGBoostTrees`), on ``device`` ``cuda`` (default) or ``cpu``; it needs the ``xgboost`` package.
    The two backends do not give identical models, so a calibration records the backend it used.
    """
    o = dict(options or {})
    name = str(o.get("backend", "sklearn")).lower()
    if name not in BOOST_BACKENDS:
        raise ValueError(f"severity.hgb.backend must be one of {BOOST_BACKENDS}, got {name!r}")
    if name == "sklearn":
        return {"backend": "sklearn"}
    dev = str(o.get("device", "cuda")).lower()
    if dev != "cpu" and not (dev == "cuda" or dev.startswith("cuda:")):
        raise ValueError(f"severity.hgb.device must be cuda, cuda:<n> or cpu, got {dev!r}")
    n_jobs = int(o.get("n_jobs", 4))
    if n_jobs < 1:
        raise ValueError("severity.hgb.n_jobs must be at least 1")
    return {"backend": "xgboost", "device": dev, "max_bin": int(o.get("max_bin", 256)), "n_jobs": n_jobs}


class XGBoostTrees:
    """Gradient-boosted trees fitted by XGBoost (``tree_method="hist"``), optionally on a CUDA GPU.

    It offers the part of the scikit-learn ``HistGradientBoosting*`` interface the severity fusion uses:
    ``fit(x, y, sample_weight=None)``, ``predict``, ``staged_predict``, :meth:`predict_at` and, for the
    classifier, ``predict_proba``.  Hyper-parameters map one to one where the two libraries agree:

    * ``max_leaf_nodes`` -> ``max_leaves`` with ``grow_policy="lossguide"`` and no depth limit (best-first
      growth, as scikit-learn's);
    * ``learning_rate`` -> ``eta``; ``max_iter`` -> boosting rounds; ``l2_regularization`` -> ``lambda``
      (both shrink a leaf value to ``-G / (H + l2)``);
    * ``min_samples_leaf`` -> ``min_child_weight``, a minimum *hessian sum* per leaf.  For the squared-error
      regressor fitted on unit-weight (repeated) rows the hessian of a row is 1, so this is the same row
      count.  For the log-loss classifier the hessian of a row is ``p (1 - p) <= 1/4``; it uses
      ``min_samples_leaf / 4``, which equals the row count at ``p = 1/2`` and is stricter elsewhere.

    The initial prediction is XGBoost's own estimate of the intercept (the weighted mean for squared error,
    the log-odds of the weighted mean for log-loss), as scikit-learn's baseline.  Histogram binning
    (``max_bin`` quantile bins) differs in detail from scikit-learn's 255 bins, so the fitted models are
    close but not identical.

    Training runs on ``device``.  Prediction runs on ``predict_device`` (initially ``device``).  A pickled
    model (the joblib files of a calibration and the copies sent to worker processes) keeps it, and
    :meth:`to_cpu` sets it to ``cpu``.  :meth:`SeverityCalibration.to_json` stores CPU models, so loading a
    calibration never needs a GPU.  Prediction falls back to the CPU if the GPU cannot be used.
    """

    def __init__(self, params: Mapping, seed: int = 0, classifier: bool = False, device: str = "cuda",
                 max_bin: int = 256, n_jobs: int = 4):
        self.params = {k: params[k] for k in HGB_PARAM_KEYS}
        self.seed, self.classifier = int(seed), bool(classifier)
        self.device, self.predict_device = str(device), str(device)
        self.max_bin, self.n_jobs = int(max_bin), int(n_jobs)
        self._booster = None
        self.n_iter_ = 0

    # ------------------------------------------------------------------ fitting
    def xgb_params(self) -> Dict:
        p = self.params
        msl = float(p["min_samples_leaf"])
        return {"tree_method": "hist", "device": self.device, "grow_policy": "lossguide", "max_depth": 0,
                "max_leaves": int(p["max_leaf_nodes"]), "eta": float(p["learning_rate"]),
                "lambda": float(p["l2_regularization"]), "alpha": 0.0, "gamma": 0.0,
                "min_child_weight": msl / 4.0 if self.classifier else msl, "max_bin": self.max_bin,
                "objective": "binary:logistic" if self.classifier else "reg:squarederror",
                "seed": self.seed, "nthread": self.n_jobs, "verbosity": 1}

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "XGBoostTrees":
        import xgboost as xgb
        y = np.asarray(y, np.float32)
        if self.classifier and not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("the XGBoost classifier needs 0/1 labels")
        dtrain = xgb.QuantileDMatrix(np.ascontiguousarray(x, np.float32), label=y, weight=sample_weight,
                                     max_bin=self.max_bin)
        self._booster = xgb.train(self.xgb_params(), dtrain, num_boost_round=int(self.params["max_iter"]))
        self.n_iter_ = int(self.params["max_iter"])
        if self.classifier:
            self.classes_ = np.array([0, 1])
        self._set_booster_device(self.predict_device)
        return self

    # ------------------------------------------------------------------ prediction
    def _set_booster_device(self, device: str) -> None:
        if self._booster is not None:
            self._booster.set_param({"device": device, "nthread": self.n_jobs})

    def to_cpu(self) -> "XGBoostTrees":
        """Predict on the CPU from now on (also after pickling)."""
        self.predict_device = "cpu"
        self._set_booster_device("cpu")
        return self

    def _raw(self, x: np.ndarray, n_iter: Optional[int] = None) -> np.ndarray:
        import xgboost as xgb
        if self._booster is None:
            raise RuntimeError("XGBoostTrees.predict before fit")
        k = self.n_iter_ if n_iter is None else int(n_iter)
        if not 1 <= k <= self.n_iter_:
            raise ValueError(f"iteration {k} outside 1..{self.n_iter_}")
        x = np.ascontiguousarray(x, np.float32)
        if self.predict_device == "cpu":
            return self._booster.inplace_predict(x, iteration_range=(0, k))
        try:   # a DMatrix avoids XGBoost's device-mismatch fallback warning of inplace_predict on host data
            return self._booster.predict(xgb.DMatrix(x), iteration_range=(0, k))
        except Exception as e:  # no usable GPU in this process: predict on the CPU from now on
            warnings.warn(f"RSGAR: XGBoost prediction on {self.predict_device} failed ({e!r}); using the CPU")
            self.to_cpu()
            return self._booster.inplace_predict(x, iteration_range=(0, k))

    def predict(self, x: np.ndarray) -> np.ndarray:
        p = np.asarray(self._raw(x), np.float64)
        return (p >= 0.5).astype(int) if self.classifier else p

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not self.classifier:
            raise AttributeError("predict_proba is only defined for the classifier")
        p = np.asarray(self._raw(x), np.float64)
        return np.column_stack([1.0 - p, p])

    def predict_at(self, x: np.ndarray, iters: Sequence[int]) -> Dict[int, np.ndarray]:
        """Predictions after each number of boosting rounds in ``iters`` (regressor values / probabilities)."""
        return {int(k): np.asarray(self._raw(x, int(k)), np.float64) for k in iters}

    def staged_predict(self, x: np.ndarray):
        """scikit-learn's staged predictions (one per boosting round); :meth:`predict_at` is the fast path."""
        for k in range(1, self.n_iter_ + 1):
            yield np.asarray(self._raw(x, k), np.float64)

    # ------------------------------------------------------------------ pickling
    def __getstate__(self) -> Dict:
        state = {k: v for k, v in self.__dict__.items() if k != "_booster"}
        state["_booster_raw"] = None if self._booster is None else bytes(self._booster.save_raw("ubj"))
        return state

    def __setstate__(self, state: Mapping) -> None:
        state = dict(state)
        raw = state.pop("_booster_raw", None)
        self.__dict__.update(state)
        self._booster = None
        if raw is not None:
            import xgboost as xgb
            self._booster = xgb.Booster(model_file=bytearray(raw))
            self._set_booster_device(self.predict_device)


def _xgboost_version() -> str:
    import xgboost
    return str(xgboost.__version__)


def cpu_models(obj):
    """``obj`` with every :class:`XGBoostTrees` in it (directly or as a dict value) set to predict on the CPU."""
    if isinstance(obj, XGBoostTrees):
        return obj.to_cpu()
    if isinstance(obj, dict):
        for v in obj.values():
            cpu_models(v)
    return obj


def staged_predictions(model, x: np.ndarray, iters: Sequence[int]) -> Dict[int, np.ndarray]:
    """Predictions of ``model`` after each number of rounds in ``iters`` (fast path for :class:`XGBoostTrees`)."""
    if hasattr(model, "predict_at"):
        return model.predict_at(x, iters)
    want, out = set(int(k) for k in iters), {}
    for k, p in enumerate(model.staged_predict(x), 1):
        if k in want:
            out[k] = p
        if len(out) == len(want):
            break
    return out


def make_hgb(params: Mapping, seed: int = 0, classifier: bool = False, boost: Optional[Mapping] = None):
    """Gradient-boosting regressor (squared error) or classifier (log-loss) without early stopping.

    ``boost`` is a :func:`boost_backend` record; ``None`` or ``{"backend": "sklearn"}`` gives scikit-learn's
    ``HistGradientBoosting*``, ``{"backend": "xgboost", ...}`` an :class:`XGBoostTrees`.
    """
    if boost is not None and boost.get("backend", "sklearn") == "xgboost":
        return XGBoostTrees(params, seed, classifier, device=boost.get("device", "cuda"),
                            max_bin=int(boost.get("max_bin", 256)), n_jobs=int(boost.get("n_jobs", 4)))
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    kw = dict(learning_rate=float(params["learning_rate"]), max_iter=int(params["max_iter"]),
              max_leaf_nodes=int(params["max_leaf_nodes"]), min_samples_leaf=int(params["min_samples_leaf"]),
              l2_regularization=float(params["l2_regularization"]), early_stopping=False, random_state=seed)
    if classifier:
        return HistGradientBoostingClassifier(loss="log_loss", **kw)
    return HistGradientBoostingRegressor(loss="squared_error", **kw)


HGB_PARAM_KEYS = ("max_leaf_nodes", "learning_rate", "min_samples_leaf", "l2_regularization", "max_iter")


def fit_tail_classifier(x: np.ndarray, y: np.ndarray, options: Mapping, clean_weight: float = 1.0, seed: int = 0,
                        min_class: int = 10, boost: Optional[Mapping] = None) -> Tuple[Optional[object], Optional[Dict]]:
    """High-regime classifier :math:`P(S_{GT} \\ge \\tau \\mid \\cdot)` and its record, or ``(None, None)``.

    ``HistGradientBoostingClassifier`` (log-loss) on the 0/1 labels ``y >= threshold`` with the clean-pixel
    weight of the regressor.  ``level`` (the value the combination pulls confident pixels up to,
    :func:`combine_tail`) is the mean target of the High pixels of *these* training rows unless configured.
    Returns ``(None, None)`` when either class has fewer than ``min_class`` rows.  ``boost``: the
    :func:`boost_backend` record (default scikit-learn).
    """
    thr = float(options["threshold"]) if options.get("threshold") is not None else DEFAULT_HIGH_THR
    y = np.asarray(y, np.float64)
    high = y >= thr
    if high.sum() < min_class or (~high).sum() < min_class:
        return None, None
    params = {k: options[k] for k in HGB_PARAM_KEYS}
    clf = fit_weighted(make_hgb(params, seed, classifier=True, boost=boost), x, y, clean_weight, 1.0, thr,
                       labels=high.astype(int))
    level = float(options["level"]) if options.get("level") is not None else float(y[high].mean())
    p_lo, p_hi = float(options.get("p_lo", 0.3)), float(options.get("p_hi", 0.7))
    if not 0.0 <= p_lo < p_hi <= 1.0:
        raise ValueError("severity.hgb.tail needs 0 <= p_lo < p_hi <= 1")
    return clf, {"mode": str(options.get("mode", "classifier")), "threshold": thr, "p_lo": p_lo, "p_hi": p_hi,
                 "level": level, "params": params, "clean_weight": float(clean_weight),
                 "high_share": float(high.mean())}


def fit_hgb(design_samples: Sequence[Mapping[str, np.ndarray]], targets: Sequence[np.ndarray],
            groups: Optional[Sequence] = None, logistic: Optional[Mapping] = None,
            options: Optional[Mapping] = None, ctx_sigmas=(8.0, 24.0), seed: int = 0, n_jobs: int = 1,
            names: Optional[Sequence[str]] = None, cv_log: Optional[List[Dict]] = None,
            purpose: str = "gradient-boosting grid") -> Tuple[Dict, object]:
    """Gradient-boosted severity fusion with source-grouped model selection.

    Parameters
    ----------
    design_samples, targets
        Per image: the named design columns :math:`\\phi` (already sampled to the
        calibration pixels) and the soft oracle targets – the same inputs as
        :func:`fit_supervised`.
    groups
        One label per image (its source photograph).  Folds never split a
        label; without labels every image is its own group.
    logistic
        The fitted logistic model of the same tag.  When given, it is refitted
        on the same folds (at its selected ``C``) and the two learners are
        compared.
    options
        Overrides of :data:`HGB_DEFAULTS` (grid, ``fp_weight``, ``cv_folds``).  With
        ``tail.enabled`` and ``tail.mode`` ``weights`` or ``both``, pixels with target
        >= ``tail.threshold`` additionally weigh ``tail.high_weight`` in every fit
        (:func:`fit_weighted`); the selection metrics stay unweighted.
    names
        Design columns of the model, in order (default: the logistic model's
        columns, else every column of ``design_samples``).  Calibration passes
        the family columns followed by the filter-bank columns when those are
        enabled; the logistic model is then still compared on its own columns.

    Learner
        ``HistGradientBoostingRegressor(loss="squared_error")`` on the soft
        targets; predictions are clipped to ``[0, 1]``.  Clean pixels (target
        < 0.1) receive the sample weight ``clean_weight`` (a grid value >= 1),
        which raises the cost of predicting severity where there is none.
        Integer weights are applied by repeating the clean rows, which gives
        the same weighted squared-error loss (``min_samples_leaf`` then counts
        the repeated rows) and avoids scikit-learn's weighted-quantile binning,
        measured here at ~17x the fit time; non-integer weights use
        ``sample_weight``.  ``severity.hgb.backend: xgboost`` fits the same
        model with XGBoost (:class:`XGBoostTrees`, on the GPU by default);
        the metadata then records ``boost_backend``.

    Selection (calibration data only)
        Every grid point is fitted on K-1 source-grouped folds and evaluated on
        the held-out fold (:func:`fusion_cv_metrics`).  The selection metric is
        ``score = logloss + fp_weight * fp_rate`` where ``fp_rate`` is the
        clean-pixel false-positive rate.  Because a model that simply predicts
        low severity everywhere lowers ``fp_rate``, the score is only compared
        between models of comparable fit:

        1. *hyper-parameters* – among the grid points whose mean log-loss is
           within ``logloss_tolerance`` (relative, default 5 %) of the best
           log-loss on the grid, the one with the lowest mean score is refitted
           on all pixels;
        2. *learner* – the gradient-boosted model is marked ``selected`` only
           if (a) its mean score is lower than the logistic model's, (b) its
           score is lower in a strict majority of folds (a guard against the
           optimism of picking the best of many grid points) and (c) its mean
           log-loss is not higher than the logistic model's, i.e. it must not
           fit worse in order to produce fewer false positives.

        ``max_iter`` values share one fit per fold (staged predictions) and no
        internal early stopping is used, because scikit-learn's validation split
        is not grouped by source.

    Returns ``(metadata, estimator)``; the metadata is JSON-serialisable.
    """
    import sklearn

    opt = hgb_options(options)
    if names is not None:
        names = list(names)
    else:
        names = list(logistic["names"]) if logistic is not None else list(design_samples[0].keys())
    x, y, img = _stack_design(design_samples, targets, names)
    n_img = len(design_samples)
    grp = [str(g) for g in groups] if groups is not None else [f"image{i}" for i in range(n_img)]
    if len(grp) != n_img:
        raise ValueError("groups must have one label per image")
    splits = grouped_cv_splits(grp, int(opt["cv_folds"]), purpose, cv_log)
    n_folds = len(splits)
    if n_folds < 2:
        raise ValueError("gradient-boosted fusion needs at least two source groups for cross-validation")
    fold_of_img = np.zeros(n_img, int)
    for f, (_, val) in enumerate(splits):
        fold_of_img[val] = f
    fold = fold_of_img[img]
    fp_w = float(opt["fp_weight"])
    high_w, high_thr = tail_weighting(opt)
    iters = sorted({int(v) for v in np.atleast_1d(opt["max_iter"])})

    def as_list(key):
        return [v for v in np.atleast_1d(opt[key]).tolist()]

    boost = boost_backend(opt)

    def make(leaves, lr, msl, l2, n_iter):
        return make_hgb({"max_leaf_nodes": leaves, "learning_rate": lr, "min_samples_leaf": msl,
                         "l2_regularization": l2, "max_iter": n_iter}, seed, boost=boost)

    grid = list(itertools.product(as_list("max_leaf_nodes"), as_list("learning_rate"),
                                  as_list("min_samples_leaf"), as_list("l2_regularization"),
                                  as_list("clean_weight")))

    def fit_rows(m, rows, cw):
        """Fit ``m`` on ``rows`` with weight ``cw`` on the clean pixels (and the tail weight, if enabled)."""
        return fit_weighted(m, x[rows], y[rows], cw, high_w, high_thr)

    cand: Dict[Tuple, List[Dict[str, float]]] = {}
    for leaves, lr, msl, l2, cw in grid:
        for f in range(n_folds):
            te = fold == f
            m = fit_rows(make(leaves, lr, msl, l2, iters[-1]), ~te, cw)
            for k, p in sorted(staged_predictions(m, x[te], iters).items()):
                cand.setdefault((leaves, lr, msl, l2, cw, k), []).append(fusion_cv_metrics(y[te], p, fp_w))
    table = []
    for (leaves, lr, msl, l2, cw, k), per_fold in cand.items():
        table.append({"max_leaf_nodes": int(leaves), "learning_rate": float(lr), "min_samples_leaf": int(msl),
                      "l2_regularization": float(l2), "clean_weight": float(cw), "max_iter": int(k),
                      **_mean_metrics(per_fold), "per_fold": per_fold})
    tol = float(opt["logloss_tolerance"])
    ll_best = min(r["logloss"] for r in table)
    for r in table:
        r["admissible"] = bool(r["logloss"] <= ll_best * (1.0 + tol))
    best = min((r for r in table if r["admissible"]),
               key=lambda r: (r["score"], r["max_iter"], r["max_leaf_nodes"]))
    params = {k: best[k] for k in ("max_leaf_nodes", "learning_rate", "min_samples_leaf", "l2_regularization",
                                   "max_iter")}
    est = make(params["max_leaf_nodes"], params["learning_rate"], params["min_samples_leaf"],
               params["l2_regularization"], params["max_iter"])
    fit_rows(est, np.ones(len(y), bool), best["clean_weight"])

    cv = {"metric": "score = logloss + fp_weight * fp_rate (lower is better); fp_rate = fraction of pixels with "
                    f"oracle severity < {CLEAN_ORACLE_THR:g} whose estimate exceeds {CLEAN_FP_THR:g}",
          "grouping": "transmission source" if groups is not None else "image", "fp_weight": fp_w,
          "logloss_tolerance": tol, "grid_best_logloss": float(ll_best), "n_grid": len(table),
          "n_folds": n_folds,
          "folds": [{"fold": f, "n_images": int((fold_of_img == f).sum()),
                     "groups": sorted({g for g, ff in zip(grp, fold_of_img) if ff == f})} for f in range(n_folds)],
          "hgb": {k: v for k, v in best.items() if k not in params and k not in ("clean_weight", "admissible")}}
    selected, rule = False, "no logistic model to compare with: not selected"
    if logistic is not None:
        mu, sd = np.asarray(logistic["mean"]), np.asarray(logistic["std"])
        # the logistic model is refitted on its own columns (the boosted model may have more, e.g. filter bank)
        x_log = x if list(logistic["names"]) == names else _stack_design(design_samples, targets, logistic["names"])[0]
        xn = (x_log.astype(np.float64) - mu) / sd

        def log_job(f):
            te = fold == f
            m = _fit_soft_logistic(xn[~te], y[~te], float(logistic["C"]))
            return fusion_cv_metrics(y[te], m.predict_proba(xn[te])[:, 1], fp_w)

        if n_jobs == 1:
            per_fold = [log_job(f) for f in range(n_folds)]
        else:
            from joblib import Parallel, delayed
            per_fold = Parallel(n_jobs=n_jobs)(delayed(log_job)(f) for f in range(n_folds))
        cv["logistic"] = {**_mean_metrics(per_fold), "per_fold": per_fold, "C": float(logistic["C"])}
        wins = int(sum(h["score"] < l["score"] for h, l in zip(best["per_fold"], per_fold)))
        cv["hgb_fold_wins"] = wins
        selected = bool(best["score"] < cv["logistic"]["score"] and wins > n_folds / 2.0
                        and best["logloss"] <= cv["logistic"]["logloss"])
        rule = ("gradient boosting is selected when its mean cross-validated score is lower than the logistic "
                "model's, it is lower in a strict majority of the folds, and its mean log-loss is not higher "
                "than the logistic model's")
    cv["rule"] = rule
    meta = {"names": names, "ctx_sigmas": list(ctx_sigmas), "params": params,
            "clean_weight": float(best["clean_weight"]), "loss": "squared_error", "selected": selected, "cv": cv,
            **({"high_weight": high_w, "high_threshold": high_thr} if high_w != 1.0 else {}),
            "grid": [{k: v for k, v in r.items() if k != "per_fold"} for r in sorted(table, key=lambda r: r["score"])],
            "n_train_pixels": int(len(y)), "sklearn_version": sklearn.__version__,
            **({"boost_backend": {**boost, "xgboost_version": _xgboost_version()}}
               if boost["backend"] != "sklearn" else {})}
    return meta, est
