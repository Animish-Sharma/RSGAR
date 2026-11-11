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
from ..features._base import domain_map, normalize_subfeatures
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
}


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
    """

    norm_table: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    sub_weights: Dict[str, float] = field(default_factory=dict)
    models: Dict[str, Dict] = field(default_factory=dict)  # key: model tag -> params
    hgb: Dict[str, Dict] = field(default_factory=dict)     # key: model tag -> metadata (incl. "file")
    hgb_estimators: Dict[str, object] = field(default_factory=dict, repr=False, compare=False)
    base_dir: Optional[Path] = field(default=None, repr=False, compare=False)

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
            joblib.dump(est, path.parent / fname, compress=3)
            hgb_meta[tag] = {**meta, "file": fname}
        with open(path, "w") as f:
            json.dump({"norm_table": self.norm_table, "sub_weights": self.sub_weights,
                       "models": self.models, "hgb_models": hgb_meta}, f, indent=1)
        self.hgb, self.base_dir = hgb_meta, path.parent

    @classmethod
    def from_json(cls, path) -> "SeverityCalibration":
        with open(path) as f:
            d = json.load(f)
        return cls({k: tuple(v) for k, v in d["norm_table"].items()}, d.get("sub_weights", {}),
                   d.get("models", {}), d.get("hgb_models", {}) or {}, {}, Path(path).parent)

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
        self.hgb_estimators[tag] = est
        return est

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
                   gated_families: Sequence[str] = GATED_FAMILIES_DEFAULT) -> Dict[str, np.ndarray]:
    """Feature vector :math:`\\phi(\\mathbf{x})` as a dict of named maps."""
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
    return cols


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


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
                cols = design_columns(feats, gate, families, use_gate, tuple(meta["ctx_sigmas"]), gated)
                x = np.stack([cols[name].ravel() for name in meta["names"]], 1)
                s_raw = np.asarray(self.cal.hgb_estimator(tag).predict(x), np.float32).reshape(gate.shape)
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
                      clean_thr: float = 0.05, severe_thr: float = 0.5) -> Tuple[Dict, Dict]:
    """Fit absolute normalisation ``(lo, hi)`` and AUROC-based sub-feature weights.

    ``lo`` = median on clean pixels, ``hi`` = 85th (or 15th, if the cue is
    empirically anti-correlated) percentile on severe pixels.  The in-family
    weight of each sub-feature is :math:`\\max(\\mathrm{AUROC}-0.5, 0)`.
    """
    from sklearn.metrics import roc_auc_score
    keys = list(raw_samples[0].keys())
    y = np.concatenate([t[::3, ::3].ravel() for t in targets])
    table, weights = {}, {}
    for k in keys:
        v = np.concatenate([r[k][::3, ::3].ravel() for r in raw_samples])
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
                   n_jobs: int = -1) -> Dict:
    """Soft-label L1 logistic regression with grouped cross-validation over ``C``.

    Pixels are sampled *uniformly* per image so that the fitted intercept is
    not biased towards contamination (stratified sampling inflates the
    predicted severity of clean regions, which the restoration then alters).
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

    groups = np.unique(g)
    rng.shuffle(groups)
    folds = np.array_split(groups, n_folds)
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
            "ctx_sigmas": list(ctx_sigmas), "n_train_pixels": int(len(y))}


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


def fit_hgb(design_samples: Sequence[Mapping[str, np.ndarray]], targets: Sequence[np.ndarray],
            groups: Optional[Sequence] = None, logistic: Optional[Mapping] = None,
            options: Optional[Mapping] = None, ctx_sigmas=(8.0, 24.0), seed: int = 0, n_jobs: int = 1
            ) -> Tuple[Dict, object]:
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
        Overrides of :data:`HGB_DEFAULTS` (grid, ``fp_weight``, ``cv_folds``).

    Learner
        ``HistGradientBoostingRegressor(loss="squared_error")`` on the soft
        targets; predictions are clipped to ``[0, 1]``.  Clean pixels (target
        < 0.1) receive the sample weight ``clean_weight`` (a grid value >= 1),
        which raises the cost of predicting severity where there is none.
        Integer weights are applied by repeating the clean rows, which gives
        the same weighted squared-error loss (``min_samples_leaf`` then counts
        the repeated rows) and avoids scikit-learn's weighted-quantile binning,
        measured here at ~17x the fit time; non-integer weights use
        ``sample_weight``.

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
    from sklearn.ensemble import HistGradientBoostingRegressor
    import sklearn

    opt = {**HGB_DEFAULTS, **dict(options or {})}
    names = list(logistic["names"]) if logistic is not None else list(design_samples[0].keys())
    x, y, img = _stack_design(design_samples, targets, names)
    n_img = len(design_samples)
    grp = [str(g) for g in groups] if groups is not None else [f"image{i}" for i in range(n_img)]
    if len(grp) != n_img:
        raise ValueError("groups must have one label per image")
    fold_of_img = group_folds(grp, int(opt["cv_folds"]))
    n_folds = int(fold_of_img.max()) + 1
    if n_folds < 2:
        raise ValueError("gradient-boosted fusion needs at least two source groups for cross-validation")
    fold = fold_of_img[img]
    fp_w = float(opt["fp_weight"])
    clean = y < CLEAN_ORACLE_THR
    iters = sorted({int(v) for v in np.atleast_1d(opt["max_iter"])})

    def as_list(key):
        return [v for v in np.atleast_1d(opt[key]).tolist()]

    def make(leaves, lr, msl, l2, n_iter):
        return HistGradientBoostingRegressor(loss="squared_error", learning_rate=float(lr), max_iter=int(n_iter),
                                             max_leaf_nodes=int(leaves), min_samples_leaf=int(msl),
                                             l2_regularization=float(l2), early_stopping=False,
                                             random_state=seed)

    grid = list(itertools.product(as_list("max_leaf_nodes"), as_list("learning_rate"),
                                  as_list("min_samples_leaf"), as_list("l2_regularization"),
                                  as_list("clean_weight")))

    def fit_weighted(m, rows, cw):
        """Fit ``m`` on ``rows`` with weight ``cw`` on the clean pixels."""
        cw = float(cw)
        if cw <= 0:
            raise ValueError("clean_weight must be positive")
        xa, ya, ca = x[rows], y[rows], clean[rows]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if cw.is_integer():
                rep = np.repeat(np.arange(len(ya)), np.where(ca, int(cw), 1))
                m.fit(xa[rep], ya[rep])
            else:
                m.fit(xa, ya, sample_weight=np.where(ca, cw, 1.0))
        return m

    cand: Dict[Tuple, List[Dict[str, float]]] = {}
    for leaves, lr, msl, l2, cw in grid:
        for f in range(n_folds):
            te = fold == f
            m = fit_weighted(make(leaves, lr, msl, l2, iters[-1]), ~te, cw)
            for k, p in enumerate(m.staged_predict(x[te]), 1):
                if k in iters:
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
    fit_weighted(est, np.ones(len(y), bool), best["clean_weight"])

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
        xn = (x.astype(np.float64) - mu) / sd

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
            "grid": [{k: v for k, v in r.items() if k != "per_fold"} for r in sorted(table, key=lambda r: r["score"])],
            "n_train_pixels": int(len(y)), "sklearn_version": sklearn.__version__}
    return meta, est
