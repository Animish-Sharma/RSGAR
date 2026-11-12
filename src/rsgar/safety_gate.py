r"""Provable "do no harm" safety gate: conformal risk control, Learn-then-Test and harm certificates.

RSGAR always has a perfectly safe action: returning the input ``x`` unchanged never makes an image worse than
the input.  This module turns that *exact-safe fallback* into finite-sample guarantees for a gate that decides,
per image, per source or per pixel, whether to use the restoration ``r`` or to fall back to ``x``.  Everything
is pure NumPy / SciPy / scikit-learn on CPU.

Conventions
-----------
* ``ΔPSNR = PSNR(out, t) - PSNR(x, t)`` in dB (``t`` = ground truth); *harm at margin* :math:`\delta` is the
  event :math:`\Delta\mathrm{PSNR} < -\delta`.
* **Gate direction.** A *harm score* is larger when harm is more likely.  Every threshold gate in this module
  restores a unit **iff** ``score < tau`` (strict), so ``tau = -inf`` means "never restore" (the safe end) and
  ``tau = +inf`` means "always restore".  To gate pixels by severity ``S`` (restore where ``S`` is high), pass
  ``score = 1 - S``.
* **λ-grid convention of the general CRC** (:func:`crc_calibrate`).  The columns of the loss matrix are
  ordered from the most permissive parameter (column 0) to the safe end (last column), and every row is
  non-increasing along that order.  This is the ordering of Angelopoulos et al. with λ ascending (larger λ =
  more conservative).  For a threshold gate pass the thresholds in *descending* order ending with ``-inf``.
* **Units.** *Image level* treats images as the exchangeable units.  *Source level* (``groups``) treats each
  source photograph (all crops/composites made from it) as one unit whose loss is the mean loss of its images,
  so exchangeability is needed only across sources.  Synthetic calibration images that share a source are
  not exchangeable individually, so the source-level variants are the honest default for the RSGAR data.

Guarantees (all marginal over the joint draw of the calibration set and one test unit)
-------------------------------------------------------------------------------------
* **CRC** (Angelopoulos, Bates, Fisch, Lei, Schuster, *Conformal Risk Control*, ICLR 2024, arXiv
  2208.02814, Thm. 1): if the n calibration units and the test unit are exchangeable, every unit loss
  :math:`L_i(\lambda)` is non-increasing in λ, bounded by ``B`` and :math:`\le\alpha` at the safe end, then
  :math:`\mathbb E[L_{n+1}(\hat\lambda)] \le \alpha` for
  :math:`\hat\lambda = \inf\{\lambda : \tfrac{n}{n+1}\hat R_n(\lambda) + \tfrac{B}{n+1} \le \alpha\}`.
  The bound is tight to :math:`2B/(n+1)` for i.i.d. continuous losses (Thm. 2).  All gate losses below are 0
  at the safe end because the fallback is the input itself, which is what makes them monotone (the
  "exact-safe fallback" of Joshi et al., arXiv 2605.06479).
* **Rounding toward the safe end preserves validity.**  For monotone losses, any λ̂' at least as conservative
  as the continuum CRC solution has pointwise smaller test loss.  So a CRC solved on *any* grid containing
  the safe end, even a data-dependent one, is valid; a coarse grid only costs coverage.
* **Learn-then-Test** (Angelopoulos, Bates, Candès, Jordan, Lei, arXiv 2110.01052): for a non-monotone risk
  such as the conditional harm rate :math:`P(\text{harm}\mid\text{restored})`, the gate is certified with
  probability :math:`\ge 1-\delta` over an i.i.d. calibration draw.
* **Clopper–Pearson** certificates, as used by SafeRestore (Yang & Wang, arXiv 2609.03475), are exact
  one-sided binomial bounds for a gate frozen *before* the certification data are seen.

None of these guarantees transfers from synthetic to real photographs (that is not covariate shift); calibrate
on data exchangeable with the deployment data.  Validity never depends on the quality of the harm score.  A
weak score only lowers coverage, the fraction of images that are restored.

Main entry points
-----------------
:func:`clopper_pearson_upper`, :func:`clopper_pearson_interval`, :func:`crc_calibrate`, :func:`crc_gate`,
:func:`crc_gate_clustered`, :func:`crc_gate_db`, :func:`beta_roots`, :func:`beta_roots_from_stats`,
:func:`crc_beta`, :func:`crc_beta_clustered`, :func:`crc_pixel_gate`, :func:`ltt_conditional_gate`,
:func:`noninferiority_mean`, :func:`harm_rate_certificate`, :func:`resplit_validity`, :func:`harm_features`,
:class:`HarmScorer`, :func:`risk_coverage_curve`, :func:`augrc`, :func:`random_gate_curve`,
:func:`oracle_gate_curve`.  See ``docs/SAFETY_GATE.md`` for the derivations.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy import stats

from .evaluation.statistical_tests import bootstrap_ci, cluster_bootstrap_ci, cluster_means, cluster_sign_flip_test
from .utils import box, dx, dy, luminance

__all__ = [
    "CRCResult", "LTTResult", "clopper_pearson_upper", "clopper_pearson_interval", "crc_k", "crc_calibrate",
    "crc_gate", "crc_gate_clustered", "crc_gate_db", "restore_mask", "blend", "beta_sufficient_stats",
    "beta_roots_from_stats", "beta_roots", "crc_beta", "crc_beta_clustered", "pixel_damage", "crc_pixel_gate",
    "ltt_min_accepted", "ltt_conditional_gate", "noninferiority_mean", "harm_rate_certificate",
    "resplit_validity", "harm_features", "HarmScorer", "risk_coverage_curve", "augrc", "random_gate_curve",
    "oracle_gate_curve",
]

_TOL = 1e-9          # absolute tolerance on the CRC budget (sum scale); undoes float error in (n+1)*alpha
_INF = float("inf")
_NAN = float("nan")


# ==========================================================================================================
# Result containers
# ==========================================================================================================
@dataclass(frozen=True)
class CRCResult:
    r"""Outcome of a conformal-risk-control calibration.

    Attributes
    ----------
    lam : float
        The calibrated parameter λ̂: the threshold τ̂ of a gate (restore iff ``score < tau``), the blend
        strength β̂, or the chosen entry of the user's λ grid.  Also available as :attr:`threshold`.
    alpha : float
        Risk level, in the units of the (possibly normalised) loss.
    B : float
        Upper bound of the unit loss.
    n : int
        Number of calibration units (images, or sources for source-level calibration).
    loss_sum : float
        :math:`\sum_i L_i(\hat\lambda)` over the calibration units.
    admissible : bool
        ``False`` when no parameter satisfied the CRC inequality (this happens iff
        :math:`B/(n+1) > \alpha`).  λ̂ is then the safe end, i.e. the input is always returned.
    level : str
        ``"image"``, ``"source"`` or ``"general"``.
    coverage : float
        Fraction of calibration images (pixels for the pixel gate) that the gate restores at λ̂; NaN when not
        applicable (β gates, general CRC).
    scale : float
        Multiply normalised losses by ``scale`` to get physical units (``b_max`` dB for :func:`crc_gate_db`).
    extra : dict
        Method-specific diagnostics.
    """

    lam: float
    alpha: float
    B: float
    n: int
    loss_sum: float
    admissible: bool
    level: str = "general"
    coverage: float = _NAN
    scale: float = 1.0
    extra: Dict[str, object] = field(default_factory=dict)

    @property
    def threshold(self) -> float:
        """Alias of :attr:`lam`."""
        return self.lam

    @property
    def budget(self) -> float:
        r"""Largest allowed calibration loss sum, :math:`(n+1)\alpha - B`."""
        return (self.n + 1) * self.alpha - self.B

    @property
    def k(self) -> int:
        r""":math:`\lfloor (n+1)\alpha - B\rfloor`; for 0/1 losses with ``B = 1`` the number of tolerated
        harmful-and-restored calibration units (``-1`` = nothing admissible)."""
        return int(math.floor(self.budget + _TOL))

    @property
    def empirical_risk(self) -> float:
        r"""Calibration risk :math:`\hat R_n(\hat\lambda) = \text{loss\_sum}/n` (normalised units)."""
        return self.loss_sum / self.n if self.n > 0 else _NAN

    @property
    def adjusted_risk(self) -> float:
        r"""The CRC statistic :math:`\tfrac{n}{n+1}\hat R_n(\hat\lambda) + \tfrac{B}{n+1}` (:math:`\le\alpha`
        whenever :attr:`admissible`)."""
        return (self.loss_sum + self.B) / (self.n + 1)

    def as_dict(self) -> Dict[str, object]:
        """Plain-dict view including the derived quantities (and their ``*_scaled`` physical-unit versions)."""
        d: Dict[str, object] = {"lam": self.lam, "alpha": self.alpha, "B": self.B, "n": self.n,
                                "loss_sum": self.loss_sum, "admissible": self.admissible, "level": self.level,
                                "coverage": self.coverage, "scale": self.scale, "budget": self.budget, "k": self.k,
                                "empirical_risk": self.empirical_risk, "adjusted_risk": self.adjusted_risk}
        if self.scale != 1.0:
            d.update({"alpha_scaled": self.alpha * self.scale,
                      "empirical_risk_scaled": self.empirical_risk * self.scale,
                      "B_scaled": self.B * self.scale})
        d.update(self.extra)
        return d


@dataclass(frozen=True)
class LTTResult:
    r"""Outcome of :func:`ltt_conditional_gate`.

    Attributes
    ----------
    threshold : float
        Most permissive certified threshold τ̂ (restore iff ``score < tau``); ``-inf`` if nothing was certified.
    certified : bool
        Whether at least one threshold was certified.
    alpha, delta : float
        Target conditional harm rate and the allowed probability of a false certificate.
    n : int
        Number of calibration images.
    n_accepted, n_harmful : int
        Calibration images restored at τ̂ and, among them, the harmful ones.
    selective_risk : float
        ``n_harmful / n_accepted`` (NaN if nothing is restored).
    coverage : float
        ``n_accepted / n``.
    cp_upper : float
        One-sided :math:`(1-\delta)` Clopper–Pearson upper bound of the conditional harm rate at τ̂
        (:math:`\le\alpha` exactly when the binomial p-value is :math:`\le\delta`).
    grid, p_values, n_acc, n_harm : ndarray
        The tested sequence (conservative → permissive) with the binomial p-values and counts.
    fixed_grid : bool
        ``True`` when a user grid was given.  ``False`` means the data-driven default grid was used; see the
        assumptions in :func:`ltt_conditional_gate`.
    n_min : int
        Minimum number of accepted images for which a p-value can reach δ at all.
    """

    threshold: float
    certified: bool
    alpha: float
    delta: float
    n: int
    n_accepted: int
    n_harmful: int
    selective_risk: float
    coverage: float
    cp_upper: float
    grid: np.ndarray
    p_values: np.ndarray
    n_acc: np.ndarray
    n_harm: np.ndarray
    fixed_grid: bool
    n_min: int

    def as_dict(self) -> Dict[str, object]:
        """Scalar fields as a plain dict (the arrays are omitted)."""
        return {k: getattr(self, k) for k in ("threshold", "certified", "alpha", "delta", "n", "n_accepted",
                                              "n_harmful", "selective_risk", "coverage", "cp_upper",
                                              "fixed_grid", "n_min")}


# ==========================================================================================================
# Input helpers
# ==========================================================================================================
def _as_scores(x, name: str = "scores") -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).ravel()
    if np.isnan(a).any():
        raise ValueError(f"{name} must not contain NaN")
    return a


def _as_bool(x, n: int, name: str = "harm") -> np.ndarray:
    a = np.asarray(x).ravel()
    if len(a) != n:
        raise ValueError(f"{name} must have one entry per unit ({len(a)} != {n})")
    if a.dtype == bool:
        return a
    f = a.astype(np.float64)
    if not np.all((f == 0) | (f == 1)):
        raise ValueError(f"{name} must be boolean or 0/1 (pass harm = dpsnr < -delta, not the ΔPSNR values)")
    return f.astype(bool)


def _group_index(groups, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """``(labels, inverse)`` with ``inverse[i]`` the 0-based source index of unit ``i``."""
    g = np.asarray(groups)
    if g.ndim != 1 or len(g) != n:
        raise ValueError(f"groups must be 1-D with one label per image ({g.shape} vs {n})")
    if g.dtype.kind not in "biuUS":
        g = np.asarray([str(v) for v in g])
    names, inv = np.unique(g, return_inverse=True)
    return names, np.asarray(inv).ravel()


def _check_alpha(alpha: float, name: str = "alpha") -> float:
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"{name} must be in (0, 1), got {alpha}")
    return alpha


def _desc_grid(values) -> np.ndarray:
    """Unique thresholds in descending order, always containing ``+inf`` (first) and ``-inf`` (last)."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[~np.isnan(v)]
    return np.unique(np.concatenate([[-_INF], v, [_INF]]))[::-1]


def _crc_select(loss_sums: np.ndarray, n_units: int, alpha: float, B: float) -> Tuple[int, bool]:
    r"""Index of λ̂ on a grid ordered permissive → safe.

    Returns the smallest ``j`` such that every ``j' >= j`` satisfies
    :math:`\sum_i L_i(\lambda_{j'}) + B \le (n+1)\alpha`.  For non-increasing loss sums this is exactly
    CRC's :math:`\inf\{\lambda : \cdot\}`; otherwise it is the conservative choice.  If even the safe end
    fails (:math:`B > (n+1)\alpha`) the safe end is returned with ``admissible=False``.
    """
    ok = np.asarray(loss_sums, dtype=np.float64) + B <= (n_units + 1) * alpha + _TOL
    bad = np.flatnonzero(~ok)
    j = 0 if bad.size == 0 else int(bad[-1]) + 1
    if j >= len(ok):
        return len(ok) - 1, False
    return j, True


def _threshold_gate_crc(scores: np.ndarray, weights: np.ndarray, n_units: int, alpha: float, B: float,
                        grid_values, level: str, scale: float = 1.0,
                        coverage_scores: Optional[np.ndarray] = None, extra: Optional[dict] = None) -> CRCResult:
    r"""CRC for a gate "restore iff score < τ" whose unit losses are sums of non-negative per-image atoms.

    ``weights[i]`` is the contribution of image ``i`` to :math:`\sum_u L_u(\tau)` when it is restored (its loss
    divided by its unit's size for source-level losses).  The loss sums on the descending grid are computed
    exactly with one sort and a cumulative sum, so this equals :func:`crc_calibrate` on the explicit
    ``(n_units, len(grid))`` loss matrix without forming it.
    """
    w = np.asarray(weights, dtype=np.float64)
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("per-image losses must be finite and non-negative")
    taus = _desc_grid(grid_values)
    pos = w > 0
    sa = scores[pos]
    order = np.argsort(sa, kind="mergesort")
    sa = sa[order]
    cw = np.concatenate([[0.0], np.cumsum(w[pos][order])])
    sums = cw[np.searchsorted(sa, taus, side="left")]
    j, adm = _crc_select(sums, n_units, alpha, B)
    tau = float(taus[j])
    cov_src = scores if coverage_scores is None else coverage_scores
    cov = float(np.mean(cov_src < tau)) if len(cov_src) else _NAN
    return CRCResult(lam=tau, alpha=alpha, B=B, n=int(n_units), loss_sum=float(sums[j]), admissible=adm,
                     level=level, coverage=cov, scale=scale, extra=dict(extra or {}, grid_size=int(len(taus))))


def restore_mask(scores, tau: float) -> np.ndarray:
    """Gate decision for test units: ``scores < tau`` (strict, so ``tau = -inf`` never restores)."""
    return np.asarray(scores, dtype=np.float64) < tau


def blend(x: np.ndarray, r: np.ndarray, beta: float, mask: Optional[np.ndarray] = None) -> np.ndarray:
    r"""Global blend :math:`\mathrm{out}(\beta) = x + \beta\, M\odot(r - x)` (``M = 1`` when ``mask`` is None).

    ``mask`` may be ``H x W`` (broadcast over channels) or the full image shape, binary or a weight map.
    """
    x = np.asarray(x)
    d = np.asarray(r, dtype=np.float64) - x
    if mask is not None:
        d = d * _broadcast_mask(mask, x.shape, np.float64)
    return (x + beta * d).astype(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64)


def _broadcast_mask(mask, shape, dtype) -> np.ndarray:
    m = np.asarray(mask, dtype=dtype)
    if m.shape != tuple(shape):
        if len(shape) == 3 and m.shape == tuple(shape[:2]):
            m = m[..., None]
        m = np.broadcast_to(m, shape)
    return m


# ==========================================================================================================
# 1. Clopper–Pearson
# ==========================================================================================================
def _check_counts(e, n) -> Tuple[np.ndarray, np.ndarray]:
    e_a = np.asarray(e, dtype=np.float64)
    n_a = np.asarray(n, dtype=np.float64)
    if np.any(e_a != np.round(e_a)) or np.any(n_a != np.round(n_a)):
        raise ValueError("e and n must be integers")
    if np.any(e_a < 0) or np.any(e_a > n_a):
        raise ValueError("counts must satisfy 0 <= e <= n")
    return e_a, n_a


def clopper_pearson_upper(e, n, conf: float = 0.95):
    r"""Exact one-sided Clopper–Pearson upper confidence bound of a binomial proportion.

    .. math:: U(e, n) = \mathrm{Beta}^{-1}(\text{conf};\; e + 1,\; n - e), \qquad U = 1 \text{ if } e = n
       \text{ or } n = 0.

    Guarantee: if :math:`e \sim \mathrm{Bin}(n, p)` then :math:`P(p \le U(e, n)) \ge \text{conf}` for every
    ``p``.  Applied to "harmful images among n test images" it certifies the harm rate of a gate that was fixed
    before the test images were seen, under the working model that the images are i.i.d. (SafeRestore's
    certification rule).  With images that share sources the image-level bound is optimistic; use the
    source-level numbers of :func:`harm_rate_certificate`.

    Parameters
    ----------
    e, n : int or array_like of int
        Number of events and trials (broadcast), ``0 <= e <= n``.
    conf : float
        One-sided confidence level, default 0.95.

    Returns
    -------
    float or ndarray
        Upper bound(s) in [0, 1].  Example: ``e = 0, n = 120`` gives 0.0247 (:math:`1 - 0.05^{1/120}`).
    """
    if not (0.0 < conf < 1.0):
        raise ValueError("conf must be in (0, 1)")
    e_a, n_a = _check_counts(e, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = stats.beta.ppf(conf, e_a + 1.0, np.maximum(n_a - e_a, 1.0))
    u = np.where((n_a == 0) | (e_a >= n_a), 1.0, u)
    return float(u) if np.ndim(u) == 0 else u


def clopper_pearson_interval(e, n, conf: float = 0.95):
    r"""Exact two-sided Clopper–Pearson interval :math:`[L, U]` of coverage ``conf``.

    .. math:: L = \mathrm{Beta}^{-1}(\tfrac{1-\text{conf}}{2};\, e, n - e + 1),\quad
       U = \mathrm{Beta}^{-1}(\tfrac{1+\text{conf}}{2};\, e + 1, n - e),

    with :math:`L = 0` if :math:`e = 0` and :math:`U = 1` if :math:`e = n`; ``n = 0`` gives ``(0, 1)``.
    Each side has error at most :math:`(1-\text{conf})/2`.  For a one-sided certificate use
    :func:`clopper_pearson_upper`, which is tighter.

    Returns
    -------
    (lo, hi) : tuple of float or of ndarray
    """
    if not (0.0 < conf < 1.0):
        raise ValueError("conf must be in (0, 1)")
    e_a, n_a = _check_counts(e, n)
    a = 1.0 - conf
    with np.errstate(invalid="ignore", divide="ignore"):
        lo = stats.beta.ppf(a / 2.0, np.maximum(e_a, 1.0), n_a - e_a + 1.0)
        hi = stats.beta.ppf(1.0 - a / 2.0, e_a + 1.0, np.maximum(n_a - e_a, 1.0))
    lo = np.where(e_a == 0, 0.0, lo)
    hi = np.where(e_a >= n_a, 1.0, hi)
    if np.ndim(lo) == 0:
        return float(lo), float(hi)
    return lo, hi


# ==========================================================================================================
# 2. General conformal risk control
# ==========================================================================================================
def crc_k(n: int, alpha: float, B: float = 1.0) -> int:
    r""":math:`k = \lfloor (n+1)\alpha - B \rfloor`, the number of harmful-and-restored calibration units a
    0/1-loss CRC gate tolerates (``k < 0``: never restore).  ``n = 1309`` gives 64, 25, 12 at
    α = 0.05, 0.02, 0.01."""
    return int(math.floor((int(n) + 1) * float(alpha) - B + _TOL))


def crc_calibrate(losses, lambdas, alpha: float, B: float = 1.0, monotonize: bool = True) -> CRCResult:
    r"""General conformal risk control on a finite parameter grid (Angelopoulos et al. 2024, eq. 4).

    Parameters
    ----------
    losses : array_like, shape (n, m)
        ``losses[i, j]`` = loss of calibration unit ``i`` at parameter ``lambdas[j]``, each in
        :math:`(-\infty, B]`.
    lambdas : array_like, shape (m,)
        Parameter values **ordered from the most permissive (index 0) to the safe end (index m-1)**.  This is
        λ ascending in CRC's convention where larger λ is more conservative; for a threshold gate "restore iff
        score < τ" pass τ in descending order ending with ``-inf``.  The values themselves are only labels.
    alpha : float
        Target risk, in the units of the loss.
    B : float
        Almost-sure upper bound of every unit loss (``B = 1`` for indicator or fraction losses).
    monotonize : bool
        Replace each row by :math:`\tilde L_i(\lambda_j) = \max_{j' \ge j} L_i(\lambda_{j'})` (CRC Corollary
        1).  This is a no-op for monotone losses and restores validity for non-monotone ones, at a loss of
        power.

    Returns
    -------
    CRCResult
        ``lam`` = λ̂ = the most permissive grid value with
        :math:`\tfrac{n}{n+1}\hat R_n(\lambda) + \tfrac{B}{n+1} \le \alpha` (taken on the monotone loss sums,
        so every safer grid value is admissible too).  If no value is admissible, which happens iff
        :math:`B/(n+1) > \alpha`, ``lam`` is the safe end (``lambdas[-1]``: always return the input) and
        ``admissible`` is False.  ``extra`` holds ``index``, ``was_monotone``, ``safe_end_ok``.

    Notes
    -----
    Guarantee (Theorem 1): if the n calibration units and a test unit are exchangeable, every
    :math:`L_i(\cdot)` is non-increasing along the grid order, :math:`L_i \le B`, and the safe end has
    :math:`L_i(\lambda_{m-1}) \le \alpha`, then :math:`\mathbb E[L_{n+1}(\hat\lambda)] \le \alpha`.  The
    expectation is over the calibration set and the test unit jointly, so the guarantee is marginal, not
    conditional on the calibration set.  For RSGAR's harm losses the safe end returns the input and has loss 0.
    Exchangeability must hold at the level of the rows: images for image-level losses, sources for
    source-level losses.  One λ per calibration set is covered; calibrating two parameters on the same data
    in sequence is not.
    """
    alpha = float(alpha)
    L = np.asarray(losses, dtype=np.float64)
    if L.ndim != 2:
        raise ValueError("losses must be a 2-D array (units x parameters)")
    n, m = L.shape
    lam = np.asarray(lambdas, dtype=np.float64).ravel()
    if len(lam) != m or m == 0:
        raise ValueError("lambdas must have one value per column of losses (and at least one)")
    if not np.all(np.isfinite(L)):
        raise ValueError("losses must be finite")
    if np.any(L > B + 1e-12):
        raise ValueError("losses must be bounded above by B")
    Lm = np.maximum.accumulate(L[:, ::-1], axis=1)[:, ::-1] if n else L
    was_monotone = bool(np.array_equal(Lm, L))
    if not monotonize:
        if not was_monotone:
            warnings.warn("losses are not non-increasing along the grid; the CRC guarantee needs monotone losses "
                          "(use monotonize=True)", RuntimeWarning, stacklevel=2)
        Lm = L
    safe_ok = bool(n == 0 or np.all(Lm[:, -1] <= alpha + 1e-12))
    if not safe_ok:
        warnings.warn("the last column (safe end) has a loss above alpha; CRC Theorem 1 requires "
                      "L_i(lambda_max) <= alpha", RuntimeWarning, stacklevel=2)
    sums = Lm.sum(axis=0) if n else np.zeros(m)
    j, adm = _crc_select(sums, n, alpha, B)
    return CRCResult(lam=float(lam[j]), alpha=alpha, B=float(B), n=int(n), loss_sum=float(sums[j]), admissible=adm,
                     level="general", extra={"index": int(j), "was_monotone": was_monotone, "safe_end_ok": safe_ok})


# ==========================================================================================================
# 3./4. Threshold gates: image level, source level, expected dB loss
# ==========================================================================================================
def crc_gate(score_cal, harm_cal, alpha: float, return_details: bool = False):
    r"""Per-image CRC gate for the joint harm rate (closed form of the report).

    The gate restores a test image iff ``score < tau`` and otherwise returns the input.  With
    :math:`k = \lfloor (n+1)\alpha - 1\rfloor`, τ̂ is the :math:`(k+1)`-th smallest score among the harmful
    calibration images, ``-inf`` if ``k < 0`` (never restore), and ``+inf`` if there are at most ``k``
    harmful calibration images.  Only the harmful images and n move the threshold.

    Parameters
    ----------
    score_cal : array_like, shape (n,)
        Harm scores of the calibration images (larger = more likely harmful), from a scorer fitted on
        *other* data.
    harm_cal : array_like of bool, shape (n,)
        Harm indicators, e.g. ``dpsnr_cal < -delta``.
    alpha : float
        Target joint harm rate.
    return_details : bool
        Return a :class:`CRCResult` instead of the float threshold.

    Returns
    -------
    float or CRCResult
        τ̂ (restore iff ``score < tau``).

    Notes
    -----
    Guarantee: :math:`P(\text{test image restored} \wedge \text{harmful}) \le \alpha`, jointly over the
    calibration set and the test image, if the n calibration images and the test image are
    **exchangeable**, e.g. i.i.d.  This is CRC with :math:`L_i(\tau) = 1\{s_i < \tau\}\,1\{\text{harm}_i\}`
    and ``B = 1``; it equals :func:`crc_gate_clustered` with one image per group.  If calibration images share
    sources, image-level exchangeability is doubtful; use :func:`crc_gate_clustered`.
    """
    s = _as_scores(score_cal, "score_cal")
    h = _as_bool(harm_cal, len(s), "harm_cal")
    alpha = _check_alpha(alpha)
    n = len(s)
    k = crc_k(n, alpha)
    if k < 0:
        tau = -_INF
    else:
        hs = np.sort(s[h])
        tau = float(hs[k]) if k < len(hs) else _INF
    if not return_details:
        return float(tau)
    return CRCResult(lam=float(tau), alpha=alpha, B=1.0, n=n, loss_sum=float(np.count_nonzero(h & (s < tau))),
                     admissible=k >= 0, level="image", coverage=float(np.mean(s < tau)) if n else _NAN,
                     extra={"n_harmful": int(h.sum())})


def crc_gate_clustered(score_cal, harm_cal, groups, alpha: float, grid=None, return_details: bool = False):
    r"""Source-level CRC gate: the loss of a source is the fraction of its images that are restored and harmful.

    Runs the general CRC (``B = 1``) with the sources as units over the threshold grid ``grid`` (default: all
    unique calibration scores plus ``±inf``, which gives the exact continuum solution).

    Parameters
    ----------
    score_cal, harm_cal : array_like, shape (n,)
        Per-image harm scores and harm indicators.
    groups : array_like, shape (n,)
        Source label of every image (e.g. the source photograph).
    alpha : float
        Target source-level risk.
    grid : array_like, optional
        Candidate thresholds.  ``±inf`` are always added, and any grid is valid (see the module notes).
    return_details : bool
        Return a :class:`CRCResult` (``n`` = number of sources) instead of the float threshold.

    Returns
    -------
    float or CRCResult
        τ̂ (restore iff ``score < tau``).

    Notes
    -----
    Guarantee: for a new source exchangeable with the K calibration sources,
    :math:`\mathbb E\big[\tfrac1{n_g}\sum_{i\in g} 1\{s_i<\hat\tau\}\,1\{\text{harm}_i\}\big] \le \alpha`.
    Only the *sources* need to be exchangeable; images within a source may be arbitrarily dependent, and source
    sizes may vary at random.  The guaranteed quantity is the expected per-source harmful fraction.  It is
    the pooled image rate only when all sources have the same size.  Tolerated loss: :math:`\sum_g L_g \le
    (K+1)\alpha - 1`, so at least :math:`K \ge 1/\alpha - 1` sources are needed to restore anything.
    """
    s = _as_scores(score_cal, "score_cal")
    h = _as_bool(harm_cal, len(s), "harm_cal")
    alpha = _check_alpha(alpha)
    names, inv = _group_index(groups, len(s))
    sizes = np.bincount(inv, minlength=len(names)).astype(np.float64)
    w = h.astype(np.float64) / sizes[inv]
    res = _threshold_gate_crc(s, w, len(names), alpha, 1.0, s if grid is None else grid, "source",
                              extra={"n_images": int(len(s)), "n_harmful": int(h.sum())})
    return res if return_details else res.lam


def crc_gate_db(score_cal, dpsnr_cal, alpha_db: float, b_max: float = 10.0, groups=None, grid=None,
                return_details: bool = False):
    r"""CRC gate on the expected clipped dB loss of restored images.

    The per-image loss is :math:`\ell_i = \min(\max(-\Delta\mathrm{PSNR}_i, 0), B_{max}) / B_{max} \in [0, 1]`
    when restored and 0 otherwise.  The threshold is calibrated by the general CRC with ``B = 1`` and
    :math:`\alpha = \alpha_{dB}/B_{max}`.  Image-level by default; with ``groups`` the unit loss is the mean
    over a source's images.

    Parameters
    ----------
    score_cal : array_like, shape (n,)
        Harm scores (larger = more harmful).
    dpsnr_cal : array_like, shape (n,)
        ΔPSNR (dB) of the restoration against the input on the calibration images.
    alpha_db : float
        Target expected loss in dB, ``0 < alpha_db < b_max``.
    b_max : float
        Clip :math:`B_{max}` in dB (default 10).  The CRC slack is :math:`B_{max}/(n+1)` dB (0.0076 dB at
        n = 1309), so a larger clip costs coverage.
    groups, grid, return_details
        As in :func:`crc_gate_clustered`.

    Returns
    -------
    float or CRCResult
        τ̂; the result's ``scale`` is ``b_max``, so ``empirical_risk * scale`` is in dB.

    Notes
    -----
    Guarantee: :math:`\mathbb E\big[1\{\text{restored}\}\,\min(\max(-\Delta\mathrm{PSNR}, 0), B_{max})\big] \le
    \alpha_{dB}` for a test image (source, with ``groups``) exchangeable with the calibration units.  Losses
    beyond :math:`B_{max}` are clipped, so the unclipped expected dB loss can exceed the bound by at most
    :math:`\mathbb E[1\{\text{restored}\}(-\Delta\mathrm{PSNR} - B_{max})_+]`.  Gains count as zero loss.
    """
    s = _as_scores(score_cal, "score_cal")
    d = np.asarray(dpsnr_cal, dtype=np.float64).ravel()
    if len(d) != len(s) or np.isnan(d).any():
        raise ValueError("dpsnr_cal must be finite-or-inf, one value per calibration image")
    if not b_max > 0:
        raise ValueError("b_max must be positive")
    if not (0.0 < alpha_db < b_max):
        raise ValueError("alpha_db must be in (0, b_max)")
    loss = np.clip(-d, 0.0, b_max) / b_max
    if groups is None:
        w, n_units, level = loss, len(s), "image"
    else:
        names, inv = _group_index(groups, len(s))
        sizes = np.bincount(inv, minlength=len(names)).astype(np.float64)
        w, n_units, level = loss / sizes[inv], len(names), "source"
    res = _threshold_gate_crc(s, w, n_units, alpha_db / b_max, 1.0, s if grid is None else grid, level,
                              scale=float(b_max), extra={"alpha_db": float(alpha_db), "b_max": float(b_max)})
    return res if return_details else res.lam


# ==========================================================================================================
# 5. Global blend strength β
# ==========================================================================================================
def beta_sufficient_stats(x, r, t, mask=None, eval_mask=None) -> Tuple[float, float, float]:
    r"""Sufficient statistics of the blend :math:`\mathrm{out}(\beta) = x + \beta\, M\odot(r - x)`.

    With :math:`d = M\odot(r - x)` and :math:`e = t - x`, summed over the evaluated pixels and channels,

    .. math:: \mathrm{SSE}(\beta) = \lVert e - \beta d\rVert^2 = a\beta^2 - 2b\beta + c,\quad
       a = \lVert d\rVert^2,\; b = \langle e, d\rangle,\; c = \lVert e\rVert^2.

    Parameters
    ----------
    x, r, t : ndarray, shape (H, W) or (H, W, C)
        Input, restoration and ground truth (same scale, e.g. [0, 1]).
    mask : ndarray, optional
        Blend weight map ``M`` (``H x W`` or full shape, binary or in [0, 1]); ``None`` = 1 everywhere.
    eval_mask : ndarray of bool, optional
        Pixels over which the MSE/PSNR is measured (``H x W`` or full shape); ``None`` = whole image.

    Returns
    -------
    (a, b, c) : tuple of float
        Computed in float64.
    """
    x = np.asarray(x, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if not (x.shape == r.shape == t.shape):
        raise ValueError("x, r and t must have the same shape")
    d = r - x
    if mask is not None:
        d = d * _broadcast_mask(mask, x.shape, np.float64)
    e = t - x
    if eval_mask is not None:
        em = _broadcast_mask(np.asarray(eval_mask, dtype=bool), x.shape, bool)
        d, e = d[em], e[em]
    return float(np.sum(d * d)), float(np.sum(e * d)), float(np.sum(e * e))


def beta_roots_from_stats(a, b, c, delta_db: float, beta_max: float = 1.0):
    r"""Vectorised harm onset :math:`\beta^*` from the sufficient statistics ``(a, b, c)``.

    Harm at margin :math:`\delta \ge 0` means :math:`\mathrm{PSNR}(\mathrm{out}(\beta)) < \mathrm{PSNR}(x) -
    \delta`, i.e. :math:`\mathrm{MSE}(\beta) > c\,10^{\delta/10}`, i.e.
    :math:`a\beta^2 - 2b\beta - \varepsilon > 0` with :math:`\varepsilon = c(10^{\delta/10} - 1) \ge 0`.
    Because SSE is a convex quadratic with :math:`\mathrm{SSE}(0) = c \le c\,10^{\delta/10}`, the harm set
    on :math:`\beta \ge 0` is the open up-ray :math:`\beta > \beta^*`, with

    .. math:: \beta^* = \frac{b + \sqrt{b^2 + a\varepsilon}}{a}
       \;\Big(= \frac{\varepsilon}{\sqrt{b^2 + a\varepsilon} - b} \text{ for } b < 0,\text{ the stable form}\Big),

    and :math:`\beta^* = +\infty` when :math:`a = 0` (the blend changes nothing).
    *Convexity lemma*: if harm held at :math:`\beta_1` but not at some :math:`\beta_2 > \beta_1`, then
    :math:`\mathrm{SSE}(\beta_1) \le (1-\theta)\mathrm{SSE}(0) + \theta\,\mathrm{SSE}(\beta_2) \le
    c\,10^{\delta/10}` with :math:`\theta = \beta_1/\beta_2`, a contradiction.

    Parameters
    ----------
    a, b, c : array_like
        Statistics from :func:`beta_sufficient_stats` (broadcast).
    delta_db : float
        Harm margin δ in dB, ``>= 0`` (the ray structure fails for δ < 0).
    beta_max : float
        Domain of the blend strength, ``[0, beta_max]``.  Roots ``>= beta_max`` are reported as ``+inf``
        ("never harmful on the domain"; e.g. ``r = t`` gives :math:`\beta^* = 1 + 10^{\delta/20} > 1`).  Pass
        ``np.inf`` for the raw root.

    Returns
    -------
    float or ndarray
        :math:`\beta^* \ge 0`; harm at strength β iff ``beta > beta_star``.
    """
    if not delta_db >= 0:
        raise ValueError("delta_db must be >= 0")
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    a, b, c = np.broadcast_arrays(a, b, c)
    if np.any(a < 0) or np.any(c < 0):
        raise ValueError("a and c are squared norms and must be >= 0")
    eps = c * (10.0 ** (delta_db / 10.0) - 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        disc = np.sqrt(b * b + a * eps)
        root = np.where(b >= 0, (b + disc) / a, eps / (disc - b))
    root = np.where(a > 0, root, _INF)
    root = np.where(root >= beta_max, _INF, np.maximum(root, 0.0))
    return float(root) if root.ndim == 0 else root


def beta_roots(x, r, t, delta_db: float, mask=None, eval_mask=None, beta_max: float = 1.0) -> float:
    r"""Harm onset :math:`\beta^*` of one image: harm at blend strength β iff ``beta > beta_star``.

    See :func:`beta_sufficient_stats` (arguments ``x, r, t, mask, eval_mask``) and
    :func:`beta_roots_from_stats` (``delta_db``, ``beta_max`` and the derivation).  Works on ``H x W`` or
    ``H x W x C`` arrays.
    """
    return float(beta_roots_from_stats(*beta_sufficient_stats(x, r, t, mask, eval_mask), delta_db, beta_max))


def crc_beta(beta_star, alpha: float, beta_max: float = 1.0, return_details: bool = False):
    r"""Image-level CRC for a single global blend strength β.

    The loss is :math:`L_i(\beta) = 1\{\beta > \beta^*_i\}` (non-decreasing in β, 0 at β = 0, the input).  CRC
    with ``B = 1`` gives :math:`\hat\beta = \beta^*_{(k+1)}`, the :math:`(k+1)`-th smallest root, with
    :math:`k = \lfloor (n+1)\alpha - 1\rfloor`, capped to ``[0, beta_max]``; :math:`\hat\beta = 0` if ``k < 0``.

    Parameters
    ----------
    beta_star : array_like, shape (n,)
        Roots from :func:`beta_roots` / :func:`beta_roots_from_stats` (``+inf`` = never harmful).
    alpha : float
        Target probability that the test image is harmed at β̂.
    beta_max : float
        Upper end of the blend domain (default 1, ``out(1) = r``).

    Returns
    -------
    float or CRCResult
        β̂.  Deploy as ``blend(x, r, beta_hat, mask)``.

    Notes
    -----
    Guarantee: :math:`P(\mathrm{PSNR}(\mathrm{out}_{n+1}(\hat\beta)) < \mathrm{PSNR}(x_{n+1}) - \delta) \le
    \alpha` for a test image exchangeable with the calibration images.  This needs (i) an **MSE-type loss**
    on a fixed pixel set, because the convexity lemma does not hold for SSIM or LPIPS, and (ii) a restoration
    ``r`` and map ``M`` that **do not depend on β**: computed once, with only the blend varying.  The same β̂
    must be applied to every test image.
    """
    bs = np.asarray(beta_star, dtype=np.float64).ravel()
    if np.isnan(bs).any() or np.any(bs < 0):
        raise ValueError("beta_star must be >= 0 (no NaN)")
    alpha = _check_alpha(alpha)
    n = len(bs)
    k = crc_k(n, alpha)
    if k < 0:
        beta = 0.0
    else:
        srt = np.sort(bs)
        beta = float(min(srt[k] if k < n else _INF, beta_max))
    if not return_details:
        return float(beta)
    return CRCResult(lam=float(beta), alpha=alpha, B=1.0, n=n, loss_sum=float(np.count_nonzero(bs < beta)),
                     admissible=k >= 0, level="image", extra={"beta_max": float(beta_max)})


def crc_beta_clustered(beta_star, groups, alpha: float, beta_max: float = 1.0, grid=None,
                       return_details: bool = False):
    r"""Source-level CRC for β: the loss of a source is the fraction of its images harmed at β.

    General CRC (``B = 1``, sources as units) over the grid of all unique roots plus ``{0, beta_max}``.  The
    guarantee is :math:`\mathbb E[\text{fraction of a new source's images harmed at } \hat\beta] \le \alpha`
    for sources exchangeable with the calibration sources; same assumptions on the loss and on ``r`` as
    :func:`crc_beta`.

    Returns
    -------
    float or CRCResult
        β̂ in ``[0, beta_max]``.
    """
    bs = np.asarray(beta_star, dtype=np.float64).ravel()
    if np.isnan(bs).any() or np.any(bs < 0):
        raise ValueError("beta_star must be >= 0 (no NaN)")
    alpha = _check_alpha(alpha)
    names, inv = _group_index(groups, len(bs))
    sizes = np.bincount(inv, minlength=len(names)).astype(np.float64)
    w = 1.0 / sizes[inv]
    res = _threshold_gate_crc(bs, w, len(names), alpha, 1.0, bs if grid is None else grid, "source")
    beta = float(np.clip(res.lam, 0.0, beta_max))
    if not return_details:
        return beta
    return CRCResult(lam=beta, alpha=alpha, B=1.0, n=res.n, loss_sum=float(np.sum(w[bs < beta])),
                     admissible=res.admissible, level="source", extra={"beta_max": float(beta_max)})


# ==========================================================================================================
# 6. Per-pixel gate
# ==========================================================================================================
def pixel_damage(x, out, t, eps: float = 1.0 / 255.0, reduce: str = "mean") -> np.ndarray:
    r"""Per-pixel damage indicator :math:`|out_p - t_p| > |x_p - t_p| + \varepsilon`.

    For colour images the absolute errors are reduced over channels first (``reduce`` = ``"mean"``,
    ``"max"`` or ``"l2"``, the last meaning the Euclidean norm divided by :math:`\sqrt C`).  Pass the
    *candidate* restoration as ``out`` to get "this pixel would be damaged if restored", which is the input
    :func:`crc_pixel_gate` needs.
    """
    x = np.asarray(x, dtype=np.float64)
    o = np.asarray(out, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    eo, ei = np.abs(o - t), np.abs(x - t)
    if x.ndim == 3:
        if reduce == "mean":
            eo, ei = eo.mean(2), ei.mean(2)
        elif reduce == "max":
            eo, ei = eo.max(2), ei.max(2)
        elif reduce == "l2":
            eo, ei = np.sqrt((eo ** 2).mean(2)), np.sqrt((ei ** 2).mean(2))
        else:
            raise ValueError("reduce must be 'mean', 'max' or 'l2'")
    return eo > ei + eps


def crc_pixel_gate(score_maps: Sequence[np.ndarray], damaged_maps: Sequence[np.ndarray],
                   clean_maps: Sequence[np.ndarray], alpha: float, groups=None, grid=None,
                   return_details: bool = False):
    r"""CRC threshold for a per-pixel gate: controls the expected fraction of truly clean pixels damaged.

    Pixel ``p`` takes the candidate value ``r_p`` iff ``score_p < tau``, otherwise the input value ``x_p``.
    For calibration image ``i`` with truly clean pixel set :math:`C_i` (e.g. oracle severity below a level,
    or :math:`|x - t| \le 5/255`),

    .. math:: L_i(\tau) = \frac{1}{|C_i|}\sum_{p \in C_i} 1\{s_p < \tau\}\, D_p,\qquad
       D_p = 1\{|r_p - t_p| > |x_p - t_p| + \varepsilon\},

    which is non-decreasing in τ, bounded by 1 and 0 at ``tau = -inf``.  Images without clean pixels have
    loss 0 and still count as units.  With ``groups`` the unit is a source and its loss the mean of its
    images' losses.

    Parameters
    ----------
    score_maps : sequence of (H_i, W_i) arrays
        Per-pixel harm scores (larger = more harmful; e.g. ``1 - S`` to restore where severity is high).
    damaged_maps : sequence of (H_i, W_i) bool arrays
        :math:`D` from :func:`pixel_damage` with the candidate restoration.
    clean_maps : sequence of (H_i, W_i) bool arrays
        Truly clean pixels :math:`C_i` (calibration ground truth).
    alpha : float
        Target expected fraction of clean pixels damaged.
    groups : array_like, optional
        Source label per image (source-level CRC).
    grid : None, int or array_like
        ``None``: exact solution over all unique scores of clean damaged pixels (memory ~24 bytes per such
        pixel).  ``int``: that many quantiles of those scores.  Array: explicit thresholds.  ``±inf`` are
        always added.  Any grid is valid; coarser grids are only more conservative.

    Returns
    -------
    float or CRCResult
        τ̂.  ``coverage`` in the result = fraction of all calibration pixels restored.

    Notes
    -----
    Guarantee: :math:`\mathbb E[L_{n+1}(\hat\tau)] \le \alpha`, the expected fraction of a test image's clean
    pixels that the gate damages, for test images (sources) exchangeable with the calibration ones.  This
    needs a **hard** per-pixel gate whose restored pixels take fixed candidate values.  Smoothing the gate
    mask after thresholding makes a pixel's output depend on its neighbours' decisions and can break
    monotonicity.  Region-level MSE/PSNR is not monotone in τ; this positive-part count is.
    """
    alpha = _check_alpha(alpha)
    n = len(score_maps)
    if not (len(damaged_maps) == n and len(clean_maps) == n):
        raise ValueError("score_maps, damaged_maps and clean_maps must have the same length")
    if groups is None:
        unit_w, n_units, level = np.ones(n), n, "image"
    else:
        names, inv = _group_index(groups, n)
        sizes = np.bincount(inv, minlength=len(names)).astype(np.float64)
        unit_w, n_units, level = 1.0 / sizes[inv], len(names), "source"
    atoms: List[np.ndarray] = []
    weights: List[float] = []
    for i in range(n):
        s = np.asarray(score_maps[i], dtype=np.float64)
        dmg = np.asarray(damaged_maps[i], dtype=bool)
        cln = np.asarray(clean_maps[i], dtype=bool)
        if not (s.shape == dmg.shape == cln.shape):
            raise ValueError(f"maps of image {i} have different shapes")
        if np.isnan(s).any():
            raise ValueError("score maps must not contain NaN")
        nc = int(cln.sum())
        a = np.sort(s[cln & dmg]) if nc else np.empty(0)
        atoms.append(a)
        weights.append(unit_w[i] / nc if nc else 0.0)
    if grid is None:
        grid_values = np.concatenate(atoms) if atoms else np.empty(0)
    elif np.ndim(grid) == 0:
        q = int(grid)
        sub = [a[np.linspace(0, len(a) - 1, min(len(a), 4096)).astype(int)] for a in atoms if len(a)]
        pool = np.concatenate(sub) if sub else np.empty(0)
        grid_values = np.quantile(pool, np.linspace(0.0, 1.0, q)) if len(pool) else np.empty(0)
    else:
        grid_values = np.asarray(grid, dtype=np.float64)
    if grid is None:
        all_s = np.concatenate([a for a in atoms]) if atoms else np.empty(0)
        all_w = np.concatenate([np.full(len(a), w) for a, w in zip(atoms, weights)]) if atoms else np.empty(0)
        res = _threshold_gate_crc(all_s, all_w, n_units, alpha, 1.0, grid_values, level,
                                  coverage_scores=np.empty(0))
        tau, loss_sum, adm = res.lam, res.loss_sum, res.admissible
    else:
        taus = _desc_grid(grid_values)
        sums = np.zeros(len(taus))
        for a, w in zip(atoms, weights):
            if len(a) and w > 0:
                sums += w * np.searchsorted(a, taus, side="left")
        j, adm = _crc_select(sums, n_units, alpha, 1.0)
        tau, loss_sum = float(taus[j]), float(sums[j])
    n_pix = sum(int(np.size(m)) for m in score_maps)
    n_rest = sum(int(np.count_nonzero(np.asarray(m, dtype=np.float64) < tau)) for m in score_maps)
    res = CRCResult(lam=float(tau), alpha=alpha, B=1.0, n=int(n_units), loss_sum=float(loss_sum), admissible=adm,
                    level=level, coverage=n_rest / n_pix if n_pix else _NAN,
                    extra={"n_images": n, "n_clean_damaged_pixels": int(sum(len(a) for a in atoms))})
    return res if return_details else res.lam


# ==========================================================================================================
# 7. Learn-then-Test for the conditional harm rate
# ==========================================================================================================
def ltt_min_accepted(alpha: float, delta: float) -> int:
    r"""Smallest number m of accepted images for which the binomial p-value can reach δ:
    :math:`(1-\alpha)^m \le \delta`, i.e. :math:`m = \lceil \log\delta / \log(1-\alpha)\rceil` (45 for
    α = 0.05, δ = 0.1)."""
    alpha, delta = _check_alpha(alpha), _check_alpha(delta, "delta")
    m = max(1, int(math.ceil(math.log(delta) / math.log1p(-alpha))))
    while m > 1 and (1.0 - alpha) ** (m - 1) <= delta:
        m -= 1
    while (1.0 - alpha) ** m > delta:
        m += 1
    return m


def ltt_conditional_gate(score_cal, harm_cal, alpha: float, delta: float = 0.1, grid=None,
                         levels: Optional[Sequence[float]] = None, return_details: bool = False):
    r"""Learn-then-Test certificate for the conditional harm rate :math:`P(\text{harm} \mid \text{restored}) \le \alpha`.

    For each threshold τ of the sequence (ordered from the most conservative to the most permissive), the
    null :math:`H_\tau: R(\tau) = P(\text{harm} \mid s < \tau) > \alpha` is tested with the exact binomial
    p-value on the accepted subsample, :math:`p_\tau = P(\mathrm{Bin}(n_\tau, \alpha) \le e_\tau)`
    (:math:`n_\tau` accepted, :math:`e_\tau` of them harmful).  Fixed-sequence testing rejects at level δ
    until the first non-rejection, without multiplicity correction.  The certified set is every rejected τ,
    and the most permissive of them is returned.  :math:`p_\tau \le \delta` is equivalent to the one-sided
    :math:`(1-\delta)` Clopper–Pearson upper bound being :math:`\le\alpha`.

    Parameters
    ----------
    score_cal, harm_cal : array_like, shape (n,)
        Harm scores (larger = more harmful) and harm indicators of i.i.d. calibration images.
    alpha : float
        Target conditional harm rate.
    delta : float
        Allowed probability of a false certificate (LTT suggests 0.1).
    grid : array_like, optional
        Thresholds **fixed before seeing the calibration data**, e.g. quantiles of the scores of the separate
        fitting split.  They are sorted ascending and tested in that order.  A first threshold that accepts
        fewer than :func:`ltt_min_accepted` images can never be rejected and stops the sequence immediately.
        ``None`` (default): a *rank grid*.  The thresholds are the calibration order statistics
        :math:`s_{(r+1)}` (``+inf`` for r = n), so threshold j accepts the :math:`r_j` lowest-scored images,
        at the fixed ranks :math:`r_j = \max(\lceil \ell_j n\rceil, m_{min})` for the coverage ``levels``
        :math:`\ell_j`.
    levels : sequence of float, optional
        Coverage fractions in (0, 1] of the default rank grid (default ``0.05, 0.10, ..., 1.0``).  They must not
        be chosen by looking at the calibration labels.  ``np.arange(m, n + 1) / n`` tests every order
        statistic.  A coarse grid stops less often on random fluctuations and is usually more powerful.

    Returns
    -------
    float or LTTResult
        τ̂ (restore iff ``score < tau``), or ``-inf`` (never restore) when nothing is certified.

    Notes
    -----
    Guarantee: :math:`P\big(R(\tau) \le \alpha \text{ for every certified } \tau\big) \ge 1 - \delta` over the
    calibration draw.  Assumptions:

    * **fixed grid:** i.i.d. calibration images and the same distribution at test time (LTT Theorem 1 with
      fixed-sequence testing).  No monotonicity of :math:`R` is needed.
    * **default rank grid:** additionally a continuous score distribution (no ties) and a set of
      non-certifiable thresholds :math:`\{\tau : R(\tau) > \alpha\}` that is an up-ray
      :math:`(\tau^*, \infty)` ("once too risky, always too risky"), as for a score that ranks harm
      sensibly.  *Proof sketch.*  Let :math:`N_1 = \#\{i : s_i \le \tau^*\}`.  The tested threshold
      :math:`s_{(r_j+1)}` is too risky iff :math:`r_j \ge N_1`, so the first false null :math:`j_0` is a
      function of :math:`N_1`.  Given :math:`N_1`, the :math:`N_1` points below :math:`\tau^*` are i.i.d. with
      harm rate :math:`R(\tau^*) = \alpha`, by continuity.  Given also the next order statistic ``w`` above
      :math:`\tau^*`, the other accepted points are i.i.d. on :math:`(\tau^*, w)`.  Their harm rate exceeds
      α because :math:`R(w) > \alpha = R(\tau^*)`.  Hence :math:`e_{j_0}` stochastically dominates
      :math:`\mathrm{Bin}(r_{j_0}, \alpha)`, and :math:`H_{j_0}` is rejected with probability
      :math:`\le\delta`.

    The guarantee is about the population conditional rate; a validation estimate of it is noisy.
    """
    s = _as_scores(score_cal, "score_cal")
    h = _as_bool(harm_cal, len(s), "harm_cal")
    alpha, delta = _check_alpha(alpha), _check_alpha(delta, "delta")
    n = len(s)
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ch = np.concatenate([[0], np.cumsum(h[order].astype(np.int64))])
    n_min = ltt_min_accepted(alpha, delta)
    if grid is None:
        lv = np.arange(1, 21) / 20.0 if levels is None else np.asarray(levels, dtype=np.float64).ravel()
        if np.any(lv <= 0) or np.any(lv > 1):
            raise ValueError("levels must lie in (0, 1]")
        ranks = np.unique(np.maximum(np.ceil(lv * n - 1e-9).astype(np.int64), n_min))
        ranks = ranks[ranks <= n]
        taus = np.array([ss[r] if r < n else _INF for r in ranks], dtype=np.float64)
        taus = np.unique(taus)
        fixed = False
    else:
        g = np.asarray(grid, dtype=np.float64).ravel()
        taus = np.unique(g[~np.isnan(g)])
        fixed = True
    n_acc = np.searchsorted(ss, taus, side="left").astype(np.int64)
    e = ch[n_acc]
    with np.errstate(invalid="ignore"):
        p = np.where(n_acc > 0, stats.binom.cdf(e, np.maximum(n_acc, 1), alpha), 1.0)
    rej = p <= delta
    n_lead = len(rej) if rej.all() else int(np.argmin(rej))
    if n_lead > 0:
        tau = float(taus[n_lead - 1])
        na, nh = int(n_acc[n_lead - 1]), int(e[n_lead - 1])
    else:
        tau, na, nh = -_INF, 0, 0
    if not return_details:
        return tau
    return LTTResult(threshold=tau, certified=n_lead > 0, alpha=alpha, delta=delta, n=n, n_accepted=na,
                     n_harmful=nh, selective_risk=nh / na if na else _NAN, coverage=na / n if n else _NAN,
                     cp_upper=float(clopper_pearson_upper(nh, na, 1.0 - delta)), grid=taus, p_values=p,
                     n_acc=n_acc, n_harm=e, fixed_grid=fixed, n_min=n_min)


# ==========================================================================================================
# 8. Non-inferiority and harm-rate reporting
# ==========================================================================================================
def _finite_with_groups(values, groups):
    v = np.asarray(values, dtype=np.float64).ravel()
    ok = np.isfinite(v)
    g = None
    if groups is not None:
        g_all = np.asarray(groups)
        if len(g_all) != len(v):
            raise ValueError("groups must have one label per value")
        g = g_all[ok]
    return v[ok], g, int((~ok).sum())


def noninferiority_mean(diffs, groups=None, margin_db: float = 1.0, alpha: float = 0.05, n_boot: int = 5000,
                        seed: int = 0) -> Dict[str, object]:
    r"""One-sided non-inferiority test of the mean ΔPSNR against the input: :math:`H_0: \mu \le -m` vs
    :math:`H_1: \mu > -m`, with :math:`m` = ``margin_db``.

    Non-inferiority is declared when the one-sided :math:`(1-\alpha)` lower confidence bound of the mean
    exceeds :math:`-m`.  This replaces TOST, which also requires "not better" and so penalises a method that
    helps.

    Parameters
    ----------
    diffs : array_like
        Paired ΔPSNR = PSNR(method) − PSNR(input), one per image; non-finite values are dropped.
    groups : array_like, optional
        Source label per image.  When given, the **primary** analysis is at source level: the per-source
        mean differences are the units, and their mean gets a one-sided t bound with K − 1 degrees of
        freedom.
    margin_db : float
        Non-inferiority margin m (> 0) in dB, a declared convention (pre-register it).
    alpha : float
        One-sided level.
    n_boot, seed : int
        Bootstrap replicates and seed (reusing ``rsgar.evaluation.statistical_tests``).

    Returns
    -------
    dict
        * image level: ``n``, ``mean``, ``sd``, ``t_lower``, ``p_t`` (one-sided t p-value of :math:`H_0`),
          ``boot_lower`` (percentile bootstrap), ``noninferior_image``, ``worst``, ``n_below_margin``;
        * source level (with ``groups``): ``n_sources``, ``mean_source`` (mean of source means),
          ``source_t_lower``, ``p_source_t``, ``source_boot_lower`` (bootstrap of the source means: same
          estimand as the t bound), ``cluster_boot_lower_pooled`` (cluster bootstrap of the pooled image
          mean), ``p_sign_flip`` (one-sided cluster sign-flip test of the source means shifted by +m, exact
          for K ≤ 20 and valid if the source means are symmetric about −m under :math:`H_0`),
          ``noninferior_source``;
        * ``primary`` (``"source_t"`` or ``"image_t"``), ``lower_bound`` and ``noninferior`` (the primary
          decision), ``margin_db``, ``alpha``, ``n_dropped``.

    Notes
    -----
    The t bounds assume approximately normal means (CLT): image-level means need independent images,
    source-level means need independent sources.  A mean test can pass while a few images lose 10 dB, so pair
    it with :func:`harm_rate_certificate`.
    """
    if not margin_db > 0:
        raise ValueError("margin_db must be positive")
    alpha = _check_alpha(alpha)
    if alpha >= 0.5:
        raise ValueError("alpha must be < 0.5 for a one-sided bound")
    d, g, n_drop = _finite_with_groups(diffs, groups)
    n = len(d)
    out: Dict[str, object] = {"margin_db": float(margin_db), "alpha": float(alpha), "n": n, "n_dropped": n_drop}
    if n == 0:
        out.update({"primary": "source_t" if groups is not None else "image_t", "lower_bound": _NAN,
                    "noninferior": False})
        return out

    def t_lower(v):
        k = len(v)
        m = float(v.mean())
        if k < 2:
            return m, _NAN, _NAN, _NAN
        sd = float(v.std(ddof=1))
        if sd == 0:
            return m, sd, m, (0.0 if m > -margin_db else 1.0)
        se = sd / math.sqrt(k)
        return m, sd, float(m - stats.t.ppf(1 - alpha, k - 1) * se), float(stats.t.sf((m + margin_db) / se, k - 1))

    m, sd, lb, p = t_lower(d)
    boot_lo = bootstrap_ci(d, n_boot=n_boot, alpha=2 * alpha, seed=seed)[0] if n >= 2 else _NAN
    out.update({"mean": m, "sd": sd, "t_lower": lb, "p_t": p, "boot_lower": boot_lo,
                "noninferior_image": bool(np.isfinite(lb) and lb > -margin_db), "worst": float(d.min()),
                "n_below_margin": int(np.count_nonzero(d < -margin_db))})
    if groups is None:
        out.update({"primary": "image_t", "lower_bound": lb, "noninferior": out["noninferior_image"]})
        return out
    gl = [str(v) for v in g]
    _, means, _ = cluster_means(d, gl)
    ms, sds, lbs, ps = t_lower(means)
    k = len(means)
    sb = bootstrap_ci(means, n_boot=n_boot, alpha=2 * alpha, seed=seed)[0] if k >= 2 else _NAN
    cb = cluster_bootstrap_ci(d, gl, n_boot=n_boot, alpha=2 * alpha, seed=seed)[0]
    sf = cluster_sign_flip_test(d + margin_db, gl, seed=seed)["p_greater"]
    out.update({"n_sources": int(k), "mean_source": ms, "sd_source": sds, "source_t_lower": lbs, "p_source_t": ps,
                "source_boot_lower": sb, "cluster_boot_lower_pooled": cb, "p_sign_flip": float(sf),
                "noninferior_source": bool(np.isfinite(lbs) and lbs > -margin_db), "primary": "source_t",
                "lower_bound": lbs})
    out["noninferior"] = out["noninferior_source"]
    return out


def harm_rate_certificate(diffs, delta_db: float = 1.0, groups=None, conf: float = 0.95,
                          alpha: Optional[float] = None, n_boot: int = 5000, seed: int = 0) -> Dict[str, object]:
    r"""Certified harm rate :math:`P(\Delta\mathrm{PSNR} < -\delta)` of a frozen method or gate on a test set.

    Parameters
    ----------
    diffs : array_like
        ΔPSNR per test image (images the gate did not restore have ΔPSNR = 0); non-finite values are dropped.
    delta_db : float
        Harm margin δ ≥ 0 (harm = ``diffs < -delta_db``, strict).
    groups : array_like, optional
        Source labels for the source-level numbers.
    conf : float
        One-sided confidence level of the upper bounds.
    alpha : float, optional
        If given, also report ``certified_*`` = (upper bound ≤ alpha).
    n_boot, seed : int
        Bootstrap settings.

    Returns
    -------
    dict
        * image level: ``n``, ``n_harm``, ``rate``, ``cp_upper``, the exact one-sided Clopper–Pearson bound,
          valid if the images are i.i.d.; ``worst``;
        * source level (with ``groups``): ``n_sources``, ``source_mean_rate`` (mean of the per-source harm
          fractions, the estimand of :func:`crc_gate_clustered`), ``source_t_upper`` (one-sided t, K − 1
          df), ``source_boot_upper`` (bootstrap of the source fractions), ``cluster_boot_upper_pooled``
          (cluster bootstrap of the pooled image rate), ``n_sources_any_harm`` and
          ``sources_any_harm_cp_upper``, an exact Clopper–Pearson bound on
          :math:`P(\text{a source has at least one harmed image})` that is valid if the sources are i.i.d.

    Notes
    -----
    A certificate is valid only for a gate fixed before these images were seen.  Choosing among several
    certified variants afterwards multiplies the error probability.  For dependent images the image-level
    bound is optimistic, and the source-level numbers are the honest companion.
    """
    if not delta_db >= 0:
        raise ValueError("delta_db must be >= 0")
    if not (0.5 < conf < 1.0):
        raise ValueError("conf must be in (0.5, 1)")
    d, g, n_drop = _finite_with_groups(diffs, groups)
    harm = d < -delta_db
    n, e = len(d), int(harm.sum())
    out: Dict[str, object] = {"delta_db": float(delta_db), "conf": float(conf), "n": n, "n_dropped": n_drop,
                              "n_harm": e, "rate": e / n if n else _NAN,
                              "cp_upper": float(clopper_pearson_upper(e, n, conf)),
                              "worst": float(d.min()) if n else _NAN}
    if alpha is not None:
        out["certified_image"] = bool(out["cp_upper"] <= alpha)
    if groups is None or n == 0:
        return out
    gl = [str(v) for v in g]
    _, fr, _ = cluster_means(harm.astype(np.float64), gl)
    k = len(fr)
    mean_fr = float(fr.mean())
    if k >= 2:
        sd = float(fr.std(ddof=1))
        t_up = mean_fr + stats.t.ppf(conf, k - 1) * sd / math.sqrt(k)
        b_up = bootstrap_ci(fr, n_boot=n_boot, alpha=2 * (1 - conf), seed=seed)[1]
        cb_up = cluster_bootstrap_ci(harm.astype(np.float64), gl, n_boot=n_boot, alpha=2 * (1 - conf), seed=seed)[1]
    else:
        t_up = b_up = cb_up = _NAN
    any_h = int(np.count_nonzero(fr > 0))
    out.update({"n_sources": int(k), "source_mean_rate": mean_fr,
                "source_t_upper": float(min(t_up, 1.0)) if np.isfinite(t_up) else _NAN,
                "source_boot_upper": float(b_up), "cluster_boot_upper_pooled": float(cb_up),
                "n_sources_any_harm": any_h, "sources_any_harm_rate": any_h / k,
                "sources_any_harm_cp_upper": float(clopper_pearson_upper(any_h, k, conf))})
    if alpha is not None:
        out["certified_source_t"] = bool(np.isfinite(t_up) and t_up <= alpha)
        out["certified_sources_any_harm"] = bool(out["sources_any_harm_cp_upper"] <= alpha)
    return out


# ==========================================================================================================
# 9. Repeated-split validity check
# ==========================================================================================================
_RESPLIT_METHODS = ("crc", "crc_clustered", "crc_db", "ltt", "beta", "beta_clustered")


def resplit_validity(scores, harm=None, groups=None, alpha: float = 0.05, n_splits: int = 1000,
                     cal_frac: float = 0.5, seed: int = 0, method: Union[str, Callable] = "crc",
                     delta: float = 0.1, b_max: float = 10.0, grid=None) -> Dict[str, object]:
    r"""Repeated random calibration/validation splits inside the calibration data (implementation check).

    Units are split at random, by source when ``groups`` is given, into a calibration part (fraction
    ``cal_frac``) and a validation part.  The gate is fitted on the first part, and its realised risk and
    coverage are measured on the second.  Because a validation unit and the calibration part are exchangeable
    under a uniformly random split of a fixed pool, the CRC theorem applies to every split.  The **mean**
    realised risk over splits must therefore be :math:`\le\alpha` up to Monte-Carlo error, for any pool.  For
    LTT, the fraction of splits whose realised conditional risk exceeds α should be about δ or less.  This is
    inflated by validation noise.

    Parameters
    ----------
    scores : array_like, shape (n,)
        Harm scores; for ``method="beta"``/``"beta_clustered"`` the roots :math:`\beta^*_i`.
    harm : array_like, shape (n,)
        Boolean harm indicators (``"crc"``, ``"crc_clustered"``, ``"ltt"``, callables); ΔPSNR in dB for
        ``"crc_db"``; ignored for the β methods.
    groups : array_like, optional
        Source labels; required for the ``*_clustered`` methods; with any method the split is by source.
    alpha : float
        Target level (dB for ``"crc_db"``).
    n_splits, cal_frac, seed
        Number of splits, calibration fraction of the units, RNG seed.
    method : str or callable
        ``"crc"`` (:func:`crc_gate`, image-level risk), ``"crc_clustered"`` (:func:`crc_gate_clustered`,
        source-level risk), ``"crc_db"`` (:func:`crc_gate_db`, source-level when ``groups``), ``"ltt"``
        (:func:`ltt_conditional_gate` with ``delta``, risk = conditional harm rate), ``"beta"`` /
        ``"beta_clustered"`` (:func:`crc_beta` / :func:`crc_beta_clustered`, risk = fraction harmed at β̂,
        "coverage" = β̂), or ``f(score_cal, harm_cal, groups_cal) -> tau`` (image-level joint risk).
    delta, b_max, grid
        Passed to the LTT, dB and grid-based methods.

    Returns
    -------
    dict
        ``mean_risk``, ``se_risk`` (Monte-Carlo s.e. of the mean), ``risk_q05/q50/q95``,
        ``frac_risk_above_alpha``, ``mean_coverage`` and quantiles, ``mean_risk_pooled`` (pooled image rate),
        ``level``, ``alpha``, ``n_splits`` and the per-split arrays ``risk``, ``risk_pooled``, ``coverage``,
        ``threshold``.
    """
    s = _as_scores(scores)
    n = len(s)
    if not callable(method) and method not in _RESPLIT_METHODS:
        raise ValueError(f"method must be one of {_RESPLIT_METHODS} or a callable")
    if method in ("crc_clustered", "beta_clustered") and groups is None:
        raise ValueError(f"method {method!r} needs groups")
    if groups is not None:
        names, inv = _group_index(groups, n)
        n_units = len(names)
    else:
        inv, n_units = np.arange(n), n
    sizes = np.bincount(inv, minlength=n_units).astype(np.float64)
    n_cal = int(round(cal_frac * n_units))
    if not (1 <= n_cal <= n_units - 1):
        raise ValueError("cal_frac leaves an empty calibration or validation part")
    if method == "crc_db":
        dps = np.asarray(harm, dtype=np.float64).ravel()
        loss = np.clip(-dps, 0.0, b_max)
    elif method in ("beta", "beta_clustered"):
        loss = np.ones(n)
    else:
        hb = _as_bool(harm, n)
        loss = hb.astype(np.float64)
    source_level = method in ("crc_clustered", "beta_clustered") or (method == "crc_db" and groups is not None)
    rng = np.random.default_rng(seed)
    risk = np.empty(n_splits)
    pooled = np.empty(n_splits)
    cov = np.empty(n_splits)
    thr = np.empty(n_splits)
    for b in range(n_splits):
        cal_u = np.zeros(n_units, dtype=bool)
        cal_u[rng.permutation(n_units)[:n_cal]] = True
        cal = cal_u[inv]
        val = ~cal
        sc, gc = s[cal], (inv[cal] if groups is not None else None)
        if callable(method):
            t = float(method(sc, hb[cal], gc))
        elif method == "crc":
            t = crc_gate(sc, hb[cal], alpha)
        elif method == "crc_clustered":
            t = crc_gate_clustered(sc, hb[cal], gc, alpha, grid=grid)
        elif method == "crc_db":
            t = crc_gate_db(sc, dps[cal], alpha, b_max=b_max, groups=gc, grid=grid)
        elif method == "ltt":
            t = ltt_conditional_gate(sc, hb[cal], alpha, delta=delta, grid=grid)
        elif method == "beta":
            t = crc_beta(sc, alpha)
        else:
            t = crc_beta_clustered(sc, gc, alpha, grid=grid)
        rv = s[val] < t
        lv = loss[val] * rv
        pooled[b] = lv.mean()
        if method == "ltt":
            risk[b] = lv.sum() / rv.sum() if rv.any() else 0.0
        elif source_level:
            vu = ~cal_u
            risk[b] = float(np.mean(np.bincount(inv[val], weights=lv, minlength=n_units)[vu] / sizes[vu]))
        else:
            risk[b] = pooled[b]
        cov[b] = t if method in ("beta", "beta_clustered") else rv.mean()
        thr[b] = t
    q = lambda a, p: float(np.quantile(a, p))  # noqa: E731
    return {"method": method if isinstance(method, str) else getattr(method, "__name__", "callable"),
            "level": "conditional" if method == "ltt" else ("source" if source_level else "image"),
            "alpha": float(alpha), "n_splits": int(n_splits), "n_units": int(n_units), "n_cal_units": n_cal,
            "mean_risk": float(risk.mean()), "se_risk": float(risk.std(ddof=1) / math.sqrt(n_splits))
            if n_splits > 1 else _NAN, "risk_q05": q(risk, 0.05), "risk_q50": q(risk, 0.5),
            "risk_q95": q(risk, 0.95), "frac_risk_above_alpha": float(np.mean(risk > alpha)),
            "mean_risk_pooled": float(pooled.mean()), "mean_coverage": float(cov.mean()),
            "coverage_q05": q(cov, 0.05), "coverage_q50": q(cov, 0.5), "coverage_q95": q(cov, 0.95),
            "risk": risk, "risk_pooled": pooled, "coverage": cov, "threshold": thr}


# ==========================================================================================================
# 10. Harm-predictor features and scorer
# ==========================================================================================================
def _masked_mean(v: np.ndarray, m: np.ndarray) -> float:
    k = int(np.count_nonzero(m))
    return float(np.sum(v, where=m, dtype=np.float64) / k) if k else 0.0


def harm_features(x: np.ndarray, out: np.ndarray, s_map: np.ndarray,
                  deep_out: Optional[np.ndarray] = None) -> Dict[str, float]:
    r"""Image-level features for a harm predictor, computed **without ground truth**.

    Parameters
    ----------
    x, out : ndarray, shape (H, W, 3) or (H, W)
        Input and the gated/restored output in [0, 1].
    s_map : ndarray, shape (H, W)
        Severity map S in [0, 1].
    deep_out : ndarray, optional
        Output of a reference network (e.g. DSRNet) for disagreement features.

    Returns
    -------
    dict of str -> float
        Finite values in a fixed key order (empty regions give 0):

        * ``s_mean``, ``s_p50``, ``s_p90``, ``s_p99``: severity statistics;
        * ``s_area_gt0.3/0.5/0.7``: area fractions;
        * ``s_lcc_gt0.5``: largest 8-connected component of ``S > 0.5`` / image area;
        * ``chg_mean``, ``chg_mean_s_lt0.2``, ``chg_mean_s_lt0.4``, ``chg_mean_s_gt0.5``: mean
          :math:`|out - x|` (channel mean) overall and by severity region;
        * ``chg_energy_rel_s_lt0.2``: mean :math:`\lVert out - x\rVert^2` in ``S < 0.2`` divided by the mean
          squared luminance gradient there (+1e-4), i.e. change energy in "clean" areas relative to structure;
          ``chg_energy_rel`` is the same over the whole image;
        * ``s_tex_corr``: Pearson correlation of S with local texture (std of luminance in a 7×7 window),
          which targets false positives on textured or smooth scenes;
        * ``s_mean_hi_tex``, ``s_mean_lo_tex``, ``s_tex_contrast``: mean S above/below the median texture and
          their difference;
        * with ``deep_out``: ``deep_diff_mean``, ``deep_diff_s_lt0.2``, ``deep_diff_s_gt0.5``, the mean
          :math:`|out - deep\_out|` overall and in low/high-severity regions.

    Notes
    -----
    About 20–40 ms for 512×512 on one CPU core (float32, OpenCV filters).
    """
    x = np.asarray(x, dtype=np.float32)
    o = np.asarray(out, dtype=np.float32)
    S = np.asarray(s_map, dtype=np.float32)
    if x.ndim == 2:
        x, o = x[..., None], o[..., None]
    if S.ndim == 3:
        S = S[..., 0]
    if x.shape != o.shape or S.shape != x.shape[:2]:
        raise ValueError("x and out must have the same shape and s_map must be H x W")
    hw = S.size
    f: Dict[str, float] = {}
    f["s_mean"] = float(S.mean(dtype=np.float64))
    p50, p90, p99 = np.percentile(S, [50, 90, 99])
    f["s_p50"], f["s_p90"], f["s_p99"] = float(p50), float(p90), float(p99)
    for th in (0.3, 0.5, 0.7):
        f[f"s_area_gt{th}"] = float(np.count_nonzero(S > th) / hw)
    hi = S > 0.5
    if hi.any():
        ncc, _, st, _ = cv2.connectedComponentsWithStats(hi.astype(np.uint8), connectivity=8)
        f["s_lcc_gt0.5"] = float(st[1:, cv2.CC_STAT_AREA].max() / hw) if ncc > 1 else 0.0
    else:
        f["s_lcc_gt0.5"] = 0.0
    diff = o - x
    ad = np.abs(diff).mean(axis=2)
    lo2, lo4 = S < 0.2, S < 0.4
    f["chg_mean"] = float(ad.mean(dtype=np.float64))
    f["chg_mean_s_lt0.2"] = _masked_mean(ad, lo2)
    f["chg_mean_s_lt0.4"] = _masked_mean(ad, lo4)
    f["chg_mean_s_gt0.5"] = _masked_mean(ad, hi)
    Y = luminance(x) if x.shape[2] == 3 else x[..., 0]
    gx, gy = dx(Y), dy(Y)
    g2 = gx * gx + gy * gy
    ce = (diff * diff).sum(axis=2)
    f["chg_energy_rel_s_lt0.2"] = (_masked_mean(ce, lo2) / (_masked_mean(g2, lo2) + 1e-4)) if lo2.any() else 0.0
    f["chg_energy_rel"] = float(ce.mean(dtype=np.float64) / (g2.mean(dtype=np.float64) + 1e-4))
    mu = box(Y, 3)
    tex = np.sqrt(np.maximum(box(Y * Y, 3) - mu * mu, 0.0))
    sv = S.ravel().astype(np.float64)
    tv = tex.ravel().astype(np.float64)
    ms, mt = sv.sum() / hw, tv.sum() / hw
    vs, vt = sv @ sv / hw - ms * ms, tv @ tv / hw - mt * mt
    f["s_tex_corr"] = float((sv @ tv / hw - ms * mt) / math.sqrt(vs * vt)) if vs > 1e-20 and vt > 1e-20 else 0.0
    med = float(np.median(tex))
    ht = tex > med
    f["s_mean_hi_tex"] = _masked_mean(S, ht)
    f["s_mean_lo_tex"] = _masked_mean(S, ~ht)
    f["s_tex_contrast"] = f["s_mean_hi_tex"] - f["s_mean_lo_tex"]
    if deep_out is not None:
        dpo = np.asarray(deep_out, dtype=np.float32)
        if dpo.ndim == 2:
            dpo = dpo[..., None]
        if dpo.shape != o.shape:
            raise ValueError("deep_out must have the shape of out")
        dd = np.abs(o - dpo).mean(axis=2)
        f["deep_diff_mean"] = float(dd.mean(dtype=np.float64))
        f["deep_diff_s_lt0.2"] = _masked_mean(dd, lo2)
        f["deep_diff_s_gt0.5"] = _masked_mean(dd, hi)
    return f


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


FeatureInput = Union[np.ndarray, Sequence[Mapping[str, float]], Mapping[str, Sequence[float]]]


class HarmScorer:
    r"""Low-capacity harm ranking model: ``score()`` is larger when harm is more likely.

    Its scores are *rankings*, not calibrated probabilities.  Validity comes only from the CRC/LTT
    calibration on a disjoint split (fit on e.g. 60 % of the calibration *sources*, calibrate on the other
    40 %), and a weak scorer only lowers coverage.

    Parameters
    ----------
    method : {"logistic", "quantile"}
        ``"logistic"``: class-balanced logistic regression (median imputation + standardisation) on
        harm = ``dpsnr < -delta_db``, as in SafeRestore; score = decision function (log-odds).
        ``"quantile"``: ``HistGradientBoostingRegressor(loss="quantile", quantile=quantile)`` on ΔPSNR, a
        lower-quantile regression; score = −(predicted lower quantile of ΔPSNR).
    delta_db : float
        Harm margin for the logistic target.
    quantile : float
        Quantile level of the boosted regression (default 0.1).
    C : float
        Inverse L2 strength of the logistic regression.
    random_state : int
        Fixed seed; fitting is deterministic (no early stopping or subsampling).
    max_iter, learning_rate, max_leaf_nodes, min_samples_leaf, l2_regularization
        Boosting hyper-parameters (low capacity by default).
    n_threads : int or None
        Thread limit (OpenMP/BLAS, via ``threadpoolctl``) during ``fit``/``score``; default 1, which is plenty
        for calibration-sized data and avoids oversubscribing a shared machine.  ``None`` = library default.

    Attributes
    ----------
    feature_names_ : list of str or None
        Key order used when features are given as dicts.
    model_ : sklearn estimator or None
        The fitted model (None if the logistic target had a single class; then ``score`` is constant).
    """

    def __init__(self, method: str = "logistic", delta_db: float = 1.0, quantile: float = 0.1, C: float = 1.0,
                 random_state: int = 0, max_iter: int = 200, learning_rate: float = 0.05,
                 max_leaf_nodes: int = 15, min_samples_leaf: int = 20, l2_regularization: float = 0.0,
                 n_threads: Optional[int] = 1):
        if method not in ("logistic", "quantile"):
            raise ValueError("method must be 'logistic' or 'quantile'")
        self.method = method
        self.delta_db = float(delta_db)
        self.quantile = float(quantile)
        self.C = float(C)
        self.random_state = int(random_state)
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)
        self.max_leaf_nodes = int(max_leaf_nodes)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.n_threads = n_threads
        self.feature_names_: Optional[List[str]] = None
        self.model_ = None
        self.constant_: Optional[float] = None

    # -- feature handling -------------------------------------------------------------------------------
    def _matrix(self, features: FeatureInput, fit: bool) -> np.ndarray:
        if isinstance(features, Mapping):
            names = list(features.keys()) if fit or self.feature_names_ is None else self.feature_names_
            if fit:
                self.feature_names_ = names
            return np.column_stack([np.asarray(features[k], dtype=np.float64) for k in names])
        if isinstance(features, np.ndarray):
            X = np.asarray(features, dtype=np.float64)
            return X[None, :] if X.ndim == 1 else X
        rows = list(features)
        if rows and isinstance(rows[0], Mapping):
            if fit:
                self.feature_names_ = list(rows[0].keys())
            names = self.feature_names_ or list(rows[0].keys())
            return np.asarray([[float(r[k]) for k in names] for r in rows], dtype=np.float64)
        X = np.asarray(rows, dtype=np.float64)
        return X[None, :] if X.ndim == 1 else X

    def _build(self):
        if self.method == "logistic":
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000,
                                                    random_state=self.random_state))
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(loss="quantile", quantile=self.quantile, max_iter=self.max_iter,
                                             learning_rate=self.learning_rate, max_leaf_nodes=self.max_leaf_nodes,
                                             min_samples_leaf=self.min_samples_leaf,
                                             l2_regularization=self.l2_regularization, early_stopping=False,
                                             random_state=self.random_state)

    def _limits(self):
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=self.n_threads) if self.n_threads is not None else _NullContext()

    # -- API ----------------------------------------------------------------------------------------------
    def fit(self, features: FeatureInput, dpsnr) -> "HarmScorer":
        """Fit on the features and ΔPSNR (dB) of the *fitting* split (never the calibration split)."""
        X = self._matrix(features, fit=True)
        y = np.asarray(dpsnr, dtype=np.float64).ravel()
        if len(y) != len(X):
            raise ValueError("features and dpsnr must have the same length")
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        self.model_, self.constant_ = None, None
        if self.method == "logistic":
            harm = (y < -self.delta_db).astype(int)
            if harm.min() == harm.max():
                self.constant_ = float(harm[0]) if len(harm) else 0.0
                return self
            with self._limits():
                self.model_ = self._build().fit(X, harm)
        else:
            with self._limits():
                self.model_ = self._build().fit(X, y)
        return self

    def score(self, features: FeatureInput) -> np.ndarray:
        """Harm scores (larger = more likely harmful), one per row/dict."""
        X = self._matrix(features, fit=False)
        if self.constant_ is not None:
            return np.full(len(X), self.constant_)
        if self.model_ is None:
            raise RuntimeError("HarmScorer is not fitted")
        with self._limits():
            if self.method == "logistic":
                return np.asarray(self.model_.decision_function(X), dtype=np.float64)
            return -np.asarray(self.model_.predict(X), dtype=np.float64)

    def __repr__(self) -> str:
        return f"HarmScorer(method={self.method!r}, delta_db={self.delta_db}, random_state={self.random_state})"


# ==========================================================================================================
# 11. Risk–coverage curves and AUGRC
# ==========================================================================================================
def risk_coverage_curve(scores, harm, gain=None) -> Dict[str, np.ndarray]:
    r"""Empirical (generalized) risk–coverage curve of the gate "restore iff score < τ".

    Images are restored in increasing score order; tied scores enter together (a strict threshold cannot
    split them).  At coverage :math:`c` (fraction restored):

    * ``selective_risk`` = harmful among restored / restored (NaN at coverage 0);
    * ``generalized_risk`` = harmful *and* restored / all images, the joint rate that :func:`crc_gate`
      controls (Traub et al., NeurIPS 2024, arXiv 2407.01032);
    * with ``gain`` (ΔPSNR): ``mean_gain`` = Σ restored ΔPSNR / n (unrestored images contribute 0) and
      ``selective_gain`` = mean ΔPSNR among restored.

    ``thresholds[j]`` realises point ``j`` (restore iff ``score < thresholds[j]``).  ``augrc`` is the
    trapezoidal area under the generalized curve, i.e. the average rate of undetected failures (harmful
    images restored) over all coverages.  With ties interpolated linearly it equals
    :math:`(1-\mathrm{AUROC})\,p(1-p) + p^2/2`, where p is the harm rate and AUROC that of the score for
    separating harmful from harmless images.  Random gate: p/2; oracle: p²/2.
    """
    s = _as_scores(scores)
    h = _as_bool(harm, len(s))
    n = len(s)
    if n == 0:
        raise ValueError("empty input")
    u, inv = np.unique(s, return_inverse=True)
    inv = np.asarray(inv).ravel()
    cnt = np.bincount(inv, minlength=len(u)).astype(np.float64)
    fails = np.bincount(inv, weights=h.astype(np.float64), minlength=len(u))
    cum_n = np.concatenate([[0.0], np.cumsum(cnt)])
    cum_f = np.concatenate([[0.0], np.cumsum(fails)])
    cov = cum_n / n
    gr = cum_f / n
    with np.errstate(invalid="ignore", divide="ignore"):
        sel = np.where(cum_n > 0, cum_f / np.maximum(cum_n, 1.0), _NAN)
    out = {"coverage": cov, "selective_risk": sel, "generalized_risk": gr,
           "thresholds": np.concatenate([u, [_INF]]),
           "augrc": float(np.sum(np.diff(cov) * (gr[1:] + gr[:-1]) / 2.0)), "harm_rate": float(h.mean())}
    if gain is not None:
        gv = np.asarray(gain, dtype=np.float64).ravel()
        if len(gv) != n:
            raise ValueError("gain must have one value per image")
        cg = np.concatenate([[0.0], np.cumsum(np.bincount(inv, weights=gv, minlength=len(u)))])
        out["mean_gain"] = cg / n
        with np.errstate(invalid="ignore", divide="ignore"):
            out["selective_gain"] = np.where(cum_n > 0, cg / np.maximum(cum_n, 1.0), _NAN)
    return out


def augrc(scores, harm) -> float:
    """Area under the generalized risk–coverage curve (see :func:`risk_coverage_curve`); lower is better."""
    return risk_coverage_curve(scores, harm)["augrc"]


def random_gate_curve(harm, n_points: int = 101, gain=None) -> Dict[str, np.ndarray]:
    r"""Expected risk–coverage curve of a random gate (restores a uniformly random subset of size cn).

    Generalized risk :math:`= p\,c`, selective risk :math:`= p` (NaN at c = 0), AUGRC :math:`= p/2`; with
    ``gain``, ``mean_gain`` :math:`= c\,\overline{\Delta}`.
    """
    h = np.asarray(harm).ravel().astype(bool)
    p = float(h.mean())
    c = np.linspace(0.0, 1.0, int(n_points))
    out = {"coverage": c, "generalized_risk": p * c,
           "selective_risk": np.where(c > 0, p, _NAN), "augrc": p / 2.0, "harm_rate": p}
    if gain is not None:
        g = float(np.mean(np.asarray(gain, dtype=np.float64)))
        out["mean_gain"] = c * g
        out["selective_gain"] = np.where(c > 0, g, _NAN)
    return out


def oracle_gate_curve(harm, gain=None) -> Dict[str, np.ndarray]:
    r"""Risk–coverage curve of the oracle ordering, the best any score can do.

    Images are restored in decreasing true ΔPSNR (``gain``) if given, otherwise harmless images first.  Its
    AUGRC is :math:`p^2/2` when the ordering puts every harmful image last.
    """
    h = np.asarray(harm).ravel().astype(bool)
    sc = -np.asarray(gain, dtype=np.float64).ravel() if gain is not None else h.astype(np.float64)
    return risk_coverage_curve(sc, h, gain=gain)
