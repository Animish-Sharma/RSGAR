r"""Severity-guided fusion of a deep reflection-removal output with its input.

Released single-image reflection-removal networks gain several dB on real photographs but rewrite the pixels
that need no change: outside the reflection mask :math:`|I - T| \le 5/255` they lose 6-9 dB PSNR, and 9-29 % of
real images end up worse than the input.  This module blends the network output back with the input under the
control of a per-pixel severity map:

.. math::
    \hat T \;=\; I + g(S)\odot(D - I) \;=\; \big(1 - g(S)\big)\,I + g(S)\,D ,

with :math:`I` the input (mixture), :math:`D` the network output, :math:`S\in[0,1]^{H\times W}` a severity map
(an RSGAR map, Dong et al.'s predicted reflection, Zhu et al.'s location map, ...) and a **blend curve**
:math:`g:[0,1]\to[0,1]` that is monotone non-decreasing (more severity, more of the network).  :math:`g\equiv 0`
returns the input, :math:`g\equiv 1` the network output.

Closed form of the fit
======================
At a pixel :math:`p` write the network change :math:`d = D - I` and the needed change :math:`e = T - I`
(RGB vectors; :math:`T` is the ground-truth transmission, needed only for fitting and for the oracles).  The
squared error of the blend with weight :math:`g` is

.. math::
    \lVert g\,d - e\rVert^2 = g^2\lVert d\rVert^2 - 2g\langle e,d\rangle + \lVert e\rVert^2
    = \lVert d\rVert^2\,(g - w^*)^2 + \lVert e\rVert^2 - \frac{\langle e,d\rangle^2}{\lVert d\rVert^2},
    \qquad w^* = \frac{\langle e,d\rangle}{\lVert d\rVert^2},

(complete the square in :math:`g`).  Quantise :math:`S` into bins :math:`b` with centres :math:`c_b` and let
:math:`g` be constant, :math:`g_b = g(c_b)`, on a bin.  Summed over the pixels of bin :math:`b` (of any number of
images) the error is

.. math::
    \mathrm{SSE}_b(g_b) = g_b^2 A_b - 2 g_b B_b + C_b = A_b\,(g_b - y_b)^2 + C_b - B_b^2/A_b,
    \qquad A_b = \sum\lVert d\rVert^2,\; B_b = \sum\langle e,d\rangle,\; C_b = \sum\lVert e\rVert^2,\;
    y_b = B_b / A_b .

So the three per-bin sums (plus a pixel count) are **sufficient statistics** (:class:`FusionStats`; memory
:math:`O(n_\mathrm{bins})` whatever the number of images), and

* the total error of *any* binned curve is :math:`\sum_b g_b^2A_b - 2g_bB_b + C_b` (:meth:`FusionStats.sse`);
* minimising it over monotone :math:`g` with :math:`0\le g\le 1` is **weighted isotonic regression** of
  :math:`y_b` on :math:`c_b` with weights :math:`A_b` (:func:`fit_isotonic`).  It equals the pixel-level weighted
  isotonic regression of :math:`w^*_p` with weights :math:`\lVert d_p\rVert^2` whenever the pixels of a bin share
  one severity value (8-bit maps on the default 256-bin grid): isotonic regression pools tied abscissae into
  their weighted mean :math:`\sum\lVert d\rVert^2 w^*/\sum\lVert d\rVert^2 = B_b/A_b` with the summed weight
  :math:`A_b`.  The bounds are imposed by **clipping the unconstrained isotonic solution** to :math:`[0,1]` (the
  exact solution of bounded isotonic regression; scikit-learn's ``y_min`` / ``y_max``).  Clipping the targets
  :math:`y_b` *before* the fit would not be optimal (targets 3 and -1 with equal weights: clipping first gives
  0.5, 0.5 with error 8.5, clipping after gives 1, 1 with error 8);
* the best **constant** is :math:`w_c = \mathrm{clip}(\sum B/\sum A, 0, 1)` (a convex quadratic in one
  variable; :func:`fit_constant`), the fair "constant strength" baseline;
* a two-parameter **logistic** :math:`g(S) = 1/(1+e^{-(a+bS)})`, :math:`b\ge 0`, is fitted by minimising the same
  exact quadratic loss with L-BFGS-B and the analytic gradient (:func:`fit_logistic`);
* the **asymmetric** variant adds :math:`\lambda\sum_b A_b\,\rho(c_b)\,g_b^2` with the ramp
  :math:`\rho(c) = \max(0, 1 - c/\tau)`: a ridge pull of :math:`g` towards 0 that is strongest at :math:`S=0` and
  vanishes at :math:`S\ge\tau`.  Because :math:`(g-y)^2 + \lambda\rho g^2 = (1+\lambda\rho)\,(g -
  y/(1+\lambda\rho))^2 + \mathrm{const}`, it is still a weighted isotonic regression, with targets
  :math:`y_b/(1+\lambda\rho_b)` and weights :math:`A_b(1+\lambda\rho_b)`.  It encodes the asymmetry of the
  damage (over-applying the network in clean regions costs 6-9 dB, under-applying it in reflection regions
  costs less) at the price of a slightly higher calibration error; a CBDNet-style asymmetric loss on
  :math:`g - w^*` itself is not available from the binned sums (it needs the per-pixel distribution of
  :math:`w^*`).

Two severity maps :math:`(S_1, S_2)` are combined either pixel-wise (:func:`combine_severity`: maximum or mean,
both monotone in each argument) followed by the 1-D fit, or by a **2-D monotone fit** on a coarse grid
(:func:`fit_isotonic_2d`): the same sufficient statistics on a :math:`k\times k` grid of :math:`(S_1, S_2)` cells
and weighted isotonic regression under the product order (non-decreasing in each argument), solved by Dykstra's
alternating projections onto the row-monotone and the column-monotone cones (each projection is a set of 1-D
weighted isotonic regressions under the same weighted norm, so Dykstra converges to the exact weighted
projection onto their intersection).  The grid values are applied with bilinear interpolation, which keeps the
monotonicity.

Oracles (need :math:`T`; reporting only): the per-image best constant (:func:`oracle_image_constant`), the
per-pixel optimum :math:`\mathrm{clip}(w^*, 0, 1)` (:func:`oracle_pixel_weights`, the upper bound of any
per-pixel blend) and the per-image gate that keeps the better of :math:`I` and :math:`D`
(:func:`oracle_image_gate`).

Variants (all without ground truth at application time; :class:`FusionVariant`):

* **guided-filter smoothing** of the weight map :math:`g(S)` with the input as guide (:func:`guided_filter`; a
  box-filter implementation of He et al.'s guided filter on the luminance of :math:`I`);
* **masked colour correction** (:func:`fit_colour_map`): per image, a per-channel affine map :math:`D_c \to I_c`
  fitted by Huber-IRLS on the low-severity pixels :math:`S < \tau` (where the network should change nothing) and
  applied to :math:`D` before blending (after Le & Samaras' per-channel fit on non-shadow pixels);
* **frequency split** (:func:`frequency_split`): :math:`d = d_\mathrm{low} + d_\mathrm{high}` with a Gaussian
  low-pass of width :math:`\sigma`; the output :math:`I + d_\mathrm{low} + g(S)\,d_\mathrm{high}` applies the
  network's low-frequency (tone) change everywhere and gates only the high-frequency part.  Its curve is fitted
  with the same closed form on :math:`d \leftarrow d_\mathrm{high}` and :math:`e \leftarrow e - d_\mathrm{low}`.

Every output is clipped to :math:`[0,1]`; for a convex blend of :math:`I` and :math:`D` this is a no-op, and in
general it can only reduce the error against a target in :math:`[0,1]`, so the fitted loss is an upper bound of
the applied loss.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

DEFAULT_BINS = 256          # 8-bit maps fall exactly on the bin centres k / 255
DEFAULT_GRID_2D = 16        # coarse grid of the two-map fit
_EPS_W = 1e-12              # relative weight of an empty cell in the 2-D fit


# ======================================================================================================================
# Binning
# ======================================================================================================================
def bin_centres(n_bins: int = DEFAULT_BINS) -> np.ndarray:
    """Centres :math:`c_k = k/(n-1)`, :math:`k = 0..n-1`, of the severity bins (both ends included, so a map stored
    as 8-bit PNG, values :math:`k/255`, falls exactly on the centres of the default 256-bin grid)."""
    n = int(n_bins)
    if n < 2:
        raise ValueError("n_bins must be at least 2")
    return np.arange(n, dtype=np.float64) / (n - 1)


def bin_index(S: np.ndarray, n_bins: int = DEFAULT_BINS) -> np.ndarray:
    """Index of the nearest bin centre for every value of ``S`` (clipped to ``[0,1]``; NaN counts as 0)."""
    s = np.nan_to_num(np.asarray(S, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    return np.rint(np.clip(s, 0.0, 1.0) * (int(n_bins) - 1)).astype(np.int64)


def _as_rgb64(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return a[..., None] if a.ndim == 2 else a


def pixel_terms(d: np.ndarray, e: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Per-pixel :math:`(\lVert d\rVert^2, \langle e,d\rangle, \lVert e\rVert^2)` of two ``H x W x C`` residuals
    (summed over the channels), as float64 ``H x W`` arrays."""
    d = _as_rgb64(d)
    e = _as_rgb64(e)
    if d.shape != e.shape:
        raise ValueError(f"d and e differ in shape: {d.shape} vs {e.shape}")
    return np.einsum("hwc,hwc->hw", d, d), np.einsum("hwc,hwc->hw", e, d), np.einsum("hwc,hwc->hw", e, e)


# ======================================================================================================================
# Sufficient statistics
# ======================================================================================================================
@dataclass
class FusionStats:
    r"""Per-bin sufficient statistics of the blend :math:`I + g(S)(D - I)` against :math:`T`.

    ``A[b]`` :math:`=\sum\lVert d\rVert^2`, ``B[b]`` :math:`=\sum\langle e,d\rangle`, ``C[b]``
    :math:`=\sum\lVert e\rVert^2` and ``N[b]`` (pixel count) over the pixels whose severity falls in bin ``b``
    (sums over the colour channels; ``n_channels`` records their number so that :meth:`mse` is per value).  With
    one severity map the arrays have shape ``(n_bins,)``; with two (``ndim = 2``) they have shape
    ``(n_bins, n_bins)`` with the first map along axis 0.  Statistics of several images add up (``+``,
    :meth:`sum`), so a whole data set needs :math:`O(n_\mathrm{bins})` memory; keep one object per image (or a
    :class:`FusionStatsStack`) for grouped cross-validation and the bootstrap.
    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    N: np.ndarray
    n_channels: int = 3

    # ---- construction -------------------------------------------------------------------------------------------
    @classmethod
    def zeros(cls, n_bins: int = DEFAULT_BINS, ndim: int = 1, n_channels: int = 3) -> "FusionStats":
        shape = (int(n_bins),) * int(ndim)
        z = lambda: np.zeros(shape, np.float64)  # noqa: E731
        return cls(z(), z(), z(), z(), int(n_channels))

    @classmethod
    def from_residuals(cls, d: np.ndarray, e: np.ndarray, S: Union[np.ndarray, Sequence[np.ndarray]],
                       n_bins: int = DEFAULT_BINS, valid: Optional[np.ndarray] = None) -> "FusionStats":
        r"""Statistics of one image from the gated change ``d`` and the needed change ``e`` (``H x W x C``).

        ``S`` is one ``H x W`` map (1-D statistics) or a pair ``(S1, S2)`` (2-D statistics on an
        ``n_bins x n_bins`` grid).  ``valid`` (optional boolean ``H x W``) restricts the pixels."""
        dd, ed, ee = pixel_terms(d, e)
        maps = [S] if isinstance(S, np.ndarray) else list(S)
        if len(maps) not in (1, 2):
            raise ValueError("S must be one map or a pair of maps")
        for m in maps:
            if np.shape(m) != dd.shape:
                raise ValueError(f"severity map {np.shape(m)} does not match the image {dd.shape}")
        n = int(n_bins)
        idx = bin_index(maps[0], n)
        if len(maps) == 2:
            idx = idx * n + bin_index(maps[1], n)
        idx = idx.ravel()
        keep = None if valid is None else np.asarray(valid, bool).ravel()
        if keep is not None:
            idx = idx[keep]
        size = n ** len(maps)
        shape = (n,) * len(maps)

        def acc(v):
            v = v.ravel() if keep is None else v.ravel()[keep]
            return np.bincount(idx, weights=v, minlength=size).reshape(shape)

        return cls(acc(dd), acc(ed), acc(ee), np.bincount(idx, minlength=size).reshape(shape).astype(np.float64),
                   int(_as_rgb64(d).shape[-1]))

    @classmethod
    def from_images(cls, I: np.ndarray, D: np.ndarray, T: np.ndarray, S: Union[np.ndarray, Sequence[np.ndarray]],
                    n_bins: int = DEFAULT_BINS, valid: Optional[np.ndarray] = None) -> "FusionStats":
        """Statistics of the plain blend: ``d = D - I``, ``e = T - I``."""
        I64 = _as_rgb64(I)
        return cls.from_residuals(_as_rgb64(D) - I64, _as_rgb64(T) - I64, S, n_bins, valid)

    # ---- algebra ------------------------------------------------------------------------------------------------
    @property
    def n_bins(self) -> int:
        return int(self.A.shape[0])

    @property
    def ndim(self) -> int:
        return int(self.A.ndim)

    def __add__(self, other: "FusionStats") -> "FusionStats":
        if self.A.shape != other.A.shape:
            raise ValueError("cannot add statistics of different bin grids")
        return FusionStats(self.A + other.A, self.B + other.B, self.C + other.C, self.N + other.N, self.n_channels)

    def __iadd__(self, other: "FusionStats") -> "FusionStats":
        if self.A.shape != other.A.shape:
            raise ValueError("cannot add statistics of different bin grids")
        self.A += other.A
        self.B += other.B
        self.C += other.C
        self.N += other.N
        return self

    @staticmethod
    def sum(items: Iterable["FusionStats"]) -> "FusionStats":
        items = list(items)
        if not items:
            raise ValueError("nothing to sum")
        out = FusionStats(items[0].A.copy(), items[0].B.copy(), items[0].C.copy(), items[0].N.copy(),
                          items[0].n_channels)
        for s in items[1:]:
            out += s
        return out

    # ---- derived quantities -------------------------------------------------------------------------------------
    def centres(self) -> np.ndarray:
        return bin_centres(self.n_bins)

    def targets(self) -> np.ndarray:
        r"""Per-bin optimal weight :math:`y_b = B_b/A_b` (NaN where :math:`A_b = 0`)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.A > 0, self.B / np.where(self.A > 0, self.A, 1.0), np.nan)

    def constant(self) -> float:
        r"""Unclipped best constant :math:`\sum B/\sum A` (0 when the network changes nothing)."""
        a = float(self.A.sum())
        return float(self.B.sum() / a) if a > 0 else 0.0

    def sse(self, g_values: Union[float, np.ndarray]) -> float:
        r"""Total squared error :math:`\sum_b g_b^2A_b - 2g_bB_b + C_b` of a binned curve (``g_values`` per bin, or
        one constant)."""
        g = np.broadcast_to(np.asarray(g_values, np.float64), self.A.shape)
        return float(np.sum(g * g * self.A - 2.0 * g * self.B + self.C))

    def mse(self, g_values: Union[float, np.ndarray]) -> float:
        """:meth:`sse` per pixel value (pixels x channels)."""
        n = float(self.N.sum()) * self.n_channels
        return self.sse(g_values) / n if n > 0 else float("nan")

    def to_json(self) -> Dict[str, Any]:
        return {"A": self.A.tolist(), "B": self.B.tolist(), "C": self.C.tolist(), "N": self.N.tolist(),
                "n_channels": self.n_channels}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "FusionStats":
        return cls(*(np.asarray(d[k], np.float64) for k in "ABCN"), int(d.get("n_channels", 3)))


class FusionStatsStack:
    """Per-image :class:`FusionStats` of one bin grid, stacked as ``(n_images, *grid)`` arrays.

    :meth:`total` sums a subset (training folds), :meth:`weighted_total` sums with per-image multiplicities (the
    cluster bootstrap), :meth:`per_image_constants` gives the per-image oracle constants."""

    def __init__(self, items: Sequence[FusionStats]):
        items = list(items)
        if not items:
            raise ValueError("empty stack")
        shapes = {s.A.shape for s in items}
        if len(shapes) != 1:
            raise ValueError(f"mixed bin grids: {shapes}")
        self.A = np.stack([s.A for s in items])
        self.B = np.stack([s.B for s in items])
        self.C = np.stack([s.C for s in items])
        self.N = np.stack([s.N for s in items])
        self.n_channels = items[0].n_channels

    def __len__(self) -> int:
        return int(self.A.shape[0])

    def __getitem__(self, i: int) -> FusionStats:
        return FusionStats(self.A[i].copy(), self.B[i].copy(), self.C[i].copy(), self.N[i].copy(), self.n_channels)

    def total(self, idx: Optional[Sequence[int]] = None) -> FusionStats:
        sel = slice(None) if idx is None else np.asarray(idx, dtype=np.int64)
        return FusionStats(self.A[sel].sum(0), self.B[sel].sum(0), self.C[sel].sum(0), self.N[sel].sum(0),
                           self.n_channels)

    def weighted_total(self, mult: np.ndarray) -> FusionStats:
        w = np.asarray(mult, np.float64)
        return FusionStats(*(np.tensordot(w, x, axes=(0, 0)) for x in (self.A, self.B, self.C, self.N)),
                           self.n_channels)

    def per_image_constants(self) -> np.ndarray:
        r"""Per-image oracle constants :math:`\mathrm{clip}(\sum_i B/\sum_i A, 0, 1)`."""
        a = self.A.reshape(len(self), -1).sum(1)
        b = self.B.reshape(len(self), -1).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.clip(np.where(a > 0, b / np.where(a > 0, a, 1.0), 0.0), 0.0, 1.0)


# ======================================================================================================================
# Blend curves
# ======================================================================================================================
class GCurve:
    """A fitted blend curve: ``g(S)`` (``__call__``) in ``[0,1]``, monotone non-decreasing, serialisable with
    :meth:`to_json` / :func:`g_from_json`.  Two-map curves take ``g(S1, S2)``."""

    kind = "base"
    n_inputs = 1

    def __call__(self, S, S2=None) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError

    def binned(self, n_bins: int = DEFAULT_BINS) -> np.ndarray:
        """Values at the bin centres (the 2-D grid for two-map curves)."""
        c = bin_centres(n_bins)
        if self.n_inputs == 2:
            s1, s2 = np.meshgrid(c, c, indexing="ij")
            return np.asarray(self(s1, s2), np.float64)
        return np.asarray(self(c), np.float64)

    def to_json(self) -> Dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "GCurve":
        return g_from_json(d)

    def dumps(self) -> str:
        return json.dumps(self.to_json())


@dataclass
class ConstantG(GCurve):
    """:math:`g(S) \\equiv w` (``w`` in ``[0,1]``)."""

    w: float
    info: Dict[str, Any] = field(default_factory=dict)
    kind = "constant"

    def __call__(self, S, S2=None) -> np.ndarray:
        return np.full(np.shape(S), float(np.clip(self.w, 0.0, 1.0)), dtype=np.float64)

    def to_json(self) -> Dict[str, Any]:
        return {"kind": self.kind, "w": float(self.w), "info": self.info}


@dataclass
class IsotonicG(GCurve):
    """Piecewise-linear monotone curve through the knots ``(x, y)`` (constant beyond the end knots), the
    prediction rule of scikit-learn's ``IsotonicRegression(out_of_bounds="clip")``."""

    x: List[float]
    y: List[float]
    info: Dict[str, Any] = field(default_factory=dict)
    kind = "isotonic"

    def __post_init__(self):
        self.x = [float(v) for v in self.x]
        self.y = [float(v) for v in self.y]
        if len(self.x) != len(self.y) or not self.x:
            raise ValueError("isotonic curve needs matching, non-empty x and y")

    def __call__(self, S, S2=None) -> np.ndarray:
        s = np.clip(np.nan_to_num(np.asarray(S, np.float64), nan=0.0), 0.0, 1.0)
        return np.clip(np.interp(s, self.x, self.y), 0.0, 1.0)

    def to_json(self) -> Dict[str, Any]:
        return {"kind": self.kind, "x": self.x, "y": self.y, "info": self.info}


@dataclass
class LogisticG(GCurve):
    """:math:`g(S) = 1/(1 + \\exp(-(a + bS)))` with :math:`b \\ge 0`."""

    a: float
    b: float
    info: Dict[str, Any] = field(default_factory=dict)
    kind = "logistic"

    def __call__(self, S, S2=None) -> np.ndarray:
        s = np.clip(np.nan_to_num(np.asarray(S, np.float64), nan=0.0), 0.0, 1.0)
        z = float(self.a) + float(self.b) * s
        return 0.5 * (1.0 + np.tanh(0.5 * z))          # = sigmoid(z), overflow-free

    def to_json(self) -> Dict[str, Any]:
        return {"kind": self.kind, "a": float(self.a), "b": float(self.b), "info": self.info}


@dataclass
class Isotonic2DG(GCurve):
    """Monotone (in both arguments) grid ``values[i, j]`` at :math:`(c_i, c_j)`, :math:`c_k = k/(n-1)`, applied by
    bilinear interpolation (``interp="linear"``) or nearest cell (``"nearest"``)."""

    values: List[List[float]]
    interp: str = "linear"
    info: Dict[str, Any] = field(default_factory=dict)
    kind = "isotonic2d"
    n_inputs = 2

    def __post_init__(self):
        self.values = np.asarray(self.values, np.float64).tolist()
        if self.interp not in ("linear", "nearest"):
            raise ValueError("interp must be 'linear' or 'nearest'")

    def __call__(self, S, S2=None) -> np.ndarray:
        if S2 is None:
            raise ValueError("a two-map curve needs g(S1, S2)")
        v = np.asarray(self.values, np.float64)
        n = v.shape[0]
        s1 = np.clip(np.nan_to_num(np.asarray(S, np.float64), nan=0.0), 0.0, 1.0) * (n - 1)
        s2 = np.clip(np.nan_to_num(np.asarray(S2, np.float64), nan=0.0), 0.0, 1.0) * (n - 1)
        if self.interp == "nearest":
            return np.clip(v[np.rint(s1).astype(np.int64), np.rint(s2).astype(np.int64)], 0.0, 1.0)
        i0 = np.clip(np.floor(s1).astype(np.int64), 0, n - 2)
        j0 = np.clip(np.floor(s2).astype(np.int64), 0, n - 2)
        ti, tj = s1 - i0, s2 - j0
        out = ((1 - ti) * (1 - tj) * v[i0, j0] + ti * (1 - tj) * v[i0 + 1, j0]
               + (1 - ti) * tj * v[i0, j0 + 1] + ti * tj * v[i0 + 1, j0 + 1])
        return np.clip(out, 0.0, 1.0)

    def to_json(self) -> Dict[str, Any]:
        return {"kind": self.kind, "values": self.values, "interp": self.interp, "info": self.info}


_KINDS = {c.kind: c for c in (ConstantG, IsotonicG, LogisticG, Isotonic2DG)}


def g_from_json(d: Union[str, Mapping[str, Any]]) -> GCurve:
    """Inverse of ``GCurve.to_json`` (accepts the dict or its JSON text)."""
    if isinstance(d, str):
        d = json.loads(d)
    kind = d.get("kind")
    if kind not in _KINDS:
        raise ValueError(f"unknown curve kind {kind!r}")
    kw = {k: v for k, v in d.items() if k != "kind"}
    return _KINDS[kind](**kw)


# ======================================================================================================================
# Fits from the statistics
# ======================================================================================================================
def asymmetry_ramp(centres: np.ndarray, tau: float) -> np.ndarray:
    r""":math:`\rho(c) = \max(0, 1 - c/\tau)`: 1 at :math:`S=0`, 0 from :math:`S=\tau` on."""
    if tau <= 0:
        return np.zeros_like(np.asarray(centres, np.float64))
    return np.clip(1.0 - np.asarray(centres, np.float64) / float(tau), 0.0, 1.0)


def fit_constant(stats: FusionStats) -> ConstantG:
    r"""Best constant :math:`w_c = \mathrm{clip}(\sum B/\sum A, 0, 1)` (exact minimiser of the binned loss over
    :math:`[0,1]`)."""
    raw = stats.constant()
    return ConstantG(float(np.clip(raw, 0.0, 1.0)), {"unclipped": raw, "n_pixels": float(stats.N.sum())})


def fit_isotonic(stats: FusionStats, asym_lambda: float = 0.0, asym_tau: float = 0.05) -> IsotonicG:
    r"""Weighted isotonic regression of :math:`y_b = B_b/A_b` on the bin centres with weights :math:`A_b`
    (increasing, solution clipped to ``[0,1]``); bins without network change (:math:`A_b = 0`) carry no
    information and are dropped.  ``asym_lambda > 0`` gives the asymmetric fit of the module docstring
    (targets :math:`y_b/(1+\lambda\rho_b)`, weights :math:`A_b(1+\lambda\rho_b)`, ramp width ``asym_tau``)."""
    from sklearn.isotonic import IsotonicRegression
    if stats.ndim != 1:
        raise ValueError("fit_isotonic needs 1-D statistics; use fit_isotonic_2d")
    c = stats.centres()
    ok = stats.A > 0
    if not np.any(ok):
        return IsotonicG([0.0, 1.0], [0.0, 0.0], {"empty": True})
    y = stats.B[ok] / stats.A[ok]
    w = stats.A[ok].copy()
    if asym_lambda > 0:
        f = 1.0 + float(asym_lambda) * asymmetry_ramp(c[ok], asym_tau)
        y, w = y / f, w * f
    ir = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    ir.fit(c[ok], y, sample_weight=w)
    x_knots = np.asarray(ir.X_thresholds_, np.float64)
    y_knots = np.clip(np.asarray(ir.y_thresholds_, np.float64), 0.0, 1.0)
    info = {"n_bins_used": int(ok.sum()), "asym_lambda": float(asym_lambda), "asym_tau": float(asym_tau)}
    return IsotonicG(x_knots.tolist(), y_knots.tolist(), info)


def _logistic_objective(params, c, A, B, pen):
    a, b = params
    z = a + b * c
    g = 0.5 * (1.0 + np.tanh(0.5 * z))
    gp = g * (1.0 - g)
    Ap = A * (1.0 + pen)
    loss = float(np.sum(Ap * g * g - 2.0 * B * g))
    dg = 2.0 * (Ap * g - B)
    return loss, np.array([float(np.sum(dg * gp)), float(np.sum(dg * gp * c))])


def fit_logistic(stats: FusionStats, asym_lambda: float = 0.0, asym_tau: float = 0.05,
                 bounds_a: Tuple[float, float] = (-20.0, 20.0), bounds_b: Tuple[float, float] = (0.0, 80.0)
                 ) -> LogisticG:
    r"""Two-parameter logistic :math:`g(S) = \sigma(a + bS)`, :math:`b \ge 0` (monotone), fitted by minimising the
    exact binned loss :math:`\sum_b A_b(1+\lambda\rho_b)g_b^2 - 2B_bg_b` (``asym_lambda`` = :math:`\lambda`, 0 for
    the plain MSE fit) with L-BFGS-B, the analytic gradient and a small grid of starting points (the loss is not
    convex in :math:`(a, b)`).  The loss is divided by :math:`\sum A` for conditioning."""
    from scipy.optimize import minimize
    if stats.ndim != 1:
        raise ValueError("fit_logistic needs 1-D statistics")
    c = stats.centres()
    scale = float(stats.A.sum())
    if scale <= 0:
        return LogisticG(-20.0, 0.0, {"empty": True})
    A, B = stats.A / scale, stats.B / scale
    pen = float(asym_lambda) * asymmetry_ramp(c, asym_tau) if asym_lambda > 0 else np.zeros_like(c)
    w0 = float(np.clip(stats.constant(), 1e-3, 1 - 1e-3))
    starts = [(math.log(w0 / (1 - w0)), 0.0)] + [(a0, b0) for a0 in (-6.0, -3.0, -1.0, 1.0, 3.0)
                                                  for b0 in (0.0, 4.0, 15.0, 40.0)]
    best = None
    for x0 in starts:
        x0 = (float(np.clip(x0[0], *bounds_a)), float(np.clip(x0[1], *bounds_b)))
        r = minimize(_logistic_objective, np.array(x0), args=(c, A, B, pen), jac=True, method="L-BFGS-B",
                     bounds=[bounds_a, bounds_b])
        if best is None or r.fun < best.fun:
            best = r
    a, b = (float(v) for v in best.x)
    return LogisticG(a, b, {"loss_per_A": float(best.fun), "asym_lambda": float(asym_lambda),
                            "asym_tau": float(asym_tau), "converged": bool(best.success)})


def _iso_rows(Y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted increasing isotonic regression of every row of ``Y`` (weights ``W`` > 0)."""
    from sklearn.isotonic import isotonic_regression
    return np.stack([isotonic_regression(Y[i], sample_weight=W[i], increasing=True) for i in range(Y.shape[0])])


def fit_isotonic_2d(stats: FusionStats, n_iter: int = 500, tol: float = 1e-7, interp: str = "linear"
                    ) -> Isotonic2DG:
    r"""Weighted isotonic regression on the 2-D grid (non-decreasing in both maps) of :math:`y = B/A` with weights
    :math:`A`, by Dykstra's alternating projections onto the row- and column-monotone cones (exact in the limit),
    then clipped to ``[0,1]``.  Empty cells (:math:`A = 0`) get target 0 and a negligible weight, so they take the
    smallest value monotonicity allows (conservative).  A final cumulative maximum along the rows makes the
    returned grid exactly monotone even when the iteration stops early (it keeps the column order)."""
    if stats.ndim != 2:
        raise ValueError("fit_isotonic_2d needs 2-D statistics (two severity maps)")
    A = stats.A
    pos = A > 0
    if not np.any(pos):
        return Isotonic2DG(np.zeros(A.shape).tolist(), interp, {"empty": True})
    floor = _EPS_W * float(A[pos].mean())
    W = np.where(pos, A, floor)
    Y = np.where(pos, stats.B / np.where(pos, A, 1.0), 0.0)
    x = Y.copy()
    p = np.zeros_like(Y)
    q = np.zeros_like(Y)
    it = 0
    for it in range(1, int(n_iter) + 1):
        y = _iso_rows(x + p, W)                       # rows: non-decreasing in S2
        p = x + p - y
        x_new = _iso_rows((y + q).T, W.T).T           # columns: non-decreasing in S1
        q = y + q - x_new
        delta = float(np.max(np.abs(x_new - y)))
        x = x_new
        if delta < tol:
            break
    x = np.maximum.accumulate(np.clip(x, 0.0, 1.0), axis=1)
    return Isotonic2DG(x.tolist(), interp, {"n_iter": it, "n_cells_used": int(pos.sum())})


FITTERS: Dict[str, Callable[..., GCurve]] = {
    "constant": lambda s, **kw: fit_constant(s),
    "isotonic": lambda s, **kw: fit_isotonic(s),
    "isotonic_asym": lambda s, asym_lambda=1.0, asym_tau=0.05, **kw: fit_isotonic(s, asym_lambda, asym_tau),
    "logistic": lambda s, **kw: fit_logistic(s),
    "logistic_asym": lambda s, asym_lambda=1.0, asym_tau=0.05, **kw: fit_logistic(s, asym_lambda, asym_tau),
    "isotonic2d": lambda s, **kw: fit_isotonic_2d(s),
    "one": lambda s, **kw: ConstantG(1.0, {"fixed": True}),
    "zero": lambda s, **kw: ConstantG(0.0, {"fixed": True}),
}


def fit_curve(fitter: str, stats: FusionStats, **kw) -> GCurve:
    """Dispatch to the fit named ``fitter`` (a key of :data:`FITTERS`)."""
    if fitter not in FITTERS:
        raise ValueError(f"unknown fitter {fitter!r}; available: {sorted(FITTERS)}")
    return FITTERS[fitter](stats, **kw)


def bootstrap_curves(stack: FusionStatsStack, groups: Sequence, fitter: str, grid: np.ndarray,
                     n_boot: int = 200, seed: int = 0, **kw) -> np.ndarray:
    """Cluster bootstrap of a fitted curve: groups (source photographs) are resampled with replacement, every
    image of a drawn group enters with the group's multiplicity, the curve is refitted and evaluated on ``grid``.
    Returns ``(n_boot, len(grid))``."""
    lab = np.asarray([str(g) for g in groups])
    names, inv = np.unique(lab, return_inverse=True)
    rng = np.random.default_rng(seed)
    out = np.empty((int(n_boot), len(grid)), np.float64)
    for r in range(int(n_boot)):
        draw = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)).astype(np.float64)
        out[r] = fit_curve(fitter, stack.weighted_total(draw[inv]), **kw)(np.asarray(grid, np.float64))
    return out


# ======================================================================================================================
# Oracles (need T; reporting only)
# ======================================================================================================================
def oracle_image_constant(I: np.ndarray, D: np.ndarray, T: np.ndarray) -> float:
    r"""Per-image oracle constant :math:`\mathrm{clip}(\sum_i\langle e,d\rangle/\sum_i\lVert d\rVert^2, 0, 1)`."""
    dd, ed, _ = pixel_terms(_as_rgb64(D) - _as_rgb64(I), _as_rgb64(T) - _as_rgb64(I))
    a = float(dd.sum())
    return float(np.clip(ed.sum() / a, 0.0, 1.0)) if a > 0 else 0.0


def oracle_pixel_weights(I: np.ndarray, D: np.ndarray, T: np.ndarray) -> np.ndarray:
    r"""Per-pixel oracle :math:`\mathrm{clip}(w^*, 0, 1)`, :math:`w^* = \langle e,d\rangle/\lVert d\rVert^2` (0 where
    the network changes nothing): the best any per-pixel blend of :math:`I` and :math:`D` can do."""
    dd, ed, _ = pixel_terms(_as_rgb64(D) - _as_rgb64(I), _as_rgb64(T) - _as_rgb64(I))
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(dd > 0, ed / np.where(dd > 0, dd, 1.0), 0.0)
    return np.clip(w, 0.0, 1.0)


def oracle_image_gate(I: np.ndarray, D: np.ndarray, T: np.ndarray) -> float:
    """1.0 when :math:`D` has the lower squared error against :math:`T` than :math:`I`, else 0.0 (ties keep
    the input)."""
    T64 = _as_rgb64(T)
    return 1.0 if float(np.sum((_as_rgb64(D) - T64) ** 2)) < float(np.sum((_as_rgb64(I) - T64) ** 2)) else 0.0


# ======================================================================================================================
# Filtering and variants
# ======================================================================================================================
def _box64(x: np.ndarray, r: int) -> np.ndarray:
    k = 2 * int(r) + 1
    return cv2.boxFilter(np.ascontiguousarray(x, np.float64), -1, (k, k), normalize=True,
                         borderType=cv2.BORDER_REFLECT)


def guide_luminance(I: np.ndarray) -> np.ndarray:
    """Grey guide image: Rec. 601 luma of an RGB image (the image itself when it is single-channel)."""
    a = np.asarray(I, np.float64)
    if a.ndim == 3 and a.shape[2] == 3:
        return a @ np.array([0.299, 0.587, 0.114])
    return a[..., 0] if a.ndim == 3 else a


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    r"""Grey-guide guided filter (He, Sun & Tang, TPAMI 2013) with box filters of radius ``radius``.

    For every window :math:`\omega_k` the output is the linear model :math:`q = a_k G + b_k` with
    :math:`a_k = \mathrm{cov}_k(G, p)/(\mathrm{var}_k(G) + \epsilon)` and :math:`b_k = \bar p_k - a_k\bar G_k`; the
    coefficients are averaged over the windows that cover a pixel.  ``guide`` (RGB images are reduced with
    :func:`guide_luminance`) and ``src`` are ``H x W``; a constant ``src`` is returned unchanged (the covariance
    vanishes).  Computation in float64 with reflect boundaries."""
    G = guide_luminance(guide)
    p = np.asarray(src, np.float64)
    if G.shape != p.shape:
        raise ValueError(f"guide {G.shape} and source {p.shape} differ")
    r = int(radius)
    if r <= 0:
        return p.copy()
    mG, mp = _box64(G, r), _box64(p, r)
    cov = _box64(G * p, r) - mG * mp
    var = _box64(G * G, r) - mG * mG
    a = cov / (var + float(eps))
    b = mp - a * mG
    return _box64(a, r) * G + _box64(b, r)


def combine_severity(S1: np.ndarray, S2: np.ndarray, how: str = "max") -> np.ndarray:
    """Pixel-wise monotone combination of two severity maps: ``"max"`` or ``"mean"`` (both non-decreasing in
    each map, so a monotone curve of the result is monotone in both)."""
    a, b = np.asarray(S1, np.float64), np.asarray(S2, np.float64)
    if how == "max":
        return np.maximum(a, b)
    if how == "mean":
        return 0.5 * (a + b)
    raise ValueError("how must be 'max' or 'mean'")


@dataclass
class ColourMap:
    """Per-channel affine map ``x -> a_c x + b_c`` (fitted :math:`D \\to I`)."""

    a: List[float]
    b: List[float]
    n_pixels: int = 0
    fitted: bool = True

    def __call__(self, D: np.ndarray) -> np.ndarray:
        a = np.asarray(self.a, np.float64)
        b = np.asarray(self.b, np.float64)
        return np.clip(_as_rgb64(D) * a + b, 0.0, 1.0)

    def to_json(self) -> Dict[str, Any]:
        return {"a": list(map(float, self.a)), "b": list(map(float, self.b)), "n_pixels": int(self.n_pixels),
                "fitted": bool(self.fitted)}


def _huber_line(x: np.ndarray, y: np.ndarray, n_iter: int, k: float, slope_bounds: Tuple[float, float]
                ) -> Tuple[float, float]:
    """Robust fit ``y ~ a x + b`` by iteratively reweighted least squares with Huber weights (scale = MAD)."""
    if float(np.var(x)) < 1e-6:                       # flat region: the slope is not identifiable
        return 1.0, float(np.median(y - x))
    w = np.ones_like(x)
    a, b = 1.0, 0.0
    for _ in range(int(n_iter)):
        sw = float(w.sum())
        mx, my = float(np.dot(w, x) / sw), float(np.dot(w, y) / sw)
        vx = float(np.dot(w, (x - mx) ** 2))
        if vx <= 1e-12:
            break
        a = float(np.dot(w, (x - mx) * (y - my)) / vx)
        b = my - a * mx
        r = y - (a * x + b)
        s = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        s = max(s, 1e-4)
        u = np.abs(r) / (k * s)
        w = np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))
    lo, hi = slope_bounds
    if not lo <= a <= hi:
        a = float(np.clip(a, lo, hi))
        b = float(np.median(y - a * x))
    return a, b


def fit_colour_map(I: np.ndarray, D: np.ndarray, S: np.ndarray, tau: float = 0.05, min_fraction: float = 0.05,
                   min_pixels: int = 256, n_iter: int = 10, huber_k: float = 1.345,
                   slope_bounds: Tuple[float, float] = (0.5, 2.0), max_pixels: int = 16384,
                   seed: int = 0) -> ColourMap:
    r"""Masked colour correction: per channel, a robust affine map :math:`D_c \to I_c` fitted on the pixels with
    :math:`S < \tau` (where the network should leave the input alone), with Huber-IRLS (``huber_k`` times the MAD
    scale), the slope clamped to ``slope_bounds``.  No ground truth is used.  Fewer than
    ``max(min_pixels, min_fraction * H * W)`` low-severity pixels give the identity map (``fitted = False``);
    more than ``max_pixels`` are subsampled deterministically."""
    I64, D64 = _as_rgb64(I), _as_rgb64(D)
    sel = np.asarray(S, np.float64) < float(tau)
    n = int(sel.sum())
    nc = I64.shape[-1]
    if n < max(int(min_pixels), int(math.ceil(min_fraction * sel.size))):
        return ColourMap([1.0] * nc, [0.0] * nc, n, False)
    xs, ys = D64[sel], I64[sel]
    if n > max_pixels:
        pick = np.random.default_rng(seed).choice(n, max_pixels, replace=False)
        xs, ys = xs[pick], ys[pick]
    a, b = [], []
    for ch in range(nc):
        ac, bc = _huber_line(xs[:, ch], ys[:, ch], n_iter, huber_k, slope_bounds)
        a.append(ac)
        b.append(bc)
    return ColourMap(a, b, n, True)


def gaussian64(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass (spatial, per channel, reflect boundary) in float64."""
    if sigma <= 0:
        return np.array(x, np.float64, copy=True)
    k = int(2 * math.ceil(3.0 * float(sigma)) + 1)
    return cv2.GaussianBlur(np.ascontiguousarray(x, np.float64), (k, k), sigmaX=float(sigma), sigmaY=float(sigma),
                            borderType=cv2.BORDER_REFLECT)


def frequency_split(d: np.ndarray, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """``(low, high)`` of a change ``d``: ``low`` = Gaussian low-pass of width ``sigma``, ``high = d - low``."""
    low = gaussian64(_as_rgb64(d), sigma)
    return low, _as_rgb64(d) - low


def _eval_g(g: Union[GCurve, Callable, float], S, S2=None) -> np.ndarray:
    if isinstance(g, (int, float, np.floating)):
        return np.full(np.shape(S), float(g), np.float64)
    if isinstance(g, GCurve) and g.n_inputs == 2:
        return np.asarray(g(S, S2), np.float64)
    return np.asarray(g(S), np.float64)


def fusion_weights(I: np.ndarray, S, g: Union[GCurve, Callable, float], smooth: Optional[Mapping] = None,
                   S2: Optional[np.ndarray] = None) -> np.ndarray:
    """Weight map ``g(S)`` (``g(S, S2)`` for a two-map curve), optionally guided-filtered with ``I`` as guide
    (``smooth = {"radius": r, "eps": eps}``), clipped to ``[0,1]``."""
    W = _eval_g(g, S, S2)
    if smooth:
        W = guided_filter(I, W, int(smooth.get("radius", 8)), float(smooth.get("eps", 1e-3)))
    return np.clip(W, 0.0, 1.0)


def apply_fusion(I: np.ndarray, D: np.ndarray, S, g: Union[GCurve, Callable, float],
                 smooth: Optional[Mapping] = None, S2: Optional[np.ndarray] = None,
                 return_weights: bool = False):
    r"""Fused image :math:`(1 - W)\,I + W\,D` with :math:`W` = :func:`fusion_weights` (``g`` a fitted curve, any
    callable of ``S`` or a constant).  The convex form returns ``I`` exactly for :math:`W\equiv 0` and ``D``
    exactly for :math:`W\equiv 1`.  ``return_weights`` also returns :math:`W`."""
    I64, D64 = _as_rgb64(I), _as_rgb64(D)
    W = fusion_weights(I, S, g, smooth, S2)
    out = (1.0 - W)[..., None] * I64 + W[..., None] * D64
    out = np.clip(out, 0.0, 1.0)
    if np.asarray(I).ndim == 2:
        out = out[..., 0]
    return (out, W) if return_weights else out


# ======================================================================================================================
# A variant = curve + severity source + options (fit recipe and frozen application)
# ======================================================================================================================
SEVERITY_MODES = ("s1", "s2", "max", "mean", "2d")


@dataclass
class FusionVariant:
    """One fusion rule, frozen after fitting.

    ``g`` – the curve; ``severity`` – which map it reads: ``"s1"`` / ``"s2"`` (first / second source), ``"max"``
    / ``"mean"`` (:func:`combine_severity`), ``"2d"`` (a two-map curve); ``smooth`` – guided-filter parameters
    or ``None``; ``colour`` – parameters of :func:`fit_colour_map` (fitted per image on ``S1``, no ground truth)
    or ``None``; ``freq_sigma`` – width of the frequency split or ``None``; ``fitter`` – the fit that produced
    ``g`` (documentation)."""

    name: str
    g: GCurve
    severity: str = "s1"
    smooth: Optional[Dict[str, Any]] = None
    colour: Optional[Dict[str, Any]] = None
    freq_sigma: Optional[float] = None
    fitter: str = ""

    def __post_init__(self):
        if self.severity not in SEVERITY_MODES:
            raise ValueError(f"severity must be one of {SEVERITY_MODES}")

    # ---- severity and residuals -----------------------------------------------------------------------------
    def severity_maps(self, S1: np.ndarray, S2: Optional[np.ndarray] = None):
        """The map(s) the curve reads: one array, or ``(S1, S2)`` for ``"2d"``."""
        if self.severity == "s1":
            return S1
        if S2 is None:
            raise ValueError(f"variant {self.name!r} needs a second severity map")
        if self.severity == "s2":
            return S2
        if self.severity == "2d":
            return (S1, S2)
        return combine_severity(S1, S2, self.severity)

    def colour_map(self, I: np.ndarray, D: np.ndarray, S1: np.ndarray) -> Optional[ColourMap]:
        """The per-image colour map of this variant (``None`` without colour correction)."""
        return fit_colour_map(I, D, S1, **self.colour) if self.colour else None

    def network_output(self, I: np.ndarray, D: np.ndarray, S1: np.ndarray,
                       colour_map: Optional[ColourMap] = None) -> np.ndarray:
        """``D`` after the (optional) per-image colour correction fitted on ``S1`` (``colour_map``: a map already
        fitted with :meth:`colour_map`, to share it between variants)."""
        if not self.colour:
            return _as_rgb64(D)
        cm = colour_map if colour_map is not None else self.colour_map(I, D, S1)
        return cm(D)

    def split(self, I: np.ndarray, D: np.ndarray, S1: np.ndarray, colour_map: Optional[ColourMap] = None
              ) -> Tuple[np.ndarray, np.ndarray]:
        """``(base, gated)`` changes: the output is ``I + base + W * gated`` (``base = 0`` without the frequency
        split)."""
        d = self.network_output(I, D, S1, colour_map) - _as_rgb64(I)
        if self.freq_sigma:
            return frequency_split(d, float(self.freq_sigma))
        return np.zeros_like(d), d

    def stats(self, I: np.ndarray, D: np.ndarray, T: np.ndarray, S1: np.ndarray, S2: Optional[np.ndarray] = None,
              n_bins: int = DEFAULT_BINS, colour_map: Optional[ColourMap] = None) -> FusionStats:
        """Sufficient statistics of this variant's fit for one image: ``d <- gated``, ``e <- T - I - base``."""
        base, gated = self.split(I, D, S1, colour_map)
        e = _as_rgb64(T) - _as_rgb64(I) - base
        return FusionStats.from_residuals(gated, e, self.severity_maps(S1, S2), n_bins)

    # ---- application ----------------------------------------------------------------------------------------
    def weights(self, I: np.ndarray, S1: np.ndarray, S2: Optional[np.ndarray] = None) -> np.ndarray:
        s = self.severity_maps(S1, S2)
        if isinstance(s, tuple):
            return fusion_weights(I, s[0], self.g, self.smooth, s[1])
        return fusion_weights(I, s, self.g, self.smooth)

    def apply(self, I: np.ndarray, D: np.ndarray, S1: np.ndarray, S2: Optional[np.ndarray] = None,
              return_weights: bool = False, colour_map: Optional[ColourMap] = None):
        """Fused image (float64 ``H x W x 3`` in ``[0,1]``); optionally also the weight map.  ``colour_map``: the
        image's colour map from :meth:`colour_map` when several variants share it."""
        W = self.weights(I, S1, S2)
        I64 = _as_rgb64(I)
        if not self.colour and not self.freq_sigma:
            out = (1.0 - W)[..., None] * I64 + W[..., None] * _as_rgb64(D)
        else:
            base, gated = self.split(I, D, S1, colour_map)
            out = I64 + base + W[..., None] * gated
        out = np.clip(out, 0.0, 1.0)
        return (out, W) if return_weights else out

    # ---- serialisation --------------------------------------------------------------------------------------
    def to_json(self) -> Dict[str, Any]:
        return {"name": self.name, "g": self.g.to_json(), "severity": self.severity, "smooth": self.smooth,
                "colour": self.colour, "freq_sigma": self.freq_sigma, "fitter": self.fitter}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "FusionVariant":
        return cls(d["name"], g_from_json(d["g"]), d.get("severity", "s1"), d.get("smooth"), d.get("colour"),
                   d.get("freq_sigma"), d.get("fitter", ""))


def stats_key(severity: str, colour: Optional[Mapping], freq_sigma: Optional[float], n_bins: int) -> str:
    """Key of the statistics a variant is fitted on (variants that differ only in the curve or the smoothing
    share their statistics)."""
    c = "none" if not colour else json.dumps(dict(sorted(colour.items())), sort_keys=True)
    return f"sev={severity}|colour={c}|freq={freq_sigma or 0:g}|bins={int(n_bins)}"


# ======================================================================================================================
# I/O helpers
# ======================================================================================================================
def read_severity_map(path: Union[str, os.PathLike]) -> np.ndarray:
    """A severity map as float64 ``H x W`` in ``[0,1]``: ``.npy`` (values clipped; a trailing / leading singleton
    axis dropped) or an image file (8-bit / 16-bit scaled by 255 / 65535; colour images reduced with the channel
    maximum)."""
    p = os.fspath(path)
    if p.lower().endswith(".npy"):
        a = np.load(p).astype(np.float64)
    else:
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"cannot read severity map {p}")
        scale = 65535.0 if img.dtype == np.uint16 else (255.0 if img.dtype == np.uint8 else 1.0)
        a = img.astype(np.float64) / scale
        if a.ndim == 3:
            a = a[..., :3].max(axis=2)
    a = np.squeeze(a)
    if a.ndim != 2:
        raise ValueError(f"severity map {p} is not 2-D: shape {a.shape}")
    return np.clip(np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def save_json(path: Union[str, os.PathLike], obj: Any) -> None:
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, (np.floating, float)):
            return float(o) if math.isfinite(float(o)) else None
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    os.makedirs(os.path.dirname(os.fspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(clean(obj), f, indent=1, allow_nan=False)


__all__ = [
    "DEFAULT_BINS", "DEFAULT_GRID_2D", "bin_centres", "bin_index", "pixel_terms", "FusionStats", "FusionStatsStack",
    "GCurve", "ConstantG", "IsotonicG", "LogisticG", "Isotonic2DG", "g_from_json", "asymmetry_ramp",
    "fit_constant", "fit_isotonic", "fit_logistic", "fit_isotonic_2d", "FITTERS", "fit_curve", "bootstrap_curves",
    "oracle_image_constant", "oracle_pixel_weights", "oracle_image_gate", "guide_luminance", "guided_filter",
    "combine_severity", "ColourMap", "fit_colour_map", "gaussian64", "frequency_split", "fusion_weights",
    "apply_fusion", "SEVERITY_MODES", "FusionVariant", "stats_key", "read_severity_map", "save_json",
]
