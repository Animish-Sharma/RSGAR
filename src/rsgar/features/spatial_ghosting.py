r"""Feature Family 1 – spatial & ghosting cues.

**Local cepstral ghosting autocorrelation.**  A double-surface ghost
:math:`R_0(\mathbf{x}) + \rho R_0(\mathbf{x}-\Delta\mathbf{x})` multiplies the
spectrum by :math:`1 + \rho e^{-i\omega\cdot\Delta\mathbf{x}}`, whose logarithm
produces isolated peaks at :math:`\pm\Delta\mathbf{x}` in the power cepstrum

.. math::
    \mathcal{C}(\mathbf{u}) = \left|\mathcal{F}^{-1}\{\log(|\mathcal{F}\{\nabla I\}|^2 + \epsilon)\}\right|^2 .

For every sliding window (``32x32`` and ``64x64``) we compute the cepstrum of a
linear band-pass derivative of the image (so the echo relation is preserved),
mask the origin neighbourhood and report the robust z-score of the strongest
non-origin peak.

**Multi-scale morphological veil residual.**  Additive, defocused reflections
raise the smooth lower envelope of the image.  Grey-scale openings with disk
structuring elements :math:`B_r` estimate that envelope:

.. math::
    V_{floor} = \frac{1}{|\mathcal{R}|}\sum_{r\in\mathcal{R}} (\min_c I^c) \circ B_r ,\qquad
    V_{blob} = \max(0, Y\circ B_{r_1} - Y\circ B_{r_2}),\; r_1 < r_2 .
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from ..preprocessing import PreprocessedImage
from ..utils import extract_windows, gaussian, grid_to_map, opening
from ._base import FeatureResult, finalize

NAME = "spatial"
SUBFEATURES = ("cepstral_ghost", "veil_floor", "veil_blob")


def _bandpass(gray: np.ndarray, s1: float = 1.0, s2: float = 3.0) -> np.ndarray:
    """Linear difference-of-Gaussians band-pass (keeps the echo structure)."""
    return gaussian(gray, s1) - gaussian(gray, s2)


def _cepstra(windows: np.ndarray) -> np.ndarray:
    """Power cepstra of a stack of ``(..., N, N)`` windows (Hann-tapered)."""
    n = windows.shape[-1]
    hann = np.hanning(n).astype(np.float32)
    taper = np.outer(hann, hann)
    w = windows - windows.mean(axis=(-1, -2), keepdims=True)
    w = w * taper
    spec = np.abs(np.fft.fft2(w)) ** 2
    floor = 1e-3 * spec.mean(axis=(-1, -2), keepdims=True) + 1e-12
    ceps = np.abs(np.fft.ifft2(np.log(spec + floor))) ** 2
    return ceps


def _lag_mask(n: int, min_lag: float, max_lag: float) -> np.ndarray:
    f = np.fft.fftfreq(n) * n
    ry, rx = np.meshgrid(f, f, indexing="ij")
    r = np.sqrt(ry ** 2 + rx ** 2)
    return (r >= min_lag) & (r <= max_lag)


def cepstral_ghosting(gray: np.ndarray, win_sizes: Sequence[int] = (32, 64), stride: int = 16,
                      min_lag: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return the cepstral ghost z-score map and the per-pixel dominant lag magnitude."""
    bp = _bandpass(gray)
    score_maps, lag_maps = [], []
    for win in win_sizes:
        wins, ys, xs = extract_windows(bp, win, stride)
        ny, nx = wins.shape[:2]
        c = _cepstra(wins.reshape(ny * nx, win, win))
        mask = _lag_mask(win, min_lag, win / 4.0)
        vals = c[:, mask]
        med = np.median(vals, axis=1)
        mad = np.median(np.abs(vals - med[:, None]), axis=1) + 1e-12
        peak_idx = np.argmax(vals, axis=1)
        z = (vals[np.arange(len(vals)), peak_idx] - med) / (1.4826 * mad)
        f = np.fft.fftfreq(win) * win
        ry, rx = np.meshgrid(f, f, indexing="ij")
        lag = np.sqrt(ry[mask] ** 2 + rx[mask] ** 2)[peak_idx]
        shape = gray.shape
        score_maps.append(grid_to_map(np.log1p(np.maximum(z, 0)).reshape(ny, nx), ys, xs, win, shape))
        lag_maps.append(grid_to_map(lag.reshape(ny, nx), ys, xs, win, shape))
    return np.mean(score_maps, axis=0).astype(np.float32), np.mean(lag_maps, axis=0).astype(np.float32)


def estimate_ghost_shift(gray: np.ndarray, weight: Optional[np.ndarray] = None, win: int = 64,
                         stride: int = 32, min_lag: float = 2.5) -> Tuple[Tuple[int, int], float]:
    r"""Global ghost displacement :math:`\Delta\mathbf{x}` from the weighted mean cepstrum.

    Windows are weighted by the supplied severity map so that the estimate is
    driven by contaminated regions.  Returns ``((dy, dx), confidence)`` where the
    confidence is the robust z-score of the cepstral peak.
    """
    bp = _bandpass(gray)
    wins, ys, xs = extract_windows(bp, win, stride)
    ny, nx = wins.shape[:2]
    c = _cepstra(wins.reshape(ny * nx, win, win))
    if weight is not None:
        wv = extract_windows(weight.astype(np.float32), win, stride)[0].reshape(ny * nx, -1).mean(1)
    else:
        wv = np.ones(ny * nx)
    wv = wv / (wv.sum() + 1e-12)
    mc = np.tensordot(wv, c, axes=(0, 0))
    mask = _lag_mask(win, min_lag, win / 4.0)
    vals = mc[mask]
    med = np.median(vals)
    mad = np.median(np.abs(vals - med)) + 1e-12
    f = np.fft.fftfreq(win) * win
    ry, rx = np.meshgrid(f, f, indexing="ij")
    k = np.argmax(np.where(mask, mc, -np.inf))
    dy, dx = int(ry.flat[k]), int(rx.flat[k])
    conf = float((mc.flat[k] - med) / (1.4826 * mad))
    return (dy, dx), conf


def morphological_veil(lin_rgb: np.ndarray, lum: np.ndarray, radii: Sequence[int] = (8, 16, 32)
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Multi-scale opening of the min-channel (veil floor) and broad-blob residual."""
    mn = lin_rgb.min(axis=2)
    floor = np.mean([opening(mn, r) for r in radii], axis=0)
    floor = gaussian(floor, radii[0] / 2.0)
    blob = np.maximum(opening(lum, radii[0]) - opening(lum, radii[-1]), 0)
    blob = gaussian(blob, radii[0] / 2.0)
    return floor.astype(np.float32), blob.astype(np.float32)


def extract(pp: PreprocessedImage, cfg: Optional[Mapping] = None, norm_table=None, weights=None) -> FeatureResult:
    cfg = dict(cfg or {})
    ceps, lag = cepstral_ghosting(pp.lum_srgb, tuple(cfg.get("cepstrum_windows", (32, 64))),
                                  int(cfg.get("cepstrum_stride", 16)))
    floor, blob = morphological_veil(pp.linear_denoised, pp.lum_linear, tuple(cfg.get("morph_radii", (8, 16, 32))))
    res = FeatureResult(NAME, raw={"cepstral_ghost": ceps, "veil_floor": floor, "veil_blob": blob},
                        meta={"ghost_lag_map": lag})
    return finalize(res, norm_table, weights)
