r"""Multi-scale Laplacian-pyramid blending across severity regimes (Deliverable 4).

Given branch outputs :math:`T_k` and smooth memberships :math:`w_k`
(:math:`\sum_k w_k = 1`), the blended image is reconstructed from

.. math::
    \mathcal{L}_\ell[T] = \sum_k \mathcal{G}_\ell[w_k]\;\mathcal{L}_\ell[T_k],
    \qquad \ell = 0,\dots,L-1,

where :math:`\mathcal{L}_\ell` is the Laplacian pyramid and
:math:`\mathcal{G}_\ell` the Gaussian pyramid (Burt & Adelson 1983).  Low
frequencies are mixed over wide supports and high frequencies over narrow ones,
so no seams or halos appear at regime boundaries.  Because the weights are
re-normalised at every level, a constant membership reproduces the
corresponding branch exactly.
"""

from __future__ import annotations

from typing import List, Sequence

import cv2
import numpy as np


def _down(x: np.ndarray) -> np.ndarray:
    return cv2.pyrDown(np.ascontiguousarray(x, np.float32))


def _up(x: np.ndarray, shape) -> np.ndarray:
    return cv2.pyrUp(np.ascontiguousarray(x, np.float32), dstsize=(shape[1], shape[0]))


def gaussian_pyramid(x: np.ndarray, levels: int) -> List[np.ndarray]:
    pyr = [np.ascontiguousarray(x, np.float32)]
    for _ in range(levels - 1):
        if min(pyr[-1].shape[:2]) < 4:
            break
        pyr.append(_down(pyr[-1]))
    return pyr


def laplacian_pyramid(x: np.ndarray, levels: int) -> List[np.ndarray]:
    g = gaussian_pyramid(x, levels)
    lap = [g[i] - _up(g[i + 1], g[i].shape[:2]) for i in range(len(g) - 1)]
    lap.append(g[-1])
    return lap


def collapse(lap: Sequence[np.ndarray]) -> np.ndarray:
    x = lap[-1]
    for level in reversed(lap[:-1]):
        x = level + _up(x, level.shape[:2])
    return x


def pyramid_blend(images: Sequence[np.ndarray], weights: Sequence[np.ndarray], levels: int = 5) -> np.ndarray:
    """Blend ``images`` (H×W×C) with per-pixel ``weights`` (H×W) over ``levels`` octaves."""
    laps = [laplacian_pyramid(im, levels) for im in images]
    gws = [gaussian_pyramid(w, levels) for w in weights]
    n = min(len(l) for l in laps)
    out = []
    for lv in range(n):
        wsum = sum(g[lv] for g in gws) + 1e-8
        acc = np.zeros_like(laps[0][lv])
        for lp, gw in zip(laps, gws):
            w = gw[lv] / wsum
            acc += (w[..., None] if lp[lv].ndim == 3 else w) * lp[lv]
        out.append(acc)
    return collapse(out).astype(np.float32)
