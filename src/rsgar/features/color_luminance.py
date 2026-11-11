r"""Feature Family 5 – colour & luminance cues.

**Dichromatic illuminant covariance breakdown.**  Under a single illuminant,
shading of one material moves pixel colours along a line in linear RGB, i.e.
the local covariance :math:`\Sigma_\Omega` is (close to) rank one.  A
superimposed reflection adds a second illuminant/colour direction, raising

.. math:: \delta = \frac{\det\Sigma_\Omega}{(\operatorname{tr}\Sigma_\Omega/3)^3 + \epsilon}\in[0,1]

(AM–GM bound), weighted by :math:`\operatorname{tr}/(\operatorname{tr}+t_0)`.

**L*a*b* gradient decorrelation.**  Material edges move :math:`L^*` and
:math:`a^*b^*` together; reflection edges are mostly achromatic and cross
transmission chroma edges, lowering the windowed directional correlation
:math:`\rho_{L,c} = G*(\nabla L\cdot\nabla c)/\sqrt{G*\|\nabla L\|^2\,G*\|\nabla c\|^2}`.

**Specular saturation-to-luminance depression.**  Bright, desaturated veils
(sky / lamp reflections): :math:`G * (V\,(1 - S_{HSV}))`.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

from ..preprocessing import PreprocessedImage
from ..utils import EPS, gaussian
from ._base import FeatureResult, finalize, sobel_xy

NAME = "color"
SUBFEATURES = ("cov_det_ratio", "lab_decorrelation", "specular_veil")


def covariance_breakdown(lin_rgb: np.ndarray, sigma: float = 4.0, t0: float = 1e-4) -> np.ndarray:
    mu = gaussian(lin_rgb, sigma)
    c = {}
    for i in range(3):
        for j in range(i, 3):
            c[i, j] = gaussian(lin_rgb[..., i] * lin_rgb[..., j], sigma) - mu[..., i] * mu[..., j]
    a, b, cc = c[0, 0], c[0, 1], c[0, 2]
    d, e, f = c[1, 1], c[1, 2], c[2, 2]
    det = a * (d * f - e * e) - b * (b * f - e * cc) + cc * (b * e - d * cc)
    tr = np.maximum(a + d + f, 0)
    ratio = np.clip(det / ((tr / 3.0) ** 3 + 1e-12), 0, 1)
    return (ratio * tr / (tr + t0)).astype(np.float32)


def lab_decorrelation(lab: np.ndarray, sigma: float = 4.0, e0: float = 2.0) -> np.ndarray:
    lx, ly = sobel_xy(lab[..., 0])
    eL = gaussian(lx ** 2 + ly ** 2, sigma)
    best = np.zeros_like(eL)
    for ch in (1, 2):
        cx, cy = sobel_xy(lab[..., ch])
        num = gaussian(lx * cx + ly * cy, sigma)
        eC = gaussian(cx ** 2 + cy ** 2, sigma)
        best = np.maximum(best, np.abs(num) / np.sqrt(eL * eC + 1e-6))
    conf = eL / (eL + e0)
    return ((1.0 - np.clip(best, 0, 1)) * conf).astype(np.float32)


def specular_veil(hsv: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    v = hsv[..., 2]
    s = hsv[..., 1]
    return gaussian(v * (1.0 - s), sigma).astype(np.float32)


def extract(pp: PreprocessedImage, cfg: Optional[Mapping] = None, norm_table=None, weights=None) -> FeatureResult:
    cfg = dict(cfg or {})
    sig = float(cfg.get("sigma", 4.0))
    res = FeatureResult(NAME, raw={
        "cov_det_ratio": covariance_breakdown(pp.linear_denoised, sig),
        "lab_decorrelation": lab_decorrelation(pp.lab, sig),
        "specular_veil": specular_veil(pp.hsv, sig),
    })
    return finalize(res, norm_table, weights)
