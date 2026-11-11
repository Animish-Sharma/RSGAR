r"""Feature Family 3 – local contrast cues.

**Windowed dark-channel elevation** (He et al. 2010).  Because an additive
reflection :math:`R \ge 0` can only raise intensities,

.. math::
    J_{dark}(\mathbf{x}) = \min_{\mathbf{y}\in\Omega(\mathbf{x})}\min_{c} I^c(\mathbf{y})
    \;\ge\; \min_{\Omega}\min_c T^c + \min_{\Omega}\min_c R^c ,

so an elevated dark channel (in linear irradiance) signals a veil.

**Local Michelson & RMS contrast attenuation.**  An additive veil ``V`` leaves
:math:`\sigma_\Omega` unchanged but raises :math:`\mu_\Omega`, compressing
:math:`C_{rms} = \sigma_\Omega(I)/(\mu_\Omega(I)+\epsilon)` and
:math:`C_M = (I_{max}-I_{min})/(I_{max}+I_{min})`.  We report
:math:`-\log_{10}(C_{rms} + 10^{-3})` and :math:`1 - C_M`.

**Local gradient entropy drop.**  Shannon entropy of the local histogram of
log-gradient magnitudes, :math:`1 - H/\log B`.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

from ..preprocessing import PreprocessedImage
from ..utils import EPS, box, gaussian, local_min
from ._base import FeatureResult, finalize, sobel_xy

NAME = "contrast"
SUBFEATURES = ("dark_channel", "rms_attenuation", "michelson_attenuation", "entropy_drop")


def dark_channel(lin_rgb: np.ndarray, radius: int = 7) -> np.ndarray:
    d = local_min(lin_rgb.min(axis=2), radius)
    return gaussian(d, radius / 2.0)


def rms_contrast(lum_lin: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    mu = gaussian(lum_lin, sigma)
    var = np.maximum(gaussian(lum_lin ** 2, sigma) - mu ** 2, 0)
    return np.sqrt(var) / (mu + 1e-3)


def michelson_contrast(lum_lin: np.ndarray, radius: int = 5) -> np.ndarray:
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 2 * radius + 1))
    mx = cv2.dilate(lum_lin.astype(np.float32), k, borderType=cv2.BORDER_REFLECT)
    mn = cv2.erode(lum_lin.astype(np.float32), k, borderType=cv2.BORDER_REFLECT)
    return gaussian((mx - mn) / (mx + mn + 1e-3), radius / 2.0)


def gradient_entropy(lum_srgb: np.ndarray, radius: int = 7, bins: int = 12) -> np.ndarray:
    gx, gy = sobel_xy(lum_srgb)
    lg = np.log10(np.sqrt(gx ** 2 + gy ** 2) + 1e-3)
    edges = np.linspace(-3.0, np.log10(0.3), bins + 1)
    idx = np.clip(np.digitize(lg, edges) - 1, 0, bins - 1)
    ent = np.zeros_like(lum_srgb, dtype=np.float32)
    for b in range(bins):
        p = box((idx == b).astype(np.float32), radius)
        ent -= p * np.log(p + EPS)
    return ent / np.log(bins)


def extract(pp: PreprocessedImage, cfg: Optional[Mapping] = None, norm_table=None, weights=None) -> FeatureResult:
    cfg = dict(cfg or {})
    dc = dark_channel(pp.linear_denoised, int(cfg.get("dark_radius", 7)))
    rms = -np.log10(rms_contrast(pp.lum_linear, float(cfg.get("contrast_sigma", 5.0))) + 1e-3)
    mich = 1.0 - michelson_contrast(pp.lum_linear, int(cfg.get("michelson_radius", 5)))
    ent = 1.0 - gradient_entropy(pp.lum_srgb, int(cfg.get("entropy_radius", 7)))
    res = FeatureResult(NAME, raw={"dark_channel": dc.astype(np.float32), "rms_attenuation": rms.astype(np.float32),
                                   "michelson_attenuation": mich.astype(np.float32),
                                   "entropy_drop": ent.astype(np.float32)})
    return finalize(res, norm_table, weights)
