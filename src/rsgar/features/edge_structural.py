r"""Feature Family 2 – edge & structural cues.

**Edge blur-scale divergence.**  For a step edge of amplitude ``A`` blurred by
an (unknown) Gaussian of std :math:`\sigma_e`, the derivative-of-Gaussian
response at scale :math:`\sigma` peaks at
:math:`A / (\sqrt{2\pi}\sqrt{\sigma^2+\sigma_e^2})`, hence the ratio

.. math::
    r = \frac{\|\nabla G_{\sigma_1} * I\|}{\|\nabla G_{\sigma_2} * I\| + \epsilon}
      = \sqrt{\frac{\sigma_2^2+\sigma_e^2}{\sigma_1^2+\sigma_e^2}}
    \;\Rightarrow\; \hat\sigma_e^2 = \frac{\sigma_2^2 - r^2\sigma_1^2}{r^2-1}

(Zhuo & Sim 2011).  Defocused reflection edges have large :math:`\hat\sigma_e`;
the sparse edge estimates are propagated by normalised convolution.

**Double-edge gradient kurtosis.**  Sharp natural images have heavy-tailed
gradient statistics; superimposing a second (blurred, ghosted) layer makes the
local gradient distribution more Gaussian, lowering
:math:`\kappa = E[g^4]/E[g^2]^2`.  We report :math:`3/\kappa`.

**Structure-tensor anisotropy breakdown.**
:math:`J_\rho = G_\rho * (\nabla I \nabla I^\top)` with eigenvalues
:math:`\lambda_1 \ge \lambda_2`.  Crossing transmission/reflection edges lower
the coherence :math:`c = ((\lambda_1-\lambda_2)/(\lambda_1+\lambda_2+\epsilon))^2`
while the trace stays high; the cue is :math:`(1-c)\,\mathrm{tr}/(\mathrm{tr}+t_0)`.
"""

from __future__ import annotations

from typing import Mapping, Optional, Tuple

import numpy as np

from ..preprocessing import PreprocessedImage
from ..utils import EPS, gaussian
from ._base import FeatureResult, finalize, gaussian_gradient, sobel_xy

NAME = "edge"
SUBFEATURES = ("edge_blur_sigma", "kurtosis_drop", "coherence_breakdown")


def blur_scale_divergence(gray: np.ndarray, s1: float = 1.0, s2: float = 2.5,
                          propagate_sigma: float = 6.0, grad_thresh: float = 0.004) -> np.ndarray:
    r"""Per-pixel defocus estimate :math:`\hat\sigma_e` propagated from edge maxima.

    The ratio is only valid *at* an edge (where both responses peak), so it is
    evaluated on non-maximum-suppressed edge pixels and spread to the rest of
    the image by normalised convolution weighted by edge strength.
    """
    gx1, gy1 = gaussian_gradient(gray, s1)
    gx2, gy2 = gaussian_gradient(gray, s2)
    m1 = np.sqrt(gx1 ** 2 + gy1 ** 2)
    m2 = np.sqrt(gx2 ** 2 + gy2 ** 2)
    # effective scales include the Sobel derivative's own smoothing (~0.5 px)
    e1, e2 = np.hypot(s1, 0.5), np.hypot(s2, 0.5)
    r = np.clip(m1 / (m2 + EPS), 1.0 + 1e-3, e2 / e1 - 1e-3)
    sig_e = np.sqrt(np.maximum((e2 ** 2 - r ** 2 * e1 ** 2) / (r ** 2 - 1.0), 0.0))
    sig_e = np.minimum(sig_e, 10.0)
    # non-maximum suppression along the gradient direction (quantised to 4 directions)
    ang = (np.round(np.arctan2(gy2, gx2) / (np.pi / 4)) % 4).astype(int)
    offs = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}
    nms = np.zeros_like(m2, dtype=bool)
    pad = np.pad(m2, 1, mode="edge")
    h, w = m2.shape
    for k, (dy_, dx_) in offs.items():
        a = pad[1 + dy_:1 + dy_ + h, 1 + dx_:1 + dx_ + w]
        b = pad[1 - dy_:1 - dy_ + h, 1 - dx_:1 - dx_ + w]
        nms |= (ang == k) & (m2 >= a) & (m2 >= b)
    conf = (nms & (m2 > grad_thresh)).astype(np.float32) * m2
    num = gaussian(sig_e * conf, propagate_sigma)
    den = gaussian(conf, propagate_sigma)
    support = np.clip(den / (0.05 * grad_thresh), 0, 1)
    return (num / (den + EPS) * support).astype(np.float32)


def gradient_kurtosis(gray: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    gx, gy = sobel_xy(gray)
    m2 = gaussian(gx ** 2 + gy ** 2, sigma) / 2.0
    m4 = gaussian(gx ** 4 + gy ** 4, sigma) / 2.0
    kurt = m4 / (m2 ** 2 + 1e-12)
    energy = np.sqrt(m2)
    conf = energy / (energy + 0.004)
    return (np.clip(3.0 / (kurt + EPS), 0, 1.5) * conf).astype(np.float32)


def structure_tensor(gray: np.ndarray, sigma: float = 1.0, rho: float = 4.0
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(lambda1, lambda2, coherence, orientation)`` of :math:`J_\\rho`."""
    gx, gy = gaussian_gradient(gray, sigma)
    jxx = gaussian(gx * gx, rho)
    jxy = gaussian(gx * gy, rho)
    jyy = gaussian(gy * gy, rho)
    tr = jxx + jyy
    disc = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    l1 = 0.5 * (tr + disc)
    l2 = 0.5 * (tr - disc)
    coh = ((l1 - l2) / (l1 + l2 + 1e-10)) ** 2
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    return l1.astype(np.float32), l2.astype(np.float32), coh.astype(np.float32), theta.astype(np.float32)


def coherence_breakdown(gray: np.ndarray, rho: float = 4.0, t0: float = 2e-4) -> np.ndarray:
    l1, l2, coh, _ = structure_tensor(gray, 1.0, rho)
    tr = l1 + l2
    return ((1.0 - coh) * tr / (tr + t0)).astype(np.float32)


def extract(pp: PreprocessedImage, cfg: Optional[Mapping] = None, norm_table=None, weights=None) -> FeatureResult:
    cfg = dict(cfg or {})
    blur = blur_scale_divergence(pp.lum_linear, *cfg.get("blur_scales", (1.0, 2.5)))
    kurt = gradient_kurtosis(pp.lum_srgb, float(cfg.get("kurtosis_sigma", 6.0)))
    coh = coherence_breakdown(pp.lum_srgb, float(cfg.get("tensor_rho", 4.0)))
    res = FeatureResult(NAME, raw={"edge_blur_sigma": blur, "kurtosis_drop": kurt,
                                   "coherence_breakdown": coh})
    return finalize(res, norm_table, weights)
