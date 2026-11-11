r"""Homogeneous-region prior gate :math:`G_{tex}(\mathbf{x})` (false-positive suppression).

Contrast-, frequency- and saturation-based cues respond to *any* smooth, bright
or low-contrast region, so a clean blue sky or a painted wall looks like a
defocused reflection.  Additive blurred contamination, however, leaves
fingerprints that a natively uniform surface does not have:

* weak but non-zero **medium-scale gradients** (the defocused reflected
  structure) :math:`E_m = G_{\rho} * \|\nabla(G_{s} * Y)\|^2`;
* **chromatic variation** (a second illuminant) :math:`V_c = \mathrm{Var}_\Omega(a^*) + \mathrm{Var}_\Omega(b^*)`;
* fine-scale gradient energy from **edge crossings** :math:`E_f = G_\rho * \|\nabla Y\|^2`.

The homogeneity prior is

.. math::
    H(\mathbf{x}) = \exp\!\left(-\frac{E_f}{\tau_f}\right)\exp\!\left(-\frac{E_m}{\tau_m}\right)
    \exp\!\left(-\frac{V_c}{\tau_c}\right),\qquad G_{tex} = 1 - \beta H ,

so :math:`G_{tex}\to 1-\beta` only where *all three* signatures are absent.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

from ..features._base import gaussian_gradient, sobel_xy
from ..preprocessing import PreprocessedImage
from ..utils import gaussian


def homogeneity_prior(pp: PreprocessedImage, tau_f: float = 2.5e-5, tau_m: float = 1.0e-5,
                      tau_c: float = 4.0, rho: float = 6.0, s_mid: float = 3.0) -> np.ndarray:
    y = pp.lum_srgb
    gx, gy = sobel_xy(y)
    e_f = gaussian(gx ** 2 + gy ** 2, rho)
    mx, my = gaussian_gradient(y, s_mid)
    e_m = gaussian(mx ** 2 + my ** 2, rho)
    a, b = pp.lab[..., 1], pp.lab[..., 2]
    va = np.maximum(gaussian(a ** 2, rho) - gaussian(a, rho) ** 2, 0)
    vb = np.maximum(gaussian(b ** 2, rho) - gaussian(b, rho) ** 2, 0)
    h = np.exp(-e_f / tau_f) * np.exp(-e_m / tau_m) * np.exp(-(va + vb) / tau_c)
    return np.clip(h, 0, 1).astype(np.float32)


def texture_gate(pp: PreprocessedImage, cfg: Optional[Mapping] = None) -> np.ndarray:
    """Return :math:`G_{tex}(\\mathbf{x}) \\in [1-\\beta, 1]`."""
    cfg = dict(cfg or {})
    beta = float(cfg.get("beta", 0.9))
    h = homogeneity_prior(pp, float(cfg.get("tau_f", 2.5e-5)), float(cfg.get("tau_m", 1.0e-5)),
                          float(cfg.get("tau_c", 4.0)), float(cfg.get("rho", 6.0)))
    return (1.0 - beta * h).astype(np.float32)
