r"""Conventional spatially-uniform SIRR baseline (Deliverable 5).

Combines the Laplacian data fidelity of Arvanitopoulos et al. (CVPR 2017) with
the relative-smoothness reflection prior of Li & Brown (CVPR 2014) using a
*spatially constant* regularisation weight :math:`\lambda_0`:

.. math::
    \min_T \sum_{\mathbf{x}} \|\nabla^2 T - \nabla^2 I\|_2^2 + \lambda_0 \|\nabla T\|_p
    + \beta_0 \|\nabla^2 (I - T)\|_2^2 + \varepsilon\|T - I\|_2^2 .

Note that :math:`\nabla^2(I-T) = -(\nabla^2T-\nabla^2I)`, so the Laplacian
fidelity (Arvanitopoulos) and the Laplacian smoothness of
:math:`R = I - T` (Li & Brown) merge into a single term of weight
:math:`1+\beta_0`.  The tiny :math:`\varepsilon` term pins the zero frequency,
which the Laplacian does not constrain.

Solved with ADMM (``p = 1``, isotropic soft-shrinkage) or half-quadratic
splitting with continuation (``p = 0``, hard thresholding, Xu et al. 2011).
With Neumann boundaries every linear sub-problem is diagonal in the DCT-II
basis, so each iteration costs two fast transforms:

.. math::
    \hat T = \frac{((1+\beta_0)\mu^2 + \varepsilon)\hat I + \rho\,\widehat{D^\top(g-u)}}
                  {(1+\beta_0)\mu^2 + \varepsilon + \rho\mu},\qquad \mu = \mathrm{eig}(-\nabla^2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..preprocessing import linear_to_srgb, srgb_to_linear, to_float
from ..utils import dct2, dct_laplacian_eigs, dx, dxT, dy, dyT, idct2


@dataclass
class UniformBaselineConfig:
    lam: float = 0.005        # lambda_0 (uniform regularisation strength)
    beta: float = 1.0         # beta_0 (Li & Brown reflection smoothness weight)
    eps: float = 1e-3         # DC anchor
    prior: str = "l1"         # l1 (ADMM) | l0 (HQS with continuation)
    rho: float = 0.05         # ADMM penalty / initial HQS weight multiplier
    iters: int = 40
    domain: str = "linear"    # linear | srgb


def _solve_channel(i: np.ndarray, cfg: UniformBaselineConfig) -> np.ndarray:
    mu = dct_laplacian_eigs(i.shape[:2])
    if i.ndim == 3:
        mu = mu[..., None]
    i_hat = dct2(i)
    data_w = (1.0 + cfg.beta) * mu ** 2 + cfg.eps
    t = i.copy()
    gx, gy = dx(t), dy(t)
    ux, uy = np.zeros_like(t), np.zeros_like(t)
    if cfg.prior == "l1":
        rho = cfg.rho
        for _ in range(cfg.iters):
            rhs = data_w * i_hat + rho * dct2(dxT(gx - ux) + dyT(gy - uy))
            t = idct2(rhs / (data_w + rho * mu)).astype(np.float32)
            tx, ty = dx(t) + ux, dy(t) + uy
            mag = np.sqrt(tx ** 2 + ty ** 2) + 1e-12  # isotropic per channel
            shrink = np.maximum(1.0 - (cfg.lam / rho) / mag, 0.0)
            gx, gy = tx * shrink, ty * shrink
            ux, uy = tx - gx, ty - gy
    elif cfg.prior == "l0":
        beta = 2.0 * cfg.lam
        beta_max, kappa = 1e3, 2.0
        while beta < beta_max:
            tx, ty = dx(t), dy(t)
            keep = (tx ** 2 + ty ** 2) > cfg.lam / beta
            gx, gy = tx * keep, ty * keep
            rhs = data_w * i_hat + beta * dct2(dxT(gx) + dyT(gy))
            t = idct2(rhs / (data_w + beta * mu)).astype(np.float32)
            beta *= kappa
    else:
        raise ValueError(cfg.prior)
    return t


def uniform_restore(img_srgb: np.ndarray, cfg: Optional[UniformBaselineConfig] = None, **kw) -> np.ndarray:
    """Restore an sRGB image with the uniform baseline; returns sRGB in ``[0,1]``."""
    cfg = cfg or UniformBaselineConfig(**kw)
    img = to_float(img_srgb)
    x = srgb_to_linear(img) if cfg.domain == "linear" else img
    out = _solve_channel(np.ascontiguousarray(x, np.float32), cfg)  # channels batched
    out = np.clip(out, 0, 1)
    return linear_to_srgb(out) if cfg.domain == "linear" else out.astype(np.float32)
