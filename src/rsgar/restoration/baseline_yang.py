r"""Published classical baseline: Yang, Gong, Huang, Wang & Deng, *Fast Single Image
Reflection Suppression via Convex Optimization*, CVPR 2019 (arXiv:1903.03889) -- and a
severity-weighted variant of it used as an optional High-regime operator.

Model (paper Sec. 2)
--------------------
The observation is :math:`Y = T + R` (paper Eq. 1) with a reflection that is
blurrier than the transmission, so that small gradients are attributed to the
reflection.  The paper puts the gradient threshold into a convex objective
(Eq. 3):

.. math::
    \min_T\ \tfrac12 \big\| \mathcal{L}(T) - \operatorname{div}\big(\delta_h(\nabla Y)\big) \big\|_2^2
           + \tfrac{\varepsilon}{2} \| T - Y \|_2^2 ,
    \qquad
    \delta_h(X_{i,j}) = \begin{cases} X_{i,j}, & \|X_{i,j}\|_2 \ge h \\ 0, & \text{otherwise,} \end{cases}

with :math:`\mathcal{L} = \nabla_{xx} + \nabla_{yy}` the Laplacian (Eq. 4); "the
gradients whose magnitudes are less than h will become zero".  Setting the
gradient of the objective to zero gives the linear equation (Eq. 9)

.. math::
    \big(\mathcal{L}^2 + \varepsilon\big)\, T
        = \mathcal{L}\big(\operatorname{div}(\delta_h(\nabla Y))\big) + \varepsilon Y \;=:\; P .

With the Neumann boundary condition ("we assume a mirror extension at the
boundary of the image, which implies zero gradient on the boundary") the
Laplacian is diagonal in the 2-D DCT :math:`\mathcal{F}_c`,
:math:`\mathcal{F}_c(\mathcal{L}(T)) = K \circ \mathcal{F}_c(T)` with
(Theorem 2.1)

.. math::
    K_{m,n} = 2\Big(\cos\frac{m\pi}{M} + \cos\frac{n\pi}{N} - 2\Big),
    \qquad 0 \le m \le M-1,\ 0 \le n \le N-1,

so the solution is closed-form (Eq. 12, Eq. 13, Algorithm 1):

.. math::
    T = \mathcal{F}_c^{-1}\!\left( \frac{[\mathcal{F}_c(P)]_{m,n}}{K_{m,n}^2 + \varepsilon} \right).

The :math:`\varepsilon` term removes the singularity of the plain Poisson
solution at :math:`(m,n) = (0,0)` and pulls the lowest frequencies towards the
input.

Discretisation used here
------------------------
* :math:`\nabla` -- forward differences with a zero difference at the last
  row / column (:func:`rsgar.utils.dx`, :func:`rsgar.utils.dy`);
  :math:`\operatorname{div} = -\nabla^\top`; :math:`\mathcal{L} =
  \operatorname{div}\nabla` is then the 5-point Laplacian with mirrored
  boundary, whose eigenvalues in the orthonormal DCT-II basis are exactly the
  paper's :math:`K_{m,n}`.
* :math:`\mathcal{F}_c(P)` is evaluated as :math:`K \circ
  \mathcal{F}_c(\operatorname{div}\,\delta_h(\nabla Y)) + \varepsilon
  \mathcal{F}_c(Y)`, i.e. with the paper's own identity instead of a spatial
  Laplacian stencil.  The two are the same number up to rounding (checked in
  ``tests/test_baseline_yang.py``); the spectral form has an exactly zero first
  term at :math:`(0,0)`, so the mean of the output equals the mean of the input
  for every :math:`\varepsilon`.
* :math:`\delta_h` thresholds the Euclidean norm of the two-component gradient
  at each pixel (the paper's :math:`\|X_{i,j}\|_2 \ge h`), separately in each
  colour channel.  The paper writes the model for a single matrix :math:`Y` and
  does not say how colour is handled; channel-wise processing is the choice
  made here.  With :math:`h = 0` nothing is thresholded and the solve returns
  the input (:math:`P = (\mathcal{L}^2 + \varepsilon) Y`).
* All arithmetic is float64: :math:`K^2` reaches :math:`\approx 2\cdot10^{-8}`
  at the lowest non-zero frequency of a 256-pixel side, the size of
  :math:`\varepsilon`.
* The result is clipped to ``[0, 1]``.  No contrast stretch or min-max
  rescaling is applied: the paper describes none, and a rescaling would change
  pixels that the method left alone.

Parameter values
----------------
``h`` is in units of the ``[0, 1]`` image per pixel.  The paper: "Typically, h
values within the interval [0.01, 0.1] yield desirable results"; in the
synthetic (PSNR / SSIM) experiment of Sec. 3.1 "we fix h = 0.03 and
:math:`\varepsilon = 10^{-6}`"; for the real photographs of Sec. 3.2 h "is tuned
for each input image" and ":math:`\varepsilon` is empirically fixed to
:math:`10^{-8}`".  The defaults of :func:`yang_reflection_suppression` are the
pair of the quantitative experiment (:data:`PAPER_SYNTHETIC_PARAMS`);
:data:`PAPER_REAL_EPS` is the real-image value.  The paper does not state the
value range of ``Y``; ``[0, 1]`` is assumed because its thresholds only make
sense on that scale.  Source read: https://ar5iv.labs.arxiv.org/html/1903.03889
(retrieved 2026-11-12).

Third-party code: licence finding
---------------------------------
* PyPI ``fast-reflection-removal`` 1.1 (import name ``frr``), repository
  https://github.com/JanPalasek/fast-reflection-removal .  Checked 2026-11-12:
  the repository's ``LICENSE`` file is the MIT License, "Copyright (c) 2024 Jan
  Palasek" (SHA-256 of the file
  ``ec8e9f5755f92f2342cde3fbca193557e3db912c944bc4125b9519ca8c877517``, identical
  on the ``master`` and ``main`` refs); GitHub shows "MIT license".  The PyPI
  JSON metadata of release 1.1 has an empty ``license`` field and no licence
  classifier, so the licence is stated by the repository only.
* ``src/python/frr/core.py`` of that repository was read as a reference and
  **no code was copied from it**; the package is not a dependency.  It differs
  from this module in three ways: it thresholds inside its own Laplacian
  helper, its denominator is :math:`\mu K^2 - \lambda K + \varepsilon` with two
  extra parameters (:math:`\mu = 1,\ \lambda = 0` reproduce the paper), and it
  min-max rescales the output, which the paper does not describe.
* The paper links the authors' MATLAB code,
  https://github.com/yyhz76/reflectSuppress .  It was **not** read or used and
  its licence was not checked; this module is written from the paper's
  equations alone.

Severity-weighted variant (RSGAR, not in the paper)
---------------------------------------------------
:func:`yang_severity_weighted` replaces the constant threshold by a per-pixel
one driven by a severity map :math:`\mathcal{S} \in [0, 1]`:

.. math::
    h(\mathbf{x}) = h_{max}\, \mathcal{S}(\mathbf{x})^{\gamma} ,

which is monotone in :math:`\mathcal{S}`, zero where :math:`\mathcal{S} = 0`
and equal to :math:`h_{max}` where :math:`\mathcal{S} = 1`.  The threshold only
enters the right-hand side :math:`P`, so the solve is the same closed form.
:math:`\mathcal{S} \equiv 0` gives the identity and :math:`\mathcal{S} \equiv 1`
gives ``yang_reflection_suppression(img, h_max, eps)``.  The idea is the
"Inference" of the improvement plan (``reports/Making RSGAR substantially
better.md``, step 7); it was not found in the literature.  The solve is global:
zeroing gradients inside a region also moves the low frequencies outside it,
so in the pipeline (``restoration.high_operator: yang``) the result is used
only where the High-regime membership is non-zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union

import numpy as np

from ..utils import dct2, dx, dxT, dy, dyT, idct2

#: Sec. 3.1 of the paper (synthetic blends, the PSNR / SSIM tables): "we fix h = 0.03 and eps = 1e-6".
PAPER_SYNTHETIC_PARAMS = {"h": 0.03, "eps": 1e-6}
#: Sec. 3.2 of the paper (real photographs, h tuned per image): "eps is empirically fixed to 1e-8".
PAPER_REAL_EPS = 1e-8
#: "Typically, h values within the interval [0.01, 0.1] yield desirable results."
PAPER_H_RANGE = (0.01, 0.1)


@dataclass
class YangConfig:
    h: float = PAPER_SYNTHETIC_PARAMS["h"]         # gradient-magnitude threshold, image units per pixel
    eps: float = PAPER_SYNTHETIC_PARAMS["eps"]     # weight of the fidelity to the input (paper Eq. 3)


# ==========================================================================
# Building blocks
# ==========================================================================
def laplacian_dct_eigs(shape: Tuple[int, int]) -> np.ndarray:
    r"""The paper's :math:`K_{m,n} = 2(\cos(m\pi/M) + \cos(n\pi/N) - 2)` (Theorem 2.1), ``M x N``, all ``<= 0``."""
    m, n = int(shape[0]), int(shape[1])
    return 2.0 * (np.cos(np.pi * np.arange(m) / m)[:, None] + np.cos(np.pi * np.arange(n) / n)[None, :] - 2.0)


def threshold_gradients(gx: np.ndarray, gy: np.ndarray, h: Union[float, np.ndarray]
                        ) -> Tuple[np.ndarray, np.ndarray]:
    r""":math:`\delta_h`: keep the gradient vectors with :math:`\sqrt{g_x^2 + g_y^2} \ge h`, zero the others.

    ``gx``, ``gy`` are ``H x W`` or ``H x W x C`` (each channel thresholded on its own magnitude);
    ``h`` is a scalar or an ``H x W`` map of per-pixel thresholds.  ``h = 0`` keeps everything.
    """
    h = np.asarray(h, np.float64)
    if h.ndim == 2 and gx.ndim == 3:
        h = h[..., None]
    keep = np.sqrt(gx * gx + gy * gy) >= h
    return gx * keep, gy * keep


def yang_solve(gx: np.ndarray, gy: np.ndarray, anchor: np.ndarray, eps: float) -> np.ndarray:
    r"""Closed-form DCT solve of the paper's Eq. 9 for a given gradient field (Eq. 12 / Eq. 13).

    Returns the :math:`T` with :math:`(\mathcal{L}^2 + \varepsilon) T = \mathcal{L}(\operatorname{div}\,g)
    + \varepsilon\,\text{anchor}` under Neumann boundary conditions, where :math:`g` = ``(gx, gy)`` lives
    on the forward-difference grid of :func:`rsgar.utils.dx` / :func:`rsgar.utils.dy`.  ``H x W`` or
    ``H x W x C`` (channels solved independently); float64 in, float64 out, not clipped.

    For ``g = (dx(anchor), dy(anchor))`` the result is ``anchor``.  At :math:`(m,n) = (0,0)`,
    :math:`K = 0` and the equation reads :math:`\varepsilon \hat T = \varepsilon \hat Y`; the coefficient is
    set to :math:`\hat Y_{0,0}` directly, which is that solution for every :math:`\varepsilon > 0` and its
    limit for :math:`\varepsilon = 0` (plain Poisson reconstruction with the mean of the anchor).
    """
    eps = float(eps)
    if not np.isfinite(eps) or eps < 0:
        raise ValueError(f"eps must be a finite number >= 0, got {eps!r}")
    anchor = np.asarray(anchor, np.float64)
    gx = np.asarray(gx, np.float64)
    gy = np.asarray(gy, np.float64)
    k = laplacian_dct_eigs(anchor.shape[:2])
    if anchor.ndim == 3:
        k = k[..., None]
    div = -(dxT(gx) + dyT(gy))                       # div = -grad^T
    a_hat = dct2(anchor)
    num = k * dct2(div) + eps * a_hat                # F_c(P), with F_c(L(f)) = K o F_c(f)
    den = k * k + eps
    den[0, 0] = 1.0
    t_hat = num / den
    t_hat[0, 0] = a_hat[0, 0]
    return idct2(t_hat)


def _as_float64_image(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img)
    if x.ndim not in (2, 3):
        raise ValueError(f"img must be H x W or H x W x C, got shape {x.shape}")
    if x.dtype == np.uint8:
        x = x.astype(np.float64) / 255.0
    elif x.dtype == np.uint16:
        x = x.astype(np.float64) / 65535.0
    return np.clip(np.ascontiguousarray(x, np.float64), 0.0, 1.0)


def _suppress(y: np.ndarray, h: Union[float, np.ndarray], eps: float) -> np.ndarray:
    gx, gy = threshold_gradients(dx(y), dy(y), h)
    return np.clip(yang_solve(gx, gy, y, eps), 0.0, 1.0).astype(np.float32)


# ==========================================================================
# Public functions
# ==========================================================================
def yang_reflection_suppression(img: np.ndarray, h: float = PAPER_SYNTHETIC_PARAMS["h"],
                                eps: float = PAPER_SYNTHETIC_PARAMS["eps"]) -> np.ndarray:
    """Yang et al. (CVPR 2019) reflection suppression with a constant gradient threshold.

    ``img`` -- float image in ``[0, 1]`` (sRGB-encoded values, as displayed), ``H x W`` or ``H x W x 3``
    (``uint8`` / ``uint16`` are scaled to ``[0, 1]``).  ``h`` -- gradient-magnitude threshold (paper:
    0.03 fixed for the synthetic experiment, typically within ``[0.01, 0.1]``); ``eps`` -- fidelity
    weight (paper: 1e-6 synthetic, 1e-8 real photographs).  Returns float32 in ``[0, 1]`` of the same
    shape.  ``h = 0`` returns the input.
    """
    h = float(h)
    if not np.isfinite(h) or h < 0:
        raise ValueError(f"h must be a finite number >= 0, got {h!r}")
    return _suppress(_as_float64_image(img), h, eps)


def severity_threshold(S: np.ndarray, h_max: float = 0.05, gamma: float = 1.0) -> np.ndarray:
    r"""Per-pixel threshold :math:`h(\mathbf{x}) = h_{max}\,\mathcal{S}(\mathbf{x})^{\gamma}` (float64, ``H x W``).

    Non-decreasing in ``S`` (``h_max >= 0``, ``gamma > 0``), exactly 0 where ``S == 0`` and ``h_max``
    where ``S == 1``.  ``S`` is clipped to ``[0, 1]``.
    """
    h_max, gamma = float(h_max), float(gamma)
    if not np.isfinite(h_max) or h_max < 0:
        raise ValueError(f"h_max must be a finite number >= 0, got {h_max!r}")
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"gamma must be a finite number > 0, got {gamma!r}")
    s = np.clip(np.asarray(S, np.float64), 0.0, 1.0)
    return h_max * s ** gamma


def yang_severity_weighted(img: np.ndarray, S: np.ndarray, h_max: float = 0.05, gamma: float = 1.0,
                           eps: float = PAPER_SYNTHETIC_PARAMS["eps"]) -> np.ndarray:
    r"""Yang et al. with a severity-driven per-pixel threshold :math:`h(\mathbf{x}) = h_{max}\mathcal{S}^{\gamma}`.

    ``img`` -- as in :func:`yang_reflection_suppression`; ``S`` -- ``H x W`` severity map in ``[0, 1]``
    (clipped).  The gradient at a pixel (its forward differences) is zeroed when its magnitude is below
    ``h`` at that pixel; the image is then recovered with the same closed-form solve.  Returns float32 in
    ``[0, 1]`` of the shape of ``img``.

    * ``S == 0`` everywhere: the input is returned (to rounding; nothing is thresholded).
    * ``S == 1`` everywhere: ``yang_reflection_suppression(img, h_max, eps)``.

    The default ``h_max = 0.05`` was fixed before any measurement on benchmark data: with ``gamma = 1``
    the threshold is 0.03 (the paper's fixed value) at ``S = 0.6``, the default High-regime threshold,
    and 0.05 at ``S = 1``, inside the paper's ``[0.01, 0.1]`` interval.  It is a starting point, not a
    tuned value.
    """
    y = _as_float64_image(img)
    s = np.asarray(S)
    if s.shape != y.shape[:2]:
        raise ValueError(f"S has shape {s.shape}, expected {y.shape[:2]}")
    return _suppress(y, severity_threshold(s, h_max, gamma), eps)


def yang_restore(img_srgb: np.ndarray, cfg: Union[YangConfig, None] = None, **kw) -> np.ndarray:
    """Baseline entry point in the style of ``uniform_restore`` / ``li_brown_restore``: sRGB in, sRGB out."""
    cfg = cfg or YangConfig(**kw)
    return yang_reflection_suppression(img_srgb, cfg.h, cfg.eps)
