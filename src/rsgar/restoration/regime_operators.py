r"""Explicit multi-regime restoration operators (Track 2, Deliverable 4).

All operators act on *linear* irradiance so that the additive model
:math:`I = T + R` holds.

**Guided dark-channel veil estimate** :math:`\hat R_{veil}`.  Per channel, the
local minimum :math:`m^c = \min_{\Omega_r} I^c` (smoothed) measures the floor of
the observation.  Its expected value for the *transmission* alone is
interpolated from clean neighbourhoods by normalised convolution,

.. math::
    b^c(\mathbf{x}) = \frac{G_{\sigma_b} * \big((1-\mathcal{S})^{p} m^c\big) + c\,m^c_{5\%}}
                           {G_{\sigma_b} * (1-\mathcal{S})^{p} + c},
    \qquad
    \hat R^c_{veil} = \mathcal{S}^{q}\,\max(m^c - b^c, 0),

estimated separately for R, G, B so that coloured (chromatic) veils are
neutralised, not only achromatic ones.

**Low severity** – noise-adaptive pass-through with bilateral micro-contrast
preservation :math:`T = B(I) + \eta\,(I - B(I))`, :math:`\eta \ge 0.99` on clean
inputs (identity to within quantisation).

**Medium severity** – veil subtraction :math:`J = I - \omega_m \hat R_{veil}`
followed by anisotropic relative-smoothness filtering that removes the
defocused mid-band structure only where edges are blurred and incoherent:
:math:`T = J - \kappa_m\,\mathcal{S}\,A(\mathbf{x})\,(G_{s_1}*J - G_{s_2}*J)`.

**High severity** – strong veil subtraction, followed by gradient-domain
IRLS-style sparsity separation.  Reflection-attributable gradients (defocused
edges, or gradients that pair with a replica at the cepstral ghost offset
:math:`\Delta\mathbf{x}`, i.e. *de-echoing*) are attenuated, coherent
transmission edges (structure tensor) are protected, and the image is
re-integrated with a screened Poisson solve

.. math::
    T = \arg\min_T \|\nabla T - (1-\kappa_h \mathcal{S} A)\nabla J\|^2 + \mu\|T - J\|^2 .

**High severity, layer-separation variant** (``restoration.high_operator:
li_brown``) – the background layer of Li & Brown (CVPR 2014, relative
smoothness; :mod:`rsgar.restoration.baseline_li_brown`) replaces the operator
above as the High-regime branch.  It is a global solve that does not depend on
:math:`\mathcal{S}`; the severity map only decides *where* its output is used
(see :func:`hybrid_settings`, :func:`li_brown_branch` and
:mod:`rsgar.pipeline`).

**High severity, gradient-threshold variant** (``restoration.high_operator:
yang``) – the same veil subtraction :math:`J = I - \omega \hat R_{veil}`,
followed by the closed-form reflection suppression of Yang et al. (CVPR 2019;
:mod:`rsgar.restoration.baseline_yang`) with a severity-driven per-pixel
gradient threshold :math:`h(\mathbf{x}) = h_{max}\mathcal{S}^{\gamma}` in place
of the attenuation and screened Poisson solve above
(:func:`yang_settings`, :func:`yang_high_operator`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from ..features._base import gaussian_gradient, sobel_xy
from ..features.edge_structural import structure_tensor
from ..preprocessing import PreprocessedImage, bilateral_prefilter, linear_to_srgb, srgb_to_linear, to_float
from ..utils import EPS, gaussian, local_min, luminance, screened_poisson
from ..physics_synthesis import shift_image


# ==========================================================================
# Veil estimation
# ==========================================================================
def estimate_veil(lin: np.ndarray, S: np.ndarray, radius: int = 7, base_sigma: float = 40.0,
                  clean_power: float = 2.0, gate_power: float = 1.0, fallback: float = 0.02,
                  dcp_mix: float = 0.0, dcp_power: float = 1.0) -> np.ndarray:
    r"""Per-channel guided dark-channel veil estimate (see module docstring).

    ``dcp_mix`` (:math:`\theta`) shrinks the interpolated transmission floor
    towards the dark-channel prior (floor ≈ 0) where severity is high:
    :math:`b^c_{eff} = b^c (1 - \theta\,\mathcal{S})`.
    """
    lm = np.stack([local_min(lin[..., c], radius) for c in range(3)], axis=-1)
    lm = gaussian(lm, float(radius))
    wc = (1.0 - np.clip(S, 0, 1)) ** clean_power
    num = gaussian(lm * wc[..., None], base_sigma)
    den = gaussian(wc, base_sigma)[..., None]
    floor = np.percentile(lm.reshape(-1, 3), 5, axis=0)[None, None, :]
    base = (num + fallback * floor) / (den + fallback)
    base = base * (1.0 - dcp_mix * np.clip(S, 0, 1) ** dcp_power)[..., None]
    veil = np.maximum(lm - base, 0.0) * (np.clip(S, 0, 1) ** gate_power)[..., None]
    return np.minimum(veil, lin).astype(np.float32)


# ==========================================================================
# Auxiliary structure maps shared by the branches
# ==========================================================================
@dataclass
class StructureMaps:
    blur: np.ndarray          # in [0,1], defocus evidence
    edge_keep: np.ndarray     # in [0,1], coherent strong transmission edges
    ghost_pair: np.ndarray    # in [0,1], de-echo evidence
    ghost_shift: Tuple[int, int] = (0, 0)
    ghost_conf: float = 0.0


def edge_keep_map(lum: np.ndarray, m0: float = 0.04, coh0: float = 0.5) -> np.ndarray:
    """Coherent, strong (sharp) edges: :math:`c\\,m/(m+m_0)` with structure-tensor coherence ``c``."""
    gx, gy = gaussian_gradient(lum, 1.0)
    m = np.sqrt(gx ** 2 + gy ** 2)
    _, _, coh, _ = structure_tensor(lum, 1.0, 2.0)
    return np.clip((coh / coh0) * (m / (m + m0)), 0, 1).astype(np.float32)


def ghost_pairing(lum: np.ndarray, shift: Tuple[int, int], sigma: float = 4.0) -> np.ndarray:
    r"""Evidence that gradients pair with a replica at :math:`\pm\Delta\mathbf{x}`.

    Uses the windowed normalised cross-correlation of gradient fields at the
    ghost offset minus that at the perpendicular offset of equal length, which
    cancels the generic short-range autocorrelation of natural images.
    """
    dy_, dx_ = shift
    if dy_ == 0 and dx_ == 0:
        return np.zeros_like(lum)
    gx, gy = sobel_xy(lum)
    e0 = gaussian(gx ** 2 + gy ** 2, sigma)

    def ncc(sy, sx):
        best = np.zeros_like(lum)
        for sg in (1, -1):
            hx = shift_image(gx, sg * sy, sg * sx)
            hy = shift_image(gy, sg * sy, sg * sx)
            num = gaussian(gx * hx + gy * hy, sigma)
            e1 = gaussian(hx ** 2 + hy ** 2, sigma)
            best = np.maximum(best, num / np.sqrt(e0 * e1 + 1e-10))
        return best

    return np.clip(ncc(dy_, dx_) - ncc(-dx_, dy_), 0, 1).astype(np.float32)


def structure_maps(pp: PreprocessedImage, blur_norm: Optional[np.ndarray] = None,
                   ghost_shift: Tuple[int, int] = (0, 0), ghost_conf: float = 0.0,
                   ghost_conf_thr: float = 6.0) -> StructureMaps:
    lum = pp.lum_srgb
    if blur_norm is None:
        from ..features.edge_structural import blur_scale_divergence
        b = blur_scale_divergence(pp.lum_linear)
        blur_norm = np.clip(b / 5.0, 0, 1)
    use_ghost = ghost_conf >= ghost_conf_thr and (abs(ghost_shift[0]) + abs(ghost_shift[1])) >= 2
    gp = ghost_pairing(lum, ghost_shift) if use_ghost else np.zeros_like(lum)
    return StructureMaps(blur_norm.astype(np.float32), edge_keep_map(lum), gp,
                         ghost_shift if use_ghost else (0, 0), float(ghost_conf))


# ==========================================================================
# Branch operators
# ==========================================================================
def low_operator(pp: PreprocessedImage, eta_max: float = 0.99, eta_min: float = 0.6,
                 sigma_thr: float = 0.012, k: float = 15.0) -> np.ndarray:
    """Minimal processing: noise-adaptive micro-contrast-preserving pass-through."""
    lin = pp.linear
    eta = float(np.clip(1.0 - k * max(pp.noise_sigma - sigma_thr, 0.0), eta_min, eta_max))
    if eta >= 0.999:
        return lin.copy()
    sc = max(3.0 * pp.noise_sigma, 0.02)
    bf = srgb_to_linear(np.clip(bilateral_prefilter(pp.srgb, 1.5, sc), 0, 1))
    return (bf + eta * (lin - bf)).astype(np.float32)


def medium_operator(pp: PreprocessedImage, S: np.ndarray, veil: np.ndarray, sm: StructureMaps,
                    omega: float = 0.8, kappa: float = 0.5, s1: float = 1.0, s2: float = 4.0) -> np.ndarray:
    """Moderate processing: guided veil subtraction + anisotropic relative smoothness."""
    j = np.clip(pp.linear - omega * veil, 0, None)
    if kappa > 0:
        band = gaussian(j, s1) - gaussian(j, s2)
        a = np.clip(sm.blur * (1.0 - sm.edge_keep), 0, 1) * np.clip(S, 0, 1)
        j = j - kappa * a[..., None] * band
    return np.clip(j, 0, None).astype(np.float32)


def high_operator(pp: PreprocessedImage, S: np.ndarray, veil: np.ndarray, sm: StructureMaps,
                  omega: float = 1.0, kappa: float = 0.7, mu: float = 0.05, ghost_weight: float = 1.0
                  ) -> np.ndarray:
    """Strong suppression + structure preservation (veil, de-echo, IRLS-like gradient sparsity)."""
    j = np.clip(pp.linear - omega * veil, 0, None).astype(np.float32)
    if kappa <= 0:
        return j
    att = np.maximum(sm.blur, ghost_weight * sm.ghost_pair) * (1.0 - sm.edge_keep)
    scale = 1.0 - kappa * np.clip(S, 0, 1) * np.clip(att, 0, 1)
    from ..utils import dx, dy
    gx = dx(j) * scale[..., None]
    gy = dy(j) * scale[..., None]
    t = screened_poisson(gx, gy, j, mu)
    return np.clip(t, 0, None).astype(np.float32)


# ==========================================================================
# Optional High-regime operator: Li & Brown (2014) layer separation
# ==========================================================================
HIGH_OPERATORS = ("native", "li_brown", "yang")     # values of restoration.high_operator


def hybrid_settings(rc: Mapping) -> Tuple[str, float]:
    """Read and validate ``high_operator`` and ``li_brown_medium_mix`` from a ``restoration`` config.

    Missing keys mean ``("native", 0.0)``, i.e. the pipeline as it was before the option existed.
    ``high_operator`` must be one of :data:`HIGH_OPERATORS` and ``li_brown_medium_mix`` a number in
    ``[0, 1]``; anything else raises ``ValueError``.  The mix is validated but has no effect with
    ``native``.
    """
    op = rc.get("high_operator", "native")
    if not isinstance(op, str) or op not in HIGH_OPERATORS:
        raise ValueError(f"restoration.high_operator must be one of {list(HIGH_OPERATORS)}, got {op!r}")
    raw = rc.get("li_brown_medium_mix", 0.0)
    try:
        mix = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"restoration.li_brown_medium_mix must be a number in [0, 1], got {raw!r}") from None
    if not 0.0 <= mix <= 1.0:      # also rejects NaN
        raise ValueError(f"restoration.li_brown_medium_mix must be in [0, 1], got {raw!r}")
    return op, mix


def li_brown_branch(img_srgb: np.ndarray, shape: Tuple[int, ...], params: Optional[Mapping] = None,
                    precomputed: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Li & Brown background layer as a restoration branch: ``(sRGB output, linear branch)``.

    ``precomputed`` (the output of ``li_brown_restore`` for this very image, sRGB in ``[0, 1]``) is used
    when given, so a caller that evaluates many restoration settings on one image runs the solver once;
    otherwise ``li_brown_restore(img_srgb, **params)`` is called here, exactly once.  ``shape`` is the
    ``H x W x 3`` shape of the image being restored; a ``precomputed`` array of another shape is
    rejected.  The linear branch is the sRGB output passed through the inverse sRGB transfer function,
    because the regime branches are blended in linear irradiance.
    """
    if precomputed is not None:
        out = to_float(np.asarray(precomputed))
        if out.shape != tuple(shape):
            raise ValueError(f"li_brown_precomputed has shape {out.shape}, expected {tuple(shape)}")
    else:
        from .baseline_li_brown import li_brown_restore
        out = li_brown_restore(img_srgb, **dict(params or {}))
    out = np.ascontiguousarray(out, np.float32)
    return out, srgb_to_linear(out)


# ==========================================================================
# Optional High-regime operator: Yang et al. (2019) with a severity-weighted threshold
# ==========================================================================
#: Defaults of ``restoration.yang`` (used for every key the config does not give).  ``h_max`` / ``gamma`` /
#: ``eps`` are those of :func:`rsgar.restoration.baseline_yang.yang_severity_weighted`; ``omega`` is the veil
#: subtraction weight, equal to the default of ``restoration.high.omega``.
YANG_HIGH_DEFAULTS = {"h_max": 0.05, "gamma": 1.0, "eps": 1.0e-6, "omega": 1.0}


def yang_settings(rc: Mapping) -> Dict[str, float]:
    """Read and validate ``restoration.yang`` (the settings of ``high_operator: yang``).

    A missing key means :data:`YANG_HIGH_DEFAULTS`.  ``h_max >= 0``, ``gamma > 0``, ``eps > 0`` and
    ``omega >= 0`` are required; an unknown key, a non-number or a value outside these ranges raises
    ``ValueError``.  The settings have no effect unless ``high_operator`` is ``yang``.
    """
    raw = rc.get("yang")
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"restoration.yang must be a mapping, got {raw!r}")
    unknown = sorted(set(raw) - set(YANG_HIGH_DEFAULTS))
    if unknown:
        raise ValueError(f"restoration.yang: unknown key(s) {unknown}; allowed: {sorted(YANG_HIGH_DEFAULTS)}")
    out = {}
    for k, default in YANG_HIGH_DEFAULTS.items():
        v = raw.get(k, default)
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"restoration.yang.{k} must be a number, got {v!r}") from None
        ok = np.isfinite(f) and (f > 0 if k in ("gamma", "eps") else f >= 0)
        if isinstance(v, bool) or not ok:
            raise ValueError(f"restoration.yang.{k} must be {'> 0' if k in ('gamma', 'eps') else '>= 0'}, got {v!r}")
        out[k] = f
    return out


def yang_high_operator(pp: PreprocessedImage, S: np.ndarray, veil: np.ndarray, h_max: float = 0.05,
                       gamma: float = 1.0, eps: float = 1.0e-6, omega: float = 1.0) -> np.ndarray:
    r"""High-regime branch of ``high_operator: yang``: veil subtraction + severity-weighted Yang et al.

    :math:`J = \max(I - \omega \hat R_{veil}, 0)` in linear irradiance, exactly as the first step of
    :func:`high_operator`; then :func:`rsgar.restoration.baseline_yang.yang_severity_weighted` on the
    sRGB encoding of :math:`J` (the paper's thresholds are for display-referred values) with
    :math:`h(\mathbf{x}) = h_{max}\mathcal{S}^{\gamma}`; the result is returned in linear irradiance,
    where the regime branches are blended.  ``omega = 0`` applies the Yang step to the observation
    itself.  Where :math:`\mathcal{S} = 0` no gradient is thresholded and the veil is zero.
    """
    from .baseline_yang import yang_severity_weighted
    j = np.clip(pp.linear - omega * veil, 0, 1) if omega > 0 else np.clip(pp.linear, 0, 1)
    out = yang_severity_weighted(linear_to_srgb(j), S, h_max=h_max, gamma=gamma, eps=eps)
    return srgb_to_linear(out).astype(np.float32)
