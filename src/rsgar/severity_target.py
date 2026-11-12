r"""Pair-based severity target: reflection severity computed from the image pair only (plan step 4).

The legacy oracle (:func:`rsgar.physics_synthesis.oracle_severity`) is the blurred colour distance
:math:`G_\sigma * \|I - T\|_2 / \kappa`.  It needs nothing but the pair either, but it has one fixed absolute
constant: a uniform veil over a bright wall and a sharp ghost over a dark region of equal :math:`\|I-T\|`
get the same value although only the second is conspicuous
(``reports/Making RSGAR substantially better.md``, section "A severity target that works on real pairs").
:func:`pair_severity_target` replaces it by three terms that are all functions of the encoded (sRGB)
mixture ``I`` and transmission ``T`` and of nothing else, so the same target can be computed on the
synthetic splits, on SIR2 / Real20 / Nature and on self-captured triplets.

Terms
=====
Both images are first low-passed with a small Gaussian (``presmooth_sigma``): sensor noise and sub-pixel
registration error of real pairs otherwise show up as "severity" along every strong edge (report, section
"Real paired data ...", inference from Zhu et al. 2024 and the CDR authors).

1. **Structure** ``A`` – local SSIM (Wang et al. 2004; Gaussian window ``ssim_sigma``, per colour channel,
   mean over channels) is averaged over a neighbourhood (``ssim_pool_sigma``, the counterpart of Kee et
   al.'s block-wise mean) and mapped linearly and clipped::

       A = clip((ssim_hi - SSIM) / (ssim_hi - ssim_lo), 0, 1),      ssim_hi = 0.94, ssim_lo = 0.40

   Kee et al. (arXiv 2404.14414) cull a simulated reflection as imperceptible when the mean block-wise
   SSIM between mixture and transmission exceeds 0.94 and as uninterpretable when it is below 0.4; these two
   numbers are the anchors of the scale (``A = 0`` and ``A = 1``).  They are engineering choices of that
   paper, not psychophysical measurements.
2. **Veil** ``V`` – the low-frequency channel (Zhu et al. 2024: a global component that attenuates contrast,
   beside local reflections that add structure; GFRRN, arXiv 2602.22695: only the low-frequency part of
   ``I - T`` is a reliable label on real pairs).  On luminance ``Y``, with ``G_v`` / ``G_c`` Gaussians of
   ``veil_sigma`` / ``contrast_sigma`` pixels::

       lift  = G_v * (Y_I - Y_T)                                    low-frequency part of I - T
       a     = clip((lift - lift_lo) / (lift_hi - lift_lo), 0, 1)
       c_X   = sqrt(G_c*Y_X^2 - (G_c*Y_X)^2)                        local RMS contrast
       loss  = max(0, c_T - c_I) / (c_T + contrast_floor)           relative contrast loss
       q     = clip((loss - loss_lo) / (loss_hi - loss_lo), 0, 1) * clip(lift / lift_lo, 0, 1)
       V     = max(a, q)

   * ``lift_lo = 5/255`` is the threshold of the reflection mask of the frozen evaluation plan (Gen-SIRR,
     arXiv 2512.06358): a lift below it is not counted as a change of the pixel.
   * ``lift_hi = 0.30 / sqrt(3)`` is the grey lift at which the legacy absolute oracle saturates
     (``KAPPA_ABS = 0.30`` is an L2 norm over three channels), so a pure grey veil keeps its legacy scale.
   * The lift is measured on *encoded* values: for the same reflected light it is larger over a dark
     background than over a bright one, which is the "reflected relative to transmitted light" criterion
     of the CEILNet authors (Fan et al. 2017, supplement).
   * The contrast loss states the same criterion where ``T`` has texture: an additive veil ``r`` over a
     background of linear luminance ``L`` multiplies the encoded contrast by about ``(1 + r/L)^(-0.58)``
     (derivative of the 1/2.4 power law).  ``loss_lo = 0.10`` and ``loss_hi = 0.50`` correspond to
     ``r/L`` of about 0.2 and 2.3.  A contrast loss without any lift is blur or defocus, not a reflection,
     so ``q`` is gated by the lift.
   * ``veil_sigma = 4``: wide enough to average out a registration error of a pixel or two, and the
     oracle-gap diagnostic on the calibration split (``results/diagnostics/oracle_gap.md``) found that a
     map blurred with sigma = 4 px keeps the restoration within 0.15 dB of the unblurred oracle (0.41 dB
     at 8 px).  The contrast statistics need more pixels and use ``contrast_sigma = 8``.
3. **Soft MaxRF** ``M`` – the location term.  Zhu et al. (CVPR 2024, arXiv 2311.17320) label a pixel "local
   reflection" where the Sobel gradient of the mixture exceeds that of the transmission.  Here, per colour
   channel, the Sobel magnitudes are pooled with a small Gaussian (``maxrf_pool_sigma``; this makes the
   comparison tolerant to a refractive shift of a pixel or two), compared relative to the local gradient
   level of ``T`` (the report's "normalised locally"), passed through a sigmoid, spread with a maximum
   filter and smoothed::

       z = max_c (P_I,c - P_T,c) / (P_T,c + grad_floor)
       m = max(0, 2 * sigmoid(z / maxrf_width) - 1)                 sigmoid rescaled so that z <= 0 -> 0
       M = G_{maxrf_smooth_sigma} * maxfilter_{maxrf_max_radius}(m)

   The rescaling moves the MaxRF decision boundary ``|grad I| = |grad T|`` from 0.5 to 0, which is what
   makes the term exactly zero for identical images.  Added edges are thin lines, while the pooled SSIM of
   term 1 responds in a neighbourhood of about ``ssim_pool_sigma`` around them; the maximum filter (a disk
   of ``maxrf_max_radius = 4`` pixels, the same footprint) lets the location term cover that neighbourhood.
   The channel maximum, the maximum filter and the pooling are this module's choices; the report gives
   only the gradient comparison of Zhu et al.

Combination rule
================
::

    L = location_floor + (1 - location_floor) * M        location weight in [location_floor, 1]
    S = max(A * L, V)                                    (combine="max", the default)

* ``A`` carries the calibrated scale (Kee's anchors), ``M`` says where structure was *added*: an SSIM loss
  that is not accompanied by added gradients (registration error, blur, noise) is down-weighted to
  ``location_floor * A``.  With ``location_floor = 0.5`` such a pixel can reach 0.5 at most, i.e. it never
  enters the High regime (``tau2 = 0.60``) on structural dissimilarity alone, while a pixel with full
  location support keeps ``S = A``.
* ``V`` is the second channel (Zhu et al.'s local / global split): a veil over a flat background changes
  neither structure nor gradients and is seen by this term only.
* The two channels are combined with ``max`` and not added: a reflection that adds structure also adds
  light, so ``A`` and ``V`` are two views of the same contamination and summing them (or a noisy-OR,
  ``combine="noisy_or"``, kept as an option) counts it twice and pushes ``S`` above Kee's anchors.

Every default is fixed from the cited sources, the project's own legacy constants and checks on the
synthetic *calibration* split; none was fitted on, or changed after looking at, real photographs (they are
evaluation-only, ``docs/EVALUATION_PLAN.md``).  All sigmas are in pixels and meant for images of 256 to
about 512 pixels on the longer side, like the other RSGAR filters.

Guarantees: ``S`` is an ``H x W`` float32 map in ``[0, 1]``; identical ``I`` and ``T`` give exactly 0
everywhere (each term is exactly 0 then, not merely small).

Validation
==========
``scripts/validate_severity_target.py`` measures the target against the captured reflection layer of SIR2,
against the legacy oracle on the calibration split and on reflection-free perturbed pairs, and writes
``results/diagnostics/severity_target_validation.json``.  One finding belongs here because it shapes what the
target is on the present data: the synthetic reflections of the calibration split are mostly defocused, so
there the veil term decides the value at about 99 % of the pixels and the target is close to a low-passed,
luminance-only version of the legacy map.  The structure and location terms take over for sharp reflections
and are what keeps registration error and noise of real pairs from being counted as severity.

Config
======
``severity.target: legacy | pair`` (default ``legacy``) says which target the calibration uses.
:func:`severity_target_mode` reads and validates the key; :func:`severity_target_from_config` returns the
map for a pair.  Nothing changes until ``pair`` is chosen.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple, Union

import cv2
import numpy as np

SEVERITY_TARGETS: Tuple[str, ...] = ("legacy", "pair")
DEFAULT_SEVERITY_TARGET = "legacy"

SSIM_HI = 0.94          # Kee et al.: mean block-wise SSIM above this -> reflection imperceptible
SSIM_LO = 0.40          # Kee et al.: below this -> image uninterpretable (reflection dominant)
LIFT_LO = 5.0 / 255.0   # Gen-SIRR reflection-mask threshold (docs/EVALUATION_PLAN.md, section 3.1)
LIFT_HI = 0.30 / float(np.sqrt(3.0))   # grey lift at which the legacy absolute oracle (KAPPA_ABS = 0.30) saturates
_C1 = 0.01 ** 2         # SSIM constants for a data range of 1 (Wang et al. 2004)
_C2 = 0.03 ** 2

# The defaults of pair_severity_target, for records (validation JSON, capture metadata).
DEFAULT_PARAMS: Dict[str, Any] = {
    "ssim_lo": SSIM_LO, "ssim_hi": SSIM_HI, "presmooth_sigma": 1.0, "ssim_sigma": 1.5, "ssim_pool_sigma": 4.0,
    "veil_sigma": 4.0, "contrast_sigma": 8.0, "lift_lo": LIFT_LO, "lift_hi": LIFT_HI, "loss_lo": 0.10,
    "loss_hi": 0.50, "contrast_floor": 0.02, "grad_floor": 0.01, "maxrf_width": 1.0, "maxrf_pool_sigma": 1.5,
    "maxrf_max_radius": 4, "maxrf_smooth_sigma": 2.0, "location_floor": 0.5, "combine": "max",
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _as_stack(img: np.ndarray) -> np.ndarray:
    """``H x W`` or ``H x W x {1,3,4}`` (uint8 / uint16 / float in [0,1]) -> float64 ``H x W x C``, C in {1, 3}."""
    a = np.asarray(img)
    if a.dtype == np.uint8:
        a = a.astype(np.float64) / 255.0
    elif a.dtype == np.uint16:
        a = a.astype(np.float64) / 65535.0
    else:
        a = a.astype(np.float64)
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3 or a.shape[2] not in (1, 3, 4):
        raise ValueError(f"expected an H x W or H x W x 3 image, got shape {np.shape(img)}")
    if a.shape[2] == 4:
        a = a[..., :3]
    if not np.all(np.isfinite(a)):
        raise ValueError("image contains NaN or infinite values")
    return np.ascontiguousarray(np.clip(a, 0.0, 1.0))


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass in float64 (reflect border); ``sigma <= 0`` returns the input.  Keeps the shape."""
    if sigma <= 0:
        return x
    k = int(2 * np.ceil(3.0 * sigma) + 1)
    out = cv2.GaussianBlur(np.ascontiguousarray(x), (k, k), sigmaX=float(sigma), sigmaY=float(sigma),
                           borderType=cv2.BORDER_REFLECT)
    return out.reshape(x.shape)


def _luma(stack: np.ndarray) -> np.ndarray:
    if stack.shape[2] == 1:
        return stack[..., 0]
    return 0.2126 * stack[..., 0] + 0.7152 * stack[..., 1] + 0.0722 * stack[..., 2]


def _ramp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Linear ramp: 0 at ``lo`` and below, 1 at ``hi`` and above."""
    if not hi > lo:
        raise ValueError(f"ramp needs hi > lo, got lo={lo}, hi={hi}")
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def ssim_to_severity(ssim: Union[float, np.ndarray], lo: float = SSIM_LO, hi: float = SSIM_HI) -> np.ndarray:
    """Kee-anchored mapping of a local SSIM value to structural severity: ``>= hi`` -> 0, ``<= lo`` -> 1,
    linear in between (``(hi - ssim) / (hi - lo)``)."""
    if not hi > lo:
        raise ValueError(f"ssim_hi must exceed ssim_lo, got lo={lo}, hi={hi}")
    return np.clip((hi - np.asarray(ssim, dtype=np.float64)) / (hi - lo), 0.0, 1.0)


def local_ssim(mixture: np.ndarray, transmission: np.ndarray, sigma: float = 1.5,
               presmooth_sigma: float = 0.0) -> np.ndarray:
    """Local SSIM map between two images (Gaussian window ``sigma``, data range 1, mean over colour channels).

    ``presmooth_sigma`` low-passes both images first.  Identical inputs give exactly 1 everywhere."""
    x, y = _as_stack(mixture), _as_stack(transmission)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    return _ssim_stack(_blur(x, presmooth_sigma), _blur(y, presmooth_sigma), sigma)


def _ssim_stack(x: np.ndarray, y: np.ndarray, sigma: float) -> np.ndarray:
    mx, my = _blur(x, sigma), _blur(y, sigma)
    # variances are clamped at 0 and the covariance to the Cauchy-Schwarz bound: rounding of the two
    # filtered moments must not turn a flat patch into a spurious structure term
    vx = np.maximum(_blur(x * x, sigma) - mx * mx, 0.0)
    vy = np.maximum(_blur(y * y, sigma) - my * my, 0.0)
    cxy = _blur(x * y, sigma) - mx * my
    bound = np.sqrt(vx * vy)
    cxy = np.clip(cxy, -bound, bound)
    num = (2.0 * mx * my + _C1) * (2.0 * cxy + _C2)
    den = (mx * mx + my * my + _C1) * (vx + vy + _C2)
    return (num / den).mean(axis=2)


# --------------------------------------------------------------------------
# the three terms
# --------------------------------------------------------------------------
def _structure_term(xs: np.ndarray, ys: np.ndarray, ssim_sigma: float, pool_sigma: float, lo: float,
                    hi: float) -> Tuple[np.ndarray, np.ndarray]:
    s = _blur(_ssim_stack(xs, ys, ssim_sigma), pool_sigma)
    return ssim_to_severity(s, lo, hi), s


def _veil_term(xs: np.ndarray, ys: np.ndarray, sigma: float, contrast_sigma: float, lift_lo: float,
               lift_hi: float, loss_lo: float, loss_hi: float, contrast_floor: float) -> Dict[str, np.ndarray]:
    yi, yt = _luma(xs), _luma(ys)
    lift = _blur(yi - yt, sigma)                      # exactly 0 for I == T
    a = _ramp(lift, lift_lo, lift_hi)
    mi, mt = _blur(yi, contrast_sigma), _blur(yt, contrast_sigma)
    ci = np.sqrt(np.maximum(_blur(yi * yi, contrast_sigma) - mi * mi, 0.0))
    ct = np.sqrt(np.maximum(_blur(yt * yt, contrast_sigma) - mt * mt, 0.0))
    loss = np.maximum(ct - ci, 0.0) / (ct + contrast_floor)
    q = _ramp(loss, loss_lo, loss_hi) * np.clip(lift / lift_lo, 0.0, 1.0)
    return {"veil": np.maximum(a, q), "lift": lift, "veil_lift": a, "contrast_loss": loss, "veil_contrast": q}


def _grad_mag(stack: np.ndarray) -> np.ndarray:
    """Per-channel Sobel gradient magnitude in intensity per pixel (3 x 3 Sobel, scale 1/8)."""
    gx = cv2.Sobel(stack, cv2.CV_64F, 1, 0, ksize=3, scale=0.125, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(stack, cv2.CV_64F, 0, 1, ksize=3, scale=0.125, borderType=cv2.BORDER_REFLECT)
    return np.sqrt(gx * gx + gy * gy).reshape(stack.shape)


def _maxrf_term(xs: np.ndarray, ys: np.ndarray, pool_sigma: float, grad_floor: float, width: float,
                max_radius: int, smooth_sigma: float) -> np.ndarray:
    pi, pt = _blur(_grad_mag(xs), pool_sigma), _blur(_grad_mag(ys), pool_sigma)
    z = ((pi - pt) / (pt + grad_floor)).max(axis=2)
    m = np.maximum(np.tanh(z / (2.0 * width)), 0.0)        # == max(0, 2 * sigmoid(z / width) - 1)
    if int(max_radius) > 0:                                # maximum filter over a disk
        r = int(max_radius)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)),
                       borderType=cv2.BORDER_REFLECT)
    return np.clip(_blur(m, smooth_sigma), 0.0, 1.0)


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def pair_severity_target(mixture: np.ndarray, transmission: np.ndarray, *,
                         ssim_lo: float = SSIM_LO, ssim_hi: float = SSIM_HI,
                         presmooth_sigma: float = 1.0, ssim_sigma: float = 1.5, ssim_pool_sigma: float = 4.0,
                         veil_sigma: float = 4.0, contrast_sigma: float = 8.0,
                         lift_lo: float = LIFT_LO, lift_hi: float = LIFT_HI,
                         loss_lo: float = 0.10, loss_hi: float = 0.50, contrast_floor: float = 0.02,
                         grad_floor: float = 0.01, maxrf_width: float = 1.0, maxrf_pool_sigma: float = 1.5,
                         maxrf_max_radius: int = 4, maxrf_smooth_sigma: float = 2.0,
                         location_floor: float = 0.5, combine: str = "max",
                         return_components: bool = False
                         ) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    r"""Severity target of a (mixture, transmission) pair: an ``H x W`` float32 map in ``[0, 1]``.

    ``mixture`` / ``transmission``: sRGB-encoded images of equal size, ``H x W`` (grey) or ``H x W x 3``,
    float in ``[0, 1]`` or ``uint8`` / ``uint16``.  See the module docstring for the three terms, the
    combination rule ``S = max(A * (location_floor + (1 - location_floor) * M), V)`` and the origin of every
    default.  Identical inputs give exactly 0 everywhere.

    ``combine``: ``"max"`` (default) or ``"noisy_or"`` (``1 - (1 - A L)(1 - V)``).

    ``return_components=True`` returns ``(S, components)``; ``components`` holds the three term maps
    ``"structure"`` (A), ``"veil"`` (V) and ``"maxrf"`` (M) and, for diagnostics, ``"ssim"`` (the pooled local
    SSIM), ``"lift"``, ``"veil_lift"``, ``"contrast_loss"``, ``"veil_contrast"``, ``"location_weight"`` (L)
    and ``"structure_located"`` (A * L); all ``H x W`` float32.
    """
    if combine not in ("max", "noisy_or"):
        raise ValueError(f"combine must be 'max' or 'noisy_or', got {combine!r}")
    if not 0.0 <= location_floor <= 1.0:
        raise ValueError(f"location_floor must be in [0, 1], got {location_floor}")
    for name, v in (("grad_floor", grad_floor), ("maxrf_width", maxrf_width), ("contrast_floor", contrast_floor),
                    ("lift_lo", lift_lo), ("ssim_sigma", ssim_sigma), ("veil_sigma", veil_sigma),
                    ("contrast_sigma", contrast_sigma)):
        if not v > 0:
            raise ValueError(f"{name} must be positive, got {v}")
    x, y = _as_stack(mixture), _as_stack(transmission)
    if x.shape != y.shape:
        raise ValueError(f"mixture and transmission differ in shape: {x.shape} vs {y.shape}")
    xs, ys = _blur(x, presmooth_sigma), _blur(y, presmooth_sigma)

    a, s = _structure_term(xs, ys, ssim_sigma, ssim_pool_sigma, ssim_lo, ssim_hi)
    veil = _veil_term(xs, ys, veil_sigma, contrast_sigma, lift_lo, lift_hi, loss_lo, loss_hi, contrast_floor)
    m = _maxrf_term(xs, ys, maxrf_pool_sigma, grad_floor, maxrf_width, int(maxrf_max_radius),
                    maxrf_smooth_sigma)

    loc = location_floor + (1.0 - location_floor) * m
    a_loc = a * loc
    v = veil["veil"]
    sev = np.maximum(a_loc, v) if combine == "max" else 1.0 - (1.0 - a_loc) * (1.0 - v)
    sev = np.clip(sev, 0.0, 1.0).astype(np.float32)
    if not return_components:
        return sev
    comps = {"structure": a, "veil": v, "maxrf": m, "ssim": s, "lift": veil["lift"],
             "veil_lift": veil["veil_lift"], "contrast_loss": veil["contrast_loss"],
             "veil_contrast": veil["veil_contrast"], "location_weight": loc, "structure_located": a_loc}
    return sev, {k: np.asarray(val, dtype=np.float32) for k, val in comps.items()}


def severity_target_mode(cfg: Optional[Mapping[str, Any]] = None) -> str:
    """The validated value of ``severity.target``: ``"legacy"`` (default) or ``"pair"``.

    ``cfg`` is a full config (``{"severity": {...}}``), a mapping without a ``severity`` section, or ``None``;
    a missing key or a ``None`` value means ``"legacy"``.  The value is case-insensitive; anything else raises
    ``ValueError``."""
    sev = (cfg or {}).get("severity") if isinstance(cfg, Mapping) or cfg is None else None
    if cfg is not None and not isinstance(cfg, Mapping):
        raise ValueError(f"config must be a mapping, got {type(cfg).__name__}")
    if sev is None:
        return DEFAULT_SEVERITY_TARGET
    if not isinstance(sev, Mapping):
        raise ValueError(f"config section 'severity' must be a mapping, got {type(sev).__name__}")
    val = sev.get("target", DEFAULT_SEVERITY_TARGET)
    if val is None:
        return DEFAULT_SEVERITY_TARGET
    if not isinstance(val, str) or val.strip().lower() not in SEVERITY_TARGETS:
        raise ValueError(f"severity.target must be one of {list(SEVERITY_TARGETS)}, got {val!r}")
    return val.strip().lower()


def severity_target_from_config(cfg: Optional[Mapping[str, Any]], mixture: np.ndarray, transmission: np.ndarray,
                                legacy: Optional[np.ndarray] = None, **params: Any) -> np.ndarray:
    """The severity target that ``severity.target`` selects for one pair, as an ``H x W`` float32 map.

    ``legacy``: the stored absolute legacy oracle of the sample (``severity_abs``) is returned unchanged
    (as float32) when given; without it the legacy map is recomputed with
    ``oracle_severity(mixture, transmission, mode="absolute")``.  ``pair``: :func:`pair_severity_target` with
    ``params``."""
    mode = severity_target_mode(cfg)
    if mode == "pair":
        return pair_severity_target(mixture, transmission, **params)
    if params:
        raise ValueError(f"parameters {sorted(params)} apply to severity.target = 'pair' only")
    if legacy is not None:
        return np.asarray(legacy, dtype=np.float32)
    from .physics_synthesis import oracle_severity
    return oracle_severity(np.asarray(mixture, dtype=np.float32), np.asarray(transmission, dtype=np.float32),
                           mode="absolute")
