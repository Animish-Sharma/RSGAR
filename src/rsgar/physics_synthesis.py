r"""Physically-based reflection synthesis and dataset loading (Module A / Deliverable 1).

Image-formation model (all quantities in *linear* irradiance):

.. math::
    R_{ghost}(\mathbf{x}) &= R_0(\mathbf{x}) + \sum_i \rho_i(\theta)\,R_0(\mathbf{x}-\Delta\mathbf{x}_i(d,\theta)) \\
    I_{lin}(\mathbf{x}) &= T_0(\mathbf{x}) + W(\mathbf{x})\,(k_{\sigma_r(\mathbf{x})} * R_{ghost})(\mathbf{x})

followed by soft sensor saturation, optional Poisson–Gaussian sensor noise and
sRGB re-encoding.  The physical ingredients are

* **Fresnel reflectance** of an air/glass interface (refractive index ``n``) for
  unpolarised light, :math:`r(\theta) = \tfrac12 (r_s + r_p)`;
* **double-surface ghosting** – the back surface of a pane of thickness ``d``
  produces a replica displaced on the glass plane by
  :math:`s = 2 d \tan\theta_t \cos\theta` (with Snell's law
  :math:`\sin\theta = n \sin\theta_t`) and attenuated by
  :math:`\rho = (1 - r)^2 \exp(-2\alpha d / \cos\theta_t)`;
* **defocus** – the camera focuses on the transmission scene so the reflected
  virtual image is blurred by a spatially varying Gaussian or disk PSF;
* **spatially heterogeneous attenuation** :math:`W(\mathbf{x})` – uneven
  illumination, window vignetting and localised specular sources.

The oracle severity map is

.. math::
    \mathcal{S}_{GT}(\mathbf{x}) = \frac{G_\sigma * \|I(\mathbf{x}) - T_0(\mathbf{x})\|_2}
    {\max_{\mathbf{y}} (G_\sigma * \|I(\mathbf{y}) - T_0(\mathbf{y})\|_2) + \epsilon}

(``mode="relative"``, exactly as specified) and an *absolute* variant
:math:`\mathcal{S}^{abs}_{GT} = \min(1, G_\sigma * \|I - T_0\|_2 / \kappa)` with a
fixed physical constant :math:`\kappa`, which is required whenever severity
must be comparable *across* images (regime IoU, supervised calibration, clean
image false-positive analysis).

Opt-in extensions (plan step 5; the original model above is reproduced bit for bit
whenever they are left at their defaults — no extra random number is drawn):

* **independent white points** – each layer is multiplied in linear light by its own
  illuminant gain (``white_t``, ``white_r``) before mixing (Zhang et al. 2018 and Kee
  et al. 2024 mix in linear light under different illuminants);
* **sharp (in-focus) reflections** – a share of the reflections (default 28 %, the
  focused : defocused : ghosted = 2.34 : 5.13 : 1 statistic of Wen et al. 2019) is
  drawn with sub-pixel defocus and an unresolved ghost;
* **independent transmission defocus** – ``sigma_t`` blurs the transmission layer
  itself, so that "blurry" is not a synonym of "reflection";
* **reflection-free hard negatives** – ``negative_kind`` ∈ :data:`NEGATIVE_KINDS`
  (plain, bokeh, haze, glare, blur-matched, haze-matched), see
  :func:`synthesize_negative` for the definition of their target and severity;
* **synthesis families** – :data:`SYNTHESIS_FAMILIES` lists the ``factor=level``
  families that :func:`sample_params_extended` can pin or hold out.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy import ndimage as ndi

from .preprocessing import linear_to_srgb, srgb_to_linear, to_float
from .utils import EPS, gaussian, luminance

KODAK_URL = "https://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"
KAPPA_ABS = 0.30  # sRGB L2 contamination at which absolute severity saturates


# ==========================================================================
# Physical optics
# ==========================================================================
def fresnel_reflectance(theta_deg: float, n: float = 1.52) -> float:
    r"""Unpolarised Fresnel reflectance of an air→glass interface.

    .. math::
       r_s = \left|\frac{\cos\theta - n\cos\theta_t}{\cos\theta + n\cos\theta_t}\right|^2,\;
       r_p = \left|\frac{\cos\theta_t - n\cos\theta}{\cos\theta_t + n\cos\theta}\right|^2,\;
       r = \tfrac12(r_s + r_p)
    """
    th = np.deg2rad(theta_deg)
    tt = np.arcsin(np.sin(th) / n)
    ci, ct = np.cos(th), np.cos(tt)
    rs = ((ci - n * ct) / (ci + n * ct)) ** 2
    rp = ((ct - n * ci) / (ct + n * ci)) ** 2
    return float(0.5 * (rs + rp))


def ghost_geometry(d_mm: float, theta_deg: float, n: float = 1.52, px_per_mm: float = 1.6,
                   absorption_per_mm: float = 0.02, air_gap_mm: float = 0.0) -> Tuple[float, float]:
    r"""Ghost displacement (pixels) and relative attenuation for one slab.

    Lateral offset on the glass plane :math:`s = 2(d\tan\theta_t + g\tan\theta)\cos\theta`
    where ``g`` is an optional air gap (double-pane units).  Relative amplitude
    :math:`\rho = (1-r)^2 e^{-2\alpha d/\cos\theta_t}`.
    """
    th = np.deg2rad(theta_deg)
    tt = np.arcsin(np.sin(th) / n)
    s_mm = 2.0 * (d_mm * np.tan(tt) + air_gap_mm * np.tan(th)) * np.cos(th)
    r = fresnel_reflectance(theta_deg, n)
    rho = (1.0 - r) ** 2 * np.exp(-2.0 * absorption_per_mm * d_mm / np.cos(tt))
    return float(s_mm * px_per_mm), float(rho)


EXTENSION_FIELDS = ("white_t", "white_r", "sigma_t", "negative_kind", "negative_params")
_UNIT_WHITE = (1.0, 1.0, 1.0)


def _as_white(w) -> Tuple[float, float, float]:
    """White point as a tuple of three floats (it is a list after a JSON round trip)."""
    return tuple(float(v) for v in w)  # type: ignore[return-value]


@dataclass
class SynthesisParams:
    """All parameters needed to synthesise one contaminated image."""

    glass_type: str = "single"          # none | single | double
    thickness_mm: float = 6.0
    air_gap_mm: float = 12.0
    theta_deg: float = 30.0
    azimuth_deg: float = 0.0
    refractive_index: float = 1.52
    px_per_mm: float = 1.6
    absorption_per_mm: float = 0.02
    strength: float = 0.4               # eta: illumination ratio x Fresnel gain
    mask_type: str = "diffuse"          # diffuse | specular | sheet | mixed | uniform | none
    sigma_r_min: float = 1.5
    sigma_r_max: float = 4.0
    psf: str = "gaussian"               # gaussian | disk
    exposure: float = 1.0               # transmission exposure scale (low light < 1)
    noise_shot: float = 0.0             # Poisson-Gaussian a (variance per unit signal)
    noise_read: float = 0.0             # Poisson-Gaussian b (std)
    saturation_knee: float = 0.85
    gt_sigma: float = 2.0
    seed: int = 0
    scenario: Dict[str, str] = field(default_factory=dict)
    # ---- opt-in extensions (see ``EXTENSION_FIELDS``). The defaults reproduce the original model exactly and
    #      are left out of ``meta.json`` (``params_to_meta``), so legacy splits stay byte-identical.
    white_t: Tuple[float, float, float] = (1.0, 1.0, 1.0)   # linear-RGB white point (illuminant gain) of T
    white_r: Tuple[float, float, float] = (1.0, 1.0, 1.0)   # linear-RGB white point (illuminant gain) of R
    sigma_t: float = 0.0                # Gaussian defocus of the transmission layer itself (px); 0 = in focus
    negative_kind: str = ""             # "" = ordinary sample, else one of NEGATIVE_KINDS (reflection-free)
    negative_params: Dict[str, Any] = field(default_factory=dict)   # degradation parameters of a negative

    def is_extended(self) -> bool:
        """``True`` if any opt-in extension field differs from its default."""
        return (_as_white(self.white_t) != _UNIT_WHITE or _as_white(self.white_r) != _UNIT_WHITE
                or self.sigma_t > 0 or bool(self.negative_kind) or bool(self.negative_params))

    def ghosts(self) -> List[Tuple[float, float, float]]:
        """List of ``(dy, dx, rho)`` ghost replicas implied by the glass geometry."""
        if self.glass_type in ("none", "thin_none"):
            return []
        az = np.deg2rad(self.azimuth_deg)
        s1, rho1 = ghost_geometry(self.thickness_mm, self.theta_deg, self.refractive_index,
                                  self.px_per_mm, self.absorption_per_mm)
        out = [(s1 * np.sin(az), s1 * np.cos(az), rho1)]
        if self.glass_type == "double":
            s2, rho2 = ghost_geometry(self.thickness_mm, self.theta_deg, self.refractive_index,
                                      self.px_per_mm, self.absorption_per_mm, self.air_gap_mm)
            rho2 = rho2 * (1 - fresnel_reflectance(self.theta_deg, self.refractive_index)) ** 2
            out.append((s2 * np.sin(az), s2 * np.cos(az), rho2))
            out.append(((s1 + s2) * np.sin(az), (s1 + s2) * np.cos(az), rho1 * rho2))
        return out


# ==========================================================================
# Building blocks
# ==========================================================================
def shift_image(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Sub-pixel translation ``img(x - Δx)`` with reflect boundary."""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = img.shape[:2]
    return cv2.warpAffine(np.ascontiguousarray(img, np.float32), m, (w, h),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def apply_ghosting(r_lin: np.ndarray, ghosts: Sequence[Tuple[float, float, float]]) -> np.ndarray:
    r"""Double-surface ghosting :math:`R_0 + \sum_i \rho_i R_0(\mathbf{x}-\Delta\mathbf{x}_i)`."""
    out = r_lin.astype(np.float32).copy()
    for dy_, dx_, rho in ghosts:
        out += rho * shift_image(r_lin, dy_, dx_)
    return out


def disk_kernel(radius: float) -> np.ndarray:
    """Normalised (anti-aliased) pillbox PSF of the given radius."""
    r = max(radius, 0.5)
    n = int(np.ceil(r)) + 1
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    k = np.clip(r + 0.5 - np.sqrt(xx ** 2 + yy ** 2), 0, 1)
    return (k / k.sum()).astype(np.float32)


def smooth_random_field(shape: Tuple[int, int], rng: np.random.Generator, scale: float) -> np.ndarray:
    """Band-limited random field in ``[0,1]`` with correlation length ``scale``."""
    h, w = shape
    small = rng.standard_normal((max(2, int(h / scale)) + 2, max(2, int(w / scale)) + 2)).astype(np.float32)
    f = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    f = gaussian(f, scale / 4.0)
    f = (f - f.min()) / (f.max() - f.min() + EPS)
    return f.astype(np.float32)


def spatially_varying_blur(img: np.ndarray, sigma_map: np.ndarray, psf: str = "gaussian",
                           levels: int = 6) -> np.ndarray:
    r"""Approximate :math:`(k_{\sigma(\mathbf{x})} * I)(\mathbf{x})` by per-pixel linear
    interpolation between a stack of uniformly blurred images."""
    smin, smax = float(sigma_map.min()), float(sigma_map.max())
    if smax - smin < 1e-3:
        sig = np.array([smin])
    else:
        sig = np.linspace(smin, smax, levels)
    stack = []
    for s in sig:
        if psf == "disk":
            k = disk_kernel(1.6 * s)  # disk radius matched to Gaussian std
            stack.append(cv2.filter2D(np.ascontiguousarray(img, np.float32), -1, k,
                                      borderType=cv2.BORDER_REFLECT))
        else:
            stack.append(gaussian(img, float(s)))
    if len(sig) == 1:
        return stack[0]
    pos = (sigma_map - smin) / (smax - smin) * (len(sig) - 1)
    i0 = np.clip(np.floor(pos).astype(int), 0, len(sig) - 2)
    t = (pos - i0).astype(np.float32)
    stack = np.stack(stack, 0)
    yy, xx = np.indices(sigma_map.shape)
    a = stack[i0, yy, xx]
    b = stack[i0 + 1, yy, xx]
    if img.ndim == 3:
        t = t[..., None]
    return (1 - t) * a + t * b


def attenuation_mask(shape: Tuple[int, int], rng: np.random.Generator, kind: str) -> np.ndarray:
    r"""Spatially heterogeneous Fresnel attenuation mask :math:`W(\mathbf{x}) \in [0,1]`.

    * ``diffuse`` – a few broad Gaussian illumination blobs × window vignette
    * ``sheet``   – a large planar luminance sheet with a soft window edge
    * ``specular``– small, intense localised highlights (lamps, sun glints)
    * ``mixed``   – union of the above
    * ``uniform`` – constant (used for sanity checks)
    """
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "none":
        return np.zeros(shape, np.float32)
    if kind == "uniform":
        return np.ones(shape, np.float32)

    def blobs(n, s_lo, s_hi):
        m = np.zeros(shape, np.float32)
        for _ in range(n):
            cy, cx = rng.uniform(-0.1, 1.1) * h, rng.uniform(-0.1, 1.1) * w
            sy, sx = rng.uniform(s_lo, s_hi) * h, rng.uniform(s_lo, s_hi) * w
            amp = rng.uniform(0.5, 1.0)
            m = np.maximum(m, amp * np.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2)))
        return m

    def window_edge():
        # soft half-plane: the reflection only appears on part of the frame
        ang = rng.uniform(0, 2 * np.pi)
        off = rng.uniform(-0.25, 0.25)
        proj = ((xx / w - 0.5) * np.cos(ang) + (yy / h - 0.5) * np.sin(ang)) - off
        return 1.0 / (1.0 + np.exp(-proj / rng.uniform(0.04, 0.12)))

    if kind == "diffuse":
        m = blobs(rng.integers(1, 4), 0.18, 0.45) * (0.4 + 0.6 * window_edge())
    elif kind == "sheet":
        g = smooth_random_field(shape, rng, scale=max(h, w) / 2.0)
        m = window_edge() * (0.6 + 0.4 * g)
    elif kind == "specular":
        m = blobs(rng.integers(2, 6), 0.04, 0.12)
    elif kind == "mixed":
        m = np.maximum(blobs(rng.integers(1, 3), 0.2, 0.45) * window_edge(),
                       blobs(rng.integers(1, 4), 0.04, 0.1))
    else:
        raise ValueError(f"unknown mask type {kind}")
    m = m / (m.max() + EPS)
    return np.clip(m, 0, 1).astype(np.float32)


def soft_saturation(x: np.ndarray, knee: float = 0.85) -> np.ndarray:
    r"""Smooth sensor clipping: identity below ``knee``, ``tanh`` roll-off above."""
    y = x.copy()
    over = x > knee
    y[over] = knee + (1 - knee) * np.tanh((x[over] - knee) / (1 - knee))
    return np.clip(y, 0, 1)


def oracle_severity(mixture_srgb: np.ndarray, trans_srgb: np.ndarray, sigma: float = 2.0,
                    mode: str = "relative", kappa: float = KAPPA_ABS) -> np.ndarray:
    r"""Oracle ground-truth severity map (see module docstring)."""
    e = np.sqrt(np.sum((mixture_srgb.astype(np.float32) - trans_srgb.astype(np.float32)) ** 2, axis=-1))
    e = gaussian(e, sigma)
    if mode == "relative":
        return (e / (e.max() + 1e-6)).astype(np.float32)
    if mode == "absolute":
        return np.clip(e / kappa, 0, 1).astype(np.float32)
    raise ValueError(mode)


def synthesize(t0_srgb: np.ndarray, r0_srgb: np.ndarray, params: SynthesisParams,
               rng: Optional[np.random.Generator] = None) -> Dict[str, np.ndarray]:
    """Synthesise one physically based reflection-contaminated image.

    Returns a dict with ``mixture`` (sRGB), ``transmission`` (sRGB ground truth,
    after exposure scaling), ``reflection_lin`` (the additive linear layer),
    ``W``, ``sigma_r``, ``severity_rel`` and ``severity_abs``.

    With the opt-in fields of :class:`SynthesisParams` the layers get their own white
    points, the transmission its own defocus (the ground truth is the transmission
    layer as the camera records it, i.e. after exposure, white point and defocus), and
    ``negative_kind`` delegates to :func:`synthesize_negative`.
    """
    rng = rng or np.random.default_rng(params.seed)
    if params.negative_kind:            # opt-in: reflection-free hard negative (``r0_srgb`` is not used)
        return synthesize_negative(t0_srgb, params, rng)
    t0 = to_float(t0_srgb)
    r0 = to_float(r0_srgb)
    shape = t0.shape[:2]
    t_lin = srgb_to_linear(t0) * params.exposure
    r_lin = srgb_to_linear(r0)
    if params.is_extended():            # opt-in: per-layer white points / transmission defocus (never by default)
        t_lin = _transmission_layer_extensions(t_lin, params)
        if _as_white(params.white_r) != _UNIT_WHITE:
            r_lin = r_lin * np.asarray(_as_white(params.white_r), np.float32)

    r_ghost = apply_ghosting(r_lin, params.ghosts())
    sig_field = smooth_random_field(shape, rng, scale=max(shape) / 2.5)
    sigma_map = params.sigma_r_min + (params.sigma_r_max - params.sigma_r_min) * sig_field
    r_blur = spatially_varying_blur(r_ghost, sigma_map, params.psf)

    fresnel_gain = fresnel_reflectance(params.theta_deg, params.refractive_index) / \
        fresnel_reflectance(0.0, params.refractive_index)
    w = np.clip(params.strength * fresnel_gain * attenuation_mask(shape, rng, params.mask_type), 0, 1)
    refl = w[..., None] * r_blur
    i_lin = t_lin + refl
    # noise-free composite: the oracle measures *reflection* energy, not sensor noise
    i_clean = linear_to_srgb(soft_saturation(np.clip(i_lin, 0, None), params.saturation_knee))
    if params.noise_shot > 0 or params.noise_read > 0:
        var = params.noise_shot * np.clip(i_lin, 0, None) + params.noise_read ** 2
        i_lin = i_lin + rng.standard_normal(i_lin.shape).astype(np.float32) * np.sqrt(var)
    i_lin = soft_saturation(np.clip(i_lin, 0, None), params.saturation_knee)
    t_lin_clip = soft_saturation(t_lin, params.saturation_knee)

    mix = linear_to_srgb(i_lin)
    trans = linear_to_srgb(t_lin_clip)
    return {
        "mixture": mix,
        "transmission": trans,
        "reflection_lin": refl.astype(np.float32),
        "W": w.astype(np.float32),
        "sigma_r": sigma_map.astype(np.float32),
        "severity_rel": oracle_severity(i_clean, trans, params.gt_sigma, "relative"),
        "severity_abs": oracle_severity(i_clean, trans, params.gt_sigma, "absolute"),
    }


# ==========================================================================
# Scenario-driven parameter sampling (RQ4 factors)
# ==========================================================================
SCENARIO_FACTORS = {
    "glass": ["single", "double"],
    "lighting": ["daylight", "lowlight"],
    "reflection": ["specular", "diffuse"],
    "texture": ["textured", "smooth"],
}


def sample_params(rng: np.random.Generator, glass: Optional[str] = None,
                  lighting: Optional[str] = None, reflection: Optional[str] = None,
                  seed: int = 0) -> SynthesisParams:
    """Sample physically plausible parameters, optionally pinning RQ4 factors."""
    glass = glass or rng.choice(["single", "single", "double"])
    lighting = lighting or rng.choice(["daylight", "daylight", "lowlight"])
    reflection = reflection or rng.choice(["specular", "diffuse", "diffuse", "mixed"])
    p = SynthesisParams(seed=seed)
    p.glass_type = str(glass)
    p.thickness_mm = float(rng.uniform(2.0, 10.0)) if glass == "single" else float(rng.uniform(3.0, 6.0))
    p.air_gap_mm = float(rng.uniform(10.0, 16.0))
    p.theta_deg = float(rng.uniform(5.0, 50.0))
    p.azimuth_deg = float(rng.uniform(0, 360))
    if lighting == "daylight":
        p.strength = float(rng.uniform(0.25, 0.65))
        p.exposure = 1.0
    else:  # dim transmission scene, relatively bright reflected interior, sensor noise
        p.strength = float(rng.uniform(0.3, 0.6))
        p.exposure = float(rng.uniform(0.4, 0.7))
        p.noise_shot = float(rng.uniform(2e-4, 1e-3))
        p.noise_read = float(rng.uniform(1e-3, 3e-3))
    if reflection == "specular":
        p.mask_type = "specular"
        p.sigma_r_min, p.sigma_r_max = float(rng.uniform(0.8, 1.5)), float(rng.uniform(1.5, 3.0))
        p.strength = min(1.0, p.strength * 1.3)
    elif reflection == "diffuse":
        p.mask_type = str(rng.choice(["diffuse", "sheet"]))
        p.sigma_r_min, p.sigma_r_max = float(rng.uniform(2.0, 3.5)), float(rng.uniform(3.5, 7.0))
    else:
        p.mask_type = "mixed"
        p.sigma_r_min, p.sigma_r_max = float(rng.uniform(1.0, 2.5)), float(rng.uniform(2.5, 5.0))
    p.psf = str(rng.choice(["gaussian", "disk"]))
    p.scenario = {"glass": str(glass), "lighting": str(lighting), "reflection": str(reflection)}
    return p


# ==========================================================================
# Opt-in extensions: white points, sharp reflections, hard negatives, families
# ==========================================================================
# Nothing in this section runs for default ``SynthesisParams`` / ``sample_params``: the original generator and
# its random stream are untouched, so the legacy splits are reproduced byte for byte.
NEGATIVE_KINDS = ("clean", "bokeh", "haze", "glare", "blur_matched", "haze_matched")
HARD_NEGATIVE_KINDS = NEGATIVE_KINDS[1:]            # everything except the plain reflection-free image
DEFAULT_NEGATIVE_WEIGHTS = {"clean": 0.20, "bokeh": 0.20, "haze": 0.15, "glare": 0.15,
                            "blur_matched": 0.15, "haze_matched": 0.15}
DEFAULT_NEGATIVE_SHARE = (0.25, 0.35)               # share of reflection-free images in an extended split
DEFAULT_SHARP_SHARE = 0.28                          # focused / (focused + defocused + ghosted) = 2.34 / 8.47 (Wen 2019)
DEFAULT_TRANSMISSION_BLUR_PROB = 0.15               # samples whose transmission layer is itself defocused

# Synthesis families ``factor=level`` that ``sample_params_extended`` can pin (``pin=``) or hold out (``exclude=``).
SYNTHESIS_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "glass": ("single", "double"),                  # pane type (number and geometry of ghost replicas)
    "lighting": ("daylight", "lowlight"),           # exposure of the transmission scene and sensor noise
    "reflection": ("specular", "diffuse", "mixed"),  # illumination structure: mask type and defocus range
    "mask": ("specular", "diffuse", "sheet", "mixed"),  # attenuation mask W(x); 'diffuse' reflections use diffuse|sheet
    "psf": ("gaussian", "disk"),                    # defocus kernel of the reflection
    "focus": ("sharp", "defocused"),                # in-focus reflection with unresolved ghost vs. the legacy defocus
    "negative": NEGATIVE_KINDS,                     # kind of reflection-free image
}
_MASKS_OF_REFLECTION = {"specular": ("specular",), "diffuse": ("diffuse", "sheet"), "mixed": ("mixed",)}
_POSITIVE_ONLY_FACTORS = ("glass", "reflection", "mask", "psf", "focus")
_XYZ_TO_RGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                        [-0.9692660, 1.8760108, 0.0415560],
                        [0.0556434, -0.2040259, 1.0572252]])


def _planck_rgb(cct: float) -> np.ndarray:
    """Linear-sRGB tristimulus (Y = 1) of a black body, Planckian locus after Kim et al. (valid 1667–25000 K)."""
    t = float(np.clip(cct, 1667.0, 25000.0))
    if t <= 4000.0:
        x = -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390
    if t <= 2222.0:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif t <= 4000.0:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    return _XYZ_TO_RGB @ np.array([x / y, 1.0, (1.0 - x - y) / y])


def illuminant_gains(cct: float) -> Tuple[float, float, float]:
    """Linear-RGB white point of a black-body illuminant of colour temperature ``cct`` (kelvin).

    The gains are those a neutral surface shows to a camera white-balanced for 6504 K, scaled to unit Rec.709
    luminance (so a white point changes the colour of a layer, not its brightness); 6504 K gives ``(1, 1, 1)``.
    """
    g = np.clip(_planck_rgb(cct) / _planck_rgb(6504.0), 1e-3, None)
    g = g / (0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2])
    return float(g[0]), float(g[1]), float(g[2])


def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _transmission_layer_extensions(t_lin: np.ndarray, params: SynthesisParams) -> np.ndarray:
    """White point and own defocus of the transmission layer (identity for default parameters)."""
    if _as_white(params.white_t) != _UNIT_WHITE:
        t_lin = t_lin * np.asarray(_as_white(params.white_t), np.float32)
    if params.sigma_t > 0:
        t_lin = gaussian(t_lin, float(params.sigma_t))
    return t_lin


def _region_mask(shape: Tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Soft mask in ``[0,1]`` of the out-of-focus part of a scene (1 = fully defocused background)."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = rng.uniform()
    if u < 0.35:        # receding ground plane / wall: defocus grows across a soft half-plane
        ang, off = rng.uniform(0, 2 * np.pi), rng.uniform(-0.2, 0.2)
        d = ((xx / w - 0.5) * np.cos(ang) + (yy / h - 0.5) * np.sin(ang)) - off
        m = 1.0 / (1.0 + np.exp(-d / rng.uniform(0.05, 0.25)))
    elif u < 0.80:      # in-focus subject (soft ellipse) in front of a defocused background
        cy, cx = rng.uniform(0.3, 0.8) * h, rng.uniform(0.25, 0.75) * w
        ry, rx = rng.uniform(0.2, 0.45) * h, rng.uniform(0.15, 0.4) * w
        d = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
        m = 1.0 / (1.0 + np.exp(-(d - 1.0) / rng.uniform(0.05, 0.2)))
    else:               # irregular depth layout
        f = smooth_random_field(shape, rng, scale=max(shape) / 3.0)
        m = 1.0 / (1.0 + np.exp(-(f - 0.5) / rng.uniform(0.05, 0.15)))
    return np.clip(m, 0, 1).astype(np.float32)


def synthesize_negative(t0_srgb: np.ndarray, params: SynthesisParams,
                        rng: Optional[np.random.Generator] = None) -> Dict[str, np.ndarray]:
    r"""Synthesise one reflection-free *hard negative* from the transmission scene alone.

    ``params.negative_kind`` selects the image (all operations in linear light, :math:`T` is the scene after
    exposure, white point and optional own defocus ``sigma_t``):

    * ``clean`` – :math:`I = T`;
    * ``bokeh`` – shallow depth of field: :math:`T` is blurred by a disk PSF whose radius follows a soft
      focus mask (in-focus subject / receding plane), plus optional out-of-focus point lights (bokeh discs);
    * ``haze`` – atmospheric scattering :math:`I = T\,t + A\,(1 - t)`, :math:`t = e^{-\beta d(\mathbf{x})}`
      with a smooth depth field :math:`d` (far at the top of the frame) and airlight :math:`A`;
    * ``glare`` – veiling glare of a light source in or just outside the frame: an additive halo (Gaussian
      core plus a slowly decaying tail) and a uniform stray-light veil;
    * ``blur_matched`` – the *same* defocus kernels (``sigma_r_min``/``sigma_r_max``, ``psf``) and the same
      attenuation mask family (``mask_type``) that a reflection would get, applied to the transmission
      itself: :math:`I = (1 - w)\,T + w\,(k_{\sigma_r(\mathbf{x})} * T)`;
    * ``haze_matched`` – the same additive weight :math:`w = \eta\,F(\theta)\,W(\mathbf{x})` as a reflection,
      but the added light is the low-pass transmission itself (a structure-free veil with no second scene):
      :math:`I = T + g\,w\,(G_{\sigma} * T)`.

    **Target and severity.** None of these images contains light reflected by a glass pane, so the oracle
    severity is identically zero and ``reflection_lin`` / ``W`` are zero. The stored ``transmission`` is the
    *noise-free rendering of the same image*, i.e. the degraded image itself, also for haze and glare: those
    are not reflections, a reflection remover is not asked to dehaze or deglare, and the correct output for a
    reflection-free input is the input ("do no harm"). Defining the target as the haze-free scene instead
    would make :math:`\|I - T\|` (and with it every pair-based severity) non-zero on an image without any
    reflection. ``mixture`` differs from ``transmission`` by sensor noise only (low-light scenario), exactly
    as for the positives, whose noise is not part of the target either. ``degradation`` (extra output, stored
    as ``degradation.png``) is the per-pixel strength in ``[0,1]`` of the blur / haze / glare, so that
    false-positive severity can be reported inside and outside the degraded region.
    """
    kind = params.negative_kind
    if kind not in NEGATIVE_KINDS:
        raise ValueError(f"unknown negative kind {kind!r}; expected one of {NEGATIVE_KINDS}")
    rng = rng or np.random.default_rng(params.seed)
    q = params.negative_params
    t0 = to_float(t0_srgb)
    shape = t0.shape[:2]
    h, w = shape
    t_lin = _transmission_layer_extensions(srgb_to_linear(t0) * params.exposure, params)
    sigma_map = np.zeros(shape, np.float32)
    degradation = np.zeros(shape, np.float32)

    if kind == "clean":
        i_lin = t_lin
    elif kind == "bokeh":
        m = _region_mask(shape, rng)
        sig_max = float(q.get("sigma_max", 4.0))
        sigma_map = (sig_max * m).astype(np.float32)
        i_lin = spatially_varying_blur(t_lin, sigma_map, "disk")
        n_lights = int(q.get("n_lights", 0))
        if n_lights > 0:
            lights = np.zeros(t_lin.shape, np.float32)
            for _ in range(n_lights):
                y, x = int(rng.integers(h)), int(rng.integers(w))
                col = np.asarray(illuminant_gains(_log_uniform(rng, 2500.0, 9000.0)), np.float32)
                lights[y, x] += rng.uniform(0.3, 1.0) * float(q.get("light_gain", 1.0)) * m[y, x] * col
            k = disk_kernel(1.6 * sig_max)
            i_lin = i_lin + cv2.filter2D(lights, -1, k / k.max(), borderType=cv2.BORDER_REFLECT)
        degradation = m
    elif kind == "haze":
        far = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]        # far at the top, near at the bottom
        a = float(rng.uniform(0.3, 0.8))
        depth = a * far + (1.0 - a) * smooth_random_field(shape, rng, scale=max(shape) / 2.0)
        d0 = float(q.get("depth_floor", 0.3))
        t_atm = np.exp(-float(q.get("beta", 1.0)) * (d0 + (1.0 - d0) * depth)).astype(np.float32)
        air = np.asarray(q.get("airlight", (0.8, 0.8, 0.8)), np.float32)
        i_lin = t_lin * t_atm[..., None] + air * (1.0 - t_atm[..., None])
        degradation = 1.0 - t_atm
    elif kind == "glare":
        cy, cx = q.get("source_yx", (0.2, 0.5))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt((yy - float(cy) * h) ** 2 + (xx - float(cx) * w) ** 2) / max(h, w)
        halo = np.exp(-0.5 * (r / float(q.get("core", 0.04))) ** 2) \
            + float(q.get("tail", 0.2)) / (1.0 + (r / float(q.get("tail_scale", 0.2))) ** 2) ** 1.5
        g = (float(q.get("gain", 1.0)) * halo + float(q.get("veil", 0.0))).astype(np.float32)
        i_lin = t_lin + g[..., None] * np.asarray(q.get("colour", _UNIT_WHITE), np.float32)
        degradation = np.clip(g, 0, 1)
    elif kind == "blur_matched":
        sig_field = smooth_random_field(shape, rng, scale=max(shape) / 2.5)
        sigma_map = params.sigma_r_min + (params.sigma_r_max - params.sigma_r_min) * sig_field
        t_blur = spatially_varying_blur(t_lin, sigma_map, params.psf)
        wgt = np.clip(float(q.get("blend", 1.0)) * attenuation_mask(shape, rng, params.mask_type), 0, 1)
        i_lin = (1.0 - wgt[..., None]) * t_lin + wgt[..., None] * t_blur
        degradation = wgt
    else:  # haze_matched
        fresnel_gain = fresnel_reflectance(params.theta_deg, params.refractive_index) / \
            fresnel_reflectance(0.0, params.refractive_index)
        wgt = np.clip(params.strength * fresnel_gain * attenuation_mask(shape, rng, params.mask_type), 0, 1)
        i_lin = t_lin + float(q.get("veil_gain", 1.0)) * wgt[..., None] * gaussian(t_lin, max(shape) / 8.0)
        degradation = wgt

    i_lin = np.clip(i_lin, 0, None).astype(np.float32)
    target = linear_to_srgb(soft_saturation(i_lin, params.saturation_knee))
    if params.noise_shot > 0 or params.noise_read > 0:
        var = params.noise_shot * i_lin + params.noise_read ** 2
        noisy = i_lin + rng.standard_normal(i_lin.shape).astype(np.float32) * np.sqrt(var)
        mix = linear_to_srgb(soft_saturation(np.clip(noisy, 0, None), params.saturation_knee))
    else:
        mix = target.copy()
    return {
        "mixture": mix,
        "transmission": target,
        "reflection_lin": np.zeros(t_lin.shape, np.float32),
        "W": np.zeros(shape, np.float32),
        "sigma_r": np.asarray(sigma_map, np.float32),
        "severity_rel": oracle_severity(target, target, params.gt_sigma, "relative"),
        "severity_abs": oracle_severity(target, target, params.gt_sigma, "absolute"),
        "degradation": np.clip(degradation, 0, 1).astype(np.float32),
    }


def parse_family(spec: Union[None, str, Sequence[str]]) -> Optional[Tuple[str, str]]:
    """Validate a synthesis family given as ``"factor=level"`` or ``(factor, level)`` (``None`` passes through)."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, str):
        factor, sep, level = spec.partition("=")
        factor, level = factor.strip(), level.strip()
    else:
        factor, level = spec
        sep = "="
    if not sep or factor not in SYNTHESIS_FAMILIES or level not in SYNTHESIS_FAMILIES[factor]:
        known = "; ".join(f"{f}={'|'.join(lv)}" for f, lv in SYNTHESIS_FAMILIES.items())
        raise ValueError(f"unknown synthesis family {spec!r}; expected factor=level with {known}")
    return factor, level


def in_family(scenario: Dict[str, str], family: Union[str, Sequence[str]]) -> bool:
    """Whether a sample's ``scenario`` labels (as written by :func:`sample_params_extended`) belong to a family."""
    factor, level = parse_family(family)
    return scenario.get(factor) == level


def _levels(factor: str, weights: Dict[str, float], pin, exclude) -> Dict[str, float]:
    """Sampling weights of one factor after pinning / holding out a family (zero weights dropped)."""
    out = {k: float(v) for k, v in weights.items() if v > 0}
    if pin and pin[0] == factor:
        out = {k: v for k, v in out.items() if k == pin[1]}
    if exclude and exclude[0] == factor:
        out.pop(exclude[1], None)
    if not out:
        raise ValueError(f"no level of synthesis factor '{factor}' is left (pin={pin}, exclude={exclude})")
    return out


def _choose(rng: np.random.Generator, weights: Dict[str, float]) -> str:
    names = list(weights)
    if len(names) == 1:
        return names[0]
    p = np.array([weights[n] for n in names], np.float64)
    return names[int(rng.choice(len(names), p=p / p.sum()))]


def resolve_negative_share(share: Union[float, Sequence[float]], seed: int = 0) -> float:
    """Share of reflection-free images of one split: a number, or a ``(low, high)`` range.

    A range is resolved to one value, drawn uniformly from a dedicated generator
    ``default_rng([seed, 0x4E4547])`` – never from the split's sample stream.
    """
    lo, hi = (float(share), float(share)) if np.isscalar(share) else (float(share[0]), float(share[-1]))
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"negative share must satisfy 0 <= low <= high <= 1, got {share!r}")
    if lo == hi:
        return lo
    return float(np.random.default_rng([int(seed), 0x4E4547]).uniform(lo, hi))


def _sample_negative_params(rng: np.random.Generator, kind: str) -> Dict[str, Any]:
    if kind == "bokeh":
        return {"sigma_max": float(rng.uniform(2.5, 7.0)), "n_lights": int(rng.integers(0, 13)),
                "light_gain": float(rng.uniform(0.5, 2.0))}
    if kind == "haze":
        level = float(rng.uniform(0.6, 0.95))
        tint = illuminant_gains(_log_uniform(rng, 5000.0, 10000.0))
        return {"beta": float(rng.uniform(0.5, 2.2)), "depth_floor": float(rng.uniform(0.15, 0.6)),
                "airlight": [level * c for c in tint]}
    if kind == "glare":
        return {"source_yx": [float(rng.uniform(-0.15, 1.15)), float(rng.uniform(-0.15, 1.15))],
                "gain": float(rng.uniform(0.6, 2.5)), "core": float(rng.uniform(0.02, 0.07)),
                "tail": float(rng.uniform(0.1, 0.4)), "tail_scale": float(rng.uniform(0.12, 0.35)),
                "veil": float(rng.uniform(0.0, 0.04)),
                "colour": list(illuminant_gains(_log_uniform(rng, 2800.0, 7500.0)))}
    if kind == "blur_matched":
        return {"blend": float(rng.uniform(0.6, 1.0))}
    if kind == "haze_matched":
        return {"veil_gain": float(rng.uniform(0.8, 2.0))}
    return {}


def sample_params_extended(rng: np.random.Generator, seed: int = 0, *,
                           negative_share: float = 0.30,
                           negative_weights: Optional[Dict[str, float]] = None,
                           negative_kind: Optional[str] = None,
                           sharp_share: float = DEFAULT_SHARP_SHARE,
                           independent_white_points: bool = True,
                           transmission_blur_prob: float = DEFAULT_TRANSMISSION_BLUR_PROB,
                           pin: Union[None, str, Sequence[str]] = None,
                           exclude: Union[None, str, Sequence[str]] = None) -> SynthesisParams:
    """Sample parameters of the *extended* generator (opt-in; :func:`sample_params` is the legacy sampler).

    On top of the legacy scenario draw (glass × lighting × reflection type, same distributions):

    * with probability ``negative_share`` the sample is a reflection-free negative whose kind follows
      ``negative_weights`` (default :data:`DEFAULT_NEGATIVE_WEIGHTS`); ``negative_kind`` forces a kind;
    * a positive is *sharp* with probability ``sharp_share``: defocus std ≤ 0.7 px and a camera distance
      (``px_per_mm``) at which the largest ghost offset is below one pixel, i.e. a focused, visually single
      reflection (``blur_matched`` negatives always use the defocused kernels);
    * ``independent_white_points`` draws the white point of the transmission (4800–8500 K, the residual of
      the camera's white balance) and of the reflection (2700–11000 K) independently, see
      :func:`illuminant_gains`;
    * with probability ``transmission_blur_prob`` the transmission layer is itself defocused
      (``sigma_t`` ∈ [0.6, 2] px).

    ``exclude="factor=level"`` holds a synthesis family out (the level is removed from the choice list, so it
    never occurs; holding out ``focus=defocused`` also drops the blur-matched negatives, which reuse those
    kernels); ``pin="factor=level"`` generates only that family. Pinning a reflection-side factor
    (glass, reflection, mask, psf, focus) yields positives only; pinning ``negative=<kind>`` yields only that
    negative. The families are listed in :data:`SYNTHESIS_FAMILIES`; every sample records its membership of
    all factors in ``params.scenario`` (``"n/a"`` where a factor does not apply to a negative).
    """
    pin, exclude = parse_family(pin), parse_family(exclude)
    if pin and pin == exclude:
        raise ValueError(f"family {pin} is both pinned and held out")
    glass = _choose(rng, _levels("glass", {"single": 2, "double": 1}, pin, exclude))
    lighting = _choose(rng, _levels("lighting", {"daylight": 2, "lowlight": 1}, pin, exclude))
    masks = _levels("mask", dict.fromkeys(SYNTHESIS_FAMILIES["mask"], 1.0), pin, exclude)
    refl_w = {r: v for r, v in _levels("reflection", {"specular": 1, "diffuse": 2, "mixed": 1}, pin, exclude).items()
              if any(m in masks for m in _MASKS_OF_REFLECTION[r])}
    if not refl_w:
        raise ValueError(f"no reflection type is left (pin={pin}, exclude={exclude})")
    reflection = _choose(rng, refl_w)
    p = sample_params(rng, glass=glass, lighting=lighting, reflection=reflection, seed=seed)
    allowed_masks = [m for m in _MASKS_OF_REFLECTION[reflection] if m in masks]
    if p.mask_type not in allowed_masks:
        p.mask_type = allowed_masks[0]
    psfs = _levels("psf", {"gaussian": 1, "disk": 1}, pin, exclude)
    if p.psf not in psfs:
        p.psf = next(iter(psfs))

    # ---- reflection-free negative?
    kind = ""
    if negative_kind is not None:
        if negative_kind not in NEGATIVE_KINDS:
            raise ValueError(f"unknown negative kind {negative_kind!r}; expected one of {NEGATIVE_KINDS}")
        kind = negative_kind
    elif pin and pin[0] == "negative":
        kind = pin[1]
    elif pin and pin[0] in _POSITIVE_ONLY_FACTORS:
        kind = ""
    elif negative_share > 0 and rng.uniform() < negative_share:
        weights = dict(negative_weights or DEFAULT_NEGATIVE_WEIGHTS)
        if exclude == ("focus", "defocused"):   # a blur-matched negative *is* the defocused kernel family
            weights.pop("blur_matched", None)
        kind = _choose(rng, _levels("negative", weights, None, exclude))

    # ---- focus of the reflection (positives; a blur-matched negative copies the defocused kernels)
    focus = "n/a"
    if kind == "blur_matched":
        focus = "defocused"
    elif not kind:
        focus = _choose(rng, _levels("focus", {"sharp": sharp_share, "defocused": 1.0 - sharp_share}, pin, exclude))
    if focus == "sharp":
        p.sigma_r_min, p.sigma_r_max = float(rng.uniform(0.0, 0.3)), float(rng.uniform(0.3, 0.7))
        reach_mm = max(float(np.hypot(dy, dx)) for dy, dx, _ in replace(p, px_per_mm=1.0).ghosts())
        p.px_per_mm = float(rng.uniform(0.1, 0.9)) / max(reach_mm, 1e-6)    # largest ghost offset < 1 px

    # ---- white points (drawn independently per layer) and own defocus of the transmission
    if independent_white_points:
        p.white_t = illuminant_gains(_log_uniform(rng, 4800.0, 8500.0))
        if not kind:
            p.white_r = illuminant_gains(_log_uniform(rng, 2700.0, 11000.0))
    if transmission_blur_prob > 0 and rng.uniform() < transmission_blur_prob:
        p.sigma_t = float(rng.uniform(0.6, 2.0))

    if kind:
        p.negative_kind = kind
        p.glass_type = "none"
        p.negative_params = _sample_negative_params(rng, kind)
    uses_mask = not kind or kind in ("blur_matched", "haze_matched")
    uses_psf = not kind or kind == "blur_matched"
    p.scenario = {"glass": "none" if kind else glass, "lighting": lighting,
                  "reflection": reflection if uses_mask else "n/a", "mask": p.mask_type if uses_mask else "n/a",
                  "psf": p.psf if uses_psf else "n/a", "focus": focus, "negative": kind or "none"}
    return p


# ==========================================================================
# Source image bank (transmission / reflection scenes)
# ==========================================================================
def dead_leaves(shape: Tuple[int, int], rng: np.random.Generator, n: int = 2500,
                r_min: float = 2.0, r_max: float = 90.0, alpha: float = 3.0) -> np.ndarray:
    r"""Dead-leaves image model (Matheron; Lee, Mumford & Huang 2001).

    Occluding discs with radius density :math:`p(r) \propto r^{-\alpha}` reproduce
    the scale invariance and sharp occlusion edges of natural images.
    """
    h, w = shape
    img = np.zeros((h, w, 3), np.float32)
    filled = np.zeros((h, w), bool)
    u = rng.uniform(size=n)
    # inverse-CDF sampling of r^-alpha on [r_min, r_max]
    a1 = 1 - alpha
    radii = (r_min ** a1 + u * (r_max ** a1 - r_min ** a1)) ** (1 / a1)
    base_hue = rng.uniform(0, 1)
    yy, xx = np.mgrid[0:h, 0:w]
    for r in radii:
        if filled.all():
            break
        cy, cx = rng.uniform(-r, h + r), rng.uniform(-r, w + r)
        y0, y1 = int(max(0, cy - r)), int(min(h, cy + r + 1))
        x0, x1 = int(max(0, cx - r)), int(min(w, cx + r + 1))
        if y0 >= y1 or x0 >= x1:
            continue
        sub = ((yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2) <= r * r
        sub &= ~filled[y0:y1, x0:x1]
        if not sub.any():
            continue
        hsv = np.array([(base_hue + rng.normal(0, 0.15)) % 1.0, rng.uniform(0.1, 0.8),
                        rng.uniform(0.1, 0.95)], np.float32)
        rgb = cv2.cvtColor(hsv[None, None, :] * np.array([360, 1, 1], np.float32),
                           cv2.COLOR_HSV2RGB)[0, 0]
        img[y0:y1, x0:x1][sub] = rgb
        filled[y0:y1, x0:x1] |= sub
    img[~filled] = img[filled].mean(0) if filled.any() else 0.5
    return np.clip(gaussian(img, 0.6), 0, 1)


def smooth_scene(shape: Tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Naturally smooth transmission scene: sky gradient / painted wall + soft shapes."""
    h, w = shape
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    top = np.array([rng.uniform(0.3, 0.6), rng.uniform(0.5, 0.75), rng.uniform(0.75, 0.98)], np.float32)
    if rng.uniform() < 0.4:  # painted wall instead of sky
        top = rng.uniform(0.35, 0.9, 3).astype(np.float32)
    bot = np.clip(top * rng.uniform(0.75, 1.1) + rng.normal(0, 0.05, 3), 0, 1).astype(np.float32)
    img = (1 - yy) * top + yy * bot
    img = img * np.ones((1, w, 1), np.float32)
    shade = smooth_random_field(shape, rng, scale=max(h, w) / 1.5)
    img = img * (0.9 + 0.2 * shade[..., None])
    for _ in range(rng.integers(0, 3)):  # soft distant silhouettes
        cy, cx = rng.uniform(0.5, 1.2) * h, rng.uniform(0, 1) * w
        ry, rx = rng.uniform(0.1, 0.4) * h, rng.uniform(0.1, 0.4) * w
        m = (((np.arange(h)[:, None] - cy) / ry) ** 2 + ((np.arange(w)[None, :] - cx) / rx) ** 2) <= 1
        m = gaussian(m.astype(np.float32), rng.uniform(1.0, 3.0))[..., None]
        col = rng.uniform(0.1, 0.6, 3).astype(np.float32)
        img = img * (1 - m) + m * col
    return np.clip(img, 0, 1).astype(np.float32)


def gradient_energy(img: np.ndarray) -> float:
    y = luminance(img)
    gy, gx = np.gradient(y)
    return float(np.mean(np.sqrt(gx ** 2 + gy ** 2)))


def download_kodak(dest: os.PathLike, indices: Sequence[int] = range(1, 25), timeout: int = 30) -> List[Path]:
    """Download the public Kodak Lossless True Colour suite (PNG) if missing."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in indices:
        p = dest / f"kodim{i:02d}.png"
        if not p.exists():
            try:
                urllib.request.urlretrieve(KODAK_URL.format(i), p)
            except Exception:  # pragma: no cover - network dependent
                if p.exists():
                    p.unlink()
                continue
        paths.append(p)
    return paths


def read_image(path: os.PathLike) -> np.ndarray:
    """Read an image file as float32 RGB in ``[0,1]``."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB if img.shape[2] == 4 else cv2.COLOR_BGR2RGB)
    return to_float(img)


def write_image(path: os.PathLike, img: np.ndarray, bits: int = 8) -> None:
    """Write a float ``[0,1]`` RGB (or single-channel) image as PNG."""
    img = np.clip(img, 0, 1)
    scale = 255 if bits == 8 else 65535
    dtype = np.uint8 if bits == 8 else np.uint16
    arr = np.round(img * scale).astype(dtype)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr)


# Source photographs of the two sides. The test list is frozen: it defines the 18 clusters of the evaluation.
CALIB_SOURCE_NAMES = frozenset([f"kodim{i:02d}" for i in range(1, 13)] + ["astronaut", "chelsea", "brick", "grass"])
TEST_SOURCE_NAMES = frozenset([f"kodim{i:02d}" for i in range(13, 25)]
                              + ["coffee", "rocket", "grace_hopper", "motorcycle", "gravel", "camera"])
PROCEDURAL_SOURCE_NAMES = frozenset(["dead_leaves", "smooth_procedural"])
EXTERNAL_IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def list_external_sources(external_dirs: Sequence[os.PathLike],
                          external_max: Optional[int] = None) -> List[Tuple[str, Path]]:
    """``(source id, path)`` of every image under the given folders (searched recursively, sorted).

    The source id is ``<folder name>_<file stem>`` (e.g. ``bsds500_12003``); it is what a generated sample
    records as ``transmission_source`` / ``reflection_source``, i.e. the group label of source-grouped
    cross-validation. ``external_max`` keeps an evenly spaced subset of the sorted list (deterministic, no
    random draw). Ids that are not unique, or that collide with a built-in source name, are an error.
    """
    out: List[Tuple[str, Path]] = []
    for d in external_dirs:
        d = Path(d)
        if not d.is_dir():
            raise FileNotFoundError(f"external source folder {d} does not exist")
        files = sorted(f for f in d.rglob("*") if f.suffix.lower() in EXTERNAL_IMG_EXT and f.is_file())
        out += [(f"{d.name}_{f.stem}", f) for f in files]
    if external_max is not None and len(out) > max(int(external_max), 0):
        keep = np.unique(np.round(np.linspace(0, len(out) - 1, max(int(external_max), 0))).astype(int))
        out = [out[i] for i in keep]
    names = [n for n, _ in out]
    dup = sorted({n for n in names if names.count(n) > 1})[:5] if len(set(names)) != len(names) else []
    if dup:
        raise ValueError(f"external source ids are not unique (e.g. {dup}); rename the files or folders")
    clash = sorted(set(names) & (CALIB_SOURCE_NAMES | TEST_SOURCE_NAMES | PROCEDURAL_SOURCE_NAMES))
    if clash:
        raise ValueError(f"external source ids collide with built-in sources: {clash[:5]}")
    return out


class ImageBank:
    """Pool of natural (and procedural) scenes used as :math:`T_0` / :math:`R_0` sources.

    Sources are partitioned into disjoint ``calib`` and ``test`` subsets so that
    supervised calibration never sees test content.

    ``external_dirs`` (opt-in, **calibration split only**) adds every image found under the given folders
    (e.g. ``data/external/bsds500``) to the photo pool; see :func:`list_external_sources` for the source ids.
    The test bank cannot be extended – its source list is frozen (:data:`TEST_SOURCE_NAMES`). External
    photos are read lazily (a few decoded images are cached), so a bank of hundreds of photos stays small.
    Without ``external_dirs`` the bank and the random draws of :meth:`sample` are exactly the original ones.
    """

    _EXTERNAL_CACHE = 32

    def __init__(self, kodak_dir: Optional[os.PathLike] = None, split: str = "test", seed: int = 0,
                 external_dirs: Optional[Sequence[os.PathLike]] = None, external_max: Optional[int] = None):
        self.split = split
        self.rng = np.random.default_rng(seed)
        self.photos: List[Tuple[str, np.ndarray]] = []
        self.textures: List[Tuple[str, np.ndarray]] = []
        self.external: List[Tuple[str, Path]] = []
        self._external_cache: Dict[str, np.ndarray] = {}
        self._load(kodak_dir)
        if external_dirs:
            if split != "calib":
                raise ValueError("external source photos are calibration-only: the test source list is frozen "
                                 f"(split={split!r})")
            self.external = list_external_sources(external_dirs, external_max)

    def source_names(self) -> List[str]:
        """Names (source ids) of every photograph and texture of this bank, external photos included."""
        return [n for n, _ in self.photos] + [n for n, _ in self.external] + [n for n, _ in self.textures]

    def _external_image(self, j: int) -> Tuple[str, np.ndarray]:
        name, path = self.external[j]
        img = self._external_cache.get(name)
        if img is None:
            img = read_image(path)
            if len(self._external_cache) >= self._EXTERNAL_CACHE:
                self._external_cache.pop(next(iter(self._external_cache)))
            self._external_cache[name] = img
        return name, img

    def _load(self, kodak_dir):
        from skimage import data as skd
        import matplotlib
        calib_kodak = set(range(1, 13))
        if kodak_dir is not None and Path(kodak_dir).exists():
            for p in sorted(Path(kodak_dir).glob("kodim*.png")):
                idx = int(p.stem[5:])
                if (idx in calib_kodak) == (self.split == "calib"):
                    self.photos.append((p.stem, read_image(p)))
        sk_calib = ["astronaut", "chelsea"]
        sk_test = ["coffee", "rocket"]
        for name in (sk_calib if self.split == "calib" else sk_test):
            self.photos.append((name, to_float(getattr(skd, name)())))
        if self.split == "test":
            gh = Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
            if gh.exists():
                self.photos.append(("grace_hopper", read_image(gh)))
            self.photos.append(("motorcycle", to_float(skd.stereo_motorcycle()[0])))
        tex_calib = ["brick", "grass"]
        tex_test = ["gravel", "camera"]
        for name in (tex_calib if self.split == "calib" else tex_test):
            self.textures.append((name, to_float(getattr(skd, name)())))

    # ---------------------------------------------------------------- crops
    def _crop(self, img: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
        h, w = img.shape[:2]
        s = int(rng.uniform(0.4, 1.0) * min(h, w))
        s = max(s, min(size, min(h, w)))
        y = rng.integers(0, h - s + 1)
        x = rng.integers(0, w - s + 1)
        crop = cv2.resize(img[y:y + s, x:x + s], (size, size), interpolation=cv2.INTER_AREA)
        if rng.uniform() < 0.5:
            crop = crop[:, ::-1]
        return np.ascontiguousarray(np.clip(crop, 0, 1), dtype=np.float32)

    def _tint(self, gray_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        tint = rng.uniform(0.6, 1.0, 3).astype(np.float32)
        return np.clip(gray_rgb * tint / tint.max(), 0, 1)

    def sample(self, size: int, rng: np.random.Generator, texture: Optional[str] = None,
               exclude: Optional[str] = None) -> Tuple[str, np.ndarray]:
        """Sample a scene crop. ``texture`` ∈ {None, 'textured', 'smooth'}."""
        if texture == "smooth":
            if rng.uniform() < 0.5:
                return "smooth_procedural", smooth_scene((size, size), rng)
            cands = [self._random_photo_crop(size, rng, exclude) for _ in range(8)]
            return min(cands, key=lambda c: gradient_energy(c[1]))
        if texture == "textured":
            u = rng.uniform()
            if u < 0.2:
                return "dead_leaves", dead_leaves((size, size), rng)
            if u < 0.35 and self.textures:
                name, img = self.textures[rng.integers(len(self.textures))]
                return name, self._tint(self._crop(img, size, rng), rng)
            cands = [self._random_photo_crop(size, rng, exclude) for _ in range(6)]
            return max(cands, key=lambda c: gradient_energy(c[1]))
        u = rng.uniform()
        if u < 0.07:
            return "dead_leaves", dead_leaves((size, size), rng)
        if u < 0.12:
            return "smooth_procedural", smooth_scene((size, size), rng)
        return self._random_photo_crop(size, rng, exclude)

    def _random_photo_crop(self, size, rng, exclude=None):
        if self.external:               # opt-in pool: built-in photos followed by the external ones
            names = [n for n, _ in self.photos] + [n for n, _ in self.external]
            idx = [i for i, n in enumerate(names) if n != exclude]
            j = idx[rng.integers(len(idx))]
            name, img = self.photos[j] if j < len(self.photos) else self._external_image(j - len(self.photos))
            return name, self._crop(img, size, rng)
        idx = [i for i, (n, _) in enumerate(self.photos) if n != exclude]
        name, img = self.photos[idx[rng.integers(len(idx))]]
        return name, self._crop(img, size, rng)


# ==========================================================================
# Dataset I/O
# ==========================================================================
def save_sample(root: os.PathLike, sample_id: str, sample: Dict[str, np.ndarray], meta: Dict) -> Path:
    """Persist one synthetic sample (PNG images + 16-bit maps + JSON metadata)."""
    d = Path(root) / sample_id
    d.mkdir(parents=True, exist_ok=True)
    write_image(d / "mixture.png", sample["mixture"])
    write_image(d / "transmission.png", sample["transmission"])
    refl_srgb = linear_to_srgb(np.clip(sample["reflection_lin"], 0, 1))
    write_image(d / "reflection.png", refl_srgb)
    write_image(d / "severity_rel.png", sample["severity_rel"], bits=16)
    write_image(d / "severity_abs.png", sample["severity_abs"], bits=16)
    write_image(d / "W.png", sample["W"], bits=16)
    if "degradation" in sample:         # hard negatives only: strength of the blur / haze / glare
        write_image(d / "degradation.png", sample["degradation"], bits=16)
    with open(d / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=float)
    return d


class SyntheticReflectionDataset:
    """Loader for the generated synthetic benchmark (one folder per sample)."""

    def __init__(self, root: os.PathLike):
        self.root = Path(root)
        self.ids = sorted(p.name for p in self.root.iterdir() if (p / "meta.json").exists()) \
            if self.root.exists() else []

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> Dict:
        d = self.root / self.ids[i]
        with open(d / "meta.json") as f:
            meta = json.load(f)
        out = {
            "id": self.ids[i],
            "mixture": read_image(d / "mixture.png"),
            "transmission": read_image(d / "transmission.png"),
            "meta": meta,
        }
        for k in ("severity_rel", "severity_abs", "W", "degradation"):
            p = d / f"{k}.png"
            if p.exists():
                m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
                out[k] = m
        return out

    def __iter__(self) -> Iterator[Dict]:
        for i in range(len(self)):
            yield self[i]


class RealReflectionDataset:
    """Loader for real-world SIRR benchmarks or a custom folder.

    Recognised layouts (searched recursively under ``root``):

    * SIR2 (Solid / Postcard / Wild), *Real20*, *Nature*:
      ``.../blended/*`` paired with ``.../transmission_layer/*`` (same stem or
      ``m``→``g`` naming); ``reflection_layer`` is used when present.
    * Custom: any folder of images → unpaired test photos (no ground truth).
    """

    IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def __init__(self, root: os.PathLike, max_side: Optional[int] = 512):
        self.root = Path(root)
        self.max_side = max_side
        self.items: List[Tuple[Path, Optional[Path]]] = []
        if self.root.exists():
            self._index()

    def _index(self):
        blended_dirs = [p for p in self.root.rglob("*") if p.is_dir() and p.name.lower() in ("blended", "mixture", "m")]
        seen = set()
        for bd in blended_dirs:
            tdir = None
            for cand in ("transmission_layer", "transmission", "t", "gt"):
                if (bd.parent / cand).exists():
                    tdir = bd.parent / cand
                    break
            for f in sorted(bd.iterdir()):
                if f.suffix.lower() not in self.IMG_EXT:
                    continue
                gt = None
                if tdir is not None:
                    for stem in (f.stem, f.stem.replace("m", "g"), f.stem.replace("_m", "_g")):
                        for ext in self.IMG_EXT:
                            if (tdir / f"{stem}{ext}").exists():
                                gt = tdir / f"{stem}{ext}"
                                break
                        if gt:
                            break
                self.items.append((f, gt))
                seen.add(f)
        if not blended_dirs:
            for f in sorted(self.root.rglob("*")):
                if f.suffix.lower() in self.IMG_EXT and f not in seen:
                    self.items.append((f, None))

    def __len__(self) -> int:
        return len(self.items)

    def _resize(self, img):
        if self.max_side is None:
            return img
        h, w = img.shape[:2]
        s = self.max_side / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        return img

    def __getitem__(self, i: int) -> Dict:
        f, gt = self.items[i]
        out = {"id": f.stem, "mixture": self._resize(read_image(f)), "transmission": None, "meta": {"path": str(f)}}
        if gt is not None:
            t = self._resize(read_image(gt))
            if t.shape == out["mixture"].shape:
                out["transmission"] = t
        return out

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


def params_to_meta(p: SynthesisParams, extra: Optional[Dict] = None, extended: Optional[bool] = None) -> Dict:
    """Metadata of one sample. The opt-in fields (``EXTENSION_FIELDS``) are written only for extended samples
    (``extended=True``, or by default whenever one of them is set), so legacy ``meta.json`` files are unchanged."""
    meta = asdict(p)
    if not (p.is_extended() if extended is None else extended):
        for k in EXTENSION_FIELDS:
            meta.pop(k)
    meta["ghosts"] = [list(map(float, g)) for g in p.ghosts()]
    meta["fresnel_r"] = fresnel_reflectance(p.theta_deg, p.refractive_index)
    if extra:
        meta.update(extra)
    return meta
