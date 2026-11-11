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
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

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
    """
    rng = rng or np.random.default_rng(params.seed)
    t0 = to_float(t0_srgb)
    r0 = to_float(r0_srgb)
    shape = t0.shape[:2]
    t_lin = srgb_to_linear(t0) * params.exposure
    r_lin = srgb_to_linear(r0)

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


class ImageBank:
    """Pool of natural (and procedural) scenes used as :math:`T_0` / :math:`R_0` sources.

    Sources are partitioned into disjoint ``calib`` and ``test`` subsets so that
    supervised calibration never sees test content.
    """

    def __init__(self, kodak_dir: Optional[os.PathLike] = None, split: str = "test", seed: int = 0):
        self.split = split
        self.rng = np.random.default_rng(seed)
        self.photos: List[Tuple[str, np.ndarray]] = []
        self.textures: List[Tuple[str, np.ndarray]] = []
        self._load(kodak_dir)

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
        for k in ("severity_rel", "severity_abs", "W"):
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


def params_to_meta(p: SynthesisParams, extra: Optional[Dict] = None) -> Dict:
    meta = asdict(p)
    meta["ghosts"] = [list(map(float, g)) for g in p.ghosts()]
    meta["fresnel_r"] = fresnel_reflectance(p.theta_deg, p.refractive_index)
    if extra:
        meta.update(extra)
    return meta
