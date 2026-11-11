r"""Radiometric preprocessing (Module B).

1. **Radiometric linearisation** – exact IEC 61966-2-1 sRGB transfer function

   .. math::
      C_{lin} = \begin{cases} C/12.92 & C \le 0.04045 \\
                ((C+0.055)/1.055)^{2.4} & C > 0.04045 \end{cases}

   and its inverse, so that the additive image-formation model
   :math:`I = T + R` holds in the linear domain.
2. **Multi-space decomposition** – linear RGB, CIE :math:`L^*a^*b^*`, HSV and
   the opponent space

   .. math::
      O_1 = \frac{R-G}{\sqrt2},\quad O_2 = \frac{R+G-2B}{\sqrt6},\quad
      O_3 = \frac{R+G+B}{\sqrt3}.
3. **Edge-preserving sensor denoising** – a lightweight cross-channel
   bilateral pre-filter applied before higher-order derivative operators.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import cv2
import numpy as np
from skimage import color as skcolor

from .utils import luminance

_A = 0.055
_GAMMA = 2.4
_LIN_THRESH = 0.04045
_ENC_THRESH = 0.0031308


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 inverse gamma (sRGB-encoded ``[0,1]`` → linear irradiance)."""
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    out = np.where(c <= _LIN_THRESH, c / 12.92, ((c + _A) / (1 + _A)) ** _GAMMA)
    return out.astype(np.float32)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 forward gamma (linear irradiance → sRGB-encoded ``[0,1]``)."""
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    out = np.where(c <= _ENC_THRESH, 12.92 * c, (1 + _A) * np.power(c, 1.0 / _GAMMA) - _A)
    return out.astype(np.float32)


def to_float(img: np.ndarray) -> np.ndarray:
    """Convert ``uint8``/``uint16``/float input to float32 in ``[0,1]`` RGB."""
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    else:
        img = img.astype(np.float32)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.shape[2] == 4:
        img = img[..., :3]
    return np.clip(img, 0.0, 1.0)


def rgb_to_opponent(rgb: np.ndarray) -> np.ndarray:
    """Opponent colour transform ``(O1, O2, O3)`` (orthonormal)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    o1 = (r - g) / np.sqrt(2.0)
    o2 = (r + g - 2.0 * b) / np.sqrt(6.0)
    o3 = (r + g + b) / np.sqrt(3.0)
    return np.stack([o1, o2, o3], axis=-1).astype(np.float32)


def bilateral_prefilter(rgb: np.ndarray, sigma_space: float = 1.5,
                        sigma_color: float = 0.04, diameter: int = 5) -> np.ndarray:
    r"""Cross-channel bilateral pre-smoothing (range kernel on the RGB distance).

    .. math::
       \tilde I(\mathbf{x}) = \frac{1}{W}\sum_{\mathbf{y}} G_{\sigma_s}(\|\mathbf{x}-\mathbf{y}\|)
       G_{\sigma_c}(\|I(\mathbf{x})-I(\mathbf{y})\|) I(\mathbf{y})
    """
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    return cv2.bilateralFilter(src, d=diameter, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def estimate_noise_sigma(gray: np.ndarray) -> float:
    r"""Robust Gaussian noise estimate (Immerkær 1996 fast noise variance).

    .. math:: \hat\sigma = \sqrt{\pi/2}\,\frac{1}{6(W-2)(H-2)}\sum |I * N|
    with :math:`N = [[1,-2,1],[-2,4,-2],[1,-2,1]]`.
    """
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    resp = cv2.filter2D(gray.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT)
    h, w = gray.shape
    return float(np.sqrt(np.pi / 2.0) * np.abs(resp[1:-1, 1:-1]).sum() / (6.0 * (w - 2) * (h - 2)))


@dataclass
class PreprocessedImage:
    """Container for every colour representation used downstream."""

    srgb: np.ndarray            # H x W x 3 sRGB-encoded [0,1]
    linear: np.ndarray          # H x W x 3 linear irradiance
    linear_denoised: np.ndarray
    srgb_denoised: np.ndarray
    lab: np.ndarray             # CIE L*a*b* (L in [0,100])
    hsv: np.ndarray             # HSV in [0,1]
    opponent: np.ndarray        # O1,O2,O3 (from linear RGB)
    lum_linear: np.ndarray      # Rec.709 luminance (linear)
    lum_srgb: np.ndarray        # luma computed on the sRGB-encoded image
    noise_sigma: float
    extras: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def shape(self):
        return self.srgb.shape[:2]


def preprocess(img: np.ndarray, denoise: bool = True, sigma_space: float = 1.5,
               sigma_color: float = 0.04) -> PreprocessedImage:
    """Run the full radiometric preprocessing chain on an sRGB image."""
    srgb = to_float(img)
    lin = srgb_to_linear(srgb)
    noise_sigma = estimate_noise_sigma(luminance(srgb))
    if denoise:
        # range sigma adapted to the measured noise so clean images are barely touched
        sc = max(sigma_color, 3.0 * noise_sigma)
        srgb_dn = np.clip(bilateral_prefilter(srgb, sigma_space, sc), 0, 1)
    else:
        srgb_dn = srgb.copy()
    lin_dn = srgb_to_linear(srgb_dn)
    lab = skcolor.rgb2lab(srgb_dn).astype(np.float32)
    hsv = skcolor.rgb2hsv(srgb_dn).astype(np.float32)
    return PreprocessedImage(
        srgb=srgb, linear=lin, linear_denoised=lin_dn, srgb_denoised=srgb_dn,
        lab=lab, hsv=hsv, opponent=rgb_to_opponent(lin_dn),
        lum_linear=luminance(lin_dn), lum_srgb=luminance(srgb_dn), noise_sigma=noise_sigma,
    )
