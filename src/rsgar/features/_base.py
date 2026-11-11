"""Common containers and normalisation for the five feature families."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..utils import EPS


@dataclass
class FeatureResult:
    """Output of one feature family.

    Attributes
    ----------
    raw:
        Raw sub-feature maps in their *physical* units, oriented such that larger
        values are expected to indicate stronger reflection contamination.
    normalized:
        Sub-feature maps mapped to ``[0, 1]`` with an image-independent affine
        calibration (see :func:`normalize_subfeatures`).
    domain:
        Domain map :math:`F_k(\\mathbf{x}) \\in [0,1]` – calibrated weighted mean of
        the normalised sub-features.
    meta:
        Auxiliary scalars (e.g. estimated ghost displacement).
    """

    name: str
    raw: Dict[str, np.ndarray]
    normalized: Dict[str, np.ndarray] = field(default_factory=dict)
    domain: Optional[np.ndarray] = None
    meta: Dict[str, object] = field(default_factory=dict)


NormTable = Mapping[str, Tuple[float, float]]


def normalize_subfeatures(raw: Mapping[str, np.ndarray], table: NormTable) -> Dict[str, np.ndarray]:
    r"""Absolute (image-independent) normalisation.

    .. math:: \tilde f(\mathbf{x}) = \operatorname{clip}\left(\frac{f(\mathbf{x}) - l}{h - l}, 0, 1\right)

    ``(l, h)`` come from the calibration table.  If ``h < l`` the map is
    inverted, which lets calibration flip the polarity of a cue whose empirical
    relation to severity is opposite to the physical prior.  Features missing
    from the table fall back to robust percentiles of the map itself.
    """
    out = {}
    for k, v in raw.items():
        if k in table:
            lo, hi = table[k]
        else:
            lo, hi = float(np.percentile(v, 5)), float(np.percentile(v, 99))
        den = hi - lo
        if abs(den) < EPS:
            den = EPS
        out[k] = np.clip((v - lo) / den, 0.0, 1.0).astype(np.float32)
    return out


def domain_map(normalized: Mapping[str, np.ndarray], weights: Optional[Mapping[str, float]] = None) -> np.ndarray:
    r"""Weighted mean :math:`F_k = \sum_j \omega_j \tilde f_j / \sum_j \omega_j`."""
    keys = list(normalized.keys())
    w = np.array([max(float(weights.get(k, 1.0)) if weights else 1.0, 0.0) for k in keys])
    if w.sum() <= 0:
        w = np.ones(len(keys))
    acc = np.zeros_like(next(iter(normalized.values())), dtype=np.float32)
    for k, wk in zip(keys, w):
        acc += wk * normalized[k]
    return (acc / w.sum()).astype(np.float32)


def finalize(result: FeatureResult, table: Optional[NormTable], weights: Optional[Mapping[str, float]]) -> FeatureResult:
    result.normalized = normalize_subfeatures(result.raw, table or {})
    result.domain = domain_map(result.normalized, weights)
    return result


def sobel_xy(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    import cv2
    img = np.ascontiguousarray(img, np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    return gx, gy


def gaussian_gradient(img: np.ndarray, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Derivative-of-Gaussian gradient ``∇(G_σ * img)``."""
    from ..utils import gaussian
    return sobel_xy(gaussian(img, sigma) if sigma > 0 else img)


SUBFEATURES: Dict[str, Sequence[str]] = {}
