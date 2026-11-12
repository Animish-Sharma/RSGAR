r"""Multi-scale Laplacian / filter-bank columns for the gradient-boosted severity fusion.

Dong et al. (ICCV 2021, "Location-aware single image reflection removal") report that multi-scale
Laplacian responses localise reflections better than single-scale or generic edge features inside their
network.  The classical counterpart for a tree ensemble is a scale-space filter bank, the standard
per-pixel feature set of interactive segmentation tools such as ilastik.  On the denoised luma :math:`Y`
and for every scale :math:`\sigma` (default 1, 2, 4, 8 px) the bank holds

* ``gauss``      – :math:`G_\sigma * Y` (local brightness);
* ``log``        – :math:`\sigma^2\,|\nabla^2 (G_\sigma * Y)|`, the scale-normalised Laplacian-of-Gaussian
  magnitude (Lindeberg's :math:`\gamma`-normalisation, so that responses are comparable across scales;
  computed as the 5-point Laplacian of the smoothed image);
* ``log_energy`` – :math:`\sqrt{G_{2\sigma} * (\sigma^2 \nabla^2 G_\sigma * Y)^2}`, its local RMS (the
  point-wise response oscillates around every edge; the pooled energy does not);
* ``grad``       – :math:`\sigma\,\|\nabla G_\sigma * Y\|`, the scale-normalised gradient magnitude;
* ``st_major``, ``st_minor`` – square roots of the eigenvalues of the structure tensor
  :math:`G_{2\sigma} * (\sigma^2\,\nabla G_\sigma Y\,\nabla G_\sigma Y^\top)` (edge vs. corner/texture energy);

plus, for adjacent scales :math:`\sigma_a < \sigma_b`, the cross-scale log-ratios of the pooled Laplacian
energy and of the pooled gradient energy (``log_ratio``, ``grad_ratio``).  A defocused reflection moves
energy to coarse scales, which raises both ratios.

The columns are **not** a sixth feature family: the five physics families, their normalisation table, the
logistic models and the RQ3 subset ablations are unchanged.  They are extra design columns of the
gradient-boosted model only, in physical units (trees are invariant to monotone rescaling, so no
normalisation table is needed), and they exist only in calibrations fitted with
``severity.hgb.filter_bank.enabled: true``.  The calibration stores the bank settings and the full column
list; prediction rebuilds exactly those columns (:func:`rsgar.severity.fusion.hgb_design_matrix`).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..preprocessing import PreprocessedImage
from ..utils import gaussian, laplacian, luminance
from ._base import gaussian_gradient

NAME = "fbank"
VERSION = 1
DEFAULT_SIGMAS = (1.0, 2.0, 4.0, 8.0)
PER_SCALE = ("gauss", "log", "log_energy", "grad", "st_major", "st_minor")
RATIOS = ("log_ratio", "grad_ratio")
DEFAULTS = {"sigmas": list(DEFAULT_SIGMAS), "ratios": True, "eps": 1e-4, "version": VERSION}


def settings(cfg: Optional[Mapping] = None) -> Dict:
    """Validated bank settings (``sigmas`` strictly increasing and positive, ``ratios``, ``eps``, ``version``)."""
    cfg = dict(cfg or {})
    out = {"sigmas": [float(s) for s in cfg.get("sigmas", DEFAULT_SIGMAS)], "ratios": bool(cfg.get("ratios", True)),
           "eps": float(cfg.get("eps", DEFAULTS["eps"])), "version": int(cfg.get("version", VERSION))}
    s = out["sigmas"]
    if not s or min(s) <= 0 or any(b <= a for a, b in zip(s[:-1], s[1:])):
        raise ValueError(f"filter-bank sigmas must be positive and strictly increasing, got {s}")
    if out["version"] != VERSION:
        raise ValueError(f"filter-bank version {out['version']} is not supported by this code (version {VERSION})")
    return out


def column_names(cfg: Optional[Mapping] = None) -> List[str]:
    """Names of the filter-bank columns for the given settings, in the order :func:`filter_bank` returns them."""
    st = settings(cfg)
    names = [f"{NAME}.{k}@{s:g}" for s in st["sigmas"] for k in PER_SCALE]
    if st["ratios"]:
        names += [f"{NAME}.{k}@{b:g}/{a:g}" for a, b in zip(st["sigmas"][:-1], st["sigmas"][1:]) for k in RATIOS]
    return names


def is_filter_bank_column(name: str) -> bool:
    return str(name).startswith(NAME + ".")


def filter_bank(lum: np.ndarray, cfg: Optional[Mapping] = None) -> Dict[str, np.ndarray]:
    """Filter-bank maps of a luminance image ``lum`` (``H x W``, values in ``[0, 1]``) as float32."""
    st = settings(cfg)
    lum = np.ascontiguousarray(lum, np.float32)
    if lum.ndim != 2:
        raise ValueError("filter_bank expects a 2-D luminance map")
    out: Dict[str, np.ndarray] = {}
    energy, pooled_grad = {}, {}
    for s in st["sigmas"]:
        # 5-point Laplacian of the smoothed image: unlike a truncated LoG kernel it has no DC leak, so the
        # response does not depend on local brightness (exactly zero on a constant image)
        log = (s * s) * laplacian(gaussian(lum, s)).astype(np.float32)
        gx, gy = gaussian_gradient(lum, s)
        gx, gy = s * gx, s * gy
        jxx, jyy, jxy = gaussian(gx * gx, 2.0 * s), gaussian(gy * gy, 2.0 * s), gaussian(gx * gy, 2.0 * s)
        half_tr = 0.5 * (jxx + jyy)
        root = np.sqrt(np.maximum(0.25 * (jxx - jyy) ** 2 + jxy ** 2, 0.0))
        energy[s] = np.sqrt(np.maximum(gaussian(log * log, 2.0 * s), 0.0))
        pooled_grad[s] = np.sqrt(np.maximum(2.0 * half_tr, 0.0))
        vals = (gaussian(lum, s), np.abs(log), energy[s], np.sqrt(gx * gx + gy * gy),
                np.sqrt(np.maximum(half_tr + root, 0.0)), np.sqrt(np.maximum(half_tr - root, 0.0)))
        for k, v in zip(PER_SCALE, vals):
            out[f"{NAME}.{k}@{s:g}"] = np.asarray(v, np.float32)
    if st["ratios"]:
        eps = st["eps"]
        for a, b in zip(st["sigmas"][:-1], st["sigmas"][1:]):
            out[f"{NAME}.log_ratio@{b:g}/{a:g}"] = np.log((energy[b] + eps) / (energy[a] + eps)).astype(np.float32)
            out[f"{NAME}.grad_ratio@{b:g}/{a:g}"] = np.log((pooled_grad[b] + eps)
                                                         / (pooled_grad[a] + eps)).astype(np.float32)
    return out


def extract(pp: PreprocessedImage, cfg: Optional[Mapping] = None) -> Dict[str, np.ndarray]:
    """Filter-bank columns of a preprocessed image (denoised luma), cached in ``pp.extras``."""
    st = settings(cfg)
    key = f"{NAME}:{st['sigmas']}:{st['ratios']}:{st['eps']:g}"
    cache = pp.extras.setdefault("_filter_bank", {})
    if key not in cache:
        cache[key] = filter_bank(luminance(pp.srgb_denoised), st)
    return cache[key]
