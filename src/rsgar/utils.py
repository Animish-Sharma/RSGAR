"""Shared low-level numerical operators used throughout RSGAR.

All operators work on ``float32``/``float64`` NumPy arrays and use Neumann
(symmetric / reflect) boundary handling so that the discrete gradient,
divergence and Laplacian are *exact adjoints* of each other.  This property is
required by the conjugate-gradient solvers in :mod:`rsgar.restoration`.

Discrete operators (image ``u`` of size ``H x W``):

* forward difference with Neumann boundary
  ``(D_x u)[i, j] = u[i, j+1] - u[i, j]`` for ``j < W-1`` and ``0`` otherwise;
* its adjoint ``D_x^T`` (negative backward difference);
* Neumann Laplacian ``L = -(D_x^T D_x + D_y^T D_y)`` which is diagonalised by
  the type-II DCT with eigenvalues
  ``-(2 - 2 cos(pi k / H)) - (2 - 2 cos(pi l / W))``.
"""

from __future__ import annotations

import os
from typing import Tuple

import cv2
import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi

EPS = 1e-8


# --------------------------------------------------------------------------
# Basic filtering
# --------------------------------------------------------------------------
def gaussian(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian smoothing ``G_sigma * img`` (reflect boundary).

    Works on 2-D maps or ``H x W x C`` stacks (filtering is spatial only).
    """
    if sigma <= 0:
        return img.astype(np.float32, copy=True)
    img = np.ascontiguousarray(img, dtype=np.float32)
    k = int(2 * np.ceil(3.0 * sigma) + 1)
    return cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT)


def box(img: np.ndarray, radius: int) -> np.ndarray:
    """Normalised box filter of size ``(2r+1) x (2r+1)`` (reflect boundary)."""
    img = np.ascontiguousarray(img, dtype=np.float32)
    ks = 2 * int(radius) + 1
    return cv2.boxFilter(img, -1, (ks, ks), normalize=True,
                         borderType=cv2.BORDER_REFLECT)


def local_min(img: np.ndarray, radius: int) -> np.ndarray:
    """Grey-scale erosion with a square ``(2r+1)^2`` window."""
    img = np.ascontiguousarray(img, dtype=np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(img, k, borderType=cv2.BORDER_REFLECT)


def disk(radius: int) -> np.ndarray:
    """Elliptical (disk) structuring element of the given radius."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def opening(img: np.ndarray, radius: int) -> np.ndarray:
    """Grey-scale morphological opening ``(img ⊖ B_r) ⊕ B_r`` with a disk."""
    img = np.ascontiguousarray(img, dtype=np.float32)
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, disk(radius), borderType=cv2.BORDER_REFLECT)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 relative luminance ``Y = 0.2126 R + 0.7152 G + 0.0722 B``."""
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


# --------------------------------------------------------------------------
# Exact-adjoint finite differences (Neumann)
# --------------------------------------------------------------------------
def dx(u: np.ndarray) -> np.ndarray:
    """Forward horizontal difference with Neumann boundary."""
    out = np.zeros_like(u)
    out[:, :-1] = u[:, 1:] - u[:, :-1]
    return out


def dy(u: np.ndarray) -> np.ndarray:
    """Forward vertical difference with Neumann boundary."""
    out = np.zeros_like(u)
    out[:-1, :] = u[1:, :] - u[:-1, :]
    return out


def dxT(p: np.ndarray) -> np.ndarray:
    """Adjoint of :func:`dx` (negative backward difference)."""
    out = np.zeros_like(p)
    out[:, 0] = -p[:, 0]
    out[:, 1:-1] = p[:, :-2] - p[:, 1:-1]
    out[:, -1] = p[:, -2]
    return out


def dyT(p: np.ndarray) -> np.ndarray:
    """Adjoint of :func:`dy` (negative backward difference)."""
    out = np.zeros_like(p)
    out[0, :] = -p[0, :]
    out[1:-1, :] = p[:-2, :] - p[1:-1, :]
    out[-1, :] = p[-2, :]
    return out


def laplacian(u: np.ndarray) -> np.ndarray:
    """Neumann Laplacian ``L u = -(D_x^T D_x + D_y^T D_y) u`` (self-adjoint)."""
    return -(dxT(dx(u)) + dyT(dy(u)))


def dct_laplacian_eigs(shape: Tuple[int, int]) -> np.ndarray:
    """Eigenvalues of ``-L`` (non-negative) in the DCT-II basis."""
    h, w = shape
    ky = 2.0 - 2.0 * np.cos(np.pi * np.arange(h) / h)
    kx = 2.0 - 2.0 * np.cos(np.pi * np.arange(w) / w)
    return (ky[:, None] + kx[None, :]).astype(np.float64)


def _fft_workers() -> int:
    """FFT thread count (``RSGAR_FFT_WORKERS``; set to 1 inside process pools)."""
    return int(os.environ.get("RSGAR_FFT_WORKERS", "-1"))


def dct2(u: np.ndarray) -> np.ndarray:
    """Orthonormal 2-D DCT-II over the two spatial axes (channels batched)."""
    return sfft.dctn(u, type=2, norm="ortho", axes=(0, 1), workers=_fft_workers())


def idct2(u: np.ndarray) -> np.ndarray:
    """Inverse of :func:`dct2`."""
    return sfft.idctn(u, type=2, norm="ortho", axes=(0, 1), workers=_fft_workers())


def _bcast(eig: np.ndarray, like: np.ndarray) -> np.ndarray:
    return eig[..., None] if like.ndim == 3 else eig


def screened_poisson(target_gx: np.ndarray, target_gy: np.ndarray, anchor: np.ndarray,
                     mu: float) -> np.ndarray:
    r"""Solve ``min_T ||D T - g||^2 + mu ||T - anchor||^2`` exactly via DCT.

    Normal equations: ``(D^T D + mu) T = D^T g + mu * anchor`` where
    ``D^T D = -L`` is diagonal in the DCT-II basis.
    """
    rhs = dxT(target_gx) + dyT(target_gy) + mu * anchor
    eig = _bcast(dct_laplacian_eigs(anchor.shape[:2]) + mu, anchor)
    return idct2(dct2(rhs) / eig).astype(np.float32)


# --------------------------------------------------------------------------
# Sliding windows / grid interpolation
# --------------------------------------------------------------------------
def window_grid(shape: Tuple[int, int], win: int, stride: int) -> Tuple[np.ndarray, np.ndarray]:
    """Top-left corners of a regular window grid that covers the image."""
    h, w = shape
    ys = list(range(0, max(h - win, 0) + 1, stride))
    xs = list(range(0, max(w - win, 0) + 1, stride))
    if ys[-1] != max(h - win, 0):
        ys.append(max(h - win, 0))
    if xs[-1] != max(w - win, 0):
        xs.append(max(w - win, 0))
    return np.asarray(ys), np.asarray(xs)


def extract_windows(img: np.ndarray, win: int, stride: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(ny, nx, win, win)`` windows from a 2-D map (padded if small)."""
    h, w = img.shape
    if h < win or w < win:
        img = np.pad(img, ((0, max(0, win - h)), (0, max(0, win - w))), mode="reflect")
    ys, xs = window_grid(img.shape, win, stride)
    view = np.lib.stride_tricks.sliding_window_view(img, (win, win))
    return view[ys][:, xs], ys, xs


def grid_to_map(values: np.ndarray, ys: np.ndarray, xs: np.ndarray, win: int,
                shape: Tuple[int, int]) -> np.ndarray:
    """Bilinearly interpolate window-centre values onto the full pixel grid."""
    cy = ys + (win - 1) / 2.0
    cx = xs + (win - 1) / 2.0
    h, w = shape
    yy = np.interp(np.arange(h), cy, np.arange(len(cy)))
    xx = np.interp(np.arange(w), cx, np.arange(len(cx)))
    grid_y, grid_x = np.meshgrid(yy, xx, indexing="ij")
    return ndi.map_coordinates(values.astype(np.float64), [grid_y, grid_x], order=1,
                               mode="nearest").astype(np.float32)


# --------------------------------------------------------------------------
# Normalisation helpers
# --------------------------------------------------------------------------
def soft_norm(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Image-independent affine normalisation ``clip((x - lo)/(hi - lo), 0, 1)``.

    Unlike per-image min–max scaling this keeps an *absolute* scale, so a clean
    image produces small values instead of being stretched to ``[0, 1]``.
    """
    return np.clip((x - lo) / (hi - lo + EPS), 0.0, 1.0).astype(np.float32)


def robust_minmax(x: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.0) -> np.ndarray:
    """Per-image percentile min–max normalisation (used for visualisation only)."""
    lo, hi = np.percentile(x, [p_lo, p_hi])
    return np.clip((x - lo) / (hi - lo + EPS), 0, 1).astype(np.float32)


def resize(img: np.ndarray, shape: Tuple[int, int], interp: int = cv2.INTER_AREA) -> np.ndarray:
    return cv2.resize(np.ascontiguousarray(img, dtype=np.float32), (shape[1], shape[0]),
                      interpolation=interp)


# --------------------------------------------------------------------------
# Grouped cross-validation folds
# --------------------------------------------------------------------------
def group_folds(groups, n_folds: int = 3) -> np.ndarray:
    """Deterministic grouped K-fold assignment: fold index per item.

    All items that share a group label (e.g. the source photograph an image was
    synthesised from) land in the same fold, so a model or an operating point is
    never validated on crops of a scene it was fitted on.  Groups are sorted by
    size (largest first, ties by label) and assigned greedily to the currently
    smallest fold, which balances the fold sizes.  With fewer distinct groups
    than ``n_folds`` only ``len(set(groups))`` folds are used.
    """
    labels = [str(g) for g in groups]
    counts: dict = {}
    for g in labels:
        counts[g] = counts.get(g, 0) + 1
    k = max(1, min(int(n_folds), len(counts)))
    sizes = [0] * k
    fold_of = {}
    for g in sorted(counts, key=lambda g: (-counts[g], g)):
        f = min(range(k), key=lambda j: (sizes[j], j))
        fold_of[g] = f
        sizes[f] += counts[g]
    return np.asarray([fold_of[g] for g in labels], dtype=int)
