#!/usr/bin/env python3
r"""Register self-captured mixture / transmission / reflection triplets and write them as a real-photo subset.

Capture protocol, naming and thresholds: ``docs/CAPTURE_PROTOCOL.md`` (plan step 9).  Input, one folder per
scene (stems are case-insensitive; ``png jpg jpeg bmp tif tiff``, 8 or 16 bit)::

    <raw_root>/<scene>/transmission.<ext>    T   glass removed (the first frame of the sequence)
    <raw_root>/<scene>/mixture.<ext>         I   glass in place
    <raw_root>/<scene>/reflection.<ext>      R   glass in place, black cloth behind it
    <raw_root>/<scene>/repeat.<ext>              the first frame (T) shot again at the end   (optional)

``<scene>`` may be ``<scene>__<variant>`` (several captures of one scene; the loader clusters them).

What happens to a scene
=======================
1. **Read** the frames as sRGB values (``--input-linear``: the files hold linear values, e.g. a developed
   RAW), convert to linear light.
2. **Align** ``T`` to ``I`` – removing the glass shifts the image (refraction in the pane, see the
   protocol) – with a coarse-to-fine ECC fit (Evangelidis & Psarakis 2008; ``cv2.findTransformECC``, gain-
   and offset-invariant, so the reflection in ``I`` only acts as clutter).  ``--method features`` uses a SIFT
   + RANSAC fit instead; ``--method auto`` (default) tries ECC, then the feature fit, and keeps the candidate
   with the best zero-mean correlation; when none beats the unregistered frames the scene fails.
   ``R`` was shot through the same glass from the same position, so it should already be aligned; it is
   registered to the residual ``I - a T`` with a translation only (``--reflection-motion``; the residual is
   a weak, noisy signal that cannot support eight parameters) and the estimate is kept only if it does not
   lower the correlation (otherwise identity).  ``--no-align-reflection`` skips that fit.
   Both fits are then **refined** (``--refine``, default 2 rounds): ``T`` is re-registered against
   ``I - b R`` and ``R`` against ``I - a T``, so that the other layer no longer acts as clutter.
3. **Normalise exposure in linear light**: a robust (Huber, IRLS) fit of ``I ~ a T + b R`` gives the two
   gains.  ``a`` is the transmittance of the pane times any exposure drift (about 0.9 for clear glass with
   locked exposure), ``b`` should be 1.  The written layers are ``a T`` and ``b R``, re-encoded to sRGB, so
   that ``I ~ T + R`` holds in linear light for the written files.  ``--no-gain`` writes the layers as shot.
4. **Crop** all layers to the largest axis-aligned rectangle that is valid in every warped frame
   (``--crop-margin`` pixels are removed in addition).
5. **Severity**: ``rsgar.severity_target.pair_severity_target(I, T)`` of the written pair.
6. **Repeat-frame check**: ``repeat`` against ``transmission``: shift, exposure / lighting ratio and mean
   absolute difference must stay below the thresholds of the protocol, otherwise the scene is rejected
   (``--keep-failed`` writes it anyway, marked).  Without a ``repeat`` frame the check is recorded as
   ``missing`` (``--require-repeat`` turns that into a failure).

Output (the layout of ``rsgar.real_data``; ``<name>`` = scene folder name)::

    <out_root>/<subset>/mixture/<name>.png
    <out_root>/<subset>/transmission/<name>.png        aligned, gain-normalised
    <out_root>/<subset>/reflection/<name>.png          aligned, gain-normalised
    <out_root>/<subset>/severity/<name>.png            pair severity target, 16-bit grey (value / 65535)
    <out_root>/<subset>/meta/<name>.json               alignment, residuals, gains, repeat check, crop
    <out_root>/<subset>/registration_summary.json      one line per scene of this run

``severity/`` and ``meta/`` are not layer folders and are ignored by the loader.  The subset name must not be
(or start with) ``sir2``, ``real20`` or ``nature``: the public test sets are never written to.

All geometry is estimated at the working size (``--max-side``, default 1024 px on the longer side; 0 =
native).  The frames are warped at native resolution in linear light and area-averaged down afterwards, so
the registered layers are not blurred by the resampling.

    .venv/bin/python scripts/register_capture.py data/capture_raw                      # -> data/real/captured
    .venv/bin/python scripts/register_capture.py data/capture_raw --subset captured_b --max-side 0
    .venv/bin/python scripts/run_real_eval.py --subsets captured                       # evaluate afterwards
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsgar.preprocessing import linear_to_srgb, srgb_to_linear  # noqa: E402
from rsgar.real_data import IMG_EXT, natural_key, read_rgb, scaled_size  # noqa: E402
from rsgar.severity_target import DEFAULT_PARAMS, pair_severity_target  # noqa: E402

FRAMES = ("mixture", "transmission", "reflection")
REPEAT = "repeat"
REPEAT_OF = "transmission"                      # the first frame of the protocol's sequence
RESERVED_SUBSETS = ("sir2", "real20", "nature")
DEFAULT_SUBSET = "captured"
DEFAULT_MAX_SIDE = 1024
MAX_WORKERS_CAP = 4
MOTIONS = ("translation", "euclidean", "affine", "homography")
_CV_MOTION = {"translation": cv2.MOTION_TRANSLATION, "euclidean": cv2.MOTION_EUCLIDEAN,
              "affine": cv2.MOTION_AFFINE, "homography": cv2.MOTION_HOMOGRAPHY}
SATURATION = 0.98                               # encoded value from which a pixel is left out of the gain fit
# repeat-frame thresholds (docs/CAPTURE_PROTOCOL.md, section 6)
REPEAT_MAX_SHIFT = 0.5                          # pixels at the working size
REPEAT_MAX_GAIN = 0.03                          # |ratio - 1| of the linear-light level
REPEAT_MAX_DIFF = 2.0                           # mean absolute difference, 8-bit levels


class CaptureError(RuntimeError):
    """A scene cannot be registered (missing frame, size mismatch, failed alignment)."""


# ==========================================================================
# naming and safety
# ==========================================================================
def validate_subset(subset: str, out_root: os.PathLike) -> Path:
    """The output folder of ``subset`` under ``out_root``, or ``ValueError``.

    The name is a single path component of letters, digits, ``-`` and ``_`` that starts with a letter or
    digit and is not, and does not start with, ``sir2``, ``real20`` or ``nature`` (any case).  The resolved
    folder must lie directly under the resolved root (a symbolic link cannot redirect it into a public set)."""
    name = str(subset)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError(f"subset name {name!r} must consist of letters, digits, '-' and '_' and start with a "
                         "letter or digit")
    low = name.lower()
    if any(low == r or low.startswith(r) for r in RESERVED_SUBSETS):
        raise ValueError(f"subset name {name!r} is reserved: the public test sets {list(RESERVED_SUBSETS)} are "
                         "never written to")
    root = Path(out_root).resolve()
    out = (Path(out_root) / name).resolve()
    if out.parent != root or out.name.lower() != low:
        raise ValueError(f"output folder {out} is not the folder {name!r} directly under {root}")
    return Path(out_root) / name


def find_frames(scene_dir: os.PathLike) -> Dict[str, Path]:
    """``frame -> path`` for the image files of a scene folder whose stem is one of ``mixture``,
    ``transmission``, ``reflection``, ``repeat`` (case-insensitive; first extension in ``IMG_EXT`` order wins)."""
    rank = {e: i for i, e in enumerate(IMG_EXT)}
    out: Dict[str, Path] = {}
    files = [p for p in Path(scene_dir).iterdir() if p.is_file() and p.suffix.lower() in rank
             and not p.name.startswith((".", "_"))]
    for p in sorted(files, key=lambda q: (rank[q.suffix.lower()], q.name)):
        stem = p.stem.lower()
        if stem in FRAMES + (REPEAT,) and stem not in out:
            out[stem] = p
    return out


def list_scenes(raw_root: os.PathLike, only: Optional[Sequence[str]] = None) -> List[Path]:
    """Scene folders under ``raw_root`` (not hidden, containing at least one known frame), natural order."""
    root = Path(raw_root)
    if not root.is_dir():
        raise FileNotFoundError(f"raw capture folder {root} does not exist")
    dirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith((".", "_")) and find_frames(d)]
    if only:
        want = set(only)
        missing = want - {d.name for d in dirs}
        if missing:
            raise ValueError(f"scene(s) {sorted(missing)} not found under {root}")
        dirs = [d for d in dirs if d.name in want]
    return sorted(dirs, key=lambda d: natural_key(d.name))


# ==========================================================================
# image helpers
# ==========================================================================
def load_frame(path: os.PathLike, input_linear: bool = False) -> np.ndarray:
    """A frame as *linear-light* float32 RGB in ``[0, 1]`` (``H x W x 3``)."""
    img = read_rgb(path)
    return np.clip(img, 0, 1).astype(np.float32) if input_linear else srgb_to_linear(img)


def luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def reg_image(lin: np.ndarray) -> np.ndarray:
    """Single-channel image used for registration: luminance of the sRGB-encoded frame."""
    return luma(linear_to_srgb(lin))


def area_resize(img: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    h, w = size_hw
    if img.shape[:2] == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def scale_matrix(native_hw: Tuple[int, int], work_hw: Tuple[int, int]) -> np.ndarray:
    """3 x 3 map from native pixel coordinates to working-size pixel coordinates (pixel centres at integers;
    area resizing maps ``x + 0.5`` to ``s (x + 0.5)``)."""
    sy, sx = work_hw[0] / native_hw[0], work_hw[1] / native_hw[1]
    return np.array([[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5], [0.0, 0.0, 1.0]])


def warp(img: np.ndarray, h: np.ndarray, interpolation: int = cv2.INTER_CUBIC) -> np.ndarray:
    """Bring the moving image into the template frame: ``out(x) = img(H x)`` (``H``: template -> moving)."""
    hh, ww = img.shape[:2]
    out = cv2.warpPerspective(img, np.asarray(h, np.float64), (ww, hh),
                              flags=interpolation + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0)
    return out


def valid_mask(shape_hw: Tuple[int, int], h: np.ndarray) -> np.ndarray:
    """Float mask of the template pixels that the warped moving image covers (1 inside, 0 outside)."""
    ones = np.ones(shape_hw, np.float32)
    return warp(ones, h, cv2.INTER_LINEAR)


def corner_shift(h: np.ndarray, shape_hw: Tuple[int, int], ref: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Displacement of the four image corners under ``H`` relative to ``ref`` (default: identity), in pixels."""
    hh, ww = shape_hw
    pts = np.array([[0, 0, 1], [ww - 1, 0, 1], [0, hh - 1, 1], [ww - 1, hh - 1, 1]], np.float64).T

    def proj(m):
        q = np.asarray(m, np.float64) @ pts
        return q[:2] / q[2]
    d = np.linalg.norm(proj(h) - proj(np.eye(3) if ref is None else ref), axis=0)
    return {"mean": float(d.mean()), "max": float(d.max())}


def zncc(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Zero-mean normalised cross-correlation of two single-channel images (inside ``mask``)."""
    x, y = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if mask is not None:
        m = np.asarray(mask) > 0.999
        if m.sum() < 16:
            return float("nan")
        x, y = x[m], y[m]
    x, y = x - x.mean(), y - y.mean()
    den = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return float((x * y).sum() / den) if den > 1e-12 else float("nan")


def common_valid_crop(valid: np.ndarray, margin: int = 0) -> Tuple[int, int, int, int]:
    """``(y0, y1, x0, x1)`` of an axis-aligned rectangle inside the boolean mask ``valid``.

    The rectangle starts as the whole image and loses, one line at a time, the border with the largest share
    of invalid pixels until its four borders are valid.  For the convex valid region of a homography this
    makes the whole rectangle valid.  ``margin`` further pixels are removed on every side."""
    v = np.asarray(valid, bool)
    y0, y1, x0, x1 = 0, v.shape[0], 0, v.shape[1]
    while y1 - y0 > 1 and x1 - x0 > 1:
        bad = (1.0 - v[y0, x0:x1].mean(), 1.0 - v[y1 - 1, x0:x1].mean(),
               1.0 - v[y0:y1, x0].mean(), 1.0 - v[y0:y1, x1 - 1].mean())
        k = int(np.argmax(bad))
        if bad[k] <= 0.0:
            break
        if k == 0:
            y0 += 1
        elif k == 1:
            y1 -= 1
        elif k == 2:
            x0 += 1
        else:
            x1 -= 1
    m = max(0, int(margin))
    y0, y1, x0, x1 = y0 + m, y1 - m, x0 + m, x1 - m
    if y1 - y0 < 16 or x1 - x0 < 16 or not v[y0:y1, x0:x1].all():
        raise CaptureError("no common valid area is left after the alignment")
    return y0, y1, x0, x1


def write_png(path: os.PathLike, img: np.ndarray, bits: int = 8) -> None:
    """Float ``[0, 1]`` RGB or grey image -> 8- or 16-bit PNG."""
    scale, dtype = (255, np.uint8) if bits == 8 else (65535, np.uint16)
    arr = np.round(np.clip(img, 0, 1) * scale).astype(dtype)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), arr):
        raise OSError(f"cannot write {path}")


# ==========================================================================
# alignment
# ==========================================================================
def _to_cv_warp(h: np.ndarray, motion: str) -> np.ndarray:
    h = np.asarray(h, np.float64) / h[2, 2]
    return h.astype(np.float32) if motion == "homography" else h[:2].astype(np.float32)


def _from_cv_warp(w: np.ndarray) -> np.ndarray:
    h = np.eye(3)
    h[:w.shape[0]] = np.asarray(w, np.float64)
    return h


def _project_to_motion(h: np.ndarray, motion: str) -> np.ndarray:
    """Start value of a simpler motion model from a 3 x 3 matrix (keeps what the model can express)."""
    h = np.asarray(h, np.float64) / h[2, 2]
    if motion == "homography":
        return h
    out = np.eye(3)
    out[:2] = h[:2]
    if motion == "affine":
        return out
    if motion == "translation":
        out[:2, :2] = np.eye(2)
        return out
    u, _, vt = np.linalg.svd(out[:2, :2])                       # euclidean: nearest rotation
    r = u @ vt
    if np.linalg.det(r) < 0:
        r = u @ np.diag([1.0, -1.0]) @ vt
    out[:2, :2] = r
    return out


def ecc_align(template: np.ndarray, moving: np.ndarray, motion: str = "homography", max_levels: int = 5,
              min_side: int = 48, iterations: int = 200, eps: float = 1e-7,
              init: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Coarse-to-fine ECC fit.  Returns ``(H, info)`` with ``H`` (3 x 3) mapping template pixel coordinates to
    coordinates of ``moving`` (``warp(moving, H)`` is aligned with ``template``).

    The pyramid is halved while the shorter side stays ``>= min_side`` (at most ``max_levels`` levels).  The
    coarsest level fits a translation and every finer level one model further up the list translation ->
    euclidean -> affine -> homography until ``motion`` is reached, so the high-order parameters are only
    estimated where the image has enough pixels.  Raises ``cv2.error`` when a level does not converge."""
    if motion not in MOTIONS:
        raise ValueError(f"motion must be one of {MOTIONS}, got {motion!r}")
    t, m = np.ascontiguousarray(template, np.float32), np.ascontiguousarray(moving, np.float32)
    if t.shape != m.shape or t.ndim != 2:
        raise ValueError("ecc_align needs two single-channel images of equal size")
    pyr = [(t, m)]
    while len(pyr) < max_levels and min(pyr[-1][0].shape) // 2 >= min_side:
        pyr.append((cv2.pyrDown(pyr[-1][0]), cv2.pyrDown(pyr[-1][1])))
    n = len(pyr)
    top = MOTIONS.index(motion)
    s_up, s_dn = np.diag([2.0, 2.0, 1.0]), np.diag([0.5, 0.5, 1.0])
    h = np.eye(3) if init is None else np.asarray(init, np.float64).copy()
    for _ in range(n - 1):                                       # bring the start value to the coarsest level
        h = s_dn @ h @ s_up
    cc, used = float("nan"), []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, int(iterations), float(eps))
    for level in range(n - 1, -1, -1):
        model = MOTIONS[min(top, (n - 1) - level)] if n > 1 else motion
        if level == 0:
            model = motion
        tl, ml = pyr[level]
        w0 = _to_cv_warp(_project_to_motion(h, model) if model != motion else h, model)
        cc, w = cv2.findTransformECC(tl, ml, w0, _CV_MOTION[model], criteria, None, 5)
        h = _from_cv_warp(w)
        used.append(model)
        if level > 0:
            h = s_up @ h @ s_dn
    return h / h[2, 2], {"method": "ecc", "motion": motion, "levels": n, "level_models": used, "ecc_cc": float(cc)}


def feature_align(template: np.ndarray, moving: np.ndarray, motion: str = "homography", ratio: float = 0.75,
                  ransac_px: float = 2.0, min_inliers: int = 12) -> Tuple[np.ndarray, Dict[str, Any]]:
    """SIFT + ratio test + RANSAC fit of ``motion`` (the fallback of :func:`ecc_align`, same convention for
    ``H``).  Raises :class:`CaptureError` when there are too few matches or inliers."""
    if motion not in MOTIONS:
        raise ValueError(f"motion must be one of {MOTIONS}, got {motion!r}")

    def u8(x):
        return np.clip(np.round(np.asarray(x, np.float32) * 255.0), 0, 255).astype(np.uint8)
    sift = cv2.SIFT_create(nfeatures=4000)
    kt, dt = sift.detectAndCompute(u8(template), None)
    km, dm = sift.detectAndCompute(u8(moving), None)
    if dt is None or dm is None or len(kt) < min_inliers or len(km) < min_inliers:
        raise CaptureError("feature alignment: too few keypoints")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dt, dm, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < min_inliers:
        raise CaptureError(f"feature alignment: only {len(good)} matches pass the ratio test")
    src = np.float32([kt[g.queryIdx].pt for g in good])          # template points
    dst = np.float32([km[g.trainIdx].pt for g in good])          # the same points in the moving image
    if motion == "homography":
        hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    elif motion == "affine":
        a, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_px)
        hm = None if a is None else _from_cv_warp(a)
    elif motion == "euclidean":
        a, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_px)
        hm = None if a is None else _project_to_motion(_from_cv_warp(a), "euclidean")
    else:
        d = dst - src
        med = np.median(d, axis=0)
        inl = (np.linalg.norm(d - med, axis=1) < ransac_px).astype(np.uint8)[:, None]
        hm = np.eye(3)
        hm[:2, 2] = d[inl.ravel() > 0].mean(axis=0) if inl.any() else med
    n_in = int(np.sum(inl)) if inl is not None else 0
    if hm is None or n_in < min_inliers:
        raise CaptureError(f"feature alignment: {n_in} RANSAC inliers (need {min_inliers})")
    hm = np.asarray(hm, np.float64)
    return hm / hm[2, 2], {"method": "features", "motion": motion, "matches": len(good), "inliers": n_in}


def align(template: np.ndarray, moving: np.ndarray, method: str = "auto", motion: str = "homography",
          max_shift_frac: float = 0.05, tolerance: float = 1e-3,
          init: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Estimate ``H`` (template -> moving) with ``method`` in ``auto | ecc | features``.  ``init`` is the start
    value of the ECC fit (a previous estimate that is being refined).

    Every candidate is scored by the zero-mean correlation of the template with the warped moving image
    inside the commonly valid area.  A candidate is admissible when its largest corner displacement is at
    most ``max_shift_frac`` of the longer side and its score is not below the unregistered score by more than
    ``tolerance``.  ``auto`` tries ECC, then the feature fit when ECC failed or is not admissible, and returns
    the admissible candidate with the best score.  With no admissible candidate the identity is returned and
    ``info["status"]`` is ``"identity"`` (the caller decides whether that is acceptable)."""
    if method not in ("auto", "ecc", "features"):
        raise ValueError(f"method must be auto, ecc or features, got {method!r}")
    shape = template.shape[:2]
    limit = max_shift_frac * max(shape)
    base = zncc(template, moving)
    tried: List[Dict[str, Any]] = []
    best: Optional[Tuple[float, np.ndarray, Dict[str, Any]]] = None
    for name in (("ecc", "features") if method == "auto" else (method,)):
        try:
            h, info = (ecc_align(template, moving, motion, init=init) if name == "ecc"
                       else feature_align(template, moving, motion))
        except (cv2.error, CaptureError, np.linalg.LinAlgError) as err:
            tried.append({"method": name, "error": str(err).strip().splitlines()[-1][:200]})
            continue
        shift = corner_shift(h, shape)
        score = zncc(template, warp(moving, h, cv2.INTER_LINEAR), valid_mask(shape, h))
        ok = bool(np.isfinite(score) and shift["max"] <= limit and (not np.isfinite(base) or score >= base - tolerance))
        tried.append({**info, "zncc": score, "corner_shift_px": shift, "admissible": ok})
        if ok and (best is None or score > best[0]):
            best = (score, h, info)
        if ok and method == "auto":
            break                                              # ECC is good: no need for the fallback
    if best is None:
        return np.eye(3), {"status": "identity", "method": "identity", "zncc_before": base, "zncc_after": base,
                           "corner_shift_px": {"mean": 0.0, "max": 0.0}, "candidates": tried}
    score, h, info = best
    return h, {"status": "ok", **info, "zncc_before": base, "zncc_after": score,
               "corner_shift_px": corner_shift(h, shape), "candidates": tried}


# ==========================================================================
# exposure
# ==========================================================================
def fit_gains(i_lin: np.ndarray, t_lin: np.ndarray, r_lin: Optional[np.ndarray], valid: Optional[np.ndarray] = None,
              per_channel: bool = False, iterations: int = 30, huber_k: float = 1.345) -> Dict[str, Any]:
    """Robust fit of ``I ~ a T + b R`` in linear light (Huber weights, iteratively reweighted least squares).

    ``valid`` masks pixels (``H x W`` bool); pixels with a (near-)saturated value in any frame are left out.
    ``per_channel`` fits each colour channel on its own (tinted glass); otherwise one pair of gains for all
    channels.  Without ``r_lin``, or when the reflection carries too little signal to determine ``b``
    (``reflection_weak``), ``b`` is fixed at 1.  Returns ``{"transmission": a, "reflection": b, ...}`` with
    floats, or lists of three floats for ``per_channel``."""
    sat = float(srgb_to_linear(np.float32(SATURATION)))
    stack = [i_lin, t_lin] + ([r_lin] if r_lin is not None else [])
    keep = np.ones(i_lin.shape[:2], bool) if valid is None else np.asarray(valid, bool).copy()
    for x in stack:
        keep &= np.asarray(x).reshape(x.shape[0], x.shape[1], -1).max(axis=2) < sat
    if keep.sum() < 100:
        raise CaptureError("gain fit: fewer than 100 unsaturated pixels in the common area")

    def one(y: np.ndarray, t: np.ndarray, r: Optional[np.ndarray]) -> Tuple[float, float, float, bool]:
        y, t = y.astype(np.float64), t.astype(np.float64)
        r = None if r is None else r.astype(np.float64)
        weak = r is None or float(np.mean(r * r)) < 1e-6 or float(r.std()) < 1e-4
        w = np.ones_like(y)
        a, b, scale = 1.0, 1.0, 0.0
        for _ in range(int(iterations)):
            if weak:
                rr = 0.0 if r is None else r
                a_new, b_new = float(np.sum(w * t * (y - rr)) / max(np.sum(w * t * t), 1e-12)), 1.0
            else:
                g = np.array([[np.sum(w * t * t), np.sum(w * t * r)], [np.sum(w * t * r), np.sum(w * r * r)]])
                rhs = np.array([np.sum(w * t * y), np.sum(w * r * y)])
                if np.linalg.cond(g) > 1e8:
                    weak = True
                    continue
                a_new, b_new = (float(v) for v in np.linalg.solve(g, rhs))
            e = y - a_new * t - (b_new * r if r is not None else 0.0)
            scale = 1.4826 * float(np.median(np.abs(e - np.median(e)))) + 1e-6
            w = np.minimum(1.0, huber_k * scale / np.maximum(np.abs(e), 1e-12))
            done = abs(a_new - a) < 1e-6 and abs(b_new - b) < 1e-6
            a, b = a_new, b_new
            if done:
                break
        return a, b, scale, weak

    def cols(x: Optional[np.ndarray], c: Optional[int]) -> Optional[np.ndarray]:
        if x is None:
            return None
        return x[keep].ravel() if c is None else x[..., c][keep]

    if per_channel:
        fits = [one(cols(i_lin, c), cols(t_lin, c), cols(r_lin, c)) for c in range(i_lin.shape[2])]
        a, b = [f[0] for f in fits], [f[1] for f in fits]
        scale, weak = float(np.mean([f[2] for f in fits])), any(f[3] for f in fits)
    else:
        a, b, scale, weak = one(cols(i_lin, None), cols(t_lin, None), cols(r_lin, None))
    if np.min(a) <= 0.05 or np.min(b) <= 0.05:
        raise CaptureError(f"gain fit: implausible gains (transmission {a}, reflection {b})")
    return {"transmission": a, "reflection": b, "per_channel": bool(per_channel), "reflection_weak": bool(weak),
            "n_pixels": int(keep.sum()), "residual_scale_linear": scale}


def _apply_gain(lin: np.ndarray, g) -> np.ndarray:
    return np.clip(lin * np.asarray(g, np.float32), 0.0, 1.0).astype(np.float32)


# ==========================================================================
# repeat-frame check
# ==========================================================================
def repeat_check(first_lin: np.ndarray, repeat_lin: np.ndarray, max_shift: float = REPEAT_MAX_SHIFT,
                 max_gain: float = REPEAT_MAX_GAIN, max_diff: float = REPEAT_MAX_DIFF) -> Dict[str, Any]:
    """Compare the re-shot first frame with the first frame (both linear light, working size).

    * ``shift_px`` – translation between the two (ECC, translation model; phase correlation when ECC fails);
    * ``gain`` – robust ratio of the linear-light levels (median of the per-pixel ratio over well-exposed
      pixels): exposure or lighting drift;
    * ``mean_abs_diff_levels`` – mean absolute difference of the sRGB frames in 8-bit levels, as shot.

    ``passed`` is true when ``shift_px <= max_shift``, ``|gain - 1| <= max_gain`` and
    ``mean_abs_diff_levels <= max_diff``."""
    if first_lin.shape != repeat_lin.shape:
        return {"status": "failed", "passed": False, "reason": "repeat frame has a different size"}
    a, b = reg_image(first_lin), reg_image(repeat_lin)
    try:
        h, _ = ecc_align(a, b, "translation")
        dx, dy, how = float(h[0, 2]), float(h[1, 2]), "ecc"
    except cv2.error:
        (dx, dy), _ = cv2.phaseCorrelate(a.astype(np.float64), b.astype(np.float64))
        how = "phase_correlation"
    shift = math.hypot(dx, dy)
    la, lb = luma(first_lin), luma(repeat_lin)
    sat = float(srgb_to_linear(np.float32(SATURATION)))
    ok = (la > 0.02) & (la < sat) & (lb < sat)
    gain = float(np.median(lb[ok] / la[ok])) if ok.sum() >= 100 else float("nan")
    diff = float(np.mean(np.abs(linear_to_srgb(first_lin) - linear_to_srgb(repeat_lin))) * 255.0)
    reasons = []
    if not shift <= max_shift:
        reasons.append(f"shift {shift:.2f} px > {max_shift:g} px (camera or tripod moved)")
    if not abs(gain - 1.0) <= max_gain:
        reasons.append(f"level ratio {gain:.3f} differs from 1 by more than {max_gain:g} (light or exposure changed)")
    if not diff <= max_diff:
        reasons.append(f"mean absolute difference {diff:.2f} levels > {max_diff:g} (scene content changed)")
    return {"status": "passed" if not reasons else "failed", "passed": not reasons, "shift_px": shift,
            "shift_xy_px": [dx, dy], "shift_method": how, "gain": gain, "mean_abs_diff_levels": diff,
            "thresholds": {"max_shift_px": max_shift, "max_gain_deviation": max_gain, "max_diff_levels": max_diff},
            "reasons": reasons}


# ==========================================================================
# one scene
# ==========================================================================
def _levels(a_lin: np.ndarray, b_lin: np.ndarray, sl=None) -> Dict[str, float]:
    """Residual between two linear-light images, in 8-bit sRGB levels (inside the slice ``sl``)."""
    x, y = linear_to_srgb(np.clip(a_lin, 0, 1)), linear_to_srgb(np.clip(b_lin, 0, 1))
    if sl is not None:
        x, y = x[sl], y[sl]
    d = (x - y) * 255.0
    return {"mean_abs_levels": float(np.mean(np.abs(d))), "rms_levels": float(np.sqrt(np.mean(d * d)))}


def register_scene(scene_dir: os.PathLike, *, method: str = "auto", motion: str = "homography",
                   reflection_motion: str = "translation",
                   max_side: Optional[int] = DEFAULT_MAX_SIDE, input_linear: bool = False,
                   align_reflection: bool = True, normalise_gain: bool = True, per_channel_gain: bool = False,
                   refine_iterations: int = 2, crop_margin: int = 2, max_shift_frac: float = 0.05,
                   repeat_max_shift: float = REPEAT_MAX_SHIFT, repeat_max_gain: float = REPEAT_MAX_GAIN,
                   repeat_max_diff: float = REPEAT_MAX_DIFF, require_repeat: bool = False,
                   severity_params: Optional[Mapping[str, Any]] = None, bits: int = 8) -> Dict[str, Any]:
    """Register one scene folder.  Returns ``{"mixture", "transmission", "reflection", "severity", "meta"}``:
    sRGB float32 images of the cropped common area (already rounded to the ``bits``-bit grid of the files, so
    that the severity map belongs to exactly the pixels that are written), the severity map and the per-scene
    record.  Raises :class:`CaptureError` when a frame is missing, sizes differ or the transmission cannot be
    aligned."""
    scene_dir = Path(scene_dir)
    frames = find_frames(scene_dir)
    missing = [f for f in FRAMES if f not in frames]
    if missing:
        raise CaptureError(f"missing frame(s) {missing} in {scene_dir}")
    i_nat, t_nat, r_nat = (load_frame(frames[f], input_linear) for f in FRAMES)
    if not (i_nat.shape == t_nat.shape == r_nat.shape):
        raise CaptureError(f"frame sizes differ: mixture {i_nat.shape[:2]}, transmission {t_nat.shape[:2]}, "
                           f"reflection {r_nat.shape[:2]}")
    native = (int(i_nat.shape[0]), int(i_nat.shape[1]))
    work = scaled_size(*native, max_side)
    a_mat = scale_matrix(native, work)
    a_inv = np.linalg.inv(a_mat)
    i_w, t_w, r_w = (np.clip(area_resize(x, work), 0, 1) for x in (i_nat, t_nat, r_nat))

    # ---- repeat-frame check (first frame = transmission)
    if REPEAT in frames:
        rep = load_frame(frames[REPEAT], input_linear)
        rep_w = area_resize(rep, work) if rep.shape == t_nat.shape else rep
        check = repeat_check(t_w, rep_w, repeat_max_shift, repeat_max_gain, repeat_max_diff)
        check["compared_with"] = REPEAT_OF
        del rep, rep_w
    else:
        check = {"status": "missing", "passed": not require_repeat, "compared_with": REPEAT_OF,
                 "reasons": ["no repeat frame in the scene folder"]}

    # ---- transmission -> mixture
    reg_i = reg_image(i_w)
    h_t, info_t = align(reg_i, reg_image(t_w), method, motion, max_shift_frac)
    if info_t["status"] != "ok":
        raise CaptureError(f"transmission could not be aligned to the mixture ({info_t['candidates']})")
    t_al = np.clip(warp(t_w, h_t, cv2.INTER_LINEAR), 0, 1)
    v_t = valid_mask(work, h_t) > 0.999

    # ---- first gain estimate (reflection not yet aligned), then reflection -> residual
    small = scaled_size(*work, 256)
    sm = lambda x: area_resize(np.ascontiguousarray(x, np.float32), small)          # noqa: E731
    vs = lambda v: area_resize(v.astype(np.float32), small) > 0.999                 # noqa: E731
    g0 = fit_gains(sm(i_w), sm(t_al), sm(r_w), vs(v_t), per_channel_gain)
    if align_reflection:
        resid = np.clip(i_w - _apply_gain(t_al, g0["transmission"]), 0, 1)
        resid[~v_t] = 0
        h_r, info_r = align(reg_image(resid), reg_image(r_w), method, reflection_motion, max_shift_frac)
    else:
        h_r, info_r = np.eye(3), {"status": "identity", "method": "none (--no-align-reflection)",
                                  "corner_shift_px": {"mean": 0.0, "max": 0.0}}
    r_al = np.clip(warp(r_w, h_r, cv2.INTER_LINEAR), 0, 1)
    v_all = v_t & (valid_mask(work, h_r) > 0.999)
    gains = fit_gains(sm(i_w), sm(t_al), sm(r_al), vs(v_all), per_channel_gain)

    # ---- refinement: each layer is re-registered against the mixture minus the other layer, so that the
    #      other layer no longer acts as clutter (a strong reflection biases the first fit by a fraction of a
    #      pixel).  A refined estimate replaces the previous one only when its correlation is not lower.
    refinement = []
    for _ in range(max(0, int(refine_iterations))):
        tmpl_t = reg_image(np.clip(i_w - _apply_gain(r_al, gains["reflection"]), 0, 1))
        cand, info = align(tmpl_t, reg_image(t_w), method, motion, max_shift_frac, init=h_t)
        old = zncc(tmpl_t, reg_image(t_al), v_t)
        step = {"transmission_zncc": [old, info.get("zncc_after")], "transmission_updated": False,
                "reflection_updated": False}
        if info["status"] == "ok" and info["zncc_after"] >= old:
            step["transmission_updated"] = True
            step["transmission_change_px"] = corner_shift(cand, work, ref=h_t)["max"]
            h_t, info_t = cand, {**info, "zncc_before": info_t["zncc_before"], "refined": True}
            t_al = np.clip(warp(t_w, h_t, cv2.INTER_LINEAR), 0, 1)
            v_t = valid_mask(work, h_t) > 0.999
        if align_reflection:
            resid = np.clip(i_w - _apply_gain(t_al, gains["transmission"]), 0, 1)
            resid[~v_t] = 0
            tmpl_r = reg_image(resid)
            cand, info = align(tmpl_r, reg_image(r_w), method, reflection_motion, max_shift_frac, init=h_r)
            old = zncc(tmpl_r, reg_image(r_al), valid_mask(work, h_r))
            step["reflection_zncc"] = [old, info.get("zncc_after")]
            if info["status"] == "ok" and info["zncc_after"] >= old:
                step["reflection_updated"] = True
                step["reflection_change_px"] = corner_shift(cand, work, ref=h_r)["max"]
                h_r, info_r = cand, {**info, "zncc_before": info_r.get("zncc_before", info["zncc_before"]),
                                     "refined": True}
                r_al = np.clip(warp(r_w, h_r, cv2.INTER_LINEAR), 0, 1)
        v_all = v_t & (valid_mask(work, h_r) > 0.999)
        gains = fit_gains(sm(i_w), sm(t_al), sm(r_al), vs(v_all), per_channel_gain)
        refinement.append(step)
    gains["first_pass"] = {"transmission": g0["transmission"], "reflection": g0["reflection"]}
    gains["applied"] = bool(normalise_gain)
    g_t, g_r = (gains["transmission"], gains["reflection"]) if normalise_gain else (1.0, 1.0)

    # ---- final layers: warp at native resolution in linear light, then area-average to the working size
    if work != native:
        hn_t, hn_r = a_inv @ h_t @ a_mat, a_inv @ h_r @ a_mat
        t_fin = area_resize(np.clip(warp(t_nat, hn_t), 0, 1), work)
        r_fin = area_resize(np.clip(warp(r_nat, hn_r), 0, 1), work)
        v_fin = (area_resize(valid_mask(native, hn_t), work) > 0.999) & (area_resize(valid_mask(native, hn_r), work) > 0.999)
    else:
        t_fin, r_fin = np.clip(warp(t_w, h_t), 0, 1), np.clip(warp(r_w, h_r), 0, 1)
        v_fin = v_all
    del i_nat, t_nat, r_nat
    y0, y1, x0, x1 = common_valid_crop(v_fin & v_all, crop_margin)
    sl = (slice(y0, y1), slice(x0, x1))
    q = float(255 if int(bits) == 8 else 65535)
    quant = lambda lin: (np.round(linear_to_srgb(lin) * q) / q).astype(np.float32)   # noqa: E731
    i_out = quant(i_w[sl])
    t_out, r_out = quant(_apply_gain(t_fin[sl], g_t)), quant(_apply_gain(r_fin[sl], g_r))

    # ---- residuals of the image-formation model I = a T + b R, before and after
    before = _levels(i_w, np.clip(t_w + r_w, 0, 1), sl)                       # as shot: no alignment, unit gains
    after = _levels(i_w[sl], np.clip(_apply_gain(t_fin[sl], gains["transmission"])
                                     + _apply_gain(r_fin[sl], gains["reflection"]), 0, 1))
    sev_params = dict(severity_params or {})
    sev = pair_severity_target(i_out, t_out, **sev_params)

    def as_list(g):
        return [float(v) for v in g] if isinstance(g, (list, tuple, np.ndarray)) else float(g)
    warn = []
    for name, g, lo, hi in (("transmission", gains["transmission"], 0.7, 1.3),
                            ("reflection", gains["reflection"], 0.7, 1.3)):
        if np.min(g) < lo or np.max(g) > hi:
            warn.append(f"{name} gain {as_list(g)} outside [{lo}, {hi}]: exposure, ISO or white balance was "
                        "probably not locked")
    if gains["reflection_weak"]:
        warn.append("reflection frame carries too little signal: its gain was fixed at 1")
    if align_reflection and info_r.get("status") != "ok":
        warn.append("reflection registration was not better than the unregistered frame: identity kept")
    meta: Dict[str, Any] = {
        "scene": scene_dir.name,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": "scripts/register_capture.py",
        "inputs": {k: frames[k].name for k in sorted(frames)},
        "input_linear": bool(input_linear),
        "native_shape": list(native), "working_shape": list(work), "output_shape": [y1 - y0, x1 - x0],
        "crop": {"y0": y0, "y1": y1, "x0": x0, "x1": x1, "margin": int(crop_margin),
                 "note": "in working-size pixels of the mixture frame"},
        "alignment": {
            "convention": "H maps mixture pixel coordinates (working size, before the crop) to coordinates of the "
                          "moving frame",
            "transmission": {**{k: v for k, v in info_t.items() if k != "candidates"},
                             "homography": h_t.tolist(), "candidates": info_t.get("candidates", [])},
            "reflection": {**{k: v for k, v in info_r.items() if k != "candidates"},
                           "homography": h_r.tolist(), "candidates": info_r.get("candidates", []),
                           "template": "residual I - a T (linear light), re-encoded"},
            "refinement": refinement,
        },
        "gains": {**{k: v for k, v in gains.items() if k not in ("transmission", "reflection", "first_pass")},
                  "transmission": as_list(gains["transmission"]), "reflection": as_list(gains["reflection"]),
                  "first_pass": {k: as_list(v) for k, v in gains["first_pass"].items()},
                  "model": "I ~ a T + b R in linear light, Huber IRLS; the written layers are a T and b R"},
        "residuals": {"definition": "sRGB(I) - sRGB(a T + b R) inside the crop, 8-bit levels",
                      "before_registration": before, "after_registration": after},
        "repeat_check": check,
        "severity": {"target": "rsgar.severity_target.pair_severity_target", "params": sev_params or "defaults",
                     "default_params": dict(DEFAULT_PARAMS), "mean": float(sev.mean()),
                     "share_above_0.25": float((sev > 0.25).mean()), "share_above_0.60": float((sev > 0.60).mean())},
        "warnings": warn,
    }
    return {"mixture": i_out, "transmission": t_out, "reflection": r_out, "severity": sev, "meta": meta}


def write_scene(result: Mapping[str, Any], out_dir: os.PathLike, name: str, bits: int = 8) -> Dict[str, str]:
    """Write one registered scene into the subset folder ``out_dir`` (loader layout + severity + meta)."""
    out_dir = Path(out_dir)
    paths = {layer: out_dir / layer / f"{name}.png" for layer in FRAMES}
    for layer, p in paths.items():
        write_png(p, result[layer], bits)
    paths["severity"] = out_dir / "severity" / f"{name}.png"
    write_png(paths["severity"], result["severity"], 16)
    paths["meta"] = out_dir / "meta" / f"{name}.json"
    paths["meta"].parent.mkdir(parents=True, exist_ok=True)
    with open(paths["meta"], "w") as f:
        json.dump(_clean(result["meta"]), f, indent=2, allow_nan=False)
        f.write("\n")
    return {k: str(v) for k, v in paths.items()}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _process(task: Tuple[str, str, Dict[str, Any], bool, bool, int]) -> Dict[str, Any]:
    """Worker: register one scene and write it.  Returns the summary line of the scene."""
    scene_dir, out_dir, kwargs, overwrite, keep_failed, bits = task
    cv2.setNumThreads(1)
    name = Path(scene_dir).name
    line: Dict[str, Any] = {"scene": name}
    exists = [layer for layer in FRAMES if (Path(out_dir) / layer / f"{name}.png").exists()]
    if exists and not overwrite:
        return {**line, "status": "skipped", "reason": "already registered (use --overwrite)"}
    try:
        res = register_scene(scene_dir, **kwargs)
    except (CaptureError, FileNotFoundError, cv2.error) as err:
        return {**line, "status": "failed", "reason": str(err).strip().splitlines()[-1][:300]}
    meta = res["meta"]
    check = meta["repeat_check"]
    line.update({"output_shape": meta["output_shape"],
                 "transmission_shift_px": meta["alignment"]["transmission"]["corner_shift_px"]["max"],
                 "reflection_shift_px": meta["alignment"]["reflection"]["corner_shift_px"]["max"],
                 "transmission_gain": meta["gains"]["transmission"], "reflection_gain": meta["gains"]["reflection"],
                 "residual_levels_before": meta["residuals"]["before_registration"]["mean_abs_levels"],
                 "residual_levels_after": meta["residuals"]["after_registration"]["mean_abs_levels"],
                 "repeat_check": check["status"], "severity_mean": meta["severity"]["mean"],
                 "warnings": meta["warnings"]})
    if not check["passed"] and not keep_failed:
        return {**line, "status": "rejected", "reason": "repeat-frame check: " + "; ".join(check["reasons"])}
    meta["status"] = "ok" if check["passed"] else "kept although the repeat-frame check failed"
    write_scene(res, out_dir, name, bits)
    return {**line, "status": "ok" if check["passed"] else "kept_failed_repeat"}


def run(raw_root: os.PathLike, out_root: os.PathLike = ROOT / "data" / "real", subset: str = DEFAULT_SUBSET,
        scenes: Optional[Sequence[str]] = None, workers: int = 1, overwrite: bool = False,
        keep_failed: bool = False, bits: int = 8, **kwargs: Any) -> Dict[str, Any]:
    """Register every scene under ``raw_root`` into ``<out_root>/<subset>``; ``kwargs`` go to
    :func:`register_scene`.  Returns (and writes as ``registration_summary.json``) the per-scene lines."""
    out_dir = validate_subset(subset, out_root)
    if bits not in (8, 16):
        raise ValueError("bits must be 8 or 16")
    dirs = list_scenes(raw_root, scenes)
    workers = max(1, min(int(workers), MAX_WORKERS_CAP, max(1, len(dirs))))
    tasks = [(str(d), str(out_dir), {**kwargs, "bits": bits}, overwrite, keep_failed, bits) for d in dirs]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            lines = list(pool.map(_process, tasks))
    else:
        lines = [_process(t) for t in tasks]
    counts: Dict[str, int] = {}
    for ln in lines:
        counts[ln["status"]] = counts.get(ln["status"], 0) + 1
    summary = {"created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               "raw_root": str(raw_root), "out_dir": str(out_dir), "subset": subset,
               "options": {**{k: v for k, v in kwargs.items()}, "overwrite": overwrite, "keep_failed": keep_failed,
                           "bits": bits, "workers": workers},
               "counts": counts, "scenes": lines}
    if dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "registration_summary.json", "w") as f:
            json.dump(_clean(summary), f, indent=2, allow_nan=False)
            f.write("\n")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("raw_root", help="folder with one sub-folder per scene (docs/CAPTURE_PROTOCOL.md)")
    ap.add_argument("--out-root", default=str(ROOT / "data" / "real"), help="root of the real-photo layout")
    ap.add_argument("--subset", default=DEFAULT_SUBSET,
                    help="name of the new subset under --out-root (never sir2, real20 or nature)")
    ap.add_argument("--scenes", nargs="*", default=None, help="only these scene folders")
    ap.add_argument("--method", choices=("auto", "ecc", "features"), default="auto",
                    help="alignment: ECC, SIFT + RANSAC, or ECC with the feature fit as fallback")
    ap.add_argument("--motion", choices=MOTIONS, default="homography",
                    help="motion model of the transmission alignment")
    ap.add_argument("--reflection-motion", choices=MOTIONS, default="translation",
                    help="motion model of the reflection alignment")
    ap.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE,
                    help="longer side of the working / output size in pixels; 0 = native resolution")
    ap.add_argument("--input-linear", action="store_true", help="the files hold linear values (developed RAW)")
    ap.add_argument("--no-align-reflection", action="store_true", help="keep the reflection frame unregistered")
    ap.add_argument("--no-gain", action="store_true", help="estimate the gains but write the layers as shot")
    ap.add_argument("--per-channel-gain", action="store_true", help="one gain per colour channel (tinted glass)")
    ap.add_argument("--refine", type=int, default=2,
                    help="refinement rounds (each layer re-registered against the mixture minus the other layer)")
    ap.add_argument("--crop-margin", type=int, default=2, help="extra pixels removed around the common area")
    ap.add_argument("--max-shift", type=float, default=0.05,
                    help="largest admissible corner displacement, as a fraction of the longer side")
    ap.add_argument("--repeat-max-shift", type=float, default=REPEAT_MAX_SHIFT, help="repeat check: pixels (working size)")
    ap.add_argument("--repeat-max-gain", type=float, default=REPEAT_MAX_GAIN, help="repeat check: |level ratio - 1|")
    ap.add_argument("--repeat-max-diff", type=float, default=REPEAT_MAX_DIFF, help="repeat check: mean abs. difference, levels")
    ap.add_argument("--require-repeat", action="store_true", help="reject scenes without a repeat frame")
    ap.add_argument("--keep-failed", action="store_true", help="write scenes whose repeat check failed (marked in meta)")
    ap.add_argument("--overwrite", action="store_true", help="re-register scenes that were already written")
    ap.add_argument("--bits", type=int, choices=(8, 16), default=8, help="bit depth of the written layers")
    ap.add_argument("--workers", type=int, default=1, help=f"worker processes (at most {MAX_WORKERS_CAP})")
    args = ap.parse_args(argv)
    try:
        summary = run(args.raw_root, args.out_root, args.subset, args.scenes, args.workers, args.overwrite,
                      args.keep_failed, args.bits, method=args.method, motion=args.motion,
                      reflection_motion=args.reflection_motion,
                      max_side=args.max_side if args.max_side > 0 else None, input_linear=args.input_linear,
                      align_reflection=not args.no_align_reflection, normalise_gain=not args.no_gain,
                      per_channel_gain=args.per_channel_gain, refine_iterations=args.refine,
                      crop_margin=args.crop_margin,
                      max_shift_frac=args.max_shift, repeat_max_shift=args.repeat_max_shift,
                      repeat_max_gain=args.repeat_max_gain, repeat_max_diff=args.repeat_max_diff,
                      require_repeat=args.require_repeat)
    except (ValueError, FileNotFoundError) as err:
        print(f"[capture] error: {err}", file=sys.stderr)
        return 2
    for ln in summary["scenes"]:
        if ln["status"] in ("ok", "kept_failed_repeat"):
            print(f"[capture] {ln['scene']}: {ln['status']}, {ln['output_shape'][1]}x{ln['output_shape'][0]}, "
                  f"T shift {ln['transmission_shift_px']:.2f} px, gains T {ln['transmission_gain']} / "
                  f"R {ln['reflection_gain']}, residual {ln['residual_levels_before']:.2f} -> "
                  f"{ln['residual_levels_after']:.2f} levels, repeat check {ln['repeat_check']}")
            for w in ln.get("warnings", []):
                print(f"[capture]   warning: {w}")
        else:
            print(f"[capture] {ln['scene']}: {ln['status']} ({ln.get('reason', '')})")
    if not summary["scenes"]:
        print(f"[capture] no scene folders with frames under {args.raw_root}")
        return 1
    print(f"[capture] {summary['counts']} -> {summary['out_dir']}")
    bad = sum(v for k, v in summary["counts"].items() if k in ("failed", "rejected"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
