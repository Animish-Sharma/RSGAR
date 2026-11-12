r"""Severity target for a *real* (mixture, transmission) pair: tolerant to registration, exposure and colour errors.

Why a second target
===================
:func:`rsgar.severity_target.pair_severity_target` is exact on synthetic pairs, where ``T`` is the very
transmission layer inside ``I``.  A captured pair is two photographs: the transmission ``T`` is taken with the
glass removed (Zhang et al. 2018, Nature / IBCLN) or is an edited image (OpenRR), so it differs from the
transmission inside ``I`` by a small geometric misalignment (refraction, tripod or wind), by a global exposure /
white-balance / glass-attenuation change, and by JPEG noise (OpenRR-5k; WindowSeat; Zhu et al. 2024).  On the
project's real pairs ``|I - T| > 5/255`` covers 85-90 % of the pixels for these reasons, and the pair target
inherits every such pixel as "severity".  This module removes the three capture effects first and then applies
the *same terms with the same constants* as the pair target, each made tolerant to the misalignment that is
left, so that the two targets share one scale.

Recipe (``reports/RSGAR guidance proof and safe restoration.md``, section "Train on real pairs with a target that
tolerates real capture errors"; ``research_notes/.../synthetic_to_real_transfer.md``, Q2)
=====================================================================================================
(a) **Global registration** of ``T`` to ``I`` (:func:`register_pair`): OpenCV ECC (Evangelidis & Psarakis
    2008, ``cv2.findTransformECC``) on band-passed grey images (smoothed with 1 px, minus their 8 px low-pass, so
    that a defocused reflection or a veil pulls the alignment less), coarse-to-fine (half size, then full size),
    motion model ``motion``; ``registration_method="sift"`` (SIFT + RANSAC similarity) and ``"auto"`` (SIFT, then
    ECC) are alternatives.  The warp is kept only if it is plausible (translation <= ``max_shift_frac`` of the
    longer side, linear part within ``max_linear_dev`` of the identity) and raises the NCC of the band-passed
    images by at least ``min_ncc_gain``; otherwise the identity is used (OpenRR pairs, already pixel-aligned,
    normally take this path).  Pixels that the warp maps from outside ``T`` are marked invalid
    (``components["valid"]``) and filled by reflection.
(b) **Robust per-channel photometric fit** (:func:`fit_photometric`): ``T' = a_c * T + b_c`` in linear RGB
    (sRGB inverse EOTF; CDR, arXiv 2108.03380, shows that gamma-space subtraction leaves residuals) by
    *trimmed least squares* on valid, unsaturated, low-gradient pixels.  Because a reflection only adds light,
    the trimming is one-sided: every iteration refits on the pixels whose residual ``I - T'`` lies between the
    ``trim_lo`` and ``trim_hi`` quantiles, so pixels lifted by a reflection (upper tail) and occlusions /
    misaligned edges (lower tail) do not pull the fit.  ``mode="gain"`` fits ``a_c`` only (an exposure,
    white-balance or glass-attenuation change is multiplicative in linear light; an additive veil is reflection
    and stays in the residual); ``"gain_offset"`` also fits ``b_c``; ``"none"`` skips the step.  The fitted
    ``a, b`` are returned as the scalar description of the global difference.
(c) **Shift tolerance.**  The structural term uses the pooled local SSIM *maximised* over the integer shifts
    ``|delta|_inf <= shift_radius`` of ``T'`` (:func:`_tolerant_ssim`), so an edge that is displaced by a pixel
    or two no longer reads as "structure added by a reflection".  The lift of the veil term is chosen by
    ``veil_mode``: ``"signed"`` keeps the pair target's low-passed *signed* difference ``G_veil * (Y_I - Y_T')``
    (at a misaligned edge its positive and negative lobes cancel in the 4 px low-pass); ``"positive"`` uses the
    shift-tolerant positive residual of the recipe, ``r = min_delta G_{residual_sigma} * max_c max(I - T'(x +
    delta), 0)`` (``residual_channel="max"``, or ``"luma"``; :func:`_tolerant_residual`) low-passed to the same
    total ``veil_sigma``; ``"min"`` the smaller of the two.  Blurring before the minimum limits what a wrong shift
    can cancel (by Jensen's inequality the local mean of ``max(R + d, 0)`` is at least ``R`` for a texture
    difference ``d`` of zero local mean), but within ``shift_radius`` plus about three ``residual_sigma`` of a
    strong step edge a veil is trimmed.  On the synthetic tuning pairs every positive-residual variant had a larger
    RMSE and a negative bias than ``"signed"``, which is therefore the default; the positive residual is kept as an
    option.
(d) **Gradient test** (Zhu et al. CVPR 2024, "MaxRF": local reflection where ``Sobel(I) > Sobel(T)``): the
    location term of the pair target, optionally with the pooled Sobel magnitude of ``T'`` max-filtered over a
    ``(2 * maxrf_tolerance + 1)`` square first so that an edge displaced by a pixel or two does not fire.  With the
    shift-tolerant SSIM of (c) the max filter changed the tuning RMSE by less than 1e-4, so it is off by default.
(e) **Same scale as the synthetic target**: the tolerant quantities replace their counterparts inside the pair
    target's formula, with the pair target's constants (``rsgar.severity_target.DEFAULT_PARAMS``)::

        lift = G_veil * (Y_I - Y_T')        (veil_mode "signed"; see (c) for the alternatives)
        V    = max(ramp(lift; lift_lo, lift_hi), ramp(contrast loss; loss_lo, loss_hi) * clip(lift / lift_lo, 0, 1))
        A    = ramp(ssim_hi - max_delta pooled SSIM(I, T'_delta); Kee anchors 0.94 / 0.40)
        M    = soft MaxRF of (d)
        S    = max(A * (location_floor + (1 - location_floor) * M), V)

    With ``register=False, photometric="none", shift_radius=0, veil_mode="signed", maxrf_tolerance=0`` the
    function returns ``pair_severity_target(I, T)`` exactly (a unit test checks it), so the two targets share one
    scale by construction and differ only by the corrections.

Parameters and their provenance
===============================
Only the few parameters of steps (a)-(d) are new.  Their defaults (:data:`DEFAULT_REAL_PARAMS`) were chosen by
``scripts/tune_real_severity_target.py`` **on synthetic calibration pairs only** (``data/synthetic/calib``) with
injected misalignment (sub-pixel to 3 px shifts, rotation up to 0.5 degree, a smooth local displacement field of
up to 2 px), exposure / white-balance / black-level jitter, noise and JPEG coding, so that the target of the
perturbed pair matches the pair target of the unperturbed pair; record ``results/real_severity/target_tuning.json``.
No real target or label took part; the amplitude of the local displacement field was matched to the residual
misalignment measured (phase correlation, no labels) on Nature-*train* pairs after registration.  Shift radii 1,
2 and 3 tied in the tuning (RMSE equal to 1e-4); 2 px, the tolerance of the recipe, was kept.

Guarantees: ``S`` is an ``H x W`` float32 map in ``[0, 1]``; identical ``I`` and ``T`` give exactly 0.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple, Union

import cv2
import numpy as np

from .severity_target import DEFAULT_PARAMS as PAIR_PARAMS
from .severity_target import _as_stack, _blur, _grad_mag, _luma, _ramp, _ssim_stack, ssim_to_severity

MOTIONS = {"translation": cv2.MOTION_TRANSLATION, "euclidean": cv2.MOTION_EUCLIDEAN, "affine": cv2.MOTION_AFFINE}
PHOTOMETRIC_MODES = ("none", "gain", "gain_offset")
RESIDUAL_CHANNELS = ("max", "luma")

# Chosen on synthetic calibration pairs by scripts/tune_real_severity_target.py (greedy, step by step, lowest mean
# per-image RMSE against the unperturbed pair target; record: results/real_severity/target_tuning.json):
#   step 1 registration  -> ECC, affine, on band-passed grey images (high-pass sigma 8 px)
#   step 2 photometric   -> per-channel gain only, linear RGB, trimmed to the [0.05, 0.30] residual quantiles
#   step 3 tolerance     -> veil lift "signed" (the pair target's), SSIM maximised over shifts within +-2 px (radii
#                           1, 2, 3 tied to 1e-4; 2 kept); every positive-residual variant ("positive", "min") had a
#                           larger RMSE and a negative bias
#   step 4 gradient test -> max-filter tolerance 0 (1-3 px gave the same RMSE to 1e-4)
# min_ncc_gain, max_shift_frac, max_linear_dev and highpass_sigma were fixed beforehand (plausibility limits).
DEFAULT_REAL_PARAMS: Dict[str, Any] = {
    "register": True, "registration_method": "ecc", "motion": "affine", "highpass_sigma": 8.0,
    "min_ncc_gain": 1e-3, "max_shift_frac": 0.05, "max_linear_dev": 0.02,
    "photometric": "gain", "photometric_space": "linear", "trim_lo": 0.05, "trim_hi": 0.3,
    "shift_radius": 2, "veil_mode": "signed", "residual_sigma": 2.0, "residual_channel": "max",
    "maxrf_tolerance": 0,
}


# --------------------------------------------------------------------------
# colour helpers (float64)
# --------------------------------------------------------------------------
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _grey(stack: np.ndarray) -> np.ndarray:
    return _luma(stack).astype(np.float32)


# --------------------------------------------------------------------------
# (a) registration
# --------------------------------------------------------------------------
def _ncc(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    if mask is not None:
        a, b = a[mask], b[mask]
    a = a.astype(np.float64).ravel() - a.mean()
    b = b.astype(np.float64).ravel() - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def _ecc(template: np.ndarray, moving: np.ndarray, warp: np.ndarray, motion: int, iters: int, eps: float
         ) -> np.ndarray:
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(iters), float(eps))
    _, w = cv2.findTransformECC(template, moving, warp.astype(np.float32), motion, crit, None, 5)
    return w.astype(np.float64)


def _structure_image(stack: np.ndarray, smooth_sigma: float, highpass_sigma: float) -> np.ndarray:
    """Grey image, low-passed with ``smooth_sigma`` and, for ``highpass_sigma > 0``, minus its
    ``highpass_sigma`` low-pass: a defocused reflection or a veil is mostly low-frequency, so the band-pass image
    is dominated by the transmission's edges and pulls the registration less towards the reflection."""
    g = _blur(_grey(stack).astype(np.float64), smooth_sigma)
    if highpass_sigma > 0:
        g = g - _blur(g, highpass_sigma)
    return g.astype(np.float32)


def _sift_warp(gi: np.ndarray, gt: np.ndarray, ratio: float = 0.75, ransac_px: float = 1.5, min_inliers: int = 12
               ) -> Optional[np.ndarray]:
    """Similarity warp (2 x 3, maps mixture coordinates to transmission coordinates) from SIFT matches and RANSAC,
    or ``None``."""
    def u8(g):
        g = g.astype(np.float64)
        lo, hi = np.percentile(g, [0.5, 99.5])
        return np.clip((g - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    sift = cv2.SIFT_create(nfeatures=2000)
    ki, di = sift.detectAndCompute(u8(gi), None)
    kt, dt = sift.detectAndCompute(u8(gt), None)
    if di is None or dt is None or len(ki) < min_inliers or len(kt) < min_inliers:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(di, dt, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    if len(good) < min_inliers:
        return None
    src = np.float32([ki[m.queryIdx].pt for m in good])           # mixture coordinates
    dst = np.float32([kt[m.trainIdx].pt for m in good])           # transmission coordinates
    warp, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=float(ransac_px),
                                            maxIters=2000, confidence=0.995)
    if warp is None or inl is None or int(inl.sum()) < min_inliers:
        return None
    return warp.astype(np.float64)


def register_pair(mixture: np.ndarray, transmission: np.ndarray, motion: str = "euclidean",
                  min_ncc_gain: float = 1e-3, max_shift_frac: float = 0.05, max_linear_dev: float = 0.02,
                  method: str = "ecc", highpass_sigma: float = 8.0, smooth_sigma: float = 1.0, iters: int = 100,
                  eps: float = 1e-6) -> Dict[str, Any]:
    """Global registration of ``transmission`` onto ``mixture`` (both ``H x W x C`` float in ``[0,1]``).

    ``method="auto"``: SIFT, and ECC when SIFT gives no accepted warp.  ``method="ecc"``: OpenCV ECC on band-passed grey images (:func:`_structure_image`), coarse level at half size
    then full size, motion model ``motion`` (``translation`` / ``euclidean`` / ``affine``).  ``method="sift"``:
    SIFT matches + RANSAC similarity (``estimateAffinePartial2D``; matches on reflection structure are outliers).
    The warp ``W`` maps mixture coordinates to transmission coordinates (``T_reg(x) = T(W x)``).  It is kept only
    if it is plausible (translation <= ``max_shift_frac`` of the longer side, linear part within
    ``max_linear_dev`` of the identity) and raises the NCC of the band-passed grey images on the valid pixels by at
    least ``min_ncc_gain``; otherwise the identity is used.

    Returns ``{"transmission": registered T (float64 H x W x C), "valid": bool H x W, "warp": 2 x 3 (identity when
    not accepted), "accepted": bool, "reason": str, "ncc_before", "ncc_after"}``."""
    if method == "auto":                       # SIFT + RANSAC first, ECC when SIFT finds no acceptable warp
        first = register_pair(mixture, transmission, motion, min_ncc_gain, max_shift_frac, max_linear_dev, "sift",
                              highpass_sigma, smooth_sigma, iters, eps)
        if first["accepted"]:
            return first
        second = register_pair(mixture, transmission, motion, min_ncc_gain, max_shift_frac, max_linear_dev, "ecc",
                               highpass_sigma, smooth_sigma, iters, eps)
        second["reason"] = f"sift: {first['reason']}; ecc: {second['reason']}"
        return second
    x, y = _as_stack(mixture), _as_stack(transmission)
    h, w = x.shape[:2]
    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    gi = _structure_image(x, smooth_sigma, highpass_sigma)
    gt = _structure_image(y, smooth_sigma, highpass_sigma)
    ncc0 = _ncc(gi, gt)
    out = {"transmission": y, "valid": np.ones((h, w), bool), "warp": ident, "accepted": False,
           "ncc_before": ncc0, "ncc_after": ncc0, "method": method, "motion": motion}
    if motion not in MOTIONS:
        raise ValueError(f"motion must be one of {sorted(MOTIONS)}, got {motion!r}")
    if method not in ("ecc", "sift"):
        raise ValueError(f"method must be 'auto', 'ecc' or 'sift', got {method!r}")
    if min(h, w) < 16 or float(gi.std()) < 1e-5 or float(gt.std()) < 1e-5:
        out["reason"] = "image too small or flat"
        return out
    try:
        if method == "sift":
            warp = _sift_warp(gi, gt)
            if warp is None:
                out["reason"] = "too few SIFT/RANSAC inliers"
                return out
        else:
            mt = MOTIONS[motion]
            warp = ident.copy()
            if min(h, w) >= 64:                                  # coarse level at half size
                small = (max(8, w // 2), max(8, h // 2))
                wc = _ecc(cv2.resize(gi, small, interpolation=cv2.INTER_AREA),
                          cv2.resize(gt, small, interpolation=cv2.INTER_AREA), warp, mt, iters, eps)
                warp = wc.copy()
                warp[:, 2] *= 2.0
            warp = _ecc(gi, gt, warp, mt, iters, eps)
    except cv2.error as err:
        out["reason"] = f"registration failed: {str(err).strip().splitlines()[-1][:120]}"
        return out
    lin_dev = float(np.abs(warp[:, :2] - np.eye(2)).max())
    shift = float(np.hypot(warp[0, 2], warp[1, 2]))
    out["warp_found"] = warp
    if not np.all(np.isfinite(warp)) or lin_dev > max_linear_dev or shift > max_shift_frac * max(h, w):
        out["reason"] = f"implausible warp (linear deviation {lin_dev:.4f}, shift {shift:.2f} px)"
        return out
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    yw = cv2.warpAffine(np.ascontiguousarray(y), warp, (w, h), flags=flags, borderMode=cv2.BORDER_REFLECT)
    yw = np.clip(yw.reshape(y.shape), 0.0, 1.0)
    ones = cv2.warpAffine(np.ones((h, w), np.float32), warp, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0.0)
    valid = ones >= 0.999
    if valid.sum() < 64:
        out["reason"] = "warp leaves too few valid pixels"
        return out
    gtw = _structure_image(yw, smooth_sigma, highpass_sigma)
    ncc1, ncc0v = _ncc(gi, gtw, valid), _ncc(gi, gt, valid)
    out.update({"ncc_after": ncc1, "ncc_before_on_valid": ncc0v})
    if ncc1 - ncc0v < min_ncc_gain:
        out["reason"] = f"NCC gain {ncc1 - ncc0v:.5f} below {min_ncc_gain}"
        return out
    out.update({"transmission": yw, "valid": valid, "warp": warp, "accepted": True, "reason": "accepted"})
    return out


# --------------------------------------------------------------------------
# (b) photometric fit
# --------------------------------------------------------------------------
def fit_photometric(mixture: np.ndarray, transmission: np.ndarray, valid: Optional[np.ndarray] = None,
                    mode: str = "gain", space: str = "linear", trim_lo: float = 0.05, trim_hi: float = 0.5,
                    iters: int = 4, grad_quantile: float = 0.6, saturation: float = 0.97, subsample: int = 2,
                    gain_range: Tuple[float, float] = (0.5, 2.0), offset_range: Tuple[float, float] = (-0.1, 0.1)
                    ) -> Dict[str, Any]:
    """Robust per-channel ``T' = a * T + b`` (in ``space`` = ``"linear"`` or ``"encoded"``), fitted so that ``T'``
    predicts ``I`` on pixels that are probably reflection-free.  Returns ``{"transmission": T' (encoded float64
    H x W x C), "gain": [a_c], "offset": [b_c], "n_fit": int, "mode", "space"}``."""
    if mode not in PHOTOMETRIC_MODES:
        raise ValueError(f"photometric mode must be one of {PHOTOMETRIC_MODES}, got {mode!r}")
    if space not in ("linear", "encoded"):
        raise ValueError(f"photometric space must be 'linear' or 'encoded', got {space!r}")
    if not 0.0 <= trim_lo < trim_hi <= 1.0:
        raise ValueError(f"need 0 <= trim_lo < trim_hi <= 1, got {trim_lo}, {trim_hi}")
    x, y = _as_stack(mixture), _as_stack(transmission)
    c = x.shape[2]
    ident = {"transmission": y, "gain": [1.0] * c, "offset": [0.0] * c, "n_fit": 0, "mode": mode, "space": space}
    if mode == "none":
        return ident
    h, w = x.shape[:2]
    sel = np.ones((h, w), bool) if valid is None else np.asarray(valid, bool).copy()
    sel &= (x.max(axis=2) < saturation) & (y.max(axis=2) < saturation)
    gsum = _blur(_grad_mag(x).max(axis=2) + _grad_mag(y).max(axis=2), 1.0)
    if sel.any():
        sel &= gsum <= np.quantile(gsum[sel], grad_quantile)
    sub = np.zeros((h, w), bool)
    sub[::subsample, ::subsample] = True
    sel &= sub
    if sel.sum() < 50:
        return ident
    to = srgb_to_linear if space == "linear" else (lambda v: np.asarray(v, np.float64))
    back = linear_to_srgb if space == "linear" else (lambda v: np.clip(v, 0.0, 1.0))
    xl, yl = to(x), to(y)
    gains, offsets = [], []
    for ch in range(c):
        t, m = yl[..., ch][sel], xl[..., ch][sel]          # predict the mixture m from the transmission t
        keep = np.ones(t.shape, bool)
        a, b = 1.0, 0.0
        for _ in range(int(iters)):
            tk, mk = t[keep], m[keep]
            if tk.size < 20:
                break
            if mode == "gain":
                den = float((tk * tk).sum())
                a, b = (float((tk * mk).sum()) / den if den > 0 else 1.0), 0.0
            else:
                A = np.stack([tk, np.ones_like(tk)], axis=1)
                sol, *_ = np.linalg.lstsq(A, mk, rcond=None)
                a, b = float(sol[0]), float(sol[1])
            a = float(np.clip(a, *gain_range))
            b = float(np.clip(b, *offset_range))
            e = m - (a * t + b)
            lo, hi = np.quantile(e, [trim_lo, trim_hi])
            keep = (e >= lo) & (e <= hi)
        if abs(a - 1.0) < 1e-9 and abs(b) < 1e-9:
            a, b = 1.0, 0.0
        gains.append(a)
        offsets.append(b)
    if all(g == 1.0 for g in gains) and all(o == 0.0 for o in offsets):
        out = y
    else:
        out = back(np.clip(yl * np.asarray(gains)[None, None] + np.asarray(offsets)[None, None], 0.0, 1.0))
    return {"transmission": np.asarray(out, np.float64), "gain": gains, "offset": offsets, "n_fit": int(sel.sum()),
            "mode": mode, "space": space}


# --------------------------------------------------------------------------
# (c), (d) tolerant terms
# --------------------------------------------------------------------------
def _shifted(padded: np.ndarray, k: int, dy: int, dx: int, h: int, w: int) -> np.ndarray:
    return padded[k + dy:k + dy + h, k + dx:k + dx + w]


def _pad(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return a
    width = ((k, k), (k, k)) + (((0, 0),) if a.ndim == 3 else ())
    return np.pad(a, width, mode="reflect")


VEIL_MODES = ("signed", "positive", "min")


def _tolerant_ssim(xs: np.ndarray, ys: np.ndarray, k: int, ssim_sigma: float, pool_sigma: float) -> np.ndarray:
    """Pooled local SSIM (mean over channels) maximised over the integer shifts ``|delta|_inf <= k`` of ``ys``.

    The moments of the shifted ``T`` are shifts of the moments of ``T`` (an integer shift commutes with the blur
    away from the border; the reflect padding keeps the border consistent within the kernel support), so only the
    cross moment is recomputed per shift.  ``k = 0`` is the pooled SSIM of the pair target."""
    h, w = xs.shape[:2]
    mx = _blur(xs, ssim_sigma)
    vx = np.maximum(_blur(xs * xs, ssim_sigma) - mx * mx, 0.0)
    my = _blur(ys, ssim_sigma)
    vy = np.maximum(_blur(ys * ys, ssim_sigma) - my * my, 0.0)
    yp, my_p, vy_p = _pad(ys, k), _pad(my, k), _pad(vy, k)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    best = None
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            yd = _shifted(yp, k, dy, dx, h, w)
            myd = _shifted(my_p, k, dy, dx, h, w)
            vyd = _shifted(vy_p, k, dy, dx, h, w)
            cxy = _blur(xs * yd, ssim_sigma) - mx * myd
            bound = np.sqrt(vx * vyd)
            cxy = np.clip(cxy, -bound, bound)
            ssim = ((2.0 * mx * myd + C1) * (2.0 * cxy + C2)
                    / ((mx * mx + myd * myd + C1) * (vx + vyd + C2))).mean(axis=2)
            sd = _blur(ssim, pool_sigma)
            best = sd if best is None else np.maximum(best, sd)
    return best


def _tolerant_residual(xs: np.ndarray, ys: np.ndarray, k: int, sigma: float, channel: str) -> np.ndarray:
    """``min_{|delta|_inf <= k} G_sigma * max(I - T'(x + delta), 0)`` (per-channel maximum or luminance)."""
    h, w = xs.shape[:2]
    yp = _pad(ys, k)
    yi = _luma(xs)
    best = None
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            yd = _shifted(yp, k, dy, dx, h, w)
            pos = np.maximum(xs - yd, 0.0).max(axis=2) if channel == "max" else np.maximum(yi - _luma(yd), 0.0)
            rd = _blur(pos, sigma)
            best = rd if best is None else np.minimum(best, rd)
    return best


def tolerant_terms(mixture: np.ndarray, transmission: np.ndarray, *, shift_radius: int = 2,
                   veil_mode: str = "signed", residual_sigma: float = 2.0, residual_channel: str = "max",
                   maxrf_tolerance: int = 2, cache: Optional[Dict[Any, Any]] = None,
                   presmooth_sigma: float = PAIR_PARAMS["presmooth_sigma"], ssim_sigma: float = PAIR_PARAMS["ssim_sigma"],
                   ssim_pool_sigma: float = PAIR_PARAMS["ssim_pool_sigma"], ssim_lo: float = PAIR_PARAMS["ssim_lo"],
                   ssim_hi: float = PAIR_PARAMS["ssim_hi"], veil_sigma: float = PAIR_PARAMS["veil_sigma"],
                   contrast_sigma: float = PAIR_PARAMS["contrast_sigma"], lift_lo: float = PAIR_PARAMS["lift_lo"],
                   lift_hi: float = PAIR_PARAMS["lift_hi"], loss_lo: float = PAIR_PARAMS["loss_lo"],
                   loss_hi: float = PAIR_PARAMS["loss_hi"], contrast_floor: float = PAIR_PARAMS["contrast_floor"],
                   grad_floor: float = PAIR_PARAMS["grad_floor"], maxrf_width: float = PAIR_PARAMS["maxrf_width"],
                   maxrf_pool_sigma: float = PAIR_PARAMS["maxrf_pool_sigma"],
                   maxrf_max_radius: int = PAIR_PARAMS["maxrf_max_radius"],
                   maxrf_smooth_sigma: float = PAIR_PARAMS["maxrf_smooth_sigma"],
                   location_floor: float = PAIR_PARAMS["location_floor"]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Steps (c)-(e) on an already registered and photometrically corrected pair.  Returns ``(S, components)``.

    ``veil_mode``: how the lift of the veil term is measured.  ``"signed"``: ``G_veil * (Y_I - Y_T')``, the pair
    target's lift (a misaligned edge leaves a positive and a negative lobe that cancel in the low-pass);
    ``"positive"``: the low-passed shift-tolerant positive residual of step (c); ``"min"``: the smaller of the
    two.  ``shift_radius`` is the tolerance of the positive residual and of the SSIM (structure) term.
    ``cache``: optional dict reused across calls **on the same pair** (tuning only)."""
    if residual_channel not in RESIDUAL_CHANNELS:
        raise ValueError(f"residual_channel must be one of {RESIDUAL_CHANNELS}, got {residual_channel!r}")
    if veil_mode not in VEIL_MODES:
        raise ValueError(f"veil_mode must be one of {VEIL_MODES}, got {veil_mode!r}")
    k = int(shift_radius)
    if k < 0 or int(maxrf_tolerance) < 0:
        raise ValueError("shift_radius and maxrf_tolerance must be >= 0")
    if not 0.0 <= residual_sigma <= veil_sigma:
        raise ValueError(f"residual_sigma must be in [0, veil_sigma], got {residual_sigma}")
    cache = {} if cache is None else cache
    if "xs" not in cache:
        x, y = _as_stack(mixture), _as_stack(transmission)
        if x.shape != y.shape:
            raise ValueError(f"mixture and transmission differ in shape: {x.shape} vs {y.shape}")
        cache["xs"], cache["ys"] = _blur(x, presmooth_sigma), _blur(y, presmooth_sigma)
    xs, ys = cache["xs"], cache["ys"]
    yi, yt = _luma(xs), _luma(ys)

    # structure: shift-tolerant pooled SSIM
    key = ("ssim", k, ssim_sigma, ssim_pool_sigma)
    if key not in cache:
        cache[key] = _tolerant_ssim(xs, ys, k, ssim_sigma, ssim_pool_sigma)
    s_tol = cache[key]
    a_struct = ssim_to_severity(s_tol, ssim_lo, ssim_hi)

    # veil: the lift (signed / tolerant positive residual) and the contrast-loss channel of the pair target
    # (local contrast over contrast_sigma is insensitive to a shift of a few pixels)
    signed = _blur(yi - yt, veil_sigma)
    r_tol = None
    if veil_mode == "signed":
        lift = signed
    else:
        key = ("res", k, residual_sigma, residual_channel)
        if key not in cache:
            cache[key] = _tolerant_residual(xs, ys, k, residual_sigma, residual_channel)
        r_tol = cache[key]
        positive = _blur(r_tol, float(np.sqrt(max(veil_sigma ** 2 - residual_sigma ** 2, 0.0))))
        lift = positive if veil_mode == "positive" else np.minimum(signed, positive)
    a_lift = _ramp(lift, lift_lo, lift_hi)
    mi, mt = _blur(yi, contrast_sigma), _blur(yt, contrast_sigma)
    ci = np.sqrt(np.maximum(_blur(yi * yi, contrast_sigma) - mi * mi, 0.0))
    ct = np.sqrt(np.maximum(_blur(yt * yt, contrast_sigma) - mt * mt, 0.0))
    loss = np.maximum(ct - ci, 0.0) / (ct + contrast_floor)
    q = _ramp(loss, loss_lo, loss_hi) * np.clip(lift / lift_lo, 0.0, 1.0)
    veil = np.maximum(a_lift, q)

    # (d) gradient test with a max-filtered transmission gradient
    kt = int(maxrf_tolerance)
    key = ("maxrf", kt, maxrf_pool_sigma, grad_floor, maxrf_width, int(maxrf_max_radius), maxrf_smooth_sigma)
    if key not in cache:
        pi, pt = _blur(_grad_mag(xs), maxrf_pool_sigma), _blur(_grad_mag(ys), maxrf_pool_sigma)
        if kt > 0:
            pt = cv2.dilate(np.ascontiguousarray(pt), np.ones((2 * kt + 1, 2 * kt + 1), np.uint8),
                            borderType=cv2.BORDER_REFLECT).reshape(pt.shape)
        z = ((pi - pt) / (pt + grad_floor)).max(axis=2)
        m = np.maximum(np.tanh(z / (2.0 * maxrf_width)), 0.0)
        if int(maxrf_max_radius) > 0:
            r = int(maxrf_max_radius)
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)),
                           borderType=cv2.BORDER_REFLECT)
        cache[key] = np.clip(_blur(m, maxrf_smooth_sigma), 0.0, 1.0)
    m = cache[key]

    loc = location_floor + (1.0 - location_floor) * m
    a_loc = a_struct * loc
    sev = np.clip(np.maximum(a_loc, veil), 0.0, 1.0).astype(np.float32)
    comps = {"lift": lift, "veil_lift": a_lift, "veil_contrast": q, "veil": veil, "ssim": s_tol,
             "structure": a_struct, "maxrf": m, "location_weight": loc, "structure_located": a_loc}
    if r_tol is not None:
        comps["residual"] = r_tol
    return sev, {kk: np.asarray(v, np.float32) for kk, v in comps.items()}


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def real_severity_target(mixture: np.ndarray, transmission: np.ndarray, *, return_components: bool = False,
                         **params: Any) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Severity target of a real pair: ``H x W`` float32 in ``[0, 1]`` on the scale of ``pair_severity_target``.

    ``mixture`` / ``transmission``: sRGB images of equal size (``H x W`` or ``H x W x 3``; float in ``[0,1]`` or
    uint8 / uint16).  Steps (a)-(e) of the module docstring.  ``params``: the keys of
    :data:`DEFAULT_REAL_PARAMS` (``register``, ``registration_method``, ``motion``, ``highpass_sigma``, ``min_ncc_gain``, ``max_shift_frac``,
    ``max_linear_dev``, ``photometric``, ``photometric_space``, ``trim_lo``, ``trim_hi``, ``shift_radius``,
    ``veil_mode``, ``residual_sigma``, ``residual_channel``, ``maxrf_tolerance``) and constants of the pair target
    (``veil_sigma``, ``lift_lo``, ...; defaults ``rsgar.severity_target.DEFAULT_PARAMS``); anything else raises
    ``TypeError``.

    ``return_components=True`` returns ``(S, components)`` with the term maps of :func:`tolerant_terms`,
    ``"valid"`` (bool, pixels the registration did not invent), ``"registration"`` (dict without images),
    ``"photometric"`` (``gain`` / ``offset`` per channel, ``n_fit``) and ``"transmission_corrected"`` (``T'``).
    """
    try:
        p = real_target_params(params)
    except KeyError as err:
        raise TypeError(f"unknown parameter {err}") from None
    pair_params = {kk: v for kk, v in p.items() if kk in PAIR_PARAMS}
    register, motion = bool(p["register"]), p["motion"]
    min_ncc_gain, max_shift_frac, max_linear_dev = p["min_ncc_gain"], p["max_shift_frac"], p["max_linear_dev"]
    photometric, photometric_space = p["photometric"], p["photometric_space"]
    trim_lo, trim_hi = p["trim_lo"], p["trim_hi"]
    shift_radius, residual_sigma = int(p["shift_radius"]), float(p["residual_sigma"])
    residual_channel, maxrf_tolerance = p["residual_channel"], int(p["maxrf_tolerance"])
    veil_mode = p["veil_mode"]
    if pair_params.get("combine", "max") != "max":
        raise ValueError("only combine='max' is supported")
    pair_params.pop("combine", None)
    x, y = _as_stack(mixture), _as_stack(transmission)
    if x.shape != y.shape:
        raise ValueError(f"mixture and transmission differ in shape: {x.shape} vs {y.shape}")
    h, w = x.shape[:2]
    if np.array_equal(x, y):
        sev = np.zeros((h, w), np.float32)
        if not return_components:
            return sev
        return sev, {"valid": np.ones((h, w), bool), "registration": {"accepted": False, "reason": "identical"},
                     "photometric": {"gain": [1.0] * x.shape[2], "offset": [0.0] * x.shape[2], "n_fit": 0}}
    if register:
        reg = register_pair(x, y, motion, min_ncc_gain, max_shift_frac, max_linear_dev,
                            method=p["registration_method"], highpass_sigma=float(p["highpass_sigma"]))
    else:
        reg = {"transmission": y, "valid": np.ones((h, w), bool), "warp": np.array([[1.0, 0, 0], [0, 1.0, 0]]),
               "accepted": False, "reason": "registration disabled"}
    pho = fit_photometric(x, reg["transmission"], reg["valid"], photometric, photometric_space, trim_lo, trim_hi)
    sev, comps = tolerant_terms(x, pho["transmission"], shift_radius=shift_radius, veil_mode=veil_mode,
                                residual_sigma=residual_sigma, residual_channel=residual_channel,
                                maxrf_tolerance=maxrf_tolerance, **pair_params)
    if not return_components:
        return sev
    reg_info = {kk: (v.tolist() if isinstance(v, np.ndarray) else v) for kk, v in reg.items()
                if kk not in ("transmission", "valid")}
    comps.update({"valid": reg["valid"], "registration": reg_info,
                  "photometric": {kk: v for kk, v in pho.items() if kk != "transmission"},
                  "transmission_corrected": np.asarray(pho["transmission"], np.float32)})
    return sev, comps


def real_target_params(overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """:data:`DEFAULT_REAL_PARAMS` with ``overrides`` applied (unknown keys raise ``KeyError``)."""
    p = dict(DEFAULT_REAL_PARAMS)
    for kk, v in dict(overrides or {}).items():
        if kk not in p and kk not in PAIR_PARAMS:
            raise KeyError(kk)
        p[kk] = v
    return p
