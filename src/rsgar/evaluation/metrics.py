r"""Image-quality, structure-preservation and severity-estimation metrics (Deliverable 7).

Full-reference restoration metrics (images in ``[0,1]`` sRGB):

* **PSNR** :math:`10\log_{10}(1/\mathrm{MSE})` (MSE floored at :math:`10^{-10}`).
* **SSIM** (Wang et al. 2004, Gaussian window, per channel).
* **FSIM / FSIMc** (Zhang et al. 2011) – phase congruency (Kovesi log-Gabor
  bank, 4 scales × 4 orientations) and Scharr gradient magnitude similarity,
  :math:`\mathrm{FSIM} = \sum S_{PC} S_G\,PC_m / \sum PC_m`.
* **GMSD** (Xue et al. 2014) – standard deviation of the gradient-magnitude
  similarity map (lower is better).
* **EPI** – edge preservation index (Sattar et al. 1997), the correlation of
  Laplacian high-pass responses :math:`\Gamma(\Delta s-\bar{\Delta s},\Delta\hat s-\bar{\Delta\hat s}) /
  \sqrt{\Gamma(\cdot,\cdot)\Gamma(\cdot,\cdot)}`.
* **Region-stratified** PSNR / SSIM / EPI / NCC inside a mask, and the
  **reflection-suppression ratio** :math:`\mathrm{RSR} = 1 - \mathrm{MSE}_M(\hat T,T)/\mathrm{MSE}_M(I,T)`
  (fraction of the contamination energy removed; negative = worse than input).

* **Masked PSNR / SSIM** (after Gen-SIRR, arXiv 2512.06358) – PSNR and SSIM
  restricted to the *reflection mask* :math:`M = \{|I - T| > 5/255\}` of the
  mixture :math:`I` and the transmission :math:`T`; the primary metrics of
  ``docs/EVALUATION_PLAN.md``.
* **SIR2 metrics** (Wan et al., ICCV 2017) – the structure index
  :math:`\mathrm{SI} = (2\sigma_{xy}+c)/(\sigma_x^2+\sigma_y^2+c)`, the
  normalised cross-correlation (NCC) and the local MSE (LMSE; Grosse et al.,
  ICCV 2009), all insensitive to a global intensity change.

Severity metrics: PLCC, SROCC, RMSE, AUROC (high-severity detection), IoU per
regime and the **clean-pixel false-positive rate** (share of pixels with oracle
severity < 0.1 whose estimate exceeds 0.17).
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import pearsonr, rankdata, spearmanr
from skimage.metrics import structural_similarity

from ..utils import luminance

MSE_FLOOR = 1e-10
CLEAN_ORACLE_THR = 0.10   # a pixel is "clean" when its absolute oracle severity is below this
CLEAN_FP_THR = 0.17       # ... and a false positive when the estimate exceeds this (= tau1 - delta, the
#                           severity at which the default Low-regime membership starts to drop below 1)


# ==========================================================================
# Global metrics
# ==========================================================================
def psnr(x: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    e = (x.astype(np.float64) - ref.astype(np.float64)) ** 2
    if mask is not None:
        if mask.sum() < 16:
            return float("nan")
        e = e[mask.astype(bool)]
    return float(10.0 * np.log10(1.0 / max(float(np.mean(e)), MSE_FLOOR)))


def ssim_map(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    _, m = structural_similarity(ref, x, channel_axis=2 if x.ndim == 3 else None, data_range=1.0,
                                 gaussian_weights=True, sigma=1.5, use_sample_covariance=False, full=True)
    return m.mean(axis=2) if m.ndim == 3 else m


def ssim(x: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    m = ssim_map(x, ref)
    if mask is not None:
        if mask.sum() < 16:
            return float("nan")
        return float(m[mask.astype(bool)].mean())
    return float(m.mean())


def _laplacian_hp(y: np.ndarray) -> np.ndarray:
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    return cv2.filter2D(y.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT)


def epi(x: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Edge Preservation Index (Sattar et al. 1997) on luminance."""
    a = _laplacian_hp(luminance(ref) if ref.ndim == 3 else ref)
    b = _laplacian_hp(luminance(x) if x.ndim == 3 else x)
    if mask is not None:
        if mask.sum() < 16:
            return float("nan")
        a, b = a[mask.astype(bool)], b[mask.astype(bool)]
    a = a - a.mean()
    b = b - b.mean()
    return float(np.sum(a * b) / (np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-12))


def ncc(x: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    r"""Normalised cross-correlation (zero-mean), one of the SIR2 benchmark metrics (Wan et al., ICCV 2017).

    .. math::
        \mathrm{NCC}(x, y) = \frac{\sum_p (x_p-\bar x)(y_p-\bar y)}
        {\sqrt{\sum_p (x_p-\bar x)^2 \sum_p (y_p-\bar y)^2} + 10^{-12}}

    computed on the Rec.709 luminance of colour images (2-D inputs are used as they are), over the whole
    image or over the pixels of ``mask``.  Range ``[-1, 1]``, higher is better, 1 for ``x = a*ref + b`` with
    ``a > 0``: the mean subtraction and the normalisation remove a global intensity offset and gain, which
    is why SIR2 uses it beside PSNR.  0 when either image is constant; NaN when ``mask`` has fewer than 16
    pixels.
    """
    a = luminance(ref) if ref.ndim == 3 else ref
    b = luminance(x) if x.ndim == 3 else x
    if mask is not None:
        if mask.sum() < 16:
            return float("nan")
        a, b = a[mask.astype(bool)], b[mask.astype(bool)]
    a = a - a.mean()
    b = b - b.mean()
    return float(np.sum(a * b) / (np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-12))


def reflection_suppression_ratio(x: np.ndarray, inp: np.ndarray, ref: np.ndarray,
                                 mask: Optional[np.ndarray] = None) -> float:
    e_out = (x - ref) ** 2
    e_in = (inp - ref) ** 2
    if mask is not None:
        if mask.sum() < 16:
            return float("nan")
        e_out, e_in = e_out[mask.astype(bool)], e_in[mask.astype(bool)]
    den = float(np.mean(e_in))
    if den < 1e-8:
        return float("nan")
    return float(1.0 - np.mean(e_out) / den)


# ---------------------------------------------------------------- GMSD
def gmsd(x: np.ndarray, ref: np.ndarray, c: float = 170.0) -> float:
    """Gradient Magnitude Similarity Deviation (Xue et al. 2014), 0–255 luma."""
    def prep(im):
        y = (luminance(im) if im.ndim == 3 else im).astype(np.float64) * 255.0
        y = ndi.uniform_filter(y, 2, mode="reflect")[::2, ::2]
        k = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]]) / 3.0
        gx = ndi.correlate(y, k, mode="nearest")
        gy = ndi.correlate(y, k.T, mode="nearest")
        return np.sqrt(gx ** 2 + gy ** 2)
    g1, g2 = prep(ref), prep(x)
    q = (2 * g1 * g2 + c) / (g1 ** 2 + g2 ** 2 + c)
    return float(q.std())


# ---------------------------------------------------------------- FSIM
def _fft_grid(rows: int, cols: int):
    def rng(n):
        return (np.arange(-(n - 1) / 2, (n - 1) / 2 + 1) / (n - 1)) if n % 2 else (np.arange(-n / 2, n / 2) / n)
    x, y = np.meshgrid(rng(cols), rng(rows))
    radius = np.fft.ifftshift(np.sqrt(x ** 2 + y ** 2))
    theta = np.fft.ifftshift(np.arctan2(-y, x))
    radius[0, 0] = 1.0
    return radius, theta


def phase_congruency(im: np.ndarray, nscale: int = 4, norient: int = 4, min_wl: float = 6.0, mult: float = 2.0,
                     sigma_onf: float = 0.55, d_theta_on_sigma: float = 1.2, k: float = 2.0,
                     eps: float = 1e-4) -> np.ndarray:
    """Kovesi phase congruency (``phasecong2`` as used by the reference FSIM code)."""
    rows, cols = im.shape
    imfft = np.fft.fft2(im)
    radius, theta = _fft_grid(rows, cols)
    sint, cost = np.sin(theta), np.cos(theta)
    lp = 1.0 / (1.0 + (radius / 0.45) ** (2 * 15))
    theta_sigma = np.pi / norient / d_theta_on_sigma
    log_gabor = []
    for s in range(nscale):
        fo = 1.0 / (min_wl * mult ** s)
        lg = np.exp(-(np.log(radius / fo)) ** 2 / (2 * np.log(sigma_onf) ** 2)) * lp
        lg[0, 0] = 0.0
        log_gabor.append(lg)
    energy_all = np.zeros((rows, cols))
    an_all = np.zeros((rows, cols))
    for o in range(norient):
        angl = o * np.pi / norient
        ds = sint * np.cos(angl) - cost * np.sin(angl)
        dc = cost * np.cos(angl) + sint * np.sin(angl)
        spread = np.exp(-np.abs(np.arctan2(ds, dc)) ** 2 / (2 * theta_sigma ** 2))
        sum_e = np.zeros((rows, cols))
        sum_o = np.zeros((rows, cols))
        sum_an = np.zeros((rows, cols))
        eo_list, ifft_filters = [], []
        em_n = None
        for s in range(nscale):
            filt = log_gabor[s] * spread
            ifft_filters.append(np.real(np.fft.ifft2(filt)) * np.sqrt(rows * cols))
            eo = np.fft.ifft2(imfft * filt)
            eo_list.append(eo)
            sum_an += np.abs(eo)
            sum_e += eo.real
            sum_o += eo.imag
            if s == 0:
                em_n = np.sum(filt ** 2)
        x_energy = np.sqrt(sum_e ** 2 + sum_o ** 2) + eps
        mean_e, mean_o = sum_e / x_energy, sum_o / x_energy
        energy = np.zeros((rows, cols))
        for eo in eo_list:
            e, od = eo.real, eo.imag
            energy += e * mean_e + od * mean_o - np.abs(e * mean_o - od * mean_e)
        median_e2n = np.median(np.abs(eo_list[0]) ** 2)
        mean_e2n = -median_e2n / np.log(0.5)
        noise_power = mean_e2n / em_n
        est_sum_an2 = sum(f ** 2 for f in ifft_filters)
        est_sum_aiaj = np.zeros((rows, cols))
        for i in range(nscale - 1):
            for j in range(i + 1, nscale):
                est_sum_aiaj += ifft_filters[i] * ifft_filters[j]
        est_noise_e2 = 2 * noise_power * est_sum_an2.sum() + 4 * noise_power * est_sum_aiaj.sum()
        tau = np.sqrt(max(est_noise_e2, 0) / 2)
        t = (tau * np.sqrt(np.pi / 2) + k * np.sqrt((2 - np.pi / 2) * tau ** 2)) / 1.7
        energy_all += np.maximum(energy - t, 0)
        an_all += sum_an
    return energy_all / (an_all + 1e-12)


def fsim(x: np.ndarray, ref: np.ndarray, color: bool = False) -> float:
    """FSIM (luminance) or FSIMc (with YIQ chroma) following Zhang et al. 2011."""
    def yiq(im):
        im = im.astype(np.float64) * 255.0
        if im.ndim == 2:
            return im, np.zeros_like(im), np.zeros_like(im)
        r, g, b = im[..., 0], im[..., 1], im[..., 2]
        return (0.299 * r + 0.587 * g + 0.114 * b, 0.596 * r - 0.274 * g - 0.322 * b,
                0.211 * r - 0.523 * g + 0.312 * b)
    y1, i1, q1 = yiq(ref)
    y2, i2, q2 = yiq(x)
    rows, cols = y1.shape
    f = max(1, int(round(min(rows, cols) / 256)))
    if f > 1:
        ds = lambda a: ndi.uniform_filter(a, f, mode="reflect")[::f, ::f]
        y1, y2, i1, i2, q1, q2 = map(ds, (y1, y2, i1, i2, q1, q2))
    pc1, pc2 = phase_congruency(y1), phase_congruency(y2)
    kx = np.array([[3, 0, -3], [10, 0, -10], [3, 0, -3]]) / 16.0
    g = lambda a: np.sqrt(ndi.correlate(a, kx, mode="constant") ** 2 + ndi.correlate(a, kx.T, mode="constant") ** 2)
    g1, g2 = g(y1), g(y2)
    s_pc = (2 * pc1 * pc2 + 0.85) / (pc1 ** 2 + pc2 ** 2 + 0.85)
    s_g = (2 * g1 * g2 + 160.0) / (g1 ** 2 + g2 ** 2 + 160.0)
    pcm = np.maximum(pc1, pc2)
    if not color:
        return float(np.sum(s_pc * s_g * pcm) / np.sum(pcm))
    s_i = (2 * i1 * i2 + 200.0) / (i1 ** 2 + i2 ** 2 + 200.0)
    s_q = (2 * q1 * q2 + 200.0) / (q1 ** 2 + q2 ** 2 + 200.0)
    sc = np.real(np.power((s_i * s_q).astype(complex), 0.03))
    return float(np.sum(s_pc * s_g * sc * pcm) / np.sum(pcm))


# ==========================================================================
# Bundles
# ==========================================================================
def full_reference_metrics(x: np.ndarray, ref: np.ndarray, inp: Optional[np.ndarray] = None,
                           with_fsim: bool = True) -> Dict[str, float]:
    out = {"PSNR": psnr(x, ref), "SSIM": ssim(x, ref), "GMSD": gmsd(x, ref), "EPI": epi(x, ref)}
    if with_fsim:
        out["FSIM"] = fsim(x, ref)
        out["FSIMc"] = fsim(x, ref, color=True)
    if inp is not None:
        out["RSR"] = reflection_suppression_ratio(x, inp, ref)
    return out


def regional_metrics(x: np.ndarray, ref: np.ndarray, masks: Mapping[str, np.ndarray],
                     inp: Optional[np.ndarray] = None) -> Dict[str, float]:
    """PSNR / SSIM / EPI / NCC (and RSR) inside each region mask."""
    smap = ssim_map(x, ref)
    out = {}
    for name, m in masks.items():
        m = m.astype(bool)
        out[f"PSNR_{name}"] = psnr(x, ref, m)
        out[f"SSIM_{name}"] = float(smap[m].mean()) if m.sum() >= 16 else float("nan")
        out[f"EPI_{name}"] = epi(x, ref, m)
        out[f"NCC_{name}"] = ncc(x, ref, m)
        if inp is not None:
            out[f"RSR_{name}"] = reflection_suppression_ratio(x, inp, ref, m)
    return out


def regime_masks(s_gt_abs: np.ndarray, tau1: float = 0.25, tau2: float = 0.60) -> Dict[str, np.ndarray]:
    return {"low": s_gt_abs < tau1, "med": (s_gt_abs >= tau1) & (s_gt_abs < tau2), "high": s_gt_abs >= tau2}


# ==========================================================================
# Severity-map metrics (RQ1)
# ==========================================================================
def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based (Mann–Whitney) AUROC."""
    labels = labels.astype(bool).ravel()
    scores = scores.ravel()
    npos, nneg = labels.sum(), (~labels).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(scores)  # average ranks for ties
    return float((r[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u > 0 else float("nan")


def clean_fp_rate(s_est: np.ndarray, s_gt_abs: np.ndarray, clean_thr: float = CLEAN_ORACLE_THR,
                  fp_thr: float = CLEAN_FP_THR) -> float:
    """Clean-pixel false-positive rate.

    Among the pixels whose absolute oracle severity is below ``clean_thr`` (clean
    pixels), the fraction whose estimated severity exceeds ``fp_thr``.  These are
    the pixels the restoration alters although nothing should be removed there.
    NaN when there is no clean pixel.
    """
    e = np.asarray(s_est).ravel()
    clean = np.asarray(s_gt_abs).ravel() < clean_thr
    n = int(clean.sum())
    if n == 0:
        return float("nan")
    return float(np.mean(e[clean] > fp_thr))


def severity_metrics(s_est: np.ndarray, s_gt_rel: np.ndarray, s_gt_abs: np.ndarray,
                     tau1: float = 0.25, tau2: float = 0.60, subsample: int = 2) -> Dict[str, float]:
    """RQ1 metrics.

    * PLCC / SROCC against the spec oracle :math:`\\mathcal{S}_{GT}` (relative) – both
      invariant to the per-image normalisation constant;
    * RMSE, AUROC (``S_GT^abs >= tau2``) and regime IoU against the absolute
      oracle, because the estimator outputs an absolute severity;
    * ``FP_clean`` – :func:`clean_fp_rate` (NaN for images without clean pixels).
    """
    e = s_est[::subsample, ::subsample].ravel()
    r = s_gt_rel[::subsample, ::subsample].ravel()
    a = s_gt_abs[::subsample, ::subsample].ravel()
    out = {}
    if r.std() > 1e-6 and e.std() > 1e-6:
        out["PLCC"] = float(pearsonr(e, r)[0])
        out["SROCC"] = float(spearmanr(e, r)[0])
    else:
        out["PLCC"] = out["SROCC"] = float("nan")
    out["RMSE"] = float(np.sqrt(np.mean((e - a) ** 2)))
    out["AUROC_high"] = auroc(e, a >= tau2)
    est_lab = np.digitize(e, [tau1, tau2])
    gt_lab = np.digitize(a, [tau1, tau2])
    for k, name in enumerate(("low", "med", "high")):
        out[f"IoU_{name}"] = iou(est_lab == k, gt_lab == k)
    vals = [out[f"IoU_{n}"] for n in ("low", "med", "high") if not np.isnan(out[f"IoU_{n}"])]
    out["mIoU"] = float(np.mean(vals)) if vals else float("nan")
    out["FP_clean"] = clean_fp_rate(e, a)
    return out


# ==========================================================================
# Masked metrics (Gen-SIRR) and SIR2 benchmark metrics (SI, LMSE)
# ==========================================================================
REFLECTION_MASK_THR = 5.0 / 255.0   # Gen-SIRR (arXiv 2512.06358): reflection mask |I - T| > 5/255
_MASK_TIE_TOL = 1e-6                # a difference of exactly 5 grey levels is not "> 5/255" (float32 rounding)
SI_C = (0.03 * 1.0) ** 2            # stabiliser of the structure index = SSIM's C2 for a data range of 1


def reflection_mask(mixture: np.ndarray, target: np.ndarray, threshold: float = REFLECTION_MASK_THR) -> np.ndarray:
    r"""Reflection mask :math:`M = \{\mathbf{x} : \max_c |I_c(\mathbf{x}) - T_c(\mathbf{x})| > \text{threshold}\}`.

    ``mixture`` (:math:`I`) and ``target`` (the transmission :math:`T`) are images in ``[0,1]``.  Gen-SIRR
    (Li et al., arXiv 2512.06358, Sec. 4.2) thresholds "the difference map between the input and the ground
    truth" at 5/255 and gives no further detail; here the mask is per pixel (a pixel belongs to it when any
    colour channel differs by more than the threshold) and is neither dilated nor smoothed.  The comparison
    is strict: a difference of exactly ``threshold`` is outside the mask (a tolerance of ``1e-6`` absorbs the
    float32 rounding of 8-bit data).  Returns a boolean ``H x W`` array.
    """
    d = np.abs(np.asarray(mixture, dtype=np.float64) - np.asarray(target, dtype=np.float64))
    if d.ndim == 3:
        d = d.max(axis=2)
    return d > float(threshold) + _MASK_TIE_TOL


def masked_psnr(restored: np.ndarray, target: np.ndarray, mixture: np.ndarray,
                threshold: float = REFLECTION_MASK_THR, min_pixels: int = 1) -> float:
    r"""PSNR inside the reflection mask (masked PSNR after Gen-SIRR, arXiv 2512.06358).

    .. math::
        \mathrm{PSNR}_M = 10\log_{10}\frac{1}{\max(\mathrm{MSE}_M,\,10^{-10})},\qquad
        \mathrm{MSE}_M = \frac{1}{|M|\,C}\sum_{\mathbf{x}\in M}\sum_{c}\big(\hat T_c(\mathbf{x}) - T_c(\mathbf{x})\big)^2,

    with :math:`M = \{|I - T| > \text{threshold}\}` from :func:`reflection_mask` (``mixture`` = :math:`I`,
    ``target`` = :math:`T`, ``restored`` = :math:`\hat T`; images in ``[0,1]``).  The mask depends only on the
    mixture and the target, so every method is scored on the same pixels; ``masked_psnr(mixture, target,
    mixture)`` is the *input-unchanged* row.  With a full mask the value equals :func:`psnr`.

    Returns **NaN when the mask is empty** (fewer than ``min_pixels`` pixels; default 1), e.g. for a clean
    image whose mixture equals its transmission – aggregate with ``np.nanmean`` and report the number of
    images that have a mask.
    """
    m = reflection_mask(mixture, target, threshold)
    if int(m.sum()) < max(1, int(min_pixels)):
        return float("nan")
    e = (np.asarray(restored, dtype=np.float64) - np.asarray(target, dtype=np.float64)) ** 2
    return float(10.0 * np.log10(1.0 / max(float(np.mean(e[m])), MSE_FLOOR)))


def masked_ssim(restored: np.ndarray, target: np.ndarray, mixture: np.ndarray,
                threshold: float = REFLECTION_MASK_THR, min_pixels: int = 1) -> float:
    r"""SSIM inside the reflection mask (masked SSIM after Gen-SIRR, arXiv 2512.06358).

    The SSIM map of ``restored`` against ``target`` is computed on the whole image exactly as in :func:`ssim`
    (11x11 Gaussian window, :math:`\sigma = 1.5`, averaged over the colour channels) and then averaged over
    the pixels of :math:`M = \{|I - T| > \text{threshold}\}` (:func:`reflection_mask`):

    .. math::
        \mathrm{SSIM}_M = \frac{1}{|M|}\sum_{\mathbf{x}\in M}\mathrm{SSIM}(\hat T, T)(\mathbf{x}).

    The local windows are *not* cropped to the mask, so a pixel on the mask border sees its unmasked
    neighbours.  With a full mask the value equals :func:`ssim`.  Returns **NaN when the mask is empty**
    (fewer than ``min_pixels`` pixels; default 1).
    """
    m = reflection_mask(mixture, target, threshold)
    if int(m.sum()) < max(1, int(min_pixels)):
        return float("nan")
    return float(ssim_map(restored, target)[m].mean())


def _gray64(im: np.ndarray) -> np.ndarray:
    return (luminance(im) if im.ndim == 3 else np.asarray(im)).astype(np.float64)


def structure_index(x: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None, local: bool = True,
                    sigma: float = 1.5, c: float = SI_C) -> float:
    r"""Structure index (SI) of the SIR2 benchmark (Wan et al., ICCV 2017, Eq. 4).

    .. math::
        \mathrm{SI}(x, y) = \frac{2\sigma_{xy} + c}{\sigma_x^2 + \sigma_y^2 + c},

    the contrast–structure part of SSIM without its luminance term, so a change of the mean intensity does
    not lower it (:math:`\sigma_x^2,\sigma_y^2` variances, :math:`\sigma_{xy}` covariance, :math:`c =
    (0.03\,L)^2 = 9\times10^{-4}` for the data range :math:`L = 1`, i.e. SSIM's :math:`C_2`).  Colour images
    are reduced to Rec.709 luminance.

    * ``local=True`` (default): the statistics are local, with SSIM's Gaussian window (:math:`\sigma = 1.5`,
      truncated at 3.5σ → 11x11, reflected borders), and the SI map is averaged over the image or over
      ``mask``.  The paper prints the formula without stating the support of the statistics; the local form
      is the usual reading (SSIM's ``cs`` term).
    * ``local=False``: one global variance / covariance over the image (or over the pixels of ``mask``),
      which gives the closed form :math:`\mathrm{SI}(a\,y + b,\; y) = (2a\sigma_y^2 + c)/((1+a^2)\sigma_y^2 + c)`.

    Range ``(-1, 1]``, higher is better, 1 for identical images and for ``x = ref + b``.  NaN when ``mask``
    has fewer than 16 pixels.
    """
    a, b = _gray64(ref), _gray64(x)
    if mask is not None:
        mask = np.asarray(mask).astype(bool)
        if mask.sum() < 16:
            return float("nan")
    if not local:
        if mask is not None:
            a, b = a[mask], b[mask]
        da, db = a - a.mean(), b - b.mean()
        return float((2.0 * np.mean(da * db) + c) / (np.mean(da * da) + np.mean(db * db) + c))
    g = lambda u: ndi.gaussian_filter(u, sigma, mode="reflect", truncate=3.5)
    mu_a, mu_b = g(a), g(b)
    va = g(a * a) - mu_a * mu_a
    vb = g(b * b) - mu_b * mu_b
    vab = g(a * b) - mu_a * mu_b
    si = (2.0 * vab + c) / (va + vb + c)
    return float(si[mask].mean() if mask is not None else si.mean())


def lmse(x: np.ndarray, ref: np.ndarray, window: int = 20, step: int = 10) -> float:
    r"""Local mean squared error (LMSE) of Grosse et al. (ICCV 2009), the first SIR2 benchmark metric.

    The image is covered by ``window x window`` patches :math:`w` with stride ``step`` (20 and 10, the
    values of the reference implementation; stride = half the window).  In every patch the estimate is
    rescaled by the least-squares gain before the squared error is taken, and the total is normalised by
    the energy of the reference in the same patches:

    .. math::
        \mathrm{LMSE}(x, y) = \frac{\sum_w \min_{\alpha}\lVert y_w - \alpha\,x_w\rVert^2}{\sum_w \lVert y_w\rVert^2},
        \qquad \alpha_w = \frac{\langle y_w, x_w\rangle}{\lVert x_w\rVert^2}
        \;(\alpha_w = 0 \text{ when } \lVert x_w\rVert^2 \le 10^{-5}),

    with :math:`y` = ``ref`` and :math:`x` the estimate, both reduced to Rec.709 luminance when they are
    colour images.  Each patch term equals :math:`\lVert y_w\rVert^2 - \langle y_w, x_w\rangle^2/\lVert
    x_w\rVert^2`.

    Lower is better: 0 for ``x = ref`` and for any locally rescaled copy (``x = a*ref``, ``a != 0`` – the
    metric is invariant to a local gain, not to an offset), 1 for an all-zero estimate or one orthogonal to
    the reference in every patch; range ``[0, 1]``.  SIR2 reports the similarity ``sLMSE = 1 - LMSE``
    (Wan et al., ICCV 2017, Eq. 3).  As in the reference code, rows / columns after the last full patch are
    not visited; an image smaller than ``window`` is treated as one patch.  NaN when the reference has no
    energy in the visited patches.
    """
    y, e = _gray64(ref), _gray64(x)
    if y.shape != e.shape:
        raise ValueError("x and ref must have the same spatial size")
    h, w = y.shape
    wh, ww = min(int(window), h), min(int(window), w)
    st = max(1, int(step))

    def patch_sums(u):
        v = np.lib.stride_tricks.sliding_window_view(u, (wh, ww))[::st, ::st]
        return v.sum(axis=(-1, -2))
    s_yy, s_xx, s_xy = patch_sums(y * y), patch_sums(e * e), patch_sums(y * e)
    ok = s_xx > 1e-5
    err = np.where(ok, s_yy - s_xy ** 2 / np.where(ok, s_xx, 1.0), s_yy)
    total = float(s_yy.sum())
    if total <= 0:
        return float("nan")
    return float(max(float(err.sum()), 0.0) / total)
