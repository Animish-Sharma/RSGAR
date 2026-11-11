r"""Feature Family 4 – frequency-domain cues.

The image is partitioned into overlapping cosine-tapered blocks (short-time
DCT, ``N x N`` with stride ``N/2``).  For each block the radially averaged
power spectrum :math:`P(f_r)` is computed and three cues are derived:

* **spectral slope** – least-squares fit :math:`\log P = \alpha\log f_r + b`;
  defocused reflections add low/mid-frequency energy, steepening the decay,
  reported as :math:`-\alpha`;
* **mid/high energy ratio** :math:`\log_{10} E_{mid}/(E_{high}+\epsilon)`;
* **OTF mid-band anomaly** – excess mid-band energy relative to the power law
  fitted on the high band only (what a sharp, in-focus scene would predict):
  :math:`\log E_{mid} - \log \hat E_{mid}^{(high\text{-}fit)}`.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
from scipy import fft as sfft

from ..preprocessing import PreprocessedImage
from ..utils import extract_windows, grid_to_map
from ._base import FeatureResult, finalize

NAME = "frequency"
SUBFEATURES = ("spectral_slope", "mid_high_ratio", "midband_anomaly")


def _radial_bins(n: int):
    u = np.arange(n)
    r = np.sqrt(u[:, None] ** 2 + u[None, :] ** 2)
    rb = np.floor(r).astype(int)
    nb = n
    onehot = np.zeros((nb, n * n), np.float32)
    flat = rb.ravel()
    valid = flat < nb
    onehot[flat[valid], np.nonzero(valid)[0]] = 1.0
    cnt = onehot.sum(1)
    onehot[cnt > 0] /= cnt[cnt > 0, None]
    return onehot, np.arange(nb)


def _fit_lines(logf: np.ndarray, logp: np.ndarray):
    """Vectorised least squares ``logp = a logf + b`` along the last axis."""
    x = logf - logf.mean()
    a = (logp - logp.mean(-1, keepdims=True)) @ x / (x @ x)
    b = logp.mean(-1) - a * logf.mean()
    return a, b


def spectral_features(gray: np.ndarray, block: int = 32, stride: int = 16):
    wins, ys, xs = extract_windows(gray, block, stride)
    ny, nx = wins.shape[:2]
    w = wins.reshape(ny * nx, block, block)
    w = w - w.mean(axis=(1, 2), keepdims=True)
    taper = np.outer(np.hanning(block + 2)[1:-1], np.hanning(block + 2)[1:-1]).astype(np.float32)
    coeff = sfft.dctn(w * taper, type=2, axes=(1, 2), norm="ortho")
    power = coeff.reshape(len(w), -1) ** 2
    onehot, rad = _radial_bins(block)
    pr = power @ onehot.T + 1e-10          # (nwin, nbins)
    lo, mid_lo, mid_hi, hi = 1, block // 8, block // 4, block // 2
    sel = np.arange(lo, block)
    logf = np.log(rad[sel] + 0.5)
    logp = np.log(pr[:, sel])
    slope, _ = _fit_lines(logf, logp)
    e_mid = pr[:, mid_lo:mid_hi].sum(1)
    e_high = pr[:, hi:block].sum(1)
    ratio = np.log10(e_mid / (e_high + 1e-10))
    hsel = np.arange(mid_hi, block)
    a_h, b_h = _fit_lines(np.log(rad[hsel] + 0.5), np.log(pr[:, hsel]))
    msel = np.arange(mid_lo, mid_hi)
    pred_mid = np.exp(a_h[:, None] * np.log(rad[msel] + 0.5)[None, :] + b_h[:, None]).sum(1)
    anomaly = np.log10(e_mid + 1e-10) - np.log10(pred_mid + 1e-10)
    shp = gray.shape
    to_map = lambda v: grid_to_map(v.reshape(ny, nx), ys, xs, block, shp)
    return to_map(-slope), to_map(ratio), to_map(anomaly)


def extract(pp: PreprocessedImage, cfg: Optional[Mapping] = None, norm_table=None, weights=None) -> FeatureResult:
    cfg = dict(cfg or {})
    slope, ratio, anomaly = spectral_features(pp.lum_srgb, int(cfg.get("block", 32)), int(cfg.get("stride", 16)))
    res = FeatureResult(NAME, raw={"spectral_slope": slope, "mid_high_ratio": ratio, "midband_anomaly": anomaly})
    return finalize(res, norm_table, weights)
