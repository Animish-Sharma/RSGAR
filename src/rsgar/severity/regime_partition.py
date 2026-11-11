r"""Continuous severity map → smooth Low / Medium / High regime memberships.

With a raised-cosine step of half-width :math:`\delta`

.. math::
    h_\tau(s) = \begin{cases} 0 & s < \tau-\delta \\
    \tfrac12\left(1-\cos\frac{\pi (s-\tau+\delta)}{2\delta}\right) & |s-\tau| \le \delta \\
    1 & s > \tau+\delta \end{cases}

the memberships are

.. math::
    w_{low} = 1 - h_{\tau_1}(s),\quad w_{high} = h_{\tau_2}(s),\quad
    w_{med} = 1 - w_{low} - w_{high},

which satisfy :math:`w_{low}+w_{med}+w_{high}=1` and :math:`w_\cdot\ge0`
whenever :math:`\tau_1+\delta \le \tau_2-\delta`.  A sigmoid transition is also
available.  Thresholds default to :math:`\tau_1=0.25,\ \tau_2=0.60` and can
optionally be adapted per image with a multi-level Otsu split, clamped to a
band around the defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

LOW, MED, HIGH = 0, 1, 2
REGIME_NAMES = ("low", "medium", "high")


def raised_cosine_step(s: np.ndarray, tau: float, delta: float) -> np.ndarray:
    t = np.clip((s - tau + delta) / (2.0 * delta), 0.0, 1.0)
    return (0.5 * (1.0 - np.cos(np.pi * t))).astype(np.float32)


def sigmoid_step(s: np.ndarray, tau: float, delta: float) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-(s - tau) / (delta / 4.0)))).astype(np.float32)


@dataclass
class RegimeMaps:
    w_low: np.ndarray
    w_med: np.ndarray
    w_high: np.ndarray
    labels: np.ndarray
    tau1: float
    tau2: float

    def stack(self) -> np.ndarray:
        return np.stack([self.w_low, self.w_med, self.w_high], axis=0)


def adaptive_thresholds(s: np.ndarray, tau1: float, tau2: float, band: float = 0.1) -> Tuple[float, float]:
    from skimage.filters import threshold_multiotsu
    try:
        t = threshold_multiotsu(s, classes=3)
    except ValueError:
        return tau1, tau2
    t1 = float(np.clip(t[0], tau1 - band, tau1 + band))
    t2 = float(np.clip(t[1], tau2 - band, tau2 + band))
    return t1, max(t2, t1 + 0.15)


def hard_labels(s: np.ndarray, tau1: float = 0.25, tau2: float = 0.60) -> np.ndarray:
    lab = np.full(s.shape, MED, np.uint8)
    lab[s < tau1] = LOW
    lab[s >= tau2] = HIGH
    return lab


def partition(s: np.ndarray, tau1: float = 0.25, tau2: float = 0.60, delta: float = 0.08,
              transition: str = "raised_cosine", adaptive: bool = False) -> RegimeMaps:
    """Compute smooth regime memberships (exact partition of unity)."""
    s = np.clip(s.astype(np.float32), 0.0, 1.0)
    if adaptive:
        tau1, tau2 = adaptive_thresholds(s, tau1, tau2)
    delta = float(min(delta, (tau2 - tau1) / 2.0 - 1e-3))
    step = raised_cosine_step if transition == "raised_cosine" else sigmoid_step
    h1 = step(s, tau1, delta)
    h2 = step(s, tau2, delta)
    w_high = np.minimum(h2, h1)
    w_low = 1.0 - h1
    w_med = 1.0 - w_low - w_high
    w_med = np.clip(w_med, 0.0, 1.0)
    return RegimeMaps(w_low.astype(np.float32), w_med.astype(np.float32), w_high.astype(np.float32),
                      hard_labels(s, tau1, tau2), float(tau1), float(tau2))
