r"""End-to-end RSGAR pipeline.

.. code-block:: text

    I (sRGB) ─► preprocessing ─► 5 feature families ─► gate + fusion + guided filter ─► S(x)
         │                                                                        │
         │                         ┌──────── regime memberships (w_low, w_med, w_high)
         ▼                         ▼
    veil estimate R̂_veil ─► Low / Medium / High operators ─┐
                         └► spatially varying ADMM solver ──┴─► Laplacian-pyramid blend ─► T̂ (sRGB)

The final estimate is

.. math::
    \hat T = \mathrm{PyrBlend}\big(\{T_{low},\;(1-m)T_{med}+mT_{var},\;(1-m)T_{high}+mT_{var}\},
             \{w_{low}, w_{med}, w_{high}\}\big)

with track-mixing weight :math:`m`.  Any severity map can be injected
(``severity_override``) – this is how the oracle upper bound and the
*constant-severity* uniform control are produced with identical operators.

**Hybrid high-severity operator** (``restoration.high_operator: li_brown``;
the default ``native`` is the formula above).  The background layer
:math:`T_{LB}` of Li & Brown (CVPR 2014), computed once per image with the
top-level ``li_brown`` settings, takes the place of the High-regime branch and,
with weight :math:`\mu` = ``restoration.li_brown_medium_mix``, of part of the
Medium-regime branch:

.. math::
    \hat T = \mathrm{PyrBlend}\big(\{T_{low},\;
             (1-\mu)\,[(1-m)T_{med}+mT_{var}] + \mu\,T_{LB},\; T_{LB}\},
             \{w_{low}, w_{med}, w_{high}\}\big).

The Low-regime branch and the memberships are those of the native pipeline, so
pixels whose blending footprint lies entirely in the Low regime are unchanged,
and an image without any Medium or High membership (:math:`\mathcal{S}\equiv0`)
is returned as the Low branch, exactly as in native mode.

**Gradient-threshold high-severity operator** (``restoration.high_operator:
yang``).  A drop-in replacement of :math:`T_{high}` in the first formula, and of
nothing else: the High-regime branch is the veil-subtracted observation passed
through the closed-form reflection suppression of Yang et al. (CVPR 2019) with
the severity-driven per-pixel gradient threshold
:math:`h(\mathbf{x}) = h_{max}\mathcal{S}(\mathbf{x})^{\gamma}`
(:func:`rsgar.restoration.regime_operators.yang_high_operator`, settings
``restoration.yang``: ``h_max``, ``gamma``, ``eps``, ``omega``).  The veil
estimate, the Low and Medium branches, ``track_mix``, the memberships and the
pyramid blend are those of the native pipeline, so with
:math:`\mathcal{S}\equiv0` the output is the Low branch as in native mode.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

import numpy as np

from .config import load_config
from .features.spatial_ghosting import estimate_ghost_shift
from .preprocessing import PreprocessedImage, linear_to_srgb, preprocess, to_float
from .restoration.pyramid_blender import pyramid_blend
from .restoration.regime_operators import (estimate_veil, high_operator, hybrid_settings, li_brown_branch,
                                           low_operator, medium_operator, structure_maps, yang_high_operator,
                                           yang_settings)
from .restoration.variational_admm import VariationalConfig, variational_restore
from .severity.fusion import SeverityCalibration, SeverityEstimator, SeverityResult
from .severity.regime_partition import RegimeMaps


@dataclass
class RSGARResult:
    restored: np.ndarray                 # sRGB [0,1]
    S: np.ndarray
    regimes: RegimeMaps
    severity: Optional[SeverityResult]
    branches: Dict[str, np.ndarray] = field(default_factory=dict)   # sRGB branch outputs
    veil: Optional[np.ndarray] = None
    timings: Dict[str, float] = field(default_factory=dict)
    ghost_shift: tuple = (0, 0)
    ghost_conf: float = 0.0


class RSGAR:
    """Reflection-Severity-Guided Adaptive Restoration."""

    def __init__(self, cfg: Optional[Mapping] = None, calibration: Optional[SeverityCalibration] = None):
        self.cfg = load_config(None, cfg)
        hybrid_settings(self.cfg["restoration"])     # reject an unknown high_operator / mix at construction
        yang_settings(self.cfg["restoration"])       # ... and malformed restoration.yang settings
        self.estimator = SeverityEstimator(self.cfg["severity"], calibration)

    def estimate_severity(self, img: np.ndarray, pp: Optional[PreprocessedImage] = None, **kw) -> SeverityResult:
        return self.estimator.analyze(img, pp, **kw)

    def li_brown_output(self, img: np.ndarray) -> np.ndarray:
        """Li & Brown background layer of ``img`` (sRGB ``[0,1]``) with this model's ``li_brown`` settings.

        This is the array :meth:`restore` computes for ``restoration.high_operator: li_brown``; pass it
        back as ``li_brown_precomputed`` to evaluate several restoration settings on one image without
        repeating the solve (it does not depend on the severity map or on any ``restoration`` key).
        """
        x = to_float(img)
        return li_brown_branch(x, x.shape, self.cfg.get("li_brown"))[0]

    def restore(self, img: np.ndarray, severity_override: Optional[np.ndarray] = None,
                severity: Optional[SeverityResult] = None, keep_branches: bool = False,
                rcfg_override: Optional[Mapping] = None,
                li_brown_precomputed: Optional[np.ndarray] = None) -> RSGARResult:
        """Restore ``img``.

        ``li_brown_precomputed`` – output of :meth:`li_brown_output` (``li_brown_restore``) for this
        image.  Only read when ``restoration.high_operator`` is ``li_brown``; when it is ``None`` the
        layer separation is computed here, at most once per call.  Ignored for ``native`` and ``yang``.
        """
        t0 = time.perf_counter()
        rc = dict(self.cfg["restoration"])
        if rcfg_override:
            from .config import deep_update
            import copy
            rc = deep_update(copy.deepcopy(rc), rcfg_override)
        hop, lb_mix = hybrid_settings(rc)
        yang_cfg = yang_settings(rc) if hop == "yang" else None
        timings = {}
        if severity is None and severity_override is None:
            severity = self.estimator.analyze(to_float(img))
        pp = severity.pp if severity is not None else preprocess(to_float(img), **self.cfg["severity"].get("preprocess", {}))
        timings["severity"] = time.perf_counter() - t0
        S = np.clip(severity_override if severity_override is not None else severity.S, 0, 1).astype(np.float32)
        s0 = float(rc.get("severity_floor", 0.0))
        if s0 > 0 and severity_override is None:
            # restoration operating point: dead-zone that absorbs the estimator's
            # regression-to-the-mean bias on clean pixels (tuned on calibration data)
            S = np.clip((S - s0) / (1.0 - s0), 0, 1).astype(np.float32)
        regimes = self.estimator.regimes_for(S)

        t1 = time.perf_counter()
        lin = pp.linear
        veil = estimate_veil(lin, S, **rc["veil"])
        blur_norm = None
        if severity is not None and "edge" in severity.features:
            blur_norm = severity.features["edge"].normalized.get("edge_blur_sigma")
        (gdy, gdx), gconf = estimate_ghost_shift(pp.lum_srgb, S)
        sm = structure_maps(pp, blur_norm, (gdy, gdx), gconf, float(rc.get("ghost_conf_thr", 6.0)))

        t_low = low_operator(pp, **rc["low"])
        need_med = float(regimes.w_med.max()) > 1e-4
        need_high = float(regimes.w_high.max()) > 1e-4
        mix = float(rc.get("track_mix", 0.5))
        t_med = medium_operator(pp, S, veil, sm, **rc["medium"]) if need_med else lin
        t_var = None
        lb_srgb = None
        if hop in ("native", "yang"):
            if not need_high:
                t_high = lin
            elif hop == "native":
                t_high = high_operator(pp, S, veil, sm, **rc["high"])
            else:
                # Yang et al. (2019) with the per-pixel threshold h(x) = h_max * S^gamma on the veil-subtracted
                # image: only T_high changes; track_mix below and the Medium branch are those of native.
                t3 = time.perf_counter()
                t_high = yang_high_operator(pp, S, veil, **yang_cfg)
                timings["yang"] = time.perf_counter() - t3
            if (need_med or need_high) and mix > 0:
                t_var = variational_restore(lin, S, veil, sm.edge_keep, VariationalConfig(**rc["variational"]))
                t_med = (1 - mix) * t_med + mix * t_var
                t_high = (1 - mix) * t_high + mix * t_var
        else:
            # Hybrid: the Li & Brown background layer is the High-regime branch.
            #  * It is NOT mixed with the variational track: track_mix would give the high regime
            #    (1-m) T_LB + m T_var and re-introduce the reflection that T_var leaves there, which is
            #    the weakness this operator is meant to remove.  track_mix keeps its meaning for the
            #    native part of the Medium branch only.
            #  * Medium branch = (1-lb_mix) * [native medium, incl. track_mix] + lb_mix * T_LB.
            #  * The Low branch and the memberships are untouched, and T_LB only enters a branch whose
            #    regime has non-zero membership: with S == 0 everywhere the output is the Low branch
            #    exactly as in native mode.  The solver then runs only if keep_branches asks to see it.
            lb_med = need_med and lb_mix > 0
            if need_med and mix > 0 and lb_mix < 1:
                t_var = variational_restore(lin, S, veil, sm.edge_keep, VariationalConfig(**rc["variational"]))
                t_med = (1 - mix) * t_med + mix * t_var
            t_high = lin
            if need_high or lb_med or keep_branches:      # keep_branches: always expose it for inspection
                t3 = time.perf_counter()
                lb_srgb, t_lb = li_brown_branch(pp.srgb, lin.shape, self.cfg.get("li_brown"), li_brown_precomputed)
                timings["li_brown"] = time.perf_counter() - t3
                if lb_med:
                    t_med = ((1 - lb_mix) * t_med + lb_mix * t_lb).astype(np.float32)
                if need_high:
                    t_high = t_lb
        timings["operators"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        if need_med or need_high:
            out_lin = pyramid_blend([t_low, t_med, t_high], [regimes.w_low, regimes.w_med, regimes.w_high],
                                    int(rc.get("pyramid_levels", 5)))
        else:
            out_lin = t_low
        out = linear_to_srgb(np.clip(out_lin, 0, 1))
        timings["blend"] = time.perf_counter() - t2
        timings["total"] = time.perf_counter() - t0
        branches = {}
        if keep_branches:
            branches = {"low": linear_to_srgb(np.clip(t_low, 0, 1)), "medium": linear_to_srgb(np.clip(t_med, 0, 1)),
                        "high": linear_to_srgb(np.clip(t_high, 0, 1))}
            if t_var is not None:
                branches["variational"] = linear_to_srgb(np.clip(t_var, 0, 1))
            if lb_srgb is not None:
                branches["li_brown"] = lb_srgb          # raw Li & Brown output (sRGB), before any blending
        return RSGARResult(out, S, regimes, severity, branches, veil, timings, sm.ghost_shift, gconf)
