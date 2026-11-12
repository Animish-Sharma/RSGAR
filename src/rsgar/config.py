"""Configuration handling (YAML ↔ nested dict with defaults)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 0,
    "severity": {
        "fusion": "supervised",                    # supervised | entropy | individual:<family>
        "fusion_model": "auto",                    # logistic | hgb | auto (auto = what calibration selected)
        "target": "legacy",                        # legacy | pair (rsgar.severity_target.severity_target_mode)
        "families": ["spatial", "edge", "contrast", "frequency", "color"],
        "use_gate": True,
        "use_guided_filter": True,
        "gated_families": ["contrast", "frequency", "color"],
        "context_sigmas": [8.0, 24.0],
        "guided_radii": [4, 8, 16],
        "guided_eps": 1.0e-3,
        "gate": {"beta": 0.9, "tau_f": 2.5e-5, "tau_m": 1.0e-5, "tau_c": 4.0, "rho": 6.0},
        "regimes": {"tau1": 0.25, "tau2": 0.60, "delta": 0.08, "transition": "raised_cosine",
                    "adaptive": False},
        "cv_Cs": [0.003, 0.01, 0.03, 0.1],
        "cv_folds": 3,
        "cv_jobs": 4,                      # parallel CV fits (memory: each holds a copy of X)
        "pixels_per_image": 1500,
        # gradient-boosted alternative for the full five-family models (grid = source-grouped CV, calibration only)
        "hgb": {"enabled": True, "max_leaf_nodes": [4, 7, 15], "learning_rate": [0.1],
                "max_iter": [25, 50, 100, 200, 400], "min_samples_leaf": [100], "l2_regularization": [1.0],
                "clean_weight": [1, 2, 4, 8], "fp_weight": 1.0, "logloss_tolerance": 0.05,
                "cv_folds": 3},
        "features": {},
        "preprocess": {"denoise": True},
    },
    "restoration": {
        "severity_floor": 0.2,
        "veil": {"radius": 7, "base_sigma": 40.0, "clean_power": 2.0, "gate_power": 1.0, "dcp_mix": 1.0,
                 "dcp_power": 2.0},
        "low": {"eta_max": 0.99, "eta_min": 0.6, "sigma_thr": 0.012},
        "medium": {"omega": 0.8, "kappa": 0.5},
        "high": {"omega": 1.0, "kappa": 0.7, "mu": 0.05, "ghost_weight": 1.0},
        "variational": {"alpha": 0.9, "lam_T": 0.004, "p": 1.0, "lam_R": 2.0, "gamma0": 1.0,
                        "gamma_min": 0.05, "beta_gamma": 0.8, "zeta": 0.8, "rho": 0.02,
                        "admm_iters": 10, "cg_iters": 20},
        "track_mix": 0.3,              # weight of the variational (Track 1) output in med/high regimes
        "pyramid_levels": 5,
        "ghost_conf_thr": 6.0,
    },
    "baseline": {"lam": 0.005, "beta": 1.0, "eps": 1.0e-3, "prior": "l1", "rho": 0.05, "iters": 40,
                 "domain": "linear",
                 "sweep": {"low": 0.002, "med": 0.005, "high": 0.012}},
    # published baseline: Li & Brown, CVPR 2014 (see rsgar.restoration.baseline_li_brown for every choice)
    "li_brown": {"lam": 50.0, "beta0": 20.0, "eta": 2.0, "iters": 3, "threshold": "released", "domain": "srgb",
                 "normalization": "released"},  # the authors' released code (demo.m / septRelSmo.m)
}


def deep_update(base: Dict, upd: Mapping) -> Dict:
    for k, v in upd.items():
        if isinstance(v, Mapping) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def load_config(path: Optional[str] = None, overrides: Optional[Mapping] = None) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None and Path(path).exists():
        with open(path) as f:
            deep_update(cfg, yaml.safe_load(f) or {})
    if overrides:
        deep_update(cfg, overrides)
    return cfg
