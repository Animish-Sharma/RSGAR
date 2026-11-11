"""Severity estimation: false-positive gate, multi-cue fusion, regime partition (Module D)."""

from .fusion import (SeverityCalibration, SeverityEstimator, SeverityResult, design_columns,
                     entropy_variance_fusion, fit_hgb, fit_normalization, fit_supervised, guided_filter,
                     install_calibration, model_tag, multiscale_guided_refine)
from .regime_partition import REGIME_NAMES, RegimeMaps, hard_labels, partition
from .sky_texture_gate import homogeneity_prior, texture_gate

__all__ = ["SeverityCalibration", "SeverityEstimator", "SeverityResult", "design_columns",
           "entropy_variance_fusion", "fit_hgb", "fit_normalization", "fit_supervised", "guided_filter",
           "install_calibration", "model_tag",
           "multiscale_guided_refine", "REGIME_NAMES", "RegimeMaps", "hard_labels", "partition",
           "homogeneity_prior", "texture_gate"]
