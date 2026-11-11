"""RSGAR – Reflection-Severity-Guided Adaptive Restoration for single-image reflection removal.

Authors: Swati Y & Animish Sharma.
"""

__version__ = "1.0.0"

from .config import DEFAULT_CONFIG, load_config
from .pipeline import RSGAR, RSGARResult
from .preprocessing import linear_to_srgb, preprocess, srgb_to_linear
from .restoration.baseline_uniform import uniform_restore
from .severity.fusion import SeverityCalibration, SeverityEstimator

__all__ = ["DEFAULT_CONFIG", "load_config", "RSGAR", "RSGARResult", "linear_to_srgb", "preprocess", "srgb_to_linear",
           "uniform_restore", "SeverityCalibration", "SeverityEstimator", "__version__"]
