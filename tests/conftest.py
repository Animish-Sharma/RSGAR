"""Shared fixtures: deterministic clean and reflection-contaminated images (offline)."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from rsgar.physics_synthesis import SynthesisParams, dead_leaves, synthesize  # noqa: E402
from rsgar.preprocessing import to_float  # noqa: E402


def _crop(img, size=256, y=0, x=0):
    import cv2
    h, w = img.shape[:2]
    s = min(h, w)
    c = img[y:y + s, x:x + s] if (y + s <= h and x + s <= w) else img[:s, :s]
    return np.ascontiguousarray(cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA), np.float32)


@pytest.fixture(scope="session")
def scenes():
    """Natural scenes bundled with scikit-image (no network needed)."""
    from skimage import data
    return {
        "coffee": _crop(to_float(data.coffee()), x=100),
        "rocket": _crop(to_float(data.rocket()), x=150),
        "astronaut": _crop(to_float(data.astronaut())),
        "chelsea": _crop(to_float(data.chelsea()), x=60),
        "motorcycle": _crop(to_float(data.stereo_motorcycle()[0]), x=120),
        "dead_leaves": dead_leaves((256, 256), np.random.default_rng(3)),
    }


@pytest.fixture(scope="session")
def clean_image(scenes):
    return scenes["rocket"]


@pytest.fixture(scope="session")
def contaminated_samples(scenes):
    """Six physically synthesised pairs with spatially non-uniform reflections."""
    pairs = [("coffee", "astronaut"), ("rocket", "chelsea"), ("astronaut", "motorcycle"),
             ("chelsea", "dead_leaves"), ("motorcycle", "coffee"), ("dead_leaves", "rocket")]
    out = []
    for k, (t, r) in enumerate(pairs):
        p = SynthesisParams(glass_type="single", thickness_mm=6.0, theta_deg=35.0, azimuth_deg=30.0 * k,
                            strength=0.55, mask_type=["diffuse", "sheet", "mixed"][k % 3], sigma_r_min=2.0,
                            sigma_r_max=4.5, seed=100 + k)
        s = synthesize(scenes[t], scenes[r], p, np.random.default_rng(100 + k))
        out.append(s)
    return out
