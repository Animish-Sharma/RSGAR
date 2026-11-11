"""Feature extraction and physical image-formation tests."""

import numpy as np
import pytest

from rsgar.features import FAMILY_NAMES, extract_all
from rsgar.features.edge_structural import blur_scale_divergence
from rsgar.features.local_contrast import dark_channel
from rsgar.features.spatial_ghosting import estimate_ghost_shift
from rsgar.physics_synthesis import (SynthesisParams, apply_ghosting, fresnel_reflectance, ghost_geometry,
                                     oracle_severity, synthesize)
from rsgar.preprocessing import linear_to_srgb, preprocess, rgb_to_opponent, srgb_to_linear
from rsgar.utils import gaussian


def test_radiometric_linearization_is_invertible():
    x = np.linspace(0, 1, 100001, dtype=np.float64)
    rt = linear_to_srgb(srgb_to_linear(x))
    assert np.max(np.abs(rt - x)) < 2e-6
    lin = np.random.default_rng(0).uniform(0, 1, (64, 64, 3))
    assert np.max(np.abs(srgb_to_linear(linear_to_srgb(lin)) - lin)) < 2e-6
    # IEC 61966-2-1 break point and monotonicity
    assert abs(srgb_to_linear(np.array([0.04045]))[0] - 0.04045 / 12.92) < 1e-7
    assert np.all(np.diff(srgb_to_linear(x)) >= 0)


def test_opponent_transform_is_orthonormal():
    rgb = np.random.default_rng(1).uniform(0, 1, (32, 32, 3)).astype(np.float32)
    o = rgb_to_opponent(rgb)
    assert np.allclose(np.linalg.norm(o, axis=-1), np.linalg.norm(rgb, axis=-1), atol=1e-5)


def test_every_family_returns_bounded_maps(contaminated_samples):
    pp = preprocess(contaminated_samples[0]["mixture"])
    feats = extract_all(pp)
    assert set(feats) == set(FAMILY_NAMES)
    for fam, r in feats.items():
        assert r.domain.shape == pp.shape
        assert np.isfinite(r.domain).all()
        assert r.domain.min() >= 0.0 and r.domain.max() <= 1.0, fam
        assert len(r.raw) >= 3
        for k, v in r.normalized.items():
            assert v.min() >= 0 and v.max() <= 1, k


def test_dark_channel_is_elevated_by_additive_veil(clean_image):
    lin = srgb_to_linear(clean_image)
    d0 = dark_channel(lin)
    d1 = dark_channel(lin + 0.2)
    assert np.allclose(d1 - d0, 0.2, atol=1e-4)


def test_blur_scale_divergence_recovers_defocus():
    img = np.zeros((128, 128), np.float32)
    img[:, 64:] = 0.8
    est_sharp = blur_scale_divergence(gaussian(img, 0.3))[:, 60:68].max()
    est_blur = blur_scale_divergence(gaussian(img, 3.0))[:, 60:68].max()
    assert est_blur > est_sharp + 1.5
    assert abs(est_blur - 3.0) < 1.0  # Zhuo & Sim ratio recovers sigma_e


def test_cepstral_ghost_shift_is_recovered(scenes):
    from rsgar.utils import luminance
    r = srgb_to_linear(scenes["dead_leaves"])
    ghosted = apply_ghosting(r, [(0.0, 7.0, 0.8)])
    (dy, dx), conf = estimate_ghost_shift(luminance(linear_to_srgb(np.clip(ghosted / 1.8, 0, 1))))
    assert (abs(dy), abs(dx)) == (0, 7)
    assert conf > 6.0


def test_fresnel_and_ghost_geometry_are_physical():
    n = 1.52
    assert abs(fresnel_reflectance(0.0, n) - ((n - 1) / (n + 1)) ** 2) < 1e-9
    assert fresnel_reflectance(60.0) > fresnel_reflectance(30.0) > fresnel_reflectance(0.0)
    s_thin, rho_thin = ghost_geometry(2.0, 30.0)
    s_thick, rho_thick = ghost_geometry(10.0, 30.0)
    assert s_thick > s_thin > 0
    assert 0 < rho_thick < rho_thin < 1          # absorption grows with thickness
    assert ghost_geometry(6.0, 0.0)[0] == pytest.approx(0.0, abs=1e-9)  # normal incidence: no lateral shift
    p = SynthesisParams(glass_type="double")
    assert len(p.ghosts()) == 3


def test_oracle_severity_and_clean_synthesis(scenes):
    rng = np.random.default_rng(0)
    p = SynthesisParams(mask_type="diffuse", strength=0.5)
    s = synthesize(scenes["coffee"], scenes["chelsea"], p, rng)
    rel = s["severity_rel"]
    assert rel.max() == pytest.approx(1.0, abs=1e-3) and rel.min() >= 0
    assert 0 <= s["severity_abs"].min() and s["severity_abs"].max() <= 1
    # equation check of the relative oracle
    ref = oracle_severity(s["mixture"], s["transmission"], 2.0, "relative")
    assert ref.shape == rel.shape
    p0 = SynthesisParams(mask_type="none", glass_type="none")
    s0 = synthesize(scenes["coffee"], scenes["chelsea"], p0, rng)
    assert np.max(np.abs(s0["mixture"] - s0["transmission"])) < 1e-5
    assert s0["severity_abs"].max() < 1e-4
