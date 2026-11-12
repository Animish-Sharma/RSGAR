"""Real-pair severity target (``rsgar.real_severity_target``): registration, photometric fit, tolerant terms."""

import cv2
import numpy as np
import pytest

from rsgar import real_severity_target as RT
from rsgar.severity_target import pair_severity_target


def _shift(img, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = img.shape[:2]
    return np.clip(cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), 0, 1)


def _gain(img, g):
    return RT.linear_to_srgb(RT.srgb_to_linear(img) * np.asarray(g)[None, None]).astype(np.float32)


def _interior(a, b=12):
    return a[b:-b, b:-b]


@pytest.fixture(scope="module")
def reflected_pair(scenes):
    """A textured transmission plus a smooth, local additive reflection (encoded values)."""
    t = scenes["coffee"]
    h, w = t.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    blob = np.exp(-(((yy - 90) / 35.0) ** 2 + ((xx - 160) / 45.0) ** 2))
    r = 0.35 * blob[..., None] * np.array([1.0, 0.95, 0.9])[None, None]
    i = np.clip(t + r, 0, 1).astype(np.float32)
    return i, t, blob


def test_identical_inputs_give_exactly_zero(scenes):
    for name in ("coffee", "dead_leaves"):
        img = scenes[name]
        s = RT.real_severity_target(img, img)
        assert s.dtype == np.float32 and s.shape == img.shape[:2]
        assert float(np.abs(s).max()) == 0.0
    u8 = np.clip(np.rint(scenes["rocket"] * 255), 0, 255).astype(np.uint8)
    assert float(RT.real_severity_target(u8, u8).max()) == 0.0
    grey = scenes["rocket"].mean(axis=2)
    assert float(RT.real_severity_target(grey, grey).max()) == 0.0


def test_output_range_and_shape(reflected_pair):
    i, t, _ = reflected_pair
    s, comps = RT.real_severity_target(i, t, return_components=True)
    assert s.shape == i.shape[:2] and s.dtype == np.float32
    assert 0.0 <= float(s.min()) and float(s.max()) <= 1.0
    for key in ("veil", "structure", "maxrf", "valid", "registration", "photometric"):
        assert key in comps


def test_without_corrections_it_is_the_pair_target(reflected_pair):
    i, t, _ = reflected_pair
    s = RT.real_severity_target(i, t, register=False, photometric="none", shift_radius=0, veil_mode="signed",
                                maxrf_tolerance=0)
    np.testing.assert_allclose(s, pair_severity_target(i, t), atol=1e-6)


def test_registration_recovers_a_subpixel_translation(scenes):
    t = scenes["astronaut"]
    tp = _shift(t, 2.4, -1.3)                 # tp(x) = t(x - d)
    reg = RT.register_pair(t, tp, "euclidean", method="auto")
    assert reg["accepted"]
    # the warp maps mixture coordinates into tp coordinates: x + d
    np.testing.assert_allclose(reg["warp"][:, 2], [2.4, -1.3], atol=0.25)
    err = np.abs(_interior(reg["transmission"]) - _interior(t)).mean()
    assert err < np.abs(_interior(tp) - _interior(t)).mean() / 3


@pytest.mark.parametrize("method", ["ecc", "sift"])
def test_registration_methods_and_identity_fallback(scenes, method):
    t = scenes["chelsea"]
    reg = RT.register_pair(t, _shift(t, -1.7, 0.8), "euclidean", method=method)
    assert reg["accepted"]
    flat = np.full((64, 64, 3), 0.5, np.float32)
    reg = RT.register_pair(flat, flat, method=method)
    assert not reg["accepted"] and np.allclose(reg["warp"], np.eye(2, 3))


def test_photometric_fit_recovers_gain_despite_a_reflection(reflected_pair):
    i, t, _ = reflected_pair
    g = np.array([1.2, 1.1, 1.3])             # T~ brighter than the transmission inside I
    fit = RT.fit_photometric(i, _gain(t, g), mode="gain", space="linear", trim_lo=0.05, trim_hi=0.5)
    np.testing.assert_allclose(fit["gain"], 1.0 / g, rtol=0.03)
    with pytest.raises(ValueError):
        RT.fit_photometric(i, t, mode="bogus")


def test_exposure_difference_is_not_severity(scenes):
    t = scenes["motorcycle"]
    darker = _gain(t, [0.8, 0.82, 0.78])      # the captured T is darker; no reflection at all
    naive = pair_severity_target(t, darker)
    real = RT.real_severity_target(t, darker)
    assert float((naive >= 0.25).mean()) > 0.15
    assert float((_interior(real) >= 0.25).mean()) < 0.02


def test_misalignment_is_not_severity(scenes):
    t = scenes["dead_leaves"]
    tp = _gain(_shift(t, 1.6, 2.2), [0.9, 0.9, 0.9])
    naive = pair_severity_target(t, tp)
    real = RT.real_severity_target(t, tp)
    assert float((_interior(real) >= 0.6).mean()) < 0.25 * max(float((_interior(naive) >= 0.6).mean()), 1e-3)
    assert float(_interior(real).mean()) < 0.5 * float(_interior(naive).mean())


def test_reflection_is_found_under_capture_errors(reflected_pair):
    i, t, blob = reflected_pair
    tp = _gain(_shift(t, -2.1, 1.2), [1.15, 1.1, 1.2])
    s = RT.real_severity_target(i, tp)
    inside, outside = blob > 0.6, blob < 0.05
    assert float(s[inside].mean()) > 0.5
    assert float(_interior(np.where(outside, s, 0)).sum() / max(_interior(outside).sum(), 1)) < 0.1
    truth = pair_severity_target(i, t)
    assert np.corrcoef(_interior(s).ravel(), _interior(truth).ravel())[0, 1] > 0.9


def test_shift_tolerant_residual_keeps_a_uniform_veil_and_drops_an_edge():
    h, w = 64, 64
    t = np.zeros((h, w, 3))
    t[:, 32:] = 0.8                           # one vertical edge
    i = t + 0.1                               # uniform veil
    tol = RT._tolerant_residual(i, t, 2, 1.0, "max")
    # away from the edge (more than radius + 3 sigma) the veil is kept exactly; next to a step edge a shifted T
    # can be brighter than I, so the minimum over shifts trims the veil there (the price of the tolerance)
    np.testing.assert_allclose(tol[8:-8, 8:26], 0.1, atol=1e-6)
    np.testing.assert_allclose(tol[8:-8, 38:56], 0.1, atol=1e-6)
    shifted = np.roll(t, 2, axis=1)           # the same edge, two pixels off, no veil
    no_tol = RT._tolerant_residual(t, shifted, 0, 1.0, "max")
    with_tol = RT._tolerant_residual(t, shifted, 2, 1.0, "max")
    assert float(no_tol[8:-8, 20:44].max()) > 0.2
    assert float(with_tol[8:-8, 20:44].max()) < 1e-6


def test_parameter_validation(reflected_pair):
    i, t, _ = reflected_pair
    with pytest.raises(TypeError):
        RT.real_severity_target(i, t, not_a_parameter=1)
    with pytest.raises(ValueError):
        RT.real_severity_target(i, t, veil_mode="bogus")
    with pytest.raises(ValueError):
        RT.real_severity_target(i, t[:-1])
    assert RT.real_target_params({"shift_radius": 1})["shift_radius"] == 1
    with pytest.raises(KeyError):
        RT.real_target_params({"nope": 1})
