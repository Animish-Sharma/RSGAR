"""Yang et al. (CVPR 2019) baseline, its severity-weighted variant and ``restoration.high_operator: yang``.

Covers: output shape / dtype / range, a constant image left unchanged, the closed-form DCT solve (it
reconstructs an image from its own unthresholded gradients, satisfies the paper's Eq. 9 with spatial
operators and equals the literal Eq. 13), the gradient threshold, identity at S == 0 and the uniform method
at S == 1, RSGAR end to end with the new operator (only the High branch differs from native), the config
validation, and a synthetic blurred reflection confined to a region where the error against the transmission
inside the High region drops below that of the input.
"""

from pathlib import Path

import numpy as np
import pytest

from rsgar import RSGAR, load_config
from rsgar.evaluation import psnr
from rsgar.restoration.baseline_yang import (PAPER_REAL_EPS, PAPER_SYNTHETIC_PARAMS, YangConfig, laplacian_dct_eigs,
                                             severity_threshold, threshold_gradients, yang_reflection_suppression,
                                             yang_restore, yang_severity_weighted, yang_solve)
from rsgar.restoration.regime_operators import (HIGH_OPERATORS, YANG_HIGH_DEFAULTS, hybrid_settings,
                                                yang_high_operator, yang_settings)
from rsgar.utils import dct2, dx, dxT, dy, dyT, gaussian, idct2, laplacian

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default_config.yaml"


def _region_reflection_case(scenes, background="rocket", reflection="astronaut", strength=0.35, sigma=5.0, soft=6.0):
    """Sharp transmission + a Gaussian-blurred (low-gradient) reflection confined to a soft-edged rectangle.

    Returns ``(transmission, mixture, region mask, severity)``; the severity is 0.95 inside the region, falls
    to 0 with the reflection at its border and is exactly 0 far away from it.
    """
    mask = np.zeros((256, 256), np.float32)
    mask[56:200, 72:216] = 1.0
    soft_mask = gaussian(mask, soft)
    soft_mask[soft_mask < 1e-3] = 0.0
    refl = gaussian(scenes[reflection], sigma) * strength * soft_mask[..., None]
    mixture = np.clip(scenes[background] + refl, 0, 1).astype(np.float32)
    return scenes[background], mixture, mask.astype(bool), (0.95 * soft_mask).astype(np.float32)


# --------------------------------------------------------------------------- shape, range, defaults
def test_defaults_are_the_papers_synthetic_settings():
    assert PAPER_SYNTHETIC_PARAMS == {"h": 0.03, "eps": 1e-6} and PAPER_REAL_EPS == 1e-8
    assert (YangConfig().h, YangConfig().eps) == (0.03, 1e-6)
    import inspect
    sig = inspect.signature(yang_reflection_suppression)
    assert (sig.parameters["h"].default, sig.parameters["eps"].default) == (0.03, 1e-6)
    sig = inspect.signature(yang_severity_weighted)
    assert list(sig.parameters)[:3] == ["img", "S", "h_max"]


@pytest.mark.parametrize("shape", [(64, 48, 3), (33, 70), (40, 40, 3)])
def test_output_shape_dtype_and_range(shape):
    rng = np.random.default_rng(0)
    img = rng.random(shape).astype(np.float32)
    s = rng.random(shape[:2]).astype(np.float32)
    for out in (yang_reflection_suppression(img), yang_reflection_suppression(img, h=0.1, eps=PAPER_REAL_EPS),
                yang_severity_weighted(img, s), yang_severity_weighted(img, s, h_max=0.1, gamma=2.0, eps=1e-8)):
        assert out.shape == shape and out.dtype == np.float32
        assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0


def test_uint8_input_and_restore_wrapper(clean_image):
    u8 = np.round(clean_image * 255).astype(np.uint8)
    out = yang_reflection_suppression(u8, h=0.05)
    assert out.shape == u8.shape and out.dtype == np.float32 and 0.0 <= out.min() and out.max() <= 1.0
    np.testing.assert_allclose(out, yang_reflection_suppression(u8.astype(np.float32) / 255.0, h=0.05), atol=1e-6)
    np.testing.assert_array_equal(yang_restore(clean_image, h=0.05), yang_reflection_suppression(clean_image, 0.05))
    np.testing.assert_array_equal(yang_restore(clean_image, YangConfig(h=0.02, eps=1e-8)),
                                  yang_reflection_suppression(clean_image, 0.02, 1e-8))


def test_bad_arguments_are_rejected(clean_image):
    with pytest.raises(ValueError, match="h must"):
        yang_reflection_suppression(clean_image, h=-0.1)
    with pytest.raises(ValueError, match="eps"):
        yang_reflection_suppression(clean_image, eps=-1.0)
    with pytest.raises(ValueError, match="shape"):
        yang_severity_weighted(clean_image, np.zeros((8, 8), np.float32))
    with pytest.raises(ValueError, match="gamma"):
        yang_severity_weighted(clean_image, np.zeros(clean_image.shape[:2]), gamma=0.0)
    with pytest.raises(ValueError, match="h_max"):
        yang_severity_weighted(clean_image, np.zeros(clean_image.shape[:2]), h_max=-1.0)
    with pytest.raises(ValueError, match="H x W"):
        yang_reflection_suppression(np.zeros(5))


# --------------------------------------------------------------------------- constant image
@pytest.mark.parametrize("value", [0.0, 0.37, 1.0])
def test_constant_image_is_unchanged(value):
    img = np.full((48, 64, 3), value, np.float32)
    s = np.random.default_rng(1).random((48, 64)).astype(np.float32)
    for h in (0.0, 0.03, 0.5):
        np.testing.assert_allclose(yang_reflection_suppression(img, h=h), img, atol=1e-6)
        np.testing.assert_allclose(yang_severity_weighted(img, s, h_max=h), img, atol=1e-6)
    np.testing.assert_allclose(yang_reflection_suppression(img[..., 0], eps=PAPER_REAL_EPS), img[..., 0], atol=1e-6)


# --------------------------------------------------------------------------- the DCT solve
@pytest.mark.parametrize("shape", [(64, 64), (37, 90, 3)])
@pytest.mark.parametrize("eps", [0.0, 1e-8, 1e-6, 1e-2])
def test_solve_reconstructs_an_image_from_its_own_gradients(shape, eps):
    y = np.random.default_rng(2).random(shape)
    np.testing.assert_allclose(yang_solve(dx(y), dy(y), y, eps), y, atol=1e-10)


def test_zero_threshold_returns_the_input(scenes):
    for name in ("rocket", "dead_leaves"):
        img = scenes[name]
        np.testing.assert_allclose(yang_reflection_suppression(img, h=0.0), img, atol=1e-6)
        np.testing.assert_allclose(yang_reflection_suppression(img, h=0.0, eps=PAPER_REAL_EPS), img, atol=1e-6)


def test_dct_eigenvalues_diagonalise_the_neumann_laplacian():
    u = np.random.default_rng(3).random((40, 56))
    k = laplacian_dct_eigs(u.shape)
    assert k.shape == u.shape and k[0, 0] == 0.0 and (k <= 0).all()
    m, n = 7, 11                                               # the paper's formula, entry by entry
    assert k[m, n] == pytest.approx(2.0 * (np.cos(m * np.pi / 40) + np.cos(n * np.pi / 56) - 2.0))
    np.testing.assert_allclose(dct2(laplacian(u)), k * dct2(u), atol=1e-12)     # F_c(L(T)) = K o F_c(T)
    np.testing.assert_allclose(laplacian(u), -(dxT(dx(u)) + dyT(dy(u))), atol=0)  # L = div grad, div = -grad^T


@pytest.mark.parametrize("eps", [1e-6, 1e-3])
def test_solution_satisfies_eq9_and_equals_the_literal_eq13(eps):
    """(L^2 + eps) T = L(div(delta_h(grad Y))) + eps Y, checked with spatial operators on thresholded gradients."""
    y = np.random.default_rng(4).random((48, 40, 3))
    gx, gy = threshold_gradients(dx(y), dy(y), 0.3)
    assert 0.2 < float((gx == 0).mean()) < 0.9                # the threshold removed a real share of the field
    t = yang_solve(gx, gy, y, eps)
    rhs = laplacian(-(dxT(gx) + dyT(gy))) + eps * y            # P of the paper, in the spatial domain
    np.testing.assert_allclose(laplacian(laplacian(t)) + eps * t, rhs, atol=1e-10)
    k = laplacian_dct_eigs(y.shape[:2])[..., None]
    np.testing.assert_allclose(idct2(dct2(rhs) / (k * k + eps)), t, atol=1e-7)   # Algorithm 1 as printed
    np.testing.assert_allclose(t.mean(axis=(0, 1)), y.mean(axis=(0, 1)), atol=1e-12)   # the mean is the input's


def test_solve_is_the_minimiser_of_the_papers_objective():
    y = np.random.default_rng(5).random((24, 28))
    gx, gy = threshold_gradients(dx(y), dy(y), 0.25)
    eps = 1e-3
    div = -(dxT(gx) + dyT(gy))

    def objective(t):
        return 0.5 * np.sum((laplacian(t) - div) ** 2) + 0.5 * eps * np.sum((t - y) ** 2)

    t = yang_solve(gx, gy, y, eps)
    rng = np.random.default_rng(6)
    for _ in range(5):
        assert objective(t) < objective(t + 1e-3 * rng.standard_normal(y.shape))
    assert objective(t) < objective(y)


# --------------------------------------------------------------------------- thresholding
def test_gradient_threshold_keeps_vectors_at_or_above_h():
    gx = np.array([[0.03, 0.02, 0.00, -0.05]])
    gy = np.array([[0.04, 0.02, 0.01, 0.00]])                 # magnitudes 0.05, 0.028, 0.01, 0.05
    kx, ky = threshold_gradients(gx, gy, 0.04)
    np.testing.assert_array_equal(kx, [[0.03, 0.0, 0.0, -0.05]])
    np.testing.assert_array_equal(ky, [[0.04, 0.0, 0.0, 0.0]])
    kx, ky = threshold_gradients(gx, gy, 0.0)                  # h = 0 keeps everything, zero gradients included
    np.testing.assert_array_equal(kx, gx)
    np.testing.assert_array_equal(ky, gy)
    kx, _ = threshold_gradients(gx, gy, np.array([[0.0, 0.0, 0.02, 0.06]]))    # per-pixel thresholds
    np.testing.assert_array_equal(kx, [[0.03, 0.02, 0.0, 0.0]])
    g3 = np.stack([gx, 2 * gx], axis=-1)                       # channels are thresholded independently
    k3, _ = threshold_gradients(g3, np.stack([gy, 2 * gy], axis=-1), np.full((1, 4), 0.04))
    np.testing.assert_array_equal(k3[..., 0], [[0.03, 0.0, 0.0, -0.05]])
    np.testing.assert_array_equal(k3[..., 1], [[0.06, 0.04, 0.0, -0.10]])


def test_severity_threshold_is_monotone_and_zero_at_zero():
    s = np.linspace(-0.2, 1.2, 141).reshape(1, -1)
    for gamma in (0.5, 1.0, 2.0):
        h = severity_threshold(s, h_max=0.08, gamma=gamma)
        assert (np.diff(h.ravel()) >= 0).all()
        assert (h[s <= 0] == 0).all() and h.max() == pytest.approx(0.08)
        np.testing.assert_allclose(h[s >= 1], 0.08, rtol=1e-12)
    np.testing.assert_allclose(severity_threshold(np.array([[0.0, 0.5, 1.0]]), 0.05), [[0.0, 0.025, 0.05]])


# --------------------------------------------------------------------------- severity-weighted variant
def test_identity_at_zero_severity(scenes, contaminated_samples):
    for img in (scenes["rocket"], scenes["dead_leaves"], contaminated_samples[0]["mixture"]):
        zero = np.zeros(img.shape[:2], np.float32)
        for kw in ({}, {"h_max": 0.5}, {"eps": PAPER_REAL_EPS, "gamma": 2.0}):
            np.testing.assert_allclose(yang_severity_weighted(img, zero, **kw), img, atol=1e-6)
    grey = scenes["rocket"][..., 1]
    np.testing.assert_allclose(yang_severity_weighted(grey, np.zeros(grey.shape)), grey, atol=1e-6)


def test_unit_severity_is_the_uniform_method_and_more_severity_removes_more(scenes):
    img = scenes["coffee"]
    one = np.ones(img.shape[:2], np.float32)
    np.testing.assert_array_equal(yang_severity_weighted(img, one, h_max=0.03), yang_reflection_suppression(img, 0.03))
    np.testing.assert_array_equal(yang_severity_weighted(img, 3.0 * one, h_max=0.03, eps=1e-8),   # S is clipped to 1
                                  yang_reflection_suppression(img, 0.03, 1e-8))
    change = [float(np.abs(yang_severity_weighted(img, s * one) - img).mean()) for s in (0.0, 0.3, 0.6, 1.0)]
    assert change[0] < 1e-6 and change[0] < change[1] < change[2] < change[3]


def test_weighted_variant_leaves_a_distant_clean_area_almost_untouched(scenes):
    """The threshold is zero where S == 0; what changes there is only the low-frequency leak of the solve."""
    t, mix, mask, s = _region_reflection_case(scenes)
    far = np.zeros_like(mask)
    far[:, :24] = True                                         # > 20 px outside the soft border, S == 0
    assert float(s[far].max()) == 0.0
    uniform = yang_reflection_suppression(mix, 0.05)
    weighted = yang_severity_weighted(mix, s, h_max=0.05)
    assert psnr(weighted, mix, far) > psnr(uniform, mix, far) + 6.0
    gx_w, gx_u, gx_i = (dx(a.astype(np.float64))[:, :23] for a in (weighted, uniform, mix))
    assert float(np.abs(gx_w - gx_i).mean()) < 0.1 * float(np.abs(gx_u - gx_i).mean())   # gradients there are kept


# --------------------------------------------------------------------------- synthetic region case
@pytest.mark.parametrize("background, reflection", [("rocket", "astronaut"), ("dead_leaves", "coffee")])
def test_high_region_error_drops_on_a_blurred_reflection(scenes, background, reflection):
    t, mix, mask, s = _region_reflection_case(scenes, background, reflection)
    before = psnr(mix, t, mask)
    out = yang_severity_weighted(mix, s)                       # default h_max
    assert psnr(out, t, mask) > before + 0.5
    # through the pipeline, with the same map injected as the severity (High regime inside the region)
    model = RSGAR({"restoration": {"high_operator": "yang"}})
    r = model.restore(mix, severity_override=s)
    assert float(r.regimes.w_high[mask].mean()) > 0.9
    assert psnr(r.restored, t, mask) > before + 1.0
    assert psnr(r.restored, t) > psnr(mix, t)                  # and the image as a whole is not made worse


# --------------------------------------------------------------------------- pipeline
def test_config_accepts_yang_and_default_stays_native():
    assert HIGH_OPERATORS == ("native", "li_brown", "yang")
    assert hybrid_settings({"high_operator": "yang"}) == ("yang", 0.0)
    assert hybrid_settings({}) == ("native", 0.0)
    cfg = load_config(str(DEFAULT_YAML))
    assert cfg["restoration"]["high_operator"] == "native"
    assert cfg["restoration"]["yang"] == YANG_HIGH_DEFAULTS == {"h_max": 0.05, "gamma": 1.0, "eps": 1e-6, "omega": 1.0}
    assert load_config()["restoration"].get("high_operator", "native") == "native"
    assert yang_settings({}) == YANG_HIGH_DEFAULTS and yang_settings({"yang": None}) == YANG_HIGH_DEFAULTS
    assert yang_settings({"yang": {"h_max": 0.1}}) == {**YANG_HIGH_DEFAULTS, "h_max": 0.1}
    for bad in ({"h_max": -0.1}, {"gamma": 0}, {"eps": 0.0}, {"omega": -1}, {"h": 0.03}, {"h_max": "big"},
                {"h_max": float("nan")}, {"gamma": True}):
        with pytest.raises(ValueError, match="restoration.yang"):
            yang_settings({"yang": bad})
    with pytest.raises(ValueError, match="restoration.yang"):
        RSGAR({"restoration": {"high_operator": "yang", "yang": {"h_max": -1.0}}})
    with pytest.raises(ValueError, match="high_operator"):
        RSGAR({"restoration": {"high_operator": "Yang"}})


def test_rsgar_runs_end_to_end_with_the_yang_operator(contaminated_samples):
    sample = contaminated_samples[0]
    mix = sample["mixture"]
    yang = RSGAR({"restoration": {"high_operator": "yang"}})
    native = RSGAR()
    # estimated severity (packaged calibration)
    r = yang.restore(mix)
    assert r.restored.shape == mix.shape and r.restored.dtype == np.float32
    assert np.isfinite(r.restored).all() and r.restored.min() >= 0.0 and r.restored.max() <= 1.0
    # injected severity with a High regime: only the High branch differs from native
    s = sample["severity_abs"]
    assert float((s >= 0.7).mean()) > 0.01
    ry = yang.restore(mix, severity_override=s, keep_branches=True)
    rn = native.restore(mix, severity_override=s, keep_branches=True)
    assert "yang" in ry.timings and "yang" not in rn.timings
    np.testing.assert_array_equal(ry.S, rn.S)
    np.testing.assert_array_equal(ry.regimes.w_high, rn.regimes.w_high)
    track_mix = float(yang.cfg["restoration"]["track_mix"])
    if track_mix == 0:
        np.testing.assert_array_equal(ry.branches["low"], rn.branches["low"])
        np.testing.assert_array_equal(ry.branches["medium"], rn.branches["medium"])
    assert float(np.abs(ry.branches["high"] - rn.branches["high"]).max()) > 1e-3
    assert np.isfinite(ry.restored).all() and ry.restored.min() >= 0.0 and ry.restored.max() <= 1.0
    # the override accepted by restore(): same result as a model built with the operator
    via_override = native.restore(mix, severity_override=s, rcfg_override={"high_operator": "yang"})
    np.testing.assert_array_equal(via_override.restored, ry.restored)
    # pixels with no High membership within the blending footprint are those of native
    far_from_high = gaussian((ry.regimes.w_high > 0).astype(np.float32), 24.0) < 1e-6
    if far_from_high.any():
        np.testing.assert_allclose(ry.restored[far_from_high], rn.restored[far_from_high], atol=1e-5)


def test_high_branch_is_the_documented_operator_and_track_mix_applies_as_in_native(contaminated_samples):
    from rsgar.preprocessing import linear_to_srgb, srgb_to_linear
    sample = contaminated_samples[1]
    mix, s = sample["mixture"], sample["severity_abs"]
    settings = {"h_max": 0.08, "gamma": 2.0, "eps": 1e-8, "omega": 0.0}
    base = {"high_operator": "yang", "yang": settings}
    plain = RSGAR({"restoration": {**base, "track_mix": 0.0}}).restore(mix, severity_override=s, keep_branches=True)
    assert "variational" not in plain.branches
    # omega = 0: the High branch is the severity-weighted Yang output of the observation itself
    expect = yang_severity_weighted(mix, plain.S, h_max=0.08, gamma=2.0, eps=1e-8)
    np.testing.assert_allclose(plain.branches["high"], expect, atol=2e-3)
    mixed = RSGAR({"restoration": {**base, "track_mix": 0.5}}).restore(mix, severity_override=s, keep_branches=True)
    want = 0.5 * srgb_to_linear(plain.branches["high"]) + 0.5 * srgb_to_linear(mixed.branches["variational"])
    np.testing.assert_allclose(mixed.branches["high"], linear_to_srgb(np.clip(want, 0, 1)), atol=2e-3)
    # veil subtraction (omega > 0) changes the branch; the function is what the pipeline calls
    veiled = RSGAR({"restoration": {**base, "yang": {**settings, "omega": 1.0}, "track_mix": 0.0}}).restore(
        mix, severity_override=s, keep_branches=True)
    assert float(np.abs(veiled.branches["high"] - plain.branches["high"]).max()) > 1e-3
    assert callable(yang_high_operator)


def test_zero_severity_and_native_are_untouched_by_the_yang_settings(clean_image, contaminated_samples):
    zero = np.zeros(clean_image.shape[:2], np.float32)
    native = RSGAR()
    yang = RSGAR({"restoration": {"high_operator": "yang"}})
    a = native.restore(clean_image, severity_override=zero)
    b = yang.restore(clean_image, severity_override=zero)
    np.testing.assert_array_equal(a.restored, b.restored)       # no High membership: the Low branch, as in native
    assert "yang" not in b.timings
    # restoration.yang has no effect on the native operator
    mix, s = contaminated_samples[2]["mixture"], contaminated_samples[2]["severity_abs"]
    other = RSGAR({"restoration": {"yang": {"h_max": 0.2, "gamma": 3.0, "eps": 1e-3, "omega": 0.0}}})
    np.testing.assert_array_equal(native.restore(mix, severity_override=s).restored,
                                  other.restore(mix, severity_override=s).restored)
