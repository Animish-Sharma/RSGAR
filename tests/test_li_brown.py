"""Li & Brown (CVPR 2014) relative-smoothness baseline, matched to the authors' released ``septRelSmo.m``."""

import inspect

import cv2
import numpy as np
import pytest
from scipy import fft as sfft

from rsgar.preprocessing import linear_to_srgb
from rsgar.restoration import li_brown_restore
from rsgar.restoration import baseline_li_brown as LB
from rsgar.restoration.baseline_li_brown import (LEGACY_PARAMS, RELEASED_PARAMS, LiBrownConfig, normalization_shift,
                                                 released_normalization, resolve_normalization, separate_layers,
                                                 threshold_gradients)

THRESHOLDS = ["released", "magnitude", "eq7"]


# ----------------------------------------------------------------------------------------------------------
# Reference: line-by-line NumPy transliteration of the released septRelSmo.m
# (https://yu-li.github.io/paper/li_cvpr14_layer.zip).  MATLAB lines are given in the comments.
# ----------------------------------------------------------------------------------------------------------
def _psf2otf(psf, shape):
    pad = np.zeros(shape)
    pad[:psf.shape[0], :psf.shape[1]] = psf
    for ax, s in enumerate(psf.shape):
        pad = np.roll(pad, -(s // 2), axis=ax)
    return np.fft.fft2(pad)


def _imfilter_circular(x, f):
    """MATLAB ``imfilter(x, f, 'circular')``: correlation, kernel centre ``floor((size + 1) / 2)`` (1-based)."""
    cy, cx = (f.shape[0] + 1) // 2 - 1, (f.shape[1] + 1) // 2 - 1
    out = np.zeros_like(x)
    for a in range(f.shape[0]):
        for b in range(f.shape[1]):
            if f[a, b] != 0:
                out += f[a, b] * np.roll(x, (-(a - cy), -(b - cx)), axis=(0, 1))
    return out


def _normalize_loop(L1t, lb, hb):
    for _ in range(500):                                                       # for k = 1:500
        dt = (L1t[L1t < lb].sum() + L1t[L1t > hb].sum()) * 2 / L1t.size       # dt = (sum(L1t(L1t<lb)) + sum(L1t(L1t>hb)))*2/numel(L1t);
        L1t = L1t - dt                                                         # L1t = L1t-dt;
        if abs(dt) < 1 / L1t.size:                                             # if abs(dt)<1/numel(L1t), break; end
            break
    return L1t


def sept_rel_smo_reference(I, lam, lb, hb, zero_dc):
    """``[L1 L2] = septRelSmo(I,lambda,lb,hb)``.  ``zero_dc=False`` keeps the released DC term (rounding
    noise divided by 1e-16); ``zero_dc=True`` sets it to zero, the one documented deviation of the module."""
    N, M, D = I.shape
    f1 = np.array([[1.0, -1.0]])                                               # f1 = [1, -1];
    f2 = np.array([[1.0], [-1.0]])                                             # f2 = [1; -1];
    f3 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], float)                # f3 = [0, -1, 0; -1, 4, -1; 0, -1, 0];
    otfFx, otfFy, otfL = _psf2otf(f1, (N, M)), _psf2otf(f2, (N, M)), _psf2otf(f3, (N, M))
    Normin1 = (np.abs(otfL) ** 2)[..., None] * np.fft.fft2(I, axes=(0, 1))     # Normin1 = repmat(abs(otfL),[1,1,D]).^2.*fft2(I);
    Denormin1 = (np.abs(otfL) ** 2)[..., None]                                 # Denormin1 = abs(otfL).^2 ;
    Denormin2 = (np.abs(otfFx) ** 2 + np.abs(otfFy) ** 2)[..., None]           # Denormin2 = abs(otfFx).^2 + abs(otfFy ).^2;
    eps = 1e-16                                                                # eps = 1e-16;
    L1 = I.copy()                                                              # L1 = L1_0;   (L1_0 = I)
    thr = 0.05                                                                 # thr = 0.05;
    for i in range(1, 4):                                                      # for i = 1:3
        beta = 2 ** (i - 1) / thr                                              # beta = 2^(i-1)/thr;
        Denormin = lam * Denormin1 + beta * Denormin2                          # Denormin = lambda*Denormin1 + beta*Denormin2;
        gFx = -_imfilter_circular(L1, f1)                                      # gFx = -imfilter(L1,f1,'circular');
        gFy = -_imfilter_circular(L1, f2)                                      # gFy = -imfilter(L1,f2,'circular');
        t = np.repeat((np.abs(gFx).sum(axis=2) < 1 / beta)[..., None], D, 2)   # t = repmat(sum(abs(gFx),3)<1/beta,[1 1 D]);
        gFx[t] = 0                                                             # gFx(t) = 0;
        t = np.repeat((np.abs(gFy).sum(axis=2) < 1 / beta)[..., None], D, 2)   # t = repmat(sum(abs(gFy),3)<1/beta,[1 1 D]);
        gFy[t] = 0                                                             # gFy(t) = 0;
        Normin2 = np.concatenate([gFx[:, -1:] - gFx[:, :1], -np.diff(gFx, 1, 1)], axis=1)
        Normin2 = Normin2 + np.concatenate([gFy[-1:] - gFy[:1], -np.diff(gFy, 1, 0)], axis=0)
        FL1 = (lam * Normin1 + beta * np.fft.fft2(Normin2, axes=(0, 1))) / (Denormin + eps)
        if zero_dc:
            FL1[0, 0] = 0
        L1 = np.real(np.fft.ifft2(FL1, axes=(0, 1)))                           # L1 = real(ifft2(FL1));
        for c in range(D):                                                     # for c = 1:D
            L1[:, :, c] = _normalize_loop(L1[:, :, c].copy(), lb[:, :, c], hb[:, :, c])
        t = L1 < lb                                                            # t = L1<lb;
        L1[t] = lb[t]                                                          # L1(t) = lb(t);
        t = L1 > hb                                                            # t = L1>hb;
        L1[t] = hb[t]                                                          # L1(t) = hb(t);
    return L1, I - L1                                                          # L2 = I-L1;


# ----------------------------------------------------------------------------------------------------------
# Synthetic scenes: sharp piecewise-constant background + heavily blurred reflection
# ----------------------------------------------------------------------------------------------------------
def _layers():
    rng = np.random.default_rng(0)
    vals = rng.uniform(0.0, 0.6, (4, 4, 3))
    vals[0, 0] = 0.0                                           # a black tile, as natural images have
    t = np.kron(vals, np.ones((32, 32, 1)))
    r = cv2.GaussianBlur(rng.uniform(0, 1, (128, 128, 3)), (0, 0), 12)
    r = (r - r.min()) / (r.max() - r.min()) * 0.3              # smooth, non-negative, touches zero
    return t, r


@pytest.fixture(scope="module")
def synthetic_pair():
    """Layers added in *linear* RGB and then sRGB-encoded (the image formation of this project)."""
    t, r = _layers()
    return linear_to_srgb(t), linear_to_srgb(np.clip(t + r, 0, 1))


@pytest.fixture(scope="module")
def encoded_pair():
    """Layers added directly in the pixel values, the model ``I = LB + LR`` the released demo works with."""
    t, r = _layers()
    return t.astype(np.float32), (t + r).astype(np.float32)   # t + r <= 0.9: nothing clips


def _mse(a, b):
    return float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))


# ----------------------------------------------------------------------------------------------------------
# The default is the released code
# ----------------------------------------------------------------------------------------------------------
def test_defaults_are_the_released_settings():
    assert RELEASED_PARAMS == {"lam": 50.0, "beta0": 20.0, "eta": 2.0, "iters": 3, "tau": 1e-16,
                               "threshold": "released", "domain": "srgb", "normalization": "released"}
    sig = inspect.signature(li_brown_restore).parameters
    assert list(sig)[1:] == list(RELEASED_PARAMS)              # positional order of the old keywords is kept
    defaults = {k: sig[k].default for k in RELEASED_PARAMS}
    cfg = LiBrownConfig()
    assert defaults == {k: getattr(cfg, k) for k in RELEASED_PARAMS}
    # the only non-literal default: "auto" follows the threshold rule
    assert defaults.pop("normalization") == "auto" and resolve_normalization("auto", defaults["threshold"]) == "released"
    assert defaults == {k: v for k, v in RELEASED_PARAMS.items() if k != "normalization"}
    assert [resolve_normalization("auto", r) for r in ("magnitude", "eq7")] == ["eq9", "eq9"]
    assert resolve_normalization("eq9", "released") == "eq9" and resolve_normalization("released", "eq7") == "released"
    # beta0 * eta^(i-1) reproduces "beta = 2^(i-1)/thr" with thr = 0.05 exactly
    assert [RELEASED_PARAMS["beta0"] * RELEASED_PARAMS["eta"] ** k for k in range(3)] == [2 ** k / 0.05 for k in range(3)]


@pytest.mark.parametrize("pair", ["synthetic_pair", "encoded_pair"])
def test_default_reproduces_the_released_matlab_routine(pair, request):
    """demo.m: ``[LB LR] = septRelSmo(I2, 50, zeros(H,W,D), I2)`` on the encoded pixel values."""
    _, mix = request.getfixturevalue(pair)
    x = mix.astype(np.float64)
    ref_t, ref_r = sept_rel_smo_reference(x, 50, np.zeros_like(x), x, zero_dc=True)
    t, r = separate_layers(x)                                   # default config
    assert np.max(np.abs(t - ref_t)) < 1e-7 and np.max(np.abs(r - ref_r)) < 1e-7
    out = li_brown_restore(mix)                                 # default arguments
    assert np.max(np.abs(out - ref_t)) < 1e-6                   # float32 output
    assert np.array_equal(out, li_brown_restore(mix, **RELEASED_PARAMS))
    # the released DC term (rounding noise / 1e-16) only moves the result within the tolerance of the
    # released normalisation loop (measured: 6e-5 here, at most 9e-4 on real images)
    noisy_t, _ = sept_rel_smo_reference(x, 50, np.zeros_like(x), x, zero_dc=False)
    assert np.max(np.abs(t - noisy_t)) < 5e-3


def test_threshold_rules():
    beta = 20.0                                                 # 1/beta = 0.05, sqrt(1/beta) = 0.2236
    g = np.array([[[0.02, 0.02, 0.02],                          # channel sum 0.06 >= 0.05, every |g| <= 0.05
                   [0.20, 0.00, 0.01],                          # one channel carries the edge
                   [0.01, 0.01, 0.01],                          # channel sum 0.03 < 0.05
                   [0.30, -0.25, 0.10]]])                       # strong edge
    rel = threshold_gradients(g.copy(), beta, "released")       # all channels of a pixel kept or zeroed together
    assert np.array_equal(rel, g * np.array([1.0, 1.0, 0.0, 1.0])[None, :, None])
    mag = threshold_gradients(g.copy(), beta, "magnitude")      # per value, |g| > 1/beta
    assert np.array_equal(mag, np.where(np.abs(g) > 0.05, g, 0.0))
    assert np.array_equal(mag[0, :2], [[0.0, 0.0, 0.0], [0.20, 0.0, 0.0]])
    eq7 = threshold_gradients(g.copy(), beta, "eq7")            # per value, g^2 > 1/beta (paper Eq. 7 as printed)
    assert np.array_equal(eq7, np.where(g ** 2 > 0.05, g, 0.0))
    assert np.array_equal(eq7[0, 3], [0.30, -0.25, 0.0]) and not eq7[0, :3].any()
    # equality: the released code zeroes with a strict "<", the former default with "<="
    tie = np.full((1, 1, 1), 1.0 / beta)
    assert threshold_gradients(tie.copy(), beta, "released")[0, 0, 0] == 1.0 / beta
    assert threshold_gradients(tie.copy(), beta, "magnitude")[0, 0, 0] == 0.0
    with pytest.raises(ValueError):
        threshold_gradients(g.copy(), beta, "soft")


def test_released_normalization_is_the_released_loop():
    zeros, ones = np.zeros(2), np.ones(2)
    # lower-bound violation only: dt = 2/2 * (-0.2) -> +0.2, then nothing violates
    assert np.allclose(released_normalization(np.array([-0.2, 0.1]), zeros, ones), [0.0, 0.3], atol=1e-15)
    # upper-bound violation: the loop subtracts the *value* 1.3 (not the excess 0.3 of Eq. 9), overshoots to
    # [0, -0.9], then adds 0.9 back -> [0.9, 0]: a shift of -0.4 where Eq. 9 gives -0.3
    assert np.allclose(released_normalization(np.array([1.3, 0.4]), zeros, ones), [0.9, 0.0], atol=1e-15)
    assert normalization_shift(np.array([1.3, 0.4]), zeros, ones) == pytest.approx(-0.3, abs=1e-5)
    # nothing outside the box: unchanged
    assert np.array_equal(released_normalization(np.array([0.2, 0.4]), zeros, ones), [0.2, 0.4])
    # a run that never meets |dt| < 1/n alternates between [0, 1.5] and [-1.5, 0]; the 500-step cap decides
    osc = (np.array([-1.0, 0.5]), zeros, np.array([4.0, 1.0]))
    assert np.array_equal(released_normalization(*osc), [-1.5, 0.0])
    assert np.array_equal(released_normalization(*osc, max_iter=499), [0.0, 1.5])
    assert np.array_equal(_normalize_loop(osc[0].copy(), *osc[1:]), [-1.5, 0.0])


def test_released_normalization_matches_the_literal_loop(synthetic_pair):
    """The sorted evaluation gives the iterates of the released image-scanning loop, and it never ends
    above the exact Eq. 9 constant (the upper-bound term of the loop is at least that of Eq. 9 for ub >= 0)."""
    rng = np.random.default_rng(3)
    cases = []
    for k in range(6):
        ub = rng.uniform(0.0, 1.0, (40, 30)) ** (1 + k)
        t = cv2.GaussianBlur(rng.normal(size=ub.shape), (0, 0), 1.0 + k) * 0.5
        cases.append((t - t.mean(), ub))
    # first T-update of the solver on the test image: loops of 60 to 190 steps
    x = synthetic_pair[1].astype(np.float64)
    grad_sq, lap_sq = (v[..., None] for v in LB._otf_sq(x.shape[:2]))
    gx, gy = threshold_gradients(LB._dx(x), 20.0), threshold_gradients(LB._dy(x), 20.0)
    t = LB.solve_transmission(50.0 * lap_sq * sfft.rfft2(x, axes=(0, 1)), gx, gy, 20.0, 50.0, grad_sq, lap_sq)
    cases += [(t[..., c], x[..., c]) for c in range(3)]
    for t, ub in cases:
        lb = np.zeros_like(ub)
        got = released_normalization(t, lb, ub)
        assert np.max(np.abs(got - _normalize_loop(t.copy(), lb, ub))) < 1e-10
        assert float((got - t).mean()) <= normalization_shift(t, lb, ub) + 1e-3
        one = t - 2.0 / t.size * (t[t < 0].sum() + t[t > ub].sum())            # a single released step
        assert np.allclose(released_normalization(t, lb, ub, max_iter=1), one, atol=1e-12)
        assert np.array_equal(released_normalization(t, 0.0, ub), got)         # scalar bounds broadcast


def test_normalization_shift_solves_eq9():
    zeros, ones = np.zeros(2), np.ones(2)
    # only lower-bound violations: the smallest shift that removes them
    assert normalization_shift(np.array([-0.2, 0.1]), zeros, ones) == pytest.approx(0.2, abs=1e-5)
    # only upper-bound violations: shift down
    assert normalization_shift(np.array([1.3, 0.4]), zeros, ones) == pytest.approx(-0.3, abs=1e-5)
    # violations on both sides balance: d/ds [(s-0.3)^2 + (s+0.1)^2] = 0  ->  s = 0.1
    assert normalization_shift(np.array([-0.3, 0.6]), zeros, np.full(2, 0.5)) == pytest.approx(0.1, abs=1e-5)
    assert normalization_shift(np.array([0.2, 0.4]), zeros, ones) == 0.0


# ----------------------------------------------------------------------------------------------------------
# Interface: shape, range, options, backward compatibility
# ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("threshold", THRESHOLDS)
@pytest.mark.parametrize("normalization", ["auto", "released", "eq9"])
def test_output_shape_range_and_dtype(synthetic_pair, threshold, normalization):
    _, mix = synthetic_pair
    out = li_brown_restore(mix, threshold=threshold, normalization=normalization)
    assert out.shape == mix.shape and out.dtype == np.float32
    assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    assert np.all(out <= mix + 1e-4)                           # constraint 0 <= T <= I of the paper


def test_image_only_call_and_input_types(synthetic_pair):
    _, mix = synthetic_pair
    out = li_brown_restore(mix)                                # only the image
    assert out.shape == mix.shape and out.dtype == np.float32 and 0.0 <= out.min() and out.max() <= 1.0
    u8 = li_brown_restore((mix * 255).astype(np.uint8))        # integer input is accepted too
    assert u8.shape == mix.shape and u8.dtype == np.float32 and 0.0 <= u8.min() and u8.max() <= 1.0
    grey = li_brown_restore(mix[..., 0])                       # 2-D input: three channels, as before
    assert grey.shape == mix.shape and grey.dtype == np.float32


def test_old_keywords_and_legacy_outputs_are_unchanged(synthetic_pair):
    """Every keyword of the previous signature is accepted; ``LEGACY_PARAMS`` (the previous defaults) and
    the ``magnitude`` / ``eq7`` / ``srgb`` variants give the pre-change outputs (means recorded with the
    module as it was before it was matched to the released code)."""
    _, mix = synthetic_pair
    # exactly the keywords the project configuration passed before the change (no "normalization")
    old = li_brown_restore(mix, lam=100.0, beta0=20.0, eta=2.0, iters=4, tau=1e-16, threshold="magnitude",
                           domain="linear")
    assert np.array_equal(old, li_brown_restore(mix, **LEGACY_PARAMS))
    assert np.array_equal(old, li_brown_restore(mix, 100.0, 20.0, 2.0, 4, 1e-16, "magnitude", "linear"))
    assert not np.array_equal(old, li_brown_restore(mix, **{**LEGACY_PARAMS, "normalization": "released"}))
    assert float(old.mean()) == pytest.approx(0.5797726512, abs=2e-5)
    eq7 = li_brown_restore(mix, lam=100.0, iters=4, threshold="eq7", domain="linear")
    assert float(eq7.mean()) == pytest.approx(0.5914229155, abs=2e-5)
    srgb = li_brown_restore(mix, lam=100.0, iters=4, threshold="magnitude", domain="srgb")
    assert float(srgb.mean()) == pytest.approx(0.3113935590, abs=2e-5)
    assert not np.array_equal(old, li_brown_restore(mix))      # the default is no longer the legacy setting


def test_layers_add_up_and_respect_the_box(synthetic_pair):
    _, mix = synthetic_pair
    x = mix.astype(np.float64)
    for cfg in (LiBrownConfig(), LiBrownConfig(**LEGACY_PARAMS)):
        t, r = separate_layers(x, cfg)
        assert np.allclose(t + r, x, atol=1e-12)
        assert t.min() >= 0.0 and np.all(t <= x + 1e-12) and r.min() >= -1e-12
    g, rg = separate_layers(x[..., 0])                          # single-channel input keeps its shape
    assert g.shape == x.shape[:2] and rg.shape == x.shape[:2]
    # for one channel the released rule is the magnitude rule (the channel sum is |g|)
    gm, _ = separate_layers(x[..., 0], LiBrownConfig(threshold="magnitude", normalization="released"))
    assert np.max(np.abs(g - gm)) < 1e-9


def test_zero_iterations_returns_the_input(synthetic_pair):
    _, mix = synthetic_pair
    assert np.max(np.abs(li_brown_restore(mix, iters=0) - mix)) < 1e-4
    assert np.max(np.abs(li_brown_restore(mix, iters=0, domain="linear") - mix)) < 1e-4


def test_invalid_arguments_are_rejected(synthetic_pair):
    _, mix = synthetic_pair
    with pytest.raises(ValueError):
        li_brown_restore(mix, domain="lab")
    with pytest.raises(ValueError):
        li_brown_restore(mix, threshold="soft")
    with pytest.raises(ValueError):
        li_brown_restore(mix, normalization="median")
    with pytest.raises(ValueError):
        li_brown_restore(mix, beta0=0.0)


# ----------------------------------------------------------------------------------------------------------
# Does it separate a sharp background from a blurred reflection?
# ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("threshold", THRESHOLDS)
def test_removes_a_smooth_reflection_added_in_pixel_values(encoded_pair, threshold):
    """The demo's own model (layers add in the pixel values).  Measured MSE ratio output/input:
    released 0.024, magnitude 0.023, eq7 0.101."""
    t, mix = encoded_pair
    out = li_brown_restore(mix, threshold=threshold, normalization="released")
    err_in, err_out = _mse(mix, t), _mse(out, t)
    assert err_out < (0.1 if threshold != "eq7" else 0.25) * err_in, (err_in, err_out)
    auto = li_brown_restore(mix, threshold=threshold)          # eq9 normalisation for magnitude / eq7
    assert _mse(auto, t) < 0.25 * err_in, (err_in, _mse(auto, t))


@pytest.mark.parametrize("threshold", THRESHOLDS)
def test_linear_light_mixture_needs_the_linear_domain(synthetic_pair, threshold):
    """Layers added in linear light and then sRGB-encoded (this project's image formation).

    Measured MSE ratio output/input with the released threshold rule: 0.054 with ``domain="linear"``,
    1.91 with the released default.  The default solves on the encoded values, where this reflection is
    not additive, and its normalisation darkens the background (mean error -0.24): on this scene the
    released default is *not* closer to the true background than the input is, and even with the
    per-channel mean error removed the gain is marginal (0.0097 against 0.0102)."""
    t, mix = synthetic_pair
    err_in = _mse(mix, t)
    out = li_brown_restore(mix, threshold=threshold, domain="linear")
    assert _mse(out, t) < 0.5 * err_in, (err_in, _mse(out, t))
    if threshold != "released":                                # the pre-change test: legacy settings, both rules
        legacy = li_brown_restore(mix, **{**LEGACY_PARAMS, "threshold": threshold})
        assert _mse(legacy, t) < 0.5 * err_in
    default = li_brown_restore(mix, threshold=threshold, normalization="released")
    assert float(default.mean()) < float(t.mean()) < float(mix.mean())   # darker than the true background


def test_released_normalization_gives_a_darker_background_than_eq9(synthetic_pair, encoded_pair):
    for _, mix in (synthetic_pair, encoded_pair):
        rel = li_brown_restore(mix)
        eq9 = li_brown_restore(mix, normalization="eq9")
        assert float(rel.mean()) < float(eq9.mean())


# ----------------------------------------------------------------------------------------------------------
# Linear solve
# ----------------------------------------------------------------------------------------------------------
def test_fft_solve_satisfies_the_normal_equations_of_eq8():
    """Spatial-domain check of the FFT-domain T-update (circular boundary, exact adjoints)."""
    rng = np.random.default_rng(2)
    i = rng.uniform(0, 1, (24, 20, 2))
    u, q = rng.normal(size=i.shape), rng.normal(size=i.shape)
    assert np.sum(LB._dx(u) * q) == pytest.approx(np.sum(u * LB._dxT(q)))       # <Dx u, q> = <u, Dx^T q>
    assert np.sum(LB._dy(u) * q) == pytest.approx(np.sum(u * LB._dyT(q)))
    # the difference operators are the released ones: -imfilter(u,[1,-1],'circular') and its "Normin2" adjoint
    assert np.allclose(LB._dx(u), -_imfilter_circular(u, np.array([[1.0, -1.0]])))
    assert np.allclose(LB._dy(u), -_imfilter_circular(u, np.array([[1.0], [-1.0]])))
    assert np.allclose(LB._dxT(q), np.concatenate([q[:, -1:] - q[:, :1], -np.diff(q, 1, 1)], axis=1))

    def lap(v):                                                                  # 5-point Laplacian f_3
        return (np.roll(v, 1, 0) + np.roll(v, -1, 0) + np.roll(v, 1, 1) + np.roll(v, -1, 1) - 4 * v)

    grad_sq, lap_sq = LB._otf_sq(i.shape[:2])
    full = np.abs(_psf2otf(np.array([[1.0, -1.0]]), i.shape[:2])) ** 2 + np.abs(_psf2otf(np.array([[1.0], [-1.0]]), i.shape[:2])) ** 2
    assert np.allclose(grad_sq, full[:, :grad_sq.shape[1]])                      # psf2otf of the released filters
    lap_full = np.abs(_psf2otf(np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], float), i.shape[:2])) ** 2
    assert np.allclose(lap_sq, lap_full[:, :lap_sq.shape[1]])
    grad_sq, lap_sq = grad_sq[..., None], lap_sq[..., None]
    beta, lam = 40.0, 100.0
    gx, gy = rng.normal(size=i.shape), rng.normal(size=i.shape)
    t = LB.solve_transmission(lam * lap_sq * sfft.rfft2(i, axes=(0, 1)), gx, gy, beta, lam, grad_sq, lap_sq)
    residual = (beta * (LB._dxT(LB._dx(t) - gx) + LB._dyT(LB._dy(t) - gy)) + lam * lap(lap(t - i)))
    assert np.max(np.abs(residual)) < 1e-8 * lam
    assert np.allclose(t.mean(axis=(0, 1)), 0.0, atol=1e-12)                     # constant left to the normalisation
