"""Pair-based severity target (plan step 4): range, exact zero, monotonicity, localisation, anchors, config."""

import inspect
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rsgar import severity_target as st
from rsgar.config import DEFAULT_CONFIG, load_config
from rsgar.physics_synthesis import oracle_severity
from rsgar.preprocessing import linear_to_srgb, srgb_to_linear
from rsgar.severity_target import (DEFAULT_PARAMS, LIFT_HI, LIFT_LO, SSIM_HI, SSIM_LO, local_ssim,
                                   pair_severity_target, severity_target_from_config, severity_target_mode,
                                   ssim_to_severity)

ROOT = Path(__file__).resolve().parents[1]


def _mix(t, r, alpha, weight=None):
    """Linear-light mixture ``T + alpha * W * R``, re-encoded (the generator's image-formation model)."""
    w = 1.0 if weight is None else weight[..., None]
    return linear_to_srgb(np.clip(srgb_to_linear(t) + alpha * w * srgb_to_linear(r), 0, 1))


def _window(shape, y0, y1, x0, x1, soft=6.0):
    m = np.zeros(shape, np.float32)
    m[y0:y1, x0:x1] = 1.0
    return cv2.GaussianBlur(m, (0, 0), soft)


# --------------------------------------------------------------------------
# range, shape, exact zero
# --------------------------------------------------------------------------
def test_range_shape_dtype(scenes, contaminated_samples):
    for s in contaminated_samples:
        out = pair_severity_target(s["mixture"], s["transmission"])
        assert out.shape == s["mixture"].shape[:2] and out.dtype == np.float32
        assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
        assert out.max() > 0.25                                    # strength 0.55: the reflection is not missed
    # extreme pairs stay inside [0, 1] as well
    rng = np.random.default_rng(0)
    noise = rng.uniform(0, 1, (96, 128, 3)).astype(np.float32)
    for a, b in ((noise, 1.0 - noise), (np.zeros_like(noise), np.ones_like(noise)),
                 (np.ones_like(noise), np.zeros_like(noise)), (noise, scenes["coffee"][:96, :128])):
        for combine in ("max", "noisy_or"):
            out = pair_severity_target(a, b, combine=combine)
            assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0


@pytest.mark.parametrize("name", ["coffee", "rocket", "dead_leaves"])
def test_identical_inputs_give_exactly_zero(scenes, name):
    t = scenes[name]
    for img in (t, t[..., 1], (t * 255).astype(np.uint8), np.zeros_like(t), np.ones_like(t)):
        for combine in ("max", "noisy_or"):
            out, comps = pair_severity_target(img, img.copy(), combine=combine, return_components=True)
            assert out.shape == img.shape[:2]
            assert np.array_equal(out, np.zeros_like(out))          # exactly zero, not merely small
            for key in ("structure", "veil", "maxrf", "structure_located", "veil_lift", "veil_contrast"):
                assert np.array_equal(comps[key], np.zeros_like(out)), key


def test_components_are_exposed_and_consistent(contaminated_samples):
    s = contaminated_samples[0]
    plain = pair_severity_target(s["mixture"], s["transmission"])
    out, c = pair_severity_target(s["mixture"], s["transmission"], return_components=True)
    assert np.array_equal(out, plain)
    assert {"structure", "veil", "maxrf"} <= set(c)
    for k, v in c.items():
        assert v.shape == out.shape and v.dtype == np.float32 and np.isfinite(v).all(), k
    for k in ("structure", "veil", "maxrf", "veil_lift", "veil_contrast", "location_weight", "structure_located"):
        assert c[k].min() >= 0.0 and c[k].max() <= 1.0 + 1e-6, k
    lam = DEFAULT_PARAMS["location_floor"]
    assert np.allclose(c["location_weight"], lam + (1 - lam) * c["maxrf"], atol=1e-6)
    assert np.allclose(c["structure_located"], c["structure"] * c["location_weight"], atol=1e-6)
    assert np.allclose(out, np.maximum(c["structure_located"], c["veil"]), atol=1e-6)        # the documented rule
    assert np.allclose(c["structure"], ssim_to_severity(c["ssim"]), atol=1e-5)
    assert np.allclose(c["veil"], np.maximum(c["veil_lift"], c["veil_contrast"]), atol=1e-6)
    nor = pair_severity_target(s["mixture"], s["transmission"], combine="noisy_or")
    assert np.allclose(nor, 1 - (1 - c["structure_located"]) * (1 - c["veil"]), atol=1e-6)
    assert (nor >= out - 1e-6).all()


def test_defaults_record_matches_signature():
    sig = inspect.signature(pair_severity_target)
    defaults = {k: p.default for k, p in sig.parameters.items()
                if p.default is not inspect.Parameter.empty and k != "return_components"}
    assert defaults == DEFAULT_PARAMS
    assert sig.parameters["return_components"].default is False
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for k, p in sig.parameters.items()
               if k not in ("mixture", "transmission"))


# --------------------------------------------------------------------------
# monotone in the reflection strength, localised
# --------------------------------------------------------------------------
@pytest.mark.parametrize("t_name,r_name", [("coffee", "astronaut"), ("rocket", "chelsea"),
                                           ("dead_leaves", "motorcycle")])
def test_monotone_in_reflection_strength(scenes, t_name, r_name):
    t, r = scenes[t_name], scenes[r_name]
    alphas = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]
    maps = [pair_severity_target(_mix(t, r, a), t) for a in alphas]
    means = [float(m.mean()) for m in maps]
    assert means[0] == 0.0
    assert all(b > a for a, b in zip(means[1:], means[2:])), means         # strictly increasing once visible
    assert means[1] >= means[0] and means[-1] > 0.3
    # the share of pixels in the Medium and High regimes grows as well
    for thr in (0.25, 0.60):
        share = [float((m > thr).mean()) for m in maps]
        assert all(b >= a for a, b in zip(share, share[1:])), (thr, share)
    # grey-scale input behaves the same way
    g = [float(pair_severity_target(_mix(t, r, a)[..., 1], t[..., 1]).mean()) for a in alphas]
    assert g[0] == 0.0 and all(b > a for a, b in zip(g[1:], g[2:])), g


@pytest.mark.parametrize("sharp", [True, False])
def test_localised_where_the_reflection_was_added(scenes, sharp):
    t, r = scenes["coffee"], scenes["astronaut"]
    if not sharp:
        r = cv2.GaussianBlur(r, (0, 0), 4.0)
    w = _window(t.shape[:2], 60, 150, 90, 200)
    out, c = pair_severity_target(_mix(t, r, 0.5, w), t, return_components=True)
    inside, outside = w > 0.9, w < 0.01
    assert out[inside].mean() > 0.3
    assert out[outside].mean() < 0.02
    assert out[inside].mean() > 10 * out[outside].mean()
    for k in ("structure", "veil") + (("maxrf",) if sharp else ()):
        assert c[k][inside].mean() > 5 * c[k][outside].mean() + 1e-3, k
    # the far corner, well away from the window, is exactly clean
    assert out[200:, :60].max() == 0.0


def test_veil_on_a_flat_background_is_seen_by_the_veil_term_only():
    t = np.full((128, 128, 3), 0.4, np.float32)
    w = _window(t.shape[:2], 30, 100, 30, 100, soft=8.0)
    i = np.clip(t + 0.2 * w[..., None], 0, 1)                      # smooth lift of up to 0.2 (> LIFT_HI)
    out, c = pair_severity_target(i, t, return_components=True)
    assert c["veil"][60, 60] == pytest.approx(1.0) and out[60, 60] == pytest.approx(1.0)
    assert c["structure"][60, 60] < 0.05 and c["maxrf"][60, 60] < 0.05      # no structure, no added gradient
    assert out[0, 0] == 0.0
    # anchors of the lift ramp: at or below 5/255 nothing, at LIFT_HI saturated
    for lift, want in ((LIFT_LO, 0.0), (0.5 * (LIFT_LO + LIFT_HI), 0.5), (LIFT_HI, 1.0), (0.3, 1.0)):
        got = pair_severity_target(np.clip(t + lift, 0, 1), t)
        assert got[64, 64] == pytest.approx(want, abs=1e-4), lift
    # a darker mixture (negative lift) is no veil; only the luminance part of SSIM responds, without location
    # support, so the pixel stays in the Low regime
    dark, c = pair_severity_target(t - 0.2, t, return_components=True)
    assert c["veil"].max() == 0.0 and c["maxrf"].max() == 0.0 and dark.max() < 0.25


def test_sharp_low_amplitude_ghost_is_rated_by_structure_not_by_amplitude(scenes):
    """The motivating case of the report: a sharp ghost over a dark flat region against a uniform veil of the
    same colour distance over a bright wall.  The legacy oracle cannot order them; the pair target can."""
    rng = np.random.default_rng(5)
    blocks = (rng.uniform(0, 1, (22, 22)) < 0.25).astype(np.float32)              # sparse sharp-edged pattern
    tex = cv2.resize(blocks, (132, 132), interpolation=cv2.INTER_NEAREST)[:128, :128]
    dark = np.full((128, 128, 3), 0.08, np.float32)
    bright = np.full((128, 128, 3), 0.85, np.float32)
    ghost = dark + 0.16 * tex[..., None]                           # sharp structure, mean added value about 0.04
    veil = bright + 0.16 * float(tex.mean())                       # the same mean added value, no structure
    s_ghost, s_veil = pair_severity_target(ghost, dark), pair_severity_target(veil, bright)
    l_ghost = oracle_severity(ghost, dark, mode="absolute")
    l_veil = oracle_severity(veil, bright, mode="absolute")
    assert abs(float(l_ghost.mean()) - float(l_veil.mean())) < 0.02          # legacy: the same severity
    assert l_ghost.mean() < 0.3                                              # ... and a "low" one
    assert s_veil.mean() < 0.25 and s_ghost.mean() > 0.6                     # pair: low veil, dominant ghost
    assert s_ghost.mean() > 3.0 * s_veil.mean()


def test_more_robust_than_the_legacy_oracle_to_a_one_pixel_shift_and_noise(scenes):
    """Reflection-free pair with a registration error and sensor noise: everything reported is false."""
    rng = np.random.default_rng(1)
    for name in ("coffee", "motorcycle", "astronaut"):
        t = scenes[name]
        m = np.float32([[1, 0, 1.0], [0, 1, 0.5]])
        i = cv2.warpAffine(t, m, (t.shape[1], t.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        i = np.clip(i + rng.normal(0, 0.01, t.shape).astype(np.float32), 0, 1)
        pair = pair_severity_target(i, t)
        legacy = oracle_severity(i, t, mode="absolute")
        assert pair.mean() < 0.5 * legacy.mean(), name
        assert (pair > 0.25).mean() <= (legacy > 0.25).mean(), name


# --------------------------------------------------------------------------
# anchors of the SSIM mapping
# --------------------------------------------------------------------------
def test_ssim_mapping_anchors():
    assert (SSIM_HI, SSIM_LO) == (0.94, 0.40)
    assert ssim_to_severity(0.94) == 0.0 and ssim_to_severity(0.40) == 1.0
    assert ssim_to_severity(1.0) == 0.0 and ssim_to_severity(0.97) == 0.0            # imperceptible
    assert ssim_to_severity(0.39) == 1.0 and ssim_to_severity(0.0) == 1.0 and ssim_to_severity(-0.5) == 1.0
    assert ssim_to_severity(0.67) == pytest.approx(0.5)
    assert ssim_to_severity(0.94 - 0.054) == pytest.approx(0.1)
    v = ssim_to_severity(np.linspace(1.0, 0.0, 101))
    assert v.shape == (101,) and np.all(np.diff(v) >= 0) and v[0] == 0 and v[-1] == 1
    assert ssim_to_severity(0.7, lo=0.5, hi=0.9) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        ssim_to_severity(0.5, lo=0.9, hi=0.4)


def test_structure_term_follows_the_local_ssim_through_the_anchors(scenes):
    """Uniform contamination levels chosen so that the pooled local SSIM lands above 0.94, between the anchors
    and below 0.4: the structure term is 0, the linear value, and 1."""
    rng = np.random.default_rng(2)
    t = np.full((160, 160), 0.5, np.float32)
    tex = cv2.GaussianBlur(rng.normal(0, 1, t.shape).astype(np.float32), (0, 0), 1.5)
    tex /= tex.std()
    seen = []
    for amp in (0.004, 0.03, 0.2):
        _, c = pair_severity_target(np.clip(t + amp * tex, 0, 1), t, return_components=True)
        s, a = float(c["ssim"][80, 80]), float(c["structure"][80, 80])
        assert a == pytest.approx(float(np.clip((0.94 - s) / 0.54, 0, 1)), abs=1e-5)
        seen.append((s, a))
    assert seen[0][0] >= 0.94 and seen[0][1] == 0.0
    assert 0.4 < seen[1][0] < 0.94 and 0.0 < seen[1][1] < 1.0
    assert seen[2][0] <= 0.4 and seen[2][1] == 1.0
    # custom anchors are honoured
    _, c = pair_severity_target(np.clip(t + 0.03 * tex, 0, 1), t, ssim_lo=0.0, ssim_hi=1.0, return_components=True)
    assert np.allclose(c["structure"], np.clip(1.0 - c["ssim"], 0, 1), atol=1e-5)


def test_local_ssim_properties(scenes):
    t, r = scenes["coffee"], scenes["astronaut"]
    one = local_ssim(t, t)
    assert one.shape == t.shape[:2] and np.array_equal(one, np.ones_like(one))
    s = local_ssim(_mix(t, r, 0.4), t)
    assert s.max() <= 1.0 + 1e-12 and s.min() >= -1.0 - 1e-12 and s.mean() < 0.98
    assert np.allclose(local_ssim(t, r), local_ssim(r, t))                       # symmetric
    # agrees with the project's SSIM metric (same window) up to the boundary treatment
    from rsgar.evaluation.metrics import ssim_map
    ref = ssim_map(_mix(t, r, 0.4), t)
    assert abs(float(s[8:-8, 8:-8].mean()) - float(ref[8:-8, 8:-8].mean())) < 0.01


# --------------------------------------------------------------------------
# input handling
# --------------------------------------------------------------------------
def test_grey_rgb_and_integer_inputs(scenes):
    t, r = scenes["rocket"], scenes["chelsea"]
    i = _mix(t, r, 0.4)
    rgb = pair_severity_target(i, t)
    grey = pair_severity_target(i[..., 1], t[..., 1])
    assert grey.shape == rgb.shape == t.shape[:2] and grey.dtype == np.float32
    assert 0.0 <= grey.min() and grey.max() <= 1.0 and grey.mean() > 0.05
    assert np.corrcoef(grey.ravel(), rgb.ravel())[0, 1] > 0.8
    # H x W x 1 is the grey case; a grey image repeated over three channels gives the same map
    assert np.allclose(pair_severity_target(i[..., 1:2], t[..., 1:2]), grey, atol=1e-6)
    g3i, g3t = np.repeat(i[..., 1:2], 3, axis=2), np.repeat(t[..., 1:2], 3, axis=2)
    assert np.allclose(pair_severity_target(g3i, g3t), grey, atol=1e-5)
    # uint8 / uint16 are scaled; float64 is accepted; an alpha channel is dropped
    u8 = pair_severity_target((i * 255).round().astype(np.uint8), (t * 255).round().astype(np.uint8))
    assert np.abs(u8 - rgb).mean() < 0.01
    u16 = pair_severity_target((i * 65535).round().astype(np.uint16), (t * 65535).round().astype(np.uint16))
    assert np.abs(u16 - rgb).max() < 5e-3
    assert np.allclose(pair_severity_target(i.astype(np.float64), t.astype(np.float64)), rgb, atol=1e-6)
    rgba_i, rgba_t = np.dstack([i, np.ones(i.shape[:2], np.float32)]), np.dstack([t, np.zeros(i.shape[:2], np.float32)])
    assert np.allclose(pair_severity_target(rgba_i, rgba_t), rgb, atol=1e-6)
    # non-square images
    assert pair_severity_target(i[:100, :200], t[:100, :200]).shape == (100, 200)


def test_invalid_inputs_raise(scenes):
    t = scenes["rocket"]
    with pytest.raises(ValueError):
        pair_severity_target(t, t[:-1])
    with pytest.raises(ValueError):
        pair_severity_target(t, t[..., 0])
    with pytest.raises(ValueError):
        pair_severity_target(t[..., :2], t[..., :2])
    bad = t.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        pair_severity_target(bad, t)
    for kw in ({"combine": "sum"}, {"location_floor": 1.5}, {"grad_floor": 0.0}, {"ssim_lo": 0.95},
               {"lift_hi": LIFT_LO}, {"loss_hi": 0.05}, {"veil_sigma": 0.0}):
        with pytest.raises(ValueError):
            pair_severity_target(t, t, **kw)
    with pytest.raises(TypeError):
        pair_severity_target(t, t, 0.4)                               # parameters are keyword-only


# --------------------------------------------------------------------------
# config key and helper
# --------------------------------------------------------------------------
def test_config_key_exists_and_defaults_to_legacy():
    assert st.SEVERITY_TARGETS == ("legacy", "pair") and st.DEFAULT_SEVERITY_TARGET == "legacy"
    assert DEFAULT_CONFIG["severity"]["target"] == "legacy"
    assert load_config()["severity"]["target"] == "legacy"
    with open(ROOT / "configs" / "default_config.yaml") as f:
        assert yaml.safe_load(f)["severity"]["target"] == "legacy"
    assert severity_target_mode(load_config(str(ROOT / "configs" / "default_config.yaml"))) == "legacy"


def test_config_helper_validation():
    assert severity_target_mode(None) == "legacy" and severity_target_mode({}) == "legacy"
    assert severity_target_mode({"severity": {}}) == "legacy"
    assert severity_target_mode({"severity": None}) == "legacy"
    assert severity_target_mode({"severity": {"target": None}}) == "legacy"
    assert severity_target_mode({"severity": {"target": "legacy"}}) == "legacy"
    assert severity_target_mode({"severity": {"target": "pair"}}) == "pair"
    assert severity_target_mode({"severity": {"target": " Pair "}}) == "pair"
    assert severity_target_mode(load_config(overrides={"severity": {"target": "pair"}})) == "pair"
    for bad in ("oracle", "", "pairs", 1, True, ["pair"], {"mode": "pair"}):
        with pytest.raises(ValueError, match="severity.target"):
            severity_target_mode({"severity": {"target": bad}})
    with pytest.raises(ValueError):
        severity_target_mode({"severity": "pair"})
    with pytest.raises(ValueError):
        severity_target_mode("pair")


def test_target_from_config_selects_the_map(contaminated_samples):
    s = contaminated_samples[1]
    i, t, legacy = s["mixture"], s["transmission"], s["severity_abs"]
    out = severity_target_from_config({"severity": {"target": "legacy"}}, i, t, legacy=legacy)
    assert out.dtype == np.float32 and np.array_equal(out, legacy)
    assert np.array_equal(severity_target_from_config(None, i, t, legacy=legacy), legacy)       # default: legacy
    recomputed = severity_target_from_config({}, i, t)
    assert np.allclose(recomputed, oracle_severity(i, t, mode="absolute"))
    pair = severity_target_from_config({"severity": {"target": "pair"}}, i, t, legacy=legacy)
    assert np.array_equal(pair, pair_severity_target(i, t))
    custom = severity_target_from_config({"severity": {"target": "pair"}}, i, t, location_floor=1.0)
    assert np.array_equal(custom, pair_severity_target(i, t, location_floor=1.0))
    with pytest.raises(ValueError):
        severity_target_from_config({"severity": {"target": "legacy"}}, i, t, location_floor=1.0)
    with pytest.raises(ValueError):
        severity_target_from_config({"severity": {"target": "nope"}}, i, t)


def test_default_pipeline_is_untouched_by_the_new_key(clean_image):
    """`severity.target` is a calibration-time switch: the estimator ignores it."""
    from rsgar.severity.fusion import SeverityEstimator
    a = SeverityEstimator(load_config()["severity"]).analyze(clean_image)
    cfg = load_config()
    cfg["severity"].pop("target")
    b = SeverityEstimator(cfg["severity"]).analyze(clean_image)
    cfg["severity"]["target"] = "pair"
    c = SeverityEstimator(cfg["severity"]).analyze(clean_image)
    assert np.array_equal(a.S, b.S) and np.array_equal(a.S, c.S)


# --------------------------------------------------------------------------
# scripts/validate_severity_target.py, on tiny stand-in folders (no real photograph is read)
# --------------------------------------------------------------------------
SCRIPTS = ROOT / "scripts"


@pytest.fixture(scope="module")
def val():
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("validate_severity_target", SCRIPTS / "validate_severity_target.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["validate_severity_target"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_png(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)
    assert cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory, scenes, contaminated_samples):
    """A fake real root (sir2 with three collections, 3 triplets each) and a calibration split of 6 samples."""
    from rsgar.physics_synthesis import save_sample
    base = tmp_path_factory.mktemp("target_validation")
    names = list(scenes)
    k = 0
    for col in ("objects", "postcard", "wild"):
        for j in range(3):
            t, r = scenes[names[k % 6]][:96, :128], scenes[names[(k + 2) % 6]][:96, :128]
            w = _window(t.shape[:2], 10 + 5 * j, 70, 20, 100)
            refl = linear_to_srgb(0.4 * w[..., None] * srgb_to_linear(r))
            for layer, img in (("mixture", _mix(t, r, 0.4, w)), ("transmission", t), ("reflection", refl)):
                _write_png(base / "real" / "sir2" / col / layer / f"{j:02d}__v{k}.png", img)
            k += 1
    calib = base / "synthetic" / "calib"
    for i, s in enumerate(contaminated_samples):
        save_sample(calib, f"{i:04d}", s, {"transmission_source": f"src{i % 3}", "clean": False})
    clean = dict(contaminated_samples[0])
    clean["mixture"] = clean["transmission"]
    clean["severity_abs"] = np.zeros_like(clean["severity_abs"])
    save_sample(calib, "0006", clean, {"transmission_source": "src0", "clean": True})
    return base


def test_validation_helpers(val):
    assert val.clamp_limits(1000, 64) == (40, 4) and val.clamp_limits(0, 0) == (1, 1)
    assert (val.MAX_IMAGES_CAP, val.MAX_WORKERS_CAP) == (40, 4)
    assert val.even_indices(120, 40)[0] == 0 and val.even_indices(120, 40)[-1] == 119
    assert len(val.even_indices(120, 40)) == 40 and val.even_indices(3, 10) == [0, 1, 2]
    assert val.even_indices(0, 5) == [] and val.even_indices(9, 1) == [0]
    assert val.split_quota(40, ["a", "b", "c"]) == {"a": 14, "b": 13, "c": 13}
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, (40, 40))
    p, s = val.correlations(a, 2 * a + 1)
    assert p == pytest.approx(1.0) and s == pytest.approx(1.0)
    p, s = val.correlations(a, np.exp(5 * a))
    assert p < 0.99 and s == pytest.approx(1.0)                              # monotone, not linear
    assert all(np.isnan(v) for v in val.correlations(a, np.zeros_like(a)))   # constant map
    summ = val.summarise([0.2, 0.4, float("nan")])
    assert summ["mean"] == pytest.approx(0.3) and summ["n"] == 2 and summ["n_nan"] == 1
    assert val.summarise([float("nan")])["mean"] is None
    r = np.zeros((20, 20, 3), np.float32)
    r[5:15, 5:15] = 0.6
    mag = val.reflection_magnitude(r, 2.0)
    assert mag.shape == (20, 20) and mag[10, 10] == pytest.approx(0.6, abs=0.02) and mag[0, 0] < 0.05


def test_validation_report_structure(val, stand_in):
    rep = val.run(stand_in / "real", stand_in / "synthetic" / "calib", max_images=6, workers=1, max_side=64)
    import json
    json.dumps(rep, allow_nan=False)                                          # strict JSON, NaN -> null
    assert rep["target_params"] == DEFAULT_PARAMS and rep["limits"]["max_images"] == 6
    s = rep["sir2"]
    assert s["available"] and s["n_images"] == 6 and s["max_side"] == 64 and s["blur_sigma"] == 4.0
    assert set(s["per_collection"]) == {"sir2_objects", "sir2_postcard", "sir2_wild"}
    assert all(b["n_images"] == 2 for b in s["per_collection"].values())
    assert all(max(r["shape"]) == 64 for r in s["per_image"])
    for block in [s["overall"]] + list(s["per_collection"].values()):
        for key in ("pair_vs_reflection", "legacy_vs_reflection"):
            for stat in ("plcc", "spearman"):
                assert {"mean", "median", "n", "n_nan"} <= set(block[key][stat])
        assert set(block["terms_vs_reflection"]) == {"structure", "veil", "maxrf"}
    # the stand-in reflections are localised and strong: the target must find them
    assert s["overall"]["pair_vs_reflection"]["plcc"]["mean"] > 0.6
    assert s["overall"]["pair_vs_reflection"]["spearman"]["median"] > 0.4
    c = rep["synthetic_calibration"]
    assert c["available"] and c["n_images"] == 6 and c["split"] == "calibration" and c["n_clean_images"] == 1
    assert c["pair_vs_legacy"]["plcc"]["n"] == 5 and c["pair_vs_legacy"]["plcc"]["n_nan"] == 1   # clean: constant
    assert c["pair_vs_legacy"]["plcc"]["mean"] > 0.5
    for k in ("pair", "legacy"):
        assert 0 <= c[k]["share_above_0.60"] <= c[k]["share_above_0.25"] <= 1 and 0 <= c[k]["mean"] <= 1
    conf = np.asarray(c["regime_confusion"]["counts"])
    assert conf.shape == (3, 3) and conf.sum() == sum(r["n_pixels"] for r in c["per_image"])
    cases = c["reflection_free_perturbations"]["cases"]
    assert set(cases) == {p[0] for p in val.PERTURBATIONS}
    assert cases["shift_1px"]["pair_mean"] < cases["shift_1px"]["legacy_mean"]


def test_validation_records_missing_sir2_and_still_runs_the_synthetic_part(val, stand_in, tmp_path):
    out = tmp_path / "v.json"
    rep = val.main(["--real-root", str(tmp_path / "nowhere"), "--calib", str(stand_in / "synthetic" / "calib"),
                    "--out", str(out), "--max-images", "500", "--workers", "99"])
    import json
    disk = json.loads(out.read_text())
    assert disk["sir2"]["available"] is False and "SIR2 not found" in disk["sir2"]["reason"]
    assert disk["sir2"]["n_images"] == 0
    assert disk["synthetic_calibration"]["n_images"] == 7                      # all samples, 40 would be the cap
    assert disk["limits"] == {"max_images": 40, "workers": 4, "max_images_cap": 40, "workers_cap": 4}
    assert rep["synthetic_calibration"]["pair_vs_legacy"] == disk["synthetic_calibration"]["pair_vs_legacy"]
    # a real root without reflection layers is reported as such
    t = np.full((32, 32, 3), 0.5, np.float32)
    for layer in ("mixture", "transmission"):
        _write_png(tmp_path / "real2" / "sir2" / "wild" / layer / "001.png", t)
    chosen, info = val.select_sir2(tmp_path / "real2", 40)
    assert chosen == [] and "no reflection layer" in info["reason"]
    with pytest.raises(ValueError, match="calibration split"):
        val.run(tmp_path / "nowhere", tmp_path / "synthetic" / "test", max_images=2, workers=1)
