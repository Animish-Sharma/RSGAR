"""Hybrid high-severity operator: ``restoration.high_operator: li_brown`` (Li & Brown 2014 as the High branch).

Covers: the default is the native pipeline (bit for bit), identity at S == 0, Low-regime pixels unchanged
versus native outside the pyramid-blending footprint, lower error than native where a blurred reflection is
marked High, the inspectable ``li_brown`` branch, the single solver call / ``li_brown_precomputed`` argument
and the validation of the two config keys.
"""

from pathlib import Path

import numpy as np
import pytest

from rsgar import RSGAR, load_config
from rsgar.evaluation import epi, psnr
from rsgar.preprocessing import linear_to_srgb, srgb_to_linear
from rsgar.restoration import baseline_li_brown
from rsgar.restoration.baseline_li_brown import LEGACY_PARAMS, RELEASED_PARAMS, li_brown_restore
from rsgar.restoration.regime_operators import HIGH_OPERATORS, hybrid_settings
from rsgar.utils import gaussian

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default_config.yaml"


def _hybrid(mix=0.0, **extra):
    return RSGAR({"restoration": {"high_operator": "li_brown", "li_brown_medium_mix": mix}, **extra})


def _blurred_reflection_case(scenes, background, reflection, strength=0.4, sigma=4.0):
    """Sharp background + Gaussian-blurred reflection added (in linear light) inside a rectangle.

    Returns ``(true background, mixture, mask)``; the mask marks exactly the pixels that received the
    reflection and is what the tests pass as high severity.
    """
    mask = np.zeros((256, 256), bool)
    mask[48:208, 112:240] = True
    refl = gaussian(srgb_to_linear(scenes[reflection]), sigma) * strength * mask[..., None]
    mixture = linear_to_srgb(np.clip(srgb_to_linear(scenes[background]) + refl, 0, 1))
    return scenes[background], mixture, mask


def _three_band_severity():
    """Low (S = 0) for columns < 144, pure Medium (0.45) for 144..199, High (0.9) from column 200 on."""
    s = np.zeros((256, 256), np.float32)
    s[:, 144:200] = 0.45
    s[:, 200:] = 0.9
    return s


@pytest.fixture()
def count_li_brown(monkeypatch):
    """Counts the calls of ``li_brown_restore`` made by the pipeline."""
    calls = []
    real = baseline_li_brown.li_brown_restore

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(baseline_li_brown, "li_brown_restore", counting)
    return calls


# --------------------------------------------------------------------------- default = native
def test_default_config_is_native_and_equals_config_without_the_keys(contaminated_samples):
    cfg = load_config(str(DEFAULT_YAML))
    assert cfg["restoration"]["high_operator"] == "native"
    assert cfg["restoration"]["li_brown_medium_mix"] == 0.0
    assert hybrid_settings({}) == ("native", 0.0) and "native" in HIGH_OPERATORS

    rest = {k: v for k, v in cfg["restoration"].items() if k not in ("high_operator", "li_brown_medium_mix")}
    with_keys = RSGAR({"restoration": cfg["restoration"]})
    absent = RSGAR({"restoration": rest})
    absent.cfg["restoration"].pop("high_operator", None)          # also if the built-in defaults gain the keys
    absent.cfg["restoration"].pop("li_brown_medium_mix", None)
    assert "high_operator" not in absent.cfg["restoration"]
    explicit = RSGAR({"restoration": {**rest, "high_operator": "native", "li_brown_medium_mix": 0.7}})

    mix = contaminated_samples[0]["mixture"]
    s_abs = contaminated_samples[0]["severity_abs"]
    for kw in ({}, {"severity_override": s_abs}):
        ref = absent.restore(mix, keep_branches=True, **kw)
        for model in (with_keys, explicit):
            r = model.restore(mix, keep_branches=True, **kw)
            assert np.array_equal(r.restored, ref.restored)
            assert set(r.branches) == set(ref.branches) and "li_brown" not in r.branches
    # native ignores li_brown_precomputed altogether (here: an array of the wrong shape)
    r = absent.restore(mix, severity_override=s_abs, li_brown_precomputed=np.zeros((3, 3, 3), np.float32))
    assert np.array_equal(r.restored, absent.restore(mix, severity_override=s_abs).restored)


def test_native_never_calls_li_brown(count_li_brown, contaminated_samples):
    s = contaminated_samples[0]
    RSGAR().restore(s["mixture"], severity_override=s["severity_abs"], keep_branches=True)
    assert count_li_brown == []


# --------------------------------------------------------------------------- identity at S == 0
@pytest.mark.parametrize("mix", [0.0, 1.0])
def test_hybrid_identity_when_severity_is_zero(scenes, count_li_brown, mix):
    """Same bounds as test_rsgar_identity_on_clean_image_when_severity_is_zero, and equal to native."""
    native, hybrid = RSGAR(), _hybrid(mix)
    for name in ("rocket", "coffee", "astronaut", "dead_leaves"):
        img = scenes[name]
        zero = np.zeros(img.shape[:2], np.float32)
        r = hybrid.restore(img, severity_override=zero)
        assert psnr(r.restored, img) > 42.0, name
        assert epi(r.restored, img) > 0.98, name
        assert np.array_equal(r.restored, native.restore(img, severity_override=zero).restored), name
    assert count_li_brown == []          # no regime uses the layer separation, so it is not even run


# --------------------------------------------------------------------------- low regime untouched
@pytest.mark.parametrize("mix", [0.0, 0.5, 1.0])
def test_low_severity_pixels_equal_native_outside_blending_footprint(scenes, mix):
    """Margin: 4 * 2**(levels-1) = 64 px for the default 5 pyramid levels.

    A blended Laplacian coefficient of level l reads the memberships within 2*(2**l - 1) px (Gaussian
    pyramid of the weights) and reaches output pixels within less than 2 * 2**l px when the pyramid is
    collapsed, i.e. less than 4 * 2**l - 2 = 62 px for the coarsest level l = 4.  Farther than that from
    every pixel with Medium or High membership, the output is the Low branch alone, which the hybrid
    does not change.  Here Medium starts at column 144, so columns 0..79 are compared.
    """
    _, mixture, _ = _blurred_reflection_case(scenes, "astronaut", "chelsea")
    sev = _three_band_severity()
    nat = RSGAR().restore(mixture, severity_override=sev, keep_branches=True)
    hyb = _hybrid(mix).restore(mixture, severity_override=sev, keep_branches=True)
    assert float(nat.regimes.w_low[:, :144].min()) == 1.0 and float(nat.regimes.w_med[:, 144:200].min()) > 0.99
    margin = 4 * 2 ** (5 - 1)
    far = slice(0, 144 - margin)
    assert np.max(np.abs(hyb.restored[:, far] - nat.restored[:, far])) <= 1e-6
    assert np.array_equal(hyb.branches["low"], nat.branches["low"])          # the Low branch itself is native's
    assert np.max(np.abs(hyb.restored[:, 200:] - nat.restored[:, 200:])) > 0.05   # ... while High does change
    if mix == 0.0:
        assert np.array_equal(hyb.branches["medium"], nat.branches["medium"])


# --------------------------------------------------------------------------- high regime improves
@pytest.mark.parametrize("lb_params", [None, LEGACY_PARAMS, RELEASED_PARAMS], ids=["config", "legacy", "released"])
@pytest.mark.parametrize("pair", [("astronaut", "motorcycle"), ("astronaut", "chelsea")])
def test_hybrid_beats_native_where_high_severity_covers_a_blurred_reflection(scenes, pair, lb_params):
    """Error against the true background inside the High region: hybrid below native (by more than 1 dB).

    Holds for these scene pairs with both Li & Brown parameter sets; it is not a general law (with a
    dead-leaves or night-sky background the native operator is the better one on the same construction).
    """
    truth, mixture, mask = _blurred_reflection_case(scenes, *pair)
    sev = mask.astype(np.float32)
    nat = RSGAR().restore(mixture, severity_override=sev).restored
    extra = {} if lb_params is None else {"li_brown": dict(lb_params)}
    hyb = _hybrid(**extra).restore(mixture, severity_override=sev).restored
    mse_nat = float(np.mean((nat[mask] - truth[mask]) ** 2))
    mse_hyb = float(np.mean((hyb[mask] - truth[mask]) ** 2))
    assert mse_hyb < mse_nat, (mse_hyb, mse_nat)
    assert psnr(hyb, truth, mask) > psnr(nat, truth, mask) + 1.0
    assert psnr(hyb, truth, mask) > psnr(mixture, truth, mask)               # and better than doing nothing


# --------------------------------------------------------------------------- inspectable branches
def test_branches_expose_the_li_brown_output(scenes):
    _, mixture, _ = _blurred_reflection_case(scenes, "astronaut", "chelsea")
    sev = _three_band_severity()
    nat = RSGAR().restore(mixture, severity_override=sev, keep_branches=True)
    assert "li_brown" not in nat.branches and {"low", "medium", "high", "variational"} <= set(nat.branches)

    model = _hybrid()
    hyb = model.restore(mixture, severity_override=sev, keep_branches=True)
    assert {"low", "medium", "high", "variational", "li_brown"} <= set(hyb.branches)
    expected = li_brown_restore(mixture, **model.cfg["li_brown"])
    assert np.array_equal(hyb.branches["li_brown"], expected)
    assert np.array_equal(model.li_brown_output(mixture), expected)
    # the High branch that enters the blend is the Li & Brown output (sRGB -> linear -> sRGB round trip)
    assert np.max(np.abs(hyb.branches["high"] - expected)) < 1e-4
    assert _hybrid().restore(mixture, severity_override=sev).branches == {}
    # with keep_branches the branch is shown even when no regime uses it; the output is unaffected
    zero = np.zeros_like(sev)
    r0 = model.restore(mixture, severity_override=zero, keep_branches=True)
    assert np.array_equal(r0.branches["li_brown"], expected)
    assert np.array_equal(r0.restored, RSGAR().restore(mixture, severity_override=zero).restored)


def test_high_branch_is_li_brown_and_not_diluted_by_track_mix(scenes):
    """S == 1: only the High regime is active, so the output is the Li & Brown layer whatever track_mix is."""
    _, mixture, _ = _blurred_reflection_case(scenes, "astronaut", "chelsea")
    one = np.ones(mixture.shape[:2], np.float32)
    expected = li_brown_restore(mixture, **RSGAR().cfg["li_brown"])
    for track_mix in (0.0, 0.3, 1.0):
        r = RSGAR({"restoration": {"high_operator": "li_brown", "track_mix": track_mix}}).restore(
            mixture, severity_override=one)
        assert np.max(np.abs(r.restored - expected)) < 1e-3, track_mix


def test_medium_mix_interpolates_between_native_medium_and_li_brown(scenes):
    """S == 0.45: only the Medium regime is active; branch = (1-mix) * native medium + mix * Li & Brown."""
    _, mixture, _ = _blurred_reflection_case(scenes, "astronaut", "chelsea")
    sev = np.full(mixture.shape[:2], 0.45, np.float32)
    nat = RSGAR().restore(mixture, severity_override=sev, keep_branches=True)
    assert float(nat.regimes.w_med.min()) > 0.99
    lb = li_brown_restore(mixture, **RSGAR().cfg["li_brown"])
    assert np.array_equal(_hybrid(0.0).restore(mixture, severity_override=sev).restored, nat.restored)
    assert np.max(np.abs(_hybrid(1.0).restore(mixture, severity_override=sev).restored - lb)) < 1e-3
    half = _hybrid(0.5).restore(mixture, severity_override=sev, keep_branches=True)
    lin = 0.5 * srgb_to_linear(nat.branches["medium"]).astype(np.float64) + 0.5 * srgb_to_linear(lb)
    assert np.max(np.abs(half.branches["medium"] - linear_to_srgb(lin))) < 2e-3
    assert np.max(np.abs(half.restored - nat.restored)) > 0.01


# --------------------------------------------------------------------------- one solve per image
def test_li_brown_runs_once_or_uses_the_precomputed_output(scenes, count_li_brown):
    _, mixture, _ = _blurred_reflection_case(scenes, "astronaut", "chelsea")
    sev = _three_band_severity()
    model = _hybrid(0.5)
    ref = model.restore(mixture, severity_override=sev, keep_branches=True)
    assert count_li_brown == [1]
    pre = model.li_brown_output(mixture)
    assert count_li_brown == [1, 1]
    again = model.restore(mixture, severity_override=sev, keep_branches=True, li_brown_precomputed=pre)
    other = model.restore(mixture, severity_override=sev, rcfg_override={"severity_floor": 0.3},
                          li_brown_precomputed=pre)
    assert count_li_brown == [1, 1]                               # no further solve
    assert np.array_equal(again.restored, ref.restored) and np.array_equal(other.restored, ref.restored)
    assert np.array_equal(again.branches["li_brown"], pre)
    with pytest.raises(ValueError, match="li_brown_precomputed"):
        model.restore(mixture, severity_override=sev, li_brown_precomputed=pre[:100])


# --------------------------------------------------------------------------- validation
def test_unknown_high_operator_and_bad_mix_are_rejected(clean_image):
    with pytest.raises(ValueError, match="high_operator"):
        RSGAR({"restoration": {"high_operator": "librown"}})
    with pytest.raises(ValueError, match="li_brown_medium_mix"):
        RSGAR({"restoration": {"high_operator": "li_brown", "li_brown_medium_mix": 1.5}})
    with pytest.raises(ValueError, match="li_brown_medium_mix"):
        RSGAR({"restoration": {"li_brown_medium_mix": -0.1}})
    model = RSGAR()
    zero = np.zeros(clean_image.shape[:2], np.float32)
    with pytest.raises(ValueError, match="high_operator"):
        model.restore(clean_image, severity_override=zero, rcfg_override={"high_operator": "Li & Brown"})
    with pytest.raises(ValueError, match="high_operator"):
        model.restore(clean_image, severity_override=zero, rcfg_override={"high_operator": None})
    # the override accepted by the tuner's grid: high_operator at the top level of the restoration override
    r = model.restore(clean_image, severity_override=zero, rcfg_override={"high_operator": "li_brown"})
    assert psnr(r.restored, clean_image) > 42.0
