"""Opt-in synthesis extensions (plan step 5): external calibration sources, reflection-free hard negatives,
sharp reflections, independent white points, held-out synthesis families and the new generator options.

Two groups of tests:

* **legacy byte-identity** – the edited ``rsgar.physics_synthesis`` (and the generator's legacy stream) is compared,
  draw for draw and array for array, with the pre-change module taken from git (``git show <rev>:…``, imported
  under another name). Skipped cleanly when git or the revision is unavailable.
* **extensions** – everything new. Nothing here needs a downloaded dataset: external sources are a tiny temporary
  folder of generated images, and every generator run writes 32×32 samples under pytest's temporary directory.
"""

import dataclasses
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from rsgar import physics_synthesis as ps
from rsgar.preprocessing import linear_to_srgb, srgb_to_linear

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
# the commit before the extensions were added; HEAD is the fallback (shallow clones)
BASELINE_REVS = ("b96286f", "HEAD")
SIZE = 32
LEGACY_FILES = {"mixture.png", "transmission.png", "reflection.png", "severity_rel.png", "severity_abs.png",
                "W.png", "meta.json"}


# ====================================================================================================== helpers
def _git_show(path: str):
    """Text of ``path`` at the baseline revision, or ``None`` if git / the revision is not available."""
    if shutil.which("git") is None:
        return None
    for rev in BASELINE_REVS:
        try:
            r = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:{path}"], capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        if r.returncode == 0 and r.stdout:
            return r.stdout.decode("utf-8")
    return None


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ps_head(tmp_path_factory):
    """The pre-change ``physics_synthesis`` module, imported as ``rsgar._physics_synthesis_head``."""
    src = _git_show("src/rsgar/physics_synthesis.py")
    if src is None:
        pytest.skip("git (or the baseline revision) is not available: no pre-change module to compare with")
    path = tmp_path_factory.mktemp("head_module") / "_physics_synthesis_head.py"
    path.write_text(src)
    return _load("rsgar._physics_synthesis_head", path)      # a sub-module of rsgar: relative imports resolve


@pytest.fixture(scope="module")
def gen():
    return _load("generate_benchmark_data_ext", SCRIPTS / "generate_benchmark_data.py")


@pytest.fixture(scope="module")
def gen_head(ps_head, tmp_path_factory):
    """The pre-change generator script, wired to the pre-change synthesis module."""
    src = _git_show("scripts/generate_benchmark_data.py")
    if src is None:
        pytest.skip("git (or the baseline revision) is not available")
    d = tmp_path_factory.mktemp("head_script") / "scripts"
    d.mkdir()
    (d / "generate_benchmark_data_head.py").write_text(src)
    mod = _load("generate_benchmark_data_head", d / "generate_benchmark_data_head.py")
    for name in ("ImageBank", "sample_params", "synthesize", "params_to_meta", "save_sample"):
        setattr(mod, name, getattr(ps_head, name))
    return mod


def _fake_photo(rng, shape=(48, 64)):
    return cv2.GaussianBlur(rng.integers(0, 256, (*shape, 3)).astype(np.uint8), (0, 0), 1.5)


@pytest.fixture(scope="module")
def fake_data(tmp_path_factory):
    """Source root with a tiny fake Kodak bank (1–2 calib, 13–16 test) and a fake external folder."""
    data = tmp_path_factory.mktemp("ext_sources") / "data"
    kodak = data / "external" / "kodak"
    kodak.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in (1, 2, 13, 14, 15, 16):
        assert cv2.imwrite(str(kodak / f"kodim{i:02d}.png"), _fake_photo(rng))
    ext = data / "external" / "fakeset"
    for sub, stems in (("train", ("100", "101", "102")), ("val", ("200", "201"))):
        (ext / "images" / sub).mkdir(parents=True)
        for stem in stems:
            assert cv2.imwrite(str(ext / "images" / sub / f"{stem}.jpg"), _fake_photo(rng, (40, 56)))
    (ext / "README.txt").write_text("not an image")
    return data


def _scene(seed, size=64):
    return ps.dead_leaves((size, size), np.random.default_rng(seed), n=300)


def _state(rng):
    return json.dumps(rng.bit_generator.state, sort_keys=True, default=int)


def _snapshot(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _run(gen, data, out, *args):
    out = Path(out).resolve()
    assert ROOT not in out.parents and out != ROOT                                # scratch only
    gen.main(["--data", str(data), "--out-root", str(out), "--size", str(SIZE), "--no-download",
              "--skip-calibration", *args])


def _metas(out, split):
    d = Path(out) / "synthetic" / split
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(d.glob("*/meta.json"))}


# ============================================================================ legacy byte-identity (HEAD vs edited)
def test_defaults_are_not_extended():
    p = ps.SynthesisParams()
    assert not p.is_extended()
    meta = ps.params_to_meta(p)
    assert not set(ps.EXTENSION_FIELDS) & set(meta)
    assert set(ps.EXTENSION_FIELDS) <= set(ps.params_to_meta(p, extended=True))


def test_sample_params_matches_head_draw_for_draw(ps_head):
    pins = [{}, {"glass": "single"}, {"glass": "double"}, {"lighting": "lowlight"}, {"lighting": "daylight"},
            {"reflection": "specular"}, {"reflection": "diffuse"}, {"reflection": "mixed"},
            {"glass": "double", "lighting": "lowlight", "reflection": "diffuse"}]
    for seed in range(40):
        for kw in pins:
            a, b = np.random.default_rng(seed), np.random.default_rng(seed)
            for k in range(5):                                           # consecutive draws from one stream
                new, old = ps.sample_params(a, seed=seed * 1000 + k, **kw), ps_head.sample_params(b, seed=seed * 1000 + k, **kw)
                assert not new.is_extended()
                assert dataclasses.asdict(old) == {k_: v for k_, v in dataclasses.asdict(new).items()
                                                   if k_ not in ps.EXTENSION_FIELDS}
                assert json.dumps(ps.params_to_meta(new), default=float) == \
                    json.dumps(ps_head.params_to_meta(old), default=float)          # same keys, order and values
                assert _state(a) == _state(b)                            # no extra random number consumed


def test_synthesize_matches_head_exactly(ps_head):
    t0, r0 = _scene(1), _scene(2)
    cases = [dict(), dict(glass_type="double", mask_type="sheet", theta_deg=42.0, azimuth_deg=70.0),
             dict(mask_type="specular", psf="disk", sigma_r_min=0.9, sigma_r_max=2.5, strength=0.8),
             dict(mask_type="mixed", exposure=0.5, noise_shot=5e-4, noise_read=2e-3),
             dict(mask_type="none", glass_type="none"), dict(mask_type="uniform", sigma_r_min=2.0, sigma_r_max=2.0)]
    for i, kw in enumerate(cases):
        a, b = np.random.default_rng(100 + i), np.random.default_rng(100 + i)
        new = ps.synthesize(t0, r0, ps.SynthesisParams(seed=i, **kw), a)
        old = ps_head.synthesize(t0, r0, ps_head.SynthesisParams(seed=i, **kw), b)
        assert set(new) == set(old)
        for key in old:
            assert new[key].dtype == old[key].dtype and np.array_equal(new[key], old[key]), (kw, key)
        assert _state(a) == _state(b)
    # the rng=None path (generator seeded from params.seed)
    new = ps.synthesize(t0, r0, ps.SynthesisParams(seed=7))
    old = ps_head.synthesize(t0, r0, ps_head.SynthesisParams(seed=7))
    assert all(np.array_equal(new[k], old[k]) for k in old)


def test_image_bank_matches_head_draw_for_draw(ps_head, fake_data):
    kodak = fake_data / "external" / "kodak"
    for split in ("calib", "test"):
        new, old = ps.ImageBank(kodak, split, seed=1), ps_head.ImageBank(kodak, split, seed=1)
        assert [n for n, _ in new.photos] == [n for n, _ in old.photos]
        assert [n for n, _ in new.textures] == [n for n, _ in old.textures]
        assert new.external == []
        a, b = np.random.default_rng(5), np.random.default_rng(5)
        for texture in (None, "textured", "smooth", None, None, "textured", "smooth", None):
            (n1, c1), (n2, c2) = new.sample(SIZE, a, texture=texture), old.sample(SIZE, b, texture=texture)
            assert n1 == n2 and np.array_equal(c1, c2)
            (n1, c1), (n2, c2) = new.sample(SIZE, a, exclude=n1), old.sample(SIZE, b, exclude=n2)
            assert n1 == n2 and np.array_equal(c1, c2)
            assert _state(a) == _state(b)


def test_generator_legacy_streams_match_head_byte_for_byte(gen, gen_head, ps_head, fake_data, tmp_path):
    """calib (10 % clean), test, clean and two RQ4 streams: identical samples, metadata and files."""
    kodak = fake_data / "external" / "kodak"
    streams = [("calib", 1, 11, dict(clean_frac=0.1)), ("test", 2, 22, dict()), ("test", 2, 33, dict(all_clean=True)),
               ("test", 2, 42, dict(glass="double")), ("test", 2, 48, dict(texture="smooth"))]
    for split, bank_seed, seed, kw in streams:
        new = gen.iter_samples(ps.ImageBank(kodak, split, seed=bank_seed), SIZE, seed, **kw)
        old = gen_head.iter_samples(ps_head.ImageBank(kodak, split, seed=bank_seed), SIZE, seed, **kw)
        for _ in range(6):
            (k1, s1, m1), (k2, s2, m2) = next(new), next(old)
            assert k1 == k2 and set(s1) == set(s2)
            for key in s2:
                assert np.array_equal(s1[key], s2[key]), (seed, k1, key)
            assert json.dumps(m1, indent=2, default=float) == json.dumps(m2, indent=2, default=float)
            d1 = ps.save_sample(tmp_path / "new" / str(seed), f"{k1:04d}", s1, m1)
            d2 = ps_head.save_sample(tmp_path / "old" / str(seed), f"{k2:04d}", s2, m2)
            assert {p.name for p in d1.iterdir()} == LEGACY_FILES
            assert _snapshot(d1) == _snapshot(d2)


def test_default_generator_run_writes_only_legacy_content(gen, fake_data, tmp_path):
    out = tmp_path / "default_run"
    _run(gen, fake_data, out, "--n-calib", "3", "--n-test", "3", "--n-clean", "1", "--n-rq4", "1")
    man = json.loads((out / "manifest.json").read_text())
    assert list(man) == ["size", "splits", "real_images", "real_with_gt"]            # no 'synthesis' entry
    assert list(man["splits"])[:3] == ["calib", "test", "clean"] and len(man["splits"]) == 11
    assert not (out / "synthetic" / "test_negatives").exists() and not (out / "synthetic" / "heldout").exists()
    for split, seed in (("calib", 11), ("test", 22), ("clean", 33)):
        for sid, m in _metas(out, split).items():
            assert m["seed"] == seed * 1000 + int(sid) and not set(ps.EXTENSION_FIELDS) & set(m)
            assert {p.name for p in (out / "synthetic" / split / sid).iterdir()} == LEGACY_FILES
    assert not (fake_data / "synthetic").exists() and not (fake_data / "manifest.json").exists()   # --out-root only
    # a prefix of a split is the split: --n-test 2 writes the first two of the three test images
    out2 = tmp_path / "prefix_run"
    _run(gen, fake_data, out2, "--splits", "test", "--n-test", "2")
    a, b = _snapshot(out / "synthetic" / "test"), _snapshot(out2 / "synthetic" / "test")
    assert len(b) == 2 * len(LEGACY_FILES) and all(a[k] == v for k, v in b.items())
    assert sorted(p.name for p in (out2 / "synthetic").iterdir()) == ["test"]


# ========================================================================================== hard negatives
def _negative_params(kind, **kw):
    q = {"bokeh": {"sigma_max": 5.0, "n_lights": 6, "light_gain": 1.0},
         "haze": {"beta": 1.5, "depth_floor": 0.3, "airlight": [0.8, 0.82, 0.85]},
         "glare": {"source_yx": [0.3, 0.6], "gain": 1.5, "core": 0.05, "tail": 0.3, "tail_scale": 0.2,
                   "veil": 0.02, "colour": [1.1, 1.0, 0.8]},
         "blur_matched": {"blend": 0.9}, "haze_matched": {"veil_gain": 1.5}, "clean": {}}[kind]
    base = dict(negative_kind=kind, negative_params=q, glass_type="none", mask_type="diffuse", strength=0.6,
                sigma_r_min=2.0, sigma_r_max=5.0)
    base.update(kw)
    return ps.SynthesisParams(**base)


@pytest.mark.parametrize("kind", ps.NEGATIVE_KINDS)
def test_negative_has_zero_severity_and_no_reflection_content(kind):
    t0, r_a, r_b = _scene(3), _scene(4), _scene(5)
    p = _negative_params(kind)
    out = ps.synthesize(t0, r_a, p, np.random.default_rng(9))
    for key in ("severity_abs", "severity_rel", "W"):
        assert out[key].shape == (64, 64) and not out[key].any()                 # oracle severity is exactly zero
    assert out["reflection_lin"].shape == (64, 64, 3) and not out["reflection_lin"].any()
    assert np.array_equal(out["mixture"], out["transmission"])                   # no noise: target = the image itself
    assert out["degradation"].shape == (64, 64)
    assert 0.0 <= out["degradation"].min() and out["degradation"].max() <= 1.0
    assert out["mixture"].dtype == np.float32 and 0.0 <= out["mixture"].min() and out["mixture"].max() <= 1.0
    # no reflection content: the result does not depend on the reflection scene (which may be absent)
    for other in (ps.synthesize(t0, r_b, p, np.random.default_rng(9)),
                  ps.synthesize(t0, None, p, np.random.default_rng(9)),
                  ps.synthesize_negative(t0, p, np.random.default_rng(9))):
        assert all(np.array_equal(out[k], other[k]) for k in out)
    plain = linear_to_srgb(ps.soft_saturation(srgb_to_linear(t0), p.saturation_knee))
    if kind == "clean":
        assert np.array_equal(out["mixture"], plain) and not out["degradation"].any()
    else:                                                                        # a hard negative alters the scene
        assert np.abs(out["mixture"] - plain).mean() > 2e-3 and out["degradation"].max() > 0.2


@pytest.mark.parametrize("kind", ps.NEGATIVE_KINDS)
def test_negative_noise_is_not_part_of_the_target(kind):
    t0 = _scene(6)
    quiet = ps.synthesize(t0, None, _negative_params(kind, exposure=0.5), np.random.default_rng(1))
    noisy = ps.synthesize(t0, None, _negative_params(kind, exposure=0.5, noise_shot=8e-4, noise_read=3e-3),
                          np.random.default_rng(1))
    assert np.array_equal(noisy["transmission"], quiet["transmission"])          # same spatial draws, noise drawn last
    assert not noisy["severity_abs"].any() and not noisy["severity_rel"].any()
    diff = noisy["mixture"] - noisy["transmission"]
    assert 1e-3 < diff.std() < 0.1 and abs(float(diff.mean())) < 5e-3            # zero-mean sensor noise only


def test_unknown_negative_kind_is_rejected():
    with pytest.raises(ValueError):
        ps.synthesize(_scene(1), None, ps.SynthesisParams(negative_kind="fog"))
    with pytest.raises(ValueError):
        ps.sample_params_extended(np.random.default_rng(0), negative_kind="fog")


@pytest.fixture(scope="module")
def many_params():
    rng = np.random.default_rng(2026)
    return [ps.sample_params_extended(rng, seed=i, negative_share=0.30) for i in range(6000)]


def test_negative_share_and_kind_mix(many_params):
    neg = [p for p in many_params if p.negative_kind]
    share = len(neg) / len(many_params)
    assert abs(share - 0.30) < 0.025                                             # 3 sigma of n = 6000 is 0.018
    lo, hi = ps.DEFAULT_NEGATIVE_SHARE
    assert (lo, hi) == (0.25, 0.35) and lo - 0.025 < share < hi + 0.025
    counts = Counter(p.negative_kind for p in neg)
    assert set(counts) == set(ps.NEGATIVE_KINDS)
    for kind, w in ps.DEFAULT_NEGATIVE_WEIGHTS.items():
        assert abs(counts[kind] / len(neg) - w) < 0.04
    assert abs(sum(ps.DEFAULT_NEGATIVE_WEIGHTS.values()) - 1.0) < 1e-9
    for p in neg:
        assert p.glass_type == "none" and p.ghosts() == [] and p.is_extended()
        assert p.scenario["negative"] == p.negative_kind and p.scenario["glass"] == "none"
        assert _as_tuple(p.white_r) == (1.0, 1.0, 1.0)                           # no reflection layer to tint
    for p in many_params:
        if not p.negative_kind:
            assert p.scenario["negative"] == "none" and p.negative_params == {} and p.glass_type in ("single", "double")


def _as_tuple(w):
    return tuple(float(v) for v in w)


def test_negative_share_range_resolution_and_extremes():
    shares = [ps.resolve_negative_share(ps.DEFAULT_NEGATIVE_SHARE, seed) for seed in range(200)]
    assert all(0.25 <= s <= 0.35 for s in shares) and len(set(shares)) > 150 and 0.28 < np.mean(shares) < 0.32
    assert ps.resolve_negative_share((0.25, 0.35), 7) == ps.resolve_negative_share([0.25, 0.35], 7)
    assert ps.resolve_negative_share(0.3, 1) == 0.3 and ps.resolve_negative_share([0.4], 1) == 0.4
    for bad in ((0.5, 0.2), (-0.1, 0.2), 1.5):
        with pytest.raises(ValueError):
            ps.resolve_negative_share(bad)
    rng = np.random.default_rng(0)
    assert not any(ps.sample_params_extended(rng, negative_share=0.0).negative_kind for _ in range(300))
    assert all(ps.sample_params_extended(rng, negative_share=1.0).negative_kind for _ in range(300))
    forced = [ps.sample_params_extended(rng, negative_share=0.0, negative_kind="haze") for _ in range(20)]
    assert all(p.negative_kind == "haze" and "beta" in p.negative_params for p in forced)


def test_sampled_negatives_render_with_zero_severity():
    rng = np.random.default_rng(11)
    t0 = _scene(8)
    seen = set()
    for i in range(60):
        p = ps.sample_params_extended(rng, seed=i, negative_share=1.0)
        out = ps.synthesize(t0, None, p, rng)
        assert not out["severity_abs"].any() and not out["reflection_lin"].any() and np.isfinite(out["mixture"]).all()
        if p.noise_shot == 0:
            assert np.array_equal(out["mixture"], out["transmission"])
        json.dumps(ps.params_to_meta(p), default=float)                          # serialisable
        seen.add(p.negative_kind)
    assert seen == set(ps.NEGATIVE_KINDS)


# ================================================================================ sharp reflections / white points
def test_sharp_share_is_about_28_percent(many_params):
    pos = [p for p in many_params if not p.negative_kind]
    sharp = [p for p in pos if p.scenario["focus"] == "sharp"]
    assert ps.DEFAULT_SHARP_SHARE == 0.28
    assert abs(len(sharp) / len(pos) - 0.28) < 0.025                             # 3 sigma of n ≈ 4200 is 0.021
    for p in sharp:                                                              # in focus, ghost not resolved
        assert 0.0 <= p.sigma_r_min <= 0.3 <= p.sigma_r_max <= 0.7
        assert max(np.hypot(dy, dx) for dy, dx, _ in p.ghosts()) < 1.0
    for p in pos:
        if p.scenario["focus"] != "sharp":                                       # the legacy defocus ranges
            assert p.scenario["focus"] == "defocused" and p.sigma_r_max >= 1.5 and p.px_per_mm == 1.6
    for p in many_params:                                                        # blur-matched negatives copy defocus
        if p.negative_kind == "blur_matched":
            assert p.scenario["focus"] == "defocused" and p.sigma_r_max >= 1.5
        elif p.negative_kind:
            assert p.scenario["focus"] == "n/a"
    rng = np.random.default_rng(3)
    none = [ps.sample_params_extended(rng, negative_share=0.0, sharp_share=0.0) for _ in range(300)]
    assert all(p.scenario["focus"] == "defocused" for p in none)
    legacy = [ps.sample_params(rng) for _ in range(300)]                         # the legacy sampler has no sharp mode
    assert all(p.sigma_r_max >= 1.5 and "focus" not in p.scenario for p in legacy)


def test_sharp_reflection_keeps_fine_detail():
    """A sharp reflection layer carries much more high-frequency energy than a defocused one."""
    t0, r0 = np.full((64, 64, 3), 0.2, np.float32), _scene(12)
    kw = dict(mask_type="uniform", strength=0.5, glass_type="single")
    sharp = ps.synthesize(t0, r0, ps.SynthesisParams(sigma_r_min=0.1, sigma_r_max=0.5, px_per_mm=0.05, **kw),
                          np.random.default_rng(0))
    soft = ps.synthesize(t0, r0, ps.SynthesisParams(sigma_r_min=2.5, sigma_r_max=5.0, **kw), np.random.default_rng(0))
    assert ps.gradient_energy(sharp["reflection_lin"]) > 2.0 * ps.gradient_energy(soft["reflection_lin"])


def test_white_points_are_drawn_independently(many_params):
    pos = [p for p in many_params if not p.negative_kind]
    wt = np.array([p.white_t for p in pos])
    wr = np.array([p.white_r for p in pos])
    lum = np.array([0.2126, 0.7152, 0.0722])
    assert np.allclose(wt @ lum, 1.0, atol=1e-9) and np.allclose(wr @ lum, 1.0, atol=1e-9)   # colour, not brightness
    assert (np.abs(wt - wr).max(axis=1) > 1e-6).all()                            # never the same white point
    warm_t, warm_r = np.log(wt[:, 0] / wt[:, 2]), np.log(wr[:, 0] / wr[:, 2])
    assert warm_t.std() > 0.1 and warm_r.std() > warm_t.std()                    # reflection: wider illuminant range
    assert abs(np.corrcoef(warm_t, warm_r)[0, 1]) < 0.06                         # independent (3 sigma ≈ 0.046)
    rng = np.random.default_rng(4)
    shared = [ps.sample_params_extended(rng, negative_share=0.0, independent_white_points=False) for _ in range(100)]
    assert all(_as_tuple(p.white_t) == (1.0, 1.0, 1.0) == _as_tuple(p.white_r) for p in shared)


def test_illuminant_gains():
    assert ps.illuminant_gains(6504.0) == (1.0, 1.0, 1.0)
    ccts = [2700.0, 3500.0, 5000.0, 6504.0, 8000.0, 11000.0]
    g = np.array([ps.illuminant_gains(c) for c in ccts])
    assert (g > 0).all() and np.allclose(g @ np.array([0.2126, 0.7152, 0.0722]), 1.0)
    assert (np.diff(g[:, 0] / g[:, 2]) < 0).all()                                # warmer light: more red, less blue


def test_white_points_act_on_their_own_layer():
    t0, r0 = _scene(13), _scene(14)
    kw = dict(mask_type="uniform", strength=0.5, sigma_r_min=2.0, sigma_r_max=2.0)
    wt, wr = (1.15, 0.98, 0.75), (0.8, 1.02, 1.4)

    def run(**extra):
        return ps.synthesize(t0, r0, ps.SynthesisParams(**kw, **extra), np.random.default_rng(0))

    base, only_r, only_t, both = run(), run(white_r=wr), run(white_t=wt), run(white_t=wt, white_r=wr)
    # the reflection white point leaves the transmission target alone and scales the additive layer per channel
    assert np.array_equal(only_r["transmission"], base["transmission"])
    assert np.allclose(only_r["reflection_lin"], base["reflection_lin"] * np.float32(wr), rtol=1e-4, atol=1e-6)
    assert not np.allclose(only_r["mixture"], base["mixture"], atol=1e-3)
    # the transmission white point changes the target (the layer as recorded) and not the reflection layer
    expect = linear_to_srgb(ps.soft_saturation(srgb_to_linear(t0) * np.float32(wt), 0.85))
    assert np.allclose(only_t["transmission"], expect, atol=1e-6)
    assert np.array_equal(only_t["reflection_lin"], base["reflection_lin"])
    assert np.array_equal(both["transmission"], only_t["transmission"])
    assert np.array_equal(both["reflection_lin"], only_r["reflection_lin"])
    # after a JSON round trip the white points are lists: same result
    p = ps.SynthesisParams(**kw, white_t=list(wt), white_r=list(wr))
    again = ps.synthesize(t0, r0, p, np.random.default_rng(0))
    assert p.is_extended() and np.array_equal(again["mixture"], both["mixture"])


def test_transmission_defocus_is_part_of_the_target(many_params):
    blurred = [p for p in many_params if p.sigma_t > 0]
    assert abs(len(blurred) / len(many_params) - ps.DEFAULT_TRANSMISSION_BLUR_PROB) < 0.02
    assert all(0.6 <= p.sigma_t <= 2.0 for p in blurred)
    t0, r0 = _scene(15), _scene(16)
    sharp = ps.synthesize(t0, r0, ps.SynthesisParams(), np.random.default_rng(0))
    soft = ps.synthesize(t0, r0, ps.SynthesisParams(sigma_t=1.5), np.random.default_rng(0))
    assert ps.gradient_energy(soft["transmission"]) < 0.8 * ps.gradient_energy(sharp["transmission"])
    assert np.array_equal(soft["reflection_lin"], sharp["reflection_lin"])


# ============================================================================================ held-out families
FAMILY_CASES = ["glass=double", "lighting=lowlight", "reflection=specular", "reflection=mixed", "mask=sheet",
                "mask=specular", "psf=disk", "focus=sharp", "focus=defocused", "negative=haze",
                "negative=blur_matched", "negative=clean"]


def test_family_table_is_documented_and_parsed():
    assert set(ps.SYNTHESIS_FAMILIES) == {"glass", "lighting", "reflection", "mask", "psf", "focus", "negative"}
    assert ps.SYNTHESIS_FAMILIES["negative"] == ps.NEGATIVE_KINDS
    assert ps.HARD_NEGATIVE_KINDS == ("bokeh", "haze", "glare", "blur_matched", "haze_matched")
    assert ps.parse_family("focus=sharp") == ("focus", "sharp") == ps.parse_family(("focus", "sharp"))
    assert ps.parse_family(" glass = double ") == ("glass", "double") and ps.parse_family(None) is None
    for bad in ("focus", "focus=blurry", "colour=red", "sharp"):
        with pytest.raises(ValueError):
            ps.parse_family(bad)
    with pytest.raises(ValueError):
        ps.sample_params_extended(np.random.default_rng(0), pin="focus=sharp", exclude="focus=sharp")
    with pytest.raises(ValueError):                                              # nothing left to pin
        ps.sample_params_extended(np.random.default_rng(0), pin="focus=sharp", sharp_share=0.0)


@pytest.mark.parametrize("family", FAMILY_CASES)
def test_holdout_excludes_and_pin_generates_the_family(family):
    factor, level = ps.parse_family(family)
    rng = np.random.default_rng(17)
    held_out = [ps.sample_params_extended(rng, seed=i, negative_share=0.3, exclude=family) for i in range(1200)]
    assert not any(ps.in_family(p.scenario, family) for p in held_out)           # never generated
    others = Counter(p.scenario[factor] for p in held_out)
    assert set(others) >= set(ps.SYNTHESIS_FAMILIES[factor]) - {level}           # every other level still occurs
    if factor == "mask":                                                         # the parameter itself, not a label
        assert not any(p.mask_type == level for p in held_out if p.scenario["mask"] != "n/a")
    if factor == "negative":
        assert not any(p.negative_kind == level for p in held_out)
    assert 0.2 < np.mean([bool(p.negative_kind) for p in held_out]) < 0.4        # the split keeps its negatives

    only = [ps.sample_params_extended(rng, seed=i, negative_share=0.0 if factor != "negative" else 1.0, pin=family)
            for i in range(300)]
    assert all(ps.in_family(p.scenario, family) for p in only)                   # generated separately
    if factor == "negative":
        assert all(p.negative_kind == level for p in only)
    elif factor != "lighting":
        assert not any(p.negative_kind for p in only)
    if factor == "psf":
        assert all(p.psf == level for p in only)
    if factor == "glass":
        assert all(p.glass_type == level for p in only)


def test_pinned_reflection_family_is_positive_only_even_with_a_negative_share():
    rng = np.random.default_rng(5)
    ps_ = [ps.sample_params_extended(rng, negative_share=0.9, pin="mask=sheet") for _ in range(200)]
    assert all(not p.negative_kind and p.mask_type == "sheet" and p.scenario["reflection"] == "diffuse" for p in ps_)
    low = [ps.sample_params_extended(rng, negative_share=0.5, pin="lighting=lowlight") for _ in range(200)]
    assert all(p.scenario["lighting"] == "lowlight" and p.exposure < 1 for p in low) and any(p.negative_kind for p in low)


# ============================================================================================ source disjointness
def test_builtin_source_lists_are_disjoint_and_frozen(fake_data):
    assert not ps.CALIB_SOURCE_NAMES & ps.TEST_SOURCE_NAMES
    assert ps.TEST_SOURCE_NAMES == {f"kodim{i:02d}" for i in range(13, 25)} | {
        "coffee", "rocket", "grace_hopper", "motorcycle", "gravel", "camera"}
    assert len(ps.TEST_SOURCE_NAMES) == 18                                       # the 18 evaluation clusters
    assert ps.CALIB_SOURCE_NAMES == {f"kodim{i:02d}" for i in range(1, 13)} | {"astronaut", "chelsea", "brick", "grass"}
    kodak = fake_data / "external" / "kodak"
    test, calib = ps.ImageBank(kodak, "test", seed=2), ps.ImageBank(kodak, "calib", seed=1)
    names = test.source_names()
    assert set(names) <= ps.TEST_SOURCE_NAMES and set(calib.source_names()) <= ps.CALIB_SOURCE_NAMES
    assert [n for n in names if n != "grace_hopper"] == ["kodim13", "kodim14", "kodim15", "kodim16", "coffee",
                                                         "rocket", "motorcycle", "gravel", "camera"]
    assert not set(names) & set(calib.source_names())


def test_external_sources_are_calibration_only_and_disjoint_from_test(fake_data):
    kodak, ext = fake_data / "external" / "kodak", fake_data / "external" / "fakeset"
    ids = [f"fakeset_{s}" for s in ("100", "101", "102", "200", "201")]
    assert [n for n, _ in ps.list_external_sources([ext])] == ids                # <folder>_<stem>, non-images ignored
    plain = ps.ImageBank(kodak, "calib", seed=1)
    bank = ps.ImageBank(kodak, "calib", seed=1, external_dirs=[ext])
    assert [n for n, _ in bank.external] == ids
    assert [n for n, _ in bank.photos] == [n for n, _ in plain.photos]           # built-in sources unchanged
    assert set(bank.source_names()) == set(plain.source_names()) | set(ids)
    test = ps.ImageBank(kodak, "test", seed=2)
    assert not set(bank.source_names()) & set(test.source_names())
    assert not set(bank.source_names()) & ps.TEST_SOURCE_NAMES
    assert test.external == [] and set(test.source_names()) <= ps.TEST_SOURCE_NAMES
    with pytest.raises(ValueError, match="calibration-only"):
        ps.ImageBank(kodak, "test", seed=2, external_dirs=[ext])
    with pytest.raises(FileNotFoundError):
        ps.ImageBank(kodak, "calib", seed=1, external_dirs=[fake_data / "external" / "missing"])
    # every drawn sample carries a source id of the calibration side; external photos are actually used
    rng = np.random.default_rng(0)
    drawn = Counter()
    for _ in range(300):
        name, crop = bank.sample(SIZE, rng)
        assert crop.shape == (SIZE, SIZE, 3) and crop.dtype == np.float32
        other, _ = bank.sample(SIZE, rng, exclude=name)
        assert other != name or name in ps.PROCEDURAL_SOURCE_NAMES
        drawn.update([name, other])
    assert set(drawn) <= set(bank.source_names()) | ps.PROCEDURAL_SOURCE_NAMES
    assert set(ids) <= set(drawn) and not set(drawn) & ps.TEST_SOURCE_NAMES
    assert len(bank._external_cache) <= bank._EXTERNAL_CACHE
    few = ps.ImageBank(kodak, "calib", seed=1, external_dirs=[ext], external_max=2)
    assert [n for n, _ in few.external] == ["fakeset_100", "fakeset_201"]         # evenly spaced, deterministic


def test_external_ids_must_be_unique_and_must_not_shadow_builtin_sources(tmp_path):
    rng = np.random.default_rng(1)
    dup = tmp_path / "dupset"
    for sub in ("a", "b"):
        (dup / sub).mkdir(parents=True)
        cv2.imwrite(str(dup / sub / "same.png"), _fake_photo(rng))
    with pytest.raises(ValueError, match="not unique"):
        ps.list_external_sources([dup])
    clash = tmp_path / "grace"                                                   # id would be 'grace_hopper'
    clash.mkdir()
    cv2.imwrite(str(clash / "hopper.png"), _fake_photo(rng))
    with pytest.raises(ValueError, match="collide"):
        ps.ImageBank(None, "calib", external_dirs=[clash])


def test_downloaded_bsds500_if_present():
    """The real download (not required): 500 unique ids, none shadowing a test source."""
    d = ROOT / "data" / "external" / "bsds500"
    if not d.is_dir():
        pytest.skip("data/external/bsds500 is not downloaded")
    ext = ps.list_external_sources([d])
    names = [n for n, _ in ext]
    assert len(names) == len(set(names)) == 500 and all(n.startswith("bsds500_") for n in names)
    assert not set(names) & (ps.TEST_SOURCE_NAMES | ps.CALIB_SOURCE_NAMES)
    img = ps.read_image(ext[0][1])
    assert img.ndim == 3 and img.shape[2] == 3 and min(img.shape[:2]) >= 256


# ==================================================================================================== determinism
def test_extended_sampler_and_stream_are_deterministic(gen, fake_data):
    def draw(seed):
        rng = np.random.default_rng(seed)
        return [dataclasses.asdict(ps.sample_params_extended(rng, seed=i)) for i in range(50)]

    assert draw(3) == draw(3) and draw(3) != draw(4)
    kodak, ext = fake_data / "external" / "kodak", fake_data / "external" / "fakeset"

    def stream(seed, n):
        bank = ps.ImageBank(kodak, "calib", seed=1, external_dirs=[ext])
        recipe = gen.extended_recipe(seed)
        it = gen.iter_samples(bank, SIZE, seed, ext=recipe)
        return recipe, [next(it) for _ in range(n)]

    (rec_a, a), (rec_b, b), (_, c) = stream(111, 8), stream(111, 5), stream(112, 5)
    assert rec_a == rec_b and 0.25 <= rec_a["negative_share"] <= 0.35
    for (k1, s1, m1), (k2, s2, m2) in zip(a, b):                                  # same seed: same prefix
        assert k1 == k2 and m1 == m2 and all(np.array_equal(s1[key], s2[key]) for key in s1)
    assert any(not np.array_equal(x[1]["mixture"], y[1]["mixture"]) for x, y in zip(b, c))   # other seed differs
    for k, s, m in a:
        assert m["seed"] == 111 * gen.EXT_SEED_BLOCK + k and m["synthesis"] == "extended"
        assert m["source_id"] == m["transmission_source"] and set(ps.EXTENSION_FIELDS) <= set(m)
        assert m["clean"] == bool(m["negative_kind"]) == (m["reflection_source"] is None)


# ============================================================================================== generator options
def test_test_negatives_split_layout(gen, fake_data, tmp_path):
    out = tmp_path / "negatives"
    _run(gen, fake_data, out, "--splits", "test_negatives", "--n-test-negatives", "10")
    root = out / "synthetic" / "test_negatives"
    assert sorted(p.name for p in (out / "synthetic").iterdir()) == ["test_negatives"]
    assert sorted(p.name for p in root.iterdir()) == [f"{k:04d}" for k in range(10)]
    metas = _metas(out, "test_negatives")
    calib_side = set(ps.ImageBank(fake_data / "external" / "kodak", "calib").source_names())
    for k, (sid, m) in enumerate(metas.items()):
        assert {p.name for p in (root / sid).iterdir()} == LEGACY_FILES | {"degradation.png"}
        assert m["negative_kind"] == ps.HARD_NEGATIVE_KINDS[k % 5] == m["scenario"]["negative"]   # balanced cycle
        assert m["clean"] is True and m["reflection_source"] is None and m["severity_abs_mean"] == 0.0
        assert m["seed"] == 55 * 100000 + k and m["source_id"] == m["transmission_source"]
        assert m["transmission_source"] in ps.TEST_SOURCE_NAMES | ps.PROCEDURAL_SOURCE_NAMES     # test sources only
        assert m["transmission_source"] not in calib_side
    ds = ps.SyntheticReflectionDataset(root)
    assert len(ds) == 10
    for s in ds:
        assert s["mixture"].shape == (SIZE, SIZE, 3) and s["degradation"].shape == (SIZE, SIZE)
        assert not s["severity_abs"].any() and not s["severity_rel"].any() and not s["W"].any()
        assert not cv2.imread(str(root / s["id"] / "reflection.png"), cv2.IMREAD_UNCHANGED).any()
        if s["meta"]["noise_shot"] == 0:
            assert np.array_equal(s["mixture"], s["transmission"])
    man = json.loads((out / "manifest.json").read_text())
    assert man["splits"] == {"test_negatives": 10}
    assert man["synthesis"]["test_negatives"]["negative_cycle"] == list(ps.HARD_NEGATIVE_KINDS)
    assert man["synthesis"]["test_negatives"]["bank"] == "test"
    # deterministic, and a prefix of a longer run
    out2 = tmp_path / "negatives_again"
    _run(gen, fake_data, out2, "--splits", "test_negatives", "--n-test-negatives", "4")
    a, b = _snapshot(root), _snapshot(out2 / "synthetic" / "test_negatives")
    assert len(b) == 4 * 8 and all(a[k] == v for k, v in b.items())


def test_extended_calibration_split_with_holdout(gen, fake_data, tmp_path):
    out = tmp_path / "extended"
    _run(gen, fake_data, out, "--calib-mode", "extended", "--n-calib", "40", "--n-test", "2", "--n-clean", "1",
         "--n-rq4", "1", "--external-sources", str(fake_data / "external" / "fakeset"),
         "--holdout-family", "focus=sharp", "--n-heldout", "6", "--n-test-negatives", "5")
    man = json.loads((out / "manifest.json").read_text())
    assert man["splits"]["calib"] == 40 and man["splits"]["heldout/focus_sharp"] == 6
    assert man["splits"]["test_negatives"] == 5 and man["splits"]["test"] == 2
    rec = man["synthesis"]["calib"]
    assert rec["exclude"] == "focus=sharp" and rec["external_photos"] == 5 and rec["negative_share_range"] == [0.25, 0.35]
    assert 0.25 <= rec["negative_share"] <= 0.35 and rec["sharp_share"] == 0.28 and rec["independent_white_points"]
    calib = _metas(out, "calib")
    kinds = Counter(m["negative_kind"] for m in calib.values())
    n_neg = sum(v for k, v in kinds.items() if k)
    assert 4 <= n_neg <= 22                                                      # ≈ 30 % of 40 (binomial 4.5 sigma)
    assert not any(m["scenario"]["focus"] == "sharp" for m in calib.values())    # the held-out family is absent
    test_side = ps.TEST_SOURCE_NAMES
    sources = set()
    for sid, m in calib.items():
        assert m["seed"] == 111 * 100000 + int(sid) and m["clean"] == bool(m["negative_kind"])
        for key in ("transmission_source", "reflection_source"):
            if m[key] is not None:
                assert m[key] not in test_side
                sources.add(m[key])
        assert m["source_id"] == m["transmission_source"]
        files = {p.name for p in (out / "synthetic" / "calib" / sid).iterdir()}
        assert files == LEGACY_FILES | ({"degradation.png"} if m["negative_kind"] else set())
    assert any(s.startswith("fakeset_") for s in sources)                        # external photos carry their id
    assert len({tuple(m["white_t"]) for m in calib.values()}) == 40
    held = _metas(out, "heldout/focus_sharp")                                    # generated separately, test sources
    assert len(held) == 6
    for m in held.values():
        assert m["scenario"]["focus"] == "sharp" and not m["negative_kind"] and m["sigma_r_max"] <= 0.7
        assert {m["transmission_source"], m["reflection_source"]} <= ps.TEST_SOURCE_NAMES | ps.PROCEDURAL_SOURCE_NAMES
    for split in ("test", "clean"):                                              # test-side splits stay legacy
        assert all(not set(ps.EXTENSION_FIELDS) & set(m) for m in _metas(out, split).values())
    assert len(ps.SyntheticReflectionDataset(out / "synthetic" / "calib")) == 40

    # the legacy test split written next to an extended calib split is the one of a default run
    default = tmp_path / "default"
    _run(gen, fake_data, default, "--splits", "test", "--n-test", "2")
    assert _snapshot(default / "synthetic" / "test") == _snapshot(out / "synthetic" / "test")

    # --splits regenerates only what it names
    before = _snapshot(out / "synthetic")
    _run(gen, fake_data, out, "--splits", "test_negatives", "--n-test-negatives", "7")
    after = _snapshot(out / "synthetic")
    assert {k: v for k, v in after.items() if not k.startswith("test_negatives/")} == \
        {k: v for k, v in before.items() if not k.startswith("test_negatives/")}
    man2 = json.loads((out / "manifest.json").read_text())
    assert man2["splits"]["test_negatives"] == 7 and man2["splits"]["calib"] == 40
    assert man2["synthesis"]["calib"] == rec                                     # recipe of the untouched split kept


def test_generator_option_errors(gen, fake_data, tmp_path):
    for bad in (["--holdout-family", "focus=sharp"],                             # needs the extended calib recipe
                ["--holdout-family", "focus=blurry", "--calib-mode", "extended"],
                ["--splits", "calib,nonsense"], ["--splits", "test_negatives"], ["--splits", "heldout"],
                ["--external-sources", str(fake_data / "external" / "fakeset")],   # calibration-only, extended only
                ["--calib-mode", "extended", "--negative-share", "0.5", "0.2"],
                ["--calib-mode", "extended", "--negative-share", "0.1", "0.2", "0.3"]):
        with pytest.raises(SystemExit):
            _run(gen, fake_data, tmp_path / "errors", *bad)
    assert not (tmp_path / "errors").exists()


def test_out_root_calibration_is_not_installed_by_default(gen, fake_data, tmp_path, monkeypatch):
    """With --out-root the fitted calibration stays in the output folder unless --install-calibration is given."""
    from rsgar.features import FAMILY_NAMES

    class FakeCalibration:
        models = {"+".join(FAMILY_NAMES) + "|gate": {"names": ["a", "b"], "coef": [0.0, 1.0], "C": 0.03}}
        hgb = {}

        def to_json(self, path):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text("{}")

    seen = {}

    def fake_calibrate(imgs, targets, cfg, **kw):
        seen["n"], seen["groups"] = len(imgs), list(kw["groups"])
        return FakeCalibration(), None

    installs = []
    monkeypatch.setattr(gen, "calibrate", fake_calibrate)
    monkeypatch.setattr(gen, "install_calibration", lambda src, dst: installs.append((src, dst)) or [])
    monkeypatch.setattr(gen, "DEFAULT_CALIBRATION", tmp_path / "package" / "default_calibration.json")
    out = tmp_path / "with_calibration"
    args = ["--data", str(fake_data), "--out-root", str(out), "--size", str(SIZE), "--no-download",
            "--calib-mode", "extended", "--n-calib", "6", "--n-test", "1", "--n-clean", "0", "--n-rq4", "0",
            "--external-sources", str(fake_data / "external" / "fakeset")]
    gen.main(args)
    assert (out / "calibration" / "severity_calibration.json").exists() and installs == []
    assert seen["n"] == 6 and len(seen["groups"]) == 6                           # one source id per calib image
    assert not set(seen["groups"]) & ps.TEST_SOURCE_NAMES
    assert json.loads((out / "manifest.json").read_text())["calibration"]["n_sources"] == len(set(seen["groups"]))
    gen.main(args + ["--install-calibration"])
    assert len(installs) == 1 and installs[0][0] == out / "calibration" / "severity_calibration.json"
