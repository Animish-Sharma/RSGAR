"""scripts/register_capture.py on synthetic triplets with a known homography, shift and exposure gains."""

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from rsgar import real_data as RD
from rsgar.preprocessing import linear_to_srgb, srgb_to_linear, to_float
from rsgar.severity_target import pair_severity_target

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

TAU = 0.9            # transmittance of the simulated pane: I = TAU * T + R in linear light
E_T, E_R = 1.1, 1.25  # exposure factors of the raw transmission / reflection frames relative to the mixture
A_TRUE, B_TRUE = TAU / E_T, 1.0 / E_R   # the gains the fit has to recover


@pytest.fixture(scope="module")
def rc():
    spec = importlib.util.spec_from_file_location("register_capture", SCRIPTS / "register_capture.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["register_capture"] = mod
    spec.loader.exec_module(mod)
    return mod


def _homography(dx=3.2, dy=-2.4, deg=0.25, persp=2e-6, shape=(400, 600)):
    """Small rotation about the image centre, translation and a little perspective."""
    h, w = shape
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    cx, cy = (w - 1) / 2, (h - 1) / 2
    rot = np.array([[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy], [0, 0, 1.0]])
    g = np.array([[1, 0, dx], [0, 1, dy], [persp, -persp, 1.0]]) @ rot
    return g / g[2, 2]


def _place(img, g):
    """The frame in which a point ``x`` of ``img`` is seen at ``G x`` (cubic, reflected border)."""
    return np.clip(cv2.warpPerspective(img, g, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_REFLECT), 0, 1)


def _save(path, srgb, rng=None, noise=0.004):
    if rng is not None:
        srgb = srgb + rng.normal(0, noise, srgb.shape).astype(np.float32)
    arr = np.round(np.clip(srgb, 0, 1) * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def _layers():
    """True layers in linear light, in the mixture frame: transmission (as seen without glass) and reflection."""
    from skimage import data
    t = srgb_to_linear(to_float(data.coffee()))                                    # 400 x 600
    r = to_float(data.rocket())[:400, :600]
    r = 0.5 * srgb_to_linear(cv2.GaussianBlur(r, (0, 0), 1.0))
    return t.astype(np.float32), r.astype(np.float32)


def make_scene(raw_root, name, g_t=None, g_r=None, repeat="good", seed=0, drop=(), ext=".png"):
    """Write one raw scene folder; returns the ground truth (layers in the mixture frame, warps)."""
    rng = np.random.default_rng(seed)
    t, r = _layers()
    g_t = _homography() if g_t is None else g_t
    g_r = np.array([[1, 0, 1.6], [0, 1, 0.9], [0, 0, 1.0]]) if g_r is None else g_r
    i = np.clip(TAU * t + r, 0, 1)
    d = Path(raw_root) / name
    raw_t = _place(linear_to_srgb(np.clip(E_T * t, 0, 1)), g_t)
    frames = {"mixture": linear_to_srgb(i), "transmission": raw_t,
              "reflection": _place(linear_to_srgb(np.clip(E_R * r, 0, 1)), g_r)}
    for k, img in frames.items():
        if k not in drop:
            _save(d / f"{k}{ext}", img, rng)
    if repeat == "good":
        _save(d / f"repeat{ext}", raw_t, rng)
    elif repeat == "shifted":
        _save(d / f"repeat{ext}", _place(raw_t, np.array([[1, 0, 2.0], [0, 1, 1.0], [0, 0, 1.0]])), rng)
    elif repeat == "darker":
        _save(d / f"repeat{ext}", linear_to_srgb(0.9 * srgb_to_linear(raw_t)), rng)
    return {"t": t, "r": r, "i": i, "g_t": g_t, "g_r": g_r}


def _psnr(a, b):
    return float(10 * np.log10(1.0 / max(float(np.mean((a.astype(np.float64) - b) ** 2)), 1e-12)))


@pytest.fixture(scope="module")
def registered(rc, tmp_path_factory):
    """One scene registered through ``run`` at native resolution (ECC path, default options)."""
    base = tmp_path_factory.mktemp("capture")
    truth = make_scene(base / "raw", "desk__a")
    summary = rc.run(base / "raw", base / "real", "captured", max_side=None)
    meta = json.loads((base / "real" / "captured" / "meta" / "desk__a.json").read_text())
    return {"base": base, "truth": truth, "summary": summary, "meta": meta}


# --------------------------------------------------------------------------
# the main path: alignment, gains, crop, loader, severity, record
# --------------------------------------------------------------------------
def test_recovers_the_known_homography_and_shift(rc, registered):
    meta, truth = registered["meta"], registered["truth"]
    shape = tuple(meta["working_shape"])
    assert shape == (400, 600) == tuple(meta["native_shape"])
    at = meta["alignment"]["transmission"]
    assert at["status"] == "ok" and at["method"] == "ecc" and at["motion"] == "homography"
    err_t = rc.corner_shift(np.array(at["homography"]), shape, ref=truth["g_t"])
    assert err_t["max"] < 0.3, err_t                                    # sub-pixel at every corner
    assert rc.corner_shift(truth["g_t"], shape)["max"] > 3.0            # ... of a shift of several pixels
    assert at["zncc_after"] > at["zncc_before"] + 0.05
    ar = meta["alignment"]["reflection"]
    assert ar["status"] == "ok" and ar["motion"] == "translation"
    err_r = rc.corner_shift(np.array(ar["homography"]), shape, ref=truth["g_r"])
    assert err_r["max"] < 0.5, err_r
    assert ar["zncc_after"] > ar["zncc_before"]


def test_recovers_the_exposure_gains(registered):
    g = registered["meta"]["gains"]
    assert g["transmission"] == pytest.approx(A_TRUE, rel=0.02)
    assert g["reflection"] == pytest.approx(B_TRUE, rel=0.03)
    assert g["applied"] is True and g["per_channel"] is False and g["reflection_weak"] is False
    res = registered["meta"]["residuals"]
    assert res["after_registration"]["mean_abs_levels"] < 3.0       # the noise of three 8-bit frames remains
    assert res["after_registration"]["mean_abs_levels"] < 0.25 * res["before_registration"]["mean_abs_levels"]


def test_output_is_the_loader_layout_and_matches_the_true_layers(rc, registered):
    base, truth, meta = registered["base"], registered["truth"], registered["meta"]
    out = base / "real" / "captured"
    assert sorted(p.name for p in out.iterdir()) == ["meta", "mixture", "reflection", "registration_summary.json",
                                                     "severity", "transmission"]
    assert RD.discover(base / "real") == [("captured", "captured", "", out)]
    assert RD.count_files(base / "real") == {"captured": {"mixture": 1, "transmission": 1, "reflection": 1,
                                                          "pairs": 1, "triplets": 1}}
    (entry,) = RD.list_pairs(base / "real", subsets=["captured"])
    assert entry.name == "desk__a" and entry.scene == "desk" and entry.reflection_path is not None
    rec = RD.load_pair(entry)
    assert rec.subset == "captured" and rec.reflection is not None and not rec.reflection_dropped
    assert rec.mixture.shape == rec.transmission.shape == rec.reflection.shape
    assert list(rec.mixture.shape[:2]) == meta["output_shape"]
    c = meta["crop"]
    sl = (slice(c["y0"], c["y1"]), slice(c["x0"], c["x1"]))
    assert (c["y1"] - c["y0"], c["x1"] - c["x0"]) == tuple(meta["output_shape"])
    assert 380 <= meta["output_shape"][0] <= 400 and 580 <= meta["output_shape"][1] <= 600   # a few px lost
    # the written layers are the true ones of the mixture frame: I, TAU * T and R (I = T + R in linear light)
    assert _psnr(rec.mixture, linear_to_srgb(truth["i"])[sl]) > 40
    assert _psnr(rec.transmission, linear_to_srgb(TAU * truth["t"])[sl]) > 36
    assert _psnr(rec.reflection, linear_to_srgb(truth["r"])[sl]) > 34
    model = linear_to_srgb(np.clip(srgb_to_linear(rec.transmission) + srgb_to_linear(rec.reflection), 0, 1))
    assert np.mean(np.abs(model - rec.mixture)) * 255 < 3.0
    # without registration the transmission would be far off
    raw_t = RD.read_rgb(base / "raw" / "desk__a" / "transmission.png")
    assert _psnr(raw_t[sl], linear_to_srgb(TAU * truth["t"])[sl]) < 30


def test_severity_map_belongs_to_the_written_pair(registered):
    base, meta = registered["base"], registered["meta"]
    out = base / "real" / "captured"
    sev = cv2.imread(str(out / "severity" / "desk__a.png"), cv2.IMREAD_UNCHANGED)
    assert sev.dtype == np.uint16 and sev.ndim == 2 and list(sev.shape) == meta["output_shape"]
    rec = RD.load_pair(RD.list_pairs(base / "real", subsets=["captured"])[0])
    want = pair_severity_target(rec.mixture, rec.transmission)
    assert np.abs(sev.astype(np.float64) / 65535.0 - want).max() < 1e-4
    assert meta["severity"]["mean"] == pytest.approx(float(want.mean()), abs=1e-4)
    assert 0.05 < want.mean() < 0.9 and meta["severity"]["params"] == "defaults"
    # ... and it sees the reflection: it correlates with the written reflection layer
    mag = cv2.GaussianBlur(np.sqrt((rec.reflection ** 2).mean(axis=2)), (0, 0), 4.0)
    assert np.corrcoef(want.ravel(), mag.ravel())[0, 1] > 0.5


def test_per_scene_record_and_summary(registered):
    meta, summary = registered["meta"], registered["summary"]
    assert {"scene", "inputs", "native_shape", "working_shape", "output_shape", "crop", "alignment", "gains",
            "residuals", "repeat_check", "severity", "warnings", "status"} <= set(meta)
    assert meta["scene"] == "desk__a" and meta["status"] == "ok" and meta["warnings"] == []
    assert meta["inputs"] == {"mixture": "mixture.png", "reflection": "reflection.png", "repeat": "repeat.png",
                              "transmission": "transmission.png"}
    for layer in ("transmission", "reflection"):
        a = meta["alignment"][layer]
        assert np.array(a["homography"]).shape == (3, 3) and {"mean", "max"} == set(a["corner_shift_px"])
        assert a["candidates"] and "zncc_after" in a
    chk = meta["repeat_check"]
    assert chk["status"] == "passed" and chk["passed"] and chk["compared_with"] == "transmission"
    assert chk["shift_px"] < 0.1 and chk["gain"] == pytest.approx(1.0, abs=0.01) and chk["mean_abs_diff_levels"] < 2
    assert summary["counts"] == {"ok": 1} and summary["subset"] == "captured"
    (line,) = summary["scenes"]
    assert line["status"] == "ok" and line["repeat_check"] == "passed"
    assert line["residual_levels_after"] < line["residual_levels_before"]
    disk = json.loads((registered["base"] / "real" / "captured" / "registration_summary.json").read_text())
    assert disk["counts"] == {"ok": 1}


def test_existing_scene_is_skipped_unless_overwrite(rc, registered):
    base = registered["base"]
    f = base / "real" / "captured" / "transmission" / "desk__a.png"
    before = f.read_bytes()
    again = rc.run(base / "raw", base / "real", "captured", max_side=None)
    assert again["counts"] == {"skipped": 1} and f.read_bytes() == before
    redo = rc.run(base / "raw", base / "real", "captured", max_side=None, overwrite=True)
    assert redo["counts"] == {"ok": 1} and f.read_bytes() == before            # deterministic


# --------------------------------------------------------------------------
# options: working size, feature alignment, fallback, gains
# --------------------------------------------------------------------------
def test_max_side_registers_at_the_working_size_and_warps_at_native(rc, tmp_path):
    truth = make_scene(tmp_path / "raw", "s1", seed=3)
    res = rc.register_scene(tmp_path / "raw" / "s1", max_side=300)
    meta = res["meta"]
    assert meta["native_shape"] == [400, 600] and meta["working_shape"] == [200, 300]
    assert res["mixture"].shape[0] <= 200 and res["mixture"].shape[1] <= 300
    assert res["mixture"].shape == res["transmission"].shape == res["reflection"].shape
    assert res["severity"].shape == res["mixture"].shape[:2]
    a = rc.scale_matrix((400, 600), (200, 300))
    g_work = a @ truth["g_t"] @ np.linalg.inv(a)                         # the true warp in working coordinates
    err = rc.corner_shift(np.array(meta["alignment"]["transmission"]["homography"]), (200, 300), ref=g_work)
    assert err["max"] < 0.3, err
    assert meta["gains"]["transmission"] == pytest.approx(A_TRUE, rel=0.02)
    assert meta["gains"]["reflection"] == pytest.approx(B_TRUE, rel=0.03)
    c = meta["crop"]
    sl = (slice(c["y0"], c["y1"]), slice(c["x0"], c["x1"]))
    want = linear_to_srgb(cv2.resize(TAU * truth["t"], (300, 200), interpolation=cv2.INTER_AREA))[sl]
    assert _psnr(res["transmission"], want) > 38


@pytest.mark.parametrize("motion,g_t", [("homography", None), ("translation", np.array([[1, 0, -4.3], [0, 1, 2.6], [0, 0, 1.0]]))])
def test_feature_alignment_option(rc, tmp_path, motion, g_t):
    truth = make_scene(tmp_path / "raw", "s1", g_t=g_t, seed=4)
    res = rc.register_scene(tmp_path / "raw" / "s1", method="features", motion=motion, max_side=None)
    at = res["meta"]["alignment"]["transmission"]
    assert at["method"] == "features" and at["inliers"] >= 12
    err = rc.corner_shift(np.array(at["homography"]), (400, 600), ref=truth["g_t"])
    assert err["max"] < 1.0, err
    assert res["meta"]["gains"]["transmission"] == pytest.approx(A_TRUE, rel=0.03)


def test_auto_falls_back_to_features_when_ecc_fails(rc, tmp_path, monkeypatch):
    truth = make_scene(tmp_path / "raw", "s1", seed=5)

    def boom(*a, **k):
        raise cv2.error("ECC did not converge")
    monkeypatch.setattr(rc, "ecc_align", boom)
    res = rc.register_scene(tmp_path / "raw" / "s1", max_side=None, align_reflection=False)
    at = res["meta"]["alignment"]["transmission"]
    assert at["method"] == "features" and at["status"] == "ok"
    assert [c.get("method") for c in at["candidates"]] == ["ecc", "features"] and "error" in at["candidates"][0]
    assert rc.corner_shift(np.array(at["homography"]), (400, 600), ref=truth["g_t"])["max"] < 1.0
    assert res["meta"]["alignment"]["reflection"]["status"] == "identity"
    # method="ecc" has no fallback: the scene fails
    with pytest.raises(rc.CaptureError, match="could not be aligned"):
        rc.register_scene(tmp_path / "raw" / "s1", method="ecc", max_side=None)


def test_ecc_align_and_motion_models(rc):
    from skimage import data
    img = to_float(data.coffee())[..., 1]
    for motion, g in (("translation", np.array([[1, 0, 5.5], [0, 1, -3.25], [0, 0, 1.0]])),
                      ("euclidean", _homography(2.0, 1.0, 0.6, 0.0)),
                      ("affine", _homography(-2.0, 3.0, -0.4, 0.0)),
                      ("homography", _homography(4.0, -1.0, 0.3, 4e-6))):
        moving = 0.7 * _place(img, g) + 0.1                              # gain and offset: ECC is invariant
        h, info = rc.ecc_align(img, moving, motion)
        assert rc.corner_shift(h, img.shape, ref=g)["max"] < 0.15, motion
        assert info["ecc_cc"] > 0.99 and info["level_models"][-1] == motion and info["level_models"][0] == "translation"
    with pytest.raises(ValueError):
        rc.ecc_align(img, img, "projective")
    h, info = rc.align(img, img)                                          # already aligned: identity, accepted
    assert info["status"] == "ok" and rc.corner_shift(h, img.shape)["max"] < 0.05
    flat = np.full_like(img, 0.5)
    h, info = rc.align(img, flat)                                         # nothing to align to
    assert info["status"] == "identity" and np.array_equal(h, np.eye(3))
    # a "registration" that moves the image by a quarter of its width is not admissible
    far = _place(img, np.array([[1, 0, 150.0], [0, 1, 0], [0, 0, 1.0]]))
    assert rc.align(img, far, method="features")[1]["status"] == "identity"


def test_fit_gains_is_robust_and_handles_weak_reflection(rc):
    rng = np.random.default_rng(0)
    t = rng.uniform(0.02, 0.8, (64, 64, 3)).astype(np.float32)
    r = (rng.uniform(0, 0.25, (64, 64, 3)) * (rng.uniform(0, 1, (64, 64, 1)) > 0.3)).astype(np.float32)
    y = 0.8 * t + 1.2 * r + rng.normal(0, 0.002, t.shape).astype(np.float32)
    out = y.copy()
    bad = rng.uniform(0, 1, y.shape[:2]) < 0.10                           # 10 % gross outliers
    out[bad] += rng.uniform(0.1, 0.3, (int(bad.sum()), 3)).astype(np.float32)
    g = rc.fit_gains(np.clip(out, 0, 1), t, r)
    assert g["transmission"] == pytest.approx(0.8, rel=0.01) and g["reflection"] == pytest.approx(1.2, rel=0.02)
    plain = np.linalg.lstsq(np.stack([t.ravel(), r.ravel()], 1), np.clip(out, 0, 1).ravel(), rcond=None)[0]
    assert abs(plain[0] - 0.8) > abs(g["transmission"] - 0.8)             # ordinary least squares is worse
    # per-channel gains (tinted glass)
    tint = np.array([0.9, 0.8, 0.6], np.float32)
    gc = rc.fit_gains(tint * t + r, t, r, per_channel=True)
    assert gc["per_channel"] and np.allclose(gc["transmission"], tint, rtol=0.01)
    assert np.allclose(gc["reflection"], 1.0, rtol=0.02)
    # a black reflection frame cannot determine b: fixed at 1
    gw = rc.fit_gains(0.85 * t, t, np.zeros_like(t))
    assert gw["reflection_weak"] and gw["reflection"] == 1.0 and gw["transmission"] == pytest.approx(0.85, rel=1e-3)
    assert rc.fit_gains(0.85 * t, t, None)["transmission"] == pytest.approx(0.85, rel=1e-3)
    # saturated pixels and the invalid area are left out
    sat = t.copy()
    sat[:32] = 1.0
    valid = np.ones((64, 64), bool)
    valid[:, :8] = False
    gs = rc.fit_gains(np.clip(0.9 * sat + r, 0, 1), sat, r, valid=valid)
    assert gs["n_pixels"] <= 32 * 56 and gs["transmission"] == pytest.approx(0.9, rel=0.01)
    with pytest.raises(rc.CaptureError):
        rc.fit_gains(np.ones_like(t), np.ones_like(t), r)                 # everything saturated


def test_no_gain_writes_the_layers_as_shot(rc, tmp_path):
    truth = make_scene(tmp_path / "raw", "s1", seed=6)
    res = rc.register_scene(tmp_path / "raw" / "s1", max_side=None, normalise_gain=False)
    assert res["meta"]["gains"]["applied"] is False
    assert res["meta"]["gains"]["transmission"] == pytest.approx(A_TRUE, rel=0.02)       # still estimated
    c = res["meta"]["crop"]
    sl = (slice(c["y0"], c["y1"]), slice(c["x0"], c["x1"]))
    assert _psnr(res["transmission"], linear_to_srgb(np.clip(E_T * truth["t"], 0, 1))[sl]) > 33


def test_common_valid_crop(rc):
    v = np.ones((40, 60), bool)
    assert rc.common_valid_crop(v) == (0, 40, 0, 60) and rc.common_valid_crop(v, 3) == (3, 37, 3, 57)
    v[:4] = False
    v[:, -5:] = False
    assert rc.common_valid_crop(v) == (4, 40, 0, 55)
    yy, xx = np.mgrid[:80, :120]
    tilted = (yy > 0.05 * xx + 3) & (xx > 2 + 0.03 * yy) & (yy < 76 + 0.02 * xx) & (xx < 117 - 0.04 * yy)
    y0, y1, x0, x1 = rc.common_valid_crop(tilted)
    assert tilted[y0:y1, x0:x1].all() and (y1 - y0) * (x1 - x0) > 0.75 * tilted.sum()
    with pytest.raises(rc.CaptureError):
        rc.common_valid_crop(np.zeros((40, 60), bool))


# --------------------------------------------------------------------------
# repeat-frame check
# --------------------------------------------------------------------------
def test_repeat_check_thresholds(rc):
    from skimage import data
    rng = np.random.default_rng(0)
    first = srgb_to_linear(to_float(data.coffee()))
    noisy = lambda x: np.clip(x + rng.normal(0, 0.002, x.shape), 0, 1).astype(np.float32)   # noqa: E731
    ok = rc.repeat_check(first, noisy(first))
    assert ok["passed"] and ok["status"] == "passed" and ok["shift_px"] < 0.05 and ok["reasons"] == []
    assert ok["thresholds"] == {"max_shift_px": 0.5, "max_gain_deviation": 0.03, "max_diff_levels": 2.0}
    moved = rc.repeat_check(first, noisy(_place(first, np.array([[1, 0, 1.5], [0, 1, -0.5], [0, 0, 1.0]]))))
    assert not moved["passed"] and moved["shift_px"] == pytest.approx(np.hypot(1.5, 0.5), abs=0.1)
    assert any("shift" in r for r in moved["reasons"])
    dim = rc.repeat_check(first, noisy(0.92 * first))
    assert not dim["passed"] and dim["gain"] == pytest.approx(0.92, abs=0.01) and dim["shift_px"] < 0.1
    assert any("level ratio" in r for r in dim["reasons"])
    changed = first.copy()
    changed[100:300, 150:450] = 0.5                                       # something entered the scene
    obj = rc.repeat_check(first, changed)
    assert not obj["passed"] and any("difference" in r for r in obj["reasons"])
    assert rc.repeat_check(first, noisy(0.92 * first), max_gain=0.1, max_diff=10)["passed"]   # thresholds are options
    assert not rc.repeat_check(first, first[:-2])["passed"]


def test_failed_repeat_rejects_the_scene_unless_kept(rc, tmp_path):
    make_scene(tmp_path / "raw", "good", seed=1)
    make_scene(tmp_path / "raw", "moved", repeat="shifted", seed=2)
    make_scene(tmp_path / "raw", "norepeat", repeat=None, seed=3)
    summary = rc.run(tmp_path / "raw", tmp_path / "real", "captured", max_side=300, workers=2)
    status = {ln["scene"]: ln["status"] for ln in summary["scenes"]}
    assert status == {"good": "ok", "moved": "rejected", "norepeat": "ok"}
    out = tmp_path / "real" / "captured"
    assert sorted(p.stem for p in (out / "mixture").iterdir()) == ["good", "norepeat"]
    assert not (out / "meta" / "moved.json").exists()
    assert "repeat-frame check" in next(ln["reason"] for ln in summary["scenes"] if ln["scene"] == "moved")
    assert json.loads((out / "meta" / "norepeat.json").read_text())["repeat_check"]["status"] == "missing"
    # --keep-failed writes it, marked; --require-repeat rejects the scene without a repeat frame
    kept = rc.run(tmp_path / "raw", tmp_path / "real", "kept", max_side=300, keep_failed=True, require_repeat=True)
    status = {ln["scene"]: ln["status"] for ln in kept["scenes"]}
    assert status == {"good": "ok", "moved": "kept_failed_repeat", "norepeat": "kept_failed_repeat"}
    meta = json.loads((tmp_path / "real" / "kept" / "meta" / "moved.json").read_text())
    assert meta["repeat_check"]["passed"] is False and "failed" in meta["status"]
    strict = rc.run(tmp_path / "raw", tmp_path / "real", "strict", max_side=300, require_repeat=True)
    assert {ln["scene"]: ln["status"] for ln in strict["scenes"]}["norepeat"] == "rejected"


# --------------------------------------------------------------------------
# safety and errors
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["sir2", "SIR2", "sir2_objects", "Sir2-extra", "real20", "Real20b", "nature",
                                  "NATURE_2", "a/b", "../captured", "..", ".", "", "_hidden", ".x", "sir2/objects",
                                  "cap tured", "captured/"])
def test_reserved_and_malformed_subset_names_are_refused(rc, tmp_path, name):
    with pytest.raises(ValueError):
        rc.validate_subset(name, tmp_path)
    with pytest.raises(ValueError):
        rc.run(tmp_path / "raw", tmp_path, name)


def test_never_writes_into_the_public_sets(rc, tmp_path):
    make_scene(tmp_path / "raw", "s1", seed=7)
    real = tmp_path / "real"
    for sub in ("sir2/objects/mixture", "real20/mixture", "nature/mixture"):
        (real / sub).mkdir(parents=True)
        (real / sub / "keep.txt").write_text("public data")
    snapshot = sorted(str(p.relative_to(real)) for p in real.rglob("*"))
    for name in ("sir2", "real20", "nature", "sir2_objects"):
        assert rc.main([str(tmp_path / "raw"), "--out-root", str(real), "--subset", name]) == 2
    assert sorted(str(p.relative_to(real)) for p in real.rglob("*")) == snapshot
    # a symbolic link named like a new subset cannot redirect the output into a public set either
    (real / "mine").symlink_to(real / "sir2" / "objects", target_is_directory=True)
    with pytest.raises(ValueError, match="not the folder"):
        rc.validate_subset("mine", real)
    (real / "mine").unlink()
    assert rc.validate_subset("captured", real) == real / "captured"
    assert rc.validate_subset("my-set_2", real) == real / "my-set_2"
    # the default CLI path writes the new subset next to them and leaves them alone
    assert rc.main([str(tmp_path / "raw"), "--out-root", str(real), "--max-side", "300"]) == 0
    assert (real / "captured" / "mixture" / "s1.png").exists()
    after = sorted(str(p.relative_to(real)) for p in real.rglob("*") if "captured" not in p.parts)
    assert after == snapshot
    subsets = [s[0] for s in RD.discover(real)]
    assert "captured" in subsets and len(RD.list_pairs(real, subsets=["captured"])) == 1


def test_missing_frames_size_mismatch_and_empty_root(rc, tmp_path, capsys):
    make_scene(tmp_path / "raw", "nomix", drop=("mixture",), seed=8)
    make_scene(tmp_path / "raw", "fine", seed=9, ext=".jpg" if False else ".png")
    d = tmp_path / "raw" / "odd"
    make_scene(tmp_path / "raw", "odd", seed=10)
    small = RD.read_rgb(d / "reflection.png")[:300, :500]
    _save(d / "reflection.png", small)
    (tmp_path / "raw" / "_notes").mkdir()
    (tmp_path / "raw" / "empty").mkdir()
    assert [p.name for p in rc.list_scenes(tmp_path / "raw")] == ["fine", "nomix", "odd"]
    code = rc.main([str(tmp_path / "raw"), "--out-root", str(tmp_path / "real"), "--max-side", "300"])
    assert code == 1                                                    # some scenes failed
    summary = json.loads((tmp_path / "real" / "captured" / "registration_summary.json").read_text())
    by = {ln["scene"]: ln for ln in summary["scenes"]}
    assert by["fine"]["status"] == "ok" and by["nomix"]["status"] == "failed" and by["odd"]["status"] == "failed"
    assert "missing frame" in by["nomix"]["reason"] and "sizes differ" in by["odd"]["reason"]
    assert [p.stem for p in (tmp_path / "real" / "captured" / "mixture").iterdir()] == ["fine"]
    assert rc.main([str(tmp_path / "void"), "--out-root", str(tmp_path / "real")]) == 2
    (tmp_path / "blank").mkdir()
    assert rc.main([str(tmp_path / "blank"), "--out-root", str(tmp_path / "real2")]) == 1
    assert not (tmp_path / "real2").exists()
    with pytest.raises(ValueError):
        rc.list_scenes(tmp_path / "raw", only=["nope"])
    assert rc.find_frames(tmp_path / "raw" / "fine").keys() == {"mixture", "transmission", "reflection", "repeat"}


def test_frame_names_are_case_insensitive_and_linear_input(rc, tmp_path):
    truth = make_scene(tmp_path / "raw", "s1", seed=11)
    d = tmp_path / "raw" / "s1"
    (d / "mixture.png").rename(d / "Mixture.PNG")
    (d / "notes.txt").write_text("ISO 100, 1/60 s, f/4")
    assert set(rc.find_frames(d)) == {"mixture", "transmission", "reflection", "repeat"}
    # linear 16-bit files (a developed RAW): same result as the sRGB files
    lin = tmp_path / "raw_lin" / "s1"
    lin.mkdir(parents=True)
    for k in ("mixture", "transmission", "reflection", "repeat"):
        img = srgb_to_linear(RD.read_rgb(rc.find_frames(d)[k]))
        arr = np.round(np.clip(img, 0, 1) * 65535).astype(np.uint16)
        assert cv2.imwrite(str(lin / f"{k}.tif"), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    a = rc.register_scene(d, max_side=300)
    b = rc.register_scene(lin, max_side=300, input_linear=True)
    assert b["meta"]["input_linear"] is True and a["mixture"].shape == b["mixture"].shape
    assert np.abs(a["transmission"] - b["transmission"]).mean() * 255 < 1.0
    assert b["meta"]["gains"]["transmission"] == pytest.approx(A_TRUE, rel=0.02)
