"""rsgar.deep_fusion (closed form, fits, application, variants) and scripts/fit_deep_fusion.py end to end on a tiny
fabricated data set (no GPU outputs needed)."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from rsgar import deep_fusion as F

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _triplet(h=24, w=20, seed=0, levels=256):
    """Random input, target, network output and an 8-bit-like severity map (values k / (levels - 1))."""
    rng = np.random.default_rng(seed)
    I = rng.random((h, w, 3))
    T = np.clip(I + 0.15 * rng.standard_normal(I.shape), 0, 1)
    D = np.clip(I + 0.8 * (T - I) + 0.08 * rng.standard_normal(I.shape), 0, 1)
    S = rng.integers(0, levels, (h, w)) / (levels - 1)
    return I, T, D, S


# ======================================================================================================================
# Closed form
# ======================================================================================================================
def test_constant_closed_form_equals_brute_force_least_squares():
    I, T, D, S = _triplet(seed=1)
    st = F.FusionStats.from_images(I, D, T, S)
    d, e = (D - I).ravel(), (T - I).ravel()
    g_ls = float(np.linalg.lstsq(d[:, None], e, rcond=None)[0][0])          # min_g ||g d - e||^2
    assert st.constant() == pytest.approx(g_ls, rel=1e-10)
    assert F.fit_constant(st).w == pytest.approx(np.clip(g_ls, 0, 1), rel=1e-10)
    # the binned error of any constant equals the pixel-level error
    for g in (0.0, 0.3, g_ls, 1.0):
        assert st.sse(g) == pytest.approx(float(np.sum((g * d - e) ** 2)), rel=1e-9)
    # a dense scan confirms the clipped constant is the constrained minimiser
    scan = np.linspace(0, 1, 2001)
    best = scan[np.argmin([st.sse(g) for g in scan])]
    assert abs(best - F.fit_constant(st).w) < 1e-3


def test_stats_add_up_over_images_and_stack():
    sts = [F.FusionStats.from_images(*(lambda I, T, D, S: (I, D, T, S))(*_triplet(seed=s))) for s in range(4)]
    tot = F.FusionStats.sum(sts)
    stack = F.FusionStatsStack(sts)
    np.testing.assert_allclose(stack.total().A, tot.A)
    np.testing.assert_allclose(stack.total([0, 2]).B, sts[0].B + sts[2].B)
    np.testing.assert_allclose(stack.weighted_total(np.array([2, 0, 1, 0])).C, 2 * sts[0].C + sts[2].C)
    assert stack.per_image_constants().shape == (4,)
    assert F.FusionStats.from_json(json.loads(json.dumps(tot.to_json()))).sse(0.4) == pytest.approx(tot.sse(0.4))


def test_isotonic_from_bins_equals_pixel_level_weighted_isotonic():
    from sklearn.isotonic import IsotonicRegression
    n_bins = 16
    I, T, D, S = _triplet(h=40, w=40, seed=2, levels=n_bins)          # S only takes bin-centre values
    st = F.FusionStats.from_images(I, D, T, S, n_bins=n_bins)
    g = F.fit_isotonic(st)
    dd, ed, _ = F.pixel_terms(D - I, T - I)
    ok = dd > 0
    ir = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    ir.fit(S[ok], ed[ok] / dd[ok], sample_weight=dd[ok])
    c = F.bin_centres(n_bins)
    np.testing.assert_allclose(g(c), ir.predict(c), atol=1e-10)
    np.testing.assert_allclose(g(S), ir.predict(S.ravel()).reshape(S.shape), atol=1e-10)
    # and it minimises the exact binned loss among monotone curves: no worse than the constant or random monotone g
    gb = g(c)
    for seed in range(5):
        alt = np.sort(np.random.default_rng(seed).random(n_bins))
        assert st.sse(gb) <= st.sse(alt) + 1e-9
    assert st.sse(gb) <= st.sse(F.fit_constant(st).w) + 1e-9


def test_bounded_isotonic_clips_after_fitting():
    # targets 3 and -1 with equal weights: optimum within [0,1] is (1, 1), not (0.5, 0.5)
    st = F.FusionStats.zeros(2)
    st.A[:] = 1.0
    st.B[:] = [3.0, -1.0]
    st.N[:] = 1.0
    g = F.fit_isotonic(st)
    np.testing.assert_allclose(g(F.bin_centres(2)), [1.0, 1.0])


def _decreasing_signal(seed=3):
    """Data whose optimal weight rises with S (the network is right where S is high)."""
    rng = np.random.default_rng(seed)
    h, w = 48, 48
    I = rng.random((h, w, 3)) * 0.6
    S = np.round(np.tile(np.linspace(0, 1, w), (h, 1)) * 255) / 255
    R = 0.3 * S[..., None] * rng.random((h, w, 3))
    T = np.clip(I - R, 0, 1)
    D = np.clip(T + 0.04 * rng.standard_normal(I.shape) + 0.05 * (1 - S[..., None]), 0, 1)
    return I, T, D, S


@pytest.mark.parametrize("fitter", ["isotonic", "isotonic_asym", "logistic", "logistic_asym", "constant"])
def test_fitted_curves_are_monotone_in_unit_interval(fitter):
    I, T, D, S = _decreasing_signal()
    st = F.FusionStats.from_images(I, D, T, S)
    g = F.fit_curve(fitter, st)
    x = np.linspace(-0.2, 1.2, 501)
    y = g(x)
    assert np.all(y >= 0) and np.all(y <= 1)
    assert np.all(np.diff(y) >= -1e-12)
    if fitter.startswith("isotonic"):
        assert y[-1] > y[0] + 0.2                  # it does follow the signal


def test_asymmetric_fit_pulls_low_severity_towards_zero():
    I, T, D, S = _decreasing_signal(seed=4)
    st = F.FusionStats.from_images(I, D, T, S)
    plain, asym = F.fit_isotonic(st), F.fit_isotonic(st, asym_lambda=3.0, asym_tau=0.3)
    c = F.bin_centres(256)
    assert np.all(asym(c) <= plain(c) + 1e-12)
    assert asym(np.array([0.0]))[0] < plain(np.array([0.0]))[0] or plain(np.array([0.0]))[0] == 0.0
    np.testing.assert_allclose(asym(c[c > 0.6]), plain(c[c > 0.6]), atol=0.05)
    lp, la = F.fit_logistic(st), F.fit_logistic(st, asym_lambda=3.0, asym_tau=0.3)
    assert la(np.array([0.0]))[0] <= lp(np.array([0.0]))[0] + 1e-6


def test_logistic_reaches_the_quadratic_loss_minimum_of_its_family():
    I, T, D, S = _decreasing_signal(seed=5)
    st = F.FusionStats.from_images(I, D, T, S)
    lg = F.fit_logistic(st)
    c = F.bin_centres(256)
    base = st.sse(lg(c))
    for a, b in ((lg.a + 0.3, lg.b), (lg.a, lg.b + 1.0), (lg.a - 0.3, max(lg.b - 1.0, 0.0))):
        assert base <= st.sse(F.LogisticG(a, b)(c)) + 1e-9


def test_isotonic_2d_is_monotone_and_beats_constant():
    rng = np.random.default_rng(6)
    h, w = 64, 64
    I = rng.random((h, w, 3)) * 0.6
    S1 = np.round(rng.random((h, w)) * 255) / 255
    S2 = np.round(rng.random((h, w)) * 255) / 255
    R = 0.3 * (S1 * S2)[..., None] * rng.random((h, w, 3))
    T = np.clip(I - R, 0, 1)
    D = np.clip(T + 0.03 * rng.standard_normal(I.shape), 0, 1)
    st = F.FusionStats.from_images(I, D, T, (S1, S2), n_bins=8)
    g = F.fit_isotonic_2d(st)
    v = np.asarray(g.values)
    assert np.all(np.diff(v, axis=0) >= -1e-9) and np.all(np.diff(v, axis=1) >= -1e-9)
    assert v.min() >= 0 and v.max() <= 1
    assert st.sse(v) <= st.sse(F.fit_constant(F.FusionStats(st.A.ravel(), st.B.ravel(), st.C.ravel(),
                                                             st.N.ravel())).w) + 1e-9
    # bilinear application stays monotone
    x = np.linspace(0, 1, 41)
    a, b = np.meshgrid(x, x, indexing="ij")
    gv = g(a, b)
    assert np.all(np.diff(gv, axis=0) >= -1e-9) and np.all(np.diff(gv, axis=1) >= -1e-9)


# ======================================================================================================================
# Application, filters, variants
# ======================================================================================================================
def test_apply_fusion_identity_and_full_network():
    I, T, D, S = _triplet(seed=7)
    np.testing.assert_array_equal(F.apply_fusion(I, D, S, 0.0), I)
    np.testing.assert_array_equal(F.apply_fusion(I, D, S, 1.0), D)
    np.testing.assert_array_equal(F.apply_fusion(I, D, S, F.ConstantG(0.0)), I)
    np.testing.assert_array_equal(F.apply_fusion(I, D, S, F.ConstantG(1.0), smooth={"radius": 4, "eps": 1e-3}), D)
    np.testing.assert_array_equal(F.apply_fusion(I, D, S, F.IsotonicG([0, 1], [0, 0])), I)
    out, W = F.apply_fusion(I, D, S, lambda s: s, return_weights=True)
    np.testing.assert_allclose(out, (1 - S)[..., None] * I + S[..., None] * D)
    np.testing.assert_allclose(W, S)


def test_guided_filter_preserves_constants_and_smooths():
    rng = np.random.default_rng(8)
    I = rng.random((40, 50, 3))
    for c in (0.0, 0.37, 1.0):
        np.testing.assert_allclose(F.guided_filter(I, np.full((40, 50), c), radius=5, eps=1e-3), c, atol=1e-9)
    noisy = rng.random((40, 50))
    sm = F.guided_filter(np.full((40, 50, 3), 0.5), noisy, radius=3, eps=1e-2)  # flat guide = box filter
    assert sm.std() < noisy.std()
    np.testing.assert_allclose(sm.mean(), noisy.mean(), atol=0.02)


def test_colour_map_recovers_affine_shift_without_ground_truth():
    rng = np.random.default_rng(9)
    I = rng.random((48, 48, 3)) * 0.8 + 0.1
    a, b = np.array([0.9, 1.1, 1.0]), np.array([0.05, -0.04, 0.02])
    D = np.clip((I - b) / a, 0, 1)                        # network applied a spurious colour change
    S = np.zeros((48, 48))
    S[:, 30:] = 0.9                                     # a "reflection" region where the fit must not look
    D[:, 30:] = rng.random((48, 18, 3))
    cm = F.fit_colour_map(I, D, S, tau=0.1)
    assert cm.fitted
    np.testing.assert_allclose(cm.a, a, atol=0.02)
    np.testing.assert_allclose(cm.b, b, atol=0.02)
    assert not F.fit_colour_map(I, D, np.ones((48, 48)), tau=0.1).fitted   # no low-severity pixels -> identity


def test_frequency_split_and_variant_stats_match_application():
    I, T, D, S = _triplet(h=32, w=32, seed=10)
    low, high = F.frequency_split(D - I, 3.0)
    np.testing.assert_allclose(low + high, D - I, atol=1e-12)
    g = F.IsotonicG([0.0, 1.0], [0.2, 0.9])
    for kw in ({}, {"freq_sigma": 3.0}, {"colour": {"tau": 0.5}}, {"colour": {"tau": 0.5}, "freq_sigma": 3.0}):
        v = F.FusionVariant("v", g, **kw)
        st = v.stats(I, D, T, S)
        base, gated = v.split(I, D, S)
        unclipped = I + base + g(S)[..., None] * gated
        assert st.sse(g(F.bin_centres(256))) == pytest.approx(float(np.sum((unclipped - T) ** 2)), rel=1e-9)
        out = v.apply(I, D, S)
        assert np.sum((out - T) ** 2) <= np.sum((unclipped - T) ** 2) + 1e-12     # clipping can only help
    v0 = F.FusionVariant("low_only", F.ConstantG(0.0), freq_sigma=3.0)
    np.testing.assert_allclose(v0.apply(I, D, S), np.clip(I + low, 0, 1))


def test_oracles():
    I, T, D, S = _triplet(seed=11)
    w = F.oracle_image_constant(I, D, T)
    st = F.FusionStats.from_images(I, D, T, S)
    assert w == pytest.approx(F.fit_constant(st).w)
    pw = F.oracle_pixel_weights(I, D, T)
    assert pw.min() >= 0 and pw.max() <= 1
    err = lambda O: float(np.sum((O - T) ** 2))  # noqa: E731
    o_pix = (1 - pw)[..., None] * I + pw[..., None] * D
    e_const = err(F.apply_fusion(I, D, S, w))
    assert err(o_pix) <= e_const + 1e-9
    assert e_const <= min(err(D), err(I)) + 1e-9
    gate = F.oracle_image_gate(I, D, T)
    assert err(D if gate else I) == min(err(D), err(I))


def test_json_round_trip_of_curves_and_variants():
    I, T, D, S = _decreasing_signal(seed=12)
    st = F.FusionStats.from_images(I, D, T, S)
    st2 = F.FusionStats.from_images(I, D, T, (S, S.T), n_bins=6)
    x = np.linspace(0, 1, 37)
    for g in (F.fit_constant(st), F.fit_isotonic(st), F.fit_logistic(st), F.fit_isotonic(st, 2.0, 0.2)):
        g2 = F.g_from_json(json.loads(json.dumps(g.to_json())))
        assert type(g2) is type(g)
        np.testing.assert_array_equal(g2(x), g(x))
        np.testing.assert_array_equal(F.g_from_json(g.dumps())(x), g(x))
    g = F.fit_isotonic_2d(st2)
    g2 = F.GCurve.from_json(json.loads(json.dumps(g.to_json())))
    np.testing.assert_array_equal(g2(x, x[::-1]), g(x, x[::-1]))
    v = F.FusionVariant("cf", F.fit_isotonic(st), "s1", {"radius": 3, "eps": 1e-3}, {"tau": 0.2}, 4.0, "isotonic")
    v2 = F.FusionVariant.from_json(json.loads(json.dumps(v.to_json())))
    np.testing.assert_array_equal(v2.apply(I, D, S), v.apply(I, D, S))


def test_read_severity_map_formats(tmp_path):
    m = np.linspace(0, 1, 30).reshape(5, 6)
    np.save(tmp_path / "a.npy", m)
    np.testing.assert_allclose(F.read_severity_map(tmp_path / "a.npy"), m)
    cv2.imwrite(str(tmp_path / "b.png"), np.round(m * 255).astype(np.uint8))
    np.testing.assert_allclose(F.read_severity_map(tmp_path / "b.png"), np.round(m * 255) / 255)
    cv2.imwrite(str(tmp_path / "c.png"), np.round(m * 65535).astype(np.uint16))
    np.testing.assert_allclose(F.read_severity_map(tmp_path / "c.png"), m, atol=1e-5)


def test_bootstrap_curves_shape_and_range():
    sts, groups = [], []
    for s in range(6):
        I, T, D, S = _decreasing_signal(seed=20 + s)
        sts.append(F.FusionStats.from_images(I, D, T, S))
        groups.append(f"g{s // 2}")
    grid = np.linspace(0, 1, 11)
    b = F.bootstrap_curves(F.FusionStatsStack(sts), groups, "isotonic", grid, n_boot=7, seed=1)
    assert b.shape == (7, 11) and b.min() >= 0 and b.max() <= 1


# ======================================================================================================================
# Script end to end on a fabricated data set
# ======================================================================================================================
def _write_rgb(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def _write_map(path, m):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.round(np.clip(m, 0, 1) * 255).astype(np.uint8))


def _fabricate(tmp_path, n=12, size=32):
    """A synthetic split (mixture, transmission, meta.json) and a deep-output root (outputs + two map labels)."""
    split = tmp_path / "synthetic" / "calib"
    root = tmp_path / "deep"
    rng = np.random.default_rng(0)
    for i in range(n):
        sid = f"{i:04d}"
        T = rng.random((size, size, 3)) * 0.7
        R = np.zeros((size, size))
        if i % 4 != 3:                                       # every 4th image is reflection-free (identity)
            yy, xx = np.mgrid[:size, :size]
            R = np.exp(-((yy - rng.integers(8, 24)) ** 2 + (xx - rng.integers(8, 24)) ** 2) / 60.0) * 0.3
        I = np.clip(T + R[..., None], 0, 1)
        D = np.clip(T + 0.03 * rng.standard_normal(T.shape) + 0.02, 0, 1)    # removes R, adds noise + tone shift
        d = split / sid
        _write_rgb(d / "mixture.png", I)
        _write_rgb(d / "transmission.png", T)
        (d / "meta.json").write_text(json.dumps({"transmission_source": f"src{i // 2}", "clean": i % 4 == 3}))
        _write_rgb(root / "outputs" / "zhu2024" / "synthetic_calib" / f"{sid}.png", D)
        _write_map(root / "maps" / "dong2021_reflection" / "synthetic_calib" / f"{sid}.png", R / 0.3)
        _write_map(root / "maps" / "zhu2024" / "synthetic_calib" / f"{sid}.png",
                   np.clip(R / 0.3 + 0.1 * rng.random((size, size)), 0, 1))
    return split, root


def test_script_fit_and_apply_end_to_end(tmp_path):
    mod = _load_script("fit_deep_fusion")
    split, root = _fabricate(tmp_path)
    out = tmp_path / "fit_out"
    rc = mod.main(["fit", "--root", str(root), "--subset", "synthetic_calib", "--method", "zhu2024",
                   "--severity", "dong2021_reflection", "--severity2", "zhu2024", "--synthetic-split", str(split),
                   "--out-dir", str(out), "--workers", "1", "--n-folds", "3", "--n-boot", "5", "--n-grid", "6"])
    assert rc == 0
    for f in ("per_image.csv", "summary.json", "summary.md", "final_fit.json", "folds.json", "g_curves.png",
              "g_variants.png", "g_2d.png"):
        assert (out / f).exists(), f
    rows = list(csv.DictReader(open(out / "per_image.csv")))
    variants = {r["variant"] for r in rows}
    for v in ("input", "raw", "const", "iso", "logistic", "iso_asym", "iso_smooth", "colour_iso", "freq_iso",
              "iso2d", "max_iso", "oracle_pixel", "oracle_image_gate", "oracle_image_const", "oracle_mask"):
        assert v in variants, v
    assert len({r["image_id"] for r in rows}) == 12
    assert {int(r["fold"]) for r in rows} == {0, 1, 2}
    # out of fold: no image is scored by a fit of its own fold (each source photograph in one fold only)
    folds = json.load(open(out / "folds.json"))["folds"]
    src = {f"{i:04d}": f"src{i // 2}" for i in range(12)}
    for g in set(src.values()):
        assert len({folds[k] for k, s in src.items() if s == g}) == 1
    # input rows have zero delta; the per-pixel oracle is never worse than the input
    by = {(r["variant"], r["image_id"]): r for r in rows}
    for r in rows:
        if r["variant"] == "input":
            assert float(r["dPSNR"]) == 0.0
        if r["variant"] == "oracle_pixel" and r["kind"] != "identity":
            assert float(r["SSE"]) <= float(by[("raw", r["image_id"])]["SSE"]) + 1e-9
            assert float(r["SSE"]) <= float(by[("input", r["image_id"])]["SSE"]) + 1e-9
    summ = json.load(open(out / "summary.json"))
    assert summ["data"]["n_images"] == 12
    assert "masked" in summ["results"]["scopes"] and "identity" in summ["results"]["scopes"]
    pr = summ["results"]["paired"]["masked"]["iso"]["vs_raw"]["PSNR"]
    assert pr["n"] == 9 and len(pr["ci_cluster"]) == 2
    fit = json.load(open(out / "final_fit.json"))
    assert fit["frozen"] and fit["method"] == "zhu2024" and "iso" in fit["variants"]
    gi = F.g_from_json(fit["variants"]["iso"]["g"])
    y = gi(np.linspace(0, 1, 50))
    assert np.all(np.diff(y) >= -1e-12)

    # apply mode: frozen fit, nothing refitted, images written on request
    out2 = tmp_path / "apply_out"
    rc = mod.main(["apply", "--fit", str(out / "final_fit.json"), "--root", str(root), "--subset", "synthetic_calib",
                   "--synthetic-split", str(split), "--out-dir", str(out2), "--workers", "1",
                   "--variants", "iso,iso2d", "--save-images", "--save-variants", "iso"])
    assert rc == 0
    rows2 = list(csv.DictReader(open(out2 / "per_image.csv")))
    assert {r["variant"] for r in rows2} >= {"input", "raw", "iso", "iso2d", "oracle_pixel"}
    assert all(int(r["fold"]) == -1 for r in rows2)
    assert len(list((out2 / "images" / "iso" / "synthetic_calib").glob("*.png"))) == 12
    # the frozen curve reproduces the fit-mode application exactly on an image (same rule, same data)
    I = cv2.cvtColor(cv2.imread(str(split / "0000" / "mixture.png")), cv2.COLOR_BGR2RGB) / 255.0
    D = cv2.cvtColor(cv2.imread(str(root / "outputs" / "zhu2024" / "synthetic_calib" / "0000.png")),
                     cv2.COLOR_BGR2RGB) / 255.0
    S = F.read_severity_map(root / "maps" / "dong2021_reflection" / "synthetic_calib" / "0000.png")
    expect = F.FusionVariant.from_json(fit["variants"]["iso"]).apply(I, D, S)
    got = cv2.cvtColor(cv2.imread(str(out2 / "images" / "iso" / "synthetic_calib" / "0000.png")),
                       cv2.COLOR_BGR2RGB) / 255.0
    np.testing.assert_allclose(got, np.round(expect * 255) / 255, atol=1 / 255 + 1e-9)
    s2 = json.load(open(out2 / "summary.json"))
    assert s2["run"]["mode"] == "apply" and len(s2["run"]["fit_sha256"]) == 64


def test_script_fit_kinds_restricts_the_fit_population(tmp_path):
    mod = _load_script("fit_deep_fusion")
    split, root = _fabricate(tmp_path)
    out = tmp_path / "fit_refl"
    mod.main(["fit", "--root", str(root), "--subset", "synthetic_calib", "--method", "zhu2024",
              "--synthetic-split", str(split), "--out-dir", str(out), "--workers", "1", "--n-folds", "3",
              "--n-boot", "0", "--no-plots", "--variants", "const,iso", "--fit-kinds", "reflection"])
    fit = json.load(open(out / "final_fit.json"))
    assert fit["fitted_on"]["fit_kinds"] == ["reflection"]
    assert fit["fitted_on"]["n_images"] == 9 and fit["fitted_on"]["n_images_listed"] == 12
    rows = list(csv.DictReader(open(out / "per_image.csv")))
    assert len({r["image_id"] for r in rows}) == 12                 # every image is still scored
    assert {r["variant"] for r in rows} == {"input", "raw", "const", "iso", "oracle_image_const",
                                             "oracle_image_gate", "oracle_mask", "oracle_pixel"}
    with pytest.raises(SystemExit):
        mod.parse_fit_kinds("reflection,bogus")


def test_quantile_thresholds_come_from_the_severity_distribution():
    mod = _load_script("fit_deep_fusion")
    hist = np.zeros(256)
    hist[10] = 30
    hist[100] = 70                                        # 30 % of the pixels at 10/255, 70 % at 100/255
    assert mod.resolve_tau("0.07", hist) == pytest.approx(0.07)
    assert mod.resolve_tau("q0.2", hist) == pytest.approx(10.5 / 255)
    assert mod.resolve_tau("q0.5", hist) == pytest.approx(100.5 / 255)
    with pytest.raises(SystemExit):
        mod.resolve_tau("q1.5", hist)
