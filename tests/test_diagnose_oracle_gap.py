"""Oracle-gap diagnostic (scripts/diagnose_oracle_gap.py): severity inputs, the membership override, shares."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from rsgar.physics_synthesis import save_sample
from rsgar.pipeline import RSGAR

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TUNED_LIKE = {"restoration": {"severity_floor": 0.4, "track_mix": 0.0}}


@pytest.fixture(scope="module")
def diag():
    spec = importlib.util.spec_from_file_location("diagnose_oracle_gap", SCRIPTS / "diagnose_oracle_gap.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["diagnose_oracle_gap"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def model():
    return RSGAR(TUNED_LIKE)


def _sample(s, k=0):
    return {"id": f"{k:04d}", "mixture": s["mixture"], "transmission": s["transmission"],
            "severity_abs": s["severity_abs"], "meta": {"transmission_source": f"src{k % 2}"}}


# ------------------------------------------------------------------ severity inputs
def test_isotonic_recalibration_keeps_ranking_and_fixes_calibration(diag):
    iso = diag.isotonic_recalibration
    rng = np.random.default_rng(0)
    oracle = np.clip(rng.uniform(0, 1, (40, 40)), 0, 1).astype(np.float32)
    # a monotone distortion of the oracle is undone exactly: ranking was right, only calibration was off
    est = (0.2 + 0.5 * np.sqrt(oracle)).astype(np.float64)
    assert iso(est, oracle) == pytest.approx(oracle, abs=1e-6)
    # a noisy estimate: the result is a non-decreasing function of the estimate with a smaller error
    est = np.clip(0.3 + 0.4 * oracle + rng.normal(0, 0.15, oracle.shape), 0, 1).astype(np.float32)
    out = iso(est, oracle)
    assert out.shape == est.shape and out.dtype == np.float32 and 0 <= out.min() and out.max() <= 1
    order = np.argsort(est.ravel(), kind="stable")
    assert np.all(np.diff(out.ravel()[order]) >= -1e-7)
    assert np.mean((out - oracle) ** 2) < np.mean((est - oracle) ** 2)
    # no monotone map of the estimate does better (least squares): compare with two obvious candidates
    for cand in (est, np.clip((est - 0.3) / 0.4, 0, 1)):
        assert np.mean((out - oracle) ** 2) <= np.mean((cand - oracle) ** 2) + 1e-9
    # an estimate that carries no ranking information is mapped to the oracle's mean
    flat = iso(np.full_like(oracle, 0.5), oracle)
    assert flat == pytest.approx(float(oracle.mean()), abs=1e-5)


def test_global_isotonic_map(diag):
    rng = np.random.default_rng(1)
    oracle = rng.uniform(0, 1, 5000)
    est = 0.1 + 0.6 * np.sqrt(oracle)                           # one monotone distortion shared by all "images"
    knots = diag.fit_global_isotonic(est, oracle)
    assert np.all(np.diff(knots[0]) > 0) and np.all(np.diff(knots[1]) >= 0)
    assert diag.apply_monotone_map(est, knots) == pytest.approx(oracle, abs=1e-5)
    probe = np.linspace(-0.5, 1.5, 201)
    out = diag.apply_monotone_map(probe, knots)
    assert out.dtype == np.float32 and np.all(np.diff(out) >= 0) and 0 <= out.min() and out.max() <= 1
    # two images with different severity scales: the per-image fit undoes both, one global map cannot
    o1, o2 = rng.uniform(0, 1, (30, 30)), rng.uniform(0, 1, (30, 30))
    e1, e2 = 0.5 * o1, 0.25 * o2                                # same estimate range, different meaning
    g = diag.fit_global_isotonic(np.concatenate([e1.ravel(), e2.ravel()]), np.concatenate([o1.ravel(), o2.ravel()]))
    err_global = np.mean((diag.apply_monotone_map(e2, g) - o2) ** 2)
    err_local = np.mean((diag.isotonic_recalibration(e2, o2) - o2) ** 2)
    assert err_local < 1e-8 and err_global > 1e-2


def test_blur_severity(diag):
    s = np.zeros((64, 64), np.float32)
    s[20:44, 20:44] = 1.0
    prev = s
    for sigma in diag.BLUR_SIGMAS:
        b = diag.blur_severity(s, sigma)
        assert b.dtype == np.float32 and 0 <= b.min() and b.max() <= 1
        assert b.mean() == pytest.approx(s.mean(), abs=1e-3)              # reflected border keeps the mass
        assert np.abs(np.diff(b, axis=1)).max() < np.abs(np.diff(prev, axis=1)).max()   # ever smoother
        prev = b
    assert diag.BLUR_SIGMAS == (2, 4, 8, 16)


# ------------------------------------------------------------------ membership override
def test_regimes_override_is_scoped(diag, model):
    est = model.estimator
    s = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
    before = est.regimes_for(s)
    marker = object()
    with diag.regimes_override(model, marker):
        assert est.regimes_for(s) is marker
    assert "regimes_for" not in vars(est)                       # the class method is back
    assert np.array_equal(est.regimes_for(s).w_med, before.w_med)
    with pytest.raises(RuntimeError):
        with diag.regimes_override(model, marker):
            raise RuntimeError("boom")
    assert "regimes_for" not in vars(est)


def test_membership_override_reproduces_a_and_b_and_isolates_the_blend(diag, model, contaminated_samples):
    from rsgar.preprocessing import srgb_to_linear
    changed = 0
    for s in contaminated_samples[:3]:
        img, s_gt = s["mixture"], s["severity_abs"]
        sev = model.estimate_severity(img)
        res_a = model.restore(img, severity=sev, keep_branches=True)
        res_b = model.restore(img, severity=sev, severity_override=s_gt)
        # estimated memberships through the mechanism == (a); oracle memberships + oracle operators == (b)
        va = diag.restore_with_memberships(model, img, sev, res_a.regimes)
        vb = diag.restore_with_memberships(model, img, sev, res_b.regimes, severity_override=s_gt)
        assert np.array_equal(va.restored, res_a.restored)
        assert np.array_equal(vb.restored, res_b.restored)
        # (c): the operators still see the floored estimate, the blend sees the oracle memberships
        res_c = diag.restore_with_memberships(model, img, sev, res_b.regimes, keep_branches=True)
        assert np.array_equal(res_c.S, res_a.S) and res_c.regimes is res_b.regimes
        assert np.array_equal(res_c.branches["low"], res_a.branches["low"])
        for name, w_a, w_b in (("medium", res_a.regimes.w_med, res_b.regimes.w_med),
                               ("high", res_a.regimes.w_high, res_b.regimes.w_high)):
            if w_a.max() > 1e-4 and w_b.max() > 1e-4:       # branch computed in both runs: same operator output
                assert np.array_equal(res_c.branches[name], res_a.branches[name]), name
        levels = int(model.cfg["restoration"]["pyramid_levels"])
        blend = diag.reblend_branches(res_c.branches, res_b.regimes, levels)
        assert np.abs(blend - res_c.restored).max() < 2e-3
        assert np.abs(srgb_to_linear(blend) - srgb_to_linear(res_c.restored)).mean() < 1e-4
        # (c'): oracle-driven operators, estimated memberships
        res_c2 = diag.restore_with_memberships(model, img, sev, res_a.regimes, severity_override=s_gt)
        assert np.array_equal(res_c2.S, res_b.S) and res_c2.regimes is res_a.regimes
        if not np.array_equal(res_a.regimes.w_low, res_b.regimes.w_low):
            changed += int(not np.array_equal(res_c.restored, res_a.restored))
    assert changed > 0                                          # the override is not a no-op


def test_diagnose_image_rows(diag, model, contaminated_samples):
    row = diag.diagnose_image(model, _sample(contaminated_samples[0]), sigmas=(2, 8))
    assert [v["key"] for v in diag.variant_table((2, 8))] == [
        "input", "a_estimated", "b_oracle", "c_oracle_regimes", "c2_oracle_strength", "d_isotonic",
        "d2_isotonic_global", "e_blur_2", "e_blur_8"]
    keys = ["input", "a_estimated", "b_oracle", "c_oracle_regimes", "c2_oracle_strength", "d_isotonic", "e_blur_2",
            "e_blur_8"]                                         # no global map given: (d') is left out
    assert list(row["variants"]) == keys
    identity = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    s0 = _sample(contaminated_samples[0])
    with_map = diag.diagnose_image(model, s0, sigmas=(2,), verify=False, global_map=identity)
    assert "d2_isotonic_global" in with_map["variants"] and np.isfinite(with_map["stats"]["rmse_isotonic_global"])
    # the identity map is the raw estimate without the severity floor
    raw = model.restore(s0["mixture"], severity_override=model.estimate_severity(s0["mixture"]).S,
                        severity=model.estimate_severity(s0["mixture"])).restored
    from rsgar.evaluation.metrics import psnr
    assert with_map["variants"]["d2_isotonic_global"]["PSNR"] == pytest.approx(psnr(raw, s0["transmission"]), abs=1e-9)
    for k in keys:
        assert set(row["variants"][k]) == set(diag.COLUMNS)
        assert np.isfinite(row["variants"][k]["PSNR"])
    assert row["source"] == "src0" and row["image"] == "0000"
    ver = row["verification"]
    assert ver["reproduce_a_max_abs"] == 0.0 and ver["reproduce_b_max_abs"] == 0.0
    assert ver["c_operator_S_max_abs"] == 0.0 and ver["c2_operator_S_max_abs"] == 0.0
    assert ver.get("reblend_c_max_abs", 0.0) < 2e-3
    st = row["stats"]
    assert st["rmse_isotonic"] <= st["rmse_est"] + 1e-9
    assert st["frac_low"] + st["frac_med"] + st["frac_high"] == pytest.approx(1.0)
    # the oracle map is the upper bound among the estimate-based variants on this strongly contaminated image
    v = row["variants"]
    assert v["b_oracle"]["PSNR"] > v["a_estimated"]["PSNR"]
    assert "regimes_for" not in vars(model.estimator)
    assert diag.diagnose_image(model, _sample(contaminated_samples[0]), sigmas=(2,), verify=False)["verification"] == {}


# ------------------------------------------------------------------ aggregation
def _row(image, source, psnr_by_variant, diag):
    variants = {}
    for k, p in psnr_by_variant.items():
        variants[k] = {c: (p if c == "PSNR" else p - 1.0) for c in diag.COLUMNS}
    return {"image": image, "source": source, "variants": variants, "stats": {"rmse_est": 0.2},
            "verification": {"reproduce_a_max_abs": 0.0}}


def test_share_of_gap(diag):
    s = diag.share_of_gap(np.array([1.0, 1.0, 3.0]), np.array([2.0, 2.0, 6.0]), ["a", "b", "c"])
    assert s["share"] == pytest.approx(0.5) and s["delta_db"] == pytest.approx(5 / 3) and s["gap_db"] == pytest.approx(10 / 3)
    assert s["share_ci95"] == pytest.approx([0.5, 0.5]) and s["n"] == 3      # the ratio is 0.5 in every cluster
    # images without the stratum (NaN) are left out of numerator and denominator alike
    s = diag.share_of_gap(np.array([1.0, np.nan, 3.0]), np.array([2.0, 5.0, np.nan]), ["a", "b", "c"])
    assert s["n"] == 1 and s["share"] == pytest.approx(0.5) and s["share_ci95"] is None
    # a gap below MIN_GAP_DB has no meaningful share
    s = diag.share_of_gap(np.array([0.3, -0.3]), np.array([0.01, -0.01]), ["a", "b"])
    assert s["share"] is None and s["share_ci95"] is None and s["delta_db"] == pytest.approx(0.0)
    s = diag.share_of_gap(np.array([np.nan]), np.array([np.nan]), ["a"])
    assert s["n"] == 0 and s["share"] is None


def test_summarise_shares_follow_their_definitions(diag):
    sig = (2, 16)
    rows = [_row("0", "s0", {"input": 20.0, "a_estimated": 21.0, "b_oracle": 25.0, "c_oracle_regimes": 22.0,
                             "c2_oracle_strength": 21.4, "d_isotonic": 23.0, "d2_isotonic_global": 21.5,
                             "e_blur_2": 24.8, "e_blur_16": 23.0}, diag),
            _row("1", "s1", {"input": 22.0, "a_estimated": 23.0, "b_oracle": 27.0, "c_oracle_regimes": 24.0,
                             "c2_oracle_strength": 23.4, "d_isotonic": 25.0, "d2_isotonic_global": 23.5,
                             "e_blur_2": 26.8, "e_blur_16": 25.0}, diag)]
    s = diag.summarise(rows, sig)
    assert s["n_images"] == 2 and s["n_sources"] == 2
    assert s["variants"]["a_estimated"]["PSNR"] == pytest.approx(22.0)
    assert s["variants"]["b_oracle"]["PSNR_high"] == pytest.approx(25.0)
    assert s["oracle_gap"]["PSNR"]["gap_db"] == pytest.approx(4.0)
    assert s["oracle_gap"]["PSNR"]["input_to_estimated_db"] == pytest.approx(1.0)
    sh = s["shares"]
    assert sh["regime_assignment"]["PSNR"]["share"] == pytest.approx(1.0 / 4.0)       # (c - a) / gap
    assert sh["operator_strength"]["PSNR"]["share"] == pytest.approx(0.4 / 4.0)       # (c' - a) / gap
    assert sh["calibration"]["PSNR"]["share"] == pytest.approx(2.0 / 4.0)             # (d - a) / gap
    assert sh["calibration_global"]["PSNR"]["share"] == pytest.approx(0.5 / 4.0)      # (d' - a) / gap
    assert sh["ranking_residual"]["PSNR"]["share"] == pytest.approx(2.0 / 4.0)        # (b - d) / gap
    assert sh["blur_loss"]["2"]["PSNR"]["share"] == pytest.approx(0.2 / 4.0)          # (b - e) / gap
    assert sh["blur_loss"]["16"]["PSNR"]["share"] == pytest.approx(2.0 / 4.0)
    assert sh["calibration"]["PSNR"]["share"] + sh["ranking_residual"]["PSNR"]["share"] == pytest.approx(1.0)
    assert set(sh["calibration"]) == set(diag.COLUMNS)
    assert s["verification"] == {"reproduce_a_max_abs": 0.0} and s["severity_stats"]["rmse_est"] == pytest.approx(0.2)
    # the report renders every variant and factor
    meta = {"blur_sigmas": list(sig), "created": "t", "split": "calib", "config_path": "cfg.yaml", "workers": 1,
            "pipeline": {"severity_floor": 0.4, "dcp_power": 1.0, "high_operator": "native", "track_mix": 0.0}}
    md = diag.render_markdown({"summary": s, **meta})
    for needle in ("Input unchanged", "| (a) |", "| (b) |", "| (c) |", "| (c') |", "| (d) |", "| (d') |",
                   "(e, sigma=16)", "Regime assignment", "Calibration (per-image map)", "Calibration (one global map)",
                   "Lost by blur, sigma = 2", "## Interpretation", "25%", "50%"):
        assert needle in md, needle
    # rows without (d') (diagnose_image called without a global map) still summarise and render
    for r in rows:
        del r["variants"]["d2_isotonic_global"]
    s2 = diag.summarise(rows, sig)
    assert "d2_isotonic_global" not in s2["variants"] and s2["shares"]["calibration_global"]["PSNR"]["share"] is None
    assert s2["shares"]["calibration"]["PSNR"]["share"] == pytest.approx(0.5)
    md2 = diag.render_markdown({"summary": s2, **meta})
    assert "| (d) |" in md2 and "| (d') |" not in md2


def test_limits_are_clamped(diag):
    assert diag.MAX_IMAGES_CAP == 40 and diag.MAX_WORKERS_CAP == 4
    assert diag.clamp_limits(1000, 64) == (40, 4)
    assert diag.clamp_limits(7, 2) == (7, 2)
    assert diag.clamp_limits(0, 0) == (1, 1)


# ------------------------------------------------------------------ end to end on a tiny calibration split
@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory, contaminated_samples):
    data = tmp_path_factory.mktemp("oracle_gap_data")
    split = data / "synthetic" / "calib"
    for k, s in enumerate(contaminated_samples[:4]):
        save_sample(split, f"{k:04d}", s, {"clean": k == 1, "transmission_source": f"src{k % 2}"})
    cfg = data / "tuned.yaml"
    cfg.write_text("restoration:\n  severity_floor: 0.4\n  track_mix: 0.0\n")
    return data, cfg


def test_select_images_skips_clean_and_spreads(diag, tiny_data):
    data, _ = tiny_data
    split = data / "synthetic" / "calib"
    assert diag.select_images(split, 40) == [0, 2, 3]            # 0001 is clean
    assert diag.select_images(split, 2) == [0, 3]                # evenly spaced over the contaminated images
    assert diag.select_images(split, 1) == [0]
    assert diag.select_images(data / "missing", 5) == []


def v_saved(saved, key):
    return saved["summary"]["variants"][key]["PSNR"]


def test_run_writes_json_and_markdown(diag, tiny_data, tmp_path):
    data, cfg = tiny_data
    out = tmp_path / "diagnostics"
    report = diag.run(cfg, data, max_images=2, workers=1, out=out)
    assert report["images"] == ["0000", "0003"] and report["split_role"] == "calibration"
    assert report["calibration_path"] == "packaged default" and report["workers"] == 1
    saved = json.loads((out / "oracle_gap.json").read_text())
    assert saved["summary"]["n_images"] == 2 and len(saved["per_image"]) == 2
    assert saved["pipeline"]["severity_floor"] == 0.4 and saved["config"]["restoration"]["track_mix"] == 0.0
    keys = [v["key"] for v in diag.variant_table()]
    assert list(saved["summary"]["variants"]) == keys and "e_blur_16" in keys
    for k in keys:
        assert all(c in saved["summary"]["variants"][k] for c in ("PSNR", "PSNR_low", "PSNR_med", "PSNR_high"))
    sh = saved["summary"]["shares"]
    assert set(sh) == {"regime_assignment", "operator_strength", "calibration", "calibration_global",
                       "ranking_residual", "blur_loss"}
    assert sh["calibration_global"]["PSNR"]["delta_db"] == pytest.approx(
        v_saved(saved, "d2_isotonic_global") - v_saved(saved, "a_estimated"))
    assert len(saved["global_isotonic_map"]["x"]) == len(saved["global_isotonic_map"]["y"]) >= 2
    assert set(sh["blur_loss"]) == {"2", "4", "8", "16"}
    gap = saved["summary"]["oracle_gap"]["PSNR"]["gap_db"]
    v = saved["summary"]["variants"]
    assert gap == pytest.approx(v["b_oracle"]["PSNR"] - v["a_estimated"]["PSNR"])
    assert sh["calibration"]["PSNR"]["delta_db"] == pytest.approx(v["d_isotonic"]["PSNR"] - v["a_estimated"]["PSNR"])
    assert sh["regime_assignment"]["PSNR"]["delta_db"] == pytest.approx(
        v["c_oracle_regimes"]["PSNR"] - v["a_estimated"]["PSNR"])
    assert sh["blur_loss"]["8"]["PSNR"]["delta_db"] == pytest.approx(v["b_oracle"]["PSNR"] - v["e_blur_8"]["PSNR"])
    assert saved["summary"]["verification"]["reproduce_a_max_abs"] == 0.0
    assert saved["summary"]["verification"]["reproduce_b_max_abs"] == 0.0
    md = (out / "oracle_gap.md").read_text()
    assert "# Oracle-gap diagnostic" in md and "calibration" in md and "| (d) |" in md


def test_run_refuses_the_test_split(diag, tiny_data):
    data, cfg = tiny_data
    with pytest.raises(ValueError):
        diag.run(cfg, data, max_images=1, workers=1, split=data / "synthetic" / "test")
