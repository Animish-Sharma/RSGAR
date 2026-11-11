"""Gradient-boosted severity fusion: selection metric, source-grouped CV, persistence and run-time switch."""

import json
import warnings

import numpy as np
import pytest
import yaml

from rsgar.calibration import calibrate
from rsgar.config import DEFAULT_CONFIG, load_config
from rsgar.evaluation import clean_fp_rate, severity_metrics
from rsgar.features import FAMILY_NAMES
from rsgar.severity import SeverityCalibration, SeverityEstimator, fit_hgb, fit_supervised, install_calibration, model_tag
from rsgar.severity.fusion import DEFAULT_CALIBRATION, fusion_cv_metrics

FULL = model_tag(FAMILY_NAMES, True)
SMALL_GRID = {"max_leaf_nodes": [7], "max_iter": [20, 40], "clean_weight": [1, 4], "min_samples_leaf": [20]}


def test_clean_fp_rate_definition():
    oracle = np.array([0.0, 0.05, 0.09, 0.09, 0.5, 0.9])
    est = np.array([0.0, 0.18, 0.17, 0.60, 0.9, 0.0])
    assert clean_fp_rate(est, oracle) == pytest.approx(2 / 4)       # clean = oracle < 0.1; FP = estimate > 0.17
    assert np.isnan(clean_fp_rate(est, np.full(6, 0.5)))            # no clean pixel
    assert clean_fp_rate(np.zeros(6), oracle) == 0.0
    m = severity_metrics(est.reshape(2, 3), oracle.reshape(2, 3), oracle.reshape(2, 3), subsample=1)
    assert m["FP_clean"] == pytest.approx(0.5)


def test_selection_score_combines_logloss_and_fp_rate():
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.8, 0.8])
    good = fusion_cv_metrics(y, np.array([0.05, 0.05, 0.05, 0.05, 0.8, 0.8]), fp_weight=1.0)
    leaky = fusion_cv_metrics(y, np.array([0.30, 0.30, 0.05, 0.05, 0.8, 0.8]), fp_weight=1.0)
    assert good["fp_rate"] == 0.0 and leaky["fp_rate"] == pytest.approx(0.5)
    assert leaky["score"] == pytest.approx(leaky["logloss"] + 0.5)
    assert good["score"] < leaky["score"]
    assert fusion_cv_metrics(y, y, fp_weight=0.0)["score"] == pytest.approx(fusion_cv_metrics(y, y)["logloss"])


@pytest.fixture(scope="module")
def nonlinear_problem():
    """12 'images' from 4 sources; severity is an AND of two cues, which a linear logit cannot represent."""
    rng = np.random.default_rng(0)
    design, targets, groups = [], [], []
    for i in range(12):
        x = rng.uniform(0, 1, (400, 3)).astype(np.float32)
        y = 0.85 * ((x[:, 0] > 0.5) & (x[:, 1] > 0.5)) + rng.normal(0, 0.02, 400)
        design.append({"a": x[:, 0], "b": x[:, 1], "noise": x[:, 2]})
        targets.append(np.clip(y, 0, 1).astype(np.float32))
        groups.append(f"source{i % 4}")
    return design, targets, groups


def test_fit_hgb_selects_by_source_grouped_cv(nonlinear_problem):
    design, targets, groups = nonlinear_problem
    logistic = fit_supervised(design, targets, Cs=(0.1,), n_folds=3, n_jobs=1)
    meta, est = fit_hgb(design, targets, groups, logistic=logistic, options=SMALL_GRID)
    cv = meta["cv"]
    assert cv["grouping"] == "transmission source" and cv["n_folds"] == 3
    fold_groups = [set(f["groups"]) for f in cv["folds"]]
    assert set().union(*fold_groups) == set(groups)
    assert all(not (a & b) for i, a in enumerate(fold_groups) for b in fold_groups[i + 1:])   # no source in two folds
    assert sum(f["n_images"] for f in cv["folds"]) == 12
    for learner in ("hgb", "logistic"):                             # the metric includes the clean-pixel FP rate
        m = cv[learner]
        assert m["score"] == pytest.approx(m["logloss"] + cv["fp_weight"] * m["fp_rate"], abs=1e-9)
        assert len(m["per_fold"]) == 3
    assert cv["hgb"]["logloss"] < cv["logistic"]["logloss"] and cv["hgb"]["fp_rate"] < cv["logistic"]["fp_rate"]
    assert meta["selected"] is True and cv["hgb_fold_wins"] == 3
    assert meta["params"]["max_iter"] in (20, 40) and meta["clean_weight"] in (1.0, 4.0)
    assert len(meta["grid"]) == 4 and meta["names"] == ["a", "b", "noise"]
    json.dumps(meta)                                                # metadata must be JSON-serialisable
    x = np.array([[0.9, 0.9, 0.5], [0.1, 0.9, 0.5], [0.9, 0.1, 0.5]], np.float32)
    p = est.predict(x)
    assert p[0] > 0.6 and p[1] < 0.2 and p[2] < 0.2


def test_fit_hgb_does_not_select_a_model_that_only_predicts_low(nonlinear_problem):
    """A learner may not win on the FP term while fitting worse than the logistic model."""
    design, targets, groups = nonlinear_problem
    lin_targets = [np.clip(0.2 + 0.6 * d["a"], 0, 1) for d in design]          # exactly linear: logistic is right
    logistic = fit_supervised(design, lin_targets, Cs=(1.0,), n_folds=3, n_jobs=1)
    crippled = {"max_leaf_nodes": [2], "max_iter": [1], "clean_weight": [1], "min_samples_leaf": [20],
                "learning_rate": [0.05]}
    meta, _ = fit_hgb(design, lin_targets, groups, logistic=logistic, options=crippled)
    assert meta["cv"]["hgb"]["logloss"] > meta["cv"]["logistic"]["logloss"]
    assert meta["selected"] is False
    with pytest.raises(ValueError):
        fit_hgb(design, targets, ["one"] * 12, options=SMALL_GRID)              # a single source cannot be cross-validated
    with pytest.raises(ValueError):
        fit_hgb(design, targets, groups[:5], options=SMALL_GRID)


@pytest.fixture(scope="module")
def small_calibration(contaminated_samples, scenes):
    cfg = load_config(None, {"severity": {"cv_Cs": [0.03], "cv_jobs": 1, "hgb": SMALL_GRID}})
    imgs = [s["mixture"] for s in contaminated_samples]
    tg = [s["severity_abs"] for s in contaminated_samples]
    sources = ["coffee", "rocket", "astronaut", "chelsea", "motorcycle", "dead_leaves"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, _ = calibrate(imgs, tg, cfg, extra_models=[(("edge",), True)], verbose=False, groups=sources)
    return cal


def test_calibrate_fits_hgb_for_the_full_model_only(small_calibration):
    cal = small_calibration
    assert set(cal.models) == {FULL, "edge|gate"}                   # logistic models for every requested subset
    assert set(cal.hgb) == {FULL}                                   # gradient boosting only for all five families
    assert cal.has_hgb(FULL) and not cal.has_hgb("edge|gate")
    assert cal.hgb[FULL]["names"] == cal.models[FULL]["names"]       # same design columns as the logistic model
    assert cal.hgb[FULL]["cv"]["grouping"] == "transmission source"


def test_hgb_is_persisted_next_to_the_json_and_installed(small_calibration, contaminated_samples, tmp_path):
    cal = small_calibration
    src = tmp_path / "data" / "severity_calibration.json"
    cal.to_json(src)
    blob = src.parent / "severity_calibration.hgb-gate.joblib"
    assert blob.exists()
    stored = json.loads(src.read_text())
    assert stored["hgb_models"][FULL]["file"] == blob.name and FULL in stored["models"]
    dst = tmp_path / "package" / "default_calibration.json"
    written = install_calibration(src, dst)                          # what generate_benchmark_data.py does
    assert dst.exists() and (dst.parent / blob.name).exists()
    assert {p.name for p in written} == {"default_calibration.json", blob.name}

    img = contaminated_samples[0]["mixture"]
    ref = SeverityEstimator({"fusion_model": "hgb"}, cal).analyze(img)
    back = SeverityEstimator({"fusion_model": "hgb"}, SeverityCalibration.from_json(dst)).analyze(img)
    assert np.allclose(ref.S_raw, back.S_raw, atol=1e-6)
    assert back.S.min() >= 0.0 and back.S.max() <= 1.0 and back.weights == {"hgb": 1.0}

    (dst.parent / blob.name).unlink()                                # joblib file lost: fall back to logistic
    lost = SeverityCalibration.from_json(dst)
    assert not lost.has_hgb(FULL)
    est = SeverityEstimator({"fusion_model": "hgb"}, lost)
    assert est.resolve_fusion_model() == "logistic"
    with pytest.warns(UserWarning, match="no gradient-boosted model"):
        s_lost = est.analyze(img).S_raw
    assert np.allclose(s_lost, SeverityEstimator({"fusion_model": "logistic"}, cal).analyze(img).S_raw, atol=1e-6)

    (dst.parent / blob.name).write_bytes(b"not a joblib file")       # unreadable file: also falls back
    broken = SeverityCalibration.from_json(dst)
    with pytest.warns(UserWarning):
        assert broken.hgb_estimator(FULL) is None
    assert SeverityEstimator({"fusion_model": "auto"}, broken).resolve_fusion_model() == "logistic"
    blob.unlink()                                                    # source model file missing: refuse to install
    with pytest.raises(FileNotFoundError):
        install_calibration(src, tmp_path / "elsewhere" / "default_calibration.json")


def test_fusion_model_switch(small_calibration, contaminated_samples):
    cal = small_calibration
    img = contaminated_samples[1]["mixture"]
    logi = SeverityEstimator({"fusion_model": "logistic"}, cal)
    hgb = SeverityEstimator({"fusion_model": "hgb"}, cal)
    auto = SeverityEstimator({}, cal)                               # default is "auto"
    assert logi.resolve_fusion_model() == "logistic" and hgb.resolve_fusion_model() == "hgb"
    pp = logi.analyze(img).pp
    feats, gate = logi.compute_features(pp)
    s_log = logi.fuse(feats, gate, pp)[1]
    s_hgb = hgb.fuse(feats, gate, pp)[1]
    assert s_hgb.min() >= 0.0 and s_hgb.max() <= 1.0 and not np.allclose(s_log, s_hgb, atol=1e-3)
    # per-call override (used by the RQ3 configurations) beats the configured value
    assert np.allclose(logi.fuse(feats, gate, pp, fusion_model="hgb")[1], s_hgb)
    assert np.allclose(hgb.fuse(feats, gate, pp, fusion_model="logistic")[1], s_log)
    selected = cal.hgb[FULL]["selected"]
    try:
        cal.hgb[FULL]["selected"] = True                            # auto follows what calibration selected
        assert auto.resolve_fusion_model() == "hgb" and np.allclose(auto.fuse(feats, gate, pp)[1], s_hgb)
        cal.hgb[FULL]["selected"] = False
        assert auto.resolve_fusion_model() == "logistic" and np.allclose(auto.fuse(feats, gate, pp)[1], s_log)
    finally:
        cal.hgb[FULL]["selected"] = selected
    # subset models have no gradient-boosted alternative: "hgb" falls back to their logistic model
    assert hgb.resolve_fusion_model(families=("edge",)) == "logistic"
    with pytest.raises(ValueError):
        SeverityEstimator({"fusion_model": "forest"}, cal).resolve_fusion_model()


def test_default_is_auto_and_packaged_calibration_stays_consistent():
    assert DEFAULT_CONFIG["severity"]["fusion_model"] == "auto"
    assert load_config()["severity"]["fusion_model"] == "auto"
    from pathlib import Path
    with open(Path(__file__).resolve().parents[1] / "configs" / "default_config.yaml") as f:
        assert yaml.safe_load(f)["severity"]["fusion_model"] == "auto"
    est = SeverityEstimator({})                                     # packaged calibration, default config
    cal = SeverityCalibration.from_json(DEFAULT_CALIBRATION)
    expected = "hgb" if cal.hgb_selected(FULL) else "logistic"      # logistic until recalibration adds a model
    assert est.resolve_fusion_model() == expected
    for f in cal.hgb_files():                                       # every referenced joblib file is installed
        assert f.exists(), f
