"""Optional XGBoost backend of the gradient-boosted severity fusion (``severity.hgb.backend: xgboost``).

The backend fits the same model as scikit-learn's ``HistGradientBoosting*`` with XGBoost ``hist`` trees, on a
CUDA GPU when one is configured, so a recalibration's boosting fits and full-image predictions can run on the
GPU.  The default stays scikit-learn and is not changed by any of this.  Tests that need the package skip
without it; tests that need a GPU skip without one.
"""

import pickle
import warnings

import numpy as np
import pytest

from rsgar.calibration import calibrate
from rsgar.config import load_config
from rsgar.severity import fusion
from rsgar.severity.fusion import (HGB_PARAM_KEYS, SeverityCalibration, boost_backend, cpu_models, fit_hgb,
                                   fit_tail_classifier, fit_weighted, hgb_options, make_hgb, model_tag,
                                   staged_predictions)
from rsgar.features import FAMILY_NAMES

xgb = pytest.importorskip("xgboost")

PARAMS = {"max_leaf_nodes": 7, "learning_rate": 0.1, "min_samples_leaf": 20, "l2_regularization": 1.0,
          "max_iter": 60}
SMALL_HGB = {"max_leaf_nodes": [7], "max_iter": [20, 40], "clean_weight": [1, 4], "min_samples_leaf": [20]}


def _gpu_available() -> bool:
    try:
        d = xgb.DMatrix(np.zeros((8, 1), np.float32), label=np.zeros(8, np.float32))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xgb.train({"device": "cuda", "tree_method": "hist", "verbosity": 0}, d, num_boost_round=1)
        return True
    except Exception:
        return False


GPU = _gpu_available()
needs_gpu = pytest.mark.skipif(not GPU, reason="no CUDA device usable by XGBoost")
DEVICES = ["cpu"] + (["cuda"] if GPU else [])


@pytest.fixture(scope="module")
def problem():
    """A smooth soft target on four informative and two noise columns."""
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, (6000, 6)).astype(np.float32)
    y = np.clip(0.6 * x[:, 0] * x[:, 1] + 0.3 * (x[:, 2] > 0.5) + 0.1 * x[:, 3]
                + rng.normal(0, 0.03, len(x)), 0, 1).astype(np.float32)
    return x, y


@pytest.fixture(scope="module")
def design_problem():
    """12 'images' from 4 sources in the per-image design format of :func:`fit_hgb`."""
    rng = np.random.default_rng(1)
    design, targets, groups = [], [], []
    for i in range(12):
        x = rng.uniform(0, 1, (600, 3)).astype(np.float32)
        high = (x[:, 0] > 0.6) & (x[:, 1] > 0.4)
        y = np.where(high, 0.9, 0.05) + np.where(rng.uniform(size=600) < 0.35, rng.uniform(0, 0.5, 600), 0.0) * ~high
        design.append({"a": x[:, 0], "b": x[:, 1], "noise": x[:, 2]})
        targets.append(np.clip(y, 0, 1).astype(np.float32))
        groups.append(f"source{i % 4}")
    return design, targets, groups


# ==========================================================================
# configuration
def test_backend_record_default_and_validation():
    assert boost_backend(None) == {"backend": "sklearn"}
    assert boost_backend({}) == {"backend": "sklearn"} == boost_backend(hgb_options(None))
    rec = boost_backend({"backend": "XGBoost"})
    assert rec == {"backend": "xgboost", "device": "cuda", "max_bin": 256, "n_jobs": 4}
    assert boost_backend({"backend": "xgboost", "device": "cuda:0", "n_jobs": 2})["device"] == "cuda:0"
    assert boost_backend({"backend": "xgboost", "device": "cpu"})["device"] == "cpu"
    for bad in ({"backend": "lightgbm"}, {"backend": "xgboost", "device": "tpu"},
                {"backend": "xgboost", "n_jobs": 0}):
        with pytest.raises(ValueError):
            boost_backend(bad)


def test_make_hgb_keeps_scikit_learn_by_default():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    assert isinstance(make_hgb(PARAMS), HistGradientBoostingRegressor)
    assert isinstance(make_hgb(PARAMS, boost={"backend": "sklearn"}), HistGradientBoostingRegressor)
    assert isinstance(make_hgb(PARAMS, classifier=True), HistGradientBoostingClassifier)
    m = make_hgb(PARAMS, 5, boost=boost_backend({"backend": "xgboost", "device": "cpu", "n_jobs": 2}))
    assert isinstance(m, fusion.XGBoostTrees) and not m.classifier and m.device == "cpu" and m.n_jobs == 2
    assert m.params == {k: PARAMS[k] for k in HGB_PARAM_KEYS} and m.seed == 5


def test_parameter_mapping():
    reg = fusion.XGBoostTrees(PARAMS, device="cpu").xgb_params()
    assert reg["max_leaves"] == 7 and reg["grow_policy"] == "lossguide" and reg["max_depth"] == 0
    assert reg["eta"] == 0.1 and reg["lambda"] == 1.0 and reg["min_child_weight"] == 20
    assert reg["objective"] == "reg:squarederror" and reg["tree_method"] == "hist"
    clf = fusion.XGBoostTrees(PARAMS, classifier=True, device="cpu").xgb_params()
    assert clf["objective"] == "binary:logistic" and clf["min_child_weight"] == 5.0


# ==========================================================================
# the model
@pytest.mark.parametrize("device", DEVICES)
def test_regressor_agrees_with_scikit_learn(problem, device):
    x, y = problem
    ref = fit_weighted(make_hgb(PARAMS), x, y, 2.0)
    m = fit_weighted(make_hgb(PARAMS, boost={"backend": "xgboost", "device": device}), x, y, 2.0)
    p, q = m.predict(x), ref.predict(x)
    assert p.dtype == np.float64 and p.shape == (len(x),)
    assert np.corrcoef(p, q)[0, 1] > 0.99
    assert abs(np.mean((p - y) ** 2) - np.mean((q - y) ** 2)) < 0.25 * np.mean((q - y) ** 2)


@pytest.mark.parametrize("device", DEVICES)
def test_staged_predictions_match_scikit_learn_semantics(problem, device):
    x, y = problem
    m = make_hgb(PARAMS, boost={"backend": "xgboost", "device": device}).fit(x, y)
    at = staged_predictions(m, x[:500], [1, 10, 60])
    assert sorted(at) == [1, 10, 60]
    assert np.allclose(at[60], m.predict(x[:500]), atol=1e-6)
    slow = list(m.staged_predict(x[:500]))
    assert len(slow) == 60 and np.allclose(slow[9], at[10], atol=1e-6)
    err = [np.mean((at[k] - y[:500]) ** 2) for k in (1, 10, 60)]
    assert err[0] > err[1] > err[2]                       # boosting rounds reduce the training error
    ref = make_hgb(PARAMS).fit(x, y)                      # the generic path filters scikit-learn's generator
    gen = staged_predictions(ref, x[:50], [3, 7])
    assert sorted(gen) == [3, 7] and np.allclose(gen[7], list(ref.staged_predict(x[:50]))[6])
    with pytest.raises(ValueError):
        m.predict_at(x[:5], [61])


@pytest.mark.parametrize("device", DEVICES)
def test_classifier_and_tail_classifier(problem, device):
    x, y = problem
    labels = (y >= 0.6).astype(int)
    boost = {"backend": "xgboost", "device": device}
    clf = fit_weighted(make_hgb(PARAMS, classifier=True, boost=boost), x, y, 1.0, labels=labels)
    pr = clf.predict_proba(x)
    assert pr.shape == (len(x), 2) and np.allclose(pr.sum(1), 1.0) and ((pr >= 0) & (pr <= 1)).all()
    assert pr[labels == 1, 1].mean() > 0.7 and pr[labels == 0, 1].mean() < 0.3
    assert set(np.unique(clf.predict(x))) <= {0, 1} and list(clf.classes_) == [0, 1]
    with pytest.raises(ValueError):
        make_hgb(PARAMS, classifier=True, boost=boost).fit(x, y)            # soft targets are not labels
    with pytest.raises(AttributeError):
        make_hgb(PARAMS, boost=boost).fit(x, y).predict_proba(x)
    opt = hgb_options({"tail": {"enabled": True, "threshold": 0.6, "max_iter": 30, "min_samples_leaf": 20}})["tail"]
    tail, rec = fit_tail_classifier(x, y, opt, clean_weight=2.0, boost=boost)
    assert isinstance(tail, fusion.XGBoostTrees) and tail.classifier and rec["threshold"] == 0.6
    assert tail.predict_proba(x)[labels == 1, 1].mean() > 0.6


@pytest.mark.parametrize("device", DEVICES)
def test_pickling_keeps_predictions_and_to_cpu(problem, device, tmp_path):
    import joblib
    x, y = problem
    m = make_hgb(PARAMS, boost={"backend": "xgboost", "device": device}).fit(x, y)
    p = m.predict(x[:300])
    back = pickle.loads(pickle.dumps(m))
    assert back.predict_device == device and np.allclose(back.predict(x[:300]), p, atol=1e-6)
    joblib.dump({"format": 2, "stage1": m, "tail": None}, tmp_path / "m.joblib", compress=3)
    loaded = joblib.load(tmp_path / "m.joblib")["stage1"]
    assert np.allclose(loaded.predict(x[:300]), p, atol=1e-6)
    models = {"stage1": m, "stage2": make_hgb(PARAMS, boost={"backend": "xgboost", "device": device}).fit(x, y)}
    cpu_models(models)
    assert all(v.predict_device == "cpu" for v in models.values())
    assert pickle.loads(pickle.dumps(models["stage1"])).predict_device == "cpu"
    assert np.allclose(models["stage1"].predict(x[:300]), p, atol=1e-5)      # same trees on either device
    with pytest.raises(RuntimeError):
        fusion.XGBoostTrees(PARAMS, device="cpu").predict(x[:3])


# ==========================================================================
# the fusion fit and the calibration
def test_fit_hgb_with_the_xgboost_backend(design_problem):
    design, targets, groups = design_problem
    meta_s, est_s = fit_hgb(design, targets, groups, options=SMALL_HGB)
    meta_x, est_x = fit_hgb(design, targets, groups, options={**SMALL_HGB, "backend": "xgboost", "device": "cpu"})
    assert "boost_backend" not in meta_s and isinstance(est_x, fusion.XGBoostTrees)
    bb = meta_x["boost_backend"]
    assert bb["backend"] == "xgboost" and bb["device"] == "cpu" and bb["xgboost_version"] == xgb.__version__
    assert len(meta_x["grid"]) == len(meta_s["grid"]) == 4            # 2 clean weights x 2 numbers of rounds
    x = np.concatenate([np.stack([d[k] for k in meta_x["names"]], 1) for d in design])
    y = np.concatenate(targets)
    assert np.corrcoef(est_x.predict(x), y)[0, 1] > 0.8
    assert np.corrcoef(est_x.predict(x), est_s.predict(x))[0, 1] > 0.95


@pytest.mark.parametrize("device", DEVICES)
def test_calibration_with_upgrades_saves_cpu_models(contaminated_samples, tmp_path, device):
    half = lambda a: np.ascontiguousarray(a[::2, ::2])
    images = [half(s["mixture"]) for s in contaminated_samples]
    legacy = [half(s["severity_abs"]) for s in contaminated_samples]
    sources = ["coffee", "rocket", "astronaut", "chelsea", "motorcycle", "dead_leaves"]
    stage = {"max_iter": 30, "min_samples_leaf": 20}
    hgb = {**SMALL_HGB, "backend": "xgboost", "device": device, "n_jobs": 2,
           "stack": {"enabled": True, **stage}, "tail": {"enabled": True, **stage}, "quantile_map": {"enabled": True}}
    cfg = load_config(None, {"severity": {"cv_Cs": [0.03], "cv_jobs": 1, "pixels_per_image": 800, "hgb": hgb}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, _ = calibrate(images, legacy, cfg, verbose=False, groups=sources)
    tag = model_tag(FAMILY_NAMES, True)
    assert cal.hgb[tag]["boost_backend"]["device"] == device
    models = cal.hgb_models(tag)
    assert {"stage1", "stage2", "tail"} <= set(models)
    assert all(isinstance(m, fusion.XGBoostTrees) for m in models.values())
    cal.to_json(tmp_path / "cal.json")
    back = SeverityCalibration.from_json(tmp_path / "cal.json")
    loaded = back.hgb_models(tag)
    assert all(isinstance(m, fusion.XGBoostTrees) and m.predict_device == "cpu" for m in loaded.values())
    from rsgar.severity.fusion import SeverityEstimator
    est_cfg = {**cfg["severity"], "fusion_model": "hgb"}
    s_mem = SeverityEstimator(est_cfg, cal).analyze(images[0]).S
    s_disk = SeverityEstimator(est_cfg, back).analyze(images[0]).S
    assert s_mem.shape == images[0].shape[:2] and np.allclose(s_mem, s_disk, atol=1e-4)


@needs_gpu
def test_gpu_model_predicts_on_the_cpu_when_the_gpu_fails(problem, monkeypatch):
    x, y = problem
    m = make_hgb(PARAMS, boost={"backend": "xgboost", "device": "cuda"}).fit(x, y)
    p = m.predict(x[:200])

    def broken(*a, **k):
        raise RuntimeError("no device")

    monkeypatch.setattr(m._booster, "predict", broken)
    with pytest.warns(UserWarning, match="using the CPU"):
        q = m.predict(x[:200])
    assert m.predict_device == "cpu" and np.allclose(p, q, atol=1e-5)
