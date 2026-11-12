"""Severity-estimator upgrades of the gradient-boosted fusion (plan step 6).

Multi-scale Laplacian / LoG filter-bank columns, the stacked second stage (out-of-fold training), the
tail-aware objective, the quantile map after the guided filter, the pair-target switch of the calibration,
source-grouped folds everywhere, persistence of the new calibration fields, the streaming feature cache, and
backward compatibility: the default calibration shipped at commit b96286f (read from git, since a recalibration
installs its own calibration as the package default) must give the severity maps it gave before any of this
existed (reference captured at that commit, plus a direct comparison with that commit's package).
"""

import copy
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import pytest
import yaml

import rsgar.calibration as calibration
from rsgar.calibration import (FeatureCache, calibrate, effective_pixels_per_image, normalization_step,
                               resolve_cache_mode, resolve_targets)
from rsgar.config import load_config
from rsgar.features import FAMILY_NAMES
from rsgar.features import filter_bank as fbank
from rsgar.preprocessing import preprocess
from rsgar.severity import fusion
from rsgar.severity.fusion import (DEFAULT_CALIBRATION, HGB_DEFAULTS, SeverityCalibration, SeverityEstimator,
                                   apply_quantile_map, combine_tail, design_columns, enabled_upgrades, fit_hgb,
                                   fit_quantile_map, fit_supervised, fit_tail_classifier, fit_weighted,
                                   grouped_cv_splits, hgb_design_matrix, hgb_options, hgb_predict,
                                   install_calibration, make_hgb, model_tag, multiscale_guided_refine,
                                   severity_quality, stack_context_columns, stack_context_names, stack_raw_columns,
                                   stack_spec, stage2_matrix, structure_guide, tail_weighting)
from rsgar.severity_target import pair_severity_target

ROOT = Path(__file__).resolve().parents[1]
FULL = model_tag(FAMILY_NAMES, True)
REFERENCE = Path(__file__).with_name("reference") / "severity_reference_b96286f.npz"
REFERENCE_COMMIT = "b96286f3368b80b585e07b230b1f2560566204b4"      # HEAD before the upgrades were written
SOURCES = ["coffee", "rocket", "astronaut", "chelsea", "motorcycle", "dead_leaves"]
SMALL_HGB = {"max_leaf_nodes": [7], "max_iter": [20, 40], "clean_weight": [1, 4], "min_samples_leaf": [20]}
SMALL_STAGE = {"max_iter": 30, "min_samples_leaf": 20}
ALL_ON = {"filter_bank": {"enabled": True}, "stack": {"enabled": True, **SMALL_STAGE},
          "tail": {"enabled": True, **SMALL_STAGE}, "quantile_map": {"enabled": True}}


def _cfg(hgb=None, **severity):
    sev = {"cv_Cs": [0.03], "cv_jobs": 1, "pixels_per_image": 800, "hgb": {**SMALL_HGB, **(hgb or {})}, **severity}
    return load_config(None, {"severity": sev})


@pytest.fixture(scope="module")
def data(contaminated_samples):
    """Six 128 x 128 calibration pairs from six sources (half-resolution conftest samples)."""
    half = lambda a: np.ascontiguousarray(a[::2, ::2])
    return {"images": [half(s["mixture"]) for s in contaminated_samples],
            "transmissions": [half(s["transmission"]) for s in contaminated_samples],
            "legacy": [half(s["severity_abs"]) for s in contaminated_samples], "sources": list(SOURCES)}


@pytest.fixture(scope="module")
def upgraded(data):
    """Calibration with all four upgrades (legacy target), its config and the calls of FeatureCache.map."""
    cfg = _cfg(ALL_ON)
    calls = []
    original = FeatureCache.map

    def spy(self, func, items, shared=None, desc=None):
        calls.append((func.__name__, items, shared))
        return original(self, func, items, shared, desc)

    FeatureCache.map = spy
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cal, cache = calibrate(data["images"], data["legacy"], cfg, verbose=False, groups=data["sources"])
    finally:
        FeatureCache.map = original
    return {"cal": cal, "cache": cache, "cfg": cfg, "calls": calls}


# ==========================================================================
# 1. multi-scale Laplacian / LoG filter bank
# ==========================================================================
def test_filter_bank_shapes_names_and_dtype(contaminated_samples):
    pp = preprocess(contaminated_samples[0]["mixture"])
    cols = fbank.extract(pp)
    names = fbank.column_names()
    assert list(cols) == names and len(names) == 4 * 6 + 3 * 2          # 6 maps per sigma + 2 ratios per scale pair
    assert len(set(names)) == len(names) and all(fbank.is_filter_bank_column(n) for n in names)
    for v in cols.values():
        assert v.shape == pp.shape and v.dtype == np.float32 and np.isfinite(v).all()
    for s in (1, 2, 4, 8):                                               # magnitudes and eigenvalues are non-negative
        for k in ("log", "log_energy", "grad", "st_major", "st_minor"):
            assert cols[f"fbank.{k}@{s}"].min() >= 0.0
        assert (cols[f"fbank.st_major@{s}"] >= cols[f"fbank.st_minor@{s}"] - 1e-6).all()
    assert fbank.extract(pp) is cols                                     # cached on the preprocessed image
    two = fbank.filter_bank(pp.lum_srgb, {"sigmas": [1.5, 3.0], "ratios": False})
    assert list(two) == fbank.column_names({"sigmas": [1.5, 3.0], "ratios": False}) and len(two) == 12
    assert not any("ratio" in n for n in two)


def test_filter_bank_is_scale_selective_and_flat_on_constants():
    yy, xx = np.mgrid[:96, :96].astype(np.float32)
    blob = lambda t: np.exp(-((yy - 48) ** 2 + (xx - 48) ** 2) / (2 * t * t)).astype(np.float32)
    for t in (2.0, 4.0):                 # the scale-normalised LoG of a Gaussian blob of width t peaks at sigma = t
        cols = fbank.filter_bank(blob(t))
        resp = {s: cols[f"fbank.log@{s}"][48, 48] for s in (1, 2, 4, 8)}
        assert max(resp, key=resp.get) == t, resp
    flat = fbank.filter_bank(np.full((64, 64), 0.4, np.float32))
    assert np.allclose(flat["fbank.gauss@4"], 0.4, atol=1e-5)
    for k in ("log", "log_energy", "grad", "st_major", "st_minor"):
        assert np.abs(flat[f"fbank.{k}@2"]).max() < 1e-5
    assert np.abs(flat["fbank.log_ratio@2/1"]).max() < 1e-3              # eps keeps the ratio defined: log(1) = 0


def test_filter_bank_ratios_rise_when_the_image_is_defocused(scenes):
    from rsgar.utils import gaussian, luminance
    lum = luminance(scenes["coffee"])
    sharp, blurred = fbank.filter_bank(lum), fbank.filter_bank(gaussian(lum, 2.0))
    for name in ("fbank.log_ratio@2/1", "fbank.grad_ratio@2/1", "fbank.log_ratio@4/2"):
        assert blurred[name].mean() > sharp[name].mean() + 0.1, name


def test_filter_bank_settings_are_validated():
    for bad in ([], [2.0, 1.0], [0.0, 1.0], [1.0, 1.0]):
        with pytest.raises(ValueError):
            fbank.settings({"sigmas": bad})
    with pytest.raises(ValueError):
        fbank.settings({"version": 99})
    with pytest.raises(ValueError):
        fbank.filter_bank(np.zeros((8, 8, 3), np.float32))
    assert fbank.settings(None)["sigmas"] == [1.0, 2.0, 4.0, 8.0]


def test_filter_bank_is_not_a_feature_family():
    """The five families (normalisation table, logistic models, RQ3 subsets) are untouched."""
    from rsgar.features import FAMILIES, SUBFEATURES
    assert FAMILY_NAMES == ("spatial", "edge", "contrast", "frequency", "color")
    assert "fbank" not in FAMILIES and "fbank" not in SUBFEATURES
    assert len(calibration.all_family_subsets()) == 31


# ==========================================================================
# 2. design columns stay consistent between fit and predict
# ==========================================================================
def test_design_columns_extra_is_appended_and_default_is_unchanged(upgraded):
    cache = upgraded["cache"]
    pp, feats, gate = cache.record(0)
    plain = design_columns(feats, gate, FAMILY_NAMES, True)
    assert len(plain) == 16 * 4 + 1 and "gate" in plain                 # 16 sub-features x (point, 2 contexts, rel) + gate
    extra = fbank.extract(pp)
    both = design_columns(feats, gate, FAMILY_NAMES, True, extra=extra)
    assert list(both) == list(plain) + list(extra)
    assert all(both[k] is plain[k] or np.array_equal(both[k], plain[k]) for k in plain)
    with pytest.raises(ValueError, match="clash"):
        design_columns(feats, gate, FAMILY_NAMES, True, extra={"gate": gate})


def test_calibration_stores_the_column_list_it_was_fitted_on(upgraded):
    cal, cache = upgraded["cal"], upgraded["cache"]
    meta = cal.hgb[FULL]
    assert meta["names"] == cal.models[FULL]["names"] + fbank.column_names(meta["filter_bank"])
    assert cal.models[FULL]["names"] == list(design_columns(*cache.record(0)[1:], FAMILY_NAMES, True))   # logistic: families only
    assert meta["filter_bank"]["sigmas"] == [1.0, 2.0, 4.0, 8.0] and meta["filter_bank"]["version"] == fbank.VERSION
    models = cal.hgb_models(FULL)
    assert models["stage1"].n_features_in_ == len(meta["names"]) == 65 + 30
    assert models["stage2"].n_features_in_ == len(meta["stack"]["names"])
    assert models["tail"].n_features_in_ == len(meta["stack"]["names"])  # the classifier reads the last-stage design
    pp, feats, gate = cache.record(1)
    x1 = hgb_design_matrix(meta, feats, gate, pp, FAMILY_NAMES, True)
    assert x1.shape == (gate.size, len(meta["names"])) and x1.dtype == np.float32
    bank = fbank.extract(pp, meta["filter_bank"])
    j = meta["names"].index("fbank.log_energy@4")
    assert np.array_equal(x1[:, j], bank["fbank.log_energy@4"].ravel())  # by name, not by position
    with pytest.raises(KeyError, match="cannot be built"):
        hgb_design_matrix({**meta, "names": meta["names"] + ["fbank.unknown@3"]}, feats, gate, pp, FAMILY_NAMES, True)
    with pytest.raises(ValueError, match="preprocessed image"):
        hgb_design_matrix(meta, feats, gate, None, FAMILY_NAMES, True)
    other = {**meta, "filter_bank": {**meta["filter_bank"], "sigmas": [1.0, 3.0]}}     # settings and names disagree
    with pytest.raises(KeyError):
        hgb_design_matrix(other, feats, gate, pp, FAMILY_NAMES, True)


def test_calibration_design_rows_equal_prediction_design_rows(upgraded):
    """The sampled training rows are rows of the matrix that prediction builds (fit/predict consistency)."""
    cal, cache, calls = upgraded["cal"], upgraded["cache"], upgraded["calls"]
    meta = cal.hgb[FULL]
    pix = [c for c in calls if c[0] == "_pass_design"][0][1]
    shared = {"families": {True: tuple(FAMILY_NAMES)}, "ctx": tuple(meta["ctx_sigmas"]),
              "gated": fusion.GATED_FAMILIES_DEFAULT, "filter_bank": meta["filter_bank"]}
    pp, feats, gate = cache.record(2)
    cols, bank = calibration._pass_design((pp, feats, gate), pix[2], shared)
    row = {**cols[True], **bank}
    x1 = hgb_design_matrix(meta, feats, gate, pp, FAMILY_NAMES, True)
    assert np.array_equal(np.stack([row[n] for n in meta["names"]], 1), x1[pix[2]])
    # a subset model's design is a selection of these columns, identical to building it on its own
    for fams in (("edge",), ("spatial", "color"), ("contrast", "frequency", "color")):
        own = design_columns(feats, gate, fams, True, tuple(meta["ctx_sigmas"]))
        picked = calibration._select_design(cols[True], fams)
        assert list(picked) == list(own) and all(np.array_equal(picked[k], own[k].ravel()[pix[2]]) for k in own)


# ==========================================================================
# 3. stacked second stage
# ==========================================================================
def test_stack_context_columns_shapes_and_meaning():
    s1 = np.zeros((64, 64), np.float32)
    s1[20:40, 20:40] = 0.8
    cols = stack_context_columns(s1, (2.0, 8.0))
    assert list(cols) == stack_context_names((2.0, 8.0)) == [
        "s1", "s1@mean2", "s1@max2", "s1@grad2", "s1@mean8", "s1@max8", "s1@grad8", "s1@image_mean", "s1@image_p90"]
    for v in cols.values():
        assert v.shape == s1.shape and v.dtype == np.float32
    assert cols["s1@max2"][18, 30] == pytest.approx(0.8) and cols["s1@max2"][15, 30] == 0.0   # 5 x 5 window
    assert cols["s1@max8"][12, 30] == pytest.approx(0.8)                                       # 17 x 17 window
    assert cols["s1@mean2"][30, 30] == pytest.approx(0.8, abs=1e-3) and 0.3 < cols["s1@mean2"][20, 30] < 0.5
    assert cols["s1@grad2"][20, 30] > 10 * cols["s1@grad2"][30, 30]                            # edge of the block
    assert np.allclose(cols["s1@image_mean"], s1.mean()) and np.allclose(cols["s1@image_p90"], np.percentile(s1, 90))
    assert "s1@image_mean" not in stack_context_columns(s1, (2.0,), image_stats=False)
    clipped = stack_context_columns(np.full((16, 16), 1.7, np.float32), (2.0,))["s1"]
    assert clipped.max() == 1.0                                                                # first-stage map is clipped
    with pytest.raises(ValueError):
        stack_context_columns(np.zeros((4, 4, 3)))


def test_stack_raw_column_selection():
    names = ["spatial.veil_floor", "spatial.veil_floor@8", "spatial.veil_floor@rel", "color.specular_veil", "gate",
             "fbank.log@2"]
    assert stack_raw_columns("base", names) == ["spatial.veil_floor", "color.specular_veil", "gate"]
    assert stack_raw_columns("all", names) == names and stack_raw_columns("none", names) == []
    assert stack_raw_columns(["gate", "fbank.log@2"], names) == ["gate", "fbank.log@2"]
    with pytest.raises(ValueError):
        stack_raw_columns(["nope"], names)
    with pytest.raises(ValueError):
        stack_raw_columns("some", names)
    spec = stack_spec({"sigmas": [2.0, 4.0], "raw_columns": "base"}, names)
    assert spec["names"] == stack_context_names([2.0, 4.0]) + ["raw:spatial.veil_floor", "raw:color.specular_veil", "raw:gate"]
    x1 = np.arange(5 * 5 * len(names), dtype=np.float32).reshape(25, len(names))
    x2 = stage2_matrix(spec, np.full((5, 5), 0.5, np.float32), x1, names)
    assert x2.shape == (25, len(spec["names"])) and np.array_equal(x2[:, -3:], x1[:, [0, 3, 4]])
    with pytest.raises(ValueError, match="column list"):
        stage2_matrix({**spec, "names": spec["names"][:-1]}, np.zeros((5, 5), np.float32), x1, names)


def test_second_stage_is_trained_on_out_of_fold_first_stage_maps(upgraded, data):
    """Every first-stage map that feeds a second-stage training row comes from a model fitted without that
    image's source – for the deployed second stage and for every fold pipeline (nested)."""
    cal, calls = upgraded["cal"], upgraded["calls"]
    sources = data["sources"]
    log = cal.cv_log
    outer = [e for e in log if "outer folds" in e["purpose"]]
    assert len(outer) == 3
    stack_calls = [c for c in calls if c[0] == "_pass_stack_rows"]
    assert len(stack_calls) == 1
    _, items, shared = stack_calls[0]
    models = shared["models"]
    assert len(models) == 3 + 3 * 3 and len({id(m) for m in models.values()}) == 12     # 3 outer + 3 x 3 inner fits
    assert id(cal.hgb_estimators[FULL]) not in {id(m) for m in models.values()}         # never the all-data model
    n_inner = 0
    for i, (pix, wants) in enumerate(items):
        keys = dict(wants)
        (kind, f_own) = keys.pop("final")
        assert kind == "outer" and sources[i] in outer[f_own]["val_groups"]             # deployed stage 2: outer OOF
        assert sources[i] not in outer[f_own]["train_groups"]
        assert set(keys) == {0, 1, 2} - {f_own}                                          # one row set per other fold
        for f, (kind, f2, g) in keys.items():
            inner = [e for e in log if f"inner folds of outer fold {f} " in e["purpose"]]
            assert kind == "inner" and f2 == f and sources[i] in inner[g]["val_groups"]
            assert sources[i] not in inner[g]["train_groups"]
            # the inner model was fitted inside the training part of outer fold f: nothing of fold f at all
            assert not set(inner[g]["train_groups"]) & set(outer[f]["val_groups"])
            assert set(inner[g]["train_groups"]) | set(inner[g]["val_groups"]) == set(outer[f]["train_groups"])
            n_inner += 1
    assert n_inner == 6 * 2
    # the out-of-fold map really differs from the in-sample map of the all-data model
    cache, meta = upgraded["cache"], cal.hgb[FULL]
    pp, feats, gate = cache.record(0)
    x1 = hgb_design_matrix(meta, feats, gate, pp, FAMILY_NAMES, True)
    in_sample = cal.hgb_estimators[FULL].predict(x1)
    oof = models[("outer", [k for k, e in enumerate(outer) if sources[0] in e["val_groups"]][0])].predict(x1)
    assert np.abs(in_sample - oof).mean() > 1e-3
    assert meta["stack"]["cv_folds"] == [3, 3, 3] and "out-of-fold" in meta["stack"]["training"]


def test_stacking_needs_enough_sources(data):
    cfg = _cfg({"stack": {"enabled": True, **SMALL_STAGE}})
    two = ["a", "a", "a", "b", "b", "b"]                                 # outer training parts hold one source each
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="stacking needs"):
            calibrate(data["images"], data["legacy"], cfg, verbose=False, groups=two)


def test_pipeline_parts_and_run_time_switches(upgraded):
    cal, cache = upgraded["cal"], upgraded["cache"]
    meta, models = cal.hgb[FULL], cal.hgb_models(FULL)
    pp, feats, gate = cache.record(3)
    parts = hgb_predict(meta, models, feats, gate, pp, FAMILY_NAMES, True, parts=True)
    assert list(parts) == ["stage1", "stacked", "tail", "final"] and parts["final"] is parts["tail"]
    for v in parts.values():
        assert v.shape == gate.shape and v.dtype == np.float32
    x1 = hgb_design_matrix(meta, feats, gate, pp, FAMILY_NAMES, True)
    assert np.allclose(parts["stage1"].ravel(), models["stage1"].predict(x1), atol=1e-6)
    x2 = stage2_matrix(meta["stack"], parts["stage1"], x1, meta["names"])
    assert np.allclose(parts["stacked"].ravel(), models["stage2"].predict(x2), atol=1e-6)
    assert (parts["tail"] >= np.clip(parts["stacked"], 0, 1) - 1e-6).all()            # the tail step only lifts
    no_tail = hgb_predict(meta, models, feats, gate, pp, FAMILY_NAMES, True, use_tail=False)
    assert np.array_equal(no_tail, parts["stacked"])
    first_only = hgb_predict(meta, models, feats, gate, pp, FAMILY_NAMES, True, use_stack=False, use_tail=False)
    assert np.array_equal(first_only, parts["stage1"])
    # through the estimator
    img = upgraded["cache"].images[3]
    full = SeverityEstimator({"fusion_model": "hgb"}, cal).analyze(img)
    assert np.allclose(full.S_raw, np.clip(parts["final"], 0, 1), atol=1e-6) and full.weights == {"hgb": 1.0}
    plain = SeverityEstimator({"fusion_model": "hgb", "use_stack": False, "use_tail": False,
                               "use_quantile_map": False}, cal).analyze(img)
    assert np.allclose(plain.S_raw, np.clip(parts["stage1"], 0, 1), atol=1e-6)
    assert not np.allclose(plain.S_raw, full.S_raw, atol=1e-3)
    logistic = SeverityEstimator({"fusion_model": "logistic"}, cal).analyze(img)     # logistic path knows no upgrades
    assert set(logistic.weights) <= set(cal.models[FULL]["names"])


# ==========================================================================
# 4. tail-aware objective
# ==========================================================================
def test_combine_tail_only_lifts_and_respects_the_operating_points():
    tail = {"p_lo": 0.3, "p_hi": 0.7, "level": 0.85}
    s = np.array([0.1, 0.5, 0.9, 0.2, 0.2, 0.2], np.float32)
    p = np.array([0.0, 0.3, 0.5, 0.5, 0.7, 1.0], np.float32)
    out = combine_tail(s, p, tail)
    assert out.dtype == np.float32 and (out >= s).all()
    assert out[0] == s[0] and out[1] == s[1]                             # p <= p_lo: untouched
    assert out[2] == s[2]                                                # already above the level: untouched
    assert out[3] == pytest.approx(0.2 + 0.5 * (0.85 - 0.2))             # smoothstep(0.5) = 0.5
    assert out[4] == pytest.approx(0.85) and out[5] == pytest.approx(0.85)
    grid = combine_tail(np.full(101, 0.3, np.float32), np.linspace(0, 1, 101), tail)
    assert (np.diff(grid) >= -1e-7).all()                                # monotone in the probability
    lifted = combine_tail(np.linspace(0, 1, 101).astype(np.float32), np.full(101, 0.6), tail)
    assert (np.diff(lifted) > 0).all()                                   # and it keeps the regressor's ranking


def test_sample_weights_keep_the_clean_weight_and_add_the_high_weight():
    """A feature-less problem: the fit is the weighted mean, so the weights can be read off the prediction."""
    params = {"max_leaf_nodes": 3, "learning_rate": 0.3, "max_iter": 60, "min_samples_leaf": 5, "l2_regularization": 0.0}
    x = np.zeros((1000, 1), np.float32)
    y = np.r_[np.full(500, 0.0), np.full(500, 0.9)]                      # half clean (< 0.1), half High (>= 0.6)
    pred = lambda **kw: float(fit_weighted(make_hgb(params), x, y, **kw).predict(x[:1])[0])
    assert pred() == pytest.approx(0.45, abs=5e-3)
    assert pred(clean_weight=4) == pytest.approx(0.9 / 5, abs=5e-3)                       # existing FP weighting
    assert pred(clean_weight=4, high_weight=3, high_thr=0.6) == pytest.approx(3 * 0.9 / 7, abs=5e-3)
    assert pred(clean_weight=4, high_weight=3, high_thr=0.95) == pytest.approx(0.9 / 5, abs=5e-3)   # nothing is High
    assert pred(clean_weight=2.5, high_weight=1.5) == pytest.approx(1.5 * 0.9 / 4, abs=5e-3)        # sample_weight path
    for bad in ({"clean_weight": 0}, {"high_weight": -1}):
        with pytest.raises(ValueError):
            pred(**bad)
    # mid-range pixels keep weight 1
    y2 = np.r_[np.full(500, 0.3), np.full(500, 0.9)]
    assert float(fit_weighted(make_hgb(params), x, y2, 4, 3, 0.6).predict(x[:1])[0]) == pytest.approx(
        (0.3 + 3 * 0.9) / 4, abs=5e-3)


def test_tail_weighting_is_off_unless_requested():
    assert tail_weighting(hgb_options(None)) == (1.0, 0.60)
    assert tail_weighting(hgb_options({"tail": {"enabled": True}})) == (1.0, 0.60)        # classifier mode: no weights
    assert tail_weighting(hgb_options({"tail": {"enabled": True, "mode": "weights", "threshold": 0.5}})) == (3.0, 0.5)
    assert tail_weighting(hgb_options({"tail": {"enabled": True, "mode": "both", "high_weight": 2}})) == (2.0, 0.60)
    assert tail_weighting(hgb_options({"tail": {"enabled": False, "mode": "weights"}}))[0] == 1.0
    with pytest.raises(ValueError):
        hgb_options({"tail": {"mode": "focal"}})


@pytest.fixture(scope="module")
def tail_problem():
    """12 'images' from 4 sources: severity is High where two cues agree, with heavy label noise elsewhere."""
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


def test_tail_classifier_fit_and_record(tail_problem):
    design, targets, _ = tail_problem
    x = np.concatenate([np.stack([d[k] for k in ("a", "b", "noise")], 1) for d in design])
    y = np.concatenate(targets)
    opt = hgb_options({"tail": {"enabled": True, "threshold": 0.6, **SMALL_STAGE}})["tail"]
    clf, rec = fit_tail_classifier(x, y, opt, clean_weight=4.0)
    assert rec["mode"] == "classifier" and rec["threshold"] == 0.6 and rec["clean_weight"] == 4.0
    assert rec["level"] == pytest.approx(float(y[y >= 0.6].mean())) and (rec["p_lo"], rec["p_hi"]) == (0.3, 0.7)
    assert rec["high_share"] == pytest.approx(float((y >= 0.6).mean()))
    p = clf.predict_proba(x)[:, 1]
    assert p[y >= 0.6].mean() > 0.8 and p[y < 0.1].mean() < 0.1
    assert fit_tail_classifier(x, np.minimum(y, 0.5), opt) == (None, None)          # no High pixel: nothing to fit
    assert fit_tail_classifier(x, np.maximum(y, 0.7), opt) == (None, None)
    assert fit_tail_classifier(x, y, {**opt, "level": 0.7})[1]["level"] == 0.7
    with pytest.raises(ValueError):
        fit_tail_classifier(x, y, {**opt, "p_lo": 0.8, "p_hi": 0.7})


def test_fit_hgb_records_tail_weights_and_default_is_unweighted(tail_problem):
    design, targets, groups = tail_problem
    plain, est0 = fit_hgb(design, targets, groups, options=SMALL_HGB)
    weighted, est1 = fit_hgb(design, targets, groups, options={
        **SMALL_HGB, "clean_weight": [1], "tail": {"enabled": True, "mode": "weights", "high_weight": 4, "threshold": 0.6}})
    assert "high_weight" not in plain and weighted["high_weight"] == 4.0 and weighted["high_threshold"] == 0.6
    x = np.concatenate([np.stack([d[k] for k in plain["names"]], 1) for d in design])
    y = np.concatenate(targets)
    ref, _ = fit_hgb(design, targets, groups, options={**SMALL_HGB, "clean_weight": [1]})
    _, est_ref = fit_hgb(design, targets, groups, options={**SMALL_HGB, "clean_weight": [1],
                                                           "tail": {"enabled": True, "mode": "classifier"}})
    # classifier mode leaves the regressor fit untouched; weights raise the estimate of the noisy non-High pixels
    _, est_unw = fit_hgb(design, targets, groups, options={**SMALL_HGB, "clean_weight": [1]})
    assert np.array_equal(est_ref.predict(x), est_unw.predict(x))
    mid = (y > 0.1) & (y < 0.6)
    assert est1.predict(x)[mid].mean() >= est_unw.predict(x)[mid].mean()


def test_calibrated_tail_record_and_threshold_default(upgraded):
    meta = upgraded["cal"].hgb[FULL]
    tail = meta["tail"]
    assert tail["mode"] == "classifier" and tail["threshold"] == 0.60     # = regimes.tau2 of the config
    assert tail["clean_weight"] == meta["clean_weight"] and tail["input"] == "second-stage design"
    assert 0.6 <= tail["level"] <= 1.0 and "high_weight" not in tail and "high_weight" not in meta
    assert meta["upgrades"] == ["filter_bank", "stack", "tail", "quantile_map"]


def test_tail_threshold_follows_the_regime_threshold(data):
    cfg = _cfg({"tail": {"enabled": True, **SMALL_STAGE}}, regimes={"tau1": 0.25, "tau2": 0.5, "delta": 0.08})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, _ = calibrate(data["images"], data["legacy"], cfg, verbose=False, groups=data["sources"])
    meta = cal.hgb[FULL]
    assert meta["tail"]["threshold"] == 0.5 and meta["tail"]["input"] == "first-stage design"
    assert "stack" not in meta and "quantile_map" not in meta and meta["upgrades"] == ["tail"]
    assert set(cal.hgb_extra[FULL]) == {"tail"}
    assert cal.hgb_models(FULL)["tail"].n_features_in_ == len(meta["names"]) == 65     # no filter bank here


# ==========================================================================
# 5. quantile map
# ==========================================================================
def test_quantile_map_is_monotone_bounded_and_matches_the_target_distribution():
    rng = np.random.default_rng(0)
    target = np.r_[np.zeros(4000), rng.beta(2, 2, 6000)]                 # 40 % clean, the rest spread to 1
    pred = np.clip(0.15 + 0.45 * target + rng.normal(0, 0.05, target.size), 0, 1)   # compressed, offset estimate
    qm = fit_quantile_map(pred, target, 101)
    x, y = np.asarray(qm["x"]), np.asarray(qm["y"])
    assert (np.diff(x) > 0).all() and (np.diff(y) >= 0).all()            # strictly increasing knots, monotone values
    assert x[0] == 0.0 and x[-1] == 1.0 and y[0] == 0.0 and y[-1] == 1.0 and qm["n_pixels"] == target.size
    grid = np.linspace(0, 1, 2001).astype(np.float32)
    mapped_grid = apply_quantile_map(grid, qm)
    assert mapped_grid.dtype == np.float32 and (np.diff(mapped_grid) >= 0).all()
    assert mapped_grid.min() >= 0.0 and mapped_grid.max() <= 1.0
    mapped = apply_quantile_map(pred, qm)
    probs = np.linspace(0.02, 0.98, 49)
    assert np.abs(np.quantile(mapped, probs) - np.quantile(target, probs)).max() < 0.02    # distributions match
    assert np.quantile(pred, 0.95) < np.quantile(target, 0.95) - 0.2                        # ... which they did not
    assert (mapped >= 0.6).mean() == pytest.approx((target >= 0.6).mean(), abs=0.01)        # the High tail is back
    order = np.argsort(pred, kind="stable")
    assert (np.diff(mapped[order]) >= 0).all()                           # ranking is never inverted
    # strength blends with the identity and stays monotone
    assert np.array_equal(apply_quantile_map(pred, qm, 0.0), np.clip(pred, 0, 1).astype(np.float32))
    half = apply_quantile_map(grid, qm, 0.5)
    assert np.allclose(half, 0.5 * grid + 0.5 * mapped_grid, atol=1e-6) and (np.diff(half) >= 0).all()
    assert np.array_equal(apply_quantile_map(grid, {**qm, "strength": 0.5}), half)          # stored strength
    with pytest.raises(ValueError):
        apply_quantile_map(grid, qm, 1.5)


def test_quantile_map_edge_cases():
    const = fit_quantile_map(np.full(50, 0.3), np.linspace(0, 1, 50), 21)       # tied predictions: one knot, mean target
    assert const["x"] == [0.0, 0.3, 1.0] and const["y"][1] == pytest.approx(0.5)
    zeros = fit_quantile_map(np.r_[np.zeros(60), np.linspace(0.1, 0.5, 40)], np.r_[np.zeros(80), np.full(20, 0.9)], 51)
    assert (np.diff(zeros["x"]) > 0).all() and (np.diff(zeros["y"]) >= 0).all()
    assert apply_quantile_map(np.array([0.0, 0.5, 1.0]), zeros).tolist() == pytest.approx([0.0, 0.9, 1.0], abs=1e-6)
    assert json.loads(json.dumps(zeros)) == zeros                                # plain floats: JSON-serialisable
    ident = fit_quantile_map(np.linspace(0, 1, 500), np.linspace(0, 1, 500))
    assert np.allclose(apply_quantile_map(np.linspace(0, 1, 77), ident), np.linspace(0, 1, 77), atol=1e-3)
    with pytest.raises(ValueError):
        fit_quantile_map(np.zeros(3), np.zeros(4))


def test_quantile_map_is_applied_after_the_guided_filter(upgraded):
    cal, cfg = upgraded["cal"], upgraded["cfg"]
    qm = cal.hgb[FULL]["quantile_map"]
    assert (np.diff(qm["x"]) > 0).all() and (np.diff(qm["y"]) >= 0).all() and qm["strength"] == 1.0
    assert "out-of-fold" in qm["fitted_on"] and qm["guided_filter"] == {"radii": [4, 8, 16], "eps": 1e-3}
    assert qm["n_pixels"] == 6 * 800                                     # the calibration pixel sample of every image
    img = upgraded["cache"].images[4]
    on = SeverityEstimator({"fusion_model": "hgb"}, cal).analyze(img)
    off = SeverityEstimator({"fusion_model": "hgb", "use_quantile_map": False}, cal).analyze(img)
    assert np.array_equal(on.S_raw, off.S_raw)                           # the raw map is the same ...
    guided = multiscale_guided_refine(on.S_raw, structure_guide(on.pp), (4, 8, 16), 1e-3)
    assert np.array_equal(off.S, guided)
    assert np.array_equal(on.S, apply_quantile_map(guided, qm))          # ... the map acts on the guided output
    assert not np.allclose(on.S, off.S, atol=1e-3)
    zero = SeverityEstimator({"fusion_model": "hgb", "quantile_map_strength": 0.0}, cal).analyze(img)
    assert np.array_equal(zero.S, off.S)
    half = SeverityEstimator({"fusion_model": "hgb", "quantile_map_strength": 0.5}, cal).analyze(img)
    assert np.allclose(half.S, 0.5 * off.S + 0.5 * on.S, atol=1e-6)
    assert np.array_equal(SeverityEstimator({"fusion_model": "logistic"}, cal).analyze(img).S,
                          SeverityEstimator({"fusion_model": "logistic", "use_quantile_map": False}, cal).analyze(img).S)


def test_out_of_fold_report(upgraded):
    oof = upgraded["cal"].hgb[FULL]["oof"]
    assert oof["n_folds"] == 3 and oof["high_threshold"] == 0.60 and "without its source" in oof["protocol"]
    for key in ("stage1", "stacked", "tail", "final", "guided", "quantile_mapped"):
        q = oof[key]
        assert q["n_images"] == 6 and q["n_pixels"] == 6 * 800
        assert -1.0 <= q["plcc_image_mean"] <= 1.0 and 0.0 <= q["fp_clean"] <= 1.0 and 0.0 <= q["high_recall"] <= 1.0
    assert oof["tail"]["high_recall"] >= oof["stacked"]["high_recall"]    # the tail step only lifts
    assert json.loads(json.dumps(oof)) == oof


def test_calibration_reports_the_out_of_fold_quality_and_an_unselected_upgraded_model(upgraded, capsys):
    """`auto` follows the first-stage learner comparison, so an upgraded model that lost it must be announced."""
    meta = upgraded["cal"].hgb[FULL]
    q = calibration.oof_summary(meta)
    assert q["stage"] == "quantile_mapped" and q["fp_clean"] == meta["oof"]["quantile_mapped"]["fp_clean"]
    assert calibration.oof_summary({"oof": {"stage1": {}, "guided": {"fp_clean": 0.5}}}) == {"stage": "guided",
                                                                                              "fp_clean": 0.5}
    assert calibration.oof_summary({"names": []}) is None
    calibration._report_hgb_upgrades(FULL, {**meta, "selected": True}, True)
    out = capsys.readouterr().out
    assert "out-of-fold (quantile_mapped)" in out and "quantile_map" in out and "not selected" not in out
    calibration._report_hgb_upgrades(FULL, {**meta, "selected": False}, True)
    assert "fusion_model: hgb" in capsys.readouterr().out
    with pytest.warns(UserWarning, match="fusion_model: hgb"):
        calibration._report_hgb_upgrades(FULL, {**meta, "selected": False}, False)
    with warnings.catch_warnings():                                       # nothing to say without upgrades
        warnings.simplefilter("error")
        calibration._report_hgb_upgrades(FULL, {"upgrades": [], "selected": False}, False)
        calibration._report_hgb_upgrades(FULL, {"upgrades": [], "selected": False}, True)
    assert capsys.readouterr().out == ""


def test_severity_quality_definitions():
    t = [np.array([0.0, 0.05, 0.7, 0.9]), np.array([0.3, 0.3, 0.3, 0.3]), np.array([0.0, 0.2, 0.65, 1.0])]
    p = [np.array([0.2, 0.1, 0.65, 0.5]), np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.0, 0.2, 0.65, 1.0])]
    q = severity_quality(p, t, 0.6)
    assert q["n_images"] == 3 and q["n_plcc_images"] == 2 and q["n_pixels"] == 12       # constant target: no PLCC
    assert q["plcc_image_mean"] == pytest.approx((np.corrcoef(p[0], t[0])[0, 1] + 1.0) / 2)
    assert q["fp_clean"] == pytest.approx(1 / 3)                         # clean: 0, 0.05, 0 -> estimate 0.2 > 0.17 once
    assert q["high_recall"] == pytest.approx(3 / 4)                      # High targets 0.7, 0.9, 0.65, 1.0
    assert q["high_precision"] == pytest.approx(1.0)
    assert np.isnan(severity_quality([np.zeros(3)], [np.zeros(3)])["high_recall"])


# ==========================================================================
# 6. persistence of the new calibration fields
# ==========================================================================
def test_round_trip_of_the_upgraded_calibration(upgraded, tmp_path):
    cal = upgraded["cal"]
    src = tmp_path / "data" / "severity_calibration.json"
    cal.to_json(src)
    blob = src.parent / "severity_calibration.hgb-gate.joblib"
    assert sorted(p.name for p in src.parent.iterdir()) == [blob.name, src.name]         # still one file per model
    payload = joblib.load(blob)
    assert payload["format"] == 2 and set(payload) == {"format", "stage1", "stage2", "tail"}
    doc = json.loads(src.read_text())
    assert doc["target"] == "legacy" and doc["cv_log"] and "train_groups" not in doc["cv_log"][0]
    stored = doc["hgb_models"][FULL]
    for key in ("filter_bank", "stack", "tail", "quantile_map", "oof", "upgrades", "names", "target"):
        assert stored[key] == cal.hgb[FULL][key], key
    assert stored["file"] == blob.name and stored["target"] == "legacy"

    dst = tmp_path / "package" / "default_calibration.json"
    assert {p.name for p in install_calibration(src, dst)} == {dst.name, blob.name}
    back = SeverityCalibration.from_json(dst)
    assert back.target == "legacy" and len(back.cv_log) == len(cal.cv_log)
    assert back.hgb[FULL]["quantile_map"] == cal.hgb[FULL]["quantile_map"]
    assert back.hgb_required_models(FULL) == ["stage2", "tail"] and set(back.hgb_models(FULL)) == {"stage1", "stage2", "tail"}
    for img in upgraded["cache"].images[:2]:
        a = SeverityEstimator({"fusion_model": "hgb"}, cal).analyze(img)
        b = SeverityEstimator({"fusion_model": "hgb"}, back).analyze(img)
        assert np.array_equal(a.S, b.S) and np.array_equal(a.S_raw, b.S_raw)
    again = tmp_path / "again" / "severity_calibration.json"                              # save what was loaded
    back.to_json(again)
    assert json.loads(again.read_text())["hgb_models"][FULL]["stack"] == stored["stack"]
    assert set(joblib.load(again.parent / blob.name)) == {"format", "stage1", "stage2", "tail"}


def test_missing_second_stage_falls_back_to_logistic(upgraded, tmp_path):
    cal = upgraded["cal"]
    src = tmp_path / "severity_calibration.json"
    cal.to_json(src)
    blob = src.parent / "severity_calibration.hgb-gate.joblib"
    payload = joblib.load(blob)
    joblib.dump({"format": 2, "stage1": payload["stage1"], "tail": payload["tail"]}, blob)   # stage 2 lost
    broken = SeverityCalibration.from_json(src)
    with pytest.warns(UserWarning, match="lacks the fitted"):
        assert broken.hgb_estimator(FULL) is None
    assert broken.hgb_models(FULL) is None
    assert SeverityEstimator({"fusion_model": "hgb"}, broken).resolve_fusion_model() == "logistic"
    joblib.dump(payload["stage1"], blob)                                                     # a bare first stage
    with pytest.warns(UserWarning, match="lacks the fitted"):
        assert SeverityCalibration.from_json(src).hgb_estimator(FULL) is None


def test_plain_calibration_is_written_in_the_old_format(data, tmp_path):
    """No upgrade enabled: bare estimator in the joblib file, no upgrade records, same pipeline as before."""
    cfg = _cfg()
    assert enabled_upgrades(hgb_options(cfg["severity"]["hgb"])) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, _ = calibrate(data["images"], data["legacy"], cfg, verbose=False, groups=data["sources"])
    meta = cal.hgb[FULL]
    assert not {"filter_bank", "stack", "tail", "quantile_map", "oof"} & set(meta) and meta["upgrades"] == []
    assert meta["names"] == cal.models[FULL]["names"] and cal.hgb_extra == {} and cal.target == "legacy"
    path = tmp_path / "severity_calibration.json"
    cal.to_json(path)
    est = joblib.load(path.parent / "severity_calibration.hgb-gate.joblib")
    assert not isinstance(est, dict) and hasattr(est, "predict")
    assert set(SeverityCalibration.from_json(path).hgb_models(FULL)) == {"stage1"}


def test_oof_report_alone_fits_no_extra_model(data):
    cfg = _cfg({"oof_report": True})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, _ = calibrate(data["images"], data["legacy"], cfg, verbose=False, groups=data["sources"])
    meta = cal.hgb[FULL]
    assert set(meta["oof"]) >= {"stage1", "final", "guided"} and "quantile_mapped" not in meta["oof"]
    assert "stacked" not in meta["oof"] and cal.hgb_extra == {} and meta["upgrades"] == []
    assert not {"stack", "tail", "quantile_map"} & set(meta)


def test_hgb_options_merge_nested_sections():
    opt = hgb_options({"stack": {"enabled": True, "max_iter": 50}, "tail": True, "max_leaf_nodes": [4]})
    assert opt["stack"]["enabled"] and opt["stack"]["max_iter"] == 50
    assert opt["stack"]["sigmas"] == HGB_DEFAULTS["stack"]["sigmas"]      # untouched keys keep their defaults
    assert opt["tail"]["enabled"] and opt["tail"]["mode"] == "classifier" and opt["max_leaf_nodes"] == [4]
    assert enabled_upgrades(opt) == ["stack", "tail"] and enabled_upgrades(hgb_options(None)) == []
    assert not HGB_DEFAULTS["stack"]["enabled"] and HGB_DEFAULTS["stack"]["max_iter"] == 200     # defaults not mutated
    assert hgb_options({"quantile_map": None}) == hgb_options(None)
    with pytest.raises(ValueError):
        hgb_options({"stack": "yes"})


def test_default_config_keeps_every_upgrade_off():
    with open(ROOT / "configs" / "default_config.yaml") as f:
        sev = yaml.safe_load(f)["severity"]
    assert sev["target"] == "legacy" and sev["cv_grouping"] == "source"
    assert hgb_options(sev["hgb"]) == hgb_options(None)                   # the yaml spells out the code defaults
    assert enabled_upgrades(hgb_options(sev["hgb"])) == [] and sev["hgb"]["oof_report"] is False
    assert sev["use_stack"] and sev["use_tail"] and sev["use_quantile_map"] and sev["quantile_map_strength"] is None
    assert enabled_upgrades(hgb_options(load_config()["severity"]["hgb"])) == []


# ==========================================================================
# 7. pair target
# ==========================================================================
def test_resolve_targets_switch(data):
    imgs, trans, legacy = data["images"], data["transmissions"], data["legacy"]
    out, kind = resolve_targets(imgs, legacy, {"severity": {"target": "legacy"}})
    assert kind == "legacy" and all(a is b for a, b in zip(out, legacy))                 # passed through untouched
    assert resolve_targets(imgs, legacy, {})[1] == "legacy"                              # key absent
    assert resolve_targets(imgs, legacy, {"target": "legacy"}, transmissions=trans)[0][0] is legacy[0]
    pair_cfg = {"severity": {"target": "pair"}}
    out, kind = resolve_targets(imgs, legacy, pair_cfg, transmissions=trans)             # computed from (I, T)
    assert kind == "pair" and all(np.array_equal(o, pair_severity_target(m, t)) for o, m, t in zip(out, imgs, trans))
    assert not np.allclose(out[0], legacy[0], atol=1e-3)
    assert resolve_targets(imgs, None, {"target": "pair"}, transmissions=trans)[1] == "pair"   # severity section alone
    given, kind = resolve_targets(imgs, out, pair_cfg, target_kind="pair")               # computed by the caller
    assert kind == "pair" and all(a is b for a, b in zip(given, out))
    with pytest.raises(ValueError, match="pair"):                                        # legacy maps are not pair targets
        resolve_targets(imgs, legacy, pair_cfg)
    with pytest.raises(ValueError, match="pair"):
        resolve_targets(imgs, legacy, pair_cfg, target_kind="legacy")
    with pytest.raises(ValueError, match="legacy"):
        resolve_targets(imgs, out, {"severity": {"target": "legacy"}}, target_kind="pair")
    with pytest.raises(ValueError):
        resolve_targets(imgs, None, {"severity": {"target": "legacy"}})
    with pytest.raises(ValueError):
        resolve_targets(imgs, None, pair_cfg, transmissions=trans[:2])
    with pytest.raises(ValueError):
        resolve_targets(imgs, legacy, {"severity": {"target": "ssim"}})


def test_calibrate_uses_the_pair_target_when_configured(data, tmp_path):
    kw = dict(verbose=False, groups=data["sources"])
    off = {"enabled": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        legacy, _ = calibrate(data["images"], data["legacy"], _cfg(off), **kw)
        legacy_t, _ = calibrate(data["images"], data["legacy"], _cfg(off), transmissions=data["transmissions"], **kw)
        pair, _ = calibrate(data["images"], data["legacy"], _cfg(off, target="pair"),
                            transmissions=data["transmissions"], **kw)
        pair_targets = [pair_severity_target(m, t) for m, t in zip(data["images"], data["transmissions"])]
        given, _ = calibrate(data["images"], pair_targets, _cfg(off, target="pair"), target_kind="pair", **kw)
    assert legacy.target == "legacy" and pair.target == "pair" and given.target == "pair"
    assert legacy.norm_table == legacy_t.norm_table                       # legacy ignores the transmissions
    assert pair.norm_table == given.norm_table and pair.sub_weights == given.sub_weights
    assert pair.norm_table != legacy.norm_table                           # a different target was fitted
    with pytest.raises(ValueError, match="pair"):
        calibrate(data["images"], data["legacy"], _cfg(off, target="pair"), **kw)
    path = tmp_path / "pair.json"
    pair.to_json(path)
    assert json.loads(path.read_text())["target"] == "pair" and SeverityCalibration.from_json(path).target == "pair"


def test_hgb_record_carries_the_target(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, _ = calibrate(data["images"], None, _cfg(target="pair"), verbose=False, groups=data["sources"],
                           transmissions=data["transmissions"])
    assert cal.target == "pair" and cal.hgb[FULL]["target"] == "pair"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_estimator_upgrades", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("target", ["legacy", "pair"])
def test_generate_script_passes_the_configured_target(target, data, tmp_path, monkeypatch):
    gen = _load_script("generate_benchmark_data")
    root = tmp_path / "data"
    for k in range(3):
        d = root / "synthetic" / "calib" / f"{k:04d}"
        d.mkdir(parents=True)
        to8 = lambda a: cv2.cvtColor((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(d / "mixture.png"), to8(data["images"][k]))
        cv2.imwrite(str(d / "transmission.png"), to8(data["transmissions"][k]))
        cv2.imwrite(str(d / "severity_abs.png"), (data["legacy"][k] * 65535 + 0.5).astype(np.uint16))
        (d / "meta.json").write_text(json.dumps({"transmission_source": f"src{k}", "clean": False}))
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({"severity": {"target": target}}))
    seen = {}

    class FakeCalibration:
        models = {"+".join(FAMILY_NAMES) + "|gate": {"names": ["a"], "coef": [1.0], "C": 0.03}}
        hgb = {}

        def to_json(self, path):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text("{}")

    def fake_calibrate(imgs, targets, cfg, **kw):
        seen.update(imgs=imgs, targets=targets, kw=kw, cfg_target=cfg["severity"]["target"])
        return FakeCalibration(), None

    monkeypatch.setattr(gen, "calibrate", fake_calibrate)
    monkeypatch.setattr(gen, "install_calibration", lambda src, dst: [])
    monkeypatch.setattr(gen, "DEFAULT_CALIBRATION", tmp_path / "package" / "default_calibration.json")
    gen.main(["--data", str(root), "--out-root", str(root), "--skip-generation", "--no-download",
              "--config", str(cfg_path)])
    ds = gen.SyntheticReflectionDataset(root / "synthetic" / "calib")
    assert seen["cfg_target"] == target and seen["kw"]["target_kind"] == target and len(seen["imgs"]) == 3
    assert seen["kw"]["groups"] == ["src0", "src1", "src2"]
    for k, s in enumerate(ds):
        expected = s["severity_abs"] if target == "legacy" else pair_severity_target(s["mixture"], s["transmission"])
        assert np.array_equal(seen["targets"][k], expected) and np.array_equal(seen["imgs"][k], s["mixture"])
    if target == "pair":
        assert not np.allclose(seen["targets"][0], ds[0]["severity_abs"], atol=1e-3)
    assert json.loads((root / "manifest.json").read_text())["calibration"]["target"] == target


# ==========================================================================
# 8. every cross-validation fold is grouped by source photograph
# ==========================================================================
def test_grouped_cv_splits_never_split_a_group():
    rng = np.random.default_rng(0)
    for trial in range(30):
        n_groups, k = int(rng.integers(2, 12)), int(rng.integers(2, 6))
        groups = [f"g{int(v)}" for v in rng.integers(0, n_groups, int(rng.integers(n_groups, 60)))]
        log = []
        splits = grouped_cv_splits(groups, k, f"trial {trial}", log)
        assert len(splits) == min(k, len(set(groups))) == len(log)
        seen_val = np.zeros(len(groups), int)
        for (train, val), rec in zip(splits, log):
            tg, vg = {groups[i] for i in train}, {groups[i] for i in val}
            assert not tg & vg and len(val) > 0                          # no source on both sides of a fold
            assert sorted(np.r_[train, val]) == list(range(len(groups)))
            assert rec["train_groups"] == sorted(tg) and rec["val_groups"] == sorted(vg)
            assert rec["purpose"] == f"trial {trial}" and (rec["n_train"], rec["n_val"]) == (len(train), len(val))
            seen_val[val] += 1
        assert (seen_val == 1).all()                                     # every item is validated exactly once
    single = grouped_cv_splits(["a", "a", "a"], 3)
    assert len(single) == 1 and len(single[0][0]) == 0                   # one source: no usable split
    assert grouped_cv_splits([], 3) == []


def test_grouped_cv_splits_recheck_the_fold_assignment(monkeypatch):
    monkeypatch.setattr(fusion, "group_folds", lambda labels, n: np.arange(len(labels)) % 2)   # a broken assignment
    with pytest.raises(RuntimeError, match="splits the groups"):
        grouped_cv_splits(["a", "a", "b", "b"], 2, "sabotaged")


def test_no_source_is_on_both_sides_of_any_calibration_fold(upgraded, data):
    """All folds of a calibration with every upgrade: logistic C, boosting grid, outer, inner, quantile-map cross-fit."""
    log = upgraded["cal"].cv_log
    purposes = {e["purpose"].split(": ", 1)[1] for e in log}
    assert purposes == {"logistic C", "gradient-boosting grid", "outer folds of the out-of-fold pipeline",
                        "inner folds of outer fold 0 (stacking)", "inner folds of outer fold 1 (stacking)",
                        "inner folds of outer fold 2 (stacking)", "quantile-map cross-fit (report only)"}
    assert len(log) == 7 * 3
    for e in log:
        assert e["train_groups"] and e["val_groups"], e
        assert not set(e["train_groups"]) & set(e["val_groups"]), e      # the assertion the plan asks for
        assert set(e["train_groups"]) | set(e["val_groups"]) <= set(data["sources"])
    for name in purposes:                                                # each fold set validates every source once
        folds = [e for e in log if e["purpose"].endswith(name)]
        vals = [g for e in folds for g in e["val_groups"]]
        assert len(vals) == len(set(vals))
        population = set(vals)
        assert all(set(e["train_groups"]) == population - set(e["val_groups"]) for e in folds)
        assert population == set(data["sources"]) or "inner" in name
    assert upgraded["cal"].models[FULL]["cv_grouping"] == "transmission source"
    assert upgraded["cal"].hgb[FULL]["cv"]["grouping"] == "transmission source"


def test_shared_sources_stay_together_in_every_fold(data):
    """Two images per source: the folds follow the sources, not the images."""
    twice = ["a", "a", "b", "b", "c", "c"]
    cfg = _cfg({"filter_bank": {"enabled": True}, "stack": {"enabled": True, **SMALL_STAGE},
                "quantile_map": {"enabled": True}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, _ = calibrate(data["images"], data["legacy"], cfg, verbose=False, groups=twice,
                           extra_models=[(("edge",), True)])
    assert {e["purpose"].split(":")[0] for e in cal.cv_log} == {FULL, "edge|gate"}        # subset models too
    for e in cal.cv_log:
        assert not set(e["train_groups"]) & set(e["val_groups"]) and e["n_val"] % 2 == 0 and e["n_train"] % 2 == 0
    inner = [e for e in cal.cv_log if "inner folds" in e["purpose"]]
    assert len(inner) == 3 * 2 and all(e["n_folds"] == 2 for e in inner)                  # two sources per training part


def test_logistic_folds_follow_the_sources_at_row_level(monkeypatch):
    """The rows the logistic CV trains on are complete sources (checked through the training-set sizes)."""
    rng = np.random.default_rng(0)
    sizes = [10, 20, 40, 80, 160, 320]                                   # every subset of images has a unique size
    groups = ["a", "b", "c", "a", "b", "c"]
    design = [{"u": rng.uniform(size=n).astype(np.float32), "v": rng.uniform(size=n).astype(np.float32)} for n in sizes]
    targets = [np.clip(d["u"] + rng.normal(0, 0.05, n), 0, 1).astype(np.float32) for d, n in zip(design, sizes)]
    fitted = []
    real = fusion._fit_soft_logistic
    monkeypatch.setattr(fusion, "_fit_soft_logistic", lambda xa, ya, c: fitted.append(len(ya)) or real(xa, ya, c))
    log = []
    model = fit_supervised(design, targets, Cs=(0.1,), n_folds=3, n_jobs=1, groups=groups, cv_log=log)
    by_source = {g: sum(s for s, gg in zip(sizes, groups) if gg == g) for g in "abc"}     # a: 90, b: 180, c: 360
    assert sorted(fitted[:3]) == sorted(sum(by_source.values()) - v for v in by_source.values())
    assert fitted[3] == sum(sizes) and model["cv_grouping"] == "transmission source" and len(log) == 3
    fitted.clear()                                                        # without labels: the image-grouped folds
    legacy = fit_supervised(design, targets, Cs=(0.1,), n_folds=3, n_jobs=1)
    assert legacy["cv_grouping"] == "image" and len(fitted) == 4
    assert sorted(fitted[:3]) != sorted(sum(by_source.values()) - v for v in by_source.values())
    one = fit_supervised(design, targets, Cs=(0.1,), n_folds=3, n_jobs=1, groups=["a"] * 6)   # one source: fall back
    assert one["cv_grouping"] == "image"
    with pytest.raises(ValueError):
        fit_supervised(design, targets, Cs=(0.1,), n_folds=3, n_jobs=1, groups=["a", "b"])


def test_cv_grouping_image_restores_the_earlier_logistic_folds(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, _ = calibrate(data["images"], data["legacy"], _cfg({"enabled": False}, cv_grouping="image"),
                           verbose=False, groups=data["sources"])
    assert cal.models[FULL]["cv_grouping"] == "image" and cal.cv_log == []
    with pytest.raises(ValueError):
        calibrate(data["images"], data["legacy"], _cfg(cv_grouping="pixel"), verbose=False, groups=data["sources"])


# ==========================================================================
# 9. streaming feature cache
# ==========================================================================
def test_stream_cache_gives_the_same_calibration_as_the_memory_cache(upgraded, data):
    cfg = copy.deepcopy(upgraded["cfg"])
    cfg["severity"]["calibration_cache"] = "stream"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal, cache = calibrate(data["images"], data["legacy"], cfg, verbose=False, groups=data["sources"])
    assert cache.mode == "stream" and cache.feats == [] and upgraded["cache"].mode == "memory"
    ref = upgraded["cal"]
    assert cal.norm_table == ref.norm_table and cal.sub_weights == ref.sub_weights
    assert cal.hgb[FULL]["names"] == ref.hgb[FULL]["names"] and cal.hgb[FULL]["params"] == ref.hgb[FULL]["params"]
    assert cal.hgb[FULL]["quantile_map"] == ref.hgb[FULL]["quantile_map"]
    assert cal.hgb[FULL]["oof"] == ref.hgb[FULL]["oof"]
    for img in data["images"][:2]:
        a = SeverityEstimator({"fusion_model": "hgb"}, ref).analyze(img).S
        b = SeverityEstimator({"fusion_model": "hgb"}, cal).analyze(img).S
        assert np.array_equal(a, b)
    with pytest.raises(RuntimeError):
        cache.raw_flat()


def test_stream_cache_runs_in_worker_processes(data):
    cfg = _cfg({"enabled": False}, calibration_cache="stream", cv_jobs=2)
    mem = _cfg({"enabled": False}, calibration_cache="memory", cv_jobs=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, ca = calibrate(data["images"], data["legacy"], cfg, verbose=False, groups=data["sources"])
        b, cb = calibrate(data["images"], data["legacy"], mem, verbose=False, groups=data["sources"])
    assert ca.mode == "stream" and ca.n_jobs == 2 and cb.mode == "memory"
    # worker processes run BLAS / OpenCV with another thread count, which moves some features in the last bits
    assert set(a.norm_table) == set(b.norm_table) and a.models[FULL]["names"] == b.models[FULL]["names"]
    for k in a.norm_table:
        assert a.norm_table[k] == pytest.approx(b.norm_table[k], rel=1e-5, abs=1e-6), k
    assert np.allclose(a.models[FULL]["mean"], b.models[FULL]["mean"], atol=1e-5)          # same sampled design rows
    assert np.allclose(a.models[FULL]["std"], b.models[FULL]["std"], atol=1e-5)


def test_cache_mode_resolution(data):
    imgs = data["images"]
    assert resolve_cache_mode(imgs, {}) == "memory"                                       # 6 small images
    assert resolve_cache_mode(imgs, {"calibration_cache": "stream"}) == "stream"
    assert resolve_cache_mode(imgs, {"calibration_cache_gb": 1e-4}) == "stream"            # auto: over the budget
    assert resolve_cache_mode(imgs, {"calibration_cache": "memory", "calibration_cache_gb": 1e-4}) == "memory"
    big = [np.zeros((256, 256, 3), np.float32)] * 1500                                    # the extended calib split
    assert resolve_cache_mode(big, {}) == "stream" and resolve_cache_mode(big[:120], {}) == "memory"
    bank = {"hgb": {"filter_bank": {"enabled": True}}}                                    # its maps are cached too
    assert resolve_cache_mode(big[:120], bank) == "memory" and resolve_cache_mode(big[:140], bank) == "stream"
    assert resolve_cache_mode(big[:140], {}) == "memory"
    assert resolve_cache_mode(big[:140], {"hgb": {"enabled": False, "filter_bank": {"enabled": True}}}) == "memory"
    with pytest.raises(ValueError):
        resolve_cache_mode(imgs, {"calibration_cache": "disk"})
    with pytest.raises(ValueError):
        FeatureCache(imgs, {}, mode="disk")


def test_pixel_cap_keeps_the_design_size_independent_of_the_number_of_images():
    cap = calibration.DEFAULT_MAX_CALIBRATION_PIXELS
    assert effective_pixels_per_image(120, 1500, cap) == 1500             # the shipped split: unchanged
    assert effective_pixels_per_image(240, 1500, cap) == 1500             # exactly at the cap
    assert effective_pixels_per_image(1500, 1500, cap) == 240             # the extended split
    assert effective_pixels_per_image(1500, 1500, None) == 1500           # null: no cap
    assert effective_pixels_per_image(1500, 100, cap) == 100              # never more than configured
    for n in (241, 500, 1500, 5000, 7200):
        assert n * effective_pixels_per_image(n, 1500, cap) <= cap
    assert effective_pixels_per_image(10 ** 6, 1500, cap) == calibration.MIN_PIXELS_PER_IMAGE
    assert effective_pixels_per_image(10 ** 6, 20, cap) == 20
    with pytest.raises(ValueError):
        effective_pixels_per_image(10, 0, cap)
    with pytest.raises(ValueError):
        effective_pixels_per_image(10, 100, 0)


def test_normalization_step_grows_only_when_the_grid_exceeds_its_cap():
    shape = (256, 256)
    assert normalization_step([shape] * 120) == 3                         # the shipped split: unchanged
    assert normalization_step([shape] * 1500) == 8                        # 1500 x 32 x 32 = 1 536 000 <= 2 000 000
    assert normalization_step([shape] * 1500, max_pixels=None) == 3
    assert normalization_step([(256, 256, 3)] * 4, max_pixels=4 * 16 * 16) == 16
    assert normalization_step([(8, 8)] * 100, max_pixels=1) == 8          # cannot go below one pixel per image
    assert normalization_step([]) == 3
    for n in (300, 1500, 4000):
        q = normalization_step([shape] * n)
        assert n * (-(-256 // q)) ** 2 <= calibration.DEFAULT_MAX_NORMALIZATION_PIXELS
        assert q == 3 or n * (-(-256 // (q - 1))) ** 2 > calibration.DEFAULT_MAX_NORMALIZATION_PIXELS
    with pytest.raises(ValueError):
        normalization_step([shape], max_pixels=0)


def test_calibrate_applies_and_records_the_caps(data, tmp_path):
    off = {"enabled": False}
    kw = dict(verbose=False, groups=data["sources"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain, _ = calibrate(data["images"], data["legacy"], _cfg(off), **kw)
        null, _ = calibrate(data["images"], data["legacy"],
                            _cfg(off, max_calibration_pixels=None, max_normalization_pixels=None), **kw)
    info = plain.fit_info
    assert info["pixels_per_image"] == info["pixels_per_image_configured"] == 800 and info["normalization_step"] == 3
    assert info["n_images"] == 6 and info["n_sources"] == 6 and info["n_calibration_pixels"] == 6 * 800
    assert info["cache"] == "memory"
    assert plain.norm_table == null.norm_table and null.fit_info == info                    # caps not reached:
    for key in ("names", "mean", "std", "n_train_pixels"):                                  # same sampled rows (the
        assert plain.models[FULL][key] == null.models[FULL][key], key                       # saga fit is unseeded)
    with pytest.warns(UserWarning, match="max_calibration_pixels"):
        capped, cache = calibrate(data["images"], data["legacy"],
                                  _cfg(off, max_calibration_pixels=6 * 300, max_normalization_pixels=6 * 16 * 16,
                                       calibration_cache="stream"), **kw)
    info = capped.fit_info
    assert info["pixels_per_image"] == 300 and info["pixels_per_image_configured"] == 800
    assert info["normalization_step"] == 8 and info["cache"] == "stream"      # 128 / 8 = 16 pixels per side
    assert capped.models[FULL]["n_train_pixels"] == 6 * 300 and cache.feats == [] and cache.pps == []
    assert set(capped.norm_table) == set(plain.norm_table) and capped.norm_table != plain.norm_table
    path = tmp_path / "capped.json"
    capped.to_json(path)
    assert json.loads(path.read_text())["fit_info"] == info and SeverityCalibration.from_json(path).fit_info == info

    if (ref := _reference_calibration_path(tmp_path / "reference")) is not None:   # calibrations from before
        assert SeverityCalibration.from_json(ref).fit_info == {}                      # the caps have none


def test_normalization_cap_is_the_same_in_both_cache_modes(data):
    """The capped normalisation grid is the same computation in memory and in stream mode."""
    scfg = _cfg({"enabled": False})["severity"]
    mem = FeatureCache(data["images"], scfg, False, mode="memory")
    stream = FeatureCache(data["images"], scfg, False, mode="stream", n_jobs=1)
    a = mem.fit_normalization(data["legacy"], subsample=5)
    b = stream.fit_normalization(data["legacy"], subsample=5)
    assert a == b and a != mem.fit_normalization(data["legacy"])


# ==========================================================================
# 10. backward compatibility: the shipped default calibration is unchanged
# ==========================================================================
def _fixed_image():
    """A fixed 160 x 160 mixture built from scikit-image photographs only (no project code involved)."""
    from skimage import data as skdata
    a = skdata.astronaut()[::3, ::3][:160, :160].astype(np.float32) / 255.0
    c = skdata.coffee()[::2, ::3][:160, :160].astype(np.float32) / 255.0
    return np.clip(0.8 * a + 0.35 * c, 0.0, 1.0).astype(np.float32)


def _git_shows(path, rev="HEAD"):
    try:
        return subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:{path}"], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


REFERENCE_CALIBRATION_FILES = ("default_calibration.json", "severity_calibration.hgb-gate.joblib",
                               "severity_calibration.hgb-nogate.joblib")


def _reference_calibration_path(folder: Path):
    """The default calibration shipped at :data:`REFERENCE_COMMIT` (JSON + joblib files) copied from git into
    ``folder``; ``None`` when git or the commit is not available."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in REFERENCE_CALIBRATION_FILES:
        data = _git_shows(f"src/rsgar/severity/{name}", REFERENCE_COMMIT)
        if data is None:
            return None
        (folder / name).write_bytes(data)
    return folder / "default_calibration.json"


@pytest.fixture(scope="module")
def reference_calibration(tmp_path_factory):
    """Path of the pre-upgrade default calibration (commit b96286f).

    The backward-compatibility tests below hold the *code* to the maps that calibration gave before the upgrades
    existed.  They read it from git rather than from the package folder, because a recalibration
    (``scripts/generate_benchmark_data.py``) installs its own calibration as the package default.
    """
    path = _reference_calibration_path(tmp_path_factory.mktemp("reference_calibration"))
    if path is None:
        pytest.skip(f"commit {REFERENCE_COMMIT[:7]} is not available in this checkout")
    return path


def test_reference_calibration_has_no_upgrade_records(reference_calibration):
    cal = SeverityCalibration.from_json(reference_calibration)
    assert cal.target is None and cal.cv_log == [] and set(cal.hgb) == {FULL, model_tag(FAMILY_NAMES, False)}
    for tag, meta in cal.hgb.items():
        assert not {"filter_bank", "stack", "tail", "quantile_map", "upgrades"} & set(meta)
        assert not any(fbank.is_filter_bank_column(n) for n in meta["names"])
        assert cal.hgb_required_models(tag) == [] and set(cal.hgb_models(tag)) == {"stage1"}
        assert not isinstance(joblib.load(cal.hgb_path(tag)), dict)       # the bare estimator, as written back then


def test_installed_default_calibration_loads_and_predicts():
    """Whatever calibration is installed as the package default (the reference one, or a recalibration's)."""
    cal = SeverityCalibration.from_json(DEFAULT_CALIBRATION)
    assert cal.norm_table and set(cal.hgb) == {FULL, model_tag(FAMILY_NAMES, False)}
    for tag in cal.hgb:
        assert set(cal.hgb_required_models(tag)) <= set(cal.hgb_models(tag))
    res = SeverityEstimator(load_config()["severity"], cal).analyze(_fixed_image())
    assert res.S.shape == _fixed_image().shape[:2] and np.isfinite(res.S).all()
    assert 0.0 <= float(res.S.min()) and float(res.S.max()) <= 1.0


def test_reference_calibration_gives_the_severity_maps_captured_before_the_upgrades(reference_calibration):
    """Reference maps were computed with the code of commit b96286f on this fixed image and stored in the repo."""
    ref = np.load(REFERENCE)
    img = _fixed_image()
    assert hashlib.sha256(np.ascontiguousarray(img).tobytes()).digest() == ref["image_sha256"].tobytes()
    cal = SeverityCalibration.from_json(reference_calibration)
    est = SeverityEstimator(load_config()["severity"], cal)
    assert est.resolve_fusion_model() == "hgb"                           # the shipped calibration selects boosting
    for fm in ("auto", "hgb", "logistic"):
        res = est.analyze(img, fusion_model=fm)
        assert np.allclose(res.S, ref[f"S_{fm}"], rtol=0, atol=1e-6), fm
        if fm != "auto":
            assert np.allclose(res.S_raw, ref[f"S_raw_{fm}"], rtol=0, atol=1e-6), fm
    assert np.allclose(est.analyze(img, fusion_model="hgb", use_gate=False).S, ref["S_hgb_nogate"], rtol=0, atol=1e-6)
    # the run-time switches of the upgrades do nothing on a calibration without upgrade records
    cfg = {**load_config()["severity"], "use_stack": False, "use_tail": False, "use_quantile_map": False,
           "quantile_map_strength": 0.3}
    assert np.array_equal(SeverityEstimator(cfg, cal).analyze(img).S, est.analyze(img).S)
    with open(ROOT / "configs" / "default_config.yaml") as f:            # ... and neither does the shipped yaml
        assert np.array_equal(SeverityEstimator(yaml.safe_load(f)["severity"], cal).analyze(img).S,
                              est.analyze(img).S)


_OLD_CODE_SCRIPT = """
import sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import rsgar
from rsgar.severity.fusion import SeverityCalibration, SeverityEstimator
assert rsgar.__file__.startswith(sys.argv[1]), rsgar.__file__
img = np.load(sys.argv[2])
est = SeverityEstimator({}, SeverityCalibration.from_json(sys.argv[3]))
out = {}
for fm in ("auto", "hgb", "logistic"):
    r = est.analyze(img, fusion_model=fm)
    out["S_" + fm], out["S_raw_" + fm] = r.S, r.S_raw
out["S_hgb_nogate"] = est.analyze(img, fusion_model="hgb", use_gate=False).S
np.savez(sys.argv[4], **out)
"""


def test_reference_calibration_output_equals_that_of_the_pre_upgrade_package(tmp_path, reference_calibration):
    """Run the package of commit b96286f (``git archive``) on the fixed image and compare bit for bit."""
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    old = tmp_path / "old"
    old.mkdir()
    try:
        tar = subprocess.run(["git", "-C", str(ROOT), "archive", REFERENCE_COMMIT, "src/rsgar"],
                             capture_output=True, check=True).stdout
    except subprocess.CalledProcessError:
        pytest.skip(f"commit {REFERENCE_COMMIT[:7]} is not available in this checkout")
    subprocess.run(["tar", "-x", "-C", str(old)], input=tar, check=True)
    img = _fixed_image()
    np.save(tmp_path / "img.npy", img)
    script = tmp_path / "old_code.py"
    script.write_text(_OLD_CODE_SCRIPT)
    # the old code reads the calibration files of the working tree: they must still be loadable by it
    subprocess.run([sys.executable, str(script), str(old / "src"), str(tmp_path / "img.npy"), str(reference_calibration),
                    str(tmp_path / "old.npz")], check=True, capture_output=True, cwd=str(tmp_path))
    before = np.load(tmp_path / "old.npz")
    est = SeverityEstimator({}, SeverityCalibration.from_json(reference_calibration))
    for fm in ("auto", "hgb", "logistic"):
        res = est.analyze(img, fusion_model=fm)
        assert np.array_equal(res.S, before[f"S_{fm}"]) and np.array_equal(res.S_raw, before[f"S_raw_{fm}"]), fm
    assert np.array_equal(est.analyze(img, fusion_model="hgb", use_gate=False).S, before["S_hgb_nogate"])
    stored = np.load(REFERENCE)       # and the stored reference is that output (to float rounding: the filters
    for key in ("S_hgb", "S_logistic", "S_hgb_nogate"):     # of OpenCV differ in the last bit with the thread count)
        assert np.allclose(before[key], stored[key], rtol=0, atol=1e-6), key


def test_resaving_the_reference_calibration_keeps_the_old_format(tmp_path, reference_calibration):
    cal = SeverityCalibration.from_json(reference_calibration)
    path = tmp_path / "severity_calibration.json"
    cal.to_json(path)
    doc, shipped = json.loads(path.read_text()), json.loads(reference_calibration.read_text())
    assert set(doc) == set(shipped) == {"norm_table", "sub_weights", "models", "hgb_models"}
    assert doc["models"] == shipped["models"] and doc["hgb_models"] == shipped["hgb_models"]
    assert not isinstance(joblib.load(path.parent / "severity_calibration.hgb-gate.joblib"), dict)
    img = _fixed_image()
    assert np.array_equal(SeverityEstimator({}, SeverityCalibration.from_json(path)).analyze(img).S,
                          SeverityEstimator({}, SeverityCalibration.from_json(reference_calibration)).analyze(img).S)
