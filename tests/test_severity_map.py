"""Severity map boundedness, partition of unity and discriminability."""

import numpy as np
import pytest

from rsgar.features import FAMILY_NAMES
from rsgar.severity import (SeverityEstimator, entropy_variance_fusion, guided_filter, hard_labels, model_tag,
                            partition)
from rsgar.severity.fusion import DEFAULT_CALIBRATION


@pytest.fixture(scope="module")
def estimator():
    return SeverityEstimator({})


def test_default_calibration_is_installed():
    assert DEFAULT_CALIBRATION.exists(), "run scripts/generate_benchmark_data.py first"
    est = SeverityEstimator({})
    assert model_tag(FAMILY_NAMES, True) in est.cal.models


@pytest.mark.parametrize("mode", ["supervised", "entropy", "individual:edge"])
def test_severity_is_bounded(estimator, contaminated_samples, mode):
    r = estimator.analyze(contaminated_samples[1]["mixture"], mode=mode)
    assert r.S.shape == contaminated_samples[1]["mixture"].shape[:2]
    assert np.isfinite(r.S).all()
    assert r.S.min() >= 0.0 and r.S.max() <= 1.0
    assert r.S_raw.min() >= 0.0 and r.S_raw.max() <= 1.0


@pytest.mark.parametrize("transition", ["raised_cosine", "sigmoid"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_regime_partition_of_unity(transition, adaptive):
    rng = np.random.default_rng(0)
    s = np.clip(rng.uniform(-0.1, 1.1, (128, 128)), 0, 1).astype(np.float32)
    s[:, :10] = np.linspace(0, 1, 128)[:, None]
    r = partition(s, 0.25, 0.60, 0.08, transition, adaptive)
    total = r.w_low + r.w_med + r.w_high
    assert np.allclose(total, 1.0, atol=1e-6)
    for w in (r.w_low, r.w_med, r.w_high):
        assert w.min() >= 0.0 and w.max() <= 1.0
    # memberships are saturated far from the thresholds
    if transition == "raised_cosine" and not adaptive:
        assert np.all(r.w_low[s < 0.25 - 0.08] == 1.0)
        assert np.all(r.w_high[s > 0.60 + 0.08] == 1.0)
    lab = hard_labels(s, r.tau1, r.tau2)
    assert set(np.unique(lab)) <= {0, 1, 2}


def test_guided_filter_preserves_constants_and_edges():
    g = np.zeros((64, 64), np.float32)
    g[:, 32:] = 1.0
    c = np.full((64, 64), 0.37, np.float32)
    assert np.allclose(guided_filter(g, c, 4, 1e-3), 0.37, atol=1e-5)
    out = guided_filter(g, g.copy(), 4, 1e-4)
    assert abs(out[:, 30].mean() - 0.0) < 0.05 and abs(out[:, 34].mean() - 1.0) < 0.05


def test_entropy_variance_weights_form_convex_combination():
    rng = np.random.default_rng(1)
    doms = {k: rng.uniform(0, 1, (32, 32)).astype(np.float32) for k in FAMILY_NAMES}
    s, w = entropy_variance_fusion(doms)
    assert abs(sum(w.values()) - 1.0) < 1e-6 and min(w.values()) > 0
    assert s.min() >= 0 and s.max() <= 1


def test_severity_ranks_contaminated_above_clean_pixels(estimator, contaminated_samples):
    """S(x) must be higher where the oracle says the reflection is strong (RQ1 sanity check)."""
    diffs, corrs = [], []
    for s in contaminated_samples:
        r = estimator.analyze(s["mixture"])
        gt = s["severity_abs"]
        hi, lo = gt >= 0.6, gt < 0.1
        if hi.sum() > 200 and lo.sum() > 200:
            diffs.append(r.S[hi].mean() - r.S[lo].mean())
        corrs.append(np.corrcoef(r.S.ravel(), s["severity_rel"].ravel())[0, 1])
    assert np.mean(diffs) > 0.15
    assert np.mean(corrs) > 0.3
