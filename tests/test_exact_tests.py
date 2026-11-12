"""Exact cluster sign-flip test and TOST equivalence (docs/EVALUATION_PLAN.md)."""

import numpy as np
import pytest
from scipy import stats

from rsgar.evaluation.statistical_tests import (EXACT_MAX_CLUSTERS, cluster_bootstrap_ci, cluster_sign_flip_test,
                                                tost_equivalence)


# ------------------------------------------------------------------ sign-flip test
def test_sign_flip_hand_computed_p_values():
    # means 1, 2, 3: of the 8 signed sums only +6 and -6 reach |6|
    r = cluster_sign_flip_test([1.0, 2.0, 3.0], ["a", "b", "c"])
    assert r["p_value"] == pytest.approx(2 / 8) and r["p_greater"] == pytest.approx(1 / 8)
    assert r["p_less"] == pytest.approx(1.0)
    assert r["statistic"] == pytest.approx(2.0) and r["n_clusters"] == 3
    assert r["exact"] is True and r["n_permutations"] == 8
    # images are averaged within their cluster first: means 1, 3, -2 -> observed sum 2;
    # |±1 ±3 ±2| >= 2 for 6 of the 8 patterns (the two exceptions sum to 0)
    r = cluster_sign_flip_test([1.0, 1.0, 3.0, 3.0, -2.0], ["a", "a", "b", "b", "c"])
    assert r["p_value"] == pytest.approx(6 / 8) and r["statistic"] == pytest.approx(2 / 3)
    assert r["p_greater"] == pytest.approx(3 / 8)       # sums >= 2: 6, 4, 2
    assert r["p_less"] == pytest.approx(6 / 8)          # sums <= 2: 2, 0, 0, -2, -4, -6
    # ties count as "at least as extreme": means 1, 1 -> sums 2, 0, 0, -2
    assert cluster_sign_flip_test([1.0, 1.0], [0, 1])["p_value"] == pytest.approx(2 / 4)
    # a zero cluster mean stays in the count and cannot make the result more extreme
    assert cluster_sign_flip_test([0.0, 1.0], [0, 1])["p_value"] == pytest.approx(1.0)


def test_sign_flip_smallest_p_is_two_over_two_to_the_n():
    for n in (1, 5, 10, 18):
        r = cluster_sign_flip_test(np.arange(1, n + 1, dtype=float), list(range(n)))
        assert r["exact"] and r["n_permutations"] == 2 ** n
        assert r["p_value"] == pytest.approx(2.0 / 2 ** n) and r["p_greater"] == pytest.approx(1.0 / 2 ** n)
    # the sign of the effect only swaps the one-sided p-values
    neg = cluster_sign_flip_test(-np.arange(1, 6, dtype=float), list(range(5)))
    assert neg["p_value"] == pytest.approx(2 / 32) and neg["p_less"] == pytest.approx(1 / 32)
    assert neg["p_greater"] == pytest.approx(1.0) and neg["statistic"] == pytest.approx(-3.0)


def test_sign_flip_matches_scipy_exact_permutation_test():
    rng = np.random.default_rng(0)
    for k in range(5):
        m = rng.normal(0.4, 1.0, 9)
        ours = cluster_sign_flip_test(m, [f"s{i}" for i in range(9)])
        ref = stats.permutation_test((m,), np.mean, permutation_type="samples", n_resamples=np.inf,
                                     alternative="two-sided")
        assert ours["p_value"] == pytest.approx(ref.pvalue, abs=1e-12), k
        ref_g = stats.permutation_test((m,), np.mean, permutation_type="samples", n_resamples=np.inf,
                                       alternative="greater")
        assert ours["p_greater"] == pytest.approx(ref_g.pvalue, abs=1e-12), k


def test_sign_flip_uses_clusters_not_images():
    """Replicating every cluster's value must not change the p-value (pseudo-replication)."""
    rng = np.random.default_rng(1)
    means = rng.normal(0.5, 1.0, 6)
    base = cluster_sign_flip_test(means, list(range(6)))
    rep = cluster_sign_flip_test(np.repeat(means, 20), np.repeat(np.arange(6), 20))
    assert rep["n_clusters"] == 6 and rep["p_value"] == pytest.approx(base["p_value"])
    assert rep["p_value"] >= 2 / 2 ** 6            # 120 images cannot buy more than 6 clusters allow
    # the order of the samples and the label values are irrelevant
    perm = rng.permutation(120)
    shuffled = cluster_sign_flip_test(np.repeat(means, 20)[perm], [f"photo{c}" for c in np.repeat(np.arange(6), 20)[perm]])
    assert shuffled["p_value"] == pytest.approx(base["p_value"])
    assert shuffled["statistic"] == pytest.approx(base["statistic"])


def test_sign_flip_exhaustive_up_to_20_clusters_then_monte_carlo():
    assert EXACT_MAX_CLUSTERS == 20
    rng = np.random.default_rng(2)
    d20, d21 = rng.normal(0.3, 1.0, 20), rng.normal(0.3, 1.0, 21)
    r20 = cluster_sign_flip_test(d20, list(range(20)))
    assert r20["exact"] is True and r20["n_permutations"] == 2 ** 20
    r21 = cluster_sign_flip_test(d21, list(range(21)), n_monte_carlo=5000, seed=3)
    assert r21["exact"] is False and r21["n_permutations"] == 5000
    assert 1 / 5001 <= r21["p_value"] <= 1.0
    # Monte Carlo is reproducible for a seed
    assert cluster_sign_flip_test(d21, list(range(21)), n_monte_carlo=5000, seed=3)["p_value"] == r21["p_value"]
    with pytest.raises(ValueError):
        cluster_sign_flip_test(d21, list(range(21)), n_monte_carlo=0)


def test_sign_flip_exhaustive_and_monte_carlo_agree():
    rng = np.random.default_rng(4)
    for shift in (0.0, 0.25, 0.6):
        d = rng.normal(shift, 1.0, 14)
        exact = cluster_sign_flip_test(d, list(range(14)))
        b = 200_000
        mc = cluster_sign_flip_test(d, list(range(14)), n_monte_carlo=b, seed=5, max_exact_clusters=0)
        assert exact["exact"] and not mc["exact"]
        assert mc["statistic"] == pytest.approx(exact["statistic"])
        for key in ("p_value", "p_greater", "p_less"):
            p = exact[key]
            se = np.sqrt(max(p * (1 - p), 1e-12) / b)
            assert abs(mc[key] - p) < 5 * se + 2.0 / b, (shift, key, mc[key], p)


def test_sign_flip_holds_its_level_under_the_null():
    """Exact test: P(p <= alpha) <= alpha for symmetric cluster means (here with unequal spreads)."""
    rng = np.random.default_rng(6)
    n_sim, n = 2000, 8
    scale = np.linspace(0.2, 3.0, n)
    p = np.array([cluster_sign_flip_test(rng.standard_t(3, n) * scale, list(range(n)))["p_value"]
                  for _ in range(n_sim)])
    for alpha in (0.05, 0.10):
        rate = np.mean(p <= alpha)
        assert rate <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / n_sim), (alpha, rate)
    assert np.mean(p <= 0.10) > 0.05                 # ... without being uselessly conservative


def test_sign_flip_detects_a_consistent_effect_and_handles_bad_input():
    rng = np.random.default_rng(7)
    d = 0.5 + rng.normal(0, 0.2, 18 * 6)
    cl = np.repeat(np.arange(18), 6)
    r = cluster_sign_flip_test(d, cl)
    assert r["exact"] and r["n_clusters"] == 18 and r["p_value"] == pytest.approx(2 / 2 ** 18)
    # non-finite differences are dropped with their labels
    d2 = d.copy()
    d2[::6] = np.nan
    r2 = cluster_sign_flip_test(d2, cl)
    assert r2["n_clusters"] == 18 and np.isfinite(r2["p_value"])
    d3 = d.copy()
    d3[cl == 0] = np.nan                              # a cluster with no finite value disappears
    assert cluster_sign_flip_test(d3, cl)["n_clusters"] == 17
    empty = cluster_sign_flip_test([np.nan, np.nan], ["a", "b"])
    assert empty["n_clusters"] == 0 and np.isnan(empty["p_value"]) and empty["exact"] is False
    with pytest.raises(ValueError):
        cluster_sign_flip_test([1.0, 2.0], ["a"])


# ------------------------------------------------------------------ TOST
def _clustered(effect, sd_between, n_clusters=18, per=6, seed=0, sd_within=0.2):
    rng = np.random.default_rng(seed)
    cl = np.repeat(np.arange(n_clusters), per)
    d = effect + rng.normal(0, sd_between, n_clusters)[cl] + rng.normal(0, sd_within, n_clusters * per)
    return d, cl


def test_tost_accepts_a_zero_effect_sample():
    d, cl = _clustered(0.0, 0.15)
    r = tost_equivalence(d, cl, margin=0.5)
    assert r["equivalent"] is True and r["equivalent_t"] is True
    assert r["p_lower"] < 0.05 and r["p_upper"] < 0.05 and r["p_tost"] == max(r["p_lower"], r["p_upper"])
    assert -0.5 < r["ci"][0] <= r["mean_diff"] <= r["ci"][1] < 0.5
    assert r["ci_level"] == pytest.approx(0.90) and r["margin"] == 0.5 and r["alpha"] == 0.05
    assert r["n"] == 108 and r["n_clusters"] == 18 and r["n_boot"] == 10_000 and r["statistic"] == "cluster_mean"
    assert abs(r["mean_diff"]) < 0.15


def test_tost_rejects_a_large_effect_sample():
    for effect in (2.0, -2.0):
        d, cl = _clustered(effect, 0.15, seed=1)
        r = tost_equivalence(d, cl, margin=0.5)
        assert r["equivalent"] is False and r["equivalent_t"] is False
        assert r["mean_diff"] == pytest.approx(effect, abs=0.2)
        if effect > 0:      # clearly not worse than -margin (non-inferior), but not below +margin
            assert r["p_lower"] < 0.05 and r["p_upper"] > 0.95 and r["p_upper_t"] > 0.95
        else:
            assert r["p_upper"] < 0.05 and r["p_lower"] > 0.95 and r["p_lower_t"] > 0.95
        assert not (-0.5 < r["ci"][0] and r["ci"][1] < 0.5)


def test_tost_is_inconclusive_for_a_noisy_zero_effect():
    """No evidence of a difference is not evidence of equivalence."""
    d, cl = _clustered(0.0, 3.0, n_clusters=6, seed=2)
    r = tost_equivalence(d, cl, margin=0.5)
    assert r["equivalent"] is False and r["equivalent_t"] is False
    assert r["ci"][1] - r["ci"][0] > 1.0


def test_tost_decision_equals_interval_inside_margins():
    rng = np.random.default_rng(3)
    seen = set()
    for k in range(60):
        effect = rng.uniform(-0.8, 0.8)
        d, cl = _clustered(effect, rng.uniform(0.05, 0.6), n_clusters=int(rng.integers(4, 20)), seed=100 + k)
        r = tost_equivalence(d, cl, margin=0.5, n_boot=4000, seed=k)
        lo, hi = r["ci"]
        if min(abs(lo + 0.5), abs(hi - 0.5)) < 5e-3:
            continue                                  # percentile interpolation at the very edge
        assert r["equivalent"] == (lo > -0.5 and hi < 0.5), (k, r)
        seen.add(r["equivalent"])
    assert seen == {True, False}


def test_tost_statistics_and_references():
    d, cl = _clustered(0.1, 0.3, n_clusters=12, seed=4)
    # unequal cluster sizes make the two estimands differ
    keep = np.ones(len(d), bool)
    keep[cl == 0] = False
    keep[np.flatnonzero(cl == 0)[:1]] = True
    d, cl = d[keep], cl[keep]
    means = np.array([d[cl == c].mean() for c in np.unique(cl)])
    r = tost_equivalence(d, cl, margin=0.5, n_boot=3000, seed=11)
    assert r["mean_diff"] == pytest.approx(means.mean())
    pooled = tost_equivalence(d, cl, margin=0.5, n_boot=3000, seed=11, statistic="pooled")
    assert pooled["mean_diff"] == pytest.approx(d.mean()) and pooled["mean_diff"] != pytest.approx(r["mean_diff"])
    # the pooled interval is the existing cluster bootstrap at level 1 - 2*alpha (same draws)
    assert pooled["ci"] == pytest.approx(list(cluster_bootstrap_ci(d, cl, n_boot=3000, alpha=0.10, seed=11)))
    # the t-based sensitivity check is the classical TOST on the cluster means
    assert r["p_lower_t"] == pytest.approx(stats.ttest_1samp(means, -0.5, alternative="greater").pvalue)
    assert r["p_upper_t"] == pytest.approx(stats.ttest_1samp(means, 0.5, alternative="less").pvalue)
    # reproducible for a seed, and a wider margin can only help
    assert tost_equivalence(d, cl, margin=0.5, n_boot=3000, seed=11) == r
    wide = tost_equivalence(d, cl, margin=5.0, n_boot=3000, seed=11)
    assert wide["equivalent"] and wide["p_tost"] <= r["p_tost"]
    # alpha sets the interval level
    r10 = tost_equivalence(d, cl, margin=0.5, alpha=0.10, n_boot=3000, seed=11)
    assert r10["ci_level"] == pytest.approx(0.80) and r10["ci"][0] >= r["ci"][0] and r10["ci"][1] <= r["ci"][1]


def test_tost_degenerate_and_invalid_input():
    one = tost_equivalence([0.0, 0.01, -0.01], ["a", "a", "a"], margin=0.5)
    assert one["equivalent"] is False and one["n_clusters"] == 1 and np.isnan(one["p_tost"])
    assert one["mean_diff"] == pytest.approx(0.0) and np.isnan(one["ci"][0])
    none = tost_equivalence([np.nan], ["a"], margin=0.5)
    assert none["equivalent"] is False and none["n"] == 0 and np.isnan(none["mean_diff"])
    # identical cluster means: no spread, the decision follows the position of the mean
    same = tost_equivalence([0.1] * 6, list("aabbcc"), margin=0.5)
    assert same["equivalent"] is True and same["equivalent_t"] is True and same["ci"] == pytest.approx([0.1, 0.1])
    far = tost_equivalence([0.9] * 6, list("aabbcc"), margin=0.5)
    assert far["equivalent"] is False and far["equivalent_t"] is False
    # NaNs are dropped with their labels
    d, cl = _clustered(0.0, 0.1, seed=5)
    d2 = d.copy()
    d2[::7] = np.nan
    assert tost_equivalence(d2, cl, margin=0.5)["n"] == int(np.isfinite(d2).sum())
    for bad in (0.0, -0.5):
        with pytest.raises(ValueError):
            tost_equivalence(d, cl, margin=bad)
    with pytest.raises(ValueError):
        tost_equivalence(d, cl, margin=0.5, alpha=0.6)
    with pytest.raises(ValueError):
        tost_equivalence(d, cl, margin=0.5, statistic="median")
    with pytest.raises(ValueError):
        tost_equivalence([1.0, 2.0], ["a"], margin=0.5)
