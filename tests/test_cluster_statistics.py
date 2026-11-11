"""Cluster-aware (source-level) statistics: pseudo-replication must not inflate significance."""

import numpy as np
import pytest

from rsgar.evaluation.statistical_tests import (bootstrap_ci, cluster_bootstrap_ci, cluster_comparison,
                                                cluster_means, holm_bonferroni, paired_comparison)


def test_cluster_means_by_hand():
    labels, means, counts = cluster_means([1.0, 3.0, 10.0, 0.0, 2.0], ["b", "b", "a", "c", "c"])
    assert labels == ["a", "b", "c"]
    assert means.tolist() == [10.0, 2.0, 1.0] and counts.tolist() == [1.0, 2.0, 2.0]
    with pytest.raises(ValueError):
        cluster_means([1.0, 2.0], ["a"])


def test_paired_comparison_without_clusters_is_unchanged():
    rng = np.random.default_rng(0)
    b = rng.normal(30, 2, 40)
    a = b + 0.5 + rng.normal(0, 0.2, 40)
    plain = paired_comparison(a, b)
    assert not any(k in plain for k in ("n_clusters", "p_cluster", "ci_cluster"))
    clustered = paired_comparison(a, b, clusters=[f"s{i % 8}" for i in range(40)])
    for k, v in plain.items():                       # image-level outputs are identical beside the new ones
        assert clustered[k] == pytest.approx(v, nan_ok=True), k
    assert clustered["n_clusters"] == 8 and len(clustered["ci_cluster"]) == 2


def test_pseudo_replication_is_exposed_by_cluster_test():
    """Six sources with 20 near-identical crops each: 120 'images' but only six independent observations."""
    rng = np.random.default_rng(3)
    source_effect = np.array([0.9, 0.7, 1.1, 0.8, -0.3, 0.6])       # five sources favour a, one does not
    clusters = np.repeat([f"src{k}" for k in range(6)], 20)
    d = np.repeat(source_effect, 20) + rng.normal(0, 0.02, 120)
    b = rng.normal(25, 3, 120)
    c = paired_comparison(b + d, b, clusters=clusters)
    assert c["n"] == 120 and c["n_clusters"] == 6
    assert c["p_wilcoxon"] < 1e-6                     # image level: "overwhelming" evidence
    assert c["p_cluster"] > 0.05                      # source level: 5 of 6 sources cannot reach 0.05
    assert c["p_cluster"] == pytest.approx(0.0625)    # exact two-sided signed-rank p for ranks {+6,+5,+4,+3,+2,-1}
    assert c["mean_diff_cluster"] == pytest.approx(source_effect.mean(), abs=0.01)
    assert c["win_rate_cluster"] == pytest.approx(5 / 6)
    # the cluster bootstrap interval is much wider than the image-level one and brackets the mean
    w_img = c["ci95_hi"] - c["ci95_lo"]
    w_src = c["ci_cluster"][1] - c["ci_cluster"][0]
    assert w_src > 2.5 * w_img
    assert c["ci_cluster"][0] < c["mean_diff"] < c["ci_cluster"][1]


def test_consistent_effect_is_significant_at_cluster_level():
    rng = np.random.default_rng(1)
    clusters = np.repeat(np.arange(18), 6)
    d = np.repeat(rng.uniform(0.2, 0.8, 18), 6) + rng.normal(0, 0.05, 108)
    c = cluster_comparison(d, clusters)
    assert c["n_clusters"] == 18 and c["p_cluster"] < 1e-4 and c["p_cluster_greater"] < 1e-4
    assert c["ci_cluster"][0] > 0
    worse = cluster_comparison(d, clusters, higher_is_better=False)     # same data, lower-is-better metric
    assert worse["win_rate_cluster"] == 0.0 and worse["p_cluster_greater"] > 0.99
    assert worse["p_cluster"] == pytest.approx(c["p_cluster"])


def test_cluster_bootstrap_matches_image_bootstrap_for_singleton_clusters():
    rng = np.random.default_rng(5)
    d = rng.normal(0.3, 1.0, 60)
    lo_c, hi_c = cluster_bootstrap_ci(d, np.arange(60), seed=0)
    lo_i, hi_i = bootstrap_ci(d, seed=1)
    assert lo_c == pytest.approx(lo_i, abs=0.06) and hi_c == pytest.approx(hi_i, abs=0.06)
    assert all(np.isnan(cluster_bootstrap_ci(d, ["only"] * 60)))


def test_nan_pairs_are_dropped_together_with_their_cluster_label():
    a = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0])
    b = np.array([0.5, 1.0, 1.0, np.nan, 4.0, 5.5, 6.0])
    c = paired_comparison(a, b, clusters=["x", "x", "gone", "gone", "y", "z", "z"])
    assert c["n"] == 5 and c["n_clusters"] == 3
    assert np.isnan(c["p_cluster"])                   # fewer than five source means: not testable
    with pytest.raises(ValueError):
        paired_comparison(a, b, clusters=["x", "y"])


def test_holm_applies_to_cluster_p_values():
    adj = holm_bonferroni([0.0625, 0.001, float("nan"), 0.02])
    assert adj[1] == pytest.approx(0.003) and adj[3] == pytest.approx(0.04) and adj[0] == pytest.approx(0.0625)
    assert np.isnan(adj[2])
