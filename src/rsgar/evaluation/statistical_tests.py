r"""Statistical hypothesis testing for RQ1–RQ4.

* **Paired Wilcoxon signed-rank test** (two-sided and one-sided) with the
  matched-pairs rank-biserial correlation
  :math:`r_{rb} = (W^+ - W^-)/(W^+ + W^-)` as effect size.
* **Paired t-test** with Cohen's :math:`d_z = \bar\Delta / s_\Delta`.
* **Bootstrap** 95 % confidence interval of the mean paired difference.
* **Holm–Bonferroni** step-down correction for families of tests.
* **Pearson / Spearman** correlation with p-values.
* **Cluster-level analysis** for images that share a source photograph
  (pseudo-replication): the per-image paired differences are averaged within
  each cluster, a Wilcoxon signed-rank test is run on the cluster means (the
  cluster, not the image, is the unit of analysis), and a *cluster bootstrap*
  (clusters resampled with replacement, every image of a drawn cluster kept)
  gives a 95 % confidence interval of the mean paired difference.
* **Exact cluster sign-flip test** (:func:`cluster_sign_flip_test`) – the
  permutation test on the per-cluster mean differences, exhaustive over all
  :math:`2^n` sign patterns for :math:`n \le 20` clusters; the primary test of
  ``docs/EVALUATION_PLAN.md`` (18 source photographs).
* **Equivalence (TOST)** (:func:`tost_equivalence`) – two one-sided tests
  against a pre-stated margin :math:`\pm m` with a cluster bootstrap, for
  claims of the form "does no harm".
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


def _clean_pairs(a: Sequence[float], b: Sequence[float]):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


def bootstrap_ci(d: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0):
    if len(d) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def cluster_means(d: Sequence[float], clusters: Sequence) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Mean of ``d`` within each cluster: ``(labels, means, counts)`` (labels sorted)."""
    d = np.asarray(d, dtype=np.float64)
    lab = np.asarray([str(c) for c in clusters])
    if len(lab) != len(d):
        raise ValueError("clusters must have one label per paired sample")
    names, inv = np.unique(lab, return_inverse=True)
    counts = np.bincount(inv, minlength=len(names)).astype(np.float64)
    sums = np.bincount(inv, weights=d, minlength=len(names))
    return names.tolist(), sums / np.maximum(counts, 1.0), counts


def cluster_bootstrap_ci(d: Sequence[float], clusters: Sequence, n_boot: int = 5000, alpha: float = 0.05,
                         seed: int = 0) -> Tuple[float, float]:
    """Cluster (block) bootstrap CI of the mean of ``d``.

    Whole clusters are resampled with replacement and every sample of a drawn
    cluster is kept, so the statistic is the same pooled mean as the image-level
    ``mean_diff`` while the interval reflects the between-cluster variability.
    Returns ``(nan, nan)`` with fewer than two clusters.
    """
    _, means, counts = cluster_means(d, clusters)
    k = len(means)
    if k < 2:
        return float("nan"), float("nan")
    sums = means * counts
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot = sums[idx].sum(1) / counts[idx].sum(1)
    return float(np.percentile(boot, 100 * alpha / 2)), float(np.percentile(boot, 100 * (1 - alpha / 2)))


def cluster_comparison(d: Sequence[float], clusters: Sequence, higher_is_better: bool = True,
                       n_boot: int = 5000, seed: int = 0) -> Dict[str, object]:
    """Cluster-level analysis of paired differences ``d = a - b``.

    * ``n_clusters`` – number of distinct clusters;
    * ``mean_diff_cluster`` – unweighted mean of the cluster means of ``d``;
    * ``win_rate_cluster`` – fraction of clusters whose mean favours ``a``;
    * ``p_cluster`` / ``p_cluster_greater`` – two-sided / one-sided (``a`` better)
      Wilcoxon signed-rank test on the cluster means (NaN with fewer than five
      non-zero cluster means, where the exact test cannot reach 0.05 anyway);
    * ``ci_cluster`` – ``[lo, hi]`` cluster-bootstrap 95 % CI of the pooled mean of ``d``.
    """
    d = np.asarray(d, dtype=np.float64)
    nan = float("nan")
    if len(d) == 0:
        return {"n_clusters": 0, "mean_diff_cluster": nan, "win_rate_cluster": nan, "p_cluster": nan,
                "p_cluster_greater": nan, "ci_cluster": [nan, nan]}
    _, means, _ = cluster_means(d, clusters)
    better = means if higher_is_better else -means
    out: Dict[str, object] = {"n_clusters": int(len(means)), "mean_diff_cluster": float(means.mean()),
                              "win_rate_cluster": float(np.mean(better > 0))}
    nz = better[np.abs(better) > 1e-12]
    if len(nz) >= 5:
        out["p_cluster"] = float(stats.wilcoxon(nz, alternative="two-sided").pvalue)
        out["p_cluster_greater"] = float(stats.wilcoxon(nz, alternative="greater").pvalue)
    else:
        out["p_cluster"] = out["p_cluster_greater"] = nan
    out["ci_cluster"] = list(cluster_bootstrap_ci(d, clusters, n_boot=n_boot, seed=seed))
    return out


def paired_comparison(a: Sequence[float], b: Sequence[float], higher_is_better: bool = True,
                      clusters: Optional[Sequence] = None) -> Dict[str, float]:
    """Compare method ``a`` against method ``b`` on paired samples.

    Returns mean/median difference (``a - b``), win rate, Wilcoxon two-sided and
    one-sided (``a`` better) p-values, rank-biserial effect size, paired t-test
    and Cohen's ``d_z``, and a bootstrap CI of the mean difference.

    These image-level tests treat every pair as independent.  When ``clusters``
    (one label per pair, e.g. the source photograph) is given, the cluster-level
    results of :func:`cluster_comparison` – ``n_clusters``, ``p_cluster``,
    ``ci_cluster`` (and ``mean_diff_cluster``, ``win_rate_cluster``,
    ``p_cluster_greater``) – are returned beside them.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if clusters is not None:
        if len(clusters) != len(a):
            raise ValueError("clusters must have one label per paired sample")
        clusters = [c for c, k in zip(clusters, ok) if k]
    a, b = a[ok], b[ok]
    d = a - b
    if not higher_is_better:
        d_better = -d
    else:
        d_better = d
    out: Dict[str, float] = {"n": int(len(d)), "mean_a": float(a.mean()) if len(a) else float("nan"),
                             "mean_b": float(b.mean()) if len(b) else float("nan"),
                             "mean_diff": float(d.mean()) if len(d) else float("nan"),
                             "median_diff": float(np.median(d)) if len(d) else float("nan"),
                             "win_rate": float(np.mean(d_better > 0)) if len(d) else float("nan")}
    nz = d_better[np.abs(d_better) > 1e-12]
    if len(nz) >= 5:
        w2 = stats.wilcoxon(nz, alternative="two-sided")
        w1 = stats.wilcoxon(nz, alternative="greater")
        ranks = stats.rankdata(np.abs(nz))
        wp, wm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        out.update({"wilcoxon_W": float(w2.statistic), "p_wilcoxon": float(w2.pvalue),
                    "p_wilcoxon_greater": float(w1.pvalue), "rank_biserial": float((wp - wm) / (wp + wm))})
    else:
        out.update({"wilcoxon_W": float("nan"), "p_wilcoxon": float("nan"), "p_wilcoxon_greater": float("nan"),
                    "rank_biserial": float("nan")})
    if len(d) >= 3 and d.std() > 0:
        t = stats.ttest_rel(a, b)
        out.update({"t_stat": float(t.statistic), "p_ttest": float(t.pvalue),
                    "cohens_dz": float(d.mean() / d.std(ddof=1))})
    else:
        out.update({"t_stat": float("nan"), "p_ttest": float("nan"), "cohens_dz": float("nan")})
    lo, hi = bootstrap_ci(d)
    out.update({"ci95_lo": lo, "ci95_hi": hi})
    if clusters is not None:
        out.update(cluster_comparison(d, clusters, higher_is_better))
    return out


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (NaNs are passed through)."""
    p = np.asarray(pvals, dtype=np.float64)
    idx = np.where(np.isfinite(p))[0]
    adj = np.full_like(p, np.nan)
    if len(idx) == 0:
        return adj.tolist()
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def correlation(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    x, y = _clean_pairs(x, y)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return {"pearson_r": float("nan"), "pearson_p": float("nan"), "spearman_rho": float("nan"),
                "spearman_p": float("nan"), "n": int(len(x))}
    pr = stats.pearsonr(x, y)
    sr = stats.spearmanr(x, y)
    return {"pearson_r": float(pr[0]), "pearson_p": float(pr[1]), "spearman_rho": float(sr[0]),
            "spearman_p": float(sr[1]), "n": int(len(x))}


def mann_whitney(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Unpaired comparison (e.g. scenario A vs scenario B in RQ4)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return {"U": float("nan"), "p": float("nan")}
    r = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"U": float(r.statistic), "p": float(r.pvalue)}


def format_p(p: Optional[float]) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


# ==========================================================================
# Exact cluster-level inference and equivalence (docs/EVALUATION_PLAN.md)
# ==========================================================================
EXACT_MAX_CLUSTERS = 20     # 2^20 = 1 048 576 sign patterns are enumerated; above this the test is Monte Carlo


def _finite_clustered(diffs: Sequence[float], clusters: Sequence) -> Tuple[np.ndarray, List[str]]:
    d = np.asarray(diffs, dtype=np.float64).ravel()
    if len(clusters) != len(d):
        raise ValueError("clusters must have one label per paired difference")
    ok = np.isfinite(d)
    return d[ok], [str(c) for c, k in zip(clusters, ok) if k]


def cluster_sign_flip_test(diffs: Sequence[float], clusters: Sequence, n_monte_carlo: int = 100_000,
                           seed: int = 0, max_exact_clusters: int = EXACT_MAX_CLUSTERS) -> Dict[str, object]:
    r"""Sign-flip permutation test on per-cluster mean differences (the cluster is the unit of analysis).

    ``diffs`` are paired differences ``a - b`` (one per image) and ``clusters`` the label of each (e.g. the
    source photograph).  Non-finite differences are dropped.  With the cluster means
    :math:`m_1,\dots,m_n` (:func:`cluster_means`) the statistic is their unweighted mean

    .. math::
        t_{obs} = \frac1n\sum_{j=1}^{n} m_j .

    Under :math:`H_0` (the cluster means are independent and each is distributed symmetrically about 0)
    every sign pattern :math:`\varepsilon\in\{-1,+1\}^n` is equally likely, so the reference distribution
    is that of :math:`t(\varepsilon) = \frac1n\sum_j \varepsilon_j m_j`.  No normality and no minimum
    number of clusters is assumed.

    * :math:`n \le` ``max_exact_clusters`` (20): **exact** – all :math:`2^n` patterns are enumerated and
      :math:`p = \#\{\varepsilon : |t(\varepsilon)| \ge |t_{obs}|\}/2^n` (the observed pattern is one of
      them, so :math:`p \ge 2^{1-n}`; ties count as "at least as extreme").
    * otherwise **Monte Carlo** – ``n_monte_carlo`` random patterns (generator seeded with ``seed``) and
      :math:`p = (1 + \#\{|t(\varepsilon_b)| \ge |t_{obs}|\})/(1 + B)` (Phipson & Smyth 2010), never zero.

    Returns a dict:

    * ``p_value`` – two-sided p-value;
    * ``p_greater`` / ``p_less`` – one-sided p-values for a mean above / below zero (same enumeration);
    * ``statistic`` – :math:`t_{obs}`, the mean of the cluster means;
    * ``n_clusters`` – :math:`n`;
    * ``exact`` – ``True`` when all sign patterns were enumerated;
    * ``n_permutations`` – :math:`2^n` or ``n_monte_carlo``.

    With no finite difference all values are NaN (``n_clusters`` 0, ``exact`` False).  The smallest
    two-sided p-value is :math:`2^{1-n}`: 5 clusters cannot go below 0.0625, 18 clusters reach 7.6e-6.
    """
    d, lab = _finite_clustered(diffs, clusters)
    nan = float("nan")
    if len(d) == 0:
        return {"p_value": nan, "p_greater": nan, "p_less": nan, "statistic": nan, "n_clusters": 0,
                "exact": False, "n_permutations": 0}
    _, means, _ = cluster_means(d, lab)
    n = len(means)
    tol = 1e-9 * max(float(np.abs(means).sum()), 1e-300)      # ties between sign patterns despite rounding
    if n <= int(max_exact_clusters):
        sums = np.zeros(1)
        for m in means:                                       # all 2^n signed sums; index 0 = all signs +
            sums = np.concatenate([sums + m, sums - m])
        s_obs = float(sums[0])
        n_perm = int(sums.size)
        p_two = float(np.count_nonzero(np.abs(sums) >= abs(s_obs) - tol) / n_perm)
        p_gt = float(np.count_nonzero(sums >= s_obs - tol) / n_perm)
        p_lt = float(np.count_nonzero(sums <= s_obs + tol) / n_perm)
        exact = True
    else:
        s_obs = float(means.sum())
        n_perm = int(n_monte_carlo)
        if n_perm < 1:
            raise ValueError("n_monte_carlo must be positive when the test is not exhaustive")
        rng = np.random.default_rng(seed)
        c_two = c_gt = c_lt = 0
        done = 0
        chunk = max(1, min(n_perm, 4_000_000 // n))
        while done < n_perm:
            b = min(chunk, n_perm - done)
            sums = (rng.integers(0, 2, size=(b, n), dtype=np.int8) * 2 - 1).astype(np.float64) @ means
            c_two += int(np.count_nonzero(np.abs(sums) >= abs(s_obs) - tol))
            c_gt += int(np.count_nonzero(sums >= s_obs - tol))
            c_lt += int(np.count_nonzero(sums <= s_obs + tol))
            done += b
        p_two, p_gt, p_lt = ((1 + c) / (1 + n_perm) for c in (c_two, c_gt, c_lt))
        exact = False
    return {"p_value": float(p_two), "p_greater": float(p_gt), "p_less": float(p_lt),
            "statistic": float(s_obs / n), "n_clusters": int(n), "exact": bool(exact), "n_permutations": n_perm}


def tost_equivalence(diffs: Sequence[float], clusters: Sequence, margin: float, alpha: float = 0.05,
                     n_boot: int = 10_000, seed: int = 0, statistic: str = "cluster_mean") -> Dict[str, object]:
    r"""Equivalence of two paired methods by two one-sided tests (TOST) with a cluster bootstrap.

    ``diffs`` are paired differences ``a - b`` (one per image), ``clusters`` their labels, and ``margin``
    (:math:`m > 0`, in the unit of the metric) the largest difference that still counts as "the same".
    The two null hypotheses :math:`H_0^{-}:\Delta \le -m` and :math:`H_0^{+}:\Delta \ge +m` are each tested
    at level ``alpha``; equivalence :math:`|\Delta| < m` is declared when both are rejected (Schuirmann
    1987; Lakens 2017).  :math:`\Delta` is estimated by

    * ``statistic="cluster_mean"`` (default): the unweighted mean of the cluster means – the estimand of
      :func:`cluster_sign_flip_test`;
    * ``statistic="pooled"``: the mean over all images – the estimand of :func:`cluster_bootstrap_ci`.

    Whole clusters are resampled with replacement ``n_boot`` times (generator seeded with ``seed``); with
    the bootstrap replicates :math:`\Delta^*_b`,

    .. math::
        p_{lower} = \frac{1 + \#\{\Delta^*_b \le -m\}}{1 + B},\qquad
        p_{upper} = \frac{1 + \#\{\Delta^*_b \ge +m\}}{1 + B},

    so that "both below ``alpha``" is the statement that the percentile interval of level
    :math:`1 - 2\alpha` lies inside :math:`(-m, +m)`.

    Returns a dict:

    * ``mean_diff`` – the estimate of :math:`\Delta`;
    * ``ci`` – ``[lo, hi]`` percentile bootstrap interval of level ``ci_level`` = :math:`1 - 2\alpha`
      (90 % for ``alpha`` = 0.05), the interval that corresponds to the TOST decision;
    * ``p_lower`` – one-sided p-value of :math:`H_0^{-}` (small = not worse than :math:`-m`; on its own this
      is the *non-inferiority* test of ``a`` against ``b`` when higher is better);
    * ``p_upper`` – one-sided p-value of :math:`H_0^{+}` (small = not better than :math:`+m`);
    * ``p_tost`` – ``max(p_lower, p_upper)``;
    * ``equivalent`` – ``True`` when ``p_tost < alpha``;
    * ``margin``, ``alpha``, ``n`` (finite differences), ``n_clusters``, ``n_boot``, ``statistic``;
    * ``p_lower_t`` / ``p_upper_t`` / ``equivalent_t`` – the same TOST with one-sample *t* tests on the
      cluster means (:math:`n-1` degrees of freedom), a sensitivity check: the percentile bootstrap is
      slightly liberal with few clusters, so a claim that holds only for the bootstrap should say so.

    Non-finite differences are dropped.  With fewer than two clusters the p-values and the interval are NaN
    and ``equivalent`` is ``False``: equivalence is never declared by default.
    """
    if not (margin > 0):
        raise ValueError("margin must be positive")
    if not (0 < alpha < 0.5):
        raise ValueError("alpha must be in (0, 0.5)")
    if statistic not in ("cluster_mean", "pooled"):
        raise ValueError("statistic must be 'cluster_mean' or 'pooled'")
    d, lab = _finite_clustered(diffs, clusters)
    nan = float("nan")
    out: Dict[str, object] = {"mean_diff": nan, "ci": [nan, nan], "ci_level": float(1 - 2 * alpha), "p_lower": nan,
                              "p_upper": nan, "p_tost": nan, "equivalent": False, "margin": float(margin),
                              "alpha": float(alpha), "n": int(len(d)), "n_clusters": 0, "n_boot": int(n_boot),
                              "statistic": statistic, "p_lower_t": nan, "p_upper_t": nan, "equivalent_t": False}
    if len(d) == 0:
        return out
    _, means, counts = cluster_means(d, lab)
    k = len(means)
    sums = means * counts
    out["n_clusters"] = int(k)
    out["mean_diff"] = float(means.mean() if statistic == "cluster_mean" else sums.sum() / counts.sum())
    if k < 2:
        return out
    rng = np.random.default_rng(seed)
    boot = np.empty(int(n_boot))
    chunk = max(1, min(int(n_boot), 4_000_000 // k))
    for start in range(0, int(n_boot), chunk):
        idx = rng.integers(0, k, size=(min(chunk, int(n_boot) - start), k))
        boot[start:start + len(idx)] = (means[idx].mean(1) if statistic == "cluster_mean"
                                        else sums[idx].sum(1) / counts[idx].sum(1))
    p_lo = float((1 + np.count_nonzero(boot <= -margin)) / (1 + len(boot)))
    p_hi = float((1 + np.count_nonzero(boot >= margin)) / (1 + len(boot)))
    out.update({"ci": [float(np.percentile(boot, 100 * alpha)), float(np.percentile(boot, 100 * (1 - alpha)))],
                "p_lower": p_lo, "p_upper": p_hi, "p_tost": max(p_lo, p_hi),
                "equivalent": bool(max(p_lo, p_hi) < alpha)})
    # sensitivity check: classical TOST on the cluster means
    m, sd = float(means.mean()), float(means.std(ddof=1))
    if sd > 0:
        se = sd / np.sqrt(k)
        pt_lo = float(stats.t.sf((m + margin) / se, k - 1))
        pt_hi = float(stats.t.cdf((m - margin) / se, k - 1))
    else:
        pt_lo = 0.0 if m > -margin else 1.0
        pt_hi = 0.0 if m < margin else 1.0
    out.update({"p_lower_t": pt_lo, "p_upper_t": pt_hi, "equivalent_t": bool(max(pt_lo, pt_hi) < alpha)})
    return out
