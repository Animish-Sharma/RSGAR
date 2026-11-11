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
