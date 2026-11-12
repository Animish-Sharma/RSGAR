"""Safety gate (src/rsgar/safety_gate.py): exact bounds, CRC/LTT validity by simulation, β roots, scorer."""

import pickle
import time

import numpy as np
import pytest
from numpy.polynomial.hermite_e import hermegauss
from scipy import stats

from rsgar import safety_gate as sg
from rsgar.evaluation.metrics import psnr


# ------------------------------------------------------------------ Clopper–Pearson
@pytest.mark.parametrize("e, expected", [(0, 0.0247), (1, 0.0389), (2, 0.0515), (10, 0.137), (21, 0.242)])
def test_clopper_pearson_known_values_n120(e, expected):
    u = sg.clopper_pearson_upper(e, 120)
    assert u == pytest.approx(expected, abs=6e-4)
    assert u == pytest.approx(stats.beta.ppf(0.95, e + 1, 120 - e), rel=1e-12)


def test_clopper_pearson_edges_and_interval():
    assert sg.clopper_pearson_upper(0, 494) == pytest.approx(0.0060, abs=5e-5)
    assert sg.clopper_pearson_upper(0, 120) == pytest.approx(1 - 0.05 ** (1 / 120), rel=1e-10)
    assert sg.clopper_pearson_upper(7, 7) == 1.0 and sg.clopper_pearson_upper(0, 0) == 1.0
    np.testing.assert_allclose(sg.clopper_pearson_upper(np.array([0, 1, 120]), 120),
                               [0.02466, 0.03889, 1.0], atol=1e-4)
    lo, hi = sg.clopper_pearson_interval(0, 20)
    assert lo == 0.0 and hi == pytest.approx(stats.beta.ppf(0.975, 1, 20))
    lo, hi = sg.clopper_pearson_interval(20, 20)
    assert hi == 1.0 and lo == pytest.approx(stats.beta.ppf(0.025, 20, 1))
    # agrees with scipy's exact binomial interval
    ref = stats.binomtest(7, 40).proportion_ci(confidence_level=0.95, method="exact")
    lo, hi = sg.clopper_pearson_interval(7, 40)
    assert lo == pytest.approx(ref.low, rel=1e-9) and hi == pytest.approx(ref.high, rel=1e-9)
    with pytest.raises(ValueError):
        sg.clopper_pearson_upper(5, 3)


# ------------------------------------------------------------------ CRC: k values, equivalences, safe end
def test_crc_k_values_n1309():
    assert [sg.crc_k(1309, a) for a in (0.05, 0.02, 0.01)] == [64, 25, 12]
    s = np.linspace(0, 1, 1309)
    for a, k in ((0.05, 64), (0.02, 25), (0.01, 12)):
        r = sg.crc_gate(s, np.ones(1309, bool), a, return_details=True)
        assert r.k == k and r.loss_sum == k and r.lam == s[k]     # tau = (k+1)-th smallest harmful score


def _explicit_threshold_losses(s, unit_loss, groups=None):
    """Loss matrix (units x thresholds) of the gate 'restore iff s < tau' on the descending grid."""
    taus = sg._desc_grid(s)
    L = (s[:, None] < taus[None, :]) * unit_loss[:, None]
    if groups is None:
        return L, taus
    names, inv = np.unique(groups, return_inverse=True)
    G = np.zeros((len(names), len(taus)))
    np.add.at(G, inv, L / np.bincount(inv)[inv][:, None])
    return G, taus


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gates_equal_general_crc(seed):
    rng = np.random.default_rng(seed)
    n = 157
    s = np.round(rng.normal(size=n), 1)                          # many ties
    h = rng.random(n) < 1 / (1 + np.exp(-2 * s))
    g = rng.integers(0, 35, size=n)
    for a in (0.05, 0.1, 0.3):
        L, taus = _explicit_threshold_losses(s, h.astype(float))
        t_gen = sg.crc_calibrate(L, taus, a).lam
        assert sg.crc_gate(s, h, a) == t_gen == sg.crc_gate_clustered(s, h, np.arange(n), a)
        G, taus = _explicit_threshold_losses(s, h.astype(float), g)
        assert sg.crc_gate_clustered(s, h, g, a) == sg.crc_calibrate(G, taus, a).lam
    d = rng.normal(0, 3, size=n) - h * 2
    lossdb = np.clip(-d, 0, 10) / 10
    L, taus = _explicit_threshold_losses(s, lossdb)
    assert sg.crc_gate_db(s, d, 0.4) == sg.crc_calibrate(L, taus, 0.04).lam
    G, taus = _explicit_threshold_losses(s, lossdb, g)
    r = sg.crc_gate_db(s, d, 0.4, groups=g, return_details=True)
    assert r.lam == sg.crc_calibrate(G, taus, 0.04).lam and r.level == "source" and r.scale == 10.0
    assert r.adjusted_risk <= 0.04 + 1e-12


def test_general_crc_safe_end_and_monotonize():
    lam = np.array([3.0, 2.0, 1.0, 0.0])                        # permissive -> safe
    L = np.ones((10, 4))
    L[:, -1] = 0.0
    r = sg.crc_calibrate(L, lam, 0.05)                          # B/(n+1) = 0.091 > alpha: nothing admissible
    assert r.lam == 0.0 and not r.admissible and r.extra["index"] == 3
    r = sg.crc_calibrate(np.vstack([L] * 10), lam, 0.05)        # only the safe end is admissible
    assert r.lam == 0.0 and r.admissible
    assert sg.crc_gate(np.arange(10.0), np.ones(10, bool), 0.05) == -np.inf
    assert sg.crc_gate_clustered(np.arange(10.0), np.ones(10, bool), np.arange(10), 0.05) == -np.inf
    assert sg.crc_beta(np.full(10, 0.3), 0.05) == 0.0
    assert sg.crc_gate(np.arange(100.0), np.zeros(100, bool), 0.05) == np.inf   # no harmful image
    # non-monotone rows are monotonized (Corollary 1): result equals that on the running max
    rng = np.random.default_rng(0)
    Lr = (rng.random((200, 6)) < np.linspace(0.6, 0.0, 6)).astype(float)
    Lr[:, -1] = 0
    Lm = np.maximum.accumulate(Lr[:, ::-1], axis=1)[:, ::-1]
    r1, r2 = sg.crc_calibrate(Lr, np.arange(6.0), 0.2), sg.crc_calibrate(Lm, np.arange(6.0), 0.2)
    assert r1.lam == r2.lam and not r1.extra["was_monotone"]
    with pytest.raises(ValueError):
        sg.crc_calibrate(L * 2, lam, 0.05)                      # loss above B


# ------------------------------------------------------------------ CRC validity by simulation
def test_image_level_crc_simulation():
    rng = np.random.default_rng(1)
    reps, n, alpha, ph = 4000, 50, 0.1, 0.3
    h = rng.random((reps, n)) < ph
    s = rng.normal(size=(reps, n)) + h                           # harmful images score higher
    taus = np.array([sg.crc_gate(s[i], h[i], alpha) for i in range(reps)])
    risk = ph * stats.norm.cdf(taus - 1.0)                       # exact P(restored and harmful | tau)
    se = risk.std(ddof=1) / np.sqrt(reps)
    assert risk.mean() <= alpha + 4 * se + 1e-3
    assert risk.mean() >= alpha - 2 / (n + 1)                    # CRC is tight (Thm. 2): not vacuous
    # the naive budget floor(n*alpha) (no B/(n+1) correction) would be invalid here
    naive = []
    for i in range(reps):
        hs = np.sort(s[i][h[i]])
        k = int(np.floor(n * alpha))
        naive.append(hs[k] if k < len(hs) else np.inf)
    assert (ph * stats.norm.cdf(np.array(naive) - 1.0)).mean() > alpha + 4 * se


def test_clustered_crc_simulation():
    """Sources share a random effect that drives both harm and score; only sources are exchangeable."""
    rng = np.random.default_rng(2)
    reps, K, alpha, c = 3000, 30, 0.1, 0.8
    taus = np.empty(reps)
    for i in range(reps):
        sizes = 1 + rng.poisson(3, size=K)
        u = rng.normal(size=K)
        g = np.repeat(np.arange(K), sizes)
        ug = u[g]
        h = rng.random(len(g)) < 1 / (1 + np.exp(-(-1.0 + 1.2 * ug)))
        s = h + c * ug + rng.normal(size=len(g))
        taus[i] = sg.crc_gate_clustered(s, h, g, alpha)
    x, w = hermegauss(80)
    w = w / w.sum()
    pu = 1 / (1 + np.exp(-(-1.0 + 1.2 * x)))
    tt = np.clip(taus, -50, 50)                                  # +-inf -> Phi = 1 / 0
    risk = (w * pu * stats.norm.cdf(tt[:, None] - 1.0 - c * x[None, :])).sum(1)   # E[source loss | tau]
    se = risk.std(ddof=1) / np.sqrt(reps)
    assert risk.mean() <= alpha + 4 * se + 1e-3
    assert risk.mean() >= alpha - 2 / (K + 1) - 0.02


def test_db_loss_crc_simulation():
    """(s, dPSNR) bivariate normal; exact expected clipped dB loss of restored images."""
    rng = np.random.default_rng(3)
    reps, n, alpha_db, bmax = 3000, 60, 0.3, 10.0
    mu_d, sd_d, sd_n = 0.5, 2.0, 1.5
    mu_s, var_s, cov = -mu_d, sd_d ** 2 + sd_n ** 2, -sd_d ** 2
    taus = np.empty(reps)
    for i in range(reps):
        d = rng.normal(mu_d, sd_d, size=n)
        s = -d + rng.normal(0, sd_n, size=n)
        taus[i] = sg.crc_gate_db(s, d, alpha_db, b_max=bmax)
    # E[1{s < tau} min((-d)+, B)] by numerical integration over s of E[min(Z+, B) | s], Z = -d | s Gaussian
    grid = np.linspace(mu_s - 12 * np.sqrt(var_s), mu_s + 12 * np.sqrt(var_s), 200_001)
    mz = -(mu_d + cov / var_s * (grid - mu_s))
    sz = np.sqrt(sd_d ** 2 - cov ** 2 / var_s)

    def pos_part(a):                                             # E[(Z - a)+]
        zz = (mz - a) / sz
        return (mz - a) * stats.norm.cdf(zz) + sz * stats.norm.pdf(zz)

    dens = stats.norm.pdf(grid, mu_s, np.sqrt(var_s)) * (pos_part(0.0) - pos_part(bmax))
    cum = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(grid))])
    risk = np.interp(np.clip(taus, grid[0], grid[-1]), grid, cum)
    se = risk.std(ddof=1) / np.sqrt(reps)
    assert cum[-1] > alpha_db                                    # always restoring would violate the target
    assert risk.mean() <= alpha_db + 4 * se + 1e-3
    assert risk.mean() >= alpha_db - bmax * 2 / (n + 1)


def test_resplit_validity_mean_risk_below_alpha():
    rng = np.random.default_rng(4)
    K = 120
    sizes = 1 + rng.poisson(4, size=K)
    g = np.repeat(np.arange(K), sizes)
    u = rng.normal(size=K)[g]
    h = rng.random(len(g)) < 1 / (1 + np.exp(-(-1.2 + u)))
    s = h + 0.7 * u + rng.normal(size=len(g))
    for method in ("crc", "crc_clustered"):
        v = sg.resplit_validity(s, h, groups=g if method == "crc_clustered" else None, alpha=0.05,
                                n_splits=1000, method=method, seed=1)
        assert v["mean_risk"] <= 0.05 + 4 * v["se_risk"] and 0 < v["mean_coverage"] < 1
        assert len(v["risk"]) == 1000
    d = rng.normal(0.5, 2, size=len(g)) - 2 * h
    v = sg.resplit_validity(s, d, groups=g, alpha=0.3, method="crc_db", n_splits=500, seed=2)
    assert v["level"] == "source" and v["mean_risk"] <= 0.3 + 4 * v["se_risk"]


# ------------------------------------------------------------------ Learn-then-Test
def _cond_risk(tau, ph=0.3, mu=1.5):
    a = ph * stats.norm.cdf(tau - mu)
    b = (1 - ph) * stats.norm.cdf(tau)
    with np.errstate(invalid="ignore"):
        return np.where(a + b > 0, a / np.maximum(a + b, 1e-300), 0.0)


def test_ltt_conditional_simulation():
    rng = np.random.default_rng(5)
    reps, n, alpha, delta, ph = 2000, 400, 0.15, 0.1, 0.3
    fit = rng.normal(size=20_000) + 1.5 * (rng.random(20_000) < ph)          # independent "fitting split"
    fixed_grid = np.quantile(fit, np.linspace(0.05, 1.0, 20))
    viol = {"default": 0, "fixed": 0, "every_rank": 0}
    cover = {"default": [], "fixed": [], "every_rank": []}
    for _ in range(reps):
        h = rng.random(n) < ph
        s = rng.normal(size=n) + 1.5 * h
        for name, grid, lv in (("default", None, None), ("fixed", fixed_grid, None),
                               ("every_rank", None, np.arange(1, n + 1) / n)):
            r = sg.ltt_conditional_gate(s, h, alpha, delta, grid=grid, levels=lv, return_details=True)
            if r.certified:
                viol[name] += int(_cond_risk(r.threshold) > alpha)
                assert r.cp_upper <= alpha + 1e-12            # p <= delta  <=>  CP(1-delta) upper <= alpha
            cover[name].append(r.coverage if r.certified else 0.0)
    slack = 3 * np.sqrt(delta * (1 - delta) / reps)
    for name in viol:
        assert viol[name] / reps <= delta + slack, name
        assert np.mean(cover[name]) > 0.2, name                 # certification is not vacuous


def test_ltt_details():
    s = np.arange(200.0)
    assert sg.ltt_conditional_gate(s, np.zeros(200, bool), 0.05) == np.inf
    assert sg.ltt_conditional_gate(s, np.ones(200, bool), 0.05) == -np.inf
    assert sg.ltt_min_accepted(0.05, 0.1) == 45 and sg.ltt_min_accepted(0.1, 0.1) == 22
    h = np.zeros(200, bool)
    h[60:68] = True                                              # a block of 8 harmful images at s = 60..67
    r = sg.ltt_conditional_gate(s, h, 0.1, 0.1, return_details=True)
    # rank grid: ranks 22, 30, 40, ..., 200; ranks <= 60 have no harm (p = 0.9^r <= 0.1), rank 70 has 8
    np.testing.assert_array_equal(r.n_acc[:6], [22, 30, 40, 50, 60, 70])
    np.testing.assert_allclose(r.p_values, stats.binom.cdf(r.n_harm, r.n_acc, 0.1))
    assert r.threshold == 60.0 and r.n_accepted == 60 and r.n_harmful == 0 and r.certified
    assert r.cp_upper <= 0.1 < sg.clopper_pearson_upper(8, 70, 0.9)
    # a fixed grid whose first threshold accepts too few images certifies nothing (fixed sequence stops)
    assert sg.ltt_conditional_gate(s, h, 0.1, 0.1, grid=[3.0, 50.0, 60.0]) == -np.inf
    assert sg.ltt_conditional_gate(s, h, 0.1, 0.1, grid=[30.0, 50.0, 60.0, 100.0]) == 60.0


# ------------------------------------------------------------------ β roots and β-CRC
def _harm_bruteforce(x, r, t, betas, delta, mask=None, eval_mask=None):
    m = 1.0 if mask is None else (mask[..., None] if mask.ndim == 2 else mask)
    p0 = psnr(x, t, eval_mask)
    return np.array([psnr(x + b * m * (r - x), t, eval_mask) < p0 - delta for b in betas])


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("delta", [0.0, 1.0])
def test_beta_roots_match_bruteforce(seed, delta):
    rng = np.random.default_rng(seed)
    x = rng.random((12, 10, 3))
    r = rng.random((12, 10, 3))
    w = rng.uniform(-0.3, 1.0)                                   # b ranges from negative to positive
    t = x + w * (r - x) + 0.1 * rng.normal(size=x.shape)
    mask = [None, (rng.random((12, 10)) > 0.4).astype(float), rng.random((12, 10))][seed % 3]
    emask = None if seed < 3 else rng.random((12, 10)) > 0.3
    root = sg.beta_roots(x, r, t, delta, mask=mask, eval_mask=emask, beta_max=np.inf)
    betas = np.linspace(0, 5, 5001)
    harm = _harm_bruteforce(x, r, t, betas, delta, mask, emask)
    assert np.isfinite(root) and root < 5
    first = betas[np.argmax(harm)] if harm.any() else np.inf
    assert abs(first - root) <= 1e-3 + 1e-9
    assert not harm[betas <= root - 1e-3].any() and harm[betas >= root + 1e-3].all()   # an up-ray
    if root > 1e-6:
        assert not _harm_bruteforce(x, r, t, [root * (1 - 1e-7)], delta, mask, emask)[0]
    assert _harm_bruteforce(x, r, t, [root * (1 + 1e-6) + 1e-9], delta, mask, emask)[0]
    a, b, c = sg.beta_sufficient_stats(x, r, t, mask, emask)
    assert sg.beta_roots_from_stats(a, b, c, delta, beta_max=np.inf) == pytest.approx(root, rel=1e-12)


def test_beta_roots_vectorised_and_special_cases():
    rng = np.random.default_rng(7)
    stats_ = [sg.beta_sufficient_stats(rng.random((6, 6, 3)), rng.random((6, 6, 3)), rng.random((6, 6, 3)))
              for _ in range(20)]
    a, b, c = map(np.array, zip(*stats_))
    vec = sg.beta_roots_from_stats(a, b, c, 0.5, beta_max=np.inf)
    one = [sg.beta_roots_from_stats(*abc, 0.5, beta_max=np.inf) for abc in stats_]
    np.testing.assert_allclose(vec, one, rtol=1e-12)
    x = rng.random((8, 8, 3))
    t = rng.random((8, 8, 3))
    assert sg.beta_roots(x, t, t, 0.0) == np.inf                 # perfect restoration: only helps on [0, 1]
    assert sg.beta_roots(x, t, t, 1.0) == np.inf
    assert sg.beta_roots(x, t, t, 0.0, beta_max=np.inf) == pytest.approx(2.0)    # = 1 + 10^(delta/20)
    assert sg.beta_roots(x, x, t, 1.0, beta_max=np.inf) == np.inf                # no change at all
    assert sg.beta_roots(x, 2 * x - t, t, 0.0) == 0.0             # moves away from t: harms at any beta > 0
    with pytest.raises(ValueError):
        sg.beta_roots(x, t, t, -1.0)


def test_crc_beta_order_statistic_and_clustered():
    rng = np.random.default_rng(8)
    n = 300
    bs = np.where(rng.random(n) < 0.2, np.inf, rng.gamma(2.0, 0.4, size=n))
    for a in (0.05, 0.1):
        k = sg.crc_k(n, a)
        assert sg.crc_beta(bs, a) == min(np.sort(bs)[k], 1.0)
        assert sg.crc_beta(bs, a, beta_max=np.inf) == np.sort(bs)[k]
        assert sg.crc_beta_clustered(bs, np.arange(n), a, beta_max=np.inf) == np.sort(bs)[k]
        grid = np.concatenate([np.unique(bs[np.isfinite(bs)]), [np.inf]])[::-1]   # permissive -> safe
        grid = np.concatenate([grid, [0.0]])
        L = (bs[:, None] < grid[None, :]).astype(float)
        assert sg.crc_calibrate(L, grid, a).lam == sg.crc_beta(bs, a, beta_max=np.inf)
    g = rng.integers(0, 50, size=n)
    r = sg.crc_beta_clustered(bs, g, 0.1, return_details=True)
    assert 0 <= r.lam <= 1 and r.adjusted_risk <= 0.1 + 1e-12 and r.n == len(np.unique(g))


# ------------------------------------------------------------------ per-pixel gate
def test_pixel_gate_equals_general_crc():
    rng = np.random.default_rng(9)
    n = 40
    S = [np.round(rng.random((10, 12)), 2) for _ in range(n)]
    D = [rng.random((10, 12)) < 0.2 + 0.6 * s for s in S]       # damage is likelier at high scores
    C = [rng.random((10, 12)) < 0.6 for _ in range(n)]
    C[0][:] = False                                              # an image with no clean pixel
    taus = sg._desc_grid(np.concatenate([s.ravel() for s in S]))
    L = np.array([[np.sum((s < t) & d & c) / max(c.sum(), 1) for t in taus] for s, d, c in zip(S, D, C)])
    for a in (0.05, 0.1):
        ref = sg.crc_calibrate(L, taus, a).lam
        assert sg.crc_pixel_gate(S, D, C, a) == ref == sg.crc_pixel_gate(S, D, C, a, grid=taus)
        coarse = sg.crc_pixel_gate(S, D, C, a, grid=8)
        assert coarse <= ref                                     # any grid is valid, coarse = more conservative
    g = np.repeat(np.arange(10), 4)
    Gm = np.array([L[g == k].mean(0) for k in range(10)])
    r = sg.crc_pixel_gate(S, D, C, 0.2, groups=g, return_details=True)
    assert r.lam == sg.crc_calibrate(Gm, taus, 0.2).lam and r.level == "source" and 0 <= r.coverage <= 1
    dm = sg.pixel_damage(np.zeros((4, 4, 3)), np.full((4, 4, 3), 0.1), np.zeros((4, 4, 3)))
    assert dm.all() and not sg.pixel_damage(np.zeros((4, 4)), np.full((4, 4), 0.001), np.zeros((4, 4))).any()


# ------------------------------------------------------------------ non-inferiority and certificates
def test_noninferiority_and_harm_certificate():
    rng = np.random.default_rng(10)
    g = np.repeat(np.arange(30), 5)
    d = rng.normal(0.3, 1.0, size=150) + rng.normal(0, 0.5, size=30)[g]
    r = sg.noninferiority_mean(d, groups=g, margin_db=1.0)
    means = np.array([d[g == k].mean() for k in range(30)])
    lb = means.mean() - stats.t.ppf(0.95, 29) * means.std(ddof=1) / np.sqrt(30)
    assert r["primary"] == "source_t" and r["lower_bound"] == pytest.approx(lb) and r["noninferior"]
    assert r["source_boot_lower"] < means.mean() and np.isfinite(r["cluster_boot_lower_pooled"])
    assert 0 < r["p_sign_flip"] < 0.05
    r = sg.noninferiority_mean(d - 3.0, margin_db=1.0)
    assert r["primary"] == "image_t" and not r["noninferior"] and r["p_t"] > 0.5
    c = sg.harm_rate_certificate(np.r_[np.full(110, 0.5), np.full(10, -2.0)], delta_db=1.0, alpha=0.15)
    assert c["n_harm"] == 10 and c["cp_upper"] == pytest.approx(0.137, abs=6e-4) and c["certified_image"]
    hd = np.r_[np.full(140, 0.2), np.full(10, -5.0)]
    c = sg.harm_rate_certificate(hd, 1.0, groups=g, alpha=0.1)
    assert c["source_mean_rate"] == pytest.approx(10 / 150) and c["n_sources_any_harm"] == 2
    assert c["sources_any_harm_cp_upper"] == pytest.approx(sg.clopper_pearson_upper(2, 30))
    assert c["source_t_upper"] > c["source_mean_rate"] and c["source_boot_upper"] >= c["source_mean_rate"]


# ------------------------------------------------------------------ risk–coverage curves
def test_risk_coverage_and_augrc():
    rng = np.random.default_rng(11)
    n = 500
    h = rng.random(n) < 0.25
    s = np.round(rng.normal(size=n) + h, 1)                      # ties
    cur = sg.risk_coverage_curve(s, h, gain=rng.normal(size=n))
    p = h.mean()
    auroc = stats.mannwhitneyu(s[h], s[~h]).statistic / (h.sum() * (~h).sum())
    assert cur["augrc"] == pytest.approx((1 - auroc) * p * (1 - p) + p * p / 2, rel=1e-10)
    assert cur["coverage"][0] == 0 and cur["coverage"][-1] == 1 and cur["generalized_risk"][-1] == pytest.approx(p)
    tau = cur["thresholds"][7]
    assert cur["coverage"][7] == pytest.approx(np.mean(s < tau))
    assert sg.random_gate_curve(h)["augrc"] == pytest.approx(p / 2)
    assert sg.oracle_gate_curve(h)["augrc"] == pytest.approx(p * p / 2)
    assert sg.oracle_gate_curve(h, gain=np.where(h, -2.0, 1.0))["augrc"] == pytest.approx(p * p / 2)
    assert sg.oracle_gate_curve(h)["augrc"] <= cur["augrc"] <= sg.random_gate_curve(h)["augrc"]


# ------------------------------------------------------------------ harm features and scorer
def test_harm_features_finite_and_fast():
    rng = np.random.default_rng(12)
    x = rng.random((256, 256, 3)).astype(np.float32)
    out = np.clip(x + 0.05 * rng.normal(size=x.shape), 0, 1).astype(np.float32)
    S = rng.random((256, 256)).astype(np.float32)
    f = sg.harm_features(x, out, S, deep_out=rng.random((256, 256, 3)))
    assert all(np.isfinite(v) for v in f.values()) and "deep_diff_s_lt0.2" in f and len(f) >= 20
    f0 = sg.harm_features(x, x, np.zeros((256, 256)))           # degenerate: constant S, no change
    assert all(np.isfinite(v) for v in f0.values()) and f0["chg_mean"] == 0 and "deep_diff_mean" not in f0
    big = rng.random((512, 512, 3)).astype(np.float32)
    sg.harm_features(big, big * 0.9, S.repeat(2, 0).repeat(2, 1))
    t0 = time.perf_counter()
    sg.harm_features(big, big * 0.9, S.repeat(2, 0).repeat(2, 1))
    assert time.perf_counter() - t0 < 0.5                       # ~0.05 s; generous bound for a shared machine


@pytest.mark.parametrize("method", ["logistic", "quantile"])
def test_harm_scorer_deterministic_picklable_and_informative(method):
    rng = np.random.default_rng(13)
    n = 400
    X = rng.normal(size=(n, 5))
    dps = 1.0 - 1.5 * X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.8, size=n)
    feats = [dict(zip("abcde", row)) for row in X]
    s1 = sg.HarmScorer(method=method).fit(feats, dps).score(feats)
    m2 = sg.HarmScorer(method=method).fit(feats, dps)
    s2 = m2.score(feats)
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m2)).score(feats), s2)
    np.testing.assert_array_equal(m2.score(X), s2)                # dict and matrix input agree
    harm = dps < -1.0
    auroc = stats.mannwhitneyu(s2[harm], s2[~harm]).statistic / (harm.sum() * (~harm).sum())
    assert auroc > 0.8                                            # larger score = more harmful
    const = sg.HarmScorer().fit(feats, np.full(n, 5.0))           # single class: constant score, no crash
    assert np.all(const.score(feats) == 0.0)
