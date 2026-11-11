"""Metric and statistical-test correctness."""

import numpy as np
import pytest

from rsgar.evaluation import (auroc, epi, fsim, gmsd, iou, psnr, reflection_suppression_ratio, regional_metrics,
                              severity_metrics, ssim)
from rsgar.evaluation.statistical_tests import holm_bonferroni, paired_comparison


def test_psnr_known_value():
    a = np.zeros((16, 16, 3))
    b = np.full((16, 16, 3), 0.1)
    assert psnr(a, b) == pytest.approx(20.0, abs=1e-9)
    m = np.zeros((16, 16), bool)
    m[:8] = True
    c = b.copy()
    c[8:] = 0.5
    assert psnr(a, c, m) == pytest.approx(20.0, abs=1e-9)


def test_identical_images_are_perfect(clean_image):
    assert ssim(clean_image, clean_image) == pytest.approx(1.0, abs=1e-6)
    assert epi(clean_image, clean_image) == pytest.approx(1.0, abs=1e-6)
    assert gmsd(clean_image, clean_image) == pytest.approx(0.0, abs=1e-9)
    assert fsim(clean_image, clean_image) == pytest.approx(1.0, abs=1e-6)
    assert fsim(clean_image, clean_image, color=True) == pytest.approx(1.0, abs=1e-6)


def test_quality_metrics_degrade_monotonically(clean_image):
    rng = np.random.default_rng(0)
    vals = []
    for s in (0.01, 0.05, 0.15):
        x = np.clip(clean_image + rng.normal(0, s, clean_image.shape), 0, 1)
        vals.append((psnr(x, clean_image), ssim(x, clean_image), fsim(x, clean_image), epi(x, clean_image),
                     gmsd(x, clean_image)))
    v = np.array(vals)
    assert np.all(np.diff(v[:, 0]) < 0) and np.all(np.diff(v[:, 1]) < 0) and np.all(np.diff(v[:, 2]) < 0)
    assert np.all(np.diff(v[:, 3]) < 0) and np.all(np.diff(v[:, 4]) > 0)


def test_auroc_and_iou():
    s = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0, 0, 1, 1])
    assert auroc(s, y) == 1.0
    assert auroc(-s, y) == 0.0
    assert auroc(np.ones(4), y) == 0.5
    a = np.array([1, 1, 0, 0], bool)
    assert iou(a, a) == 1.0 and iou(a, ~a) == 0.0


def test_severity_metrics_perfect_estimate():
    rng = np.random.default_rng(0)
    gt = np.clip(rng.uniform(0, 1, (64, 64)), 0, 1).astype(np.float32)
    m = severity_metrics(gt, gt / gt.max(), gt, subsample=1)
    assert m["PLCC"] == pytest.approx(1.0) and m["SROCC"] == pytest.approx(1.0)
    assert m["RMSE"] == pytest.approx(0.0) and m["AUROC_high"] == pytest.approx(1.0) and m["mIoU"] == pytest.approx(1.0)


def test_reflection_suppression_ratio_and_regional(clean_image):
    inp = np.clip(clean_image + 0.1, 0, 1)
    assert reflection_suppression_ratio(clean_image, inp, clean_image) == pytest.approx(1.0)
    assert reflection_suppression_ratio(inp, inp, clean_image) == pytest.approx(0.0)
    masks = {"a": np.ones(clean_image.shape[:2], bool)}
    r = regional_metrics(clean_image, clean_image, masks, inp)
    assert r["SSIM_a"] == pytest.approx(1.0, abs=1e-6) and r["EPI_a"] == pytest.approx(1.0, abs=1e-6)


def test_paired_tests_and_holm():
    rng = np.random.default_rng(0)
    b = rng.normal(30, 2, 40)
    a = b + 0.5 + rng.normal(0, 0.2, 40)
    c = paired_comparison(a, b)
    assert c["p_wilcoxon"] < 1e-4 and c["p_wilcoxon_greater"] < 1e-4 and c["win_rate"] > 0.9
    assert c["ci95_lo"] > 0 and c["rank_biserial"] > 0.9 and c["cohens_dz"] > 1
    lower = paired_comparison(-a, -b, higher_is_better=False)
    assert lower["win_rate"] > 0.9
    p = [0.01, 0.04, 0.03, float("nan")]
    adj = holm_bonferroni(p)
    assert all(x >= y for x, y in zip(adj[:3], p[:3])) and np.isnan(adj[3])
    assert adj[0] == pytest.approx(0.03)
