"""Pure helpers of the experiment and report scripts (no experiment is run here)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runner():
    return _load("run_rq_experiments")


@pytest.fixture(scope="module")
def report():
    return _load("generate_report_assets")


# ------------------------------------------------------------------ experiment runner
def test_rq3_keeps_one_learner_across_subsets(runner):
    base = runner.rq3_configs(hgb_available=False)
    assert len(base) == 31 + 4 + 5 and runner.RQ3_HGB not in [c["name"] for c in base]
    sup = [c for c in base if c["mode"] == "supervised"]
    assert len(sup) == 34 and all(c["fusion_model"] == "logistic" for c in sup)
    assert all(c["fusion_model"] is None for c in base if c["mode"] != "supervised")
    with_hgb = runner.rq3_configs(hgb_available=True)
    extra = [c for c in with_hgb if c.get("fusion_model") == "hgb"]
    assert len(with_hgb) == len(base) + 1 and [c["name"] for c in extra] == [runner.RQ3_HGB]
    assert extra[0]["k"] == 5 and extra[0]["use_gate"] and extra[0]["use_guided"]
    assert [c["name"] for c in with_hgb if c["name"] == runner.RQ3_FULL] == [runner.RQ3_FULL]


def test_paired_uses_sources_and_holm_covers_cluster_p_values(runner):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(48):
        src = f"photo{i % 8}"
        base = rng.normal(20, 2)
        rows.append({"image": f"{i:04d}", "source": src, "method": "A", "PSNR": base + 0.5 + rng.normal(0, 0.1),
                     "EPI": 0.9})
        rows.append({"image": f"{i:04d}", "source": src, "method": "B", "PSNR": base, "EPI": 0.9 + rng.normal(0, 0.01)})
    comps = [runner.paired(rows, "A", "B", m) for m in ("PSNR", "EPI")]
    assert comps[0]["n"] == 48 and comps[0]["n_clusters"] == 8 and len(comps[0]["ci_cluster"]) == 2
    runner.holm_all(comps)
    for c in comps:
        assert c["p_holm"] >= c["p_wilcoxon"] and c["p_cluster_holm"] >= c["p_cluster"]
    assert comps[0]["p_cluster"] == pytest.approx(2 / 2 ** 8)        # all 8 sources favour A: exact signed-rank p
    assert comps[0]["p_cluster_holm"] == pytest.approx(2 * comps[0]["p_cluster"])
    legacy = [{k: v for k, v in r.items() if k != "source"} for r in rows]      # rows without a source column
    assert "n_clusters" not in runner.paired(legacy, "A", "B", "PSNR")


# ------------------------------------------------------------------ report generator
def _comp(b, metric, diff, p_holm, p_src=None, ci=None, n_clusters=18):
    c = {"a": "RSGAR", "b": b, "metric": metric, "n": 120, "mean_diff": diff, "p_wilcoxon": p_holm / 2,
         "p_holm": p_holm, "win_rate": 0.6, "ci95_lo": diff - 0.1, "ci95_hi": diff + 0.1}
    if p_src is not None:
        c.update({"n_clusters": n_clusters, "p_cluster": p_src / 2, "p_cluster_holm": p_src,
                  "ci_cluster": list(ci or (diff - 0.3, diff + 0.3))})
    return c


def test_cluster_sentence_reports_changed_conclusions(report):
    rq2 = {"comparisons": [_comp(report.CONST, "PSNR", 0.22, 0.20, 0.40, (-0.2, 0.6)),
                           _comp("Input", "PSNR", 0.67, 0.001, 0.09, (-0.05, 1.3)),
                           _comp(report.UNIF, "PSNR", 1.90, 0.0001, 0.001, (1.2, 2.6)),
                           _comp(report.LB, "PSNR", -0.5, 0.2, 0.01, (-0.9, -0.1))]}
    lines = report.cluster_sentences(rq2, [(report.CONST, "PSNR"), ("Input", "PSNR"), (report.UNIF, "PSNR")])
    text = " ".join(lines)
    assert "120 test images are crops of 18 source photographs" in text
    assert "2 are significant at 0.05 at image level and 2 at source level" in text
    assert "1 lose significance at source level (Input / PSNR)" in text
    assert "1 gain it (Li & Brown 2014 / PSNR)" in text
    assert "CI excludes zero in 2 of 4 comparisons" in text
    assert "1 of these 3 headline conclusions change at source level" in text
    same = {"comparisons": [_comp("Input", "PSNR", 0.67, 0.001, 0.004)]}
    assert "None of these 1 headline conclusions changes" in " ".join(
        report.cluster_sentences(same, [("Input", "PSNR")]))
    legacy = {"comparisons": [_comp("Input", "PSNR", 0.67, 0.001)]}             # result file without cluster fields
    assert "contains no source-level" in report.cluster_sentences(legacy)[0]
    few = {"comparisons": [dict(_comp("Input", "PSNR", 0.67, 0.001, 0.5, n_clusters=2), p_cluster=float("nan"),
                                p_cluster_holm=float("nan"))]}
    assert "cannot be computed" in " ".join(report.cluster_sentences(few))


def test_component_sentence_names_negligible_components(report):
    agg = {"RSGAR": {"PSNR": 21.050}, "RSGAR w/o variational": {"PSNR": 21.044},
           "RSGAR w/o pyramid": {"PSNR": 21.055}, "RSGAR veil-only": {"PSNR": 20.90}}
    text = report.component_sentence(agg)
    assert "(ablated variant − full RSGAR" in text                  # sign: effect of removing the component
    assert "the Track-1 variational solver changes global PSNR by -0.006 dB" in text
    assert "Laplacian-pyramid blending (replaced by a per-pixel mix) changes global PSNR by +0.005 dB" in text
    assert "below 0.05 dB, so these components do not measurably contribute" in text
    assert "Above the threshold: everything beyond veil subtraction" in text and "(-0.150 dB)" in text
    none = report.component_sentence({"RSGAR": {"PSNR": 21.0}, "RSGAR w/o pyramid": {"PSNR": 20.0}})
    assert "No ablated component changes global PSNR by less than 0.05 dB" in none
    assert report.component_sentence({"RSGAR": {"PSNR": 21.0}}) is None          # rows absent: say nothing


def test_tuning_sentences_handle_new_and_legacy_files(report):
    def g(floor, psnr, pooled, folds=None):
        d = {"severity_floor": floor, "veil": {"dcp_power": 2.0}, "PSNR": psnr, "PSNR_low": 34.0, "PSNR_high": 15.0,
             "low_loss_vs_input": pooled}
        if folds is not None:
            d.update({"fold_low_loss": folds, "worst_fold_low_loss": max(folds), "admissible": max(folds) <= 1.0})
        return d
    grid = [g(0.3, 21.5, 0.93, [0.4, 0.9, 1.5]), g(0.4, 21.2, 0.6, [0.3, 0.6, 0.9])]
    new = {"rule": "worst-fold rule", "n_images": 60, "n_sources": 15, "max_low_loss_db": 1.0, "grid": grid,
           "selected": grid[1], "folds": [{"fold": k, "n_images": 20, "sources": ["a"]} for k in range(3)]}
    text = " ".join(report.tuning_sentences(new))
    assert "3 source-grouped folds of 20, 20, 20 images" in text and "from 15 sources" in text
    assert "0.30 dB, 0.60 dB, 0.90 dB (worst fold 0.90 dB, limit 1 dB)" in text
    assert "1 of 2 settings satisfy the limit in every fold" in text
    assert "pooled-mean rule would have selected severity floor 0.3" in text and "worst-fold loss is 1.50 dB" in text
    none_ok = dict(new, grid=[grid[0]], selected=grid[0])
    assert "No setting satisfies the limit in every fold" in " ".join(report.tuning_sentences(none_ok))
    old_grid = [g(0.3, 21.5, 0.93)]
    legacy = {"rule": "max global PSNR s.t. low-severity PSNR loss <= 1 dB (calibration split)", "n_images": 60,
              "grid": old_grid, "selected": old_grid[0]}
    assert "predates the per-fold rule" in " ".join(report.tuning_sentences(legacy))
    assert report.tuning_sentences(None) == []


def test_fusion_sentences_only_claim_what_the_files_contain(report):
    row = {"PLCC": 0.526, "SROCC": 0.52, "RMSE": 0.3, "AUROC_high": 0.83, "PSNR": 21.05, "PSNR_low": 34.2,
           "PSNR_high": 14.3, "FP_clean": 0.30, "k": 5, "mode": "supervised"}
    legacy = {"aggregate": {report.RQ3_FULL: {k: v for k, v in row.items() if k != "FP_clean"}}}
    assert "contains no gradient-boosted fusion configuration" in report.fusion_sentences(legacy)[0]
    hgb = dict(row, PLCC=0.60, FP_clean=0.12, PSNR=21.4, PSNR_low=34.9)
    rq3 = {"aggregate": {report.RQ3_FULL: row, report.RQ3_HGB: hgb},
           "fusion_models": {"main_pipeline": "hgb", "config_fusion_model": "auto", "hgb_available": True,
                             "hgb_selected_by_calibration": True,
                             "calibration": {"cv": {"n_folds": 3, "grouping": "transmission source", "fp_weight": 1.0,
                                                    "hgb": {"score": 0.80, "logloss": 0.55, "fp_rate": 0.25,
                                                            "plcc": 0.56},
                                                    "logistic": {"score": 1.02, "logloss": 0.58, "fp_rate": 0.44,
                                                                 "plcc": 0.50}}}}}
    text = " ".join(report.fusion_sentences(rq3))
    assert "PLCC of 0.600 against 0.526" in text and "12.0% against 30.0%" in text
    assert "better on PLCC and better on clean-pixel FP rate" in text
    assert "calibration selected gradient boosting" in text and "used the gradient-boosted fusion" in text
    worse = {"aggregate": {report.RQ3_FULL: row, report.RQ3_HGB: dict(row, PLCC=0.50, FP_clean=0.35)}}
    assert "not better on PLCC and not better on clean-pixel FP rate" in " ".join(report.fusion_sentences(worse))
