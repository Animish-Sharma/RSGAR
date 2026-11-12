"""Frozen evaluation plan in the experiment runner, the tuning grid and the report generator.

* ``rsgar.tuning.operating_point_grid`` accepts the ``yang`` high-severity operator and the tune stage
  searches it (calibration split only, selection rule unchanged);
* ``scripts/run_rq_experiments.py``: masked PSNR / SSIM as primary metrics, the input-unchanged row, the
  Yang 2019 row, the exact sign-flip test with Holm families, the TOST of "no harm in clean regions", the
  ``severity.target`` option and the ``test_negatives`` split;
* ``scripts/generate_report_assets.py``: optional inputs (diagnostics, real-photo summary, hard negatives,
  masked metrics, families) are reported when present and stated as absent when they are not.

The statistics and the report are driven with synthetic rows and small temporary folders; three tests run the
worker tasks on one in-memory 128 px sample (packaged calibration, no data folder needed).
"""

import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PM, SM = "PSNR_masked", "SSIM_masked"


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


@pytest.fixture()
def cfg(runner):
    return runner.load_config(str(ROOT / "configs" / "default_config.yaml"))


# ====================================================================== tuning grid: the yang operator
def test_operating_point_grid_accepts_yang():
    from rsgar import tuning
    from rsgar.restoration import regime_operators
    assert tuning.HIGH_OPERATORS == regime_operators.HIGH_OPERATORS == ("native", "li_brown", "yang")
    grid = tuning.operating_point_grid((0.0, 0.2), (1.0,), ("native", "li_brown", "yang"), (0.0, 0.5))
    assert [g["high_operator"] for g in grid] == ["native"] * 2 + ["li_brown"] * 4 + ["yang"] * 2
    yang = [g for g in grid if g["high_operator"] == "yang"]
    assert yang == [{"severity_floor": 0.0, "veil": {"dcp_power": 1.0}, "high_operator": "yang"},
                    {"severity_floor": 0.2, "veil": {"dcp_power": 1.0}, "high_operator": "yang"}]
    assert all("li_brown_medium_mix" not in g for g in yang)            # the mix belongs to li_brown only
    # the native / li_brown part is the grid of earlier versions, entry for entry
    assert grid[:6] == tuning.operating_point_grid((0.0, 0.2), (1.0,), ("native", "li_brown"), (0.0, 0.5))
    assert tuning.operating_point_grid((0.3,), (2.0,), ("yang",)) == [
        {"severity_floor": 0.3, "veil": {"dcp_power": 2.0}, "high_operator": "yang"}]
    for bad in (("native", "bm3d"), (), ("Yang",)):
        with pytest.raises(ValueError):
            tuning.operating_point_grid((0.0,), (2.0,), bad)
    # every candidate is a valid restoration override of the pipeline
    for g in grid:
        assert regime_operators.hybrid_settings(g)[0] == g["high_operator"]


def test_selection_rule_is_unchanged_and_can_select_yang():
    from rsgar.tuning import operating_point_grid, select_operating_point
    grid = operating_point_grid((0.0, 0.2), (2.0,), ("native", "li_brown", "yang"))
    sources = ["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10

    def rows(psnr, losses):
        out = []
        for i, src in enumerate(sources):
            ident = {"image": f"{i:04d}", "source": src}
            out.append({**ident, "config": "input", "PSNR": 20.0, "PSNR_low": 35.0})
            out += [{**ident, "config": c, "PSNR": psnr[c], "PSNR_low": 35.0 - losses[c][i]} for c in range(len(grid))]
        return out

    fine, tail = [0.3] * 30, [2.0, 2.0] + [0.1] * 28            # tail: 20 % of one fold loses 2 dB
    # yang has the best PSNR at floor 0 but violates the tail condition there; at floor 0.2 it is admissible
    out = select_operating_point(rows([21.0, 20.5, 21.5, 21.2, 23.0, 22.0], [fine, fine, fine, fine, tail, fine]),
                                 len(grid), n_folds=3, candidates=grid)
    assert [t["high_operator"] for t in out["table"]] == ["native"] * 2 + ["li_brown"] * 2 + ["yang"] * 2
    assert [t["admissible"] for t in out["table"]] == [True, True, True, True, False, True]
    assert out["selected"] == 5 and out["selected_high_operator"] == "yang" and out["selected_setting"] == grid[5]
    assert out["rule_id"] == "worst_fold_tail" and out["selection"] == "admissible_max_psnr"
    # equal mean PSNR: the lower index wins, so native beats li_brown beats yang
    tie = select_operating_point(rows([22.0] * 6, [fine] * 6), len(grid), n_folds=3, candidates=grid)
    assert tie["selected"] == 0 and tie["selected_high_operator"] == "native"


# ====================================================================== tune stage
def fake_tune_map(runner, gains, masked=True):
    """``map_fn`` for ``tune_stage``: global PSNR gain ``gains[operator] - floor``, low-severity loss
    ``0.6 - floor``; ``PSNR_masked`` like ``task_tune`` writes it when ``masked``."""
    calls = []

    def run(fn, tasks, desc):
        assert fn is runner.task_tune
        calls.append((desc, len(tasks), len(tasks[0][3]), sorted({t[0] for t in tasks})))
        out = []
        for split, i, cfg, grid in tasks:
            rng = np.random.default_rng(i)
            base, low = 20.0 + rng.normal(0, 1), 35.0 + rng.normal(0, 1)
            ident = {"image": f"{i:04d}", "source": f"photo{i % 6}"}
            rows = [{**ident, "config": "input", "PSNR": base, "PSNR_low": low, "PSNR_med": 22.0, "PSNR_high": 14.0,
                     **({PM: base - 3.0} if masked else {})}]
            for gi, over in enumerate(grid):
                rc = runner.deep_update(copy.deepcopy(cfg["restoration"]), over)
                gain = gains[rc.get("high_operator", "native")] - rc["severity_floor"] \
                    - (0.2 if rc["pyramid_levels"] == 1 else 0.0)
                rows.append({**ident, "config": gi, "PSNR": base + gain, "PSNR_low": low - (0.6 - rc["severity_floor"]),
                             "PSNR_med": 23.0, "PSNR_high": 15.0, **({PM: base - 3.0 + 2 * gain} if masked else {})})
            out.append(rows)
        return out

    run.calls = calls
    return run


def test_tune_stage_searches_yang_by_default_and_records_the_target(runner, cfg):
    assert runner.TUNE_HIGH_OPERATORS == ("native", "li_brown", "yang")
    fake = fake_tune_map(runner, {"native": 1.0, "li_brown": 1.2, "yang": 1.5})
    tuned, rec = runner.tune_stage(fake, "some/data/synthetic/calib", list(range(18)), cfg)
    rec = json.loads(json.dumps(rec, default=float))
    assert [c[:3] for c in fake.calls] == [("tune (calib)", 18, 50), ("simplify (calib)", 18, 4)]
    assert all(c[3] == ["some/data/synthetic/calib"] for c in fake.calls)         # one split: the calibration split
    assert rec["search"]["high_operator"] == ["native", "li_brown", "yang"]
    assert [g["high_operator"] for g in rec["grid"]] == ["native"] * 10 + ["li_brown"] * 30 + ["yang"] * 10
    assert all("li_brown_medium_mix" not in g for g in rec["grid"][40:])
    assert rec["selected_index"] == 40 and rec["selected"]["high_operator"] == "yang"
    assert tuned["restoration"]["high_operator"] == "yang" and rec["tuned_restoration"]["high_operator"] == "yang"
    assert rec["rule_id"] == "worst_fold_tail" and rec["objective_metric"] == "PSNR"       # the rule is unchanged
    assert rec["split"] == "calibration" and rec["severity_target"] == "legacy"
    # masked PSNR is reported for the input row, every grid point and every simplification variant
    assert PM in rec["input"] and all(PM in g for g in rec["grid"])
    assert rec["selected"][PM] == pytest.approx(rec["input"][PM] + 3.0)
    assert all(PM in v for v in rec["simplification"]["variants"].values()) and PM in rec["simplification"]["input"]
    # rows of the operators that tuning did not select: the Li & Brown pair and the native row
    assert [m["name"] for m in runner.rq2_all_operator_methods(tuned)] == [
        runner.RSGAR_HYBRID, runner.RSGAR_HYBRID_ORACLE, runner.RSGAR_NATIVE]
    assert runner.rq2_extra_targets(tuned) == [runner.YANG, runner.RSGAR_NATIVE]
    # the selection among the first 40 candidates is what the two-operator search gives
    fake2 = fake_tune_map(runner, {"native": 1.0, "li_brown": 1.2, "yang": 1.5}, masked=False)
    _, rec2 = runner.tune_stage(fake2, "calib", list(range(18)), cfg, high_operators=("native", "li_brown"))
    assert fake2.calls[0][:3] == ("tune (calib)", 18, 40) and rec2["selected"]["high_operator"] == "li_brown"
    assert all(PM not in g for g in rec2["grid"])                                   # no column without the rows
    pair = copy.deepcopy(cfg)
    pair["severity"]["target"] = "pair"
    assert runner.tune_stage(fake_tune_map(runner, {"native": 1, "li_brown": 0, "yang": 0}), "calib", list(range(6)),
                             pair)[1]["severity_target"] == "pair"


def test_method_lists_with_the_yang_rows(runner, cfg):
    assert runner.high_operator_of(cfg) == "native"
    assert [m["name"] for m in runner.rq2_yang_operator_methods(cfg)] == [runner.RSGAR_YANG, runner.RSGAR_YANG_ORACLE]
    assert [m["oracle"] for m in runner.rq2_yang_operator_methods(cfg)] == [False, True]
    assert all(m["over"] == {"high_operator": "yang"} for m in runner.rq2_yang_operator_methods(cfg))
    assert runner.rq2_extra_targets(cfg) == [runner.YANG, runner.RSGAR_YANG]
    assert runner.rq2_all_targets(cfg) == runner.rq2_comparison_targets(cfg) + [runner.YANG, runner.RSGAR_YANG]
    assert {runner.YANG, runner.RSGAR_YANG, runner.RSGAR_YANG_ORACLE} <= set(runner.rq2_fsim_methods(cfg))
    lb = copy.deepcopy(cfg)
    lb["restoration"]["high_operator"] = "li_brown"
    assert [m["name"] for m in runner.rq2_all_operator_methods(lb)] == [
        runner.RSGAR_NATIVE, runner.RSGAR_YANG, runner.RSGAR_YANG_ORACLE]
    for c in (cfg, lb):                                             # no row name is produced twice
        names = [m["name"] for m in runner.rq2_all_operator_methods(c)]
        assert len(set(names)) == len(names)
    assert runner.FAMILY_A_TARGETS == ("Input", "Uniform RSGAR-ops S≡0.5", "Li & Brown 2014", "Yang 2019",
                                       "Uniform classical λ_med")
    assert runner.TOST_MARGINS == {"PSNR_low": 0.5, "SSIM_low": 0.01} and runner.ALPHA == 0.05


# ====================================================================== synthetic per-image rows
GAIN = {"Input": 0.0, "RSGAR": 2.0, "Uniform RSGAR-ops S≡0.5": 1.0, "Li & Brown 2014": 0.5, "Yang 2019": 0.3,
        "Uniform classical λ_med": -0.2}


def rq2_methods(runner, cfg, with_yang=True):
    floor = float(cfg["restoration"]["severity_floor"])
    return (["Input", runner.RSGAR_MAIN, runner.RSGAR_ORACLE] + [f"Uniform classical λ_{l}" for l in ("low", "med", "high")]
            + [runner.LI_BROWN, runner.LI_BROWN_EQ7] + ([runner.YANG] if with_yang else [])
            + [f"Uniform RSGAR-ops S≡{c}" for c in runner.RQ2_CONST]
            + [f"RSGAR floor={f}" for f in runner.RQ2_FLOORS if abs(f - floor) > 1e-9] + list(runner.RQ2_ABLATIONS)
            + [m["name"] for m in runner.rq2_all_operator_methods(cfg)])


def rq2_rows(runner, cfg, n=40, n_sources=10, with_yang=True, clean=(3,), harm=None, seed=0):
    """Per-image RQ2 rows as ``task_rq12`` writes them.  Masked PSNR = image level + ``GAIN[method]`` (others:
    +0.1) + small noise, NaN for the images of ``clean`` (empty mask); ``PSNR_low`` = 35 - ``harm[method]``
    (default: 0 for the input and RSGAR, 2 dB for every other method)."""
    rng = np.random.default_rng(seed)
    harm = harm or {}
    fsim = set(runner.rq2_fsim_methods(cfg))
    rows = []
    for i in range(n):
        ident = {"image": f"{i + 1:04d}", "source": f"photo{i % n_sources}"}
        level = 15.0 + rng.normal(0, 1.0)
        for name in rq2_methods(runner, cfg, with_yang):
            g = GAIN.get(name, 0.1)
            h = harm.get(name, 0.0 if name in ("Input", runner.RSGAR_MAIN) else 2.0)
            vals = {m: float(rng.uniform(0.2, 0.9)) for m in runner.GLOBAL_METRICS + runner.REGION_METRICS
                    if not (m.startswith("FSIM") and name not in fsim)}
            vals.update({PM: float("nan") if i in clean else level + g + rng.normal(0, 0.05),
                         SM: float("nan") if i in clean else 0.70 + 0.02 * g + rng.normal(0, 0.001),
                         "PSNR": level + 5 + 0.5 * g + rng.normal(0, 0.05), "SSIM": 0.8 + 0.01 * g,
                         "PSNR_low": 35.0 - h + rng.normal(0, 0.02), "SSIM_low": 0.95 - 0.02 * h + rng.normal(0, 0.0005),
                         "PSNR_high": 12.0 + g + rng.normal(0, 0.05), "PSNR_med": 20.0 + 0.5 * g})
            rows.append({**vals, **ident, "method": name})
    return rows


RQ4_CONDS = ["glass_double", "glass_single", "lighting_daylight", "lighting_lowlight", "reflection_diffuse",
             "reflection_specular", "texture_smooth", "texture_textured"]
RQ4_METHODS = ("Input", "RSGAR", "RSGAR (oracle S)", "Uniform (classical)", "Uniform (RSGAR ops, const. S)")


def rq4_rows(conds=RQ4_CONDS, n=16, n_sources=8, seed=0, masked=True):
    rng = np.random.default_rng(seed)
    gain = {"Input": 0.0, "RSGAR": 1.5, "RSGAR (oracle S)": 4.0, "Uniform (classical)": -0.5,
            "Uniform (RSGAR ops, const. S)": 1.0}
    rows = []
    for ci, c in enumerate(conds):
        for i in range(n):
            level = 16.0 + rng.normal(0, 1)
            for m in RQ4_METHODS:
                g = gain[m] * (2.0 if (m == "RSGAR" and c.endswith(("single", "lowlight"))) else 1.0)
                row = {"condition": c, "image": f"{c}/{i:04d}", "source": f"photo{i % n_sources}", "method": m,
                       "PSNR": level + 5 + 0.4 * g + rng.normal(0, 0.05), "SSIM": 0.8, "EPI": 0.9, "GMSD": 0.1,
                       "RSR": 0.2, "PSNR_low": 34.0, "PSNR_high": 14.0 + g, "EPI_low": 0.9,
                       "sev_PLCC": 0.5 + 0.02 * ci + rng.normal(0, 0.01), "sev_AUROC_high": 0.8, "sev_mIoU": 0.5}
                if masked:
                    row.update({PM: level + g + rng.normal(0, 0.05), SM: 0.7 + 0.01 * g})
                rows.append(row)
    return rows


RQ3_OTHERS = ["All 5, no gate", "All 5, no GF", "All 5, no gate, no GF", "All 5, entropy fusion (unsup.)"]


def rq3_rows(runner, n=20, n_sources=10, hgb=False, seed=0):
    rng = np.random.default_rng(seed)
    names = [runner.RQ3_FULL] + RQ3_OTHERS + ["Spatial"] + ([runner.RQ3_HGB] if hgb else [])
    rows = []
    for i in range(n):
        ident = {"image": f"{i:04d}", "source": f"photo{i % n_sources}"}
        level = 15.0 + rng.normal(0, 1)
        for k, name in enumerate(names):
            edge = 0.5 if name == runner.RQ3_FULL else 0.0
            rows.append({**ident, "config": name, "k": 1 if name == "Spatial" else 5,
                         "PLCC": 0.5 + 0.1 * edge + rng.normal(0, 0.005), "FP_clean": 0.3 - 0.1 * edge, "RMSE": 0.3,
                         "AUROC_high": 0.8, PM: level + edge + rng.normal(0, 0.02), "PSNR": level + 5,
                         "PSNR_low": 34.0, "PSNR_high": 14.0})
        rows.append({**ident, "config": runner.RQ3_INPUT, "k": 0, PM: level - 1.0, "PSNR": level + 4})
    return rows


# ====================================================================== exact test, Holm families, TOST
def test_exact_test_uses_sources_and_drops_missing_values(runner):
    rows = []
    for i in range(24):
        src = f"photo{i % 6}"
        rows.append({"image": f"{i:04d}", "source": src, "method": "A", PM: 20.5 + 0.01 * i if i != 5 else float("nan"),
                     "GMSD": 0.10})
        rows.append({"image": f"{i:04d}", "source": src, "method": "B", PM: 20.0 + 0.01 * i if i != 7 else None,
                     "GMSD": 0.12})
    d, clusters, key = runner.paired_diffs(rows, "A", "B", PM)
    assert key == "source" and len(d) == 22 == len(clusters) and np.allclose(d, 0.5)       # images 5 and 7 dropped
    c = runner.exact_comparison(rows, "A", "B", PM, True, family="x")
    assert (c["a"], c["b"], c["metric"], c["family"]) == ("A", "B", PM, "x")
    assert c["n"] == 22 and c["n_clusters"] == 6 and c["exact"] and c["n_permutations"] == 64
    assert c["p_exact"] == pytest.approx(2 / 64) and c["p_greater"] == pytest.approx(1 / 64)   # all 6 sources favour A
    assert c["mean_diff"] == pytest.approx(0.5) and c["mean_diff_cluster"] == pytest.approx(0.5)
    assert c["win_rate_cluster"] == 1.0 and c["ci_cluster"] == pytest.approx([0.5, 0.5])
    low = runner.exact_comparison(rows, "A", "B", "GMSD", False)          # lower is better: A wins in every source
    assert low["mean_diff"] == pytest.approx(-0.02) and low["win_rate_cluster"] == 1.0 and not low["higher_is_better"]
    # rows without a source column: every image is its own cluster (Monte Carlo above 20 clusters)
    bare = [{k: v for k, v in r.items() if k != "source"} for r in rows]
    c = runner.exact_comparison(bare, "A", "B", PM)
    assert c["cluster_key"] == "image" and c["n_clusters"] == 22 and not c["exact"] and c["n_permutations"] == 100_000
    # a metric that no row has: no data, NaN p-value
    none = runner.exact_comparison(rows, "A", "B", "FSIM")
    assert none["n"] == 0 and none["n_clusters"] == 0 and np.isnan(none["p_exact"])


def test_holm_family_corrects_within_the_family_and_drops_what_cannot_be_tested(runner):
    from rsgar.evaluation.statistical_tests import holm_bonferroni
    comps = [{"a": "RSGAR", "b": f"m{k}", "metric": PM, "n": 10, "p_exact": p}
             for k, p in enumerate((0.001, 0.04, 0.02, 0.5))]
    comps.append({"a": "RSGAR", "b": "m9", "metric": "FSIM", "n": 0, "p_exact": float("nan")})
    fam = runner.holm_family("A", comps, planned_size=6, dropped=[{"a": "RSGAR", "b": "gone", "reason": "not part"}])
    assert fam["id"] == "A" and fam["status"] == "confirmatory" and fam["planned_size"] == 6 and fam["size"] == 4
    assert [c["p_holm"] for c in fam["comparisons"]] == pytest.approx(holm_bonferroni([0.001, 0.04, 0.02, 0.5]))
    assert [c["significant"] for c in fam["comparisons"]] == [True, False, False, False] and fam["n_significant"] == 1
    assert [d.get("b") for d in fam["dropped"]] == ["gone", "m9"] and "no paired data" in fam["dropped"][1]["reason"]
    assert "Holm" in fam["correction"] and fam["alpha"] == 0.05
    empty = runner.holm_family("G", [], 7)
    assert empty["size"] == 0 and empty["comparisons"] == [] and empty["status"] == "secondary"


def test_tost_verdict_follows_the_decision_rule_of_the_plan(runner):
    def t(p_lo, p_hi, mean, margin=0.5):
        return {"p_lower": p_lo, "p_upper": p_hi, "mean_diff": mean, "margin": margin}

    assert runner.tost_verdict(t(0.01, 0.02, 0.1)) == "equivalent"
    assert runner.tost_verdict(t(0.001, 0.40, 0.9)) == "non_inferior_and_better"      # better by more than the margin
    assert runner.tost_verdict(t(0.001, 0.40, 0.3)) == "not_shown"        # upper test fails, not above the margin
    assert runner.tost_verdict(t(0.30, 0.001, -0.6)) == "not_shown"       # worse than the margin
    assert runner.tost_verdict(t(float("nan"), float("nan"), 0.0)) == "not_shown"     # fewer than two sources
    assert runner.tost_verdict({"p_lower_t": 0.01, "p_upper_t": 0.01, "mean_diff": 0, "margin": 0.5},
                               "p_lower_t", "p_upper_t") == "equivalent"


def test_rq2_families_follow_the_plan(runner, cfg):
    rows = rq2_rows(runner, cfg)
    fam = runner.rq2_families(rows, cfg)
    assert sorted(fam) == ["A", "B", "C", "D", "E"]
    a = fam["A"]
    assert a["status"] == "confirmatory" and a["planned_size"] == 5 and a["size"] == 5 and a["dropped"] == []
    assert [c["b"] for c in a["comparisons"]] == list(runner.FAMILY_A_TARGETS)
    assert all(c["metric"] == PM and c["a"] == "RSGAR" for c in a["comparisons"])
    for c in a["comparisons"]:                     # 10 sources, all favour RSGAR: exact p = 2 / 2^10, Holm x 5
        assert c["n"] == 39 and c["n_clusters"] == 10 and c["exact"]           # one image has no mask
        assert c["p_exact"] == pytest.approx(2 / 2 ** 10) and c["p_holm"] == pytest.approx(5 * 2 / 2 ** 10)
        assert c["significant"] and c["mean_diff"] == pytest.approx(2.0 - GAIN[c["b"]], abs=0.05)
    b = fam["B"]
    assert b["status"] == "secondary" and b["size"] == 15 and {c["metric"] for c in b["comparisons"]} == {SM, "PSNR", "SSIM"}
    assert all(c["p_holm"] >= c["p_exact"] for c in b["comparisons"])
    c_fam = fam["C"]
    assert [c["metric"] for c in c_fam["comparisons"]] == ["PSNR_high", "PSNR_low", "PSNR_high - PSNR_low"]
    assert all(c["b"] == "Uniform RSGAR-ops S≡0.5" for c in c_fam["comparisons"])
    high, low, contrast = c_fam["comparisons"]
    assert high["mean_diff"] == pytest.approx(1.0, abs=0.05) and low["mean_diff"] == pytest.approx(2.0, abs=0.02)
    assert contrast["mean_diff"] == pytest.approx(high["mean_diff"] - low["mean_diff"], abs=1e-9)
    assert contrast["contrast"] == ["PSNR_high", "PSNR_low"]
    d = fam["D"]
    targets = {c["b"] for c in d["comparisons"]}
    assert d["status"] == "exploratory" and d["planned_size"] is None
    assert not targets & set(runner.FAMILY_A_TARGETS) and not any("oracle" in t for t in targets)
    assert set(runner.RQ2_ABLATIONS) <= targets and {runner.RSGAR_HYBRID, runner.RSGAR_YANG} <= targets
    assert {m for m, _ in runner.FAMILY_D_METRICS} >= {c["metric"] for c in d["comparisons"]} >= {PM, SM, "PSNR_low"}
    assert all(x["metric"] == "FSIM" for x in d["dropped"])                 # FSIM exists for the main rows only
    assert d["size"] == len(d["comparisons"]) and all("p_holm" in c for c in d["comparisons"])
    # the Holm correction of one family never sees the p-values of another
    assert max(c["p_holm"] for c in a["comparisons"]) < min(1.0, 15 * 2 / 2 ** 10)
    # a comparator that is not part of the run is dropped before the correction
    fam2 = runner.rq2_families(rq2_rows(runner, cfg, with_yang=False), cfg)
    assert fam2["A"]["size"] == 4 and [x["b"] for x in fam2["A"]["dropped"]] == ["Yang 2019"]
    assert "not part of this run" in fam2["A"]["dropped"][0]["reason"]
    assert all(c["p_holm"] == pytest.approx(4 * 2 / 2 ** 10) for c in fam2["A"]["comparisons"])
    assert fam2["B"]["size"] == 12 and len(fam2["B"]["dropped"]) == 1
    # ablation rows that equal RSGAR by construction stay in family D and are marked
    off = runner.variant_config(cfg, "no_variational")
    marked = {c["b"] for c in runner.rq2_families(rq2_rows(runner, off), off)["D"]["comparisons"] if c.get("noop")}
    assert marked == {"RSGAR w/o variational"}
    json.dumps(fam, default=float)


def test_no_harm_family_is_a_tost_with_both_conditions(runner, cfg):
    fam = runner.rq2_families(rq2_rows(runner, cfg), cfg)["E"]
    assert fam["status"] == "confirmatory" and fam["margins"] == {"PSNR_low": 0.5, "SSIM_low": 0.01}
    assert "none" in fam["correction"] and fam["size"] == 2
    psnr, ssim = fam["comparisons"]
    assert (psnr["metric"], psnr["margin"], ssim["metric"], ssim["margin"]) == ("PSNR_low", 0.5, "SSIM_low", 0.01)
    assert psnr["a"] == "RSGAR" and psnr["b"] == "Input" and psnr["n_clusters"] == 10 and psnr["statistic"] == "cluster_mean"
    assert abs(psnr["mean_diff"]) < 0.05 and psnr["equivalent"] and psnr["verdict"] == "equivalent"
    assert ssim["verdict"] == "equivalent" and psnr["verdicts_agree"] and fam["claim_supported"] and fam["claim_supported_t"]
    # the baselines of the table are tested too, but outside the family
    desc = {(c["a"], c["metric"]): c for c in fam["descriptive"]}
    assert {a for a, _ in desc} == {"Uniform RSGAR-ops S≡0.5", "Uniform classical λ_med", "Li & Brown 2014", "Yang 2019"}
    assert desc[("Yang 2019", "PSNR_low")]["mean_diff"] == pytest.approx(-2.0, abs=0.02)
    assert desc[("Yang 2019", "PSNR_low")]["verdict"] == "not_shown"
    # RSGAR loses 1 dB in clean regions: the PSNR condition fails and with it the claim
    harmed = runner.rq2_families(rq2_rows(runner, cfg, harm={"RSGAR": 1.0}), cfg)["E"]
    assert harmed["comparisons"][0]["verdict"] == "not_shown" and not harmed["claim_supported"]
    assert harmed["comparisons"][0]["p_lower"] > 0.5 and harmed["comparisons"][0]["mean_diff"] == pytest.approx(-1.0, abs=0.02)
    # RSGAR better than the input by more than the margin on both metrics: non-inferior and better, claim kept
    better = runner.rq2_families(rq2_rows(runner, cfg, harm={"RSGAR": -1.0}), cfg)["E"]
    assert [c["verdict"] for c in better["comparisons"]] == ["non_inferior_and_better"] * 2 and better["claim_supported"]
    # one source: no test, no claim
    one = runner.rq2_families(rq2_rows(runner, cfg, n=6, n_sources=1, clean=()), cfg)["E"]
    assert not one["claim_supported"] and "fewer than two sources" in one["note"]
    assert runner.no_harm_family([{"image": "1", "source": "s", "method": "Input"}])["comparisons"] == []


def test_rq2_summary_leads_with_masked_metrics_and_keeps_the_secondary_ones(runner, cfg):
    rows = rq2_rows(runner, cfg, clean=(3, 4))
    rq2 = runner.rq2_summary(rows, cfg)
    assert rq2["primary_metrics"] == [PM, SM] and rq2["input_row"] == "Input" and rq2["severity_target"] == "legacy"
    assert rq2["mask"]["n_images_with_mask"] == 38 and rq2["mask"]["n_images"] == 40
    agg = rq2["aggregate"]
    assert {"Input", "Yang 2019", "RSGAR", runner.RSGAR_YANG, runner.RSGAR_YANG_ORACLE} <= set(agg)
    for m in ("Input", "RSGAR", "Yang 2019"):
        assert agg[m]["n"] == 40 and agg[m][PM + "_n"] == 38 == agg[m][SM + "_n"]       # images with a mask
        assert list(agg[m])[:4] == ["n", PM, PM + "_std", PM + "_n"]                    # the primary metric comes first
        assert {"PSNR", "SSIM", "GMSD", "EPI", "RSR", "PSNR_low", "PSNR_high"} <= set(agg[m])   # secondary: all kept
    assert agg["RSGAR"][PM] - agg["Input"][PM] == pytest.approx(2.0, abs=0.05)
    assert rq2["yang"]["present"] and [v["name"] for v in rq2["yang_operator_variants"]] == [
        runner.RSGAR_YANG, runner.RSGAR_YANG_ORACLE]
    by = {(c["b"], c["metric"]) for c in rq2["comparisons"]}
    assert {("Yang 2019", PM), ("Yang 2019", "PSNR"), ("Input", PM), ("Input", SM), (runner.RSGAR_YANG, PM)} <= by
    assert not any("oracle" in b for b, _ in by) and "secondary" in rq2["comparisons_status"]
    assert all("p_holm" in c and "p_cluster_holm" in c for c in rq2["comparisons"])
    assert sorted(rq2["families"]) == ["A", "B", "C", "D", "E"]
    pair = copy.deepcopy(cfg)
    pair["severity"]["target"] = "pair"
    assert runner.rq2_summary(rows, pair)["severity_target"] == "pair"
    json.loads(json.dumps(rq2, default=float))


def test_rq3_and_rq4_families(runner):
    fam = runner.rq3_families(rq3_rows(runner), "Spatial", hgb=False)
    f = fam["F"]
    assert f["size"] == 10 == f["planned_size"] and f["best_single_family"] == "Spatial"
    assert {c["b"] for c in f["comparisons"]} == set(RQ3_OTHERS) | {"Spatial"}
    assert {c["metric"] for c in f["comparisons"]} == {"PLCC", PM} and all(c["a"] == runner.RQ3_FULL for c in f["comparisons"])
    assert all(c["n_clusters"] == 10 and c["significant"] for c in f["comparisons"])     # p = 10 * 2 / 2^10
    assert fam["G"]["size"] == 0 and "no gradient-boosted model" in fam["G"]["dropped"][0]["reason"]
    g = runner.rq3_families(rq3_rows(runner, hgb=True), "Spatial", hgb=True)["G"]
    assert g["size"] == 7 and [c["metric"] for c in g["comparisons"]] == [m for m, _ in runner.FAMILY_G_METRICS]
    assert all(c["a"] == runner.RQ3_HGB and c["b"] == runner.RQ3_FULL for c in g["comparisons"])

    summ = runner.rq4_summary(rq4_rows(), RQ4_CONDS)
    assert summ["primary_metrics"] == [PM, SM] and summ["input_row"] == "Input"
    h, i = summ["families"]["H"], summ["families"]["I"]
    assert h["size"] == 24 == h["planned_size"] and h["status"] == "confirmatory"
    assert {c["condition"] for c in h["comparisons"]} == set(RQ4_CONDS)
    assert {c["b"] for c in h["comparisons"]} == {"Input", "Uniform (classical)", "Uniform (RSGAR ops, const. S)"}
    assert all(c["metric"] == PM and c["n_clusters"] == 8 and c["p_exact"] == pytest.approx(2 / 2 ** 8) for c in h["comparisons"])
    assert all(c["p_holm"] == pytest.approx(24 * 2 / 2 ** 8) and not c["significant"] for c in h["comparisons"])
    assert i["size"] == 8 == i["planned_size"] and i["status"] == "secondary" and "Mann-Whitney" in i["test"]
    assert [(c["factor"], c["quantity"]) for c in i["comparisons"]][:2] == [
        ("glass", "masked PSNR gain over the input"), ("glass", "PLCC")]
    glass = next(c for c in i["comparisons"] if c["factor"] == "glass" and c["quantity"].startswith("masked"))
    assert glass["means"]["glass_single"] - glass["means"]["glass_double"] == pytest.approx(1.5, abs=0.1)
    assert glass["significant"] and glass["p_holm"] >= glass["p"]
    cond = summ["conditions"]["glass_double"]
    assert cond["n_sources"] == 8 and cond["n_images"] == 16
    assert list(cond["aggregate"]["Input"])[:2] == ["n", PM] and cond["aggregate"]["RSGAR"][PM + "_n"] == 16
    assert {PM, SM, "PSNR"} <= set(cond["RSGAR_vs_input"]) and "p_wilcoxon" in cond["RSGAR_vs_input"][PM]
    assert summ["factors"]["glass"]["mean_masked_gain"]["glass_single"] == pytest.approx(3.0, abs=0.1)
    # only two conditions: the families shrink, nothing is invented
    small = runner.rq4_summary(rq4_rows(conds=RQ4_CONDS[:2]), RQ4_CONDS[:2])
    assert small["families"]["H"]["size"] == 6 == small["families"]["H"]["planned_size"]
    assert small["families"]["I"]["size"] == 2 and small["families"]["I"]["planned_size"] == 8
    # rows of an older run (no masked metrics): the family is empty and says why
    old = runner.rq4_summary(rq4_rows(masked=False), RQ4_CONDS)
    assert old["families"]["H"]["size"] == 0 and len(old["families"]["H"]["dropped"]) == 24
    json.loads(json.dumps(summ, default=float))


def test_identity_summary_with_hard_negatives(runner):
    def row(i, kind=None, psnr=50.0, fp=0.1):
        r = {"image": f"{i:04d}", "source": f"photo{i % 3}", "rsgar_psnr": psnr, "rsgar_epi": 0.99, "s0_psnr": 90.0,
             "s0_epi": 1.0, "uniform_psnr": 30.0, "uniform_epi": 0.98, "S_mean": 0.1, "S_p99": 0.4,
             "frac_processed": 0.2, "input_psnr": 100.0, "input_epi": 1.0, "S_fp_rate": fp, "S_high_rate": 0.01}
        if kind:
            r.update({"negative_kind": kind, "S_fp_rate_degraded": 2 * fp, "S_fp_rate_rest": fp / 2})
        return r

    clean = runner.identity_summary([row(i, psnr=40.0 + 2 * i) for i in range(4)])
    assert clean["n"] == 4 and clean["rsgar_psnr"] == {"mean": 43.0, "min": 40.0, "median": 43.0}
    assert clean["frac_rsgar_psnr_gt42"] == 0.5 and clean["input_psnr"]["min"] == 100.0 and "by_kind" not in clean
    assert "S_fp_rate_degraded" not in clean                               # no such column on the clean split
    neg = runner.identity_summary([row(0, "haze", 30.0, 0.4), row(1, "haze", 34.0, 0.2), row(2, "bokeh", 60.0, 0.05)])
    assert sorted(neg["by_kind"]) == ["bokeh", "haze"] and neg["by_kind"]["haze"]["n"] == 2
    assert neg["by_kind"]["haze"]["S_fp_rate"]["mean"] == pytest.approx(0.3)
    assert neg["by_kind"]["haze"]["frac_rsgar_psnr_gt42"] == 0.0 and neg["by_kind"]["bokeh"]["frac_rsgar_psnr_gt42"] == 1.0
    assert neg["S_fp_rate_degraded"]["mean"] == pytest.approx(2 * neg["S_fp_rate"]["mean"]) and neg["n_sources"] == 3


# ====================================================================== worker tasks on one small sample
@pytest.fixture(scope="module")
def samples(scenes):
    """One contaminated 128 px sample and one hazy reflection-free one, as ``SyntheticReflectionDataset`` returns them."""
    import cv2
    from rsgar.physics_synthesis import SynthesisParams, sample_params_extended, synthesize

    def small(img):
        return np.ascontiguousarray(cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA), np.float32)

    p = SynthesisParams(glass_type="single", thickness_mm=6.0, theta_deg=35.0, strength=0.6, mask_type="sheet",
                        sigma_r_min=2.0, sigma_r_max=4.0, seed=7)
    s = synthesize(small(scenes["coffee"]), small(scenes["astronaut"]), p, np.random.default_rng(7))
    pos = {"id": "0000", "mixture": s["mixture"], "transmission": s["transmission"],
           "severity_rel": s["severity_rel"], "severity_abs": s["severity_abs"],
           "meta": {"transmission_source": "coffee", "thickness_mm": 6.0, "glass_type": "single",
                    "sigma_r_mean": float(s["sigma_r"].mean()), "strength": 0.6, "W_mean": float(s["W"].mean()),
                    "severity_abs_mean": float(s["severity_abs"].mean()), "mask_type": "sheet"}}
    pn = sample_params_extended(np.random.default_rng(3), seed=3, negative_share=1.0, negative_kind="haze")
    n = synthesize(small(scenes["rocket"]), None, pn, np.random.default_rng(3))
    neg = {"id": "0001", "mixture": n["mixture"], "transmission": n["transmission"], "severity_rel": n["severity_rel"],
           "severity_abs": n["severity_abs"], "degradation": n["degradation"],
           "meta": {"transmission_source": "rocket", "negative_kind": "haze", "clean": True,
                    "scenario": dict(pn.scenario)}}
    return {"pos": pos, "neg": neg}


@pytest.fixture()
def worker(runner, samples, monkeypatch):
    """The worker-side entry points with ``_load`` returning the in-memory samples (index 0: contaminated,
    index 1: hard negative) and the packaged calibration."""
    monkeypatch.setattr(runner, "_load", lambda split, idx: copy.copy(samples["pos" if idx == 0 else "neg"]))
    monkeypatch.setattr(runner, "_MODELS", {})
    monkeypatch.setattr(runner, "_CAL", None)
    return runner


def test_severity_reference_follows_the_target_option(runner, samples, cfg):
    from rsgar.evaluation import metrics as M
    from rsgar.severity_target import pair_severity_target
    s = copy.copy(samples["pos"])
    rel, ab = runner.severity_reference(s, cfg)
    assert rel is s["severity_rel"] and ab is s["severity_abs"] and "_pair_target" not in s      # legacy: as before
    assert runner.severity_reference(s, None)[1] is s["severity_abs"]
    assert runner.severity_reference(s, {"severity": {}})[1] is s["severity_abs"]               # key absent: legacy
    pair = copy.deepcopy(cfg)
    pair["severity"]["target"] = "pair"
    rel_p, abs_p = runner.severity_reference(s, pair)
    expect = pair_severity_target(s["mixture"], s["transmission"])
    assert rel_p is abs_p and np.array_equal(abs_p, expect) and not np.allclose(abs_p, s["severity_abs"], atol=0.02)
    assert runner.severity_reference(s, pair)[1] is abs_p                                       # computed once
    legacy_masks, pair_masks = runner._region_masks(s, cfg), runner._region_masks(s, pair)
    assert np.array_equal(legacy_masks["high"], M.regime_masks(s["severity_abs"])["high"])
    assert np.array_equal(pair_masks["high"], M.regime_masks(expect)["high"])
    assert not np.array_equal(legacy_masks["low"], pair_masks["low"])
    with pytest.raises(ValueError):
        runner.severity_reference(s, {"severity": {"target": "oracle"}})

    class Model:                                   # the oracle rows restore with the reference map of the target
        def __init__(self, c):
            self.cfg, self.seen = c, None

        def restore(self, img, severity=None, severity_override=None, rcfg_override=None, li_brown_precomputed=None):
            self.seen = severity_override
            return type("R", (), {"restored": img})()

    for c, want in ((cfg, s["severity_abs"]), (pair, expect)):
        model = Model(c)
        runner._rsgar_variant(model, s, None, oracle=True)
        assert np.array_equal(model.seen, want)


def test_task_rq12_writes_masked_metrics_the_input_row_and_the_yang_row(worker, samples, cfg):
    from rsgar.evaluation import metrics as M
    from rsgar.restoration.baseline_yang import yang_restore
    s = samples["pos"]
    rows, info, pooled = worker.task_rq12(("test", 0, cfg, False))
    by = {r["method"]: r for r in rows}
    assert {"Input", "RSGAR", "RSGAR (oracle S)", "Yang 2019", "Li & Brown 2014", worker.RSGAR_YANG,
            worker.RSGAR_YANG_ORACLE, worker.RSGAR_HYBRID} <= set(by)
    assert len(by) == len(rows)
    for r in rows:                                  # every method: primary metrics first, earlier columns kept
        assert list(r)[:2] == [PM, SM] and np.isfinite(r[PM]) and np.isfinite(r[SM])
        assert {"PSNR", "SSIM", "GMSD", "EPI", "RSR", "PSNR_low", "PSNR_high", "SSIM_low", "source", "image"} <= set(r)
    # the input-unchanged row is the mixture scored by the same functions
    assert by["Input"][PM] == pytest.approx(M.masked_psnr(s["mixture"], s["transmission"], s["mixture"]))
    assert by["Input"][SM] == pytest.approx(M.masked_ssim(s["mixture"], s["transmission"], s["mixture"]))
    assert by["Input"]["PSNR"] == pytest.approx(M.psnr(s["mixture"], s["transmission"]))
    yang = yang_restore(s["mixture"])
    assert by["Yang 2019"][PM] == pytest.approx(M.masked_psnr(yang, s["transmission"], s["mixture"]))
    assert by["Yang 2019"]["PSNR"] == pytest.approx(M.psnr(yang, s["transmission"]))
    assert by["RSGAR (oracle S)"][PM] > by["Input"][PM]                 # the oracle map helps inside the mask
    assert info["severity_target"] == "legacy" and info["mask_frac"] == pytest.approx(
        float(M.reflection_mask(s["mixture"], s["transmission"]).mean()))
    assert info["severity_abs_mean"] == s["meta"]["severity_abs_mean"] and info["t_yang"] > 0
    assert info["frac_high_gt"] == pytest.approx(float((s["severity_abs"] >= 0.6).mean()))
    assert pooled.shape == (400, 3)

    # severity.target: pair -- strata, severity metrics and the oracle row follow the pair-based target;
    # outputs that do not depend on the target are identical
    pair = copy.deepcopy(cfg)
    pair["severity"]["target"] = "pair"
    rows_p, info_p, pooled_p = worker.task_rq12(("test", 0, pair, False))
    by_p = {r["method"]: r for r in rows_p}
    target = worker.severity_reference(copy.copy(s), pair)[1]
    assert info_p["severity_target"] == "pair" and info_p["severity_abs_mean"] == pytest.approx(float(target.mean()))
    assert info_p["frac_high_gt"] == pytest.approx(float((target >= 0.6).mean()))
    assert info_p["frac_high_gt"] != info["frac_high_gt"] and info_p["RMSE"] != info["RMSE"]
    assert np.array_equal(pooled_p[:, 0], pooled[:, 0]) and not np.array_equal(pooled_p[:, 2], pooled[:, 2])
    for m in ("Input", "RSGAR", "Yang 2019"):
        for k in (PM, SM, "PSNR", "SSIM"):
            assert by_p[m][k] == pytest.approx(by[m][k], rel=1e-9)        # same output, same pixels
    assert by_p["Input"]["PSNR_low"] != by["Input"]["PSNR_low"]           # another low-severity stratum
    assert by_p["RSGAR (oracle S)"]["PSNR"] != by["RSGAR (oracle S)"]["PSNR"]


def test_task_rq3_and_rq4_have_the_input_row_and_masked_metrics(worker, cfg):
    configs = [c for c in worker.rq3_configs() if c["name"] in (worker.RQ3_FULL, "All 5, no gate")]
    rows = worker.task_rq3(("test", 0, cfg, configs))
    assert [r["config"] for r in rows] == [c["name"] for c in configs] + [worker.RQ3_INPUT]
    inp = rows[-1]
    assert inp["k"] == 0 and "PLCC" not in inp and np.isfinite(inp[PM]) and np.isfinite(inp["PSNR"])
    assert all({PM, SM, "PSNR", "PLCC", "PSNR_low"} <= set(r) for r in rows[:-1])
    rows4 = worker.task_rq4(("glass_single", 0, cfg))
    by = {r["method"]: r for r in rows4}
    assert list(by) == ["Input", "RSGAR", "RSGAR (oracle S)", "Uniform (classical)", "Uniform (RSGAR ops, const. S)"]
    assert all(np.isfinite(r[PM]) and "sev_PLCC" in r for r in rows4) and by["Input"][PM] == pytest.approx(inp[PM])


def test_task_clean_scores_a_hard_negative(worker, samples, cfg):
    from rsgar.evaluation import metrics as M
    row = worker.task_clean(("test_negatives", 1, cfg))
    s = samples["neg"]
    assert row["negative_kind"] == "haze" and row["source"] == "rocket"
    assert row["input_psnr"] == 100.0 and row["input_epi"] == pytest.approx(1.0)       # the input against itself
    assert 0.0 <= row["S_high_rate"] <= row["S_fp_rate"] <= 1.0 and 0.0 <= row["frac_processed"] <= 1.0
    assert row["input_psnr_T"] == pytest.approx(M.psnr(s["mixture"], s["transmission"]))
    assert 0.0 < row["degraded_frac"] <= 1.0 and np.isfinite(row["rsgar_psnr"]) and np.isfinite(row["rsgar_psnr_T"])
    summ = worker.identity_summary([row])
    assert list(summ["by_kind"]) == ["haze"] and summ["n"] == 1
    plain = worker.task_clean(("clean", 0, cfg))                    # a sample without negative_kind: no extra columns
    assert "negative_kind" not in plain and "input_psnr_T" not in plain and {"input_psnr", "S_fp_rate"} <= set(plain)


# ====================================================================== main(): the clean stage and test_negatives
@pytest.mark.parametrize("negatives", [False, True])
def test_main_clean_stage_uses_test_negatives_when_present(runner, tmp_path, monkeypatch, capsys, negatives):
    data, res = tmp_path / "data", tmp_path / "out"
    for split, n in (("clean", 3),) + ((("test_negatives", 4),) if negatives else ()):
        for i in range(n):
            d = data / "synthetic" / split / f"{i:04d}"
            d.mkdir(parents=True)
            (d / "meta.json").write_text("{}")
    before = sorted(str(p.relative_to(data)) for p in data.rglob("*"))

    def fake_map(fn, tasks, desc):
        assert fn is runner.task_clean
        out = []
        for split, i, cfg in tasks:
            neg = Path(split).name == "test_negatives"
            r = {"image": f"{i:04d}", "source": f"photo{i}", "rsgar_psnr": 45.0 - 5 * i, "rsgar_epi": 0.99,
                 "s0_psnr": 90.0, "s0_epi": 1.0, "uniform_psnr": 30.0, "uniform_epi": 0.98, "S_mean": 0.1, "S_p99": 0.3,
                 "frac_processed": 0.1, "input_psnr": 100.0, "input_epi": 1.0, "S_fp_rate": 0.3 if neg else 0.1,
                 "S_high_rate": 0.0}
            if neg:
                r["negative_kind"] = ["haze", "bokeh"][i % 2]
            out.append(r)
        return out

    class FakeRunner:
        def __init__(self, workers, cal_path):
            pass

        map = staticmethod(fake_map)

        def close(self):
            pass

    monkeypatch.setattr(runner, "Runner", FakeRunner)
    monkeypatch.setattr(sys, "argv", ["run_rq_experiments.py", "--rq", "clean", "--no-tune", "--max-images", "2",
                                      "--workers", "1", "--data", str(data), "--results", str(res),
                                      "--config", str(ROOT / "configs" / "default_config.yaml")])
    runner.main()
    summ = json.loads((res / "identity_summary.json").read_text())
    info = json.loads((res / "run_info.json").read_text())
    out = capsys.readouterr().out
    assert summ["n"] == 2 and summ["severity_target"] == "legacy" and summ["input_psnr"]["min"] == 100.0
    assert info["severity_target"] == "legacy" and info["primary_metrics"] == [PM, SM]
    assert info["test_negatives"]["present"] is negatives and info["tune_high_operators"] == ["native", "li_brown", "yang"]
    assert info["inference"]["tost_margins"] == {"PSNR_low": 0.5, "SSIM_low": 0.01}
    assert "severity.target = legacy" in out
    tn = summ["test_negatives"]
    if negatives:
        assert tn["present"] and tn["n"] == 2 and tn["n_in_split"] == 4 and sorted(tn["by_kind"]) == ["bokeh", "haze"]
        assert tn["S_fp_rate"]["mean"] == pytest.approx(0.3) and (res / "test_negatives_per_image.csv").exists()
        assert "test_negatives: 2 hard negatives" in out
    else:
        assert tn["present"] is False and "not found" in tn["note"] and tn["path"].endswith("test_negatives")
        assert not (res / "test_negatives_per_image.csv").exists() and "test_negatives: absent" in out
    assert sorted(str(p.relative_to(data)) for p in data.rglob("*")) == before          # --data is only read
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "out"]


# ====================================================================== report: sentences from optional inputs
def test_report_names_match_the_runner(runner, report):
    assert (report.YANG, report.YANG_OP, report.YANG_OP_ORA) == (runner.YANG, runner.RSGAR_YANG, runner.RSGAR_YANG_ORACLE)
    assert (report.PM, report.SM) == (runner.PRIMARY_METRIC, runner.CO_PRIMARY_METRIC)
    assert report.YANG in report.RQ2_TABLE_ORDER and report.YANG in report.RQ2_STATS_BASELINES
    assert {report.YANG_OP, report.YANG_OP_ORA} <= set(report.OPERATOR_ROWS)
    colours = [report.D.METHOD_COLORS[m] for m in (report.RS, report.ORA, report.LB, report.HYB, report.HYB_ORA,
                                                   report.NAT, report.YANG, report.YANG_OP, report.YANG_OP_ORA)]
    assert len(set(colours)) == len(colours)
    assert set(report.TOST_VERDICTS) == {"equivalent", "non_inferior_and_better", "not_shown"}


def test_primary_table_and_sentences_present_and_absent(runner, report, cfg):
    rq2 = json.loads(json.dumps(runner.rq2_summary(rq2_rows(runner, cfg), cfg), default=float))
    caption, header, rows = report.primary_table(rq2)
    assert header[:5] == ["Method", "masked PSNR ↑", "Δ vs input", "masked SSIM ↑", "Δ vs input"]
    assert rows[0][0] == "Input (unchanged)" and rows[0][2] == "0.00" and rows[0][5] == "39"
    names = [r[0] for r in rows]
    assert "Yang 2019" in names and "RSGAR" in names and report.YANG_OP in names
    assert rows[names.index("RSGAR")][2] == f"{rq2['aggregate']['RSGAR'][PM] - rq2['aggregate']['Input'][PM]:.2f}"
    assert "39 of 40 images" in caption and "10 source photographs" in caption
    text = " ".join(report.primary_sentences(rq2) + report.family_abc_sentences(rq2))
    assert "**Primary result (masked PSNR / SSIM, 39 images with a reflection mask out of 40).**" in text
    assert "Below the input-unchanged row on masked PSNR: Uniform classical λ_med (-0.2" in text
    assert "**Family A (confirmatory; 5 test(s) corrected together, 5 planned).**" in text
    assert re.search(r"vs Yang 2019: Δ \+1\.(6|7)\d dB \(95% CI \[1\.\d\d, 1\.\d\d\]; 10 of 10 sources favour RSGAR; "
                     r"exact sign-flip p = 0\.0020, Holm-corrected p = 0\.0098\)", text)
    assert "RSGAR is significantly better than Input, Uniform RSGAR-ops S≡0.5, Li & Brown 2014, Yang 2019 and " \
           "Uniform classical λ_med." in text
    assert "**Family B (secondary; 15 test(s) corrected together, 15 planned).**" in text
    assert "**Family C (confirmatory; 3 test(s) corrected together, 3 planned): is the benefit adaptive?**" in text
    assert "high-minus-low PSNR contrast: Δ -1." in text
    rows_a = report.exact_rows(rq2["families"]["A"])
    assert len(rows_a) == 5 and all(len(r) == len(report.EXACT_HEADER) for r in rows_a)
    assert rows_a[0][:3] == ["A", "RSGAR vs Input", "masked PSNR"] and rows_a[0][6] == "100% of 10"
    # a comparator missing from the run: the family size that was used is stated
    no_yang = json.loads(json.dumps(runner.rq2_summary(rq2_rows(runner, cfg, with_yang=False), cfg), default=float))
    text = " ".join(report.family_abc_sentences(no_yang))
    assert "4 test(s) corrected together, 5 planned; 1 dropped (RSGAR vs Yang 2019: not part of this run: Yang 2019)" in text
    assert report.yang_sentence(no_yang).startswith("* **Yang 2019 baseline.** Absent")
    assert "masked PSNR" in report.yang_sentence(rq2) and "*RSGAR + Yang high operator*" in report.yang_sentence(rq2)
    # an older result file: no masked metrics, no families
    old = {"aggregate": {m: {k: v for k, v in a.items() if "masked" not in k} for m, a in rq2["aggregate"].items()
                         if m != "Yang 2019"}, "comparisons": []}
    assert report.primary_table(old) is None and not report.has_masked(old["aggregate"])
    assert "holds no masked PSNR / SSIM" in report.primary_sentences(old)[0] and "absent" in report.primary_sentences(old)[0]
    assert "are absent from this result set (it predates the frozen evaluation plan)" in report.family_abc_sentences(old)[0]
    assert "is absent from this result set" in report.no_harm_sentences(old)[0]
    assert report.exact_rows(None) == [] and report.tost_rows(None) == [] and report.families_overview({}) is None


def test_no_harm_sentences_state_the_decision(runner, report, cfg):
    def summary(**kw):
        return json.loads(json.dumps(runner.rq2_summary(rq2_rows(runner, cfg, **kw), cfg), default=float))

    ok = summary()
    text = " ".join(report.no_harm_sentences(ok))
    assert "TOST over 10 source photographs" in text and "margin ± 0.5" in text and "margin ± 0.01" in text
    assert "**the claim 'does no harm in clean regions' is supported**" in text
    assert "Descriptive (not part of the family, no claim)" in text
    assert re.search(r"Yang 2019: low-severity PSNR Δ -(1\.99|2\.00)\d \(not shown\)", text)
    rows = report.tost_rows(ok["families"]["E"])
    assert [r[0] for r in rows] == ["E", "E"] + ["descriptive"] * 8 and all(len(r) == len(report.TOST_HEADER) for r in rows)
    assert rows[0][1:4] == ["RSGAR vs Input", "low-severity PSNR", "± 0.5"] and rows[0][8] == "equivalent within the margin"
    bad = summary(harm={"RSGAR": 1.0})
    text = " ".join(report.no_harm_sentences(bad))
    assert "**The claim 'does no harm in clean regions' is not supported** (not shown for low-severity PSNR" in text
    flipped = copy.deepcopy(ok)
    flipped["families"]["E"]["claim_supported_t"] = False
    assert "t-based sensitivity check on the source means gives the opposite decision (not supported)" in " ".join(
        report.no_harm_sentences(flipped))
    overview = report.families_overview(report.families_of(ok))
    assert [r[0] for r in overview[2]] == ["A", "B", "C", "D", "E"] and overview[2][4][-1] == "claim supported"
    assert overview[2][0][4:] == ["5", "5", "0", "5 of 5 significant"] and overview[2][3][4] == "all"


def test_severity_target_and_plan_sentences(report):
    cfg = {"severity": {"target": "legacy"}}
    assert "does not record `severity.target`" in report.severity_target_sentence({}, {}, {}, cfg)
    assert "has `severity.target: legacy`" in report.severity_target_sentence({}, {}, {}, cfg)
    assert "has no such key" in report.severity_target_sentence(None, None, None, {})
    legacy = report.severity_target_sentence({"severity_target": "legacy", "calibration_target": None}, {}, {}, cfg)
    assert "`severity.target: legacy`" in legacy and "oracle maps stored by the generator" in legacy
    assert "records no target" in legacy and "mix two targets" not in legacy
    pair = report.severity_target_sentence({}, {"severity_target": "pair"}, {"calibration_target": "pair"}, cfg)
    assert "`severity.target: pair`" in pair and "pair_severity_target(mixture, transmission)" in pair
    assert "records the target `pair`" in pair and "mix two targets" not in pair
    mixed = report.severity_target_sentence({"severity_target": "pair", "calibration_target": "legacy"}, {}, {}, cfg)
    assert "calibrated on `legacy` but evaluated against `pair`" in mixed
    old = report.plan_sentence({"aggregate": {"Input": {"PSNR": 20.0}}}, {}, {}, {})
    assert "Present in this result set: the input-unchanged row." in old
    assert "**Absent**: masked PSNR / SSIM (primary metrics); the Yang 2019 baseline row;" in old
    assert "the `test_negatives` false-positive analysis" in old
    assert "**This result set predates the plan**" in report.plan_sentence({}, {}, {}, {})


def test_negatives_sentences_present_and_absent(runner, report):
    assert "Absent: this result set does not record the split" in report.negatives_sentences({})[0]
    gone = {"test_negatives": {"present": False, "path": "/data/synthetic/test_negatives"}}
    assert "Absent: no such split was found at `/data/synthetic/test_negatives`" in report.negatives_sentences(gone)[0]
    assert report.negatives_table({}) is None and report.negatives_table(gone) is None      # older file: no FP columns

    def row(i, kind=None, psnr=50.0, fp=0.1):
        r = {"image": f"{i:04d}", "source": f"photo{i % 3}", "rsgar_psnr": psnr, "rsgar_epi": 0.99, "s0_psnr": 90.0,
             "s0_epi": 1.0, "uniform_psnr": 30.0, "uniform_epi": 0.98, "S_mean": 0.1, "S_p99": 0.4,
             "frac_processed": 0.2, "input_psnr": 100.0, "input_epi": 1.0, "S_fp_rate": fp, "S_high_rate": 0.01}
        if kind:
            r.update({"negative_kind": kind, "S_fp_rate_degraded": 2 * fp, "S_fp_rate_rest": fp / 2})
        return r

    ident = runner.identity_summary([row(i) for i in range(4)])
    ident["test_negatives"] = {"present": True, "path": "x", "n_in_split": 120,
                               **runner.identity_summary([row(0, "haze", 30.0, 0.4), row(1, "haze", 34.0, 0.2),
                                                          row(2, "bokeh", 60.0, 0.05)])}
    ident = json.loads(json.dumps(ident))
    text = " ".join(report.negatives_sentences(ident))
    assert "**Hard negatives (`test_negatives`, 3 reflection-free images of 120 in the split from 3 source " \
           "photographs; kinds: bokeh (1), haze (2)).**" in text
    assert "median PSNR 34.00 dB, minimum 30.00 dB, 33% of the images above 42 dB" in text
    assert "(clean split: median 50.00 dB, 100% above 42 dB)" in text and "On average 21.7% of the pixels" in text
    assert "highest for `haze` (30.0%) and lowest for `bokeh` (5.0%)" in text
    assert "Inside the degraded area (bokeh, haze, glare or blur) the false-positive pixel share is 43.3%, elsewhere 10.8%" in text
    caption, header, rows = report.negatives_table(ident)
    assert [r[0] for r in rows] == ["clean split (all)", "test_negatives (all)", "test_negatives: bokeh", "test_negatives: haze"]
    assert all(len(r) == len(header) for r in rows) and rows[3][1] == "2" and rows[3][6] == "30.0%"
    ident["test_negatives"] = {"present": False, "path": "p"}
    assert [r[0] for r in report.negatives_table(ident)[2]] == ["clean split (all)"]


def oracle_gap_doc():
    def var(tag, label, psnr, masked):
        return {"tag": tag, "label": label, "PSNR": psnr, "PSNR_low": 35.0, "PSNR_med": 23.0, "PSNR_high": psnr - 6,
                PM: masked, "low_vs_input_db": 0.01}

    def share(delta, gap=4.0):
        return {"PSNR": {"n": 40, "delta_db": delta, "gap_db": gap, "share": delta / gap,
                         "share_ci95": [delta / gap - 0.05, delta / gap + 0.05]}}

    return {"created": "2026-11-12T00:48:20", "script": "scripts/diagnose_oracle_gap.py", "split": "data/synthetic/calib",
            "split_role": "calibration", "config_path": "results/tuned_config.yaml",
            "pipeline": {"severity_floor": 0.4, "dcp_power": 1.0, "high_operator": "native"},
            "summary": {"n_images": 40, "n_sources": 13,
                        "variants": {"input": var("-", "Input unchanged", 21.0, 18.0),
                                     "a_estimated": var("(a)", "RSGAR, estimated S", 23.0, 20.0),
                                     "b_oracle": var("(b)", "RSGAR, oracle S", 27.0, 24.5)},
                        "oracle_gap": {"PSNR": {"gap_db": 4.0, "ci95": [3.5, 4.6]}, PM: {"gap_db": 4.5, "ci95": [4.0, 5.0]},
                                       "PSNR_high": {"gap_db": 5.3}},
                        "shares": {"regime_assignment": share(0.2), "calibration": share(2.6),
                                   "blur_loss": {"2": {"PSNR": {"delta_db": 0.04}}, "16": {"PSNR": {"delta_db": 1.1}}}}}}


def test_diagnostics_section_present_and_absent(report, tmp_path):
    missing = report.diagnostics_section(tmp_path / "nowhere")
    assert len(missing) == 1 and missing[0].startswith("**Absent.** No diagnostic file (`*.json`) was found in")
    assert "(the folder does not exist)" in missing[0] and "oracle_gap.json" in missing[0]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "the folder does not exist" not in report.diagnostics_section(empty)[0]
    assert report.diagnostics_section(empty)[0].startswith("**Absent.**")

    diag = tmp_path / "diagnostics"
    diag.mkdir()
    (diag / "oracle_gap.json").write_text(json.dumps(oracle_gap_doc()))
    T = report.Tables()
    text = "\n".join(report.diagnostics_section(diag, T))
    assert "Read from `" in text and "`oracle_gap.json`" in text
    assert "**Oracle-gap diagnostic**" in text and "40 images from 13 source photographs" in text
    assert "RSGAR with the estimated map 23.00 dB, with the oracle map 27.00 dB – an oracle gap of 4.00 dB (95% CI " \
           "[3.50, 4.60])" in text
    assert "masked PSNR: 20.00 vs 24.50 dB, gap 4.50 dB" in text and "high-severity stratum: gap 5.30 dB" in text
    assert "regime assignment (estimated S with oracle memberships): +0.20 dB = 5% of the gap (95% CI 0–10%)" in text
    assert "calibration (per-image isotonic map of the estimate onto the oracle): +2.60 dB = 65% of the gap" in text
    assert "(a positive value is a loss): σ = 2 px: 0.04 dB, σ = 16 px: 1.10 dB." in text
    assert "| (a) RSGAR, estimated S | 23.00 | 35.00 | 23.00 | 17.00 | 20.00 | 0.01 |" in text and "diag_oracle_gap" in T.md
    assert "`severity_target_validation.json`: absent." in text            # one file present, the other stated absent

    (diag / "severity_target_validation.json").write_text(json.dumps({
        "script": "scripts/validate_severity_target.py", "target": "rsgar.severity_target.pair_severity_target",
        "sir2": {"available": False, "reason": "no SIR2 folder"},
        "synthetic_calibration": {"available": True, "n_images": 40,
                                  "pair_vs_legacy": {"plcc": {"mean": 0.964, "median": 0.978, "min": 0.838},
                                                     "spearman": {"mean": 0.862}},
                                  "pair": {"mean": 0.224, "share_above_0.60": 0.177},
                                  "legacy": {"mean": 0.271, "share_above_0.60": 0.198}}}))
    (diag / "extra_check.json").write_text(json.dumps({"alpha": 1, "beta": 2}))
    (diag / "broken.json").write_text("{not json")
    text = "\n".join(report.diagnostics_section(diag))
    assert "**Pair-based severity target, validation**" in text and "SIR2 part: absent (no SIR2 folder)." in text
    assert "correlate with PLCC 0.964 (median 0.978, minimum 0.838) and Spearman 0.862" in text
    assert "mean severity 0.224 (pair) vs 0.271 (legacy), share of pixels above 0.60: 17.7% vs 19.8%" in text
    assert "`extra_check.json`: present with the top-level keys `alpha`, `beta`; this report has no summary for it." in text
    assert "`broken.json`: unreadable (" in text
    (diag / "oracle_gap.json").write_text(json.dumps({"summary": "not a mapping"}))     # unexpected structure: no crash
    assert "`oracle_gap.json` is present but has an unexpected structure" in "\n".join(report.diagnostics_section(diag))
    sir2 = {"sir2": {"available": True, "reference": "blurred R", "overall": {
        "n_images": 40, "n_scenes": 40,
        "pair_vs_reflection": {"plcc": {"mean": 0.710, "median": 0.735}, "spearman": {"mean": 0.666}},
        "legacy_vs_reflection": {"plcc": {"mean": 0.648}, "spearman": {"mean": 0.552}}},
        "per_collection": {"sir2_wild": {"n_images": 13, "pair_vs_reflection": {"plcc": {"mean": 0.652}},
                                         "legacy_vs_reflection": {"plcc": {"mean": 0.564}}}}}}
    text = " ".join(report.target_validation_lines(sir2))
    assert "PLCC 0.710 (median 0.735) and Spearman 0.666; the legacy map reaches PLCC 0.648 and Spearman 0.552" in text
    assert "sir2_wild (13 images) 0.652 / 0.564" in text and "Synthetic-calibration part: absent." in text


def real_doc(max_images=5):
    def block(n, rs, inp, lb):
        def m(masked, outside):
            return {"n": n, PM: masked, SM: 0.85, "PSNR": masked + 1, "SSIM": 0.87, "SI": 0.95, "NCC": 0.97, "LMSE": 0.004,
                    "PSNR_outside": outside, "SSIM_outside": 0.97}
        return {"n_images": n, "n_with_mask": n, "mean_mask_fraction": 0.9,
                "methods": {"Input": m(inp, 39.0), "RSGAR": m(rs, 38.0), "Li & Brown 2014": m(lb, 17.0)}}

    return {"created": "2026-11-12T01:18:30", "status": "complete", "protocol": "docs/EVALUATION_PLAN.md, section 7",
            "config": {"path": "results/tuned_config.yaml"}, "max_images": max_images,
            "resolution": "longer side <= 512 px, area interpolation",
            "methods": ["Input", "RSGAR", "Li & Brown 2014"],
            "subsets": {"sir2_wild": block(5, 22.9, 22.5, 19.1), "real20": block(5, 18.0, 18.4, 15.0)},
            "pooled": {"all": block(10, 20.45, 20.45, 17.05)}}


def test_real_section_present_and_absent(report, tmp_path):
    missing = report.real_section(tmp_path / "real" / "summary.json")
    assert len(missing) == 1 and missing[0].startswith("**Absent.** No real-photo summary was found at")
    assert "every quantitative statement in it is on synthetic data" in missing[0]
    path = tmp_path / "summary.json"
    path.write_text("[1, 2]")
    assert "unreadable: the file does not hold a JSON object" in report.real_section(path)[0]
    path.write_text(json.dumps(real_doc()))
    T = report.Tables()
    text = "\n".join(report.real_section(path, T))
    assert "10 photographs in 2 subsets (sir2_wild: 5, real20: 5)" in text and "config `results/tuned_config.yaml`" in text
    assert "**limited to at most 5 image(s) per subset**" in text and "Evaluation only" in text
    assert "| Input (unchanged) | 22.50 | 0.8500 | 23.50 |" in text and "| RSGAR | 22.90 |" in text
    assert "sir2_wild: RSGAR 22.90 dB masked PSNR against 22.50 dB for the unchanged input (+0.40 dB); outside the mask " \
           "38.00 vs 39.00 dB (-1.00 dB); below the input-unchanged row on masked PSNR: Li & Brown 2014." in text
    assert "real20: RSGAR 18.00 dB masked PSNR against 18.40 dB for the unchanged input (-0.40 dB)" in text
    assert "below the input-unchanged row on masked PSNR: RSGAR and Li & Brown 2014." in text
    assert "pooled: all" in text and {"real_sir2_wild", "real_real20", "real_pooled__all"} <= set(T.md)
    assert "Inference on real photographs (families J and K of the plan): absent" in text
    full = real_doc(max_images=0)
    full["families"] = {"J": {"comparisons": []}}
    path.write_text(json.dumps(full))
    text = "\n".join(report.real_section(path))
    assert "limited to" not in text and "the summary holds the families J." in text


def test_report_config_prefers_the_tuned_file_then_the_recorded_config(report, cfg, tmp_path):
    default = report.load_config(str(ROOT / "configs" / "default_config.yaml"))
    assert report.report_config(tmp_path) == default                           # an empty folder: the default config
    recorded = copy.deepcopy(cfg)
    recorded["severity"]["target"] = "pair"
    recorded["restoration"]["severity_floor"] = 0.35
    (tmp_path / "run_info.json").write_text(json.dumps({"config": recorded}))
    got = report.report_config(tmp_path)                                       # a --no-tune run: what the run recorded
    assert got["severity"]["target"] == "pair" and got["restoration"]["severity_floor"] == 0.35
    tuned = copy.deepcopy(cfg)
    tuned["restoration"]["high_operator"] = "yang"
    with open(tmp_path / "tuned_config.yaml", "w") as f:
        import yaml
        yaml.safe_dump(tuned, f, sort_keys=False)
    assert report.report_config(tmp_path)["restoration"]["high_operator"] == "yang"      # the tuned file wins
    assert report.report_config(tmp_path)["severity"]["target"] == "legacy"
    (tmp_path / "tuned_config.yaml").unlink()
    (tmp_path / "run_info.json").write_text(json.dumps({"python": "3"}))        # older run_info without a config
    assert report.report_config(tmp_path) == default


def test_tuning_table_gets_masked_column_and_input_row(runner, report, cfg):
    fake = fake_tune_map(runner, {"native": 1.0, "li_brown": 1.2, "yang": 1.5})
    _, rec = runner.tune_stage(fake, "calib", list(range(18)), cfg)
    tuning = json.loads(json.dumps(rec, default=float))
    caption, header, rows = report.tuning_table(tuning)
    assert header[:8] == ["severity_floor", "dcp_power", "high operator", "medium mix", "PSNR", "PSNR low", "PSNR high",
                          "masked PSNR"]
    assert len(rows) == 50 and rows[40][2] == "yang" and rows[40][3] == "–" and "rule does not use it" in caption
    in_row = report.tuning_input_row(tuning, header)
    assert in_row[0] == "Input (unchanged)" and len(in_row) == len(header)
    assert in_row[header.index("PSNR")] == f"{tuning['input']['PSNR']:.2f}"
    assert in_row[header.index("masked PSNR")] == f"{tuning['input'][PM]:.2f}" and in_row[header.index("low loss vs input")] == "0.00"
    text = " ".join(report.tuning_sentences(tuning))
    assert "the search covered `li_brown`, `native` and `yang`; `yang` was selected." in text
    assert "50 of 50 settings satisfy both limits in every fold." in text
    s_cap, s_header, s_rows = report.simplification_table(tuning)
    s_in = report.tuning_input_row(tuning["simplification"], s_header)
    assert s_in[0] == "Input (unchanged)" and len(s_in) == len(s_header) and s_in[s_header.index("low loss")] == "0.00"
    assert report.tuning_input_row({}, header) is None and report.tuning_input_row(None, header) is None


# ====================================================================== report: whole report, optional inputs
def write_results(res, runner, report, cfg, plan=True):
    """A results folder with synthetic numbers.  ``plan``: with the fields of the frozen evaluation plan (masked
    metrics, families, Yang row, hard negatives, severity target); otherwise the folder of an older run."""
    import test_run_and_report_helpers as H
    if plan:
        fake = fake_tune_map(runner, {"native": 1.0, "li_brown": 0.0, "yang": 0.5})
        tuned, rec = runner.tune_stage(fake, "calib", list(range(18)), cfg)
        tuning = json.loads(json.dumps(rec, default=float))
    else:
        tuned, tuning, _ = H._tune(runner, cfg, lb_gain=-0.5)
    H._write_results(res, runner, tuned, tuning)
    if not plan:
        H._make_old(res, report)
        return tuned
    rows = rq2_rows(runner, tuned)
    runner.write_csv(res / "rq2_per_image.csv", rows)
    (res / "rq2_summary.json").write_text(json.dumps(runner.rq2_summary(rows, tuned), default=float))
    rq1 = json.loads((res / "rq1_summary.json").read_text())
    rq1.update({"severity_target": "legacy", "calibration_target": None, "reference": "stored oracle maps"})
    rq1["runtime_s"]["yang_mean"] = 0.008
    (res / "rq1_summary.json").write_text(json.dumps(rq1))
    rq3 = json.loads((res / "rq3_summary.json").read_text())
    for v in rq3["aggregate"].values():
        v[PM] = 17.5
    rq3.update({"input": {"n": 20, PM: 15.0, "PSNR": 20.0, "SSIM": 0.8, "EPI": 0.9, "PSNR_low": 35.0, "PSNR_high": 13.0},
                "families": runner.rq3_families(rq3_rows(runner), "Spatial", hgb=False), "severity_target": "legacy"})
    (res / "rq3_summary.json").write_text(json.dumps(rq3, default=float))
    conds = RQ4_CONDS[:2]
    rows4 = rq4_rows(conds=conds)
    runner.write_csv(res / "rq4_per_image.csv", rows4)
    (res / "rq4_summary.json").write_text(json.dumps(runner.rq4_summary(rows4, conds), default=float))
    ident = json.loads((res / "identity_summary.json").read_text())
    stat = {"mean": 0.1, "min": 0.0, "median": 0.1}
    ident.update({"input_psnr": {"mean": 100.0, "min": 100.0, "median": 100.0}, "input_epi": {"mean": 1.0, "min": 1.0, "median": 1.0},
                  "S_fp_rate": stat, "S_high_rate": stat, "frac_processed": stat, "S_mean": stat,
                  "test_negatives": {"present": True, "path": "data/synthetic/test_negatives", "n": 6, "n_in_split": 6,
                                     "n_sources": 3, "rsgar_psnr": {"mean": 40.0, "min": 30.0, "median": 41.0},
                                     "frac_rsgar_psnr_gt42": 0.5, "S_fp_rate": {"mean": 0.3}, "S_high_rate": {"mean": 0.05},
                                     "frac_processed": {"mean": 0.4}, "S_mean": {"mean": 0.2},
                                     "by_kind": {"haze": {"n": 3, "S_fp_rate": {"mean": 0.5},
                                                          "rsgar_psnr": {"median": 35.0, "min": 30.0}},
                                                 "bokeh": {"n": 3, "S_fp_rate": {"mean": 0.1},
                                                           "rsgar_psnr": {"median": 47.0, "min": 44.0}}}}})
    (res / "identity_summary.json").write_text(json.dumps(ident))
    run = json.loads((res / "run_info.json").read_text())
    run.update({"severity_target": "legacy", "calibration_target": None})
    (res / "run_info.json").write_text(json.dumps(run))
    return tuned


def run_report(report, res, tmp_path, monkeypatch, *extra):
    monkeypatch.setattr(report, "demo_rows", lambda data, info, cfg: ([], (None, None, None)))
    monkeypatch.setattr(report.D, "pipeline_grid", lambda rows, path, labels: path)
    monkeypatch.setattr(report.D, "regime_panel", lambda a, b, c, path: path)
    style = report.D.setup_style
    monkeypatch.setattr(report.D, "setup_style", lambda: (style(), report.D.plt.rcParams.update({"savefig.dpi": 40})))
    monkeypatch.setattr(sys, "argv", ["generate_report_assets.py", "--results", str(res), "--data", str(tmp_path / "x"),
                                      *extra])
    report.main()
    return (res / "EXPERIMENT_REPORT.md").read_text(), (res / "tables.tex").read_text()


@pytest.mark.parametrize("optional", ["absent", "default_places", "flags"])
def test_report_with_plan_fields_and_optional_inputs(runner, report, cfg, tmp_path, monkeypatch, optional):
    res = tmp_path / "results"
    write_results(res, runner, report, cfg, plan=True)
    extra = ()
    if optional == "default_places":                        # <results>/diagnostics and <results>/real/summary.json
        (res / "diagnostics").mkdir()
        (res / "diagnostics" / "oracle_gap.json").write_text(json.dumps(oracle_gap_doc()))
        (res / "real").mkdir()
        (res / "real" / "summary.json").write_text(json.dumps(real_doc()))
    elif optional == "flags":                               # somewhere else, given explicitly
        other = tmp_path / "elsewhere"
        (other / "diag").mkdir(parents=True)
        (other / "diag" / "oracle_gap.json").write_text(json.dumps(oracle_gap_doc()))
        (other / "real.json").write_text(json.dumps(real_doc()))
        extra = ("--diagnostics", str(other / "diag"), "--real-summary", str(other / "real.json"))
    text, tex = run_report(report, res, tmp_path, monkeypatch, *extra)
    # masked metrics lead; input row, Yang row, exact tests, TOST, families, severity target, hard negatives
    assert text.index("### 3.1 Primary analysis: masked PSNR / SSIM") < text.index("### 3.2 Secondary analyses")
    assert "| Method | masked PSNR ↑ | Δ vs input | masked SSIM ↑ |" in text and "| Input (unchanged) | " in text
    assert text.count("| Yang 2019 |") >= 3                                # primary, global and regional tables
    assert "**Family A (confirmatory; 5 test(s) corrected together, 5 planned).**" in text
    assert "| A | RSGAR vs Yang 2019 | masked PSNR |" in text and "| C | RSGAR vs Uniform RSGAR-ops S≡0.5 | " in text
    assert "| E | RSGAR vs Input | low-severity PSNR | ± 0.5 |" in text and "| E | RSGAR vs Input | low-severity SSIM | ± 0.01 |" in text
    assert "**the claim 'does no harm in clean regions' is supported**" in text
    assert "### 3.3 Exploratory family D" in text and "* **Against Yang et al. 2019**" in text
    assert "* **Severity target.** `severity.target: legacy`" in text
    assert "Present in this result set: masked PSNR / SSIM (primary metrics); the input-unchanged row; the Yang 2019 " \
           "baseline row;" in text and "**Absent**" not in text.split("## 2.")[0]
    assert "**Family F (confirmatory;" in text and "| F | Full RSGAR (all 5 + gate + GF) vs All 5, no gate | PLCC |" in text
    assert "**Family G (gradient boosting against the L1-logistic full model).** Absent from this result set" in text
    assert "not part of this run: the calibration holds no gradient-boosted model" in text
    assert "| – | Input (unchanged) | – |" in text                         # RQ3 table: the run's own input row
    assert "**Family H (confirmatory;" in text and "6 test(s) corrected together, 6 planned" in text
    assert "| Condition | Input (unchanged) | Uniform | Const. S | RSGAR |" in text
    assert "**Hard negatives (`test_negatives`, 6 reflection-free images from 3 source photographs" in text
    assert "| test_negatives: haze | 3 |" in text and "| Input (unchanged) | 100.00 | 100.00 |" in text
    assert "| severity_floor | dcp_power | high operator | medium mix | PSNR | PSNR low | PSNR high | masked PSNR |" in text
    assert "## 8. Inference families of the frozen evaluation plan" in text
    assert "the confirmatory ones are A, C, E, F and H" in text and "| E | RQ2: no harm in clean regions" in text
    for label in ("tab:rq2primary", "tab:rq2exact", "tab:rq2tost", "tab:rq2familyd", "tab:rq3exact", "tab:rq4primary",
                  "tab:falsepositives", "tab:families"):
        assert label in tex, label
    assert (res / "figures" / "fig4d_rq2_masked_psnr.png").exists()
    assert (res / "figures" / "fig6b_rq4_boxplots_masked.png").exists()
    assert text.index("## 9. Diagnostics") < text.index("## 10. Real photographs") < text.index("## 11. Figures") \
        < text.index("## 12. Limitations")
    if optional == "absent":
        assert "**Absent.** No diagnostic file (`*.json`) was found in" in text
        assert "**Absent.** No real-photo summary was found at" in text
        assert "* **Real photographs.** No real-photo summary was found at" in text and "tab:diagoraclegap" not in tex
        assert "No real-photo summary (" in text.split("## 12.")[1]
    else:
        assert "**Oracle-gap diagnostic**" in text and "an oracle gap of 4.00 dB" in text and "tab:diagoraclegap" in tex
        assert "`severity_target_validation.json`: absent." in text
        assert "10 photographs in 2 subsets (sir2_wild: 5, real20: 5)" in text and "tab:realsir2wild" in tex
        assert "* **Real photographs.** A real-photo summary (" in text and "see Section 10" in text
        assert "limited to 5 image(s) per subset" in text.split("## 12.")[1]
        assert "**Absent.**" not in text.split("## 9.")[1].split("## 11.")[0]


def test_report_on_an_older_folder_states_what_is_absent(runner, report, cfg, tmp_path, monkeypatch):
    res = tmp_path / "results"
    write_results(res, runner, report, cfg, plan=False)
    (res / "rq1_pooled_pixels.npz").unlink()                 # a copy without the binary file still works
    text, tex = run_report(report, res, tmp_path, monkeypatch)
    setup = text.split("## 2.")[0]
    assert "Present in this result set: the input-unchanged row. **Absent**: masked PSNR / SSIM (primary metrics); the " \
           "Yang 2019 baseline row; exact sign-flip tests over source photographs with Holm families (RQ2: A–D); the " \
           "TOST for 'no harm in clean regions' (family E); the RQ3 families F / G; the RQ4 families H / I; the " \
           "`test_negatives` false-positive analysis." in setup
    assert "This result set does not record `severity.target`" in setup
    assert "**Primary analysis.** This result set holds no masked PSNR / SSIM" in text
    assert "**Family A (confirmatory).**" in text and "(it predates the frozen evaluation plan)" in text
    assert "**No harm in clean regions (family E).** The equivalence test of the plan" in text
    assert "* **Yang 2019 baseline.** Absent" in text and "| Yang 2019 |" not in text
    assert "**Family F (" in text and "Absent from this result set (the result file predates the frozen evaluation plan)" in text
    assert "**Primary analysis (masked PSNR, family H).** Absent" in text
    assert "**Hard negatives (`test_negatives`).** Absent: this result set does not record the split" in text
    assert "**Absent.** The result files hold no Holm family" in text
    assert "**Absent.** No diagnostic file" in text and "**Absent.** No real-photo summary was found" in text
    assert "`fig3a_rq1_severity_scatter.png` was not drawn: `rq1_pooled_pixels.npz` is absent" in text
    assert "| – | Input (unchanged; row of the RQ2 table) | – |" in text       # input row also in the older RQ3 table
    assert re.search(r"\| Input \(unchanged\) \| – \| \d\d\.\d\d \| \d\d\.\d\d \|", text)      # ... and in the tuning table
    for label in ("tab:rq2primary", "tab:rq2exact", "tab:rq2tost", "tab:families", "tab:rq4primary", "tab:falsepositives"):
        assert label not in tex, label
    assert not (res / "figures" / "fig4d_rq2_masked_psnr.png").exists()
    assert not (res / "figures" / "fig3a_rq1_severity_scatter.png").exists()
    assert (res / "figures" / "fig4a_rq2_regional_psnr.png").exists()
