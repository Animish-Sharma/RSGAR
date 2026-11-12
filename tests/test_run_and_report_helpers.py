"""Wiring of the tune stage, the RQ2 operator rows and the report (no experiment is run here).

The scripts are imported with importlib.  Stage ``tune`` is driven through ``tune_stage`` with a fake
``map_fn`` that returns synthetic per-image rows, so the selection rule, the simplification step, the
``tuning.json`` record and the tuned config are exercised without the pipeline or any data.  The report
is generated from synthetic result folders in the new format (both RQ2 naming cases) and with every
new field removed (an older result folder).
"""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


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


# ------------------------------------------------------------------ synthetic stage-0 results
TAIL_IMAGES = (0, 1, 2)       # one image of each of three sources, i.e. one per fold with 18 images / 6 sources


def fake_tune_map(runner, lb_gain=0.5, lb_tail=False, base_loss=0.6):
    """``map_fn`` for ``tune_stage``: rows as ``task_tune`` returns them, from a closed-form model.

    Global PSNR gain over the input: ``1 - floor`` (+ ``lb_gain`` with the Li & Brown operator, -0.01 without
    the variational track, -0.2 with per-pixel blending); low-severity loss: ``base_loss - floor``, and 1.5 dB
    for the hybrid on ``TAIL_IMAGES`` when ``lb_tail``.  Every image is one of 3 crops of ``photo<i % 6>``.
    """
    calls = []

    def run(fn, tasks, desc):
        assert fn is runner.task_tune
        calls.append((desc, len(tasks), len(tasks[0][3])))
        out = []
        for split, i, cfg, grid in tasks:
            rng = np.random.default_rng(i)
            base, low = 20.0 + rng.normal(0, 1), 35.0 + rng.normal(0, 1)
            ident = {"image": f"{i:04d}", "source": f"photo{i % 6}"}
            rows = [{**ident, "config": "input", "PSNR": base, "PSNR_low": low, "PSNR_med": 22.0, "PSNR_high": 14.0}]
            for gi, over in enumerate(grid):
                rc = runner.deep_update(copy.deepcopy(cfg["restoration"]), over)
                hyb = rc.get("high_operator", "native") == "li_brown"
                gain = (1.0 - rc["severity_floor"] + (lb_gain if hyb else 0.0)
                        - (0.01 if rc["track_mix"] == 0 else 0.0) - (0.2 if rc["pyramid_levels"] == 1 else 0.0))
                loss = 1.5 if (lb_tail and hyb and i in TAIL_IMAGES) else base_loss - rc["severity_floor"]
                rows.append({**ident, "config": gi, "PSNR": base + gain, "PSNR_low": low - loss, "PSNR_med": 23.0,
                             "PSNR_high": 16.0 if hyb else 15.0})
            out.append(rows)
        return out

    run.calls = calls
    return run


def _tune(runner, cfg, n=18, **kw):
    fake = fake_tune_map(runner, **kw)
    # the tests below describe the native / Li & Brown search; the default search (which adds the yang operator)
    # is covered by tests/test_integration_rq.py
    tuned, record = runner.tune_stage(fake, "calib", list(range(n)), cfg, high_operators=("native", "li_brown"))
    return tuned, json.loads(json.dumps(record, default=float)), fake      # as read back from tuning.json


# ------------------------------------------------------------------ experiment runner: RQ2 method lists
def test_rq2_operator_methods_when_tuned_operator_is_native(runner, cfg):
    assert runner.high_operator_of(cfg) == "native"
    for c in (cfg, {"restoration": {}}, {}):                  # a config without the key is native
        meths = runner.rq2_operator_methods(c)
        assert [m["name"] for m in meths] == ["RSGAR + Li & Brown high operator",
                                              "RSGAR + Li & Brown high operator (oracle S)"]
        assert [m["oracle"] for m in meths] == [False, True]
        assert all(m["over"] == {"high_operator": "li_brown"} and m["high_operator"] == "li_brown" for m in meths)
    assert runner.RSGAR_HYBRID_ORACLE == f"{runner.RSGAR_HYBRID} (oracle S)"          # named like "RSGAR (oracle S)"
    assert runner.RSGAR_ORACLE == f"{runner.RSGAR_MAIN} (oracle S)"
    fsim = runner.rq2_fsim_methods(cfg)
    assert {runner.RSGAR_HYBRID, runner.RSGAR_HYBRID_ORACLE, "RSGAR", "RSGAR (oracle S)", "Input"} <= set(fsim)
    targets = runner.rq2_comparison_targets(cfg)
    assert targets[:9] == ["Uniform classical λ_low", "Uniform classical λ_med", "Uniform classical λ_high",
                           "Uniform RSGAR-ops S≡0.25", "Uniform RSGAR-ops S≡0.5", "Uniform RSGAR-ops S≡0.75",
                           "Uniform RSGAR-ops S≡1.0", runner.LI_BROWN, "Input"]       # the earlier family, unchanged
    assert targets[9:] == [runner.RSGAR_HYBRID]                                       # the oracle row is no target
    assert runner.RSGAR_NATIVE not in fsim + targets


def test_rq2_operator_methods_when_tuned_operator_is_li_brown(runner, cfg):
    cfg["restoration"]["high_operator"] = "li_brown"
    meths = runner.rq2_operator_methods(cfg)
    assert [m["name"] for m in meths] == ["RSGAR (native high operator)"]
    assert meths[0]["over"] == {"high_operator": "native"} and meths[0]["oracle"] is False
    assert runner.rq2_comparison_targets(cfg)[9:] == [runner.RSGAR_NATIVE]
    assert runner.RSGAR_NATIVE in runner.rq2_fsim_methods(cfg)
    names = runner.rq2_fsim_methods(cfg) + runner.rq2_comparison_targets(cfg)
    assert runner.RSGAR_HYBRID not in names and runner.RSGAR_HYBRID_ORACLE not in names


def test_rq2_summary_adds_the_operator_row_with_the_statistics_of_the_other_targets(runner, cfg):
    for op, extra in (("native", runner.RSGAR_HYBRID), ("li_brown", runner.RSGAR_NATIVE)):
        cfg["restoration"]["high_operator"] = op
        rows = _rq2_rows(runner, cfg)
        rq2 = runner.rq2_summary(rows, cfg)
        assert rq2["pipeline"]["high_operator"] == op and rq2["ablation_noops"] == []
        assert [v["name"] for v in rq2["operator_variants"]] == [m["name"] for m in runner.rq2_operator_methods(cfg)]
        assert extra in rq2["aggregate"] and rq2["aggregate"][extra]["n"] == 12
        by_target = {}
        for c in rq2["comparisons"]:
            assert c["a"] == "RSGAR" and "p_holm" in c and "p_cluster_holm" in c
            by_target.setdefault(c["b"], set()).add(c["metric"])
        assert by_target[extra] == by_target[runner.LI_BROWN] and "FSIM" in by_target[extra]
        assert runner.RSGAR_HYBRID_ORACLE not in by_target
        json.dumps(rq2, default=float)


# ------------------------------------------------------------------ experiment runner: variants and ablations
def test_variant_configs_set_only_their_keys(runner, cfg):
    cfg["restoration"].update({"severity_floor": 0.1, "high_operator": "li_brown"})
    before = copy.deepcopy(cfg)
    expect = {"full": {}, "no_variational": {"track_mix": 0.0}, "per_pixel_blend": {"pyramid_levels": 1},
              "no_variational_per_pixel_blend": {"track_mix": 0.0, "pyramid_levels": 1}}
    assert set(runner.SIMPLIFY_VARIANTS) == set(expect) == set(runner.SIMPLIFY_LABELS)
    for name, over in expect.items():
        assert runner.variant_override(name) == over
        v = runner.variant_config(cfg, name)
        assert v["restoration"] == {**before["restoration"], **over}          # nothing else in `restoration` moves
        assert {k: x for k, x in v.items() if k != "restoration"} == {k: x for k, x in before.items()
                                                                       if k != "restoration"}
    assert cfg == before                                                      # the input config is not modified
    assert runner.variant_config(cfg, "full") == before
    runner.variant_override("no_variational")["track_mix"] = 9                # a copy, not the table entry
    assert runner.SIMPLIFY_VARIANTS["no_variational"] == {"track_mix": 0.0}
    with pytest.raises(KeyError):
        runner.variant_override("no_such_variant")
    # simplest first, the full pipeline last
    assert runner.SIMPLIFY_ORDER == ("no_variational_per_pixel_blend", "no_variational", "per_pixel_blend", "full")
    # the variants use the switches of the RQ2 ablation rows
    assert runner.SIMPLIFY_VARIANTS["no_variational"] == runner.RQ2_ABLATIONS["RSGAR w/o variational"]
    assert runner.SIMPLIFY_VARIANTS["per_pixel_blend"] == runner.RQ2_ABLATIONS["RSGAR w/o pyramid"]


def test_ablation_rows_are_kept_and_noops_are_detected(runner, cfg):
    assert list(runner.RQ2_ABLATIONS) == ["RSGAR veil-only", "RSGAR w/o variational", "RSGAR w/o pyramid"]
    veil = runner.RQ2_ABLATIONS["RSGAR veil-only"]
    assert {k: v for k, v in veil.items() if k != "high_operator"} == {"track_mix": 0.0, "medium": {"kappa": 0.0},
                                                                         "high": {"kappa": 0.0}}
    assert veil["high_operator"] == "native"            # "veil subtraction only" also when the pipeline is the hybrid
    assert runner.rq2_ablation_noops(cfg) == []
    assert runner.rq2_ablation_noops(runner.variant_config(cfg, "no_variational")) == ["RSGAR w/o variational"]
    assert runner.rq2_ablation_noops(runner.variant_config(cfg, "per_pixel_blend")) == ["RSGAR w/o pyramid"]
    both = runner.variant_config(cfg, "no_variational_per_pixel_blend")
    assert runner.rq2_ablation_noops(both) == ["RSGAR w/o variational", "RSGAR w/o pyramid"]
    both["restoration"]["high_operator"] = "li_brown"
    assert runner.rq2_ablation_noops(both) == ["RSGAR w/o variational", "RSGAR w/o pyramid"]
    legacy = copy.deepcopy(cfg)
    legacy["restoration"].pop("high_operator")          # tuned_config.yaml of an older run
    assert runner.rq2_ablation_noops(legacy) == []


def test_tail_share_limit_and_li_brown_need_are_read_from_the_config(runner, cfg):
    with open(ROOT / "configs" / "default_config.yaml") as f:
        assert yaml.safe_load(f)["tuning"] == {"max_tail_share": 0.10}
    assert runner.tuning_max_tail_share(cfg) == 0.10
    assert runner.tuning_max_tail_share({}) == 0.10 and runner.tuning_max_tail_share({"tuning": None}) == 0.10
    assert runner.tuning_max_tail_share({"tuning": {"max_tail_share": 0.25}}) == 0.25
    assert not runner.needs_li_brown(cfg) and not runner.needs_li_brown(cfg, [{"severity_floor": 0.1}, None])
    assert runner.needs_li_brown(cfg, [{"severity_floor": 0.1}, {"high_operator": "li_brown"}])
    hyb = {"restoration": {"high_operator": "li_brown"}}
    assert runner.needs_li_brown(hyb) and runner.needs_li_brown(hyb, [{"track_mix": 0.0}])
    assert not runner.needs_li_brown(hyb, [{"high_operator": "native"}])
    assert runner.operating_point_override({"severity_floor": 0.2, "veil": {"dcp_power": 2, "radius": 7}}) == {
        "severity_floor": 0.2, "veil": {"dcp_power": 2.0}, "high_operator": "native"}


# ------------------------------------------------------------------ experiment runner: stage tune
def test_tune_stage_searches_the_operator_and_writes_fold_and_simplification_numbers(runner, cfg):
    before = copy.deepcopy(cfg)
    tuned, rec, fake = _tune(runner, cfg, lb_gain=0.5)
    assert cfg == before
    assert fake.calls == [("tune (calib)", 18, 40), ("simplify (calib)", 18, 4)]
    # operating point: floor x power x operator, chosen on the fake calibration rows
    assert rec["search"] == {"severity_floor": [0.0, 0.1, 0.2, 0.3, 0.4], "dcp_power": [1.0, 2.0],
                             "high_operator": ["native", "li_brown"], "li_brown_medium_mix": [0.0, 0.5, 1.0]}
    assert len(rec["grid"]) == 40 and [g["index"] for g in rec["grid"]] == list(range(40))
    assert [g["high_operator"] for g in rec["grid"]] == ["native"] * 10 + ["li_brown"] * 30
    assert [g.get("li_brown_medium_mix") for g in rec["grid"][10:]] == [0.0] * 10 + [0.5] * 10 + [1.0] * 10
    sel = rec["selected"]
    assert sel == rec["grid"][rec["selected_index"]] and rec["selected_index"] == 10
    assert (sel["severity_floor"], sel["veil"], sel["high_operator"]) == (0.0, {"dcp_power": 1.0}, "li_brown")
    assert sel["li_brown_medium_mix"] == 0.0                    # equal fake gain for every mix: the lowest index wins
    assert rec["selected_high_operator"] == "li_brown"
    for key in ("fold_low_loss", "fold_tail_share", "fold_n_low", "fold_n_tail", "fold_PSNR"):
        assert all(len(g[key]) == 3 for g in rec["grid"])
    assert sel["fold_low_loss"] == pytest.approx([0.6] * 3) and sel["worst_fold_low_loss"] == pytest.approx(0.6)
    assert sel["fold_tail_share"] == [0.0] * 3 and sel["worst_fold_tail_share"] == 0.0 and sel["admissible"]
    assert sel["low_loss_vs_input"] == pytest.approx(0.6) and sel["PSNR_high"] == pytest.approx(16.0)
    assert (rec["max_low_loss_db"], rec["tail_loss_db"], rec["max_tail_share"]) == (1.0, 1.0, 0.10)
    assert rec["any_admissible"] and not rec["fallback_used"] and rec["selection"] == "admissible_max_psnr"
    assert rec["rule_id"] == "worst_fold_tail" and rec["n_folds"] == 3 and len(rec["folds"]) == 3
    assert rec["n_images"] == 18 and rec["n_sources"] == 6
    # simplification at that point: no variational track is 0.01 dB below the full pipeline, the other two 0.2 dB
    simp = rec["simplification"]
    assert simp["chosen"] == "no_variational" and simp["reason"] == "simplest_qualifying_variant"
    assert simp["reference"] == "full" and not simp["fallback_used"] and simp["best_variant"] == "full"
    assert simp["simplicity_order"] == list(runner.SIMPLIFY_ORDER) and simp["tol_db"] == 0.05
    assert simp["adopted_override"] == {"track_mix": 0.0} and simp["max_tail_share"] == 0.10
    assert simp["operating_point"] == {"severity_floor": 0.0, "veil": {"dcp_power": 1.0}, "high_operator": "li_brown",
                                       "li_brown_medium_mix": 0.0}
    assert set(simp["variants"]) == set(runner.SIMPLIFY_VARIANTS)
    v = simp["variants"]
    assert v["no_variational"]["PSNR_minus_best"] == pytest.approx(-0.01) and v["no_variational"]["qualifies"]
    assert v["per_pixel_blend"]["rejected_because"] == ["psnr_below_tol"]
    assert [s["variant"] for s in simp["skipped"]] == ["no_variational_per_pixel_blend"]
    for st in v.values():
        assert {"label", "override", "PSNR", "PSNR_low", "PSNR_high", "fold_low_loss", "fold_tail_share",
                "worst_fold_low_loss", "worst_fold_tail_share", "within_tol", "admissible"} <= set(st)
    assert simp["chosen_stats"] == v["no_variational"] and simp["chosen_label"] == runner.SIMPLIFY_LABELS["no_variational"]
    assert simp["reference_check"]["abs_diff"] == pytest.approx(0.0, abs=1e-9)   # full variant = selected grid point
    # tuned config: operating point, operator and the adopted variant; nothing else
    rc = tuned["restoration"]
    assert (rc["severity_floor"], rc["veil"]["dcp_power"], rc["high_operator"]) == (0.0, 1.0, "li_brown")
    assert rc["track_mix"] == 0.0 and rc["pyramid_levels"] == before["restoration"]["pyramid_levels"]
    assert rec["tuned_restoration"] == {"severity_floor": 0.0, "dcp_power": 1.0, "high_operator": "li_brown",
                                        "li_brown_medium_mix": 0.0, "track_mix": 0.0, "pyramid_levels": 5}
    changed = copy.deepcopy(tuned)
    changed["restoration"].update({k: before["restoration"][k] for k in ("severity_floor", "high_operator", "track_mix")})
    changed["restoration"]["veil"]["dcp_power"] = before["restoration"]["veil"]["dcp_power"]
    assert changed == before
    assert yaml.safe_load(yaml.safe_dump(tuned, sort_keys=False)) == tuned
    assert runner.rq2_operator_methods(tuned)[0]["name"] == runner.RSGAR_NATIVE
    assert runner.rq2_ablation_noops(tuned) == ["RSGAR w/o variational"]


def test_tune_stage_applies_the_tail_share_limit_from_the_config(runner, cfg):
    # the hybrid has the higher PSNR but one image per fold (1 of 6 = 17 %) loses 1.5 dB in low-severity regions
    tuned, rec, _ = _tune(runner, cfg, lb_gain=0.5, lb_tail=True)
    hyb = [g for g in rec["grid"] if g["high_operator"] == "li_brown"]
    assert all(g["admissible_mean_loss"] and not g["admissible_tail"] and not g["admissible"] for g in hyb)
    assert hyb[0]["fold_tail_share"] == pytest.approx([1 / 6] * 3) and hyb[0]["fold_n_tail"] == [1, 1, 1]
    assert hyb[0]["worst_fold_low_loss"] == pytest.approx((5 * 0.6 + 1.5) / 6)
    assert rec["selected"]["high_operator"] == "native" and tuned["restoration"]["high_operator"] == "native"
    assert rec["selected"]["PSNR"] < hyb[0]["PSNR"]
    assert [m["name"] for m in runner.rq2_operator_methods(tuned)] == [runner.RSGAR_HYBRID, runner.RSGAR_HYBRID_ORACLE]
    # with tuning.max_tail_share = 0.2 the same rows make the hybrid admissible
    cfg["tuning"]["max_tail_share"] = 0.2
    tuned, rec, _ = _tune(runner, cfg, lb_gain=0.5, lb_tail=True)
    assert rec["max_tail_share"] == 0.2 and rec["simplification"]["max_tail_share"] == 0.2
    assert rec["selected"]["high_operator"] == "li_brown" and tuned["tuning"] == {"max_tail_share": 0.2}
    # a config without the tuning section uses the default limit
    cfg.pop("tuning")
    assert _tune(runner, cfg, lb_gain=0.5, lb_tail=True)[1]["max_tail_share"] == 0.10


def test_tune_stage_falls_back_and_runs_on_two_images(runner, cfg):
    tuned, rec, _ = _tune(runner, cfg, lb_gain=-0.5, base_loss=2.0)       # every setting loses > 1 dB everywhere
    assert not rec["any_admissible"] and rec["fallback_used"] and rec["selection"] == "fallback_least_violation"
    assert not rec["selected"]["admissible"] and rec["selected"]["violation"] > 0
    assert rec["selected"]["severity_floor"] == 0.4 and rec["selected"]["high_operator"] == "native"
    simp = rec["simplification"]
    assert simp["chosen"] == "full" and simp["fallback_used"] and simp["adopted_override"] == {}
    assert tuned["restoration"]["track_mix"] == cfg["restoration"]["track_mix"]
    assert tuned["restoration"]["severity_floor"] == 0.4
    tuned, rec, fake = _tune(runner, cfg, n=2)                            # --max-images 2: two sources, two folds
    assert rec["n_images"] == 2 and rec["n_folds"] == 2 and len(rec["selected"]["fold_tail_share"]) == 2
    assert rec["simplification"]["n_folds"] == 2 and rec["simplification"]["chosen"] in runner.SIMPLIFY_VARIANTS
    assert fake.calls == [("tune (calib)", 2, 40), ("simplify (calib)", 2, 4)]
    assert tuned["restoration"]["high_operator"] in ("native", "li_brown")


def test_simplification_record_keeps_the_full_pipeline_when_simpler_variants_are_worse(runner):
    rows = []
    for i in range(12):
        ident = {"image": f"{i:04d}", "source": f"photo{i % 4}"}
        rows.append({**ident, "config": "input", "PSNR": 20.0, "PSNR_low": 35.0, "PSNR_med": 22.0, "PSNR_high": 14.0})
        for name, (gain, loss) in {"full": (1.0, 0.3), "no_variational": (0.8, 0.3), "per_pixel_blend": (1.0, 1.4),
                                   "no_variational_per_pixel_blend": (0.7, 1.4)}.items():
            rows.append({**ident, "config": name, "PSNR": 20.0 + gain, "PSNR_low": 35.0 - loss, "PSNR_med": 23.0,
                         "PSNR_high": 15.0})
    rec = runner.simplification_record(rows, n_folds=3, max_low_loss=1.0, max_tail_share=0.1, tol=0.05)
    assert rec["chosen"] == "full" and rec["reason"] == "reference_is_simplest_qualifying" and not rec["fallback_used"]
    assert rec["adopted_override"] == {} and rec["chosen_label"] == "full pipeline"
    why = {s["variant"]: s["rejected_because"] for s in rec["skipped"]}
    assert why == {"no_variational_per_pixel_blend": ["psnr_below_tol", "mean_loss", "tail_share"],
                   "no_variational": ["psnr_below_tol"], "per_pixel_blend": ["mean_loss", "tail_share"]}
    assert rec["variants"]["per_pixel_blend"]["PSNR_low"] == pytest.approx(33.6)
    assert rec["input"]["PSNR"] == 20.0


# ------------------------------------------------------------------ report: method lists
def test_report_and_runner_agree_on_the_new_method_names(runner, report):
    assert (report.HYB, report.HYB_ORA, report.NAT) == (runner.RSGAR_HYBRID, runner.RSGAR_HYBRID_ORACLE,
                                                        runner.RSGAR_NATIVE)
    assert (report.RS, report.ORA, report.LB) == (runner.RSGAR_MAIN, runner.RSGAR_ORACLE, runner.LI_BROWN)
    assert [k for k, _ in report.COMPONENT_ABLATIONS] == ["RSGAR w/o variational", "RSGAR w/o pyramid",
                                                          "RSGAR veil-only"]
    assert {k for k, _ in report.COMPONENT_ABLATIONS} == set(runner.RQ2_ABLATIONS)
    assert set(report.SIMPLIFY_REASONS) == {"psnr_below_tol", "mean_loss", "tail_share"}
    colours = [report.D.METHOD_COLORS[m] for m in (report.RS, report.ORA, report.LB, report.HYB, report.HYB_ORA)]
    assert len(set(colours)) == len(colours)                    # the new series do not reuse another method's hue


def test_report_lists_the_operator_rows_that_are_present(report):
    base = ["Input", report.UNIF, report.LB, report.CONST, report.RS, report.ORA]
    row = {"PSNR_low": 34.0, "PSNR_high": 15.0, "SSIM_low": 0.9, "RSR_high": 0.2}
    old = {m: dict(row) for m in base}
    native = {**old, report.HYB: dict(row), report.HYB_ORA: dict(row)}        # tuned operator: native
    hybrid = {**old, report.NAT: dict(row)}                                   # tuned operator: li_brown
    assert report.rq2_figure_methods(old) == base and report.rq2_table_order(old) == base
    assert report.rq2_figure_methods(native) == base + [report.HYB, report.HYB_ORA]
    assert report.rq2_table_order(native)[-4:] == [report.RS, report.ORA, report.HYB, report.HYB_ORA]
    assert report.rq2_figure_methods(hybrid) == base + [report.NAT]
    assert report.rq2_table_order(hybrid)[-3:] == [report.RS, report.ORA, report.NAT]
    assert report.rq2_operator_points(old, "PSNR_low", "PSNR_high") == {}
    assert report.rq2_operator_points(native, "PSNR_low", "PSNR_high") == {report.HYB: (34.0, 15.0),
                                                                           report.HYB_ORA: (34.0, 15.0)}
    assert list(report.rq2_operator_points(hybrid, "SSIM_low", "RSR_high")) == [report.NAT]
    assert report.HYB in report.RQ2_STATS_BASELINES and report.NAT in report.RQ2_STATS_BASELINES
    assert report.HYB_ORA not in report.RQ2_STATS_BASELINES


# ------------------------------------------------------------------ report: sentence builders
OLD_GRID_KEYS = ("index", "high_operator", "tail_share", "fold_tail_share", "fold_n_low", "fold_n_tail",
                 "worst_fold_tail_share", "admissible_mean_loss", "admissible_tail", "violation")
OLD_TOP_KEYS = ("simplification", "max_tail_share", "tail_loss_db", "fallback_used", "selection", "search",
                "selected_index", "selected_high_operator", "tuned_restoration")


def _old_style(tuning):
    """The same tuning result as the previous version of the script wrote it (per-fold losses only)."""
    old = {k: v for k, v in copy.deepcopy(tuning).items() if k not in OLD_TOP_KEYS}
    old["rule_id"] = "worst_fold"
    old["grid"] = [{k: v for k, v in g.items() if k not in OLD_GRID_KEYS}
                   for g in old["grid"] if g.get("high_operator", "native") == "native"]
    old["selected"] = {k: v for k, v in old["selected"].items() if k not in OLD_GRID_KEYS}
    return old


def test_tuning_sentences_report_tail_share_and_operator(runner, report, cfg):
    _, tuning, _ = _tune(runner, cfg, lb_gain=0.5, lb_tail=True)          # hybrid rejected by the tail condition
    text = " ".join(report.tuning_sentences(tuning))
    assert "severity floor 0.0, veil DCP power 1.0, high-severity operator `native`" in text
    assert "0.60 dB, 0.60 dB, 0.60 dB (worst fold 0.60 dB, limit 1 dB)" in text
    assert ("lose more than 1 dB in low-severity regions) per fold: 0%, 0%, 0% (worst fold 0%, limit "
            "`max_tail_share` = 10%)") in text
    assert "10 of 40 settings satisfy both limits in every fold; 30 more satisfy the mean-loss limit but exceed " \
           "the tail-share limit." in text
    assert "the search covered `li_brown` and `native`; `native` was selected. No `li_brown` setting is admissible." \
           in text
    assert "pooled-mean rule would have selected severity floor 0.0, DCP power 1.0, high-severity operator " \
           "`li_brown`" in text and "and worst-fold tail share 17%." in text
    _, tuning, _ = _tune(runner, cfg, lb_gain=0.5)                         # hybrid admissible and selected
    text = " ".join(report.tuning_sentences(tuning))
    assert "high-severity operator `li_brown`" in text and "40 of 40 settings satisfy both limits in every fold." in text
    assert "`li_brown` was selected. The best admissible `native` setting (severity floor 0.0, DCP power 1.0) " \
           "reaches a mean PSNR of" in text and "(-0.50 dB relative to the selected setting)" in text
    assert "The earlier pooled-mean rule would have selected the same setting." in text
    _, tuning, _ = _tune(runner, cfg, base_loss=2.0)                       # nothing admissible: fallback
    text = " ".join(report.tuning_sentences(tuning))
    assert "No setting satisfies both limits in every fold, so the least-violating setting" in text
    assert "its worst-fold loss is 1.60 dB (limit 1 dB) and its worst-fold tail share 100% (limit 10%)" in text


def test_tuning_and_simplification_sentences_tolerate_old_files(runner, report, cfg):
    _, tuning, _ = _tune(runner, cfg, lb_gain=-0.5)
    old = _old_style(tuning)
    assert "simplification" not in old and "fold_tail_share" not in old["selected"] and len(old["grid"]) == 10
    text = " ".join(report.tuning_sentences(old))
    assert "0.60 dB, 0.60 dB, 0.60 dB (worst fold 0.60 dB, limit 1 dB)" in text
    assert "10 of 10 settings satisfy the limit in every fold." in text
    for word in ("tail share", "Tail share", "high-severity operator", "both limits", "max_tail_share"):
        assert word not in text
    assert report.simplification_sentences(old) == [
        "**Data-driven simplification.** This result file records no simplification step (it predates it), so the "
        "variational track and the pyramid blending are as set in the configuration."]
    assert report.simplification_sentences(None) == [] and report.simplification_table(old) is None
    assert report.simplification_table(None) is None
    caption, header, rows = report.tuning_table(old)
    assert header == ["severity_floor", "dcp_power", "PSNR", "PSNR low", "PSNR high", "low loss vs input", "loss fold 1",
                      "loss fold 2", "loss fold 3", "worst fold", "admissible"]
    assert len(rows) == 10 and all(len(r) == len(header) for r in rows) and "Tail columns" not in caption
    pooled = {"rule": "pooled rule", "n_images": 60,                        # the oldest format: no per-fold numbers
              "grid": [{"severity_floor": 0.3, "veil": {"dcp_power": 2.0}, "PSNR": 21.5, "PSNR_low": 34.0,
                        "PSNR_high": 15.0, "low_loss_vs_input": 0.9}]}
    pooled["selected"] = pooled["grid"][0]
    assert report.tuning_table(pooled)[1] == ["severity_floor", "dcp_power", "PSNR", "PSNR low", "PSNR high",
                                              "low loss vs input"]
    assert "predates the per-fold rule" in report.tuning_sentences(pooled)[0]
    assert "no simplification step" in report.simplification_sentences(pooled)[0]


def test_tuning_table_gains_operator_and_tail_columns(runner, report, cfg):
    _, tuning, _ = _tune(runner, cfg, lb_gain=0.5, lb_tail=True)
    caption, header, rows = report.tuning_table(tuning)
    assert header == ["severity_floor", "dcp_power", "high operator", "medium mix", "PSNR", "PSNR low", "PSNR high",
                      "low loss vs input", "loss fold 1", "loss fold 2", "loss fold 3", "worst fold", "tail fold 1",
                      "tail fold 2", "tail fold 3", "worst tail", "admissible"]
    assert len(rows) == 40 and all(len(r) == len(header) for r in rows)
    assert rows[0][2] == "native" and rows[10][2] == "li_brown"
    assert rows[10][-5:] == ["17%", "17%", "17%", "17%", "no"] and rows[0][-5:] == ["0%", "0%", "0%", "0%", "yes"]
    assert "Tail columns: share of a fold's images losing more than 1 dB" in caption


def test_simplification_sentences_read_the_decision_from_the_file(runner, report, cfg):
    _, tuning, _ = _tune(runner, cfg, lb_gain=0.5)
    best = tuning["simplification"]["best_PSNR"]
    lines = report.simplification_sentences(tuning)
    text = " ".join(lines)
    assert lines[0].startswith("**Data-driven simplification** (calibration split, 18 images, at the selected "
                               "operating point). Variants, simplest first, with their mean PSNR: no variational "
                               "track and per-pixel blending (")
    assert "Rule: *first variant in simplicity order whose mean global PSNR is within 0.05 dB of the best" in text
    assert "Adopted: **no variational track (track_mix = 0)**." in text
    assert (f"Its mean calibration PSNR is {best - 0.01:.3f} dB against {best:.3f} dB for the best variant (full "
            f"pipeline), a difference of -0.010 dB (tolerance 0.05 dB); its worst-fold low-severity loss is 0.60 dB "
            f"(limit 1.00 dB) and its worst-fold tail share 0% (limit 10%).") in text
    assert ("Rejected simpler variants: no variational track and per-pixel blending (mean PSNR -0.210 dB relative "
            "to the best variant, outside the tolerance).") in text
    assert "The tuned configuration therefore sets `restoration.track_mix = 0.0`" in text
    caption, header, rows = report.simplification_table(tuning)
    assert [r[0] for r in rows] == [runner.SIMPLIFY_LABELS[n] for n in runner.SIMPLIFY_ORDER]
    assert [r[-1] for r in rows] == ["", "yes", "", ""] and all(len(r) == len(header) for r in rows)
    assert [r[-3] for r in rows] == ["no", "yes", "no", "yes"]                     # within tolerance
    # nothing simpler qualifies: the full pipeline is kept; nothing qualifies at all: fallback wording
    simp = tuning["simplification"]
    kept = copy.deepcopy(tuning)
    kept["simplification"].update({"chosen": "full", "reason": "reference_is_simplest_qualifying",
                                   "adopted_override": {}, "chosen_stats": simp["variants"]["full"],
                                   "skipped": [{"variant": "no_variational", "rejected_because": ["tail_share"]}]})
    text = " ".join(report.simplification_sentences(kept))
    assert "No simpler variant qualifies, so the **full pipeline** is kept." in text
    assert "a difference of +0.000 dB" in text and "therefore sets" not in text
    assert "no variational track (track_mix = 0) (worst-fold tail share 0% above the limit)" in text
    _, fallback, _ = _tune(runner, cfg, base_loss=2.0)
    text = " ".join(report.simplification_sentences(fallback))
    assert "No variant, the full pipeline included, meets the rule, so the **full pipeline** is kept (fallback)." in text
    assert "its worst-fold low-severity loss is 1.60 dB (limit 1.00 dB) and its worst-fold tail share 100%" in text


def _agg_row(psnr, low, med, high):
    return {"PSNR": psnr, "PSNR_low": low, "PSNR_med": med, "PSNR_high": high}


def test_operator_sentences_cover_both_cases_and_old_files(report):
    base = {"Input": _agg_row(20.4, 34.6, 22.0, 13.9), report.RS: _agg_row(21.05, 34.10, 23.0, 14.88),
            report.ORA: _agg_row(26.0, 35.0, 25.0, 20.5), report.LB: _agg_row(18.9, 20.02, 22.0, 18.46)}
    assert report.operator_sentences({"aggregate": base, "comparisons": []}) == []      # older result file
    assert report.operator_sentences({}) == []
    comps = [{"a": "RSGAR", "b": report.HYB, "metric": m, "mean_diff": d, "p_holm": p, "p_cluster": p,
              "p_cluster_holm": 2 * p} for m, d, p in (("PSNR_high", -0.45, 0.01), ("PSNR_med", -0.30, 0.02),
                                                       ("PSNR_low", 0.12, 0.2), ("PSNR", -0.40, 0.03))]
    native = {"aggregate": {**base, report.HYB: _agg_row(21.45, 33.98, 23.3, 15.33),
                            report.HYB_ORA: _agg_row(25.0, 35.2, 26.0, 19.0)}, "comparisons": comps}
    (text,) = report.operator_sentences(native)
    assert "RSGAR in this result set uses its native high-severity operator" in text
    assert "(*RSGAR + Li & Brown high operator*), PSNR in high-severity regions is 15.33 dB against 14.88 dB for " \
           "RSGAR (Li & Brown alone: 18.46 dB)" in text
    assert "RSGAR − hybrid: high-severity PSNR -0.45 dB (p = 0.0100; source-level p = 0.0200)" in text
    assert "low-severity PSNR +0.12 dB (p = 0.2000; source-level p = 0.4000), global PSNR -0.40 dB" in text
    assert "With the oracle severity map the hybrid reaches 19.00 dB in high-severity regions and 25.00 dB " \
           "globally, against 20.50 dB and 26.00 dB for the native operator." in text
    hybrid = {"aggregate": {**base, report.NAT: _agg_row(20.9, 34.3, 22.8, 14.2)}}       # no comparisons: means only
    (text,) = report.operator_sentences(hybrid)
    assert "RSGAR in this result set is the hybrid" in text and "(*RSGAR (native high operator)*)" in text
    assert "is 14.20 dB against 14.88 dB for RSGAR" in text
    assert "RSGAR − native: high-severity PSNR +0.68 dB, medium-severity PSNR +0.20 dB, low-severity PSNR -0.20 dB, " \
           "global PSNR +0.15 dB." in text


def test_component_sentence_and_table_mark_components_that_are_already_off(report):
    row = {"SSIM": 0.8, "EPI": 0.9, "PSNR_low": 34.0, "PSNR_high": 15.0, "EPI_low": 0.9}
    agg = {"RSGAR": {"PSNR": 21.050, **row}, "RSGAR w/o variational": {"PSNR": 21.050, **row},
           "RSGAR w/o pyramid": {"PSNR": 21.055, **row}, "RSGAR veil-only": {"PSNR": 20.90, **row}}
    plain = report.component_sentence(agg)
    assert "the Track-1 variational solver changes global PSNR by +0.000 dB" in plain and "Already" not in plain
    text = report.component_sentence(agg, ["RSGAR w/o variational"], "li_brown")
    assert "Removing Laplacian-pyramid blending (replaced by a per-pixel mix) changes global PSNR by +0.005 dB — " \
           "below 0.05 dB, so this component does not measurably contribute" in text
    assert "Already switched off in the tuned pipeline, so the ablation row equals the RSGAR row and measures " \
           "nothing on the test split: the Track-1 variational solver (row − RSGAR = +0.000 dB)." in text
    assert "and the Li & Brown high-severity operator) (-0.150 dB)" in text
    assert "high-regime gradient attenuation" in report.component_sentence(agg, (), "native")
    all_off = report.component_sentence({k: agg[k] for k in ("RSGAR", "RSGAR w/o variational")},
                                        ["RSGAR w/o variational"])
    assert "Already switched off" in all_off and "No ablated component" not in all_off
    rows = report.component_table_rows(agg, ["RSGAR w/o variational"])
    assert [r[0] for r in rows] == ["veil subtraction only",
                                    "w/o Track 1 (variational) (component already off in the tuned pipeline: row = "
                                    "full RSGAR)", "w/o pyramid blending (per-pixel mix)", "full RSGAR"]
    assert [r[0] for r in report.component_table_rows(agg)] == [lab for _, lab in report.COMPONENT_TABLE]
    assert rows[1][1:] == rows[3][1:]


def test_li_brown_provenance_follows_the_recorded_settings(report):
    how, check = report.li_brown_provenance({"threshold": "released", "lam": 50.0})
    assert "authors' released MATLAB code" in how and "NumPy transliteration" in check
    how, check = report.li_brown_provenance({"threshold": "magnitude", "lam": 100.0})
    assert how.startswith("re-implemented from the paper") and "not the settings of the authors' released code" in check
    for missing in (None, {}):
        assert report.li_brown_provenance(missing) == ("re-implemented from the paper "
                                                       "(`rsgar/restoration/baseline_li_brown.py`)",
                                                       "It was not checked against the authors' reference code.")


# ------------------------------------------------------------------ report: whole report on synthetic result folders
def _rq2_methods(runner, cfg):
    floor = float(cfg["restoration"]["severity_floor"])
    return (["Input", runner.RSGAR_MAIN, runner.RSGAR_ORACLE] + [f"Uniform classical λ_{l}" for l in ("low", "med", "high")]
            + [runner.LI_BROWN, runner.LI_BROWN_EQ7] + [f"Uniform RSGAR-ops S≡{c}" for c in runner.RQ2_CONST]
            + [f"RSGAR floor={f}" for f in runner.RQ2_FLOORS if abs(f - floor) > 1e-9] + list(runner.RQ2_ABLATIONS)
            + [m["name"] for m in runner.rq2_operator_methods(cfg)])


def _rq2_rows(runner, cfg, n=12):
    """Per-image RQ2 rows with the methods ``task_rq12`` emits for ``cfg`` and random metric values."""
    rng = np.random.default_rng(0)
    noops = runner.rq2_ablation_noops(cfg)
    rows = []
    for i in range(n):
        ident = {"image": f"{i + 1:04d}", "source": f"photo{i % 6}"}
        main = None
        for k, name in enumerate(_rq2_methods(runner, cfg)):
            vals = {m: float(rng.normal(20 + 0.1 * k, 1) if m.startswith("PSNR") else rng.uniform(0.2, 0.9))
                    for m in runner.GLOBAL_METRICS + runner.REGION_METRICS}
            if name == runner.RSGAR_MAIN:
                main = vals
            if name in noops:
                vals = dict(main)                   # the component is already off: the row equals RSGAR
            rows.append({**vals, **ident, "method": name})
    return rows


def _write_results(res, runner, tuned, tuning):
    """A results folder as ``run_rq_experiments.py`` writes it, with synthetic numbers."""
    from rsgar.features import FAMILY_NAMES
    res.mkdir(parents=True)
    rng = np.random.default_rng(1)
    (res / "tuning.json").write_text(json.dumps(tuning))
    (res / "tuned_config.yaml").write_text(yaml.safe_dump(tuned, sort_keys=False))
    rows = _rq2_rows(runner, tuned)
    runner.write_csv(res / "rq2_per_image.csv", rows)
    (res / "rq2_summary.json").write_text(json.dumps(runner.rq2_summary(rows, tuned), default=float))
    sev = {m: 0.5 for m in runner.SEV_METRICS}
    sev.update({"IoU_low": 0.6, "IoU_high": 0.3})

    def strata(*labels):
        return {lab: {"n": 6, **sev} for lab in labels}

    rq1 = {"per_image_mean": sev, "per_image_std": sev, "n_images": 12, "n_sources": 6, "fusion_model": "logistic",
           "pooled": {k: 0.5 for k in ("PLCC_rel", "SROCC_rel", "PLCC_abs", "SROCC_abs", "RMSE_abs", "AUROC_high")},
           "strata": {"thickness_mm": strata("2–4 mm", "4–7 mm"), "sigma_r_mean": strata("σr<2.5", "σr>4"),
                      "severity_abs_mean": strata("weak", "strong"), "glass": strata("single"),
                      "mask_type": strata("mixed")},
           "plcc_vs_contamination": {"spearman_rho": 0.3, "spearman_p": 0.02},
           "runtime_s": {"rsgar_mean": 1.2, "uniform_med_mean": 0.4, "li_brown_mean": 0.2}}
    (res / "rq1_summary.json").write_text(json.dumps(rq1))
    runner.write_csv(res / "rq1_severity_per_image.csv",
                     [{"image": f"{i + 1:04d}", "frac_low_gt": 0.5, "frac_high_gt": 0.2} for i in range(12)])
    np.savez_compressed(res / "rq1_pooled_pixels.npz", S_est=rng.uniform(0, 1, 500), S_gt_rel=rng.uniform(0, 1, 500),
                        S_gt_abs=rng.uniform(0, 1, 500))

    def r3(k, plcc, mode="supervised"):
        return {**sev, "PLCC": plcc, "PSNR": 21.0, "SSIM": 0.8, "EPI": 0.9, "PSNR_low": 34.0, "PSNR_high": 15.0,
                "EPI_low": 0.9, "k": k, "mode": mode}

    test = {"PLCC": {"mean_diff": 0.02, "p_wilcoxon": 0.04}, "PSNR": {"mean_diff": 0.1, "p_wilcoxon": 0.3}}
    rq3 = {"aggregate": {runner.RQ3_FULL: r3(5, 0.55), "All 5, entropy fusion (unsup.)": r3(5, 0.4, "entropy"),
                         "Spatial": r3(1, 0.3), "Edge": r3(1, 0.2)},
           "tests": {"All 5, no gate": test},
           "forward_selection": [{"added": f, "families": list(FAMILY_NAMES[:j + 1]), "PLCC": 0.3 + 0.1 * j,
                                  "PSNR": 21.0} for j, f in enumerate(FAMILY_NAMES[:2])],
           "leave_one_out": {f: {"PLCC_drop": 0.01 * j, "PSNR_drop": 0.0} for j, f in enumerate(FAMILY_NAMES)}}
    (res / "rq3_summary.json").write_text(json.dumps(rq3))
    methods4 = ("Input", "Uniform (classical)", "Uniform (RSGAR ops, const. S)", "RSGAR", "RSGAR (oracle S)")
    conds = ("glass_double", "glass_single")
    comp = {"PSNR": {"mean_diff": 0.3, "p_wilcoxon": 0.04}}
    rq4 = {"conditions": {c: {"aggregate": {m: {"n": 4, "PSNR": 20.0 + j, "PSNR_low": 33.0, "sev_PLCC": 0.5}
                                            for j, m in enumerate(methods4)},
                              "RSGAR_vs_uniform": comp, "RSGAR_vs_const": comp, "RSGAR_vs_input": comp} for c in conds},
           "factors": {"glass": {"levels": list(conds), "gain_MWU": {"p": 0.2}, "plcc_MWU": {"p": 0.4},
                                 "mean_gain": {c: 0.5 for c in conds}, "mean_plcc": {c: 0.5 for c in conds}}}}
    (res / "rq4_summary.json").write_text(json.dumps(rq4))
    runner.write_csv(res / "rq4_per_image.csv",
                     [{"condition": c, "image": f"{c}/{i:04d}", "method": m, "PSNR": float(rng.normal(20, 1))}
                      for c in conds for i in range(4) for m in methods4[:4]])
    stat = {"mean": 45.0, "min": 30.0, "median": 46.0}
    ident = {k: stat for k in ("rsgar_psnr", "rsgar_epi", "s0_psnr", "s0_epi", "uniform_psnr", "uniform_epi")}
    ident.update({"frac_rsgar_psnr_gt42": 0.8, "frac_uniform_psnr_gt42": 0.1, "n": 8})
    (res / "identity_summary.json").write_text(json.dumps(ident))
    runner.write_csv(res / "identity_clean.csv",
                     [{"image": f"{i:04d}", "source": f"photo{i % 3}", "rsgar_psnr": 40.0 + i, "uniform_psnr": 30.0 + i}
                      for i in range(8)])
    (res / "run_info.json").write_text(json.dumps({"python": "3", "numpy": "2", "scipy": "1", "opencv": "4"}))


def _make_old(res, report):
    """Rewrite the result files of ``res`` without any field this change introduced."""
    tuning = json.loads((res / "tuning.json").read_text())
    (res / "tuning.json").write_text(json.dumps(_old_style(tuning)))
    cfg = yaml.safe_load((res / "tuned_config.yaml").read_text())
    cfg.pop("tuning", None)
    for key in ("high_operator", "li_brown_medium_mix"):
        cfg["restoration"].pop(key, None)
    (res / "tuned_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    rq2 = json.loads((res / "rq2_summary.json").read_text())
    for key in ("pipeline", "operator_variants", "ablation_noops"):
        rq2.pop(key)
    for key in ("families", "yang_operator_variants", "yang", "comparisons_status", "evaluation_plan",
                "primary_metrics", "secondary_metrics", "input_row", "mask", "severity_target"):
        rq2.pop(key, None)              # fields of the frozen evaluation plan: an older folder has none of them
    rq2["aggregate"] = {k: v for k, v in rq2["aggregate"].items() if k not in report.OPERATOR_ROWS}
    rq2["comparisons"] = [c for c in rq2["comparisons"] if c["b"] not in report.OPERATOR_ROWS]
    (res / "rq2_summary.json").write_text(json.dumps(rq2))
    rows = [r for r in report.read_csv(res / "rq2_per_image.csv") if r["method"] not in report.OPERATOR_ROWS]
    with open(res / "rq2_per_image.csv", "w", newline="") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.mark.parametrize("case", ["native", "li_brown", "old"])
def test_report_is_generated_from_new_and_old_result_folders(runner, report, cfg, tmp_path, monkeypatch, case):
    tuned, tuning, _ = _tune(runner, cfg, lb_gain=0.5 if case == "li_brown" else -0.5)
    assert tuned["restoration"]["high_operator"] == ("li_brown" if case == "li_brown" else "native")
    res = tmp_path / "results"
    _write_results(res, runner, tuned, tuning)
    if case == "old":
        _make_old(res, report)
    # no pipeline run and no test images: the two example figures are skipped, all other figures are drawn
    monkeypatch.setattr(report, "demo_rows", lambda data, info, cfg: ([], (None, None, None)))
    monkeypatch.setattr(report.D, "pipeline_grid", lambda rows, path, labels: path)
    monkeypatch.setattr(report.D, "regime_panel", lambda a, b, c, path: path)
    style = report.D.setup_style
    monkeypatch.setattr(report.D, "setup_style", lambda: (style(), report.D.plt.rcParams.update({"savefig.dpi": 40})))
    monkeypatch.setattr(sys, "argv", ["generate_report_assets.py", "--results", str(res), "--data", str(tmp_path / "x")])
    report.main()
    text = (res / "EXPERIMENT_REPORT.md").read_text()
    tex = (res / "tables.tex").read_text()
    assert (res / "figures" / "fig4a_rq2_regional_psnr.png").exists() and (res / "figures" / "fig2a_pareto_psnr.png").exists()
    assert "## 7. Operating-point selection (calibration split)" in text and "tab:tuning" in tex
    if case == "old":
        for word in ("tail share", "Tail share", "high operator", "high-severity operator", "worst tail",
                     "Already switched off", "tab:simplification"):
            assert word not in text + tex, word
        assert "This result file records no simplification step" in text
        assert "10 of 10 settings satisfy the limit in every fold." in text
        return
    assert "Tail share of the selected setting" in text and "limit `max_tail_share` = 10%" in text
    assert "| severity_floor | dcp_power | high operator |" in text and "| worst tail | admissible |" in text
    assert "Adopted: **no variational track (track_mix = 0)**." in text and "tab:simplification" in tex
    assert "| Variant | PSNR | Δ best |" in text
    assert "w/o Track 1 (variational) (component already off in the tuned pipeline: row = full RSGAR)" in text
    assert "Already switched off in the tuned pipeline" in text
    if case == "native":
        assert "high-severity operator = `native`" in text
        assert "* **High-severity operator.** RSGAR in this result set uses its native high-severity operator" in text
        for name in (report.HYB, report.HYB_ORA):
            assert text.count(f"| {name} |") >= 2                     # global and regional RQ2 tables
        assert f"| {report.HYB} | PSNR_high |" in text                # paired statistics like the other baselines
        assert f"| {report.NAT} |" not in text
    else:
        assert "high-severity operator = `li_brown`" in text
        assert "* **High-severity operator.** RSGAR in this result set is the hybrid" in text
        assert text.count(f"| {report.NAT} |") >= 2 and f"| {report.NAT} | PSNR_high |" in text
        assert f"| {report.HYB} |" not in text
        assert "and the Li & Brown high-severity operator)" in text   # what the veil-only row removes for the hybrid


# ------------------------------------------------------------------ driver: stage tune writes under --results only
def test_main_tune_stage_writes_only_under_results(runner, cfg, tmp_path, monkeypatch, capsys):
    """``main()`` restricted to stage ``tune``, in this process: the worker pool is replaced by the fake map
    (no pipeline, no real data), the calibration split is a folder of ``meta.json`` stubs."""
    data, res = tmp_path / "data", tmp_path / "out" / "results"
    for i in range(6):
        d = data / "synthetic" / "calib" / f"{i:04d}"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"clean": i == 3}))          # clean images are not tuned on
    before = sorted(str(p.relative_to(data)) for p in data.rglob("*"))
    fake = fake_tune_map(runner, lb_gain=0.5)

    class FakeRunner:
        def __init__(self, workers, cal_path):
            self.args = (workers, cal_path)

        map = staticmethod(fake)

        def close(self):
            pass

    monkeypatch.setattr(runner, "Runner", FakeRunner)
    monkeypatch.setattr(sys, "argv", ["run_rq_experiments.py", "--rq", "tune", "--max-images", "2", "--workers", "1",
                                      "--data", str(data), "--results", str(res),
                                      "--config", str(ROOT / "configs" / "default_config.yaml")])
    runner.main()
    assert sorted(p.name for p in res.iterdir()) == ["run_info.json", "tuned_config.yaml", "tuning.json"]
    assert sorted(str(p.relative_to(data)) for p in data.rglob("*")) == before          # --data is only read
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "out"]
    assert fake.calls == [("tune (calib)", 2, 50), ("simplify (calib)", 2, 4)]            # --max-images 2; 50 =
    #                                                      native 10 + li_brown 30 + yang 10 (the default search)
    tuning = json.loads((res / "tuning.json").read_text())
    tuned = yaml.safe_load((res / "tuned_config.yaml").read_text())
    assert tuning["n_images"] == 2 and tuning["max_tail_share"] == 0.10 and "simplification" in tuning
    assert tuned["restoration"]["high_operator"] == tuning["selected"]["high_operator"] == "li_brown"
    assert tuned["restoration"]["track_mix"] == 0.0 and tuning["simplification"]["chosen"] == "no_variational"
    assert tuned["tuning"] == {"max_tail_share": 0.10}
    assert json.loads((res / "run_info.json").read_text())["config"]["restoration"]["high_operator"] == "li_brown"
    out = capsys.readouterr().out
    assert "high_operator=li_brown" in out and "simplification: adopted 'no_variational'" in out
    assert "worst 0% (limit 10%)" in out
    # later stages start from the tuned file: it is a complete, loadable config
    again = runner.load_config(str(res / "tuned_config.yaml"))
    assert again == tuned and runner.rq2_operator_methods(again)[0]["name"] == runner.RSGAR_NATIVE
