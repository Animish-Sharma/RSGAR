"""Worst-fold mean + tail operating-point rule, the source-grouped folds it uses and the simplification selector."""

import numpy as np
import pytest

from rsgar.tuning import (FOLD_STAT_KEYS, fold_statistics, operating_point_grid, select_operating_point,
                          select_simplest_variant, variant_tables_from_rows)
from rsgar.utils import group_folds


def _rows(losses_by_config, psnr_by_config, sources):
    """Build per-image tuning rows; ``losses_by_config[c][i]`` is the low-severity loss of image ``i``."""
    rows = []
    for i, src in enumerate(sources):
        ident = {"image": f"{i:04d}", "source": src}
        rows.append({**ident, "config": "input", "PSNR": 20.0, "PSNR_low": 35.0})
        for c, losses in enumerate(losses_by_config):
            rows.append({**ident, "config": c, "PSNR": psnr_by_config[c], "PSNR_low": 35.0 - losses[i]})
    return rows


def test_group_folds_keep_sources_together_and_balance():
    groups = ["a"] * 5 + ["b"] * 3 + ["c"] * 3 + ["d"] * 2 + ["e"] * 2 + ["f"]
    folds = group_folds(groups, 3)
    assert len(folds) == len(groups) and set(folds) == {0, 1, 2}
    for g in set(groups):
        assert len({f for f, gg in zip(folds, groups) if gg == g}) == 1          # a source never straddles folds
    sizes = np.bincount(folds)
    assert sizes.max() - sizes.min() <= 2
    assert group_folds(groups, 3).tolist() == folds.tolist()                      # deterministic
    assert group_folds(groups[::-1], 3).tolist() == folds.tolist()[::-1]          # independent of item order
    assert set(group_folds(["x", "x", "y"], 3)) == {0, 1}                         # fewer groups than folds
    assert set(group_folds(["x"] * 4, 3)) == {0}


def test_setting_that_passes_only_on_average_is_rejected():
    sources = ["s1", "s1", "s2", "s2", "s3", "s3"]
    # config 0: best PSNR, pooled loss 0.8 dB (passes the old pooled rule) but 2.0 dB on source s3
    # config 1: lower PSNR, at most 0.9 dB in every fold
    losses = [[0.2, 0.2, 0.2, 0.2, 2.0, 2.0], [0.9, 0.9, 0.5, 0.5, 0.7, 0.7]]
    out = select_operating_point(_rows(losses, [22.0, 21.5], sources), 2, n_folds=3)
    t0, t1 = out["table"]
    assert t0["low_loss_vs_input"] == pytest.approx(0.8) and t0["low_loss_vs_input"] <= 1.0
    assert t0["worst_fold_low_loss"] == pytest.approx(2.0) and not t0["admissible"]
    assert t1["worst_fold_low_loss"] == pytest.approx(0.9) and t1["admissible"]
    assert out["selected"] == 1 and out["any_admissible"] and out["n_folds"] == 3
    assert sorted(round(x, 6) for x in t0["fold_low_loss"]) == [0.2, 0.2, 2.0]
    assert [f["n_images"] for f in out["folds"]] == [2, 2, 2]
    assert sorted(s for f in out["folds"] for s in f["sources"]) == ["s1", "s2", "s3"]
    assert "every one of 3 source-grouped folds" in out["rule"]


def test_best_psnr_wins_among_admissible_settings():
    sources = ["s1", "s2", "s3"]
    losses = [[0.1] * 3, [0.6] * 3, [0.99, 0.2, 0.2], [1.2, 0.0, 0.0]]
    out = select_operating_point(_rows(losses, [20.5, 21.0, 21.4, 23.0], sources), 4, n_folds=3)
    assert [t["admissible"] for t in out["table"]] == [True, True, True, False]
    assert out["selected"] == 2                                   # highest PSNR whose worst fold is <= 1 dB
    assert out["table"][3]["low_loss_vs_input"] == pytest.approx(0.4)   # ... although config 3 passes on average


def test_falls_back_to_smallest_worst_fold_loss():
    sources = ["s1", "s2", "s3"]
    losses = [[3.0, 1.1, 1.1], [1.5, 1.6, 1.4], [1.2, 2.5, 0.1]]
    out = select_operating_point(_rows(losses, [25.0, 22.0, 24.0], sources), 3, n_folds=3)
    assert not out["any_admissible"] and out["selected"] == 1     # worst folds: 3.0, 1.6, 2.5
    assert out["table"][1]["worst_fold_low_loss"] == pytest.approx(1.6)


def test_images_without_low_severity_region_are_ignored():
    sources = ["s1", "s1", "s2", "s3"]
    rows = _rows([[0.5, 0.5, 0.5, 0.5]], [21.0], sources)
    for r in rows:
        if r["image"] == "0001":
            r["PSNR_low"] = float("nan")                          # no low-severity pixels in this image
    out = select_operating_point(rows, 1, n_folds=3)
    assert out["table"][0]["admissible"] and out["table"][0]["worst_fold_low_loss"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        select_operating_point([r for r in rows if r["config"] != "input"], 1)


# ---------------------------------------------------------------- tail-aware rule
def _fold_of_source(out):
    return {s: f["fold"] for f in out["folds"] for s in f["sources"]}


def test_good_fold_means_with_a_heavy_tail_in_one_fold_are_rejected():
    sources = ["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10
    # config 0: best PSNR, fold means 0.56 / 0.2 / 0.2 dB (all <= 1 dB), but 2 of the 10 images of s1 lose 2 dB
    # config 1: lower PSNR, 1 of 10 images of s1 beyond 1 dB (share 0.10 = the limit)
    c0 = [2.0, 2.0] + [0.2] * 8 + [0.2] * 20
    c1 = [2.0] + [0.5] * 9 + [0.5] * 20
    out = select_operating_point(_rows([c0, c1], [23.0, 21.0], sources), 2, n_folds=3)
    t0, t1 = out["table"]
    f1 = _fold_of_source(out)["s1"]
    assert t0["worst_fold_low_loss"] == pytest.approx(0.56) and t0["admissible_mean_loss"]
    assert t0["fold_tail_share"][f1] == pytest.approx(0.2) and t0["worst_fold_tail_share"] == pytest.approx(0.2)
    assert not t0["admissible_tail"] and not t0["admissible"]
    assert t0["violation"] == pytest.approx(1.0)                  # (0.2 - 0.1) / 0.1
    assert t1["fold_tail_share"][f1] == pytest.approx(0.1) and t1["admissible_tail"] and t1["admissible"]
    assert t1["violation"] == 0.0
    assert out["selected"] == 1 and out["any_admissible"] and not out["fallback_used"]
    assert out["selection"] == "admissible_max_psnr"
    # the mean condition alone (tail limit switched off) would have taken the higher-PSNR setting
    assert select_operating_point(_rows([c0, c1], [23.0, 21.0], sources), 2, max_tail_share=1.0)["selected"] == 0
    # a stricter tail limit rejects config 1 as well; a higher tail threshold re-admits config 0
    assert not select_operating_point(_rows([c0, c1], [23.0, 21.0], sources), 2, max_tail_share=0.05)["any_admissible"]
    assert select_operating_point(_rows([c0, c1], [23.0, 21.0], sources), 2, tail_loss=2.5)["selected"] == 0


def test_record_holds_per_fold_tail_shares_thresholds_and_is_json_serialisable():
    import json

    sources = ["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10
    c0 = [1.5] + [0.1] * 9 + [0.1] * 20
    c1 = [3.0] * 3 + [0.1] * 7 + [0.1] * 20
    out = json.loads(json.dumps(select_operating_point(_rows([c0, c1], [21.0, 22.0], sources), 2, n_folds=3,
                                                       max_low_loss=1.0, max_tail_share=0.10)))
    assert out["max_low_loss_db"] == 1.0 and out["tail_loss_db"] == 1.0 and out["max_tail_share"] == 0.10
    assert out["rule_id"] == "worst_fold_tail" and "share of images" in out["rule"]
    assert out["n_folds"] == 3 and out["n_images"] == 30
    f1 = _fold_of_source(out)["s1"]
    for t, share, n_tail in zip(out["table"], (0.1, 0.3), (1, 3)):
        for key in ("PSNR", "fold_low_loss", "fold_tail_share", "fold_n_low", "fold_n_tail", "fold_PSNR",
                    "worst_fold_low_loss", "worst_fold_tail_share", "admissible_mean_loss", "admissible_tail",
                    "admissible", "violation", "high_operator", "low_loss_vs_input", "tail_share"):
            assert key in t
        assert len(t["fold_low_loss"]) == len(t["fold_tail_share"]) == 3 and t["fold_n_low"] == [10, 10, 10]
        assert t["fold_tail_share"][f1] == pytest.approx(share) and t["fold_n_tail"][f1] == n_tail
        assert sorted(t["fold_tail_share"])[:2] == [0.0, 0.0]
        assert t["worst_fold_tail_share"] == pytest.approx(share)
        assert t["tail_share"] == pytest.approx(n_tail / 30)
    assert out["table"][1]["admissible_mean_loss"] and not out["table"][1]["admissible_tail"]
    assert out["selected"] == 0 and out["chosen"] == out["table"][0]
    assert out["chosen"]["fold_tail_share"] == out["table"][0]["fold_tail_share"]
    assert out["selected_high_operator"] == "native" and out["selected_setting"] == {"high_operator": "native"}


def test_high_operator_is_carried_through_and_can_be_selected():
    grid = operating_point_grid((0.0, 0.2), (2.0,), ("native", "li_brown"))
    assert grid == [{"severity_floor": 0.0, "veil": {"dcp_power": 2.0}, "high_operator": "native"},
                    {"severity_floor": 0.2, "veil": {"dcp_power": 2.0}, "high_operator": "native"},
                    {"severity_floor": 0.0, "veil": {"dcp_power": 2.0}, "high_operator": "li_brown",
                     "li_brown_medium_mix": 0.0},
                    {"severity_floor": 0.2, "veil": {"dcp_power": 2.0}, "high_operator": "li_brown",
                     "li_brown_medium_mix": 0.0}]
    assert operating_point_grid((0.0, 0.2), (1.0, 2.0)) == [
        {"severity_floor": f, "veil": {"dcp_power": p}, "high_operator": "native"}
        for f in (0.0, 0.2) for p in (1.0, 2.0)]
    with pytest.raises(ValueError):
        operating_point_grid((0.0,), (2.0,), ("native", "bm3d"))
    sources = ["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10
    bad_tail = [2.0, 2.0] + [0.1] * 28
    fine = [0.3] * 30
    # floor 0 damages a minority of clean regions with either operator; at floor 0.2 Li & Brown has the best PSNR
    rows = _rows([bad_tail, fine, bad_tail, fine], [21.0, 20.5, 22.5, 22.0], sources)
    out = select_operating_point(rows, len(grid), n_folds=3, candidates=grid)
    assert [t["high_operator"] for t in out["table"]] == ["native", "native", "li_brown", "li_brown"]
    assert [t["admissible"] for t in out["table"]] == [False, True, False, True]
    assert out["selected"] == 3 and out["selected_high_operator"] == "li_brown"
    assert out["selected_setting"] == grid[3] and out["chosen"]["setting"] == grid[3]
    assert out["table"][1]["setting"] == grid[1] and out["table"][1]["setting"] is not grid[1]
    # native wins when it is at least as good (ties go to the lower index = native)
    rows = _rows([bad_tail, fine, bad_tail, fine], [21.0, 22.0, 22.5, 22.0], sources)
    out = select_operating_point(rows, len(grid), n_folds=3, candidates=grid)
    assert out["selected"] == 1 and out["selected_setting"]["high_operator"] == "native"
    # the old call (no candidates) and candidates without the key report the native operator
    old = select_operating_point(rows, 4, n_folds=3)
    assert old["selected"] == 1 and old["selected_high_operator"] == "native"
    assert all(t["high_operator"] == "native" and t["setting"] is None for t in old["table"])
    legacy = [{"severity_floor": f, "veil": {"dcp_power": 2.0}} for f in (0.0, 0.2, 0.3, 0.4)]
    out = select_operating_point(rows, 4, candidates=legacy)
    assert out["selected_setting"] == {"severity_floor": 0.2, "veil": {"dcp_power": 2.0}, "high_operator": "native"}
    assert "high_operator" not in legacy[1]                       # the caller's grid is not modified
    with pytest.raises(ValueError):
        select_operating_point(rows, 4, candidates=grid[:3])


def test_fallback_takes_the_least_violating_setting_and_is_flagged():
    sources = ["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10
    c0 = [3.0] * 10 + [0.1] * 20                  # s1: mean 3.0 dB, tail 1.0  -> violation 2.0 + 9.0
    c1 = [1.5] * 2 + [0.2] * 8 + [0.2] * 20       # s1: mean 0.46 dB, tail 0.2 -> violation 0   + 1.0
    c2 = [1.25] * 10 + [0.2] * 20                 # s1: mean 1.25 dB, tail 1.0 -> violation 0.25 + 9.0
    c3 = [5.0] + [0.9] * 9 + [0.9] * 20           # s1: mean 1.31 dB, tail 0.1 -> violation 0.31 + 0
    out = select_operating_point(_rows([c0, c1, c2, c3], [25.0, 21.0, 24.0, 23.0], sources), 4, n_folds=3)
    assert [t["admissible"] for t in out["table"]] == [False] * 4
    assert [t["admissible_mean_loss"] for t in out["table"]] == [False, True, False, False]
    assert [t["admissible_tail"] for t in out["table"]] == [False, False, False, True]
    assert [t["violation"] for t in out["table"]] == pytest.approx([11.0, 1.0, 9.25, 0.31])
    assert out["selected"] == 3 and not out["any_admissible"] and out["fallback_used"]
    assert out["selection"] == "fallback_least_violation" and out["chosen"]["index"] == 3
    # only the mean condition violated -> the previous fallback: smallest worst-fold loss
    out = select_operating_point(_rows([c0, c2, c3], [25.0, 24.0, 23.0], sources), 3, max_tail_share=1.0)
    assert out["fallback_used"] and out["selected"] == 1          # worst folds 3.0, 1.25, 1.31 dB
    # equal violation: smaller worst-fold loss, then higher PSNR
    out = select_operating_point(_rows([c2, c2, c2], [20.0, 24.0, 22.0], sources), 3)
    assert out["fallback_used"] and out["selected"] == 1


def test_tail_share_ignores_images_without_low_severity_region():
    sources = ["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10
    rows = _rows([[2.0] + [0.2] * 9 + [0.2] * 20], [21.0], sources)
    for r in rows:
        if r["image"] in ("0001", "0002"):                        # two images of s1 without a low-severity region
            r["PSNR_low"] = float("nan")
    out = select_operating_point(rows, 1, n_folds=3)
    t = out["table"][0]
    f1 = _fold_of_source(out)["s1"]
    assert t["fold_n_low"][f1] == 8 and t["fold_tail_share"][f1] == pytest.approx(1 / 8)   # not 1 / 10
    assert t["fold_low_loss"][f1] == pytest.approx((2.0 + 7 * 0.2) / 8)
    assert not t["admissible_tail"] and out["fallback_used"]
    # a fold in which no image has a low-severity region is skipped, not counted as a violation
    rows = _rows([[0.2] * 30], [21.0], sources)
    for r in rows:
        if r["source"] == "s2":
            r["PSNR_low"] = float("nan")
    out = select_operating_point(rows, 1, n_folds=3)
    t = out["table"][0]
    f2 = _fold_of_source(out)["s2"]
    assert np.isnan(t["fold_low_loss"][f2]) and np.isnan(t["fold_tail_share"][f2]) and t["fold_n_low"][f2] == 0
    assert t["admissible"] and t["worst_fold_tail_share"] == 0.0
    # no usable image at all: never admissible
    for r in rows:
        r["PSNR_low"] = float("nan")
    out = select_operating_point(rows, 1, n_folds=3)
    assert not out["table"][0]["admissible"] and np.isnan(out["table"][0]["violation"]) and out["fallback_used"]


def test_fold_statistics_limits_and_validation():
    st = fold_statistics([0.5, 1.0, 1.0001, np.nan, 0.0, 3.0], [0, 0, 0, 0, 1, 1])
    assert st["fold_n_low"] == [3, 2] and st["fold_n_tail"] == [1, 1]          # a loss of exactly 1 dB is no tail
    assert st["fold_tail_share"] == pytest.approx([1 / 3, 0.5]) and st["worst_fold_tail_share"] == 0.5
    assert st["fold_low_loss"] == pytest.approx([2.5001 / 3, 1.5]) and not st["admissible_mean_loss"]
    assert set(st) == set(FOLD_STAT_KEYS)
    ok = fold_statistics([0.1] * 9 + [1.5], [0] * 10, max_tail_share=0.10)
    assert ok["admissible"] and ok["violation"] == 0.0            # share == limit is admissible
    assert not fold_statistics([0.1] * 9 + [1.5], [0] * 10, max_tail_share=0.0)["admissible_tail"]
    assert fold_statistics([0.1] * 9 + [1.5], [0] * 10, max_tail_share=0.0)["violation"] == pytest.approx(0.1)
    assert fold_statistics([0.1] * 9 + [1.5], [0] * 10, n_folds=2)["fold_n_low"] == [10, 0]
    with pytest.raises(ValueError):
        fold_statistics([0.1], [0], max_tail_share=1.5)
    with pytest.raises(ValueError):
        fold_statistics([0.1, 0.2], [0])


# ---------------------------------------------------------------- simplification selector
GROUPS = ["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10


def _variant(psnr, low_loss):
    return {"PSNR": [psnr] * 30, "low_loss": list(low_loss)}


def test_simplest_variant_within_tolerance_and_admissible_is_chosen():
    variants = {"full": _variant(22.00, [0.5] * 30),
                "no_variational": _variant(21.97, [0.5] * 30),    # 0.03 dB below the best: within tolerance
                "veil_only": _variant(21.96, [0.4] * 30),         # 0.04 dB below: within tolerance, simplest
                "no_pyramid": _variant(21.99, [0.5] * 30)}
    out = select_simplest_variant(variants, ["veil_only", "no_variational", "no_pyramid", "full"], "full",
                                  groups=GROUPS)
    assert out["chosen"] == "veil_only" and out["reason"] == "simplest_qualifying_variant"
    assert not out["fallback_used"] and out["skipped"] == []
    assert out["best_variant"] == "full" and out["best_PSNR"] == pytest.approx(22.0)
    assert all(v["qualifies"] and v["within_tol"] and v["admissible"] for v in out["variants"].values())
    v = out["variants"]["veil_only"]
    assert v["PSNR"] == pytest.approx(21.96) and v["PSNR_minus_best"] == pytest.approx(-0.04)
    assert v["PSNR_minus_reference"] == pytest.approx(-0.04) and v["low_loss"] == pytest.approx(0.4)
    assert v["fold_low_loss"] == pytest.approx([0.4] * 3) and v["fold_tail_share"] == [0.0] * 3
    assert v["worst_fold_low_loss"] == pytest.approx(0.4) and v["worst_fold_tail_share"] == 0.0
    assert out["chosen_stats"] == v
    assert out["tol_db"] == 0.05 and out["max_low_loss_db"] == 1.0 and out["max_tail_share"] == 0.10
    assert out["n_folds"] == 3 and out["fold_sizes"] == [10, 10, 10] and out["n_images"] == 30
    import json
    assert json.loads(json.dumps(out))["chosen"] == "veil_only"


def test_simpler_variants_violating_the_tail_rule_or_the_tolerance_are_skipped():
    tail = [2.0, 2.0] + [0.1] * 28                                # s1: mean 0.48 dB but 20 % of its images > 1 dB
    variants = {"full": _variant(22.00, [0.5] * 30),
                "veil_only": _variant(22.00, tail),               # as good as the best, violates the tail rule
                "no_variational": _variant(21.94, [0.1] * 30),    # admissible, 0.06 dB below the best
                "no_pyramid": _variant(21.96, [0.5] * 30),        # admissible and within tolerance
                "mean_bad": _variant(22.00, [1.2] * 10 + [0.1] * 20)}
    order = ["veil_only", "mean_bad", "no_variational", "no_pyramid", "full"]
    out = select_simplest_variant(variants, order, "full", groups=GROUPS)
    assert out["chosen"] == "no_pyramid" and out["reason"] == "simplest_qualifying_variant"
    assert not out["fallback_used"]
    assert out["skipped"] == [{"variant": "veil_only", "rejected_because": ["tail_share"]},
                              {"variant": "mean_bad", "rejected_because": ["mean_loss", "tail_share"]},
                              {"variant": "no_variational", "rejected_because": ["psnr_below_tol"]}]
    v = out["variants"]["veil_only"]
    assert v["within_tol"] and v["admissible_mean_loss"] and not v["admissible_tail"] and not v["qualifies"]
    assert v["worst_fold_tail_share"] == pytest.approx(0.2) and v["worst_fold_low_loss"] == pytest.approx(0.48)
    v = out["variants"]["no_variational"]
    assert v["admissible"] and not v["within_tol"] and v["PSNR_minus_best"] == pytest.approx(-0.06)
    # a wider tolerance admits it; without the tail limit the simplest variant is taken
    assert select_simplest_variant(variants, order[2:], "full", groups=GROUPS, tol=0.1)["chosen"] == "no_variational"
    assert select_simplest_variant(variants, order, "full", groups=GROUPS, max_tail_share=1.0)["chosen"] == "veil_only"
    # explicit fold labels give the same statistics as the groups
    alt = select_simplest_variant(variants, order, "full", folds=[7] * 10 + [3] * 10 + [5] * 10)
    assert alt["chosen"] == "no_pyramid" and alt["n_folds"] == 3
    assert sorted(alt["variants"]["veil_only"]["fold_tail_share"]) == pytest.approx([0.0, 0.0, 0.2])
    # the reference is the simplest qualifying candidate when everything simpler is rejected
    out = select_simplest_variant(variants, ["veil_only", "no_variational", "full"], "full", groups=GROUPS)
    assert out["chosen"] == "full" and out["reason"] == "reference_is_simplest_qualifying"
    assert not out["fallback_used"] and [s["variant"] for s in out["skipped"]] == ["veil_only", "no_variational"]


def test_simplification_falls_back_to_the_reference():
    tail = [2.0, 2.0] + [0.1] * 28
    variants = {"full": _variant(22.00, tail),                    # the reference itself misses the tail rule
                "veil_only": _variant(21.80, [0.1] * 30),         # admissible but 0.2 dB below the best
                "no_pyramid": _variant(22.00, [1.5] * 30)}        # within tolerance, violates both conditions
    out = select_simplest_variant(variants, ["veil_only", "no_pyramid"], "full", groups=GROUPS)
    assert out["chosen"] == "full" and out["fallback_used"] and out["reason"] == "fallback_no_variant_qualifies"
    assert out["simplicity_order"] == ["veil_only", "no_pyramid", "full"]      # reference appended as last candidate
    assert not any(v["qualifies"] for v in out["variants"].values())
    assert out["variants"]["full"]["rejected_because"] == ["tail_share"]
    assert out["variants"]["no_pyramid"]["rejected_because"] == ["mean_loss", "tail_share"]
    assert out["chosen_stats"]["worst_fold_tail_share"] == pytest.approx(0.2)
    # a variant outside the simplicity order sets the best PSNR but cannot be chosen
    variants = {"full": _variant(22.00, [0.5] * 30), "veil_only": _variant(21.99, [0.5] * 30),
                "oracle": _variant(23.00, [0.0] * 30)}
    out = select_simplest_variant(variants, ["veil_only", "full"], "full", groups=GROUPS)
    assert out["best_variant"] == "oracle" and not out["variants"]["oracle"]["candidate"]
    assert out["chosen"] == "full" and out["fallback_used"]
    with pytest.raises(ValueError):
        select_simplest_variant(variants, ["veil_only"], "missing", groups=GROUPS)
    with pytest.raises(ValueError):
        select_simplest_variant(variants, ["unknown"], "full", groups=GROUPS)
    with pytest.raises(ValueError):
        select_simplest_variant(variants, ["veil_only"], "full")                 # neither groups nor folds
    with pytest.raises(ValueError):
        select_simplest_variant(variants, ["veil_only"], "full", groups=GROUPS, folds=[0] * 30)


def test_variant_tables_from_rows_feed_the_selector():
    sources = ["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10
    rows = []
    for i, src in enumerate(sources):
        ident = {"image": f"{i:04d}", "source": src}
        low_in = float("nan") if i == 5 else 35.0
        rows.append({**ident, "config": "input", "PSNR": 20.0, "PSNR_low": low_in})
        rows.append({**ident, "config": "full", "PSNR": 22.0, "PSNR_low": low_in - 0.5})
        if i != 7:                                                # one missing row
            rows.append({**ident, "config": "veil_only", "PSNR": 21.98, "PSNR_low": low_in - (2.0 if i < 2 else 0.1)})
    tab = variant_tables_from_rows(rows[::-1])                    # independent of the row order
    assert tab["images"] == [f"{i:04d}" for i in range(30)] and tab["groups"] == sources
    assert set(tab["variants"]) == {"full", "veil_only"}
    assert tab["variants"]["full"]["low_loss"][0] == pytest.approx(0.5)
    assert np.isnan(tab["variants"]["full"]["low_loss"][5]) and np.isnan(tab["variants"]["veil_only"]["PSNR"][7])
    out = select_simplest_variant(tab["variants"], ["veil_only", "full"], "full", groups=tab["groups"])
    v = out["variants"]["veil_only"]
    assert sorted(v["fold_n_low"]) == [8, 10, 10] and v["worst_fold_tail_share"] == pytest.approx(2 / 8)
    assert out["chosen"] == "full" and out["reason"] == "reference_is_simplest_qualifying"
    assert out["skipped"] == [{"variant": "veil_only", "rejected_because": ["tail_share"]}]
    with pytest.raises(ValueError):
        variant_tables_from_rows([r for r in rows if r["config"] != "input"])


def test_medium_mix_is_searched_for_li_brown_candidates_only():
    grid = operating_point_grid((0.0, 0.2), (2.0,), ("native", "li_brown"), (0.0, 0.5, 1.0))
    native = [g for g in grid if g["high_operator"] == "native"]
    hybrid = [g for g in grid if g["high_operator"] == "li_brown"]
    assert len(native) == 2 and all("li_brown_medium_mix" not in g for g in native)
    assert len(hybrid) == 6 and sorted({g["li_brown_medium_mix"] for g in hybrid}) == [0.0, 0.5, 1.0]
    assert grid[:2] == native                                   # native first: it wins ties in mean PSNR
    with pytest.raises(ValueError):
        operating_point_grid((0.0,), (2.0,), ("li_brown",), (1.5,))
    with pytest.raises(ValueError):
        operating_point_grid((0.0,), (2.0,), ("li_brown",), ())
