#!/usr/bin/env python3
r"""Collect the records of the real-severity work into ``results/real_severity/summary.json`` and the tables of
``results/real_severity/summary_tables.md`` (read by ``summary.md``).

Inputs (all written by the other scripts; nothing is recomputed, no image is read):
``data/real_train/dedup_log.json`` (``prepare_real_train.py``), ``target_tuning.json``
(``tune_real_severity_target.py``), ``models/real_target_cache/index.json`` and ``real_split.json``
(``train_severity_net_real.py``), ``<run>/train_config.json`` of every training run, ``eval_summary.json``
(``eval_real_severity.py``).

    .venv/bin/python scripts/summarize_real_severity.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "real_severity"


def load(p: Path, default=None):
    if not p.is_file():
        return default
    with open(p) as f:
        return json.load(f)


def f(v, d=3):
    try:
        return "" if v is None or not math.isfinite(float(v)) else f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return str(v)


def cache_stats(index: Dict[str, Any], split: Dict[str, Any]) -> Dict[str, Any]:
    items = index.get("items", {})
    groups = {"nature_train": [], "zhang_train_pairs": [], "openrr_dev": []}
    for k, it in items.items():
        if it["subset"] in groups:
            groups[it["subset"]].append(it)
    out = {}
    for g, its in groups.items():
        if not its:
            continue
        gains = np.asarray([it["gain"] for it in its], np.float64)
        warps = [np.asarray(it["warp"], np.float64) for it in its]
        shifts = np.asarray([math.hypot(w[0][2], w[1][2]) for w in warps])
        acc = np.asarray([it["registration_accepted"] for it in its], bool)
        out[g] = {"n": len(its), "registration_accepted": float(acc.mean()),
                  "accepted_shift_px_median": float(np.median(shifts[acc])) if acc.any() else None,
                  "accepted_shift_px_max": float(shifts[acc].max()) if acc.any() else None,
                  "gain_median": np.median(gains, axis=0).tolist(), "gain_p10": np.quantile(gains, 0.1, axis=0).tolist(),
                  "gain_p90": np.quantile(gains, 0.9, axis=0).tolist(),
                  "target_mean": float(np.mean([it["target_mean"] for it in its])),
                  "target_high_fraction": float(np.mean([it["target_high_fraction"] for it in its])),
                  "target_at_least_0p25_fraction": float(1.0 - np.mean([it["target_low_fraction"] for it in its])),
                  "valid_fraction_mean": float(np.mean([it["valid_fraction"] for it in its])),
                  "seconds_per_pair": float(np.mean([it["seconds"] for it in its]))}
    return out


def main() -> int:
    dedup = load(ROOT / "data" / "real_train" / "dedup_log.json", {})
    tuning = load(OUT / "target_tuning.json", {})
    index = load(ROOT / "models" / "real_target_cache" / "index.json", {})
    split = load(OUT / "real_split.json", {})
    ev = load(OUT / "eval_summary.json", {})
    pairs_csv = OUT / "pairs_per_image.csv"
    runs = {}
    for p in sorted(OUT.glob("*/train_config.json")):
        runs[p.parent.name] = load(p)
    S: Dict[str, Any] = {
        "data": {"n_written": dedup.get("n_written"), "n_candidates": dedup.get("n_candidates"),
                 "dropped": dedup.get("dropped"), "n_reference_files": dedup.get("n_reference_files"),
                 "n_matches": dedup.get("n_matches"), "rule": dedup.get("rule"),
                 "within_folder_near_duplicates": dedup.get("within_folder_near_duplicate_mixture_pairs"),
                 "sources": dedup.get("sources")},
        "target": {"chosen_by_greedy_tuning": tuning.get("chosen"), "final": (tuning.get("final") or {}).get("setting"),
                   "objective": tuning.get("objective"),
                   "check_chain": tuning.get("check"), "final_scores": tuning.get("final"),
                   "real_pairs": cache_stats(index, split), "params_in_cache": index.get("params")},
        "split": {k: split.get(k) for k in ("rule", "blocks", "n_train", "n_val")},
        "training_runs": {n: {k: r.get(k) for k in ("run", "init", "model", "hyperparameters", "best_step",
                                                    "best_validation", "initial_validation", "steps_run",
                                                    "stop_reason", "training_loop_s", "vram", "ram_peak_rss_mb",
                                                    "data")} for n, r in runs.items()},
        "evaluation": ev,
    }
    with open(OUT / "summary.json", "w") as fh:
        json.dump(S, fh, indent=1, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else o)

    L: List[str] = []
    # data
    L += ["### Data folders after de-duplication", "", "| Folder | Candidates | Written | Dropped |", "|---|---:|---:|---:|"]
    drops: Dict[str, int] = {}
    for d in dedup.get("dropped", []):
        drops[d["folder"]] = drops.get(d["folder"], 0) + 1
    for k, n in (dedup.get("n_written") or {}).items():
        L.append(f"| `{k}` | {dedup['n_candidates'].get(k)} | {n} | {drops.get(k, 0)} |")
    # target chain
    chk = tuning.get("check")
    if chk:
        L += ["", "### Target recipe, before / after each step (check set, synthetic calibration pairs)", "",
              "| Perturbation | Step | PLCC | SROCC | RMSE | AUROC-high | FP_clean | bias |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for kind in ("none", "geo", "photo", "both"):
            for nm, p in zip(chk["names"], chk["results"][kind]):
                L.append(f"| {kind} | {nm} | {f(p['PLCC'])} | {f(p['SROCC'])} | {f(p['RMSE'], 4)} | {f(p['AUROC_high'])} | "
                         f"{f(p['FP_clean'])} | {f(p['bias'], 4)} |")
            fin = (tuning.get("final") or {}).get("check", {}).get(kind)
            if fin:
                L.append(f"| {kind} | **final recipe** | {f(fin['PLCC'])} | {f(fin['SROCC'])} | {f(fin['RMSE'], 4)} | "
                         f"{f(fin['AUROC_high'])} | {f(fin['FP_clean'])} | {f(fin['bias'], 4)} |")
    cs = S["target"]["real_pairs"]
    if cs:
        L += ["", "### The real target on the real pairs", "",
              "| Folder | n | registration accepted | median accepted shift (px) | median gain R/G/B | mean S | S >= 0.25 | S >= 0.60 | s / pair |",
              "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
        for g, c in cs.items():
            L.append(f"| `{g}` | {c['n']} | {f(c['registration_accepted'], 2)} | {f(c['accepted_shift_px_median'], 2)} | "
                     f"{' / '.join(f(x, 2) for x in c['gain_median'])} | {f(c['target_mean'])} | "
                     f"{f(c['target_at_least_0p25_fraction'])} | {f(c['target_high_fraction'])} | {f(c['seconds_per_pair'], 1)} |")
    if pairs_csv.is_file():
        import csv
        rows = list(csv.DictReader(open(pairs_csv)))
        L += ["", "Per evaluation set (`pairs_per_image.csv`): share of pixels flagged by the old pair target vs the real "
                  "target, and by the reflection mask `|I - T| > 5/255`:", "",
              "| Set | n | mask fraction | pair target mean | pair target >= 0.6 | real target mean | real target >= 0.6 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for s in ("realval", "openrr_dev"):
            rr = [r for r in rows if r["set"] == s]
            if not rr:
                continue
            m = lambda k: float(np.mean([float(r[k]) for r in rr]))  # noqa: E731
            L.append(f"| {s} | {len(rr)} | {f(m('reflection_mask_fraction'))} | {f(m('pair_target_mean'))} | "
                     f"{f(m('pair_target_high'))} | {f(m('real_target_mean'))} | {f(m('real_target_high'))} |")
    if runs:
        L += ["", "### Training runs", "",
              "| Run | key settings | steps | loop (min) | stop | peak VRAM reserved (MB) | nvidia-smi (MB) | peak RSS (MB) | best step | sel score | realval balMAE | realval PLCC | dev balMAE | dev PLCC | syn balMAE | syn PLCC |",
              "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n, r in runs.items():
            hp = r.get("hyperparameters", {})
            key = (f"lr {hp.get('lr')}, real_weight {hp.get('real_weight')}, tail {hp.get('tail_weight')}, "
                   f"crops {hp.get('crop1')}->{hp.get('crop2')}, jitter {hp.get('jitter')}"
                   + (f", EMA {hp.get('ema')}" if hp.get("ema") else "")
                   + (f", BN momentum {hp.get('bn_momentum')}" if hp.get("bn_momentum") else ""))
            b = r.get("best_validation") or {}
            v = r.get("vram") or {}
            L.append(f"| {n} | {key} | {r.get('steps_run')} | {f((r.get('training_loop_s') or 0) / 60, 1)} | "
                     f"{r.get('stop_reason')} | {f(v.get('peak_reserved_mb'), 0)} | {f(v.get('nvidia_smi_process_mb_end'), 0)} | "
                     f"{f(r.get('ram_peak_rss_mb'), 0)} | {r.get('best_step')} | {f(b.get('sel_score'), 4)} | "
                     f"{f(b.get('realval_balanced_mae'), 4)} | {f(b.get('realval_plcc'))} | {f(b.get('dev_balanced_mae'), 4)} | "
                     f"{f(b.get('dev_plcc'))} | {f(b.get('synval_balanced_mae'), 4)} | {f(b.get('synval_plcc'))} |")
        r0 = next(iter(runs.values()))
        i0 = r0.get("initial_validation") or {}
        L.append(f"| start (`models/severity_unet.pt`) | synthetic-only | 0 | | | | | | | {f(i0.get('sel_score'), 4)} | "
                 f"{f(i0.get('realval_balanced_mae'), 4)} | {f(i0.get('realval_plcc'))} | {f(i0.get('dev_balanced_mae'), 4)} | "
                 f"{f(i0.get('dev_plcc'))} | {f(i0.get('synval_balanced_mae'), 4)} | {f(i0.get('synval_plcc'))} |")
    (OUT / "summary_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
