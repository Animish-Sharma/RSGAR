#!/usr/bin/env python
"""Run the frozen RSGAR pipeline and its constant-strength controls on one synthetic split (replication study).

Two modes:

``run``
    For every image of ``--split`` (e.g. ``data/synthetic/dev1``): the unchanged input, RSGAR at the frozen
    configuration (``--config``, default ``results/tuned_config.yaml``), RSGAR with the oracle severity map (an
    upper bound, needs the ground truth) and RSGAR's operators at constant severity ``S ≡ c`` for every ``c`` of
    ``--constants``.  Writes ``per_image.csv`` (one row per image and method, the metrics of
    ``scripts/run_rq_experiments.py``), ``severity_per_image.csv`` (map quality of RSGAR's severity map against
    the pair target) and, with ``--save-maps`` / ``--save-outputs``, the severity map (``maps/<id>.npy``,
    float16) and the RSGAR output (``outputs/rsgar/<id>.png``, 16-bit) of every image, which the safety gate
    and the severity-guided fusion of deep outputs read.  Nothing is fitted in this mode.

``select-constant``
    The fair constant-strength control: the constant chosen by exactly the rule and the images that chose
    RSGAR's operating point (``rsgar.tuning.select_operating_point`` on the first 60 calibration images that
    are not reflection-free, three source-grouped folds, the limits of ``scripts/run_rq_experiments.py``),
    with the constants as the candidate settings.  Writes ``constant_selection.json``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("run_rq_experiments", ROOT / "scripts" / "run_rq_experiments.py")
RQ = importlib.util.module_from_spec(_spec)
sys.modules["run_rq_experiments"] = RQ
_spec.loader.exec_module(RQ)

from rsgar.config import load_config  # noqa: E402
from rsgar.evaluation import metrics as M  # noqa: E402
from rsgar.physics_synthesis import SyntheticReflectionDataset  # noqa: E402

DEFAULT_CONSTANTS = (0.25, 0.5, 0.75, 1.0)
DEFAULT_CAL = ROOT / "src" / "rsgar" / "severity" / "default_calibration.json"


def const_name(c: float) -> str:
    return f"Uniform RSGAR-ops S≡{c:g}"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def task_run(args):
    split, idx, cfg, constants, out_dir, save_maps, save_outputs = args
    s = RQ._load(split, idx)
    model = RQ._model(cfg)
    meta = s["meta"]
    t0 = time.perf_counter()
    sev = model.estimate_severity(s["mixture"])
    t_sev = time.perf_counter() - t0
    masks = RQ._region_masks(s, cfg)
    s_rel, s_abs = RQ.severity_reference(s, cfg)
    lb = RQ._li_brown_once(model, s["mixture"])
    t1 = time.perf_counter()
    main = model.restore(s["mixture"], severity=sev, li_brown_precomputed=lb).restored
    t_rsgar = time.perf_counter() - t1 + t_sev
    outs = {RQ.INPUT: s["mixture"], RQ.RSGAR_MAIN: main,
            RQ.RSGAR_ORACLE: RQ._rsgar_variant(model, s, sev, oracle=True, lb=lb)}
    for c in constants:
        outs[const_name(c)] = RQ._rsgar_variant(model, s, sev, const=c, lb=lb)
    ident = {"image": s["id"], "source": RQ._source(s),
             "negative": int(bool(meta.get("negative", meta.get("clean", False)) or meta.get("negative_kind"))),
             "negative_kind": meta.get("negative_kind") or "", "composite_index": meta.get("composite_index", "")}
    rows = []
    for name, out in outs.items():
        r = RQ._metric_row(out, s, masks, with_fsim=False)
        r["RMSE"] = float(np.sqrt(np.mean((np.clip(out, 0, 1) - s["transmission"]) ** 2)))
        r["MAD_vs_input"] = float(np.mean(np.abs(np.clip(out, 0, 1) - s["mixture"])))
        r.update({**ident, "method": name})
        rows.append(r)
    sm = M.severity_metrics(sev.S, s_rel, s_abs)
    info = {**ident, **{k: float(v) for k, v in sm.items()}, "S_mean": float(np.mean(sev.S)),
            "runtime_rsgar_s": round(t_rsgar, 4)}
    if save_maps:
        p = Path(out_dir) / "maps" / f"{s['id']}.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, sev.S.astype(np.float16))
    if save_outputs:
        import cv2
        p = Path(out_dir) / "outputs" / "rsgar" / f"{s['id']}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        img = np.round(np.clip(main, 0, 1) * 65535.0).astype(np.uint16)
        cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return rows, info


def task_tune_constants(args):
    """Rows of the tuning rule for the constant arms: ``config`` = index into ``constants``."""
    split, idx, cfg, constants = args
    s = RQ._load(split, idx)
    model = RQ._model(cfg)
    sev = model.estimate_severity(s["mixture"])
    masks = RQ._region_masks(s, cfg)
    t = s["transmission"]
    lb = RQ._li_brown_once(model, s["mixture"])
    ident = {"image": s["id"], "source": RQ._source(s)}
    rows = [{**ident, "config": "input", "PSNR": M.psnr(s["mixture"], t),
             **{f"PSNR_{k}": M.psnr(s["mixture"], t, m) for k, m in masks.items()},
             RQ.PRIMARY_METRIC: M.masked_psnr(s["mixture"], t, s["mixture"])}]
    for ci, c in enumerate(constants):
        out = RQ._rsgar_variant(model, s, sev, const=c, lb=lb)
        rows.append({**ident, "config": ci, "PSNR": M.psnr(out, t),
                     **{f"PSNR_{k}": M.psnr(out, t, m) for k, m in masks.items()},
                     RQ.PRIMARY_METRIC: M.masked_psnr(out, t, s["mixture"])})
    return rows


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("mode", choices=("run", "select-constant"))
    ap.add_argument("--split", default=str(ROOT / "data" / "synthetic" / "dev1"))
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--config", default=str(ROOT / "results" / "tuned_config.yaml"))
    ap.add_argument("--calibration", default=str(DEFAULT_CAL))
    ap.add_argument("--constants", type=float, nargs="+", default=list(DEFAULT_CONSTANTS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N images (smoke runs only)")
    ap.add_argument("--save-maps", action="store_true")
    ap.add_argument("--save-outputs", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    cal = Path(args.calibration)
    runner = RQ.Runner(args.workers, cal)
    record = {"mode": args.mode, "argv": sys.argv[1:], "config": args.config,
              "config_sha256": sha256_file(Path(args.config)), "calibration": str(cal),
              "calibration_sha256": sha256_file(cal), "script_sha256": sha256_file(Path(__file__)),
              "constants": args.constants, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t0 = time.time()
    try:
        if args.mode == "run":
            ds = SyntheticReflectionDataset(args.split)
            n = len(ds) if args.limit is None else min(len(ds), args.limit)
            res = runner.map(task_run, [(str(ds.root), i, cfg, args.constants, str(out), args.save_maps,
                                         args.save_outputs) for i in range(n)], f"replication {Path(args.split).name}")
            write_csv(out / "per_image.csv", [r for o in res for r in o[0]])
            write_csv(out / "severity_per_image.csv", [o[1] for o in res])
            record.update({"split": str(ds.root), "n_images": n})
        else:
            from rsgar.tuning import select_operating_point
            ds = SyntheticReflectionDataset(ROOT / "data" / "synthetic" / "calib")
            idx = [i for i in range(len(ds)) if not json.load(open(ds.root / ds.ids[i] / "meta.json"))["clean"]][:60]
            res = runner.map(task_tune_constants, [(str(ds.root), i, cfg, args.constants) for i in idx],
                             "constant selection (calibration images of the tuning rule)")
            rows = [r for o in res for r in o]
            max_tail = RQ.tuning_max_tail_share(cfg)
            cands = [{"constant": c} for c in args.constants]
            sel = select_operating_point(rows, len(args.constants), n_folds=RQ.TUNE_FOLDS,
                                         max_low_loss=RQ.TUNE_MAX_LOW_LOSS, max_tail_share=max_tail,
                                         candidates=cands)
            chosen = args.constants[sel["selected"]]
            write_csv(out / "constant_selection_rows.csv", rows)
            record.update({"images": [ds.ids[i] for i in idx], "selection": sel, "chosen_constant": chosen,
                           "rule": "rsgar.tuning.select_operating_point, same images, folds and limits as the "
                                   "operating point of RSGAR (scripts/run_rq_experiments.py tune stage)"})
            print(f"[select-constant] chosen S≡{chosen:g}")
    finally:
        runner.close()
    record["elapsed_s"] = round(time.time() - t0, 1)
    with open(out / ("run_info.json" if args.mode == "run" else "constant_selection.json"), "w") as f:
        json.dump(record, f, indent=1, default=float)
    print(f"[replication] wrote {out} in {record['elapsed_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
