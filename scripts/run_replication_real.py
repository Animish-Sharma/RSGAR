#!/usr/bin/env python
"""Run the frozen RSGAR pipeline and its constant-strength controls on one folder of real pairs (replication study).

The real-photo counterpart of ``scripts/run_replication.py run``: the same rows and the same files, in the
layout that ``scripts/fit_safety_gate.py`` and ``scripts/fit_deep_fusion.py`` read, for a folder of
``(mixture, transmission)`` photographs in the ``rsgar.real_data`` layout (``data/real_train/openrr_dev``,
``data/real/sir2`` ...).  Every pair is downscaled exactly like the deep-network job (longer side at most
``--max-side`` px, area interpolation, ``rsgar.real_data.load_pair``), so maps, RSGAR outputs and network outputs
share one pixel grid.

Modes
-----
``run`` (``.venv``)
    Per pair: the unchanged input, RSGAR at the frozen configuration (``--config``, default
    ``results/tuned_config.yaml``, packaged severity calibration), RSGAR with the pair-target severity map
    (``pair_severity_target(I, T)``: an upper bound that needs the ground truth) and RSGAR's operators at
    constant severity ``S ≡ c`` for every ``c`` of ``--constants``.  Writes ``per_image.csv`` (one row per
    pair and method: PSNR, SSIM, masked / outside-mask PSNR, RMSE, MAD_vs_input), ``maps/<name>.npy`` (RSGAR's
    severity map, float16) and ``outputs/rsgar/<name>.png`` (16-bit).  Nothing is fitted.
``learned-maps`` (``.venv-gpu``: needs torch)
    The map of a learned severity network (``--model``, e.g. ``models/severity_unet_real_r3.pt``) for every pair,
    written to ``maps_<name>/<pair>.npy`` (float16).  Nothing is fitted.

The cluster label (``source``) is the scene of the pair (``rsgar.real_data``), the ``negative`` flag marks a pair
whose reflection mask ``|I - T| > 5/255`` is empty.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_CONSTANTS = (0.25, 0.5)
DEFAULT_CAL = ROOT / "src" / "rsgar" / "severity" / "default_calibration.json"
INPUT, RSGAR_MAIN, RSGAR_ORACLE = "Input", "RSGAR", "RSGAR (pair-target S)"
_STATE = {}


def const_name(c: float) -> str:
    return f"Uniform RSGAR-ops S≡{c:g}"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _limit_threads():
    os.environ["RSGAR_FFT_WORKERS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings

    import cv2
    cv2.setNumThreads(1)
    warnings.filterwarnings("ignore")
    try:
        from threadpoolctl import threadpool_limits
        _STATE["thread_limit"] = threadpool_limits(limits=1)
    except Exception:
        pass


def _init_classical(cfg, cal_path):
    _limit_threads()
    from rsgar.pipeline import RSGAR
    from rsgar.severity.fusion import SeverityCalibration
    _STATE["cfg"] = cfg
    _STATE["model"] = RSGAR(cfg, SeverityCalibration.from_json(cal_path))


def _init_learned(model_path):
    _limit_threads()
    import torch
    torch.set_num_threads(1)
    from rsgar import learned_severity as LS
    _STATE["LS"] = LS
    _STATE["net"] = LS.load_severity_model(model_path, "cpu")[0]


def score(out, t, i):
    from rsgar.evaluation import metrics as M
    mask = M.reflection_mask(i, t)
    smap = M.ssim_map(out, t)
    return {"PSNR": M.psnr(out, t), "SSIM": float(smap.mean()), "PSNR_masked": M.masked_psnr(out, t, i),
            "SSIM_masked": float(smap[mask].mean()) if mask.any() else float("nan"),
            "PSNR_outside": M.psnr(out, t, ~mask) if (~mask).sum() >= 16 else float("nan"),
            "RMSE": float(np.sqrt(np.mean((out.astype(np.float64) - t) ** 2))),
            "MAD_vs_input": float(np.mean(np.abs(out.astype(np.float64) - i)))}


def task_run(args):
    entry, max_side, constants, out_dir = args
    import cv2

    from rsgar import real_data as RD
    from rsgar.evaluation import metrics as M
    from rsgar.severity_target import pair_severity_target
    model = _STATE["model"]
    rec = RD.load_pair(entry, max_side)
    I = rec.mixture.astype(np.float32)
    T = rec.transmission.astype(np.float32)
    t0 = time.perf_counter()
    sev = model.estimate_severity(I)
    main = model.restore(I, severity=sev).restored
    dt = time.perf_counter() - t0
    outs = {INPUT: I, RSGAR_MAIN: main,
            RSGAR_ORACLE: model.restore(I, severity=sev, severity_override=pair_severity_target(I, T)).restored}
    for c in constants:
        outs[const_name(c)] = model.restore(I, severity=sev,
                                            severity_override=np.full(I.shape[:2], c, np.float32)).restored
    mask = M.reflection_mask(I, T)
    ident = {"image": rec.name, "source": f"{rec.subset}/{rec.scene}", "subset": rec.subset,
             "negative": int(not mask.any()), "H": I.shape[0], "W": I.shape[1],
             "mask_fraction": float(mask.mean())}
    rows = []
    for name, o in outs.items():
        o = np.clip(np.asarray(o, np.float32), 0, 1)
        rows.append({**ident, "method": name, **score(o, T.astype(np.float64), I.astype(np.float64))})
    p = Path(out_dir) / "maps" / f"{rec.name}.npy"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, sev.S.astype(np.float16))
    p = Path(out_dir) / "outputs" / "rsgar" / f"{rec.name}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    img = np.round(np.clip(main, 0, 1) * 65535.0).astype(np.uint16)
    cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return rows, {**ident, "S_mean": float(np.mean(sev.S)), "runtime_rsgar_s": round(dt, 3)}


def task_learned(args):
    entry, max_side, out_dir, label = args
    from rsgar import real_data as RD
    rec = RD.load_pair(entry, max_side)
    s = _STATE["LS"].predict_severity(rec.mixture.astype(np.float32), _STATE["net"], "cpu")
    p = Path(out_dir) / f"maps_{label}" / f"{rec.name}.npy"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, np.asarray(s, np.float32).astype(np.float16))
    return {"image": rec.name, "S_mean": float(np.mean(s))}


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
    ap.add_argument("mode", choices=("run", "learned-maps"))
    ap.add_argument("--real-root", default=str(ROOT / "data" / "real_train"))
    ap.add_argument("--subsets", nargs="+", required=True, help="datasets / subsets of --real-root")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--config", default=str(ROOT / "results" / "tuned_config.yaml"))
    ap.add_argument("--calibration", default=str(DEFAULT_CAL))
    ap.add_argument("--constants", type=float, nargs="+", default=list(DEFAULT_CONSTANTS))
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--model", default=str(ROOT / "models" / "severity_unet_real_r3.pt"))
    ap.add_argument("--label", default="real_r3", help="learned-maps: folder suffix (maps_<label>)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N pairs (smoke runs only)")
    args = ap.parse_args(argv)
    from tqdm import tqdm

    from rsgar import real_data as RD
    from rsgar.config import load_config
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    entries = RD.list_pairs(args.real_root, args.subsets)
    if args.limit:
        entries = entries[:args.limit]
    record = {"mode": args.mode, "argv": sys.argv[1:], "real_root": args.real_root, "subsets": args.subsets,
              "n_pairs": len(entries), "max_side": args.max_side, "script_sha256": sha256_file(Path(__file__)),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t0 = time.time()
    if args.mode == "run":
        cfg = load_config(args.config)
        record.update({"config": args.config, "config_sha256": sha256_file(Path(args.config)),
                       "calibration": args.calibration, "calibration_sha256": sha256_file(Path(args.calibration)),
                       "constants": args.constants})
        with ProcessPoolExecutor(args.workers, initializer=_init_classical,
                                 initargs=(cfg, args.calibration)) as pool:
            res = list(tqdm(pool.map(task_run, [(e, args.max_side, args.constants, str(out)) for e in entries],
                                     chunksize=1), total=len(entries), desc="real replication", ncols=90))
        write_csv(out / "per_image.csv", [r for o in res for r in o[0]])
        write_csv(out / "info_per_image.csv", [o[1] for o in res])
        info_name = "run_info.json"
    else:
        record.update({"model": args.model, "model_sha256": sha256_file(Path(args.model)), "label": args.label})
        with ProcessPoolExecutor(args.workers, initializer=_init_learned, initargs=(args.model,)) as pool:
            res = list(tqdm(pool.map(task_learned, [(e, args.max_side, str(out), args.label) for e in entries],
                                     chunksize=1), total=len(entries), desc=f"learned maps {args.label}", ncols=90))
        write_csv(out / f"maps_{args.label}_info.csv", res)
        info_name = f"learned_maps_{args.label}.json"
    record["elapsed_s"] = round(time.time() - t0, 1)
    with open(out / info_name, "w") as f:
        json.dump(record, f, indent=1, default=float)
    print(f"[replication-real] wrote {out} in {record['elapsed_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
