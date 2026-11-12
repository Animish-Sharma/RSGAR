#!/usr/bin/env python3
r"""Evaluate severity maps on real **non-test** pairs: map quality and RSGAR restoration.

Run with the GPU environment (the networks run on the CPU in the worker processes, one thread each)::

    .venv-gpu/bin/python -I scripts/eval_real_severity.py \
        --models synthetic=models/severity_unet.pt real_r1=models/severity_unet_real_r1.pt
    .venv-gpu/bin/python -I scripts/eval_real_severity.py --limit 3 --out /tmp/x --models synthetic=models/severity_unet.pt

Sets (and only these)
=====================
* ``realval``: the held-out 20 % fold of the real training pairs (``results/real_severity/real_split.json``,
  written by ``scripts/train_severity_net_real.py``; contiguous index blocks of Nature-train and Zhang-train).
* ``openrr_dev``: OpenRR-5k ``val_0001..val_0100`` (``data/real_train/openrr_dev``).

Never read: ``data/real/{sir2,real20,nature}``, ``openrr_gatecal`` / ``openrr_test`` (OpenRR 101-300) and
``data/synthetic/test`` (``scripts/eval_learned_severity.py`` defaults to those test sets - ``--test
data/synthetic/test`` and ``--real data/real`` - which is why it is not run here; this script imports only its
helper functions).  Images: ``rsgar.real_data.load_pair(..., max_side=512)``, the scale of the training targets.

Reference
=========
The real-pair target ``rsgar.real_severity_target.real_severity_target`` (``DEFAULT_REAL_PARAMS``), read from the
cache of the training script (the same arrays the networks were trained / selected against).  Metrics are computed
on the interior box that the registration left fully valid.  For comparison the same metrics are also given against
the old reference ``pair_severity_target(I, T)`` (``reference = pair``).

Map metrics: ``severity_row`` of ``scripts/eval_learned_severity.py`` - ``rsgar.evaluation.metrics.severity_metrics``
(PLCC, SROCC, RMSE, AUROC-high, IoU, FP_clean on the 2-pixel grid) plus recall-high and the counts of the pooled rates.

Restoration arms (``RSGAR(configs/estimator_upgrades_pair.yaml)`` with the packaged calibration, snapshot as in
``eval_learned_severity.py``)
=========================================================================================================
* ``input`` - the mixture unchanged;
* ``rsgar_classical`` - ``restore(I, severity=sev)``, the classical estimate at the base config's own operating
  point (as in ``eval_learned_severity.py``);
* ``rsgar_<model>`` - ``restore(I, severity=sev, severity_override=floor(S_model), rcfg_override=op)`` at the
  **existing learned operating point** (``results/learned_severity/operating_point.json``: ``severity_floor`` 0.4,
  ``dcp_power`` 2.0, high operator ``native``) for every network given with ``--models``;
* ``rsgar_classical_at_learned_op`` - the classical map at that same operating point (control);
* ``rsgar_oracle_pair`` / ``rsgar_oracle_real`` - the pair target / the real target as the override (upper bounds
  that use ``T``; the oracle convention of ``eval_learned_severity.py``: no floor, base operating point).

Restoration metrics: ``scripts/run_real_eval.py``'s ``score`` (PSNR, SSIM, ``PSNR_masked`` / ``PSNR_outside`` with
the reflection mask ``|I - T| > 5/255``, SI, NCC, LMSE) plus PSNR inside / outside ``S_real >= 0.25``
(``PSNR_tgt_in`` / ``PSNR_tgt_out``).  Summary: mean per arm and set, mean difference to the input, share of images
worse than the input by more than 1 dB / better by more than 0.5 dB.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_learned_severity as ELS  # noqa: E402
import train_severity_net_real as TR  # noqa: E402
from rsgar.config import load_config  # noqa: E402

DEFAULT_OUT = ROOT / "results" / "real_severity"
OP_PATH = ROOT / "results" / "learned_severity" / "operating_point.json"
SPLIT_PATH = DEFAULT_OUT / "real_split.json"
SETS = ("realval", "openrr_dev")
SEV_FIELDS = ("set", "subset", "image_id", "estimator", "reference", "PLCC", "SROCC", "RMSE", "AUROC_high", "IoU_low",
              "IoU_med", "IoU_high", "mIoU", "FP_clean", "recall_high", "bias", "est_mean", "ref_mean", "n_high",
              "n_high_hit", "n_clean", "n_clean_fp", "n_pixels")
REST_FIELDS = ("set", "subset", "image_id", "method", "PSNR", "SSIM", "PSNR_masked", "SSIM_masked", "SI", "NCC", "LMSE",
               "PSNR_outside", "SSIM_outside", "PSNR_tgt_in", "PSNR_tgt_out", "H", "W", "mask_fraction",
               "tgt_fraction", "runtime_s")
INFO_FIELDS = ("set", "subset", "image_id", "H", "W", "valid_fraction", "box_fraction", "real_target_mean",
               "real_target_high", "pair_target_mean", "pair_target_high", "reflection_mask_fraction",
               "registration_accepted", "gain_r", "gain_g", "gain_b")


def task(args) -> Dict[str, Any]:
    set_name, entry, op, names, do_rest = args
    from rsgar import real_data as RD
    from rsgar.evaluation import metrics as M
    from rsgar.severity_target import pair_severity_target
    model, cfg = ELS._STATE["model"], ELS._STATE["cfg"]
    rec = RD.load_pair(entry, TR.MAX_SIDE)
    img, t = rec.mixture, rec.transmission
    with np.load(TR.REAL_CACHE / f"{TR._cache_key(entry)}.npz") as z:
        ref = z["target"].astype(np.float32) / 65535.0
        valid = z["valid"].astype(bool)
        cached_mix = z["mixture"]
    if ref.shape != img.shape[:2] or not np.array_equal(cached_mix, np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)):
        raise RuntimeError(f"cache does not match {entry.subset}/{entry.name}")
    pair = pair_severity_target(img, t)
    box = TR.valid_box(valid)
    ident = {"set": set_name, "subset": entry.subset, "image_id": entry.name}
    sev = model.estimate_severity(img)
    maps = {"classical": sev.S}
    for n in names:
        maps[n], _ = ELS._predict(n, img)
    srows = []
    for en, e in maps.items():
        for rn, r in (("real", ref), ("pair", pair)):
            srows.append({**ident, "estimator": en, "reference": rn, **ELS.severity_row(e[box], r[box], r[box])})
    for rn, r in (("pair_target_vs_real", pair),):
        srows.append({**ident, "estimator": "pair_target", "reference": "real", **ELS.severity_row(r[box], ref[box],
                                                                                                   ref[box])})
    mask = M.reflection_mask(img, t)
    info = {**ident, "H": img.shape[0], "W": img.shape[1], "valid_fraction": float(valid.mean()),
            "box_fraction": float(valid[box].size / valid.size), "real_target_mean": float(ref.mean()),
            "real_target_high": float((ref >= 0.6).mean()), "pair_target_mean": float(pair.mean()),
            "pair_target_high": float((pair >= 0.6).mean()), "reflection_mask_fraction": float(mask.mean())}
    rrows = []
    if do_rest:
        tin = ref >= 0.25
        over = ELS.op_override(op)
        floor_c = float(cfg["restoration"].get("severity_floor", 0.0))

        def run(fn):
            t1 = time.perf_counter()
            o = fn()
            return np.clip(np.asarray(o.restored, np.float32), 0, 1), time.perf_counter() - t1
        arms = {"input": (img, 0.0)}
        arms["rsgar_classical"] = run(lambda: model.restore(img, severity=sev))
        arms["rsgar_classical_at_learned_op"] = run(lambda: model.restore(
            img, severity=sev, severity_override=ELS._floor(sev.S, op["severity_floor"]), rcfg_override=over))
        for n in names:
            arms[f"rsgar_{n}"] = run(lambda n=n: model.restore(
                img, severity=sev, severity_override=ELS._floor(maps[n], op["severity_floor"]), rcfg_override=over))
        arms["rsgar_oracle_pair"] = run(lambda: model.restore(img, severity=sev, severity_override=pair))
        arms["rsgar_oracle_real"] = run(lambda: model.restore(img, severity=sev, severity_override=ref))
        for an, (o, dt) in arms.items():
            rrows.append({**ident, "method": an, **ELS.score_restoration(o, t, img),
                          "PSNR_tgt_in": M.psnr(o, t, tin) if tin.sum() >= 16 else float("nan"),
                          "PSNR_tgt_out": M.psnr(o, t, ~tin) if (~tin).sum() >= 16 else float("nan"),
                          "H": img.shape[0], "W": img.shape[1], "mask_fraction": float(mask.mean()),
                          "tgt_fraction": float(tin.mean()), "runtime_s": round(dt, 3)})
        _ = floor_c
    return {"severity": srows, "restoration": rrows, "info": info}


def entries_for(set_name: str, split: Mapping, limit: int):
    if set_name == "realval":
        keys = set(split["val"])
        es = [e for e in TR.real_entries(TR.TRAIN_FOLDERS) if TR._cache_key(e) in keys]
    else:
        es = TR.real_entries((TR.DEV_FOLDER,))
    return es[:limit] if limit else es


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------
def _mean(v):
    v = np.asarray([float(x) for x in v if x is not None and x != "" and math.isfinite(float(x))], np.float64)
    return (float(v.mean()) if v.size else float("nan")), int(v.size)


def read_rows(path: Path) -> List[Dict[str, Any]]:
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                if k in ("set", "subset", "image_id", "estimator", "reference", "method"):
                    row[k] = v
                else:
                    try:
                        row[k] = float(v) if v != "" else float("nan")
                    except ValueError:
                        row[k] = v
            out.append(row)
    return out


def summarise(out: Path, names: Sequence[str], record: Mapping) -> Dict[str, Any]:
    sev = read_rows(out / "severity_per_image.csv")
    rest = read_rows(out / "restoration_per_image.csv") if (out / "restoration_per_image.csv").exists() else []
    S: Dict[str, Any] = {"record": dict(record), "severity": {}, "restoration": {}}
    ests = ["classical"] + list(names) + ["pair_target"]
    for s in SETS:
        for ref in ("real", "pair"):
            for e in ests:
                rr = [r for r in sev if r["set"] == s and r["reference"] == ref and r["estimator"] == e]
                if not rr:
                    continue
                d = {}
                for k in ("PLCC", "SROCC", "AUROC_high", "RMSE", "FP_clean", "recall_high", "bias", "est_mean",
                          "ref_mean", "mIoU"):
                    d[k], d[f"n_{k}"] = _mean(r[k] for r in rr)
                nh = sum(r["n_high"] for r in rr)
                d["recall_high_pooled"] = sum(r["n_high_hit"] for r in rr) / nh if nh else float("nan")
                nc = sum(r["n_clean"] for r in rr)
                d["FP_clean_pooled"] = sum(r["n_clean_fp"] for r in rr) / nc if nc else float("nan")
                d["n_images"] = len(rr)
                S["severity"][f"{s}|{ref}|{e}"] = d
    if rest:
        arms = sorted({r["method"] for r in rest}, key=lambda a: (a != "input", a))
        for s in SETS:
            inp = {r["image_id"]: r for r in rest if r["set"] == s and r["method"] == "input"}
            for a in arms:
                rr = [r for r in rest if r["set"] == s and r["method"] == a]
                if not rr:
                    continue
                d = {"n_images": len(rr)}
                for k in ("PSNR", "PSNR_masked", "PSNR_outside", "PSNR_tgt_in", "PSNR_tgt_out", "SSIM"):
                    d[k], _ = _mean(r[k] for r in rr)
                    diffs = [r[k] - inp[r["image_id"]][k] for r in rr if r["image_id"] in inp]
                    d[f"{k}_minus_input"], _ = _mean(diffs)
                dp = np.asarray([r["PSNR"] - inp[r["image_id"]]["PSNR"] for r in rr if r["image_id"] in inp])
                d["share_worse_1dB"] = float((dp < -1.0).mean()) if dp.size else float("nan")
                d["share_better_0p5dB"] = float((dp > 0.5).mean()) if dp.size else float("nan")
                d["share_within_0p05dB"] = float((np.abs(dp) <= 0.05).mean()) if dp.size else float("nan")
                d["worst_PSNR_minus_input"] = float(dp.min()) if dp.size else float("nan")
                if a != "input" and dp.size >= 4:
                    from rsgar.evaluation.statistical_tests import paired_comparison
                    va = [r["PSNR"] for r in rr if r["image_id"] in inp]
                    vb = [inp[r["image_id"]]["PSNR"] for r in rr if r["image_id"] in inp]
                    pc = paired_comparison(va, vb, higher_is_better=True)
                    d["paired_vs_input"] = {k: pc.get(k) for k in ("mean_diff", "ci95_lo", "ci95_hi", "p_wilcoxon", "win_rate",
                                                                    "p_value", "n") if k in pc}
                S["restoration"][f"{s}|{a}"] = d
    ELS.write_json(out / "eval_summary.json", S)
    return S


def f3(v, d=3):
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}"


def markdown(S: Mapping, names: Sequence[str]) -> str:
    rec = S["record"]
    L = ["# Severity maps on real non-test pairs", "",
         f"Created {rec.get('created')}. Sets: held-out real fold (`realval`, {rec.get('n_images', {}).get('realval')} "
         f"pairs of Nature-train / Zhang-train) and `openrr_dev` ({rec.get('n_images', {}).get('openrr_dev')} pairs, "
         "OpenRR-5k val_0001..0100). No test set (SIR2, Real20, Nature-test, OpenRR 101-300, synthetic test) was read. "
         "Images at 512 px (longer side).", "",
         "## Map quality against the real-pair target", "",
         "Per-image means on the registration's fully valid interior box; recall and FP pooled over pixels. "
         "`pair_target` is the old reference `pair_severity_target(I, T)` scored against the new one.", ""]
    ests = ["classical"] + list(names) + ["pair_target"]
    for ref in ("real", "pair"):
        if ref == "pair":
            L += ["", "### Same maps against the old pair target (for comparison)", ""]
        L += ["| Set | Map | PLCC | SROCC | AUROC-high | RMSE | bias | recall-high (pooled) | FP_clean (pooled) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for s in SETS:
            for e in ests:
                d = S["severity"].get(f"{s}|{ref}|{e}")
                if not d:
                    continue
                L.append(f"| {s} | {e} | {f3(d['PLCC'])} | {f3(d['SROCC'])} | {f3(d['AUROC_high'])} (n={d['n_AUROC_high']}) | "
                         f"{f3(d['RMSE'])} | {f3(d['bias'], 3)} | {f3(d['recall_high_pooled'])} | "
                         f"{f3(d['FP_clean_pooled'])} |")
    if S.get("restoration"):
        L += ["", "## Restoration (RSGAR, learned maps at the existing learned operating point)", "",
              f"Operating point of the learned maps: {rec.get('operating_point')}. Classical arm at the base config's "
              "own operating point; `rsgar_classical_at_learned_op` is the classical map at the learned point. "
              "Oracle arms use the clean image (upper bounds). Masks: `masked` / `outside` = `|I - T| > 5/255`; "
              "`tgt_in` / `tgt_out` = real target >= 0.25.", ""]
        L += ["| Set | Arm | n | PSNR | minus input | PSNR masked | minus input | PSNR outside | minus input | "
              "PSNR tgt_in | minus input | PSNR tgt_out | minus input | worse > 1 dB | better > 0.5 dB | within 0.05 dB | worst |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for key, d in S["restoration"].items():
            s, a = key.split("|")
            L.append(f"| {s} | {a} | {d['n_images']} | {f3(d['PSNR'], 2)} | {f3(d['PSNR_minus_input'], 2)} | "
                     f"{f3(d['PSNR_masked'], 2)} | {f3(d['PSNR_masked_minus_input'], 2)} | {f3(d['PSNR_outside'], 2)} | "
                     f"{f3(d['PSNR_outside_minus_input'], 2)} | {f3(d['PSNR_tgt_in'], 2)} | "
                     f"{f3(d['PSNR_tgt_in_minus_input'], 2)} | {f3(d['PSNR_tgt_out'], 2)} | "
                     f"{f3(d['PSNR_tgt_out_minus_input'], 2)} | {f3(d['share_worse_1dB'], 2)} | "
                     f"{f3(d['share_better_0p5dB'], 2)} | {f3(d['share_within_0p05dB'], 2)} | "
                     f"{f3(d['worst_PSNR_minus_input'], 2)} |")
        L += ["", "Paired PSNR difference to the input (bootstrap CI and Wilcoxon p of `rsgar.evaluation."
                  "statistical_tests.paired_comparison`):", "",
              "| Set | Arm | mean diff (dB) | 95 % CI | p |", "|---|---|---:|---|---:|"]
        for key, d in S["restoration"].items():
            pc = d.get("paired_vs_input")
            if not pc:
                continue
            s, a = key.split("|")
            p = pc.get("p_wilcoxon", pc.get("p_value"))
            L.append(f"| {s} | {a} | {f3(pc.get('mean_diff'), 2)} | [{f3(pc.get('ci95_lo'), 2)}, {f3(pc.get('ci95_hi'), 2)}] | "
                     f"{f3(p, 4)} |")
    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--models", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    ap.add_argument("--restoration-sets", nargs="*", choices=SETS, default=list(SETS))
    ap.add_argument("--config", default=str(ELS.DEFAULT_CONFIG))
    ap.add_argument("--operating-point", default=str(OP_PATH))
    ap.add_argument("--split", default=str(SPLIT_PATH))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = {}
    for spec in a.models:
        n, p = spec.split("=", 1)
        models[n] = str((ROOT / p).resolve() if not Path(p).is_absolute() else Path(p))
    names = list(models)
    with open(a.split) as f:
        split = json.load(f)
    op = ELS.load_operating_point(Path(a.operating_point))
    cfg = load_config(a.config)
    t0 = time.perf_counter()
    record = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv[1:],
              "models": {n: {"path": ELS._rel(p), "sha256": ELS.sha256_file(p)} for n, p in models.items()},
              "config": ELS._rel(a.config), "operating_point": op, "split": ELS._rel(a.split),
              "max_side": TR.MAX_SIDE, "n_images": {}}
    if not a.summary_only:
        TR.build_target_cache(TR.TRAIN_FOLDERS + (TR.DEV_FOLDER,))
        ELS.wait_for_memory("real-severity evaluation")
        cal_json, prov = ELS.snapshot_calibration()
        tasks = []
        for s in a.sets:
            es = entries_for(s, split, a.limit)
            record["n_images"][s] = len(es)
            tasks += [(s, e, op, names, s in a.restoration_sets) for e in es]
        sev_sink = ELS.CsvSink(out / "severity_per_image.csv", SEV_FIELDS)
        rest_sink = ELS.CsvSink(out / "restoration_per_image.csv", REST_FIELDS)
        info_sink = ELS.CsvSink(out / "pairs_per_image.csv", INFO_FIELDS)
        n = 0
        with ProcessPoolExecutor(max_workers=max(1, min(int(a.workers), 4)), initializer=ELS._init_worker,
                                 initargs=(cfg, str(cal_json), models)) as pool:
            for res in pool.map(task, tasks, chunksize=1):
                sev_sink.write(res["severity"])
                rest_sink.write(res["restoration"])
                info_sink.write([res["info"]])
                n += 1
                if n % 10 == 0 or n == len(tasks):
                    el = time.perf_counter() - t0
                    print(f"[eval] {n}/{len(tasks)} {el:.0f} s, ~{el / n * (len(tasks) - n):.0f} s left", flush=True)
        sev_sink.close()
        rest_sink.close()
        info_sink.close()
        record["calibration"] = ELS.finish_provenance(prov)
        record["elapsed_s"] = time.perf_counter() - t0
        ELS.write_json(out / "eval_record.json", record)
    else:
        with open(out / "eval_record.json") as f:
            record = json.load(f)
    S = summarise(out, names, record)
    (out / "eval_summary.md").write_text(markdown(S, names))
    print((out / "eval_summary.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
