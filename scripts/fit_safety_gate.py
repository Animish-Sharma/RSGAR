#!/usr/bin/env python
"""Fit, calibrate and apply RSGAR's per-image safety gate (conformal risk control with the input as fallback).

The gate returns RSGAR's output when a harm score is below a threshold τ and the unchanged input otherwise.
Because the input never harms, the loss "restored and harmful" is monotone in τ and conformal risk control
(``rsgar.safety_gate``) bounds its expected value: P(restored and harmful) ≤ α for a new source photograph
exchangeable with the calibration sources (source-level version, ``crc_gate_clustered``).

Harm (one definition for every image, contaminated or reflection-free):
    MSE(out, T) > 10^(δ/10) · MSE(I, T) + ε²,   ε = 10^(−ε_dB/20)
i.e. the output is more than δ dB worse than the input, and for an image that needs no change (MSE(I, T) = 0)
it changed by more than the "unchanged" threshold ε_dB (42 dB, the clean-image criterion of the project).

Modes
-----
``fit``    harm scorer on ``--fit`` (dev1; scorer type chosen there by source-grouped cross-validation), τ on
           ``--cal`` (dev2), validity check by repeated resplitting of ``--cal``; writes the frozen gate
           (``--gate-out``, joblib) and a summary.  Never reads a test split.
``apply``  applies a frozen gate to one replication folder (written by ``scripts/run_replication.py run``) and
           writes the per-image gated rows; nothing is fitted.
``recalibrate``  keeps the frozen harm scorer of ``--gate`` and recomputes only τ by conformal risk control on the
           calibration folder ``--cal`` (e.g. the real pairs of ``openrr_gatecal``), writing a new gate file
           (``--gate-out``).  The guarantee then holds for photographs exchangeable with that calibration set.

``--method`` selects the gated output (default ``RSGAR``; ``Fused`` for a folder written by
``scripts/fused_to_replication.py``).  With ``--real-root`` the split names are real-pair folders under that root
(``rsgar.real_data`` layout, downscaled to ``--max-side`` exactly like the runs that produced the outputs).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsgar import safety_gate as SG  # noqa: E402
from rsgar.physics_synthesis import SyntheticReflectionDataset  # noqa: E402

INPUT, RSGAR = "Input", "RSGAR"
EPS_DB = 42.0


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_rows(rep_dir: Path):
    with open(rep_dir / "per_image.csv") as f:
        return list(csv.DictReader(f))


def harm_table(rows, method: str, delta_db: float, eps_db: float = EPS_DB):
    """Per image: source, negative flag, MSEs, the harm label and the effective ΔPSNR (harm ⇔ d_eff < −δ)."""
    by = {}
    for r in rows:
        by.setdefault(r["image"], {})[r["method"]] = r
    eps2 = 10.0 ** (-eps_db / 10.0)
    out = []
    for img, d in by.items():
        mi = float(d[INPUT]["RMSE"]) ** 2
        mo = float(d[method]["RMSE"]) ** 2
        harm = mo > 10.0 ** (delta_db / 10.0) * mi + eps2
        d_eff = 10.0 * np.log10((mi + eps2 * 10.0 ** (-delta_db / 10.0)) / max(mo, 1e-20))
        out.append({"image": img, "source": d[INPUT]["source"], "negative": int(float(d[INPUT]["negative"])),
                    "mse_in": mi, "mse_out": mo, "harm": bool(harm), "d_eff": float(d_eff),
                    "dPSNR": float(d[method]["PSNR"]) - float(d[INPUT]["PSNR"])})
    return out


def read_png16(p: Path) -> np.ndarray:
    import cv2
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(p)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    return img / (65535.0 if img.max() > 255.5 else 255.0)


def data_name(name: str) -> str:
    """Data split of a replication folder: ``dev1__zhu2024_iso`` (outputs of a deep pipeline) reads ``dev1``."""
    return str(name).split("__")[0]


def mixture_loader(split_dir: Path, real_root=None, max_side: int = 512):
    """``image id -> mixture`` for a synthetic split, or for the real-pair folder ``split_dir.name`` of ``real_root``."""
    if real_root:
        from rsgar import real_data as RD
        entries = {e.name: e for e in RD.list_pairs(real_root, [Path(split_dir).name])}
        return lambda img: RD.load_pair(entries[img], max_side or None).mixture
    ds = SyntheticReflectionDataset(split_dir)
    pos = {i: k for k, i in enumerate(ds.ids)}
    return lambda img: ds[pos[img]]["mixture"]


def features_for(split_dir: Path, rep_dir: Path, images, deep_dir: Path = None, real_root=None, max_side=512):
    load = mixture_loader(split_dir, real_root, max_side)
    feats = []
    for img in images:
        x = load(img)
        out = read_png16(rep_dir / "outputs" / "rsgar" / f"{img}.png")
        smap = np.load(rep_dir / "maps" / f"{img}.npy").astype(np.float32)
        deep = read_png16(deep_dir / f"{img}.png") if deep_dir is not None else None
        feats.append(SG.harm_features(x, out, smap, deep_out=deep))
    return feats


def deep_folder(deep_root, split_dir: Path, method):
    if not method:
        return None
    name = Path(split_dir).name
    for sub in (f"synthetic_{name}", name):
        d = Path(deep_root) / name / "outputs" / method / sub
        if d.is_dir():
            return d
    raise FileNotFoundError(f"no {method} outputs for {name} under {deep_root}")


def choose_scorer(feats, d_eff, groups, delta_db, seed=0):
    from sklearn.model_selection import GroupKFold
    harm = np.asarray(d_eff) < -delta_db
    res = {}
    for method in ("logistic", "quantile"):
        oof = np.zeros(len(d_eff))
        for tr, te in GroupKFold(n_splits=5).split(np.zeros(len(d_eff)), groups=groups):
            sc = SG.HarmScorer(method=method, delta_db=delta_db, random_state=seed)
            sc.fit([feats[i] for i in tr], np.asarray(d_eff)[tr])
            oof[te] = sc.score([feats[i] for i in te])
        from sklearn.metrics import roc_auc_score
        res[method] = {"augrc": float(SG.augrc(oof, harm)),
                       "auroc": float(roc_auc_score(harm, oof)) if 0 < harm.sum() < len(harm) else float("nan")}
    best = min(res, key=lambda m: res[m]["augrc"])
    return best, res


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summarise(table, restored):
    harm = np.array([t["harm"] for t in table])
    neg = np.array([t["negative"] for t in table], bool)
    restored = np.asarray(restored, bool)
    n = len(table)
    e = int(np.sum(harm & restored))
    return {"n": n, "coverage": float(restored.mean()), "harmful_restored": e,
            "harm_rate_gated": e / n, "harm_rate_gated_cp95": float(SG.clopper_pearson_upper(e, n)),
            "harm_rate_ungated": float(harm.mean()),
            "harm_rate_ungated_cp95": float(SG.clopper_pearson_upper(int(harm.sum()), n)),
            "coverage_positives": float(restored[~neg].mean()) if (~neg).any() else float("nan"),
            "coverage_negatives": float(restored[neg].mean()) if neg.any() else float("nan")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("mode", choices=("fit", "apply", "recalibrate"))
    ap.add_argument("--method", default=RSGAR, help="gated output: method name in per_image.csv")
    ap.add_argument("--real-root", default=None, help="split names are real-pair folders under this root")
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--tag", default="", help="suffix of the output file names")
    ap.add_argument("--fit", default="dev1", help="split name used to fit the harm scorer")
    ap.add_argument("--cal", default="dev2", help="split name used to calibrate τ")
    ap.add_argument("--split", help="apply: split name (data/synthetic/<split>, results/replication/<split>)")
    ap.add_argument("--rep-root", default=str(ROOT / "results" / "replication"))
    ap.add_argument("--syn-root", default=str(ROOT / "data" / "synthetic"))
    ap.add_argument("--deep-root", default=str(ROOT / "data" / "deep_outputs"))
    ap.add_argument("--deep-method", default="", help="network whose output feeds disagreement features ('' = none)")
    ap.add_argument("--alpha", type=float, default=0.025)
    ap.add_argument("--delta-db", type=float, default=1.0)
    ap.add_argument("--gate-out", default=str(ROOT / "models" / "safety_gate_rsgar_v1.joblib"))
    ap.add_argument("--gate", help="apply: frozen gate file")
    ap.add_argument("--out", default=str(ROOT / "results" / "safety_gate"))
    ap.add_argument("--n-splits", type=int, default=1000)
    args = ap.parse_args(argv)
    import joblib
    rep, syn, out = Path(args.rep_root), Path(args.syn_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.mode == "fit":
        tables, feats = {}, {}
        for name in (args.fit, args.cal):
            tables[name] = harm_table(read_rows(rep / name), args.method, args.delta_db)
            feats[name] = features_for(syn / data_name(name), rep / name, [t["image"] for t in tables[name]],
                                       deep_folder(args.deep_root, syn / data_name(name), args.deep_method),
                                       args.real_root, args.max_side)
        tf, tc = tables[args.fit], tables[args.cal]
        g_fit = np.array([t["source"] for t in tf])
        method, cv = choose_scorer(feats[args.fit], [t["d_eff"] for t in tf], g_fit, args.delta_db)
        scorer = SG.HarmScorer(method=method, delta_db=args.delta_db, random_state=0)
        scorer.fit(feats[args.fit], np.array([t["d_eff"] for t in tf]))
        sc_cal = scorer.score(feats[args.cal])
        harm_cal = np.array([t["harm"] for t in tc])
        g_cal = np.array([t["source"] for t in tc])
        det = SG.crc_gate_clustered(sc_cal, harm_cal, g_cal, args.alpha, return_details=True)
        tau = float(det.lam)
        tau_img = SG.crc_gate(sc_cal, harm_cal, args.alpha)
        valid = SG.resplit_validity(sc_cal, harm_cal, g_cal, alpha=args.alpha, n_splits=args.n_splits,
                                    method="crc_clustered", seed=0)
        restored = sc_cal < tau
        gate = {"version": 1, "method": args.method, "scorer": scorer, "tau": float(tau),
                "tau_image_level": float(tau_img),
                "alpha": args.alpha, "delta_db": args.delta_db, "eps_db": EPS_DB, "deep_method": args.deep_method,
                "feature_keys": list(feats[args.fit][0].keys()), "fit_split": args.fit, "cal_split": args.cal,
                "guarantee": "P(restored and harmful) <= alpha for a new source exchangeable with the calibration "
                             "sources (source-level conformal risk control; loss = per-source fraction of images "
                             "restored and harmful); harm: MSE(out,T) > 10^(delta/10) MSE(I,T) + 10^(-eps_db/10)"}
        Path(args.gate_out).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(gate, args.gate_out)
        rc_cal = SG.risk_coverage_curve(sc_cal, harm_cal)
        summary = {"scorer_selection_cv_on_fit_split": cv, "scorer": method, "tau": float(tau),
                   "tau_image_level": float(tau_img), "crc_details": det.as_dict() if hasattr(det, "as_dict") else str(det),
                   "cal_split_in_sample": summarise(tc, restored), "fit_split_ungated": summarise(tf, np.ones(len(tf))),
                   "resplit_validity_on_cal": {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                                               for k, v in valid.items()},
                   "augrc_cal": float(SG.augrc(sc_cal, harm_cal)), "alpha": args.alpha, "delta_db": args.delta_db,
                   "gate_file": args.gate_out, "gate_sha256": sha256_file(Path(args.gate_out)),
                   "elapsed_s": round(time.time() - t0, 1)}
        with open(out / f"gate_fit_summary{args.tag}.json", "w") as f:
            json.dump(summary, f, indent=1, default=float)
        write_csv(out / f"gate_scores_{args.cal}{args.tag}.csv",
                  [{**t, "score": float(s), "restored": int(r)} for t, s, r in zip(tc, sc_cal, restored)])
        np.savez(out / f"risk_coverage_{args.cal}{args.tag}.npz", **{k: np.asarray(v) for k, v in rc_cal.items()})
        print(json.dumps({k: summary[k] for k in ("scorer", "tau", "cal_split_in_sample")}, indent=1, default=float))
    elif args.mode == "recalibrate":
        gate = joblib.load(args.gate)
        method = gate.get("method", RSGAR)
        table = harm_table(read_rows(rep / args.cal), method, gate["delta_db"], gate["eps_db"])
        f = features_for(syn / data_name(args.cal), rep / args.cal, [t["image"] for t in table],
                         deep_folder(args.deep_root, syn / data_name(args.cal), gate["deep_method"]), args.real_root,
                         args.max_side)
        sc = gate["scorer"].score(f)
        harm = np.array([t["harm"] for t in table])
        groups = np.array([t["source"] for t in table])
        det = SG.crc_gate_clustered(sc, harm, groups, args.alpha, return_details=True)
        valid = SG.resplit_validity(sc, harm, groups, alpha=args.alpha, n_splits=args.n_splits,
                                    method="crc_clustered", seed=0)
        new = dict(gate)
        new.update({"tau": float(det.lam), "tau_image_level": float(SG.crc_gate(sc, harm, args.alpha)),
                    "alpha": args.alpha, "cal_split": args.cal, "real_root": args.real_root,
                    "recalibrated_from": args.gate, "recalibrated_from_sha256": sha256_file(Path(args.gate)),
                    "guarantee": gate["guarantee"].replace("calibration sources", f"calibration sources of {args.cal}")})
        Path(args.gate_out).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(new, args.gate_out)
        restored = sc < new["tau"]
        summ = {"tau": new["tau"], "tau_image_level": new["tau_image_level"], "alpha": args.alpha,
                "n_sources": int(len(set(groups.tolist()))),
                "crc_details": det.as_dict() if hasattr(det, "as_dict") else str(det),
                "cal_split_in_sample": summarise(table, restored), "augrc_cal": float(SG.augrc(sc, harm)),
                "resplit_validity_on_cal": {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                                            for k, v in valid.items()},
                "gate_file": args.gate_out, "gate_sha256": sha256_file(Path(args.gate_out)),
                "frozen_scorer_from": args.gate, "elapsed_s": round(time.time() - t0, 1)}
        with open(out / f"gate_recalibration_{args.cal}{args.tag}.json", "w") as fh:
            json.dump(summ, fh, indent=1, default=float)
        write_csv(out / f"gate_scores_{args.cal}{args.tag}.csv",
                  [{**t, "score": float(s), "restored": int(r)} for t, s, r in zip(table, sc, restored)])
        print(json.dumps({k: summ[k] for k in ("tau", "n_sources", "cal_split_in_sample")}, indent=1, default=float))
    else:
        gate = joblib.load(args.gate)
        method = gate.get("method", RSGAR)
        table = harm_table(read_rows(rep / args.split), method, gate["delta_db"], gate["eps_db"])
        f = features_for(syn / data_name(args.split), rep / args.split, [t["image"] for t in table],
                         deep_folder(args.deep_root, syn / data_name(args.split), gate["deep_method"]), args.real_root,
                         args.max_side)
        sc = gate["scorer"].score(f)
        restored = sc < gate["tau"]
        write_csv(out / f"gate_applied_{args.split}{args.tag}.csv",
                  [{**t, "score": float(s), "restored": int(r)} for t, s, r in zip(table, sc, restored)])
        summ = summarise(table, restored)
        summ.update({"gate": args.gate, "gate_sha256": sha256_file(Path(args.gate)), "split": args.split,
                     "method": method})
        with open(out / f"gate_applied_{args.split}{args.tag}.json", "w") as fh:
            json.dump(summ, fh, indent=1, default=float)
        print(json.dumps(summ, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
