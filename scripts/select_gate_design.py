#!/usr/bin/env python
"""Choose the design of a gate on one development split by simulating the whole procedure inside it.

For every candidate replication folder (``--folders``: the output to gate) and second-opinion network
(``--deep-methods``; '' = none), repeated over ``--repeats`` random source partitions: the sources are split in
three equal parts; the harm scorer (``rsgar.safety_gate.HarmScorer``, logistic) is fitted on one, τ is calibrated
by source-level CRC (``crc_gate_clustered``, ``--alpha``) on the second, and the gated output is scored on the
third.  Reported per candidate: mean coverage, restored-and-harmful rate (target ≤ alpha), mean gated ΔPSNR on
positives and on all images, and AUGRC.  Selection data only (dev1); nothing here is used as a test.

With ``--gate`` the scorer of that frozen gate file is used (nothing is fitted) and the sources are split in two
halves (τ on one, scoring on the other); with ``--real-root`` the folders are real-pair folders (e.g.
``openrr_dev__zhu2024_raw_oof``) whose mixtures are read from that root.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("fit_safety_gate", ROOT / "scripts" / "fit_safety_gate.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)
from rsgar import safety_gate as SG  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--folders", nargs="+", required=True, help="replication folders under results/replication")
    ap.add_argument("--method", default="Fused")
    ap.add_argument("--deep-methods", nargs="+", default=[""])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--gate", default=None, help="frozen gate file: use its scorer, fit nothing")
    ap.add_argument("--real-root", default=None)
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rep, syn = ROOT / "results" / "replication", ROOT / "data" / "synthetic"
    res = {}
    for folder in args.folders:
        method = "RSGAR" if "__" not in folder else args.method
        table = G.harm_table(G.read_rows(rep / folder), method, 1.0)
        imgs = [t["image"] for t in table]
        d_eff = np.array([t["d_eff"] for t in table])
        harm = np.array([t["harm"] for t in table])
        dps = np.array([t["dPSNR"] for t in table])
        neg = np.array([t["negative"] for t in table], bool)
        src = np.array([t["source"] for t in table])
        for dm in args.deep_methods:
            feats = G.features_for(syn / G.data_name(folder), rep / folder, imgs,
                                   G.deep_folder(ROOT / "data" / "deep_outputs", syn / G.data_name(folder), dm),
                                   args.real_root, args.max_side)
            frozen = None
            if args.gate:
                import joblib
                frozen = joblib.load(args.gate)["scorer"]
            us = np.unique(src)
            stats = []
            for r in range(args.repeats):
                rng = np.random.default_rng(r)
                perm = rng.permutation(us)
                if frozen is None:
                    parts = np.array_split(perm, 3)
                    m = [np.isin(src, p) for p in parts]
                    sc = SG.HarmScorer(method="logistic", delta_db=1.0, random_state=0)
                    sc.fit([feats[i] for i in np.where(m[0])[0]], d_eff[m[0]])
                    s_all = sc.score(feats)
                else:
                    parts = np.array_split(perm, 2)
                    m = [None] + [np.isin(src, p) for p in parts]
                    s_all = frozen.score(feats)
                tau = SG.crc_gate_clustered(s_all[m[1]], harm[m[1]], src[m[1]], args.alpha)
                t = m[2]
                rest = s_all[t] < tau
                stats.append({"coverage": rest.mean(), "harm_restored": float(np.mean(rest & harm[t])),
                              "harm_ungated": float(harm[t].mean()),
                              "gain_pos": float(np.mean(np.where(rest, dps[t], 0)[~neg[t]])),
                              "gain_pos_ungated": float(np.mean(dps[t][~neg[t]])),
                              "gain_all": float(np.mean(np.where(rest, dps[t], 0)[np.isfinite(dps[t])])),
                              "augrc": float(SG.augrc(s_all[t], harm[t]))})
            key = f"{folder} | second opinion: {dm or 'none'}"
            res[key] = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
            res[key]["harm_restored_q90"] = float(np.quantile([s["harm_restored"] for s in stats], 0.9))
            print(key, json.dumps({k: round(v, 4) for k, v in res[key].items()}), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"argv": sys.argv[1:], "gate": args.gate, "alpha": args.alpha, "repeats": args.repeats, "results": res},
              open(args.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
