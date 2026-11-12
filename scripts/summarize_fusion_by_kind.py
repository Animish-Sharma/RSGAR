#!/usr/bin/env python
"""Per image kind summary of deep-fusion runs (composites / all images / identity / hard negatives): mean PSNR,
source-level mean differences to the constant blend and the raw network, harm rate (1 dB / 42 dB rule).

    python -I scripts/summarize_fusion_by_kind.py results/deep_fusion/<run>/per_image.csv ...
"""
import csv, sys, math, numpy as np, collections
from scipy import stats
def harm(mi, mo, d=1.0, e=42.0): return mo > 10**(d/10)*mi + 10**(-e/10)
for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(path)))
    by = {(r["image_id"], r["variant"]): r for r in rows}
    imgs = sorted({r["image_id"] for r in rows}); kind = {r["image_id"]: r["kind"] for r in rows}; grp = {r["image_id"]: r["group"] for r in rows}
    variants = [v for v in dict.fromkeys(r["variant"] for r in rows) if not v.startswith("oracle")]
    print("\n##", path.split("/")[-2])
    print(f"{'variant':18s} {'compPSNR':>8s} {'d_const':>7s} {'d_raw':>7s} | {'allPSNR':>7s} {'d_const':>7s} {'d_raw':>7s} | {'harm%':>6s} {'idPSNR':>7s} {'negPSNR':>7s}")
    def mse(i, v): r = by[(i, v)]; return float(r["SSE"]) / float(r["n_values"])
    def ps(i, v): return float(by[(i, v)]["PSNR"])
    def smean(vals, ims):
        g = collections.defaultdict(list)
        for v, i in zip(vals, ims): g[grp[i]].append(v)
        m = np.array([np.mean(x) for x in g.values()]); return m.mean(), m.std(ddof=1) / math.sqrt(len(m))
    comp = [i for i in imgs if kind[i] == "reflection"]; idn = [i for i in imgs if kind[i] == "identity"]; neg = [i for i in imgs if kind[i] == "negative"]
    for v in variants:
        c = np.mean([ps(i, v) for i in comp])
        dc, sec = smean([ps(i, v) - ps(i, "const") for i in comp], comp)
        dr, ser = smean([ps(i, v) - ps(i, "raw") for i in comp], comp)
        a = np.mean([min(ps(i, v), 100) for i in imgs])
        dca, _ = smean([ps(i, v) - ps(i, "const") for i in imgs], imgs) if v != "input" else (float("nan"), 0)
        dra, _ = smean([ps(i, v) - ps(i, "raw") for i in imgs], imgs) if v != "input" else (float("nan"), 0)
        h = np.mean([harm(mse(i, "input"), mse(i, v)) for i in imgs]) * 100
        print(f"{v:18s} {c:8.2f} {dc:+7.2f} {dr:+7.2f} | {a:7.2f} {dca:+7.2f} {dra:+7.2f} | {h:6.1f} {np.mean([min(ps(i,v),100) for i in idn]):7.2f} {np.mean([ps(i,v) for i in neg]):7.2f}")
