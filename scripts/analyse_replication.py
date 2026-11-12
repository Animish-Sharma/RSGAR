#!/usr/bin/env python
"""Confirmatory analysis of the replication study (``docs/PROTOCOL_V2.md``): every hypothesis, one run.

The hypotheses, their order, the populations, the units of analysis, the levels and the margins are fixed in
this file (``HYPOTHESES`` and the constants below); the protocol records this file's SHA-256.  The command line
only names the result files of the one run on the confirmatory data (a JSON spec, ``--spec``)::

    {"split": "confirm",
     "rep": "results/replication/confirm",                       # scripts/run_replication.py run
     "gate": "results/safety_gate/gate_applied_confirm.csv",     # scripts/fit_safety_gate.py apply (RSGAR)
     "fusion": "results/deep_fusion/<run>/per_image.csv",        # scripts/fit_deep_fusion.py apply
     "fusion_variant": "iso",
     "fused_gate": "results/safety_gate/gate_applied_confirm_fused.csv",
     "real": {"rep": ..., "gate": ..., "fusion": ..., "fusion_variant": ..., "fused_gate": ...}}

Families (fixed sequence inside a family: a hypothesis is tested only if every earlier one of its family was
rejected; each family at ``ALPHA_FAMILY`` = 0.05 / 5, Bonferroni over the five families, so the family-wise error
over all of them is at most 0.05):

* **P** guidance (synthetic confirm, composites only, unit = source photograph);
* **S** no harm of gated RSGAR (all confirm images, unit = source);
* **F** severity-guided fusion of a deep network (composites / all images, unit = source);
* **G** no harm of the gated deep pipeline (the gated network output; all confirm images, unit = source);
* **R** real photographs (``openrr_test``, unit = photograph).

Tests: superiority = one-sided t-test on the per-unit means of the paired differences (K − 1 df; in this balanced
design it equals the REML random-intercept model's test of the fixed effect); certificate = one-sided upper
confidence bound at level ``1 − ALPHA_FAMILY`` of the mean per-unit fraction of images that are restored and
harmful, compared with the margin.  Sensitivity analyses (not part of the decisions): exact / Monte-Carlo
sign-flip test, Wilcoxon signed-rank on the unit means, cluster bootstrap CI, image-level test, harm under
δ = 0 and 0.5 dB and ε = 35 dB, image-level Clopper–Pearson bounds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsgar import safety_gate as SG  # noqa: E402
from rsgar.evaluation import statistical_tests as ST  # noqa: E402

N_FAMILIES = 5
ALPHA_FAMILY = 0.05 / N_FAMILIES
DELTA_DB = 1.0            # harm: more than 1 dB worse than the input ...
EPS_DB = 42.0             # ... or, for an image that needs no change, changed by more than this
CERT_MARGIN_SYN = 0.075   # S1, G1: certified harm rate on the synthetic confirm split
CERT_MARGIN_REAL = 0.15   # R-family certificates (100 photographs; 99 % CP bound < 0.15 for at most 6 harmful)
SENS_HARM = ((0.0, EPS_DB), (0.5, EPS_DB), (DELTA_DB, 35.0))

INPUT, RSGAR = "Input", "RSGAR"
C25, C50, C75 = "Uniform RSGAR-ops S≡0.25", "Uniform RSGAR-ops S≡0.5", "Uniform RSGAR-ops S≡0.75"

# id, family, statement (the alternative), kind, source, population, quantity
HYPOTHESES = [
    ("P1", "P", "RSGAR > uniform S≡0.5, masked PSNR", "sup", "rep", "pos", ("PSNR_masked", RSGAR, C50)),
    ("P2", "P", "RSGAR > uniform S≡0.5, full-image PSNR", "sup", "rep", "pos", ("PSNR", RSGAR, C50)),
    ("P3", "P", "RSGAR > input, masked PSNR", "sup", "rep", "pos", ("PSNR_masked", RSGAR, INPUT)),
    ("P4", "P", "RSGAR > uniform S≡0.25 (constant chosen by the tuning rule), masked PSNR", "sup", "rep", "pos",
     ("PSNR_masked", RSGAR, C25)),
    ("P5", "P", "RSGAR > uniform S≡0.75, full-image PSNR", "sup", "rep", "pos", ("PSNR", RSGAR, C75)),
    ("S1", "S", f"harm rate of gated RSGAR < {CERT_MARGIN_SYN}", "cert", "gate", "all", CERT_MARGIN_SYN),
    ("S2", "S", "gated RSGAR > input, full-image PSNR", "sup", "gate", "pos", "gated_vs_input"),
    ("S3", "S", "harm rate gated RSGAR < ungated RSGAR", "sup", "gate", "all", "harm_reduction_vs_ungated"),
    ("S4", "S", "harm rate gated RSGAR < uniform S≡0.5", "sup", "gate", "all", "harm_reduction_vs_c50"),
    ("F1", "F", "guided fusion > constant-weight fusion, full-image PSNR (composites + hard negatives)", "sup",
     "fusion", "all",
     ("PSNR", "V", "const")),
    ("F2", "F", "harm rate guided fusion < raw network", "sup", "fusion", "all", "harm_reduction_vs_raw"),
    ("F3", "F", "guided fusion > raw network, PSNR outside the reflection mask (all images)", "sup", "fusion", "all",
     ("PSNR_outside", "V", "raw")),
    ("F4", "F", "guided fusion > raw network, full-image PSNR (all images)", "sup", "fusion", "all",
     ("PSNR", "V", "raw")),
    ("G1", "G", f"harm rate of the gated deep pipeline < {CERT_MARGIN_SYN}", "cert", "fused_gate", "all", CERT_MARGIN_SYN),
    ("G2", "G", "gated deep pipeline > input, full-image PSNR", "sup", "fused_gate", "pos", "gated_vs_input"),
    ("G3", "G", "gated deep pipeline > gated RSGAR, full-image PSNR", "sup", "fused_gate", "pos", "gated_vs_gated_rsgar"),
    ("R1", "R", "RSGAR > uniform S≡0.5, full-image PSNR (openrr_test)", "sup", "real.rep", "all",
     ("PSNR", RSGAR, C50)),
    ("R2", "R", f"harm rate of gated RSGAR < {CERT_MARGIN_REAL} (openrr_test)", "cert", "real.gate", "all",
     CERT_MARGIN_REAL),
    ("R3", "R", f"harm rate of the gated deep pipeline < {CERT_MARGIN_REAL} (openrr_test)", "cert", "real.fused_gate", "all",
     CERT_MARGIN_REAL),
    ("R4", "R", "harm rate guided fusion < raw network (openrr_test)", "sup", "real.fusion", "all",
     "harm_reduction_vs_raw"),
    ("R5", "R", "gated deep pipeline > input, full-image PSNR (openrr_test)", "sup", "real.fused_gate", "all",
     "gated_vs_input"),
]


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def fnum(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def harm_of(mse_in: float, mse_out: float, delta_db: float = DELTA_DB, eps_db: float = EPS_DB) -> bool:
    return mse_out > 10.0 ** (delta_db / 10.0) * mse_in + 10.0 ** (-eps_db / 10.0)


# ---------------------------------------------------------------------------------------------------- tests
def superiority(d, units, alpha=ALPHA_FAMILY):
    """One-sided t on per-unit means of ``d`` (alternative: mean > 0) plus sensitivity numbers."""
    d = np.asarray(d, np.float64)
    u = np.asarray([str(x) for x in units])
    ok = np.isfinite(d)
    d, u = d[ok], u[ok]
    _, m, _ = ST.cluster_means(d, u)
    k = len(m)
    out = {"n_images": int(len(d)), "n_units": int(k), "estimate": float(m.mean()) if k else float("nan")}
    if k < 2:
        out.update({"p": float("nan"), "reject": False})
        return out
    se = float(m.std(ddof=1) / math.sqrt(k))
    t = out["estimate"] / se if se > 0 else (math.inf if out["estimate"] > 0 else -math.inf)
    p = float(stats.t.sf(t, k - 1))
    lo = out["estimate"] - stats.t.ppf(1 - alpha, k - 1) * se
    ci2 = [out["estimate"] - stats.t.ppf(0.975, k - 1) * se, out["estimate"] + stats.t.ppf(0.975, k - 1) * se]
    sf = ST.cluster_sign_flip_test(d, u, n_monte_carlo=100_000, seed=0)
    cc = ST.cluster_comparison(d, u, n_boot=5000, seed=0)
    out.update({"se": se, "t": float(t), "df": k - 1, "p": p, "lower_bound": float(lo), "ci95": ci2,
                "reject": bool(p < alpha), "win_rate_units": cc["win_rate_cluster"],
                "sens_sign_flip_p_greater": sf.get("p_greater"), "sens_wilcoxon_p_greater": cc["p_cluster_greater"],
                "sens_cluster_bootstrap_ci95": cc["ci_cluster"],
                "sens_image_level_p": float(stats.ttest_1samp(d, 0.0, alternative="greater").pvalue)
                if len(d) > 1 else float("nan"),
                "image_mean": float(d.mean())})
    return out


def certificate(harm_restored, units, margin, alpha=ALPHA_FAMILY):
    """Upper (1 − alpha) bound of the mean per-unit fraction of restored-and-harmful images below ``margin``."""
    h = np.asarray(harm_restored, np.float64)
    u = np.asarray([str(x) for x in units])
    _, fr, _ = ST.cluster_means(h, u)
    k = len(fr)
    mean = float(fr.mean())
    if k >= 2 and len(set(u.tolist())) < len(u):
        up = mean + stats.t.ppf(1 - alpha, k - 1) * float(fr.std(ddof=1)) / math.sqrt(k)
        rule = "one-sided t bound on per-source fractions"
    else:                                     # one image per unit: exact binomial bound
        up = float(SG.clopper_pearson_upper(int(h.sum()), len(h), 1 - alpha))
        rule = "exact Clopper-Pearson bound (one image per unit)"
    e, n = int(h.sum()), len(h)
    return {"n_images": n, "n_units": int(k), "n_restored_harmful": e, "rate_units": mean, "rate_images": e / n,
            "upper_bound": float(min(up, 1.0)), "bound_rule": rule, "margin": margin, "reject": bool(up < margin),
            "sens_cp_upper_image_level": float(SG.clopper_pearson_upper(e, n, 1 - alpha)),
            "sens_cp95_image_level": float(SG.clopper_pearson_upper(e, n, 0.95))}


# ---------------------------------------------------------------------------------------------------- data
class RepData:
    """``per_image.csv`` of a replication folder: values by (image, method), source and negative flag."""

    def __init__(self, path):
        self.rows = read_csv(Path(path) / "per_image.csv")
        self.by = {}
        self.source, self.negative = {}, {}
        for r in self.rows:
            self.by[(r["image"], r["method"])] = r
            self.source[r["image"]] = r["source"]
            self.negative[r["image"]] = int(float(r["negative"]))
        self.images = sorted(self.source)

    def pop(self, which):
        return [i for i in self.images if which == "all" or not self.negative[i]]

    def value(self, img, method, col):
        r = self.by.get((img, method))
        return fnum(r[col]) if r else float("nan")

    def mse(self, img, method):
        return self.value(img, method, "RMSE") ** 2


class GateData:
    """``gate_applied_<split>.csv``: per image harm label, restored flag, ΔPSNR, MSEs."""

    def __init__(self, path):
        self.rows = {r["image"]: r for r in read_csv(path)}
        self.images = sorted(self.rows)

    def restored(self, img):
        return int(float(self.rows[img]["restored"])) == 1

    def harm(self, img, delta=DELTA_DB, eps=EPS_DB):
        r = self.rows[img]
        return harm_of(fnum(r["mse_in"]), fnum(r["mse_out"]), delta, eps)

    def gated_dpsnr(self, img):
        return fnum(self.rows[img]["dPSNR"]) if self.restored(img) else 0.0


class FusionData:
    """``per_image.csv`` of a fusion run: values by (image, variant), group, kind."""

    def __init__(self, path, variant):
        self.variant = variant
        self.by, self.group, self.kind = {}, {}, {}
        for r in read_csv(path):
            self.by[(r["image_id"], r["variant"])] = r
            self.group[r["image_id"]] = r["group"]
            self.kind[r["image_id"]] = r["kind"]
        self.images = sorted(self.group)

    def pop(self, which):
        return [i for i in self.images if which == "all" or self.kind[i] == "reflection"]

    def value(self, img, variant, col):
        v = self.variant if variant == "V" else variant
        r = self.by.get((img, v))
        return fnum(r[col]) if r else float("nan")

    def mse(self, img, variant):
        v = self.variant if variant == "V" else variant
        r = self.by[(img, v)]
        return fnum(r["SSE"]) / fnum(r["n_values"])


def _pos_from_rep_or_kind(img, rep, fused_kind=None):
    if rep is not None and img in rep.negative:
        return not rep.negative[img]
    return fused_kind == "reflection" if fused_kind is not None else True


def evaluate(h, data):
    hid, fam, text, kind, src, popn, q = h
    scope = "real" if src.startswith("real.") else "syn"
    key = src.split(".", 1)[1] if scope == "real" else src
    D = data[scope]
    if key not in D or D[key] is None:
        return {"status": "missing input", "reject": False}
    margin_alpha = ALPHA_FAMILY
    if key == "rep":
        rep = D["rep"]
        imgs = rep.pop(popn)
        col, a, b = q
        d = [rep.value(i, a, col) - rep.value(i, b, col) for i in imgs]
        return superiority(d, [rep.source[i] for i in imgs], margin_alpha)
    if key in ("gate", "fused_gate"):
        g = D[key]
        rep = D.get("rep")
        imgs = g.images
        if popn == "pos":
            imgs = [i for i in imgs if not int(float(g.rows[i]["negative"]))]
        units = [g.rows[i]["source"] for i in imgs]
        if kind == "cert":
            hr = [float(g.restored(i) and g.harm(i)) for i in imgs]
            res = certificate(hr, units, q, margin_alpha)
            res["coverage"] = float(np.mean([g.restored(i) for i in imgs]))
            res["sens_harm_definitions"] = {
                f"delta{dd:g}_eps{ee:g}": certificate([float(g.restored(i) and g.harm(i, dd, ee)) for i in imgs],
                                                      units, q, margin_alpha)["upper_bound"]
                for dd, ee in SENS_HARM}
            return res
        if q == "gated_vs_input":
            return superiority([g.gated_dpsnr(i) for i in imgs], units, margin_alpha)
        if q == "gated_vs_gated_rsgar":
            g0 = D.get("gate")
            if g0 is None:
                return {"status": "missing input", "reject": False}
            d = [g.gated_dpsnr(i) - g0.gated_dpsnr(i) for i in imgs if i in g0.rows]
            return superiority(d, [g.rows[i]["source"] for i in imgs if i in g0.rows], margin_alpha)
        if q == "harm_reduction_vs_ungated":
            d = [float(g.harm(i)) - float(g.restored(i) and g.harm(i)) for i in imgs]
            return superiority(d, units, margin_alpha)
        if q == "harm_reduction_vs_c50":
            if rep is None:
                return {"status": "missing input", "reject": False}
            d = [float(harm_of(rep.mse(i, INPUT), rep.mse(i, C50))) - float(g.restored(i) and g.harm(i))
                 for i in imgs]
            return superiority(d, units, margin_alpha)
    if key == "fusion":
        fu = D["fusion"]
        imgs = fu.pop(popn)
        units = [fu.group[i] for i in imgs]
        if q == "harm_reduction_vs_raw":
            d = [float(harm_of(fu.mse(i, "input"), fu.mse(i, "raw"))) -
                 float(harm_of(fu.mse(i, "input"), fu.mse(i, "V"))) for i in imgs]
            res = superiority(d, units, margin_alpha)
            res["harm_rate_raw"] = float(np.mean([harm_of(fu.mse(i, "input"), fu.mse(i, "raw")) for i in imgs]))
            res["harm_rate_guided"] = float(np.mean([harm_of(fu.mse(i, "input"), fu.mse(i, "V")) for i in imgs]))
            return res
        col, a, b = q
        d = [fu.value(i, a, col) - fu.value(i, b, col) for i in imgs]
        return superiority(d, units, margin_alpha)
    return {"status": f"unknown source {src}", "reject": False}


def descriptive(data):
    """Numbers the protocol reports without a test (the trade-off against S≡0.75, coverage, means)."""
    out = {}
    rep = data["syn"].get("rep")
    if rep is not None:
        pos = rep.pop("pos")
        for col in ("PSNR_masked", "PSNR", "PSNR_low", "PSNR_high"):
            out[f"mean_{col}"] = {m: float(np.nanmean([rep.value(i, m, col) for i in pos]))
                                  for m in (INPUT, RSGAR, "RSGAR (oracle S)", C25, C50, C75)}
        for col in ("PSNR_masked", "PSNR_low"):
            d = [rep.value(i, RSGAR, col) - rep.value(i, C75, col) for i in pos]
            r = superiority(d, [rep.source[i] for i in pos])
            out[f"RSGAR_minus_C75_{col}"] = {"estimate": r["estimate"], "ci95": r.get("ci95")}
        neg = [i for i in rep.images if rep.negative[i]]
        out["negatives_changed_beyond_eps_RSGAR"] = float(np.mean([harm_of(0.0, rep.mse(i, RSGAR)) for i in neg])) \
            if neg else float("nan")
    fu = data["syn"].get("fusion")
    if fu is not None:
        comp = fu.pop("pos")
        for b in ("const", "raw"):
            d = [fu.value(i, "V", "PSNR") - fu.value(i, b, "PSNR") for i in comp]
            r = superiority(d, [fu.group[i] for i in comp])
            out[f"fusion_composites_only_V_minus_{b}_PSNR"] = {"estimate": r["estimate"], "ci95": r.get("ci95")}
        out["fusion_mean_PSNR_by_kind"] = {
            k: {v: float(np.mean([min(fu.value(i, v, "PSNR"), 100.0) for i in fu.images if fu.kind[i] == k]))
                for v in ("input", "raw", "const", "V")} for k in sorted(set(fu.kind.values()))}
    return out


def run(spec):
    data = {"syn": {}, "real": {}}
    for scope, sp in (("syn", spec), ("real", spec.get("real") or {})):
        if sp.get("rep"):
            data[scope]["rep"] = RepData(ROOT / sp["rep"])
        if sp.get("gate"):
            data[scope]["gate"] = GateData(ROOT / sp["gate"])
        if sp.get("fused_gate"):
            data[scope]["fused_gate"] = GateData(ROOT / sp["fused_gate"])
        if sp.get("fusion"):
            data[scope]["fusion"] = FusionData(ROOT / sp["fusion"], sp["fusion_variant"])
    results, alive = [], {}
    for h in HYPOTHESES:
        hid, fam = h[0], h[1]
        if alive.get(fam, True):
            r = evaluate(h, data)
            r["tested"] = True
            alive[fam] = bool(r.get("reject"))
        else:
            r = {"tested": False, "reject": False, "status": "not tested (an earlier hypothesis of the family "
                                                             "was not rejected)"}
        results.append({"id": hid, "family": fam, "hypothesis": h[2], "kind": h[3], **r})
    return results, descriptive(data)


def fmt(v, d=3):
    return "–" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}"


def markdown(results, desc, spec, record):
    L = [f"# Replication analysis: {spec.get('split', '?')}", "",
         f"Run {record['created']}; analysis script SHA-256 `{record['script_sha256'][:16]}…`; family level "
         f"α = {ALPHA_FAMILY:g} (0.05 / {N_FAMILIES}), fixed sequence inside each family.", "",
         "| ID | Hypothesis (alternative) | Units | Estimate | Bound / 95% CI | p | Decision |",
         "|---|---|---:|---:|---|---:|---|"]
    for r in results:
        if not r.get("tested"):
            L.append(f"| {r['id']} | {r['hypothesis']} | | | | | not tested |")
            continue
        if r.get("status"):
            L.append(f"| {r['id']} | {r['hypothesis']} | | | | | {r['status']} |")
            continue
        if r["kind"] == "cert":
            L.append(f"| {r['id']} | {r['hypothesis']} | {r['n_units']} | {fmt(r['rate_units'], 4)} "
                     f"({r['n_restored_harmful']}/{r['n_images']}) | upper {fmt(r['upper_bound'], 4)} | – | "
                     f"{'**rejected H0**' if r['reject'] else 'not rejected'} |")
        else:
            ci = r.get("ci95") or [float("nan")] * 2
            L.append(f"| {r['id']} | {r['hypothesis']} | {r['n_units']} | {fmt(r['estimate'])} | "
                     f"[{fmt(ci[0])}, {fmt(ci[1])}] | {r['p']:.2e} | "
                     f"{'**rejected H0**' if r['reject'] else 'not rejected'} |")
    L += ["", "## Descriptive", "", "```", json.dumps(desc, indent=1, default=float), "```"]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--spec", required=True, help="JSON file naming the result files of the run")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    spec = json.load(open(args.spec))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "script_sha256": sha256_file(Path(__file__)),
              "spec": spec, "spec_sha256": sha256_file(args.spec), "alpha_family": ALPHA_FAMILY}
    results, desc = run(spec)
    with open(out / "analysis.json", "w") as f:
        json.dump({"record": record, "results": results, "descriptive": desc}, f, indent=1, default=float)
    (out / "analysis.md").write_text(markdown(results, desc, spec, record))
    print((out / "analysis.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
