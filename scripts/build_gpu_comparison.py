#!/usr/bin/env python3
r"""Build ``results/gpu_comparison.md``: classical RSGAR, RSGAR with the learned severity estimator, the
oracle-severity upper bound and the deep reference baselines, side by side.

Nothing is evaluated here.  The script only reads per-image result files that other scripts wrote, restricts
every comparison to the images all compared rows have, and writes one Markdown file, so every number in that
file can be traced to a CSV column::

    .venv-gpu/bin/python scripts/build_gpu_comparison.py                     # writes results/gpu_comparison.md
    .venv-gpu/bin/python scripts/build_gpu_comparison.py --out /tmp/x.md     # smoke run, nothing under results/

It needs NumPy, SciPy and the project package only (no PyTorch), so either environment can run it.

Sources (the keys are used in the "Src" column of every table)
==============================================================
``[L]``  ``results/learned_severity/`` – ``scripts/eval_learned_severity.py``: the unchanged input, RSGAR with
         the classical estimator, RSGAR with the learned map, the oracle arms.
``[D]``  ``results/deep/`` – ``scripts/run_deep_baselines.py``: the unchanged input and the released networks.
``[M]``  ``results/rq2_per_image.csv`` and ``results/real/<subset>.csv`` – the project's main CPU experiment
         (``scripts/run_rq_experiments.py`` / ``scripts/run_real_eval.py``), RSGAR at that experiment's tuned
         configuration.  Reference rows only; these files belong to other work on the repository.
``[C]``  ``git show <ref>:results/rq2_per_image.csv`` (default ref ``b96286f``) – the committed results, i.e.
         the pipeline before the changes of 2026-11-12.  Reference row only.

Statistics: ``rsgar.evaluation.statistical_tests.paired_comparison`` (cluster-bootstrap CI of the mean paired
difference, Wilcoxon signed-rank on cluster means) and ``cluster_sign_flip_test``; the cluster is the source
photograph (synthetic) or the scene (real).  No multiplicity correction.

Hand-written text (reading of the results, caveats, verification record, conclusion) is taken from
``docs/GPU_COMPARISON_NOTES.md`` (``--notes``): the part before the line ``<!-- TABLES -->`` goes in front of
the tables, the rest after them.  Without that file only the generated sections are written.  A token
``{{key}}`` in that text is replaced by a number computed here (``--list-values`` prints every key with its
value); an unknown key stops the build, so the prose cannot silently keep a number the tables no longer have.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REAL_SUBSETS = ("sir2_objects", "sir2_postcard", "sir2_wild", "real20", "nature")
SIR2_SUBSETS = ("sir2_objects", "sir2_postcard", "sir2_wild")
REAL_SETS = (("SIR2, all three collections", SIR2_SUBSETS), ("SIR2 objects", ("sir2_objects",)),
             ("SIR2 postcard", ("sir2_postcard",)), ("SIR2 wild", ("sir2_wild",)), ("Real20", ("real20",)),
             ("Nature", ("nature",)), ("All real photographs", REAL_SUBSETS))
EXPECTED_COUNTS = {"synthetic test": 120, "sir2_objects": 200, "sir2_postcard": 199, "sir2_wild": 55,
                   "real20": 20, "nature": 20}
REAL_METRICS = ("PSNR_masked", "PSNR", "SSIM", "SSIM_masked", "SI", "NCC", "LMSE", "PSNR_outside")
DIGITS = {"SSIM": 4, "SSIM_masked": 4, "SI": 4, "NCC": 4, "LMSE": 4}
LOWER_IS_BETTER = ("LMSE",)
NOTES_MARKER = "<!-- TABLES -->"

# key, label, source key, method name in the source file
ARMS_L = (("input", "Input unchanged", "input"),
          ("classical", "RSGAR, classical estimator", "rsgar_classical"),
          ("learned", "RSGAR + learned estimator", "rsgar_learned"),
          ("learned_base", "RSGAR + learned estimator, classical op. point (control)", "rsgar_learned_base_op"),
          ("oracle", "RSGAR, oracle severity (upper bound)", "rsgar_oracle"),
          ("oracle_legacy", "RSGAR, oracle severity, legacy map (upper bound)", "rsgar_oracle_legacy"))
ARMS_D = (("dsrnet", "DSRNet", "dsrnet"),
          ("dong2021", "Dong et al. 2021", "dong2021"),
          ("zhu2024", "Zhu et al. 2024", "zhu2024"))
LABELS = {k: lab for k, lab, _ in ARMS_L + ARMS_D}
LABELS.update({"main": "RSGAR, main-experiment config (reference)",
               "committed": "RSGAR, committed results (reference)"})
SHORT = {"input": "input", "classical": "classical", "learned": "learned", "learned_base": "learned at classical op.",
         "oracle": "oracle", "oracle_legacy": "oracle (legacy)", "dsrnet": "DSRNet", "dong2021": "Dong 2021",
         "zhu2024": "Zhu 2024", "main": "main config", "committed": "committed"}
DEEP_NAMES = {"dsrnet": "DSRNet, Hu & Guo, ICCV 2023 (checkpoint retrained by the XReflection toolbox)",
              "dong2021": "Dong et al., Location-aware SIRR, ICCV 2021",
              "zhu2024": "Zhu et al., Revisiting SIRR in the Wild, CVPR 2024"}
SRC = {**{k: "L" for k, _, _ in ARMS_L}, **{k: "D" for k, _, _ in ARMS_D}, "main": "M", "committed": "C"}
DEEP = tuple(k for k, _, _ in ARMS_D)

# what docs/DEEP_BASELINES.md and third_party/SOURCES.md record (third_party/ is git-ignored); the commit is
# compared with ``git rev-parse HEAD`` of the clone when the clone is present
DEEP_SOURCES = {
    "dsrnet": {"repo": "https://github.com/hainuo-wang/XReflection", "dir": "third_party/dsrnet",
               "commit": "38512e1e9854a497122142d012fce01bfaa93b4d",
               "weights": "https://checkpoints.mingjia.li/dsr-25.8915.ckpt",
               "licence": "README says Apache-2.0; no licence file at this commit"},
    "dong2021": {"repo": "https://github.com/zdlarr/Location-aware-SIRR", "dir": "third_party/dong2021",
                 "commit": "a7d25924b67b7dff1fa21a169223a946f34aa2a7",
                 "weights": "Google Drive file 1TjH5YUBC-cDt09tDXhE5GbeO5FuO7FVZ (README link)",
                 "licence": "none stated"},
    "zhu2024": {"repo": "https://github.com/zhuyr97/Reflection_RemoVal_CVPR2024", "dir": "third_party/zhu2024",
                "commit": "a03dac9bcf80656656ceb08693aff5d97ac7aa81",
                "weights": "in the repository: ckpt/RR.pth, ckpt/RD.pth", "licence": "none stated"},
}
# contrasts whose numbers the hand-written text may cite (first minus second)
WANTED_CONTRASTS = {("learned", "classical"), ("learned_base", "classical"), ("classical", "input"),
                    ("learned", "input"), ("oracle", "classical"), ("oracle", "learned"), ("main", "input"),
                    ("learned", "main"), ("dsrnet", "input"), ("dong2021", "input"), ("zhu2024", "input"),
                    ("dsrnet", "classical"), ("dong2021", "classical"), ("zhu2024", "classical"),
                    ("dsrnet", "oracle"), ("dong2021", "oracle"), ("zhu2024", "oracle")}
DEEP_MAPS = (("dsrnet", "reflection", "DSRNet: channel max of abs(predicted reflection)"),
             ("dong2021", "confidence", "Dong et al.: confidence map, 1 - c_map"),
             ("dong2021", "reflection", "Dong et al.: channel max of the predicted reflection image"),
             ("zhu2024", "location", "Zhu et al.: location map of the detector"))


# ==========================================================================
# small helpers
# ==========================================================================
def num(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not Path(path).is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Dict[str, Any]:
    if not Path(path).is_file():
        return {}
    with open(path) as f:
        return json.load(f)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def git(*args: str) -> Optional[bytes]:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, timeout=60)
    except Exception:
        return None
    return out.stdout if out.returncode == 0 else None


def mean_n(values: Iterable[float]) -> Tuple[float, int]:
    v = np.asarray([x for x in values if math.isfinite(x)], np.float64)
    return (float(v.mean()), int(v.size)) if v.size else (float("nan"), 0)


def fmt(v: float, digits: int = 2, sign: bool = False) -> str:
    if v is None or not math.isfinite(v):
        return "n/a"
    return f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"


def fmt_p(p: float) -> str:
    if p is None or not math.isfinite(p):
        return "n/a"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def table(header: Sequence[str], rows: Sequence[Sequence[str]], align: Optional[Sequence[str]] = None) -> str:
    align = align or ["l"] + ["r"] * (len(header) - 1)
    line = "|" + "|".join("---" if a == "l" else "---:" for a in align) + "|"
    return "\n".join(["| " + " | ".join(header) + " |", line] + ["| " + " | ".join(r) + " |" for r in rows])


# ==========================================================================
# loading: every arm becomes {image key: {metric: float, "cluster": str}}
# ==========================================================================
Arm = Dict[Any, Dict[str, Any]]


def real_arms(rows: Sequence[Mapping[str, str]], methods: Mapping[str, str], image_col: str = "image_id"
              ) -> Dict[str, Arm]:
    """``methods``: arm key -> value of the ``method`` column."""
    out: Dict[str, Arm] = {k: {} for k in methods}
    back = {v: k for k, v in methods.items()}
    for r in rows:
        k = back.get(r.get("method", ""))
        if k is None or r.get("status", "ok") not in ("ok", ""):
            continue
        rec = {m: num(r.get(m)) for m in REAL_METRICS}
        rec["cluster"] = f"{r['subset']}/{r.get('scene') or r[image_col]}"
        rec["H"], rec["W"] = num(r.get("H")), num(r.get("W"))
        out[k][(r["subset"], r[image_col])] = rec
    return out


SYN_COMMON = ("PSNR_masked", "PSNR", "SSIM", "SSIM_masked", "PSNR_outside")


def synthetic_arms(rows: Sequence[Mapping[str, str]], methods: Mapping[str, str], image_col: str,
                   pair_cols: Optional[Mapping[str, str]], legacy_cols: Optional[Mapping[str, str]]
                   ) -> Dict[str, Arm]:
    """``pair_cols`` / ``legacy_cols``: unified stratum name (``PSNR_low`` ...) -> column of this file."""
    out: Dict[str, Arm] = {k: {} for k in methods}
    back = {v: k for k, v in methods.items()}
    for r in rows:
        k = back.get(r.get("method", ""))
        if k is None or r.get("status", "ok") not in ("ok", ""):
            continue
        rec = {m: num(r.get(m)) for m in SYN_COMMON}
        for name, col in (pair_cols or {}).items():
            rec[name] = num(r.get(col))
        for name, col in (legacy_cols or {}).items():
            rec[name + "_legacy"] = num(r.get(col))
        rec["cluster"] = str(r.get("source") or r[image_col])
        out[k][r[image_col]] = rec
    return out


STRATA = ("PSNR_low", "PSNR_med", "PSNR_high")


def max_abs_diff(a: Arm, b: Arm, metrics: Sequence[str]) -> Tuple[int, float]:
    """Largest absolute difference of ``metrics`` over the images both arms have (NaN pairs are skipped)."""
    keys = [k for k in a if k in b]
    worst = 0.0
    for k in keys:
        for m in metrics:
            x, y = a[k].get(m, float("nan")), b[k].get(m, float("nan"))
            if math.isfinite(x) and math.isfinite(y):
                worst = max(worst, abs(x - y))
            elif math.isfinite(x) != math.isfinite(y):
                worst = float("inf")
    return len(keys), worst


_CONTRASTS: Dict[Tuple, Optional[Dict[str, Any]]] = {}


def contrast(a: Arm, b: Arm, keys: Sequence, metric: str) -> Optional[Dict[str, Any]]:
    """Paired comparison ``a - b`` of one metric on ``keys`` (clustered); memoised per (arms, keys, metric)."""
    memo = (id(a), id(b), metric, len(keys), hash(tuple(keys)))
    if memo not in _CONTRASTS:
        _CONTRASTS[memo] = _contrast(a, b, keys, metric)
    return _CONTRASTS[memo]


def _contrast(a: Arm, b: Arm, keys: Sequence, metric: str) -> Optional[Dict[str, Any]]:
    from rsgar.evaluation.statistical_tests import cluster_sign_flip_test, paired_comparison
    ks = [k for k in keys if k in a and k in b and math.isfinite(a[k].get(metric, float("nan")))
          and math.isfinite(b[k].get(metric, float("nan")))]
    if len(ks) < 2:
        return None
    va = np.asarray([a[k][metric] for k in ks])
    vb = np.asarray([b[k][metric] for k in ks])
    cl = [a[k]["cluster"] for k in ks]
    pc = paired_comparison(va, vb, higher_is_better=metric not in LOWER_IS_BETTER, clusters=cl)
    sf = cluster_sign_flip_test(va - vb, cl)
    return {"n": pc["n"], "clusters": pc["n_clusters"], "mean": pc["mean_diff"], "median": pc["median_diff"],
            "win": pc["win_rate"], "ci": pc["ci_cluster"], "p_sign_flip": sf["p_value"],
            "p_wilcoxon": pc["p_cluster"]}


# ==========================================================================
# the document
# ==========================================================================
def build(args) -> str:
    L_dir, D_dir, M_real = Path(args.learned_dir), Path(args.deep_dir), Path(args.main_real_dir)
    files_used: List[Path] = []

    def use(p: Path) -> Path:
        files_used.append(Path(p))
        return Path(p)

    # ---------------------------------------------------------------- synthetic
    pair_same = {s: s for s in STRATA}
    l_syn_rows = read_csv(use(L_dir / "restoration_synthetic_per_image.csv"))
    syn = synthetic_arms(l_syn_rows, {k: m for k, _, m in ARMS_L}, "image_id", pair_same,
                         {s: s + "_legacy" for s in STRATA})
    d_syn_rows = read_csv(use(D_dir / "synthetic_per_image.csv"))
    d_syn = synthetic_arms(d_syn_rows, {"input": "input", **{k: m for k, _, m in ARMS_D}}, "image_id",
                           {s: s + "_pair" for s in STRATA}, pair_same)
    syn_d_input = d_syn.pop("input")
    syn.update(d_syn)
    m_syn_rows = read_csv(use(Path(args.main_rq2)))
    m_syn = synthetic_arms(m_syn_rows, {"input": "Input", "main": "RSGAR"}, "image", pair_same, None)
    c_bytes = git("show", f"{args.committed_ref}:results/rq2_per_image.csv")
    c_rows = list(csv.DictReader(io.StringIO(c_bytes.decode()))) if c_bytes else []
    c_syn = synthetic_arms(c_rows, {"input": "Input", "committed": "RSGAR"}, "image", None, pair_same)

    checks: List[Tuple[str, int, float]] = []
    if syn_d_input:
        n, d = max_abs_diff(syn["input"], syn_d_input, SYN_COMMON + STRATA + tuple(s + "_legacy" for s in STRATA))
        checks.append(("synthetic test: input rows, [L] against [D] (9 columns incl. both strata)", n, d))
    m_strata = "not checked"
    if m_syn.get("input"):
        n, d = max_abs_diff(syn["input"], m_syn["input"], SYN_COMMON[:4])
        checks.append(("synthetic test: input rows, [L] against [M] (PSNR_masked, PSNR, SSIM, SSIM_masked)", n, d))
        n, d_pair = max_abs_diff(syn["input"], m_syn["input"], STRATA)
        m_strata = "pair target" if d_pair < 1e-6 else "not the pair target"
        checks.append(("synthetic test: strata of [M] against the pair-target strata of [L] (input rows)", n, d_pair))
        if d_pair < 1e-6:
            syn["main"] = m_syn["main"]
        else:                                    # keep the global values, drop strata that are not comparable
            syn["main"] = {k: {**v, **{s: float("nan") for s in STRATA}} for k, v in m_syn["main"].items()}
    if c_syn.get("input"):
        legacy = tuple(s + "_legacy" for s in STRATA)
        n, d = max_abs_diff(syn["input"], c_syn["input"], ("PSNR", "SSIM") + legacy)
        checks.append((f"synthetic test: input rows, [L] against [C] {args.committed_ref} (PSNR, SSIM, legacy strata)",
                       n, d))
        syn["committed"] = c_syn["committed"]

    # ---------------------------------------------------------------- real
    l_real_rows = read_csv(use(L_dir / "restoration_real_per_image.csv"))
    real = real_arms(l_real_rows, {k: m for k, _, m in ARMS_L if k != "oracle_legacy"})
    d_real_rows = read_csv(use(D_dir / "real_per_image.csv"))
    d_real = real_arms(d_real_rows, {"input": "input", **{k: m for k, _, m in ARMS_D}})
    real_d_input = d_real.pop("input")
    real.update(d_real)
    m_rows: List[Dict[str, str]] = []
    for s in REAL_SUBSETS:
        m_rows += read_csv(use(M_real / f"{s}.csv"))
    m_real = real_arms(m_rows, {"input": "Input", "main": "RSGAR"}, "image")
    if real_d_input:
        n, d = max_abs_diff(real["input"], real_d_input, REAL_METRICS + ("H", "W"))
        checks.append(("real photographs: input rows, [L] against [D] (8 metrics, H, W)", n, d))
    if m_real.get("input"):
        n, d = max_abs_diff(real_d_input, m_real["input"], REAL_METRICS + ("H", "W"))
        checks.append(("real photographs: input rows, [D] against [M] (8 metrics, H, W)", n, d))
        real["main"] = m_real["main"]
    max_side = max([max(v["H"], v["W"]) for v in real_d_input.values()] or [float("nan")])

    out: List[str] = []
    w = out.append
    now = datetime.datetime.now().isoformat(timespec="seconds")
    head, tail = "", ""
    notes_path = Path(args.notes)
    if notes_path.is_file():
        text = notes_path.read_text()
        head, _, tail = text.partition(NOTES_MARKER)
    w("# GPU work against the classical pipeline: learned severity estimator and deep baselines\n")
    w(f"Generated {now} by `scripts/build_gpu_comparison.py` from the per-image result files listed in "
      "section 7.1. Tables and statistics (sections 2 to 8) are computed by that script; section 1 and the "
      f"sections after 8 are hand-written (`{rel(notes_path)}`). dB values are means over images.\n")
    head_idx = len(out)
    w("")                                        # the hand-written head; filled in at the end (tokens)
    tokens: Dict[str, str] = {}

    # ---------------------------------------------------------------- 2. rows
    run_info = read_json(use(L_dir / "run_info.json"))
    op_doc = read_json(use(L_dir / "operating_point.json"))
    train_cfg = read_json(use(L_dir / "train_config.json"))
    split = read_json(use(L_dir / "split.json"))
    deep_sum = read_json(use(D_dir / "summary.json"))
    main_real_sum = read_json(use(M_real / "summary.json"))
    main_rq2_sum = read_json(use(Path(args.main_rq2).with_name("rq2_summary.json")))
    c_op = op_doc.get("classical_arm", {}).get("operating_point", {})
    l_op = op_doc.get("chosen", {})
    main_pipe = main_rq2_sum.get("pipeline", {})
    w("## 2. Rows of the tables\n")
    rows = [
        [LABELS["input"], "L (D for images L lacks)", "the mixture, scored as it is"],
        [LABELS["classical"], "L",
         f"`rsgar_classical`: pipeline of the working tree with the packaged calibration, base config "
         f"`{run_info.get('synthetic', {}).get('config', {}).get('path', 'n/a')}` at its own operating point "
         f"(severity_floor {c_op.get('severity_floor')}, dcp_power {c_op.get('dcp_power')}, high operator "
         f"{c_op.get('high_operator')}); not re-tuned"],
        [LABELS["learned"], "L",
         f"`rsgar_learned`: the same pipeline with the network's map as `severity_override`, operating point "
         f"chosen on calibration data (severity_floor {l_op.get('severity_floor')}, dcp_power "
         f"{l_op.get('dcp_power')}, high operator {l_op.get('high_operator')})"],
        [LABELS["learned_base"], "L",
         "`rsgar_learned_base_op`: the learned map at the classical row's setting, so that the two rows differ "
         "in the map only; a control, not a selected setting"],
        [LABELS["oracle"], "L",
         "`rsgar_oracle`: the severity map computed from the clean image, `pair_severity_target(I, T)`; not a "
         "method"],
        [LABELS["oracle_legacy"], "L",
         "`rsgar_oracle_legacy`, synthetic only: the stored `severity_abs` of the generator"],
    ]
    for k in DEEP:
        m = deep_sum.get("methods", {}).get(k, {})
        used = m.get("precision_used", {})
        prec = "fp16" if used.get("fp16") and not used.get("fp32") else ("fp32" if used.get("fp32") and not
                                                                         used.get("fp16") else str(used))
        rows.append([LABELS[k], "D", f"`{k}`: {DEEP_NAMES[k]}; released weights, evaluation only, {prec}; "
                                     "section 7.4"])
    rows.append([LABELS["main"], "M",
                 f"method `RSGAR` of the main CPU experiment: `{main_real_sum.get('config', {}).get('path', 'results/tuned_config.yaml')}` "
                 f"(severity_floor {main_pipe.get('severity_floor')}, dcp_power {main_pipe.get('dcp_power')}, high "
                 f"operator {main_pipe.get('high_operator')}); files of other work on the repository, shown for "
                 "reference"])
    rows.append([LABELS["committed"], "C",
                 f"method `RSGAR` of `git show {args.committed_ref}:results/rq2_per_image.csv`: the pipeline and "
                 "calibration before the changes of 2026-11-12; synthetic only; that file has no masked metrics"])
    w(table(["Row", "Src", "What it is"], rows, ["l", "l", "l"]) + "\n")

    # ---------------------------------------------------------------- 3. table 1
    syn_order = ["input", "classical", "learned", "learned_base", "oracle", "oracle_legacy", *DEEP, "main",
                 "committed"]
    syn_order = [k for k in syn_order if syn.get(k)]
    head_arms = [k for k in syn_order if k not in ("main", "committed")]
    syn_keys = sorted(set.intersection(*[set(syn[k]) for k in syn_order]))
    w("## 3. Table 1: synthetic test split\n")
    w(f"`data/synthetic/test`, 256 x 256. All rows are computed on the same {len(syn_keys)} images (the images "
      f"every row has). Mask of the masked metrics: `|I - T| > 5/255` in any channel "
      "(`rsgar.evaluation.metrics.reflection_mask`). Severity strata: low `S < 0.25`, high `S >= 0.60` of the "
      "pair target `pair_severity_target(I, T)`; an image without pixels in a stratum does not count for that "
      "column (n in the header). PSNR_outside is the PSNR over the pixels outside the mask. Delta = mean "
      "paired difference to the input row.\n")
    inp = syn["input"]

    def syn_row(k: str, strata_suffix: str = "") -> List[str]:
        a = syn[k]
        cells = [LABELS[k], SRC[k]]
        for m, dg in (("PSNR_masked", 2), ("PSNR", 2), ("SSIM", 4)):
            v, n = mean_n(a[i].get(m, float("nan")) for i in syn_keys)
            d, _ = mean_n(a[i].get(m, float("nan")) - inp[i][m] for i in syn_keys)
            cells += [fmt(v, dg), "" if k == "input" else fmt(d, dg, True)]
        for s in ("PSNR_low", "PSNR_high"):
            v, n = mean_n(a[i].get(s + strata_suffix, float("nan")) for i in syn_keys)
            cells.append(fmt(v))
        cells.append(fmt(mean_n(a[i].get("PSNR_outside", float("nan")) for i in syn_keys)[0]))
        cells.append(str(len(syn_keys)))
        return cells
    n_low = mean_n(inp[i]["PSNR_low"] for i in syn_keys)[1]
    n_high = mean_n(inp[i]["PSNR_high"] for i in syn_keys)[1]
    n_out = mean_n(inp[i]["PSNR_outside"] for i in syn_keys)[1]
    w(table(["Row", "Src", "PSNR_masked", "delta", "PSNR", "delta", "SSIM", "delta",
             f"PSNR_low (n={n_low})", f"PSNR_high (n={n_high})", f"PSNR_outside (n={n_out})", "n"],
            [syn_row(k) for k in syn_order], ["l", "l"] + ["r"] * 10) + "\n")
    w("Columns read: [L] `PSNR_masked`, `PSNR`, `SSIM`, `PSNR_low`, `PSNR_high`, `PSNR_outside` of "
      "`restoration_synthetic_per_image.csv`; [D] `PSNR_masked`, `PSNR`, `SSIM`, `PSNR_low_pair`, "
      f"`PSNR_high_pair`, `PSNR_outside` of `synthetic_per_image.csv`; [M] `PSNR_masked`, `PSNR`, `SSIM`, `PSNR_low`, `PSNR_high` "
      f"of `results/rq2_per_image.csv` (its strata are those of the {m_strata}, section 8); [C] `PSNR`, `SSIM` of "
      f"the committed file, whose strata are the legacy ones and appear in the next table.\n")
    if c_bytes:
        cs = json.loads(git("show", f"{args.committed_ref}:results/rq2_summary.json") or b"{}")
        agg = (cs.get("aggregate") or {}).get("RSGAR") or {}
        cm, _ = mean_n(syn["committed"][i]["PSNR"] for i in syn_keys)
        w(f"Check of the [C] row: `git show {args.committed_ref}:results/rq2_summary.json`, key "
          f"`aggregate/RSGAR/PSNR` = {fmt(num(agg.get('PSNR')), 4)} (n = {agg.get('n')}); the mean of the committed "
          f"per-image column is {fmt(cm, 4)}.\n")

    n_low_l = mean_n(inp[i]["PSNR_low_legacy"] for i in syn_keys)[1]
    n_high_l = mean_n(inp[i]["PSNR_high_legacy"] for i in syn_keys)[1]
    w("Same images, strata of the legacy oracle `severity_abs` (the strata of the committed results):\n")
    leg_rows = []
    for k in syn_order:
        if not any(math.isfinite(syn[k][i].get("PSNR_low_legacy", float("nan"))) for i in syn_keys):
            continue
        vals = [mean_n(syn[k][i].get(s + "_legacy", float("nan")) for i in syn_keys)[0] for s in STRATA]
        leg_rows.append([LABELS[k], SRC[k]] + [fmt(v) for v in vals])
    w(table(["Row", "Src", f"PSNR_low (n={n_low_l})", "PSNR_med", f"PSNR_high (n={n_high_l})"], leg_rows,
            ["l", "l", "r", "r", "r"]) + "\n")
    w("Columns read: [L] `PSNR_low_legacy`, `PSNR_med_legacy`, `PSNR_high_legacy`; [D] and [C] `PSNR_low`, "
      "`PSNR_med`, `PSNR_high`.\n")

    # ---------------------------------------------------------------- 4. table 2
    real_order = [k for k in ("input", "classical", "learned", "learned_base", "oracle", *DEEP, "main")
                  if real.get(k)]
    full_arms = [k for k in ("input", *DEEP, "main") if (real.get(k) or k == "input")]
    full_src = {"input": real_d_input, **{k: real[k] for k in full_arms if k != "input"}}
    common = set.intersection(*[set(real[k]) for k in real_order])
    full = set.intersection(*[set(full_src[k]) for k in full_arms])
    is_subset = common != full
    counts_l = {s: sum(1 for k in common if k[0] == s) for s in REAL_SUBSETS}
    counts_f = {s: sum(1 for k in full if k[0] == s) for s in REAL_SUBSETS}

    def real_block(arms: Mapping[str, Arm], order: Sequence[str], keys: Sequence, src: Mapping[str, str]) -> str:
        base = arms["input"]
        body = []
        for k in order:
            a = arms[k]
            cells = [LABELS[k], src.get(k, SRC[k])]
            v, n_mask = mean_n(a[i]["PSNR_masked"] for i in keys)
            d, _ = mean_n(a[i]["PSNR_masked"] - base[i]["PSNR_masked"] for i in keys)
            cells += [fmt(v), "" if k == "input" else fmt(d, 2, True)]
            for m in REAL_METRICS[1:]:
                cells.append(fmt(mean_n(a[i][m] for i in keys)[0], DIGITS.get(m, 2)))
            cells.append(str(len(keys)))
            body.append(cells)
        return table(["Row", "Src", "PSNR_masked", "delta", "PSNR", "SSIM", "SSIM_masked", "SI", "NCC", "LMSE",
                      "PSNR_outside", "n"], body, ["l", "l"] + ["r"] * 10)

    w("## 4. Table 2: real photographs\n")
    w(f"`data/real` through `rsgar.real_data`, longer side at most {fmt(max_side, 0)} px (area downscale). The mask "
      "is the same as in Table 1. LMSE: lower is better; everything else: higher is better. Delta = mean paired "
      "difference of PSNR_masked to the input row. PSNR_outside is the PSNR over the pixels outside the mask, "
      "where the mixture already equals the target within 5/255. Pooled sets are image-weighted.\n")
    if is_subset:
        w(f"**The learned-severity rows exist for a subset of SIR2** ({sum(counts_l[s] for s in SIR2_SUBSETS)} of "
          f"{sum(counts_f[s] for s in SIR2_SUBSETS)} images: "
          + ", ".join(f"{s} {counts_l[s]} of {counts_f[s]}" for s in SIR2_SUBSETS)
          + "). Section 4.1 compares all rows on those images; section 4.2 gives the rows that exist for every "
            "image on the complete sets.\n")
        w("### 4.1 Head to head, on the images every row has\n")
    else:
        w(f"Every row exists for every image ({len(common)} photographs), so each block below is computed on the "
          "complete set.\n")
    keys_by_set = {name: sorted(k for k in common if k[0] in subs) for name, subs in REAL_SETS}
    for name, subs in REAL_SETS:
        keys = keys_by_set[name]
        if not keys:
            continue
        w(f"**{name}** ({len(keys)} images)\n")
        w(real_block(real, real_order, keys, SRC) + "\n")
    if is_subset:
        w("### 4.2 Complete sets, for the rows that have every image\n")
        fsrc = {**SRC, "input": "D"}
        for name, subs in REAL_SETS:
            keys = sorted(k for k in full if k[0] in subs)
            if not keys:
                continue
            w(f"**{name}** ({len(keys)} images)\n")
            w(real_block(full_src, full_arms, keys, fsrc) + "\n")
    w("Columns read: the columns of the same names in [L] `restoration_real_per_image.csv`, [D] "
      "`real_per_image.csv` and [M] `results/real/<subset>.csv`.\n")

    # ---------------------------------------------------------------- 5. maps
    w("## 5. Severity-map quality\n")
    sev_rows = read_csv(use(L_dir / "severity_metrics_synthetic.csv"))
    dmap_rows = read_csv(use(D_dir / "map_metrics_synthetic.csv"))
    map_arms: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    map_label = {"classical": "RSGAR classical estimator (before the severity floor)",
                 "learned": "Learned estimator (network output)"}
    map_src = {"classical": "L", "learned": "L"}
    for r in sev_rows:
        if r["estimator"] in ("classical", "learned"):
            map_arms.setdefault((r["estimator"], r["reference"]), {})[r["image_id"]] = {
                **{m: num(r[m]) for m in ("PLCC", "SROCC", "AUROC_high")}, "cluster": r["source"]}
    for r in dmap_rows:
        name = f"{r['method']}:{r['map_kind']}"
        map_arms.setdefault((name, r["oracle"]), {})[r["image_id"]] = {
            **{m: num(r[m]) for m in ("PLCC", "SROCC", "AUROC_high")}, "cluster": r["source"]}
    for meth, kind, lab in DEEP_MAPS:
        map_label[f"{meth}:{kind}"] = lab
        map_src[f"{meth}:{kind}"] = "D"
    map_order = [k for k in map_label if (k, "pair") in map_arms]
    if map_order:
        ids = sorted(set.intersection(*[set(map_arms[(k, "pair")]) for k in map_order]))
        w(f"### 5.1 Synthetic test split ({len(ids)} images)\n")
        w("`rsgar.evaluation.metrics.severity_metrics` per image, mean over the images where the value is "
          "defined (count in brackets when it is not all of them). Left: reference = pair target. Right: "
          "reference = legacy oracle (`severity_rel` for PLCC and SROCC, `severity_abs` for AUROC_high). "
          "AUROC_high separates reference `>= 0.60` from the rest. All three are insensitive to the scale of "
          "the map; the networks' maps are not calibrated severities.\n")
        body = []
        for k in map_order:
            cells = [map_label[k], map_src[k]]
            for ref in ("pair", "legacy"):
                a = map_arms.get((k, ref), {})
                for m in ("PLCC", "SROCC", "AUROC_high"):
                    v, n = mean_n(a[i][m] for i in ids if i in a)
                    cells.append(fmt(v, 3) + ("" if n == len(ids) else f" ({n})"))
            body.append(cells)
        w(table(["Map", "Src", "PLCC", "SROCC", "AUROC_high", "PLCC (legacy)", "SROCC (legacy)",
                 "AUROC_high (legacy)"], body, ["l", "l"] + ["r"] * 6) + "\n")
        w("Columns read: [L] `PLCC`, `SROCC`, `AUROC_high` of `severity_metrics_synthetic.csv` (rows with "
          "`estimator` classical / learned, `reference` pair / legacy); [D] the same columns of "
          "`map_metrics_synthetic.csv` (`oracle` pair / legacy).\n")
        body = []
        for other in [k for k in map_order if k != "learned"]:
            cells = [f"learned minus {map_label[other]}"]
            for m in ("PLCC", "SROCC", "AUROC_high"):
                c = contrast(map_arms[("learned", "pair")], map_arms[(other, "pair")], ids, m)
                cells.append("n/a" if c is None else
                             f"{fmt(c['mean'], 3, True)} [{fmt(c['ci'][0], 3, True)}, {fmt(c['ci'][1], 3, True)}], "
                             f"p {fmt_p(c['p_sign_flip'])}, n {c['n']}")
            body.append(cells)
        w("Paired differences, pair-target reference (mean, 95 % cluster-bootstrap CI, sign-flip p over "
          "sources, images where both are defined):\n")
        w(table(["Contrast", "PLCC", "SROCC", "AUROC_high"], body, ["l", "l", "l", "l"]) + "\n")

    l_sir = [r for r in read_csv(use(L_dir / "sir2_absR_correlation.csv")) if abs(num(r["sigma"]) - 4.0) < 1e-9]
    d_sir = read_csv(use(D_dir / "map_metrics_sir2.csv"))
    sir: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = {}
    for r in l_sir:
        sir.setdefault(r["estimator"], {})[(r["subset"], r["image_id"])] = {
            "plcc": num(r["plcc"]), "spearman": num(r["spearman"]), "ref": num(r["reflection_mean"]),
            "cluster": f"{r['subset']}/{r['scene']}"}
    for r in d_sir:
        sir.setdefault(f"{r['method']}:{r['map_kind']}", {})[(r["subset"], r["image_id"])] = {
            "plcc": num(r["plcc"]), "spearman": num(r["spearman"]), "ref": num(r["reflection_mean"]),
            "cluster": f"{r['subset']}/{r['scene']}"}
    sir_label = {**map_label, "pair_target": "Pair target (uses the clean image; for orientation)"}
    sir_src = {**map_src, "pair_target": "L"}
    sir_order = [k for k in ("classical", "learned", *[f"{m}:{kd}" for m, kd, _ in DEEP_MAPS], "pair_target")
                 if sir.get(k)]
    if sir.get("learned") and sir.get("dsrnet:reflection"):
        ids = sorted(set(sir["learned"]) & set(sir["dsrnet:reflection"]))
        n, d = max_abs_diff(sir["learned"], sir["dsrnet:reflection"], ("ref",))
        checks.append(("SIR2 maps: mean of the blurred reflection-magnitude reference, [L] against [D]", n, d))
        all_ids = sorted(sir["dsrnet:reflection"])
        w(f"### 5.2 SIR2: correlation with the captured reflection layer ({len(ids)} images)\n")
        w("Reference: `G_4 * ||R||_2 / sqrt(3)` of the captured reflection image; per-image Pearson and "
          "Spearman correlation on a stride-2 pixel grid; mean (median) over the images where the value is "
          "defined (n). A constant map has no correlation and does not count."
          + (f" The [L] rows exist for {len(ids)} of the {len(all_ids)} SIR2 images (the selection of "
             "`scripts/validate_severity_target.py`); the last two columns give the [D] maps on all "
             f"{len(all_ids)}." if len(ids) != len(all_ids) else "") + "\n")
        body = []
        for k in sir_order:
            a = sir[k]
            cells = [sir_label[k], sir_src[k]]
            for m in ("plcc", "spearman"):
                vals = [a[i][m] for i in ids if i in a and math.isfinite(a[i][m])]
                cells.append(f"{fmt(float(np.mean(vals)), 3)} ({fmt(float(np.median(vals)), 3)})" if vals else "n/a")
            cells.append(str(len([1 for i in ids if i in a and math.isfinite(a[i]["plcc"])])))
            if len(ids) != len(all_ids):
                for m in ("plcc", "spearman"):
                    vals = [a[i][m] for i in all_ids if i in a and math.isfinite(a[i][m])]
                    cells.append(f"{fmt(float(np.mean(vals)), 3)} (n={len(vals)})"
                                 if (vals and sir_src[k] == "D") else "")
            body.append(cells)
        hdr = ["Map", "Src", "PLCC mean (median)", "Spearman mean (median)", "n"]
        if len(ids) != len(all_ids):
            hdr += [f"PLCC, all {len(all_ids)}", f"Spearman, all {len(all_ids)}"]
        w(table(hdr, body, ["l", "l"] + ["r"] * (len(hdr) - 2)) + "\n")
        w("Columns read: [L] `plcc`, `spearman` of `sir2_absR_correlation.csv` (rows with `sigma` 4.0); [D] "
          "`plcc`, `spearman` of `map_metrics_sir2.csv`.\n")
        body = []
        for other in [k for k in sir_order if k not in ("learned", "pair_target")]:
            cells = [f"learned minus {sir_label[other]}"]
            for m in ("plcc", "spearman"):
                c = contrast(sir["learned"], sir[other], ids, m)
                cells.append("n/a" if c is None else
                             f"{fmt(c['mean'], 3, True)} [{fmt(c['ci'][0], 3, True)}, {fmt(c['ci'][1], 3, True)}], "
                             f"p {fmt_p(c['p_sign_flip'])}, n {c['n']}")
            body.append(cells)
        w("Paired differences (mean, 95 % cluster-bootstrap CI, sign-flip p over scenes, images where both are "
          "defined):\n")
        w(table(["Contrast", "PLCC", "Spearman"], body, ["l", "l", "l"]) + "\n")

    # ---------------------------------------------------------------- 6. statistics
    w("## 6. Paired statistics\n")
    w("Mean paired difference (first row named minus second), 95 % cluster-bootstrap CI of that mean, two-sided "
      "sign-flip p-value on cluster means (`cluster_sign_flip_test`), and the share of images where the first "
      "row is better (win). Cluster = source photograph (synthetic) or scene (real). The CI is for the "
      "image-weighted mean; the sign-flip test uses the unweighted mean of the cluster means, so every scene "
      "counts once whatever its number of images, and the two can disagree when small clusters behave "
      "differently from large ones (SIR2 wild has one image per scene, objects and postcard have many). A "
      "sign-flip p near 1 beside a non-zero mean means that one or two clusters carry the whole difference. The "
      "p-values are not corrected for the number of contrasts shown; read them as descriptive. Row names are "
      "shortened: "
      + "; ".join(f"{SHORT[k]} = {LABELS[k]}" for k in ("classical", "learned", "learned_base", "oracle", "main"))
      + ". `*` marks the deep row with the highest mean PSNR_masked on that set (chosen on these test images, so "
        "its contrasts are optimistic for the family of three).\n")

    def best_deep(arms: Mapping[str, Arm], keys: Sequence) -> str:
        return max(DEEP, key=lambda k: mean_n(arms[k][i]["PSNR_masked"] for i in keys)[0])

    def stat_table(arms: Mapping[str, Arm], keys: Sequence, with_l: bool) -> str:
        pairs: List[Tuple[str, str]] = []
        if with_l:
            pairs += [("learned", "classical"), ("learned_base", "classical"), ("classical", "input"),
                      ("learned", "input"), ("oracle", "classical"), ("oracle", "learned")]
        pairs += [(k, "input") for k in DEEP]
        if with_l:
            pairs += [(k, "classical") for k in DEEP] + [(k, "oracle") for k in DEEP]
        if arms.get("main"):
            pairs += [("main", "input")] + ([("learned", "main")] if with_l else []) + [(k, "main") for k in DEEP]
        bd = best_deep(arms, keys)
        body = []
        for a, b in pairs:
            if not arms.get(a) or not arms.get(b):
                continue
            cells = [f"{SHORT[a]}{'*' if a == bd else ''} minus {SHORT[b]}"]
            for m in ("PSNR_masked", "PSNR"):
                c = contrast(arms[a], arms[b], keys, m)
                if c is None:
                    cells += ["n/a", "n/a", "n/a"]
                    continue
                cells += [f"{fmt(c['mean'], 2, True)} [{fmt(c['ci'][0], 2, True)}, {fmt(c['ci'][1], 2, True)}]",
                          fmt_p(c["p_sign_flip"]), f"{c['win']:.2f}"]
            c = contrast(arms[a], arms[b], keys, "PSNR_masked")
            cells.append("n/a" if c is None else f"{c['n']} / {c['clusters']}")
            body.append(cells)
        return table(["Contrast", "PSNR_masked diff [95 % CI]", "p", "win", "PSNR diff [95 % CI]", "p", "win",
                      "n / clusters"], body, ["l"] + ["r"] * 7)
    w(f"**Synthetic test split** ({len(syn_keys)} images)\n")
    w(stat_table({k: syn[k] for k in syn_order}, syn_keys, True) + "\n")
    for name in ("SIR2, all three collections", "Real20", "Nature", "All real photographs"):
        keys = keys_by_set.get(name) or []
        if keys:
            w(f"**{name}** ({len(keys)} images{', the images every row has' if is_subset else ''})\n")
            w(stat_table(real, keys, True) + "\n")
    if is_subset:
        for name, subs in REAL_SETS:
            if name not in ("SIR2, all three collections", "All real photographs"):
                continue
            keys = sorted(k for k in full if k[0] in subs)
            w(f"**{name}, complete set** ({len(keys)} images; rows that have every image)\n")
            w(stat_table(full_src, keys, False) + "\n")
    gaps = []
    for name, arms, keys in [("synthetic test", syn, syn_keys)] + [(n, real, keys_by_set.get(n) or []) for n in
                                                                    ("SIR2, all three collections", "Real20",
                                                                     "Nature")]:
        if not keys:
            continue
        cells = [name]
        for m in ("PSNR_masked", "PSNR"):
            c, l, o = (mean_n(arms[k][i][m] for i in keys)[0] for k in ("classical", "learned", "oracle"))
            share = (l - c) / (o - c) if abs(o - c) > 1e-9 else float("nan")
            cells += [fmt(o - c, 2, True), fmt(l - c, 2, True), f"{100 * share:.0f} %"]
        gaps.append(cells)
    w("Share of the oracle gap that the learned map closes, (learned - classical) / (oracle - classical), from "
      "the means of Tables 1 and 2:\n")
    w(table(["Set", "oracle - classical, PSNR_masked", "learned - classical", "share", "oracle - classical, PSNR",
             "learned - classical", "share"], gaps, ["l"] + ["r"] * 6) + "\n")

    # ---------------------------------------------------------------- 7. provenance
    w("## 7. Provenance\n")
    w("### 7.1 Source keys\n")
    w(table(["Key", "Files", "Written by", "Rows used (`method` column)"], [
        ["L", f"`{rel(L_dir)}/restoration_synthetic_per_image.csv`, `restoration_real_per_image.csv`, "
              "`severity_metrics_synthetic.csv`, `sir2_absR_correlation.csv`",
         "`scripts/eval_learned_severity.py`", ", ".join(f"`{m}`" for _, _, m in ARMS_L)],
        ["D", f"`{rel(D_dir)}/synthetic_per_image.csv`, `real_per_image.csv`, `map_metrics_synthetic.csv`, "
              "`map_metrics_sir2.csv`", "`scripts/run_deep_baselines.py`",
         "`input`, " + ", ".join(f"`{m}`" for _, _, m in ARMS_D)],
        ["M", f"`{rel(args.main_rq2)}`, `{rel(M_real)}/<subset>.csv`",
         "`scripts/run_rq_experiments.py`, `scripts/run_real_eval.py` (other work on the repository; "
         "uncommitted)", "`Input`, `RSGAR`"],
        ["C", f"`git show {args.committed_ref}:results/rq2_per_image.csv`", "the commit", "`Input`, `RSGAR`"],
    ], ["l", "l", "l", "l"]) + "\n")
    w("Files read by this build (SHA-256, first 16 hex digits; last modification):\n")
    body = []
    for p in dict.fromkeys(files_used):
        if p.is_file():
            mt = datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")
            body.append([f"`{rel(p)}`", f"`{sha256_file(p)[:16]}`", mt])
        else:
            body.append([f"`{rel(p)}`", "missing", ""])
    if c_bytes:
        body.append([f"`git show {args.committed_ref}:results/rq2_per_image.csv`", f"`{sha256_bytes(c_bytes)[:16]}`",
                     "committed"])
    w(table(["File", "SHA-256", "Modified"], body, ["l", "l", "l"]) + "\n")

    w("### 7.2 Calibration of the classical estimator\n")
    head_cal = git("show", "HEAD:src/rsgar/severity/default_calibration.json")
    ref_cal = git("show", f"{args.committed_ref}:src/rsgar/severity/default_calibration.json")
    head_sha = sha256_bytes(head_cal) if head_cal else None
    ref_sha = sha256_bytes(ref_cal) if ref_cal else None
    now_sha = sha256_file(ROOT / "src" / "rsgar" / "severity" / "default_calibration.json")

    def status(sha: Optional[str]) -> str:
        if not sha:
            return "not recorded"
        if ref_sha and sha == ref_sha:
            return f"OLD: identical to the committed file of {args.committed_ref}"
        return f"NEW: differs from the committed file of {args.committed_ref}" if ref_sha else "unknown"
    body = []
    for part in ("select", "severity", "sir2", "synthetic", "real"):
        cal = (run_info.get(part) or {}).get("calibration") or {}
        if not cal:
            continue
        body.append([f"[L] part `{part}`", f"`{cal.get('json_sha256')}`", status(cal.get("json_sha256")),
                     "yes" if cal.get("changed_during_run") else "no",
                     f"{cal.get('time_start')} to {cal.get('time_end')}"])
    mcal = main_real_sum.get("calibration") or {}
    if mcal:
        body.append([f"[M] `{rel(M_real)}/summary.json` (`{mcal.get('path')}`)", f"`{mcal.get('sha256')}`",
                     status(mcal.get("sha256")), "not recorded", str(main_real_sum.get("created"))])
    body.append([f"[C] `git show {args.committed_ref}:src/rsgar/severity/default_calibration.json`",
                 f"`{ref_sha}`", "the old calibration itself", "", "committed"])
    body.append(["packaged file in the working tree when this document was built", f"`{now_sha}`", status(now_sha),
                 "", now])
    w(table(["Run", "SHA-256 of the calibration JSON", "Old or new", "Changed during the run", "When"], body,
            ["l", "l", "l", "l", "l"]) + "\n")
    w("The classical rows of source [L] load `src/rsgar/severity/default_calibration.json` (and its joblib "
      "files) from a copy that is hashed when each part starts (`run_info.json`: "
      f"`<part>/calibration/json_sha256`, `snapshot_used`). `git HEAD` holds `{head_sha}`. The [M] rows of the "
      "synthetic table come from the main experiment's own run; its `results/run_info.json` names "
      "`data/calibration/severity_calibration.json` as the calibration and does not record a hash, so the hash "
      "in the [M] line above is the one its real-photo run recorded.\n")

    w("### 7.3 Configurations, model and code state of source [L]\n")
    body = []
    for part in ("select", "severity", "sir2", "synthetic", "real"):
        ri = run_info.get(part) or {}
        if not ri:
            continue
        cal = ri.get("calibration") or {}
        body.append([f"`{part}`", f"`{ri.get('config', {}).get('path')}` (`{str(ri.get('config', {}).get('sha256'))[:16]}`)",
                     f"`{str(ri.get('model', {}).get('sha256'))[:16]}`",
                     f"`{str(cal.get('source_tree_sha256_start') or ri.get('source_tree_sha256'))[:16]}`",
                     str(ri.get("n_images") or ri.get("n_triplets") or ""),
                     " ".join(ri.get("argv") or [])])
    w(table(["Part", "Base config (SHA-256)", "Model SHA-256", "Hash of `src/rsgar/**/*.py` (start of the part if recorded, "
                                                              "else its end)", "Images", "Arguments"],
            body, ["l", "l", "l", "l", "r", "l"]) + "\n")
    w(f"Learned estimator: `{train_cfg.get('model', {}).get('arch')}`, {train_cfg.get('model', {}).get('n_parameters')} "
      f"parameters, trained on `{train_cfg.get('data')}` only ({split.get('n_train_images')} training and "
      f"{split.get('n_val_images')} validation images; {split.get('n_train_sources')} and "
      f"{split.get('n_val_sources')} sources, overlap {split.get('source_overlap')}); variant "
      f"`{op_doc.get('chosen_candidate')}`; operating point chosen on "
      f"{op_doc.get('selection_data', {}).get('n_images')} validation images of `{op_doc.get('selection_data', {}).get('split')}` "
      f"(`{rel(L_dir)}/operating_point.json`, `train_config.json`, `split.json`).\n")
    if main_real_sum:
        w(f"Source [M]: config `{main_real_sum.get('config', {}).get('path')}` (SHA-256 "
          f"`{str(main_real_sum.get('config', {}).get('sha256'))[:16]}` at its real-photo run; the file now hashes "
          f"`{str(sha256_file(ROOT / str(main_real_sum.get('config', {}).get('path'))))[:16]}`), pipeline keys of "
          f"`results/rq2_summary.json`: {json.dumps(main_pipe)}.\n")

    w("### 7.4 Deep methods\n")
    body = []
    for k in DEEP:
        m = deep_sum.get("methods", {}).get(k, {})
        s = DEEP_SOURCES[k]
        live = git("-C", s["dir"], "rev-parse", "HEAD")
        live = live.decode().strip() if live else None
        commit = f"`{s['commit']}`" + (" (equals HEAD of the local clone)" if live == s["commit"] else
                                       (" (local clone not present)" if live is None else
                                        f" (LOCAL CLONE DIFFERS: `{live}`)"))
        used = m.get("precision_used", {})
        prec = ", ".join(f"{p} on {n} images" for p, n in used.items() if n)
        body.append([DEEP_NAMES[k], s["repo"], commit, s["weights"], s["licence"], prec or "n/a",
                     f"{(m.get('n_params') or 0) / 1e6:.1f} M", fmt(num(m.get("peak_vram_reserved_mb")), 0)])
    w(table(["Method", "Repository", "Commit", "Weights", "Licence", "Precision", "Parameters",
             "Peak VRAM reserved (MB)"], body, ["l", "l", "l", "l", "l", "l", "r", "r"]) + "\n")
    t = deep_sum.get("torch", {})
    w(f"Precision, parameter counts and VRAM are read from `{rel(D_dir)}/summary.json` (`methods/<key>`); "
      f"repository, commit, weights and licence are those recorded in `docs/DEEP_BASELINES.md`. Run "
      f"environment of [D]: torch {t.get('version')}, {t.get('device_name')}, max side "
      f"{', '.join(str(x) for x in (deep_sum.get('max_side') or []))} px, "
      f"{len(deep_sum.get('failures') or [])} failed images.\n")

    # ---------------------------------------------------------------- 8. checks
    w("## 8. Consistency checks made by this build\n")
    w("The input-unchanged rows do not depend on any method, so two evaluation scripts that load the same "
      "images and use the same metric code must agree on them exactly.\n")
    w(table(["Check", "Images compared", "Largest absolute difference"],
            [[c, str(n), ("0" if d == 0 else f"{d:.3g}")] for c, n, d in checks], ["l", "r", "r"]) + "\n")
    body = [["synthetic test", str(EXPECTED_COUNTS["synthetic test"]), str(len(syn["input"])),
             str(len(syn_d_input)), str(len(syn_keys))]]
    for s in REAL_SUBSETS:
        body.append([s, str(EXPECTED_COUNTS[s]), str(sum(1 for k in real["input"] if k[0] == s)),
                     str(sum(1 for k in real_d_input if k[0] == s)), str(counts_l[s])])
    w("Image counts:\n")
    w(table(["Set", "Expected", "[L] input rows", "[D] input rows", "Images every row has"], body,
            ["l", "r", "r", "r", "r"]) + "\n")

    # ---------------------------------------------------------------- values for the hand-written text
    def put_contrasts(scope: str, arms: Mapping[str, Arm], keys: Sequence, names: Sequence[str]) -> None:
        for a in names:
            for b in names:
                if a == b or not arms.get(a) or not arms.get(b):
                    continue
                for m in ("PSNR_masked", "PSNR", "PSNR_low", "PSNR_high", "PSNR_outside", "SSIM"):
                    if (a, b) not in WANTED_CONTRASTS:
                        continue
                    c = contrast(arms[a], arms[b], keys, m)
                    if c is None:
                        continue
                    dg = DIGITS.get(m, 2)
                    base = f"c.{scope}.{a}-{b}.{m}"
                    tokens[base + ".m"] = fmt(c["mean"], dg, True)
                    tokens[base + ".ci"] = f"[{fmt(c['ci'][0], dg, True)}, {fmt(c['ci'][1], dg, True)}]"
                    tokens[base + ".p"] = fmt_p(c["p_sign_flip"])
                    tokens[base + ".win"] = f"{100 * c['win']:.0f} %"
    tokens["n.syn"] = str(len(syn_keys))
    for k in syn_order:
        for m in ("PSNR_masked", "PSNR", "SSIM", "PSNR_low", "PSNR_high", "PSNR_outside", "PSNR_low_legacy",
                  "PSNR_high_legacy"):
            dg = DIGITS.get(m, 2)
            v, _ = mean_n(syn[k][i].get(m, float("nan")) for i in syn_keys)
            d, _ = mean_n(syn[k][i].get(m, float("nan")) - inp[i].get(m, float("nan")) for i in syn_keys)
            tokens[f"syn.{k}.{m}"] = fmt(v, dg)
            tokens[f"syn.{k}.{m}.d"] = fmt(d, dg, True)
    put_contrasts("syn", syn, syn_keys, syn_order)
    scope_of = {"SIR2, all three collections": "sir2", "SIR2 objects": "objects", "SIR2 postcard": "postcard",
                "SIR2 wild": "wild", "Real20": "real20", "Nature": "nature", "All real photographs": "allreal"}
    for name, scope in scope_of.items():
        keys = keys_by_set.get(name) or []
        tokens[f"n.{scope}"] = str(len(keys))
        tokens[f"n.{scope}.full"] = str(sum(1 for k in full if k[0] in dict(REAL_SETS)[name]))
        if not keys:
            continue
        for k in real_order:
            for m in REAL_METRICS:
                dg = DIGITS.get(m, 2)
                v, _ = mean_n(real[k][i][m] for i in keys)
                d, _ = mean_n(real[k][i][m] - real["input"][i][m] for i in keys)
                tokens[f"real.{scope}.{k}.{m}"] = fmt(v, dg)
                tokens[f"real.{scope}.{k}.{m}.d"] = fmt(d, dg, True)
        put_contrasts(scope, real, keys, real_order)
    tokens["real.is_subset"] = "subset" if is_subset else "complete"
    for g in gaps:
        sc = {"synthetic test": "syn", **scope_of}[g[0]]
        tokens[f"gap.{sc}.PSNR_masked"], tokens[f"gap.{sc}.PSNR"] = g[3], g[6]
    short_map = {"classical": "classical", "learned": "learned", "dsrnet:reflection": "dsrnet",
                 "dong2021:confidence": "dong_conf", "dong2021:reflection": "dong_refl", "zhu2024:location": "zhu",
                 "pair_target": "pair_target"}
    if map_order:
        ids_syn = sorted(set.intersection(*[set(map_arms[(k, "pair")]) for k in map_order]))
        for k in map_order:
            for m in ("PLCC", "SROCC", "AUROC_high"):
                a = map_arms[(k, "pair")]
                tokens[f"map.syn.{short_map[k]}.{m}"] = fmt(mean_n(a[i][m] for i in ids_syn if i in a)[0], 3)
                if k != "learned":
                    c = contrast(map_arms[("learned", "pair")], a, ids_syn, m)
                    if c:
                        tokens[f"mc.syn.learned-{short_map[k]}.{m}.m"] = fmt(c["mean"], 3, True)
                        tokens[f"mc.syn.learned-{short_map[k]}.{m}.ci"] = (f"[{fmt(c['ci'][0], 3, True)}, "
                                                                        f"{fmt(c['ci'][1], 3, True)}]")
    if sir.get("learned") and sir.get("dsrnet:reflection"):
        ids_sir = sorted(set(sir["learned"]) & set(sir["dsrnet:reflection"]))
        tokens["map.sir2.n"] = str(len(ids_sir))
        tokens["map.sir2.n_all"] = str(len(sir["dsrnet:reflection"]))
        for k in sir_order:
            for m in ("plcc", "spearman"):
                a = sir[k]
                tokens[f"map.sir2.{short_map[k]}.{m}"] = fmt(mean_n(a[i][m] for i in ids_sir if i in a)[0], 3)
                tokens[f"map.sir2.{short_map[k]}.{m}.n"] = str(mean_n(a[i][m] for i in ids_sir if i in a)[1])
                if k not in ("learned", "pair_target"):
                    c = contrast(sir["learned"], a, ids_sir, m)
                    if c:
                        tokens[f"mc.sir2.learned-{short_map[k]}.{m}.m"] = fmt(c["mean"], 3, True)
                        tokens[f"mc.sir2.learned-{short_map[k]}.{m}.ci"] = (f"[{fmt(c['ci'][0], 3, True)}, "
                                                                         f"{fmt(c['ci'][1], 3, True)}]")
    if args.list_values:
        return "\n".join(f"{k}\t{v}" for k, v in sorted(tokens.items()))

    def fill(text: str) -> str:
        import re
        missing = sorted({m for m in re.findall(r"\{\{([^{}]+)\}\}", text) if m.strip() not in tokens})
        if missing:
            raise SystemExit(f"{rel(notes_path)}: unknown value key(s): {', '.join(missing)} (see --list-values)")
        return re.sub(r"\{\{([^{}]+)\}\}", lambda m: tokens[m.group(1).strip()], text)
    if head.strip():
        out[head_idx] = fill(head.strip()) + "\n"
    else:
        del out[head_idx]
    if tail.strip():
        w(fill(tail.strip()) + "\n")
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "gpu_comparison.md"))
    ap.add_argument("--learned-dir", default=str(ROOT / "results" / "learned_severity"))
    ap.add_argument("--deep-dir", default=str(ROOT / "results" / "deep"))
    ap.add_argument("--main-rq2", default=str(ROOT / "results" / "rq2_per_image.csv"),
                    help="per-image file of the main experiment (reference row [M], synthetic)")
    ap.add_argument("--main-real-dir", default=str(ROOT / "results" / "real"),
                    help="folder of the main experiment's real-photo CSV files (reference row [M])")
    ap.add_argument("--committed-ref", default="b96286f", help="git ref of the committed results (reference row [C])")
    ap.add_argument("--notes", default=str(ROOT / "docs" / "GPU_COMPARISON_NOTES.md"),
                    help="hand-written text placed before and after the tables (split at '<!-- TABLES -->')")
    ap.add_argument("--list-values", action="store_true",
                    help="print the value keys that the hand-written text may use as {{key}} and exit")
    args = ap.parse_args(argv)
    text = build(args)
    if args.list_values:
        print(text)
        return 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(f"[gpu_comparison] wrote {out} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
