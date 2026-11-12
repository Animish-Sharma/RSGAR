#!/usr/bin/env python3
r"""Tune and validate ``rsgar.real_severity_target`` on **synthetic calibration pairs only**.

Run with the project environment (CPU; at most ``--workers`` processes, one thread each)::

    .venv/bin/python scripts/tune_real_severity_target.py                    # tune + check, ~10 min
    .venv/bin/python scripts/tune_real_severity_target.py --n-tune 24 --n-check 24 --out /tmp/x   # smoke run

Question answered: computed on a *perturbed* synthetic pair ``(I, T~)`` - ``T~`` = ``T`` misaligned, re-exposed,
colour-shifted, noisy and JPEG-coded the way a captured transmission differs from the transmission inside the
mixture - how close is the real-pair target to the pair target ``pair_severity_target(I, T)`` of the
*unperturbed* pair (the synthetic ground truth of the scale)?  Nothing else is read: no real photograph, no
synthetic test image.

Data
====
``data/synthetic/calib`` (1500 pairs of 256 x 256, 429 of them reflection-free).  Two disjoint random sets of
images (seed ``--seed``): a **tuning set** (``--n-tune``) on which every choice is made, and a **check set**
(``--n-check``) with its own perturbation draws, on which the chosen recipe is reported once.

Perturbations of ``T`` (per image, seeded; ``I`` is left untouched)
===================================================================
* ``geo``: global similarity - rotation U(-0.5, 0.5) degrees, scale U(0.995, 1.005), translation U(-3, 3) px in x
  and in y (sub-pixel, bilinear) - plus a smooth local displacement field (5 x 5 random grid, bicubic up-sampled)
  of peak amplitude U(0, 2) px that no global registration can undo (``LOCAL_AMP_MAX``: matched to the residual
  misalignment measured on Nature-*train* pairs after registration; see the constant).
* ``photo``: exposure gain in linear light, log-uniform in [0.8, 1.25]; white-balance gains U(0.93, 1.07) per
  channel; black-level offset U(-0.01, 0.01) (encoded); Gaussian noise sigma = 1/255; JPEG quality U{85..95}.
* ``both``: ``geo`` then ``photo`` (the tuning objective).  ``none``: the unperturbed pair (faithfulness check).

Metrics (per image, over the interior - an 8 px border is excluded - then averaged over images)
===============================================================================================
PLCC and SROCC (images with a non-constant target), RMSE, AUROC of ``truth >= 0.60`` (images with high pixels),
recall of ``truth >= 0.60`` at ``estimate >= 0.60``, false-positive rate ``estimate > 0.17`` among ``truth < 0.10``
(the project's ``FP_clean``), mean bias.  **Objective of every choice: the mean per-image RMSE on the ``both``
perturbation of the tuning set** (lower is better; RMSE because the target must be right in absolute value, the
operators use the value).

Steps (greedy, in the order of the recipe; each step keeps the best setting of the previous ones)
==================================================================================================
0. naive: ``pair_severity_target(I, T~)`` - what the project computed on real pairs so far;
1. + global registration (none / ECC affine / SIFT-then-ECC);
2. + photometric fit (mode x space x upper trim quantile);
3. + shift-tolerant positive residual and SSIM (shift radius x residual blur x residual channel);
4. + gradient test with a max-filtered transmission gradient (tolerance radius);
5. check set: the chosen recipe against the naive target, all perturbation types.

Outputs: ``<out>/target_tuning.json`` (every setting of every step with its metrics) and
``<out>/target_tuning.md``.
"""

from __future__ import annotations

import argparse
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

CALIB = ROOT / "data" / "synthetic" / "calib"
DEFAULT_OUT = ROOT / "results" / "real_severity"
BORDER = 8
TAU_HIGH, CLEAN_THR, FP_THR = 0.60, 0.10, 0.17
PERTURBATIONS = ("none", "geo", "photo", "both")
MIN_AVAILABLE_MB = 2000
# Peak amplitude of the smooth local displacement field.  Matched to the residual misalignment that
# phase correlation finds in 48 x 48 blocks of 30 Nature-*train* pairs after this module's global registration
# (median 0.25 px, 90th percentile 0.85 px, 95th 1.3 px, one pair with a 90th percentile of 3.8 px): a field with
# peak U(0, 2) px has a median displacement well below 1 px and a tail of 2-3 px.  Only the capture statistics
# of training photographs were used, no target or label of any real pair.
LOCAL_AMP_MAX = 2.0


def available_mb() -> Optional[float]:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def wait_for_memory(min_mb: float = MIN_AVAILABLE_MB) -> None:
    while True:
        mb = available_mb()
        if mb is None or mb >= min_mb:
            return
        print(f"[memory] {mb:.0f} MB available < {min_mb:.0f} MB; sleeping 60 s", flush=True)
        time.sleep(60)


# --------------------------------------------------------------------------
# perturbations
# --------------------------------------------------------------------------
def perturb(t: np.ndarray, kind: str, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    """``T~`` and the parameters that made it (``t``: float RGB in [0,1], H x W x 3)."""
    import cv2

    from rsgar.real_severity_target import linear_to_srgb, srgb_to_linear
    h, w = t.shape[:2]
    out = t.astype(np.float32)
    info: Dict[str, Any] = {"kind": kind}
    if kind in ("geo", "both"):
        th = np.deg2rad(rng.uniform(-0.5, 0.5))
        sc = rng.uniform(0.995, 1.005)
        tx, ty = rng.uniform(-3.0, 3.0, 2)
        c = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
        A = sc * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        tvec = c - A @ c + np.array([tx, ty])
        amp = rng.uniform(0.0, LOCAL_AMP_MAX)
        fx = cv2.resize(rng.standard_normal((5, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        fy = cv2.resize(rng.standard_normal((5, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        s = max(float(np.abs(fx).max()), float(np.abs(fy).max()), 1e-6)
        fx, fy = fx / s * amp, fy / s * amp
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        mx = A[0, 0] * gx + A[0, 1] * gy + tvec[0] + fx
        my = A[1, 0] * gx + A[1, 1] * gy + tvec[1] + fy
        out = cv2.remap(out, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT)
        info.update({"rotation_deg": float(np.rad2deg(th)), "scale": float(sc), "tx": float(tx), "ty": float(ty),
                     "local_amplitude_px": float(amp)})
    if kind in ("photo", "both"):
        e = float(np.exp(rng.uniform(np.log(0.8), np.log(1.25))))
        wb = rng.uniform(0.93, 1.07, 3)
        off = float(rng.uniform(-0.01, 0.01))
        lin = srgb_to_linear(out) * (e * wb)[None, None]
        enc = np.clip(linear_to_srgb(np.clip(lin, 0, 1)) + off + rng.normal(0.0, 1.0 / 255.0, out.shape), 0, 1)
        q = int(rng.integers(85, 96))
        u8 = np.clip(np.rint(enc * 255.0), 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        dec = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        out = dec.astype(np.float32) / 255.0
        info.update({"exposure": e, "white_balance": wb.tolist(), "offset": off, "jpeg_quality": q})
    return np.ascontiguousarray(out, np.float32), info


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def image_metrics(est: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    from scipy.stats import pearsonr, spearmanr

    from rsgar.evaluation.metrics import auroc
    b = (slice(BORDER, -BORDER), slice(BORDER, -BORDER))
    e = est[b].astype(np.float64).ravel()
    t = truth[b].astype(np.float64).ravel()
    out = {"RMSE": float(np.sqrt(np.mean((e - t) ** 2))), "bias": float(np.mean(e - t)), "est_mean": float(e.mean()),
           "truth_mean": float(t.mean())}
    if t.std() > 1e-6 and e.std() > 1e-6:
        out["PLCC"] = float(pearsonr(e[::2], t[::2])[0])
        out["SROCC"] = float(spearmanr(e[::2], t[::2])[0])
    else:
        out["PLCC"] = out["SROCC"] = float("nan")
    hi = t >= TAU_HIGH
    out["AUROC_high"] = auroc(e[::2], hi[::2]) if 0 < hi.sum() < hi.size else float("nan")
    out["recall_high"] = float((e[hi] >= TAU_HIGH).mean()) if hi.any() else float("nan")
    clean = t < CLEAN_THR
    out["FP_clean"] = float((e[clean] > FP_THR).mean()) if clean.any() else float("nan")
    out["n_high"], out["n_clean"] = int(hi.sum()), int(clean.sum())
    return out


def aggregate(rows: Sequence[Mapping[str, float]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_images": len(rows)}
    for k in ("PLCC", "SROCC", "RMSE", "AUROC_high", "recall_high", "FP_clean", "bias", "est_mean", "truth_mean"):
        v = np.asarray([r[k] for r in rows], np.float64)
        v = v[np.isfinite(v)]
        out[k] = float(v.mean()) if v.size else float("nan")
        out[f"n_{k}"] = int(v.size)
    # pooled-pixel rates (weighted by counts)
    nh = sum(r["n_high"] for r in rows)
    out["recall_high_pooled"] = (float(sum(r["recall_high"] * r["n_high"] for r in rows if r["n_high"]) / nh)
                                 if nh else float("nan"))
    nc = sum(r["n_clean"] for r in rows)
    out["FP_clean_pooled"] = (float(sum(r["FP_clean"] * r["n_clean"] for r in rows if r["n_clean"]) / nc)
                              if nc else float("nan"))
    return out


# --------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------
_CACHE: Dict[str, Any] = {}


def _init() -> None:
    import cv2
    cv2.setNumThreads(1)
    try:
        from threadpoolctl import threadpool_limits
        _CACHE["limit"] = threadpool_limits(limits=1)
    except Exception:
        pass


def load_case(sid: str, kind: str, seed: int) -> Dict[str, Any]:
    from rsgar.physics_synthesis import read_image
    from rsgar.severity_target import pair_severity_target
    key = (sid, kind, seed)
    if key in _CACHE:
        return _CACHE[key]
    d = CALIB / sid
    i, t = read_image(d / "mixture.png"), read_image(d / "transmission.png")
    rng = np.random.default_rng([seed, int(sid), PERTURBATIONS.index(kind)])
    tp, info = (t, {"kind": "none"}) if kind == "none" else perturb(t, kind, rng)
    case = {"I": i, "T": t, "Tp": tp, "info": info, "truth": pair_severity_target(i, t)}
    if len(_CACHE) > 64:
        for k in [k for k in _CACHE if k != "limit"][:32]:
            del _CACHE[k]
    _CACHE[key] = case
    return case


def evaluate_setting(task) -> Dict[str, Any]:
    """One image x one perturbation x a list of settings -> metrics per setting."""
    sid, kind, seed, settings = task
    from rsgar import real_severity_target as RT
    from rsgar.severity_target import pair_severity_target
    case = load_case(sid, kind, seed)
    i, tp, truth = case["I"], case["Tp"], case["truth"]
    res = []
    reg_cache: Dict[Any, Any] = {}
    pho_cache: Dict[Any, Any] = {}
    term_cache: Dict[Any, Dict] = {}
    for st in settings:
        t0 = time.perf_counter()
        rk = (st.get("register"), st.get("registration_method"), st.get("motion"))
        if rk not in reg_cache:
            if st.get("register"):
                reg_cache[rk] = RT.register_pair(i, tp, st.get("motion", "euclidean"),
                                                 max_linear_dev=st.get("max_linear_dev", 0.02),
                                                 method=st.get("registration_method", "auto"),
                                                 highpass_sigma=st.get("highpass_sigma", 8.0))
            else:
                reg_cache[rk] = {"transmission": tp.astype(np.float64), "valid": np.ones(tp.shape[:2], bool),
                                 "accepted": False, "warp": np.eye(2, 3)}
        reg = reg_cache[rk]
        pk = rk + (st.get("photometric", "none"), st.get("photometric_space", "linear"), st.get("trim_lo", 0.05),
                   st.get("trim_hi", 0.5))
        if pk not in pho_cache:
            pho_cache[pk] = RT.fit_photometric(i, reg["transmission"], reg["valid"], st.get("photometric", "none"),
                                               st.get("photometric_space", "linear"), st.get("trim_lo", 0.05),
                                               st.get("trim_hi", 0.5))
        tc = pho_cache[pk]["transmission"]
        if st.get("terms", "pair") == "pair":
            est = pair_severity_target(i, tc)
        else:
            est, _ = RT.tolerant_terms(i, tc, shift_radius=st["shift_radius"], veil_mode=st["veil_mode"],
                                       residual_sigma=st.get("residual_sigma", 2.0),
                                       residual_channel=st.get("residual_channel", "max"),
                                       maxrf_tolerance=st.get("maxrf_tolerance", 0),
                                       cache=term_cache.setdefault(pk, {}))
        m = image_metrics(est, truth)
        m["seconds"] = time.perf_counter() - t0
        m["reg_accepted"] = int(bool(reg["accepted"]))
        m["gain"] = pho_cache[pk]["gain"]
        res.append(m)
    return {"id": sid, "kind": kind, "info": case["info"], "metrics": res}


def run(tasks: Sequence, workers: int, desc: str) -> List[Dict]:
    t0 = time.perf_counter()
    out = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool:
        for j, r in enumerate(pool.map(evaluate_setting, tasks, chunksize=2), 1):
            out.append(r)
            if j % 50 == 0 or j == len(tasks):
                print(f"[{desc}] {j}/{len(tasks)} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return out


def score_settings(ids: Sequence[str], kinds: Sequence[str], seed: int, settings: Sequence[Dict], workers: int,
                   desc: str) -> Dict[str, Dict[str, Any]]:
    """``{kind: {"per_setting": [aggregate per setting], "rows": ...}}``."""
    tasks = [(sid, kind, seed, list(settings)) for kind in kinds for sid in ids]
    res = run(tasks, workers, desc)
    out = {}
    for kind in kinds:
        rr = [r for r in res if r["kind"] == kind]
        per = []
        for j in range(len(settings)):
            agg = aggregate([r["metrics"][j] for r in rr])
            agg["seconds_per_image"] = float(np.mean([r["metrics"][j]["seconds"] for r in rr]))
            agg["registration_accept_rate"] = float(np.mean([r["metrics"][j]["reg_accepted"] for r in rr]))
            per.append(agg)
        out[kind] = {"per_setting": per, "infos": [{"id": r["id"], **r["info"]} for r in rr],
                     "gains": [r["metrics"][0]["gain"] for r in rr]}
    return out


def describe(st: Mapping[str, Any]) -> str:
    keys = [k for k in ("register", "registration_method", "motion", "photometric", "photometric_space", "trim_hi",
                        "terms", "shift_radius", "veil_mode", "residual_sigma", "residual_channel", "maxrf_tolerance")
            if k in st and not (k in ("residual_sigma", "residual_channel") and st.get("veil_mode") == "signed")]
    return ", ".join(f"{k}={st[k]}" for k in keys)


def best_index(per: Sequence[Mapping[str, Any]]) -> int:
    rm = [p["RMSE"] for p in per]
    return int(np.nanargmin(rm))


def fmt(v, d=3) -> str:
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}"


def score_final(out: Path, overrides: Mapping[str, Any], workers: int) -> int:
    with open(out / "target_tuning.json") as f:
        record = json.load(f)
    final = {**record["chosen"], **overrides}
    seed = int(record["argv"][record["argv"].index("--seed") + 1]) if "--seed" in record["argv"] else 20261112
    res_c = score_settings(record["check_ids"], PERTURBATIONS, seed + 1, [final], workers, "final-check")
    res_t = score_settings(record["tune_ids"], PERTURBATIONS, seed, [final], workers, "final-tune")
    record["final"] = {"setting": final, "overrides_of_chosen": dict(overrides),
                       "check": {k: v["per_setting"][0] for k, v in res_c.items()},
                       "tune": {k: v["per_setting"][0] for k, v in res_t.items()}}
    with open(out / "target_tuning.json", "w") as f:
        json.dump(record, f, indent=1, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else o)
    lines = ["", f"## Final recipe: {describe(final)}", "",
             f"Overrides of the greedy choice: {dict(overrides)}.", "",
             "| Set | Perturbation | PLCC | SROCC | RMSE | AUROC-high | recall-high | FP_clean | bias |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for setname in ("check", "tune"):
        for kind in PERTURBATIONS:
            p = record["final"][setname][kind]
            lines.append(f"| {setname} | {kind} | {fmt(p['PLCC'])} | {fmt(p['SROCC'])} | {fmt(p['RMSE'], 4)} | "
                         f"{fmt(p['AUROC_high'])} | {fmt(p['recall_high'])} | {fmt(p['FP_clean'])} | {fmt(p['bias'], 4)} |")
    with open(out / "target_tuning.md", "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--n-tune", type=int, default=150)
    ap.add_argument("--n-check", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--final", default=None, metavar="JSON",
                    help="score one final setting (overrides of the chosen one, e.g. '{\"shift_radius\": 2}') on the "
                         "check and tuning sets of an existing record and add it as record['final']")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wait_for_memory()
    if a.final:
        return score_final(out, json.loads(a.final), a.workers)
    t_start = time.perf_counter()

    ids = sorted(p.name for p in CALIB.iterdir() if (p / "meta.json").exists())
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(ids))
    tune_ids = sorted(ids[j] for j in perm[:a.n_tune])
    check_ids = sorted(ids[j] for j in perm[a.n_tune:a.n_tune + a.n_check])
    clean = {sid: bool(json.load(open(CALIB / sid / "meta.json")).get("clean", False)) for sid in tune_ids + check_ids}
    record: Dict[str, Any] = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/tune_real_severity_target.py", "argv": sys.argv[1:], "data": "data/synthetic/calib",
        "truth": "rsgar.severity_target.pair_severity_target(I, T) of the unperturbed pair",
        "objective": "mean per-image RMSE on the 'both' perturbation of the tuning set (lower is better)",
        "border_excluded_px": BORDER, "tune_ids": tune_ids, "check_ids": check_ids,
        "n_tune_reflection_free": int(sum(clean[s] for s in tune_ids)),
        "n_check_reflection_free": int(sum(clean[s] for s in check_ids)), "steps": []}

    def step(name: str, settings: List[Dict], kinds=("both",)) -> Dict:
        res = score_settings(tune_ids, kinds, a.seed, settings, a.workers, name)
        per = res["both"]["per_setting"]
        j = best_index(per)
        rec = {"step": name, "settings": settings, "results": {k: v["per_setting"] for k, v in res.items()},
               "chosen_index": j, "chosen": settings[j]}
        record["steps"].append(rec)
        print(f"[{name}] chosen: {describe(settings[j])}  RMSE {per[j]['RMSE']:.4f} PLCC {per[j]['PLCC']:.3f}", flush=True)
        for st, p in zip(settings, per):
            print(f"    {describe(st):110s} RMSE {p['RMSE']:.4f} PLCC {p['PLCC']:.3f} AUROC {p['AUROC_high']:.3f} "
                  f"FP {p['FP_clean']:.3f} bias {p['bias']:+.4f} reg {p['registration_accept_rate']:.2f} "
                  f"{p['seconds_per_image']:.2f}s", flush=True)
        return settings[j]

    # 0 + 1: naive and registration
    base = {"register": False, "photometric": "none", "terms": "pair"}
    reg_opts = [dict(base)] + [{**base, "register": True, "registration_method": m, "motion": mo, "highpass_sigma": 8.0}
                               for m, mo in (("ecc", "affine"), ("ecc", "euclidean"), ("auto", "euclidean"))]
    best = step("1_registration", reg_opts)
    # 2: photometric
    pho_opts = [dict(best)]
    for mode in ("gain", "gain_offset"):
        for space in ("linear", "encoded"):
            for th in ((0.2, 0.3, 0.5, 0.7, 0.9) if mode == "gain" else (0.2, 0.5, 0.9)):
                pho_opts.append({**best, "photometric": mode, "photometric_space": space, "trim_lo": 0.05,
                                 "trim_hi": th})
    best = step("2_photometric", pho_opts)
    # 3: tolerant residual / SSIM (location term untouched: maxrf_tolerance = 0)
    tol_opts = [dict(best)]
    for k in (0, 1, 2, 3):
        tol_opts.append({**best, "terms": "tolerant", "shift_radius": k, "veil_mode": "signed", "maxrf_tolerance": 0})
        for vm in ("positive", "min"):
            for sg in (1.0, 2.0):
                for ch in ("max", "luma"):
                    tol_opts.append({**best, "terms": "tolerant", "shift_radius": k, "veil_mode": vm,
                                     "residual_sigma": sg, "residual_channel": ch, "maxrf_tolerance": 0})
    best = step("3_tolerant_residual", tol_opts)
    # 4: gradient test
    base_tol = best if best.get("terms") == "tolerant" else {**best, "terms": "tolerant", "shift_radius": 0,
                                                              "veil_mode": "signed"}
    grad_opts = [dict(best)] + [{**base_tol, "maxrf_tolerance": r} for r in (1, 2, 3)]
    best = step("4_gradient_test", grad_opts)
    record["chosen"] = best

    # 5: check set, every perturbation, naive vs chosen (and the cumulative chain of the chosen steps)
    chain = [dict(base)] + [s["chosen"] for s in record["steps"]]
    names = ["0_naive_pair_target"] + [s["step"] for s in record["steps"]]
    res = score_settings(check_ids, PERTURBATIONS, a.seed + 1, chain, a.workers, "check")
    record["check"] = {"settings": chain, "names": names,
                       "results": {k: v["per_setting"] for k, v in res.items()},
                       "gains_both": res["both"]["gains"], "perturbations_both": res["both"]["infos"]}
    # the same chain on the tuning set for the 'before/after each step' table
    res_t = score_settings(tune_ids, PERTURBATIONS, a.seed, chain, a.workers, "tune-chain")
    record["tune_chain"] = {"names": names, "results": {k: v["per_setting"] for k, v in res_t.items()}}
    record["wall_time_s"] = time.perf_counter() - t_start
    with open(out / "target_tuning.json", "w") as f:
        json.dump(record, f, indent=1, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else o)

    lines = ["# Real-pair severity target: tuning and check on synthetic calibration pairs", "",
             f"Created {record['created']}. Truth: `pair_severity_target(I, T)` of the unperturbed pair. "
             f"Tuning set {len(tune_ids)} calibration images ({record['n_tune_reflection_free']} reflection-free), "
             f"check set {len(check_ids)} other images ({record['n_check_reflection_free']} reflection-free) with "
             f"their own perturbation draws. Objective of every choice: {record['objective']}. "
             f"An {BORDER} px border is excluded.", "",
             f"Chosen recipe: {describe(best)}.", ""]
    for setname, block in (("check set", record["check"]), ("tuning set", record["tune_chain"])):
        lines += [f"## Before / after each step, {setname}", "",
                  "| Perturbation | Step | PLCC | SROCC | RMSE | AUROC-high | recall-high | FP_clean | bias |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for kind in PERTURBATIONS:
            for nm, p in zip(block["names"], block["results"][kind]):
                lines.append(f"| {kind} | {nm} | {fmt(p['PLCC'])} | {fmt(p['SROCC'])} | {fmt(p['RMSE'], 4)} | "
                             f"{fmt(p['AUROC_high'])} | {fmt(p['recall_high'])} | {fmt(p['FP_clean'])} | "
                             f"{fmt(p['bias'], 4)} |")
        lines.append("")
    lines += ["## Every setting tried (tuning set, `both` perturbation)", ""]
    for s in record["steps"]:
        lines += [f"### {s['step']}", "", "| Setting | PLCC | RMSE | AUROC-high | FP_clean | bias | s / image |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for j, (st, p) in enumerate(zip(s["settings"], s["results"]["both"])):
            mark = " **(chosen)**" if j == s["chosen_index"] else ""
            lines.append(f"| {describe(st)}{mark} | {fmt(p['PLCC'])} | {fmt(p['RMSE'], 4)} | {fmt(p['AUROC_high'])} | "
                         f"{fmt(p['FP_clean'])} | {fmt(p['bias'], 4)} | {fmt(p['seconds_per_image'], 2)} |")
        lines.append("")
    (out / "target_tuning.md").write_text("\n".join(lines) + "\n")
    print(f"[done] {record['wall_time_s'] / 60:.1f} min; wrote {out / 'target_tuning.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
