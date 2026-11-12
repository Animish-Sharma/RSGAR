#!/usr/bin/env python3
r"""Evaluate the learned severity estimator (plan step 10) against the classical RSGAR estimator.

Run with the GPU environment (it needs PyTorch; the network itself runs on the **CPU** inside the worker
processes, one thread each, so this script does not touch the GPU)::

    .venv-gpu/bin/python scripts/eval_learned_severity.py --parts select        # operating point, calib only
    .venv-gpu/bin/python scripts/eval_learned_severity.py --parts severity sir2 synthetic real summary
    .venv-gpu/bin/python scripts/eval_learned_severity.py --parts real summary --sir2-every 3   # SIR2 subset
    .venv-gpu/bin/python scripts/eval_learned_severity.py --limit 4 --out-dir /tmp/smoke --split /tmp/smoke/split.json \
        --model /tmp/smoke/severity_unet.pt                                      # smoke run of everything

Parts (``--parts``, default: all, in this order)
================================================
``select``     Operating point of the learned map, **on the calibration split only** – the held-out validation
               sources of ``split.json`` (sources the network was not trained on).  Grid ``severity_floor`` x
               ``dcp_power`` (:data:`GRID_FLOORS` x :data:`GRID_POWERS`, the grid of
               ``scripts/run_rq_experiments.py``; high operator of the base config), base config
               ``configs/estimator_upgrades_pair.yaml``, rule ``rsgar.tuning.select_operating_point`` exactly as
               the project uses it (3 source-grouped folds, mean low-severity loss <= 1 dB and tail share <=
               ``tuning.max_tail_share`` in every fold, then the highest mean PSNR).  As in stage 0 of
               ``run_rq_experiments.py`` the rule sees the images **with a reflection** only (``meta.json``:
               ``clean == false``): a reflection-free image has an input PSNR at the cap of 100 dB, so any change
               of it costs about 50 dB and a mean over such images measures nothing but that.  The grid is still
               run on every validation image and the rule's outcome on all of them is kept in the record
               (``all_validation_images``; ``--select-include-clean`` makes that the deciding one).
               ``RSGAR.restore`` does not
               apply ``severity_floor`` to a ``severity_override``, so the floor is applied to the learned map
               before it is handed over (``rsgar.learned_severity.apply_severity_floor``, the same formula).
               With ``--candidates NAME=MODEL[:TRAIN_DIR] ...`` several trained variants are put through the
               same grid and the variant whose selected setting ranks first (admissible before fallback, then
               the higher mean validation PSNR) is chosen; ``--promote`` then copies its model to ``--model``
               and its training record to ``--out-dir``.  ``--classical-grid`` also runs the classical
               estimator through the grid on the same images, **for the record only**: the classical arm of
               every evaluation uses the base config's own operating point.  Writes ``operating_point.json``
               and ``operating_point_rows.csv``.
``severity``   Severity-map quality on ``data/synthetic/test``: learned map and classical estimate
               (``RSGAR(cfg).estimate_severity(I).S``, i.e. the map the pipeline computes before its
               ``severity_floor``) against two references – the pair target
               ``pair_severity_target(I, T)`` and the legacy oracle (``severity_rel`` for PLCC / SROCC,
               ``severity_abs`` for everything else, as ``run_rq_experiments.severity_reference`` does).
               Metrics: ``rsgar.evaluation.metrics.severity_metrics`` (PLCC, SROCC, RMSE, AUROC_high, IoU,
               FP_clean) plus ``recall_high``.  Writes ``severity_metrics_synthetic.csv``.
``sir2``       Correlation of the learned and the classical map with the blurred captured reflection layer
               ``G_sigma * ||R||_2 / sqrt(3)`` of SIR2 triplets, with the functions and the image selection of
               ``scripts/validate_severity_target.py`` (``--sir2-corr-n`` triplets, default 40; 0 = all).
               Writes ``sir2_absR_correlation.csv``.
``synthetic``  Restoration on ``data/synthetic/test`` (256 x 256).  Writes ``restoration_synthetic_per_image.csv``.
``real``       Restoration on ``data/real`` through ``rsgar.real_data`` (``--max-side 512``), metrics of
               ``scripts/run_real_eval.py`` (its ``score`` function is imported).  Writes
               ``restoration_real_per_image.csv`` and ``severity_metrics_real.csv``.
``summary``    Reads the CSV files and writes ``summary.json`` and ``summary.md``.

Arms
====
=============================  ==============================================================================
``input``                      the mixture, unchanged
``rsgar_classical``            ``restore(I, severity=sev)``: the classical estimate at the base config's own
                               operating point (its ``severity_floor`` and ``dcp_power``; nothing is re-tuned)
``rsgar_learned``              ``restore(I, severity=sev, severity_override=floor(S_learned), rcfg_override=op)``
                               at the operating point chosen by ``select``
``rsgar_oracle``               ``restore(I, severity=sev, severity_override=S_ref)`` with the reference severity of
                               the config's ``severity.target`` – for ``pair`` this is ``pair_severity_target(I,
                               T)``, on synthetic and on real pairs alike (``run_rq_experiments.severity_reference``)
``rsgar_oracle_legacy``        synthetic only: the same with the stored ``severity_abs`` (the oracle of
                               ``scripts/diagnose_oracle_gap.py``)
``rsgar_learned_standalone``   synthetic only: ``restore(I, severity_override=...)`` without the classical feature
                               pass (``severity=None``), i.e. what a pipeline without the classical estimator does
``rsgar_learned_base_op``      the learned map at the *classical* arm's operating point (the base config's
                               ``severity_floor`` applied to the map, its ``dcp_power``) – the two estimators at
                               one and the same setting, so the difference is the map alone (a control, not
                               the selected setting)
=============================  ==============================================================================

``severity=sev`` is passed in every arm, as the existing scripts do for their oracle rows, so that all arms
share the preprocessing and the edge-blur feature behind the structure maps and differ in the severity map
(and, for the learned arm, the operating point) only.

Definitions
===========
* Severity strata: ``rsgar.evaluation.metrics.regime_masks`` – low ``S < 0.25``, medium ``0.25 <= S < 0.60``,
  high ``S >= 0.60`` – of the reference map.
* ``recall_high``: share of the pixels with reference ``>= 0.60`` whose estimate is ``>= 0.60`` (NaN for an
  image without such pixels; ``n_high`` / ``n_high_hit`` are the counts, for pooled rates).
* ``FP_clean``: ``rsgar.evaluation.metrics.clean_fp_rate`` – share of the pixels with reference ``< 0.10``
  whose estimate is ``> 0.17``, on the 2-pixel grid of ``severity_metrics`` (``n_clean`` / ``n_clean_fp``:
  full-resolution counts).
* Reflection mask of the masked metrics: ``|I - T| > 5/255`` in any channel
  (``rsgar.evaluation.metrics.reflection_mask``).

Calibration provenance
======================
The classical arms use the packaged calibration (``src/rsgar/severity/default_calibration.json`` and its
joblib files).  Because that calibration may be replaced while this script runs, every part hashes the
files at its start, copies them to ``models/calibration_snapshots/<sha>/`` (verified against the hashes),
loads the classical estimator **from that copy**, and hashes the packaged files again at its end.  The
record (``run_info.json``) says whether the calibration is the old one (identical to ``git show
HEAD:src/rsgar/severity/default_calibration.json``) or a new one, and whether the packaged files changed
during the part; a part is always internally consistent because of the copy.

Resource limits: at most 2 worker processes, one thread each; a wait while ``MemAvailable`` is below
2000 MB before every part.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):       # one thread per worker process
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rsgar.config import load_config  # noqa: E402
from rsgar.evaluation import metrics as M  # noqa: E402

PARTS = ("select", "severity", "sir2", "synthetic", "real", "summary")
MAX_WORKERS_CAP = 2
MIN_AVAILABLE_MB = 2000
DEFAULT_OUT = ROOT / "results" / "learned_severity"
DEFAULT_MODEL = ROOT / "models" / "severity_unet.pt"
DEFAULT_CONFIG = ROOT / "configs" / "estimator_upgrades_pair.yaml"
CALIB_DIR = ROOT / "data" / "synthetic" / "calib"
TEST_DIR = ROOT / "data" / "synthetic" / "test"
REAL_DIR = ROOT / "data" / "real"
PACKAGED_CAL_DIR = ROOT / "src" / "rsgar" / "severity"
PACKAGED_CAL_JSON = PACKAGED_CAL_DIR / "default_calibration.json"
SNAPSHOT_ROOT = ROOT / "models" / "calibration_snapshots"
DEFAULT_MAX_SIDE = 512
TAU1, TAU2 = 0.25, 0.60

GRID_FLOORS = (0.0, 0.1, 0.2, 0.3, 0.4)        # TUNE_FLOORS of scripts/run_rq_experiments.py
GRID_POWERS = (1.0, 2.0)                       # TUNE_POWERS
TUNE_FOLDS = 3
TUNE_MAX_LOW_LOSS = 1.0

INPUT, CLASSICAL, LEARNED, ORACLE = "input", "rsgar_classical", "rsgar_learned", "rsgar_oracle"
ORACLE_LEGACY, LEARNED_ALONE = "rsgar_oracle_legacy", "rsgar_learned_standalone"
LEARNED_BASE = "rsgar_learned_base_op"
MAIN_ARMS = (INPUT, CLASSICAL, LEARNED, ORACLE)
SYNTH_ARMS = MAIN_ARMS + (ORACLE_LEGACY, LEARNED_ALONE, LEARNED_BASE)
ARM_LABELS = {INPUT: "Input unchanged", CLASSICAL: "RSGAR, classical estimator", LEARNED: "RSGAR, learned map",
              ORACLE: "RSGAR, oracle severity (pair target)", ORACLE_LEGACY: "RSGAR, oracle severity (legacy map)",
              LEARNED_ALONE: "RSGAR, learned map, no classical feature pass",
              LEARNED_BASE: "RSGAR, learned map at the classical operating point"}

REAL_METRICS = ("PSNR", "SSIM", "PSNR_masked", "SSIM_masked", "SI", "NCC", "LMSE", "PSNR_outside", "SSIM_outside")
REAL_INFO = ("H", "W", "native_H", "native_W", "scale", "has_reflection", "mask_pixels", "mask_fraction", "runtime_s")
REAL_FIELDS = ("method", "dataset", "subset", "image_id", "collection", "image", "scene") + REAL_METRICS + REAL_INFO
REGION_KEYS = tuple(f"{m}_{k}" for k in ("low", "med", "high") for m in ("PSNR", "SSIM", "EPI", "NCC", "RSR"))
SYNTH_FIELDS = (("method", "dataset", "subset", "image_id", "source", "clean", "negative_kind")
                + REAL_METRICS + REGION_KEYS + ("PSNR_low_legacy", "PSNR_med_legacy", "PSNR_high_legacy",
                                                "frac_low", "frac_med", "frac_high", "mask_pixels", "mask_fraction",
                                                "runtime_s"))
SEV_METRICS = ("PLCC", "SROCC", "RMSE", "AUROC_high", "IoU_low", "IoU_med", "IoU_high", "mIoU", "FP_clean",
               "recall_high")
SEV_FIELDS = (("dataset", "subset", "image_id", "source", "clean", "negative_kind", "estimator", "reference")
              + SEV_METRICS + ("bias", "est_mean", "ref_mean", "n_high", "n_high_hit", "n_clean", "n_clean_fp",
                               "n_pixels"))
SIR2_FIELDS = ("dataset", "subset", "image_id", "scene", "estimator", "sigma", "plcc", "spearman", "est_mean",
               "reflection_mean", "H", "W")
SELECT_FIELDS = ("estimator", "image", "source", "config", "severity_floor", "dcp_power", "PSNR", "PSNR_low",
                 "PSNR_med", "PSNR_high", "PSNR_masked")
LOWER_IS_BETTER = ("LMSE", "RMSE", "FP_clean")


# ==========================================================================
# small helpers
# ==========================================================================
def available_mb() -> Optional[float]:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def wait_for_memory(what: str, min_mb: float = MIN_AVAILABLE_MB, poll_s: float = 60.0) -> float:
    """Block while ``MemAvailable`` is below ``min_mb`` (checked every ``poll_s`` seconds)."""
    waited = 0.0
    while True:
        mb = available_mb()
        if mb is None or mb >= min_mb:
            return waited
        print(f"[memory] {mb:.0f} MB available < {min_mb:.0f} MB before '{what}'; sleeping {poll_s:.0f} s",
              flush=True)
        time.sleep(poll_s)
        waited += poll_s


def sha256_file(path: os.PathLike) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _finite(v) -> bool:
    try:
        return v is not None and v != "" and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _clean_json(o):
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(_clean_json(obj), f, indent=1)
    tmp.replace(path)


def read_json(path: Path, default=None):
    if not Path(path).is_file():
        return default
    with open(path) as f:
        return json.load(f)


def read_csv(path: Path) -> List[Dict[str, Any]]:
    """Rows of a CSV file; numeric strings become floats, empty strings NaN."""
    if not Path(path).is_file():
        return []
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                if k in ("method", "dataset", "subset", "image_id", "image", "collection", "scene", "source",
                         "estimator", "reference", "negative_kind", "config"):
                    row[k] = v
                elif v == "" or v is None:
                    row[k] = float("nan")
                else:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
            out.append(row)
    return out


class CsvSink:
    """Incremental CSV writer (rows are flushed as they arrive, so a long part leaves a usable file)."""

    def __init__(self, path: Path, fields: Sequence[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.n = path, 0
        self._f = open(path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=list(fields), extrasaction="ignore")
        self._w.writeheader()

    def write(self, rows: Iterable[Mapping]) -> None:
        for r in rows:
            self._w.writerow({k: ("" if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()})
            self.n += 1
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def clamp_workers(n: int) -> int:
    return max(1, min(int(n), MAX_WORKERS_CAP))


# ==========================================================================
# calibration provenance
# ==========================================================================
def packaged_calibration_hashes() -> Dict[str, Optional[str]]:
    """SHA-256 of the packaged calibration JSON and of every joblib file next to it."""
    files = [PACKAGED_CAL_JSON] + sorted(PACKAGED_CAL_DIR.glob("*.joblib"))
    return {f.name: sha256_file(f) for f in files}


def head_calibration_sha() -> Optional[str]:
    """SHA-256 of ``git show HEAD:src/rsgar/severity/default_calibration.json`` (``None`` without git)."""
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:src/rsgar/severity/default_calibration.json"],
                             capture_output=True, timeout=30)
        if out.returncode != 0:
            return None
        return hashlib.sha256(out.stdout).hexdigest()
    except Exception:
        return None


def calibration_status(json_sha: Optional[str], head_sha: Optional[str]) -> str:
    if json_sha is None:
        return "missing"
    if head_sha is None:
        return "unknown (git HEAD version not available)"
    return "old (identical to git HEAD)" if json_sha == head_sha else "new (differs from git HEAD)"


def snapshot_calibration(retries: int = 5) -> Tuple[Path, Dict[str, Any]]:
    """Copy the packaged calibration to ``models/calibration_snapshots/<sha16>/`` and return ``(path of the
    copied JSON, start record)``.  The copy is accepted only when the packaged files hash the same before
    and after it and the copies hash like the originals (a calibration being replaced meanwhile is retried)."""
    for _ in range(retries):
        before = packaged_calibration_hashes()
        if before.get(PACKAGED_CAL_JSON.name) is None:
            raise SystemExit(f"packaged calibration not found: {PACKAGED_CAL_JSON}")
        dst = SNAPSHOT_ROOT / before[PACKAGED_CAL_JSON.name][:16]
        dst.mkdir(parents=True, exist_ok=True)
        for name in before:
            if sha256_file(dst / name) != before[name]:
                shutil.copyfile(PACKAGED_CAL_DIR / name, dst / name)
        copied = {name: sha256_file(dst / name) for name in before}
        if copied == before and packaged_calibration_hashes() == before:
            head = head_calibration_sha()
            try:
                with open(dst / PACKAGED_CAL_JSON.name) as f:
                    cal_target = json.load(f).get("target")
            except (OSError, ValueError):
                cal_target = None
            return dst / PACKAGED_CAL_JSON.name, {
                "calibration_target": cal_target or "not recorded in the file (calibrations fitted before "
                                                    "severity.target existed used the legacy oracle)",
                "packaged_json": _rel(PACKAGED_CAL_JSON), "sha256_start": before,
                "json_sha256": before[PACKAGED_CAL_JSON.name], "git_head_json_sha256": head,
                "status": calibration_status(before[PACKAGED_CAL_JSON.name], head),
                "snapshot_used": _rel(dst), "time_start": datetime.datetime.now().isoformat(timespec="seconds"),
                "source_tree_sha256_start": source_tree_sha()}
        time.sleep(2.0)
    raise SystemExit("the packaged calibration kept changing while it was being copied; try again")


def finish_provenance(start: Dict[str, Any]) -> Dict[str, Any]:
    end = packaged_calibration_hashes()
    changed = end != start["sha256_start"]
    rec = {**start, "sha256_end": end, "changed_during_run": bool(changed),
           "time_end": datetime.datetime.now().isoformat(timespec="seconds")}
    if start.get("source_tree_sha256_start"):
        # the worker processes import the package when the part starts; an edit of src/rsgar after that does not
        # reach them, so the numbers of a part belong to the tree hashed at its start
        rec["source_tree_sha256_end"] = source_tree_sha()
        rec["source_tree_changed_during_run"] = rec["source_tree_sha256_end"] != start["source_tree_sha256_start"]
    if changed:
        rec["status_end"] = calibration_status(end.get(PACKAGED_CAL_JSON.name), start.get("git_head_json_sha256"))
        rec["flag"] = ("the packaged calibration was replaced while this part ran; its classical-estimator numbers "
                       "belong to the calibration recorded under sha256_start (the snapshot), not to the new one")
    return rec


def source_tree_sha() -> str:
    """One hash over the Python sources of the package (to see whether the pipeline code changed between parts
    or while a part ran; other work on the repository may edit ``src/rsgar`` at any time)."""
    h = hashlib.sha256()
    for p in sorted((ROOT / "src" / "rsgar").rglob("*.py")):
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def update_run_info(out_dir: Path, part: str, record: Mapping) -> None:
    info = read_json(out_dir / "run_info.json", {}) or {}
    info[part] = dict(record)
    write_json(out_dir / "run_info.json", info)


# ==========================================================================
# workers
# ==========================================================================
_STATE: Dict[str, Any] = {}


def _init_worker(cfg: Mapping, cal_json: str, models: Mapping[str, str]) -> None:
    """One classical pipeline (calibration from the snapshot) and the learned network(s), all on the CPU with one
    thread."""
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
    import torch
    torch.set_num_threads(1)
    from rsgar import learned_severity as LS
    from rsgar.pipeline import RSGAR
    from rsgar.severity.fusion import SeverityCalibration
    _STATE["cfg"] = cfg
    _STATE["model"] = RSGAR(cfg, SeverityCalibration.from_json(cal_json))
    _STATE["nets"] = {name: LS.load_severity_model(path, "cpu")[0] for name, path in models.items()}
    _STATE["LS"] = LS
    _STATE["datasets"] = {}


def _dataset(root: str):
    from rsgar.physics_synthesis import SyntheticReflectionDataset
    if root not in _STATE["datasets"]:
        _STATE["datasets"][root] = SyntheticReflectionDataset(root)
    return _STATE["datasets"][root]


def _predict(name: str, img: np.ndarray) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    s = _STATE["LS"].predict_severity(img, _STATE["nets"][name], "cpu")
    return s, time.perf_counter() - t0


def _floor(s: np.ndarray, floor: float) -> np.ndarray:
    return _STATE["LS"].apply_severity_floor(s, floor)


def op_override(op: Mapping) -> Dict:
    """Restoration override of an operating point (the floor is applied to the map, not by ``restore``)."""
    over = {"veil": {"dcp_power": float(op["dcp_power"])}}
    if op.get("high_operator"):
        over["high_operator"] = str(op["high_operator"])
    return over


def recall_high(est: np.ndarray, ref: np.ndarray) -> Tuple[float, int, int]:
    hi = ref >= TAU2
    n = int(hi.sum())
    hit = int((est[hi] >= TAU2).sum())
    return (hit / n if n else float("nan")), n, hit


def severity_row(est: np.ndarray, ref_rel: np.ndarray, ref_abs: np.ndarray) -> Dict[str, float]:
    """``severity_metrics`` of the project plus recall and the counts behind the pooled rates."""
    row = dict(M.severity_metrics(est, ref_rel, ref_abs, TAU1, TAU2))
    rec, n_high, n_hit = recall_high(est, ref_abs)
    clean = ref_abs < M.CLEAN_ORACLE_THR
    row.update({"recall_high": rec, "n_high": n_high, "n_high_hit": n_hit, "n_clean": int(clean.sum()),
                "n_clean_fp": int((est[clean] > M.CLEAN_FP_THR).sum()), "n_pixels": int(est.size),
                "bias": float(np.mean(est.astype(np.float64) - ref_abs)), "est_mean": float(est.mean()),
                "ref_mean": float(ref_abs.mean())})
    return row


# ---------------------------------------------------------------- select (calibration split only)
def task_select(args) -> List[Dict]:
    """One calibration image under every grid setting, for every candidate map (and the classical estimate).

    Rows in the format of ``rsgar.tuning.select_operating_point`` (``image``, ``source``, ``config``, ``PSNR``,
    ``PSNR_low``) with an ``estimator`` column; strata = ``regime_masks`` of the config's reference severity."""
    root, idx, grid, names, classical = args
    from rsgar.severity_target import pair_severity_target, severity_target_mode
    model = _STATE["model"]
    s = _dataset(root)[idx]
    img, t = s["mixture"], s["transmission"]
    ref = (pair_severity_target(img, t) if severity_target_mode(_STATE["cfg"]) == "pair" else s["severity_abs"])
    masks = M.regime_masks(ref)
    ident = {"image": s["id"], "source": str(s["meta"].get("transmission_source", s["id"]))}

    def quality(out):
        return {"PSNR": M.psnr(out, t), **{f"PSNR_{k}": M.psnr(out, t, m) for k, m in masks.items()},
                "PSNR_masked": M.masked_psnr(out, t, img)}
    rows = [{**ident, "estimator": INPUT, "config": "input", **quality(img)}]
    sev = model.estimate_severity(img)
    for name in names:
        s_l, _ = _predict(name, img)
        for gi, over in enumerate(grid):
            out = model.restore(img, severity=sev, severity_override=_floor(s_l, over["severity_floor"]),
                                rcfg_override=over).restored
            rows.append({**ident, "estimator": name, "config": gi, "severity_floor": over["severity_floor"],
                         "dcp_power": over["veil"]["dcp_power"], **quality(out)})
    if classical:
        for gi, over in enumerate(grid):
            out = model.restore(img, severity=sev, rcfg_override=over).restored
            rows.append({**ident, "estimator": "classical", "config": gi, "severity_floor": over["severity_floor"],
                         "dcp_power": over["veil"]["dcp_power"], **quality(out)})
    return rows


# ---------------------------------------------------------------- synthetic test split
def score_restoration(out: np.ndarray, target: np.ndarray, mixture: np.ndarray) -> Dict[str, float]:
    """The nine values of ``scripts/run_real_eval.py`` (its ``score`` function)."""
    import run_real_eval as RRE
    return RRE.score(np.clip(np.asarray(out, np.float32), 0.0, 1.0), target, mixture)


def task_synthetic(args) -> Dict[str, List[Dict]]:
    """Severity rows and / or restoration rows of one synthetic test image."""
    root, idx, op, do_sev, do_rest = args
    from rsgar.severity_target import pair_severity_target, severity_target_mode
    model, cfg = _STATE["model"], _STATE["cfg"]
    s = _dataset(root)[idx]
    img, t = s["mixture"], s["transmission"]
    meta = s["meta"]
    ident = {"dataset": "synthetic", "subset": Path(root).name, "image_id": s["id"],
             "source": str(meta.get("transmission_source", s["id"])), "clean": int(bool(meta.get("clean", False))),
             "negative_kind": str(meta.get("negative_kind") or "")}
    pair = pair_severity_target(img, t)
    legacy_abs, legacy_rel = s["severity_abs"], s["severity_rel"]
    t0 = time.perf_counter()
    sev = model.estimate_severity(img)
    t_est = time.perf_counter() - t0
    s_l, t_net = _predict("learned", img)
    floor_c = float(cfg["restoration"].get("severity_floor", 0.0))
    s_lf = _floor(s_l, op["severity_floor"])
    out: Dict[str, List[Dict]] = {"severity": [], "restoration": []}
    if do_sev:
        ests = {"classical": sev.S, "classical_floored": _floor(sev.S, floor_c), "learned": s_l,
                "learned_floored": s_lf}
        for ename, e in ests.items():
            out["severity"].append({**ident, "estimator": ename, "reference": "pair", **severity_row(e, pair, pair)})
            out["severity"].append({**ident, "estimator": ename, "reference": "legacy",
                                    **severity_row(e, legacy_rel, legacy_abs)})
    if do_rest:
        ref = pair if severity_target_mode(cfg) == "pair" else legacy_abs
        masks, masks_legacy = M.regime_masks(ref), M.regime_masks(legacy_abs)
        mask = M.reflection_mask(img, t)
        info = {**{f"frac_{k}": float(m.mean()) for k, m in masks.items()},
                "mask_pixels": int(mask.sum()), "mask_fraction": float(mask.mean())}
        over = op_override(op)

        def timed(fn):
            t1 = time.perf_counter()
            r = fn()
            return np.clip(np.asarray(r.restored, np.float32), 0, 1), time.perf_counter() - t1
        arms = {INPUT: (img, 0.0)}
        o, dt = timed(lambda: model.restore(img, severity=sev))
        arms[CLASSICAL] = (o, dt + t_est)
        o, dt = timed(lambda: model.restore(img, severity=sev, severity_override=s_lf, rcfg_override=over))
        arms[LEARNED] = (o, dt + t_net)
        o, dt = timed(lambda: model.restore(img, severity=sev, severity_override=ref))
        arms[ORACLE] = (o, dt)
        o, dt = timed(lambda: model.restore(img, severity=sev, severity_override=legacy_abs))
        arms[ORACLE_LEGACY] = (o, dt)
        o, dt = timed(lambda: model.restore(img, severity_override=s_lf, rcfg_override=over))
        arms[LEARNED_ALONE] = (o, dt + t_net)
        # the learned map at the base config's own operating point (no override: the config's dcp_power and
        # high operator; its floor applied to the map by hand because restore() does not floor an override)
        o, dt = timed(lambda: model.restore(img, severity=sev, severity_override=_floor(s_l, floor_c)))
        arms[LEARNED_BASE] = (o, dt + t_net)
        for name, (o, dt) in arms.items():
            row = {**ident, "method": name, **score_restoration(o, t, img), **M.regional_metrics(o, t, masks, img),
                   **{f"PSNR_{k}_legacy": M.psnr(o, t, m) for k, m in masks_legacy.items()}, **info,
                   "runtime_s": round(dt, 4)}
            out["restoration"].append(row)
    return out


# ---------------------------------------------------------------- SIR2 |R| correlation
def task_sir2(args) -> Dict[str, Any]:
    entry, max_side, sigmas, stride = args
    import validate_severity_target as VST
    from rsgar.physics_synthesis import oracle_severity
    from rsgar.real_data import load_pair
    from rsgar.severity_target import pair_severity_target
    rec = load_pair(entry, max_side)
    if rec.reflection is None:
        return {"image": rec.name, "subset": rec.subset, "skipped": "no reflection layer of matching size", "rows": []}
    sev = _STATE["model"].estimate_severity(rec.mixture)
    s_l, _ = _predict("learned", rec.mixture)
    ests = {"learned": s_l, "classical": sev.S, "pair_target": pair_severity_target(rec.mixture, rec.transmission),
            "legacy_oracle": oracle_severity(rec.mixture, rec.transmission, mode="absolute")}
    rows = []
    for sg in sigmas:
        ref = VST.reflection_magnitude(rec.reflection, sg)
        for name, e in ests.items():
            plcc, rho = VST.correlations(e, ref, stride)
            rows.append({"dataset": rec.dataset, "subset": rec.subset, "image_id": rec.name, "scene": rec.scene,
                         "estimator": name, "sigma": sg, "plcc": plcc, "spearman": rho, "est_mean": float(e.mean()),
                         "reflection_mean": float(ref.mean()), "H": int(e.shape[0]), "W": int(e.shape[1])})
    return {"image": rec.name, "subset": rec.subset, "skipped": None, "rows": rows}


# ---------------------------------------------------------------- real photographs
def task_real(args) -> Dict[str, Any]:
    entry, max_side, op = args
    from rsgar import real_data as RD
    from rsgar.severity_target import pair_severity_target
    model, cfg = _STATE["model"], _STATE["cfg"]
    try:
        rec = RD.load_pair(entry, max_side)
    except RD.SizeMismatch as err:
        return {"subset": entry.subset, "image": entry.name, "skipped": str(err), "rows": [], "severity": []}
    img, t = rec.mixture, rec.transmission
    mask = M.reflection_mask(img, t)
    h, w = img.shape[:2]
    ident = {"dataset": rec.dataset, "subset": rec.subset, "image_id": rec.name, "collection": rec.collection,
             "image": rec.name, "scene": rec.scene}
    info = {"H": h, "W": w, "native_H": rec.native_shape[0], "native_W": rec.native_shape[1],
            "scale": round(float(rec.scale), 6), "has_reflection": int(rec.reflection is not None),
            "mask_pixels": int(mask.sum()), "mask_fraction": float(mask.mean())}
    pair = pair_severity_target(img, t)
    t0 = time.perf_counter()
    sev = model.estimate_severity(img)
    t_est = time.perf_counter() - t0
    s_l, t_net = _predict("learned", img)
    s_lf = _floor(s_l, op["severity_floor"])
    over = op_override(op)

    def timed(fn):
        t1 = time.perf_counter()
        r = fn()
        return np.clip(np.asarray(r.restored, np.float32), 0, 1), time.perf_counter() - t1
    rows = [{**ident, "method": INPUT, **score_restoration(img, t, img), **info, "runtime_s": 0.0}]
    o, dt = timed(lambda: model.restore(img, severity=sev))
    rows.append({**ident, "method": CLASSICAL, **score_restoration(o, t, img), **info, "runtime_s": round(dt + t_est, 4)})
    o, dt = timed(lambda: model.restore(img, severity=sev, severity_override=s_lf, rcfg_override=over))
    rows.append({**ident, "method": LEARNED, **score_restoration(o, t, img), **info, "runtime_s": round(dt + t_net, 4)})
    o, dt = timed(lambda: model.restore(img, severity=sev, severity_override=pair))
    rows.append({**ident, "method": ORACLE, **score_restoration(o, t, img), **info, "runtime_s": round(dt, 4)})
    floor_c = float(cfg["restoration"].get("severity_floor", 0.0))
    o, dt = timed(lambda: model.restore(img, severity=sev, severity_override=_floor(s_l, floor_c)))
    rows.append({**ident, "method": LEARNED_BASE, **score_restoration(o, t, img), **info,
                 "runtime_s": round(dt + t_net, 4)})
    del o
    sident = {"dataset": rec.dataset, "subset": rec.subset, "image_id": rec.name, "source": rec.scene,
              "clean": "", "negative_kind": ""}
    srows = [{**sident, "estimator": n, "reference": "pair", **severity_row(e, pair, pair)}
             for n, e in (("classical", sev.S), ("classical_floored", _floor(sev.S, floor_c)), ("learned", s_l),
                          ("learned_floored", s_lf))]
    return {"subset": rec.subset, "image": rec.name, "skipped": None, "rows": rows, "severity": srows}


# ==========================================================================
# running a part
# ==========================================================================
def run_pool(task, tasks: Sequence, workers: int, initargs: Tuple, desc: str):
    """Yield the results of ``task`` over ``tasks`` in order (``workers`` processes, one thread each)."""
    t0 = time.perf_counter()
    n = len(tasks)

    def report(i):
        if i == 1 or i % 10 == 0 or i == n:
            el = time.perf_counter() - t0
            print(f"[{desc}] {i}/{n}  {el:.0f} s elapsed, about {el / i * (n - i):.0f} s left", flush=True)
    if workers <= 1:
        _init_worker(*initargs)
        for i, a in enumerate(tasks, 1):
            yield task(a)
            report(i)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=initargs) as pool:
            for i, res in enumerate(pool.map(task, tasks, chunksize=1), 1):
                yield res
                report(i)


def load_operating_point(path: Path) -> Dict[str, Any]:
    doc = read_json(path)
    if not doc or "chosen" not in doc:
        raise SystemExit(f"{path} not found or incomplete: run '--parts select' first (same --out-dir)")
    op = doc["chosen"]
    return {"severity_floor": float(op["severity_floor"]), "dcp_power": float(op["dcp_power"]),
            "high_operator": str(op.get("high_operator", "native"))}


def part_header(args, part: str, cfg: Mapping) -> Dict[str, Any]:
    return {"part": part, "argv": sys.argv[1:], "limit": args.limit or None, "workers": args.workers,
            "config": {"path": _rel(args.config), "sha256": sha256_file(args.config)},
            "model": {"path": _rel(args.model), "sha256": sha256_file(args.model)},
            "source_tree_sha256": source_tree_sha(),
            "classical_operating_point": {"severity_floor": cfg["restoration"].get("severity_floor"),
                                          "dcp_power": cfg["restoration"]["veil"].get("dcp_power"),
                                          "high_operator": cfg["restoration"].get("high_operator", "native"),
                                          "note": "the base config's own values; not re-tuned here"}}


# ---------------------------------------------------------------- select
def parse_candidates(specs: Optional[Sequence[str]], default_model: Path) -> Dict[str, Dict[str, Optional[str]]]:
    """``NAME=MODEL[:TRAIN_DIR]`` -> ``{name: {"model", "train_dir"}}``; without specs the single model
    ``learned``."""
    if not specs:
        return {"learned": {"model": str(default_model), "train_dir": None}}
    out: Dict[str, Dict[str, Optional[str]]] = {}
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"--candidates expects NAME=MODEL[:TRAIN_DIR], got {spec!r}")
        name, rest = spec.split("=", 1)
        model, _, train_dir = rest.partition(":")
        if name in out or name in ("classical", INPUT):
            raise SystemExit(f"bad or duplicate candidate name {name!r}")
        out[name] = {"model": model, "train_dir": train_dir or None}
    return out


def calib_clean_flags(calib: Path, ids: Sequence[str]) -> Dict[str, bool]:
    """``meta.json: clean`` of calibration images (``True`` = reflection-free image / hard negative)."""
    out = {}
    for i in ids:
        with open(Path(calib) / i / "meta.json") as f:
            out[i] = bool(json.load(f).get("clean", False))
    return out


def apply_selection_rule(rows: Sequence[Mapping], image_ids: Sequence[str], names: Sequence[str],
                         cand_names: Sequence[str], grid: Sequence[Mapping], max_tail: float
                         ) -> Tuple[Dict[str, Dict], str, Dict[str, float], List[Mapping]]:
    """``rsgar.tuning.select_operating_point`` for every map in ``names`` on the rows of ``image_ids``.

    Returns ``(record per map, chosen candidate, mean input PSNRs, input rows)``.  The chosen candidate is the
    one of ``cand_names`` whose selected setting ranks first: admissible before fallback, then the higher mean
    PSNR, then the order of ``cand_names``."""
    from rsgar.tuning import select_operating_point
    keep = set(image_ids)
    rows = [r for r in rows if r["image"] in keep]
    inputs = [r for r in rows if r["config"] == "input"]
    records: Dict[str, Dict] = {}
    for name in names:
        sel = select_operating_point(inputs + [r for r in rows if r["estimator"] == name], len(grid),
                                     n_folds=TUNE_FOLDS, max_low_loss=TUNE_MAX_LOW_LOSS, max_tail_share=max_tail,
                                     candidates=grid)
        extra = {}
        for gi in range(len(grid)):
            rs = [r for r in rows if r["estimator"] == name and r["config"] == gi]
            extra[gi] = {k: float(np.nanmean([r[k] for r in rs])) if rs else float("nan")
                         for k in ("PSNR_low", "PSNR_med", "PSNR_high", "PSNR_masked")}
        table = [{"index": t["index"], "severity_floor": grid[t["index"]]["severity_floor"],
                  "dcp_power": grid[t["index"]]["veil"]["dcp_power"], "high_operator": t["high_operator"],
                  "PSNR": t["PSNR"], **extra[t["index"]], "low_loss_vs_input": t["low_loss_vs_input"],
                  "tail_share": t["tail_share"], "fold_PSNR": t["fold_PSNR"], "fold_low_loss": t["fold_low_loss"],
                  "fold_tail_share": t["fold_tail_share"], "worst_fold_low_loss": t["worst_fold_low_loss"],
                  "worst_fold_tail_share": t["worst_fold_tail_share"], "admissible": t["admissible"],
                  "violation": t["violation"]} for t in sel["table"]]
        records[name] = {"selected_index": sel["selected"], "selected": table[sel["selected"]],
                         "selection": sel["selection"], "any_admissible": sel["any_admissible"],
                         "fallback_used": sel["fallback_used"], "grid": table, "folds": sel["folds"],
                         "n_folds": sel["n_folds"]}

    def rank(name):                      # admissible before fallback, then the higher mean validation PSNR
        r = records[name]
        return (0 if r["any_admissible"] else 1, -r["selected"]["PSNR"], list(cand_names).index(name))
    chosen = min(cand_names, key=rank)
    inp = {k: float(np.nanmean([r[k] for r in inputs])) for k in ("PSNR", "PSNR_low", "PSNR_med", "PSNR_high",
                                                                   "PSNR_masked")}
    return records, chosen, inp, inputs


def run_select(args, cfg: Mapping) -> None:
    from rsgar.physics_synthesis import SyntheticReflectionDataset
    from rsgar.tuning import DEFAULT_MAX_TAIL_SHARE, operating_point_grid
    calib = Path(args.calib).resolve()
    if calib != CALIB_DIR.resolve():
        raise SystemExit(f"refusing to select on {calib}: the operating point is chosen on {CALIB_DIR} only")
    split = read_json(Path(args.split))
    if not split or "val_ids" not in split:
        raise SystemExit(f"split file {args.split} not found (written by scripts/train_severity_net.py)")
    cands = parse_candidates(args.candidates, Path(args.model))
    for name, c in cands.items():
        if not Path(c["model"]).is_file():
            raise SystemExit(f"model of candidate {name} not found: {c['model']}")
        if c["train_dir"]:
            other = read_json(Path(c["train_dir"]) / "split.json") or {}
            if other.get("val_ids") != split["val_ids"]:
                raise SystemExit(f"candidate {name} was trained with a different split than {args.split}")
    ds = SyntheticReflectionDataset(str(calib))
    pos = {name: i for i, name in enumerate(ds.ids)}
    val_ids = [i for i in split["val_ids"] if i in pos]
    if len(val_ids) != len(split["val_ids"]):
        raise SystemExit("validation ids of the split are missing from the calibration split")
    if args.limit:
        val_ids = val_ids[:args.limit]
    hop = str(cfg["restoration"].get("high_operator", "native"))
    grid = operating_point_grid(GRID_FLOORS, GRID_POWERS, (hop,))
    max_tail = float((cfg.get("tuning") or {}).get("max_tail_share", DEFAULT_MAX_TAIL_SHARE))

    wait_for_memory("select")
    cal_json, prov = snapshot_calibration()
    t0 = time.perf_counter()
    rows_path = args.out_dir / "operating_point_rows.csv"
    wanted = list(cands) + (["classical"] if args.classical_grid else [])
    rows: List[Dict] = []
    reused: List[str] = []
    previous = read_json(args.out_dir / "operating_point.json") or {}
    if args.reuse_rows and rows_path.is_file():
        # rows of an earlier run on the same images, grid and model files are kept; only missing maps are computed
        old = read_csv(rows_path)
        for r in old:
            r["config"] = "input" if r["config"] == "input" else int(float(r["config"]))
        need = {(i, g) for i in val_ids for g in range(len(grid))}
        prev_sha = {n: c.get("sha256") for n, c in (previous.get("candidates") or {}).items()}
        same_images = (previous.get("selection_data") or {}).get("image_ids") == val_ids
        for name in wanted:
            have = {(r["image"], r["config"]) for r in old if r["estimator"] == name}
            same_model = name == "classical" or prev_sha.get(name) == sha256_file(cands[name]["model"])
            if same_images and same_model and have == need:
                reused.append(name)
        if reused and {r["image"] for r in old if r["config"] == "input"} == set(val_ids):
            rows = [r for r in old if r["estimator"] in reused or r["config"] == "input"]
        else:
            reused = []
    todo = [n for n in cands if n not in reused]
    todo_classical = bool(args.classical_grid) and "classical" not in reused
    have_inputs = bool(rows)
    if todo or todo_classical or not have_inputs:
        tasks = [(str(calib), pos[i], grid, todo, todo_classical) for i in val_ids]
        for res in run_pool(task_select, tasks, args.workers,
                            (cfg, str(cal_json), {n: cands[n]["model"] for n in todo}),
                            "select (calib validation sources)"):
            rows.extend(r for r in res if not (have_inputs and r["config"] == "input"))
    sink = CsvSink(rows_path, SELECT_FIELDS)
    sink.write(rows)
    sink.close()

    names = list(cands) + (["classical"] if args.classical_grid else [])
    clean = calib_clean_flags(calib, val_ids)
    with_reflection = [i for i in val_ids if not clean[i]]
    rule_ids = list(val_ids) if (args.select_include_clean or not with_reflection) else with_reflection
    records, chosen_name, inp, inputs = apply_selection_rule(rows, rule_ids, names, list(cands), grid, max_tail)
    ch = records[chosen_name]["selected"]
    other = None
    other_ids = with_reflection if args.select_include_clean else list(val_ids)
    if other_ids and set(other_ids) != set(rule_ids):
        o_rec, o_name, o_inp, _ = apply_selection_rule(rows, other_ids, names, list(cands), grid, max_tail)
        other = {"images": ("validation images with a reflection only" if args.select_include_clean else
                            "all validation images, reflection-free ones included"),
                 "n_images": len(other_ids), "input": o_inp, "chosen_candidate": o_name,
                 "chosen": {k: o_rec[o_name]["selected"][k] for k in ("severity_floor", "dcp_power", "high_operator",
                                                                    "PSNR", "low_loss_vs_input")},
                 "selection": o_rec[o_name]["selection"],
                 "per_map": {n: {"selection": r["selection"], "any_admissible": r["any_admissible"],
                                 "selected": {k: r["selected"][k] for k in
                                              ("severity_floor", "dcp_power", "PSNR", "low_loss_vs_input",
                                               "worst_fold_low_loss", "worst_fold_tail_share")},
                                 "grid": [{k: g[k] for k in ("severity_floor", "dcp_power", "PSNR", "PSNR_low",
                                                             "PSNR_med", "PSNR_high", "PSNR_masked",
                                                             "low_loss_vs_input", "tail_share", "admissible",
                                                             "violation")} for g in r["grid"]]}
                             for n, r in o_rec.items()},
                 "note": "for the record: the same rule on the other image set; it does not decide anything"}
    promotion = None
    if args.promote and args.candidates:
        c = cands[chosen_name]
        dst = Path(args.model)
        if Path(c["model"]).resolve() != dst.resolve():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(c["model"], dst)
        copied = []
        if c["train_dir"]:
            for fn in ("split.json", "train_log.csv", "training_curves.png", "train_config.json"):
                src = Path(c["train_dir"]) / fn
                if src.is_file() and src.resolve() != (args.out_dir / fn).resolve():
                    shutil.copyfile(src, args.out_dir / fn)
                    copied.append(fn)
            tc = read_json(args.out_dir / "train_config.json")
            if tc is not None:
                tc["promoted"] = {"variant": chosen_name, "from_model": _rel(c["model"]), "to_model": _rel(dst),
                                  "from_dir": _rel(c["train_dir"]),
                                  "why": "chosen among the trained variants by the operating-point rule on the "
                                         "validation sources of the calibration split (operating_point.json)"}
                write_json(args.out_dir / "train_config.json", tc)
        promotion = {"variant": chosen_name, "model_copied_to": _rel(dst), "sha256": sha256_file(dst),
                     "training_files_copied": copied}
    doc = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "selection_data": {"split": _rel(calib), "part": "validation sources of split.json (not used for training)",
                           "split_file": _rel(args.split), "n_images": len(rule_ids),
                           "n_sources": len({r["source"] for r in inputs}),
                           "rule_images": ("every validation image (--select-include-clean)"
                                           if args.select_include_clean or not with_reflection else
                                           "validation images with a reflection (meta.json clean == false), as "
                                           "stage 0 of scripts/run_rq_experiments.py selects them"),
                           "n_images_grid": len(val_ids), "n_reflection_free": int(sum(clean.values())),
                           "rule_image_ids": rule_ids, "image_ids": val_ids, "limit": args.limit or None},
        "base_config": {"path": _rel(args.config), "sha256": sha256_file(args.config)},
        "rule": {"function": "rsgar.tuning.select_operating_point", "n_folds": TUNE_FOLDS,
                 "max_low_loss_db": TUNE_MAX_LOW_LOSS, "max_tail_share": max_tail,
                 "strata": "regime_masks of the config's reference severity (severity.target)",
                 "floor": "applied to the learned map before restore() (apply_severity_floor); restore() does not "
                          "floor a severity_override"},
        "grid": {"severity_floor": list(GRID_FLOORS), "dcp_power": list(GRID_POWERS), "high_operator": hop},
        "input": inp,
        "candidates": {n: {"model": _rel(c["model"]), "sha256": sha256_file(c["model"]),
                           "train_dir": _rel(c["train_dir"]) if c["train_dir"] else None, **records[n]}
                       for n, c in cands.items()},
        "variant_rule": "among the candidates: a setting admissible under the rule before a fallback setting, then "
                        "the higher mean global PSNR of the selected setting on the validation sources",
        "chosen_candidate": chosen_name,
        "chosen": {"severity_floor": ch["severity_floor"], "dcp_power": ch["dcp_power"],
                   "high_operator": ch["high_operator"], "validation_PSNR": ch["PSNR"],
                   "validation_low_loss_vs_input": ch["low_loss_vs_input"],
                   "selection": records[chosen_name]["selection"]},
        "classical_arm": {"operating_point": part_header(args, "select", cfg)["classical_operating_point"],
                          "statement": "the classical arm of every evaluation uses the base config's own operating "
                                       "point; the grid below, when present, is for the record only"},
        "classical_grid": records.get("classical"),
        "all_validation_images" if not args.select_include_clean else "reflection_images_only": other,
        "promotion": promotion,
        "reused_rows": {"estimators": reused,
                        "calibration_of_reused_rows": previous.get("calibration") if reused else None,
                        "note": "rows of these maps were computed by an earlier run of this part on the same images "
                                "and grid (--reuse-rows) and are kept in operating_point_rows.csv"},
        "calibration": finish_provenance(prov),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    write_json(args.out_dir / "operating_point.json", doc)
    update_run_info(args.out_dir, "select", {**part_header(args, "select", cfg), "calibration": doc["calibration"],
                                             "n_images": len(rule_ids), "n_images_grid": len(val_ids),
                                             "elapsed_s": doc["elapsed_s"],
                                             "chosen_candidate": chosen_name, "chosen": doc["chosen"]})
    print(f"[select] chosen: {chosen_name} floor {ch['severity_floor']} dcp_power {ch['dcp_power']} "
          f"({records[chosen_name]['selection']}), validation PSNR {ch['PSNR']:.2f} dB "
          f"(input {inp['PSNR']:.2f} dB)", flush=True)


# ---------------------------------------------------------------- severity / synthetic
def run_synthetic(args, cfg: Mapping, do_sev: bool, do_rest: bool) -> None:
    from rsgar.physics_synthesis import SyntheticReflectionDataset
    part = "severity" if do_sev else "synthetic"
    op = load_operating_point(args.operating_point)
    ds = SyntheticReflectionDataset(str(args.test))
    idx = list(range(len(ds)))
    if args.limit:
        idx = idx[:args.limit]
    if not idx:
        raise SystemExit(f"no samples under {args.test}")
    wait_for_memory(part)
    cal_json, prov = snapshot_calibration()
    t0 = time.perf_counter()
    sink = CsvSink(args.out_dir / ("severity_metrics_synthetic.csv" if do_sev else "restoration_synthetic_per_image.csv"),
                   SEV_FIELDS if do_sev else SYNTH_FIELDS)
    tasks = [(str(args.test), i, op, do_sev, do_rest) for i in idx]
    for res in run_pool(task_synthetic, tasks, args.workers, (cfg, str(cal_json), {"learned": str(args.model)}),
                        f"{part} (synthetic test)"):
        sink.write(res["severity"] if do_sev else res["restoration"])
    sink.close()
    update_run_info(args.out_dir, part, {**part_header(args, part, cfg), "calibration": finish_provenance(prov),
                                         "data": _rel(args.test), "n_images": len(idx), "n_available": len(ds),
                                         "learned_operating_point": op, "rows": sink.n,
                                         "elapsed_s": round(time.perf_counter() - t0, 1)})


# ---------------------------------------------------------------- sir2
def run_sir2(args, cfg: Mapping) -> None:
    import validate_severity_target as VST
    from rsgar.real_data import list_pairs
    if args.sir2_corr_n and args.sir2_corr_n > 0:
        n = min(args.sir2_corr_n, args.limit) if args.limit else args.sir2_corr_n
        chosen, info = VST.select_sir2(args.real, n)
    else:
        chosen = [e for e in list_pairs(args.real, subsets=["sir2"]) if e.reflection_path is not None]
        if args.limit:
            chosen = chosen[:args.limit]
        info = {"selection": "all SIR2 triplets with a reflection layer" + (f", first {args.limit}" if args.limit else "")}
    if not chosen:
        raise SystemExit(f"no SIR2 triplets under {args.real}: {info.get('reason')}")
    wait_for_memory("sir2")
    cal_json, prov = snapshot_calibration()
    t0 = time.perf_counter()
    sigmas = (VST.DEFAULT_BLUR_SIGMA,) + tuple(VST.SENSITIVITY_SIGMAS)
    sink = CsvSink(args.out_dir / "sir2_absR_correlation.csv", SIR2_FIELDS)
    skipped = []
    tasks = [(e, args.max_side, sigmas, 2) for e in chosen]
    for res in run_pool(task_sir2, tasks, args.workers, (cfg, str(cal_json), {"learned": str(args.model)}),
                        "sir2 |R| correlation"):
        if res["skipped"]:
            skipped.append(f"{res['subset']}/{res['image']}")
        sink.write(res["rows"])
    sink.close()
    update_run_info(args.out_dir, "sir2", {**part_header(args, "sir2", cfg), "calibration": finish_provenance(prov),
                                           "n_triplets": len(chosen) - len(skipped), "skipped": skipped,
                                           "selection": info.get("selection"), "max_side": args.max_side,
                                           "reference": "G_sigma * ||R||_2 / sqrt(3) of the captured reflection layer",
                                           "sigmas": list(sigmas), "primary_sigma": VST.DEFAULT_BLUR_SIGMA,
                                           "pixel_stride": 2, "rows": sink.n,
                                           "elapsed_s": round(time.perf_counter() - t0, 1)})


# ---------------------------------------------------------------- real
def real_entries(real_root: os.PathLike, limit: int, sir2_every: int) -> Tuple[List, Dict[str, Any]]:
    """Pairs to evaluate: all of them, or (``sir2_every`` > 1) every k-th image of the name-sorted list of each
    SIR2 sub-collection with Real20 and Nature kept whole."""
    from rsgar import real_data as RD
    entries = RD.list_pairs(real_root, None, limit or None)
    available = {k: v["pairs"] for k, v in RD.count_files(real_root).items()}
    k = max(1, int(sir2_every))
    if k > 1:
        kept, seen = [], {}
        for e in entries:
            j = seen.get(e.subset, 0)
            seen[e.subset] = j + 1
            if e.dataset != "sir2" or j % k == 0:
                kept.append(e)
        entries = kept
    listed: Dict[str, int] = {}
    for e in entries:
        listed[e.subset] = listed.get(e.subset, 0) + 1
    return entries, {"available": available, "listed": listed, "sir2_every": k,
                     "subset_rule": ("all pairs" if k == 1 else
                                     f"every {k}-th pair (indices 0, {k}, {2 * k}, ...) of the name-sorted list of "
                                     "each SIR2 sub-collection; Real20 and Nature complete")
                     + (f"; first {limit} pair(s) per subset (--limit)" if limit else "")}


def run_real(args, cfg: Mapping) -> None:
    op = load_operating_point(args.operating_point)
    entries, sel = real_entries(args.real, args.limit, args.sir2_every)
    if not entries:
        raise SystemExit(f"no pairs under {args.real}")
    wait_for_memory("real")
    cal_json, prov = snapshot_calibration()
    t0 = time.perf_counter()
    sink = CsvSink(args.out_dir / "restoration_real_per_image.csv", REAL_FIELDS)
    sev_sink = CsvSink(args.out_dir / "severity_metrics_real.csv", SEV_FIELDS)
    skipped: List[str] = []
    tasks = [(e, args.max_side, op) for e in entries]
    for res in run_pool(task_real, tasks, args.workers, (cfg, str(cal_json), {"learned": str(args.model)}),
                        "real photographs"):
        if res["skipped"]:
            skipped.append(f"{res['subset']}/{res['image']}")
        sink.write(res["rows"])
        sev_sink.write(res["severity"])
    sink.close()
    sev_sink.close()
    update_run_info(args.out_dir, "real", {**part_header(args, "real", cfg), "calibration": finish_provenance(prov),
                                           "data": _rel(args.real), "max_side": args.max_side, **sel,
                                           "n_images": len(entries) - len(skipped),
                                           "skipped_size_mismatch": skipped, "learned_operating_point": op,
                                           "rows": sink.n, "elapsed_s": round(time.perf_counter() - t0, 1),
                                           "full_run_command": ".venv-gpu/bin/python scripts/eval_learned_severity.py "
                                                               "--parts real summary --workers 2"})


# ==========================================================================
# summary
# ==========================================================================
def stats(values: Iterable) -> Dict[str, Any]:
    v = np.asarray([float(x) for x in values if _finite(x)], np.float64)
    if v.size == 0:
        return {"mean": None, "median": None, "n": 0}
    return {"mean": float(v.mean()), "median": float(np.median(v)), "n": int(v.size)}


def by_image(rows: Sequence[Mapping], method: str, key: str = "method") -> Dict[Tuple[str, str], Mapping]:
    return {(r["subset"], r["image_id"]): r for r in rows if r[key] == method}


def paired(rows: Sequence[Mapping], a: str, b: str, metric: str, cluster_key: str) -> Optional[Dict[str, Any]]:
    """``paired_comparison(a, b)`` on the images both arms have, clustered by ``cluster_key``, plus the cluster
    sign-flip test of the project."""
    from rsgar.evaluation.statistical_tests import cluster_sign_flip_test, paired_comparison
    ra, rb = by_image(rows, a), by_image(rows, b)
    keys = [k for k in ra if k in rb and _finite(ra[k].get(metric)) and _finite(rb[k].get(metric))]
    if len(keys) < 2:
        return None
    va = [float(ra[k][metric]) for k in keys]
    vb = [float(rb[k][metric]) for k in keys]
    cl = [f"{k[0]}/{ra[k].get(cluster_key, k[1])}" for k in keys]
    hib = metric not in LOWER_IS_BETTER
    out = paired_comparison(va, vb, higher_is_better=hib, clusters=cl)
    sf = cluster_sign_flip_test(np.asarray(va) - np.asarray(vb), cl)
    out["sign_flip"] = {k: sf.get(k) for k in ("p_value", "statistic", "n_clusters", "exact", "n_permutations")}
    out["a"], out["b"], out["metric"], out["cluster"] = a, b, metric, cluster_key
    return out


def restoration_block(rows: Sequence[Mapping], arms: Sequence[str], metrics: Sequence[str], cluster_key: str,
                      test_metrics: Sequence[str]) -> Dict[str, Any]:
    present = [a for a in arms if any(r["method"] == a for r in rows)]
    images = {(r["subset"], r["image_id"]) for r in rows}
    block: Dict[str, Any] = {"n_images": len(images),
                             "n_with_mask": len({(r["subset"], r["image_id"]) for r in rows
                                                 if r["method"] == INPUT and _finite(r.get("PSNR_masked"))}),
                             "arms": {}, "delta_vs_input": {}, "delta_vs_classical": {}, "tests": {}}
    for a in present:
        ra = [r for r in rows if r["method"] == a]
        block["arms"][a] = {m: stats(r.get(m) for r in ra) for m in metrics}
        block["arms"][a]["runtime_s"] = stats(r.get("runtime_s") for r in ra)
    for ref, name in ((INPUT, "delta_vs_input"), (CLASSICAL, "delta_vs_classical")):
        rr = by_image(rows, ref)
        for a in present:
            if a == ref:
                continue
            ra = by_image(rows, a)
            block[name][a] = {m: stats(float(ra[k][m]) - float(rr[k][m]) for k in ra
                                       if k in rr and _finite(ra[k].get(m)) and _finite(rr[k].get(m)))
                              for m in metrics}
    for a, b in ((LEARNED, CLASSICAL), (LEARNED, INPUT), (CLASSICAL, INPUT), (ORACLE, LEARNED),
                 (LEARNED_BASE, CLASSICAL), (ORACLE, CLASSICAL)):
        if a in present and b in present:
            block["tests"][f"{a}_vs_{b}"] = {m: paired(rows, a, b, m, cluster_key) for m in test_metrics}
    if all(a in present for a in (CLASSICAL, LEARNED, ORACLE)):
        gap = {}
        for m in ("PSNR", "PSNR_masked"):
            c, l, o = (block["arms"][a][m]["mean"] for a in (CLASSICAL, LEARNED, ORACLE))
            if None not in (c, l, o) and abs(o - c) > 1e-9:
                gap[m] = {"oracle_minus_classical": o - c, "learned_minus_classical": l - c,
                          "share_of_oracle_gap_closed": (l - c) / (o - c)}
        block["oracle_gap"] = gap
    return block


def severity_block(rows: Sequence[Mapping]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ref in dict.fromkeys(r["reference"] for r in rows):
        out[ref] = {}
        for est in dict.fromkeys(r["estimator"] for r in rows):
            rs = [r for r in rows if r["reference"] == ref and r["estimator"] == est]
            if not rs:
                continue
            e = {m: stats(r.get(m) for r in rs) for m in SEV_METRICS + ("bias",)}
            nh, hit = sum(r["n_high"] for r in rs), sum(r["n_high_hit"] for r in rs)
            nc, fp = sum(r["n_clean"] for r in rs), sum(r["n_clean_fp"] for r in rs)
            e["pooled"] = {"recall_high": hit / nh if nh else None, "n_high_pixels": int(nh),
                           "FP_clean": fp / nc if nc else None, "n_clean_pixels": int(nc)}
            e["n_images"] = len(rs)
            out[ref][est] = e
    return out


def severity_tests(rows: Sequence[Mapping], ref: str, cluster_key: str = "source") -> Dict[str, Any]:
    from rsgar.evaluation.statistical_tests import paired_comparison
    out = {}
    a = {(r["subset"], r["image_id"]): r for r in rows if r["reference"] == ref and r["estimator"] == "learned"}
    b = {(r["subset"], r["image_id"]): r for r in rows if r["reference"] == ref and r["estimator"] == "classical"}
    for m in ("PLCC", "SROCC", "AUROC_high", "RMSE", "recall_high", "FP_clean"):
        keys = [k for k in a if k in b and _finite(a[k].get(m)) and _finite(b[k].get(m))]
        if len(keys) >= 2:
            out[m] = paired_comparison([a[k][m] for k in keys], [b[k][m] for k in keys],
                                       higher_is_better=m not in LOWER_IS_BETTER,
                                       clusters=[f"{k[0]}/{a[k].get(cluster_key, k[1])}" for k in keys])
    return out


def sir2_block(rows: Sequence[Mapping], primary_sigma: float) -> Dict[str, Any]:
    out: Dict[str, Any] = {"primary_sigma": primary_sigma, "by_sigma": {}}
    for sg in sorted({r["sigma"] for r in rows}):
        blk = {}
        for scope in ["all"] + list(dict.fromkeys(r["subset"] for r in rows)):
            rs = [r for r in rows if r["sigma"] == sg and (scope == "all" or r["subset"] == scope)]
            blk[scope] = {est: {"plcc": stats(r["plcc"] for r in rs if r["estimator"] == est),
                                "spearman": stats(r["spearman"] for r in rs if r["estimator"] == est),
                                "n_images": len([r for r in rs if r["estimator"] == est])}
                          for est in dict.fromkeys(r["estimator"] for r in rs)}
        out["by_sigma"][f"{sg:g}"] = blk
    from rsgar.evaluation.statistical_tests import paired_comparison
    rs = [r for r in rows if abs(r["sigma"] - primary_sigma) < 1e-9]
    a = {(r["subset"], r["image_id"]): r for r in rs if r["estimator"] == "learned"}
    b = {(r["subset"], r["image_id"]): r for r in rs if r["estimator"] == "classical"}
    out["learned_vs_classical"] = {}
    for m in ("plcc", "spearman"):
        keys = [k for k in a if k in b and _finite(a[k][m]) and _finite(b[k][m])]
        if len(keys) >= 2:
            out["learned_vs_classical"][m] = paired_comparison(
                [a[k][m] for k in keys], [b[k][m] for k in keys],
                clusters=[f"{k[0]}/{a[k]['scene']}" for k in keys])
    return out


def _f(v, d: int = 2) -> str:
    return "n/a" if not _finite(v) else f"{float(v):.{d}f}"


def _signed(v, d: int = 2) -> str:
    return "n/a" if not _finite(v) else f"{float(v):+.{d}f}"


def _p(v) -> str:
    if not _finite(v):
        return "n/a"
    return f"{float(v):.3f}" if float(v) >= 0.001 else f"{float(v):.1e}"


def summary_markdown(S: Mapping) -> str:
    L: List[str] = ["# Learned severity estimator: evaluation", ""]
    tr = S.get("training") or {}
    op = S.get("operating_point") or {}
    L += [f"Created {S['created']}. Model `{S['model'].get('path')}` (SHA-256 `{(S['model'].get('sha256') or '')[:16]}`), "
          f"{tr.get('n_parameters', 'n/a')} parameters, best epoch {tr.get('best_epoch', 'n/a')}. Base config "
          f"`{S['config'].get('path')}`. Training and every selection used `data/synthetic/calib` only; the sets "
          "below are evaluation-only.", ""]
    head = headline_rows(S)
    if head:
        arms = [a for a in MAIN_ARMS + (LEARNED_BASE,) if any(a in blk["arms"] for _, blk in head)]
        short = {INPUT: "Input", CLASSICAL: "RSGAR classical", LEARNED: "RSGAR learned", ORACLE: "RSGAR oracle",
                 LEARNED_BASE: "Learned at classical op. point (control)"}
        L += ["## Headline", "",
              "Mean over images. `RSGAR learned` is the learned map at its own operating point (chosen on the "
              "calibration split); the control column is the learned map at the classical arm's operating point; "
              "the oracle column uses the clean image and is an upper bound.", ""]
        for metric in ("PSNR", "PSNR_masked"):
            L += [f"### {metric} (dB)", "", "| Set | n | " + " | ".join(short[a] for a in arms) + " |",
                  "|---|---:|" + "---:|" * len(arms)]
            for label, blk in head:
                L.append(f"| {label} | {blk['n_images']} | " + " | ".join(
                    _f((blk["arms"].get(a) or {}).get(metric, {}).get("mean")) for a in arms) + " |")
            L.append("")
        L += ["### Learned minus classical RSGAR (paired, cluster bootstrap)", "",
              "| Set | PSNR diff (dB) | 95 % CI | sign-flip p | PSNR_masked diff (dB) | 95 % CI | sign-flip p |",
              "|---|---:|---|---:|---:|---|---:|"]
        for label, blk in head:
            t = blk["tests"].get(f"{LEARNED}_vs_{CLASSICAL}") or {}
            cells = []
            for metric in ("PSNR", "PSNR_masked"):
                r = t.get(metric)
                if not r:
                    cells += ["n/a", "n/a", "n/a"]
                    continue
                ci = r.get("ci_cluster") or [None, None]
                cells += [_signed(r["mean_diff"]), f"[{_signed(ci[0])}, {_signed(ci[1])}]",
                          _p(r["sign_flip"].get("p_value"))]
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        L.append("")
        L += ["### Against the unchanged input (PSNR, paired, cluster bootstrap)", "",
              "| Set | Classical minus input (dB) | 95 % CI | sign-flip p | Learned minus input (dB) | 95 % CI | sign-flip p |",
              "|---|---:|---|---:|---:|---|---:|"]
        for label, blk in head:
            cells = []
            for a in (CLASSICAL, LEARNED):
                r = (blk["tests"].get(f"{a}_vs_{INPUT}") or {}).get("PSNR")
                if not r:
                    cells += ["n/a", "n/a", "n/a"]
                    continue
                ci = r.get("ci_cluster") or [None, None]
                cells += [_signed(r["mean_diff"]), f"[{_signed(ci[0])}, {_signed(ci[1])}]",
                          _p(r["sign_flip"].get("p_value"))]
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        L.append("")
    tr_runs = S.get("training_runs")
    if tr_runs:
        L += ["## Training runs", "",
              f"GPU training loops in total: {_f(tr_runs['gpu_training_loop_minutes_total'], 1)} min "
              f"({_f(tr_runs['wall_minutes_total'], 1)} min including set-up and the final checks). Loss: "
              f"{tr.get('loss')}. Checkpoint selection inside a run: {tr.get('selection_criterion')}. The variant "
              f"is chosen by the operating-point rule below (promoted: `{(tr.get('promoted') or {}).get('variant')}`).", "",
              "| Run | tail_weight | Epochs run | Best epoch | Loop (min) | Peak VRAM reserved (MB) | val balanced MAE | "
              "val PLCC | val SROCC | val AUROC-high | val recall_high | val FP_clean | val ECE |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, r in tr_runs["runs"].items():
            bv = r["best_validation"]
            L.append(f"| {name} | {r['tail_weight']} | {r['epochs_run']} | {r['best_epoch']} | "
                     f"{_f(r['training_loop_min'], 1)} | {_f(r['peak_vram_reserved_mb'], 0)} | "
                     f"{_f(bv['val_balanced_mae'], 4)} | {_f(bv['val_plcc'], 3)} | {_f(bv['val_srocc'], 3)} | "
                     f"{_f(bv['val_auroc_high'], 3)} | {_f(bv['val_recall_high'], 3)} | {_f(bv['val_fp_clean'], 3)} | "
                     f"{_f(r['validation_ece'], 3)} |")
        L.append("")
    L += ["## Calibration of the classical arms", "",
          "| Part | SHA-256 of `default_calibration.json` | Status | Changed during the part |", "|---|---|---|---|"]
    for part, c in (S.get("calibration") or {}).items():
        L.append(f"| {part} | `{c.get('json_sha256')}` | {c.get('status')} | {'YES' if c.get('changed_during_run') else 'no'} |")
    L += ["", S.get("calibration_note", ""), ""]
    tg = sorted({str(c.get("calibration_target")) for c in (S.get("calibration") or {}).values()})
    if tg:
        L += [f"Severity target the classical calibration was fitted to: {'; '.join(tg)}. The base config's reference "
              f"is `severity.target: {S.get('severity_target')}`; the severity tables therefore give both references.", ""]
    if op:
        ch = op.get("chosen", {})
        L += ["## Operating point of the learned map", "",
              f"Chosen on the validation sources of the calibration split ({op.get('selection_data', {}).get('n_images')} "
              f"images, {op.get('selection_data', {}).get('n_sources')} sources; "
              f"{op.get('selection_data', {}).get('rule_images', 'all validation images')}) with "
              "`rsgar.tuning.select_operating_point`: "
              f"variant `{op.get('chosen_candidate')}`, `severity_floor` {ch.get('severity_floor')}, `dcp_power` "
              f"{ch.get('dcp_power')}, high operator `{ch.get('high_operator')}` ({ch.get('selection')}); validation PSNR "
              f"{_f(ch.get('validation_PSNR'))} dB against {_f(op.get('input', {}).get('PSNR'))} dB for the input.",
              f"The classical arm uses the base config's own operating point (`severity_floor` "
              f"{op.get('classical_arm', {}).get('operating_point', {}).get('severity_floor')}, `dcp_power` "
              f"{op.get('classical_arm', {}).get('operating_point', {}).get('dcp_power')}); it was not re-tuned.", ""]
        L += ["| Map | Selected floor | Selected dcp_power | Rule outcome | Validation PSNR (dB) | Low-severity loss (dB) |",
              "|---|---:|---:|---|---:|---:|"]
        for n, c in {**(op.get("candidates") or {}), **({"classical (record only)": op["classical_grid"]}
                                                          if op.get("classical_grid") else {})}.items():
            s = c["selected"]
            L.append(f"| {n} | {s['severity_floor']} | {s['dcp_power']} | {c['selection']} | {_f(s['PSNR'])} | "
                     f"{_f(s['low_loss_vs_input'])} |")
        L.append("")
        alt = op.get("all_validation_images") or op.get("reflection_images_only")
        if alt:
            a = alt["chosen"]
            L += [f"For the record, the same rule on {alt['images']} ({alt['n_images']} images, input "
                  f"{_f(alt['input'].get('PSNR'))} dB): variant `{alt['chosen_candidate']}`, `severity_floor` "
                  f"{a['severity_floor']}, `dcp_power` {a['dcp_power']} ({alt['selection']}), PSNR {_f(a['PSNR'])} dB, "
                  f"low-severity loss {_f(a['low_loss_vs_input'])} dB.", ""]
        cg, cl = op.get("classical_grid"), (op.get("candidates") or {}).get(op.get("chosen_candidate"))
        if cg and cl:
            L += ["Grid on the rule's images, chosen learned variant against the classical estimate at the same "
                  "setting (validation sources of the calibration split; the classical column is for the record):", "",
                  "| severity_floor | dcp_power | Learned PSNR | low | med | high | masked | low loss | admissible | "
                  "Classical PSNR | low | med | high | masked | low loss | admissible |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"]
            for gl, gc in zip(cl["grid"], cg["grid"]):
                L.append(f"| {gl['severity_floor']} | {gl['dcp_power']} | " + " | ".join(
                    " | ".join([_f(g["PSNR"]), _f(g["PSNR_low"]), _f(g["PSNR_med"]), _f(g["PSNR_high"]),
                                _f(g["PSNR_masked"]), _f(g["low_loss_vs_input"]), "yes" if g["admissible"] else "no"])
                    for g in (gl, gc)) + " |")
            L.append("")
    sv = S.get("severity_synthetic")
    if sv:
        L += ["## Severity-map quality, synthetic test split", "",
              f"{S['counts'].get('severity_synthetic_images')} images. Per-image means (n = images where the metric is "
              "defined); recall and FP are pooled over all pixels. `recall_high`: reference >= 0.60 and estimate >= "
              "0.60. `FP_clean`: reference < 0.10 and estimate > 0.17.", ""]
        for ref, blk in sv["by_reference"].items():
            L += [f"### Reference: {'pair target' if ref == 'pair' else 'legacy oracle (severity_rel / severity_abs)'}", "",
                  "| Estimator | PLCC | SROCC | AUROC-high | RMSE | mean bias | recall_high (pooled) | FP_clean (pooled) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for est, e in blk.items():
                L.append(f"| {est} | {_f(e['PLCC']['mean'], 3)} (n={e['PLCC']['n']}) | {_f(e['SROCC']['mean'], 3)} | "
                         f"{_f(e['AUROC_high']['mean'], 3)} (n={e['AUROC_high']['n']}) | {_f(e['RMSE']['mean'], 3)} | "
                         f"{_signed(e['bias']['mean'], 3)} | {_f(e['pooled']['recall_high'], 3)} | "
                         f"{_f(e['pooled']['FP_clean'], 3)} |")
            L.append("")
        t = sv.get("learned_vs_classical_pair") or {}
        if t:
            L += ["Learned minus classical (pair reference, paired over images; cluster = source):", "",
                  "| Metric | Mean difference | 95 % cluster-bootstrap CI | Wilcoxon p (clusters) | n |", "|---|---:|---|---:|---:|"]
            for m, r in t.items():
                ci = r.get("ci_cluster") or [None, None]
                L.append(f"| {m} | {_signed(r['mean_diff'], 3)} | [{_signed(ci[0], 3)}, {_signed(ci[1], 3)}] | "
                         f"{_p(r.get('p_cluster'))} | {r['n']} |")
            L.append("")
    sr = S.get("severity_real")
    if sr:
        L += ["## Severity-map quality on real pairs (reference: pair target of the pair)", "",
              "| Set | Estimator | PLCC | SROCC | AUROC-high | RMSE | mean bias | recall_high (pooled) | FP_clean (pooled) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for ds, blk in sr.items():
            for est, e in blk.get("pair", {}).items():
                L.append(f"| {ds} | {est} | {_f(e['PLCC']['mean'], 3)} | {_f(e['SROCC']['mean'], 3)} | "
                         f"{_f(e['AUROC_high']['mean'], 3)} (n={e['AUROC_high']['n']}) | {_f(e['RMSE']['mean'], 3)} | "
                         f"{_signed(e['bias']['mean'], 3)} | {_f(e['pooled']['recall_high'], 3)} | "
                         f"{_f(e['pooled']['FP_clean'], 3)} |")
        L.append("")
    sc = S.get("sir2_correlation")
    if sc:
        prim = sc["by_sigma"].get(f"{sc['primary_sigma']:g}", {})
        L += ["## Correlation with the captured reflection layer (SIR2)", "",
              f"{S['counts'].get('sir2_correlation_triplets')} triplets; reference `G_sigma * ||R||_2 / sqrt(3)`, sigma = "
              f"{sc['primary_sigma']:g} px; per-image correlation over a 2-pixel grid. The pair target and the legacy "
              "oracle see the clean image and are shown for orientation.", "",
              "| Scope | Map | PLCC mean | PLCC median | Spearman mean | Spearman median | n |", "|---|---|---:|---:|---:|---:|---:|"]
        for scope, blk in prim.items():
            for est, e in blk.items():
                L.append(f"| {scope} | {est} | {_f(e['plcc']['mean'], 3)} | {_f(e['plcc']['median'], 3)} | "
                         f"{_f(e['spearman']['mean'], 3)} | {_f(e['spearman']['median'], 3)} | {e['plcc']['n']} |")
        L.append("")
        for m, r in (sc.get("learned_vs_classical") or {}).items():
            ci = r.get("ci_cluster") or [None, None]
            L.append(f"Learned minus classical, {m}: {_signed(r['mean_diff'], 3)} (cluster-bootstrap 95 % CI "
                     f"[{_signed(ci[0], 3)}, {_signed(ci[1], 3)}], Wilcoxon over scenes p = {_p(r.get('p_cluster'))}).")
        L.append("")

    def rest_table(title: str, blk: Mapping, cols: Sequence[str], note: str = ""):
        L.extend([f"### {title}", "", f"{blk['n_images']} image(s), {blk['n_with_mask']} with a non-empty reflection mask."
                  + (" " + note if note else ""), "",
                  "| Arm | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)])
        for a, e in blk["arms"].items():
            L.append(f"| {ARM_LABELS.get(a, a)} | " + " | ".join(
                _f(e[c]["mean"], 2 if c.startswith("PSNR") else 4) for c in cols) + " |")
        L.append("")
        t = blk["tests"].get(f"{LEARNED}_vs_{CLASSICAL}") or {}
        if t:
            L.extend(["Learned minus classical RSGAR (paired):", "",
                      "| Metric | Mean diff | Median diff | Win rate | 95 % cluster-bootstrap CI | Sign-flip p (clusters) | n | clusters |",
                      "|---|---:|---:|---:|---|---:|---:|---:|"])
            for m, r in t.items():
                if not r:
                    continue
                ci = r.get("ci_cluster") or [None, None]
                d = 2 if m.startswith("PSNR") else 4
                L.append(f"| {m} | {_signed(r['mean_diff'], d)} | {_signed(r['median_diff'], d)} | "
                         f"{_f(r['win_rate'], 2)} | [{_signed(ci[0], d)}, {_signed(ci[1], d)}] | "
                         f"{_p(r['sign_flip'].get('p_value'))} | {r['n']} | {r.get('n_clusters')} |")
            L.append("")
        g = blk.get("oracle_gap") or {}
        if g.get("PSNR"):
            L.append(f"Oracle gap (PSNR): oracle - classical = {_signed(g['PSNR']['oracle_minus_classical'])} dB, learned - "
                     f"classical = {_signed(g['PSNR']['learned_minus_classical'])} dB, share closed "
                     f"{_f(100 * g['PSNR']['share_of_oracle_gap_closed'], 0)} %.")
            L.append("")
    rs = S.get("restoration_synthetic")
    if rs:
        L += ["## Restoration, synthetic test split (256 x 256)", ""]
        rest_table("Global and masked", rs, ["PSNR", "SSIM", "PSNR_masked", "SSIM_masked", "PSNR_outside", "SI", "NCC", "LMSE"])
        L += ["### By severity stratum", "",
              "Strata of the pair target (config reference) and, in the last three columns, of the legacy oracle "
              "`severity_abs` (comparable with the earlier project numbers).", "",
              "| Arm | PSNR_low | PSNR_med | PSNR_high | SSIM_low | SSIM_high | PSNR_low (legacy) | PSNR_med (legacy) | PSNR_high (legacy) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a, e in rs["arms"].items():
            L.append(f"| {ARM_LABELS.get(a, a)} | " + " | ".join(
                _f(e[c]["mean"], 4 if c.startswith("SSIM") else 2) for c in
                ("PSNR_low", "PSNR_med", "PSNR_high", "SSIM_low", "SSIM_high", "PSNR_low_legacy", "PSNR_med_legacy",
                 "PSNR_high_legacy")) + " |")
        L.append("")
    rr = S.get("restoration_real")
    if rr:
        L += ["## Restoration, real photographs", "", S.get("real_note", ""), ""]
        for name, blk in rr.items():
            rest_table(name, blk, ["PSNR", "SSIM", "PSNR_masked", "SSIM_masked", "PSNR_outside", "SSIM_outside", "SI",
                                   "NCC", "LMSE"])
    L += ["## Notes", ""] + [f"* {n}" for n in S.get("notes", [])] + [""]
    return "\n".join(L)


def training_runs(variants_dir: Path) -> Dict[str, Dict[str, Any]]:
    """One record per ``variants/<name>/train_config.json`` (written by ``scripts/train_severity_net.py``)."""
    out: Dict[str, Dict[str, Any]] = {}
    if not Path(variants_dir).is_dir():
        return out
    for d in sorted(q for q in Path(variants_dir).iterdir() if (q / "train_config.json").is_file()):
        v = read_json(d / "train_config.json") or {}
        hp, wall, bv = v.get("hyperparameters") or {}, v.get("wall_time_s") or {}, v.get("best_validation") or {}
        out[d.name] = {
            "argv": v.get("argv"), "tail_weight": hp.get("tail_weight"), "epochs_run": hp.get("epochs_run"),
            "best_epoch": v.get("best_epoch"), "stopped_early": v.get("stopped_early"),
            "training_loop_min": (wall.get("training_loop") or 0.0) / 60.0, "total_min": (wall.get("total") or 0.0) / 60.0,
            "mean_epoch_s": wall.get("mean_epoch"),
            "peak_vram_reserved_mb": (v.get("vram") or {}).get("peak_reserved_mb"),
            "peak_vram_allocated_mb": (v.get("vram") or {}).get("peak_allocated_mb"),
            "process_mb_nvidia_smi": (v.get("vram") or {}).get("process_mb_nvidia_smi_end_of_training"),
            "best_validation": {k: bv.get(k) for k in ("val_balanced_mae", "val_plcc", "val_srocc", "val_auroc_high",
                                                       "val_recall_high", "val_fp_clean", "val_rmse", "val_loss")},
            "validation_ece": (v.get("validation_reliability") or {}).get("expected_calibration_error")}
    return out


def headline_rows(S: Mapping) -> List[Tuple[str, Mapping]]:
    """``(label, restoration block)`` of the synthetic test split and of every real group."""
    rows: List[Tuple[str, Mapping]] = []
    if S.get("restoration_synthetic"):
        rows.append(("synthetic test", S["restoration_synthetic"]))
    for name, blk in (S.get("restoration_real") or {}).items():
        rows.append((name, blk))
    return rows


def run_summary(args, cfg: Mapping) -> None:
    out = args.out_dir
    info = read_json(out / "run_info.json", {}) or {}
    op = read_json(args.operating_point)
    tc = read_json(out / "train_config.json") or {}
    sev = read_csv(out / "severity_metrics_synthetic.csv")
    sev_real = read_csv(out / "severity_metrics_real.csv")
    sir2 = read_csv(out / "sir2_absR_correlation.csv")
    syn = read_csv(out / "restoration_synthetic_per_image.csv")
    real = read_csv(out / "restoration_real_per_image.csv")
    S: Dict[str, Any] = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/eval_learned_severity.py",
        "model": {"path": _rel(args.model), "sha256": sha256_file(args.model)},
        "config": {"path": _rel(args.config), "sha256": sha256_file(args.config)},
        "training": {"n_parameters": (tc.get("model") or {}).get("n_parameters"), "best_epoch": tc.get("best_epoch"),
                     "best_validation": tc.get("best_validation"), "loss": tc.get("loss"),
                     "selection_criterion": tc.get("selection_criterion"), "wall_time_s": tc.get("wall_time_s"),
                     "vram": tc.get("vram"), "promoted": tc.get("promoted"), "data": tc.get("data")},
        "operating_point": op,
        "severity_target": str((cfg.get("severity") or {}).get("target", "legacy")),
        "arms": {a: ARM_LABELS[a] for a in SYNTH_ARMS},
        "calibration": {p: r.get("calibration") for p, r in info.items() if isinstance(r, dict) and r.get("calibration")},
        "run_info": info, "counts": {}, "notes": [],
    }
    runs = training_runs(out / "variants")
    if runs:
        S["training_runs"] = {
            "runs": runs,
            "gpu_training_loop_minutes_total": float(sum(r["training_loop_min"] or 0.0 for r in runs.values())),
            "wall_minutes_total": float(sum(r["total_min"] or 0.0 for r in runs.values())),
            "note": "every training run of this model family (records under variants/); the promoted one is the "
                    "variant named under training.promoted.  Smoke runs of a few seconds are not listed."}
    cals = S["calibration"]
    shas = {c.get("json_sha256") for c in cals.values()}
    changed = [p for p, c in cals.items() if c.get("changed_during_run")]
    S["calibration_note"] = (
        ("All parts used the same packaged calibration. " if len(shas) == 1 else
         "WARNING: the parts did not all use the same packaged calibration (see the table). ")
        + (f"The packaged files were replaced while these parts ran: {', '.join(changed)}; their classical numbers "
           "belong to the snapshot taken at the start of the part. " if changed else
           "The packaged files did not change during any part. ")
        + "Each part loads the classical estimator from a verified copy taken at its start.")
    tree_notes = []
    for part, r in info.items():
        if not isinstance(r, dict):
            continue
        c = r.get("calibration") or {}
        if c.get("source_tree_changed_during_run"):
            tree_notes.append(f"src/rsgar changed while the part '{part}' ran (tree {c['source_tree_sha256_start'][:12]} "
                              f"at its start, {c['source_tree_sha256_end'][:12]} at its end); the part's worker "
                              "processes had imported the package at the start.")
        if r.get("source_tree_note"):
            tree_notes.append(f"Part '{part}': {r['source_tree_note']}")
    S["source_tree"] = {"per_part": {p: (r.get("calibration") or {}).get("source_tree_sha256_start")
                                     or r.get("source_tree_sha256_at_start") or r.get("source_tree_sha256")
                                     for p, r in info.items() if isinstance(r, dict)},
                        "notes": tree_notes}
    if sev:
        S["counts"]["severity_synthetic_images"] = len({r["image_id"] for r in sev})
        S["severity_synthetic"] = {"by_reference": severity_block(sev),
                                   "learned_vs_classical_pair": severity_tests(sev, "pair"),
                                   "learned_vs_classical_legacy": severity_tests(sev, "legacy")}
    if sev_real:
        groups = {"sir2 (pooled)": [r for r in sev_real if r["dataset"] == "sir2"]}
        for s in dict.fromkeys(r["subset"] for r in sev_real):
            groups[s] = [r for r in sev_real if r["subset"] == s]
        S["severity_real"] = {g: severity_block(rs) for g, rs in groups.items() if rs}
    if sir2:
        S["counts"]["sir2_correlation_triplets"] = len({(r["subset"], r["image_id"]) for r in sir2})
        S["sir2_correlation"] = sir2_block(sir2, float((info.get("sir2") or {}).get("primary_sigma", 4.0)))
    synth_metrics = REAL_METRICS + REGION_KEYS + ("PSNR_low_legacy", "PSNR_med_legacy", "PSNR_high_legacy")
    if syn:
        S["counts"]["restoration_synthetic_images"] = len({r["image_id"] for r in syn})
        S["restoration_synthetic"] = restoration_block(
            syn, SYNTH_ARMS, synth_metrics, "source",
            ("PSNR", "PSNR_masked", "SSIM", "SSIM_masked", "PSNR_low", "PSNR_high", "PSNR_outside"))
    if real:
        groups: Dict[str, List] = {}
        for s in dict.fromkeys(r["subset"] for r in real):
            groups[s] = [r for r in real if r["subset"] == s]
        sir = [r for r in real if r["dataset"] == "sir2"]
        if sir and len({r["subset"] for r in sir}) > 1:
            groups["sir2 (pooled)"] = sir
        groups["all real (pooled)"] = list(real)
        S["restoration_real"] = {g: restoration_block(rs, MAIN_ARMS + (LEARNED_BASE,), REAL_METRICS, "scene",
                                                      ("PSNR", "PSNR_masked", "SSIM", "SSIM_masked", "PSNR_outside"))
                                 for g, rs in groups.items()}
        S["counts"]["restoration_real_images"] = {g: b["n_images"] for g, b in S["restoration_real"].items()}
        ri = info.get("real") or {}
        S["real_subset"] = {k: ri.get(k) for k in ("available", "listed", "sir2_every", "subset_rule", "max_side",
                                                   "skipped_size_mismatch", "full_run_command")}
        full = ri.get("sir2_every", 1) == 1 and not ri.get("limit")
        n_avail = sum((ri.get("available") or {}).values())
        if ri.get("elapsed_s") and ri.get("n_images"):
            per = float(ri["elapsed_s"]) / float(ri["n_images"])
            S["real_subset"].update({"n_evaluated": ri.get("n_images"), "n_available": n_avail,
                                     "seconds_per_image_2_workers": per,
                                     "estimated_full_run_minutes": per * n_avail / 60.0,
                                     "elapsed_minutes": float(ri["elapsed_s"]) / 60.0})
        S["real_note"] = (f"Longer side at most {ri.get('max_side')} px (area downscale), as in "
                          f"`scripts/run_real_eval.py`. Images: {ri.get('subset_rule')}. "
                          + ("This is the complete set. " if full else
                             f"This is a SUBSET ({ri.get('n_images')} of {n_avail} pairs; "
                             f"{_f(S['real_subset'].get('elapsed_minutes'), 0)} min with 2 workers, the complete set "
                             f"would take about {_f(S['real_subset'].get('estimated_full_run_minutes'), 0)} min); full "
                             f"run: `{ri.get('full_run_command')}`. ")
                          + "The oracle arm uses the pair target of (mixture, transmission). Pooled lines are "
                            "image-weighted.")
    S["notes"] = [
        "Arms differ in the severity map only (all pass severity=sev so that the structure maps are shared), except "
        "that the learned arm also uses its own operating point (floor applied to the map, dcp_power) chosen on the "
        "validation sources of the calibration split; the classical arm keeps the base config's operating point.",
        "The oracle arms use information from the clean image and are upper bounds, not methods.",
        "The network was trained on synthetic 256 x 256 calibration images only; the real sets measure transfer.",
        "Paired tests: image-level differences with the source photograph (synthetic) or the scene (real) as the "
        "cluster; CI = cluster bootstrap of the mean difference, p = exact / Monte-Carlo sign-flip test on the "
        "cluster means (rsgar.evaluation.statistical_tests). No multiplicity correction is applied.",
        "The synthetic test split shares the two procedural source generators (dead_leaves, smooth_procedural) "
        "with the calibration split by name; every procedural image is an independent random draw.",
        "runtime_s of rsgar_classical includes the classical severity estimate; runtime_s of rsgar_learned and "
        "rsgar_learned_base_op is the network (one CPU thread) plus the restoration and leaves out the classical "
        "feature pass these arms share through severity=sev; rsgar_learned_standalone (synthetic split) is the "
        "timing of a pipeline that never runs the classical estimator.",
        "rsgar_learned_base_op is a control (the learned map at the classical arm's operating point), not a "
        "selected setting: it separates the effect of the map from the effect of the operating point.",
        "The operating-point rule saw calibration images only; where the selected setting trades high-severity "
        "PSNR for low-severity preservation, that is the rule's doing (mean low-severity loss <= 1 dB and tail "
        "share <= the limit in every fold come before the mean PSNR).",
    ]
    S["notes"] += tree_notes
    write_json(out / "summary.json", S)
    (out / "summary.md").write_text(summary_markdown(S) + "\n")
    print(f"[summary] wrote {_rel(out / 'summary.json')} and {_rel(out / 'summary.md')}", flush=True)


# ==========================================================================
# main
# ==========================================================================
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS), help="parts to run, in the given order")
    ap.add_argument("--limit", type=int, default=0,
                    help="first N images of every set / reporting subset (0 = all); for smoke runs")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=2, help=f"worker processes (at most {MAX_WORKERS_CAP})")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="trained network (rsgar.learned_severity)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="base pipeline config")
    ap.add_argument("--split", default=None, help="split.json of the training run (default: <out-dir>/split.json)")
    ap.add_argument("--operating-point", default=None,
                    help="operating_point.json to read / write (default: <out-dir>/operating_point.json)")
    ap.add_argument("--candidates", nargs="+", default=None, metavar="NAME=MODEL[:TRAIN_DIR]",
                    help="select: trained variants to put through the grid (default: --model alone)")
    ap.add_argument("--promote", action="store_true",
                    help="select: copy the chosen candidate's model to --model and its training record to --out-dir")
    ap.add_argument("--reuse-rows", action="store_true",
                    help="select: keep the rows of maps that <out-dir>/operating_point_rows.csv already holds for the "
                         "same images, grid and model file, and compute only the missing ones")
    ap.add_argument("--select-include-clean", action="store_true",
                    help="select: let the rule see the reflection-free validation images too (default: images with "
                         "a reflection only, as stage 0 of run_rq_experiments.py)")
    ap.add_argument("--classical-grid", action="store_true",
                    help="select: also run the classical estimator through the grid (for the record only)")
    ap.add_argument("--calib", default=str(CALIB_DIR), help="calibration split (no other folder is accepted)")
    ap.add_argument("--test", default=str(TEST_DIR), help="synthetic test split")
    ap.add_argument("--real", default=str(REAL_DIR), help="root of the real-photo subsets")
    ap.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE, help="longer side of real photographs")
    ap.add_argument("--sir2-corr-n", type=int, default=40,
                    help="sir2: number of triplets, selected as in validate_severity_target.py (0 = all triplets)")
    ap.add_argument("--sir2-every", type=int, default=1,
                    help="real: evaluate every k-th pair of each SIR2 sub-collection (1 = all); Real20 and Nature "
                         "are always complete")
    a = ap.parse_args(argv)
    a.out_dir = Path(a.out_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.workers = clamp_workers(a.workers)
    a.split = a.split or str(a.out_dir / "split.json")
    a.operating_point = Path(a.operating_point) if a.operating_point else a.out_dir / "operating_point.json"
    if not Path(a.config).is_file():
        raise SystemExit(f"config file not found: {a.config}")
    cfg = load_config(str(a.config))
    needs_model = any(p in a.parts for p in ("severity", "sir2", "synthetic", "real")) or \
        ("select" in a.parts and not a.candidates)
    for part in a.parts:
        if part == "select":
            run_select(a, cfg)
        else:
            if part != "summary" and needs_model and not Path(a.model).is_file():
                raise SystemExit(f"model not found: {a.model}")
            if part == "severity":
                run_synthetic(a, cfg, True, False)
            elif part == "synthetic":
                run_synthetic(a, cfg, False, True)
            elif part == "sir2":
                run_sir2(a, cfg)
            elif part == "real":
                run_real(a, cfg)
            elif part == "summary":
                run_summary(a, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
