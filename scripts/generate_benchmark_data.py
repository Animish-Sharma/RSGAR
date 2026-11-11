#!/usr/bin/env python
"""Generate the physics-based synthetic benchmark (Deliverable 1) and calibrate the
severity estimator on the *calibration* split only.

Splits (disjoint source images between ``calib`` and every test split):

* ``calib``  – random scenarios, ~10 % reflection-free; used for feature
  normalisation, supervised fusion (L1-logistic for every family subset, plus a
  gradient-boosted alternative for the full five-family models, chosen by
  source-grouped cross-validation) and operating-point tuning.
* ``test``   – random scenarios (RQ1–RQ3).
* ``clean``  – reflection-free test images (identity / false-positive analysis).
* ``rq4/<factor>_<level>`` – controlled scenarios for RQ4 (one factor pinned,
  all others random): glass ∈ {single, double}, lighting ∈ {daylight, lowlight},
  reflection ∈ {specular, diffuse}, texture ∈ {textured, smooth}.

Real-world data: any SIR2 / Real20 / Nature folder (or a folder of unpaired
photos) placed under ``data/real`` is indexed and listed in the manifest.

Usage::

    python scripts/generate_benchmark_data.py --size 256 --n-calib 120 --n-test 120 --n-rq4 24

Append mode (more RQ4 images without regenerating anything else)::

    python scripts/generate_benchmark_data.py --only-rq4 --n-rq4 60

tops every ``rq4/<factor>_<level>`` condition up to 60 images. Sample ``k`` of a
split is by definition the ``k``-th draw of that split's random stream
(``numpy.random.default_rng(split seed)``; RQ4 conditions use seeds 41–48), so the
append mode re-plays the stream past the images already on disk (checking that it
reproduces their ``meta.json``) and writes only the folders that are missing. The
result is the same RQ4 data a full run with ``--n-rq4 60`` would write, however
many top-ups led there. Existing folders are never rewritten or deleted, no other
split is touched, nothing is downloaded and no calibration is run; only the
``rq4/*`` counts of ``manifest.json`` are updated.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsgar.calibration import all_family_subsets, calibrate  # noqa: E402
from rsgar.config import load_config  # noqa: E402
from rsgar.features import FAMILY_NAMES  # noqa: E402
from rsgar.physics_synthesis import (ImageBank, RealReflectionDataset, SyntheticReflectionDataset,  # noqa: E402
                                     download_kodak, params_to_meta, read_image, sample_params, save_sample,
                                     synthesize)
from rsgar.severity.fusion import DEFAULT_CALIBRATION, install_calibration  # noqa: E402

# Per-image seed id recorded in meta.json: ``split seed * SEED_BLOCK + k`` (calib 11xxx, test 22xxx, clean 33xxx,
# RQ4 41xxx–48xxx). A split can therefore hold at most SEED_BLOCK images before its ids reach the next block.
SEED_BLOCK = 1000
RQ4_FIRST_SEED = 41
RQ4_FACTORS = (("glass", ("single", "double")), ("lighting", ("daylight", "lowlight")),
               ("reflection", ("specular", "diffuse")), ("texture", ("textured", "smooth")))
# meta.json entries that are computed from the pixels (compared with a tolerance when a stream is re-played);
# every other entry is a direct random draw or a label and must match exactly
DERIVED_META = ("ghosts", "fresnel_r", "input_psnr", "sigma_r_mean", "W_mean", "severity_abs_mean")
RQ4_STAGING = ".rq4_append_tmp"


class AppendError(RuntimeError):
    """The RQ4 append mode cannot continue the existing data (nothing has been written for the failing step)."""


def rq4_conditions() -> List[Tuple[str, int, Dict[str, str]]]:
    """``(name, split seed, scenario keywords)`` of the eight RQ4 conditions, in generation order."""
    out, seed = [], RQ4_FIRST_SEED
    for factor, levels in RQ4_FACTORS:
        for lv in levels:
            out.append((f"{factor}_{lv}", seed, {factor: lv}))
            seed += 1
    return out


def iter_samples(bank: ImageBank, size: int, seed: int, clean_frac: float = 0.0, glass=None, lighting=None,
                 reflection=None, texture=None, all_clean: bool = False) -> Iterator[Tuple[int, Dict, Dict]]:
    """Endless deterministic sample stream of one split: yields ``(k, sample, meta)`` for ``k = 0, 1, 2, …``.

    All samples of a split are drawn in order from one generator, ``default_rng(seed)``, so sample ``k`` depends
    only on ``(bank, size, seed, scenario, k)`` and never on how many samples are requested in total.
    """
    rng = np.random.default_rng(seed)
    for k in itertools.count():
        p = sample_params(rng, glass=glass, lighting=lighting, reflection=reflection, seed=seed * SEED_BLOCK + k)
        if all_clean or rng.uniform() < clean_frac:
            p.mask_type = "none"
            p.glass_type = "none"
            p.noise_shot = p.noise_read = 0.0
        tname, t0 = bank.sample(size, rng, texture=texture)
        rname, r0 = bank.sample(size, rng, exclude=tname)
        s = synthesize(t0, r0, p, rng)
        scen = dict(p.scenario)
        scen["texture"] = texture or "random"
        meta = params_to_meta(p, {"transmission_source": tname, "reflection_source": rname, "scenario": scen,
                                  "clean": p.mask_type == "none",
                                  "input_psnr": float(10 * np.log10(1 / max(np.mean((s["mixture"] - s["transmission"]) ** 2), 1e-10))),
                                  "sigma_r_mean": float(s["sigma_r"].mean()),
                                  "W_mean": float(s["W"].mean()),
                                  "severity_abs_mean": float(s["severity_abs"].mean())})
        yield k, s, meta


def generate_split(out: Path, bank: ImageBank, n: int, size: int, seed: int, clean_frac: float = 0.0,
                   glass=None, lighting=None, reflection=None, texture=None, all_clean: bool = False) -> int:
    out.mkdir(parents=True, exist_ok=True)
    stream = iter_samples(bank, size, seed, clean_frac, glass=glass, lighting=lighting, reflection=reflection,
                          texture=texture, all_clean=all_clean)
    for k, s, meta in itertools.islice(stream, max(n, 0)):
        save_sample(out, f"{k:04d}", s, meta)
    return n


# ---------------------------------------------------------------------------------------------- RQ4 append mode
def _meta_mismatch(stored: Dict, replayed: Dict) -> Optional[str]:
    """First difference between a stored ``meta.json`` and the re-played metadata (``None`` if they agree)."""
    new = json.loads(json.dumps(replayed, default=float))            # exactly what save_sample would have written
    for key in sorted(set(stored) | set(new)):
        if key not in stored or key not in new:
            return f"'{key}' is {'missing from the stored meta.json' if key not in stored else 'not generated any more'}"
        a, b = stored[key], new[key]
        if key in DERIVED_META:
            try:
                fa, fb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
                ok = fa.shape == fb.shape and bool(np.allclose(fa, fb, rtol=1e-4, atol=1e-6))
            except (TypeError, ValueError):
                ok = False
        else:
            ok = a == b
        if not ok:
            return f"'{key}': stored {a!r}, regenerated {b!r}"
    return None


def _existing_rq4(cond_dir: Path, size: int) -> int:
    """Number of samples of a condition that needs a top-up, after checking they are the folders 0000 … n-1."""
    if not cond_dir.is_dir():
        return 0
    complete = set(SyntheticReflectionDataset(cond_dir).ids)
    numbered = {p.name for p in cond_dir.iterdir() if p.is_dir() and re.fullmatch(r"\d{4}", p.name)}
    expected = {f"{k:04d}" for k in range(len(complete))}
    if complete != expected or numbered != expected:
        odd = sorted((complete | numbered) ^ expected)
        raise AppendError(f"{cond_dir}: the sample folders are not the contiguous run 0000…{max(len(complete) - 1, 0):04d} "
                          f"of complete samples (unexpected, missing or incomplete: {', '.join(odd[:8])}); "
                          "repair the folder by hand – the append mode never deletes or overwrites anything")
    if complete:
        shape = read_image(cond_dir / "0000" / "mixture.png").shape[:2]
        if shape != (size, size):
            raise AppendError(f"{cond_dir}: existing images are {shape[1]}×{shape[0]} px but --size is {size}; "
                              f"pass --size {shape[0]}")
    return len(complete)


def _sync_rq4_manifest(data: Path, size: int) -> Dict:
    """Set the ``rq4/<condition>`` counts of ``manifest.json`` to what is on disk; keep every other entry as it is.

    The file is rewritten (atomically) only if a count changed. If there is no manifest yet, one is created by
    indexing the existing splits, exactly as ``--skip-generation`` does.
    """
    path = data / "manifest.json"
    syn = data / "synthetic"
    if path.exists():
        with open(path) as f:
            manifest = json.load(f)
        before = json.dumps(manifest)
    else:
        manifest, before = {"size": size, "splits": {}}, None
        for split in ("calib", "test", "clean"):
            if (syn / split).is_dir():
                manifest["splits"][split] = len(SyntheticReflectionDataset(syn / split))
        for d in sorted((syn / "rq4").glob("*")) if (syn / "rq4").is_dir() else []:
            if d.is_dir():
                manifest["splits"][f"rq4/{d.name}"] = len(SyntheticReflectionDataset(d))
    splits = manifest.setdefault("splits", {})
    for cond, _, _ in rq4_conditions():
        if (syn / "rq4" / cond).is_dir():
            splits[f"rq4/{cond}"] = len(SyntheticReflectionDataset(syn / "rq4" / cond))
    if json.dumps(manifest) != before:
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp, path)
    return manifest


def append_rq4(data: Path, n_target: int, size: int) -> Dict[str, int]:
    """Top every RQ4 condition under ``data/synthetic/rq4`` up to ``n_target`` samples (``--only-rq4``).

    New samples continue each condition's own random stream (see :func:`iter_samples`), so they are the samples a
    full generation with ``--n-rq4 n_target`` would have written under the same folder names. A condition that
    already holds ``n_target`` or more samples is left alone. Returns the number of samples added per condition.
    """
    data = Path(data)
    syn = data / "synthetic"
    if n_target > SEED_BLOCK:
        raise AppendError(f"--n-rq4 {n_target} exceeds {SEED_BLOCK}: per-image seed ids (split seed × {SEED_BLOCK} + k) "
                          "would run into the next condition's block")
    if (data / "manifest.json").exists():
        with open(data / "manifest.json") as f:
            recorded = json.load(f).get("size")
        if recorded is not None and recorded != size:
            raise AppendError(f"manifest.json records size {recorded} but --size is {size}; pass --size {recorded}")

    todo = []
    for cond, seed, kw in rq4_conditions():
        cond_dir = syn / "rq4" / cond
        have = len(SyntheticReflectionDataset(cond_dir))
        if have >= n_target:
            print(f"[rq4] {cond}: {have} samples, nothing to do")
            continue
        todo.append((cond, cond_dir, seed, kw, _existing_rq4(cond_dir, size)))
    added = {cond: 0 for cond, _, _ in rq4_conditions()}
    if not todo:
        _sync_rq4_manifest(data, size)
        return added

    bank = ImageBank(data / "external" / "kodak", "test", seed=2)       # the bank of every test-side split
    print(f"[rq4] source scenes: test={len(bank.photos)} photos")
    # 1) re-play each stream past the samples on disk; refuse to write anything if it does not reproduce them
    streams = []
    for cond, cond_dir, seed, kw, have in todo:
        stream = iter_samples(bank, size, seed, **kw)
        for k, _, meta in itertools.islice(stream, have):
            with open(cond_dir / f"{k:04d}" / "meta.json") as f:
                bad = _meta_mismatch(json.load(f), meta)
            if bad:
                raise AppendError(
                    f"rq4/{cond}/{k:04d} is not reproduced by this generator ({bad}). The append mode continues the "
                    "random stream of the existing samples and needs the same source images (data/external/kodak), "
                    "--size and synthesis code that produced them. Nothing was written.")
        if have == 0:
            print(f"[rq4] {cond}: no existing sample to check the source bank against")
        streams.append(stream)
    # 2) write the missing samples: each is completed in a staging folder and moved into place in one rename,
    #    so an interrupted run never leaves a half-written NNNN folder behind
    staging = syn / RQ4_STAGING
    try:
        for (cond, cond_dir, seed, kw, have), stream in zip(todo, streams):
            for k, s, meta in itertools.islice(stream, n_target - have):
                sid = f"{k:04d}"
                if (cond_dir / sid).exists():
                    raise AppendError(f"{cond_dir / sid} appeared while appending; refusing to overwrite it")
                if (staging / cond / sid).exists():
                    shutil.rmtree(staging / cond / sid)                 # scratch of an interrupted earlier run
                tmp = save_sample(staging / cond, sid, s, meta)
                cond_dir.mkdir(parents=True, exist_ok=True)
                os.rename(tmp, cond_dir / sid)
                added[cond] += 1
            print(f"[rq4] {cond}: {have} → {have + added[cond]} samples "
                  f"(seed ids {seed * SEED_BLOCK + have}…{seed * SEED_BLOCK + n_target - 1})")
    finally:
        for d in [staging / cond for cond, *_ in todo] + [staging]:
            try:
                d.rmdir()                                               # empty staging folders only
            except OSError:
                pass
        _sync_rq4_manifest(data, size)                                  # counts follow whatever reached the disk
    return added


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default_config.yaml"))
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--n-calib", type=int, default=120)
    ap.add_argument("--n-test", type=int, default=120)
    ap.add_argument("--n-clean", type=int, default=24)
    ap.add_argument("--n-rq4", type=int, default=24, help="images per RQ4 condition")
    ap.add_argument("--only-rq4", action="store_true",
                    help="append mode: only top every RQ4 condition up to --n-rq4 images (existing images are kept "
                         "byte-identical, nothing is deleted); no other split, no download, no calibration")
    ap.add_argument("--no-download", action="store_true", help="do not download the Kodak suite")
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--skip-calibration", action="store_true")
    ap.add_argument("--ablation-models", action="store_true", default=True,
                    help="also fit the 31 family-subset models used by RQ3")
    args = ap.parse_args(argv)

    data = Path(args.data)
    if args.only_rq4:
        if args.skip_generation:
            ap.error("--only-rq4 generates RQ4 images and cannot be combined with --skip-generation")
        t0 = time.time()
        try:
            added = append_rq4(data, args.n_rq4, args.size)
        except AppendError as e:
            raise SystemExit(f"[rq4] ERROR: {e}")
        print(f"[done] {sum(added.values())} RQ4 images added in {time.time() - t0:.1f}s")
        return
    cfg = load_config(args.config)
    t0 = time.time()
    kodak = data / "external" / "kodak"
    if not args.no_download:
        got = download_kodak(kodak)
        print(f"[data] Kodak images available: {len(got)}")
    syn = data / "synthetic"
    manifest = {"size": args.size, "splits": {}}
    if not args.skip_generation:
        if syn.exists():
            shutil.rmtree(syn)
        calib_bank = ImageBank(kodak, "calib", seed=1)
        test_bank = ImageBank(kodak, "test", seed=2)
        print(f"[data] source scenes: calib={len(calib_bank.photos)} photos, test={len(test_bank.photos)} photos")
        manifest["splits"]["calib"] = generate_split(syn / "calib", calib_bank, args.n_calib, args.size, 11, 0.1)
        manifest["splits"]["test"] = generate_split(syn / "test", test_bank, args.n_test, args.size, 22, 0.0)
        manifest["splits"]["clean"] = generate_split(syn / "clean", test_bank, args.n_clean, args.size, 33,
                                                     all_clean=True)
        for cond, seed, kw in rq4_conditions():
            manifest["splits"][f"rq4/{cond}"] = generate_split(syn / "rq4" / cond, test_bank, args.n_rq4,
                                                               args.size, seed, **kw)
        print(f"[data] synthetic splits written in {time.time() - t0:.1f}s: {manifest['splits']}")
    else:
        # re-index the existing splits so the manifest stays complete when only recalibrating
        for split in ("calib", "test", "clean"):
            if (syn / split).is_dir():
                manifest["splits"][split] = len(SyntheticReflectionDataset(syn / split))
        for d in sorted((syn / "rq4").glob("*")) if (syn / "rq4").is_dir() else []:
            manifest["splits"][f"rq4/{d.name}"] = len(SyntheticReflectionDataset(d))
        print(f"[data] existing synthetic splits: {manifest['splits']}")

    real = RealReflectionDataset(data / "real")
    manifest["real_images"] = len(real)
    manifest["real_with_gt"] = int(sum(1 for _, g in real.items if g is not None))
    print(f"[data] real-world images found under data/real: {len(real)} (paired: {manifest['real_with_gt']})")

    if not args.skip_calibration:
        ds = SyntheticReflectionDataset(syn / "calib")
        samples = list(ds)
        imgs = [s["mixture"] for s in samples]
        tg = [s["severity_abs"] for s in samples]
        # source photograph of every calibration image: cross-validation folds never split a source
        sources = [s["meta"].get("transmission_source", s["id"]) for s in samples]
        del samples
        subsets = all_family_subsets() if args.ablation_models else [tuple(FAMILY_NAMES)]
        t1 = time.time()
        cal, _ = calibrate(imgs, tg, cfg, subsets=subsets, gate_options=(True,),
                           extra_models=[(tuple(FAMILY_NAMES), False)], seed=cfg["seed"], groups=sources)
        cal_path = data / "calibration" / "severity_calibration.json"
        for stale in cal_path.parent.glob(f"{cal_path.stem}.hgb-*.joblib"):
            stale.unlink()                      # models of a previous calibration (re-written below if refitted)
        cal.to_json(cal_path)                   # also writes the gradient-boosted models as joblib files
        for stale in DEFAULT_CALIBRATION.parent.glob(f"{cal_path.stem}.hgb-*.joblib"):
            stale.unlink()
        installed = install_calibration(cal_path, DEFAULT_CALIBRATION)   # JSON + the joblib files it references
        print(f"[calib] {len(cal.models)} supervised fusion models fitted in {time.time() - t1:.1f}s → {cal_path}")
        print(f"[calib] installed as package default: {', '.join(p.name for p in installed)} "
              f"in {DEFAULT_CALIBRATION.parent}")
        full_tag = "+".join(FAMILY_NAMES) + "|gate"
        full = cal.models[full_tag]
        nz = [(n, c) for n, c in zip(full["names"], full["coef"]) if c != 0]
        manifest["calibration"] = {"models": len(cal.models), "full_model_C": full["C"],
                                   "full_model_nonzero": len(nz), "full_model_terms": len(full["names"]),
                                   "n_sources": len(set(sources)), "hgb_models": {}}
        for tag, meta in cal.hgb.items():
            cv = meta["cv"]
            manifest["calibration"]["hgb_models"][tag] = {
                "file": meta["file"], "selected": meta["selected"], "params": meta["params"],
                "clean_weight": meta["clean_weight"],
                "cv_hgb": {k: cv["hgb"][k] for k in ("score", "logloss", "fp_rate", "rmse", "plcc")},
                "cv_logistic": {k: cv["logistic"][k] for k in ("score", "logloss", "fp_rate", "rmse", "plcc")}}
            print(f"[calib] gradient boosting '{tag}': {'SELECTED' if meta['selected'] else 'not selected'} "
                  f"(source-grouped CV, {cv['n_folds']} folds; score {cv['hgb']['score']:.4f} vs logistic "
                  f"{cv['logistic']['score']:.4f}; log-loss {cv['hgb']['logloss']:.4f} vs "
                  f"{cv['logistic']['logloss']:.4f}; clean-pixel FP rate {cv['hgb']['fp_rate']:.3f} vs "
                  f"{cv['logistic']['fp_rate']:.3f})")
        if not cal.hgb:
            print("[calib] no gradient-boosted model fitted (severity.hgb.enabled is false or < 2 sources); "
                  "fusion_model 'auto' uses the logistic model")
    with open(data / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[done] total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
