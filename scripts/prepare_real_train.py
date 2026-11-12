#!/usr/bin/env python3
r"""Build the real *non-test* dataset folders under ``data/real_train/`` (loader layout of ``rsgar.real_data``).

Run with the project environment, in isolated mode (the inputs are downloaded, untrusted files; images are
decoded with ``rsgar.real_data.read_rgb`` = OpenCV only, nothing in ``data/`` is executed)::

    .venv/bin/python -I scripts/prepare_real_train.py            # (re)build all five folders
    .venv/bin/python -I scripts/prepare_real_train.py --check    # only list / verify what is there

Folders written (each ``<folder>/{mixture,transmission}/<name>.<ext>`` + ``index.csv`` in the format of
``data/real/nature/index.csv``: ``subset,name,layer,file,origin,sha256,bytes``; files are byte copies)::

    nature_train/        IBCLN archive natural_I (mixture) / natural_T (transmission), 200 pairs   -> training
    zhang_train_pairs/   Zhang et al. 2018 real pairs minus the 20 Real20 test indices             -> training
    openrr_dev/          OpenRR-5k val_300, indices   1-100                                         -> validation
    openrr_gatecal/      OpenRR-5k val_300, indices 101-200     (reserved: later gate calibration; never read)
    openrr_test/         OpenRR-5k val_300, indices 201-300     (reserved: untouched test; never read)

The ``testB`` / ``testA1`` folders of the IBCLN archive (= the Nature test set) are never opened.  For the
two reserved OpenRR folders this script only copies bytes and computes the two hashes of the de-duplication
below (no metric, no statistic, no picture of their content is produced or stored).

De-duplication against the test sets
====================================
Reference: **every** image file under ``data/real/{sir2,real20,nature}`` (mixtures, transmissions and
reflection layers).  A candidate pair is dropped when its mixture or its transmission

* has the SHA-256 of a reference file, or
* has a 64-bit dHash within Hamming distance ``<= 6`` of a reference file's dHash (dHash: grey image,
  area-resized to 9 x 8, one bit per horizontally adjacent pair ``left < right``).

Second check (leakage between the new folders): a training pair (Nature-train, Zhang-train) that matches an
OpenRR image of any role, and an ``openrr_dev`` pair that matches an ``openrr_gatecal`` / ``openrr_test``
image, is dropped as well.  Near-duplicates *inside* one folder are only counted (sequences of one capture
session; the validation fold of the training script is grouped by contiguous index blocks for that reason).
Every check and every drop is written to ``data/real_train/dedup_log.json`` and ``dedup_matches.csv``.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsgar import real_data as RD  # noqa: E402

TRAIN_ROOT = ROOT / "data" / "real_train"
TEST_ROOT = ROOT / "data" / "real"
TEST_SETS = ("sir2", "real20", "nature")
IBCLN = TRAIN_ROOT / "_ibcln_extract"
ZHANG = TRAIN_ROOT / "zhang_train"
OPENRR_MIX = TRAIN_ROOT / "openrr5k_val" / "val_300_blended" / "val_300" / "blended"
OPENRR_TRA = TRAIN_ROOT / "openrr5k_val" / "val_300_transmission" / "transmission_layer"
FOLDERS = ("nature_train", "zhang_train_pairs", "openrr_dev", "openrr_gatecal", "openrr_test")
TRAIN_FOLDERS = ("nature_train", "zhang_train_pairs")
RESERVED = ("openrr_gatecal", "openrr_test")
OPENRR_ROLES = {"openrr_dev": (1, 100), "openrr_gatecal": (101, 200), "openrr_test": (201, 300)}
DHASH_MAX_HAMMING = 6
FORBIDDEN_IBCLN = ("testB", "testA1", "testA2")


# --------------------------------------------------------------------------
# hashes
# --------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_array(rgb: np.ndarray) -> int:
    """64-bit difference hash of a float RGB (or grey) image in ``[0, 1]``."""
    import cv2
    a = np.asarray(rgb, np.float32)
    g = a if a.ndim == 2 else (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])
    small = cv2.resize(np.ascontiguousarray(g), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def dhash_file(path: Path) -> Tuple[int, Tuple[int, int]]:
    img = RD.read_rgb(path)
    return dhash_array(img), (int(img.shape[0]), int(img.shape[1]))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def image_files(folder: Path) -> List[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in RD.IMG_EXT
                  and not any(part.startswith((".", "_")) for part in p.relative_to(folder).parts))


def reference_hashes() -> List[Dict]:
    """sha256 + dHash of every image file of the three test sets."""
    refs = []
    for ds in TEST_SETS:
        for p in image_files(TEST_ROOT / ds):
            d, _ = dhash_file(p)
            refs.append({"file": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "dhash": d})
    return refs


# --------------------------------------------------------------------------
# candidates
# --------------------------------------------------------------------------
def nature_candidates() -> Tuple[List[Dict], Dict]:
    mix, tra = RD._images(IBCLN / "natural_I"), RD._images(IBCLN / "natural_T")
    names = sorted(set(mix) & set(tra), key=RD.natural_key)
    info = {"mixtures": len(mix), "transmissions": len(tra), "pairs": len(names),
            "unpaired": sorted(set(mix) ^ set(tra), key=RD.natural_key)}
    return [{"folder": "nature_train", "name": n, "mixture": mix[n], "transmission": tra[n],
             "origin_mixture": f"ibcln:natural_I/{mix[n].name}",
             "origin_transmission": f"ibcln:natural_T/{tra[n].name}"} for n in names], info


def _complete(path: Path) -> bool:
    """Non-empty, and a JPEG ends with its end-of-image marker (a file the download job is still writing does not)."""
    size = path.stat().st_size
    if size == 0:
        return False
    if path.suffix.lower() in (".jpg", ".jpeg"):
        with open(path, "rb") as f:
            f.seek(max(0, size - 64))
            return b"\xff\xd9" in f.read()
    return True


def zhang_candidates() -> Tuple[List[Dict], Dict]:
    mix, tra = RD._images(ZHANG / "blended"), RD._images(ZHANG / "transmission_layer")
    log_path = TRAIN_ROOT / "download_log.json"
    log = None
    if log_path.is_file():
        try:
            with open(log_path) as f:
                log = json.load(f)
        except (OSError, ValueError):
            log = None
    out, skipped_test, unpaired = [], [], []
    for stem in sorted(set(mix) | set(tra), key=RD.natural_key):
        try:
            idx = int(stem)
        except ValueError:
            unpaired.append(stem)
            continue
        if idx in RD.REAL20_TEST_INDICES:
            skipped_test.append(stem)
            continue
        if stem not in mix or stem not in tra:
            unpaired.append(stem)
            continue
        if not (_complete(mix[stem]) and _complete(tra[stem])):     # empty, or a JPEG still being written
            unpaired.append(stem)
            continue
        name = f"{idx:03d}"
        out.append({"folder": "zhang_train_pairs", "name": name, "mixture": mix[stem], "transmission": tra[stem],
                    "origin_mixture": f"zhang2018:real/blended/{mix[stem].name}",
                    "origin_transmission": f"zhang2018:real/transmission_layer/{tra[stem].name}"})
    info = {"mixtures": len(mix), "transmissions": len(tra), "pairs": len(out),
            "dropped_real20_test_indices": skipped_test, "incomplete_or_unpaired": unpaired,
            "download_log_present": log is not None}
    return out, info


def openrr_candidates() -> Tuple[List[Dict], Dict]:
    mix, tra = RD._images(OPENRR_MIX), RD._images(OPENRR_TRA)
    out, unpaired = [], []
    for stem in sorted(set(mix) | set(tra), key=RD.natural_key):
        if stem not in mix or stem not in tra or not stem.startswith("val_"):
            unpaired.append(stem)
            continue
        idx = int(stem.split("_", 1)[1])
        role = next((r for r, (lo, hi) in OPENRR_ROLES.items() if lo <= idx <= hi), None)
        if role is None:
            unpaired.append(stem)
            continue
        out.append({"folder": role, "name": stem, "index": idx, "mixture": mix[stem], "transmission": tra[stem],
                    "origin_mixture": f"openrr5k:val_300_blended.zip:val_300/blended/{mix[stem].name}",
                    "origin_transmission": f"openrr5k:val_300_transmission.zip:transmission_layer/{tra[stem].name}"})
    info = {"mixtures": len(mix), "transmissions": len(tra), "pairs": len(out), "unpaired": unpaired,
            "roles": {r: f"val_{lo:04d}..val_{hi:04d}" for r, (lo, hi) in OPENRR_ROLES.items()}}
    return out, info


# --------------------------------------------------------------------------
# main steps
# --------------------------------------------------------------------------
def hash_candidates(cands: List[Dict]) -> None:
    for c in cands:
        for layer in ("mixture", "transmission"):
            c[f"sha_{layer}"] = sha256_file(c[layer])
            c[f"dhash_{layer}"], c[f"shape_{layer}"] = dhash_file(c[layer])
        c["same_size"] = c["shape_mixture"] == c["shape_transmission"]


def match_against(c: Dict, refs: Sequence[Dict], ref_kind: str) -> List[Dict]:
    hits = []
    for layer in ("mixture", "transmission"):
        sha, dh = c[f"sha_{layer}"], c[f"dhash_{layer}"]
        for r in refs:
            if sha == r["sha256"]:
                hits.append({"layer": layer, "reference": r["file"], "kind": ref_kind, "rule": "sha256", "hamming": 0})
                continue
            d = hamming(dh, r["dhash"])
            if d <= DHASH_MAX_HAMMING:
                hits.append({"layer": layer, "reference": r["file"], "kind": ref_kind, "rule": "dhash", "hamming": d})
    return hits


def cand_refs(cands: Sequence[Dict], folders: Sequence[str]) -> List[Dict]:
    refs = []
    for c in cands:
        if c["folder"] in folders:
            for layer in ("mixture", "transmission"):
                refs.append({"file": f"{c['folder']}/{c['name']}:{layer}", "sha256": c[f"sha_{layer}"],
                             "dhash": c[f"dhash_{layer}"]})
    return refs


def within_folder_near_duplicates(cands: Sequence[Dict]) -> Dict[str, int]:
    out = {}
    for folder in FOLDERS:
        cs = [c for c in cands if c["folder"] == folder]
        n = 0
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                if hamming(cs[i]["dhash_mixture"], cs[j]["dhash_mixture"]) <= DHASH_MAX_HAMMING:
                    n += 1
        out[folder] = n
    return out


def write_folders(cands: Sequence[Dict]) -> Dict[str, int]:
    for folder in FOLDERS:
        d = TRAIN_ROOT / folder
        if d.exists():
            if d.resolve().parent != TRAIN_ROOT.resolve():
                raise SystemExit(f"refusing to remove {d}")
            shutil.rmtree(d)
    counts = {}
    for folder in FOLDERS:
        idx = RD._Index(TRAIN_ROOT / folder)
        n = 0
        for c in cands:
            if c["folder"] != folder or c.get("dropped"):
                continue
            idx.add(folder, "", c["name"], "mixture", c["mixture"], c["origin_mixture"])
            idx.add(folder, "", c["name"], "transmission", c["transmission"], c["origin_transmission"])
            n += 1
        for layer in ("mixture", "transmission"):
            (TRAIN_ROOT / folder / layer).mkdir(parents=True, exist_ok=True)
        idx.write()
        counts[folder] = n
    return counts


def verify(decode: bool = True) -> Dict[str, Dict]:
    """``list_pairs`` over the five folders; the non-reserved ones are also decoded with ``load_pair``."""
    out = {}
    present = [f for f in FOLDERS if any(x[0] == f for x in RD.discover(TRAIN_ROOT))]
    pairs = RD.list_pairs(TRAIN_ROOT, present) if present else []
    for folder in FOLDERS:
        ps = [p for p in pairs if p.subset == folder]
        rec = {"listed_pairs": len(ps)}
        if decode and folder not in RESERVED:
            shapes, mism = [], 0
            for p in ps:
                try:
                    r = RD.load_pair(p)
                    shapes.append(r.native_shape)
                except RD.SizeMismatch:
                    mism += 1
            rec.update({"decoded": len(shapes), "size_mismatch": mism,
                        "min_side": int(min(min(s) for s in shapes)) if shapes else None,
                        "max_side": int(max(max(s) for s in shapes)) if shapes else None,
                        "sizes": sorted({f"{w}x{h}" for h, w in shapes})[:12]})
        out[folder] = rec
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--check", action="store_true", help="only verify the folders that exist")
    a = ap.parse_args(argv)
    if a.check:
        print(json.dumps(verify(), indent=1))
        return 0
    for forbidden in FORBIDDEN_IBCLN:          # guard: the Nature test folders are never part of a candidate list
        assert all(forbidden not in str(p) for p in (IBCLN / "natural_I", IBCLN / "natural_T"))

    print("[refs] hashing the test sets ...", flush=True)
    refs = reference_hashes()
    print(f"[refs] {len(refs)} test image files", flush=True)
    nat, nat_info = nature_candidates()
    zh, zh_info = zhang_candidates()
    orr, orr_info = openrr_candidates()
    cands = nat + zh + orr
    print(f"[cands] nature {len(nat)}, zhang {len(zh)}, openrr {len(orr)}; hashing ...", flush=True)
    hash_candidates(cands)

    matches = []
    for c in cands:
        hits = match_against(c, refs, "test_set")
        if c["folder"] in TRAIN_FOLDERS:
            hits += match_against(c, cand_refs(cands, tuple(OPENRR_ROLES)), "openrr")
        elif c["folder"] == "openrr_dev":
            hits += match_against(c, cand_refs(cands, RESERVED), "openrr_reserved")
        if not c["same_size"]:
            c["dropped"] = "mixture and transmission differ in size"
        if hits:
            c["dropped"] = "; ".join(sorted({f"{h['kind']}:{h['rule']}" for h in hits}))
            for h in hits:
                matches.append({"folder": c["folder"], "name": c["name"], **h})
    near_dups = within_folder_near_duplicates(cands)
    counts = write_folders(cands)
    ver = verify()
    dropped = [{"folder": c["folder"], "name": c["name"], "reason": c["dropped"]} for c in cands if c.get("dropped")]

    with open(TRAIN_ROOT / "dedup_matches.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=("folder", "name", "layer", "reference", "kind", "rule", "hamming"))
        w.writeheader()
        w.writerows(matches)
    log = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/prepare_real_train.py",
        "rule": {"sha256": "identical bytes", "dhash": f"64-bit dHash (grey, area-resized to 9x8), Hamming <= "
                                                        f"{DHASH_MAX_HAMMING}",
                 "reference_sets": [f"data/real/{d}" for d in TEST_SETS],
                 "reference_files": "every image file (mixture, transmission, reflection)",
                 "cross_checks": "training pairs vs all OpenRR roles; openrr_dev vs openrr_gatecal/openrr_test"},
        "n_reference_files": len(refs),
        "sources": {"nature_train": nat_info, "zhang_train_pairs": zh_info, "openrr": orr_info},
        "n_candidates": {f: sum(c["folder"] == f for c in cands) for f in FOLDERS},
        "n_written": counts,
        "dropped": dropped,
        "n_matches": len(matches),
        "matches_file": "data/real_train/dedup_matches.csv",
        "within_folder_near_duplicate_mixture_pairs": near_dups,
        "verify_list_pairs": ver,
        "reserved_note": "openrr_gatecal and openrr_test: bytes copied, SHA-256 and dHash computed for this check "
                         "only; not decoded otherwise, not looked at, no statistic recorded",
    }
    with open(TRAIN_ROOT / "dedup_log.json", "w") as f:
        json.dump(log, f, indent=1)
    print(json.dumps({k: log[k] for k in ("n_candidates", "n_written", "n_matches", "dropped",
                                          "within_folder_near_duplicate_mixture_pairs", "verify_list_pairs")},
                     indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
