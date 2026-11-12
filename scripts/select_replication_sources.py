#!/usr/bin/env python
"""Assign COCO val2017 photographs to the source groups of the replication study (fixed, outcome-independent rule).

Rule (``rsgar.balanced_synthesis.select_sources``): order the 5,000 file names by
``sha256("rsgar-coco-v1:" + file name)``; a candidate is a colour image (mean over pixels of max - min channel
> 2/255) whose short side is >= 320 px; drop a candidate whose 64-bit dHash is within Hamming distance <= 6 of
any photo of ``data/external/kodak``, ``data/external/bsds500``, the built-in skimage / matplotlib photos of
``ImageBank``, or of any earlier candidate; assign the rest in order: 150 ``confirm``, 30 ``confirm_reserve``,
150 ``dev1``, 150 ``dev2``, 50 ``spare``.

Writes ``<coco>/assignment.csv`` (group, index in group, order rank, file name, source id, file sha256, dHash),
the same CSV to ``docs/replication_sources.csv`` and ``<coco>/selection_stats.json``.

The file list is ``<coco>/val2017_members.csv`` (name, size, CRC-32 of every archive member). Every scanned
image must be present under ``<coco>/images`` and match its member's size and CRC-32. The assignment depends
only on the files up to the last one assigned, so the scan stops there unless ``--scan-all`` is given.

Archive mode (``--archive val2017.zip``): extract the ``val2017/<12 digits>.jpg`` members byte for byte into
``<coco>/images`` (strict name pattern, flat, nothing decoded or executed; files already present must be
identical), write the member list from the archive, record the archive's size and sha256 in
``<coco>/archive.json``, check that the assignment is unchanged (``--check``), and with ``--delete-archive``
delete the archive afterwards. Run with ``python -I`` from outside ``data/``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsgar import balanced_synthesis as B  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", default=str(ROOT / "data" / "external" / "coco_val2017"))
    ap.add_argument("--kodak", default=str(ROOT / "data" / "external" / "kodak"))
    ap.add_argument("--bsds", default=str(ROOT / "data" / "external" / "bsds500"))
    ap.add_argument("--docs-copy", default=str(ROOT / "docs" / "replication_sources.csv"))
    ap.add_argument("--archive", default=None, help="val2017.zip to extract first (see the module docstring)")
    ap.add_argument("--delete-archive", action="store_true", help="with --archive: delete it after a clean check")
    ap.add_argument("--scan-all", action="store_true", help="scan every file (statistics over all 5,000)")
    ap.add_argument("--check", action="store_true",
                    help="do not write the CSVs: fail unless the rule reproduces the existing assignment.csv")
    args = ap.parse_args(argv)

    coco = Path(args.coco)
    images = coco / "images"
    members_csv = coco / "val2017_members.csv"
    t0 = time.time()
    archive_info = None
    if args.archive:
        zpath = Path(args.archive)
        res = B.extract_coco_archive(zpath, images)
        archive_info = {"file": zpath.name, "bytes": zpath.stat().st_size, "sha256": B.sha256_file(zpath),
                        "extracted": {k: v for k, v in res["counts"].items() if k != "skipped_names"},
                        "skipped_names": res["counts"]["skipped_names"][:50]}
        if members_csv.exists():
            old = {m["name"]: (m["size"], m["crc32"]) for m in B.read_members(members_csv)}
            new = {m["name"]: (m["size"], m["crc32"]) for m in res["members"]}
            if old != new:
                raise SystemExit(f"[select] the archive's member list differs from {members_csv}")
        else:
            B.write_members(members_csv, res["members"])
        with open(coco / "archive.json", "w") as f:
            json.dump(archive_info, f, indent=2)
        print(f"[select] archive {zpath.name}: {archive_info['bytes']} bytes, sha256 {archive_info['sha256']}, "
              f"{archive_info['extracted']}")
    members = B.read_members(members_csv)
    print(f"[select] {len(members)} archive members; images under {images}")
    refs = B.reference_hashes(args.kodak, args.bsds)
    print(f"[select] {len(refs)} reference photos (Kodak, built-ins, BSDS500)")
    rows, st = B.select_sources(images, members, refs, scan_all=args.scan_all or bool(args.archive))
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    st["source_list_sha256"] = {g: B.source_list_sha256(v) for g, v in groups.items()}
    st["rule"] = {"order_prefix": B.ORDER_PREFIX, "min_side": B.MIN_SIDE, "grey_threshold": B.GREY_THRESHOLD,
                  "dhash_max_distance": B.DHASH_MAX_DISTANCE, "groups": list(B.GROUPS)}
    st["members_csv_sha256"] = B.sha256_file(members_csv)
    out_csv = coco / "assignment.csv"
    if args.check or args.archive:
        if not out_csv.exists():
            raise SystemExit(f"[select] --check: {out_csv} does not exist")
        tmp = coco / ".assignment_check.csv"
        B.write_assignment(tmp, rows)
        same = tmp.read_bytes() == out_csv.read_bytes()
        tmp.unlink()
        if not same:
            raise SystemExit("[select] the rule does NOT reproduce the existing assignment.csv")
        print("[select] check passed: the rule reproduces assignment.csv byte for byte")
    else:
        B.write_assignment(out_csv, rows)
        Path(args.docs_copy).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_csv, args.docs_copy)
        print(f"[select] wrote {out_csv} and {args.docs_copy}")
    st["assignment_csv_sha256"] = B.sha256_file(out_csv)
    st_path = coco / ("selection_stats_full_scan.json" if (args.scan_all or args.archive) else "selection_stats.json")
    with open(st_path, "w") as f:
        json.dump(st, f, indent=2)
    print(f"[select] scanned {st['scanned']} of {st['members']} files (order ranks 0..{st['last_rank_scanned']}): "
          f"{st['undecodable']} undecodable, {st['greyscale']} greyscale, {st['small']} short side < "
          f"{B.MIN_SIDE}, {st['candidates']} candidates, {st['dup_reference']} near-duplicates of a reference "
          f"{st['dup_reference_by_set']}, {st['dup_earlier_candidate']} of an earlier candidate, {st['kept']} kept")
    for g, h in st["source_list_sha256"].items():
        print(f"[select]   {g}: {len(groups[g])} sources, source list sha256 {h}")
    if args.archive and args.delete_archive:
        Path(args.archive).unlink()
        print(f"[select] deleted {args.archive}")
    print(f"[select] done in {time.time() - t0:.1f}s -> {st_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
