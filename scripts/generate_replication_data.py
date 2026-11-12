#!/usr/bin/env python
"""Generate the balanced synthetic splits of the pre-registered replication study.

Every source photograph of a group (``data/external/coco_val2017/assignment.csv``, written by
``scripts/select_replication_sources.py``) is the transmission of exactly ``--composites`` composites (default
4) and the scene of exactly ``--negatives`` reflection-free hard negatives (default 1); see
``rsgar.balanced_synthesis`` for the recipe (the distributions of the exploratory ``test`` and
``test_negatives`` splits), the random stream (one ``default_rng(split seed)`` per split; dev1 = 71,
dev2 = 72, confirm = 73) and the mask-share redraw rule. Output: ``<out-root>/<split>/{0000,...}`` in the
layout of the other splits (``SyntheticReflectionDataset`` reads it) plus ``<out-root>/<split>/manifest.json``.

Development splits::

    python -I scripts/generate_replication_data.py --splits dev1,dev2

The confirmatory split is refused unless the frozen protocol is given, exists, contains a line
``status: frozen`` and a line ``confirm_sources_sha256: <hash>`` equal to the hash of the confirm source list
(sha256 of the lines ``"<file name> <file sha256>\\n"`` in group order); it is generated once, never
overwritten, and never with ``--limit``::

    python -I scripts/generate_replication_data.py --splits confirm --protocol docs/PROTOCOL_V2.md
"""
from __future__ import annotations

import argparse
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsgar import balanced_synthesis as B  # noqa: E402

GENERATABLE = tuple(B.SPLIT_SEEDS)              # dev1, dev2, confirm


def verify_sources(rows, image_dir: Path) -> None:
    """Every source photo must exist and match the sha256 recorded in the assignment."""
    bad = []
    for r in rows:
        p = image_dir / r["file_name"]
        if not p.is_file() or B.sha256_file(p) != r["sha256"]:
            bad.append(r["file_name"])
    if bad:
        raise SystemExit(f"[replication] {len(bad)} source photos are missing or differ from the assignment "
                         f"(e.g. {bad[:5]}); nothing was generated")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True, help=f"comma-separated subset of {{{','.join(GENERATABLE)}}}")
    ap.add_argument("--coco", default=str(ROOT / "data" / "external" / "coco_val2017"),
                    help="folder with assignment.csv and images/")
    ap.add_argument("--assignment", default=None, help="default: <coco>/assignment.csv")
    ap.add_argument("--out-root", default=str(ROOT / "data" / "synthetic"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--composites", type=int, default=B.DEFAULT_COMPOSITES, help="composites per source (m)")
    ap.add_argument("--negatives", type=int, default=B.DEFAULT_NEGATIVES, help="negatives per source (k)")
    ap.add_argument("--protocol", default=None, help="frozen protocol (required for --splits confirm)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing dev split (never confirm)")
    ap.add_argument("--limit", type=int, default=None,
                    help="write only the first N samples of each stream (timing pilots; never confirm)")
    args = ap.parse_args(argv)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    unknown = sorted(set(splits) - set(GENERATABLE))
    if unknown or not splits:
        ap.error(f"--splits: unknown or empty selection {unknown}; choose from {', '.join(GENERATABLE)}")
    coco = Path(args.coco)
    assignment = Path(args.assignment) if args.assignment else coco / "assignment.csv"
    image_dir = coco / "images"
    groups = B.read_assignment(assignment)
    for s in splits:
        if s not in groups:
            raise SystemExit(f"[replication] group {s} is not in {assignment}")
    # the guard runs before anything is read or written
    if "confirm" in splits:
        try:
            B.check_protocol(args.protocol, B.source_list_sha256(groups["confirm"]))
        except B.ProtocolError as e:
            raise SystemExit(f"[replication] REFUSED: {e}")
        if args.overwrite or args.limit is not None:
            raise SystemExit("[replication] REFUSED: the confirm split is generated once, in full "
                             "(no --overwrite, no --limit)")
    out_root = Path(args.out_root)
    for s in splits:
        d = out_root / s
        if d.exists() and any(d.iterdir()) and not args.overwrite:
            raise SystemExit(f"[replication] {d} exists and is not empty (dev splits: pass --overwrite)")
    extra = {"assignment_csv": str(assignment), "assignment_csv_sha256": B.sha256_file(assignment),
             "image_dir": str(image_dir), "command": " ".join(shlex.quote(a) for a in (argv or sys.argv[1:]))}
    t_all = time.time()
    for s in splits:
        rows = groups[s]
        verify_sources(rows, image_dir)
        print(f"[replication] {s}: {len(rows)} sources x ({args.composites} composites + {args.negatives} "
              f"negatives), seed {B.SPLIT_SEEDS[s]}, {args.size}x{args.size} -> {out_root / s}", flush=True)
        try:
            man = B.generate_balanced_split(s, rows, image_dir, out_root / s, size=args.size,
                                            composites=args.composites, negatives=args.negatives,
                                            protocol=args.protocol, overwrite=args.overwrite,
                                            manifest_extra=extra, limit=args.limit)
        except B.ProtocolError as e:
            raise SystemExit(f"[replication] REFUSED: {e}")
        r = man["redraws"]
        print(f"[replication] {s}: {man['n_images']} images ({man['n_positives']} composites, "
              f"{man['n_negatives']} negatives) in {man['timing']['total_s']:.1f}s "
              f"({man['timing']['per_image_s']:.3f} s/image); {r['composites_redrawn']} composites redrawn "
              f"({r['total_redraws']} redraws), {len(r['unresolved'])} unresolved; mask share median "
              f"{man['mask_share_positives'].get('median', float('nan')):.3f}", flush=True)
    print(f"[replication] done in {time.time() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
