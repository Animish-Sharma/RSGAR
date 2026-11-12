#!/usr/bin/env python
"""Hash every artefact the confirmatory run depends on and write the freeze record of ``docs/PROTOCOL_V2.md``.

Writes ``docs/PROTOCOL_V2_FREEZE.json`` (path → SHA-256 and size; one combined hash of the ``src/rsgar`` tree and
one of the network weights under ``third_party/``) and prints the combined freeze hash, which the protocol quotes.
``--check`` recomputes everything and fails if any artefact changed since the freeze (run it right before every
confirmatory step).

    .venv/bin/python -I scripts/freeze_protocol.py --write    # once, at the freeze
    .venv/bin/python -I scripts/freeze_protocol.py --check    # before each confirmatory step
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs" / "PROTOCOL_V2_FREEZE.json"
LIST = ROOT / "docs" / "PROTOCOL_V2_ARTEFACTS.txt"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tree_hash(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(f"{p.relative_to(ROOT).as_posix()} {sha256_file(p)}\n".encode())
    return h.hexdigest()


def collect():
    files = {}
    for ln in LIST.read_text().splitlines():
        ln = ln.split("#", 1)[0].strip()
        if not ln:
            continue
        p = ROOT / ln
        if not p.is_file():
            raise SystemExit(f"freeze list names a missing file: {ln}")
        files[ln] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    src = [p for p in (ROOT / "src" / "rsgar").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    weights = [p for p in (ROOT / "third_party").rglob("*")
               if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt") and "__pycache__" not in p.parts]
    trees = {"src/rsgar": {"sha256": tree_hash(src), "n_files": len(src)},
             "third_party weights": {"sha256": tree_hash(weights), "n_files": len(weights),
                                     "files": sorted(p.relative_to(ROOT).as_posix() for p in weights)}}
    combined = hashlib.sha256(json.dumps({"files": files, "trees": trees}, sort_keys=True).encode()).hexdigest()
    return {"files": files, "trees": trees, "freeze_sha256": combined}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    now = collect()
    if args.write:
        if RECORD.exists():
            raise SystemExit(f"{RECORD} exists: a protocol is frozen once (delete it only before any confirm run)")
        now["created"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        RECORD.write_text(json.dumps(now, indent=1) + "\n")
        print(f"freeze_sha256: {now['freeze_sha256']}")
        return 0
    old = json.loads(RECORD.read_text())
    bad = [k for k in old["files"] if now["files"].get(k, {}).get("sha256") != old["files"][k]["sha256"]]
    bad += [k for k in old["trees"] if now["trees"][k]["sha256"] != old["trees"][k]["sha256"]]
    if bad:
        print("CHANGED SINCE THE FREEZE:", *bad, sep="\n  ")
        return 1
    print(f"freeze intact: {old['freeze_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
