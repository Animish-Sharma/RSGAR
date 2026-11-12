#!/usr/bin/env python
"""Turn one variant of a deep-fusion run into a replication folder that ``scripts/fit_safety_gate.py`` can gate.

Input: a run folder of ``scripts/fit_deep_fusion.py`` (``fit`` or ``apply``) made with ``--save-images``.  It holds
``per_image.csv`` (float metrics of every variant) and ``images/<variant>/<subset>/<id>.png`` (the fused images,
8-bit).  Output (``--out``):

* ``per_image.csv``: per image the rows ``Input``, ``Fused`` (the variant) and ``Raw`` (the network output), with
  ``source`` (the fusion run's group), ``negative`` (1 when the image kind is not ``reflection``), ``PSNR``,
  ``PSNR_masked``, ``PSNR_outside`` and ``RMSE = sqrt(SSE / n_values)`` from the float metrics;
* ``outputs/rsgar/<id>.png``: link to the fused image;
* ``maps/<id>.npy``: link to the severity map that guided the fusion (``--maps``: ``<id>.npy``, flat or under
  ``<subset>/``).

Nothing is computed from the ground truth here beyond what the fusion run already wrote.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--fusion-dir", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--maps", required=True, help="folder of the guiding severity maps")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    fd, out, maps = Path(args.fusion_dir), Path(args.out), Path(args.maps)
    with open(fd / "per_image.csv") as f:
        rows = list(csv.DictReader(f))
    names = {"input": "Input", "raw": "Raw"}
    names[args.variant] = "Fused"          # the variant may be "raw" itself (the ungated network output)
    keep = [r for r in rows if r["variant"] in names]
    if not any(r["variant"] == args.variant for r in keep):
        raise SystemExit(f"variant {args.variant} not in {fd / 'per_image.csv'}")
    (out / "outputs" / "rsgar").mkdir(parents=True, exist_ok=True)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    res = []
    for r in keep:
        n = float(r["n_values"])
        rmse = math.sqrt(float(r["SSE"]) / n) if n > 0 else float("nan")
        res.append({"image": r["image_id"], "source": r["group"], "subset": r["subset"],
                    "negative": int(r["kind"] != "reflection"), "kind": r["kind"], "method": names[r["variant"]],
                    "PSNR": r["PSNR"], "PSNR_masked": r["PSNR_masked"], "PSNR_outside": r["PSNR_outside"],
                    "SSIM": r["SSIM"], "RMSE": rmse, "mean_weight": r.get("mean_weight", "")})
        if r["variant"] == args.variant:
            img = fd / "images" / args.variant / r["subset"] / f"{r['image_id']}.png"
            if not img.exists():
                raise SystemExit(f"missing fused image {img} (run the fusion with --save-images)")
            for src, dst in ((img, out / "outputs" / "rsgar" / f"{r['image_id']}.png"),):
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                os.symlink(src.resolve(), dst)
            m = next((p for p in (maps / r["subset"] / f"{r['image_id']}.npy", maps / f"{r['image_id']}.npy")
                      if p.exists()), None)
            if m is None:
                raise SystemExit(f"no severity map for {r['image_id']} under {maps}")
            dst = out / "maps" / f"{r['image_id']}.npy"
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            os.symlink(m.resolve(), dst)
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    print(f"[fused] {len({r['image'] for r in res})} images of variant {args.variant} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
