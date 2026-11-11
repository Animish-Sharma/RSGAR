#!/usr/bin/env python
"""RSGAR command-line entry point for single images or whole folders.

Examples::

    # single image → restored image + severity heat-map + regime map
    python scripts/run_pipeline.py photo.jpg -o out/

    # batch over a folder, also run the uniform baseline for comparison
    python scripts/run_pipeline.py data/real/my_photos -o out/ --baseline

    # ablation: unsupervised fusion without the sky gate
    python scripts/run_pipeline.py photo.jpg -o out/ --fusion entropy --no-gate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

from rsgar import RSGAR, load_config, uniform_restore  # noqa: E402
from rsgar.physics_synthesis import RealReflectionDataset, read_image, write_image  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def save_heatmap(path: Path, s: np.ndarray, cmap: str = "inferno"):
    import matplotlib.cm as cm
    rgb = cm.get_cmap(cmap)(np.clip(s, 0, 1))[..., :3]
    write_image(path, rgb.astype(np.float32))


def regime_rgb(regimes) -> np.ndarray:
    col = np.array([[0.80, 0.88, 0.98], [0.16, 0.47, 0.84], [0.92, 0.41, 0.20]], np.float32)  # low, med, high
    w = regimes.stack()
    return np.tensordot(np.moveaxis(w, 0, -1), col, axes=([2], [0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder")
    ap.add_argument("-o", "--output", default="rsgar_output")
    ap.add_argument("--config", default=None, help="YAML config (default: results/tuned_config.yaml if present)")
    ap.add_argument("--max-side", type=int, default=768, help="downscale larger images (speed)")
    ap.add_argument("--fusion", default=None, help="supervised | entropy | individual:<family>")
    ap.add_argument("--fusion-model", default=None, choices=["logistic", "hgb", "auto"],
                    help="learner of the supervised fusion (default: config value, 'auto' = what calibration selected)")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--no-guided", action="store_true")
    ap.add_argument("--baseline", action="store_true", help="also run the uniform baseline")
    ap.add_argument("--branches", action="store_true", help="save low/medium/high/variational branch outputs")
    args = ap.parse_args()

    cfg_path = args.config or (ROOT / "results" / "tuned_config.yaml")
    cfg = load_config(str(cfg_path) if Path(cfg_path).exists() else str(ROOT / "configs" / "default_config.yaml"))
    if args.fusion:
        cfg["severity"]["fusion"] = args.fusion
    if args.fusion_model:
        cfg["severity"]["fusion_model"] = args.fusion_model
    if args.no_gate:
        cfg["severity"]["use_gate"] = False
    if args.no_guided:
        cfg["severity"]["use_guided_filter"] = False
    model = RSGAR(cfg)

    src = Path(args.input)
    if src.is_dir():
        items = [(it["id"], it["mixture"], it["transmission"]) for it in RealReflectionDataset(src, args.max_side)]
    else:
        ds = RealReflectionDataset(src.parent, args.max_side)
        img = read_image(src)
        h, w = img.shape[:2]
        if max(h, w) > args.max_side:
            img = ds._resize(img)
        items = [(src.stem, img, None)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for name, img, gt in items:
        t0 = time.perf_counter()
        r = model.restore(img, keep_branches=args.branches)
        dt = time.perf_counter() - t0
        write_image(out / f"{name}_rsgar.png", r.restored)
        save_heatmap(out / f"{name}_severity.png", r.S)
        write_image(out / f"{name}_regimes.png", regime_rgb(r.regimes))
        for b, im in r.branches.items():
            write_image(out / f"{name}_branch_{b}.png", im)
        entry = {"image": name, "seconds": round(dt, 3), "S_mean": float(r.S.mean()),
                 "frac_low": float((r.regimes.labels == 0).mean()), "frac_med": float((r.regimes.labels == 1).mean()),
                 "frac_high": float((r.regimes.labels == 2).mean()), "ghost_shift": list(r.ghost_shift)}
        if args.baseline:
            b = {k: v for k, v in cfg["baseline"].items() if k != "sweep"}
            u = uniform_restore(img, **b)
            write_image(out / f"{name}_uniform.png", u)
        if gt is not None:
            from rsgar.evaluation import epi, psnr, ssim
            entry.update({"psnr_input": psnr(img, gt), "psnr_rsgar": psnr(r.restored, gt),
                          "ssim_rsgar": ssim(r.restored, gt), "epi_rsgar": epi(r.restored, gt)})
            if args.baseline:
                entry.update({"psnr_uniform": psnr(u, gt), "ssim_uniform": ssim(u, gt)})
        log.append(entry)
        print(json.dumps(entry))
    with open(out / "summary.json", "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
