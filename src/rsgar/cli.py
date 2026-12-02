"""rsgar: remove reflections from photos taken through glass.

examples:
  rsgar photo.jpg                        writes rsgar_output/photo_rsgar.png
  rsgar photo.jpg -o clean.png           writes clean.png
  rsgar my_photos/ -o cleaned/           every photo in the folder
  rsgar photo.jpg --compare              also photo_compare.jpg: before | after | where the reflection was found
  rsgar photo.jpg --reference clean.jpg  also prints PSNR / SSIM against a reflection-free photo of the scene
  rsgar --check                          shows what is installed and which mode will be used

modes:
  deep       (default when PyTorch and the network weights are there) the network of Zhu et al. (2024)
             removes the reflection, and RSGAR's severity map (with the reflection map of Dong et al.,
             2021) decides, pixel by pixel, how much of that to keep. This is the mode that helps on
             real photos.
  classical  RSGAR's own hand-made pipeline (NumPy and OpenCV only). A safety gate calibrated on real
             photos returns the photo unchanged when it expects the restoration to make it worse.

Photos of any size work: RSGAR runs at 512 px (the size it was calibrated at) and the change is then
added to the full-size photo, so the output has the photo's own size and detail.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from . import __version__
from . import photo as P


def _collect(inputs: Sequence[str]) -> List[Path]:
    files: List[Path] = []
    for s in inputs:
        p = Path(s).expanduser()
        if p.is_dir():
            found = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in P.IMAGE_EXTS)
            if not found:
                print(f"rsgar: no photos in {p}", file=sys.stderr)
            files.extend(found)
        elif p.is_file():
            files.append(p)
        else:
            print(f"rsgar: {p} does not exist", file=sys.stderr)
    return files


def _outputs(files: Sequence[Path], output: Optional[str]):
    """``(folder or None, [output path per file])``: ``-o name.png`` with one photo names the file itself."""
    if output and len(files) == 1 and Path(output).suffix.lower() in P.IMAGE_EXTS:
        out = Path(output).expanduser()
        return None, [out]
    folder = Path(output).expanduser() if output else Path("rsgar_output")
    names, paths = set(), []
    for f in files:
        stem = f.stem
        while stem in names:
            stem += "_"
        names.add(stem)
        paths.append(folder / f"{stem}_rsgar.png")
    return folder, paths


def _reference_for(ref: Optional[str], f: Path, n_files: int) -> Optional[Path]:
    if not ref:
        return None
    r = Path(ref).expanduser()
    if r.is_dir():
        for ext in P.IMAGE_EXTS:
            for cand in (r / f"{f.stem}{ext}", r / f"{f.stem}{ext.upper()}"):
                if cand.exists():
                    return cand
        return None
    return r if n_files == 1 else None


def _panel(photo: np.ndarray, out: np.ndarray, sev: np.ndarray, mode: str, changed: bool,
           height: int = 600) -> np.ndarray:
    """Before | after | severity map, scaled to ``height`` px, with a label strip under each picture."""
    import cv2
    h, w = photo.shape[:2]
    s = min(1.0, height / h)
    size = (max(1, int(round(w * s))), max(1, int(round(h * s))))
    small = [cv2.resize(a, size, interpolation=cv2.INTER_AREA) for a in (photo, out)]
    small.append(P.heat_map(sev, (size[1], size[0])))
    labels = ["Input", f"RSGAR ({mode})" if changed else "RSGAR: kept unchanged (safety gate)",
              "Reflection found (dark = none, yellow = strong)"]
    tiles = []
    for img, text in zip(small, labels):
        strip = np.full((40, size[0], 3), 255, np.uint8)
        scale = float(np.clip(size[0] / 1000.0, 0.4, 0.75))
        cv2.putText(strip, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25), 1 + int(scale > 0.6),
                    cv2.LINE_AA)
        tiles.append(np.vstack([img, strip.astype(np.float32) / 255.0]))
    gap = np.ones((size[1] + 40, 8, 3), np.float32)
    return np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])


def _check(restorer_mode: str, device: str) -> int:
    root = P.project_root()
    print(f"RSGAR {__version__}, project folder {root}")
    rows = [("frozen config", root / P.CONFIG_FILE), ("severity calibration", P.CALIBRATION_FILE),
            ("real-photo safety gate", root / P.GATE_FILE), ("fusion curve (deep mode)", root / P.FUSION_FILE)]
    for name, path in rows:
        print(f"  {name:28s} {'ok' if Path(path).exists() else 'MISSING: ' + str(path)}")
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  {'PyTorch':28s} {torch.__version__} (would run on {dev if device == 'auto' else device})")
    except ImportError:
        print(f"  {'PyTorch':28s} not installed: only the classical mode can run")
    ok, why = P.deep_status(root)
    print(f"  {'deep mode':28s} {'available' if ok else 'not available: ' + why}")
    use = ("deep" if ok else "classical") if restorer_mode == "auto" else restorer_mode
    print(f"mode that will be used: {use}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rsgar", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="photos and/or folders of photos")
    ap.add_argument("-o", "--output", help="output folder (default: rsgar_output), or a file name for one photo")
    ap.add_argument("--mode", choices=P.MODES, default="auto", help="deep, classical, or auto (default)")
    ap.add_argument("--device", default="auto", help="deep mode: auto (default), cpu or cuda")
    ap.add_argument("--no-gate", action="store_true", help="classical mode: always restore, even when harm is expected")
    ap.add_argument("--compare", action="store_true", help="also save a before | after | map picture per photo")
    ap.add_argument("--maps", action="store_true", help="also save the severity map (and the deep blend weights)")
    ap.add_argument("--reference", help="reflection-free photo of the same scene (or a folder of them, matched by "
                                        "name): prints PSNR and SSIM of input and output against it")
    ap.add_argument("--work-size", type=int, default=P.WORK_SIDE, help=argparse.SUPPRESS)
    ap.add_argument("--check", action="store_true", help="show what is installed and which mode will be used")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only errors")
    ap.add_argument("--version", action="version", version=f"rsgar {__version__}")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    warnings.filterwarnings("ignore")
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.check:
        return _check(args.mode, args.device)
    if not args.inputs:
        ap.print_help()
        return 2
    files = _collect(args.inputs)
    if not files:
        return 2
    folder, out_paths = _outputs(files, args.output)
    say = (lambda *a, **k: None) if args.quiet else print

    t0 = time.perf_counter()
    try:
        R = P.PhotoRestorer(args.mode, args.device, gate=not args.no_gate, work_side=args.work_size)
    except (P.DeepUnavailable, FileNotFoundError) as e:
        print(f"rsgar: {e}", file=sys.stderr)
        return 2
    where = f" on {R.device}" if R.device else ""
    say(f"rsgar {__version__}: {R.mode} mode{where}" + (f" (deep mode unavailable: {R.fallback_reason})"
                                                     if R.fallback_reason else "")
        + f", models loaded in {time.perf_counter() - t0:.1f} s")
    if R.mode == "classical" and not args.quiet:
        print("  note: on real photos the classical mode rarely helps; the deep mode is the one that does.")

    report, failed = [], 0
    for f, out in zip(files, out_paths):
        try:
            X = P.read_photo(f)
            res = R.restore(X)
            P.write_photo(out, res.restored)
            entry = {"input": str(f), "output": str(out), "mode": res.mode, "changed": res.changed,
                     "size": f"{res.native_size[1]}x{res.native_size[0]}", "seconds": round(res.seconds["total"], 2),
                     "mean_severity": round(float(res.severity.mean()), 4)}
            if res.gate_score is not None:
                entry["gate_score"] = round(res.gate_score, 4)
            if args.maps:
                hw = res.native_size
                p = out.with_name(out.stem.replace("_rsgar", "") + "_severity.png")
                P.write_photo(p, P.heat_map(res.severity, hw))
                entry["severity_map"] = str(p)
                if res.weights is not None:
                    p = out.with_name(out.stem.replace("_rsgar", "") + "_weights.png")
                    P.write_photo(p, P.heat_map(res.weights, hw))
                    entry["weight_map"] = str(p)
            if args.compare:
                p = out.with_name(out.stem.replace("_rsgar", "") + "_compare.jpg")
                P.write_photo(p, _panel(X, res.restored, res.severity, res.mode, res.changed))
                entry["compare"] = str(p)
            line = f"{f.name}  {entry['size']}  {'restored' if res.changed else 'kept unchanged (gate)'}  " \
                   f"{entry['seconds']:.1f} s  -> {out}"
            ref = _reference_for(args.reference, f, len(files))
            if ref is not None:
                from .evaluation.metrics import psnr, ssim
                T = P.read_photo(ref)
                if T.shape != X.shape:
                    line += f"\n    reference {ref.name} is {T.shape[1]}x{T.shape[0]}, the photo is " \
                            f"{X.shape[1]}x{X.shape[0]}: not compared"
                else:
                    pi, po = psnr(X, T), psnr(res.restored, T)
                    si, so = ssim(X, T), ssim(res.restored, T)
                    entry.update({"psnr_input": round(pi, 3), "psnr_output": round(po, 3),
                                  "ssim_input": round(si, 4), "ssim_output": round(so, 4)})
                    line += f"\n    vs {ref.name}: PSNR {pi:.2f} -> {po:.2f} dB ({po - pi:+.2f}), " \
                            f"SSIM {si:.3f} -> {so:.3f}"
            say(line)
            report.append(entry)
        except Exception as e:
            failed += 1
            print(f"rsgar: {f}: {e}", file=sys.stderr)
            report.append({"input": str(f), "error": str(e)})
    if folder is not None and report:
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "report.json", "w", encoding="utf-8") as fh:
            json.dump({"rsgar": __version__, "mode": R.mode, "device": R.device, "photos": report}, fh, indent=1)
    if len(files) > 1:
        say(f"done: {len(files) - failed} of {len(files)} photos in {time.perf_counter() - t0:.0f} s"
            + (f", report in {folder / 'report.json'}" if folder is not None else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
