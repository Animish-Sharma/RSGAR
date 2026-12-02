"""Restoring real photographs of any size: the engine behind the ``rsgar`` command (``rsgar.cli``).

Everything in RSGAR was calibrated and evaluated at a working size of 512 px on the longer side (area
downscaling, as in every real-photo evaluation of the project). A phone photo is much larger, so a photo goes
through three steps:

1. **Downscale** a copy to the working size (``rsgar.real_data.scaled_size`` / ``downscale``, the same rule as
   the evaluations).
2. **Restore** that copy in one of two modes:

   * ``deep`` (needs PyTorch and the weights under ``third_party/``): the network of Zhu et al. (CVPR 2024)
     removes the reflection, and the frozen two-map isotonic curve ``g`` blends its output ``D`` with the photo
     pixel by pixel, ``out = I + g(S_rsgar, S_dong) * (D - I)``. ``S_rsgar`` is RSGAR's severity map and
     ``S_dong`` the reflection map of Dong et al. (ICCV 2021). This is the ``iso2d`` fused output of the
     confirmatory run (curve fitted on openrr_dev, ``results/deep_fusion/zhu2024__S-classical+dong2021_reflection
     __openrr_dev/final_fit.json``). The DSRNet-based gate of that run is left out: DSRNet needs more than 4 GB
     at 512 px, and on the 100 openrr_test photos the gate changed the outcome of only one harmful image
     (harmful outputs 12 without it and 11 with it; mean gain +0.58 dB without it and +0.45 dB with it).
   * ``classical`` (NumPy and OpenCV only): the frozen RSGAR pipeline plus the safety gate recalibrated on real
     photos (``models/safety_gate_rsgar_real_v1.joblib``). When the gate predicts harm, the photo comes back
     unchanged.

3. **Bring the change back to full size.** The 512 px change ``r - x`` is upsampled (bilinear) and added to the
   full-resolution photo, ``X + up(r - x)``, so the photo keeps its own fine detail. On the 100 openrr_dev photos
   (1024 px, development split) this kept the deep gain almost whole (+1.80 dB at 512 px, +1.72 dB at full size;
   in-sample for the fusion curve, so only the comparison between rules means anything). Upscaling the 512 px
   output itself lost 2 to 3 dB of detail, and guided-filter upsampling was no better than the plain rule.

``deep`` outputs are rebuilt exactly as in the evaluation: the RSGAR map is rounded to float16 and the network
output and Dong map to 8 bits, as they were stored when the curve was fitted.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .real_data import downscale, scaled_size

WORK_SIDE = 512
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
MODES = ("auto", "deep", "classical")

CONFIG_FILE = "results/tuned_config.yaml"
GATE_FILE = "models/safety_gate_rsgar_real_v1.joblib"
FUSION_FILE = "results/deep_fusion/zhu2024__S-classical+dong2021_reflection__openrr_dev/final_fit.json"
FUSION_VARIANT = "iso2d"
NETWORK_RUNNER = "scripts/run_deep_baselines.py"
CALIBRATION_FILE = Path(__file__).resolve().parent / "severity" / "default_calibration.json"


class DeepUnavailable(RuntimeError):
    """The deep mode cannot run here (no PyTorch, or missing network weights)."""


def project_root() -> Path:
    """The project folder (``$RSGAR_ROOT`` if set, else the checkout this package lives in)."""
    env = os.environ.get("RSGAR_ROOT")
    return Path(env).expanduser().resolve() if env else Path(__file__).resolve().parents[2]


def read_photo(path: os.PathLike) -> np.ndarray:
    """Read a photo as float32 RGB in ``[0,1]``, ``H x W x 3``.

    The EXIF orientation is applied, so a phone photo comes out upright as it is shown on the phone. 8- and
    16-bit files are both read, a grey image is repeated over three channels, and an alpha channel is dropped.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise ValueError(f"cannot read {path} as an image (supported: {', '.join(IMAGE_EXTS)})")
    if img.dtype == np.uint8:
        f = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        f = img.astype(np.float32) / 65535.0
    else:
        f = np.nan_to_num(img.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    return np.ascontiguousarray(np.clip(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), 0.0, 1.0))


def write_photo(path: os.PathLike, img: np.ndarray, jpeg_quality: int = 95) -> None:
    """Write float RGB in ``[0,1]``: 8-bit PNG, or JPEG for ``.jpg`` / ``.jpeg`` (quality 95)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if path.suffix.lower() in (".jpg", ".jpeg") else []
    if not cv2.imwrite(str(path), arr, params):
        raise OSError(f"cannot write {path}")


def heat_map(m: np.ndarray, size_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """A ``[0,1]`` map as an RGB heat map (inferno: black = no reflection, yellow = strong), optionally resized."""
    m = np.clip(np.nan_to_num(np.asarray(m, np.float32)), 0.0, 1.0)
    if size_hw is not None and m.shape[:2] != tuple(size_hw):
        m = cv2.resize(m, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_LINEAR)
    bgr = cv2.applyColorMap(np.round(m * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def to_full_res(full: np.ndarray, small_in: np.ndarray, small_out: np.ndarray) -> np.ndarray:
    """Carry a restoration made at working size over to the full photo: ``full + up(small_out - small_in)``.

    The change is upsampled bilinearly, so the photo's own fine detail stays; when no downscaling happened the
    working-size output is returned as it is."""
    full = np.asarray(full, np.float32)
    if full.shape == np.shape(small_in):
        return np.clip(np.asarray(small_out, np.float32), 0.0, 1.0)
    change = np.asarray(small_out, np.float32) - np.asarray(small_in, np.float32)
    h, w = full.shape[:2]
    up = cv2.resize(change, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(full + up, 0.0, 1.0)


def _load_runner(root: Path):
    """The adapters and the inference helper of ``scripts/run_deep_baselines.py`` (imported, not copied, so the CLI
    runs the networks exactly as the evaluation did)."""
    name = "rsgar_deep_runner"
    if name in sys.modules:
        return sys.modules[name]
    path = root / NETWORK_RUNNER
    if not path.exists():
        raise DeepUnavailable(f"missing {NETWORK_RUNNER}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


def deep_status(root: Optional[Path] = None) -> Tuple[bool, str]:
    """``(available, reason)`` of the deep mode, without loading any weights."""
    root = Path(root) if root else project_root()
    if importlib.util.find_spec("torch") is None:
        return False, "PyTorch is not installed (pip install torch)"
    for rel in (NETWORK_RUNNER, FUSION_FILE):
        if not (root / rel).exists():
            return False, f"missing {rel}"
    for rel in ("third_party/zhu2024/ckpt/RR.pth", "third_party/zhu2024/ckpt/RD.pth",
                "third_party/dong2021/model/model.pth"):
        if not (root / rel).exists():
            return False, f"missing network weights {rel} (see docs/DEEP_BASELINES.md)"
    return True, "ok"


class _Networks:
    """Zhu et al. 2024 (reflection removal) and Dong et al. 2021 (reflection map), loaded once."""

    def __init__(self, root: Path, device: str = "auto"):
        ok, why = deep_status(root)
        if not ok:
            raise DeepUnavailable(why)
        R = _load_runner(root)
        self.R = R
        self.device = R.resolve_device(None if device == "auto" else device)
        self.zhu, self.dong = R.Zhu2024Adapter(), R.Dong2021Adapter()
        for a in (self.zhu, self.dong):
            reason = a.unavailable_reason()
            if reason:
                raise DeepUnavailable(f"{a.label}: {reason}")
            a.load(self.device)
            a.set_precision(R.resolve_precision(a, "auto", self.device))

    def run(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """``(D, S_dong, seconds)`` for one working-size image, both rounded to 8 bits like the stored outputs."""
        R = self.R
        D, _, iz = R.infer(self.zhu, x, self.device, R.resolve_precision(self.zhu, "auto", self.device))
        _, maps, id_ = R.infer(self.dong, x, self.device, R.resolve_precision(self.dong, "auto", self.device))
        D = np.round(np.clip(D, 0.0, 1.0) * 255.0) / 255.0
        S2 = R.map_to_uint8(maps["reflection"]).astype(np.float64) / 255.0
        return D, S2, {"zhu2024": iz["runtime_s"], "dong2021": id_["runtime_s"]}


@dataclass
class PhotoResult:
    """What :meth:`PhotoRestorer.restore` returns."""

    restored: np.ndarray
    severity: np.ndarray
    mode: str
    changed: bool
    native_size: Tuple[int, int]
    work_size: Tuple[int, int]
    weights: Optional[np.ndarray] = None
    gate_score: Optional[float] = None
    seconds: Dict[str, float] = field(default_factory=dict)


class PhotoRestorer:
    """Load the frozen pipeline once and restore any number of photos.

    ``mode``: ``"auto"`` (deep when it can run here, else classical), ``"deep"`` or ``"classical"``.
    ``gate``: use the real-photo safety gate in classical mode. ``device``: ``"auto"``, ``"cpu"`` or ``"cuda"``
    (deep mode). ``work_side``: the working size; everything was calibrated at 512.
    """

    def __init__(self, mode: str = "auto", device: str = "auto", gate: bool = True, work_side: int = WORK_SIDE,
                 root: Optional[os.PathLike] = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.root = Path(root) if root else project_root()
        self.work_side = int(work_side)
        self.fallback_reason: Optional[str] = None
        from .config import load_config
        from .pipeline import RSGAR
        from .severity.fusion import SeverityCalibration
        cfg_path = self.root / CONFIG_FILE
        if not cfg_path.exists():
            raise FileNotFoundError(f"missing {CONFIG_FILE}: run from a full RSGAR checkout or set RSGAR_ROOT")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = RSGAR(load_config(str(cfg_path)), SeverityCalibration.from_json(str(CALIBRATION_FILE)))
        self.nets = self.fusion = self.gate = None
        self.mode = mode
        if mode in ("auto", "deep"):
            try:
                self.nets = _Networks(self.root, device)
                from .deep_fusion import FusionVariant
                with open(self.root / FUSION_FILE, encoding="utf-8") as fh:
                    self.fusion = FusionVariant.from_json(json.load(fh)["variants"][FUSION_VARIANT])
                self.mode = "deep"
            except DeepUnavailable as e:
                if mode == "deep":
                    raise
                self.mode, self.fallback_reason = "classical", str(e)
        if self.mode == "classical" and gate:
            import joblib
            gp = self.root / GATE_FILE
            if not gp.exists():
                raise FileNotFoundError(f"missing {GATE_FILE} (or run with gate=False / --no-gate)")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.gate = joblib.load(gp)

    @property
    def device(self) -> Optional[str]:
        return str(self.nets.device) if self.nets is not None else None

    def restore(self, photo: np.ndarray) -> PhotoResult:
        """Restore one photo (float RGB in ``[0,1]``, any size)."""
        t0 = time.perf_counter()
        X = np.clip(np.asarray(photo, np.float32), 0.0, 1.0)
        if X.ndim == 2:
            X = np.repeat(X[..., None], 3, axis=2)
        native = (int(X.shape[0]), int(X.shape[1]))
        work = scaled_size(*native, self.work_side)
        x = downscale(X, work).astype(np.float32)
        secs: Dict[str, float] = {}
        t = time.perf_counter()
        sev = self.model.estimate_severity(x)
        S1 = np.asarray(sev.S, np.float32).astype(np.float16).astype(np.float64)
        secs["severity"] = time.perf_counter() - t
        weights, score, changed = None, None, True
        if self.mode == "deep":
            D, S2, net_secs = self.nets.run(x)
            secs.update(net_secs)
            t = time.perf_counter()
            r, weights = self.fusion.apply(x, D, S1, S2, return_weights=True)
            secs["fusion"] = time.perf_counter() - t
        else:
            t = time.perf_counter()
            r = self.model.restore(x, severity=sev).restored
            secs["restore"] = time.perf_counter() - t
            if self.gate is not None:
                from .safety_gate import harm_features
                r16 = np.round(np.clip(r, 0.0, 1.0) * 65535.0) / 65535.0
                f = harm_features(x, r16.astype(np.float32), S1.astype(np.float32))
                score = float(self.gate["scorer"].score([f])[0])
                changed = score < float(self.gate["tau"])
        out = to_full_res(X, x, r) if changed else X.copy()
        secs["total"] = time.perf_counter() - t0
        return PhotoResult(out, np.asarray(sev.S, np.float32), self.mode, bool(changed), native, tuple(work),
                           None if weights is None else np.asarray(weights, np.float32), score, secs)
