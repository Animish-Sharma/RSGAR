r"""Learned per-pixel reflection-severity estimator (plan step 10 of
``reports/Making RSGAR substantially better.md``).

A small U-Net maps the sRGB mixture to a severity map in ``[0, 1]`` that can be handed to
:meth:`rsgar.pipeline.RSGAR.restore` as ``severity_override``.  It is trained by
``scripts/train_severity_net.py`` on the synthetic *calibration* split against
:func:`rsgar.severity_target.pair_severity_target` and evaluated by ``scripts/eval_learned_severity.py``.

**torch is imported in this module only.**  ``import rsgar`` does not import this module, so the package
keeps working in the torch-free project environment; import ``rsgar.learned_severity`` explicitly (it needs
the GPU environment of ``docs/GPU_SETUP.md``, or any environment with PyTorch).

Network
=======
``SeverityUNet`` – encoder / decoder with four 2 x 2 max-pool stages (output stride 16), two
``3 x 3 conv - BatchNorm - SiLU`` layers per stage, bilinear up-sampling with skip concatenation and a
``1 x 1`` head that returns one logit per pixel; ``sigmoid`` of the logit is the severity.  The bottleneck
carries a squeeze-and-excitation gate (global average pool -> two linear layers -> channel gate): how much
light a reflection adds is partly an image-level quantity (exposure, overall veil), and the gate lets every
pixel see it at any input size.  BatchNorm (running statistics at inference) is used instead of a
per-sample normalisation because the latter removes the absolute contrast of an image, which is one of the
cues of a veiling reflection.

Input channels: the three sRGB channels of the mixture in ``[0, 1]`` and **nothing else** (the model maps
them to ``[-1, 1]`` itself).  No hand-made feature channel is added: luminance gradients, local minima
("dark channel") and local contrast are all computable by the first convolution / pooling stages, and an
RGB-only input keeps the estimator independent of the classical feature code and its calibration files.

With the default widths ``(24, 48, 96, 160, 224)`` the model has 2 524 217 parameters
(:func:`count_parameters`; the limit of the plan is about 3 M).

Files
=====
:func:`save_severity_model` writes ``{"state_dict": ..., "config_json": "<json>"}`` – a plain state dict and
a JSON string, nothing that needs unpickling – and :func:`load_severity_model` reads it with
``torch.load(..., weights_only=True)``.

Inference
=========
:func:`predict_severity` accepts an ``H x W`` or ``H x W x 3`` image of any size (``uint8`` or float in
``[0, 1]``), reflect-pads it at the bottom / right to a multiple of the output stride, runs the network and
crops back.  It returns a C-contiguous ``float32`` ``H x W`` array in ``[0, 1]``, which is what
``RSGAR.restore`` expects of ``severity_override`` (``np.clip(S, 0, 1).astype(np.float32)``, same height and
width as the image).  Note that ``restore`` does **not** apply ``restoration.severity_floor`` to an
override; :func:`apply_severity_floor` is the same dead-zone as a function, for operating points that use
one.

Split helper
============
:func:`source_grouped_split` (NumPy only) holds out a share of the *sources* for validation so that no
source photograph is in both parts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_WIDTHS: Tuple[int, ...] = (24, 48, 96, 160, 224)
DEFAULT_MODEL_CONFIG: Dict[str, Any] = {
    "arch": "SeverityUNet",
    "in_channels": 3,
    "input": "sRGB mixture in [0,1], channels R,G,B; mapped to [-1,1] inside the model",
    "extra_channels": [],
    "widths": list(DEFAULT_WIDTHS),
    "context": True,
    "context_reduction": 4,
}
MAX_PARAMETERS = 3_000_000          # "at most about 3 M" (plan step 10)
CHECKPOINT_FORMAT = 1


# --------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------
class ConvBNAct(nn.Sequential):
    """``3 x 3`` convolution (no bias) - BatchNorm - SiLU."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                         nn.SiLU(inplace=True))


class DoubleConv(nn.Sequential):
    def __init__(self, c_in: int, c_out: int):
        super().__init__(ConvBNAct(c_in, c_out), ConvBNAct(c_out, c_out))


class GlobalContext(nn.Module):
    """Squeeze-and-excitation gate: the spatial mean of the features rescales every channel."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(8, channels // int(reduction))
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = x.mean(dim=(2, 3))
        g = torch.sigmoid(self.fc2(F.silu(self.fc1(g))))
        return x * g[:, :, None, None]


class SeverityUNet(nn.Module):
    """U-Net ``N x C x H x W`` (values in ``[0,1]``) -> ``N x 1 x H x W`` logits; severity = ``sigmoid(logit)``.

    ``H`` and ``W`` must be multiples of :attr:`stride` (:func:`predict_severity` pads for you).
    """

    def __init__(self, in_channels: int = 3, widths: Sequence[int] = DEFAULT_WIDTHS, context: bool = True,
                 context_reduction: int = 4):
        super().__init__()
        widths = [int(w) for w in widths]
        if len(widths) < 2 or any(w < 1 for w in widths):
            raise ValueError(f"widths must list at least two positive channel counts, got {widths}")
        self.in_channels = int(in_channels)
        self.widths = tuple(widths)
        self.stride = 2 ** (len(widths) - 1)
        self.encoders = nn.ModuleList()
        c = self.in_channels
        for w in widths:
            self.encoders.append(DoubleConv(c, w))
            c = w
        self.context = GlobalContext(widths[-1], context_reduction) if context else nn.Identity()
        self.decoders = nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.decoders.append(DoubleConv(c + w, w))
            c = w
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % self.stride or x.shape[-1] % self.stride:
            raise ValueError(f"input height and width must be multiples of {self.stride}, got {tuple(x.shape[-2:])}")
        x = x * 2.0 - 1.0
        skips: List[torch.Tensor] = []
        for i, enc in enumerate(self.encoders):
            if i:
                x = F.max_pool2d(x, 2)
            x = enc(x)
            skips.append(x)
        x = self.context(skips.pop())
        for dec in self.decoders:
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def model_config(overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """:data:`DEFAULT_MODEL_CONFIG` with ``overrides`` applied (a plain, JSON-serialisable dict)."""
    cfg = json.loads(json.dumps(DEFAULT_MODEL_CONFIG))
    for k, v in dict(overrides or {}).items():
        cfg[k] = list(v) if isinstance(v, tuple) else v
    return cfg


def build_model(config: Optional[Mapping[str, Any]] = None) -> SeverityUNet:
    """Instantiate the network of a config (``in_channels``, ``widths``, ``context``, ``context_reduction``)."""
    cfg = model_config(config)
    if cfg.get("arch", "SeverityUNet") != "SeverityUNet":
        raise ValueError(f"unknown architecture {cfg.get('arch')!r}")
    if cfg.get("extra_channels"):
        raise ValueError("this version takes the RGB mixture only (extra_channels must be empty)")
    return SeverityUNet(int(cfg["in_channels"]), cfg["widths"], bool(cfg.get("context", True)),
                        int(cfg.get("context_reduction", 4)))


# --------------------------------------------------------------------------
# checkpoint
# --------------------------------------------------------------------------
def save_severity_model(path: Union[str, Path], model: nn.Module, config: Mapping[str, Any]) -> Path:
    """Write ``{"state_dict", "config_json", "format"}`` to ``path``.

    ``config`` must be JSON-serialisable; its keys ``in_channels`` / ``widths`` / ``context`` /
    ``context_reduction`` describe the network (:func:`build_model`), anything else (training record,
    operating point, ...) is carried along untouched.  Tensors are stored on the CPU.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
    payload = {"format": CHECKPOINT_FORMAT, "state_dict": state,
               "config_json": json.dumps(dict(config), sort_keys=True)}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_severity_model(path: Union[str, Path], device: Union[str, torch.device] = "cpu"
                        ) -> Tuple[SeverityUNet, Dict[str, Any]]:
    """Load a checkpoint of :func:`save_severity_model` with ``weights_only=True``.

    Returns ``(model in eval mode on device, config dict)``."""
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload or "config_json" not in payload:
        raise ValueError(f"{path} is not a severity-model checkpoint (keys 'state_dict' and 'config_json')")
    config = json.loads(payload["config_json"])
    model = build_model(config)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, config


# --------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------
def _as_rgb01(image: np.ndarray) -> np.ndarray:
    """``H x W`` / ``H x W x {1,3,4}``, uint8 / uint16 / float -> float32 ``H x W x 3`` in ``[0,1]``."""
    a = np.asarray(image)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    elif a.dtype == np.uint16:
        a = a.astype(np.float32) / 65535.0
    else:
        a = a.astype(np.float32)
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3 or a.shape[2] not in (1, 3, 4):
        raise ValueError(f"expected an H x W or H x W x 3 image, got shape {np.shape(image)}")
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    elif a.shape[2] == 4:
        a = a[..., :3]
    if a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError("empty image")
    if not np.all(np.isfinite(a)):
        raise ValueError("image contains NaN or infinite values")
    return np.clip(a, 0.0, 1.0)


def pad_to_stride(x: torch.Tensor, stride: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Pad ``N x C x H x W`` at the bottom / right to multiples of ``stride``.

    Reflection padding where the image is larger than the pad (the usual case), edge replication for an
    image too small to be reflected.  Returns the padded tensor and the original ``(H, W)``."""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    ph, pw = (-h) % stride, (-w) % stride
    if ph or pw:
        mode = "reflect" if (ph < h and pw < w) else "replicate"
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    return x, (h, w)


@torch.inference_mode()
def predict_severity(image: np.ndarray, model: nn.Module, device: Union[str, torch.device, None] = None,
                     amp: bool = False) -> np.ndarray:
    """Severity map of one image: float32 ``H x W`` in ``[0, 1]``, for ``RSGAR.restore(severity_override=...)``.

    ``image``: sRGB mixture, ``H x W x 3`` (or grey ``H x W``), ``uint8`` or float in ``[0, 1]``, any size.
    ``device``: where to run (default: the device of the model's parameters).  ``amp=True`` runs the network
    in half precision on a CUDA device (the output is float32 either way).  The model is put into eval mode.
    """
    rgb = _as_rgb01(image)
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    model.eval()
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None].to(device)
    x, (h, w) = pad_to_stride(x, int(getattr(model, "stride", 16)))
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(amp) and device.type == "cuda"):
        logits = model(x)
    s = torch.sigmoid(logits.float())[0, 0, :h, :w]
    out = s.clamp_(0.0, 1.0).to("cpu").numpy().astype(np.float32, copy=False)
    return np.ascontiguousarray(out)


def apply_severity_floor(s: np.ndarray, floor: float) -> np.ndarray:
    """The dead-zone of ``restoration.severity_floor``: ``clip((S - floor) / (1 - floor), 0, 1)`` (float32).

    ``RSGAR.restore`` applies it to its own estimate only, never to ``severity_override``; apply it here
    before passing a map whose operating point has a floor.  ``floor <= 0`` returns the clipped map."""
    s = np.clip(np.asarray(s, dtype=np.float32), 0.0, 1.0)
    f = float(floor)
    if f <= 0.0:
        return s
    if f >= 1.0:
        raise ValueError(f"severity floor must be below 1, got {floor}")
    return np.clip((s - f) / (1.0 - f), 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------
# source-grouped split (NumPy only)
# --------------------------------------------------------------------------
def source_grouped_split(sources: Sequence[str], val_fraction: float = 0.15, seed: int = 0) -> Dict[str, Any]:
    """Hold out ``val_fraction`` of the *distinct sources* for validation.

    ``sources[i]`` is the source label of item ``i`` (``transmission_source`` / ``source_id`` of the
    synthetic splits).  The sorted distinct labels are permuted with ``numpy.random.default_rng(seed)`` and
    the first ``round(val_fraction * n_sources)`` (at least one, at most ``n_sources - 1``) form the
    validation part; every item follows its source, so no source is in both parts.

    Returns ``{"train_idx", "val_idx", "train_sources", "val_sources", "n_sources", "seed", "val_fraction"}``
    (indices ascending, sources sorted; plain Python lists)."""
    labels = [str(s) for s in sources]
    uniq = sorted(set(labels))
    if len(uniq) < 2:
        raise ValueError("need at least two distinct sources for a grouped split")
    if not 0.0 < float(val_fraction) < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    perm = np.random.default_rng(int(seed)).permutation(len(uniq))
    n_val = int(min(max(1, round(float(val_fraction) * len(uniq))), len(uniq) - 1))
    val_sources = sorted(uniq[i] for i in perm[:n_val])
    val_set = set(val_sources)
    val_idx = [i for i, s in enumerate(labels) if s in val_set]
    train_idx = [i for i, s in enumerate(labels) if s not in val_set]
    return {"train_idx": train_idx, "val_idx": val_idx,
            "train_sources": sorted(set(uniq) - val_set), "val_sources": val_sources,
            "n_sources": len(uniq), "seed": int(seed), "val_fraction": float(val_fraction)}
