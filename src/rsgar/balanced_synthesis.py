r"""Balanced (per-source) synthetic splits for the pre-registered replication study.

The exploratory ``test`` split has 120 images from 18 source photographs with unequal numbers of images per
source, and its procedural scenes (``dead_leaves``, ``smooth_procedural``) act as two very large pseudo-sources.
The replication splits are *balanced* instead: every source photograph of a group is the transmission of
exactly ``m`` composites and the scene of exactly ``k`` reflection-free negatives, and no procedural scene is
ever a transmission. The source photographs come from a collection no bank has touched (COCO val2017, see
``data/external/SOURCES.md``) and are assigned to groups by a fixed, outcome-independent rule
(:func:`select_sources`).

Nothing here changes :mod:`rsgar.physics_synthesis`; the existing splits regenerate exactly as before. The
parameter sampling is reused, not re-implemented:

* **composite** ``j`` of source ``s`` – transmission photo ``s`` (random crop / flip of
  :meth:`rsgar.physics_synthesis.ImageBank._crop`), a reflection photo drawn uniformly from the *other* sources
  of the same group (also cropped by ``_crop``), synthesis parameters from
  :func:`rsgar.physics_synthesis.sample_params` without pinned factors and without reflection-free images,
  i.e. exactly the distributions of the exploratory ``test`` split (``iter_samples(test_bank, size, 22, 0.0)``),
  rendered by :func:`rsgar.physics_synthesis.synthesize`;
* **negative** – the recipe of the ``test_negatives`` split (:func:`negative_recipe`, i.e.
  :func:`rsgar.physics_synthesis.sample_params_extended` with ``negative_share = 1`` and the hard-negative kinds
  of :data:`rsgar.physics_synthesis.HARD_NEGATIVE_KINDS` cycled: the ``n``-th negative of a split has kind
  ``n mod 5``) with ``s`` as the scene.

**Random stream.** One generator per split, ``numpy.random.default_rng(split_seed)`` (:data:`SPLIT_SEEDS`).
Sources are visited in group order; for each source its ``m`` composites and then its ``k`` negatives are
drawn. Sample ``n`` of a split (folder ``{n:04d}``) has the seed id ``split_seed * SEED_BLOCK + n`` (recorded
as ``seed`` / ``seed_id`` in ``meta.json``). Draw order of a composite: transmission crop, reflection source,
reflection crop, then parameters (``sample_params``) and the rendering (``synthesize``).

**Exclusion / replacement rule** (outcome-independent, fixed before any data exist): the ground-truth
reflection mask of a composite is :func:`rsgar.evaluation.metrics.reflection_mask` (``|I - T| > 5/255`` in any
channel) of the 8-bit mixture and transmission exactly as they are written to disk. If it covers less than
:data:`MIN_MASK_SHARE` (1 %) of the pixels, the composite's synthesis parameters and rendering are redrawn from
the same stream (the two crops are kept), at most :data:`MAX_REDRAWS` (10) times; if the last redraw still
fails, that draw is kept and recorded (``mask_share_ok: false`` in ``meta.json``, ``unresolved`` in the
split's ``manifest.json``). Negatives have no reflection mask and are never redrawn.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import re
import shutil
import time
import zipfile
import zlib
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .evaluation.metrics import REFLECTION_MASK_THR, reflection_mask
from .physics_synthesis import (DEFAULT_SHARP_SHARE, DEFAULT_TRANSMISSION_BLUR_PROB, HARD_NEGATIVE_KINDS, ImageBank,
                                list_external_sources, params_to_meta, read_image, sample_params,
                                sample_params_extended, save_sample, synthesize)

# ----------------------------------------------------------------------------------------- fixed design constants
ORDER_PREFIX = "rsgar-coco-v1:"          # candidates are ordered by sha256(ORDER_PREFIX + file name)
SOURCE_PREFIX = "coco_"                  # source id = SOURCE_PREFIX + file stem, e.g. coco_000000123456
GROUPS: Tuple[Tuple[str, int], ...] = (("confirm", 150), ("confirm_reserve", 30), ("dev1", 150), ("dev2", 150),
                                       ("spare", 50))
MIN_SIDE = 320                           # candidate: min(height, width) >= 320 px
GREY_THRESHOLD = 2.0 / 255.0             # candidate: mean over pixels of (max - min channel) > 2/255
DHASH_MAX_DISTANCE = 6                   # duplicate: Hamming distance <= 6 between 64-bit dHashes
SPLIT_SEEDS = {"dev1": 71, "dev2": 72, "confirm": 73}
SEED_BLOCK = 100000                      # seed id = split seed * SEED_BLOCK + sample index (7 100 000+)
MIN_MASK_SHARE = 0.01                    # composites whose |I - T| > 5/255 mask covers < 1 % are redrawn ...
MAX_REDRAWS = 10                         # ... at most this many times
DEFAULT_COMPOSITES, DEFAULT_NEGATIVES = 4, 1
COCO_MEMBER_RE = re.compile(r"val2017/(\d{12}\.jpg)")
ASSIGNMENT_FIELDS = ("group", "index_in_group", "order_rank", "file_name", "source_id", "sha256", "dhash")


class ProtocolError(RuntimeError):
    """The confirmatory split was requested without a valid frozen protocol."""


# ================================================================================================ hashing helpers
def sha256_file(path: os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def order_key(file_name: str) -> str:
    """Ordering key of a candidate: ``sha256("rsgar-coco-v1:" + file name)`` (hex)."""
    return hashlib.sha256((ORDER_PREFIX + file_name).encode("utf-8")).hexdigest()


def source_id(file_name: str) -> str:
    return SOURCE_PREFIX + Path(file_name).stem


def dhash64(img: np.ndarray) -> int:
    """64-bit difference hash: Rec.709 luminance resized (area) to 9 x 8, bit = right pixel brighter than left,
    row-major, most significant bit first."""
    a = np.asarray(img, dtype=np.float32)
    g = a if a.ndim == 2 else 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    small = cv2.resize(np.ascontiguousarray(g, np.float32), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return int(bin(int(a) ^ int(b)).count("1"))


def _min_distance(h: int, pool: np.ndarray) -> Tuple[int, int]:
    """(smallest Hamming distance, index of that entry) of ``h`` to a uint64 array (``(65, -1)`` if empty)."""
    if pool.size == 0:
        return 65, -1
    d = np.bitwise_count(np.bitwise_xor(pool, np.uint64(h)))
    i = int(np.argmin(d))
    return int(d[i]), i


def mean_channel_difference(img: np.ndarray) -> float:
    """Mean over pixels of ``max_c - min_c`` (0 for a greyscale image), image in ``[0,1]``."""
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 2 or a.shape[2] == 1:
        return 0.0
    return float(np.mean(a[..., :3].max(axis=2) - a[..., :3].min(axis=2)))


def source_list_sha256(rows: Iterable[Dict]) -> str:
    """Hash of a source list: sha256 of the UTF-8 text with one line ``"<file name> <file sha256>\\n"`` per source,
    in group order."""
    text = "".join(f"{r['file_name']} {r['sha256']}\n" for r in rows)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ============================================================================================= COCO archive / files
def read_members(path: os.PathLike) -> List[Dict]:
    """Rows ``name, size, crc32`` of the archive member list (``val2017_members.csv``)."""
    with open(path, newline="") as f:
        return [{"name": r["name"], "size": int(r["size"]), "crc32": int(r["crc32"])} for r in csv.DictReader(f)]


def write_members(path: os.PathLike, members: Sequence[Dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=("name", "size", "crc32"))
        w.writeheader()
        w.writerows({"name": m["name"], "size": m["size"], "crc32": m["crc32"]} for m in members)


def crc32_file(path: os.PathLike) -> int:
    c = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    return c & 0xFFFFFFFF


def extract_coco_archive(zip_path: os.PathLike, out_dir: os.PathLike) -> Dict:
    """Byte-only extraction of ``val2017/<12 digits>.jpg`` members into ``out_dir/<file name>`` (flat).

    Every other member (directories, anything not matching the strict name pattern, symbolic links) is skipped
    and counted; nothing is decoded or executed. A file that already exists is kept if it is byte-identical
    (CRC-32 and size of the member) and is an error otherwise. Returns counts and the member list.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"members": 0, "written": 0, "already_present": 0, "skipped": 0, "skipped_names": []}
    members = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            counts["members"] += 1
            m = COCO_MEMBER_RE.fullmatch(info.filename)
            is_link = ((info.external_attr >> 16) & 0o170000) == 0o120000
            if m is None or info.is_dir() or is_link:
                if not info.is_dir():
                    counts["skipped"] += 1
                    counts["skipped_names"].append(info.filename)
                continue
            name = m.group(1)
            members.append({"name": name, "size": info.file_size, "crc32": info.CRC})
            dst = out_dir / name
            if dst.exists():
                if dst.stat().st_size != info.file_size or crc32_file(dst) != info.CRC:
                    raise RuntimeError(f"{dst} exists and differs from archive member {info.filename}")
                counts["already_present"] += 1
                continue
            tmp = dst.with_name(dst.name + ".part")
            with zf.open(info) as src, open(tmp, "wb") as f:        # zf.open checks the CRC-32 at the end
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    f.write(chunk)
            os.replace(tmp, dst)
            counts["written"] += 1
    counts["jpg_members"] = len(members)
    return {"counts": counts, "members": members}


# ================================================================================================ source selection
def reference_hashes(kodak_dir: Optional[os.PathLike], bsds_dir: Optional[os.PathLike]) -> List[Tuple[str, int]]:
    """dHashes of every photo a bank has used: all files of ``kodak_dir`` and ``bsds_dir`` and the built-in
    photos and textures of both ``ImageBank`` sides (skimage / matplotlib)."""
    refs: List[Tuple[str, int]] = []
    if kodak_dir is not None and Path(kodak_dir).is_dir():
        for p in sorted(Path(kodak_dir).glob("*.png")):
            refs.append((f"kodak:{p.stem}", dhash64(read_image(p))))
    for split in ("calib", "test"):
        bank = ImageBank(None, split)                       # built-ins only (no Kodak folder)
        for name, img in bank.photos + bank.textures:
            refs.append((f"builtin:{name}", dhash64(img)))
    if bsds_dir is not None and Path(bsds_dir).is_dir():
        for name, p in list_external_sources([bsds_dir]):
            refs.append((f"bsds500:{name}", dhash64(read_image(p))))
    return refs


def select_sources(image_dir: os.PathLike, members: Sequence[Dict], references: Sequence[Tuple[str, int]],
                   groups: Sequence[Tuple[str, int]] = GROUPS, scan_all: bool = False) -> Tuple[List[Dict], Dict]:
    """Apply the fixed selection rule and return ``(assignment rows, statistics)``.

    1. order all member file names by :func:`order_key`;
    2. candidate = decodable colour image (:func:`mean_channel_difference` > 2/255) with min side >= 320 px;
    3. drop a candidate whose dHash is within Hamming distance <= 6 of any reference photo or of any *earlier*
       candidate (earlier in the order, whether that one was kept or dropped);
    4. assign the kept candidates in order to the groups (150 confirm, 30 confirm_reserve, 150 dev1, 150 dev2,
       50 spare).

    Every scanned file must be present in ``image_dir`` with the member's size and CRC-32. The scan stops when
    the groups are full (later files cannot change the assignment) unless ``scan_all`` is set, in which case
    it continues to the end for the statistics.
    """
    image_dir = Path(image_dir)
    order = sorted((m for m in members), key=lambda m: order_key(m["name"]))
    need = sum(n for _, n in groups)
    ref_pool = np.array([h for _, h in references], dtype=np.uint64)
    ref_names = [n for n, _ in references]
    cand_pool: List[int] = []
    cand_names: List[str] = []
    kept: List[Dict] = []
    st = {"members": len(order), "scanned": 0, "undecodable": 0, "greyscale": 0, "small": 0, "candidates": 0,
          "dup_reference": 0, "dup_reference_by_set": {}, "dup_earlier_candidate": 0, "kept": 0, "dropped": [],
          "references": len(references), "last_rank_scanned": -1}
    for rank, m in enumerate(order):
        if len(kept) >= need and not scan_all:
            break
        name = m["name"]
        path = image_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is needed by the selection rule (order rank {rank}) but is missing")
        if path.stat().st_size != m["size"] or crc32_file(path) != m["crc32"]:
            raise RuntimeError(f"{path} does not match the archive member (size / CRC-32)")
        st["scanned"] += 1
        st["last_rank_scanned"] = rank
        try:
            img = read_image(path)
        except Exception:                                   # noqa: BLE001 - an unreadable file is not a candidate
            st["undecodable"] += 1
            continue
        if mean_channel_difference(img) <= GREY_THRESHOLD:
            st["greyscale"] += 1
            continue
        if min(img.shape[:2]) < MIN_SIDE:
            st["small"] += 1
            continue
        st["candidates"] += 1
        h = dhash64(img)
        d_ref, i_ref = _min_distance(h, ref_pool)
        d_c, i_c = _min_distance(h, np.array(cand_pool, dtype=np.uint64))
        cand_pool.append(h)
        cand_names.append(name)
        if d_ref <= DHASH_MAX_DISTANCE:
            st["dup_reference"] += 1
            key = ref_names[i_ref].split(":", 1)[0]
            st["dup_reference_by_set"][key] = st["dup_reference_by_set"].get(key, 0) + 1
            st["dropped"].append({"file_name": name, "reason": "reference", "match": ref_names[i_ref],
                                  "distance": d_ref})
            continue
        if d_c <= DHASH_MAX_DISTANCE:
            st["dup_earlier_candidate"] += 1
            st["dropped"].append({"file_name": name, "reason": "earlier_candidate", "match": cand_names[i_c],
                                  "distance": d_c})
            continue
        st["kept"] += 1
        if len(kept) < need:
            kept.append({"order_rank": rank, "file_name": name, "source_id": source_id(name),
                         "sha256": sha256_file(path), "dhash": f"{h:016x}"})
    if len(kept) < need:
        raise RuntimeError(f"only {len(kept)} sources pass the rule, {need} are needed")
    rows, i = [], 0
    for g, n in groups:
        for j in range(n):
            rows.append({"group": g, "index_in_group": j, **kept[i]})
            i += 1
    st["assigned"] = {g: n for g, n in groups}
    st["complete_scan"] = st["scanned"] == len(order)
    return rows, st


def write_assignment(path: os.PathLike, rows: Sequence[Dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ASSIGNMENT_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows({k: r[k] for k in ASSIGNMENT_FIELDS} for r in rows)


def read_assignment(path: os.PathLike) -> Dict[str, List[Dict]]:
    """Source groups of an assignment CSV, ``{group: [row, ...]}`` in group order."""
    out: Dict[str, List[Dict]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            r["index_in_group"] = int(r["index_in_group"])
            r["order_rank"] = int(r["order_rank"])
            out.setdefault(r["group"], []).append(r)
    for g, rows in out.items():
        if [r["index_in_group"] for r in rows] != list(range(len(rows))):
            raise ValueError(f"{path}: group {g} is not listed in index order")
    return out


# ======================================================================================================= protocol
PROTOCOL_NAME = "PROTOCOL_V2.md"
_HASH_LINE = re.compile(r"confirm_sources_sha256:\s*(\S+)")


def check_protocol(protocol: Optional[os.PathLike], confirm_sha256: str) -> Dict:
    """Refuse (``ProtocolError``) unless ``protocol`` is an existing ``PROTOCOL_V2.md`` with a line
    ``status: frozen`` and exactly one line ``confirm_sources_sha256: <hash>`` whose hash equals
    ``confirm_sha256`` (the :func:`source_list_sha256` of the confirm group). Returns the protocol's provenance."""
    if protocol is None:
        raise ProtocolError("the confirm split is generated only under a frozen protocol: pass "
                            "--protocol docs/PROTOCOL_V2.md")
    p = Path(protocol)
    if p.name != PROTOCOL_NAME:
        raise ProtocolError(f"--protocol must be the file {PROTOCOL_NAME}, got {p}")
    if not p.is_file():
        raise ProtocolError(f"protocol file {p} does not exist")
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()]
    if "status: frozen" not in lines:
        raise ProtocolError(f"{p} has no line 'status: frozen'")
    hashes = [m.group(1) for ln in lines if (m := _HASH_LINE.fullmatch(ln))]
    if len(hashes) != 1:
        raise ProtocolError(f"{p} must contain exactly one line 'confirm_sources_sha256: <hash>' "
                            f"(found {len(hashes)})")
    if hashes[0].lower() != confirm_sha256.lower():
        raise ProtocolError(f"{p} freezes confirm_sources_sha256 {hashes[0]}, but the confirm source list hashes "
                            f"to {confirm_sha256}")
    return {"path": str(p), "sha256": sha256_file(p), "confirm_sources_sha256": confirm_sha256}


# ================================================================================================ balanced stream
class SourcePhotoBank(ImageBank):
    """A fixed list of ``(source id, path)`` photographs, read lazily, with the crop of :class:`ImageBank`.

    ``ImageBank.__init__`` is deliberately not called: no built-in, texture or procedural scene is loaded, so no
    procedural scene can become a transmission. :meth:`crop` is :meth:`ImageBank._crop` itself.
    """

    _EXTERNAL_CACHE = 32

    def __init__(self, sources: Sequence[Tuple[str, os.PathLike]]):
        self.split = "balanced"
        self.rng = None
        self.photos, self.textures = [], []
        self.external = [(str(n), Path(p)) for n, p in sources]
        self._external_cache = {}
        names = [n for n, _ in self.external]
        if len(set(names)) != len(names):
            raise ValueError("source ids of a balanced group must be unique")

    def image(self, j: int) -> np.ndarray:
        return self._external_image(j)[1]

    def crop(self, j: int, size: int, rng: np.random.Generator) -> np.ndarray:
        return self._crop(self.image(j), size, rng)


def negative_recipe() -> Dict:
    """The fixed recipe of the ``test_negatives`` split (``extended_recipe(55, 1.0, negative_cycle=…)`` of
    ``scripts/generate_benchmark_data.py``) without its seed: what :func:`sample_params_extended` is given."""
    return {"negative_share_range": [1.0, 1.0], "negative_share": 1.0, "sharp_share": float(DEFAULT_SHARP_SHARE),
            "independent_white_points": True, "transmission_blur_prob": float(DEFAULT_TRANSMISSION_BLUR_PROB),
            "pin": None, "exclude": None, "negative_cycle": list(HARD_NEGATIVE_KINDS)}


def quantize8(img: np.ndarray) -> np.ndarray:
    """The image as it is read back from the 8-bit PNG that :func:`save_sample` writes."""
    return np.round(np.clip(img, 0, 1) * 255).astype(np.uint8).astype(np.float32) / 255.0


def mask_share(sample: Dict[str, np.ndarray]) -> float:
    """Share of pixels in the ground-truth reflection mask ``|I - T| > 5/255`` of the stored 8-bit images."""
    return float(reflection_mask(quantize8(sample["mixture"]), quantize8(sample["transmission"])).mean())


def _derived(s: Dict[str, np.ndarray]) -> Dict:
    return {"input_psnr": float(10 * np.log10(1 / max(np.mean((s["mixture"] - s["transmission"]) ** 2), 1e-10))),
            "sigma_r_mean": float(s["sigma_r"].mean()), "W_mean": float(s["W"].mean()),
            "severity_abs_mean": float(s["severity_abs"].mean())}


def iter_balanced(sources: Sequence[Dict], image_dir: os.PathLike, size: int, split_seed: int,
                  composites: int = DEFAULT_COMPOSITES, negatives: int = DEFAULT_NEGATIVES,
                  split: str = "") -> Iterator[Tuple[int, Dict, Dict]]:
    """Deterministic stream ``(n, sample, meta)`` of one balanced split (see the module docstring).

    ``sources`` are assignment rows (``file_name``, ``source_id``, ...) in group order.
    """
    if len(sources) < 2:
        raise ValueError("a balanced group needs at least two sources (reflections come from the other sources)")
    if composites < 0 or negatives < 0 or composites + negatives == 0:
        raise ValueError("composites and negatives per source must be >= 0 and not both 0")
    if len(sources) * (composites + negatives) > SEED_BLOCK:
        raise ValueError("too many samples for the seed-id block")
    bank = SourcePhotoBank([(r["source_id"], Path(image_dir) / r["file_name"]) for r in sources])
    rng = np.random.default_rng(split_seed)
    neg = negative_recipe()
    cycle = neg["negative_cycle"]
    n = 0
    n_neg = 0
    n_src = len(sources)
    for si, src in enumerate(sources):
        for j in range(composites):
            seed_id = split_seed * SEED_BLOCK + n
            t0 = bank.crop(si, size, rng)
            r_pick = int(rng.integers(n_src - 1))
            ri = r_pick + 1 if r_pick >= si else r_pick       # uniform over the other sources of the group
            r0 = bank.crop(ri, size, rng)
            shares = []
            for _attempt in range(1 + MAX_REDRAWS):
                p = sample_params(rng, seed=seed_id)
                s = synthesize(t0, r0, p, rng)
                shares.append(mask_share(s))
                if shares[-1] >= MIN_MASK_SHARE:
                    break
            scen = dict(p.scenario)
            scen["texture"] = "random"
            extra = {"transmission_source": src["source_id"], "reflection_source": sources[ri]["source_id"],
                     "scenario": scen, "clean": False, **_derived(s),
                     "source_id": src["source_id"], "composite_index": j, "negative": False,
                     "negative_index": None, "negative_kind": "", "split": split, "split_seed": split_seed,
                     "sample_index": n, "seed_id": seed_id, "generator": "balanced", "recipe": "test",
                     "transmission_file": src["file_name"], "reflection_file": sources[ri]["file_name"],
                     "mask_share": shares[-1], "mask_share_ok": shares[-1] >= MIN_MASK_SHARE,
                     "redraws": len(shares) - 1, "rejected_mask_shares": shares[:-1]}
            yield n, s, params_to_meta(p, extra)
            n += 1
        for j in range(negatives):
            seed_id = split_seed * SEED_BLOCK + n
            kind = cycle[n_neg % len(cycle)]
            p = sample_params_extended(rng, seed=seed_id, negative_share=neg["negative_share"], negative_kind=kind,
                                       sharp_share=neg["sharp_share"],
                                       independent_white_points=neg["independent_white_points"],
                                       transmission_blur_prob=neg["transmission_blur_prob"],
                                       pin=neg["pin"], exclude=neg["exclude"])
            t0 = bank.crop(si, size, rng)
            s = synthesize(t0, None, p, rng)
            scen = dict(p.scenario)
            scen["texture"] = "random"
            extra = {"transmission_source": src["source_id"], "reflection_source": None,
                     "source_id": src["source_id"], "scenario": scen, "clean": True, "synthesis": "extended",
                     **_derived(s)}
            if "degradation" in s:
                extra["degradation_mean"] = float(s["degradation"].mean())
            extra.update({"composite_index": None, "negative": True, "negative_index": j, "split": split,
                          "split_seed": split_seed, "sample_index": n, "seed_id": seed_id, "generator": "balanced",
                          "recipe": "test_negatives", "transmission_file": src["file_name"],
                          "reflection_file": None, "mask_share": mask_share(s)})
            yield n, s, params_to_meta(p, extra, extended=True)
            n += 1
            n_neg += 1


def _summary(x: Sequence[float]) -> Dict:
    a = np.asarray(list(x), dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    q = np.quantile(a, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(q[0]), "p05": float(q[1]), "p25": float(q[2]), "median": float(q[3]), "p75": float(q[4]),
            "p95": float(q[5]), "max": float(q[6]), "below_1pct": int(np.sum(a < MIN_MASK_SHARE))}


def generate_balanced_split(split: str, sources: Sequence[Dict], image_dir: os.PathLike, out_dir: os.PathLike,
                            size: int = 256, composites: int = DEFAULT_COMPOSITES,
                            negatives: int = DEFAULT_NEGATIVES, split_seed: Optional[int] = None,
                            protocol: Optional[os.PathLike] = None, overwrite: bool = False,
                            manifest_extra: Optional[Dict] = None, limit: Optional[int] = None) -> Dict:
    """Write one balanced split to ``out_dir`` (samples ``0000 …`` + ``manifest.json``) and return the manifest.

    ``split == "confirm"`` is refused unless :func:`check_protocol` accepts ``protocol``; the confirm split is
    also never overwritten. The split is written to a staging folder next to ``out_dir`` and moved into place
    when complete. ``limit`` (not allowed for ``confirm``) writes only the first ``limit`` samples of the stream.
    """
    out_dir = Path(out_dir)
    src_hash = source_list_sha256(sources)
    prot = None
    if split == "confirm":
        prot = check_protocol(protocol, src_hash)
        if overwrite or limit is not None:
            raise ProtocolError("the confirm split is generated once, in full: --overwrite / --limit are refused")
    if split_seed is None:
        split_seed = SPLIT_SEEDS[split]
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_dir} exists and is not empty (pass overwrite=True / --overwrite)")
    staging = out_dir.with_name(f".{out_dir.name}.tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    total = len(sources) * (composites + negatives)
    n_target = total if limit is None else min(int(limit), total)
    t_start = time.perf_counter()
    t_synth = 0.0
    per_source: Dict[str, Dict[str, int]] = {}
    pos_shares, neg_kinds, redraw_hist, unresolved, rejected = [], {}, {}, [], []
    stream = iter_balanced(sources, image_dir, size, split_seed, composites, negatives, split)
    t0 = time.perf_counter()
    for n, s, meta in itertools.islice(stream, n_target):
        t_synth += time.perf_counter() - t0
        save_sample(staging, f"{n:04d}", s, meta)
        c = per_source.setdefault(meta["source_id"], {"positives": 0, "negatives": 0})
        if meta["negative"]:
            c["negatives"] += 1
            neg_kinds[meta["negative_kind"]] = neg_kinds.get(meta["negative_kind"], 0) + 1
        else:
            c["positives"] += 1
            pos_shares.append(meta["mask_share"])
            redraw_hist[meta["redraws"]] = redraw_hist.get(meta["redraws"], 0) + 1
            rejected += meta["rejected_mask_shares"]
            if not meta["mask_share_ok"]:
                unresolved.append({"sample": f"{n:04d}", "source_id": meta["source_id"],
                                   "composite_index": meta["composite_index"], "mask_share": meta["mask_share"]})
        t0 = time.perf_counter()
    elapsed = time.perf_counter() - t_start
    manifest = {
        "split": split, "generator": "rsgar.balanced_synthesis.generate_balanced_split",
        "created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "size": int(size),
        "split_seed": int(split_seed), "seed_block": SEED_BLOCK,
        "seed_ids": [split_seed * SEED_BLOCK, split_seed * SEED_BLOCK + n_target - 1],
        "stream": "numpy.random.default_rng(split_seed); sources in group order, per source its composites "
                  "then its negatives; sample n = folder {n:04d}, seed id = split_seed * seed_block + n",
        "composites_per_source": int(composites), "negatives_per_source": int(negatives),
        "n_sources": len(sources), "n_images": n_target, "complete": n_target == total,
        "n_positives": len(pos_shares), "n_negatives": int(sum(neg_kinds.values())),
        "source_group": split, "source_list_sha256": src_hash,
        "source_list_sha256_definition": "sha256 of the UTF-8 lines '<file name> <file sha256>\\n' in group order",
        "recipe": {
            "positives": {"as_split": "test (scripts/generate_benchmark_data.py: iter_samples(test_bank, size, 22, "
                                      "0.0))", "params": "rsgar.physics_synthesis.sample_params(rng, seed=seed id) "
                                                         "(no pinned factor, no reflection-free image)",
                          "render": "rsgar.physics_synthesis.synthesize",
                          "transmission": "the source photo, ImageBank._crop (random square crop 40-100 % of the "
                                          "short side, area resize, horizontal flip with p = 0.5)",
                          "reflection": "uniform over the other sources of the group, ImageBank._crop",
                          "procedural_scenes": False,
                          "draw_order": "transmission crop, reflection source, reflection crop, params, render"},
            "negatives": {"as_split": "test_negatives (seed 55)", **negative_recipe(),
                          "kind_rule": "the i-th negative of the split has kind negative_cycle[i mod 5]",
                          "params": "rsgar.physics_synthesis.sample_params_extended(rng, seed=seed id, "
                                    "negative_kind=kind, ...)",
                          "scene": "the source photo, ImageBank._crop", "draw_order": "params, crop, render"}},
        "exclusion_rule": {"mask": "rsgar.evaluation.metrics.reflection_mask: max_c |I - T| > 5/255 on the 8-bit "
                                   "stored mixture and transmission", "threshold": REFLECTION_MASK_THR,
                           "min_mask_share": MIN_MASK_SHARE, "max_redraws": MAX_REDRAWS,
                           "redraw": "the composite's params and rendering are redrawn from the split stream; "
                                     "the transmission and reflection crops are kept; after max_redraws the last "
                                     "draw is kept and listed under unresolved"},
        "redraws": {"composites_redrawn": int(sum(v for k, v in redraw_hist.items() if k > 0)),
                    "total_redraws": int(sum(k * v for k, v in redraw_hist.items())),
                    "histogram": {str(k): v for k, v in sorted(redraw_hist.items())},
                    "rejected_mask_shares": rejected, "unresolved": unresolved},
        "negative_kinds": dict(sorted(neg_kinds.items())),
        "mask_share_positives": _summary(pos_shares),
        "per_source_counts": {"positives": sorted({v["positives"] for v in per_source.values()}),
                              "negatives": sorted({v["negatives"] for v in per_source.values()})},
        "timing": {"total_s": round(elapsed, 2), "per_image_s": round(elapsed / max(n_target, 1), 4),
                   "synthesis_per_image_s": round(t_synth / max(n_target, 1), 4)},
        "code_sha256": {name: sha256_file(Path(__file__).with_name(name))
                        for name in ("balanced_synthesis.py", "physics_synthesis.py")},
    }
    if prot is not None:
        manifest["protocol"] = prot
    if manifest_extra:
        manifest.update(manifest_extra)
    with open(staging / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=float)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.rename(staging, out_dir)
    return manifest
