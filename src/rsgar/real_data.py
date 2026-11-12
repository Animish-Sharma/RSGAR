r"""Real-photograph benchmarks (SIR2, Real20, Nature) and captured data: on-disk layout, loader, importer.

Evaluation only (``docs/EVALUATION_PLAN.md``, section 7): nothing is fitted, tuned or selected on these
images.  ``data/`` is git-ignored; the photographs are third-party material under academic-use terms and are
never committed or redistributed (``data/real/SOURCES.md`` records source, licence, date and file counts).

On-disk layout
==============
Everything lives under one root (default ``data/real``).  A **subset** is a folder with one sub-folder per
layer; the three layers of one photograph share the file stem::

    <root>/<subset>/mixture/<name>.<ext>          I   the photograph with the reflection      (required)
    <root>/<subset>/transmission/<name>.<ext>     T   the reference without the reflection    (required)
    <root>/<subset>/reflection/<name>.<ext>       R   the captured reflection layer           (optional)

A folder without ``mixture/`` whose children are subsets is a **dataset with collections** (one level only)::

    <root>/<dataset>/<collection>/{mixture,transmission,reflection}/<name>.<ext>

Its subsets are reported as ``<dataset>_<collection>``.  Rules, all of them checked by the loader:

* ``<ext>`` is one of ``png jpg jpeg bmp tif tiff`` (any case).  The layers are matched by **stem**, so the
  extension may differ between the layers of one photograph (PNG is recommended for captured data).
* ``<name>`` is free text without ``/``.  The part before the first double underscore is the **scene**
  (``<scene>__<variant>``); a name without ``__`` is its own scene.  Scenes are the clusters of the
  statistical tests when one scene was captured several times.
* The three layers of a photograph must have the same pixel size.  A pair whose mixture and transmission
  differ in size is skipped and counted (no cropping or registration); a reflection layer of another size is
  dropped (``reflection=None``, ``reflection_dropped=True``).
* ``reflection/`` may be absent, empty or incomplete: the record then has ``reflection=None``.
* A mixture without a transmission of the same stem is not a pair and is not listed.
* Folders and files whose name starts with ``_`` or ``.`` are ignored (``_archives``, ``_tools``, ...), and
  so is every file that is not an image (``index.csv``, ``SOURCES.md``).

To add captured data write ``<root>/<subset>/{mixture,transmission,reflection}/<name>.png``
(8- or 16-bit, grey or RGB; an alpha channel is dropped); nothing else is needed.

The three public sets, as written by :func:`prepare` (files are byte copies of the released ones)::

    sir2/objects/{mixture,transmission,reflection}/<SS>__focus_f<A>.jpg | <SS>__thick_<T>mm.jpg    200
    sir2/postcard/{mixture,transmission,reflection}/<pq>__focus_f<A>.png | <pq>__thick_<T>mm.png   199
    sir2/wild/{mixture,transmission,reflection}/<NNN>[s].jpg                                        55
    real20/{mixture,transmission}/<NNN>.jpg                                                         20
    nature/{mixture,transmission}/<released name>                                                   20

``SS`` = scene 01..20, ``pq`` = the two postcards (background, reflection), ``A`` = aperture f-number,
``T`` = glass thickness in mm, ``NNN`` = the released folder / file number, zero-padded.  Reporting subsets
(the rows of every real-photo table): ``sir2_objects``, ``sir2_postcard``, ``sir2_wild``, ``real20``,
``nature``.

Loader
======
* :func:`list_pairs` – the pairs as paths (:class:`PairEntry`), no pixel data; deterministic order.
* :func:`load_pair` – one :class:`RealRecord` (float32 RGB in ``[0,1]``, native resolution or ``max_side``).
* :func:`iter_real` – generator of records over the whole root, one image in memory at a time.
* :func:`discover` / :func:`count_files` – the subsets of a root and their file counts.

Order: ``sir2`` (objects, postcard, wild), ``real20``, ``nature``, then every other subset by name; inside a
subset by name in natural order (``2`` before ``10``).  ``max_images`` keeps the first *n* pairs of every
reporting subset.  ``max_side`` downscales (never upscales) so that the longer side is ``max_side`` pixels,
with area interpolation, aspect ratio preserved, the same target size for all layers.

Importer
========
``PYTHONPATH=src python -m rsgar.real_data prepare ...`` (:func:`prepare`) builds the layout from archives
that were downloaded by hand; it does not access the network.  Archives are untrusted data: members are only read as
bytes, image files only, and absolute or parent-traversing member names are rejected
(:func:`safe_extract_images`).  Sources:

* **SIR2** (Wan et al., ICCV 2017): ``SIR2.zip`` behind the "'SIR2' dataset" Dropbox link on
  https://sir2data.github.io/ (three nested archives).  The 454 triplets that the literature evaluates on are
  all 200 solid-object and all 199 postcard triplets plus 55 of the 101 wild scenes
  (:data:`SIR2_WILD_TEST`, the folder names of the released archive).  For four of those scenes
  (:data:`SIR2_WILD_RECROPPED`) the released archive holds a different crop than the widely used test copy
  (``sirs/test/SIR2/WildSceneDataset/{005..008}.jpg`` of the XReflection bundle
  https://checkpoints.mingjia.li/sirs.zip); ``--sir2-wild-standard`` takes these four from that copy.
* **Real20** (Zhang et al., CVPR 2018): the 20 test pairs (:data:`REAL20_TEST_INDICES`, from the README of
  https://github.com/ceciliavision/perceptual-reflection-removal) of ``real/{blended,transmission_layer}`` in
  the authors' Google Drive folder ``1oGo4R4rZi_9VSgFFLG_WOrHFZtO3-AKw``.
* **Nature** (Li et al., IBCLN, CVPR 2020): ``testB`` (mixture) and ``testA1`` (transmission) of the dataset
  archive linked from https://github.com/JHL-HUST/IBCLN (Google Drive file
  ``1YWkm80jWsjX6XwLTHOsa8zK3pSRalyCg``).
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import shutil
import stat
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .preprocessing import to_float

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
LAYERS = ("mixture", "transmission", "reflection")
KNOWN_ORDER = ("sir2", "real20", "nature")                    # datasets listed first, in this order
KNOWN_COLLECTIONS = {"sir2": ("objects", "postcard", "wild")}
SCENE_SEP = "__"

# Zhang et al. (CVPR 2018), README: "real images used for test have indices: [...]"
REAL20_TEST_INDICES = (3, 4, 9, 12, 15, 22, 23, 25, 29, 39, 46, 47, 58, 86, 87, 89, 93, 103, 107, 110)
# Folder names inside Wildscene.zip of the 55 wild scenes of the standard 454-triplet SIR2 test set (found by
# matching the widely used test copy against the released archive: 51 triplets are byte-identical, the four
# of SIR2_WILD_RECROPPED are the same scenes in a different crop).  The standard copy numbers them 001..055
# in the lexicographic order of these names.
SIR2_WILD_TEST = ("1", "100", "101", "105", "106", "107", "108", "109", "12", "13", "14", "15", "16", "2", "27",
                  "28", "29", "3", "30", "34", "36", "37", "38", "4", "41", "42", "46s", "52s", "53s", "54", "55s",
                  "56s", "61", "70", "72", "74", "76s", "77", "79s", "80", "81", "82", "83", "85", "86s", "87",
                  "88s", "89", "9", "90", "91", "93", "94", "95", "96")
SIR2_WILD_RECROPPED = {"106": "005", "107": "006", "108": "007", "109": "008"}   # released folder -> standard no.


class SizeMismatch(ValueError):
    """Mixture and transmission of one pair have different pixel sizes (the pair is skipped and counted)."""


@dataclass(frozen=True)
class PairEntry:
    """One photograph as paths.  ``subset`` is the reporting subset (``<dataset>_<collection>`` or
    ``<dataset>``), ``reflection_path`` is ``None`` when the subset has no reflection layer for this name."""
    subset: str
    dataset: str
    collection: str
    name: str
    scene: str
    mixture_path: str
    transmission_path: str
    reflection_path: Optional[str] = None


@dataclass
class RealRecord:
    """One photograph.  Images are float32 RGB in ``[0,1]``, ``H x W x 3``, all of the same size.

    ``mixture``, ``transmission``, ``reflection`` (``None`` when not captured), ``name``, ``subset`` are the
    record proper; ``dataset`` / ``collection`` give the folder (``collection`` is ``""`` for a subset without
    collections), ``scene`` the cluster, ``native_shape`` the ``(H, W)`` on disk and ``scale`` the applied
    resize factor (1.0 = native resolution).
    """
    mixture: np.ndarray
    transmission: np.ndarray
    reflection: Optional[np.ndarray]
    name: str
    subset: str
    dataset: str = ""
    collection: str = ""
    scene: str = ""
    native_shape: Tuple[int, int] = (0, 0)
    scale: float = 1.0
    reflection_dropped: bool = False
    entry: Optional[PairEntry] = field(default=None, repr=False)

    def astuple(self) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str, str]:
        """``(mixture, transmission, reflection or None, name, subset)``."""
        return self.mixture, self.transmission, self.reflection, self.name, self.subset


# ==========================================================================
# Listing
# ==========================================================================
def natural_key(s: str) -> Tuple:
    """Sort key: digit runs compare as numbers (``2`` < ``10``), everything else as lower-case text."""
    parts = re.split(r"(\d+)", str(s))
    return tuple((0, int(p), "") if p.isdigit() else (1, 0, p.lower()) for p in parts if p != "") + ((2, 0, str(s)),)


def scene_of(name: str) -> str:
    """Scene id of a file stem: the part before the first ``__``, or the whole stem."""
    return name.split(SCENE_SEP, 1)[0] if SCENE_SEP in name else name


def _hidden(name: str) -> bool:
    return name.startswith(("_", "."))


def _images(folder: Path) -> Dict[str, Path]:
    """``stem -> path`` of the image files directly inside ``folder`` (first extension in ``IMG_EXT`` order
    wins when a stem occurs twice)."""
    out: Dict[str, Path] = {}
    if not folder.is_dir():
        return out
    rank = {e: i for i, e in enumerate(IMG_EXT)}
    for p in sorted(folder.iterdir(), key=lambda q: (rank.get(q.suffix.lower(), 99), q.name)):
        if p.is_file() and not _hidden(p.name) and p.suffix.lower() in rank and p.stem not in out:
            out[p.stem] = p
    return out


def _is_subset_dir(p: Path) -> bool:
    return p.is_dir() and (p / "mixture").is_dir()


def _order(names: Sequence[str], first: Sequence[str]) -> List[str]:
    names = list(names)
    head = [n for n in first if n in names]
    return head + sorted((n for n in names if n not in head), key=natural_key)


def discover(root: os.PathLike = "data/real") -> List[Tuple[str, str, str, Path]]:
    """Subsets under ``root`` in loader order, as ``(subset, dataset, collection, folder)``.

    ``subset`` is ``<dataset>`` for a flat subset and ``<dataset>_<collection>`` for a collection."""
    root = Path(root)
    out: List[Tuple[str, str, str, Path]] = []
    if not root.is_dir():
        return out
    tops = [p.name for p in root.iterdir() if p.is_dir() and not _hidden(p.name)]
    for ds in _order(tops, KNOWN_ORDER):
        d = root / ds
        if _is_subset_dir(d):
            out.append((ds, ds, "", d))
            continue
        cols = [c.name for c in d.iterdir() if not _hidden(c.name) and _is_subset_dir(c)]
        for col in _order(cols, KNOWN_COLLECTIONS.get(ds, ())):
            out.append((f"{ds}_{col}", ds, col, d / col))
    return out


def select_subsets(found: Sequence[Tuple[str, str, str, Path]], subsets: Optional[Sequence[str]]):
    """Keep the entries of :func:`discover` named by ``subsets``: a reporting subset (``sir2_wild``), a dataset
    (``sir2`` = all its collections) or ``dataset/collection``.  ``None`` keeps everything; an unknown name
    raises ``ValueError``."""
    if subsets is None:
        return list(found)
    want = [str(s).strip().lower().replace("/", "_") for s in subsets if str(s).strip()]
    known = {x[0].lower() for x in found} | {x[1].lower() for x in found}
    bad = [w for w in want if w not in known]
    if bad:
        raise ValueError(f"unknown subset(s) {bad}; available: {sorted(known)}")
    return [x for x in found if x[0].lower() in want or x[1].lower() in want]


def list_pairs(root: os.PathLike = "data/real", subsets: Optional[Sequence[str]] = None,
               max_images: Optional[int] = None) -> List[PairEntry]:
    """All (mixture, transmission) pairs under ``root`` as paths, in the deterministic loader order.

    ``subsets`` – see :func:`select_subsets`; ``max_images`` – keep the first ``n`` pairs of every reporting
    subset (``None`` or a non-positive value: all).  No image is decoded here.
    """
    out: List[PairEntry] = []
    for subset, ds, col, folder in select_subsets(discover(root), subsets):
        mix, tra, ref = (_images(folder / layer) for layer in LAYERS)
        names = sorted((n for n in mix if n in tra), key=natural_key)
        if max_images is not None and int(max_images) > 0:
            names = names[:int(max_images)]
        for n in names:
            out.append(PairEntry(subset, ds, col, n, scene_of(n), str(mix[n]), str(tra[n]),
                                 str(ref[n]) if n in ref else None))
    return out


def count_files(root: os.PathLike = "data/real") -> Dict[str, Dict[str, int]]:
    """Per reporting subset: number of image files per layer and the number of complete pairs."""
    out: Dict[str, Dict[str, int]] = {}
    for subset, _, _, folder in discover(root):
        files = {layer: _images(folder / layer) for layer in LAYERS}
        out[subset] = {**{layer: len(files[layer]) for layer in LAYERS},
                       "pairs": sum(1 for n in files["mixture"] if n in files["transmission"]),
                       "triplets": sum(1 for n in files["mixture"]
                                       if n in files["transmission"] and n in files["reflection"])}
    return out


# ==========================================================================
# Loading
# ==========================================================================
def read_rgb(path: os.PathLike) -> np.ndarray:
    """Decode an image file as float32 RGB in ``[0,1]`` (``H x W x 3``).

    8- and 16-bit files are scaled by 255 / 65535, grey images are repeated over three channels, an alpha
    channel is dropped.  The stored pixel grid is returned as it is: EXIF orientation is **not** applied, so
    the layers of one photograph stay aligned whatever their metadata says."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB if img.shape[2] == 4 else cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(to_float(img))


def scaled_size(h: int, w: int, max_side: Optional[int]) -> Tuple[int, int]:
    """``(H, W)`` after the ``max_side`` rule: unchanged when ``max_side`` is ``None`` / non-positive or the
    longer side is already ``<= max_side``; otherwise the longer side becomes ``max_side`` and the shorter one
    is scaled by the same factor and rounded (at least 1)."""
    if not max_side or int(max_side) <= 0 or max(h, w) <= int(max_side):
        return int(h), int(w)
    s = float(max_side) / float(max(h, w))
    return max(1, int(round(h * s))), max(1, int(round(w * s)))


def downscale(img: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    """Area-interpolated resize to ``(H, W)``; the input is returned untouched when it has that size."""
    h, w = size_hw
    if img.shape[:2] == (h, w):
        return img
    out = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def load_pair(entry: PairEntry, max_side: Optional[int] = None) -> RealRecord:
    """Decode one pair.  Raises :class:`SizeMismatch` when mixture and transmission differ in size."""
    m = read_rgb(entry.mixture_path)
    t = read_rgb(entry.transmission_path)
    if m.shape != t.shape:
        raise SizeMismatch(f"{entry.subset}/{entry.name}: mixture {m.shape[:2]} vs transmission {t.shape[:2]}")
    r, dropped = None, False
    if entry.reflection_path is not None:
        r = read_rgb(entry.reflection_path)
        if r.shape != m.shape:
            r, dropped = None, True
    native = (int(m.shape[0]), int(m.shape[1]))
    size = scaled_size(*native, max_side)
    m, t = downscale(m, size), downscale(t, size)
    if r is not None:
        r = downscale(r, size)
    return RealRecord(m, t, r, entry.name, entry.subset, entry.dataset, entry.collection, entry.scene, native,
                      float(size[0]) / float(native[0]) if size != native else 1.0, dropped, entry)


def iter_real(root: os.PathLike = "data/real", subsets: Optional[Sequence[str]] = None,
              max_side: Optional[int] = None, max_images: Optional[int] = None,
              on_mismatch: str = "skip") -> Iterator[RealRecord]:
    """Yield :class:`RealRecord` objects for every pair under ``root``, one image in memory at a time.

    ``subsets`` / ``max_images`` as in :func:`list_pairs` (the limit counts listed pairs, before the size
    check), ``max_side`` as in :func:`scaled_size`.  ``on_mismatch``: ``"skip"`` (default; a warning per
    skipped pair) or ``"raise"``.  Use ``rec.astuple()`` for ``(mixture, transmission, reflection, name,
    subset)``.
    """
    if on_mismatch not in ("skip", "raise"):
        raise ValueError("on_mismatch must be 'skip' or 'raise'")
    for e in list_pairs(root, subsets, max_images):
        try:
            yield load_pair(e, max_side)
        except SizeMismatch as err:
            if on_mismatch == "raise":
                raise
            warnings.warn(f"skipped: {err}")


# ==========================================================================
# Importer (archives are untrusted data)
# ==========================================================================
def is_safe_member(name: str) -> bool:
    """True for an archive member name that stays inside the extraction folder: relative, forward slashes
    only, no ``..`` part, no drive letter, no NUL."""
    if not name or "\x00" in name or "\\" in name or name.startswith("/"):
        return False
    parts = name.split("/")
    return ".." not in parts and ":" not in parts[0]


def safe_extract_images(zip_path: os.PathLike, out_dir: os.PathLike, _zf: Optional[zipfile.ZipFile] = None,
                        _counts: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """Extract the image members of a zip archive into ``out_dir`` and return counts.

    Only regular members with an image extension are written (as bytes; nothing is decoded or executed).
    A nested ``*.zip`` member is read into memory and extracted to ``out_dir/<its stem, spaces as _>``.
    Rejected and counted: unsafe names (:func:`is_safe_member`), symbolic links, and anything that would
    resolve outside ``out_dir``.  Other members (text files, code, ...) are skipped and counted.
    """
    counts = _counts if _counts is not None else {"written": 0, "skipped": 0, "rejected": 0, "rejected_names": []}
    out_dir = Path(out_dir)
    root = os.path.realpath(out_dir)
    zf = _zf if _zf is not None else zipfile.ZipFile(zip_path)
    try:
        for info in zf.infolist():
            n = info.filename
            if n.endswith("/"):
                continue
            if not is_safe_member(n) or stat.S_ISLNK(info.external_attr >> 16):
                counts["rejected"] += 1
                counts["rejected_names"].append(n)
                continue
            ext = os.path.splitext(n)[1].lower()
            if ext == ".zip":
                sub = out_dir / os.path.basename(n)[:-4].replace(" ", "_")
                with zipfile.ZipFile(io.BytesIO(zf.read(info))) as inner:
                    safe_extract_images(n, sub, inner, counts)
                continue
            if ext not in IMG_EXT:
                counts["skipped"] += 1
                continue
            dst = os.path.realpath(os.path.join(root, *n.split("/")))
            if not dst.startswith(root + os.sep):
                counts["rejected"] += 1
                counts["rejected_names"].append(n)
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as f:
                f.write(zf.read(info))
            counts["written"] += 1
    finally:
        if _zf is None:
            zf.close()
    return counts


def _sha256(path: os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _Index:
    """Copies files into the layout and collects the provenance rows of ``index.csv``."""
    FIELDS = ("subset", "name", "layer", "file", "origin", "sha256", "bytes")

    def __init__(self, base: Path):
        self.base, self.rows = Path(base), []

    def add(self, subset: str, rel_dir: str, name: str, layer: str, src: os.PathLike, origin: str) -> None:
        src = Path(src)
        dst = self.base / rel_dir / layer / f"{name}{src.suffix.lower()}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        self.rows.append({"subset": subset, "name": name, "layer": layer, "file": str(dst.relative_to(self.base)),
                          "origin": origin, "sha256": _sha256(dst), "bytes": dst.stat().st_size})

    def write(self) -> None:
        with open(self.base / "index.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(self.rows)


def _find_dir(root: Path, name: str) -> Path:
    """The shallowest directory called ``name`` under ``root`` (the archives nest their top folder)."""
    hits = sorted((p for p in Path(root).rglob(name) if p.is_dir()), key=lambda p: (len(p.parts), str(p)))
    if not hits:
        raise FileNotFoundError(f"no folder '{name}' under {root}")
    return hits[0]


def _one(folder: Path, pattern: str) -> Path:
    hits = sorted(p for p in folder.glob(pattern) if p.suffix.lower() in IMG_EXT)
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one file '{pattern}' in {folder}, found {len(hits)}")
    return hits[0]


def _variant(kind: str, value: str) -> str:
    return f"focus_f{value}" if kind.lower() == "focus" else f"thick_{value}mm"


def import_sir2(extracted: os.PathLike, out_root: os.PathLike,
                wild_standard: Optional[os.PathLike] = None) -> Dict[str, int]:
    """Build ``<out_root>/sir2/{objects,postcard,wild}`` from the extracted official ``SIR2.zip``.

    ``extracted`` – output folder of :func:`safe_extract_images` for ``SIR2.zip``.  ``wild_standard`` –
    optional ``WildSceneDataset`` folder of the standard test copy (``blended`` / ``transmission_layer`` /
    ``reflection_layer`` with ``005.jpg`` .. ``008.jpg``); when given, the four scenes of
    :data:`SIR2_WILD_RECROPPED` are taken from it, otherwise from the released archive.
    """
    extracted, out = Path(extracted), Path(out_root) / "sir2"
    idx = _Index(out)
    letters = {"mixture": "m", "transmission": "g", "reflection": "r"}

    obj = _find_dir(extracted, "SolidObjectDataset")
    obj = obj / "SolidObjectDataset" if (obj / "SolidObjectDataset").is_dir() else obj
    for scene in sorted((p for p in obj.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
        for kind in ("Focus", "Thick"):
            for v in sorted((p for p in (scene / kind).iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
                name = f"{int(scene.name):02d}{SCENE_SEP}{_variant(kind, v.name)}"
                for layer, c in letters.items():
                    src = _one(v, f"{c}.*")
                    idx.add("sir2_objects", "objects", name, layer, src, f"SIR2.zip:{src.relative_to(extracted)}")

    post = _find_dir(extracted, "Postcard Dataset")
    post = post / "Postcard Dataset" if (post / "Postcard Dataset").is_dir() else post
    for kind in ("Focus", "Thick"):
        for pair in sorted(p for p in (post / kind).iterdir() if p.is_dir()):
            for v in sorted((p for p in pair.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
                name = f"{pair.name}{SCENE_SEP}{_variant(kind, v.name)}"
                for layer, c in letters.items():
                    src = _one(v, f"*-{c}-*")
                    idx.add("sir2_postcard", "postcard", name, layer, src, f"SIR2.zip:{src.relative_to(extracted)}")

    wild = _find_dir(extracted, "Wildscene")
    std_dirs = {"mixture": "blended", "transmission": "transmission_layer", "reflection": "reflection_layer"}
    for folder in SIR2_WILD_TEST:
        digits = re.match(r"\d+", folder).group(0)
        name = f"{int(digits):03d}{folder[len(digits):]}"
        for layer, c in letters.items():
            if wild_standard is not None and folder in SIR2_WILD_RECROPPED:
                src = Path(wild_standard) / std_dirs[layer] / f"{SIR2_WILD_RECROPPED[folder]}.jpg"
                origin = f"sirs.zip:sirs/test/SIR2/WildSceneDataset/{std_dirs[layer]}/{src.name}"
            else:
                src = _one(wild / folder, f"{c}.*")
                origin = f"SIR2.zip:{src.relative_to(extracted)}"
            idx.add("sir2_wild", "wild", name, layer, src, origin)
    idx.write()
    return {k: v["pairs"] for k, v in count_files(out_root).items() if k.startswith("sir2")}


def import_real20(src_dir: os.PathLike, out_root: os.PathLike) -> Dict[str, int]:
    """Build ``<out_root>/real20`` from a folder holding ``blended/<i>.jpg`` and ``transmission_layer/<i>.jpg``
    (the authors' Drive layout); only the indices of :data:`REAL20_TEST_INDICES` are copied."""
    src_dir, out = Path(src_dir), Path(out_root) / "real20"
    idx = _Index(out)
    for i in REAL20_TEST_INDICES:
        for layer, d in (("mixture", "blended"), ("transmission", "transmission_layer")):
            src = _one(src_dir / d, f"{i}.*")
            idx.add("real20", "", f"{i:03d}", layer, src, f"drive:real/{d}/{src.name}")
    idx.write()
    return {"real20": count_files(out_root)["real20"]["pairs"]}


def import_nature(extracted: os.PathLike, out_root: os.PathLike) -> Dict[str, int]:
    """Build ``<out_root>/nature`` from the extracted IBCLN dataset archive: ``testB`` is the mixture and
    ``testA1`` the transmission (README of the IBCLN repository); the released file names are kept."""
    extracted, out = Path(extracted), Path(out_root) / "nature"
    idx = _Index(out)
    mix, tra = _images(_find_dir(extracted, "testB")), _images(_find_dir(extracted, "testA1"))
    for name in sorted(mix, key=natural_key):
        if name not in tra:
            continue
        idx.add("nature", "", name, "mixture", mix[name], f"ibcln:testB/{mix[name].name}")
        idx.add("nature", "", name, "transmission", tra[name], f"ibcln:testA1/{tra[name].name}")
    idx.write()
    return {"nature": count_files(out_root)["nature"]["pairs"]}


def prepare(out_root: os.PathLike, sir2_zip: Optional[os.PathLike] = None,
            sir2_wild_standard: Optional[os.PathLike] = None, real20_dir: Optional[os.PathLike] = None,
            nature_zip: Optional[os.PathLike] = None, staging: Optional[os.PathLike] = None) -> Dict[str, int]:
    """Build the layout under ``out_root`` from downloaded archives (no network access).

    Archives are extracted with :func:`safe_extract_images` into ``staging`` (default
    ``<out_root>/_archives/extracted``), which is on the same disk as the data and may be deleted afterwards.
    Returns the number of pairs per reporting subset that was built.
    """
    out_root = Path(out_root)
    staging = Path(staging) if staging is not None else out_root / "_archives" / "extracted"
    done: Dict[str, int] = {}
    if sir2_zip is not None:
        c = safe_extract_images(sir2_zip, staging / "sir2")
        if c["rejected"]:
            warnings.warn(f"SIR2 archive: {c['rejected']} member(s) rejected: {c['rejected_names'][:5]}")
        done.update(import_sir2(staging / "sir2", out_root, sir2_wild_standard))
    if real20_dir is not None:
        done.update(import_real20(real20_dir, out_root))
    if nature_zip is not None:
        c = safe_extract_images(nature_zip, staging / "nature")
        if c["rejected"]:
            warnings.warn(f"Nature archive: {c['rejected']} member(s) rejected: {c['rejected_names'][:5]}")
        done.update(import_nature(staging / "nature", out_root))
    return done


def _main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="python -m rsgar.real_data", description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="build data/real from downloaded archives (no network access)")
    p.add_argument("--out", default="data/real")
    p.add_argument("--sir2-zip", help="SIR2.zip from the Dropbox link on https://sir2data.github.io/")
    p.add_argument("--sir2-wild-standard", help="WildSceneDataset folder of the standard test copy (optional)")
    p.add_argument("--real20-dir", help="folder with blended/ and transmission_layer/ of Zhang et al.")
    p.add_argument("--nature-zip", help="dataset archive of the IBCLN repository")
    p.add_argument("--staging", help="extraction folder (default <out>/_archives/extracted)")
    c = sub.add_parser("count", help="print the file counts per subset")
    c.add_argument("--root", default="data/real")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        print(json.dumps(prepare(a.out, a.sir2_zip, a.sir2_wild_standard, a.real20_dir, a.nature_zip, a.staging),
                         indent=1))
    else:
        print(json.dumps(count_files(a.root), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
