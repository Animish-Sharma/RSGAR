"""Balanced replication splits (``rsgar.balanced_synthesis``, ``scripts/generate_replication_data.py``).

* selection rule, determinism, per-source balance, reflection source != transmission source, the redraw rule
  and the confirm-split guard run on tiny generated photos under pytest's temporary directory (32x32 samples);
* the existing ``test`` / ``calib`` / ``test_negatives`` splits on disk are regenerated (first 3 images of each
  recipe) into a temporary folder and compared byte for byte (skipped when ``data/`` is not present);
* the generated ``dev1`` / ``dev2`` splits on disk, if present, are checked for balance, and the first images
  of ``dev1`` are regenerated from the COCO sources and compared byte for byte.

Nothing under ``data/`` is written.
"""

import collections
import hashlib
import importlib.util
import itertools
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from rsgar import balanced_synthesis as B
from rsgar.physics_synthesis import HARD_NEGATIVE_KINDS, ImageBank, SyntheticReflectionDataset, save_sample

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SIZE = 32


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_balanced_test", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _snapshot(d: Path):
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


def _coarse_photo(rng, shape=(48, 64)):
    """A colour photo stand-in: a random coarse pattern, smoothly upsampled (stable dHash)."""
    small = rng.integers(0, 256, (6, 8, 3)).astype(np.float32)
    return np.clip(cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)


def _fake_group(tmp_path, n=5, shape=(48, 64), seed=0, group="dev1"):
    """``n`` fake source photos + their assignment rows."""
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        name = f"{seed:06d}{i:06d}.jpg"
        assert cv2.imwrite(str(img_dir / name), _coarse_photo(rng, shape))
        rows.append({"group": group, "index_in_group": i, "order_rank": i, "file_name": name,
                     "source_id": B.source_id(name), "sha256": B.sha256_file(img_dir / name), "dhash": "0" * 16})
    return img_dir, rows


def _first(stream, k):
    return list(itertools.islice(stream, k))


# ============================================================================================ selection helpers
def test_order_key_hash_and_source_id():
    assert B.order_key("000000123456.jpg") == hashlib.sha256(b"rsgar-coco-v1:000000123456.jpg").hexdigest()
    assert B.source_id("000000123456.jpg") == "coco_000000123456"
    rows = [{"file_name": "a.jpg", "sha256": "11"}, {"file_name": "b.jpg", "sha256": "22"}]
    assert B.source_list_sha256(rows) == hashlib.sha256(b"a.jpg 11\nb.jpg 22\n").hexdigest()
    assert B.source_list_sha256(rows) != B.source_list_sha256(rows[::-1])      # order is part of the list


def test_dhash_and_colour_test():
    rng = np.random.default_rng(1)
    a = _coarse_photo(rng, (320, 400)).astype(np.float32) / 255
    b = _coarse_photo(rng, (320, 400)).astype(np.float32) / 255
    ok, buf = cv2.imencode(".jpg", (a * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 70])
    a_jpg = cv2.resize(cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32) / 255, (300, 240),
                       interpolation=cv2.INTER_AREA)
    assert B.hamming(B.dhash64(a), B.dhash64(a_jpg)) <= 3              # re-encoded, resized copy
    assert B.hamming(B.dhash64(a), B.dhash64(b)) > B.DHASH_MAX_DISTANCE
    assert 0 <= B.dhash64(a) < 2 ** 64
    grey = np.repeat(a.mean(axis=2, keepdims=True), 3, axis=2)
    assert B.mean_channel_difference(grey) == 0.0 and B.mean_channel_difference(a[..., 0]) == 0.0
    assert B.mean_channel_difference(a) > B.GREY_THRESHOLD


def test_select_sources_rule(tmp_path):
    rng = np.random.default_rng(7)
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    base = [_coarse_photo(rng, (330, 420)) for _ in range(8)]
    ref_img = _coarse_photo(rng, (330, 420))
    files = {f"{i:012d}.jpg": im for i, im in enumerate(base)}
    files["000000000100.jpg"] = np.repeat(base[0].mean(axis=2, keepdims=True), 3, axis=2).astype(np.uint8)  # grey
    files["000000000101.jpg"] = cv2.resize(base[1], (400, 300))                                              # small
    files["000000000102.jpg"] = cv2.resize(ref_img, (400, 320))                         # copy of a reference
    files["000000000103.jpg"] = cv2.GaussianBlur(base[2], (0, 0), 1.0)                  # copy of base[2]
    members = []
    for name, im in files.items():
        assert cv2.imwrite(str(img_dir / name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        data = (img_dir / name).read_bytes()
        members.append({"name": name, "size": len(data), "crc32": zlib.crc32(data) & 0xFFFFFFFF})
    refs = [("kodak:fake", B.dhash64(ref_img.astype(np.float32) / 255))]
    order = sorted(files, key=B.order_key)
    groups = (("confirm", 2), ("dev1", 2))
    rows, st = B.select_sources(img_dir, members, refs, groups=groups, scan_all=True)
    assert st["greyscale"] == 1 and st["small"] == 1 and st["dup_reference"] == 1
    # whichever of base[2] / its blurred copy comes first in the order is kept, the other is a duplicate
    assert st["dup_earlier_candidate"] == 1
    dropped = {d["file_name"] for d in st["dropped"]}
    first_of_pair = min(("000000000002.jpg", "000000000103.jpg"), key=order.index)
    assert first_of_pair not in dropped
    kept = [n for n in order if n not in dropped and n not in ("000000000100.jpg", "000000000101.jpg")]
    assert [r["file_name"] for r in rows] == kept[:4]
    assert [r["group"] for r in rows] == ["confirm", "confirm", "dev1", "dev1"]
    assert all(r["sha256"] == B.sha256_file(img_dir / r["file_name"]) for r in rows)
    B.write_assignment(tmp_path / "a.csv", rows)
    back = B.read_assignment(tmp_path / "a.csv")
    assert [r["file_name"] for r in back["confirm"] + back["dev1"]] == kept[:4]
    # a file that does not match its archive member is refused
    members[0]["crc32"] ^= 1
    with pytest.raises(RuntimeError):
        B.select_sources(img_dir, members, refs, groups=groups, scan_all=True)


def test_archive_extraction_is_byte_only_and_path_safe(tmp_path):
    import zipfile
    zpath = tmp_path / "val2017.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("val2017/", b"")
        zf.writestr("val2017/000000000001.jpg", b"\xff\xd8 not really a jpeg")
        zf.writestr("val2017/../../evil.jpg", b"x")
        zf.writestr("/abs/000000000002.jpg", b"x")
        zf.writestr("val2017/000000000003.py", b"print('no')")
        link = zipfile.ZipInfo("val2017/000000000004.jpg")
        link.external_attr = (0o120777 << 16)
        zf.writestr(link, b"/etc/passwd")
    out = tmp_path / "images"
    res = B.extract_coco_archive(zpath, out)
    assert sorted(p.name for p in out.iterdir()) == ["000000000001.jpg"]
    assert (out / "000000000001.jpg").read_bytes() == b"\xff\xd8 not really a jpeg"
    assert res["counts"]["written"] == 1 and res["counts"]["skipped"] == 4
    assert not (tmp_path / "evil.jpg").exists()
    again = B.extract_coco_archive(zpath, out)                                 # identical file: kept
    assert again["counts"]["already_present"] == 1 and again["counts"]["written"] == 0
    (out / "000000000001.jpg").write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        B.extract_coco_archive(zpath, out)


# ================================================================================================ the generator
def test_same_seed_same_images_and_different_seed_differs(tmp_path):
    img_dir, rows = _fake_group(tmp_path, n=4)
    a = _first(B.iter_balanced(rows, img_dir, SIZE, 71, composites=2, negatives=1), 4)
    b = _first(B.iter_balanced(rows, img_dir, SIZE, 71, composites=2, negatives=1), 4)
    c = _first(B.iter_balanced(rows, img_dir, SIZE, 72, composites=2, negatives=1), 4)
    for (na, sa, ma), (nb, sb, mb) in zip(a, b):
        assert na == nb and json.dumps(ma, default=float) == json.dumps(mb, default=float)
        for k in sa:
            assert np.array_equal(sa[k], sb[k]), k
    assert not np.array_equal(a[0][1]["mixture"], c[0][1]["mixture"])
    assert [m["seed"] for _, _, m in a] == [7100000, 7100001, 7100002, 7100003]
    assert [m["seed_id"] for _, _, m in c][:2] == [7200000, 7200001]


def test_per_source_balance_reflection_source_and_layout(tmp_path):
    img_dir, rows = _fake_group(tmp_path, n=6)
    out = tmp_path / "synthetic" / "dev1"
    man = B.generate_balanced_split("dev1", rows, img_dir, out, size=SIZE, composites=3, negatives=2)
    ds = SyntheticReflectionDataset(out)
    assert len(ds) == 6 * 5 == man["n_images"] and man["complete"]
    assert ds.ids == [f"{n:04d}" for n in range(30)]
    per = collections.defaultdict(lambda: {"pos": [], "neg": []})
    kinds = []
    src_ids = {r["source_id"] for r in rows}
    for s in ds:
        m = s["meta"]
        assert s["mixture"].shape == (SIZE, SIZE, 3)
        assert m["source_id"] == m["transmission_source"] in src_ids
        if m["negative"]:
            per[m["source_id"]]["neg"].append(m["negative_index"])
            kinds.append(m["negative_kind"])
            assert m["reflection_source"] is None and m["clean"] and m["composite_index"] is None
            assert m["severity_abs_mean"] == 0.0 and "degradation" in s
        else:
            per[m["source_id"]]["pos"].append(m["composite_index"])
            assert m["reflection_source"] in src_ids and m["reflection_source"] != m["transmission_source"]
            assert not m["clean"] and m["negative_kind"] == "" and m["redraws"] >= 0
            assert m["mask_share"] >= B.MIN_MASK_SHARE and m["mask_share_ok"]
            assert set(m["scenario"]) == {"glass", "lighting", "reflection", "texture"}
    assert set(per) == src_ids
    assert all(sorted(v["pos"]) == [0, 1, 2] and sorted(v["neg"]) == [0, 1] for v in per.values())
    assert kinds == [HARD_NEGATIVE_KINDS[i % 5] for i in range(12)]           # kinds cycled as in test_negatives
    assert man["per_source_counts"] == {"positives": [3], "negatives": [2]}
    assert man["source_list_sha256"] == B.source_list_sha256(rows)
    assert not (out.parent / ".dev1.tmp").exists()
    with pytest.raises(FileExistsError):                                       # never overwritten silently
        B.generate_balanced_split("dev1", rows, img_dir, out, size=SIZE, composites=1, negatives=0)


def test_reflections_are_uniform_over_the_other_sources(tmp_path):
    img_dir, rows = _fake_group(tmp_path, n=3, shape=(40, 40))
    picks = collections.Counter()
    for _, _, m in _first(B.iter_balanced(rows, img_dir, 16, 5, composites=60, negatives=0), 180):
        assert m["reflection_source"] != m["transmission_source"]
        picks[(m["transmission_source"], m["reflection_source"])] += 1
    assert len(picks) == 6 and min(picks.values()) > 15                        # 3 x 2 ordered pairs, ~30 each


def test_redraw_rule_is_bounded_and_recorded(tmp_path, monkeypatch):
    img_dir, rows = _fake_group(tmp_path, n=3)
    monkeypatch.setattr(B, "MIN_MASK_SHARE", 1.01)                             # unreachable: always redrawn
    man = B.generate_balanced_split("dev2", rows, img_dir, tmp_path / "dev2", size=SIZE, composites=1,
                                    negatives=0)
    metas = [s["meta"] for s in SyntheticReflectionDataset(tmp_path / "dev2")]
    assert all(m["redraws"] == B.MAX_REDRAWS and not m["mask_share_ok"] for m in metas)
    assert all(len(m["rejected_mask_shares"]) == B.MAX_REDRAWS for m in metas)
    assert len(man["redraws"]["unresolved"]) == 3 and man["redraws"]["total_redraws"] == 3 * B.MAX_REDRAWS


def test_negative_recipe_is_the_test_negatives_recipe():
    gen = _load_script("generate_benchmark_data")
    full = gen.extended_recipe(gen.TEST_NEGATIVES_SEED, 1.0, negative_cycle=HARD_NEGATIVE_KINDS)
    for k in ("seed", "seed_block"):
        full.pop(k)
    assert full == B.negative_recipe()


# ============================================================================================== confirm guard
def _write_protocol(path: Path, lines):
    path.write_text("\n".join(["# RSGAR protocol v2", "", *lines, ""]), encoding="utf-8")
    return path


def test_confirm_guard(tmp_path):
    script = _load_script("generate_replication_data")
    img_dir, rows = _fake_group(tmp_path / "coco", n=4, group="confirm")
    B.write_assignment(tmp_path / "coco" / "assignment.csv", rows)
    good_hash = B.source_list_sha256(rows)
    out = tmp_path / "synthetic"
    base = ["--coco", str(tmp_path / "coco"), "--out-root", str(out), "--size", str(SIZE), "--composites", "1",
            "--negatives", "1", "--splits", "confirm"]

    def refused(*extra):
        with pytest.raises(SystemExit) as e:
            script.main(base + list(extra))
        assert "REFUSED" in str(e.value)
        assert not (out / "confirm").exists()

    refused()                                                                  # no --protocol
    refused("--protocol", str(tmp_path / "PROTOCOL_V2.md"))                    # file does not exist
    wrong_name = _write_protocol(tmp_path / "protocol.md", ["status: frozen", f"confirm_sources_sha256: {good_hash}"])
    refused("--protocol", str(wrong_name))
    d = tmp_path / "p"
    d.mkdir()
    p = d / "PROTOCOL_V2.md"
    refused("--protocol", str(_write_protocol(p, [f"confirm_sources_sha256: {good_hash}"])))   # not frozen
    refused("--protocol", str(_write_protocol(p, ["status: draft", f"confirm_sources_sha256: {good_hash}"])))
    refused("--protocol", str(_write_protocol(p, ["status: frozen", "confirm_sources_sha256: " + "0" * 64])))
    refused("--protocol", str(_write_protocol(p, ["status: frozen"])))         # no hash line
    refused("--protocol", str(_write_protocol(p, ["status: frozen", f"confirm_sources_sha256: {good_hash}",
                                                  "confirm_sources_sha256: " + "0" * 64])))
    _write_protocol(p, ["status: frozen", f"confirm_sources_sha256: {good_hash}"])
    refused("--protocol", str(p), "--limit", "2")                              # confirm is generated in full
    refused("--protocol", str(p), "--overwrite")
    with pytest.raises(B.ProtocolError):                                       # the module refuses on its own too
        B.generate_balanced_split("confirm", rows, img_dir, out / "confirm", size=SIZE, composites=1, negatives=0)
    # a valid frozen protocol unlocks it (here: fake sources, temporary output)
    assert script.main(base + ["--protocol", str(p)]) == 0
    man = json.loads((out / "confirm" / "manifest.json").read_text())
    assert man["split_seed"] == 73 and man["n_images"] == 8
    assert man["protocol"]["confirm_sources_sha256"] == good_hash
    with pytest.raises(SystemExit):                                            # generated once
        script.main(base + ["--protocol", str(p)])


# ================================================================== existing splits are regenerated byte for byte
def _compare_first(stream, disk: Path, tmp: Path, k: int = 3):
    for n, s, meta in itertools.islice(stream, k):
        save_sample(tmp, f"{n:04d}", s, meta)
        assert _snapshot(tmp / f"{n:04d}") == _snapshot(disk / f"{n:04d}"), f"{disk.name}/{n:04d} differs"


needs_data = pytest.mark.skipif(not ((DATA / "synthetic" / "test" / "0002").is_dir()
                                     and (DATA / "external" / "kodak" / "kodim24.png").is_file()
                                     and (DATA / "manifest.json").is_file()),
                                reason="the generated benchmark (data/) is not present")


@needs_data
def test_existing_test_calib_and_negative_splits_regenerate_byte_identically(tmp_path):
    gen = _load_script("generate_benchmark_data")
    kodak = DATA / "external" / "kodak"
    test_bank = ImageBank(kodak, "test", seed=2)
    _compare_first(gen.iter_samples(test_bank, 256, 22, 0.0), DATA / "synthetic" / "test", tmp_path / "test")

    manifest = json.loads((DATA / "manifest.json").read_text())
    syn = manifest.get("synthesis", {})
    if "test_negatives" in syn and (DATA / "synthetic" / "test_negatives" / "0002").is_dir():
        rec = gen.extended_recipe(gen.TEST_NEGATIVES_SEED, 1.0, negative_cycle=HARD_NEGATIVE_KINDS)
        assert {**rec, "bank": "test"} == syn["test_negatives"]
        _compare_first(gen.iter_samples(test_bank, 256, gen.TEST_NEGATIVES_SEED, ext=rec),
                       DATA / "synthetic" / "test_negatives", tmp_path / "test_negatives")

    cal = syn.get("calib")
    if cal is None:                                                            # legacy calibration recipe
        bank = ImageBank(kodak, "calib", seed=1)
        stream = gen.iter_samples(bank, 256, 11, 0.1)
    else:
        ext_dirs = [Path(d) for d in cal["external_sources"]]
        if not all(d.is_dir() for d in ext_dirs):
            pytest.skip("the external calibration sources are not present")
        bank = ImageBank(kodak, "calib", seed=1, external_dirs=ext_dirs)
        assert len(bank.photos) == cal["builtin_photos"] and len(bank.external) == cal["external_photos"]
        rec = gen.extended_recipe(cal["seed"], cal["negative_share_range"], cal["sharp_share"],
                                  cal["independent_white_points"], cal["transmission_blur_prob"],
                                  pin=cal["pin"], exclude=cal["exclude"], negative_cycle=cal["negative_cycle"])
        assert rec["negative_share"] == cal["negative_share"]
        stream = gen.iter_samples(bank, 256, cal["seed"], ext=rec)
    _compare_first(stream, DATA / "synthetic" / "calib", tmp_path / "calib")


# ======================================================================================== generated dev splits
DEV_ASSIGNMENT = DATA / "external" / "coco_val2017" / "assignment.csv"


@pytest.mark.skipif(not (DEV_ASSIGNMENT.is_file() and (DATA / "synthetic" / "dev1" / "manifest.json").is_file()),
                    reason="the replication dev splits are not generated")
@pytest.mark.parametrize("split", ["dev1", "dev2"])
def test_generated_dev_split_is_balanced(split, tmp_path):
    groups = B.read_assignment(DEV_ASSIGNMENT)
    d = DATA / "synthetic" / split
    if not (d / "manifest.json").is_file():
        pytest.skip(f"{split} is not generated")
    man = json.loads((d / "manifest.json").read_text())
    metas = [json.loads(p.read_text()) for p in sorted(d.glob("*/meta.json"))]
    m_pos, m_neg = man["composites_per_source"], man["negatives_per_source"]
    assert len(metas) == man["n_images"] == len(groups[split]) * (m_pos + m_neg)
    assert man["source_list_sha256"] == B.source_list_sha256(groups[split])
    per = collections.Counter((m["source_id"], m["negative"]) for m in metas)
    for r in groups[split]:
        assert per[(r["source_id"], False)] == m_pos and per[(r["source_id"], True)] == m_neg
    assert all(m["reflection_source"] != m["transmission_source"] for m in metas if not m["negative"])
    kinds = collections.Counter(m["negative_kind"] for m in metas if m["negative"])
    assert set(kinds) == set(HARD_NEGATIVE_KINDS) and max(kinds.values()) - min(kinds.values()) <= 1
    if split == "dev1":                                     # the stream on disk is reproduced by the generator
        img_dir = DEV_ASSIGNMENT.parent / "images"
        if not all((img_dir / r["file_name"]).is_file() for r in groups[split][:2]):
            pytest.skip("COCO source photos are not present")
        stream = B.iter_balanced(groups[split], img_dir, man["size"], man["split_seed"], m_pos, m_neg, split)
        _compare_first(stream, d, tmp_path / split, k=m_pos + m_neg + 1)
