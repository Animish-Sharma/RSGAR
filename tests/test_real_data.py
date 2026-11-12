"""Real-photo loader (rsgar.real_data) and scripts/run_real_eval.py, on tiny folders made in a temp directory."""

import csv
import importlib.util
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from rsgar import real_data as RD
from rsgar.evaluation import metrics as M
from rsgar.severity.fusion import DEFAULT_CALIBRATION

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("run_real_eval", SCRIPTS / "run_real_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_real_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write(path: Path, img: np.ndarray, bits: int = 8) -> None:
    """Float RGB / grey ``[0,1]`` -> PNG or JPEG file (by extension)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    scale, dtype = (255, np.uint8) if bits == 8 else (65535, np.uint16)
    arr = np.round(np.clip(img, 0, 1) * scale).astype(dtype)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA if arr.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(str(path), arr)


def _img(h=24, w=32, seed=0, c=3):
    rng = np.random.default_rng(seed)
    shape = (h, w, c) if c else (h, w)
    return np.round(rng.random(shape) * 255).astype(np.float32) / 255.0


def _pair(root: Path, subset: str, name: str, h=24, w=32, seed=0, reflection=True, ext=".png"):
    t, r = _img(h, w, seed), 0.3 * _img(h, w, seed + 1000)
    m = np.clip(0.8 * t + r, 0, 1)
    _write(root / subset / "mixture" / f"{name}{ext}", m)
    _write(root / subset / "transmission" / f"{name}{ext}", t)
    if reflection:
        _write(root / subset / "reflection" / f"{name}{ext}", r)
    return m, t, r


@pytest.fixture()
def tree(tmp_path):
    """sir2/{objects,postcard,wild}, real20, nature, a captured subset and things the loader must ignore."""
    root = tmp_path / "real"
    for k, name in enumerate(("01__focus_f11", "01__thick_3mm", "02__focus_f11")):
        _pair(root, "sir2/objects", name, seed=k)
    for k, name in enumerate(("ab__focus_f11", "ba__focus_f11")):
        _pair(root, "sir2/postcard", name, seed=10 + k)
    for k, name in enumerate(("001", "046s")):
        _pair(root, "sir2/wild", name, seed=20 + k)
    for k, name in enumerate(("003", "010", "2")):
        _pair(root, "real20", name, h=40, w=60, seed=30 + k, reflection=False)
    _pair(root, "nature", "1-2_31", seed=40, reflection=False)
    for k, name in enumerate(("scene1__a", "scene1__b", "scene10__a", "scene2__a")):
        _pair(root, "captured", name, seed=50 + k, reflection=(k != 1))
    # ignored: hidden / underscore folders, non-image files, a mixture without transmission
    _pair(root, "_archives", "x", seed=60)
    _pair(root, ".cache", "x", seed=61)
    (root / "SOURCES.md").write_text("notes")
    (root / "sir2" / "index.csv").write_text("subset,name\n")
    (root / "captured" / "mixture" / "notes.txt").write_text("not an image")
    _write(root / "captured" / "mixture" / "orphan.png", _img(seed=70))
    (root / "empty_folder").mkdir()
    return root


# ------------------------------------------------------------------ layout parsing
def test_discover_subsets_and_order(tree):
    found = RD.discover(tree)
    assert [f[0] for f in found] == ["sir2_objects", "sir2_postcard", "sir2_wild", "real20", "nature", "captured"]
    assert [(f[1], f[2]) for f in found][:3] == [("sir2", "objects"), ("sir2", "postcard"), ("sir2", "wild")]
    assert found[3][1:3] == ("real20", "") and found[5][3] == tree / "captured"


def test_list_pairs_layout_fields_and_ignored_entries(tree):
    pairs = RD.list_pairs(tree)
    assert len(pairs) == 3 + 2 + 2 + 3 + 1 + 4
    assert all(not p.subset.startswith(("_", ".")) for p in pairs)
    assert "orphan" not in [p.name for p in pairs] and "notes" not in [p.name for p in pairs]
    e = pairs[0]
    assert (e.subset, e.dataset, e.collection, e.name, e.scene) == ("sir2_objects", "sir2", "objects",
                                                                   "01__focus_f11", "01")
    assert Path(e.mixture_path) == tree / "sir2/objects/mixture/01__focus_f11.png"
    assert Path(e.transmission_path).parent.name == "transmission"
    assert Path(e.reflection_path).parent.name == "reflection"
    wild = [p for p in pairs if p.subset == "sir2_wild"]
    assert [p.scene for p in wild] == ["001", "046s"] and all(p.collection == "wild" for p in wild)


def test_ordering_is_natural_and_deterministic(tree):
    names = lambda s: [p.name for p in RD.list_pairs(tree, [s])]
    assert names("real20") == ["2", "003", "010"]                       # numbers, not strings
    assert names("captured") == ["scene1__a", "scene1__b", "scene2__a", "scene10__a"]
    assert RD.list_pairs(tree) == RD.list_pairs(tree)
    assert sorted(["10", "9", "a2", "a10", "A1"], key=RD.natural_key) == ["9", "10", "A1", "a2", "a10"]


def test_scene_of():
    assert RD.scene_of("ab__focus_f11") == "ab"
    assert RD.scene_of("a__b__c") == "a"
    assert RD.scene_of("106") == "106" and RD.scene_of("1-2_31") == "1-2_31"


def test_subset_selection(tree):
    assert {p.subset for p in RD.list_pairs(tree, ["sir2"])} == {"sir2_objects", "sir2_postcard", "sir2_wild"}
    assert {p.subset for p in RD.list_pairs(tree, ["sir2_wild", "nature"])} == {"sir2_wild", "nature"}
    assert {p.subset for p in RD.list_pairs(tree, ["SIR2/Wild"])} == {"sir2_wild"}
    assert [p.subset for p in RD.list_pairs(tree, ["nature", "sir2_wild"])][0] == "sir2_wild"   # loader order
    with pytest.raises(ValueError, match="unknown subset"):
        RD.list_pairs(tree, ["sir3"])


def test_limits_are_per_reporting_subset(tree):
    pairs = RD.list_pairs(tree, max_images=2)
    count = {}
    for p in pairs:
        count[p.subset] = count.get(p.subset, 0) + 1
    assert count == {"sir2_objects": 2, "sir2_postcard": 2, "sir2_wild": 2, "real20": 2, "nature": 1, "captured": 2}
    assert [p.name for p in pairs if p.subset == "real20"] == ["2", "003"]          # the first ones in order
    assert len(RD.list_pairs(tree, max_images=0)) == len(RD.list_pairs(tree)) == len(RD.list_pairs(tree, max_images=None))
    assert len(list(RD.iter_real(tree, max_images=1))) == 6


def test_layers_matched_by_stem_across_extensions(tmp_path):
    root = tmp_path / "real"
    t = _img(seed=1)
    _write(root / "cap" / "mixture" / "a.jpg", t)
    _write(root / "cap" / "transmission" / "a.png", t)
    _write(root / "cap" / "reflection" / "a.PNG", t)
    (e,) = RD.list_pairs(root)
    assert e.mixture_path.endswith("a.jpg") and e.transmission_path.endswith("a.png") and e.reflection_path.endswith("a.PNG")
    rec = RD.load_pair(e)
    assert np.allclose(rec.transmission, t, atol=1e-6) and rec.reflection is not None


def test_count_files(tree):
    c = RD.count_files(tree)
    assert c["sir2_objects"] == {"mixture": 3, "transmission": 3, "reflection": 3, "pairs": 3, "triplets": 3}
    assert c["real20"] == {"mixture": 3, "transmission": 3, "reflection": 0, "pairs": 3, "triplets": 0}
    assert c["captured"] == {"mixture": 5, "transmission": 4, "reflection": 3, "pairs": 4, "triplets": 3}
    assert RD.discover(tree / "does_not_exist") == [] and RD.list_pairs(tree / "does_not_exist") == []


# ------------------------------------------------------------------ records
def test_record_content_and_types(tmp_path):
    root = tmp_path / "real"
    m, t, r = _pair(root, "cap", "s__1", h=20, w=28, seed=3)
    (rec,) = list(RD.iter_real(root))
    for a, ref in ((rec.mixture, m), (rec.transmission, t), (rec.reflection, r)):
        assert a.dtype == np.float32 and a.shape == (20, 28, 3) and 0.0 <= a.min() and a.max() <= 1.0
        assert np.abs(a - ref).max() <= 0.5 / 255 + 1e-6                 # 8-bit round trip, RGB order kept
    assert (rec.name, rec.subset, rec.dataset, rec.collection, rec.scene) == ("s__1", "cap", "cap", "", "s")
    assert rec.native_shape == (20, 28) and rec.scale == 1.0 and not rec.reflection_dropped
    mix, tra, ref, name, subset = rec.astuple()
    assert mix is rec.mixture and tra is rec.transmission and ref is rec.reflection and (name, subset) == ("s__1", "cap")


def test_missing_reflection_layer_is_none(tree):
    recs = {(r.subset, r.name): r for r in RD.iter_real(tree)}
    assert all(r.reflection is None for (s, _), r in recs.items() if s in ("real20", "nature"))
    assert all(r.reflection is not None for (s, _), r in recs.items() if s.startswith("sir2"))
    assert recs[("captured", "scene1__a")].reflection is not None
    assert recs[("captured", "scene1__b")].reflection is None           # incomplete reflection folder
    assert not recs[("captured", "scene1__b")].reflection_dropped


def test_reflection_of_other_size_is_dropped(tmp_path):
    root = tmp_path / "real"
    _pair(root, "cap", "a", h=24, w=32)
    _write(root / "cap" / "reflection" / "a.png", _img(12, 16))
    (rec,) = list(RD.iter_real(root))
    assert rec.reflection is None and rec.reflection_dropped


def test_size_mismatch_is_skipped_or_raised(tmp_path):
    root = tmp_path / "real"
    _pair(root, "cap", "good", h=24, w=32)
    _write(root / "cap" / "mixture" / "bad.png", _img(24, 32))
    _write(root / "cap" / "transmission" / "bad.png", _img(24, 30))
    assert [e.name for e in RD.list_pairs(root)] == ["bad", "good"]      # listed: the size is only known on load
    with pytest.warns(UserWarning, match="skipped"):
        recs = list(RD.iter_real(root))
    assert [r.name for r in recs] == ["good"]
    with pytest.raises(RD.SizeMismatch):
        list(RD.iter_real(root, on_mismatch="raise"))
    with pytest.raises(ValueError):
        list(RD.iter_real(root, on_mismatch="crop"))


def test_read_rgb_grey_16bit_and_alpha(tmp_path):
    g = _img(10, 12, seed=5, c=0)
    _write(tmp_path / "g.png", g)
    out = RD.read_rgb(tmp_path / "g.png")
    assert out.shape == (10, 12, 3) and np.allclose(out[..., 0], out[..., 2]) and np.abs(out[..., 0] - g).max() < 0.5 / 255 + 1e-6
    c16 = _img(10, 12, seed=6)
    _write(tmp_path / "c16.png", c16, bits=16)
    out = RD.read_rgb(tmp_path / "c16.png")
    assert out.dtype == np.float32 and np.abs(out - c16).max() < 1e-4
    rgba = np.concatenate([_img(10, 12, seed=7), np.full((10, 12, 1), 0.5, np.float32)], axis=2)
    _write(tmp_path / "a.png", rgba)
    out = RD.read_rgb(tmp_path / "a.png")
    assert out.shape == (10, 12, 3) and np.abs(out - rgba[..., :3]).max() < 0.5 / 255 + 1e-6
    with pytest.raises(FileNotFoundError):
        RD.read_rgb(tmp_path / "nope.png")


# ------------------------------------------------------------------ max_side
@pytest.mark.parametrize("hw,max_side,expected", [
    ((400, 540), 512, (379, 512)), ((540, 400), 512, (512, 379)), ((400, 600), 512, (341, 512)),
    ((1935, 2942), 512, (337, 512)), ((400, 540), 540, (400, 540)), ((400, 540), 1024, (400, 540)),
    ((400, 540), None, (400, 540)), ((400, 540), 0, (400, 540)), ((3, 1000), 100, (1, 100)),
])
def test_scaled_size(hw, max_side, expected):
    assert RD.scaled_size(*hw, max_side) == expected


def test_max_side_scales_all_layers_identically_with_area_interpolation(tmp_path):
    root = tmp_path / "real"
    m, t, r = _pair(root, "cap", "a", h=60, w=90, seed=8)
    (e,) = RD.list_pairs(root)
    native = RD.load_pair(e)
    rec = RD.load_pair(e, max_side=30)
    assert rec.mixture.shape == rec.transmission.shape == rec.reflection.shape == (20, 30, 3)
    assert rec.native_shape == (60, 90) and rec.scale == pytest.approx(1 / 3)
    for a, full in ((rec.mixture, native.mixture), (rec.transmission, native.transmission),
                    (rec.reflection, native.reflection)):
        assert a.dtype == np.float32 and 0.0 <= a.min() and a.max() <= 1.0
        assert np.allclose(a, cv2.resize(full, (30, 20), interpolation=cv2.INTER_AREA), atol=1e-6)
        # an integer factor of 3 with area interpolation is the 3x3 block mean
        assert np.allclose(a, full.reshape(20, 3, 30, 3, 3).mean(axis=(1, 3)), atol=1e-5)
    # the downscaled mixture is still the mixture of the downscaled layers (same resize for every layer)
    up = RD.load_pair(e, max_side=500)                                   # never upscaled
    assert up.mixture.shape == (60, 90, 3) and up.scale == 1.0 and np.array_equal(up.mixture, native.mixture)
    assert [x.mixture.shape for x in RD.iter_real(root, max_side=45)] == [(30, 45, 3)]


def test_max_side_portrait_keeps_aspect(tmp_path):
    root = tmp_path / "real"
    _pair(root, "cap", "p", h=90, w=60, reflection=False)
    (rec,) = list(RD.iter_real(root, max_side=30))
    assert rec.mixture.shape == (30, 20, 3) and rec.transmission.shape == (30, 20, 3) and rec.reflection is None


# ------------------------------------------------------------------ importer (archives are untrusted)
def _png_bytes(seed=0, h=4, w=5):
    ok, buf = cv2.imencode(".png", np.round(_img(h, w, seed) * 255).astype(np.uint8))
    assert ok
    return buf.tobytes()


def test_safe_member_names():
    good = ["a.png", "d/e/f.jpg", "Postcard Dataset/Focus/ab/11/ab-5-m-11.png"]
    bad = ["/etc/passwd", "../x.png", "a/../../x.png", "a\\..\\x.png", "C:/x.png", "", "a\x00.png"]
    assert all(RD.is_safe_member(n) for n in good) and not any(RD.is_safe_member(n) for n in bad)


def test_safe_extract_images_rejects_traversal_and_handles_nested_zip(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("1/m.png", _png_bytes(1))
        z.writestr("../../escape.png", _png_bytes(2))
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("ok/a.png", _png_bytes(3))
        z.writestr("ok/readme.txt", "text")
        z.writestr("ok/run.py", "raise SystemExit('never executed')")
        z.writestr("../evil.png", _png_bytes(4))
        z.writestr("/abs.png", _png_bytes(5))
        z.writestr("Wild scene.zip", inner.getvalue())
        link = zipfile.ZipInfo("ok/link.png")
        link.external_attr = (0o120777 << 16)                            # a symbolic link entry
        z.writestr(link, "/etc/passwd")
    out = tmp_path / "x" / "out"
    c = RD.safe_extract_images(outer, out)
    assert c["written"] == 2 and c["skipped"] == 2 and c["rejected"] == 4
    assert sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()) == ["Wild_scene/1/m.png", "ok/a.png"]
    assert not (tmp_path / "evil.png").exists() and not (tmp_path / "x" / "evil.png").exists()
    assert not list(tmp_path.rglob("escape.png")) and not list(tmp_path.rglob("*.py"))


def test_import_real20_and_nature(tmp_path):
    src = tmp_path / "drive"
    for i in list(RD.REAL20_TEST_INDICES) + [1, 2]:                      # two training pairs must be left out
        for d in ("blended", "transmission_layer"):
            _write(src / d / f"{i}.jpg", _img(8, 10, seed=i))
    out = tmp_path / "real"
    assert RD.import_real20(src, out) == {"real20": 20}
    names = [e.name for e in RD.list_pairs(out, ["real20"])]
    assert names == [f"{i:03d}" for i in sorted(RD.REAL20_TEST_INDICES)] and len(RD.REAL20_TEST_INDICES) == 20
    assert (out / "real20" / "index.csv").is_file()

    ib = tmp_path / "ibcln"
    for k, (name, ext) in enumerate((("1_2", ".jpg"), ("3_49", ".png"))):
        _write(ib / "testB" / f"{name}{ext}", _img(8, 10, seed=100 + k))             # mixture
        _write(ib / "testA1" / f"{name}.jpg", _img(8, 10, seed=200 + k))             # transmission
    _write(ib / "natural_I" / "train.jpg", _img(8, 10))
    assert RD.import_nature(ib, out) == {"nature": 2}
    (a, b) = RD.list_pairs(out, ["nature"])
    assert (a.name, b.name) == ("1_2", "3_49") and b.mixture_path.endswith(".png") and b.transmission_path.endswith(".jpg")
    rows = list(csv.DictReader(open(out / "nature" / "index.csv")))
    assert len(rows) == 4 and rows[0]["origin"] == "ibcln:testB/1_2.jpg" and len(rows[0]["sha256"]) == 64


def test_import_sir2_layout_names_and_wild_subset(tmp_path):
    ex = tmp_path / "ex"
    for scene in ("1", "12"):
        for kind, vals in (("Focus", ("11", "32")), ("Thick", ("3", "10"))):
            for v in vals:
                for c in "mgr":
                    _write(ex / "SolidObjectDataset" / "SolidObjectDataset" / scene / kind / v / f"{c}.jpg", _img(8, 10))
    for kind, v, stem in (("Focus", "11", "ab-5-{}-11"), ("Thick", "10", "ab-10-{}-3"), ("Thick", "3", "ab-3-{}-32rs1")):
        for c in "mgr":
            _write(ex / "Postcard_Dataset" / "Postcard Dataset" / kind / "ab" / v / (stem.format(c) + ".png"), _img(8, 10))
    assert len(RD.SIR2_WILD_TEST) == 55 and len(set(RD.SIR2_WILD_TEST)) == 55
    assert set(RD.SIR2_WILD_RECROPPED) <= set(RD.SIR2_WILD_TEST)
    for folder in list(RD.SIR2_WILD_TEST) + ["5", "22s"]:                # two scenes outside the test set
        for k, c in enumerate("mgr"):
            _write(ex / "Wildscene" / folder / f"{c}.jpg", _img(8, 10, seed=k))
    std = tmp_path / "std"
    marker = np.zeros((8, 10, 3), np.float32)
    for d in ("blended", "transmission_layer", "reflection_layer"):
        for n in RD.SIR2_WILD_RECROPPED.values():
            _write(std / d / f"{n}.jpg", marker)
    out = tmp_path / "real"
    assert RD.import_sir2(ex, out, std) == {"sir2_objects": 8, "sir2_postcard": 3, "sir2_wild": 55}
    objs = [e.name for e in RD.list_pairs(out, ["sir2_objects"])]
    assert objs[:4] == ["01__focus_f11", "01__focus_f32", "01__thick_3mm", "01__thick_10mm"] and objs[4].startswith("12__")
    assert [e.name for e in RD.list_pairs(out, ["sir2_postcard"])] == ["ab__focus_f11", "ab__thick_3mm", "ab__thick_10mm"]
    wild = RD.list_pairs(out, ["sir2_wild"])
    assert [e.name for e in wild][:3] == ["001", "002", "003"] and "046s" in [e.name for e in wild]
    assert "005" not in [e.name for e in wild] and "022s" not in [e.name for e in wild]
    recs = {r.name: r for r in RD.iter_real(out, ["sir2_wild"])}
    assert float(recs["106"].mixture.max()) < 0.05 and float(recs["105"].mixture.max()) > 0.5   # 106: standard copy
    assert all(r.reflection is not None for r in recs.values())
    origins = {(r["name"], r["layer"]): r["origin"] for r in csv.DictReader(open(out / "sir2" / "index.csv"))
               if r["subset"] == "sir2_wild"}
    assert origins[("106", "mixture")] == "sirs.zip:sirs/test/SIR2/WildSceneDataset/blended/005.jpg"
    assert origins[("001", "transmission")] == "SIR2.zip:Wildscene/1/g.jpg"


# ------------------------------------------------------------------ run_real_eval.py: aggregation
def _row(subset, image, method, dataset=None, **kw):
    base = {"subset": subset, "dataset": dataset or subset, "collection": "", "image": image, "scene": image,
            "method": method, "PSNR": 20.0, "SSIM": 0.8, "PSNR_masked": 18.0, "SSIM_masked": 0.7, "SI": 0.9,
            "NCC": 0.95, "LMSE": 0.01, "PSNR_outside": 30.0, "SSIM_outside": 0.9, "mask_pixels": 100,
            "mask_fraction": 0.5, "runtime_s": 1.0}
    base.update(kw)
    return base


def test_aggregate_rows_means_counts_and_nan(ev):
    nan = float("nan")
    rows = [_row("a", "1", "Input", PSNR=20.0, PSNR_masked=10.0, SSIM_masked=0.5),
            _row("a", "2", "Input", PSNR=30.0, PSNR_masked=nan, SSIM_masked=nan, mask_pixels=0, mask_fraction=0.0),
            _row("a", "3", "Input", PSNR=40.0, PSNR_masked=20.0, SSIM_masked=0.7),
            _row("a", "1", "RSGAR", PSNR=21.0, LMSE=nan), _row("a", "2", "RSGAR", PSNR=31.0, LMSE=nan),
            _row("a", "3", "RSGAR", PSNR=41.0, LMSE=nan, runtime_s=4.0)]
    agg = ev.aggregate_rows(rows)
    assert list(agg) == ["Input", "RSGAR"]
    i = agg["Input"]
    assert i["n"] == 3 and i["PSNR"] == pytest.approx(30.0)
    assert i["PSNR_masked"] == pytest.approx(15.0) and i["SSIM_masked"] == pytest.approx(0.6)   # nanmean
    assert i["n_nan"]["PSNR_masked"] == 1 and i["n_nan"]["SSIM_masked"] == 1 and i["n_nan"]["PSNR"] == 0
    r = agg["RSGAR"]
    assert r["LMSE"] is None and r["n_nan"]["LMSE"] == 3 and r["runtime_s"] == pytest.approx(2.0)
    assert set(ev.METRICS) <= set(i) and len(ev.METRICS) == 7
    assert list(ev.aggregate_rows(rows, methods=["RSGAR", "Yang 2019"])) == ["RSGAR"]


def test_aggregate_subsets_and_pooled_lines(ev):
    rows = []
    for subset, n, val in (("sir2_objects", 1, 10.0), ("sir2_wild", 3, 30.0), ("real20", 2, 50.0)):
        for k in range(n):
            for m in ("Input", "RSGAR"):
                rows.append(_row(subset, str(k), m, dataset=subset.split("_")[0], PSNR=val + (m == "RSGAR"),
                                 mask_pixels=0 if (subset == "real20" and k == 0) else 5))
    agg = ev.aggregate(rows)
    assert list(agg["subsets"]) == ["sir2_objects", "sir2_wild", "real20"]
    assert agg["subsets"]["sir2_wild"]["n_images"] == 3 and agg["subsets"]["sir2_wild"]["methods"]["RSGAR"]["PSNR"] == 31.0
    assert agg["subsets"]["real20"]["n_with_mask"] == 1
    assert list(agg["pooled"]) == ["sir2", "all"]                        # real20 alone is not pooled again
    s = agg["pooled"]["sir2"]
    assert s["n_images"] == 4 and s["subsets"] == ["sir2_objects", "sir2_wild"]
    assert s["methods"]["Input"]["PSNR"] == pytest.approx((10 + 3 * 30) / 4)          # image-weighted
    a = agg["pooled"]["all"]
    assert a["n_images"] == 6 and a["methods"]["Input"]["PSNR"] == pytest.approx((10 + 90 + 100) / 6)
    assert a["methods"]["Input"]["n"] == 6 and a["n_with_mask"] == 5
    assert ev.aggregate([]) == {"subsets": {}, "pooled": {}}


def test_score_matches_metric_functions(ev):
    rng = np.random.default_rng(0)
    t = rng.random((40, 48, 3)).astype(np.float32)
    mix = t.copy()
    mix[:20] = np.clip(t[:20] + 0.2, 0, 1)                               # reflection in the upper half only
    out = np.clip(mix - 0.05, 0, 1)
    s = ev.score(out, t, mix)
    assert set(s) == set(ev.METRICS) | set(ev.EXTRA_METRICS)
    assert s["PSNR"] == pytest.approx(M.psnr(out, t)) and s["SSIM"] == pytest.approx(M.ssim(out, t))
    assert s["PSNR_masked"] == pytest.approx(M.masked_psnr(out, t, mix))
    assert s["SSIM_masked"] == pytest.approx(M.masked_ssim(out, t, mix))
    assert s["SI"] == pytest.approx(M.structure_index(out, t)) and s["NCC"] == pytest.approx(M.ncc(out, t))
    assert s["LMSE"] == pytest.approx(M.lmse(out, t))
    mask = M.reflection_mask(mix, t)
    assert s["PSNR_outside"] == pytest.approx(M.psnr(out, t, ~mask))
    assert s["SSIM_outside"] == pytest.approx(M.ssim(out, t, ~mask))
    clean = ev.score(t, t, t)                                            # empty mask
    assert math.isnan(clean["PSNR_masked"]) and math.isnan(clean["SSIM_masked"]) and clean["SSIM"] == pytest.approx(1.0)


def test_cli_defaults_and_limits(ev):
    assert ev.clamp_workers(64) == 4 and ev.clamp_workers(0) == 1 and ev.clamp_workers(3) == 3
    assert ev.RECOMMENDATION["max_side_default"] == ev.DEFAULT_MAX_SIDE
    assert ev.RESOLUTION_CHECK_IMAGES == 3 and len(ev.METHODS) == 5
    assert ev._clean_json({"a": float("nan"), "b": [1.0, float("inf")], "c": np.float32(2.0)}) == {"a": None, "b": [1.0, None], "c": 2.0}


def test_memory_estimate_and_warning(ev, tmp_path, monkeypatch):
    est = ev.estimate_peak_memory_gb
    assert est([1.0], 1) == pytest.approx(ev.WORKER_BASE_GB + ev.WORKER_GB_PER_MEGAPIXEL)
    assert est([0.2, 8.0, 5.0, 1.0], 2) == pytest.approx(2 * ev.WORKER_BASE_GB + ev.WORKER_GB_PER_MEGAPIXEL * 13.0)
    assert est([0.2], 4) == pytest.approx(ev.WORKER_BASE_GB + ev.WORKER_GB_PER_MEGAPIXEL * 0.2)
    root = tmp_path / "real"
    _pair(root, "cap", "a", h=80, w=160, reflection=False)
    entries = RD.list_pairs(root)
    assert ev._approx_megapixels(entries[0].mixture_path, 0) == pytest.approx(80 * 160 / 1e6, rel=0.1)
    assert ev._approx_megapixels(entries[0].mixture_path, 80) == pytest.approx(40 * 80 / 1e6, rel=0.1)
    monkeypatch.setattr(ev, "_available_memory_gb", lambda: 8.0)
    assert ev.memory_warning(entries, 0, 4) is None                      # tiny photographs fit
    monkeypatch.setattr(ev, "_approx_megapixels", lambda path, max_side: 8.0)
    assert "WARNING" in ev.memory_warning(entries, 0, 1) and "8.0 MP" in ev.memory_warning(entries, 0, 1)
    assert ev.memory_warning(entries, 512, 4) is None                    # capped runs are not scanned
    monkeypatch.setattr(ev, "_available_memory_gb", lambda: None)
    assert ev.memory_warning(entries, 0, 4) is None


# ------------------------------------------------------------------ run_real_eval.py: end to end
@pytest.fixture(scope="module")
def tiny_run(ev, scenes, tmp_path_factory):
    """Two subsets of 96x128 photographs: a nested one with reflections and a flat one with a clean pair and a
    size-mismatched pair; all five methods, in process."""
    tmp = tmp_path_factory.mktemp("real_eval")
    root, out = tmp / "real", tmp / "out"
    t = cv2.resize(scenes["coffee"], (128, 96), interpolation=cv2.INTER_AREA)
    r = cv2.GaussianBlur(cv2.resize(scenes["astronaut"], (128, 96), interpolation=cv2.INTER_AREA), (0, 0), 2.0)
    for k, a in enumerate((0.25, 0.45)):
        _write(root / "sir2/wild/mixture" / f"00{k}.png", np.clip(t + a * r, 0, 1))
        _write(root / "sir2/wild/transmission" / f"00{k}.png", t)
        _write(root / "sir2/wild/reflection" / f"00{k}.png", a * r)
    _write(root / "captured/mixture/a__1.png", np.clip(0.9 * t + 0.3 * r, 0, 1))
    _write(root / "captured/transmission/a__1.png", t)
    _write(root / "captured/mixture/clean.png", t)
    _write(root / "captured/transmission/clean.png", t)
    _write(root / "captured/mixture/odd.png", t)
    _write(root / "captured/transmission/odd.png", t[:, :100])
    cfg = tmp / "config.yaml"
    cfg.write_text("restoration:\n  severity_floor: 0.4\n  track_mix: 0.0\n")
    summary = ev.run(config=cfg, data=root, out=out, workers=1, max_side=0, calibration=DEFAULT_CALIBRATION, quiet=True)
    return ev, root, out, cfg, summary


def test_run_writes_csvs_and_summary(tiny_run):
    ev, root, out, cfg, summary = tiny_run
    assert sorted(p.name for p in out.iterdir()) == ["captured.csv", "sir2_wild.csv", "summary.json", "summary.md"]
    rows = list(csv.DictReader(open(out / "sir2_wild.csv")))
    assert len(rows) == 2 * 5 and [r["method"] for r in rows[:5]] == list(ev.METHODS)
    assert set(ev.METRICS) | {"subset", "image", "scene", "method", "H", "W", "mask_fraction", "runtime_s"} <= set(rows[0])
    assert {r["image"] for r in rows} == {"000", "001"} and all(r["collection"] == "wild" and r["has_reflection"] == "1" for r in rows)
    assert all((r["H"], r["W"]) == ("96", "128") for r in rows)
    for r in rows:
        assert all(math.isfinite(float(r[k])) for k in ev.METRICS)
    inp = [r for r in rows if r["method"] == "Input"]
    assert float(inp[1]["PSNR"]) < float(inp[0]["PSNR"])                 # the stronger reflection scores lower
    cap = list(csv.DictReader(open(out / "captured.csv")))
    assert {r["image"] for r in cap} == {"a__1", "clean"}                # 'odd' was skipped
    clean_in = next(r for r in cap if r["image"] == "clean" and r["method"] == "Input")
    assert clean_in["PSNR_masked"] in ("nan", "") and int(clean_in["mask_pixels"]) == 0


def test_summary_json_content(tiny_run):
    ev, root, out, cfg, summary = tiny_run
    s = json.loads((out / "summary.json").read_text())                   # strict JSON: no NaN tokens
    assert "NaN" not in (out / "summary.json").read_text()
    assert s["status"] == "complete" and s["max_side"] == 0 and s["resolution"] == "native"
    assert s["methods"] == list(ev.METHODS) and s["metrics"] == list(ev.METRICS)
    assert len(s["config"]["sha256"]) == 64 and s["config"]["path"].endswith("config.yaml")
    assert len(s["calibration"]["sha256"]) == 64 and len(s["calibration"]["model_files"]) >= 1
    assert all(v and len(v) == 64 for v in s["calibration"]["model_files"].values())
    assert s["config_resolved"]["restoration"]["severity_floor"] == 0.4
    assert list(s["subsets"]) == ["sir2_wild", "captured"]
    w, c = s["subsets"]["sir2_wild"], s["subsets"]["captured"]
    assert w["n_images"] == 2 and w["n_listed"] == 2 and w["n_skipped_size_mismatch"] == 0 and w["n_empty_mask"] == 0
    assert c["n_images"] == 2 and c["n_listed"] == 3 and c["n_skipped_size_mismatch"] == 1 and c["skipped_images"] == ["odd"]
    assert c["n_with_mask"] == 1 and c["n_empty_mask"] == 1
    for block in (w, c):
        assert list(block["methods"]) == list(ev.METHODS)
        for name, e in block["methods"].items():
            assert e["n"] == 2 and all(e[k] is not None for k in ev.METRICS)
    for name in ev.METHODS:
        assert c["methods"][name]["n_nan"]["PSNR_masked"] == 1 and c["methods"][name]["n_nan"]["SSIM_masked"] == 1
        assert w["methods"][name]["n_nan"]["PSNR_masked"] == 0
    rows = [r for r in summary["rows"] if r["subset"] == "sir2_wild" and r["method"] == "RSGAR"]
    assert w["methods"]["RSGAR"]["PSNR"] == pytest.approx(np.mean([r["PSNR"] for r in rows]))
    assert list(s["pooled"]) == ["all"] and s["pooled"]["all"]["n_images"] == 4
    assert "rows" not in s
    md = (out / "summary.md").read_text()
    assert "## sir2_wild" in md and "| Yang 2019 |" in md and "native" in md


def test_run_respects_max_side_max_images_and_subsets(tiny_run, tmp_path):
    ev, root, out, cfg, _ = tiny_run
    s = ev.run(config=cfg, data=root, out=tmp_path / "o2", workers=1, max_side=64, max_images=1, subsets=["sir2"],
               calibration=DEFAULT_CALIBRATION, methods=("Input", "Yang 2019"), quiet=True)
    assert list(s["subsets"]) == ["sir2_wild"] and s["subsets"]["sir2_wild"]["n_images"] == 1
    assert s["subsets"]["sir2_wild"]["n_available"] == 2 and s["max_side"] == 64 and s["max_images"] == 1
    assert {(r["H"], r["W"], r["native_H"], r["native_W"]) for r in s["rows"]} == {(48, 64, 96, 128)}
    assert [r["method"] for r in s["rows"]] == ["Input", "Yang 2019"]
    assert not (tmp_path / "o2" / "captured.csv").exists()
    with pytest.raises(SystemExit):
        ev.run(config=cfg, data=tmp_path / "nothing", out=None, workers=1, quiet=True)
    with pytest.raises(SystemExit):
        ev.run(config=tmp_path / "missing.yaml", data=root, out=None, workers=1, quiet=True)


def test_constant_control_uses_constant_severity(tiny_run):
    ev, root, out, cfg, _ = tiny_run
    from rsgar.config import load_config
    c = load_config(str(cfg))
    model = ev.build_model(c, str(DEFAULT_CALIBRATION))
    (rec,) = list(RD.iter_real(root, ["sir2_wild"], max_images=1))
    outs = {name: o for name, o, _ in ev.run_methods(model, c, rec.mixture)}
    assert list(outs) == list(ev.METHODS) and np.array_equal(outs["Input"], rec.mixture)
    # the control of run_rq_experiments.py: constant S = 0.5 drives operators and memberships, the structure
    # maps still use the image's own edge-blur feature (severity=sev)
    const = np.full(rec.mixture.shape[:2], 0.5, np.float32)
    ref = model.restore(rec.mixture, severity=model.estimate_severity(rec.mixture), severity_override=const)
    assert np.allclose(outs[ev.CONST], ref.restored, atol=1e-6) and float(ref.S.min()) == float(ref.S.max()) == 0.5
    assert not np.allclose(outs[ev.CONST], outs[ev.RSGAR_MAIN], atol=1e-4)
    assert np.allclose(outs[ev.RSGAR_MAIN], model.restore(rec.mixture).restored, atol=1e-6)
    from rsgar.restoration.baseline_yang import yang_reflection_suppression
    assert np.allclose(outs[ev.YANG], yang_reflection_suppression(rec.mixture), atol=1e-6)
    assert all(o.shape == rec.mixture.shape and o.dtype == np.float32 for o in outs.values())
