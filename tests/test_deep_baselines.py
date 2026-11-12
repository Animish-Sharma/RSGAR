"""scripts/run_deep_baselines.py: pure helpers and the evaluation path, without any downloaded weights.

Skipped in the torch-free project environment; run with ``.venv-gpu/bin/python -m pytest tests/test_deep_baselines.py``.
Everything runs on the CPU with the ``input`` pseudo-method and a tiny stand-in adapter.
"""

import pytest

torch = pytest.importorskip("torch")

import csv  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def db():
    return _load("run_deep_baselines")


def _img(h, w, seed=0):
    return np.random.default_rng(seed).random((h, w, 3), dtype=np.float32)


# ---------------------------------------------------------------------------------------------- pad / crop
@pytest.mark.parametrize("h,w,k", [(379, 512, 32), (256, 256, 32), (341, 512, 8), (33, 47, 16), (5, 7, 8), (2, 3, 8)])
def test_pad_crop_round_trip(db, h, w, k):
    img = _img(h, w)
    padded, hw = db.pad_to_multiple(img, k)
    assert hw == (h, w)
    assert padded.shape[0] % k == 0 and padded.shape[1] % k == 0
    assert padded.shape[0] - h < k and padded.shape[1] - w < k
    assert np.array_equal(db.crop_to(padded, hw), img)          # the original pixels are untouched, top-left
    assert padded.dtype == img.dtype


def test_pad_is_reflection_without_edge_repeat(db):
    img = _img(30, 20)
    padded, _ = db.pad_to_multiple(img, 32)
    assert padded.shape[:2] == (32, 32)
    assert np.array_equal(padded[30, :20], img[28])             # row 30 mirrors row 28 (the edge row 29 is not repeated)
    assert np.array_equal(padded[:30, 20], img[:, 18])
    same, _ = db.pad_to_multiple(_img(64, 96), 32)
    assert same.shape == (64, 96, 3)
    assert db.pad_amounts(379, 512, 32) == (5, 0) and db.pad_amounts(64, 64, 1) == (0, 0)


# ---------------------------------------------------------------------------------------------- maps
def test_normalise_map(db):
    m = np.array([[[-0.5, 0.25], [np.nan, 2.0]]], np.float64)   # 1 x 2 x 2
    out = db.normalise_map(m)
    assert out.shape == (2, 2) and out.dtype == np.float32
    assert np.array_equal(out, np.array([[0.0, 0.25], [0.0, 1.0]], np.float32))
    assert np.array_equal(db.normalise_map(np.full((3, 4), 0.3)), np.full((3, 4), 0.3, np.float32))   # no rescaling
    with pytest.raises(ValueError):
        db.normalise_map(np.zeros((3, 4, 5)))


def test_reflection_to_map_is_channel_max_of_magnitude(db):
    r = np.zeros((2, 2, 3), np.float32)
    r[0, 0] = (0.1, -0.4, 0.2)
    r[0, 1] = (1.5, 0.0, 0.0)
    r[1, 0] = (np.nan, 0.05, 0.0)
    m = db.reflection_to_map(r)
    assert m.shape == (2, 2)
    assert np.allclose(m, [[0.4, 1.0], [0.05, 0.0]])
    assert np.allclose(db.reflection_to_map(np.array([[-0.3, 0.2]], np.float32)), [[0.3, 0.2]])


def test_map_to_uint8(db):
    out = db.map_to_uint8(np.array([[0.0, 0.5, 1.0, 1.7, -1.0]]))
    assert out.dtype == np.uint8 and out.tolist() == [[0, 128, 255, 255, 0]]


def test_map_label(db):
    assert db.map_label("dong2021", "confidence", True) == "dong2021"
    assert db.map_label("dong2021", "reflection", False) == "dong2021_reflection"


# ---------------------------------------------------------------------------------------------- copied functions
def test_copied_functions_equal_the_originals(db):
    val = _load("validate_severity_target")
    ev = _load("run_real_eval")
    rng = np.random.default_rng(3)
    r = rng.random((48, 64, 3), dtype=np.float32)
    assert np.array_equal(db.reflection_magnitude(r, 4.0), val.reflection_magnitude(r, 4.0))
    a, b = rng.random((48, 64)), rng.random((48, 64))
    assert db.correlations(a, b) == val.correlations(a, b)
    assert all(math.isnan(v) for v in db.correlations(np.ones((48, 64)), b))
    assert (db.BLUR_SIGMA, db.SENSITIVITY_SIGMAS, db.DEFAULT_MAX_SIDE) == (
        val.DEFAULT_BLUR_SIGMA, val.SENSITIVITY_SIGMAS, ev.DEFAULT_MAX_SIDE)
    t = _img(64, 80, 1)
    i = t.copy()
    i[:32] = np.clip(i[:32] + 0.2, 0, 1)                        # the mask covers part of the image
    out = np.clip(0.5 * (t + i), 0, 1)
    mine, theirs = db.score(out, t, i), ev.score(out, t, i)
    assert list(mine) == list(theirs) and all(math.isfinite(v) for v in mine.values())
    assert mine == theirs
    assert db.REAL_METRICS == ev.METRICS and db.REAL_EXTRA == ev.EXTRA_METRICS
    assert set(ev.CSV_FIELDS) <= set(db.REAL_FIELDS)            # every column of run_real_eval is present


# ---------------------------------------------------------------------------------------------- statistics
def test_stats_and_paired_delta(db):
    s = db.stats([1.0, 3.0, float("nan"), None, ""])
    assert (s["mean"], s["median"], s["n"], s["n_nan"]) == (2.0, 2.0, 2, 3)
    assert db.stats([])["mean"] is None
    base = [{"subset": "a", "image_id": "1", "PSNR": 20.0}, {"subset": "a", "image_id": "2", "PSNR": 30.0},
            {"subset": "a", "image_id": "3", "PSNR": float("nan")}]
    rows = [{"subset": "a", "image_id": "1", "PSNR": 23.0}, {"subset": "a", "image_id": "2", "PSNR": 29.0},
            {"subset": "a", "image_id": "3", "PSNR": 25.0}, {"subset": "b", "image_id": "1", "PSNR": 99.0}]
    d = db.paired_delta(rows, base, "PSNR")
    assert d["n"] == 2 and d["mean"] == pytest.approx(1.0)


def test_wait_for_memory(db):
    readings, slept = iter([500.0, 1500.0, 2500.0]), []
    waited = db.wait_for_memory(2000, poll_s=60, _read=lambda: next(readings), _sleep=slept.append)
    assert waited == 120 and slept == [60, 60]
    assert db.wait_for_memory(0, _read=lambda: 1.0, _sleep=slept.append) == 0
    assert db.wait_for_memory(2000, _read=lambda: None, _sleep=slept.append) == 0


# ---------------------------------------------------------------------------------------------- inference path
def test_input_adapter_is_the_identity(db):
    dev = torch.device("cpu")
    ad = db.InputAdapter()
    ad.load(dev)
    for h, w in ((379, 512), (64, 64), (37, 91)):
        img = _img(h, w, h)
        out, maps, info = db.infer(ad, img, dev, "fp32")
        assert np.array_equal(out, img) and maps == {} and info["precision"] == "fp32"
    assert db.resolve_precision(ad, "fp16", torch.device("cpu")) == "fp32"


class _Fake:
    """Stand-in network: halves the image, returns its channel mean (plus NaN / out-of-range values) as a map
    and checks that it only ever sees sides that are multiples of 16."""

    @staticmethod
    def build(db):
        class Fake(db.Adapter):
            name = "fake"
            label = "stand-in"
            multiple = 16
            default_precision = "fp32"
            map_kinds = ("location", "reflection")

            def forward(self, x):
                assert x.shape[2] % 16 == 0 and x.shape[3] % 16 == 0
                loc = x.mean(1, keepdim=True) * 1.5 - 0.1
                return x * 0.5, {"location": loc, "reflection": x - 0.5}

            def finish_maps(self, raw):
                return {"location": db.normalise_map(raw["location"]),
                        "reflection": db.reflection_to_map(np.moveaxis(raw["reflection"], 0, -1))}
        return Fake


def test_infer_pads_and_crops(db):
    dev = torch.device("cpu")
    ad = _Fake.build(db)()
    img = _img(37, 91)
    out, maps, info = db.infer(ad, img, dev, "fp32")
    assert out.shape == img.shape and np.allclose(out, 0.5 * img, atol=1e-7)
    assert set(maps) == {"location", "reflection"}
    assert maps["location"].shape == (37, 91) and maps["location"].min() >= 0 and maps["location"].max() <= 1
    assert np.allclose(maps["location"], np.clip(img.mean(2) * 1.5 - 0.1, 0, 1), atol=1e-6)
    assert np.allclose(maps["reflection"], np.abs(img - 0.5).max(2), atol=1e-6)
    assert info["runtime_s"] >= 0 and not info["fp32_fallback"]


# ---------------------------------------------------------------------------------------------- end to end
def _write(path: Path, img: np.ndarray, bits: int = 8):
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    scale = 255.0 if bits == 8 else 65535.0
    cv2.imwrite(str(path), np.round(np.clip(img, 0, 1) * scale).astype(np.uint8 if bits == 8 else np.uint16))


def _make_data(tmp: Path):
    rng = np.random.default_rng(7)

    def triple(h, w):
        t = cv2.GaussianBlur(rng.random((h, w, 3), dtype=np.float32), (0, 0), 2.0)
        r = np.zeros_like(t)
        hh, ww = h // 2 - h // 4, w // 2 - w // 4
        r[h // 4: h // 2, w // 4: w // 2] = 0.35 * cv2.GaussianBlur(rng.random((hh, ww, 3), dtype=np.float32),
                                                                  (0, 0), 1.0)
        return t, r, np.clip(t + r, 0, 1)
    real = tmp / "real"
    for sub, n, with_r, size in (("sir2/wild", 3, True, (72, 100)), ("real20", 2, False, (90, 70))):
        for k in range(n):
            t, r, i = triple(*size)
            _write(real / sub / "mixture" / f"{k:03d}.png", i)
            _write(real / sub / "transmission" / f"{k:03d}.png", t)
            if with_r:
                _write(real / sub / "reflection" / f"{k:03d}.png", r)
    syn = tmp / "synthetic" / "test"
    for k in range(3):
        t, r, i = triple(64, 64)
        d = syn / f"{k:04d}"
        _write(d / "mixture.png", i)
        _write(d / "transmission.png", t)
        _write(d / "reflection.png", r)
        sev = np.clip(cv2.GaussianBlur(np.linalg.norm(r, axis=2), (0, 0), 2.0) / 0.3, 0, 1)
        _write(d / "severity_abs.png", sev, 16)
        _write(d / "severity_rel.png", sev / max(float(sev.max()), 1e-6), 16)
        (d / "meta.json").write_text(json.dumps({"transmission_source": f"src{k % 2}", "clean": False}))
    return real, syn


def test_end_to_end_on_tiny_folders(db, tmp_path, monkeypatch, capsys):
    real, syn = _make_data(tmp_path)
    monkeypatch.setitem(db.ADAPTERS, "fake", _Fake.build(db))
    out = tmp_path / "out"
    common = ["--device", "cpu", "--out-dir", str(out), "--data-real", str(real), "--data-synthetic", str(syn),
              "--min-free-mb", "0", "--max-side", "64"]
    assert db.main(["--methods", "input", "--datasets", "sir2", "real20", "synthetic"] + common) == 0
    assert db.main(["--methods", "fake", "--datasets", "sir2", "real20", "synthetic", "--limit", "2"] + common) == 0
    capsys.readouterr()

    def read(name):
        with open(out / name, newline="") as f:
            rd = csv.DictReader(f)
            return rd.fieldnames, list(rd)
    fields, rows = read("real_per_image.csv")
    assert tuple(fields) == db.REAL_FIELDS
    assert tuple(fields[:4]) == ("method", "dataset", "subset", "image_id")
    assert sum(r["method"] == "input" for r in rows) == 5 and sum(r["method"] == "fake" for r in rows) == 4
    first = next(r for r in rows if r["method"] == "input" and r["subset"] == "sir2_wild")
    assert (first["dataset"], first["collection"], first["H"], first["W"]) == ("sir2", "wild", "46", "64")
    assert all(r["status"] == "ok" and r["precision"] == "fp32" for r in rows)
    # the input row equals the metrics of the mixture itself
    from rsgar import real_data as RD
    rec = RD.load_pair(RD.list_pairs(real, ["sir2"])[0], 64)
    ref = db.score(rec.mixture, rec.transmission, rec.mixture)
    assert float(first["PSNR"]) == pytest.approx(ref["PSNR"]) and float(first["PSNR_masked"]) == pytest.approx(
        ref["PSNR_masked"])

    fields, rows = read("synthetic_per_image.csv")
    assert tuple(fields) == db.SYN_FIELDS and len(rows) == 3 + 2
    assert {"PSNR_high", "PSNR_high_pair", "RSR", "FSIM", "PSNR_masked"} <= set(fields)

    fields, rows = read("map_metrics_sir2.csv")
    assert tuple(fields) == db.MAP_SIR2_FIELDS and len(rows) == 2 * 2          # 2 images x 2 map kinds
    assert {r["map_kind"] for r in rows} == {"location", "reflection"} and {r["method"] for r in rows} == {"fake"}
    assert sum(int(r["primary"]) for r in rows) == 2
    fields, rows = read("map_metrics_synthetic.csv")
    assert tuple(fields) == db.MAP_SYN_FIELDS and len(rows) == 2 * 2 * 2       # images x kinds x oracles
    assert {r["oracle"] for r in rows} == {"legacy", "pair"}

    # maps: 8-bit single channel, primary under <method>/, secondary under <method>_<kind>/
    m = cv2.imread(str(out / "maps" / "fake" / "sir2_wild" / "000.png"), cv2.IMREAD_UNCHANGED)
    assert m is not None and m.dtype == np.uint8 and m.shape == (46, 64)
    assert (out / "maps" / "fake_reflection" / "synthetic_test" / "0001.png").is_file()
    assert not (out / "maps" / "input").exists()

    summary = json.loads((out / "summary.json").read_text())
    assert summary["complete"] is False and summary["limit_per_subset"] == [0, 2]
    assert summary["image_counts"]["real_all"] == {"input": 5, "fake": 4}
    g = summary["groups"]["sir2_wild"]["methods"]
    assert g["input"]["delta_vs_input"]["PSNR"]["mean"] == pytest.approx(0.0)
    assert g["fake"]["delta_vs_input"]["PSNR"]["n"] == 2 and g["fake"]["metrics"]["PSNR"]["median"] is not None
    assert summary["torch"]["version"] == torch.__version__
    assert set(summary["maps"]["sir2"]) == {"fake", "fake_reflection"}
    assert summary["maps"]["synthetic"]["fake"]["oracles"]["legacy"]["PLCC"]["n"] == 2
    assert summary["methods"]["fake"]["precision_used"] == {"fp16": 0, "fp32": 6}
    assert summary["failures"] == []
    md = (out / "summary.md").read_text()
    assert md.index("PSNR_masked") < md.index("| PSNR |") and "Partial run" in md

    # --no-save-maps and --assemble-only
    out2 = tmp_path / "out2"
    assert db.main(["--methods", "fake", "--datasets", "real20", "--no-save-maps", "--device", "cpu", "--out-dir",
                    str(out2), "--data-real", str(real), "--min-free-mb", "0"]) == 0
    assert not (out2 / "maps").exists() and (out2 / "real_per_image.csv").is_file()
    assert db.main(["--assemble-only", "--out-dir", str(out2)]) == 0


def test_a_failing_image_is_recorded(db, tmp_path, monkeypatch, capsys):
    real, _ = _make_data(tmp_path)

    class Broken(_Fake.build(db)):
        name = "broken"
        calls = 0

        def forward(self, x):
            type(self).calls += 1
            if type(self).calls == 2:                       # the first call is the first image (no warm-up on the CPU)
                raise RuntimeError("CUDA out of memory (simulated)")
            return super().forward(x)
    monkeypatch.setitem(db.ADAPTERS, "broken", Broken)
    out = tmp_path / "out"
    assert db.main(["--methods", "input", "broken", "--datasets", "sir2", "--device", "cpu", "--out-dir", str(out),
                    "--data-real", str(real), "--min-free-mb", "0"]) == 0
    capsys.readouterr()
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["failures"]) == 1 and summary["failures"][0]["method"] == "broken"
    blk = summary["groups"]["sir2_wild"]["methods"]["broken"]
    assert (blk["n_images"], blk["n_failed"]) == (2, 1)
    with open(out / "real_per_image.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "broken"]
    assert [r["status"] for r in rows] == ["ok", "failed", "ok"] and rows[1]["PSNR"] == "" and "out of memory" in rows[1]["error"]
