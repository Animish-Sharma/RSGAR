"""The real-photo engine (rsgar.photo) and the rsgar command (rsgar.cli)."""

import json

import cv2
import numpy as np
import pytest

from rsgar import cli
from rsgar import photo as P

ROOT = P.project_root()
HAVE_FROZEN = (ROOT / P.CONFIG_FILE).exists() and (ROOT / P.GATE_FILE).exists()
needs_frozen = pytest.mark.skipif(not HAVE_FROZEN, reason="frozen config / real-photo gate not in this checkout")
needs_deep = pytest.mark.skipif(not P.deep_status(ROOT)[0], reason=f"deep mode: {P.deep_status(ROOT)[1]}")


def _photo(scenes, h, w, seed=0):
    """A clean scene with a blurred second scene added on top, at any size."""
    t = cv2.resize(scenes["coffee"], (w, h), interpolation=cv2.INTER_CUBIC)
    r = cv2.GaussianBlur(cv2.resize(scenes["rocket"], (w, h)), (0, 0), 3)
    return np.clip(0.8 * t + 0.35 * r, 0, 1).astype(np.float32)


def _write8(path, img):
    cv2.imwrite(str(path), cv2.cvtColor(np.round(img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def test_read_photo_16bit_grey_and_alpha(tmp_path):
    rng = np.random.default_rng(0)
    a16 = rng.integers(0, 65536, (12, 9, 3), dtype=np.uint16)
    cv2.imwrite(str(tmp_path / "a.png"), a16)
    got = P.read_photo(tmp_path / "a.png")
    assert got.dtype == np.float32 and got.shape == (12, 9, 3)
    assert np.allclose(got, a16[..., ::-1] / 65535.0, atol=1e-6)

    g = rng.integers(0, 256, (7, 5), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "g.png"), g)
    got = P.read_photo(tmp_path / "g.png")
    assert got.shape == (7, 5, 3) and np.allclose(got[..., 1], g / 255.0)

    rgba = rng.integers(0, 256, (6, 4, 4), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "rgba.png"), rgba)
    assert P.read_photo(tmp_path / "rgba.png").shape == (6, 4, 3)

    (tmp_path / "bad.jpg").write_bytes(b"not an image")
    with pytest.raises(ValueError):
        P.read_photo(tmp_path / "bad.jpg")


def test_read_photo_applies_exif_orientation(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    img = Image.new("RGB", (40, 20), (200, 30, 30))
    exif = Image.Exif()
    exif[0x0112] = 6
    img.save(tmp_path / "phone.jpg", exif=exif.tobytes())
    assert P.read_photo(tmp_path / "phone.jpg").shape == (40, 20, 3)


def test_write_photo_png_and_jpeg(tmp_path):
    img = np.linspace(0, 1, 30 * 20 * 3, dtype=np.float32).reshape(30, 20, 3)
    P.write_photo(tmp_path / "x.png", img)
    assert np.abs(P.read_photo(tmp_path / "x.png") - img).max() <= 0.5 / 255 + 1e-6
    P.write_photo(tmp_path / "sub" / "x.jpg", img)
    assert P.read_photo(tmp_path / "sub" / "x.jpg").shape == (30, 20, 3)


def test_to_full_res_adds_the_upsampled_change():
    rng = np.random.default_rng(1)
    X = rng.random((300, 200, 3), dtype=np.float32) * 0.5 + 0.25
    x = cv2.resize(X, (100, 150), interpolation=cv2.INTER_AREA)
    out = P.to_full_res(X, x, x - 0.1)
    assert out.shape == X.shape and np.allclose(out, X - 0.1, atol=1e-6)
    assert np.array_equal(P.to_full_res(X, x, x), X)
    same = P.to_full_res(x, x, x * 0.5)
    assert np.allclose(same, x * 0.5)


def test_heat_map_shape_and_range():
    m = P.heat_map(np.linspace(0, 1, 50, dtype=np.float32).reshape(5, 10), (20, 40))
    assert m.shape == (20, 40, 3) and m.min() >= 0 and m.max() <= 1
    assert m[0, 0].sum() < m[-1, -1].sum()


@pytest.fixture(scope="module")
def classical():
    if not HAVE_FROZEN:
        pytest.skip("frozen config / real-photo gate not in this checkout")
    return P.PhotoRestorer("classical")


@needs_frozen
def test_classical_restorer_keeps_any_photo_size(classical, scenes):
    X = _photo(scenes, 600, 900)
    res = classical.restore(X)
    assert res.mode == "classical" and res.native_size == (600, 900) and res.work_size == (341, 512)
    assert res.restored.shape == X.shape and res.restored.dtype == np.float32
    assert 0 <= res.restored.min() and res.restored.max() <= 1
    assert res.severity.shape == (341, 512) and res.gate_score is not None
    if not res.changed:
        assert np.array_equal(res.restored, X)


@needs_frozen
def test_classical_without_gate_always_restores(scenes):
    R = P.PhotoRestorer("classical", gate=False)
    res = R.restore(_photo(scenes, 120, 160))
    assert res.changed and res.gate_score is None and res.work_size == (120, 160)


def test_restorer_rejects_unknown_mode():
    with pytest.raises(ValueError):
        P.PhotoRestorer("magic")


@needs_frozen
@needs_deep
def test_deep_restorer_small_photo(scenes):
    R = P.PhotoRestorer("deep", device="cpu")
    X = _photo(scenes, 160, 224)
    res = R.restore(X)
    assert res.mode == "deep" and res.changed and res.restored.shape == X.shape
    assert res.weights is not None and res.weights.shape == (160, 224)
    assert 0 <= res.weights.min() and res.weights.max() <= 1
    assert {"zhu2024", "dong2021", "fusion"} <= set(res.seconds)


@needs_frozen
def test_cli_folder_with_compare_maps_and_reference(tmp_path, scenes):
    src = tmp_path / "in"
    src.mkdir()
    for k in range(2):
        _write8(src / f"p{k}.png", _photo(scenes, 140, 180 + 20 * k))
    (src / "notes.txt").write_text("not a photo")
    out = tmp_path / "out"
    rc = cli.main([str(src), "--mode", "classical", "-o", str(out), "--compare", "--maps", "--reference", str(src), "-q"])
    assert rc == 0
    for k in range(2):
        for suffix in ("_rsgar.png", "_severity.png", "_compare.jpg"):
            assert (out / f"p{k}{suffix}").exists()
        assert P.read_photo(out / f"p{k}_rsgar.png").shape == (140, 180 + 20 * k, 3)
    rep = json.loads((out / "report.json").read_text())
    assert rep["mode"] == "classical" and len(rep["photos"]) == 2
    assert all("psnr_input" in p and "psnr_output" in p for p in rep["photos"])


@needs_frozen
def test_cli_single_photo_to_named_file(tmp_path, scenes):
    _write8(tmp_path / "a.png", _photo(scenes, 100, 130))
    rc = cli.main([str(tmp_path / "a.png"), "--mode", "classical", "--no-gate", "-o", str(tmp_path / "clean.jpg"), "-q"])
    assert rc == 0 and (tmp_path / "clean.jpg").exists() and not (tmp_path / "report.json").exists()


def test_cli_usage_errors(tmp_path, capsys):
    assert cli.main([]) == 2
    assert cli.main([str(tmp_path / "missing.jpg")]) == 2
    assert cli.main(["--check"]) == 0
    assert "mode that will be used" in capsys.readouterr().out


def test_cli_output_names_do_not_collide(tmp_path):
    a, b = tmp_path / "x" / "img.png", tmp_path / "y" / "img.jpg"
    folder, outs = cli._outputs([a, b], str(tmp_path / "o"))
    assert folder == tmp_path / "o" and len(set(outs)) == 2
    folder, outs = cli._outputs([a], str(tmp_path / "one.png"))
    assert folder is None and outs == [tmp_path / "one.png"]
