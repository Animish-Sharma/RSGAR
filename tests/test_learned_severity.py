"""Learned severity estimator (``rsgar.learned_severity``): fast CPU checks.

Skipped in the torch-free project environment; run with ``.venv-gpu/bin/python -m pytest tests/test_learned_severity.py``.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsgar import learned_severity as LS  # noqa: E402

SMALL = {"widths": [8, 12, 16, 24, 32]}          # same depth and stride as the default, quick on one CPU thread


@pytest.fixture(scope="module", autouse=True)
def _few_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def small_model():
    torch.manual_seed(0)
    return LS.build_model(SMALL).eval()


def test_default_model_is_within_the_parameter_budget():
    model = LS.build_model()
    n = LS.count_parameters(model)
    assert n == sum(p.numel() for p in model.parameters())
    assert 1_000_000 < n <= LS.MAX_PARAMETERS == 3_000_000
    assert n == 2_524_217                        # the count quoted in the module docstring and the reports
    assert model.stride == 16 and model.in_channels == 3
    assert LS.DEFAULT_MODEL_CONFIG["extra_channels"] == []


def test_import_rsgar_does_not_import_torch():
    src = str(Path(__file__).resolve().parents[1] / "src")
    code = ("import sys; sys.path.insert(0, %r); import rsgar; "
            "assert 'torch' not in sys.modules, 'import rsgar pulled in torch'; "
            "assert 'rsgar.learned_severity' not in sys.modules") % src
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("shape", [(37, 53, 3), (64, 64, 3), (50, 81), (17, 16, 3), (5, 7, 3), (33, 100, 4)])
def test_predict_shape_dtype_range_for_odd_sizes(small_model, shape):
    rng = np.random.default_rng(1)
    img = rng.random(shape).astype(np.float32)
    s = LS.predict_severity(img, small_model, "cpu")
    assert s.shape == shape[:2]
    assert s.dtype == np.float32
    assert s.flags["C_CONTIGUOUS"]
    assert np.all(np.isfinite(s)) and float(s.min()) >= 0.0 and float(s.max()) <= 1.0
    # what RSGAR.restore does with a severity_override must leave the map unchanged
    assert np.array_equal(np.clip(s, 0, 1).astype(np.float32), s)


def test_predict_accepts_uint8_and_matches_float(small_model):
    rng = np.random.default_rng(2)
    u8 = rng.integers(0, 256, (40, 56, 3), dtype=np.uint8)
    a = LS.predict_severity(u8, small_model, "cpu")
    b = LS.predict_severity(u8.astype(np.float32) / 255.0, small_model, "cpu")
    assert np.allclose(a, b, atol=1e-6)
    with pytest.raises(ValueError):
        LS.predict_severity(np.zeros((8, 8, 2), np.float32), small_model, "cpu")


def test_prediction_on_a_stride_multiple_equals_the_plain_forward_pass(small_model):
    rng = np.random.default_rng(3)
    img = rng.random((48, 32, 3)).astype(np.float32)
    with torch.no_grad():
        ref = torch.sigmoid(small_model(torch.from_numpy(img.transpose(2, 0, 1))[None]))[0, 0].numpy()
    assert np.allclose(LS.predict_severity(img, small_model, "cpu"), ref, atol=1e-6)
    with pytest.raises(ValueError):                       # the bare network insists on multiples of the stride
        small_model(torch.zeros(1, 3, 40, 40))


def test_pad_to_stride_reflects_and_crops_back():
    x = torch.arange(2 * 3 * 5 * 7, dtype=torch.float32).reshape(2, 3, 5, 7)
    y, (h, w) = LS.pad_to_stride(x, 4)
    assert (h, w) == (5, 7) and y.shape == (2, 3, 8, 8)
    assert torch.equal(y[..., :5, :7], x)
    assert torch.equal(y[..., 5, :7], x[..., 3, :])       # reflection (the border row is not repeated)
    z, _ = LS.pad_to_stride(x[..., :2, :2], 16)           # too small to reflect: edge replication
    assert z.shape[-2:] == (16, 16) and torch.equal(z[..., 15, 15], x[..., 1, 1])
    same, _ = LS.pad_to_stride(torch.zeros(1, 3, 32, 16), 16)
    assert same.shape == (1, 3, 32, 16)


def test_save_load_round_trip_with_weights_only(tmp_path, small_model):
    cfg = LS.model_config({**SMALL, "selected_epoch": 7, "note": "unit test"})
    path = LS.save_severity_model(tmp_path / "net.pt", small_model, cfg)
    payload = torch.load(str(path), map_location="cpu", weights_only=True)     # nothing in the file needs pickle
    assert set(payload) == {"format", "state_dict", "config_json"}
    assert all(isinstance(v, torch.Tensor) for v in payload["state_dict"].values())
    assert json.loads(payload["config_json"])["widths"] == SMALL["widths"]
    loaded, got = LS.load_severity_model(path, "cpu")
    assert got["selected_epoch"] == 7 and got["note"] == "unit test"
    assert not loaded.training
    img = np.random.default_rng(4).random((45, 61, 3)).astype(np.float32)
    assert np.array_equal(LS.predict_severity(img, small_model, "cpu"), LS.predict_severity(img, loaded, "cpu"))
    bad = tmp_path / "bad.pt"
    torch.save({"something": 1}, bad)
    with pytest.raises(ValueError):
        LS.load_severity_model(bad)


def test_apply_severity_floor_is_the_pipeline_dead_zone():
    s = np.array([[0.0, 0.1, 0.2], [0.5, 0.9, 1.0]], np.float32)
    f = LS.apply_severity_floor(s, 0.2)
    assert f.dtype == np.float32
    assert np.allclose(f, np.clip((s - 0.2) / 0.8, 0, 1))
    assert np.array_equal(LS.apply_severity_floor(s, 0.0), s)
    with pytest.raises(ValueError):
        LS.apply_severity_floor(s, 1.0)


def test_source_grouped_split_has_no_source_overlap():
    rng = np.random.default_rng(5)
    sources = [f"src{int(i):03d}" for i in rng.integers(0, 60, 400)] + ["big"] * 50
    sp = LS.source_grouped_split(sources, 0.15, seed=0)
    tr, va = set(sp["train_idx"]), set(sp["val_idx"])
    assert tr.isdisjoint(va) and tr | va == set(range(len(sources)))
    tr_src = {sources[i] for i in tr}
    va_src = {sources[i] for i in va}
    assert tr_src.isdisjoint(va_src)
    assert va_src == set(sp["val_sources"]) and tr_src == set(sp["train_sources"])
    n = sp["n_sources"]
    assert n == len(set(sources)) and len(sp["val_sources"]) == round(0.15 * n)
    assert sp == LS.source_grouped_split(sources, 0.15, seed=0)             # deterministic
    assert sp["val_sources"] != LS.source_grouped_split(sources, 0.15, seed=1)["val_sources"]
    with pytest.raises(ValueError):
        LS.source_grouped_split(["a", "a"], 0.15)


def test_real_split_file_is_source_disjoint_if_present():
    """The split written by ``scripts/train_severity_net.py`` (checked only when it exists)."""
    path = Path(__file__).resolve().parents[1] / "results" / "learned_severity" / "split.json"
    if not path.is_file():
        pytest.skip("no trained split yet")
    sp = json.loads(path.read_text())
    assert not set(sp["train_sources"]) & set(sp["val_sources"])
    assert not set(sp["train_ids"]) & set(sp["val_ids"])
    assert sp["data"].replace("\\", "/").endswith("data/synthetic/calib")
    share = sp["n_val_sources"] / sp["n_sources"]
    assert 0.10 <= share <= 0.20


# --------------------------------------------------------------------------
# helpers of scripts/eval_learned_severity.py (pure functions, no image is read)
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def eval_script():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts" / "eval_learned_severity.py"
    spec = importlib.util.spec_from_file_location("eval_learned_severity_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_csv_columns_and_arms(eval_script):
    E = eval_script
    for col in ("method", "dataset", "subset", "image_id", "PSNR", "SSIM", "PSNR_masked", "SSIM_masked", "SI", "NCC",
                "LMSE", "PSNR_outside", "SSIM_outside"):
        assert col in E.REAL_FIELDS and col in E.SYNTH_FIELDS
    assert E.MAIN_ARMS == ("input", "rsgar_classical", "rsgar_learned", "rsgar_oracle")
    assert set(E.MAIN_ARMS) < set(E.SYNTH_ARMS) and set(E.SYNTH_ARMS) == set(E.ARM_LABELS)
    assert E.clamp_workers(8) == 2 and E.clamp_workers(0) == 1          # never more than two worker processes
    assert (E.TAU1, E.TAU2) == (0.25, 0.60)


def test_eval_selection_rule_prefers_an_admissible_variant(eval_script, tmp_path):
    from rsgar.tuning import operating_point_grid
    E = eval_script
    grid = operating_point_grid((0.0, 0.4), (2.0,), ("native",))
    rows, ids = [], []
    for i in range(12):
        img, src = f"img{i:02d}", f"src{i % 6}"
        ids.append(img)
        (tmp_path / img).mkdir()
        (tmp_path / img / "meta.json").write_text(json.dumps({"clean": i >= 10}))
        rows.append({"image": img, "source": src, "estimator": "input", "config": "input", "PSNR": 20.0, "PSNR_low": 30.0,
                     "PSNR_med": 20.0, "PSNR_high": 12.0, "PSNR_masked": 17.0})
        for gi in range(len(grid)):
            # "bold": higher PSNR but 3 dB of low-severity loss everywhere; "careful": lower PSNR, no loss at config 1
            rows.append({"image": img, "source": src, "estimator": "bold", "config": gi, "PSNR": 23.0, "PSNR_low": 27.0,
                         "PSNR_med": 21.0, "PSNR_high": 15.0, "PSNR_masked": 19.0})
            rows.append({"image": img, "source": src, "estimator": "careful", "config": gi, "PSNR": 21.0 + gi,
                         "PSNR_low": 28.0 + 2 * gi, "PSNR_med": 21.0, "PSNR_high": 14.0, "PSNR_masked": 18.0})
    clean = E.calib_clean_flags(tmp_path, ids)
    assert sum(clean.values()) == 2
    keep = [i for i in ids if not clean[i]]
    records, chosen, inp, inputs = E.apply_selection_rule(rows, keep, ["bold", "careful"], ["bold", "careful"], grid, 0.1)
    assert len(inputs) == 10 and inp["PSNR"] == pytest.approx(20.0)
    assert not records["bold"]["any_admissible"] and records["careful"]["any_admissible"]
    assert records["careful"]["selected"]["severity_floor"] == 0.4
    assert chosen == "careful"                      # admissible before fallback, although "bold" has the higher PSNR
