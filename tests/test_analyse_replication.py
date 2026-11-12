"""Tests of the confirmatory analysis (``scripts/analyse_replication.py``) and its input converters."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


A = _load("analyse_replication")


def test_superiority_detects_positive_shift_and_uses_units():
    rng = np.random.default_rng(0)
    units = np.repeat(np.arange(40), 4)
    d = 0.5 + rng.normal(0, 1, 40)[units] + rng.normal(0, 0.2, 160)
    r = A.superiority(d, units, alpha=0.01)
    assert r["n_units"] == 40 and r["df"] == 39
    assert r["reject"] and r["p"] < 0.01
    assert r["lower_bound"] < r["estimate"] < r["ci95"][1]


def test_superiority_no_effect_rarely_rejects():
    rng = np.random.default_rng(1)
    rej = 0
    for _ in range(200):
        units = np.repeat(np.arange(30), 3)
        d = rng.normal(0, 1, 30)[units] + rng.normal(0, 0.5, 90)
        rej += A.superiority(d, units, alpha=0.05)["reject"]
    assert rej / 200 < 0.10


def test_certificate_cluster_and_single_unit_rules():
    h = np.zeros(100)
    h[:2] = 1
    r = A.certificate(h, np.arange(100), margin=0.10, alpha=0.01)
    assert r["bound_rule"].startswith("exact Clopper")
    assert r["reject"] and r["upper_bound"] < 0.10
    units = np.repeat(np.arange(50), 5)
    h = np.zeros(250)
    h[::25] = 1
    r = A.certificate(h, units, margin=0.075, alpha=0.01)
    assert r["bound_rule"].startswith("one-sided t")
    assert r["n_units"] == 50 and r["rate_images"] == pytest.approx(10 / 250)


def test_harm_definition_matches_gate():
    # 1 dB worse is the boundary; an identity image (mse_in = 0) is harmed beyond the 42 dB change threshold
    assert not A.harm_of(0.1, 0.1 * 10 ** 0.099)
    assert A.harm_of(0.1, 0.1 * 10 ** 0.101)
    assert not A.harm_of(0.0, 10 ** (-4.3))
    assert A.harm_of(0.0, 10 ** (-4.1))


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_fixed_sequence_stops_a_family(tmp_path):
    rng = np.random.default_rng(2)
    rows = []
    for k in range(60):
        for j in range(4):
            img = f"{k:03d}_{j}"
            base = 18 + rng.normal()
            vals = {A.INPUT: base, A.RSGAR: base + 1.0 + rng.normal(0, .3), A.C25: base + .1,
                    A.C50: base + 2.0, A.C75: base + .5, "RSGAR (oracle S)": base + 2}
            for m, v in vals.items():
                rows.append({"image": img, "source": f"s{k}", "negative": 0, "method": m, "PSNR_masked": v,
                             "PSNR": v + 3, "PSNR_low": 30, "PSNR_high": 12, "RMSE": 10 ** (-v / 20)})
    _write(tmp_path / "rep" / "per_image.csv", rows)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"split": "t", "rep": str(tmp_path / "rep")}))
    res, _ = A.run(json.loads(spec.read_text()))
    by = {r["id"]: r for r in res}
    assert by["P1"]["tested"] and not by["P1"]["reject"]          # RSGAR is worse than S≡0.5 here
    assert not by["P2"]["tested"] and not by["P5"]["tested"]       # the rest of family P is not tested
    assert by["S1"].get("status") == "missing input"


def test_fused_to_replication(tmp_path):
    F = _load("fused_to_replication")
    fd = tmp_path / "fusion"
    rows = []
    for img, kind in (("0001", "reflection"), ("0002", "identity")):
        for v in ("input", "raw", "iso"):
            rows.append({"image_id": img, "group": "g1", "subset": "s", "kind": kind, "variant": v, "PSNR": 20,
                         "PSNR_masked": 18, "PSNR_outside": 40, "SSIM": .9, "SSE": 12.0, "n_values": 3.0,
                         "mean_weight": .5})
            (fd / "images" / v / "s").mkdir(parents=True, exist_ok=True)
            (fd / "images" / v / "s" / f"{img}.png").write_bytes(b"x")
        (tmp_path / "maps").mkdir(exist_ok=True)
        np.save(tmp_path / "maps" / f"{img}.npy", np.zeros((2, 2), np.float16))
    _write(fd / "per_image.csv", rows)
    out = tmp_path / "rep"
    assert F.main(["--fusion-dir", str(fd), "--variant", "iso", "--maps", str(tmp_path / "maps"), "--out", str(out)]) == 0
    got = list(csv.DictReader(open(out / "per_image.csv")))
    assert {r["method"] for r in got} == {"Input", "Raw", "Fused"}
    assert float(got[0]["RMSE"]) == pytest.approx(2.0)
    assert [r["negative"] for r in got if r["method"] == "Fused"] == ["0", "1"]
    assert (out / "outputs" / "rsgar" / "0001.png").is_symlink()
    out2 = tmp_path / "rep_raw"
    F.main(["--fusion-dir", str(fd), "--variant", "raw", "--maps", str(tmp_path / "maps"), "--out", str(out2)])
    got = list(csv.DictReader(open(out2 / "per_image.csv")))
    assert {r["method"] for r in got} == {"Input", "Fused"}
