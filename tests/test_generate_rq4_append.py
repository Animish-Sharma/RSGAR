"""RQ4 append mode of ``scripts/generate_benchmark_data.py`` (``--only-rq4 --n-rq4 N``).

Everything runs on a throw-away data folder under pytest's temporary directory: a tiny fake Kodak bank
(a few 64×48 images named the way ``ImageBank`` expects), 32×32 samples, three images per RQ4 condition.
The real ``data/`` folder is never read or written.
"""

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

SIZE = "32"
# the seed scheme of the full generator: one random stream per split, seeded 41 … 48 for the RQ4 conditions
RQ4_SEEDS = {"glass_single": 41, "glass_double": 42, "lighting_daylight": 43, "lighting_lowlight": 44,
             "reflection_specular": 45, "reflection_diffuse": 46, "texture_textured": 47, "texture_smooth": 48}
OTHER_SEEDS = {"calib": 11, "test": 22, "clean": 33}
SAMPLE_FILES = {"mixture.png", "transmission.png", "reflection.png", "severity_rel.png", "severity_abs.png",
                "W.png", "meta.json"}
CALIB_ONLY_SOURCES = {"kodim01", "kodim02", "astronaut", "chelsea", "brick", "grass"}


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run(gen, data, *args):
    data = Path(data).resolve()
    assert ROOT not in data.parents and (ROOT / "data").resolve() not in (data, *data.parents)   # scratch only
    gen.main(["--data", str(data), "--size", SIZE, *args])


def _snapshot(root, mtimes=False):
    """``{relative path: sha256}`` of every file (optionally with the modification time)."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            out[p.relative_to(root).as_posix()] = (digest, p.stat().st_mtime_ns) if mtimes else digest
    return out


def _dirs(root):
    return {p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_dir()}


def _manifest(data):
    return json.loads((Path(data) / "manifest.json").read_text())


def _metas(data, split):
    d = Path(data) / "synthetic" / split
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(d.glob("*/meta.json"))}


def _clone(src, tmp_path, name="data"):
    return Path(shutil.copytree(src, tmp_path / name))


def _forbid(mp, gen, *names):
    def boom(*a, **k):
        raise AssertionError("the RQ4 append mode must not download, calibrate, regenerate a split or delete data")
    for name in names:
        mp.setattr(gen, name, boom)
    mp.setattr(gen.shutil, "rmtree", boom)


@pytest.fixture(scope="module")
def gen():
    return _load("generate_benchmark_data")


@pytest.fixture(scope="module")
def base(gen, tmp_path_factory):
    """Data folder with every split, 3 images per RQ4 condition and a manifest that carries a calibration entry."""
    data = tmp_path_factory.mktemp("rq4_base") / "data"
    kodak = data / "external" / "kodak"
    kodak.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in (1, 2, 13, 14, 15, 16):                    # 1–12 feed the calib bank, 13–24 the test bank
        img = cv2.GaussianBlur(rng.integers(0, 256, (48, 64, 3)).astype(np.uint8), (0, 0), 1.5)
        assert cv2.imwrite(str(kodak / f"kodim{i:02d}.png"), img)
    _run(gen, data, "--n-calib", "2", "--n-test", "2", "--n-clean", "1", "--n-rq4", "3", "--no-download",
         "--skip-calibration")
    man = _manifest(data)
    assert man["splits"] == {"calib": 2, "test": 2, "clean": 1, **{f"rq4/{c}": 3 for c in RQ4_SEEDS}}
    man["calibration"] = {"models": 32, "full_model_C": 0.03,
                          "hgb_models": {"a+b|gate": {"selected": True, "cv_hgb": {"score": 0.7881634444466851}}}}
    (data / "manifest.json").write_text(json.dumps(man, indent=2))
    return data


@pytest.fixture(scope="module")
def topped(gen, base, tmp_path_factory):
    """A copy of ``base`` topped up from 3 to 5 images per condition, with the state before the top-up."""
    data = _clone(base, tmp_path_factory.mktemp("rq4_topped"))
    before = {"files": _snapshot(data), "dirs": _dirs(data), "manifest": _manifest(data)}
    with pytest.MonkeyPatch.context() as mp:
        # neither --no-download nor --skip-calibration is passed: --only-rq4 alone must imply both
        _forbid(mp, gen, "download_kodak", "calibrate", "install_calibration", "generate_split", "load_config")
        _run(gen, data, "--only-rq4", "--n-rq4", "5")
    return data, before


# ------------------------------------------------------------------ what a top-up writes
def test_existing_files_are_byte_identical_and_counts_reach_n(topped):
    data, before = topped
    after = _snapshot(data)
    assert set(before["files"]) <= set(after)                                   # nothing deleted
    changed = sorted(k for k, v in before["files"].items() if after[k] != v)
    assert changed == ["manifest.json"]                                         # every image/meta untouched
    expected_new = {f"synthetic/rq4/{c}/{k:04d}/{f}" for c in RQ4_SEEDS for k in (3, 4) for f in SAMPLE_FILES}
    assert set(after) - set(before["files"]) == expected_new                    # only rq4, numbering continued
    new_dirs = {f"synthetic/rq4/{c}/{k:04d}" for c in RQ4_SEEDS for k in (3, 4)}
    assert _dirs(data) == before["dirs"] | new_dirs                             # no staging folder left behind
    for c in RQ4_SEEDS:
        d = data / "synthetic" / "rq4" / c
        assert sorted(p.name for p in d.iterdir()) == [f"{k:04d}" for k in range(5)]
        for k in (3, 4):                                                        # same structure as the old ones
            assert {p.name for p in (d / f"{k:04d}").iterdir()} == {p.name for p in (d / "0000").iterdir()}
            for f in ("mixture.png", "severity_abs.png"):
                old = cv2.imread(str(d / "0000" / f), cv2.IMREAD_UNCHANGED)
                new = cv2.imread(str(d / f"{k:04d}" / f), cv2.IMREAD_UNCHANGED)
                assert new.shape == old.shape and new.dtype == old.dtype


def test_other_splits_and_source_bank_are_untouched(topped):
    data, before = topped
    after = _snapshot(data)
    for prefix in ("synthetic/calib/", "synthetic/test/", "synthetic/clean/", "external/"):
        old = {k: v for k, v in before["files"].items() if k.startswith(prefix)}
        assert old and old == {k: v for k, v in after.items() if k.startswith(prefix)}
    assert not (data / "calibration").exists() and not (data / "real").exists()


def test_new_images_have_new_seeds_and_new_content(topped):
    data, before = topped
    seeds, mixtures = [], {}
    for split, seed in {**OTHER_SEEDS, **{f"rq4/{c}": s for c, s in RQ4_SEEDS.items()}}.items():
        metas = _metas(data, split)
        # per-image seed id = split seed × 1000 + folder number, for old and appended images alike
        assert [m["seed"] for m in metas.values()] == [seed * 1000 + k for k in range(len(metas))]
        seeds += [m["seed"] for m in metas.values()]
        for sid, m in metas.items():
            rel = f"synthetic/{split}/{sid}/mixture.png"
            mixtures[rel] = hashlib.sha256((data / rel).read_bytes()).hexdigest()
            if split.startswith("rq4/"):
                factor, level = split[4:].split("_")
                assert m["scenario"][factor] == level                           # the pinned factor is respected
            if split != "calib":                                                # test-side bank only
                assert not {m["transmission_source"], m["reflection_source"]} & CALIB_ONLY_SOURCES
    assert len(set(seeds)) == len(seeds)                                        # no seed id shared by two images
    assert len(set(mixtures.values())) == len(mixtures)                         # no duplicated image anywhere
    new = [rel for rel in mixtures if rel not in before["files"]]
    assert len(new) == 8 * 2
    for c in RQ4_SEEDS:                                                         # appended parameters are fresh draws
        metas = _metas(data, f"rq4/{c}")
        assert len({(m["theta_deg"], m["azimuth_deg"], m["strength"]) for m in metas.values()}) == 5


def test_manifest_updates_only_the_rq4_counts(topped):
    data, before = topped
    man, old = _manifest(data), before["manifest"]
    assert man["splits"] == {**old["splits"], **{f"rq4/{c}": 5 for c in RQ4_SEEDS}}
    assert list(man["splits"]) == list(old["splits"]) and list(man) == list(old)            # key order kept
    assert {k: v for k, v in man.items() if k != "splits"} == {k: v for k, v in old.items() if k != "splits"}
    for split, n in man["splits"].items():                                                   # counts match the disk
        assert len(_metas(data, split)) == n
    # the file differs from the old one in exactly the eight count lines
    old_lines = json.dumps(old, indent=2).splitlines()
    new_lines = (data / "manifest.json").read_text().splitlines()
    assert len(old_lines) == len(new_lines)
    assert sum(a != b for a, b in zip(old_lines, new_lines)) == 8


# ------------------------------------------------------------------ runs that must change nothing
def test_second_identical_run_is_a_no_op(gen, topped):
    data, _ = topped
    state = (_snapshot(data, mtimes=True), _dirs(data))
    _run(gen, data, "--only-rq4", "--n-rq4", "5")
    assert (_snapshot(data, mtimes=True), _dirs(data)) == state


def test_smaller_n_deletes_nothing(gen, topped):
    data, _ = topped
    state = (_snapshot(data, mtimes=True), _dirs(data))
    for n in ("2", "0"):
        _run(gen, data, "--only-rq4", "--n-rq4", n)
        assert (_snapshot(data, mtimes=True), _dirs(data)) == state
    assert all(_manifest(data)["splits"][f"rq4/{c}"] == 5 for c in RQ4_SEEDS)


def test_only_short_conditions_are_topped_up(gen, topped, tmp_path):
    data, _ = topped
    part = _clone(data, tmp_path)
    for k in (3, 4):                                    # one condition back at 3 images, the others stay at 5
        (part / "synthetic" / "rq4" / "glass_double" / f"{k:04d}").rename(tmp_path / f"moved_{k}")
    state = _snapshot(part)
    _run(gen, part, "--only-rq4", "--n-rq4", "4")
    after = _snapshot(part)
    assert set(after) - set(state) == {f"synthetic/rq4/glass_double/0003/{f}" for f in SAMPLE_FILES}
    assert [k for k, v in state.items() if after[k] != v] == ["manifest.json"]
    assert _manifest(part)["splits"] == {**_manifest(data)["splits"], "rq4/glass_double": 4}
    # … and the re-created 0003 is the image that was there before
    ref = {k: v for k, v in _snapshot(data).items() if k.startswith("synthetic/rq4/glass_double/0003/")}
    assert {k: v for k, v in after.items() if k.startswith("synthetic/rq4/glass_double/0003/")} == ref


# ------------------------------------------------------------------ determinism
def test_stepwise_top_up_equals_one_step_and_a_full_generation(gen, base, tmp_path):
    def rq4(data):
        return {k: v for k, v in _snapshot(data).items() if k.startswith("synthetic/rq4/")}

    one = _clone(base, tmp_path, "one")
    _run(gen, one, "--only-rq4", "--n-rq4", "6")
    two = _clone(base, tmp_path, "two")
    _run(gen, two, "--only-rq4", "--n-rq4", "4")
    _run(gen, two, "--only-rq4", "--n-rq4", "6")
    assert len(rq4(one)) == 8 * 6 * len(SAMPLE_FILES)
    assert rq4(two) == rq4(one) and _manifest(two) == _manifest(one)            # 3 → 6 equals 3 → 4 → 6
    # the full generator (no --only-rq4) with --n-rq4 6 writes the very same RQ4 images …
    full = tmp_path / "full"
    shutil.copytree(base / "external", full / "external")
    _run(gen, full, "--n-calib", "2", "--n-test", "2", "--n-clean", "1", "--n-rq4", "6", "--no-download",
         "--skip-calibration")
    assert rq4(full) == rq4(one)
    # … and its other splits do not depend on --n-rq4
    other = {k: v for k, v in _snapshot(base).items() if k.startswith("synthetic/") and "/rq4/" not in k}
    assert other == {k: v for k, v in _snapshot(full).items() if k.startswith("synthetic/") and "/rq4/" not in k}
    assert _manifest(full)["splits"] == {"calib": 2, "test": 2, "clean": 1, **{f"rq4/{c}": 6 for c in RQ4_SEEDS}}


def test_interrupted_top_up_leaves_no_partial_folder_and_resumes(gen, topped, base, tmp_path, monkeypatch):
    data = _clone(base, tmp_path)
    real_save, calls = gen.save_sample, []

    def flaky(root, sid, sample, meta):
        calls.append(sid)
        if len(calls) == 4:                             # dies half-way through the 4th new sample
            (Path(root) / sid).mkdir(parents=True)
            (Path(root) / sid / "mixture.png").write_bytes(b"partial")
            raise KeyboardInterrupt
        return real_save(root, sid, sample, meta)

    monkeypatch.setattr(gen, "save_sample", flaky)
    with pytest.raises(KeyboardInterrupt):
        _run(gen, data, "--only-rq4", "--n-rq4", "5")
    monkeypatch.undo()
    counts = {c: len(_metas(data, f"rq4/{c}")) for c in RQ4_SEEDS}
    assert sum(counts.values()) == 8 * 3 + 3
    for c, n in counts.items():                         # complete folders only, and the manifest follows the disk
        assert sorted(p.name for p in (data / "synthetic" / "rq4" / c).iterdir()) == [f"{k:04d}" for k in range(n)]
        assert _manifest(data)["splits"][f"rq4/{c}"] == n
    _run(gen, data, "--only-rq4", "--n-rq4", "5")       # the next run finishes the job
    assert _snapshot(data) == _snapshot(topped[0]) and _dirs(data) == _dirs(topped[0])


# ------------------------------------------------------------------ refusals (nothing may be written)
def test_refuses_when_the_existing_images_cannot_be_continued(gen, base, tmp_path):
    def refused(data, *args):
        state = (_snapshot(data, mtimes=True), _dirs(data))
        with pytest.raises(SystemExit) as err:
            _run(gen, data, "--only-rq4", "--n-rq4", "5", *args)
        assert err.value.code not in (0, None)
        assert (_snapshot(data, mtimes=True), _dirs(data)) == state
        return str(err.value.code)

    other_bank = _clone(base, tmp_path, "bank")         # a different source bank would give different images
    (other_bank / "external" / "kodak" / "kodim16.png").rename(tmp_path / "kodim16.png")
    assert "not reproduced" in refused(other_bank)

    gap = _clone(base, tmp_path, "gap")                 # folders must be the contiguous run 0000 … n-1
    (gap / "synthetic" / "rq4" / "texture_smooth" / "0001").rename(tmp_path / "moved_0001")
    assert "contiguous" in refused(gap)

    partial = _clone(base, tmp_path, "partial")         # a numbered folder without meta.json is never overwritten
    (partial / "synthetic" / "rq4" / "glass_single" / "0003").mkdir()
    assert "contiguous" in refused(partial)

    wrong_size = _clone(base, tmp_path, "size")         # image size is checked against the manifest and the images
    state = _snapshot(wrong_size)
    with pytest.raises(SystemExit):
        gen.main(["--data", str(wrong_size), "--size", "48", "--only-rq4", "--n-rq4", "5"])
    (wrong_size / "manifest.json").rename(tmp_path / "manifest.json")
    with pytest.raises(SystemExit):
        gen.main(["--data", str(wrong_size), "--size", "48", "--only-rq4", "--n-rq4", "5"])
    assert _snapshot(wrong_size) == {k: v for k, v in state.items() if k != "manifest.json"}

    with pytest.raises(SystemExit):                     # per-image seed ids would leave the condition's block
        _run(gen, _clone(base, tmp_path, "many"), "--only-rq4", "--n-rq4", "1001")
    with pytest.raises(SystemExit):
        _run(gen, _clone(base, tmp_path, "flags"), "--only-rq4", "--skip-generation")


def test_stale_or_missing_manifest_is_repaired_without_touching_images(gen, topped, tmp_path):
    data = _clone(topped[0], tmp_path)
    good = _manifest(data)
    images = {k: v for k, v in _snapshot(data, mtimes=True).items() if k != "manifest.json"}
    stale = json.loads(json.dumps(good))
    stale["splits"]["rq4/glass_single"] = 99
    (data / "manifest.json").write_text(json.dumps(stale, indent=2))
    _run(gen, data, "--only-rq4", "--n-rq4", "5")
    assert _manifest(data) == good
    (data / "manifest.json").unlink()
    _run(gen, data, "--only-rq4", "--n-rq4", "5")
    assert _manifest(data) == {"size": 32, "splits": {"calib": 2, "test": 2, "clean": 1,
                                                      **{f"rq4/{c}": 5 for c in sorted(RQ4_SEEDS)}}}
    assert {k: v for k, v in _snapshot(data, mtimes=True).items() if k != "manifest.json"} == images
