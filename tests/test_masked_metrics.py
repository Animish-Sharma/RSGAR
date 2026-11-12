"""Masked PSNR / SSIM (Gen-SIRR) and the SIR2 benchmark metrics SI, NCC and LMSE."""

import numpy as np
import pytest

from rsgar.evaluation import metrics as M
from rsgar.evaluation.metrics import (lmse, masked_psnr, masked_ssim, ncc, psnr, reflection_mask, ssim,
                                      structure_index)
from rsgar.utils import luminance


def _noise(shape, seed=0, lo=0.0, hi=1.0):
    return np.random.default_rng(seed).uniform(lo, hi, shape).astype(np.float32)


# ------------------------------------------------------------------ reflection mask
def test_reflection_mask_is_strict_at_five_grey_levels():
    t = np.full((4, 4, 3), 100, np.uint8)
    i = t.copy()
    i[0, 0, 1] = 105          # exactly 5 levels: not "> 5/255"
    i[1, 1, 2] = 106          # 6 levels in one channel: in the mask
    i[2, 2] = 94              # -6 levels in all channels: in the mask (absolute difference)
    for dtype in (np.float32, np.float64):
        m = reflection_mask(i.astype(dtype) / 255, t.astype(dtype) / 255)
        assert m.dtype == bool and m.shape == (4, 4)
        assert sorted(zip(*np.nonzero(m))) == [(1, 1), (2, 2)]
    assert M.REFLECTION_MASK_THR == pytest.approx(5 / 255)
    # 2-D images and a custom threshold
    g = np.zeros((3, 3))
    h = g.copy()
    h[0, 0] = 0.3
    assert reflection_mask(h, g, threshold=0.2).sum() == 1 and reflection_mask(h, g, threshold=0.4).sum() == 0


# ------------------------------------------------------------------ masked PSNR / SSIM
def test_masked_psnr_closed_form_ignores_pixels_outside_the_mask():
    t = np.full((32, 32, 3), 0.5)
    i = t.copy()
    i[:16] += 0.2                                  # reflection in the top half only
    out = t.copy()
    out[:16] += 0.1                                # error 0.1 inside the mask  -> MSE 1e-2 -> 20 dB
    out[16:] += 0.4                                # large error outside the mask must not count
    assert masked_psnr(out, t, i) == pytest.approx(20.0, abs=1e-9)
    assert psnr(out, t) < 12.0
    # the input-unchanged row: error 0.2 inside the mask
    assert masked_psnr(i, t, i) == pytest.approx(10 * np.log10(1 / 0.04), abs=1e-9)
    # a perfect restoration hits the MSE floor of psnr()
    assert masked_psnr(t, t, i) == pytest.approx(100.0, abs=1e-9)


def test_masked_metrics_equal_global_ones_for_a_full_mask():
    t = _noise((48, 56, 3), 1, 0.3, 0.6)
    i = t + 0.25                                   # every pixel differs by more than 5/255
    out = np.clip(t + np.random.default_rng(2).normal(0, 0.05, t.shape), 0, 1).astype(np.float32)
    assert reflection_mask(i, t).all()
    assert masked_psnr(out, t, i) == pytest.approx(psnr(out, t), abs=1e-9)
    assert masked_ssim(out, t, i) == pytest.approx(ssim(out, t), abs=1e-6)
    # ... and with an explicit mask they equal the masked psnr()/ssim() of the module
    i2 = t.copy()
    i2[10:30, 5:40] += 0.3
    m = reflection_mask(i2, t)
    assert 0 < m.sum() < m.size
    assert masked_psnr(out, t, i2) == pytest.approx(psnr(out, t, m), abs=1e-9)
    assert masked_ssim(out, t, i2) == pytest.approx(ssim(out, t, m), abs=1e-6)


def test_masked_metrics_are_nan_for_an_empty_mask():
    t = _noise((24, 24, 3), 3)
    out = np.clip(t + 0.1, 0, 1)
    assert np.isnan(masked_psnr(out, t, t)) and np.isnan(masked_ssim(out, t, t))
    # differences of at most 5 grey levels do not open the mask
    i = np.clip(t + 5.0 / 255.0, 0, 1)
    assert np.isnan(masked_psnr(out, t, i))
    # min_pixels: a mask smaller than the requested minimum is treated as empty
    i = t.copy()
    i[0, 0] = np.where(t[0, 0] > 0.5, t[0, 0] - 0.3, t[0, 0] + 0.3)
    assert np.isfinite(masked_psnr(out, t, i)) and np.isfinite(masked_ssim(out, t, i))
    assert np.isnan(masked_psnr(out, t, i, min_pixels=2)) and np.isnan(masked_ssim(out, t, i, min_pixels=2))


def test_masked_psnr_threshold_changes_the_region():
    t = np.full((20, 20, 3), 0.4)
    i = t.copy()
    i[:10] += 0.03                                 # weak reflection (7.65 grey levels)
    i[10:] += 0.30                                 # strong reflection
    out = t.copy()
    out[:10] += 0.01
    out[10:] += 0.10
    both = masked_psnr(out, t, i)
    strong = masked_psnr(out, t, i, threshold=0.1)
    assert both == pytest.approx(10 * np.log10(1 / ((1e-4 + 1e-2) / 2)), abs=1e-9)
    assert strong == pytest.approx(20.0, abs=1e-9)


def test_masked_metrics_reward_removal_inside_the_mask(contaminated_samples):
    s = contaminated_samples[0]
    i, t = s["mixture"], s["transmission"]
    half = (0.5 * (i + t)).astype(np.float32)          # half of the reflection removed
    assert masked_psnr(half, t, i) == pytest.approx(masked_psnr(i, t, i) + 20 * np.log10(2), abs=1e-3)
    assert masked_ssim(half, t, i) > masked_ssim(i, t, i)
    assert masked_ssim(t, t, i) == pytest.approx(1.0, abs=1e-6)
    assert masked_psnr(i, t, i) <= psnr(i, t) + 1e-9      # the mask keeps the contaminated pixels only


# ------------------------------------------------------------------ NCC
def test_ncc_closed_forms():
    y = _noise((40, 40), 4)
    assert ncc(0.3 * y + 0.2, y) == pytest.approx(1.0, abs=1e-6)       # gain and offset invariant
    assert ncc(1.0 - y, y) == pytest.approx(-1.0, abs=1e-6)
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[1.0, 3.0], [2.0, 4.0]])                              # centred: (-1.5,.5,-.5,1.5) vs (-1.5,-.5,.5,1.5)
    assert ncc(b, a) == pytest.approx(4.0 / 5.0, abs=1e-9)
    assert ncc(np.array([[1.0, -1.0], [-1.0, 1.0]]), np.array([[1.0, 1.0], [-1.0, -1.0]])) == pytest.approx(0.0, abs=1e-9)
    rgb = _noise((32, 32, 3), 5)
    assert ncc(rgb, rgb) == pytest.approx(1.0, abs=1e-6)
    assert ncc(0.5 * rgb, rgb) == pytest.approx(ncc(luminance(0.5 * rgb), luminance(rgb)), abs=1e-6)


# ------------------------------------------------------------------ structure index
def test_structure_index_closed_forms():
    y = _noise((64, 64), 6).astype(np.float64)
    var = float(np.var(y))
    c = M.SI_C
    assert c == pytest.approx(9e-4)
    assert structure_index(y, y) == pytest.approx(1.0, abs=1e-9)
    assert structure_index(y, y, local=False) == pytest.approx(1.0, abs=1e-12)
    # offset invariance: SSIM's luminance term is left out
    assert structure_index(y + 0.3, y) == pytest.approx(1.0, abs=1e-6)
    assert structure_index(y + 0.3, y, local=False) == pytest.approx(1.0, abs=1e-9)
    assert ssim(y + 0.3, y) < 0.9
    # global form: SI(a*y + b, y) = (2 a var + c) / ((1 + a^2) var + c)
    for a in (0.5, 2.0, -1.0):
        want = (2 * a * var + c) / ((1 + a * a) * var + c)
        assert structure_index(a * y + 0.1, y, local=False) == pytest.approx(want, abs=1e-9)
    assert structure_index(-y, y) < -0.9
    # symmetric in its two arguments, and a constant estimate scores c / (var + c) locally in (0, 1)
    x = np.clip(y + np.random.default_rng(7).normal(0, 0.1, y.shape), 0, 1)
    assert structure_index(x, y) == pytest.approx(structure_index(y, x), abs=1e-12)
    assert structure_index(np.full_like(y, 0.5), y, local=False) == pytest.approx(c / (var + c), abs=1e-9)


def test_structure_index_mask_and_colour():
    rgb = _noise((48, 48, 3), 8)
    x = np.clip(rgb + np.random.default_rng(9).normal(0, 0.08, rgb.shape), 0, 1).astype(np.float32)
    assert structure_index(x, rgb) == pytest.approx(structure_index(luminance(x), luminance(rgb)), abs=1e-9)
    full = np.ones((48, 48), bool)
    assert structure_index(x, rgb, mask=full) == pytest.approx(structure_index(x, rgb), abs=1e-12)
    assert structure_index(x, rgb, mask=full, local=False) == pytest.approx(structure_index(x, rgb, local=False), abs=1e-12)
    tiny = np.zeros((48, 48), bool)
    tiny[:3, :3] = True
    assert np.isnan(structure_index(x, rgb, mask=tiny)) and np.isnan(structure_index(x, rgb, mask=tiny, local=False))
    # a region that is restored perfectly scores higher than the damaged remainder
    half = np.zeros((48, 48), bool)
    half[:, :24] = True
    y = x.copy()
    y[:, :24] = rgb[:, :24]
    assert structure_index(y, rgb, mask=half) > structure_index(y, rgb, mask=~half)


# ------------------------------------------------------------------ LMSE
def test_lmse_hand_computed_single_patch():
    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    x = np.array([[1.0, 0.0], [0.0, 0.0]])       # alpha = <y,x>/<x,x> = 1 -> error 4 + 9 + 16 = 29 of 30
    assert lmse(x, y) == pytest.approx(29.0 / 30.0, abs=1e-12)
    x2 = np.array([[2.0, 2.0], [2.0, 2.0]])      # alpha = 20/16 -> error 30 - 20^2/16 = 5 of 30
    assert lmse(x2, y) == pytest.approx(5.0 / 30.0, abs=1e-12)
    assert lmse(np.zeros((2, 2)), y) == pytest.approx(1.0, abs=1e-12)       # no estimate energy: alpha = 0
    assert np.isnan(lmse(y, np.zeros((2, 2))))                              # no reference energy


def test_lmse_closed_forms_and_invariances():
    y = _noise((64, 80), 10, 0.1, 0.9)
    assert lmse(y, y) == pytest.approx(0.0, abs=1e-12)
    assert lmse(0.37 * y, y) == pytest.approx(0.0, abs=1e-9)                # invariant to a gain ...
    assert lmse(np.clip(y + 0.3, 0, 2), y) > 1e-3                           # ... but not to an offset
    assert lmse(np.zeros_like(y), y) == pytest.approx(1.0, abs=1e-12)
    # the gain is local: a different gain in every 20x20 block costs nothing when the patches are the blocks
    gain = np.kron(np.random.default_rng(11).uniform(0.5, 1.5, (4, 4)), np.ones((20, 20)))
    y2 = _noise((80, 80), 12, 0.1, 0.9)
    assert lmse(gain * y2, y2, window=20, step=20) == pytest.approx(0.0, abs=1e-9)
    assert lmse(gain * y2, y2, window=80, step=80) > 1e-3                   # one global gain cannot absorb it
    assert lmse(gain * y2, y2) > 0                                          # default patches straddle the blocks
    # range and colour handling
    x = np.clip(y + np.random.default_rng(13).normal(0, 0.1, y.shape), 0, 1)
    assert 0.0 < lmse(x, y) < 1.0
    rgb, noisy = _noise((40, 40, 3), 14), _noise((40, 40, 3), 15)
    assert lmse(noisy, rgb) == pytest.approx(lmse(luminance(noisy), luminance(rgb)), abs=1e-12)
    with pytest.raises(ValueError):
        lmse(np.zeros((8, 8)), np.zeros((8, 9)))


def test_lmse_matches_reference_loop():
    """The vectorised patch sums against a direct transcription of Grosse et al.'s reference loop."""
    y = _noise((53, 47), 16)
    x = np.clip(y + np.random.default_rng(17).normal(0, 0.2, y.shape), 0, 1)
    y, x = y.astype(np.float64), x.astype(np.float64)
    ssq = total = 0.0
    for r in range(0, 53 - 20 + 1, 10):
        for c in range(0, 47 - 20 + 1, 10):
            yc, xc = y[r:r + 20, c:c + 20], x[r:r + 20, c:c + 20]
            alpha = np.sum(yc * xc) / np.sum(xc ** 2) if np.sum(xc ** 2) > 1e-5 else 0.0
            ssq += np.sum((yc - alpha * xc) ** 2)
            total += np.sum(yc ** 2)
    assert lmse(x, y) == pytest.approx(ssq / total, rel=1e-10)


def test_sir2_metrics_degrade_monotonically(clean_image):
    rng = np.random.default_rng(0)
    vals = []
    for s in (0.01, 0.05, 0.15):
        x = np.clip(clean_image + rng.normal(0, s, clean_image.shape), 0, 1).astype(np.float32)
        vals.append((structure_index(x, clean_image), ncc(x, clean_image), lmse(x, clean_image)))
    v = np.array(vals)
    assert np.all(np.diff(v[:, 0]) < 0) and np.all(np.diff(v[:, 1]) < 0) and np.all(np.diff(v[:, 2]) > 0)
    assert structure_index(clean_image, clean_image) == pytest.approx(1.0, abs=1e-9)
    assert lmse(clean_image, clean_image) == pytest.approx(0.0, abs=1e-9)
