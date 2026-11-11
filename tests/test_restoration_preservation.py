"""Identity preservation on clean images and improvement over the uniform baseline."""

import numpy as np
import pytest

from rsgar import RSGAR
from rsgar.evaluation import epi, psnr, ssim
from rsgar.preprocessing import srgb_to_linear
from rsgar.restoration import pyramid_blend, uniform_restore, variational_restore
from rsgar.utils import dx, dy, screened_poisson


@pytest.fixture(scope="module")
def model():
    return RSGAR()


def test_variational_solver_is_identity_when_severity_is_zero(clean_image):
    lin = srgb_to_linear(clean_image)
    z = np.zeros(lin.shape[:2], np.float32)
    out = variational_restore(lin, z, np.zeros_like(lin))
    assert np.max(np.abs(out - lin)) < 1e-4


def test_pyramid_blend_reproduces_inputs(clean_image):
    w1 = np.ones(clean_image.shape[:2], np.float32)
    w0 = np.zeros_like(w1)
    out = pyramid_blend([clean_image, clean_image * 0.5], [w1, w0], levels=5)
    assert np.max(np.abs(out - clean_image)) < 1e-4
    rng = np.random.default_rng(0)
    w = rng.uniform(0, 1, w1.shape).astype(np.float32)
    out2 = pyramid_blend([clean_image, clean_image], [w, 1 - w], levels=5)
    assert np.max(np.abs(out2 - clean_image)) < 1e-4


def test_screened_poisson_reconstructs_exact_gradients(clean_image):
    u = srgb_to_linear(clean_image)
    rec = screened_poisson(dx(u), dy(u), u, 1e-3)
    assert np.max(np.abs(rec - u)) < 1e-4


def test_rsgar_identity_on_clean_image_when_severity_is_zero(model, scenes):
    """Spec: clean input with S(x)≈0 → PSNR > 42 dB and EPI > 0.98, while the uniform baseline degrades it."""
    for name in ("rocket", "coffee", "astronaut", "dead_leaves"):
        img = scenes[name]
        r = model.restore(img, severity_override=np.zeros(img.shape[:2], np.float32))
        assert psnr(r.restored, img) > 42.0, name
        assert epi(r.restored, img) > 0.98, name
        u = uniform_restore(img, lam=0.005)
        assert psnr(u, img) < psnr(r.restored, img) - 6.0, name
        assert epi(u, img) < epi(r.restored, img), name


def test_rsgar_full_pipeline_preserves_in_focus_clean_images(model, scenes):
    """End-to-end (estimated S) on clean, in-focus scenes: median PSNR above 42 dB."""
    vals = []
    for name in ("rocket", "coffee", "astronaut", "motorcycle", "dead_leaves"):
        img = scenes[name]
        vals.append(psnr(model.restore(img).restored, img))
    assert np.median(vals) > 42.0, vals


def test_rsgar_improves_over_uniform_baseline(model, contaminated_samples):
    """ΔPSNR, ΔSSIM and ΔEPI of RSGAR over the uniform baseline are positive on contaminated images."""
    d_psnr, d_ssim, d_epi = [], [], []
    for s in contaminated_samples:
        t, i = s["transmission"], s["mixture"]
        out = model.restore(i).restored
        u = uniform_restore(i, lam=0.005)
        d_psnr.append(psnr(out, t) - psnr(u, t))
        d_ssim.append(ssim(out, t) - ssim(u, t))
        d_epi.append(epi(out, t) - epi(u, t))
    assert np.mean(d_psnr) > 0 and np.mean(d_ssim) > 0 and np.mean(d_epi) > 0, (d_psnr, d_ssim, d_epi)


def test_uniform_baseline_is_identity_without_regularisation(clean_image):
    out = uniform_restore(clean_image, lam=0.0, iters=5)
    assert psnr(out, clean_image) > 50.0
