r"""Published classical baseline: Li & Brown, *Single Image Layer Separation using
Relative Smoothness*, CVPR 2014 -- defaults matched to the authors' released code.

Model
-----
The observation is the sum of a sharp background (transmission) layer and a
smoother (defocused) reflection layer, :math:`I = T + R`.  Gradients of
:math:`T` follow a long-tailed (sparse) distribution, gradients of :math:`R` a
narrow Gaussian.  The paper writes the negative log of its long-tailed
likelihood as a two-region truncated quadratic
:math:`\rho(x) = \min\{x^2 / k,\ 1\}` and puts a quadratic penalty on the
Laplacian of :math:`R = I - T` (paper Eq. 5 / Eq. 11):

.. math::
    \min_T \sum_i \sum_{j=1,2} \rho\big((f_j * T)_i\big)
        + \lambda \big((f_3 * T)_i - (f_3 * I)_i\big)^2
    \quad \text{s.t.}\quad 0 \le T_i \le I_i ,

with :math:`f_1, f_2` the horizontal / vertical first differences and
:math:`f_3` the 5-point Laplacian.  It is solved by half-quadratic splitting
(paper Sec. 3.2, Algorithm 1): threshold the gradients of :math:`T` (g-update,
Eq. 7), solve a linear system by FFT (Eq. 8), fix the free additive constant and
clip to the box (Eq. 9), multiply :math:`\beta` by :math:`\eta`, repeat.

Released code that the defaults follow
--------------------------------------
* Archive: https://yu-li.github.io/paper/li_cvpr14_layer.zip -- the "Code" link
  of the CVPR 2014 entry on the first author's page https://yu-li.github.io/
  (the paper's footnote points to the older address
  ``http://www.comp.nus.edu.sg/~liyu1988/``).  Retrieved 2026-11-11, 1 112 911
  bytes, SHA-256
  ``38f2b44abb075bb93f641e9a86e696438b86c375ee934b05896251fa76cc8cd3``.
* Files read: ``demo.m``, ``septRelSmo.m`` (the reflection
  / general layer-separation routine), ``Intrinsic_Relsmo.m`` (the intrinsic
  image variant, not used here), ``readme.txt`` ("Demo code for "Single Image
  Layer Separation using Relative Smoothness" (CVPR 2014) by Yu Li").
* The archive is also named as the source of the third-party Python port
  https://github.com/acampillos/Single-Image-Reflection-Removal (not used).

The lines below are quoted verbatim (trailing blanks removed); ``Lnn`` is the
line number in the file.

``demo.m`` -- input range, :math:`\lambda`, bounds, display scaling::

    L15  I2 = im2double(imread('reflection_in.jpg'));
    L16  [H W D] = size(I2);
    L17  [LB LR] = septRelSmo(I2, 50, zeros(H,W,D), I2);
    L20  subplot 132, imshow(LB*2), title('background');
    L21  subplot 133, imshow(LR*2), title('reflection');

``septRelSmo.m`` -- signature and initialisation::

    L2   function [L1 L2] = septRelSmo(I,lambda,lb,hb,L1_0)
    L11  if ~exist('I0','var')
    L12      L1_0 = I;
    L13  end

``septRelSmo.m`` -- derivative filters and transfer functions::

    L18  f1 = [1, -1];
    L19  f2 = [1; -1];
    L20  f3 = [0, -1, 0;
    L21        -1, 4, -1;
    L22        0, -1, 0];
    L25  otfFx = psf2otf(f1,sizeI2D);
    L26  otfFy = psf2otf(f2,sizeI2D);
    L27  otfL = psf2otf(f3,sizeI2D);
    L29  Normin1 = repmat(abs(otfL),[1,1,D]).^2.*fft2(I);
    L30  Denormin1 = abs(otfL).^2 ;
    L31  Denormin2 = abs(otfFx).^2 + abs(otfFy ).^2;

``septRelSmo.m`` -- stabiliser, :math:`\beta` schedule, iteration count::

    L38  eps = 1e-16;
    L39  L1 = L1_0;
    L41  thr = 0.05;
    L43  for i = 1:3
    L45      beta = 2^(i-1)/thr;
    L46      Denormin   = lambda*Denormin1 + beta*Denormin2;

``septRelSmo.m`` -- g-update (the thresholding rule)::

    L49      gFx = -imfilter(L1,f1,'circular');
    L50      gFy = -imfilter(L1,f2,'circular');
    L51      %gL = imfilter(L1,f3,'circular');
    L52      t = repmat(sum(abs(gFx),3)<1/beta,[1 1 D]);
    L53      gFx(t) = 0;
    L54      t = repmat(sum(abs(gFy),3)<1/beta,[1 1 D]);
    L55      gFy(t) = 0;

``septRelSmo.m`` -- linear solve::

    L60      Normin2 = [gFx(:,end,:) - gFx(:, 1,:), -diff(gFx,1,2)];
    L61      Normin2 = Normin2 + [gFy(end,:,:) - gFy(1, :,:); -diff(gFy,1,1)];
    L62      FL1 = (lambda*Normin1 + beta*fft2(Normin2))./(Denormin+eps);
    L63      L1 = real(ifft2(FL1));

``septRelSmo.m`` -- normalisation, clipping, second layer::

    L66      for c = 1:D
    L67          L1t = L1(:,:,c);
    L68          for k = 1:500
    L69          dt = (sum(L1t(L1t<lb(:,:,c)) )+ sum(L1t(L1t>hb(:,:,c)) ))*2/numel(L1t);
    L70          L1t = L1t-dt;
    L71          if abs(dt)<1/numel(L1t)
    L72              break;
    L73          end
    L74          end
    L75          L1(:,:,c) = L1t;
    L76      end
    L77      t = L1<lb;
    L78      L1(t) = lb(t);
    L79      t = L1>hb;
    L80      L1(t) = hb(t);
    L83      L2 = I-L1;

What the released code does, item by item
-----------------------------------------
=================  ==========================================================
item               released code
=================  ==========================================================
input              ``im2double(imread(.jpg))``: display-encoded (sRGB) values
                   in ``[0, 1]``; **no** gamma linearisation
:math:`\lambda`    50 (``demo.m`` L17; the paper's Fig. 2 calls 100 "an
                   appropriate choice" on a synthesised case)
:math:`\beta`      ``2^(i-1)/0.05`` = 20, 40, 80 -- start 20, factor 2
iterations         3 (``for i = 1:3``), no other stopping rule
filters            :math:`f_1, f_2`: circular **forward** differences (see
                   below); :math:`f_3`: 5-point Laplacian, used only through
                   :math:`|\mathcal F(f_3)|^2` (L51, its g-update, is commented
                   out)
boundary           circular (``imfilter(...,'circular')``, ``psf2otf``, FFT)
thresholding       a gradient is set to zero in **all colour channels** of a
                   pixel where the **sum over channels of** :math:`|g|` is
                   ``< 1/beta``; x and y separately.  Not Eq. 7 of the paper
                   (:math:`g^2 > 1/\beta`, per value)
solve              Eq. 8 per channel, :math:`\tau` = ``eps`` = 1e-16
normalisation      per channel, at most 500 steps
                   ``L1t = L1t - dt`` with ``dt = 2/n * (sum of the values
                   below lb + sum of the values above hb)``, stopping when
                   ``|dt| < 1/n`` (``n`` = pixels per channel)
clipping           element-wise to ``[lb, hb] = [0, I]`` after each iteration
output             ``LB = L1`` and ``LR = I - L1``, returned without rescaling;
                   only the *figure* shows ``LB*2`` and ``LR*2``
=================  ==========================================================

*Filters.*  ``imfilter`` correlates and centres a ``1 x 2`` kernel on its first
element, so ``-imfilter(L1,[1,-1],'circular')`` is ``L1(x+1) - L1(x)``;
``Normin2`` is the matching adjoint ``g(x-1) - g(x)``; ``psf2otf([1,-1])`` has
:math:`|\cdot|^2 = 2 - 2\cos\omega`.  These are :func:`_dx`, :func:`_dxT` and
:func:`_otf_sq` of this module, which were already written that way.

*Normalisation.*  With ``lb = 0`` the first sum is the gradient of Eq. 9 for the
lower bound.  The second sum adds the **values** above the upper bound, not
their excess ``L1t - hb`` that Eq. 9 calls for (``Intrinsic_Relsmo.m`` L76 does
subtract the bound, there on the lower side:
``dt = (sum(Rt(Rt>0)) + sum(Rt(Rt<log(1/256)) - log(1/256)))/numel(Rt);``).
An upper-bound violation therefore weighs far more than Eq. 9 gives it, the
loop settles at a lower constant, and the background comes out darker: on the
authors' ``reflection_in.jpg`` the mean of ``LB`` is 0.226 against 0.416 for
the input, which is why the demo displays ``LB*2``.  ``normalization="eq9"``
selects the exact minimiser of Eq. 9 instead.

Defaults and options of this module
-----------------------------------
=================  ==========  ===============================================
parameter          default     meaning / other values
=================  ==========  ===============================================
``lam``            50          :math:`\lambda` (``demo.m`` L17)
``beta0``          20          first :math:`\beta` (``2^0/thr``, L41/L45)
``eta``            2           growth of :math:`\beta` per iteration (L45)
``iters``          3           outer iterations (L43)
``tau``            1e-16       denominator stabiliser (L38)
``threshold``      released    ``"released"``: L52-L55, zero where
                               :math:`\sum_c |g_c| < 1/\beta`, all channels
                               together.  ``"magnitude"``: zero where
                               :math:`|g| \le 1/\beta`, each channel on its
                               own (this module's default before the released
                               code was read).  ``"eq7"``: the paper's printed
                               Eq. 7, zero where :math:`g^2 \le 1/\beta`, each
                               channel on its own
``domain``         srgb        ``"srgb"``: solve on the encoded values, as the
                               demo does.  ``"linear"``: linearise first, solve,
                               re-encode (project variant)
``normalization``  auto        ``"released"``: the loop of L66-L76.  ``"eq9"``:
                               exact minimiser of the paper's Eq. 9 (bisection).
                               ``"auto"``: ``"released"`` with
                               ``threshold="released"``, ``"eq9"`` with the two
                               earlier rules, which always ran with it
=================  ==========  ===============================================

With no keyword at all the call is therefore the released routine end to end.
``"auto"`` exists so that a caller who still passes the earlier explicit
settings (``lam=100, iters=4, threshold="magnitude", domain="linear"``, as the
``li_brown`` block of the project configuration did) keeps the earlier output
bit for bit instead of silently getting a mixture of the two variants.

:data:`RELEASED_PARAMS` holds the released settings with every option spelled
out; :data:`LEGACY_PARAMS` holds the defaults this module had before it was
matched to the released code
(``lam=100, iters=4, threshold="magnitude", domain="linear",
normalization="eq9"``) and reproduces the earlier outputs exactly.

What was changed to match the released code
-------------------------------------------
1. ``lam`` 100 -> 50.
2. ``iters`` 4 -> 3 (:math:`\beta` = 20, 40, 80; 160 is no longer visited).
3. ``threshold``: new rule ``"released"`` (channel-summed :math:`|g|`, strict
   ``<``) is the default.  The former default ``"magnitude"`` (per channel,
   ``<=``) was described as "the rule the released demo uses as far as
   recalled"; the released rule is a magnitude rule, as recalled, but it couples
   the channels.  ``"magnitude"`` and ``"eq7"`` keep their exact former meaning.
4. ``domain`` ``"linear"`` -> ``"srgb"``.
5. Normalisation: new keyword ``normalization``.  The released loop
   (``"released"``) is what the default call uses; the former exact Eq. 9
   solver is ``"eq9"`` and stays attached to ``"magnitude"`` and ``"eq7"``
   unless ``normalization`` is given.

Measured effect (40 images of the calibration split, every third one; mean PSNR
in dB against the true transmission, whole image / low / medium / high true
severity; input 28.37 / 41.52 / 22.83 / 13.88):

* released settings (the default): 18.53 / 19.10 / 21.34 / 19.07
* released, ``normalization="eq9"``: 20.29 / 21.97 / 23.30 / 18.65
* released, ``threshold="eq7"``, ``normalization="released"``:
  11.66 / 10.94 / 11.87 / 14.58
* :data:`LEGACY_PARAMS`: 20.07 / 20.88 / 22.91 / 19.16
* :data:`LEGACY_PARAMS` with ``threshold="eq7"``: 14.93 / 14.49 / 15.85 / 17.05

The released settings remove about as much in high-severity regions as the
earlier ones and lose about 1.5 dB elsewhere, mostly through the darker
normalisation (mean brightness error -0.072 against -0.033).

Knowing differences that remain
-------------------------------
* *DC term.*  At zero frequency the released division is (rounding noise of
  ``sum(Normin2)``) / ``1e-16``, an arbitrary constant that the normalisation
  loop then absorbs only up to its loose stopping rule.  This module sets the
  DC term to zero (the exact value of the numerator) so that results are
  deterministic.  Measured against a line-by-line NumPy transliteration that
  keeps the noisy DC term (``reflection_in.jpg`` and five calibration images):
  the backgrounds differ by 4e-6 to 9e-4 at most; with the DC term zeroed in
  the transliteration too, by less than 1e-12.
* *Normalisation loop.*  The recursion, the 500-step cap and the stopping rule
  are the released ones, but it is evaluated on sorted values instead of by
  re-scanning the image (:func:`released_normalization`; same iterates up to
  rounding).  The cap matters: on 15 calibration images 46 % of the 135
  per-channel loops ran all 500 steps without meeting ``|dt| < 1/n``.
* *No MATLAB run.*  Neither MATLAB nor Octave was available.  The default was
  checked against a line-by-line NumPy transliteration of ``septRelSmo.m``
  (kept in ``tests/test_li_brown.py``), not against MATLAB output.
* *Display gain.*  :func:`li_brown_restore` returns ``LB`` as ``septRelSmo``
  returns it.  The ``*2`` of ``demo.m`` L20 is treated as figure-only and is
  not applied.
* *Input conversion.*  The project's ``to_float`` is used: float32 instead of
  ``im2double``'s float64 (differences below 1e-7), and a 2-D grey image is
  replicated to three channels, for which the channel sum is :math:`3|g|`.
  :func:`separate_layers` on a 2-D array is the released ``D = 1`` behaviour.
* *Bounds and start.*  ``lb = 0``, ``hb = I`` and ``L1_0 = I`` are fixed, as in
  the demo call (L11 tests the non-existent variable ``I0``, so the released
  routine always starts from ``I`` too).
* ``rfft2`` on the real input replaces ``fft2`` (same solution), and the output
  is clipped to ``[0, 1]`` and cast to float32 (no effect on the values, since
  ``0 <= LB <= I <= 1``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy import fft as sfft

from ..preprocessing import linear_to_srgb, srgb_to_linear, to_float
from ..utils import _fft_workers

THRESHOLD_RULES = ("released", "magnitude", "eq7")
NORMALIZATIONS = ("auto", "released", "eq9")
DOMAINS = ("srgb", "linear")

# Settings of the authors' released demo (demo.m / septRelSmo.m), every option explicit.  The defaults of
# this module are these, with normalization="auto" resolving to "released" for threshold="released".
RELEASED_PARAMS = {"lam": 50.0, "beta0": 20.0, "eta": 2.0, "iters": 3, "tau": 1e-16,
                   "threshold": "released", "domain": "srgb", "normalization": "released"}
# Defaults of this module before it was matched to the released code (paper-only reimplementation).
LEGACY_PARAMS = {"lam": 100.0, "beta0": 20.0, "eta": 2.0, "iters": 4, "tau": 1e-16,
                 "threshold": "magnitude", "domain": "linear", "normalization": "eq9"}


@dataclass
class LiBrownConfig:
    lam: float = 50.0             # lambda: weight of the Gaussian (Laplacian) smoothness term on R = I - T
    beta0: float = 20.0           # initial half-quadratic weight (released: 2^0 / 0.05)
    eta: float = 2.0              # growth factor of beta per outer iteration
    iters: int = 3                # outer iterations (released: for i = 1:3)
    tau: float = 1e-16            # denominator stabiliser of Eq. 8
    threshold: str = "released"   # released (sum_c |g_c| < 1/beta -> 0) | magnitude (per channel) | eq7 (as printed)
    domain: str = "srgb"          # srgb (as the demo) | linear
    normalization: str = "auto"   # released (loop of septRelSmo.m) | eq9 (exact minimiser of Eq. 9) | auto


def resolve_normalization(normalization: str, threshold: str) -> str:
    """``"auto"`` -> ``"released"`` for the released threshold rule, ``"eq9"`` for ``"magnitude"`` / ``"eq7"``."""
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"li_brown: unknown normalization '{normalization}'")
    if normalization != "auto":
        return normalization
    return "released" if threshold == "released" else "eq9"


def _dx(u: np.ndarray) -> np.ndarray:
    """Circular forward difference along x (``-imfilter(u, [1, -1], 'circular')`` of the released code)."""
    return np.roll(u, -1, axis=1) - u


def _dy(u: np.ndarray) -> np.ndarray:
    return np.roll(u, -1, axis=0) - u


def _dxT(p: np.ndarray) -> np.ndarray:
    """Adjoint of :func:`_dx` under circular boundary conditions (one half of ``Normin2``)."""
    return np.roll(p, 1, axis=1) - p


def _dyT(p: np.ndarray) -> np.ndarray:
    return np.roll(p, 1, axis=0) - p


def _otf_sq(shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """``sum_j |F(f_j)|^2`` and ``|F(f_3)|^2`` on the half-spectrum grid of ``rfft2``.

    With circular differences :math:`|\\mathcal F(f_1)|^2 + |\\mathcal F(f_2)|^2 =
    4 - 2\\cos\\omega_x - 2\\cos\\omega_y` and the 5-point Laplacian has the (real)
    transfer function :math:`\\pm(4 - 2\\cos\\omega_x - 2\\cos\\omega_y)`.
    """
    h, w = shape
    wy = 2.0 * np.pi * np.fft.fftfreq(h)
    wx = 2.0 * np.pi * np.fft.rfftfreq(w)
    grad = (2.0 - 2.0 * np.cos(wy))[:, None] + (2.0 - 2.0 * np.cos(wx))[None, :]
    return grad, grad ** 2


def threshold_gradients(g: np.ndarray, beta: float, rule: str = "released") -> np.ndarray:
    """g-update: zero the small entries of the gradient field ``g`` (``H x W x C``) in place and return it.

    * ``"released"`` -- ``septRelSmo.m`` L52-L55: where the sum over channels of ``|g|`` is ``< 1/beta``,
      the gradient is zeroed in every channel; elsewhere every channel is kept.
    * ``"magnitude"`` -- per value, zero where ``|g| <= 1/beta``.
    * ``"eq7"`` -- per value, zero where ``g^2 <= 1/beta`` (paper Eq. 7 as printed).
    """
    if rule == "released":
        g[np.abs(g).sum(axis=2) < 1.0 / beta] = 0.0
    elif rule == "magnitude":
        g[np.abs(g) <= 1.0 / beta] = 0.0
    elif rule == "eq7":
        g[np.abs(g) <= float(np.sqrt(1.0 / beta))] = 0.0
    else:
        raise ValueError(f"li_brown: unknown threshold rule '{rule}'")
    return g


def solve_transmission(data_hat: np.ndarray, gx: np.ndarray, gy: np.ndarray, beta: float, lam: float,
                       grad_sq: np.ndarray, lap_sq: np.ndarray, tau: float = 1e-16) -> np.ndarray:
    """T-update of Eq. 8 for fixed auxiliary gradients (channels batched on the last axis).

    ``data_hat`` is :math:`\\lambda\\,|\\mathcal F(f_3)|^2\\,\\mathcal F(I)` on the ``rfft2`` grid.  The
    returned array has zero mean per channel (the additive constant is fixed by
    the normalisation step); it satisfies the normal equations
    :math:`\\beta\\sum_j F_j^\\top(F_j T - g^j) + \\lambda F_3^\\top F_3 (T - I) = 0`.
    """
    h, w = gx.shape[:2]
    workers = _fft_workers()
    num = beta * sfft.rfft2(_dxT(gx) + _dyT(gy), axes=(0, 1), workers=workers) + data_hat
    sol = num / (beta * grad_sq + lam * lap_sq + tau)
    sol[0, 0, ...] = 0.0
    return sfft.irfft2(sol, s=(h, w), axes=(0, 1), workers=workers)


def released_normalization(t: np.ndarray, lb: np.ndarray, ub: np.ndarray, max_iter: int = 500) -> np.ndarray:
    """The "normalize L1" loop of ``septRelSmo.m`` (L67-L74) for one channel; returns the shifted copy.

    Released recursion: ``dt = 2/n * (sum of the values below lb + sum of the values above ub)``,
    ``L1t = L1t - dt``, stop after the step for which ``|dt| < 1/n``, at most ``max_iter`` steps.  The
    upper-bound term uses the values themselves, not their excess over ``ub`` (see the module docstring).

    The released loop re-scans the image at every step and often runs all 500 steps.  The same recursion
    is evaluated here on the accumulated shift ``s`` (``L1t = t + s``): the values below ``lb`` are those
    with ``t - lb < -s`` and the values above ``ub`` those with ``t - ub > -s``, so each step is two
    binary searches in sorted arrays with prefix sums.  Step count and stopping rule are unchanged.
    """
    t = np.asarray(t, dtype=np.float64)
    tv = t.ravel()
    n = tv.size
    a = tv - np.broadcast_to(np.asarray(lb, dtype=np.float64), t.shape).ravel()
    b = tv - np.broadcast_to(np.asarray(ub, dtype=np.float64), t.shape).ravel()
    oa, ob = np.argsort(a), np.argsort(b)
    a, b = a[oa], b[ob]
    ca = np.concatenate(([0.0], np.cumsum(tv[oa])))      # ca[k]: sum of t over the k smallest t - lb
    cb = np.concatenate(([0.0], np.cumsum(tv[ob])))      # cb[-1] - cb[k]: sum of t over the n - k largest t - ub
    s = 0.0
    for _ in range(int(max_iter)):
        kl = int(np.searchsorted(a, -s, side="left"))    # number of values with t + s < lb
        ku = int(np.searchsorted(b, -s, side="right"))   # n - ku values with t + s > ub
        dt = (ca[kl] + kl * s + (cb[-1] - cb[ku]) + (n - ku) * s) * 2.0 / n
        s -= dt
        if abs(dt) < 1.0 / n:
            break
    return t + s


def normalization_shift(t: np.ndarray, lb: np.ndarray, ub: np.ndarray, tol: float = 1e-7) -> float:
    """Constant ``s`` minimising Eq. 9, :math:`\\sum_i [\\min(t_i+s-lb_i,0)]^2 + [\\max(t_i+s-ub_i,0)]^2`.

    Used by ``normalization="eq9"``.  The derivative
    :math:`f(s) = \\sum_i \\min(t_i+s-lb_i,0) + \\max(t_i+s-ub_i,0)` is non-decreasing in ``s``; its root
    nearest to ``0`` is located by bisection.  If a whole interval of shifts is feasible, the one closest
    to the zero-mean solution is taken.
    """
    lo_gap = lb - t      # s must reach this to remove a lower-bound violation
    hi_gap = ub - t      # s must stay below this to avoid an upper-bound violation

    def f(s: float) -> float:
        return float(np.minimum(s - lo_gap, 0.0).sum() + np.maximum(s - hi_gap, 0.0).sum())

    f0 = f(0.0)
    if f0 == 0.0:
        return 0.0
    if f0 < 0.0:
        a, b = 0.0, float(max(lo_gap.max(), 0.0))     # f(b) >= 0: no lower violation is left at b
        while b - a > tol:
            m = 0.5 * (a + b)
            if f(m) < 0.0:
                a = m
            else:
                b = m
        return b
    a, b = float(min(hi_gap.min(), 0.0)), 0.0          # f(a) <= 0: no upper violation is left at a
    while b - a > tol:
        m = 0.5 * (a + b)
        if f(m) > 0.0:
            b = m
        else:
            a = m
    return a


def separate_layers(img: np.ndarray, cfg: Optional[LiBrownConfig] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Run Algorithm 1 / ``septRelSmo(img, lam, 0, img)`` on ``img`` (``H x W`` or ``H x W x C``).

    ``img`` is used as given (``cfg.domain`` is applied by :func:`li_brown_restore`, not here).
    Returns ``(T, R)`` with ``0 <= T <= img`` and ``R = img - T``.
    """
    cfg = cfg or LiBrownConfig()
    if cfg.beta0 <= 0 or cfg.eta <= 0 or cfg.iters < 0 or cfg.lam < 0:
        raise ValueError("li_brown: lam >= 0, beta0 > 0, eta > 0 and iters >= 0 are required")
    if cfg.threshold not in THRESHOLD_RULES:
        raise ValueError(f"li_brown: unknown threshold rule '{cfg.threshold}'")
    normalization = resolve_normalization(cfg.normalization, cfg.threshold)
    i = np.asarray(img, dtype=np.float64)
    squeeze = i.ndim == 2
    if squeeze:
        i = i[..., None]
    h, w = i.shape[:2]
    workers = _fft_workers()
    grad_sq, lap_sq = _otf_sq((h, w))
    grad_sq, lap_sq = grad_sq[..., None], lap_sq[..., None]
    data = cfg.lam * lap_sq * sfft.rfft2(i, axes=(0, 1), workers=workers)
    lb = np.zeros_like(i)
    t = i.copy()
    beta = float(cfg.beta0)
    for _ in range(int(cfg.iters)):
        # g-update: keep a gradient only where it is large (rules: see threshold_gradients)
        gx = threshold_gradients(_dx(t), beta, cfg.threshold)
        gy = threshold_gradients(_dy(t), beta, cfg.threshold)
        # T-update (Eq. 8); its additive constant is fixed by the normalisation below
        t = solve_transmission(data, gx, gy, beta, cfg.lam, grad_sq, lap_sq, cfg.tau)
        # normalisation and projection onto 0 <= T <= I, per channel
        for c in range(t.shape[2]):
            if normalization == "released":
                t[..., c] = released_normalization(t[..., c], lb[..., c], i[..., c])
            else:
                t[..., c] += normalization_shift(t[..., c], lb[..., c], i[..., c])
        t = np.clip(t, lb, i)
        beta *= cfg.eta
    r = i - t
    if squeeze:
        t, r = t[..., 0], r[..., 0]
    return t, r


def li_brown_restore(img_srgb: np.ndarray, lam: float = 50.0, beta0: float = 20.0, eta: float = 2.0,
                     iters: int = 3, tau: float = 1e-16, threshold: str = "released",
                     domain: str = "srgb", normalization: str = "auto") -> np.ndarray:
    """Background (transmission) estimate of Li & Brown (CVPR 2014) for an sRGB image in ``[0, 1]``.

    With the defaults this is ``LB`` of the authors' ``demo.m``:
    ``[LB LR] = septRelSmo(im2double(img), 50, zeros(H,W,D), img)``.  Parameters are documented in the
    module docstring (``lam`` = :math:`\\lambda`, weight of the smoothness term on the reflection layer;
    ``beta0``/``eta``/``iters`` = half-quadratic continuation schedule; ``threshold`` = gradient
    thresholding rule ``"released"`` | ``"magnitude"`` | ``"eq7"``; ``domain`` = ``"srgb"`` |
    ``"linear"``; ``normalization`` = ``"auto"`` | ``"released"`` | ``"eq9"``).  ``li_brown_restore(img,
    **LEGACY_PARAMS)`` gives the output this function had before it was matched to the released code.
    Returns the estimated background layer as float32 sRGB in ``[0, 1]`` with the input's shape (a 2-D
    grey input is returned as three identical channels, as ``to_float`` makes it).
    """
    if domain not in DOMAINS:
        raise ValueError(f"li_brown: unknown domain '{domain}'")
    cfg = LiBrownConfig(lam=float(lam), beta0=float(beta0), eta=float(eta), iters=int(iters), tau=float(tau),
                        threshold=threshold, domain=domain, normalization=normalization)
    img = to_float(img_srgb)
    x = srgb_to_linear(img) if domain == "linear" else img
    t, _ = separate_layers(x, cfg)
    t = np.clip(t, 0.0, 1.0)
    return linear_to_srgb(t) if domain == "linear" else t.astype(np.float32)
