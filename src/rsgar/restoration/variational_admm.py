r"""Spatially-varying variational layer separation modulated by :math:`\mathcal{S}(\mathbf{x})`
(Track 1, Deliverable 4).

With the hard constraint :math:`R = I - T` the objective is

.. math::
    E(T) = \sum_{\mathbf{x}} \Big[ a(\mathbf{x})\|\nabla I - \nabla T\|_2^2
      + \lambda_T(\mathbf{x})\, e(\mathbf{x})\,\|\nabla T\|_1
      + \lambda_R(\mathbf{x})\,\|\nabla^2 (I - T)\|_2^2
      + \gamma(\mathbf{x})\,\|I - T - \hat R_{veil}\|_2^2 \Big]

with severity-modulated weights

.. math::
    a = 1-\alpha\mathcal{S},\quad \lambda_T = \lambda_{T,0}\,\mathcal{S}^{p},\quad
    \lambda_R = \lambda_{R,0}\,\mathcal{S},\quad
    \gamma = \gamma_{min} + \gamma_0 (1-\beta_\gamma \mathcal{S}),

and the structure-tensor edge-preservation weight
:math:`e = 1 - \zeta\,\mathrm{edge\_keep}` (anisotropic prior
:math:`\Phi_{aniso}`).  When :math:`\mathcal{S}\equiv 0` the minimiser is
exactly :math:`T = I` (identity preservation).

**Solver** – ADMM on the split :math:`g = \nabla T`:

.. math::
    T^{k+1} &= \arg\min_T \; Q(T) + \tfrac{\rho}{2}\|\nabla T - g^k + u^k\|^2
    \;\Leftrightarrow\; (H + \rho D^\top D)\,T = b + \rho D^\top(g^k - u^k) \\
    g^{k+1} &= \mathrm{shrink}\big(\nabla T^{k+1} + u^k,\; \lambda_T e/\rho\big) \\
    u^{k+1} &= u^k + \nabla T^{k+1} - g^{k+1}

where :math:`H = D^\top A D + \nabla^2\Lambda_R\nabla^2 + \Gamma` is symmetric
positive definite.  The :math:`T`-step is solved by preconditioned conjugate
gradients with a DCT-diagonal preconditioner built from the spatial means of
the coefficients, warm-started from the previous iterate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..utils import dct2, dct_laplacian_eigs, dx, dxT, dy, dyT, idct2, laplacian


@dataclass
class VariationalConfig:
    alpha: float = 0.9
    lam_T: float = 0.004
    p: float = 1.0
    lam_R: float = 2.0
    gamma0: float = 1.0
    gamma_min: float = 0.05
    beta_gamma: float = 0.8
    zeta: float = 0.8
    rho: float = 0.02
    admm_iters: int = 10
    cg_iters: int = 20
    cg_tol: float = 1e-4


def _pcg(apply_h, b, x0, precond, iters, tol):
    x = x0.copy()
    r = b - apply_h(x)
    z = precond(r)
    p = z.copy()
    rz = np.sum(r * z)
    bnorm = np.sqrt(np.sum(b * b)) + 1e-12
    for _ in range(iters):
        hp = apply_h(p)
        alpha = rz / (np.sum(p * hp) + 1e-20)
        x += alpha * p
        r -= alpha * hp
        if np.sqrt(np.sum(r * r)) / bnorm < tol:
            break
        z = precond(r)
        rz_new = np.sum(r * z)
        p = z + (rz_new / (rz + 1e-20)) * p
        rz = rz_new
    return x


def variational_restore(lin: np.ndarray, S: np.ndarray, veil: np.ndarray, edge_keep: Optional[np.ndarray] = None,
                        cfg: Optional[VariationalConfig] = None) -> np.ndarray:
    """Solve the spatially varying model for all channels jointly (linear domain)."""
    cfg = cfg or VariationalConfig()
    S = np.clip(S, 0, 1).astype(np.float32)
    I = lin.astype(np.float64)
    a = (1.0 - cfg.alpha * S)[..., None]
    lam_t = (cfg.lam_T * S ** cfg.p)[..., None]
    lam_r = (cfg.lam_R * S)[..., None]
    gam = (cfg.gamma_min + cfg.gamma0 * (1.0 - cfg.beta_gamma * S))[..., None]
    e = (1.0 - cfg.zeta * edge_keep)[..., None] if edge_keep is not None else 1.0
    rho = cfg.rho

    def apply_q(t):  # H t
        return (dxT(a * dx(t)) + dyT(a * dy(t)) + laplacian(lam_r * laplacian(t)) + gam * t)

    def apply_h(t):
        return apply_q(t) + rho * (dxT(dx(t)) + dyT(dy(t)))

    b0 = apply_q(I) - gam * I + gam * (I - veil)  # D^T A D I + L Λ L I + Γ (I - R̂)
    mu = dct_laplacian_eigs(I.shape[:2])[..., None]
    pdiag = float(a.mean()) * mu + float(lam_r.mean()) * mu ** 2 + float(gam.mean()) + rho * mu
    precond = lambda r: idct2(dct2(r) / pdiag)

    t = I - veil
    gx, gy = dx(t), dy(t)
    ux, uy = np.zeros_like(t), np.zeros_like(t)
    thr = lam_t * e / rho
    for _ in range(cfg.admm_iters):
        b = b0 + rho * (dxT(gx - ux) + dyT(gy - uy))
        t = _pcg(apply_h, b, t, precond, cfg.cg_iters, cfg.cg_tol)
        tx, ty = dx(t) + ux, dy(t) + uy
        mag = np.sqrt(tx ** 2 + ty ** 2) + 1e-12
        shrink = np.maximum(1.0 - thr / mag, 0.0)
        gx, gy = tx * shrink, ty * shrink
        ux, uy = tx - gx, ty - gy
    return np.clip(t, 0, None).astype(np.float32)
