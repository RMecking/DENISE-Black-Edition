"""Lamb's problem in two dimensions: line force on the level surface of a
homogeneous elastic half-space, receivers on the surface
(docs/p6_c1_oberflaeche_02_contract.md, section 4, case L).

With the ansatz exp(-s (p x + eta z)) for both potentials and the traction of the
force at z = 0 (z down, x > 0) the displacement of an impulse is

    u(x, t) = Im G(t/x + i0) / (pi mu x),
    G_x = [Fz p (g - 2 a b) + Fx b / Vs^2] / R,
    G_z = [Fz a / Vs^2 - Fx p (g - 2 a b)] / R,

    a = sqrt(1/Vp^2 - p^2), b = sqrt(1/Vs^2 - p^2), g = 1/Vs^2 - 2 p^2, R = g^2 + 4 p^2 a b.

The velocity is its convolution with the derivative of the force.  G has no
singularity above the real axis and the Ricker signal none at all, so the integral
is taken along 0, i d, T + i d, where the integrand is smooth.
"""

from __future__ import annotations

import numpy as np


def ricker_rate(t, fc: float):
    """Time derivative of the Ricker signal of src/wavelet.c, also for complex t."""
    ts = 1.5 / fc
    tau = np.pi * (t - ts) / ts
    return np.pi / ts * (-12.0 * tau + 16.0 * tau ** 3) * np.exp(-2.0 * tau ** 2)


def kernel(p, vp: float, vs: float, fx: float, fz: float):
    a, b, g = np.sqrt(vp ** -2 - p ** 2), np.sqrt(vs ** -2 - p ** 2), vs ** -2 - 2.0 * p ** 2
    rayleigh, mixed = g ** 2 + 4.0 * p ** 2 * a * b, p * (g - 2.0 * a * b)
    return np.array([fz * mixed + fx * b / vs ** 2, fz * a / vs ** 2 - fx * mixed]) / rayleigh


def velocity(x: float, t, *, vp: float, vs: float, rho: float, fc: float, fx: float, fz: float,
             shift: float = 0.08, points: int = 40) -> np.ndarray:
    """[vx, vz] at the distance x (either sign) and the times t; force (fx, fz) in N/m times the
    Ricker signal.  ``shift``: height of the path in periods, ``points``: nodes per 1/10 period."""
    t, d, side = np.asarray(t, float), shift / fc, np.sign(x)
    node, weight = np.polynomial.legendre.leggauss(points)
    end = t.max() + 0.5 / fc
    cells = np.linspace(0.0, end, int(np.ceil(10.0 * fc * end)) + 1)
    middle, half = 0.5 * (cells[1:] + cells[:-1]), 0.5 * np.diff(cells)
    path = np.concatenate([0.5j * d * (node + 1.0), ((middle[:, None] + half[:, None] * node).ravel() + 1j * d)])
    step = np.concatenate([0.5j * d * weight, (half[:, None] * weight).ravel()])
    g = kernel(path / abs(x), vp, vs, side * fx, fz) * step
    parts = [ricker_rate(t[n:n + 200, None] - path[None, :], fc) @ g.T for n in range(0, len(t), 200)]
    return np.concatenate(parts).imag.T * np.array([side, 1.0])[:, None] / (np.pi * rho * vs ** 2 * abs(x))
