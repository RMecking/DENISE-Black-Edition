"""Independent double-precision reference for SH-SPATFILTER-01.

Derived only from ``docs/sh_spatfilter_01_contract.md`` section 3; no
production source is consulted. Fields are numpy arrays indexed ``[J, I]``
(0-based row J = depth, column I) over the global grid. The kernel K is
built as an explicit dense matrix over the cells of M, so S = K^T K is
formed by matrix products, not by convolutions.
"""

from __future__ import annotations

import math

import numpy as np


def vs_field(primary: np.ndarray, rho: np.ndarray, invmat1: int) -> np.ndarray:
    if invmat1 == 1:
        return primary.astype(np.float64)
    return np.sqrt(primary.astype(np.float64) / rho.astype(np.float64))


def widths(mode: int, wd_damp: float, wd_damp1: float, fc: float, dh: float,
           vs: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Contract 3: sigma_x, sigma_z in cells for every cell, and Cbar."""
    m = mask == 1.0
    cbar = float(math.fsum(vs[m].tolist()) / m.sum())
    if mode == 3:
        s = wd_damp * cbar / fc / 4.0 / dh
        return np.full(vs.shape, s), np.full(vs.shape, s), cbar
    sx = np.maximum(wd_damp * vs / fc / 4.0 / dh, 1.5)
    sz = np.maximum(wd_damp1 * vs / fc / 4.0 / dh, 1.5)
    return sx, sz, cbar


def kernel_matrix(mask: np.ndarray, sx: np.ndarray, sz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dense K over the cells of M (row c, column c'), and the cell list."""
    cells = np.argwhere(mask == 1.0)            # rows (J, I)
    n = len(cells)
    k = np.zeros((n, n))
    jj, ii = cells[:, 0], cells[:, 1]
    for r, (j, i) in enumerate(cells):
        ax, az = sx[j, i] / math.sqrt(2.0), sz[j, i] / math.sqrt(2.0)
        rx, rz = math.ceil(3.0 * sx[j, i]), math.ceil(3.0 * sz[j, i])
        dx, dz = ii - i, jj - j
        inside = (np.abs(dx) <= rx) & (np.abs(dz) <= rz)
        g = np.exp(-dx.astype(float) ** 2 / (2 * ax * ax)) * np.exp(-dz.astype(float) ** 2 / (2 * az * az))
        g = np.where(inside, g, 0.0)
        k[r] = g / g.sum()
    return k, cells


def apply_s(v: np.ndarray, mask: np.ndarray, sx: np.ndarray, sz: np.ndarray) -> np.ndarray:
    k, cells = kernel_matrix(mask, sx, sz)
    x = v[cells[:, 0], cells[:, 1]].astype(np.float64)
    y = k.T @ (k @ x)
    out = np.zeros(v.shape)
    out[cells[:, 0], cells[:, 1]] = y
    return out


def second_moment_width(resp: np.ndarray, j0: int, i0: int) -> tuple[float, float]:
    """Standard deviation of an impulse response about (j0, i0) per axis."""
    jj, ii = np.indices(resp.shape)
    w = resp / resp.sum()
    return (math.sqrt(float((w * (ii - i0) ** 2).sum())),
            math.sqrt(float((w * (jj - j0) ** 2).sum())))
