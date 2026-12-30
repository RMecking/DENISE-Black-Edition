"""Independent reference of the smoothed search direction over topography
(docs/p6_c1_glaettung_01_contract.md, sections 3 and 4).

Written from the contract; no production source is used.  K is applied as a plain
sum over all neighbours of a cell, not as two one-dimensional passes.  Fields are
[column, row] or [class (Vp, Vs), column, row].
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tests.utilities import psv_topo_c1_gradient_case as gc

CLASSES = ("vp", "vs")


class Smoother:
    """S = K^T K over the cells ``free``; widths of S in cells."""

    def __init__(self, free: np.ndarray, sx: np.ndarray, sz: np.ndarray):
        self.free, self.sx, self.sz = free, np.where(free, sx, 1.0), np.where(free, sz, 1.0)
        self.rx, self.rz = (math.ceil(3.0 * s[free].max()) for s in (self.sx, self.sz))
        self.norm = self._sum(free.astype(float), transposed=False)

    def _weight(self, dx: int, dz: int) -> np.ndarray:
        """Weight of the neighbour (dx, dz) in the row of K of each cell; K has the width sigma / sqrt(2)."""
        inside = (abs(dx) <= np.ceil(3.0 * self.sx)) & (abs(dz) <= np.ceil(3.0 * self.sz))
        return np.where(inside & self.free, np.exp(-(dx / self.sx) ** 2 - (dz / self.sz) ** 2), 0.0)

    def _sum(self, v: np.ndarray, transposed: bool) -> np.ndarray:
        nx, ny = v.shape
        out = np.zeros_like(v, dtype=float)
        for dx in range(-self.rx, self.rx + 1):
            for dz in range(-self.rz, self.rz + 1):
                cell = np.s_[max(0, -dx):min(nx, nx - dx), max(0, -dz):min(ny, ny - dz)]
                other = np.s_[max(0, dx):min(nx, nx + dx), max(0, dz):min(ny, ny + dz)]
                w = self._weight(dx, dz)[cell]
                if transposed:
                    out[other] += w * v[cell]
                else:
                    out[cell] += w * v[other]
        return np.where(self.free, out, 0.0)

    def __call__(self, v: np.ndarray) -> np.ndarray:
        row = np.divide(self._sum(np.where(self.free, v, 0.0), False), self.norm ** 2,
                        out=np.zeros(v.shape), where=self.free)
        return self._sum(row, True)


def widths(mode: int, wd: float, wd1: float, frequency: float, velocity: np.ndarray, free: np.ndarray, dh: float):
    unit = 1.0 / (4.0 * frequency * dh)
    if mode == 3:
        s = np.full(free.shape, wd * velocity[free].mean() * unit)
        return s, s
    return np.maximum(wd * velocity * unit, 1.5), np.maximum(wd1 * velocity * unit, 1.5)


def smoothers(mode: int, wd: float, wd1: float, frequency: float, model: np.ndarray, free: np.ndarray, dh: float) -> list:
    """One operator per class, each with the velocity of its class."""
    return [Smoother(free, *widths(mode, wd, wd1, frequency, model[c].astype(float), free, dh)) for c in range(2)]


def depth_weight(free: np.ndarray, dh: float, length: float, floor: float) -> np.ndarray:
    """Record 142: floor at the first free cell of a column, 1 from ``length`` on."""
    top = np.argmax(free, axis=1)
    z = dh * np.maximum(np.arange(free.shape[1])[None, :] - top[:, None], 0)
    w = np.where(z < length, floor + (1.0 - floor) * np.sin(0.5 * np.pi * z / length) ** 2, 1.0)
    return np.where(free.any(axis=1)[:, None], w, 1.0)


def blocked(model: np.ndarray, gradient: np.ndarray, limits, free: np.ndarray) -> np.ndarray:
    """Cells at a bound that a step against the gradient would leave."""
    out = np.zeros(gradient.shape, bool)
    for c, (low, high) in enumerate(limits):
        low, high = np.float32(low), np.float32(high)
        out[c] = free & (((model[c] <= low) & (gradient[c] > 0)) | ((model[c] >= high) & (gradient[c] < 0)))
    return out


def fallback(field, model, start, scaling: int, smooth, weight, stop, free) -> np.ndarray:
    """Section 4 without L-BFGS, with the step scaling of OPT_STEP_SCALING."""
    root, u = np.sqrt(weight), np.zeros(field.shape)
    top = [np.abs(model[c][free]).max() for c in range(2)]
    for c in range(2):
        scale = start[c].astype(float) if scaling in (3, 4) else 1.0
        z = free & ~stop[c]
        u[c] = scale * z * root * smooth[c](root * z * scale * field[c])
    ratio = [np.abs(u[c]).max() / top[c] for c in range(2)]
    if scaling == 3:
        ratio = [max(ratio)] * 2
    return np.array([u[c] / ratio[c] for c in range(2)])


def diagnostic(root: Path, kind: str, iteration: int, stage: int = 1) -> np.ndarray:
    """Fields written with OPT_DIAG_OUT = 1."""
    return np.array([np.fromfile(root / f"jacobian/j_p2_stage_{stage}_it_{iteration}.{kind}.{c}", "<f4").reshape(gc.NX, gc.NY)
                     for c in CLASSES]).astype(float)
