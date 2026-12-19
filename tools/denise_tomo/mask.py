"""Soil mask: read, write from a threshold, and check (contract section 2).

The rules are those of ``docs/sh_topo_fs_01_contract.md`` section 3: the height
function, rules 1-3 (only when ``fw`` and ``fdorder`` are given; rule 3 as the
edge distance of vertical faces) and rule 4.  Rule 5 concerns the update mask;
``denise`` checks it.  ``tests/test_s6_mask_agreement.py`` gives the same masks
to both checks.
"""

from __future__ import annotations

import numpy as np

from tools.denise_case.model_io import read_grid, write_grid

from .eikonal import node_index


class MaskError(ValueError):
    """Raised for a mask that breaks a rule."""


def read_mask(path, nx: int, ny: int) -> np.ndarray:
    values = read_grid(path, nx, ny)
    if not np.all((values == 0.0) | (values == 1.0)):
        raise MaskError(f"soil mask {path} holds values other than 0 and 1")
    return values == 1.0


def write_mask(path, soil: np.ndarray, *, overwrite: bool = False):
    return write_grid(path, np.asarray(soil, np.float32), overwrite=overwrite)


def mask_from_threshold(velocity: np.ndarray, threshold: float) -> np.ndarray:
    """Soil where ``velocity > threshold``; written only on request (``mask`` command)."""
    return np.asarray(velocity) > threshold


def surface_rows(soil: np.ndarray) -> np.ndarray:
    """0-based first soil row per column (-1 if the column has no soil)."""
    has = soil.any(axis=0)
    top = np.argmax(soil, axis=0)
    return np.where(has, top, -1)


def depth_below_terrain(soil: np.ndarray, dh: float) -> np.ndarray:
    """Depth of every node below the first soil node of its column (negative in air)."""
    ny, nx = soil.shape
    top = surface_rows(soil)
    rows = np.arange(ny)[:, None]
    return (rows - top[None, :]) * dh


def terrain_depth_at(soil: np.ndarray, dh: float, x, y) -> np.ndarray:
    """Depth below the terrain of exact points (terrain of the nearest column)."""
    top = surface_rows(soil)
    nx = soil.shape[1]
    i = np.clip(np.floor(np.asarray(x, float) / dh + 0.5).astype(int) - 1, 0, nx - 1)
    return np.asarray(y, float) - (top[i] + 1.0) * dh


def check_mask(soil: np.ndarray, *, points=(), dh: float = 1.0, fw: int | None = None,
               fdorder: int | None = None, max_messages: int = 20) -> list[str]:
    """Violations of the height function and rules 1-4 (empty list = valid).

    Rule 3 is checked as the C program does it in its row scan: a vertical face must keep
    ``h`` nodes from the left and right edge.  The mirror checks that follow from the
    rules are left to ``denise``.
    """
    soil = np.asarray(soil, bool)
    ny, nx = soil.shape
    errors: list[str] = []
    top = surface_rows(soil)
    for i in range(nx):
        if top[i] < 0:
            errors.append(f"column {i + 1} has no soil node")
        elif not soil[top[i]:, i].all():
            j = top[i] + int(np.argmin(soil[top[i]:, i]))
            errors.append(f"height function: air node at column {i + 1}, row {j + 1} below the surface")
        if len(errors) >= max_messages:
            return errors
    if fw is not None and fdorder is not None:
        h = fdorder // 2
        for i in range(nx):
            t = top[i] + 1
            if top[i] >= 0 and not (fw + h + 1 <= t <= ny - fw - h):
                errors.append(f"rule 1: surface row {t} of column {i + 1} outside [{fw + h + 1}, {ny - fw - h}]")
                if len(errors) >= max_messages:
                    return errors
        for j in range(ny):
            row = soil[j]
            runs = []   # (value, start, length)
            start = 0
            for i in range(1, nx + 1):
                if i == nx or row[i] != row[start]:
                    runs.append((bool(row[start]), start, i - start))
                    start = i
            for q, (val, st, ln) in enumerate(runs):
                inner = 0 < q < len(runs) - 1
                if not val and len(runs) > 1 and q == 0 and ln < h:
                    errors.append(f"rule 3: a vertical face is closer than {h} nodes to the left edge at row {j + 1}")
                if not val and len(runs) > 1 and q == len(runs) - 1 and ln < h:
                    errors.append(f"rule 3: a vertical face is closer than {h} nodes to the right edge at row {j + 1}")
                if not val and inner and ln < 2 * h - 1:
                    errors.append(f"rule 2: air run of {ln} < {2 * h - 1} nodes at row {j + 1}, columns {st + 1}-{st + ln}")
                if val and len(runs) > 1 and ln < h:
                    errors.append(f"rule 2: soil run of {ln} < {h} nodes at row {j + 1}, columns {st + 1}-{st + ln}")
                if len(errors) >= max_messages:
                    return errors
    for label, x, y in points:
        i, j = node_index(x, dh), node_index(y, dh)
        if not (0 <= i < nx and 0 <= j < ny) or not soil[j, i]:
            errors.append(f"rule 4: {label} at ({x}, {y}) m is not on a soil node")
            if len(errors) >= max_messages:
                return errors
    return errors
