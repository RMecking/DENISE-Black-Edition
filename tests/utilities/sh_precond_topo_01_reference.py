"""Independent reference for SH-PRECOND-TOPO-01
(docs/sh_precond_topo_01_contract.md, sections 3-6), written from the
contract text, not from the C code.

Everything is formulated on the global grid with 1-based cells (I, J); a
field is indexed [J-1][I-1].  Pure Python, double precision; values that the
program stores as float32 are rounded with ``f32``."""
from __future__ import annotations

import math
import struct


def f32(value: float) -> float:
    return struct.unpack("=f", struct.pack("=f", value))[0]


def receiver_sum(cell_x: int, cell_y: int, receivers) -> float:
    """Section 3: R = sum_k 1/sqrt(dI^2 + dJ^2 + 1), stored as float32."""
    total = 0.0
    for rx, ry in receivers:
        total += 1.0 / math.sqrt((cell_x - rx) ** 2 + (cell_y - ry) ** 2 + 1.0)
    return f32(total)


def ramp(distance: float, length: float, floor: float) -> float:
    """f + (1 - f) sin^2(pi d / (2 L)) below L, 1 from L on (sections 4, 5)."""
    if distance >= length:
        return 1.0
    return floor + (1.0 - floor) * math.sin(math.pi * distance / (2.0 * length)) ** 2


def receiver_taper(cell_x: int, cell_y: int, receivers, dh: float, radius: float,
                   floor: float) -> float:
    """Section 4: T_rec = min over receivers, stored as float32."""
    dh_d, radius_d, floor_d = float(f32(dh)), float(f32(radius)), float(f32(floor))
    value = 1.0
    for rx, ry in receivers:
        r = dh_d * math.hypot(cell_x - rx, cell_y - ry)
        value = min(value, ramp(r, radius_d, floor_d))
    return f32(value)


def column_tops(mask) -> list[int | None]:
    """Section 5: smallest global row J with mask 1 per column I (None: no free cell)."""
    nyg, nxg = len(mask), len(mask[0])
    tops = []
    for x in range(nxg):
        rows = [y + 1 for y in range(nyg) if mask[y][x] == 1.0]
        tops.append(rows[0] if rows else None)
    return tops


def topo_taper(mask, dh: float, length: float, floor: float) -> list[list[float]]:
    """Section 5: T_topo on the global grid from the global mask [J-1][I-1]."""
    dh_d, length_d, floor_d = float(f32(dh)), float(f32(length)), float(f32(floor))
    tops = column_tops(mask)
    out = []
    for y in range(1, len(mask) + 1):
        row = []
        for x, top in enumerate(tops):
            if top is None:
                row.append(1.0)
            else:
                row.append(f32(ramp(dh_d * max(0, y - top), length_d, floor_d)))
        out.append(row)
    return out


def global_field(nxg: int, nyg: int, function) -> list[list[float]]:
    return [[function(x, y) for x in range(1, nxg + 1)] for y in range(1, nyg + 1)]


def total_taper(*fields) -> list[list[float]]:
    """Section 6: cell-wise minimum of the switched-on factors."""
    return [[min(values) for values in zip(*rows)] for rows in zip(*fields)]


def topo_gain(mask, dh: float, length: float, exponent: float,
              clip: float) -> list[list[float]]:
    """Section 5a: G = 1 for z <= L, (min(z, z_clip) / L)^p below, float32."""
    dh_d, length_d = float(f32(dh)), float(f32(length))
    exponent_d, clip_d = float(f32(exponent)), float(f32(clip))
    tops = column_tops(mask)
    out = []
    for y in range(1, len(mask) + 1):
        row = []
        for top in tops:
            z = 0.0 if top is None else dh_d * max(0, y - top)
            row.append(1.0 if z <= length_d else f32((min(z, clip_d) / length_d) ** exponent_d))
        out.append(row)
    return out


def gain_product(taper: float, gain: float) -> float:
    """Section 6: T * G in double, stored as float32."""
    return f32(float(taper) * float(gain))
