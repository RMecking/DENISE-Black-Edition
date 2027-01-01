"""Model grid, terrain mask and point files from the stations (contract section 10.2)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import grey_closing, grey_opening

from tools.denise_tomo.exchange import RECEIVER, SOURCE, Exchange
from tools.denise_tomo.mask import check_mask, write_mask

from .messages import FieldError, ProjectError

MAX_NODES = 5_000_000
ORDERS = (2, 4, 6, 8, 10, 12)
AIR = {"vs": 40.0, "vp": 100.0}                  # m/s; no effect on the travel times
WORD = {SOURCE: "source", RECEIVER: "receiver"}
MASK, SOURCES, RECEIVERS, SPEC = "maske.bin", "quellen.dat", "empfaenger.dat", "gitter.json"


@dataclass
class Wish:
    """What the user gives; ``None``: taken from the stations."""

    dh: float | None = None                      # m
    depth: float | None = None                   # m below the lowest station
    edge: float | None = None                    # m beyond the outer stations
    fw: int = 20
    fdorder: int = 4


@dataclass
class Layout:
    dh: float
    depth: float
    edge: float
    fw: int
    fdorder: int
    rows: np.ndarray                             # first soil node per column, counted from 1
    ny: int
    u_shift: float
    datum: float
    points: dict                                 # kind -> (stations, coordinates in the grid)
    line: dict
    changed: int                                 # columns in which the terrain was altered for the mask rules
    beside: int                                  # picks whose offset differs by more than 1 % from the distance along the line
    notes: list = field(default_factory=list)

    @property
    def nx(self) -> int:
        return self.rows.size

    @property
    def soil(self) -> np.ndarray:
        return np.arange(1, self.ny + 1)[:, None] >= self.rows[None, :]


def nice_below(value: float) -> float:
    """The largest of 1, 2, 5 times a power of ten that is not above ``value``."""
    power = math.floor(math.log10(value) + 1e-9)
    return next(float(f"{m}e{power}") for m in (5, 2, 1) if float(f"{m}e{power}") <= value * (1 + 1e-9))


def _nearest(values):
    return np.floor(np.asarray(values, float) + 0.5 + 1e-9).astype(int)


def _off_line(ex: Exchange) -> tuple[np.ndarray, np.ndarray]:
    """True offset per pick, and whether the distance along the line differs from it by more than 1 %."""
    s, r = ([ex.stations[kind, p[key]] for p in ex.picks] for kind, key in ((SOURCE, "src"), (RECEIVER, "rec")))
    true = np.array([math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(s, r)])
    along = np.array([abs(b["u"] - a["u"]) for a, b in zip(s, r)])
    return true, np.abs(true - along) > 0.01 * true


def beside(ex: Exchange) -> int:
    """Number of picks whose offset in the grid is more than 1 % too small."""
    return int(_off_line(ex)[1].sum())


def beside_note(count: int, total: int) -> str:
    return (f"For {count} of {total} picks the offset in the grid is more than 1 % too small, because shots stand beside the line of the "
            "receivers or the line bends. The waves of the near ones run farther than the grid knows. This falsifies the velocities near "
            "the surface. “Offset from” can leave the near ones out.")


def _straight(ex: Exchange) -> None:
    """Refuse a survey that does not fit on a straight line."""
    true, off = _off_line(ex)
    far = true > np.median(true)
    if far.any() and off[far].mean() > 0.05:
        raise ProjectError(f"The survey does not fit on a straight line: for {100 * off[far].mean():.0f} % of the picks beyond "
                           f"{np.median(true):.0f} m the distance along the line differs by more than 1 % from the true offset (5 % are "
                           "allowed). Either the line is crooked or the shots stand too far beside the receivers. The tomography knows "
                           "straight lines only. Please use a straight part of the line.")


def plan(ex: Exchange, wish: Wish) -> Layout:
    """Grid and points for the stations of ``ex``; nothing is written."""
    fw, order = wish.fw, wish.fdorder
    if isinstance(fw, bool) or not isinstance(fw, int) or not 1 <= fw <= 500:
        raise FieldError("fw", "a whole number from 1 to 500 is needed")
    if order not in ORDERS:
        raise FieldError("fdorder", "2, 4, 6, 8, 10 or 12 is needed")
    for key in ("dh", "depth", "edge"):
        value = getattr(wish, key)
        if value is not None and not (math.isfinite(value) and value > 0):
            raise FieldError(key, "must be above 0")
    _straight(ex)
    h, frame = order // 2, fw + order // 2
    u = {k: s["u"] for k, s in ex.stations.items()}
    first, last = min(u.values()), max(u.values())
    dh = wish.dh
    if dh is None:
        gaps = np.diff(np.unique(np.round([v for (kind, _), v in u.items() if kind == RECEIVER], 3)))
        if not gaps.size:
            raise FieldError("dh", "cannot be taken from a single receiver; please enter it")
        dh = nice_below(float(np.median(gaps)) / 5)
    least_edge, least_depth = frame * dh, (frame + 10) * dh
    depth = wish.depth
    if depth is None:
        depth = max(0.25 * max(p["offset"] for p in ex.picks) + frame * dh, least_depth)
    edge = least_edge if wish.edge is None else wish.edge
    for key, value, least in (("depth", depth, least_depth), ("edge", edge, least_edge)):
        if value < least * (1 - 1e-9):
            raise FieldError(key, f"at least {least:g} m with this grid spacing and absorbing frame")
    side, below = math.ceil(edge / dh - 1e-6), math.ceil(depth / dh - 1e-6)
    heights = [s["height"] for s in ex.stations.values()]
    nx = (last - first) / dh + 2 * side + 1
    ny = (max(heights) - min(heights)) / dh + frame + 1 + below
    if nx * ny > MAX_NODES:
        raise FieldError("dh", f"{nx * ny / 1e6:.1f} million grid nodes; at most {MAX_NODES // 10 ** 6} million. Please choose a larger "
                         "spacing or a smaller depth")
    node = {k: side + int(_nearest((v - first) / dh)) for k, v in u.items()}
    for kind in (SOURCE, RECEIVER):              # only with a wider gap does every station have a node of its own
        own = sorted((v, k) for (q, k), v in u.items() if q == kind)
        for (a, one), (b, two) in zip(own, own[1:]):
            if b - a <= dh * (1 + 1e-6):
                raise FieldError("dh", f"{WORD[kind]}s {one} and {two} are {b - a:.2f} m apart along the line; "
                                 + ("the grid spacing must be smaller than that" if b - a > 0.005 else
                                    "two stations cannot stand at one place"))
    nx = max(node.values()) + side

    place = np.array(sorted(set(node.values())))
    level = np.array([max(s["height"] for k, s in ex.stations.items() if node[k] == n) for n in place])
    top = float(level.max())
    terrain = np.interp(np.arange(1, nx + 1), place, level)
    raw = frame + 1 + _nearest((top - terrain) / dh)
    shaped = grey_opening(grey_closing(-raw, size=2 * h - 1, mode="nearest"), size=h, mode="nearest")
    rows = -shaped
    ny = int(raw.max()) + below
    datum = top + (frame + 1) * dh
    points = {}
    for kind in (SOURCE, RECEIVER):
        own = sorted((k for k in ex.stations if k[0] == kind), key=lambda k: node[k])
        xy = []
        for k in own:
            s = ex.stations[k]
            j = int(rows[node[k] - 1] + _nearest(s["depth"] / dh))
            if abs(j * dh - (datum - s["height"] + s["depth"])) > 2 * dh * (1 + 1e-9):
                raise FieldError("dh", f"{WORD[kind]} {k[1]} would stand {abs(j * dh - (datum - s['height'] + s['depth'])):.2f} m above or "
                                 "below its true height, because the terrain is too rough for this grid; please choose a smaller spacing")
            if j > ny - frame:
                raise FieldError("depth", f"{WORD[kind]} {k[1]} lies {s['depth']:g} m below the surface, in the absorbing frame; "
                                 "please choose a larger depth")
            xy.append((node[k] * dh, j * dh))
        points[kind] = [k[1] for k in own], np.array(xy)
    out = Layout(dh, below * dh, side * dh, fw, order, rows, ny, side * dh - first, datum, points, dict(ex.info["linie"]),
                 int((rows != raw).sum()), beside(ex))
    named = [(f"{WORD[kind]} {n}", *p) for kind, (names, xy) in points.items() for n, p in zip(names, xy)]
    errors = check_mask(out.soil, points=named, dh=dh, fw=fw, fdorder=order)
    if errors:
        raise ProjectError("The grid would break a rule of denise: " + "; ".join(errors[:3]))
    out.notes = [f"{out.nx} x {ny} nodes of {dh:g} m: {out.nx * dh:g} m long, {ny * dh:g} m high."]
    if out.changed:
        out.notes.append(f"The terrain was smoothed in {out.changed} columns, because denise does not allow narrower gaps and peaks.")
    if out.beside:
        out.notes.append(beside_note(out.beside, len(ex.picks)))
    return out


def write(folder: Path, lay: Layout) -> dict:
    """Mask and point files in ``folder``; the returned block lacks the start model of a grid folder."""
    folder.mkdir(parents=True)
    write_mask(folder / MASK, lay.soil)
    text = {kind: [f"{x:.10g} {{}}{y:.10g}" for x, y in xy] for kind, (_, xy) in lay.points.items()}
    (folder / SOURCES).write_text(f"{len(text[SOURCE])}\n" + "".join(t.format("0.0 ") + " 0.0 25.0 1.0 0.0 1\n" for t in text[SOURCE]),
                                  encoding="ascii", newline="\n")
    (folder / RECEIVERS).write_text("".join(t.format("") + "\n" for t in text[RECEIVER]), encoding="ascii", newline="\n")
    return {"grid": {"nx": lay.nx, "ny": lay.ny, "dh": lay.dh}, "mask": MASK, "fw": lay.fw, "fdorder": lay.fdorder,
            "sources": SOURCES, "receivers": RECEIVERS, "u_shift_m": lay.u_shift, "y_datum_m": lay.datum, "linie": lay.line,
            "tiefe_m": lay.depth, "rand_m": lay.edge, "geaenderte_spalten": lay.changed, "air": AIR}


def write_spec(folder: Path, spec: dict) -> None:
    (folder / SPEC).write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8", newline="\n")
