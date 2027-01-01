"""Picks and geometry from two CSV files (contract section 10.1)."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import numpy as np

from tools.denise_tomo.exchange import PHASES, RECEIVER, SOURCE, WAVE_NAMES, Exchange, file_sha256

from .messages import FieldError

PICK_COLUMNS = ("FFID", "CHANNEL", "PICK_TIME_MS")
GEOMETRY_COLUMNS = ("FFID", "CHANNEL", "SRC_X", "SRC_Y", "SRC_ELEV", "REC_X", "REC_Y", "REC_ELEV")
SAME_PLACE_M = 0.05
SIDES = ((SOURCE, "SRC", "source"), (RECEIVER, "REC", "receiver"))


class _Table:
    """One CSV file; ``field`` is the entry of the dialog that named it."""

    def __init__(self, path, field: str, columns):
        self.path, self.field = Path(path), field
        try:
            raw = self.path.read_bytes()
        except OSError as error:
            raise FieldError(field, f"{self.path.name} cannot be read: {error.strerror}") from error
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")          # only other columns can hold special letters
        head = text.split("\n", 1)[0]
        mark = max("\t;,", key=head.count)
        self.comma = mark != ","                                   # a decimal comma is possible
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=mark)
        try:
            names = [c.strip().upper() for c in next(reader, [])]
            for name in columns:
                if name not in names:
                    self.fail(f"column {name} is missing. Found: {', '.join(names) or 'nothing'}", 1)
            for name in names:
                if name and names.count(name) > 1:
                    self.fail(f"column {name} appears twice", 1)
            self.names, self.rows = names, []
            for row in reader:
                if any(c.strip() for c in row):
                    if len(row) != len(names):
                        self.fail(f"{len(row)} fields instead of {len(names)}", reader.line_num)
                    self.rows.append((reader.line_num, dict(zip(names, row))))
        except csv.Error as error:
            self.fail(f"not readable as CSV: {error}", reader.line_num)

    def fail(self, text: str, line: int | None = None):
        raise FieldError(self.field, self.path.name + (f", line {line}" if line else "") + f": {text}")

    def number(self, line: int, row: dict, name: str, empty: float | None = None) -> float:
        text = (row.get(name) or "").strip()
        if not text and empty is not None:
            return empty
        try:
            value = float(text.replace(",", ".") if self.comma else text)
        except ValueError:
            value = math.nan
        if not math.isfinite(value):
            self.fail(f"{name} is empty" if not text else f"{name} = {text!r} is not a number", line)
        return value

    def whole(self, line: int, row: dict, name: str) -> int:
        value = self.number(line, row, name)
        if value != int(value):
            self.fail(f"{name} = {row[name].strip()!r} is not a whole number", line)
        return int(value)


def _read_picks(table: _Table, t0_ms: float) -> tuple[list[dict], int]:
    picks, seen, early = [], {}, 0
    for line, row in table.rows:
        p = {"ffid": table.whole(line, row, "FFID"), "channel": table.whole(line, row, "CHANNEL"),
             "time": table.number(line, row, "PICK_TIME_MS"), "unc": None, "line": line}
        if (row.get("UNCERTAINTY_MS") or "").strip():
            p["unc"] = table.number(line, row, "UNCERTAINTY_MS")
            if p["unc"] <= 0:
                table.fail("UNCERTAINTY_MS must be above 0", line)
        key = p["ffid"], p["channel"]
        if key in seen:
            table.fail(f"FFID {key[0]}, CHANNEL {key[1]} already stands in line {seen[key]}", line)
        seen[key] = line
        if p["time"] <= t0_ms:
            early += 1
        else:
            picks.append(p)
    if not picks:
        table.fail("no pick after the time zero" if early else "no picks")
    return picks, early


def _fit_line(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First place and unit vector of the line of best fit."""
    centre = xy.mean(axis=0)
    d = np.linalg.svd(xy - centre, full_matrices=False)[2][0]
    d = d * np.sign(d[np.argmax(np.abs(d))])
    return centre + d * ((xy - centre) @ d).min(), d


def read_tables(pick_file, geometry_file, wave: str, phase: str, t0_ms: float) -> Exchange:
    """The two files and what the user states, in the form in which an exchange folder is read."""
    if wave not in WAVE_NAMES:
        raise FieldError("wave", "please choose")
    if phase not in PHASES:
        raise FieldError("phase", "please choose")
    if not math.isfinite(t0_ms):
        raise FieldError("t0", "a number is needed")
    table, geometry = _Table(pick_file, "picks", PICK_COLUMNS), _Table(geometry_file, "geometry", GEOMETRY_COLUMNS)
    picks, early = _read_picks(table, t0_ms)
    wanted = {(p["ffid"], p["channel"]) for p in picks}
    traces: dict = {}
    for line, row in geometry.rows:
        key = geometry.whole(line, row, "FFID"), geometry.whole(line, row, "CHANNEL")
        if key in wanted:
            traces.setdefault(key, []).append((line, row))
    for p in picks:
        hits = traces.get((p["ffid"], p["channel"]), [])
        if len(hits) != 1:
            found = "no trace" if not hits else "several traces (lines " + ", ".join(str(h[0]) for h in hits) + ")"
            table.fail(f"FFID {p['ffid']}, CHANNEL {p['channel']} has {found} in {geometry.path.name}", p["line"])
        p["trace"] = hits[0]

    numbered = all((p["trace"][1].get(f"{short}_STATION") or "").strip() for p in picks for _, short, _ in SIDES)
    places: dict = {}                            # (kind, station or coordinates) -> place
    source_of: dict = {}                         # FFID -> (key, line)
    for p in picks:
        line, row = p["trace"]
        for kind, short, word in SIDES:
            x, y, height = (geometry.number(line, row, f"{short}_{c}") for c in ("X", "Y", "ELEV"))
            depth = geometry.number(line, row, "SRC_DEPTH", 0.0) if kind == SOURCE else 0.0
            if depth < 0:
                geometry.fail("SRC_DEPTH must be at least 0 (metres below the surface)", line)
            key = (kind, geometry.whole(line, row, f"{short}_STATION") if numbered else (round(x, 2), round(y, 2)))
            old = places.setdefault(key, {"x": x, "y": y, "height": height, "depth": depth, "line": line})
            if max(abs(old["x"] - x), abs(old["y"] - y), abs(old["height"] - height), abs(old["depth"] - depth)) > SAME_PLACE_M:
                name = f"{word} station {key[1]}" if numbered else f"the {word} at x = {x:g}, y = {y:g}"
                geometry.fail(f"{name} has another position or height than in line {old['line']}", line)
            p[short] = key
        first = source_of.setdefault(p["ffid"], (p["SRC"], line))
        if first[0] != p["SRC"]:
            geometry.fail(f"FFID {p['ffid']} has another source here than in line {first[1]}", line)

    xy = np.array([[s["x"], s["y"]] for s in places.values()])
    if np.ptp(xy, axis=0).max() <= SAME_PLACE_M:
        geometry.fail("all sources and receivers stand at one place")
    origin, d = _fit_line(xy)
    for s in places.values():
        dx, dy = s["x"] - origin[0], s["y"] - origin[1]
        s["u"], s["cross"] = dx * d[0] + dy * d[1], dy * d[0] - dx * d[1]
    number = {}
    for kind, *_ in SIDES:
        own = sorted((k for k in places if k[0] == kind), key=lambda k: places[k]["u"])
        number.update({k: k[1] if numbered else n for n, k in enumerate(own, start=1)})
    stations = {(k[0], number[k]): s for k, s in places.items()}
    pairs: dict = {}
    out = []
    for p in picks:
        a, b = places[p["SRC"]], places[p["REC"]]
        pair = number[p["SRC"]], number[p["REC"]]
        if pair in pairs:
            table.fail(f"a second pick for the same source and receiver, the first stands in line {pairs[pair]}", p["line"])
        pairs[pair] = p["line"]
        out.append({"ffid": p["ffid"], "channel": p["channel"], "src": pair[0], "rec": pair[1], "time": p["time"], "unc": p["unc"],
                    "offset": math.hypot(b["x"] - a["x"], b["y"] - a["y"]), "file": "", "trace": 0, "line": p["line"],
                    "direction": int(np.sign(b["u"] - a["u"]))})
    info = {"wellenart": wave, "pick_phase": phase, "zeitnullpunkt_ms": float(t0_ms), "nummeriert": numbered,
            "linie": {"u0_x_m": float(origin[0]), "u0_y_m": float(origin[1]), "richtung_x": float(d[0]), "richtung_y": float(d[1])}}
    sums = {table.path.name: file_sha256(table.path), geometry.path.name: file_sha256(geometry.path)}
    return Exchange(info, sums, out, stations, len(table.rows), early, 2)
