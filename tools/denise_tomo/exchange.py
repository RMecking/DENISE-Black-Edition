"""Exchange folder, format version 4 (docs/feld_pruefkette_01_contract.md, sections 2-4)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT_VERSION = 4
TABLES = ("picks.csv", "stationen.csv", "spuren.csv", "dateien.csv")
WAVE_NAMES = ("SH", "PSV-P", "PSV-S")
PHASES = ("einsatzbeginn", "maximum", "minimum", "nulldurchgang")
COMPONENTS = ("vertikal", "inline", "quer", "divergenz")
UNITS = {"laenge": "m", "zeit": "ms"}
SOURCE, RECEIVER = "Quelle", "Empfänger"
OFFSET_TOLERANCE_M = 0.5


class ExchangeError(ValueError):
    """Violation of the exchange format; the message names the file and, for a table, the line."""

    def __init__(self, file: str, message: str, line: int | None = None):
        super().__init__(f"{file}" + (f", Zeile {line}" if line is not None else "") + f": {message}")


@dataclass
class Exchange:
    info: dict
    checksums: dict            # file name -> sha256, the description included
    picks: list                # one dict per usable pick, in file order
    stations: dict             # (kind, station) -> dict
    n_rows: int                # lines of picks.csv
    n_before_t0: int           # left out: at or before the time zero
    n_files: int

    @property
    def t0_ms(self) -> float:
        return float(self.info["zeitnullpunkt_ms"])

    @property
    def directions(self) -> tuple[str, str]:
        line = self.info["linie"]
        return str(line.get("richtung_plus", "+u")), str(line.get("richtung_minus", "-u"))

    def arrays(self) -> dict:
        p = self.picks
        out = {k: np.array([q[k] for q in p], dtype=int) for k in ("ffid", "channel", "src", "rec", "direction")}
        out.update({k: np.array([q[k] for q in p], dtype=float) for k in ("offset", "time")})
        return out


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _description(folder: Path) -> dict:
    name = "austausch.json"
    path = folder / name
    if not path.is_file():
        raise ExchangeError(name, "Datei fehlt")

    def once(items):
        keys = [k for k, _ in items]
        for k in keys:
            if keys.count(k) > 1:
                raise ExchangeError(name, f"Angabe {k} steht doppelt")
        return dict(items)

    try:
        info = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=once)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ExchangeError(name, f"nicht lesbar: {error}", getattr(error, "lineno", None)) from error
    if not isinstance(info, dict):
        raise ExchangeError(name, "kein JSON-Objekt")
    if info.get("format_version") != FORMAT_VERSION:
        raise ExchangeError(name, f"format_version muss {FORMAT_VERSION} sein, gefunden {info.get('format_version')!r}")

    def need(key):
        if info.get(key) is None:
            raise ExchangeError(name, f"Pflichtangabe {key} fehlt")
        return info[key]

    def text(key):
        value = need(key)
        if not isinstance(value, str) or not value.strip():
            raise ExchangeError(name, f"{key} muss ein nicht leerer Text sein")

    def choice(key, allowed):
        if need(key) not in allowed:
            raise ExchangeError(name, f"{key} = {info[key]!r} ist unbekannt; erlaubt: {', '.join(allowed)}")

    def obj(key):
        if not isinstance(need(key), dict):
            raise ExchangeError(name, f"{key} muss ein Objekt sein")
        return info[key]

    for table in TABLES:
        if not isinstance(obj("pruefsummen").get(table), str):
            raise ExchangeError(name, f"Pflichtangabe pruefsummen[{table}] fehlt")
    line = obj("linie")
    for key in ("u0_x_m", "u0_y_m", "richtung_x", "richtung_y"):
        if not _finite(line.get(key)):
            raise ExchangeError(name, f"linie.{key} fehlt oder ist keine Zahl")
    if abs(math.hypot(line["richtung_x"], line["richtung_y"]) - 1.0) > 1e-6:
        raise ExchangeError(name, "linie: die Richtung ist kein Einheitsvektor")
    choice("wellenart", WAVE_NAMES)
    if not _finite(need("zeitnullpunkt_ms")):
        raise ExchangeError(name, "zeitnullpunkt_ms muss eine endliche Zahl sein")
    choice("pick_phase", PHASES)
    choice("komponente", COMPONENTS)
    units = obj("einheiten")
    for key, unit in UNITS.items():
        if units.get(key) != unit:
            raise ExchangeError(name, f"einheiten.{key} = {units.get(key)!r}; erlaubt ist nur {unit!r}")
    text("hoehenbezug")
    text("statik")
    for reason, count in obj("ausgeschlossen").items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ExchangeError(name, f"ausgeschlossen[{reason}] muss eine Anzahl sein")
    if info.get("unc_art") not in (None, "gemessen", "vereinbart"):
        raise ExchangeError(name, f"unc_art = {info['unc_art']!r} ist unbekannt; erlaubt: gemessen, vereinbart")
    obj("herkunft")
    return info


def _table(folder: Path, name: str, columns) -> list:
    """Rows as ``(line, dict)``; ``line`` counts from 1, the header line included."""
    try:
        with open(folder / name, newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            names = list(reader.fieldnames or [])
            for c in names:
                if c and names.count(c) > 1:
                    raise ExchangeError(name, f"Spalte {c} steht doppelt", 1)
            missing = [c for c in columns if c not in names]
            if missing:
                raise ExchangeError(name, f"Spalte {missing[0]} fehlt", 1)
            rows = []
            for row in reader:
                if None in row or any(row[c] is None for c in columns):
                    raise ExchangeError(name, "falsche Zahl von Feldern", reader.line_num)
                rows.append((reader.line_num, row))
            return rows
    except UnicodeDecodeError as error:
        raise ExchangeError(name, "nicht als UTF-8 lesbar") from error
    except csv.Error as error:
        raise ExchangeError(name, f"nicht als CSV lesbar: {error}", reader.line_num) from error


def _int(name, line, row, key) -> int:
    try:
        return int(row[key].strip())
    except ValueError as error:
        raise ExchangeError(name, f"{key} = {row[key]!r} ist keine ganze Zahl", line) from error


def _float(name, line, row, key) -> float:
    try:
        value = float(row[key])
    except ValueError as error:
        raise ExchangeError(name, f"{key} = {row[key]!r} ist keine Zahl", line) from error
    if not math.isfinite(value):
        raise ExchangeError(name, f"{key} ist nicht endlich", line)
    return value


def read_exchange(folder) -> Exchange:
    folder = Path(folder)
    info = _description(folder)
    checksums = {"austausch.json": file_sha256(folder / "austausch.json")}
    for name in TABLES:
        if not (folder / name).is_file():
            raise ExchangeError(name, "Datei fehlt")
        checksums[name] = file_sha256(folder / name)
        if checksums[name] != info["pruefsummen"][name].lower():
            raise ExchangeError(name, "die Prüfsumme stimmt nicht mit austausch.json überein")

    line_info = info["linie"]
    ux, uy = line_info["richtung_x"], line_info["richtung_y"]
    stations: dict = {}
    name = "stationen.csv"
    for line, row in _table(folder, name, ("ART", "STATION", "U_M", "HOEHE_M", "X_M", "Y_M")):
        kind = row["ART"].strip()
        if kind not in (SOURCE, RECEIVER):
            raise ExchangeError(name, f"ART = {kind!r}; erlaubt: {SOURCE}, {RECEIVER}", line)
        key = (kind, _int(name, line, row, "STATION"))
        if key in stations:
            raise ExchangeError(name, f"{kind} {key[1]} steht schon in Zeile {stations[key]['line']}", line)
        s = {k: _float(name, line, row, c) for k, c in (("u", "U_M"), ("height", "HOEHE_M"), ("x", "X_M"), ("y", "Y_M"))}
        s["depth"] = _float(name, line, row, "TIEFE_M") if (row.get("TIEFE_M") or "").strip() else 0.0
        dx, dy = s["x"] - line_info["u0_x_m"], s["y"] - line_info["u0_y_m"]
        if abs(dx * ux + dy * uy - s["u"]) > OFFSET_TOLERANCE_M:
            raise ExchangeError(name, f"U_M = {s['u']:g} passt nicht zu den Koordinaten ({dx * ux + dy * uy:.2f} m)", line)
        s["cross"] = dy * ux - dx * uy
        s["line"] = line
        stations[key] = s

    files = {}
    name = "dateien.csv"
    for line, row in _table(folder, name, ("DATEI", "SHA256")):
        key = row["DATEI"].strip()
        digest = row["SHA256"].strip().lower()
        if key in files:
            raise ExchangeError(name, f"{key} steht doppelt", line)
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ExchangeError(name, f"SHA256 von {key} ist keine Prüfsumme", line)
        files[key] = digest

    name = "spuren.csv"
    traces: dict = {}
    places: dict = {}
    shot_source: dict = {}                       # FFID -> (source station, line)
    for line, row in _table(folder, name, ("FFID", "CHANNEL", "SRC_STATION", "REC_STATION", "DATEI", "SPUR")):
        t = {k: _int(name, line, row, c) for k, c in (("ffid", "FFID"), ("channel", "CHANNEL"), ("src", "SRC_STATION"),
                                                      ("rec", "REC_STATION"), ("trace", "SPUR"))}
        t["file"] = row["DATEI"].strip()
        if t["file"] not in files:
            raise ExchangeError(name, f"{t['file']} steht nicht in dateien.csv", line)
        if t["trace"] < 1:
            raise ExchangeError(name, "SPUR zählt ab 1", line)
        key, place = (t["ffid"], t["channel"]), (t["file"], t["trace"])
        if place in places:
            raise ExchangeError(name, f"Spur {place[1]} von {place[0]} steht schon in Zeile {places[place]}", line)
        places[place] = line
        first = shot_source.setdefault(t["ffid"], (t["src"], line))
        if first[0] != t["src"]:
            raise ExchangeError(name, f"FFID {t['ffid']} hat hier Quelle {t['src']}, in Zeile {first[1]} Quelle {first[0]}", line)
        t["line"] = line
        traces.setdefault(key, []).append(t)

    name = "picks.csv"
    picks, seen, pairs = [], {}, {}
    n_rows = n_before = 0
    for line, row in _table(folder, name, ("FFID", "CHANNEL", "SRC_STATION", "REC_STATION", "OFFSET_M", "PICK_TIME_MS")):
        n_rows += 1
        p = {k: _int(name, line, row, c) for k, c in (("ffid", "FFID"), ("channel", "CHANNEL"), ("src", "SRC_STATION"),
                                                      ("rec", "REC_STATION"))}
        p["offset"] = _float(name, line, row, "OFFSET_M")
        p["time"] = _float(name, line, row, "PICK_TIME_MS")
        p["unc"] = _float(name, line, row, "UNC_MS") if (row.get("UNC_MS") or "").strip() else None
        if p["unc"] is not None:
            if info.get("unc_art") is None:
                raise ExchangeError("austausch.json", f"Pflichtangabe unc_art fehlt (picks.csv, Zeile {line} hat UNC_MS)")
            if p["unc"] <= 0:
                raise ExchangeError(name, "UNC_MS muss positiv sein", line)
        key, pair = (p["ffid"], p["channel"]), (p["src"], p["rec"])
        if key in seen:
            raise ExchangeError(name, f"FFID {key[0]}, CHANNEL {key[1]} steht schon in Zeile {seen[key]}", line)
        if pair in pairs:
            raise ExchangeError(name, f"Stationspaar {pair[0]} - {pair[1]} steht schon in Zeile {pairs[pair]}", line)
        seen[key], pairs[pair] = line, line
        hits = traces.get(key, [])
        if len(hits) != 1:
            where = "keine Spur" if not hits else "mehrere Spuren (Zeilen " + ", ".join(str(h["line"]) for h in hits) + ")"
            raise ExchangeError(name, f"FFID {key[0]}, CHANNEL {key[1]} trifft {where} in spuren.csv", line)
        if (hits[0]["src"], hits[0]["rec"]) != pair:
            raise ExchangeError(name, f"Stationen {pair} weichen von spuren.csv, Zeile {hits[0]['line']} ab", line)
        ends = []
        for kind, station in ((SOURCE, p["src"]), (RECEIVER, p["rec"])):
            if (kind, station) not in stations:
                raise ExchangeError(name, f"{kind} {station} fehlt in stationen.csv", line)
            ends.append(stations[kind, station])
        dist = math.hypot(ends[1]["x"] - ends[0]["x"], ends[1]["y"] - ends[0]["y"])
        if abs(dist - p["offset"]) > OFFSET_TOLERANCE_M:
            raise ExchangeError(name, f"OFFSET_M = {p['offset']:g} passt nicht zu den Koordinaten ({dist:.2f} m)", line)
        p.update(file=hits[0]["file"], trace=hits[0]["trace"], line=line, direction=int(np.sign(ends[1]["u"] - ends[0]["u"])))
        if p["time"] <= info["zeitnullpunkt_ms"]:
            n_before += 1
            continue
        picks.append(p)
    if not picks:
        raise ExchangeError(name, "keine brauchbaren Picks")
    return Exchange(info, checksums, picks, stations, n_rows, n_before, len(files))


# ---------------------------------------------------------------------------
# control group and export
# ---------------------------------------------------------------------------


def control_rule(cfg: dict) -> dict:
    rule = cfg.get("control")
    keys = ("first_station", "period", "start", "length")
    if not isinstance(rule, dict) or any(isinstance(rule.get(k), bool) or not isinstance(rule.get(k), int) for k in keys):
        raise ValueError(f"control needs the integers {', '.join(keys)}")
    rule = {k: rule[k] for k in keys}
    if not (rule["period"] > 0 and rule["length"] > 0 and 0 <= rule["start"]
            and rule["start"] + rule["length"] <= rule["period"]):
        raise ValueError("control: the block must lie inside one period")
    return rule


def in_block(station, rule: dict):
    k = (np.asarray(station) - rule["first_station"]) % rule["period"]
    return (k >= rule["start"]) & (k < rule["start"] + rule["length"])


def control_mask(ex: Exchange, rule: dict) -> np.ndarray:
    a = ex.arrays()
    return in_block(a["src"], rule) | in_block(a["rec"], rule)


def write_csv(path: Path, header, rows) -> str:
    with open(path, "w", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    return file_sha256(path)


def match_points(ex: Exchange, kind: str, points: np.ndarray, spec: dict, dh: float, *, partial: bool = False) -> dict:
    """Station -> 0-based index of its point in a source or receiver file (contract section 5).
    ``partial``: the file may hold fewer points than the folder has stations, but no other points."""
    shift, datum = float(spec["u_shift_m"]), float(spec["y_datum_m"])
    ytol = float(spec.get("y_tolerance_m", 2.0 * dh))
    used: dict = {}
    out = {}
    for (k, station), s in ex.stations.items():
        if k != kind:
            continue
        x, y = s["u"] + shift, datum - s["height"] + s["depth"]
        hit = np.nonzero((np.abs(points[:, 0] - x) <= 0.5 * dh + 1e-6) & (np.abs(points[:, 1] - y) <= ytol + 1e-6))[0]
        if partial and hit.size == 0:
            continue
        if hit.size != 1:
            raise ExchangeError("stationen.csv", f"{kind} {station} (x = {x:.2f} m, y = {y:.2f} m) trifft {hit.size} Punkte "
                                "der Gitterdatei statt genau einen", s["line"])
        n = int(hit[0])
        if n in used:
            raise ExchangeError("stationen.csv", f"{kind} {station} und {used[n]} treffen denselben Gitterpunkt", s["line"])
        used[n] = station
        out[station] = n
    if partial and len(out) != len(points):
        raise ExchangeError("stationen.csv", f"nur {len(out)} von {len(points)} Punkten der Gitterdatei sind {kind}-Stationen")
    return out


PICK_EXPORT_HEADER = ("FFID", "CHANNEL", "SRC_STATION", "REC_STATION", "PICK_TIME_MS", "UNCERTAINTY_MS")
EXPORT_FILES = ("picks_alle.csv", "picks_ohne_kontrolle.csv", "zuordnung.json", "picks_pruefrechnung.csv",
                "zuordnung_pruefrechnung.json")


def export_rows(ex: Exchange) -> list:
    return [(p["ffid"], p["channel"], p["src"], p["rec"], f"{p['time'] - ex.t0_ms:.6f}",
             "" if p["unc"] is None else f"{p['unc']:g}") for p in ex.picks]


def export(cfg: dict, base: Path) -> dict:
    """Pick tables and key mapping for ``picks.format = seissorc_csv`` of the other commands."""
    from tools.denise_case.geometry import read_receivers, read_sources

    out = base / cfg["export_dir"]
    for name in EXPORT_FILES:                    # a stopped export must not leave older files behind
        (out / name).unlink(missing_ok=True)
    ex = read_exchange(base / cfg["exchange"])
    ctl = control_mask(ex, control_rule(cfg))
    spec = cfg["start_model"]
    dh = float(spec["grid"]["dh"])
    src = np.array([[s.x_m, s.y_m] for s in read_sources(base / spec["sources"])])
    rec = np.array([[r.x_m, r.y_m] for r in read_receivers(base / spec["receivers"])])
    mapping = {"shot": {str(k): v + 1 for k, v in match_points(ex, SOURCE, src, spec, dh).items()},
               "receiver": {str(k): v + 1 for k, v in match_points(ex, RECEIVER, rec, spec, dh).items()}}
    out.mkdir(parents=True, exist_ok=True)
    header = PICK_EXPORT_HEADER
    written = {}
    every = export_rows(ex)
    for name, rows in (("picks_alle.csv", every), ("picks_ohne_kontrolle.csv", [r for r, c in zip(every, ctl) if not c])):
        written[name] = {"n": len(rows), "sha256": write_csv(out / name, header, rows)}
    (out / "zuordnung.json").write_bytes((json.dumps(mapping, indent=1) + "\n").encode())
    if (cfg.get("check") or {}).get("sources"):
        # a check run with some of the shots has its own source file
        few = np.array([[s.x_m, s.y_m] for s in read_sources(base / cfg["check"]["sources"])])
        shots = {str(k): v + 1 for k, v in match_points(ex, SOURCE, few, spec, dh, partial=True).items()}
        rows = [row for row in every if str(row[2]) in shots]
        written["picks_pruefrechnung.csv"] = {"n": len(rows), "sha256": write_csv(out / "picks_pruefrechnung.csv", header, rows)}
        (out / "zuordnung_pruefrechnung.json").write_bytes(
            (json.dumps(dict(mapping, shot=shots), indent=1) + "\n").encode())
    return {"command": "export", "written": written, "control_picks": int(ctl.sum())}
