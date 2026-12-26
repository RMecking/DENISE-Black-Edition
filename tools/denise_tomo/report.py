"""Check report for an exchange folder (docs/feld_pruefkette_01_contract.md, section 5)."""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.denise_case.model_io import read_grid
from tools.denise_case.seismic import read_su

from . import eikonal
from .core import WAVES, ConfigError, _path, load_inputs, sha256
from .exchange import (PICK_EXPORT_HEADER, RECEIVER, SOURCE, Exchange, ExchangeError, control_mask, control_rule, export_rows,
                       file_sha256, match_points, read_exchange, write_csv)

CONTRACT = "docs/feld_pruefkette_01_contract.md"
GROUPS = {"jump_ms": 20.0, "half_window": 5, "min_channels": 2, "max_channels": 20, "size_ratio": 0.5}
RECIPROCITY = {"class_m": 250.0, "warn_ms": 10.0, "max_distance_m": 5.0}
POLARITY_DEG = 135.0
REPORT_FILES = ("pruefbericht.md", "pruefbericht.json", "kontrolle.csv", "picks_geprueft.csv", "geometrie.csv",
                "gegenrichtungen.csv", "pickgruppen.csv", "spruenge.csv", "startmodell_reste.csv",
                "stationen_reste.csv", "aenderung.csv", "lauf.json")
PICK_HEADER = ("FFID", "CHANNEL", "SRC_STATION", "REC_STATION", "OFFSET_M", "PICK_TIME_MS", "UNC_MS", "DATEI", "SPUR")


def _num(v, nd=3):
    """Rounded number for the tables and the JSON file; no negative zero."""
    return None if v is None or not np.isfinite(v) else round(float(v), nd) + 0.0


def _rms(v) -> float:
    return float(np.sqrt(np.mean(np.square(v))))


def _stats(v) -> dict:
    return {"n": int(len(v)), "median_ms": _num(np.median(v)) if len(v) else None, "rms_ms": _num(_rms(v)) if len(v) else None}


def tool_digest() -> str:
    """SHA-256 over the Python and C sources of the tool, independent of line endings."""
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for p in sorted(here.iterdir()):
        if p.suffix in (".py", ".c"):
            h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# parts of the report
# ---------------------------------------------------------------------------


def geometry_rows(ex: Exchange) -> list:
    rows = []
    for kind in (SOURCE, RECEIVER):
        items = sorted((s["u"], n, s) for (k, n), s in ex.stations.items() if k == kind)
        for i, (u, n, s) in enumerate(items):
            slope = None
            if i + 1 < len(items) and items[i + 1][0] > u:
                slope = 100.0 * (items[i + 1][2]["height"] - s["height"]) / (items[i + 1][0] - u)
            rows.append((kind, n, _num(u, 2), _num(s["height"], 2), _num(s["depth"], 2), _num(s["cross"], 2), _num(slope, 1)))
    return rows


def reciprocity(ex: Exchange, opt: dict) -> tuple[list, list, dict | None]:
    """Pairs ``(pick a -> b, pick b -> a)`` with ``u_a < u_b``, the classes, and the largest distance between the source
    and the receiver that carry the same station number."""
    times = {(p["src"], p["rec"]): p for p in ex.picks}
    pairs = []
    for (a, b), p in sorted(times.items()):
        q = times.get((b, a))
        if p["direction"] > 0 and q is not None and q["direction"] < 0:
            pairs.append((p, q))
    width = float(opt["class_m"])
    if not width > 0:
        raise ConfigError("reciprocity.class_m must be positive")
    off = np.array([p["offset"] for p, _ in pairs])
    diff = np.array([p["time"] - q["time"] for p, q in pairs])
    classes = []
    if len(pairs):
        k = np.floor(off / width).astype(int)
        for c in range(k.max() + 1):
            v = diff[k == c]
            if len(v):
                med = float(np.median(v))
                classes.append({"offset_m": [c * width, (c + 1) * width], "n": int(len(v)), "median_ms": _num(med),
                                "warning": bool(abs(med) > opt["warn_ms"])})
    apart = [(float(np.hypot(*(ex.stations[SOURCE, n][k] - ex.stations[RECEIVER, n][k] for k in ("x", "y")))), n)
             for n in sorted({p[k] for p, _ in pairs for k in ("src", "rec")})]
    far = max(apart, key=lambda v: v[0], default=None)
    return pairs, classes, None if far is None else {"distance_m": _num(far[0], 2), "station": far[1],
                                                     "warning": far[0] > opt["max_distance_m"]}


def pick_groups(ex: Exchange, opt: dict) -> tuple[list, list]:
    """Groups of shifted picks and the remaining single jumps (contract section 5, item 4)."""
    sides = defaultdict(dict)
    for p in ex.picks:
        sides[p["ffid"], p["direction"]][p["channel"]] = p
    hw = int(opt["half_window"])
    groups, singles = [], []
    for (ffid, direction), g in sorted(sides.items()):
        cs = sorted(g)
        steps = []                               # index, lower channel, time step, offset step
        for i in range(len(cs) - 1):
            if cs[i + 1] - cs[i] == 1:
                a, b = g[cs[i]], g[cs[i + 1]]
                steps.append((i, cs[i], b["time"] - a["time"], b["offset"] - a["offset"]))
        jumps = []
        for i, c, dt, dx in steps:
            slopes = [t / x if x else 0.0 for j, _, t, x in steps if abs(j - i) <= hw]
            e = dt - float(np.median(slopes)) * dx
            if abs(e) > opt["jump_ms"]:
                jumps.append((c, e))
        def encloses(n):
            (c1, e1), (c2, e2) = jumps[n], jumps[n + 1]
            return e1 * e2 < 0 and opt["min_channels"] <= c2 - c1 <= opt["max_channels"] \
                and abs(e1 + e2) <= opt["size_ratio"] * max(abs(e1), abs(e2))

        used = set()
        n = 0
        while n < len(jumps) - 1:
            last = n
            while last < len(jumps) - 1 and encloses(last):
                last += 1
            # jumps n .. last: an even number pairs off in one way only; an odd number does not, all readings are listed
            unclear = (last - n) % 2 == 0
            note = "mehrdeutig" if unclear else "benachbart" if last - n > 1 else ""
            for m in range(n, last, 1 if unclear else 2):
                (c1, e1), (c2, e2) = jumps[m], jumps[m + 1]
                members = [g[c] for c in range(c1 + 1, c2 + 1) if c in g]
                groups.append({"ffid": ffid, "direction": direction, "channels": [p["channel"] for p in members],
                               "src": members[0]["src"], "rec": [p["rec"] for p in members],
                               "shift_ms": _num(0.5 * (e1 - e2)), "note": note, "file": members[0]["file"],
                               "traces": [p["trace"] for p in members]})
                used |= {m, m + 1}
            n = last + 1
        singles += [(ffid, c, g[c]["src"], g[c]["rec"], g[c + 1]["rec"], _num(e), g[c]["file"], g[c]["trace"])
                    for n, (c, e) in enumerate(jumps) if n not in used]
    return groups, singles


def start_residuals(ex: Exchange, spec: dict, base: Path) -> tuple[np.ndarray, dict]:
    """Pick minus time zero minus constant minus travel time through the start model (ms)."""
    wave = ex.info["wellenart"]
    cfg = {k: spec[k] for k in ("grid", "mask", "fw", "fdorder", "sources", "receivers") if k in spec}
    inp = load_inputs(dict(cfg, wave=wave), base, need_picks=False)
    vp = _path(base, spec["velocity"])
    v = read_grid(vp, inp.nx, inp.ny).astype(float)
    if not np.all(np.isfinite(v[inp.soil])) or np.any(v[inp.soil] <= 0):
        raise ConfigError("the start velocity must be positive on soil nodes")
    src = match_points(ex, SOURCE, inp.sources, spec, inp.dh)
    rec = match_points(ex, RECEIVER, inp.receivers, spec, inp.dh)
    s = np.where(inp.soil, 1.0 / np.where(inp.soil, v, 1.0), 1.0)
    constant = spec.get("constant_c_ms", 0.0)
    if isinstance(constant, bool) or not isinstance(constant, (int, float)) or not np.isfinite(constant):
        raise ConfigError("start_model.constant_c_ms must be a finite number")
    constant = float(constant)
    by_shot = defaultdict(list)
    for n, p in enumerate(ex.picks):
        by_shot[src[p["src"]]].append(n)
    shots = sorted(by_shot)
    out = np.empty(len(ex.picks))
    backend = None
    for i in range(0, len(shots), 8):            # few shots at a time: the solver keeps every field in memory
        part = shots[i:i + 8]
        tt = eikonal.solve(s, inp.soil, inp.dh, inp.sources[part], backend=spec.get("backend", "auto"),
                           skin=bool(spec.get("surface_skin", True)))
        backend = tt.backend
        for k, shot in enumerate(part):
            ids = by_shot[shot]
            xy = inp.receivers[[rec[ex.picks[n]["rec"]] for n in ids]]
            t = tt.at(k, xy[:, 0], xy[:, 1]) * 1e3
            out[ids] = [ex.picks[n]["time"] for n in ids] - t
    out -= ex.t0_ms + constant
    if not np.all(np.isfinite(out)):
        raise ConfigError("travel times in the start model are not finite")
    files = dict(inp.files, velocity={"path": str(spec["velocity"]), "sha256": sha256(vp)})
    return out, {"files": files, "backend": backend, "constant_c_ms": constant, "wave": wave, "main": WAVES[wave][0]}


def built_without_control(spec: dict, base: Path, ex: Exchange, ctl: np.ndarray) -> dict:
    """Contract section 4: independent only if the named file is the export of this folder without its control picks."""
    if not ctl.any() or ctl.all():
        return {"independent": False, "reason": "die Kontrollgruppe ist leer" if not ctl.any() else "alle Picks sind Kontroll-Picks"}
    name = spec.get("built_from")
    if not name:
        return {"independent": False, "reason": "kein Pick-Satz angegeben, aus dem das Startmodell gebaut wurde"}
    path = _path(base, name)
    with open(path, newline="", encoding="utf-8") as stream:
        table = [tuple(row) for row in csv.reader(stream)]
    every = [tuple(str(v) for v in row) for row in export_rows(ex)]
    if not table or table[0] != PICK_EXPORT_HEADER or not set(table[1:]) <= set(every) or len(table) != len(set(table)):
        raise ConfigError(f"start_model.built_from: {name} was not written by export from this exchange folder")
    n = len(set(table[1:]) & {row for row, c in zip(every, ctl) if c})
    whole = set(table[1:]) == {row for row, c in zip(every, ctl) if not c}
    return {"independent": whole, "file_sha256": file_sha256(path), "control_picks_used": n,
            "reason": f"{name} enthält {n} Kontroll-Picks" + ("" if whole or n else ", ist aber nicht der ganze übrige Satz")}


def residual_classes(a: dict, res: np.ndarray, ctl: np.ndarray, edges, warn: float) -> list:
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (a["offset"] >= lo) & (a["offset"] < hi)
        row = {"offset_m": [lo, hi], "all": _stats(res[m]), "plus": _stats(res[m & (a["direction"] > 0)]),
               "minus": _stats(res[m & (a["direction"] < 0)]), "control": _stats(res[m & ctl]), "rest": _stats(res[m & ~ctl])}
        row["warning"] = [k for k in ("all", "plus", "minus") if row[k]["n"] and abs(row[k]["median_ms"]) > warn]
        rows.append(row)
    return rows


def station_residuals(a: dict, res: np.ndarray, edges) -> tuple[list, dict]:
    """What stays with a station once the median of offset class and direction is off."""
    left = res.copy()
    k = np.digitize(a["offset"], edges)
    for key in {(int(c), int(d)) for c, d in zip(k, a["direction"])}:
        m = (k == key[0]) & (a["direction"] == key[1])
        left[m] -= np.median(left[m])
    rows, final = [], left.copy()
    for kind, col in ((SOURCE, "src"), (RECEIVER, "rec")):
        for st in np.unique(a[col]):
            m = a[col] == st
            med = float(np.median(left[m]))
            rows.append((kind, int(st), int(m.sum()), _num(med)))
            final[m] -= med
    return rows, {"rms_ms": _num(_rms(res)), "rms_without_direction_ms": _num(_rms(left)),
                  "rms_without_direction_and_station_ms": _num(_rms(final))}


def pick_rows(ex: Exchange) -> list:
    return [(p["ffid"], p["channel"], p["src"], p["rec"], repr(p["offset"]), repr(p["time"]),
             "" if p["unc"] is None else repr(p["unc"]), p["file"], p["trace"]) for p in ex.picks]


def compare(ex: Exchange, old_dir: Path) -> tuple[list, dict]:
    old = json.loads((old_dir / "pruefbericht.json").read_text(encoding="utf-8"))
    path = old_dir / "picks_geprueft.csv"
    if file_sha256(path) != old["files"]["picks_geprueft.csv"]:
        raise ConfigError("compare: picks_geprueft.csv of the earlier report was altered")
    with open(path, newline="", encoding="utf-8") as stream:
        before = {(int(r["FFID"]), int(r["CHANNEL"])): tuple(r[c] for c in PICK_HEADER) for r in csv.DictReader(stream)}
    after = {(r[0], r[1]): tuple(str(v) for v in r) for r in pick_rows(ex)}
    rows, count = [], {"geändert": 0, "neu": 0, "entfernt": 0}
    for key in sorted(before.keys() | after.keys()):
        b, n = before.get(key), after.get(key)
        if b == n:
            continue
        kind = "neu" if b is None else "entfernt" if n is None else "geändert"
        count[kind] += 1
        ref = n or b
        tb, tn = (None if v is None else float(v[5]) for v in (b, n))
        other = "" if b is None or n is None else " ".join(PICK_HEADER[i] for i in range(2, len(PICK_HEADER))
                                                           if i != 5 and b[i] != n[i])
        rows.append((kind, key[0], key[1], ref[2], ref[3], "" if tb is None else repr(tb), "" if tn is None else repr(tn),
                     "" if tb is None or tn is None else _num(tn - tb), other))
    return rows, {"counts": count, "picks_sha256_before": old["exchange"]["picks.csv"],
                  "picks_sha256_after": ex.checksums["picks.csv"]}


def window_levels(x: np.ndarray, dt: float, pick_s: float, minus: float, plus: float) -> tuple[float, float]:
    """rms in the window ``pick - minus .. pick + plus`` and before it; sample i lies at (i + 1) dt as in ``check``."""
    t = (np.arange(len(x)) + 1) * dt
    parts = x[(t >= pick_s - minus) & (t <= pick_s + plus)], x[t < pick_s - minus]
    return tuple(_rms(v) if len(v) else np.nan for v in parts)


def level_classes(offset, observed, noise, synthetic, edges) -> list:
    """Per offset class (upper edge included, as in ``check``): median level in dB against the first class that has
    traces, and the median of noise over signal in percent."""
    first, rows = None, []
    for a, b in edges:
        m = (offset > a) & (offset <= b) & (observed > 0) & (synthetic > 0)
        if not m.any():
            rows.append({"observed_db": None, "synthetic_db": None, "noise_percent": None})
            continue
        level = np.array([np.median(observed[m]), np.median(synthetic[m])])
        first = level if first is None else first
        db = 20.0 * np.log10(level / first)
        q = (noise[m] / observed[m])[np.isfinite(noise[m])]
        rows.append({"observed_db": _num(db[0]), "synthetic_db": _num(db[1]),
                     "noise_percent": _num(100.0 * np.median(q)) if len(q) else None})
    return rows


def check_run(cfg: dict, base: Path, ex: Exchange) -> dict:
    """Classes of ``check`` and traces that look reversed, traced back to FFID and channel."""
    from tools.denise_case.geometry import read_receivers, read_sources

    spec, start = cfg["check"], cfg["start_model"]
    folder = _path(base, spec["output_dir"])
    summary = json.loads((folder / "check.json").read_text(encoding="utf-8"))
    dh = float(start["grid"]["dh"])
    station = {}
    for key, kind, read in (("sources", SOURCE, read_sources), ("receivers", RECEIVER, read_receivers)):
        path = _path(base, spec.get(key, start[key]))
        if summary["inputs"][key]["sha256"] != sha256(path):
            raise ConfigError(f"check.{key}: not the file the check run used")
        points = np.array([[p.x_m, p.y_m] for p in read(path)])
        station[key] = {n: st for st, n in match_points(ex, kind, points, start, dh, partial=True).items()}
    picks = {(p["src"], p["rec"]): p for p in ex.picks}
    flagged, n = [], 0
    minus, plus = summary["window_s"]
    shots, levels, wave_files = {}, [], {}

    def shot_file(key, shot):
        if (key, shot) not in shots:
            name = str(spec[key]).format(shot=shot)
            wave_files[name] = file_sha256(_path(base, name))
            shots[key, shot] = read_su(_path(base, name), component="check")
        return shots[key, shot]

    with open(folder / "check_traces.csv", newline="", encoding="ascii") as stream:
        for row in csv.DictReader(stream):
            n += 1
            shot, k = int(row["shot"]), int(row["receiver"]) - 1
            p = picks.get((station["sources"].get(shot - 1), station["receivers"].get(k)))
            if p is None:
                raise ConfigError(f"check: shot {shot}, receiver {k + 1} of check_traces.csv has no pick in the exchange folder")
            level = []
            for key in ("observed", "synthetic"):
                traces = shot_file(key, shot)
                if len(traces) != len(station["receivers"]):
                    raise ConfigError(f"check.{key}: shot {shot} holds {len(traces)} traces, expected {len(station['receivers'])}")
                level += window_levels(traces[k].samples.astype(float), traces[k].dt_s, (p["time"] - ex.t0_ms) * 1e-3, minus, plus)
            levels.append([float(row["offset_m"]), *level[:3]])
            if abs(float(row["M2_deg"])) > POLARITY_DEG:
                flagged.append({"ffid": p["ffid"], "channel": p["channel"], "src": p["src"], "rec": p["rec"],
                                "rotation_deg": float(row["M2_deg"]), "file": p["file"], "trace": p["trace"]})
    table = np.array(levels, dtype=float).reshape(-1, 4)
    extra = level_classes(*table.T, [c["offset_m"] for c in summary["classes"]])
    return {"n": n, "classes": [{**c, **e} for c, e in zip(summary["classes"], extra)], "window_s": [minus, plus],
            "wave_files": wave_files, "reversed": flagged, "check_json_sha256": file_sha256(folder / "check.json")}


# ---------------------------------------------------------------------------
# the command
# ---------------------------------------------------------------------------


def _options(cfg: dict, name: str, default: dict) -> dict:
    given = cfg.get(name) or {}
    unknown = set(given) - set(default)
    if unknown:
        raise ConfigError(f"{name}: unknown setting {sorted(unknown)[0]}")
    return {**default, **given}


def _edges(cfg: dict) -> list:
    edges = [float(v) for v in cfg.get("offset_classes_m", (0.0, 50.0, 200.0, 700.0, 1500.0, 2500.0, 5000.0))]
    if len(edges) < 2 or any(b <= a for a, b in zip(edges[:-1], edges[1:])):
        raise ConfigError("offset_classes_m must increase")
    return edges


def _git_state() -> str | None:
    try:
        r = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
                           cwd=Path(__file__).resolve().parent, text=True, capture_output=True, timeout=20)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def report(cfg: dict, base: Path, *, progress=print) -> dict:
    began = time.monotonic()
    out = _path(base, cfg["output_dir"])
    existing = [out / n for n in REPORT_FILES if (out / n).exists()]
    if existing and not cfg.get("overwrite", False):
        raise ConfigError(f"{cfg['output_dir']} already holds a report (set overwrite)")
    if cfg.get("compare") and _path(base, cfg["compare"]).resolve() == out.resolve():
        raise ConfigError("compare must name another directory than output_dir")
    for p in existing:                           # a stopped run must not leave an older report behind
        p.unlink()
    groups_opt = _options(cfg, "groups", GROUPS)
    reci_opt = _options(cfg, "reciprocity", RECIPROCITY)
    rule = control_rule(cfg)
    edges = _edges(cfg)
    warn = float(cfg.get("warn_median_ms", 10.0))
    progress("reading the exchange folder")
    ex = read_exchange(_path(base, cfg["exchange"]))
    a = ex.arrays()
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    ctl = control_mask(ex, rule)
    files["kontrolle.csv"] = write_csv(out / "kontrolle.csv", ("FFID", "CHANNEL", "SRC_STATION", "REC_STATION", "KONTROLLE"),
                                       [(p["ffid"], p["channel"], p["src"], p["rec"], int(c)) for p, c in zip(ex.picks, ctl)])
    # ---- from here on the start model may be opened
    start = res = check = change = None
    change_rows = []
    if cfg.get("start_model"):
        progress("travel times in the start model")
        spec = cfg["start_model"]
        control = built_without_control(spec, base, ex, ctl)
        res, start = start_residuals(ex, spec, base)
        start["control"] = control
        start["classes"] = residual_classes(a, res, ctl, edges, warn)
        start["outside_classes"] = int(((a["offset"] < edges[0]) | (a["offset"] >= edges[-1])).sum())
        station_rows, start["parts"] = station_residuals(a, res, edges)
        if cfg.get("check"):
            check = check_run(cfg, base, ex)
    elif cfg.get("check"):
        raise ConfigError("check needs start_model")
    if cfg.get("compare"):
        change_rows, change = compare(ex, _path(base, cfg["compare"]))
    pairs, classes, apart = reciprocity(ex, reci_opt)
    groups, singles = pick_groups(ex, groups_opt)
    geometry = geometry_rows(ex)

    files["picks_geprueft.csv"] = write_csv(out / "picks_geprueft.csv", PICK_HEADER, pick_rows(ex))
    files["geometrie.csv"] = write_csv(out / "geometrie.csv", ("ART", "STATION", "U_M", "HOEHE_M", "TIEFE_M", "QUERABSTAND_M",
                                                               "NEIGUNG_PROZENT"), geometry)
    files["gegenrichtungen.csv"] = write_csv(out / "gegenrichtungen.csv", (
        "STATION_A", "STATION_B", "OFFSET_M", "DIFFERENZ_MS", "FFID_AB", "CHANNEL_AB", "DATEI_AB", "SPUR_AB", "FFID_BA",
        "CHANNEL_BA", "DATEI_BA", "SPUR_BA"),
        [(p["src"], p["rec"], _num(p["offset"]), _num(p["time"] - q["time"]),
          *(v[k] for v in (p, q) for k in ("ffid", "channel", "file", "trace"))) for p, q in pairs])
    files["pickgruppen.csv"] = write_csv(
        out / "pickgruppen.csv", ("GRUPPE", "FFID", "CHANNEL", "SRC_STATION", "REC_STATION", "VERSATZ_MS", "DATEI", "SPUR", "HINWEIS"),
        [(n, g["ffid"], c, g["src"], r, g["shift_ms"], g["file"], t, g["note"]) for n, g in enumerate(groups, 1)
         for c, r, t in zip(g["channels"], g["rec"], g["traces"])])
    files["spruenge.csv"] = write_csv(out / "spruenge.csv", ("FFID", "CHANNEL", "SRC_STATION", "REC_STATION",
                                                             "REC_STATION_DANACH", "SPRUNG_MS", "DATEI", "SPUR"), singles)
    if start:
        files["startmodell_reste.csv"] = write_csv(
            out / "startmodell_reste.csv", ("FFID", "CHANNEL", "SRC_STATION", "REC_STATION", "OFFSET_M", "RICHTUNG", "KONTROLLE",
                                            "REST_MS", "DATEI", "SPUR"),
            [(p["ffid"], p["channel"], p["src"], p["rec"], p["offset"], p["direction"], int(c), _num(r), p["file"], p["trace"])
             for p, c, r in zip(ex.picks, ctl, res)])
        files["stationen_reste.csv"] = write_csv(out / "stationen_reste.csv", ("ART", "STATION", "PICKS", "REST_MS"), station_rows)
    if change:
        files["aenderung.csv"] = write_csv(out / "aenderung.csv", ("ART", "FFID", "CHANNEL", "SRC_STATION", "REC_STATION",
                                                                   "ZEIT_ALT_MS", "ZEIT_NEU_MS", "DIFFERENZ_MS", "WEITERE_SPALTEN"),
                                           change_rows)
    warnings = []
    info = ex.info
    if info["hoehenbezug"].strip().lower().startswith("unbekannt"):
        warnings.append("Höhenbezug unbekannt")
    if info.get("unc_art") == "vereinbart":
        warnings.append("Unsicherheiten sind vereinbarte Richtwerte, nicht gemessen")
    if not info["herkunft"].get("seissorc_export"):
        warnings.append("Kein SeisSorc-Export")
    if ex.n_before_t0:
        warnings.append(f"{ex.n_before_t0} Picks am oder vor dem Zeitnullpunkt weggelassen")
    n_reci = sum(c["warning"] for c in classes)
    if n_reci:
        warnings.append(f"Gegenrichtungen: {n_reci} Offsetklassen über {reci_opt['warn_ms']:g} ms")
    if apart and apart["warning"]:
        warnings.append(f"Gegenrichtungen: Quelle und Empfänger {apart['station']} liegen {apart['distance_m']:.1f} m auseinander")
    if not ctl.any():
        warnings.append("Kontrollgruppe leer")
    if groups:
        warnings.append(f"{len(groups)} auffällige Pickgruppen")
    if start:
        n_cls = sum(bool(c["warning"]) for c in start["classes"])
        if n_cls:
            warnings.append(f"Startmodell: {n_cls} Offsetklassen über {warn:g} ms")
        if not start["control"]["independent"]:
            warnings.append("Kontrollgruppen am Startmodell nicht unabhängig")
    if check and check["reversed"]:
        warnings.append(f"Mögliche umgekehrte Polarität: {len(check['reversed'])} Spur(en)")
    cross = max(geometry, key=lambda r: abs(r[5]))
    heights = [r[3] for r in geometry]
    result = {
        "command": "report", "contract": CONTRACT, "title": cfg.get("title", ""), "attribution": cfg.get("attribution", ""),
        "tool_sha256": tool_digest(), "exchange": ex.checksums, "description": info, "warnings": warnings,
        "counts": {"rows": ex.n_rows, "used": len(ex.picks), "before_time_zero": ex.n_before_t0,
                   "shots": len(set(a["src"].tolist())), "receivers": len(set(a["rec"].tolist())), "original_files": ex.n_files},
        "geometry": {"max_cross_m": abs(cross[5]), "max_cross_station": cross[1], "height_m": [min(heights), max(heights)]},
        "directions": list(ex.directions), "reciprocity": {**reci_opt, "n_pairs": len(pairs), "farthest": apart, "classes": classes},
        "groups": {**groups_opt, "found": groups, "single_jumps": len(singles)},
        "control": {**rule, "n": int(ctl.sum()), "fraction": _num(ctl.mean(), 4), "sha256": files["kontrolle.csv"]},
        "warn_median_ms": warn, "start_model": start, "check": check, "change": change, "files": files}
    text = markdown(result, change_rows)
    (out / "pruefbericht.json").write_bytes((json.dumps(result, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    (out / "pruefbericht.md").write_bytes(text.encode("utf-8"))
    run = {"date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "seconds": round(time.monotonic() - began, 1), "git": _git_state()}
    (out / "lauf.json").write_bytes((json.dumps(run, indent=1) + "\n").encode())
    return {"command": "report", "report": "pruefbericht.md", "warnings": warnings, "seconds": run["seconds"]}


def _f(v, warn=False) -> str:
    return "–" if v is None else ("⚠ " if warn else "") + f"{v:+.1f}"


def _ranges(values) -> str:
    """``1, 2, 3, 7`` as ``1–3, 7``."""
    parts, run = [], []
    for v in list(values) + [None]:
        if run and (v is None or v != run[-1] + 1):
            parts.append(str(run[0]) if len(run) == 1 else f"{run[0]}–{run[-1]}")
            run = []
        run.append(v)
    return ", ".join(parts)


def markdown(r: dict, change_rows) -> str:
    d, c, plus, minus = r["description"], r["counts"], *r["directions"]
    out = [f"# Prüfbericht {r['title']}".rstrip(), ""]
    if r["attribution"]:
        out += [f"Datenquelle: {r['attribution']}", ""]
    out += [f"Werkzeug {r['tool_sha256'][:12]} · Picks {r['exchange']['picks.csv'][:12]} · Beschreibung "
            f"{r['exchange']['austausch.json'][:12]} · Vertrag `{r['contract']}`", "",
            f"**Eingelesen, 0 Fehler, {len(r['warnings'])} Warnung{'' if len(r['warnings']) == 1 else 'en'}**", ""]
    out += [f"- ⚠ {w}" for w in r["warnings"]] + [""]
    out += ["## 1 Angaben und Bestand", "",
            f"- Zeitnullpunkt {d['zeitnullpunkt_ms']:g} ms · Phase {d['pick_phase']} · Komponente {d['komponente']} · Welle "
            f"{d['wellenart']} · Einheiten m, ms",
            f"- Höhenbezug: {d['hoehenbezug']}", f"- Statik: {d['statik']}"]
    if d.get("frequenzband_hz"):
        out.append(f"- Frequenzband laut Beschreibung: {d['frequenzband_hz']} Hz")
    excl = ", ".join(f"{k}: {v}" for k, v in d["ausgeschlossen"].items()) or "nichts"
    out += [f"- {c['shots']} Schüsse, {c['receivers']} Empfänger, {c['used']} Picks aus {c['rows']} Zeilen; jeder trifft genau "
            f"eine Spur in {c['original_files']} Ursprungsdateien",
            f"- Vor dem Austausch ausgeschlossen: {excl}",
            "- Dispersive Oberflächenwellen werden nicht ausgewertet.", ""]
    g = r["geometry"]
    out += ["## 2 Geometrie", "", f"Größter Abstand von der Linie {g['max_cross_m']:.1f} m (Station {g['max_cross_station']}); "
            f"Höhen {g['height_m'][0]:.1f}–{g['height_m'][1]:.1f} m. Je Station: `geometrie.csv`. Querneigung des Geländes: "
            "nicht in den Daten.", ""]
    q = r["reciprocity"]
    out += ["## 3 Gegenrichtungen", "", f"Zeit nach {plus} minus Zeit nach {minus}, {q['n_pairs']} Stationspaare, Warnung über "
            f"{q['warn_ms']:g} ms.", "", "| Offset [m] | Paare | Median [ms] |", "|---|---:|---:|"]
    out += [f"| {k['offset_m'][0]:g}–{k['offset_m'][1]:g} | {k['n']} | {_f(k['median_ms'], k['warning'])} |" for k in q["classes"]]
    if q["farthest"]:
        out += ["", f"Quelle und Empfänger gleicher Nummer liegen höchstens {q['farthest']['distance_m']:.1f} m auseinander (Station "
                f"{q['farthest']['station']}), Warnung über {q['max_distance_m']:g} m."]
    p = r["groups"]
    out += ["", "## 4 Auffällige Pickgruppen", "", f"Sprunggrenze {p['jump_ms']:g} ms; dazu {p['single_jumps']} Einzelsprünge "
            "(`spruenge.csv`). Nicht gefunden werden kleinere Versätze, Gruppen am Rand einer Schussseite oder neben einem "
            "Kanal ohne Pick und ganz verschobene Schüsse.", ""]
    if p["found"]:
        out += ["| FFID | CHANNEL | Quelle → Empfänger | Versatz [ms] | Datei | Spuren |", "|---|---|---|---:|---|---|"]
        out += [f"| {k['ffid']} | {_ranges(k['channels'])} | {k['src']} → {_ranges(k['rec'])} | {_f(k['shift_ms'])} | {k['file']} | "
                f"{_ranges(k['traces'])} |" for k in p["found"]]
        for note, meaning in (("mehrdeutig", "die Sprünge gehen nicht paarweise auf, ein Teil dieser Gruppen ist vermutlich unverändert"),
                              ("benachbart", "statt dieser Gruppen können auch die Kanäle dazwischen verschoben sein")):
            named = [f"FFID {k['ffid']}, CHANNEL {_ranges(k['channels'])}" for k in p["found"] if k["note"] == note]
            if named:
                out += ["", f"{note.capitalize()} ({meaning}): " + "; ".join(named) + "."]
    else:
        out.append("Keine.")
    k = r["control"]
    out += ["", "## 5 Startmodell", "", f"Kontrollgruppe: Stationen, für die (Station − {k['first_station']}) mod {k['period']} in "
            f"{k['start']}–{k['start'] + k['length'] - 1} liegt; `kontrolle.csv` {k['sha256'][:12]}.", ""]
    s = r["start_model"]
    if s:
        warn = r["warn_median_ms"]
        out += [f"Pick minus Rechnung, Median in ms, Warnung über {warn:g} ms. Modell {s['files']['velocity']['sha256'][:12]}, Löser "
                f"{s['backend']}, Zeitkonstante {s['constant_c_ms']:g} ms.", "",
                f"Kontrollgruppe: {k['n']} Picks ({100 * k['fraction']:.1f} %), festgelegt vor dem Öffnen des Modells. "
                + ("**Unabhängig**, soweit die Angabe stimmt: " if s["control"]["independent"] else "**Nicht unabhängig**: ")
                + s["control"]["reason"] + ".", "",
                f"| Offset [m] | Picks | alle | rms | nach {plus} | nach {minus} | Kontrollgruppe | übrige |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in s["classes"]:
            n = row["all"]
            rms = "–" if n["rms_ms"] is None else f"{n['rms_ms']:.1f}"
            cells = [_f(row[x]["median_ms"], x in row["warning"]) for x in ("all", "plus", "minus", "control", "rest")]
            out.append(f"| {row['offset_m'][0]:g}–{row['offset_m'][1]:g} | {n['n']} | {cells[0]} | {rms} | " + " | ".join(cells[1:]) + " |")
        t = s["parts"]
        if s["outside_classes"]:
            out += ["", f"{s['outside_classes']} Picks liegen außerhalb der Offsetklassen."]
        out += ["", f"rms aller Reste {t['rms_ms']:.1f} ms; ohne den Anteil von Offset und Richtung "
                f"{t['rms_without_direction_ms']:.1f} ms; ohne den Anteil der Stationen {t['rms_without_direction_and_station_ms']:.1f} ms. "
                "Je Station: `stationen_reste.csv`.", ""]
        assumed = "Dichte ist eine Annahme" if s["main"] == "vs" else "Vs und Dichte sind Annahmen"
        out.append(f"{assumed}, nicht aus diesen Picks bestimmt.")
    else:
        out.append(f"Kein Startmodell angegeben. Kontrollgruppe: {k['n']} Picks ({100 * k['fraction']:.1f} %).")
    out.append("")
    if r["check"]:
        q = r["check"]
        out += ["## 6 Prüfrechnung", "", f"{q['n']} Spuren. Mögliche umgekehrte Polarität (Drehung über {POLARITY_DEG:g} Grad): "
                f"{len(q['reversed']) or 'keine'}.", ""]
        if q["reversed"]:
            out += ["| FFID | CHANNEL | Quelle → Empfänger | Drehung [Grad] | Datei | Spur |", "|---|---|---|---:|---|---|"]
            out += [f"| {t['ffid']} | {t['channel']} | {t['src']} → {t['rec']} | {t['rotation_deg']:+.0f} | {t['file']} | {t['trace']} |"
                    for t in q["reversed"]] + [""]
        out += [f"Amplitude und Rauschen: rms im Fenster {1e3 * q['window_s'][0]:g} ms vor bis {1e3 * q['window_s'][1]:g} ms nach dem Pick, "
                "ungefiltert, Median je Klasse; Amplitude gegen die erste Klasse, Rauschen vor dem Fenster im Verhältnis zur Amplitude.", "",
                "| Offset [m] | Spuren | Zeitrest [ms] | Drehung [Grad] | gleiche Phase | Amplitude beobachtet [dB] | gerechnet [dB] | "
                "Rauschen [%] |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for t in q["classes"]:
            cells = ["–"] * 6
            if t["n"]:
                noise = "–" if t["noise_percent"] is None else f"{t['noise_percent']:.1f}"
                cells = [f"{t['kinematic_median_ms']:+.1f}", f"{t['M2_median_deg']:+.0f}", f"{100 * t['same_phase_fraction']:.0f} %",
                         _f(t["observed_db"]), _f(t["synthetic_db"]), noise]
            out.append(f"| {t['offset_m'][0]:g}–{t['offset_m'][1]:g} | {t['n']} | " + " | ".join(cells) + " |")
        out.append("")
    if r["change"]:
        n = r["change"]["counts"]
        out += ["## 7 Änderung gegen den vorigen Bericht", "", f"{n['geändert']} geändert, {n['neu']} neu, {n['entfernt']} entfernt. "
                f"Picks {r['change']['picks_sha256_before'][:12]} → {r['change']['picks_sha256_after'][:12]}. Alle Zeilen: `aenderung.csv`.", ""]
        if change_rows:
            out += ["| Art | FFID | CHANNEL | Quelle → Empfänger | vorher [ms] | nachher [ms] |", "|---|---|---|---|---:|---:|"]
            out += [f"| {x[0]} | {x[1]} | {x[2]} | {x[3]} → {x[4]} | {x[5] or '–'} | {x[6] or '–'} |" for x in change_rows[:20]]
            if len(change_rows) > 20:
                out.append(f"\n{len(change_rows) - 20} weitere Zeilen in `aenderung.csv`.")
            out.append("")
    out += ["Der Bericht ändert und korrigiert nichts.", ""]
    return "\n".join(out)


__all__ = ["ExchangeError", "report"]
