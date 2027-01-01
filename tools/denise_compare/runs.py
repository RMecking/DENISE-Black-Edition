"""Reads what a run of the exact SH-FWI left behind. Nothing is written here."""
from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tools.denise_case.geometry import GeometryError, read_sources
from tools.denise_case.model_io import read_grid, sha256_file
from tools.denise_case.seismic import SeismicIOError, SUTrace, read_su

from .call import Call, CallError, RunCall

# Records of the deck by position, as src/read_par.c reads them.
RECORDS = {
    1: "MODE", 2: "PHYSICS", 7: "NX", 8: "NY", 9: "DH", 10: "TIME", 11: "DT", 12: "QUELLART", 13: "SIGNAL_FILE",
    14: "TS", 16: "SOURCE_FILE", 18: "FC_SPIKE_1", 19: "FC_SPIKE_2", 20: "ORDER_SPIKE", 22: "READMOD", 23: "MFILE", 44: "SEISMO", 51: "NDT",
    54: "SEIS_FILE_VY", 59: "LOG", 60: "ITERMAX", 62: "DATA_DIR", 66: "INVMAT1",
    80: "INV_MOD_OUT", 81: "INV_MODELFILE", 84: "VSUPPERLIM", 85: "VSLOWERLIM", 102: "MISFIT_LOG_FILE",
    136: "OPT_BOUNDS", 177: "NKK_FLOOR", 208: "SH_WINDOWS_FILE",
}
OPTIONAL = {136: "0", 177: "0", 208: "-"}
ENDS = {
    "MAX_ITERATIONS": "höchste Iterationszahl erreicht", "CONVERGED": "Abbruchregel erfüllt", "STATIONARY": "kein Schritt möglich, Modell steht",
    "LINESEARCH_FAILED": "Schrittweitensuche gescheitert", "NUMERICAL_ERROR": "Rechenfehler",
}
PRO_END = "PRO-Regel erfüllt"
TOLERANCE_M = 0.001


class Deck:
    """Parameter file. The position of a record counts, its label is checked."""

    def __init__(self, folder: Path, name: str):
        self.name = name
        lines = (folder / name).read_text(encoding="utf-8", errors="replace").splitlines()[1:]
        self.records = []
        for line in lines:
            if line.strip() and not line.startswith("#"):
                # as fscanf("%s =..."): the name ends at the first white space and may hold '=' itself
                label, *rest = line.split(None, 1)
                rest = rest[0].strip() if rest else ""
                if not rest.startswith("="):
                    label, _, rest = line.strip().partition("=")
                    rest = "=" + rest
                self.records.append((label.strip(), rest[1:].strip()))
        self.values: dict[str, str] = {}
        for number, key in RECORDS.items():
            if number > len(self.records):
                if number not in OPTIONAL:
                    raise CallError(f"{name}: Satz {number} ({key}) fehlt")
                self.values[key] = OPTIONAL[number]
                continue
            label, value = self.records[number - 1]
            if key not in label:
                raise CallError(f"{name}: Satz {number} heißt '{label}', erwartet wird {key}")
            self.values[key] = value.split()[0] if value else ""

    def text(self, key: str) -> str:
        return self.values[key]

    def path(self, key: str) -> str:
        return posixpath.normpath(self.values[key].replace("\\", "/"))

    def number(self, key: str) -> float:
        try:
            return float(self.values[key])
        except ValueError as error:
            raise CallError(f"{self.name}: {key} ist keine Zahl: {self.values[key]!r}") from error


@dataclass
class Forward:
    deck: Deck
    sources: list[Any]
    traces: dict[int, list[SUTrace]] = field(default_factory=dict)
    faults: list[str] = field(default_factory=list)


@dataclass
class Run:
    side: str
    call: RunCall
    deck: Deck | None
    model: str | None = None
    last_state: str | None = None
    status: str = "unbekannt"
    notes: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    stages: dict[int, dict[str, Any]] = field(default_factory=dict)
    forward: Forward | None = None
    objective: dict[int, float] | None = None
    objective_stage: int | None = None
    windows: list[dict[str, float]] = field(default_factory=list)
    windows_of: str = ""


class Files:
    """Every file that was read, with its checksum, under a neutral name."""

    def __init__(self, call: Call):
        self.roots = [(call.runs[side].folder, f"Lauf {side}") for side in ("A", "B")]
        self.seen: dict[str, str] = {f"Aufruf: {call.name}": call.sha256}

    def add(self, path: Path, area: str | None = None) -> None:
        if area is None:
            root, area = next((item for item in self.roots if item[0] in path.parents), (path.parent, "Eingabe"))
            name = path.relative_to(root).as_posix()
        else:
            name = path.name
        self.seen[f"{area}: {name}"] = sha256_file(path)


def _rows(path: Path) -> list[list[str]]:
    return [line.split() for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip() and not line.startswith("#")]


def read_history(path: Path) -> list[dict[str, Any]]:
    """Rows of MISFIT_LOG_FILE: columns 5 and 7 are J before and after the iteration, the last one is the stage."""

    result: list[dict[str, Any]] = []
    for number, fields in enumerate(_rows(path), start=1):
        if len(fields) not in (9, 11):
            raise CallError(f"{path.name}, Zeile {number}: 9 oder 11 Spalten erwartet, {len(fields)} gefunden")
        try:
            stage, before, after = int(fields[-1]), float(fields[4]), float(fields[6])
        except ValueError as error:
            raise CallError(f"{path.name}, Zeile {number}: keine Zahl") from error
        iteration = 1 + sum(row["stage"] == stage for row in result)
        result.append({"stage": stage, "iteration": iteration, "j_before": before, "j_after": after})
    return result


def _stdout(text: str) -> tuple[dict[int, dict[str, Any]], int, bool]:
    """Stages with reason of their end, announced number of stages, closing line after the last start."""

    stages: dict[int, dict[str, Any]] = {}
    announced, current, closed = 0, 0, False
    entry = lambda number: stages.setdefault(number, {"end": "nicht genannt", "lnorm": None, "at_lower": None, "at_upper": None, "model": None})
    for line in text.splitlines():
        if match := re.search(r"FWI-stage\s+(\d+)\s+of\s+(\d+)", line):
            current, announced, closed = int(match[1]), int(match[2]), False
            entry(current).update(end="nicht genannt", model=None)
        elif "This is program DENISE" in line:
            closed = False
        elif "Total real time of program" in line:
            closed = True
        elif match := re.search(r"Model at the stage end: stage (\d+) iteration \d+ file (\S+)", line):
            entry(int(match[1]))["model"] = Path(match[2]).name
        elif match := re.search(r"Exact SH misfit: stage (\d+) LNORM (\d+)", line):
            entry(int(match[1]))["lnorm"] = int(match[2])
        elif match := re.search(r"Exact SH bounds: stage (\d+) iteration \d+ .*at_lower (\d+) at_upper (\d+)", line):
            entry(int(match[1])).update(at_lower=int(match[2]), at_upper=int(match[3]))
        elif match := re.search(r"Exact SH stage (?:end|summary): stage (\d+).* state (\S+) subcase (\S+)", line):
            stage = entry(int(match[1]))
            if stage["end"] != PRO_END:  # with OPT_BOUNDS 1 the program also calls such a stage CONVERGED
                stage["end"] = ENDS.get(match[2], match[2]) + ("" if match[3] == "none" else f" ({match[3]})")
        elif "Reached the abort criterion of pro" in line and current:
            entry(current)["end"] = PRO_END
        elif "Steplength estimation failed" in line and current:
            entry(current)["end"] = "keine Schrittweite gefunden"
    return stages, announced, closed


def _primary(deck: Deck | None) -> str:
    return "mu" if deck is not None and int(deck.number("INVMAT1")) == 3 else "vs"


def model_file(run: Run) -> Path | None:
    """File of the inverted S-wave parameter of the compared model."""

    if run.model is None:
        return None
    for suffix in (_primary(run.deck), "vs"):
        path = run.call.folder / f"{run.model}.{suffix}"
        if path.is_file():
            return path
    return None


def read_vs(prefix: Path, suffix: str, nx: int, ny: int) -> np.ndarray:
    values = read_grid(Path(f"{prefix}.{suffix}"), nx, ny).astype(float)
    if suffix == "mu":
        values = np.sqrt(values / read_grid(Path(f"{prefix}.rho"), nx, ny).astype(float))
    return values


def _state(run: Run) -> None:
    """Last complete state, missing models and the status of the run (contract, section 6)."""

    deck, folder = run.deck, run.call.folder
    assert deck is not None
    log = folder / deck.path("MISFIT_LOG_FILE")
    run.history = read_history(log) if log.is_file() else []
    if not run.history:
        run.notes.append("Das Protokoll der Zielfunktion fehlt oder ist leer.")
    size = int(deck.number("NX")) * int(deck.number("NY")) * 4
    prefix, suffix = deck.path("INV_MODELFILE"), _primary(deck)
    announced, closed = 0, False
    if run.call.stdout is not None:
        run.stages, announced, closed = _stdout((folder / run.call.stdout).read_text(encoding="utf-8", errors="replace"))
    good = lambda name: (folder / f"{name}.{suffix}").is_file() and (folder / f"{name}.{suffix}").stat().st_size == size
    every = int(deck.number("INV_MOD_OUT")) == 1
    # programs before KLEINFEHLER-01 write no model at a PRO end with INV_MOD_OUT 1; later ones name the file in their output
    pro_ends = {stage for stage, entry in run.stages.items() if every and entry["end"] == PRO_END}
    named = lambda stage, name: run.stages[stage]["model"] == Path(name).name
    stale = lambda name: f"{name}: Das Programm schreibt kein Modell, wenn eine Stufe durch die PRO-Regel endet. Diese Datei stammt wohl aus einem früheren Lauf und zählt nicht als Stand."
    other = lambda name: f"{name}: Das Programm nennt am Ende dieser Stufe eine andere Modelldatei. Diese Datei stammt wohl aus einem früheren Lauf und zählt nicht als Stand."
    old = lambda stage, name: (stale if run.stages[stage]["model"] is None else other)(name)
    states: list[tuple[int, float, str]] = []
    missing: list[tuple[int, int]] = []
    for row in run.history:
        name = f"{prefix}_stage_{row['stage']}_it_{row['iteration']}"
        last_of_stage = row["iteration"] == max(item["iteration"] for item in run.history if item["stage"] == row["stage"])
        if row["stage"] in pro_ends and last_of_stage and good(name) and not named(row["stage"], name):
            missing.append((row["stage"], row["iteration"]))
            run.notes.append(old(row["stage"], name))
        elif good(name):
            states.append((row["stage"], row["iteration"], name))
        elif every:
            missing.append((row["stage"], row["iteration"]))
    ends = {row["stage"] for row in run.history if good(f"{prefix}_stage_{row['stage']}")}
    run.notes += [old(stage, f"{prefix}_stage_{stage}") for stage in sorted(ends & pro_ends)]
    ends -= pro_ends
    states += [(stage, np.inf, f"{prefix}_stage_{stage}") for stage in ends]
    run.last_state = max(states)[2] if states else None
    missing = [item for item in missing if item[0] not in ends or item[1] != max(r["iteration"] for r in run.history if r["stage"] == item[0])]
    for stage, iteration in missing:
        cause = " Die Stufe endete durch die PRO-Regel; dann schreibt das Programm das letzte Modell nicht." if run.stages.get(stage, {}).get("end") == PRO_END and run.stages[stage]["model"] is None and iteration == max(row["iteration"] for row in run.history if row["stage"] == stage) else ""
        run.notes.append(f"Stufe {stage}: Das Modell nach Iteration {iteration} wurde nicht gespeichert, obwohl das Protokoll sie enthält.{cause}")

    incomplete = not run.history or run.last_state is None
    if run.history:
        last = run.history[-1]
        stored = max(states)[:2] if states else (0, 0)
        if stored < (last["stage"], last["iteration"]):
            incomplete = True
            run.notes.append(f"Zur letzten Iteration ({last['iteration']} in Stufe {last['stage']}) gibt es kein Modell. Letzter vollständiger Stand: {run.last_state}.")
    if run.call.stdout is None:
        run.notes.append("Keine Bildschirmausgabe angegeben: Ob und warum der Lauf endete, ist nicht belegt.")
        run.status = "unvollständig" if incomplete else "unbekannt"
        return
    elsewhere = not closed and int(deck.number("LOG")) != 1
    if elsewhere:
        run.notes.append("LOG ist nicht 1: Das Programm schreibt seine Schlusszeile in die Protokolldatei. Ob der Lauf zu Ende kam, zeigt die Bildschirmausgabe nicht.")
    elif not closed:
        incomplete = True
        run.notes.append("Die Schlusszeile des Programms fehlt: Der Lauf wurde abgebrochen oder läuft noch.")
    begun = max(run.stages, default=0)
    if begun < announced:
        incomplete = True
        run.notes.append(f"Nur {begun} von {announced} Stufen haben begonnen.")
    run.status = "unvollständig" if incomplete else "unbekannt" if elsewhere else "vollständig"


def _forward(run: Run, files: Files) -> None:
    folder, deck = run.call.folder, Deck(run.call.folder, run.call.forward or "")
    source_file = folder / deck.path("SOURCE_FILE")
    try:
        sources = read_sources(source_file)
    except (OSError, GeometryError, ValueError) as error:
        raise CallError(f"Lauf {run.side}: Quelldatei der Vorwärtsrechnung nicht lesbar: {deck.path('SOURCE_FILE')}") from error
    files.add(folder / deck.name)
    files.add(source_file)
    run.forward = Forward(deck, sources)
    for source in sources:
        path = folder / f"{deck.path('SEIS_FILE_VY')}.shot{source.ordinal}"
        if not path.is_file():
            continue
        try:
            run.forward.traces[source.ordinal] = read_su(path, component="vy")
        except SeismicIOError as error:
            run.forward.faults.append(f"Lauf {run.side}, Schuss {source.ordinal}: Spurdatei beschädigt ({str(error).split(' in ')[0]})")
        files.add(path)


def _evaluation(run: Run, files: Files) -> None:
    """Values of the program at the compared model (ITERMAX 0), if they belong to it."""

    folder, deck = run.call.folder, Deck(run.call.folder, run.call.evaluation or "")
    files.add(folder / deck.name)
    if int(deck.number("ITERMAX")) != 0 or not same_model(run, deck.path("MFILE")):
        run.notes.append(f"Die Auswertung {deck.name} gehört nicht zum verglichenen Modell und wird nicht gezeigt.")
        return
    log = folder / deck.path("MISFIT_LOG_FILE")
    path = Path(f"{log}.objective")
    if path.is_file():
        try:
            rows = _rows(path)
            first = rows[0][0] if rows else ""
            run.objective = {int(row[4]): float(row[5]) for row in rows if row[4] != "sum" and row[0] == first}
            run.objective_stage = int(first) if first else None
            files.add(path)
        except (IndexError, ValueError):
            run.objective = None
            run.notes.append(f"{path.name} ist beschädigt und wird nicht gezeigt.")
    _windows(run, Path(f"{log}.windows"), "am verglichenen Modell (Auswertung ohne Iteration)", files)


def _windows(run: Run, path: Path, label: str, files: Files) -> None:
    if not path.is_file():
        return
    names = ("stage", "iteration", "window", "weight", "misfit", "weighted_misfit", "share", "traces", "negative")
    try:
        rows = [dict(zip(names, map(float, row), strict=True)) for row in _rows(path)]
    except ValueError:
        run.notes.append(f"{path.name} ist beschädigt und wird nicht gezeigt.")
        return
    if rows:
        last = max((row["stage"], row["iteration"]) for row in rows)
        run.windows = [row for row in rows if (row["stage"], row["iteration"]) == last]
        run.windows_of = label.format(stage=int(last[0]), iteration=int(last[1]))
        files.add(path)


def same_model(run: Run, name: str) -> bool:
    """The deck names the compared model or a copy with identical bytes."""

    if run.model is None:
        return False
    if name == run.model:
        return True
    pairs = [(run.call.folder / f"{run.model}.{suffix}", run.call.folder / f"{name}.{suffix}") for suffix in (_primary(run.deck), "rho", "qs")]
    return all(a.is_file() and b.is_file() and sha256_file(a) == sha256_file(b) for a, b in pairs)


def load_run(call: Call, side: str, files: Files) -> Run:
    settings = call.runs[side]
    run = Run(side, settings, Deck(settings.folder, settings.fwi) if settings.fwi else None)
    if run.deck is not None:
        if (int(run.deck.number("MODE")), int(run.deck.number("PHYSICS"))) != (1, 5):
            raise CallError(f"Lauf {side}: {run.deck.name} ist keine SH-FWI (MODE 1, PHYSICS 5)")
        files.add(settings.folder / run.deck.name)
        _state(run)
        log = settings.folder / run.deck.path("MISFIT_LOG_FILE")
        if log.is_file():
            files.add(log)
        _windows(run, Path(f"{log}.windows"), "am Anfang von Iteration {iteration} in Stufe {stage}, nicht am Endmodell", files)
    else:
        run.status = "nur Modell"
    for name in (settings.stdout, settings.workflow):
        if name:
            files.add(settings.folder / name)
    run.model = posixpath.normpath(settings.model.replace("\\", "/")) if settings.model else run.last_state
    path = model_file(run)
    if settings.model and path is None:
        raise CallError(f"runs.{side}.model: Modell nicht gefunden: {settings.model}")
    if path is not None:
        files.add(path)
    if run.last_state and run.model and not same_model(run, run.last_state):
        run.notes.append(f"Verglichen wird {run.model}, nicht der letzte Stand {run.last_state}.")
    if settings.forward:
        _forward(run, files)
    if settings.evaluation:
        _evaluation(run, files)
    return run


def find(position: tuple[float, float], points: list[tuple[float, float]]) -> list[int]:
    """Indices of the points within 1 mm of the position."""

    table = np.asarray(points, dtype=float).reshape(-1, 2)
    near = np.all(np.abs(table - np.asarray(position)) <= TOLERANCE_M * (1 + 1e-6), axis=1)
    return np.flatnonzero(near).tolist()


def source_signals(run: Run, ordinals: list[int], files: Files) -> list[np.ndarray] | None:
    """Signals that the forward run stored beside its model, or None if one is missing."""

    if run.forward is None:
        return None
    base = run.call.folder / run.forward.deck.path("MFILE")
    result = []
    for ordinal in ordinals:
        paths = sorted(base.parent.glob(f"{base.name}_source_signal.*.su.shot{ordinal}"))
        try:
            traces = read_su(paths[0], component="signal") if len(paths) == 1 else []
        except SeismicIOError:
            traces = []
        if not traces:
            return None
        files.add(paths[0])
        result.append(traces[0].samples.astype(float))
    return result or None
