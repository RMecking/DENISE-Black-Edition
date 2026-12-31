"""The call file: every setting of a comparison, fixed before the call."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OUTPUT_FILES = ("bericht.html", "ergebnis.json", "schuesse.csv", "spuren.csv")
ROLES = ("inversion", "source", "development", "final")
MEASURES = ("one_minus_c", "relative_error")
ROLE_NAMES = {"inversion": "Inversion", "source": "Quellschätzung", "development": "Entwicklungskontrolle", "final": "Abschlussprüfung"}
FLAG_NAMES = {"lag_at_edge": "Verschiebung am Rand des Suchbereichs", "polarity_suspect": "Verdacht auf Umpolung", "weak_synthetic": "sehr schwache Synthetik"}


class CallError(ValueError):
    """The call cannot be used; no report is written."""


@dataclass(frozen=True)
class RunCall:
    name: str
    folder: Path
    fwi: str | None
    stdout: str | None
    workflow: str | None
    model: str | None
    forward: str | None
    evaluation: str | None


@dataclass(frozen=True)
class Call:
    name: str
    sha256: str
    settings: dict[str, Any]
    root: Path
    title: str
    output: Path
    traces: Path
    sources: Path
    receivers: Path
    picks: Path
    runs: dict[str, RunCall]
    start_model: Path | None
    true_model: Path | None
    area_mask: Path | None
    windows: list[dict[str, Any]]
    flank: float
    edges: list[float]
    filter: dict[str, Any] | None
    max_lag_s: float
    min_snr: dict[str, Any] | None
    roles: dict[int, str]
    labels: dict[int, str]
    decision: dict[str, Any] | None
    examples: dict[str, Any]


def _keys(data: Any, keys: tuple[str, ...], where: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise CallError(f"{where} muss ein Objekt sein")
    unknown, missing = sorted(set(data) - set(keys)), sorted(set(keys) - set(data))
    if unknown:
        raise CallError(f"{where}: unbekannte Angabe {', '.join(unknown)}")
    if missing:
        raise CallError(f"{where}: Angabe fehlt: {', '.join(missing)}")
    return data


def _number(value: Any, where: str, low: float = -math.inf, high: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise CallError(f"{where}: Zahl zwischen {low:g} und {high:g} erwartet, nicht {value!r}")
    return float(value)


def _count(value: Any, where: str, low: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise CallError(f"{where}: ganze Zahl ab {low} erwartet, nicht {value!r}")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CallError(f"{where}: Text erwartet, nicht {value!r}")
    return value


def shot_list(text: Any, where: str) -> list[int]:
    if not isinstance(text, str):
        raise CallError(f"{where}: Schussliste als Text erwartet, zum Beispiel '1-11, 14'")
    shots: list[int] = []
    for part in filter(None, (item.strip() for item in text.split(","))):
        first, dash, last = (item.strip() for item in part.partition("-"))
        if not first.isdecimal() or (dash and not last.isdecimal()):
            raise CallError(f"{where}: '{part}' ist keine Schussnummer und kein Bereich")
        low, high = int(first), int(last) if dash else int(first)
        if low < 1 or high < low:
            raise CallError(f"{where}: ungültiger Bereich '{part}'")
        shots.extend(range(low, high + 1))
    return shots


def _run(data: Any, side: str, root: Path) -> RunCall:
    where = f"runs.{side}"
    optional = ("fwi", "stdout", "workflow", "model", "forward", "evaluation")
    _keys(data, ("name", "folder") + optional, where)
    folder = (root / _text(data["folder"], f"{where}.folder")).resolve()
    if not folder.is_dir():
        raise CallError(f"{where}.folder: Ordner nicht gefunden: {data['folder']}")
    values = {key: None if data[key] is None else _text(data[key], f"{where}.{key}") for key in optional}
    for key in ("fwi", "stdout", "workflow", "forward", "evaluation"):
        if values[key] is not None and not (folder / values[key]).is_file():
            raise CallError(f"{where}.{key}: Datei nicht gefunden: {values[key]}")
    if values["fwi"] is None and values["model"] is None:
        raise CallError(f"{where}: ohne fwi muss model angegeben sein")
    return RunCall(name=_text(data["name"], f"{where}.name"), folder=folder, **values)


def _inside(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


def _filter(data: Any) -> dict[str, Any] | None:
    if data is None:
        return None
    _keys(data, ("low_hz", "high_hz", "order"), "filter")
    low, high = _number(data["low_hz"], "filter.low_hz", 0), _number(data["high_hz"], "filter.high_hz", 0)
    if not low and not high:
        raise CallError("filter: low_hz und high_hz sind beide 0; ohne Filter null angeben")
    if low and high and low >= high:
        raise CallError("filter: low_hz muss unter high_hz liegen")
    return {"low_hz": low, "high_hz": high, "order": _count(data["order"], "filter.order")}


def _snr(data: Any) -> dict[str, Any] | None:
    if data is None:
        return None
    _keys(data, ("ratio", "noise_s"), "min_snr")
    span = data["noise_s"]
    if not isinstance(span, list) or len(span) != 2:
        raise CallError("min_snr.noise_s: zwei Zeiten relativ zum Pick erwartet")
    low, high = (_number(value, "min_snr.noise_s") for value in span)
    if low >= high:
        raise CallError("min_snr.noise_s: Anfang muss vor dem Ende liegen")
    return {"ratio": _number(data["ratio"], "min_snr.ratio", 0), "noise_s": [low, high]}


def _decision(data: Any) -> dict[str, Any] | None:
    if data is None:
        return None
    _keys(data, ("measure", "min_relative", "min_absolute", "min_shot_share", "min_shots", "model_min_absolute"), "decision")
    if data["measure"] not in MEASURES:
        raise CallError(f"decision.measure: erlaubt sind {', '.join(MEASURES)}")
    rule = {
        "measure": data["measure"],
        "min_relative": _number(data["min_relative"], "decision.min_relative", 0, 1),
        "min_absolute": _number(data["min_absolute"], "decision.min_absolute", 0),
        "min_shot_share": _number(data["min_shot_share"], "decision.min_shot_share", 0.5, 1),
        "min_shots": _count(data["min_shots"], "decision.min_shots"),
        "model_min_absolute": _number(data["model_min_absolute"], "decision.model_min_absolute", 0),
    }
    if not (rule["min_relative"] > 0 or rule["min_absolute"] > 0) or not rule["model_min_absolute"] > 0:
        raise CallError("decision: Ohne Mindestunterschied gibt es keine Rangfolge. min_relative oder min_absolute und model_min_absolute müssen größer als 0 sein")
    return rule


def _windows(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, list) or not data:
        raise CallError("windows: mindestens ein Fenster erwartet")
    result = []
    for number, item in enumerate(data, start=1):
        where = f"windows[{number}]"
        _keys(item, ("name", "from_s", "to_s"), where)
        window = {"name": _text(item["name"], where), "from_s": _number(item["from_s"], where), "to_s": _number(item["to_s"], where)}
        if window["from_s"] >= window["to_s"]:
            raise CallError(f"{where}: Anfang muss vor dem Ende liegen")
        result.append(window)
    if len({window["name"] for window in result}) != len(result):
        raise CallError("windows: jeder Name darf nur einmal vorkommen")
    return result


def load_call(path: str | Path) -> Call:
    source = Path(path)
    try:
        blob = source.read_bytes()
        data = json.loads(blob.decode("utf-8"))
    except OSError as error:
        raise CallError(f"Aufrufdatei nicht lesbar: {source.name}") from error
    except ValueError as error:
        raise CallError(f"Aufrufdatei ist kein gültiges JSON: {error}") from error
    _keys(data, (
        "format", "title", "output", "observed", "runs", "start_model", "true_model", "area_mask", "windows", "flank_per_s2",
        "offset_classes_m", "filter", "max_lag_s", "min_snr", "roles", "shot_labels", "decision", "examples",
    ), "Aufrufdatei")
    if data["format"] != 1:
        raise CallError("format: nur 1 ist bekannt")
    root = source.resolve().parent
    observed = _keys(data["observed"], ("traces", "sources", "receivers", "picks"), "observed")
    where = {key: (root / _text(observed[key], f"observed.{key}")).resolve() for key in observed}
    for key in ("sources", "receivers"):
        if not where[key].is_file():
            raise CallError(f"observed.{key}: Datei nicht gefunden: {observed[key]}")
    _keys(data["runs"], ("A", "B"), "runs")
    runs = {side: _run(data["runs"][side], side, root) for side in ("A", "B")}

    output = (root / _text(data["output"], "output")).resolve()
    for folder in (runs["A"].folder, runs["B"].folder, where["traces"].parent, where["picks"].parent):
        if _inside(output, folder):
            raise CallError("output: Der Bericht darf nicht in einem Laufordner oder im Ordner der Messdaten oder Picks liegen")
    if output.exists() and (not output.is_dir() or {item.name for item in output.iterdir()} - set(OUTPUT_FILES)):
        raise CallError("output: Der Ordner enthält fremde Dateien; bitte einen leeren oder neuen Ordner angeben")

    edges = data["offset_classes_m"]
    if not isinstance(edges, list) or len(edges) < 2:
        raise CallError("offset_classes_m: mindestens zwei Grenzen erwartet")
    edges = [_number(value, "offset_classes_m", 0) for value in edges]
    if any(low >= high for low, high in zip(edges, edges[1:])):
        raise CallError("offset_classes_m: Grenzen müssen ansteigen")

    roles: dict[int, str] = {}
    _keys(data["roles"], ROLES, "roles")
    for role in ROLES:
        for shot in shot_list(data["roles"][role], f"roles.{role}"):
            if shot in roles:
                raise CallError(f"roles: Schuss {shot} hat mehr als eine Rolle")
            roles[shot] = role
    if not roles:
        raise CallError("roles: kein Schuss hat eine Rolle")
    labels = data["shot_labels"] or {}
    if not isinstance(labels, dict) or not all(key.isdecimal() for key in labels):
        raise CallError("shot_labels: Objekt mit Laufnummer und Feldnummer erwartet")

    examples = _keys(data["examples"], ("shots", "offsets_m"), "examples")
    if not isinstance(examples["shots"], list) or not isinstance(examples["offsets_m"], list):
        raise CallError("examples: Listen erwartet")
    prefixes = {key: None if data[key] is None else (root / _text(data[key], key)).resolve() for key in ("start_model", "true_model", "area_mask")}
    for key in ("start_model", "true_model"):
        if prefixes[key] is not None and not Path(f"{prefixes[key]}.vs").is_file():
            raise CallError(f"{key}: Datei nicht gefunden: {data[key]}.vs")
    if prefixes["area_mask"] is not None and not prefixes["area_mask"].is_file():
        raise CallError(f"area_mask: Datei nicht gefunden: {data['area_mask']}")
    return Call(
        name=source.name, sha256=hashlib.sha256(blob).hexdigest(), settings=data, root=root, title=_text(data["title"], "title"), output=output, traces=where["traces"], sources=where["sources"],
        receivers=where["receivers"], picks=where["picks"], runs=runs, windows=_windows(data["windows"]),
        flank=_number(data["flank_per_s2"], "flank_per_s2", 0), edges=edges, filter=_filter(data["filter"]),
        max_lag_s=_number(data["max_lag_s"], "max_lag_s", 0), min_snr=_snr(data["min_snr"]), roles=roles,
        labels={int(key): str(value) for key, value in labels.items()}, decision=_decision(data["decision"]),
        examples={"shots": [_count(shot, "examples.shots") for shot in examples["shots"]],
                  "offsets_m": [_number(value, "examples.offsets_m", 0) for value in examples["offsets_m"]]},
        **prefixes,
    )
