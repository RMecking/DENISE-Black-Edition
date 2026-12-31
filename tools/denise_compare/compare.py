"""Identity of the inputs, evaluation of both runs and the two separate conclusions."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from tools.denise_case.geometry import GeometryError, read_receivers, read_sources
from tools.denise_case.model_io import ModelIOError, sha256_file
from tools.denise_case.seismic import SeismicIOError, SUTrace, read_su

from .call import FLAG_NAMES, ROLE_NAMES, ROLES, Call, CallError
from .measures import cells, conclusion, filter_traces, neighbour_ratios, per_shot, trace_measures, window_weights, WEAK_FACTOR, WEAK_SHARE
from .runs import Deck, Files, Run, find, load_run, model_file, read_vs, same_model, source_signals

NOT_EVALUABLE = "nicht auswertbar"
GRID = ("NX", "NY", "DH", "DT", "TIME", "NDT")
PRECEDENCE = ("final", "development", "inversion")
OUTPUT_RECORDS = {43, *range(53, 59), 61, 81, 102}
# FD order, relaxation, free surface, absorbing frame, reference point, conversion of Q, free surface along topography
PHYSICS_RECORDS = {5, *range(25, 35), 47, *range(116, 120), 200, 201}
SIGNAL_RECORDS = {12, 13, 14, 16, 18, 19, 20}
FIRST_OPTIONAL = 116
SIGNAL_PARAMETERS = {6: ("FC_SPIKE_1", "FC_SPIKE_2", "ORDER_SPIKE"), 7: ("TS", "FC_SPIKE_1", "FC_SPIKE_2")}
NOTICEABLE = 0.1


class Identity:
    """Rows of the identity table; a violated mandatory row blocks the judgement on the data."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.reasons: list[str] = []

    def add(self, name: str, a: str, b: str, ok: bool | None, reasons: list[str] = [], mandatory: bool = True) -> None:
        self.rows.append({"name": name, "A": a, "B": b, "ok": ok, "mandatory": mandatory})
        if ok is False and mandatory:
            self.reasons += reasons


def _short(items: list[str], limit: int = 4) -> list[str]:
    return items if len(items) <= limit else items[:limit] + [f"und {len(items) - limit} weitere Fälle dieser Art"]


def _place(point: tuple[float, float]) -> str:
    return f"x = {point[0]:g} m, Tiefe = {point[1]:g} m"


def _picks(call: Call, shot: int, count: int, files: Files) -> np.ndarray:
    path = call.picks.parent / f"{call.picks.name}{shot}.dat"
    try:
        values = [float(token) for token in path.read_text(encoding="ascii").split()]
    except (OSError, ValueError) as error:
        raise CallError(f"observed.picks: {path.name} fehlt oder enthält etwas anderes als Zahlen") from error
    if len(values) < count or not np.isfinite(values[:count]).all():
        raise CallError(f"observed.picks: {path.name} enthält weniger als {count} gültige Zeiten")
    files.add(path, "Messdaten")
    return np.array(values[:count])


def _arrange(
    traces: list[SUTrace], label: str, source: tuple[float, float], receivers: list[tuple[float, float]], problems: dict[str, list[str]],
    synthetic: bool,
) -> np.ndarray | None:
    """Traces in the order of the receiver list, or None; every fault is named in problems."""

    order: dict[int, int] = {}
    for number, trace in enumerate(traces):
        if not find(trace.source_xy_m, [source]):
            problems["sources"].append(f"{label}: Der Spurkopf nennt die Quelle bei {_place(trace.source_xy_m)}, erwartet ist {_place(source)}")
            return None
        hits = find(trace.receiver_xy_m, receivers)
        if len(hits) != 1:
            problems["receivers"].append(
                f"{label}: Empfänger bei {_place(trace.receiver_xy_m)} steht nicht genau einmal in der Empfängerliste"
                + ("" if problems["receivers"] else ". Das Programm schreibt den Gitterpunkt des Empfängers in den Spurkopf; die Liste muss diese Orte nennen"))
            return None
        if hits[0] in order:
            problems["receivers"].append(f"{label}: Empfänger bei {_place(trace.receiver_xy_m)} kommt mehrfach vor")
        order[hits[0]] = number
    absent = [index for index in range(len(receivers)) if index not in order]
    if absent:
        problems["receivers"].append(f"{label}: {len(absent)} Empfänger fehlen, der erste bei {_place(receivers[absent[0]])}")
    if absent or len(traces) != len(receivers):
        return None
    if len({trace.samples.size for trace in traces}) != 1:
        problems["time"].append(f"{label}: Die Spuren haben verschiedene Längen")
        return None
    data = np.vstack([traces[order[index]].samples for index in range(len(receivers))]).astype(float)
    if not np.isfinite(data).all():
        problems["values"].append(f"{label}: enthält Werte, die keine Zahlen sind")
        return None
    if synthetic and not data.any():
        problems["values"].append(f"{label}: Alle berechneten Werte sind 0")
        return None
    return data


def _axis(traces: list[SUTrace]) -> set[tuple[int, int, int]]:
    return {(trace.samples.size, trace.header["dt_us"], trace.header["delrt_ms"]) for trace in traces}


def _axis_text(axis: set[tuple[int, int, int]]) -> str:
    return "; ".join(f"{count} Werte, {interval} µs, Beginn {start} ms" for count, interval, start in sorted(axis))


def _load_shots(call: Call, runs: dict[str, Run], identity: Identity, files: Files) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Checks the identity and returns observed and synthetic traces per shot of the observed source list."""

    try:
        sources = [(item.x_m, item.y_m) for item in read_sources(call.sources)]
        receivers = [(item.x_m, item.y_m) for item in read_receivers(call.receivers)]
    except (GeometryError, ValueError) as error:
        raise CallError(f"observed: Quellen oder Empfänger nicht lesbar ({error.__class__.__name__})") from error
    files.add(call.sources, "Messdaten")
    files.add(call.receivers, "Messdaten")
    unknown = sorted(shot for shot in call.roles if shot > len(sources))
    if unknown:
        raise CallError(f"roles: Schuss {unknown[0]} steht nicht in der Quelldatei ({len(sources)} Schüsse)")
    info: dict[str, Any] = {"sources": sources, "receivers": receivers, "missing": [], "without_role": []}
    if any(run.forward is None for run in runs.values()):
        return {}, info

    forwards = {side: runs[side].forward for side in ("A", "B")}
    model_ok = {side: same_model(runs[side], forwards[side].deck.path("MFILE")) for side in forwards}
    identity.add(
        "Modell der Vorwärtsrechnung, laut Parameterdatei", *(forwards[side].deck.path("MFILE") for side in forwards), all(model_ok.values()),
        [f"Lauf {side}: Die Vorwärtsrechnung {forwards[side].deck.name} benutzt das Modell {forwards[side].deck.path('MFILE')}, "
         f"verglichen wird {runs[side].model}" for side in forwards if not model_ok[side]],
    )
    kinds = {side: tuple(int(forwards[side].deck.number(key)) for key in ("MODE", "PHYSICS", "SEISMO", "READMOD")) for side in forwards}
    identity.add(
        "Art der Vorwärtsrechnung (MODE, PHYSICS, SEISMO, READMOD)", *(" ".join(map(str, kinds[side])) for side in forwards),
        all(kind == (0, 5, 1, 1) for kind in kinds.values()),
        [f"Lauf {side}: {forwards[side].deck.name} ist keine SH-Vorwärtsrechnung mit Spuren in y" for side in forwards if kinds[side][:3] != (0, 5, 1)]
        + [f"Lauf {side}: {forwards[side].deck.name} liest das genannte Modell nicht ein (READMOD ist nicht 1)" for side in forwards if kinds[side][3] != 1],
    )
    grids = {side: [forwards[side].deck.number(key) for key in GRID] for side in forwards}
    own = {side: runs[side].deck is None or [runs[side].deck.number(key) for key in GRID] == grids[side] for side in forwards}
    reasons = [f"Lauf {side}: FWI und Vorwärtsrechnung haben verschiedene Gitter oder Zeitschritte" for side in forwards if not own[side]]
    if grids["A"] != grids["B"]:
        reasons.append("A und B haben verschiedene Gitter oder Zeitschritte")
    identity.add("Gitter und Zeitschritt (NX, NY, DH, DT, TIME, NDT)", *(", ".join(f"{value:g}" for value in grids[side]) for side in forwards), not reasons, reasons)

    problems: dict[str, list[str]] = {key: [] for key in ("sources", "receivers", "time", "values", "shots")}
    for side in forwards:
        problems["values"] += forwards[side].faults
    synthetic: dict[str, dict[int, list[SUTrace]]] = {"A": {}, "B": {}}
    listed: dict[str, set[int]] = {"A": set(), "B": set()}
    for side, forward in forwards.items():
        for source in forward.sources:
            hits = find((source.x_m, source.y_m), sources)
            if len(hits) != 1:
                problems["sources"].append(f"Lauf {side}: Quelle {source.ordinal} bei {_place((source.x_m, source.y_m))} steht nicht genau einmal in der Quelldatei der Messdaten")
                continue
            shot = hits[0] + 1
            listed[side].add(shot)
            if source.ordinal in forward.traces:
                synthetic[side][shot] = forward.traces[source.ordinal]
            elif not any(f"Schuss {source.ordinal}:" in fault for fault in forward.faults):
                problems["shots"].append(f"Lauf {side}: Spurdatei von Schuss {shot} fehlt")
    for shot in sorted(listed["A"] ^ listed["B"]):
        side = "A" if shot in listed["A"] else "B"
        problems["shots"].append(f"Schuss {shot} wurde nur für Lauf {side} vorwärts gerechnet")
    common = sorted(listed["A"] & listed["B"])
    info["missing"] = sorted(set(call.roles) - (listed["A"] | listed["B"]))
    info["without_role"] = [shot for shot in common if shot not in call.roles]

    shots: dict[int, dict[str, Any]] = {}
    axes: dict[str, set[tuple[int, int, int]]] = {"A": set(), "B": set(), "observed": set()}
    interval = forwards["A"].deck.number("DT") * forwards["A"].deck.number("NDT")
    for shot in (item for item in common if item in call.roles):
        path = call.traces.parent / f"{call.traces.name}_y.su.shot{shot}"
        if not path.is_file():
            problems["shots"].append(f"Messdaten: Spurdatei von Schuss {shot} fehlt ({path.name})")
            continue
        try:
            observed = read_su(path, component="vy")
        except SeismicIOError as error:
            problems["values"].append(f"Messdaten, Schuss {shot}: Spurdatei beschädigt ({str(error).split(' in ')[0]})")
            continue
        files.add(path, "Messdaten")
        entry = {"observed": observed, **{side: synthetic[side][shot] for side in forwards if shot in synthetic[side]}}
        reference = _axis(observed)
        good = True
        for key, traces in entry.items():
            axis = _axis(traces)
            axes[key] |= axis
            label = "Messdaten" if key == "observed" else f"Lauf {key}"
            if axis != reference or len(axis) != 1:
                problems["time"].append(f"{label}, Schuss {shot}: Zeitachse {_axis_text(axis)}; Messdaten {_axis_text(reference)}")
                good = False
            elif any(abs(item[1] - interval * 1e6) > 1.0 for item in axis):
                problems["time"].append(f"{label}, Schuss {shot}: Abtastintervall passt nicht zu NDT mal DT ({interval * 1e6:g} µs)")
                good = False
        arranged = {
            key: _arrange(traces, f"{'Messdaten' if key == 'observed' else 'Lauf ' + key}, Schuss {shot}", sources[shot - 1], receivers, problems, key != "observed")
            for key, traces in entry.items()
        }
        if good and len(arranged) == 3 and all(value is not None for value in arranged.values()):
            shots[shot] = arranged
    for key in problems:
        problems[key] = list(dict.fromkeys(problems[key]))
    counts = [f"{len(synthetic[side])} von {len(forwards[side].sources)} Schüssen" for side in forwards]
    identity.add("Zeitachse", *(_axis_text(axes[side]) for side in forwards), not problems["time"], _short(problems["time"]))
    identity.add("Quellpositionen (auf 1 mm)", *counts, not problems["sources"], _short(problems["sources"]))
    identity.add("Empfänger, jeder genau einmal (auf 1 mm)", f"{len(receivers)} erwartet", f"{len(receivers)} erwartet", not problems["receivers"], _short(problems["receivers"]))
    identity.add("Werte lesbar und endlich, Synthetik nicht überall 0", "", "", not problems["values"], _short(problems["values"]))
    identity.add("Dieselben Schüsse, alle Spurdateien da", *counts, not problems["shots"], _short(problems["shots"]))
    info["interval"] = interval
    _signals(runs, identity, info, files)
    return ({} if identity.reasons else shots), info


def _signal_parameters(run: Run, files: Files) -> tuple[Any, ...] | None:
    """What src/wavelet.c makes the source signals from, by position of the source; None if a signal file is missing."""

    deck, folder = run.forward.deck, run.call.folder
    kind = int(deck.number("QUELLART"))
    result = []
    for source in sorted(run.forward.sources, key=lambda item: (item.x_m, item.y_m)):
        stored = None
        if kind == 3:
            path = folder / f"{deck.path('SIGNAL_FILE')}_shot_{source.ordinal}.dat"
            if not path.is_file():
                return None
            files.add(path)
            stored = sha256_file(path)
        result.append((source.delay_s, source.frequency_hz, source.amplitude, source.angle_deg, source.source_type, stored))
    return kind, tuple(deck.number(key) for key in SIGNAL_PARAMETERS.get(kind, ())), tuple(result)


def _signals(runs: dict[str, Run], identity: Identity, info: dict[str, Any], files: Files) -> None:
    """Compares the source signals; stored signals prove nothing if both forward runs wrote the same files."""

    forwards = {side: runs[side].forward for side in ("A", "B")}
    signals = {side: source_signals(runs[side], [source.ordinal for source in forwards[side].sources], files) for side in forwards}
    info["signals"] = signals
    base = {side: (runs[side].call.folder / forwards[side].deck.path("MFILE")).resolve() for side in forwards}
    decks = {side: (runs[side].call.folder / forwards[side].deck.name).resolve() for side in forwards}
    keys = {side: _signal_parameters(runs[side], files) for side in forwards}
    by_parameters = None if None in keys.values() else keys["A"] == keys["B"]
    text = {side: f"QUELLART {int(forwards[side].deck.number('QUELLART'))}, aus den Parametern" for side in forwards}
    if decks["A"] == decks["B"]:
        same, text = True, {side: "dieselbe Vorwärtsrechnung" for side in forwards}
    elif all(value is not None for value in signals.values()) and base["A"] != base["B"]:
        ordered = {side: [signal for _, signal in sorted(
            zip(forwards[side].sources, signals[side]), key=lambda item: (item[0].x_m, item[0].y_m))] for side in forwards}
        same = len(ordered["A"]) == len(ordered["B"]) and all(np.array_equal(a, b) for a, b in zip(ordered["A"], ordered["B"]))
        text = {side: "gespeicherte Signale der Vorwärtsrechnung" for side in forwards}
        if same and by_parameters is False:
            same, text = None, {side: "gespeicherte Signale gleich, Parameter verschieden" for side in forwards}
    else:
        same = by_parameters
    info["same_signal"] = same
    identity.add("Dasselbe Quellsignal", text["A"], text["B"], same, mandatory=False)


def _evaluate(call: Call, runs: dict[str, Run], shots: dict[int, dict[str, Any]], info: dict[str, Any], files: Files) -> list[dict[str, Any]]:
    """One row per shot, receiver and window; rows that do not count keep their reason."""

    rows: list[dict[str, Any]] = []
    dt = info.get("interval", 0.0)
    if call.filter is not None and max(call.filter["low_hz"], call.filter["high_hz"]) >= 0.5 / dt:
        raise CallError(f"filter: Eckfrequenzen müssen unter der halben Abtastfrequenz liegen ({0.5 / dt:g} Hz)")
    reach = int(math.floor(call.max_lag_s / dt + 1e-9)) if dt else 0
    floors = {side: (runs[side].deck.number("NKK_FLOOR") if runs[side].deck else 0.0) or 1e-3 for side in runs}
    info["picks"] = {}
    for shot, data in sorted(shots.items()):
        picks = info["picks"][shot] = _picks(call, shot, len(info["receivers"]), files)
        count = data["observed"].shape[1]
        times = np.arange(1, count + 1) * dt
        prepared = {}
        for key, values in data.items():
            prepared[key] = filter_traces(values, dt, call.filter).copy()
            prepared[key][:, 0] = 0.0
            if call.filter is not None:
                prepared[key][:, -1] = 0.0
        info.setdefault("prepared", {})[shot] = prepared
        evaluated = (times > 1.5 * dt) & (times < (count - 0.5 if call.filter is not None else count + 0.5) * dt)
        source = info["sources"][shot - 1]
        for number, window in enumerate(call.windows):
            block = []
            for receiver, place in enumerate(info["receivers"]):
                offset = math.hypot(place[0] - source[0], place[1] - source[1])
                side = "links" if place[0] < source[0] else "rechts" if place[0] > source[0] else "mitte"
                offset_class = next((index for index, (low, high) in enumerate(zip(call.edges, call.edges[1:])) if low <= offset < high), None)
                row: dict[str, Any] = {
                    "shot": shot, "role": call.roles[shot], "receiver": receiver + 1, "x_m": place[0], "offset_m": offset, "side": side,
                    "class": offset_class, "window": number, "status": "zählt", "energy_share": None,
                }
                block.append(row)
                d = prepared["observed"][receiver]
                low, high = picks[receiver] + window["from_s"], picks[receiver] + window["to_s"]
                full = evaluated & (times >= low) & (times <= high)
                w = window_weights(times, low, high, call.flank)
                norm = float(np.sqrt(np.sum((w * d) ** 2)))
                if offset_class is None:
                    row["status"] = "außerhalb der Offsetklassen"
                elif not full.any():
                    row["status"] = "Fenster außerhalb der Aufnahme"
                elif norm == 0.0:
                    row["status"] = "keine gemessene Energie"
                elif call.min_snr is not None:
                    noise = evaluated & (times >= picks[receiver] + call.min_snr["noise_s"][0]) & (times <= picks[receiver] + call.min_snr["noise_s"][1])
                    if not noise.any():
                        row["status"] = "Rauschen nicht bestimmbar"
                    elif math.sqrt(np.mean(d[full] ** 2)) < call.min_snr["ratio"] * math.sqrt(np.mean(d[noise] ** 2)):
                        row["status"] = "Signal zu schwach"
                row["norm"] = norm
                if row["status"] == "zählt":
                    row["energy_share"] = norm**2 / float(np.sum(d**2))
                    for run in ("A", "B"):
                        row[run] = trace_measures(d, prepared[run][receiver], w, dt, reach)
            norms = [row["norm"] for row in block if row["norm"] > 0]
            ratios = neighbour_ratios([row["norm"] if row["status"] == "zählt" else None for row in block])
            for row, ratio in zip(block, ratios):
                row["neighbour_ratio"], row["weak_observed"] = ratio, None if ratio is None else ratio < WEAK_SHARE
                if row["status"] == "zählt":
                    for run in ("A", "B"):
                        row[run]["weak_synthetic"] = row[run].pop("norm") < WEAK_FACTOR * floors[run] * float(np.mean(norms))
                del row["norm"]
            rows += block
    return rows


def _models(call: Call, runs: dict[str, Run], files: Files) -> dict[str, Any]:
    """Vs of both runs, start and truth, and the separate conclusion on the model."""

    result: dict[str, Any] = {"verdict": "nicht bestimmt", "reasons": [], "errors": {}, "at_bounds": {}, "fields": {}, "dh": None}
    decks = [deck for run in runs.values() for deck in (run.deck, run.forward.deck if run.forward else None) if deck is not None]
    if not decks:
        result["reasons"].append("Keine Parameterdatei nennt das Gitter.")
        return result
    nx, ny, dh = int(decks[0].number("NX")), int(decks[0].number("NY")), decks[0].number("DH")
    result["dh"] = dh
    if any((int(deck.number("NX")), int(deck.number("NY")), deck.number("DH")) != (nx, ny, dh) for deck in decks):
        result["reasons"].append("A und B haben verschiedene Gitter; die Modelle werden nicht verglichen.")
        return result
    fields = result["fields"]
    try:
        for side, run in runs.items():
            path = model_file(run)
            if path is None:
                result["reasons"].append(f"Lauf {side}: kein Modell gefunden.")
                continue
            fields[side] = read_vs(run.call.folder / (run.model or ""), path.suffix[1:], nx, ny)
            if run.deck is not None:
                low, high = run.deck.number("VSLOWERLIM"), run.deck.number("VSUPPERLIM")
                below, above = fields[side] < low * (1 - 1e-6), fields[side] > high * (1 + 1e-6)
                result["at_bounds"][side] = {
                    "lower": low, "upper": high, "below_lower": int(np.sum(below)), "above_upper": int(np.sum(above)),
                    "at_lower": int(np.sum((fields[side] <= low * (1 + 1e-6)) & ~below)), "at_upper": int(np.sum((fields[side] >= high * (1 - 1e-6)) & ~above)),
                }
        for key, prefix in (("start", call.start_model), ("true", call.true_model)):
            if prefix is not None:
                fields[key] = read_vs(prefix, "vs", nx, ny)
                files.add(prefix.parent / f"{prefix.name}.vs")
    except (ModelIOError, OSError) as error:
        result["reasons"].append(f"Ein Modell ist nicht lesbar ({error.__class__.__name__}): Größe oder Gitter passen nicht.")
        result["fields"], result["at_bounds"] = {}, {}
        return result
    broken = [{"start": "Startmodell", "true": "wahres Modell"}.get(key, f"Modell von Lauf {key}") for key, values in fields.items() if not np.isfinite(values).all()]
    if broken:
        result["reasons"].append(f"Enthält Werte, die keine Zahlen sind: {', '.join(broken)}. Die Modelle werden nicht verglichen.")
        result["fields"], result["at_bounds"] = {}, {}
        return result
    mask = np.ones((ny, nx), dtype=bool)
    if call.area_mask is not None:
        raw = np.fromfile(call.area_mask, dtype=np.uint8)
        if raw.size != nx * ny or not raw.any():
            raise CallError("area_mask: Größe passt nicht zum Gitter oder das Gebiet ist leer")
        mask = raw.reshape(nx, ny).T > 0
        files.add(call.area_mask)
    fields["mask"] = mask
    if "true" not in fields:
        result["reasons"].append("Kein wahres Modell bekannt: Welches Modell besser ist, lässt sich nicht sagen.")
        return result
    rms = lambda values: float(np.sqrt(np.mean(values[mask] ** 2)))
    scale = rms(fields["start"] - fields["true"]) if "start" in fields else 1.0
    if scale == 0.0:
        raise CallError("start_model: Start und Wahrheit sind im Auswertegebiet gleich")
    result["errors"] = {side: rms(fields[side] - fields["true"]) / scale for side in ("A", "B") if side in fields}
    result["error_unit"] = "Start = 1" if "start" in fields else "m/s"
    if len(result["errors"]) < 2:
        return result
    if call.decision is None:
        result["verdict"] = "keine Rangfolge"
        return result
    gap = result["errors"]["B"] - result["errors"]["A"]
    clear = abs(gap) > 0 and abs(gap) >= call.decision["model_min_absolute"]
    result["verdict"] = ("A" if gap > 0 else "B") if clear else "nicht unterscheidbar"
    return result


def _same_value(a: str, b: str) -> bool:
    try:
        return [float(item) for item in a.split(",")] == [float(item) for item in b.split(",")]
    except ValueError:
        return a == b


def _record_differences(a: Deck, b: Deck, wanted: set[int] | None = None, skipped: set[int] = set()) -> list[dict[str, str]]:
    """Records with different values. An optional record that is absent counts as 0 or '-'."""

    result = []
    for index in range(max(len(a.records), len(b.records))):
        number = index + 1
        if number in skipped or (wanted is not None and number not in wanted):
            continue
        left, right = (deck.records[index] if index < len(deck.records) else ("", "nicht vorhanden") for deck in (a, b))
        if _same_value(left[1], right[1]):
            continue
        present = [item[1] for item in (left, right) if item[0]]
        if number >= FIRST_OPTIONAL and len(present) == 1 and (present[0] in ("", "-") or _same_value(present[0], "0")):
            continue
        result.append({"name": f"{(left[0] or right[0]).strip('()')} (Satz {number})", "A": left[1], "B": right[1]})
    return result


def _forward_differences(runs: dict[str, Run], same_signal: bool | None) -> tuple[list[dict[str, str]], list[str]]:
    """Differences of the two forward decks besides model and output names, and physics unlike the own FWI."""

    if any(run.forward is None for run in runs.values()):
        return [], []
    result = _record_differences(runs["A"].forward.deck, runs["B"].forward.deck, skipped=OUTPUT_RECORDS | {23} | (SIGNAL_RECORDS if same_signal else set()))
    listing = lambda items, a, b: "; ".join(f"{item['name']}: {a}{item['A']}, {b}{item['B']}" for item in items[:5]) + (f"; und {len(items) - 5} weitere" if len(items) > 5 else "")
    notes = []
    if result:
        notes.append(f"Die beiden Vorwärtsrechnungen unterscheiden sich nicht nur im Modell. {listing(result, 'A ', 'B ')}.")
    for side, run in runs.items():
        own = _record_differences(run.deck, run.forward.deck, wanted=PHYSICS_RECORDS) if run.deck is not None else []
        if own:
            notes.append(f"Lauf {side}: Die Vorwärtsrechnung rechnet nicht wie die FWI. {listing(own, 'FWI ', 'vorwärts ')}.")
    return result, notes


def _deck_differences(runs: dict[str, Run], files: Files) -> list[dict[str, str]]:
    """Records in which the two FWI decks differ, and differences of the stage and window tables."""

    if any(run.deck is None for run in runs.values()):
        return []
    result = _record_differences(runs["A"].deck, runs["B"].deck)
    tables = {"Fenstertabelle": {side: run.deck.text("SH_WINDOWS_FILE") for side, run in runs.items()},
              "Stufendatei": {side: run.call.workflow or "-" for side, run in runs.items()}}
    for title, names in tables.items():
        lines = {}
        for side, name in names.items():
            path = runs[side].call.folder / name
            text = ""
            if name not in ("", "-") and path.is_file():
                files.add(path)
                text = path.read_text(encoding="utf-8", errors="replace")
            lines[side] = [" ".join(line.split("#")[0].split()) for line in text.splitlines() if line.split("#")[0].strip()]
        for index in range(max(len(lines["A"]), len(lines["B"]))):
            left, right = (lines[side][index] if index < len(lines[side]) else "nicht vorhanden" for side in ("A", "B"))
            if left != right:
                result.append({"name": f"{title}, Zeile {index + 1}", "A": left, "B": right})
    return result


def _run_notes(call: Call, runs: dict[str, Run], sources: list[tuple[float, float]], files: Files) -> list[str]:
    """What the FWI decks say about the roles, the observed data and the objective of this comparison."""

    notes = []
    for side, run in runs.items():
        if run.deck is None:
            continue
        try:
            files.add(run.call.folder / run.deck.path("SOURCE_FILE"))
            used = {hit + 1 for item in read_sources(run.call.folder / run.deck.path("SOURCE_FILE")) for hit in find((item.x_m, item.y_m), sources)}
        except (OSError, GeometryError, ValueError):
            used = set()
            notes.append(f"Lauf {side}: Die Quelldatei der FWI ist nicht lesbar. Ob Kontrollschüsse mit invertiert wurden, ist nicht geprüft.")
        shared = sorted(shot for shot, role in call.roles.items() if role in ("development", "final") and shot in used)
        if shared:
            notes.append(f"Lauf {side}: Als Kontrolle angegebene Schüsse stehen auch in der Quelldatei der FWI ({', '.join(map(str, shared))}). Wurden sie mit invertiert, zeigen sie die Anpassung, keine Vorhersage.")
        if (run.call.folder / run.deck.path("DATA_DIR")).resolve() != call.traces:
            notes.append(f"Lauf {side}: Die FWI las ihre Messdaten unter {run.deck.path('DATA_DIR')}. Ob es dieselben sind wie die hier ausgewerteten, ist nicht geprüft.")
        norms = {facts["lnorm"] for facts in run.stages.values()} - {None}
        other, fitting = sorted(norms - {2, 5}), {"one_minus_c": 5, "relative_error": 2}
        if call.decision is not None and norms & {2, 5} and fitting[call.decision["measure"]] not in norms:
            notes.append(f"Lauf {side}: Das entscheidende Maß gehört zu LNORM {fitting[call.decision['measure']]}, die FWI benutzte LNORM {', '.join(map(str, sorted(norms)))}. Verglichen wird also nicht das, was die FWI verkleinert hat.")
        if other:
            notes.append(f"Lauf {side}: Die FWI benutzte LNORM {', '.join(map(str, other))}. Dieser Bericht ist nur für LNORM 2 und 5 festgelegt.")
    return notes


def compare(call: Call) -> dict[str, Any]:
    files = Files(call)
    runs = {side: load_run(call, side, files) for side in ("A", "B")}
    identity = Identity()
    shots, info = _load_shots(call, runs, identity, files)
    without = [side for side, run in runs.items() if run.forward is None or not run.forward.traces]
    headline = "Vergleich ohne Wellenformen" if without else "Vergleich mit Wellenformen"
    reasons = [f"Lauf {side}: keine berechneten Spuren vorhanden" for side in without] + ([] if without else identity.reasons)

    traces = [] if reasons else _evaluate(call, runs, shots, info, files)
    rows = per_shot(traces)
    measure = call.decision["measure"] if call.decision else "one_minus_c"
    present = [role for role in ROLES if any(row["role"] == role for row in rows)]
    tables = {role: cells(rows, role, measure, call.decision) for role in present}
    deciding = next((role for role in PRECEDENCE if role in present), None)
    differences, notes = _forward_differences(runs, info.get("same_signal"))
    if reasons:
        verdict = NOT_EVALUABLE
    elif deciding is None:
        verdict, reasons = NOT_EVALUABLE, ["Kein auswertbarer Schuss mit einer Rolle, die entscheiden darf"]
    elif call.decision is None:
        verdict = "keine Rangfolge"
        notes.append("In der Aufrufdatei steht kein Mindestunterschied. Deshalb gibt es keine Rangfolge.")
    else:
        verdict = conclusion(tables[deciding])
        if verdict is None:
            verdict, reasons = NOT_EVALUABLE, [f"In keiner Offsetklasse und keinem Fenster gibt es mindestens {call.decision['min_shots']} Schüsse"]
    for role in PRECEDENCE[: PRECEDENCE.index(deciding)] if deciding else ():
        failed = [shot for shot, own in sorted(call.roles.items()) if own == role]
        if failed:
            notes.append(f"{ROLE_NAMES[role]}: Kein Schuss dieser Rolle ist auswertbar ({', '.join(map(str, failed))}). Deshalb entscheidet die Rolle {ROLE_NAMES[deciding]}.")
    if deciding is not None:
        unused = sum(not cell["counts"] for cell in tables[deciding]) if call.decision else 0
        if unused:
            notes.append(f"{unused} von {len(tables[deciding])} Verbindungen aus Offsetklasse und Fenster zählen nicht: weniger als {call.decision['min_shots']} Schüsse.")
        used = [row for row in traces if row["status"] == "zählt" and row["role"] == deciding]
        for name in ("polarity_suspect", "weak_synthetic"):
            for side in runs:
                share = sum(row[side][name] for row in used) / len(used)
                if share >= NOTICEABLE:
                    notes.append(f"Lauf {side}: {FLAG_NAMES[name]} bei {100 * share:.0f} % der entscheidenden Spuren. Das Urteil kann daran liegen und nicht am Modell.")
    if deciding == "inversion":
        notes.append("Es entscheiden Schüsse, die auch in der Inversion benutzt wurden. Das zeigt die Anpassung, keine Vorhersage.")
    if info.get("same_signal") is False:
        notes.append("Die Quellsignale sind verschieden. Verglichen werden ganze Arbeitsabläufe, nicht die Modelle allein.")
    elif not without and info.get("same_signal") is None:
        notes.append("Ob die Quellsignale gleich sind, ist nicht bekannt.")
    if info["missing"]:
        notes.append(f"Für {'Schuss' if len(info['missing']) == 1 else 'die Schüsse'} {', '.join(map(str, info['missing']))} fehlt die Synthetik; sie zählen nirgends mit.")
    if info["without_role"]:
        notes.append(f"Ohne Rolle und deshalb nicht ausgewertet: Schuss {', '.join(map(str, info['without_role']))}.")
    notes += _run_notes(call, runs, info["sources"], files)
    model = _models(call, runs, files)
    return {
        "headline": headline, "data": {"verdict": verdict, "reasons": reasons, "notes": notes, "deciding_role": deciding, "measure": measure},
        "model": model, "identity": identity.rows, "runs": runs, "info": info, "traces": traces, "shots": rows, "cells": tables,
        "differences": _deck_differences(runs, files), "forward_differences": differences, "files": files.seen,
    }
