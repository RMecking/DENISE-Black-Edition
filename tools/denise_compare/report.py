"""Writes the four result files. The report shows; it corrects nothing."""
from __future__ import annotations

import csv
import html
import io
import json
import math
import re
from typing import Any

import numpy as np

from .call import FLAG_NAMES, OUTPUT_FILES, ROLE_NAMES, Call
from .figures import COLORS, INK, MUTED, Axes, field, legend, number, svg, text
from .measures import FLAGS, VALUES

MEASURE_NAMES = {
    "relative_error": "relativer Fehler", "correlation": "Korrelation c", "one_minus_c": "1 − c", "rms_ratio": "RMS-Verhältnis",
    "best_correlation": "beste Korrelation", "lag_ms": "Verschiebung in ms",
}
MEASURE_MEANING = {"one_minus_c": "0 = gleiche Form, die Amplitude zählt nicht", "relative_error": "0 = gleiche Spuren"}
SHOWN = {"A": "A besser", "B": "B besser"}
WEAK_ROWS = 20
OUTPUT_NAMES = ("SEIS_FILE", "LOG_FILE", "INV_MODELFILE", "JACOBIAN", "SNAP_FILE")
STYLE = """
body{font:15px/1.5 system-ui,sans-serif;max-width:1040px;margin:2rem auto;padding:0 1rem;color:#191919;background:#fff}
h1{font-size:1.5rem;margin-bottom:.2rem} h2{margin-top:2.4rem;border-bottom:1px solid #ccc;padding-bottom:.2rem} h3{margin-top:1.6rem}
table{border-collapse:collapse;margin:.8rem 0;font-size:.88rem} th,td{border-bottom:1px solid #ddd;padding:.3rem .6rem;text-align:left;vertical-align:top}
td.n,th.n{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums} .muted{color:#666} .wide{overflow-x:auto}
.verdict{display:flex;gap:1rem;flex-wrap:wrap;margin:1rem 0} .verdict div{border:1px solid #bbb;border-radius:6px;padding:.6rem 1rem;min-width:12rem}
.verdict b{display:block;font-size:1.25rem} .warn{border-left:4px solid #dc3c3d;padding:.4rem .9rem;background:#fbf1f1} svg{display:block;max-width:100%;height:auto}
@media print{h2{break-before:page} h2.first{break-before:auto} figure,table,svg{break-inside:avoid} figure.maps{break-inside:auto} h3{break-after:avoid} .wide{overflow:visible} table{font-size:.68rem} th,td{padding:.25rem .35rem} td.n,th.n{white-space:normal}} figure{margin:1rem 0} figcaption{color:#666;font-size:.88rem}
"""


def scrub(value: str) -> str:
    """Absolute paths do not belong into a report: only the last part stays."""

    return re.sub(r"(?<![\w.])(?:[A-Za-z]:[\\/]+|\\\\|/)(?!\s)(?:[^\\/:;,]+[\\/]+)+([^\s\\/:;,]*)", r"…/\1", value)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.12g}") if math.isfinite(value) else None
    return value


def _class_name(call: Call, index: int) -> str:
    return f"{number(call.edges[index])}–{number(call.edges[index + 1])} m"


def _shot_name(call: Call, shot: int) -> str:
    return f"{shot} (Feld {call.labels[shot]})" if shot in call.labels else str(shot)


def _percent(share: float) -> str:
    return f"{100 * share:.3g} %".replace(".", ",")


def _p(value: str, kind: str = "") -> str:
    return f"<p{f' class={kind!r}' if kind else ''}>{html.escape(scrub(value))}</p>"


def _list(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{html.escape(scrub(item))}</li>" for item in items) + "</ul>" if items else ""


def _table(head: list[str], rows: list[list[Any]], numeric: tuple[int, ...] = ()) -> str:
    def cell(tag: str, index: int, value: Any) -> str:
        shown = "–" if value is None else number(value) if isinstance(value, float) else scrub(str(value))
        return f"<{tag}{' class=n' if index in numeric else ''}>{html.escape(shown)}</{tag}>"

    lines = ["<tr>" + "".join(cell("th", index, value) for index, value in enumerate(head)) + "</tr>"]
    lines += ["<tr>" + "".join(cell("td", index, value) for index, value in enumerate(row)) + "</tr>" for row in rows]
    return f"<div class='wide'><table>{''.join(lines)}</table></div>"


def _figure(content: str, caption: str, kind: str = "") -> str:
    return f"<figure{f' class={kind!r}' if kind else ''}>{content}<figcaption>{html.escape(caption)}</figcaption></figure>"


def _names(call: Call) -> list[tuple[str, str]]:
    return [(COLORS[side], f"{side}: {call.runs[side].name}") for side in ("A", "B")]


def _where(call: Call, cell: dict[str, Any]) -> str:
    return f"Offset {_class_name(call, cell['class'])}, Fenster {call.windows[cell['window']]['name']}"


def _lacking(call: Call, cell: dict[str, Any], run: str) -> str:
    """Which conditions of the rule are missing for the run to be clearly better in this cell."""

    rule = call.decision
    if rule is None:
        return ""
    if not cell["counts"]:
        return f"Zählt nicht: {cell['shots']} statt mindestens {rule['min_shots']} Schüsse."
    gain, reference, votes = abs(cell["median_difference"]), cell["median_A" if run == "B" else "median_B"], cell[f"shots_{run}_smaller"]
    parts = []
    if gain < rule["min_absolute"]:
        parts.append(f"Median der Unterschiede je Schuss {number(gain)} statt mindestens {number(rule['min_absolute'])}")
    if gain < rule["min_relative"] * reference:
        parts.append(f"{_percent(gain / reference)} statt mindestens {_percent(rule['min_relative'])}")
    if votes < rule["min_shot_share"] * cell["shots"] - 1e-9:
        parts.append(f"nur in {votes} von {cell['shots']} Schüssen besser")
    return f"Nicht klar: {', '.join(parts)}." if parts else ""


def _medians(cell: dict[str, Any]) -> str:
    """The median of the differences can point the other way than the two medians, so both are named."""

    return f"um {number(abs(cell['median_difference']))} besser (Mediane der Läufe: A {number(cell['median_A'])}, B {number(cell['median_B'])})"


def _median_better(cell: dict[str, Any], run: str) -> str:
    return f"Im Median der Unterschiede je Schuss ist {run} {_medians(cell)}"


def _counter_evidence(call: Call, result: dict[str, Any]) -> list[str]:
    """What speaks against the conclusion, or the largest differences if there is none."""

    data, model = result["data"], result["model"]
    table = result["cells"].get(data["deciding_role"] or "", [])
    where = lambda cell: _where(call, cell)
    items = []
    if data["verdict"] in ("A", "B"):
        winner, loser = data["verdict"], "A" if data["verdict"] == "B" else "B"
        sign = 1.0 if winner == "B" else -1.0
        against = sorted((cell for cell in table if sign * cell["median_difference"] > 0), key=lambda cell: -abs(cell["median_difference"]))
        items += [f"{where(cell)}: {_median_better(cell, loser)}. {_lacking(call, cell, loser)}" for cell in against[:3]]
        for cell in table:
            votes = cell[f"shots_{loser}_smaller"]
            if cell["better"] == winner and votes:
                items.append(f"{where(cell)}: In {votes} von {cell['shots']} Schüssen ist {loser} besser")
        if model["verdict"] == loser:
            items.append(f"Beim Modell ist {loser} besser")
        elif len(model["errors"]) == 2 and model["errors"][loser] < model["errors"][winner]:
            items.append(f"Der Modellfehler von {loser} ist etwas kleiner, aber unter dem Mindestunterschied")
        if not items:
            items.append(f"In keiner Offsetklasse und keinem Fenster ist {loser} im Median der Unterschiede je Schuss besser." + (f" Auch der Modellfehler spricht nicht für {loser}." if len(model["errors"]) == 2 else ""))
    elif data["verdict"] in ("nicht unterscheidbar", "gegenläufig", "keine Rangfolge"):
        for cell in sorted(table, key=lambda cell: -abs(cell["median_difference"]))[:3]:
            if cell["median_difference"]:
                better = "B" if cell["median_difference"] < 0 else "A"
                items.append(f"{where(cell)}: {_median_better(cell, better)}, in {cell[f'shots_{better}_smaller']} von {cell['shots']} Schüssen. {_lacking(call, cell, better)}")
        items = items or ["Alle Unterschiede sind genau 0."]
    return items


def _view_verdict(call: Call, result: dict[str, Any]) -> str:
    data, model, runs = result["data"], result["model"], result["runs"]
    boxes = [("Daten", SHOWN.get(data["verdict"], data["verdict"])), ("Modell", SHOWN.get(model["verdict"], model["verdict"]))]
    boxes += [(f"Lauf {side}: {run.call.name}", run.status) for side, run in runs.items()]
    parts = [f"<h2 class='first'>1 · Urteil</h2><p><b>{html.escape(result['headline'])}</b></p>"]
    parts.append("<div class='verdict'>" + "".join(f"<div>{html.escape(name)}<b>{html.escape(value)}</b></div>" for name, value in boxes) + "</div>")
    if data["reasons"]:
        parts.append("<div class='warn'><b>Warum die Daten nicht auswertbar sind</b>" + _list(data["reasons"]) + "</div>")
    if call.decision:
        rule = call.decision
        parts.append(_p(
            f"Regel aus der Aufrufdatei {call.name} mit der Prüfsumme {call.sha256[:16]}…: Verglichen wird das Maß „{MEASURE_NAMES[rule['measure']]}“ ({MEASURE_MEANING[rule['measure']]}), getrennt für jede Offsetklasse und jedes Fenster. "
            f"Dort ist ein Lauf klar besser ab {number(100 * rule['min_relative'])} % und {number(rule['min_absolute'])} Unterschied, wenn mindestens "
            f"{number(100 * rule['min_shot_share'])} % der Schüsse in dieselbe Richtung zeigen und es mindestens {rule['min_shots']} Schüsse sind. "
            f"Modellfehler: ab {number(rule['model_min_absolute'])}{' m/s' if model.get('error_unit') == 'm/s' else ''}.", "muted"))
        if "nicht unterscheidbar" in (data["verdict"], model["verdict"]):
            parts.append(_p("„Nicht unterscheidbar“ heißt: Kein Unterschied ist nach dieser Regel groß genug. Es heißt nicht, dass die Läufe gleich sind.", "muted"))
    if data["deciding_role"]:
        parts.append(_p(f"Es entscheiden die Schüsse mit der Rolle „{ROLE_NAMES[data['deciding_role']]}“."))
    parts.append(_list(data["notes"]))
    wins = [
        f"{cell['better']} ist klar besser: {_where(call, cell)}; {MEASURE_NAMES[data['measure']]} ist im Median der Unterschiede je Schuss {_medians(cell)}. "
        f"In diesem Fenster liegen {_percent(cell['energy_share'])} der gemessenen Energie dieser Spuren."
        for cell in result["cells"].get(data["deciding_role"] or "", []) if cell["better"]
    ]
    if wins:
        parts.append("<h3>Wo der Unterschied klar ist</h3>" + _list(wins))
    if len(model["errors"]) == 2:
        parts.append(_p(f"Vs-Fehler im Auswertegebiet ({model['error_unit']}): A {number(model['errors']['A'])}, B {number(model['errors']['B'])}."))
    parts.append(_list(model["reasons"]))
    notes = [f"Lauf {side}: {note}" for side, run in runs.items() for note in run.notes]
    if notes:
        parts.append("<h3>Vollständigkeit</h3>" + _list(notes))
    effort = [[f"{side}: {run.call.name}", len(run.history), len({row['stage'] for row in run.history}), run.model or "–", run.last_state or "–"] for side, run in runs.items()]
    parts.append("<h3>Verglichene Stände</h3>" + _table(["Lauf", "Iterationen", "Stufen", "verglichenes Modell", "letzter vollständiger Stand"], effort, (1, 2)))
    if data["verdict"] != "nicht auswertbar":
        parts.append(f"<h3>{'Was dagegen spricht' if data['verdict'] in ('A', 'B') else 'Die größten Unterschiede'}</h3>" + _list(_counter_evidence(call, result)))
    parts.append("<h3>Was geändert wurde</h3>")
    if any(run.deck is None for run in runs.values()):
        parts.append(_p("Mindestens ein Lauf hat keine Parameterdatei einer FWI. Die Einstellungen lassen sich nicht vergleichen."))
    elif result["differences"]:
        names = [item for item in result["differences"] if any(key in item["name"] for key in OUTPUT_NAMES)]
        others = [item for item in result["differences"] if item not in names]
        if others:
            parts.append(_table(["Angabe", "A", "B"], [[item["name"], item["A"], item["B"]] for item in others]))
        if names:
            parts.append(_p("Nur Namen von Ausgabedateien: " + "; ".join(f"{item['name']}: {item['A']} und {item['B']}" for item in names) + ".", "muted"))
    else:
        parts.append(_p("Die Parameterdateien und Tabellen sind gleich."))
    if result["forward_differences"]:
        parts.append(_p("Unterschiede der beiden Vorwärtsrechnungen, ohne Modell und Namen von Ausgabedateien:") + _table(["Angabe", "A", "B"], [[item["name"], item["A"], item["B"]] for item in result["forward_differences"]]))
    parts.append("<h3>Was dieser Vergleich nicht zeigt</h3>" + _list([
        "Ob gespeicherte Spuren wirklich aus dem genannten Modell stammen: Zugeordnet sind sie nach der Parameterdatei der Vorwärtsrechnung, ein Beweis ist das nicht.",
        "Ob ein Modell wahr ist, wenn kein wahres Modell bekannt ist. Eine bessere Datenanpassung beweist das nicht.",
        "Wie stark ein Fenster den Gradienten bestimmt. Sein Anteil an der Zielfunktion ist keine Gradientenstärke.",
    ]))
    return "".join(parts)


def _map(call: Call, info: dict[str, Any], evaluated: set[int]) -> str:
    points = info["sources"] + info["receivers"]
    xs, zs = [p[0] for p in points], [p[1] for p in points]
    margin = 0.03 * (max(xs) - min(xs)) or 1.0
    deep = (max(zs) - min(zs)) or 1.0
    axes = Axes((70, 40, 820, 110), (min(xs) - margin, max(xs) + margin), (min(zs) - 0.3 * deep, max(zs) + 0.3 * deep), down=True)
    axes.frame("Ort in m", "Tiefe in m")
    for index, place in enumerate(info["receivers"], start=1):
        axes.dot(*place, "#8a8a8a", f"Empfänger {index}: x = {place[0]:g} m", 2.5)
    for index, place in enumerate(info["sources"], start=1):
        used = index in evaluated
        axes.dot(*place, INK if used else "#ffffff", f"Schuss {index}: x = {place[0]:g} m", 5, "#ffffff" if used else INK)
        axes.body.append(text(axes.x(place[0]), axes.y(place[1]) - 9, str(index), anchor="middle", size=11, color=INK))
    return svg(920, 200, axes.body, "Lageplan der Schüsse und Empfänger")


def _signal(call: Call, info: dict[str, Any]) -> str:
    signals = info.get("signals") or {}
    if not any(signals.values()):
        return _p("Es sind keine Quellsignale neben den Modellen der Vorwärtsrechnungen gespeichert.")
    dt = info["interval"]
    series = {side: values[0] for side, values in signals.items() if values}
    top = max(float(np.max(np.abs(values))) for values in series.values()) or 1.0
    ends = [int(np.max(np.flatnonzero(np.abs(values) > 1e-3 * top), initial=1)) for values in series.values()]
    count = min(int(1.2 * max(ends)) + 2, min(values.size for values in series.values()))
    left = Axes((70, 48, 370, 180), (0.0, count * dt), (-1.08 * top, 1.08 * top))
    left.frame("Zeit in s", "Amplitude", "Zeit, erster Schuss")
    spectra = {side: np.abs(np.fft.rfft(values, 4 * values.size)) for side, values in series.items()}
    frequency = np.fft.rfftfreq(4 * next(iter(series.values())).size, dt)
    peak = max(float(np.max(values)) for values in spectra.values()) or 1.0
    limit = max(int(np.max(np.flatnonzero(values > 0.01 * peak), initial=1)) for values in spectra.values())
    right = Axes((530, 48, 370, 180), (0.0, float(frequency[limit])), (0.0, 1.05))
    right.frame("Frequenz in Hz", "Spektrum, größter Wert = 1", "Spektrum, erster Schuss")
    step = max(1, limit // 400)
    for side, values in series.items():
        dash = "5 4" if side == "B" else ""
        left.line(np.arange(1, count + 1) * dt, values[:count], COLORS[side], 2, dash)
        right.line(frequency[: limit + 1 : step], spectra[side][: limit + 1 : step] / peak, COLORS[side], 2, dash)
    return _figure(svg(920, 275, [legend(70, 18, _names(call)), *left.body, *right.body], "Quellsignale"), "Quellsignal der Vorwärtsrechnungen. B ist gestrichelt, damit gleiche Kurven beide sichtbar bleiben.")


def _view_input(call: Call, result: dict[str, Any]) -> str:
    info = result["info"]
    parts = ["<h2>2 · Eingang</h2><h3>Gehören die Dateien zusammen?</h3>"]
    if result["identity"]:
        shown = {True: "ja", False: "NEIN", None: "unbekannt"}
        parts.append(_table(["Prüfpunkt", "A", "B", "in Ordnung"], [[row["name"], row["A"], row["B"], shown[row["ok"]] + ("" if row["mandatory"] else " (nur Hinweis)")] for row in result["identity"]]))
    else:
        parts.append(_p("Ohne Vorwärtsrechnung für beide Läufe gibt es nichts zu prüfen."))
    parts.append("<h3>Schüsse und Empfänger</h3>" + _figure(_map(call, info, {row["shot"] for row in result["traces"]}), "Grau: Empfänger. Schwarz: ausgewertete Schüsse. Weiß: nicht ausgewertete Schüsse."))
    roles = {}
    for shot, role in sorted(call.roles.items()):
        roles.setdefault(role, []).append(_shot_name(call, shot) + (" – Synthetik fehlt" if shot in info["missing"] else ""))
    parts.append(_table(["Rolle", "Schüsse"], [[ROLE_NAMES[role], ", ".join(items)] for role, items in roles.items()]))
    if result["traces"]:
        counts: dict[tuple[int, str], int] = {}
        for row in result["traces"]:
            counts[row["window"], row["status"]] = counts.get((row["window"], row["status"]), 0) + 1
        parts.append("<h3>Welche Spuren zählen</h3>" + _table(["Fenster", "Zustand", "Spuren"], [[call.windows[window]["name"], status, count] for (window, status), count in sorted(counts.items())], (2,)))
    if result["identity"]:
        parts.append("<h3>Quellsignal</h3>" + _signal(call, info))
    steps = [
        "Filter: " + ("keiner" if call.filter is None else f"Butterworth, tief {number(call.filter['low_hz'])} Hz, hoch {number(call.filter['high_hz'])} Hz, Ordnung {call.filter['order']}; dem Stufenfilter des Programms nachgebildet, nicht derselbe Programmteil"),
        "Fenster: " + "; ".join(f"{w['name']} von {number(1000 * w['from_s'])} bis {number(1000 * w['to_s'])} ms um den Pick" for w in call.windows) + f"; Flanke exp(−{number(call.flank)}·Abstand²)",
        f"Suchbereich der Verschiebung: ± {number(1000 * call.max_lag_s)} ms",
        "Rauschgrenze: " + ("keine" if call.min_snr is None else f"Signal mindestens das {number(call.min_snr['ratio'])}-Fache des Rauschens von {number(1000 * call.min_snr['noise_s'][0])} bis {number(1000 * call.min_snr['noise_s'][1])} ms um den Pick"),
        "Keine Normierung, keine Verschiebung und keine Umpolung vor den Hauptmaßen",
    ]
    parts.append("<h3>Was mit gemessenen und berechneten Spuren gemacht wurde</h3>" + _list(steps))
    parts.append("<h3>Mit welchen Einstellungen</h3>" + _p(
        f"Aufrufdatei {call.name}, SHA-256 {call.sha256}. Alle Einstellungen und die Prüfsummen aller gelesenen Dateien stehen in ergebnis.json. "
        "Ob die Einstellungen vor dem Ergebnis feststanden, kann dieser Bericht nicht zeigen. Wer das belegen will, notiert die Prüfsumme der Aufrufdatei vor dem ersten Aufruf."))
    return "".join(parts)


def _examples(call: Call, result: dict[str, Any]) -> str:
    """Per example the whole range on one axis and below it every window with an amplitude axis of its own."""

    info, parts, tall = result["info"], [], 310
    dt, offsets, windows = info["interval"], call.examples["offsets_m"], call.windows
    span = (min(w["from_s"] for w in windows) - 0.02, max(w["to_s"] for w in windows) + 0.02)
    tint = lambda number_: "#f3f6fa" if number_ % 2 else "#eef1ee"
    for shot in call.examples["shots"]:
        if shot not in info.get("prepared", {}) or not offsets:
            parts.append(_p(f"Beispielschuss {shot} ist nicht auswertbar oder hat keine Rolle."))
            continue
        source, prepared = info["sources"][shot - 1], info["prepared"][shot]
        distances = [math.hypot(place[0] - source[0], place[1] - source[1]) for place in info["receivers"]]
        for wanted in offsets:
            receiver = min(range(len(distances)), key=lambda index: (abs(distances[index] - wanted), index))
            pick = float(info["picks"][shot][receiver])

            def panel(box: tuple[float, float, float, float], low: float, high: float, title: str, count: int) -> Axes | None:
                start, stop = max(int((pick + low) / dt), 1), min(int((pick + high) / dt) + 1, prepared["observed"].shape[1])
                if stop - start < 2:
                    return None
                curves = {key: prepared[key][receiver, start:stop] for key in ("observed", "A", "B")}
                top = 1.05 * max(float(np.max(np.abs(values))) for values in curves.values()) or 1.0
                axes = Axes(box, ((start + 1) * dt, stop * dt), (-top, top))
                axes.frame("Zeit in s", "", title, count=count)
                times = np.arange(start + 1, stop + 1) * dt
                for key, width in (("observed", 2.6), ("A", 1.4), ("B", 1.4)):
                    axes.line(times, curves[key], COLORS[key], width)
                return axes

            title = f"Schuss {_shot_name(call, shot)}, Empfänger {receiver + 1}, Offset {number(distances[receiver])} m"
            if abs(distances[receiver] - wanted) > 0.05 * wanted:
                title += f" (gewünscht {number(wanted)} m, kein Empfänger näher)"
            whole = panel((80, 50, 810, 90), *span, title, 5)
            if whole is None:
                parts.append(_p(f"{title}: Die Fenster liegen außerhalb der Aufnahme."))
                continue
            body = [legend(80, 18, [(INK, "gemessen"), *_names(call)])]
            for index, window in enumerate(windows):
                whole.band(pick + window["from_s"], pick + window["to_s"], tint(index))
            whole.vertical(pick, MUTED, "3 3")
            body += whole.body
            each = (810 - 70 * (len(windows) - 1)) / len(windows)
            for index, window in enumerate(windows):
                axes = panel((80 + index * (each + 70), 210, each, 60), window["from_s"], window["to_s"], f"nur Fenster {window['name']}", 3)
                if axes is not None:
                    axes.band(*axes.xlim, tint(index))
                    body += axes.body
            parts.append(_figure(svg(920, tall, body, title), "Oben: ganzer Bereich, gestrichelt der Pick. Unten: jedes Fenster mit eigener Amplitudenskala."))
    return "".join(parts)


def _dots(call: Call, table: list[dict[str, Any]], measure: str) -> str:
    values = [value for cell in table for value in cell["differences"].values()]
    least = call.decision["min_absolute"] if call.decision else 0.0
    top = 1.08 * max([abs(value) for value in values] + [1.3 * least]) or 1.0
    height = 26 * len(table)
    axes = Axes((250, 42, 630, height), (-top, top), (0.0, float(len(table))), down=True)
    axes.frame(f"Unterschied B − A im Maß „{MEASURE_NAMES[measure]}“", "", yticks=False)
    if least:
        axes.band(-least, least)
    axes.vertical(0.0, INK)
    for index, cell in enumerate(table):
        y = index + 0.5
        axes.body.append(text(240, axes.y(y) + 4, f"{_class_name(call, cell['class'])}, {call.windows[cell['window']]['name']}", anchor="end", color=INK))
        for shot, value in cell["differences"].items():
            axes.dot(value, y, "#8a8a8a", f"Schuss {shot}: {number(value)}", 3.5)
        axes.dot(cell["median_difference"], y, INK, f"Median: {number(cell['median_difference'])}", 5.5)
    head = [text(250, 30, "← B besser", color=INK), text(880, 30, "A besser →", anchor="end", color=INK)]
    return _figure(svg(920, height + 85, head + axes.body, "Unterschiede je Schuss"), "Ein grauer Punkt je Schuss, schwarz der Median. Grau hinterlegt: unter dem absoluten Mindestunterschied.")


def _weak_observed(call: Call, result: dict[str, Any]) -> str:
    """Observed traces far weaker than their neighbours, by receiver. A notice only: they count like all others."""

    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in result["traces"]:
        if row["status"] == "zählt":
            groups.setdefault((row["receiver"], row["window"]), []).append(row)
    found = []
    for (receiver, window), rows in groups.items():
        weak = [row for row in rows if row["weak_observed"]]
        if weak:
            shots = ", ".join(_shot_name(call, row["shot"]) for row in weak[:8]) + (" …" if len(weak) > 8 else "")
            found.append((-len(weak), receiver, window, [receiver, call.windows[window]["name"], f"{len(weak)} von {len(rows)}", float(np.median([row["neighbour_ratio"] for row in weak])), shots]))
    if not found:
        return ""
    found.sort(key=lambda item: item[:3])
    total = -sum(item[0] for item in found)
    note = f"Zusammen {total} Einträge: Die gemessene Amplitude im Fenster liegt unter einem Zehntel des Medians der bis zu vier zählenden Nachbarn auf jeder Seite der Empfängerliste. Das ist nur ein Hinweis, die Spuren zählen weiter mit. Wer sie ausschließen will, legt vor dem Vergleich min_snr fest."
    if len(found) > WEAK_ROWS:
        note += f" Gezeigt sind die ersten {WEAK_ROWS} von {len(found)} Zeilen, die ganze Liste steht in spuren.csv."
    head = ["Empfänger", "Fenster", "schwach in Schüssen", "Verhältnis zu den Nachbarn", "Schüsse"]
    return "<h3>Auffällig schwache Messspuren</h3>" + _table(head, [item[3] for item in found[:WEAK_ROWS]], (0, 2, 3)) + _p(note, "muted")


def _view_waveforms(call: Call, result: dict[str, Any]) -> str:
    parts = ["<h2>3 · Wellenformen</h2>"]
    if not result["traces"]:
        parts.append(_p("Keine Auswertung der Wellenformen: " + "; ".join(result["data"]["reasons"]) + "."))
    else:
        parts.append("<h3>Feste Beispiele</h3>" + _examples(call, result))
    measure = result["data"]["measure"]
    for role, table in result["cells"].items():
        parts.append(f"<h3>Schüsse der Rolle {ROLE_NAMES[role]}</h3>")
        verdict = lambda cell: "zu wenige Schüsse oder keine Regel" if not cell["counts"] else f"{cell['better']} klar besser" if cell["better"] else "kein klarer Unterschied"
        rows = [[
            _class_name(call, cell["class"]), call.windows[cell["window"]]["name"], cell["shots"], cell["traces"], _percent(cell["energy_share"]),
            cell["median_A"], cell["median_B"], cell["median_difference"], f"{number(cell['quartile_low'])} bis {number(cell['quartile_high'])}",
            f"{cell['shots_A_smaller']} / {cell['shots_B_smaller']} / {cell['shots_equal']}", verdict(cell),
        ] for cell in table]
        parts.append(_table(["Offset", "Fenster", "Schüsse", "Spuren", "Energie", f"{MEASURE_NAMES[measure]}: A", "B", "B − A", "Quartile", "Schüsse A/B/gleich besser", "Ergebnis"], rows, (2, 3, 4, 5, 6, 7, 8, 9)))
        parts.append(_dots(call, table, measure))
        rows = []
        for cell in table:
            shots = [row for row in result["shots"] if (row["role"], row["class"], row["window"], row["side"]) == (role, cell["class"], cell["window"], "beide")]
            middle = lambda key: (lambda used: float(np.median(used)) if used else None)([row[key] for row in shots if row[key] is not None])
            rows.append([_class_name(call, cell["class"]), call.windows[cell["window"]]["name"]] + [
                " / ".join("–" if value is None else number(value) for value in (middle(f"A_{name}"), middle(f"B_{name}"))) for name in VALUES if name != measure
            ])
        head = ["Offset", "Fenster"] + [f"{MEASURE_NAMES[name]}" for name in VALUES if name != measure]
        parts.append(_table(head, rows, tuple(range(2, len(head)))) + _p("Jeweils A / B, Mediane über die Schüsse. Verschiebung positiv: Die Synthetik kommt später.", "muted"))
    flags = []
    for name in FLAGS:
        for side in ("A", "B"):
            hits = [row for row in result["traces"] if row["status"] == "zählt" and row[side][name]]
            if hits:
                first = ", ".join(f"Schuss {row['shot']} Empfänger {row['receiver']} ({call.windows[row['window']]['name']})" for row in hits[:3])
                flags.append([FLAG_NAMES[name], side, len(hits), first + (" …" if len(hits) > 3 else "")])
    if flags:
        parts.append("<h3>Auffällige Spuren</h3>" + _table(["Auffälligkeit", "Lauf", "Spuren", "die ersten"], flags, (2,)) + _p("Sie werden gemeldet und nicht verändert. Die ganze Liste steht in spuren.csv.", "muted"))
    parts.append(_weak_observed(call, result))
    rows = [[side, int(row["window"]), row["weight"], int(row["traces"]), row["misfit"], f"{number(100 * row['share'])} %", int(row["negative"]), run.windows_of] for side, run in result["runs"].items() for row in run.windows]
    if rows:
        parts.append("<h3>Angaben des Programms zu seinen Fenstern</h3>" + _table(["Lauf", "Fenster", "Gewicht", "Spuren", "Fehler", "Anteil an J", "negative Korrelation", "gilt"], rows, (1, 2, 3, 4, 5, 6)))
        parts.append(_p("Die Nummern sind die der Fenstertabelle des Programms, nicht die Fenster dieses Berichts. Der Anteil an J ist keine Gradientenstärke. Diese Angaben ersetzen keinen Vergleich der Wellenformen.", "muted"))
    return "".join(parts)


def _history(call: Call, result: dict[str, Any]) -> str:
    runs = result["runs"]
    stages = sorted({row["stage"] for run in runs.values() for row in run.history} | {stage for run in runs.values() for stage in run.stages})
    rows, plots = [], []
    for stage in stages:
        for side, run in runs.items():
            history = [row for row in run.history if row["stage"] == stage]
            facts = run.stages.get(stage, {})
            bounds = "–" if facts.get("at_lower") is None else f"{facts['at_lower']} / {facts['at_upper']}"
            rows.append([stage, side, facts.get("lnorm"), len(history), history[0]["j_before"] if history else None, history[-1]["j_after"] if history else None, facts.get("end", "nicht belegt"), bounds])
    if not rows:
        return _p("Für keinen Lauf ist ein Protokoll vorhanden.")
    parts = [_table(["Stufe", "Lauf", "LNORM", "Iterationen", "J am Anfang", "J am Ende", "Ende der Stufe", "Gitterpunkte an unterer / oberer Schranke"], rows, (0, 2, 3, 4, 5, 7))]
    shown = [stage for stage in stages if any(row["stage"] == stage for run in runs.values() for row in run.history)]
    for index, stage in enumerate(shown):
        curves = {}
        for side, run in runs.items():
            history = [row for row in run.history if row["stage"] == stage]
            if history and history[0]["j_before"]:
                curves[side] = np.array([history[0]["j_before"]] + [row["j_after"] for row in history]) / history[0]["j_before"]
        if not curves:
            continue
        axes = Axes((70, 50 + 190 * index, 820, 120), (0.0, float(max(values.size for values in curves.values()) - 1) or 1.0), (0.0, 1.05 * max(1.0, *(float(np.max(values)) for values in curves.values()))))
        axes.frame("Iteration", "J, Anfang = 1", f"Stufe {stage}")
        for side, values in curves.items():
            axes.line(np.arange(values.size), values, COLORS[side], 2, "5 4" if side == "B" else "")
        plots += axes.body
    if plots:
        parts.append(_figure(svg(920, 45 + 190 * len(shown), [legend(70, 18, _names(call)), *plots], "Verlauf der Zielfunktion"), "J jeder Stufe, bezogen auf ihren Anfang. Haben A und B verschiedene Fenster, Filter oder Zielfunktionen, sind die Kurven nicht vergleichbar. B ist gestrichelt."))
    objective = [[side, run.objective_stage, len(run.objective), float(sum(run.objective.values()))] for side, run in runs.items() if run.objective]
    if objective:
        parts.append(_p("Zielfunktion des Programms am verglichenen Modell (Auswertung ohne Iteration):") + _table(["Lauf", "Stufe", "Schüsse", "J"], objective, (1, 2, 3)))
    return "".join(parts)


def _models(call: Call, result: dict[str, Any]) -> str:
    model = result["model"]
    fields, dh = model["fields"], model["dh"]
    shown = [(key, label) for key, label in (("start", "Start"), ("A", f"A: {call.runs['A'].name}"), ("B", f"B: {call.runs['B'].name}"), ("true", "Wahrheit")) if key in fields]
    if not shown:
        return _p("Es gibt kein Modell zu zeigen.")
    parts: list[str] = []
    low, high = min(float(fields[key].min()) for key, _ in shown), max(float(fields[key].max()) for key, _ in shown)
    images = [field(fields[key], dh, f"Vs, {label}", low, high, "m/s") for key, label in shown]
    parts.append(_figure("".join(svg(760, height, body, "Vs-Modell") for body, height in images), "Alle Modelle in derselben Farbskala.", "maps"))
    maps = [("B − A", fields["B"] - fields["A"])] if "A" in fields and "B" in fields else []
    if "true" in fields:
        maps += [(f"Fehler {side}: {side} − Wahrheit", fields[side] - fields["true"]) for side in ("A", "B") if side in fields]
    images = []
    for index, (label, values) in enumerate(maps):
        group = [item[1] for item in maps[1:]] if index else [values]
        limit = max(float(np.max(np.abs(item))) for item in group) or 1.0
        images.append(field(values, dh, label, -limit, limit, "m/s", diverging=True))
    if maps:
        parts.append(_figure("".join(svg(760, height, body, "Unterschied der Modelle") for body, height in images), "B − A zeigt, wo sich die Läufe unterscheiden, nicht welcher recht hat." + (" Die Fehlerkarten haben dieselbe Skala." if "true" in fields else ""), "maps"))
    ny, nx = next(iter(fields.values())).shape
    xs = [place[0] for place in result["info"]["sources"]]
    body = [legend(70, 18, [(COLORS[key], label) for key, label in shown])]
    for index, share in enumerate((0.25, 0.5, 0.75)):
        place = min(xs) + share * (max(xs) - min(xs))
        column = min(max(int(round(place / dh)) - 1, 0), nx - 1)
        axes = Axes((70 + 290 * index, 55, 225, 260), (low - 0.03 * (high - low), high + 0.03 * (high - low) or 1.0), (0.0, ny * dh), down=True)
        axes.frame("Vs in m/s", "Tiefe in m" if index == 0 else "", f"x = {number((column + 1) * dh)} m", count=3)
        for key, _ in shown:
            axes.line(fields[key][:, column], np.arange(1, ny + 1) * dh, COLORS[key], 2 if key in ("A", "B") else 1.4, "5 4" if key in ("start", "true") else "")
        body += axes.body
    parts.append(_figure(svg(920, 360, body, "Tiefenprofile"), "Tiefenprofile bei einem Viertel, der Hälfte und drei Vierteln der Schussauslage. Start und Wahrheit gestrichelt."))
    if model["at_bounds"]:
        rows = [[side, item["lower"], item["at_lower"], item["below_lower"], item["upper"], item["at_upper"], item["above_upper"]] for side, item in model["at_bounds"].items()]
        parts.append(_table(["Lauf", "untere Schranke", "Gitterpunkte darauf", "darunter", "obere Schranke", "Gitterpunkte darauf", "darüber"], rows, (1, 2, 3, 4, 5, 6)))
        parts.append(_p("Werte jenseits einer Schranke stehen meist an gesperrten Gitterpunkten, zum Beispiel in der Luft über dem Gelände. Mit OPT_BOUNDS 0 setzt das Programm keinen Wert auf die Schranke, es verwirft die Änderung und behält den alten Wert. Eine 0 unter „darauf“ heißt dann nicht, dass die Schranke ohne Wirkung war.", "muted"))
    return "".join(parts)


def _html(call: Call, result: dict[str, Any]) -> str:
    parts = [
        f"<!doctype html><html lang='de'><head><meta charset='utf-8'><title>{html.escape(scrub(call.title))}</title><style>{STYLE}</style></head><body>",
        f"<h1>Laufvergleich: {html.escape(scrub(call.title))}</h1>",
        _p(f"A: {call.runs['A'].name} · B: {call.runs['B'].name}. Beide Läufe werden nur gelesen, nichts wird neu gerechnet.", "muted"),
        _view_verdict(call, result), _view_input(call, result), _view_waveforms(call, result),
        "<h2>4 · Verlauf und Modell</h2>", _history(call, result), "<h3>Modelle</h3>", _models(call, result), "</body></html>\n",
    ]
    return "".join(parts)


def _csv(rows: list[list[Any]]) -> str:
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    for row in rows:
        writer.writerow(["" if value is None else int(value) if isinstance(value, bool) else f"{value:.12g}" if isinstance(value, float) else value for value in row])
    return stream.getvalue()


def _traces_csv(call: Call, result: dict[str, Any]) -> str:
    names = [f"{side}_{name}" for side in ("A", "B") for name in VALUES + FLAGS]
    rows: list[list[Any]] = [["schuss", "feldnummer", "rolle", "empfaenger", "x_m", "offset_m", "seite", "offsetklasse_m", "fenster", "zustand", "energieanteil", *names, "schwache_messspur"]]
    for row in result["traces"]:
        offset_class = "" if row["class"] is None else f"{call.edges[row['class']]:g}-{call.edges[row['class'] + 1]:g}"
        values = [row[side][name] if side in row else None for side in ("A", "B") for name in VALUES + FLAGS]
        rows.append([row["shot"], call.labels.get(row["shot"], ""), row["role"], row["receiver"], row["x_m"], row["offset_m"], row["side"], offset_class, call.windows[row["window"]]["name"], row["status"], row["energy_share"], *values, row["weak_observed"]])
    return _csv(rows)


def _shots_csv(call: Call, result: dict[str, Any]) -> str:
    names = [f"{prefix}_{name}" for name in VALUES for prefix in ("A", "B", "difference")] + [f"{side}_{name}" for name in FLAGS for side in ("A", "B")]
    rows: list[list[Any]] = [["schuss", "feldnummer", "rolle", "offsetklasse_m", "seite", "fenster", "spuren", "energieanteil", *names]]
    for row in result["shots"]:
        rows.append([row["shot"], call.labels.get(row["shot"], ""), row["role"], f"{call.edges[row['class']]:g}-{call.edges[row['class'] + 1]:g}", row["side"], call.windows[row["window"]]["name"], row["traces"], row["energy_share"], *(row[name] for name in names)])
    return _csv(rows)


def _json(call: Call, result: dict[str, Any]) -> str:
    runs = {side: {
        "name": run.call.name, "status": run.status, "model": run.model, "last_complete_state": run.last_state, "notes": run.notes,
        "history": run.history, "stages": run.stages, "program_objective": run.objective, "program_windows": run.windows, "program_windows_of": run.windows_of,
    } for side, run in result["runs"].items()}
    table = {role: [{**cell, "class": _class_name(call, cell["class"]), "window": call.windows[cell["window"]]["name"]} for cell in rows] for role, rows in result["cells"].items()}
    model = {key: result["model"].get(key) for key in ("verdict", "reasons", "errors", "error_unit", "at_bounds")}
    content = {
        "format": 1, "title": call.title, "headline": result["headline"], "data": result["data"], "model": model, "identity": result["identity"],
        "call": {"file": call.name, "sha256": call.sha256}, "settings": call.settings, "rule": call.decision, "cells": table, "runs": runs, "differences": result["differences"], "forward_differences": result["forward_differences"], "missing_synthetics": result["info"]["missing"], "files_sha256": result["files"],
    }
    return json.dumps(_plain(content), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_results(call: Call, result: dict[str, Any]) -> None:
    contents = {"bericht.html": _html(call, result), "ergebnis.json": _json(call, result), "schuesse.csv": _shots_csv(call, result), "spuren.csv": _traces_csv(call, result)}
    assert sorted(contents) == sorted(OUTPUT_FILES)
    call.output.mkdir(parents=True, exist_ok=True)
    for name, content in contents.items():
        (call.output / name).write_text(content, encoding="utf-8", newline="\n")
