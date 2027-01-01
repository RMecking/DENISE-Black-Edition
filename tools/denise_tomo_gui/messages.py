"""Errors shown to the user, and English text for the messages of ``tools/denise_tomo/exchange.py``, which stay as published, in German."""

from __future__ import annotations

import re


class ProjectError(ValueError):
    """Something the user can put right; the message is shown as it is."""


class FieldError(ProjectError):
    """As ``ProjectError``, for one entry of the dialog for a new project."""

    def __init__(self, key: str, text: str):
        super().__init__(text)
        self.key = key


_POINT = {"Quelle": "source", "Empfänger": "receiver"}
# the more special pattern stands first; file names, columns and keywords of the format stay as they are
PATTERNS = (
    (r"Datei fehlt", r"the file is missing"),
    (r"Angabe (.+) steht doppelt", r"entry \1 appears twice"),
    (r"nicht lesbar: (.*)", r"cannot be read: \1"),
    (r"kein JSON-Objekt", r"not a JSON object"),
    (r"format_version muss (.+) sein, gefunden (.+)", r"format_version must be \1, found \2"),
    (r"Pflichtangabe unc_art fehlt \(picks\.csv, Zeile (.+) hat UNC_MS\)",
     r"the required entry unc_art is missing (picks.csv, line \1 has UNC_MS)"),
    (r"Pflichtangabe (.+) fehlt", r"the required entry \1 is missing"),
    (r"(.+) muss ein nicht leerer Text sein", r"\1 must be a text that is not empty"),
    (r"(.+) ist unbekannt; erlaubt: (.+)", r"\1 is unknown; allowed: \2"),
    (r"(.+) muss ein Objekt sein", r"\1 must be an object"),
    (r"(.+) fehlt oder ist keine Zahl", r"\1 is missing or not a number"),
    (r"linie: die Richtung ist kein Einheitsvektor", r"linie: the direction is not a unit vector"),
    (r"zeitnullpunkt_ms muss eine endliche Zahl sein", r"zeitnullpunkt_ms must be a finite number"),
    (r"(.+); erlaubt ist nur (.+)", r"\1; only \2 is allowed"),
    (r"(.+) muss eine Anzahl sein", r"\1 must be a count"),
    (r"Spalte (.+) steht doppelt", r"column \1 appears twice"),
    (r"Spalte (.+) fehlt", r"column \1 is missing"),
    (r"falsche Zahl von Feldern", r"wrong number of fields"),
    (r"nicht als UTF-8 lesbar", r"not readable as UTF-8"),
    (r"nicht als CSV lesbar: (.*)", r"not readable as CSV: \1"),
    (r"(.+) ist keine ganze Zahl", r"\1 is not a whole number"),
    (r"(.+) ist keine Zahl", r"\1 is not a number"),
    (r"(.+) ist nicht endlich", r"\1 is not finite"),
    (r"die Prüfsumme stimmt nicht mit austausch\.json überein", r"the checksum differs from the one in austausch.json"),
    (r"ART = (.+); erlaubt: (.+)", r"ART = \1; allowed: \2"),
    (r"FFID (.+) hat hier Quelle (.+), in Zeile (.+) Quelle (.+)", r"FFID \1 has source \2 here, in line \3 source \4"),
    (r"FFID (.+), CHANNEL (.+) trifft keine Spur in spuren\.csv", r"FFID \1, CHANNEL \2 has no trace in spuren.csv"),
    (r"FFID (.+), CHANNEL (.+) trifft mehrere Spuren \(Zeilen (.+)\) in spuren\.csv",
     r"FFID \1, CHANNEL \2 has several traces in spuren.csv (lines \3)"),
    (r"Spur (.+) von (.+) steht schon in Zeile (.+)", r"trace \1 of \2 already stands in line \3"),
    (r"Stationspaar (.+) steht schon in Zeile (.+)", r"the station pair \1 already stands in line \2"),
    (r"(Quelle|Empfänger) (.+) \(x = (.+) m, y = (.+) m\) trifft (.+) Punkte der Gitterdatei statt genau einen",
     r"{point} \2 (x = \3 m, y = \4 m) matches \5 points of the grid file instead of exactly one"),
    (r"(Quelle|Empfänger) (.+) und (.+) treffen denselben Gitterpunkt", r"{point} \2 and \3 match the same grid point"),
    (r"(Quelle|Empfänger) (.+) fehlt in stationen\.csv", r"{point} \2 is missing in stationen.csv"),
    (r"(Quelle|Empfänger) (.+) steht schon in Zeile (.+)", r"{point} \2 already stands in line \3"),
    (r"nur (.+) von (.+) Punkten der Gitterdatei sind (Quelle|Empfänger)-Stationen",
     r"only \1 of \2 points of the grid file are stations of the kind \3"),
    (r"(.+) steht schon in Zeile (.+)", r"\1 already stands in line \2"),
    (r"(.+) passt nicht zu den Koordinaten \((.+) m\)", r"\1 does not fit the coordinates (\2 m)"),
    (r"SHA256 von (.+) ist keine Prüfsumme", r"the SHA256 of \1 is not a checksum"),
    (r"(.+) steht nicht in dateien\.csv", r"\1 is not listed in dateien.csv"),
    (r"(.+) steht doppelt", r"\1 appears twice"),
    (r"SPUR zählt ab 1", r"SPUR counts from 1"),
    (r"Stationen (.+) weichen von spuren\.csv, Zeile (.+) ab", r"the stations \1 differ from spuren.csv, line \2"),
    (r"UNC_MS muss positiv sein", r"UNC_MS must be positive"),
    (r"keine brauchbaren Picks", r"no usable picks"),
)


def english(text: str) -> str:
    """The message of an ``ExchangeError``; an unknown one stays as it is."""
    head = re.match(r"([^:,]+)(?:, Zeile (\d+))?: ", text)
    if not head:
        return text
    body = text[head.end():]
    for pattern, answer in PATTERNS:
        found = re.fullmatch(pattern, body, re.DOTALL)
        if found:
            answer = answer.replace("{point}", _POINT.get(found.group(1), "") if found.groups() else "")
            line = f", line {head.group(2)}" if head.group(2) else ""
            return f"{head.group(1)}{line}: {found.expand(answer)}"
    return text
