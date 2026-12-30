from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from .call import OUTPUT_FILES, Call, CallError, load_call
from .compare import compare
from .report import write_results


def _clear(call: Call) -> bool:
    """Removes the results of an earlier call; False if a file cannot be removed, for example because it is open."""

    left = []
    for name in OUTPUT_FILES:
        try:
            (call.output / name).unlink(missing_ok=True)
        except OSError:
            left.append(name)
    if left:
        print(f"Kein Bericht: {', '.join(left)} im Ausgabeordner lässt sich nicht löschen und gehört nicht zu diesem Aufruf. "
              "Ist die Datei noch in einem anderen Programm offen?", file=sys.stderr)
    return not left


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.denise_compare",
        description="Vergleicht zwei vorhandene Läufe der exakten SH-FWI. Rechnet nichts neu und ändert keinen Laufordner.",
    )
    parser.add_argument("call", type=Path, help="Aufrufdatei (JSON)")
    arguments = parser.parse_args(argv)
    try:
        call = load_call(arguments.call)
    except CallError as error:
        print(f"Aufruf nicht verwendbar: {error}", file=sys.stderr)
        return 2
    try:
        if not _clear(call):
            return 2
        result = compare(call)
        write_results(call, result)
    except CallError as error:
        print(f"Aufruf nicht verwendbar: {error}", file=sys.stderr)
        return 2
    except Exception as error:  # a fault of the tool must not look like exit code 1, a finished report
        traceback.print_exc()
        _clear(call)
        print(f"Unerwarteter Fehler, kein Bericht: {error.__class__.__name__}: {error}", file=sys.stderr)
        return 2
    print(f"{result['headline']}. Daten: {result['data']['verdict']}. Modell: {result['model']['verdict']}.")
    for reason in result["data"]["reasons"]:
        print(f"- {reason}")
    return 1 if result["data"]["verdict"] == "nicht auswertbar" else 0
