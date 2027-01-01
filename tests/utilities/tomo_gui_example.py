"""Example data of TOMO-BEDIENUNG-01 (docs/tomo_bedienung_01_contract.md, section 6).

    python -m tests.utilities.tomo_gui_example <new folder>

writes ``linie/`` (exchange folder ``austausch``, grid folder ``gitter`` and the same survey as two CSV files in
``tabellen``, absolute mode) and
``klein/`` (call file ``klein.json`` with computed traces, relative mode).  All data are synthetic.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

from tests.utilities import feld_pruefkette_case as line
from tools.denise_case.model_io import write_grid
from tools.denise_tomo import eikonal

DT = 0.00025                                     # s, traces of the small case


def write_line(root: Path) -> tuple[Path, Path]:
    """Exchange folder and grid folder of the synthetic line."""
    exchange, grid = root / "austausch", root / "gitter"
    rows = line.picks()
    line.write_exchange(exchange, rows)
    write_tables(root / "tabellen", rows)
    line.write_grid_files(grid)
    for name in ("su", "log"):
        (grid / name).rmdir()
    for path in [*(grid / "model").glob("true.*"), grid / "source/src_check.dat"]:
        path.unlink()                            # the truth is not part of the example
    spec = {k: v for k, v in line.START.items() if k != "built_from"}
    top = line.top_rows()
    depth = (np.arange(1, line.NY + 1)[:, None] - top[None, :]) * line.DH
    write_grid(grid / "model/start.vs", np.where(depth >= 0, 260.0 + 9.0 * np.maximum(depth, 0.0), line.AIR["vs"]).astype(np.float32))
    spec.update(velocity="model/start.vs", air=line.AIR)
    line.write_json(grid / "gitter.json", spec)
    return exchange, grid


def write_tables(root: Path, rows: list[dict] | None = None) -> tuple[Path, Path]:
    """The same survey as two CSV files with the columns of SeisSorc."""
    root.mkdir(parents=True, exist_ok=True)
    rows = line.picks() if rows is None else rows
    _, _, _, height, mx, my = line.geometry()
    line.write_table(root / "first_breaks.csv", [
        {"FFID": r["FFID"], "CHANNEL": r["CHANNEL"], "SRC_ID": "", "REC_ID": "", "SOFFSET": "", "PICK_TIME_MS": r["PICK_TIME_MS"],
         "ORIGIN": "manual", "CONFIDENCE": "", "UNCERTAINTY_MS": r["UNC_MS"]} for r in rows])
    table = []
    for n, s in enumerate(line.SHOTS):
        for r in range(line.NSTATION):
            table.append({"trace_index": len(table), "ffid": 1001 + n, "channel": r + 3, "src_station": float(line.FIRST + s),
                          "rec_station": float(line.FIRST + r), "src_x": f"{mx[s]:.2f}", "src_y": f"{my[s]:.2f}",
                          "src_elev": f"{height[s]:.2f}", "src_depth": "", "rec_x": f"{mx[r]:.2f}", "rec_y": f"{my[r]:.2f}",
                          "rec_elev": f"{height[r]:.2f}"})
    line.write_table(root / "trace_geometry.csv", table)
    return root / "first_breaks.csv", root / "trace_geometry.csv"


def write_su(path: Path, data: np.ndarray, dt: float, shot: int) -> None:
    """Little-endian SU file, one row of ``data`` per receiver."""
    with open(path, "wb") as stream:
        for n, trace in enumerate(data, start=1):
            header = bytearray(240)
            struct.pack_into("<7i", header, 0, n, n, shot, n, shot, n, n)
            struct.pack_into("<h", header, 28, 1)
            struct.pack_into("<2H", header, 114, trace.size, int(round(dt * 1e6)))
            stream.write(bytes(header) + trace.astype("<f4").tobytes())


def wavelet(t: np.ndarray, onset: np.ndarray) -> np.ndarray:
    """Short pulse that starts at ``onset``."""
    u = t - onset
    return np.where(u > 0, np.sin(2 * np.pi * 80.0 * u) * np.exp(-u / 0.006), 0.0)


def write_small(root: Path) -> Path:
    """Flat 60 x 24 case: picks of a slow cover, a gradient start model, and traces with its travel times."""
    root.mkdir(parents=True, exist_ok=True)
    dh, nx, ny = 0.5, 60, 24
    soil = np.repeat((np.arange(ny) >= 1)[:, None], nx, axis=1)
    write_grid(root / "maske.bin", soil.astype(np.float32))
    xs, xr = np.array([5.0, 15.0, 25.0]), np.arange(2.0, 29.5, 1.0)
    (root / "quellen.dat").write_text("3\n" + "".join(f"{x} 0.0 1.0 0.0 25.0 1.0 0.0 1\n" for x in xs), encoding="ascii")
    (root / "empfaenger.dat").write_text("".join(f"{x} 1.0\n" for x in xr), encoding="ascii")
    v = np.where(soil, 180.0 + 10.0 * (np.arange(ny)[:, None] - 1) * dh, 40.0)
    write_grid(root / "start.vs", v.astype(np.float32))
    travel = eikonal.solve(np.where(soil, 1 / v, 1.0), soil, dh, [(x, 1.0) for x in xs], backend="numpy")
    t = (np.arange(1600) + 1) * DT
    for k, x in enumerate(xs):
        r = np.abs(xr - x)
        picks = np.minimum(r / 150.0, r / 300.0 + 0.020) + 0.002
        (root / f"pick{k + 1}.dat").write_text("".join(f"{p:.7f}\n" for p in picks), encoding="ascii")
        write_su(root / f"spuren_y.su.shot{k + 1}", wavelet(t[None, :], travel.at(k, xr, np.ones(xr.size))[:, None] + 0.005), DT, k + 1)
    cfg = {"grid": {"nx": nx, "ny": ny, "dh": dh}, "wave": "SH", "mask": "maske.bin", "sources": "quellen.dat",
           "receivers": "empfaenger.dat", "picks": {"format": "denise", "prefix": "pick"},
           "model": {"velocity_in": "start.vs", "velocity_out": "tomo.vs"}, "output_dir": "tomo",
           "onsets": {"synthetic": "spuren_y.su.shot{shot}"}, "offset_classes_m": [0.55, 5, 30],
           "inversion": {"mode": "relative", "cell_m": 1.0, "smoothing": [[10.0, 5.0]], "min_hits": 3, "max_passes": 2}}
    path = root / "klein.json"
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return path


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    root = Path(argv[0])
    if root.exists():
        print(f"{root} already exists", file=sys.stderr)
        return 2
    write_line(root / "linie")
    write_small(root / "klein")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
