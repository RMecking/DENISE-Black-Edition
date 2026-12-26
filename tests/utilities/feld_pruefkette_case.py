"""Synthetic SH example of FELD-PRUEFKETTE-01 (docs/feld_pruefkette_01_contract.md, section 6)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tests.utilities import sh_topo_fs_case as deck
from tools.denise_tomo import eikonal

NX, NY, DH, FW, FD = 300, 120, 0.5, 20, 4
NSTATION, FIRST = 51, 101
SHOTS = tuple(range(0, NSTATION, 4))             # 13 shot stations
X0, DATUM = 12.5, 60.0
T0_MS, NOISE_MS, SEED = 20.0, 0.5, 20261226
UX, UY = 0.8, 0.6                                # direction of the line
EAST, NORTH = 300000.0, 4000000.0
CHECK_SHOTS = (4, 40)
CONTROL = {"first_station": FIRST, "period": 25, "start": 10, "length": 3}
CLASSES = [0, 25, 50, 75, 100, 130]
OPTIONS = {"control": CONTROL, "groups": {"jump_ms": 5.0}, "reciprocity": {"class_m": 25.0, "warn_ms": 2.0},
           "offset_classes_m": CLASSES, "overwrite": True}
START = {"grid": {"nx": NX, "ny": NY, "dh": DH}, "mask": "mask/soil.bin", "fw": FW, "fdorder": FD,
         "sources": "source/src.dat", "receivers": "receiver/rec.dat", "u_shift_m": X0, "y_datum_m": DATUM,
         "velocity": "model/tomo.vs", "built_from": "export/picks_ohne_kontrolle.csv"}
AIR = {"vs": 40.0, "rho": 1800.0, "qs": 1000.0}


def top_rows() -> np.ndarray:
    """First soil row (1-based) per column: the ground falls by 4 m."""
    x = (np.arange(1, NX + 1) - 0.5 * (NX + 1)) / (0.35 * NX)
    return np.rint(30.0 + 4.0 * np.sin(0.5 * np.pi * np.clip(x, -1.0, 1.0))).astype(int)


def true_velocity(depth: np.ndarray) -> np.ndarray:
    return np.where(depth < 5.0, 250.0, 500.0 + 5.0 * (depth - 5.0))


def geometry():
    """Grid positions, line coordinate, height and map coordinates of the stations."""
    u = 2.5 * np.arange(NSTATION)
    x = u + X0
    y = top_rows()[np.rint(x / DH).astype(int) - 1] * DH
    cross = 4.0 * np.sin(np.pi * u / u[-1])
    return x, y, u, DATUM - y, EAST + u * UX - cross * UY, NORTH + u * UY + cross * UX


def true_times() -> np.ndarray:
    """Travel times [shot, station] through the true model on a grid of DH / 2 (ms)."""
    h = 0.5 * DH
    top = 2 * np.repeat(top_rows(), 2)
    j = np.arange(1, 2 * NY + 1)[:, None]
    soil = j >= top[None, :]
    s = np.where(soil, 1.0 / true_velocity((j - top[None, :]) * h), 1.0)
    x, y = geometry()[:2]
    tt = eikonal.solve(s, soil, h, np.column_stack((x, y))[list(SHOTS)], skin=True)
    return np.array([tt.at(k, x, y) for k in range(len(SHOTS))]) * 1e3


def picks() -> list[dict]:
    t = true_times()
    rng = np.random.default_rng(SEED)
    noise = rng.normal(0.0, NOISE_MS, t.shape)
    mx, my = geometry()[4:]
    rows = []
    for n, s in enumerate(SHOTS):
        for r in range(NSTATION):
            if r != s:
                rows.append({"FFID": 1001 + n, "CHANNEL": r + 3, "SRC_STATION": FIRST + s, "REC_STATION": FIRST + r,
                             "OFFSET_M": f"{np.hypot(mx[r] - mx[s], my[r] - my[s]):.2f}",
                             "PICK_TIME_MS": f"{t[n, r] + T0_MS + noise[n, r]:.3f}", "UNC_MS": f"{NOISE_MS:g}"})
    return rows


def write_table(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def seal(folder: Path, **changes) -> None:
    """Write or refresh ``austausch.json`` with the checksums of the tables."""
    path = folder / "austausch.json"
    info = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "format_version": 4, "linie": {"u0_x_m": EAST, "u0_y_m": NORTH, "richtung_x": UX, "richtung_y": UY,
                                       "richtung_plus": "NE", "richtung_minus": "SW"},
        "wellenart": "SH", "zeitnullpunkt_ms": T0_MS, "pick_phase": "einsatzbeginn", "komponente": "quer",
        "einheiten": {"laenge": "m", "zeit": "ms"}, "hoehenbezug": "synthetisch", "statik": "keine",
        "ausgeschlossen": {"offset_null": len(SHOTS)}, "unc_art": "gemessen", "herkunft": {"programm": "Testfall"}}
    info.update(changes)
    info["pruefsummen"] = {n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
                           for n in ("picks.csv", "stationen.csv", "spuren.csv", "dateien.csv")}
    path.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")


def write_exchange(folder: Path, rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    x, y, u, height, mx, my = geometry()
    table = [{"ART": kind, "STATION": FIRST + k, "U_M": f"{u[k]:.2f}", "HOEHE_M": f"{height[k]:.2f}", "TIEFE_M": "",
              "X_M": f"{mx[k]:.2f}", "Y_M": f"{my[k]:.2f}"}
             for kind, ids in (("Quelle", SHOTS), ("Empfänger", range(NSTATION))) for k in ids]
    write_table(folder / "stationen.csv", table)
    write_table(folder / "spuren.csv", [{"FFID": 1001 + n, "CHANNEL": r + 3, "SRC_STATION": FIRST + s, "REC_STATION": FIRST + r,
                                         "DATEI": f"{1001 + n}.sgy", "SPUR": r + 5}
                                        for n, s in enumerate(SHOTS) for r in range(NSTATION)])
    write_table(folder / "dateien.csv", [{"DATEI": f"{1001 + n}.sgy", "SHA256": hashlib.sha256(str(1001 + n).encode()).hexdigest()}
                                         for n in range(len(SHOTS))])
    write_table(folder / "picks.csv", rows)
    seal(folder)


def write_grid_files(root: Path) -> None:
    for name in ("mask", "model", "source", "receiver", "su", "log"):
        (root / name).mkdir(parents=True, exist_ok=True)
    top = top_rows()
    deck.soil_mask(top, NY).tofile(root / "mask/soil.bin")
    x, y = geometry()[:2]
    for name, ids in (("src", SHOTS), ("src_check", CHECK_SHOTS)):
        (root / f"source/{name}.dat").write_text(f"{len(ids)}\n" + "".join(
            f"{x[k]:.4f} 0.0 {y[k]:.4f} 0.0 25.0 1.0 0.0 1\n" for k in ids), encoding="ascii")
    (root / "receiver/rec.dat").write_text("".join(f"{a:.4f} {b:.4f}\n" for a, b in zip(x, y)), encoding="ascii")
    j = np.arange(1, NY + 1)[None, :]
    soil = j >= top[:, None]
    vs = np.where(soil, true_velocity((j - top[:, None]) * DH), AIR["vs"])
    deck.write_model(root / "model/true", vs, np.full(vs.shape, AIR["rho"]), np.full(vs.shape, AIR["qs"]))


def write_json(path: Path, cfg: dict) -> Path:
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return path


def configs(root: Path) -> dict:
    """Configuration files of the whole chain, in the order of their use."""
    grid = {k: START[k] for k in ("grid", "mask", "fw", "fdorder", "sources", "receivers")}
    table = {"format": "seissorc_csv", "path": "export/picks_ohne_kontrolle.csv", "mapping": "export/zuordnung.json",
             "shot_column": "SRC_STATION", "receiver_column": "REC_STATION"}
    tomo = {**grid, "wave": "SH", "overwrite": True, "picks": table, "output_dir": "tomo",
            "model": {"velocity_in": "model/build.vs", "velocity_out": "model/tomo.vs"},
            "build": {"out_prefix": "model/build", "vmax_m_s": 800.0, "rho": {"value": AIR["rho"]}, "qs": AIR["qs"], "air": AIR,
                      "overwrite": True},
            "inversion": {"mode": "absolute", "constant_c_ms": 0.0, "cell_m": 2.5, "min_hits": 5, "sigma_ms": NOISE_MS,
                          "min_offset_m": 2.0, "smoothing": [[5.0, 2.5]], "max_passes": 6, "step_halvings": 2},
            "offset_classes_m": CLASSES}
    export = {"exchange": "exchange", "export_dir": "export", "control": CONTROL, "start_model": START,
              "check": {"sources": "source/src_check.dat"}}
    check = {**tomo, "sources": "source/src_check.dat", "output_dir": "check",
             "picks": {**table, "path": "export/picks_pruefrechnung.csv", "mapping": "export/zuordnung_pruefrechnung.json"},
             "onsets": {"rule": "first_break"},      # the rule of the picks, see section 6 of the contract
             "check": {"observed": "su/true_y.su.shot{shot}", "synthetic": "su/start_y.su.shot{shot}", "f_start_hz": 20.0,
                       "tw_plus_s": 0.06, "stf_lag_pre_s": 0.05, "stf_lag_post_s": 0.1}}
    report = {"title": "synthetisches Beispiel", "exchange": "exchange", "output_dir": "report", **OPTIONS, "start_model": START}
    return {n: write_json(root / f"{n}.json", c) for n, c in
            (("export", export), ("tomo", tomo), ("check", check), ("report", report))}


def write_check_deck(root: Path, name: str, model: str) -> str:
    deck.write_deck(root / f"{name}.inp", topo=1, NX=NX, NY=NY, DH=DH, FW=FW, FD_ORDER=FD, TIME=0.5, DT=0.00025, FPML=25.0,
                    SOURCE_FILE="source/src_check.dat", REC_FILE="receiver/rec", MFILE=model, TESTSHOTS="1, 2, 1",
                    SEIS_FILE_VY=f"su/{name}_y.su", LOG_FILE=f"log/{name}")
    deck.write_workflow(root / "wf.inp", [deck.workflow_row()])
    return f"{name}.inp"
