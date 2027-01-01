"""TOMO-BEDIENUNG-01: checks B1 to B14 of docs/tomo_bedienung_01_contract.md, section 7 (B9 and B10 are run outside),
and G1 to G6 of section 10 (G5 is run outside).

The run management and the figure data are tested without a display.  The tests of the drawn figures and of the
window need matplotlib and PySide6 and are skipped without them.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tests.utilities import feld_pruefkette_case as line
from tests.utilities import tomo_gui_example as example
from tools.denise_case.model_io import read_grid, write_grid
from tools.denise_tomo import core, eikonal
from tools.denise_tomo.core import REASONS, fd_onsets, sha256
from tools.denise_tomo.exchange import RECEIVER, SOURCE, Exchange, read_exchange
from tools.denise_tomo.mask import check_mask, read_mask, surface_rows
from tools.denise_tomo_gui import data, settings
from tools.denise_tomo_gui.grid import AIR, Wish, nice_below, plan
from tools.denise_tomo_gui.messages import FieldError
from tools.denise_tomo_gui.project import (ABORTED, DONE, FAILED, INTERRUPTED, PREPARED, RUNNING, Project, ProjectError, checksums,
                                           odd_velocity, read_json, write_json)
from tools.denise_tomo_gui.tables import read_tables

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module", autouse=True)
def kernel(tmp_path_factory):
    """The C kernel where a compiler exists; the calculations in child processes find it through the environment."""
    if not (os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")):
        yield
        return
    old = os.environ.get("DENISE_TOMO_KERNEL")
    os.environ["DENISE_TOMO_KERNEL"] = str(tmp_path_factory.mktemp("kernel") / ("_eikonal.dll" if os.name == "nt" else "_eikonal.so"))
    eikonal._LIB = None
    eikonal.build_kernel()
    yield
    eikonal._LIB = None
    if old is None:
        del os.environ["DENISE_TOMO_KERNEL"]
    else:
        os.environ["DENISE_TOMO_KERNEL"] = old


@pytest.fixture(scope="module")
def small(tmp_path_factory) -> Path:
    """Call file of the small case; one computed trace is empty and has no onset."""
    path = example.write_small(tmp_path_factory.mktemp("klein"))
    su = path.parent / "spuren_y.su.shot2"
    raw, size = bytearray(su.read_bytes()), 240 + 4 * 1600
    raw[4 * size + 240:5 * size] = bytes(4 * 1600)
    su.write_bytes(bytes(raw))
    return path


@pytest.fixture(scope="module")
def prepared(small, tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("vorbereitet") / "projekt"
    Project.from_call(folder, small).close()
    return folder


@pytest.fixture(scope="module")
def finished(prepared, tmp_path_factory) -> Path:
    """Project with two finished runs that differ in one setting."""
    folder = tmp_path_factory.mktemp("fertig") / "projekt"
    shutil.copytree(prepared, folder)
    p = Project(folder)
    first = p.run(1)
    second = p.copy_run(first, "weniger Strahlen")
    cfg = copy.deepcopy(second.cfg)
    cfg["inversion"]["min_hits"] = 6
    second.update(cfg)
    for n in (1, 2):
        p.start(p.run(n))
        p.wait()
        assert p.run(n).state == DONE, p.run(n).info
    p.close()
    return folder


@pytest.fixture
def open_copy(tmp_path):
    """Open a copy of a project folder; closed at the end."""
    opened = []

    def opener(folder: Path, name: str = "projekt") -> Project:
        shutil.copytree(folder, tmp_path / name)
        opened.append(Project(tmp_path / name))
        return opened[-1]

    yield opener
    for p in opened:
        p.close()


@pytest.fixture(scope="module")
def exchange(tmp_path_factory) -> Path:
    """Exchange folder and grid folder of the line. Formula times replace its travel times, which take minutes without a
    C compiler; the checks of the folder do not depend on the times."""
    def times():
        x = line.geometry()[0]
        r = np.abs(x[None, :] - x[list(line.SHOTS)][:, None])
        return np.minimum(r / 250.0, r / 500.0 + 0.018) * 1e3

    root = tmp_path_factory.mktemp("linie")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(line, "true_times", times)
        example.write_line(root)
    return root


def changed(cfg: dict, key: str, value) -> dict:
    out = copy.deepcopy(cfg)
    settings.put(out, key, value)
    return out


# --- B1 to B4: runs -------------------------------------------------------


def test_b1_same_files_as_the_command_line(prepared, tmp_path, open_copy):
    p = open_copy(prepared, "fenster")
    shutil.copytree(prepared, tmp_path / "zeile")
    p.start(p.run(1))
    p.wait()
    run = p.run(1)
    assert run.state == DONE, run.info
    other = tmp_path / "zeile/laeufe" / run.folder.name
    for command in ("select", "invert"):
        subprocess.run([sys.executable, "-m", "tools.denise_tomo", command, str(other / "aufruf.json")], cwd=ROOT, check=True,
                       capture_output=True)
    ours = checksums(run.results, run.folder)
    assert ours == checksums(other / "ergebnis", other) == run.info["ergebnisse"]
    assert {Path(n).name for n in ours} >= {"auswahl.csv", "auswahl.json", "modell.vs", "report.json", "residuals.csv", "supported.bin"}


def test_b2_copy_with_one_change(finished, open_copy):
    p = open_copy(finished)
    old = p.run(1)
    before = checksums(old.folder, p.folder)
    new = p.copy_run(old, "Kopie")
    new.update(changed(new.cfg, "inversion.damping_ratio", 0.3))
    found = settings.differences(read_json(old.folder / "aufruf.json"), read_json(new.folder / "aufruf.json"))
    assert found == [("inversion.damping_ratio", 0.1, 0.3)]
    assert checksums(old.folder, p.folder) == before
    assert new.state == PREPARED and new.info["ausgangslauf"] == old.folder.name
    with pytest.raises(ProjectError, match="is not changed any more"):
        p.run(1).update(new.cfg)
    assert checksums(old.folder, p.folder) == before


def test_b3_nothing_is_overwritten(finished, tmp_path, open_copy, small):
    p = open_copy(finished)
    before = checksums(p.folder / "laeufe", p.folder)
    with pytest.raises(ProjectError, match="only once"):
        p.start(p.run(1))
    assert checksums(p.folder / "laeufe", p.folder) == before
    run = p.copy_run(p.run(1), "fremde Datei")
    run.results.mkdir()
    (run.results / "report.json").write_text("{}", encoding="utf-8")
    before = checksums(run.folder, p.folder)
    with pytest.raises(ProjectError, match="already holds files"):
        p.start(run)
    assert checksums(run.folder, p.folder) == before and p.job is None
    full = tmp_path / "voll"
    full.mkdir()
    (full / "a.txt").write_text("a", encoding="ascii")
    with pytest.raises(ProjectError, match="is not empty"):
        Project.from_call(full, small)
    assert [f.name for f in full.iterdir()] == ["a.txt"]


HANG = {"erste Laufzeiten": "core.eikonal.solve = hang", "im Durchgang": "core.sensitivity = hang",
        "beim Schreiben": "core.write_grid = after(core.write_grid)"}


def hang_in_child(folder: Path, monkeypatch, where: str) -> Path:
    """Let the calculation stand still at a place: Python imports ``sitecustomize`` at the start of every process."""
    mark = folder / "angekommen"
    (folder / "sitecustomize.py").write_text(f"""
import sys
if "tools.denise_tomo_gui.worker" in " ".join(sys.orig_argv) and "invert" in sys.orig_argv:
    import time
    from pathlib import Path
    from tools.denise_tomo import core
    def hang(*a, **k):
        Path({str(mark)!r}).write_text("x")
        time.sleep(120)
    def after(f):
        def g(*a, **k):
            f(*a, **k)
            hang()
        return g
    {HANG[where]}
""", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(folder))
    return mark


def wait_until(condition, seconds: float = 90.0) -> float:
    start = time.monotonic()
    while not condition():
        assert time.monotonic() - start < seconds, "timeout"
        time.sleep(0.02)
    return time.monotonic() - start


def refused(p: Project, run, target: Path) -> None:
    for action in (lambda: p.export_start_model(run, target), lambda: p.compare(p.run(1), run), lambda: p.compare(run, p.run(1)),
                   lambda: data.load_result(p, data.load_grid(p), run)):
        with pytest.raises(ProjectError, match="no valid result"):
            action()
    assert not target.exists()


@pytest.mark.parametrize("where", HANG)
def test_b4_abort(finished, tmp_path, open_copy, monkeypatch, where):
    mark = hang_in_child(tmp_path, monkeypatch, where)
    p = open_copy(finished)
    run = p.copy_run(p.run(1), "Abbruch")
    p.start(run)
    wait_until(lambda: p.poll()[0] or mark.exists())
    process = p.job.process
    start = time.monotonic()
    p.abort()
    assert process.poll() is not None and time.monotonic() - start <= 5.0
    run = p.run(3)
    assert run.state == ABORTED
    assert (where == "beim Schreiben") == (run.results / "modell.vs").exists()
    refused(p, run, tmp_path / "aus")


def alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True).stdout
        return f'"{pid}"'.encode() in out
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_b4_death_of_the_window(finished, tmp_path, monkeypatch):
    mark = hang_in_child(tmp_path, monkeypatch, "im Durchgang")
    folder = tmp_path / "projekt"
    shutil.copytree(finished, folder)
    code = ("import sys, time\nfrom tools.denise_tomo_gui.project import Project\np = Project(sys.argv[1])\n"
            "p.start(p.copy_run(p.run(1), 'Tod'))\nshown = None\nwhile True:\n    p.poll()\n"
            "    if p.job and p.job.process.pid != shown:\n        shown = p.job.process.pid\n        print(shown, flush=True)\n"
            "    time.sleep(0.02)\n")
    window = subprocess.Popen([sys.executable, "-c", code, str(folder)], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        wait_until(mark.exists)
        with pytest.raises(ProjectError, match="another window"):
            Project(folder)
    finally:
        window.kill()
    pid = int(window.communicate()[0].split()[-1])
    assert wait_until(lambda: not alive(pid), 20.0) <= 5.0
    assert read_json(folder / "laeufe/003_tod/lauf.json")["zustand"] == RUNNING
    p = Project(folder)
    try:
        assert p.run(3).state == INTERRUPTED and p.run(1).state == DONE
        refused(p, p.run(3), tmp_path / "aus")
    finally:
        p.close()


def test_failed_run_keeps_the_message(finished, tmp_path, open_copy):
    p = open_copy(finished)
    run = p.copy_run(p.run(1), "keine Picks")
    run.update(changed(run.cfg, "inversion.min_offset_m", 500.0))
    p.start(run)
    p.wait()
    run = p.run(3)
    assert run.state == FAILED and "Traceback" not in run.info["meldung"] and run.info["meldung"]
    refused(p, run, tmp_path / "aus")


def test_changed_files_are_noticed(finished, tmp_path, open_copy):
    p = open_copy(finished)
    with open(p.run(2).results / "modell.vs", "r+b") as stream:
        stream.write(b"\0\0\0\0")
    with pytest.raises(ProjectError, match="changed after the calculation"):
        p.export_start_model(p.run(2), tmp_path / "aus")
    run = p.copy_run(p.run(1), "neu")
    with open(p.folder / "eingaben/picks/pick2.dat", "ab") as stream:
        stream.write(b" ")
    with pytest.raises(ProjectError, match="pick2.dat was changed after the project"):
        p.start(run)
    assert p.run(3).state == PREPARED


def test_export_of_the_start_model(finished, tmp_path, open_copy):
    p = open_copy(finished)
    run, target = p.run(1), tmp_path / "aus"
    files = p.export_start_model(run, target)
    assert [f.name for f in files] == ["start_model.vs", "coverage.bin", "start_model.json"]
    assert sha256(files[0]) == sha256(run.results / "modell.vs") and sha256(files[1]) == sha256(run.results / "supported.bin")
    before = checksums(target, tmp_path)
    with pytest.raises(ProjectError, match="already exists in this folder"):
        p.export_start_model(p.run(2), target)
    assert checksums(target, tmp_path) == before


def test_a_moved_project_gives_the_same_result(finished, tmp_path, open_copy):
    p = open_copy(finished, "woanders")
    run = p.copy_run(p.run(1), "noch einmal")
    p.start(run)
    p.wait()
    assert p.run(3).info["ergebnisse"] == p.run(1).info["ergebnisse"]


# --- B5: exchange folder --------------------------------------------------


def _table(folder: Path, name: str, change) -> None:
    lines = (folder / name).read_text(encoding="utf-8").splitlines()
    change(lines)
    (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    line.seal(folder)


def _far(lines: list[str]) -> None:
    part = lines[1].split(",")
    part[2] = f"{float(part[2]) + 1.0:.2f}"      # two nodes beside its grid point
    lines[1] = ",".join(part)


FAULTS = {
    "Prüfsumme": (lambda f: (f / "picks.csv").write_bytes((f / "picks.csv").read_bytes() + b"\n"), "picks.csv"),
    "fehlende Tabelle": (lambda f: (f / "spuren.csv").unlink(), "spuren.csv"),
    "Einheit": (lambda f: line.seal(f, einheiten={"laenge": "ft", "zeit": "ms"}), "austausch.json"),
    "Version": (lambda f: line.seal(f, format_version=3), "austausch.json"),
    "Paar doppelt": (lambda f: _table(f, "picks.csv", lambda rows: rows.append(rows[1])), "picks.csv"),
    "Station neben dem Gitter": (lambda f: _table(f, "stationen.csv", _far), "stationen.csv"),
}


@pytest.mark.parametrize("name", FAULTS)
def test_b5_fault_of_the_exchange_folder(exchange, tmp_path, name):
    fault, file = FAULTS[name]
    shutil.copytree(exchange / "austausch", tmp_path / "austausch")
    fault(tmp_path / "austausch")
    with pytest.raises((ValueError, OSError)) as caught:
        Project.from_exchange(tmp_path / "projekt", tmp_path / "austausch", exchange / "gitter")
    assert file in str(caught.value)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["austausch"]


def test_entrance_by_exchange_folder(exchange, tmp_path):
    p = Project.from_exchange(tmp_path / "projekt", exchange / "austausch", exchange / "gitter")
    try:
        run = p.run(1)
        assert run.state == PREPARED and run.problems() == []
        assert p.counts() == (13, 51) and run.cfg["inversion"]["mode"] == "absolute"
        inp = core.load_inputs(run.cfg, run.folder)
        rows = list(csv.DictReader((exchange / "austausch/picks.csv").read_text(encoding="utf-8").splitlines()))
        names = p.info["stationen"]
        t = {(names["quellen"][str(s + 1)], names["empfaenger"][str(r + 1)]): inp.picks[s, r] for s, r in
             zip(*np.nonzero(np.isfinite(inp.picks)))}
        assert len(t) == len(rows) == 650
        for r in rows:
            assert t[int(r["SRC_STATION"]), int(r["REC_STATION"])] == pytest.approx(
                (float(r["PICK_TIME_MS"]) - line.T0_MS) / 1e3, abs=1e-9)
    finally:
        p.close()


# --- G1 to G6: grid from the stations, CSV files --------------------------


def points_of(folder: Path, spec: dict) -> dict:
    src = np.array([[s.x_m, s.y_m] for s in core.read_sources(folder / spec["sources"])])
    return {"sources": src, "receivers": np.array([[r.x_m, r.y_m] for r in core.read_receivers(folder / spec["receivers"])])}


def test_g1_grid_from_the_stations_against_the_prepared_one(exchange):
    """Terrain and points relative to the datum; the prepared grid was made from the known terrain, not from the stations."""
    lay = plan(read_exchange(exchange / "austausch"), Wish())
    assert lay.dh == line.DH
    spec = read_json(exchange / "gitter/gitter.json")
    old = points_of(exchange / "gitter", spec)
    for kind, name in ((SOURCE, "sources"), (RECEIVER, "receivers")):
        mine = lay.points[kind][1]
        assert np.allclose(mine[:, 0] - lay.u_shift, old[name][:, 0] - spec["u_shift_m"], atol=1e-9, rtol=0)
        assert np.allclose(lay.datum - mine[:, 1], spec["y_datum_m"] - old[name][:, 1], atol=1e-9, rtol=0)
    top = spec["y_datum_m"] - (surface_rows(read_mask(exchange / "gitter" / spec["mask"], line.NX, line.NY)) + 1) * line.DH
    shift = int(round((spec["u_shift_m"] - lay.u_shift) / line.DH))
    off = np.abs((lay.datum - lay.rows * line.DH) - top[shift:shift + lay.nx]) / line.DH
    assert off.max() <= 1 + 1e-9 and (off > 0.5).sum() < 20


def files_of(folder: Path) -> dict:
    return {f.name: sha256(f) for f in folder.iterdir() if f.name != "gitter.json"}


def test_g2_csv_files_and_exchange_folder_give_the_same_project(exchange, tmp_path):
    a = Project.from_exchange(tmp_path / "a", exchange / "austausch")
    b = Project.from_tables(tmp_path / "b", *(exchange / "tabellen" / n for n in ("first_breaks.csv", "trace_geometry.csv")),
                            "SH", "einsatzbeginn", line.T0_MS)
    try:
        for p in (a, b):
            assert p.run(1).problems() == [] and p.run(1).cfg["inversion"]["mode"] == "absolute"
            p.verify_inputs()
        assert files_of(a.folder / "eingaben/gitter") == files_of(b.folder / "eingaben/gitter") != {}
        assert (a.folder / "eingaben/picks/picks.csv").read_bytes() == (b.folder / "eingaben/picks/picks.csv").read_bytes()
        assert a.info["stationen"] == b.info["stationen"] and a.info["startmodelle"] == b.info["startmodelle"]
        one, two = (core.load_inputs(p.run(1).cfg, p.run(1).folder) for p in (a, b))
        assert np.array_equal(one.picks, two.picks, equal_nan=True) and np.isfinite(one.picks).sum() == 650
    finally:
        a.close()
        b.close()
    ex = read_exchange(exchange / "austausch")
    ours = read_tables(exchange / "tabellen/first_breaks.csv", exchange / "tabellen/trace_geometry.csv", "SH", "einsatzbeginn", 20.0)
    assert ours.stations.keys() == ex.stations.keys()
    assert all(abs(s["u"] - ex.stations[k]["u"]) <= 0.05 for k, s in ours.stations.items())


def test_g2_forms_of_the_csv_files(exchange, tmp_path):
    """Semicolon, decimal comma, other order of the columns, other letters, no station numbers: the same picks and places."""
    files = []
    for name in ("first_breaks.csv", "trace_geometry.csv"):
        rows = list(csv.reader((exchange / "tabellen" / name).read_text(encoding="utf-8").splitlines()))
        keep = [k for k in reversed(range(len(rows[0]))) if "station" not in rows[0][k]]
        rows[0] = [c.swapcase() for c in rows[0]]
        files.append(tmp_path / name)
        text = "\r\n".join(";".join(r[k].replace(".", ",") for k in keep) for r in rows) + "\r\n\r\n"
        files[-1].write_bytes(("\ufeff" + text).encode("utf-8"))
    a = read_tables(exchange / "tabellen/first_breaks.csv", exchange / "tabellen/trace_geometry.csv", "SH", "einsatzbeginn", 20.0)
    b = read_tables(*files, "SH", "einsatzbeginn", 20.0)
    one, two = ([[p[k] for k in ("ffid", "channel", "time", "unc")] for p in ex.picks] for ex in (a, b))
    assert one == two
    assert sorted(n for k, n in b.stations if k == RECEIVER) == list(range(1, 52)) and not b.info["nummeriert"]
    assert np.array_equal(plan(a, Wish()).points[SOURCE][1], plan(b, Wish()).points[SOURCE][1])
    p = Project.from_tables(tmp_path / "p", *files, "SH", "einsatzbeginn", 20.0)
    assert p.info["stationen"] is None
    p.close()


def edit_csv(path: Path, row: int, changes: dict) -> None:
    """``row`` counts from 1, the header line included; a value may be a function of the old one."""
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    for name, value in changes.items():
        k = rows[0].index(name)
        rows[row - 1][k] = value(rows[row - 1][k]) if callable(value) else value
    path.write_text("\n".join(",".join(r) for r in rows) + "\n", encoding="utf-8", newline="\n")


def drop(path: Path, name: str) -> None:
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    k = rows[0].index(name)
    path.write_text("\n".join(",".join(r[:k] + r[k + 1:]) for r in rows) + "\n", encoding="utf-8", newline="\n")


def add_line(path: Path, text) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([*lines, text(lines)]) + "\n", encoding="utf-8", newline="\n")


def all_rows(path: Path, name: str, change) -> None:
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    for r in rows:
        r[name] = change(r)
    line.write_table(path, rows)


def second_shot(f: Path) -> None:
    """FFID 1002 stands at the place of FFID 1001."""
    rows = list(csv.DictReader((f / "g.csv").read_text(encoding="utf-8").splitlines()))
    first = rows[0]
    for r in rows:
        if r["ffid"] == "1002":
            r.update({k: first[k] for k in ("src_station", "src_x", "src_y", "src_elev")})
    line.write_table(f / "g.csv", rows)


# fault in the files p.csv and g.csv, entry of the dialog, parts of the message
CSV_FAULTS = {
    "column of the picks": (lambda f: drop(f / "p.csv", "PICK_TIME_MS"), "picks", ("PICK_TIME_MS", "missing")),
    "column of the geometry": (lambda f: drop(f / "g.csv", "rec_elev"), "geometry", ("REC_ELEV", "missing")),
    "column twice": (lambda f: all_rows(f / "p.csv", "ffid", lambda r: r["FFID"]), "picks", ("FFID appears twice",)),
    "no number": (lambda f: edit_csv(f / "p.csv", 5, {"PICK_TIME_MS": "abc"}), "picks", ("line 5", "'abc'")),
    "no finite number": (lambda f: edit_csv(f / "p.csv", 5, {"PICK_TIME_MS": "nan"}), "picks", ("line 5", "not a number")),
    "no whole number": (lambda f: edit_csv(f / "p.csv", 5, {"FFID": "1001.5"}), "picks", ("line 5", "whole number")),
    "fields": (lambda f: add_line(f / "p.csv", lambda rows: "1001,3"), "picks", ("line 652", "fields")),
    "uncertainty": (lambda f: edit_csv(f / "p.csv", 5, {"UNCERTAINTY_MS": "0"}), "picks", ("line 5", "above 0")),
    "pick without a trace": (lambda f: edit_csv(f / "p.csv", 5, {"CHANNEL": "900"}), "picks", ("line 5", "no trace")),
    "two traces": (lambda f: add_line(f / "g.csv", lambda rows: rows[3]), "picks", ("several traces", "lines 4, 665")),
    "second pick of a trace": (lambda f: add_line(f / "p.csv", lambda rows: rows[3]), "picks", ("line 652", "line 4")),
    "second pick of a pair": (second_shot, "picks", ("same source and receiver",)),
    "no coordinate": (lambda f: edit_csv(f / "g.csv", 5, {"rec_x": ""}), "geometry", ("line 5", "REC_X is empty")),
    "station at two places": (lambda f: edit_csv(f / "g.csv", 5, {"rec_x": lambda x: f"{float(x) + 1:.2f}"}), "geometry",
                              ("receiver station 104", "another position")),
    "two sources": (lambda f: edit_csv(f / "g.csv", 5, {"src_station": "999.0"}), "geometry", ("FFID 1001", "another source")),
    "depth": (lambda f: all_rows(f / "g.csv", "src_depth", lambda r: "-1"), "geometry", ("SRC_DEPTH",)),
    "one place": (lambda f: [all_rows(f / "g.csv", c, lambda r: "1") for c in
                             ("src_x", "src_y", "src_elev", "rec_x", "rec_y", "rec_elev")], "geometry", ("one place",)),
    "no picks": (lambda f: (f / "p.csv").write_text("FFID,CHANNEL,PICK_TIME_MS\n", encoding="utf-8"), "picks", ("no picks",)),
    "empty file": (lambda f: (f / "g.csv").write_text("", encoding="utf-8"), "geometry", ("FFID", "missing")),
}


@pytest.mark.parametrize("name", CSV_FAULTS)
def test_g3_fault_of_the_csv_files(exchange, tmp_path, name):
    fault, field, parts = CSV_FAULTS[name]
    shutil.copyfile(exchange / "tabellen/first_breaks.csv", tmp_path / "p.csv")
    shutil.copyfile(exchange / "tabellen/trace_geometry.csv", tmp_path / "g.csv")
    fault(tmp_path)
    with pytest.raises(FieldError) as caught:
        Project.from_tables(tmp_path / "neu", tmp_path / "p.csv", tmp_path / "g.csv", "SH", "einsatzbeginn", 20.0)
    assert caught.value.key == field and all(p in str(caught.value) for p in parts), str(caught.value)
    assert ("p.csv" if field == "picks" else "g.csv") in str(caught.value)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["g.csv", "p.csv"]


@pytest.mark.parametrize("field, values", [("wave", (None, "einsatzbeginn", 20.0)), ("phase", ("SH", None, 20.0)),
                                           ("t0", ("SH", "einsatzbeginn", float("nan"))), ("picks", ("SH", "einsatzbeginn", 1e6))])
def test_g3_what_the_user_must_state(exchange, field, values):
    with pytest.raises(FieldError) as caught:
        read_tables(exchange / "tabellen/first_breaks.csv", exchange / "tabellen/trace_geometry.csv", *values)
    assert caught.value.key == field


def test_traces_without_a_pick_are_not_looked_at(exchange, tmp_path):
    """An auxiliary channel at 0/0 without a pick does not bend the line; its missing height is no fault."""
    shutil.copyfile(exchange / "tabellen/trace_geometry.csv", tmp_path / "g.csv")
    names = (tmp_path / "g.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    values = {"ffid": "1001", "channel": "1", "src_x": "0", "src_y": "0", "rec_x": "0", "rec_y": "0"}
    add_line(tmp_path / "g.csv", lambda rows: ",".join(values.get(n, "") for n in names))
    a, b = (read_tables(exchange / "tabellen/first_breaks.csv", g, "SH", "einsatzbeginn", 25.0)
            for g in (exchange / "tabellen/trace_geometry.csv", tmp_path / "g.csv"))
    assert a.stations == b.stations
    early = sum(float(r["PICK_TIME_MS"]) <= 25.0
                for r in csv.DictReader((exchange / "tabellen/first_breaks.csv").read_text(encoding="utf-8").splitlines()))
    assert a.n_before_t0 == early and len(a.picks) == 650 - early


def survey(u, height, sources=None, side=None, depth=0.0) -> Exchange:
    """Stations at ``u``; every second one is a source unless ``sources`` is given; every source is picked at every receiver."""
    u, height = np.asarray(u, float), np.asarray(height, float)
    side = np.zeros(u.size) if side is None else np.asarray(side, float)
    sources = range(0, u.size, 2) if sources is None else sources

    def place(k, d):
        return {"u": u[k], "height": height[k], "depth": d, "x": u[k], "y": side[k], "cross": side[k], "line": 2}

    stations = {**{(SOURCE, k): place(k, depth) for k in sources}, **{(RECEIVER, k): place(k, 0.0) for k in range(u.size)}}
    picks = [{"src": s, "rec": r, "offset": float(np.hypot(u[r] - u[s], side[r] - side[s])), "time": 1.0} for s in sources
             for r in range(u.size) if r != s]
    return Exchange({"linie": {"u0_x_m": 0.0, "u0_y_m": 0.0, "richtung_x": 1.0, "richtung_y": 0.0}}, {}, picks, stations, len(picks), 0, 0)


FLAT = survey(np.arange(41.0), np.zeros(41))


@pytest.mark.parametrize("wish, field, text", [
    (Wish(dh=0.0), "dh", "above 0"), (Wish(dh=1.0), "dh", "smaller than that"), (Wish(dh=0.005), "dh", "million"),
    (Wish(depth=3.0), "depth", "at least 6.4"), (Wish(edge=1.0), "edge", "at least 4.4"), (Wish(fw=0), "fw", "1 to 500"),
    (Wish(fdorder=5), "fdorder", "12")])
def test_g3_wrong_grid_entries(wish, field, text):
    with pytest.raises(FieldError) as caught:
        plan(FLAT, wish)
    assert caught.value.key == field and text in str(caught.value)


def test_g3_a_crooked_line_is_refused():
    u = np.arange(0.0, 200.0, 2.0)
    bent = np.maximum(u - 100.0, 0.0)            # 45 degrees at half way, as seen along the first part
    with pytest.raises(ProjectError, match="does not fit on a straight line"):
        plan(survey(u, np.zeros(u.size), side=bent), Wish())
    assert plan(survey(u, np.zeros(u.size), side=np.where(np.arange(u.size) % 2, 0.0, 1.0)), Wish(dh=0.5)).beside > 0   # shots beside it


def test_g3_source_in_the_absorbing_frame():
    with pytest.raises(FieldError) as caught:
        plan(survey(np.arange(41.0), np.zeros(41), depth=12.0), Wish(depth=12.0))
    assert caught.value.key == "depth"
    lay = plan(survey(np.arange(41.0), np.zeros(41), depth=1.5), Wish(dh=0.5, depth=20.0))
    assert np.allclose(lay.points[SOURCE][1][:, 1] - lay.points[RECEIVER][1][0, 1], 1.5)


@pytest.mark.parametrize("order", [2, 4, 6, 8, 10, 12])
def test_g4_rough_terrain(order):
    """Single posts, narrow gaps, steps and noise: every grid passes all rules, or there is none."""
    rng = np.random.default_rng(20270101 + order)
    made = refused_ = changed_ = 0
    for n in range(40):
        u = np.arange(0.0, 60.0, 1.0)
        z = {0: rng.normal(0, 0.3, 60), 1: np.cumsum(rng.normal(0, 0.4, 60)), 2: np.where(rng.random(60) < 0.1, 1.0, 0.0),
             3: np.repeat(rng.normal(0, 2, 12), 5)}[n % 4]
        try:
            lay = plan(survey(u, z), Wish(dh=float(rng.choice([0.1, 0.2, 0.5])), fw=10, fdorder=order))
        except ProjectError as error:
            refused_ += 1
            assert "rule of denise" not in str(error)
            continue
        made += 1
        changed_ += lay.changed > 0
        points = [(k, *p) for k in lay.points for p in lay.points[k][1]]
        assert check_mask(lay.soil, points=points, dh=lay.dh, fw=10, fdorder=order) == []
        assert lay.rows.min() >= 10 + order // 2 + 1
        for (kind, k), s in survey(u, z).stations.items():
            names, xy = lay.points[kind]
            assert abs(lay.datum - xy[names.index(k), 1] - s["height"]) <= 2 * lay.dh * (1 + 1e-9)
    assert made >= 10 and made + refused_ == 40 and (changed_ > 0) == (order > 2)       # order 2 allows every gap and peak


def test_spacing_from_the_receivers():
    assert [nice_below(v) for v in (0.5, 0.49, 1.0, 1.99, 2.0, 7.0, 0.05)] == [0.5, 0.2, 1.0, 1.0, 2.0, 5.0, 0.05]
    assert plan(FLAT, Wish()).dh == 0.2


def test_g6_a_grid_made_by_the_window_serves_another_project(exchange, tmp_path):
    a = Project.from_exchange(tmp_path / "a", exchange / "austausch", wish=Wish(depth=30.0, edge=15.0, fw=10, fdorder=8))
    b = Project.from_exchange(tmp_path / "b", exchange / "austausch", tmp_path / "a/eingaben/gitter")
    try:
        assert files_of(a.folder / "eingaben/gitter") == files_of(b.folder / "eingaben/gitter")
        assert sha256(a.folder / a.info["startmodelle"][0]["datei"]) == sha256(b.folder / b.info["startmodelle"][0]["datei"])
        assert {k: v for k, v in a.info["basis"].items() if k != "picks"} == {k: v for k, v in b.info["basis"].items() if k != "picks"}
        assert (a.info["basis"]["fw"], a.info["basis"]["fdorder"]) == (10, 8) and not (a.folder / "gitterbau").exists()
    finally:
        a.close()
        b.close()


def beside_the_line(exchange: Path, target: Path) -> Path:
    """The CSV files with all shots 3 m beside the receivers."""
    shutil.copytree(exchange / "tabellen", target)
    for name, step in (("src_x", -3.0 * line.UY), ("src_y", 3.0 * line.UX)):
        all_rows(target / "trace_geometry.csv", name, lambda r, n=name, d=step: f"{float(r[n]) + d:.2f}")
    return target


def test_first_run_has_the_fixed_shift_zero_only_with_a_built_grid(exchange, tmp_path):
    files = beside_the_line(exchange, tmp_path / "daneben")
    made = [Project.from_exchange(tmp_path / "a", exchange / "austausch"),
            Project.from_exchange(tmp_path / "b", exchange / "austausch", exchange / "gitter"),
            Project.from_tables(tmp_path / "c", files / "first_breaks.csv", files / "trace_geometry.csv", "SH", "einsatzbeginn", 20.0)]
    try:
        assert [p.run(1).cfg["inversion"]["constant_c_ms"] for p in made] == [0.0, None, 0.0]
        rows = list(csv.DictReader((files / "trace_geometry.csv").read_text(encoding="utf-8").splitlines()))
        true = [np.hypot(float(r["rec_x"]) - float(r["src_x"]), float(r["rec_y"]) - float(r["src_y"])) for r in rows]
        along = [abs(float(r["rec_station"]) - float(r["src_station"])) * 2.5 for r in rows]
        wrong = sum(t - a > 0.01 * t for t, a in zip(true, along) if a > 0)
        counts = [p.info["neben_der_linie"] for p in made]
        assert counts[:2] == [0, 0] and abs(counts[2] - wrong) <= 20 and wrong > 100      # the reference line is fitted, not given
        assert ["beside the line" in " ".join(p.info.get("hinweise", [])) for p in made] == [False, False, True]
    finally:
        for p in made:
            p.close()


@pytest.mark.parametrize("wave, value, odd", [("SH", 29.9, True), ("SH", 30.0, False), ("PSV-S", 5000.0, False), ("PSV-S", 5001.0, True),
                                              ("PSV-P", 79.0, True), ("PSV-P", 80.0, False), ("PSV-P", 9001.0, True)])
def test_odd_velocity(wave, value, odd):
    assert ("units" in odd_velocity(wave, {"geschaetzt": True, "oberflaeche_m_s": value})) == odd
    assert odd_velocity(wave, {"geschaetzt": False, "oberflaeche_m_s": value}) == odd_velocity(wave, {"art": "Datei"}) == ""


def test_kernel_note(monkeypatch, tmp_path):
    library = tmp_path / "kernel.so"
    monkeypatch.setenv("DENISE_TOMO_KERNEL", str(library))
    say = lambda **entry: settings.kernel(settings.complete({"inversion": entry}))          # noqa: E731
    assert "NumPy (slow)" in say() and "is not built" in say() and "will stop" in say(backend="c")
    library.write_bytes(b"")
    assert say() == say(backend="c") == "Kernel: C (fast)."
    assert "NumPy (slow), because the call file" in say(backend="numpy") and say(solver="graph") == ""


def test_first_model_is_the_one_that_build_estimates(exchange, tmp_path):
    p = Project.from_exchange(tmp_path / "p", exchange / "austausch")
    try:
        cfg = changed(p.run(1).cfg, "inversion.constant_c_ms", 0.0)
        p.build_model(None, None, None, cfg)
        built = p.wait()
        first = p.info["startmodelle"][0]
        assert built["name"] == first["name"]
        nx, ny = (p.info["basis"]["grid"][k] for k in ("nx", "ny"))
        assert np.allclose(*(read_grid(p.folder / m["datei"], nx, ny) for m in (built, first)), rtol=1e-6)
    finally:
        p.close()


def test_first_model_without_an_estimate(exchange, tmp_path, monkeypatch):
    from tools.denise_tomo_gui import project

    def fails(*_):
        raise ValueError("no")

    monkeypatch.setattr(project, "estimate_gradient", fails)
    p = Project.from_exchange(tmp_path / "p", exchange / "austausch")
    low, high = p.model_range(p.info["startmodelle"][0])
    assert low == high > 0 and "constant" in p.info["startmodelle"][0]["name"]
    nx, ny = (p.info["basis"]["grid"][k] for k in ("nx", "ny"))
    assert read_grid(p.folder / p.info["startmodelle"][0]["datei"], nx, ny).min() == AIR["vs"]
    p.close()


# --- B6, B11: picks -------------------------------------------------------


def test_b6_selection_against_an_independent_count(finished, open_copy):
    p = open_copy(finished)
    run = p.copy_run(p.run(1), "Auswahl")
    cfg = run.cfg
    for key, value in (("min_offset_m", 1.5), ("max_offset_m", 18.0), ("exclude_shots", [3]), ("exclude_receivers", [7, 12]),
                       ("max_abs_residual_ms", 6.0)):
        cfg = changed(cfg, f"inversion.{key}", value)
    run.update(cfg)
    p.start(run, only_selection=True)
    p.wait()
    run = p.run(3)
    assert run.state == PREPARED and run.selection_is_current()
    sources = [tuple(map(float, r.split()[:3:2])) for r in (p.folder / "eingaben/gitter/quellen.dat").read_text().splitlines()[1:]]
    receivers = [tuple(map(float, r.split())) for r in (p.folder / "eingaben/gitter/empfaenger.dat").read_text().splitlines()]
    table = {(int(r["shot"]), int(r["receiver"])): r for r in
             csv.DictReader((run.results / "auswahl.csv").read_text(encoding="ascii").splitlines())}
    count = dict.fromkeys(REASONS, 0)
    for s, (sx, sy) in enumerate(sources, start=1):
        times = [float(v) for v in (p.folder / f"eingaben/picks/pick{s}.dat").read_text().split()]
        for r, (rx, ry) in enumerate(receivers, start=1):
            if not times[r - 1] > 0:
                continue
            offset, row = ((sx - rx) ** 2 + (sy - ry) ** 2) ** 0.5, table[s, r]
            if offset <= 1.5:
                reason = "offset_zu_klein"
            elif offset > 18.0:
                reason = "offset_zu_gross"
            elif s == 3:
                reason = "schuss_ausgeschlossen"
            elif r in (7, 12):
                reason = "station_ausgeschlossen"
            elif (s, r) == (2, 5):
                reason = "kein_einsatz"
            elif abs(float(row["pick_ms"]) - float(row["reference_ms"])) > 6.0:
                reason = "rest_zu_gross"
            else:
                reason = "verwendet"
            assert row["reason"] == reason, (s, r)
            count[reason] += 1
    assert all(count.values()), count            # every reason occurs
    stored = read_json(run.results / "auswahl.json")
    assert stored["counts"] == count and stored["n_picks"] == sum(count.values()) == len(table)
    assert data.load_picks(data.load_grid(p), run).counts() == count
    onset = fd_onsets(str(p.folder / "eingaben/spuren/01/spuren.su.shot{shot}"), Path(), 3, 28, threshold=0.1) * 1e3
    constant = [float(r["reference_ms"]) - onset[s - 1, r_ - 1] for (s, r_), r in table.items() if r["reason"] != "kein_einsatz"]
    assert np.allclose(constant, stored["constant_c_ms"], atol=2e-3)


def test_b6_residual_limit_with_known_travel_times(finished, open_copy):
    """Uniform start model on a flat surface: the travel time is offset / 200 m/s, without the program."""
    p = open_copy(finished)
    p.build_model(200.0, 0.0, None, p.run(1).cfg)
    model = p.wait()
    run = p.copy_run(p.run(1), "gleichförmig")
    cfg = changed(p.choose_model(run.cfg, model["nummer"]), "inversion.mode", "absolute")
    cfg = changed(changed(cfg, "inversion.constant_c_ms", 2.0), "inversion.max_abs_residual_ms", 5.03)
    run.update(cfg)
    p.start(run, only_selection=True)
    p.wait()
    rows = list(csv.DictReader((run.results / "auswahl.csv").read_text(encoding="ascii").splitlines()))
    count = {"verwendet": 0, "rest_zu_gross": 0, "offset_zu_klein": 0}
    for row in rows:
        x = 5.0 + 10.0 * (int(row["shot"]) - 1)
        offset = abs(2.0 + int(row["receiver"]) - 1 - x)
        pick = min(offset / 150.0, offset / 300.0 + 0.020) * 1e3 + 2.0     # as in tomo_gui_example.write_small
        rest = pick - (offset / 200.0 * 1e3 + 2.0)
        reason = "offset_zu_klein" if offset <= 0.55 else "rest_zu_gross" if abs(rest) > 5.03 else "verwendet"
        assert row["reason"] == reason and float(row["residual_start_ms"]) == pytest.approx(rest, abs=0.01)
        count[reason] += 1
    assert all(count.values()) and len(rows) == 3 * 28


CHOICE = {"max_offset_m": 17.5, "exclude_shots": [3], "exclude_receivers": [7, 12]}


def by_hand(small: Path, target: Path) -> tuple[dict, dict, Path, Path]:
    """Call file with ``CHOICE`` and, in a second folder, one without it whose pick files lack the same picks."""
    a, b = target / "schluessel", target / "von_hand"
    for folder in (a, b):
        shutil.copytree(small.parent, folder)
    cfg = read_json(small)
    cfg["inversion"]["max_passes"] = 1
    one = copy.deepcopy(cfg)
    one["inversion"].update(CHOICE)
    left = 0
    for s in (1, 2, 3):
        rows = (b / f"pick{s}.dat").read_text(encoding="ascii").split()
        for k in range(len(rows)):
            if s == 3 or k + 1 in (7, 12) or abs(2.0 + k - (10.0 * s - 5.0)) > 17.5:
                rows[k] = "0"
            left += rows[k] != "0"
        (b / f"pick{s}.dat").write_text("\n".join(rows) + "\n", encoding="ascii")
    assert 20 < left < 84
    return one, cfg, a, b


def test_invert_uses_the_selection(small, tmp_path):
    one, two, a, b = by_hand(small, tmp_path)
    for cfg, folder in ((one, a), (two, b)):
        core.write_invert_outputs(core.invert(cfg, folder, progress=lambda _: None), cfg, folder)
    assert 20 < len((a / "tomo/residuals.csv").read_text(encoding="ascii").splitlines()) < 84
    names = ["tomo.vs", "tomo/supported.bin", "tomo/coverage_length.bin", "tomo/residuals.csv", "tomo/penetration_depth.csv"]
    assert [n for n in names if (a / n).read_bytes() != (b / n).read_bytes()] == []


def test_build_uses_the_selection(small, tmp_path):
    one, two, a, b = by_hand(small, tmp_path)
    block = {"out_prefix": "neu", "rho": {"value": 1.0}, "air": {"vs": 40.0, "rho": 1.0}}
    got = [core.build({**cfg, "build": block}, folder) for cfg, folder in ((one, a), (two, b))]
    assert got[0]["estimate"] == got[1]["estimate"] and got[0]["eikonal_rms_ms"] == got[1]["eikonal_rms_ms"]
    assert (a / "neu.vs").read_bytes() == (b / "neu.vs").read_bytes()
    one["inversion"]["exclude_shots"] = [1, 2, 3]
    with pytest.raises(core.ConfigError, match=core.NO_PICKS[:20]):
        core.build({**one, "build": {**block, "out_prefix": "leer"}}, a)
    assert not (a / "leer.vs").exists()


def test_check_uses_the_selection(small, tmp_path):
    from tools.denise_tomo.check import check
    one, two, a, b = by_hand(small, tmp_path)
    block = {"observed": "spuren_y.su.shot{shot}", "synthetic": "spuren_y.su.shot{shot}", "f_start_hz": 20.0}
    got = [check({**cfg, "check": block}, folder, progress=lambda _: None) for cfg, folder in ((one, a), (two, b))]
    assert got[0]["constant_c_ms"] == got[1]["constant_c_ms"] and got[0]["classes"] == got[1]["classes"]
    tables = [[row.split(",") for row in (folder / "tomo/check_traces.csv").read_text(encoding="ascii").splitlines()] for folder in (a, b)]
    assert tables[0] == tables[1] and len(tables[0]) < 1 + 84


def test_select_replaces_nothing_without_permission(small, tmp_path):
    folder = tmp_path / "klein"
    shutil.copytree(small.parent, folder)
    cfg = read_json(small)
    core.select(cfg, folder, progress=lambda _: None)
    before = checksums(folder / "tomo", folder)
    cfg["inversion"]["max_offset_m"] = 10.0
    with pytest.raises(core.ConfigError, match="overwrite"):
        core.select(cfg, folder, progress=lambda _: None)
    assert checksums(folder / "tomo", folder) == before
    core.select({**cfg, "overwrite": True}, folder, progress=lambda _: None)
    assert checksums(folder / "tomo", folder) != before


def test_an_outdated_selection_is_not_used(finished, open_copy):
    p = open_copy(finished)
    run = p.copy_run(p.run(1), "Auswahl")
    p.start(run, only_selection=True)
    p.wait()
    run = p.run(3)
    assert run.selection_is_current()
    run.update(changed(run.cfg, "inversion.max_offset_m", 10.0))
    assert not run.selection_is_current()
    p.start(run)
    p.wait()
    run = p.run(3)
    assert run.state == DONE and read_json(run.results / "auswahl.json")["counts"]["offset_zu_gross"] > 0


def test_b11_threshold_and_weak_onset(tmp_path):
    dt, t1, s = 0.00025, 0.1, 0.005
    t = (np.arange(1200) + 1) * dt

    def g(u):
        return np.exp(-u ** 2 / (2 * s ** 2)) * np.cos(2 * np.pi * 150.0 * u)

    example.write_su(tmp_path / "a.su.shot1", (0.05 * g(t - t1) + g(t - t1 - 0.030))[None, :], dt, 1)
    onset = {q: fd_onsets("a.su.shot{shot}", tmp_path, 1, 1, threshold=q, rule="envelope")[0, 0] for q in (0.03, 0.10)}
    assert abs(onset[0.03] - (t1 - s * np.sqrt(2 * np.log(5 / 3)))) <= 2 * dt
    assert abs(onset[0.10] - (t1 + 0.030 - s * np.sqrt(2 * np.log(10)))) <= 2 * dt
    assert onset[0.10] - onset[0.03] >= 0.015


# --- B7, B12, B13: settings -----------------------------------------------

OTHER = {"inversion.min_offset_m": 1.0, "inversion.max_offset_m": 20.0, "inversion.exclude_shots": [2],
         "inversion.exclude_receivers": [4, 9], "inversion.max_abs_residual_ms": 30.0, "inversion.sigma_ms": 0.5,
         "inversion.bias_offset_max_m": 8.0, "inversion.constant_c_ms": 0, "onsets.rule": "first_break", "onsets.threshold": 0.03,
         "inversion.mode": "absolute", "inversion.cell_m": 2.0, "inversion.smoothing": [[10.0, 6.0]], "inversion.damping_ratio": 0.2,
         "inversion.min_hits": 4, "inversion.max_passes": 3, "inversion.max_change_per_pass": 0.1, "inversion.vmin_m_s": 90.0,
         "inversion.vmax_m_s": 900.0, "inversion.step_halvings": 2, "inversion.gain_patience": 2}


def test_b7_comparison_names_every_change_and_no_other(finished, open_copy):
    assert OTHER.keys() == settings.BY_KEY.keys()
    p = open_copy(finished)
    a = p.run(1)
    copies = {}
    for key, value in OTHER.items():
        copies[key] = p.copy_run(a, key)
        copies[key].update(changed(a.cfg, key, value))
        rows = p.setting_differences(a, copies[key])
        assert rows == [(settings.BY_KEY[key].label, settings.show(key, settings.get(a.cfg, key)), settings.show(key, value))]
        assert rows[0][1] != rows[0][2]
    everything = p.copy_run(a, "alles")
    cfg = a.cfg
    for key, value in OTHER.items():
        cfg = changed(cfg, key, value)
    everything.update(cfg)
    assert {r[0] for r in p.setting_differences(a, everything)} == {s.label for s in settings.SETTINGS}
    assert p.setting_differences(a, p.copy_run(a, "gleich")) == []
    assert p.compare(a, p.run(2)) == [("Minimum rays per cell", "3", "6")]


class Recorder(dict):
    """Call file that notes which default the core asks for when an entry is missing."""

    def __init__(self, values, path="", log=None):
        super().__init__({k: Recorder(v, f"{path}{k}.", log) if isinstance(v, dict) else v for k, v in values.items()})
        self.path, self.log = path, log

    def get(self, key, default=None):
        self.log.setdefault(self.path + key, set()).add(json.dumps(default))
        return super().get(key, default)


@pytest.mark.parametrize("mode", ["relative", "absolute"])
def test_b12_defaults_are_those_of_the_core(small, mode):
    cfg = read_json(small)
    cfg["inversion"] = {"max_passes": 1, **({} if mode == "relative" else {"mode": mode})}
    if mode == "absolute":
        cfg["onsets"] = {"synthetic": "x"}
    log: dict = {}
    core.invert(Recorder(cfg, log=log), small.parent, progress=lambda m: None)
    expected = {**{s.key: s.default for s in settings.SETTINGS}, **settings.FIXED}
    asked = {k: {json.loads(v) if not v.startswith("[") else tuple(map(str, json.loads(v))) for v in log[k]} for k in log if k in expected}
    acting = {s.key for s in settings.SETTINGS if s.mode in (None, mode)}
    assert acting | set(settings.FIXED) <= asked.keys() | {"offset_classes_m"}
    for key, values in asked.items():
        default = expected[key]
        allowed = {tuple(map(str, default))} if isinstance(default, list) and default else {default} if default != [] else {(), None}
        assert values - {None} <= allowed, (key, values)
    # a key that the core reads must be known to the window
    leaves = {k for k in log if "." in k or not isinstance(cfg.get(k), dict)}
    blocks = {k.split(".")[0] for k in [*expected, *settings.OTHER_KEYS] if "." in k}
    known = set(expected) | set(settings.OTHER_KEYS) | blocks
    assert {k for k in leaves if k.split(".")[0] not in settings.OTHER_BLOCKS} <= known


def test_b12_explicit_defaults_change_nothing(small, tmp_path):
    cfg = read_json(small)
    cfg["inversion"] = {"max_passes": 1}
    short = core.invert(cfg, small.parent, progress=lambda m: None)
    full = core.invert(settings.complete(cfg), small.parent, progress=lambda m: None)
    one, two = (core.write_invert_outputs(r, {**c, "output_dir": str(tmp_path / n),
                                              "model": {**c["model"], "velocity_out": str(tmp_path / f"{n}.vs")}}, small.parent)
                for r, c, n in ((short, cfg, "a"), (full, settings.complete(cfg), "b")))
    assert one["n_obs"] == two["n_obs"] and (tmp_path / "a.vs").read_bytes() == (tmp_path / "b.vs").read_bytes()
    assert (tmp_path / "a/residuals.csv").read_bytes() == (tmp_path / "b/residuals.csv").read_bytes()


@pytest.mark.parametrize("key", ["inversion.min_ofset_m", "onsets.treshold", "modus", "picks.pfad"])
def test_b12_unknown_key_is_named(small, tmp_path, key):
    shutil.copytree(small.parent, tmp_path / "klein")
    write_json(tmp_path / "klein/klein.json", changed(read_json(small), key, 1))
    with pytest.raises(ProjectError, match=key.replace(".", r"\.")):
        Project.from_call(tmp_path / "projekt", tmp_path / "klein/klein.json")
    assert sorted(f.name for f in tmp_path.iterdir()) == ["klein"]


def test_a_key_given_twice_is_refused(tmp_path):
    (tmp_path / "a.json").write_text('{"grid": {"nx": 1, "nx": 2}}', encoding="utf-8")
    with pytest.raises(ValueError, match="nx appears twice"):
        settings.read_call(tmp_path / "a.json")


@pytest.mark.parametrize("key, value, text", [
    ("inversion.max_offset_m", 0.5, "larger than “Offset from”"), ("inversion.exclude_shots", [4], "only the numbers 1 to 3"),
    ("inversion.exclude_receivers", [2, 2], "twice"), ("inversion.min_hits", 2.5, "not a whole number"),
    ("inversion.cell_m", 0.0, "above 0"), ("inversion.smoothing", [[0.0, 0.0]], "one of the two"),
    ("inversion.smoothing", [[5.0, 5.0], [9.0, 9.0]], "exactly one pair"), ("inversion.sigma_ms", float("nan"), "not a number"),
    ("onsets.threshold", 1.5, "at most 100 %"), ("inversion.constant_c_ms", 0, "only possible in the absolute mode"),
    ("inversion.vmax_m_s", 0.0, "above 0"), ("inversion.step_halvings", 9, "at most 4")])
def test_wrong_settings_are_refused_before_the_start(finished, open_copy, key, value, text):
    p = open_copy(finished)
    run = p.copy_run(p.run(1), "falsch")
    run.update(changed(run.cfg, key, value))
    with pytest.raises(ProjectError, match=text):
        p.start(run)
    assert p.run(3).state == PREPARED and p.job is None


def test_b13_traces_belong_to_one_start_model(finished, tmp_path, open_copy):
    p = open_copy(finished)
    base = p.info["basis"]["grid"]
    v = read_grid(p.folder / p.info["startmodelle"][0]["datei"], base["nx"], base["ny"])
    write_grid(tmp_path / "anders.vs", v * np.float32(1.1))
    model = p.add_model(tmp_path / "anders.vs", "schneller")
    run = p.copy_run(p.run(1), "anderes Startmodell")
    run.update(p.choose_model(run.cfg, model["nummer"]))
    with pytest.raises(ProjectError, match="no computed traces"):
        p.start(run)
    run.update(changed(run.cfg, "onsets.synthetic", p.run(1).cfg["onsets"]["synthetic"]))
    with pytest.raises(ProjectError, match="no computed traces"):
        p.start(run)
    p.add_traces(2, p.folder / "eingaben/spuren/01/spuren.su.shot{shot}")
    with pytest.raises(ProjectError, match="do not belong to this start model"):
        p.start(run)
    run.update(p.choose_model(run.cfg, 2))
    assert run.problems() == []
    run.update(changed(p.choose_model(run.cfg, 2), "inversion.mode", "absolute"))
    assert run.problems() == []
    assert ("Start model", "01 Start", "02 schneller") in p.setting_differences(p.run(1), run)


def test_build_of_a_start_model(finished, open_copy):
    p = open_copy(finished)
    cfg = p.run(1).cfg
    p.build_model(200.0, 8.0, 260.0, cfg)
    model = p.wait()
    nx, ny = 60, 24
    v = read_grid(p.folder / model["datei"], nx, ny)
    depth = (np.arange(ny) - 1) * 0.5
    assert np.allclose(v[1:], np.minimum(200.0 + 8.0 * depth[1:], 260.0)[:, None], atol=1e-3) and np.all(v[0] == 40.0)
    p.build_model(None, None, None, changed(cfg, "inversion.mode", "absolute"))
    model = p.wait()
    assert model["nummer"] == 3 and model["herkunft"]["geschaetzt"]
    v = read_grid(p.folder / model["datei"], nx, ny)
    assert v[1, 0] == pytest.approx(model["herkunft"]["oberflaeche_m_s"])
    assert v[11, 0] - v[1, 0] == pytest.approx(5.0 * model["herkunft"]["zunahme_1_s"], abs=1e-3)
    assert not list(p.folder.glob("modellbau*"))
    p.verify_inputs()


def test_start_model_outside_the_velocity_limits_is_refused(finished, open_copy):
    """The core cuts the whole soil at the limits; the hatched soil would then not keep the start model."""
    p = open_copy(finished)
    run = p.copy_run(p.run(1), "Grenze")
    for key, value in (("inversion.vmax_m_s", 250.0), ("inversion.vmin_m_s", 200.0)):
        run.update(changed(p.run(1).cfg, key, value))
        with pytest.raises(ProjectError, match="The start model goes from 180 to 290 m/s"):
            p.start(run)
    run.update(changed(changed(run.cfg, "inversion.vmin_m_s", 180.0), "inversion.vmax_m_s", 290.0))
    assert run.problems() == []


@pytest.mark.parametrize("key, value, text", [
    *(("inversion.smoothing", v, "smoothing") for v in ([30, 30], [], "30", [[30]], [["10", "5"]], [[None, 5]])),
    ("inversion.min_hits", "10", "min_hits"), ("inversion.min_hits", 0, "at least 1"), ("inversion.exclude_shots", 3, "exclude_shots"),
    ("inversion.exclude_shots", [4], "only the numbers 1 to 3"), ("inversion.mode", ["relative"], "Mode"),
    ("inversion.solver", "eikonl", "solver"), ("inversion.order", "2", "order"), ("offset_classes_m", 5, "offset_classes_m"),
    ("dispersion.pick_frequency_hz", 40.0, "reference_frequency_hz"), ("build.air", 5, "air"), ("wave", "XY", "wave"),
    ("picks.prefix", "gibt_es_nicht", "gibt_es_nicht")])
def test_wrong_value_in_a_call_file_leaves_nothing_behind(small, tmp_path, key, value, text):
    shutil.copytree(small.parent, tmp_path / "klein")
    write_json(tmp_path / "klein/klein.json", changed(read_json(small), key, value))
    with pytest.raises((ProjectError, ValueError, OSError), match=text):
        Project.from_call(tmp_path / "projekt", tmp_path / "klein/klein.json")
    assert sorted(f.name for f in tmp_path.iterdir()) == ["klein"]


def test_the_method_text_names_what_the_call_file_sets(finished):
    cfg = read_json(finished / "laeufe/001_klein/aufruf.json")
    assert "eikonal equation" in settings.method(cfg) and "order 2" in settings.method(cfg)
    for key, value in (("inversion.solver", "graph"), ("inversion.order", 1), ("inversion.surface_skin", False),
                       ("inversion.mode", "absolute"), ("dispersion.pick_frequency_hz", 40.0), ("dispersion.reference_frequency_hz", 20.0)):
        cfg = changed(cfg, key, value)
    text = settings.method(cfg)
    assert "eikonal" not in text and all(t in text for t in ("graph", "order 1", "skin off", "40 Hz to 20 Hz"))
    text = settings.method(changed(cfg, "inversion.mode", "relative"))           # the core converts only in the absolute mode
    assert "to 20 Hz" not in text and "so not here" in text


def test_an_unreadable_run_folder_does_not_block_the_project(finished, open_copy):
    p = open_copy(finished)
    (p.folder / "laeufe/003_leer").mkdir()
    assert [r.number for r in p.runs()] == [1, 2] and p.unreadable == ["003_leer"]
    assert p.copy_run(p.run(1), "neu").number == 4
    write_json(p.run(4).folder / "aufruf.json", changed(p.run(4).cfg, "inversion.smoothing", [["10", "5"]]))     # by hand
    assert [r.number for r in p.runs()] == [1, 2] and p.unreadable == ["003_leer", "004_neu"]


def test_a_file_error_at_the_end_is_named(finished, open_copy, monkeypatch):
    from tools.denise_tomo_gui import project as module
    p = open_copy(finished)
    run = p.copy_run(p.run(1), "gesperrt")
    p.start(run)

    def locked(*_):
        raise PermissionError("Datei gesperrt")
    monkeypatch.setattr(module, "checksums", locked)
    p.wait()
    run = p.run(3)
    assert p.job is None and run.state == FAILED and "Datei gesperrt" in run.info["meldung"]


@pytest.fixture
def locked_state(monkeypatch):
    """``lauf.json`` of the run cannot be replaced while the list is not empty, as if another program had it open."""
    from tools.denise_tomo_gui import project as module
    locked, original = [], module.write_json

    def write(path, value):
        if locked and path.name == "lauf.json":
            raise PermissionError(13, "Zugriff verweigert")
        original(path, value)
    monkeypatch.setattr(module, "write_json", write)
    return locked


def test_a_locked_state_file_does_not_lose_the_result(finished, open_copy, locked_state):
    p = open_copy(finished)
    run = p.copy_run(p.run(1), "gesperrt")
    p.start(run)
    locked_state.append(1)
    wait_until(lambda: p.poll() == (False, None) and p.blocked)
    assert "lauf.json" in p.blocked and p.job is not None and p.run(3).state == RUNNING
    assert read_json(run.folder / "lauf.json")["zustand"] == RUNNING                # shown and stored state agree
    locked_state.clear()
    assert p.poll()[0] and p.job is None and p.blocked == ""
    assert p.run(3).state == DONE and p.run(3).info["ergebnisse"] == p.run(1).info["ergebnisse"]
    p.close()
    again = Project(p.folder)
    assert again.run(3).state == DONE
    again.close()


def test_a_locked_state_file_does_not_keep_the_project_locked(finished, tmp_path, open_copy, locked_state, monkeypatch):
    p = open_copy(finished)
    mark = hang_in_child(tmp_path, monkeypatch, "erste Laufzeiten")
    p.start(p.copy_run(p.run(1), "gesperrt"))
    wait_until(lambda: p.poll()[0] or mark.exists())
    process = p.job.process
    locked_state.append(1)
    with pytest.raises(ProjectError, match="lauf.json"):
        p.close()
    assert process.poll() is not None
    with pytest.raises(ProjectError, match="lauf.json"):        # nor does an attempt to open it
        Project(p.folder)
    locked_state.clear()
    again = Project(p.folder)
    assert again.run(3).state == INTERRUPTED
    again.close()


def test_traces_must_fit_the_receivers(finished, tmp_path, open_copy):
    p = open_copy(finished)
    p.add_model(p.folder / p.info["startmodelle"][0]["datei"], "zweites")
    for k in (1, 2, 3):
        raw = (p.folder / f"eingaben/spuren/01/spuren.su.shot{k}").read_bytes()
        (tmp_path / f"s.shot{k}").write_bytes(raw[:-(240 + 4 * 1600)] if k == 2 else raw)
    with pytest.raises(ProjectError, match="s.shot2 holds 27 traces, but there are 28"):
        p.add_traces(2, tmp_path / "s.shot{shot}")
    p.verify_inputs()
    with pytest.raises(ProjectError, match="once more"):
        p.add_traces(1, tmp_path / "s.shot{shot}")


@pytest.mark.parametrize("name", ["copyfile", "write_json"])
def test_a_failed_copy_leaves_the_project_usable(finished, open_copy, monkeypatch, name):
    from tools.denise_tomo_gui import project as module
    p = open_copy(finished)
    source = p.folder / p.info["startmodelle"][0]["datei"]
    p.add_model(source, "zweites")
    before, info = checksums(p.folder, p.folder), copy.deepcopy(p.info)

    def full(source, target):
        if name == "copyfile":
            Path(target).write_bytes(b"halb")
        raise OSError(28, "Datenträger voll")
    with monkeypatch.context() as patch:
        patch.setattr(*((module.shutil, name) if name == "copyfile" else (module, name)), full)
        for action in (lambda: p.add_model(source, "drittes"),
                       lambda: p.add_traces(2, p.folder / "eingaben/spuren/01/spuren.su.shot{shot}")):
            with pytest.raises(OSError, match="voll"):
                action()
            assert checksums(p.folder, p.folder) == before and p.info == info
    p.verify_inputs()


def test_export_into_a_run_folder_is_refused(finished, open_copy):
    p = open_copy(finished)
    before = checksums(p.folder, p.folder)
    for target in (p.run(1).results, p.folder / "eingaben/neu", p.folder / "laeufe"):
        with pytest.raises(ProjectError, match="outside"):
            p.export_start_model(p.run(1), target)
    assert checksums(p.folder, p.folder) == before
    assert len(p.export_start_model(p.run(1), p.folder / "ausgabe")) == 3 and p.run(1).checked_results()


def test_no_pick_left_is_an_error(finished, open_copy):
    p = open_copy(finished)
    run = p.copy_run(p.run(1), "keine Picks")
    cfg = changed(changed(p.run(1).cfg, "inversion.mode", "absolute"), "inversion.min_offset_m", 1000.0)
    run.update(cfg)
    p.start(run)
    p.wait()
    assert p.run(3).state == FAILED and "No pick is left" in p.run(3).info["meldung"]


def test_start_model_without_the_right_size(finished, tmp_path, open_copy):
    p = open_copy(finished)
    (tmp_path / "kurz.vs").write_bytes(b"\0" * 12)
    before = checksums(p.folder, p.folder)
    with pytest.raises((ValueError, OSError)):
        p.add_model(tmp_path / "kurz.vs", "kurz")
    assert checksums(p.folder, p.folder) == before


# --- B8, B14: figure data, figures, window --------------------------------


def test_b8_without_display_packages():
    code = ("import sys\nimport tools.denise_tomo_gui.project, tools.denise_tomo_gui.data\n"
            "print([m for m in sys.modules if m.split('.')[0] in ('PySide6', 'matplotlib', 'tkinter')])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_figure_data(finished, open_copy):
    p = open_copy(finished)
    grid = data.load_grid(p)
    r = data.load_result(p, grid, p.run(1))
    assert np.isnan(r.end[~grid.soil]).all() and np.isfinite(r.end[grid.soil]).all()
    assert np.array_equal(r.end[data.without_rays(grid, r)], r.start[data.without_rays(grid, r)])
    assert np.array_equal(np.isfinite(r.picks.end), r.picks.used)
    assert np.allclose(r.picks.start, r.picks.pick - r.picks.reference, atol=2e-3, equal_nan=True)
    assert np.isfinite(r.bottom).any() and (r.bottom[np.isfinite(r.bottom)] >= grid.top[np.isfinite(r.bottom)]).all()
    rms = np.sqrt(np.mean(r.picks.end[r.picks.used] ** 2))
    assert rms == pytest.approx(r.report["rms_end_ms"], abs=2e-3)
    depth, v, x = data.profile(grid, r.start, 15.2)
    assert x == 15.0 and depth[0] == 0.0 and v[0] == 180.0 and len(depth) == 23


def test_reciprocal_pairs_come_from_the_point_files(exchange, tmp_path):
    p = Project.from_exchange(tmp_path / "projekt", exchange / "austausch", exchange / "gitter")
    try:
        grid = data.load_grid(p)
    finally:
        p.close()
    shot, receiver = (a.ravel() + 1 for a in np.indices((13, 51)))
    keep = receiver != np.array(line.SHOTS)[shot - 1] + 1
    shot, receiver = shot[keep], receiver[keep]
    offset = np.hypot(*(grid.receivers[receiver - 1] - grid.sources[shot - 1]).T)
    late = np.where(shot == 3, 4.0, 0.0)
    nothing = np.zeros(shot.size)
    picks = data.Picks(shot, receiver, offset, offset + late, nothing, nothing, late, late, np.full(shot.size, "verwendet"),
                       np.sign(receiver - np.array(line.SHOTS)[shot - 1] - 1))
    pairs = data.reciprocal_pairs(grid, picks)
    assert pairs["first"].size == 13 * 12 / 2 and pairs["both_used"].all()
    a, b = picks.shot[pairs["first"]], picks.shot[pairs["second"]]
    assert np.allclose(pairs["difference_ms"], 4.0 * (a == 3) - 4.0 * (b == 3), atol=0.1)
    rows = {n: m for n, _, m in data.station_medians(picks, late, [60.0])["shot"]}
    assert rows[3] == pytest.approx(4.0) and all(v == pytest.approx(0.0) for n, v in rows.items() if n != 3)


def test_figures_name_a_rejected_last_pass(finished, open_copy):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from tools.denise_tomo_gui import figures
    p = open_copy(finished)
    grid = data.load_grid(p)
    r = data.load_result(p, grid, p.run(1))
    for accepted in (True, False):
        r.history[-1]["accepted"] = accepted
        for draw in (figures.draw_models, figures.draw_coverage):
            fig = Figure()
            draw(fig, grid, r)
            text = " ".join(ax.get_title(loc="left") for ax in fig.axes)
            assert ("rejected iteration" in text) is not accepted and "accepted iteration" in text
        fig = Figure()
        figures.draw_comparison(fig, grid, r, data.load_result(p, grid, p.run(2)))
        assert ("rejected iteration" in fig.axes[0].get_title(loc="left")) is not accepted


def test_b14_hatched_area(finished, open_copy):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from tools.denise_tomo_gui import figures
    p = open_copy(finished)
    grid = data.load_grid(p)
    a, b = (data.load_result(p, grid, p.run(n)) for n in (1, 2))
    supported = [read_grid(r.run.results / "supported.bin", grid.nx, grid.ny) > 0 for r in (a, b)]
    empty = [grid.soil & ~s for s in supported]
    assert not np.array_equal(*empty)
    for draw, args, expected in ((figures.draw_models, (a,), [empty[0]] * 2), (figures.draw_coverage, (a,), [empty[0]]),
                                 (figures.draw_comparison, (a, b), [*empty, empty[0] & empty[1]])):
        fig = Figure()
        draw(fig, grid, *args)
        found = [(im.get_array(), im.get_extent()) for ax in fig.axes for im in ax.images if im.get_gid() == "ohne_strahlen"]
        assert len(found) == len(expected)
        for (rgba, extent), mask in zip(found, expected):
            assert np.array_equal(np.asarray(rgba)[..., 3] > 0, mask)
            h = grid.dh / 2
            assert extent == [grid.x[0] - h, grid.x[-1] + h, grid.y[-1] + h, grid.y[0] - h]


@pytest.fixture
def window(finished, open_copy, monkeypatch):
    """The window on a display that is not shown; messages are collected instead of waited for."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox

    from tools.denise_tomo_gui.window import Window
    app = QApplication.instance() or QApplication([])
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: messages.append(a[2]))
    w = Window(open_copy(finished))
    w.messages, w.app = messages, app
    yield w
    w.project.close()
    w.project = None
    w.close()


def drawn(w, plot) -> int:
    w.app.processEvents()
    plot.canvas.draw()
    return len(plot.figure.axes)


def test_window_shows_every_figure(window):
    from tools.denise_tomo_gui.window import PICK_FIGURES, RESULT_FIGURES
    w = window
    assert w.list.count() == 2 and drawn(w, w.start_plot) >= 1
    w.list.setCurrentRow(0)
    w.tabs.setCurrentIndex(1)
    assert w.reasons.rowCount() == len(REASONS) + 1
    for k in range(len(PICK_FIGURES)):
        w.pick_figure.setCurrentIndex(k)
        w._draw()
        drawn(w, w.pick_plot)
    w.tabs.setCurrentIndex(3)
    w.run_a.setCurrentIndex(w.run_a.findData(1))
    w.run_b.setCurrentIndex(w.run_b.findData(2))
    for k, name in enumerate(RESULT_FIGURES):
        w.figure_choice.setCurrentIndex(k)
        w._draw()
        drawn(w, w.result_plot)
        assert w.statusBar().currentMessage() == "", name
    assert [w.table.item(0, c).text() for c in range(3)] == ["Minimum rays per cell", "3", "6"] and w.table.rowCount() == 1
    assert not w.messages


def test_b12_window_shows_the_value_of_the_call_file(window):
    w = window
    run = w.project.copy_run(w.project.run(1), "anders")
    cfg = run.cfg
    for key, value in {**OTHER, "inversion.max_change_per_pass": 0.123456789, "onsets.threshold": 1 / 3,
                       "inversion.smoothing": [[100 / 3, 5.0]]}.items():
        cfg = changed(cfg, key, value)
    run.update(cfg)
    w.reload(3)
    assert {k: f.read() for k, f in w.fields.items()} == {k: settings.get(cfg, k) for k in w.fields}
    w._edited()
    assert read_json(w.project.run(3).folder / "aufruf.json") == cfg          # looking changes nothing
    for key, text, value in (("inversion.max_change_per_pass", "20", 0.2), ("inversion.max_offset_m", "12,5", 12.5),
                             ("inversion.max_offset_m", "", None), ("inversion.exclude_shots", "1; 2", [1, 2]),
                             ("inversion.constant_c_ms", "0", 0.0), ("inversion.constant_c_ms", "", None)):
        w.fields[key].widget.setText(text)
        w._edited()
        assert settings.get(read_json(w.project.run(3).folder / "aufruf.json"), key) == value and not w.messages, key
        assert w.fields[key].read() == value
    w.fields["inversion.smoothing"].edits[1].setText("7")
    w._edited()
    assert w.current.cfg["inversion"]["smoothing"] == [[100 / 3, 7.0]]          # the other length is not rounded
    before = (w.project.run(3).folder / "aufruf.json").read_bytes()
    for key, text in (("inversion.cell_m", "abc"), ("inversion.min_hits", "2,5"), ("inversion.exclude_shots", "99"),
                      ("inversion.sigma_ms", "-1"), ("inversion.sigma_ms", "nan"), ("inversion.min_hits", "inf")):
        w.fields[key].widget.setText(text)
        w._edited()
        fault = w.fields[key].fault
        assert not w.messages and not fault.isHidden() and "Not stored" in fault.text()       # at the field, no message box
        assert w.fields[key].widget.text() == text and not w.start_button.isEnabled() and not w.select_button.isEnabled()
        assert settings.LABELS[key] in w.blocks[0].text() == w.blocks[1].text()
        assert (w.project.run(3).folder / "aufruf.json").read_bytes() == before
        w.fields[key].show(settings.get(w.current.cfg, key))
        w._edited()
        assert fault.isHidden() and w.start_button.isEnabled() and not w.blocks[0].text()
    w.reload(1)
    assert w.fields["inversion.cell_m"].widget.isReadOnly() and not w.fields["onsets.rule"].widget.isEnabled()
    assert not w.start_button.isEnabled()


def test_window_runs_and_aborts(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QInputDialog
    w = window
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("aus dem Fenster", True))

    def wait():
        wait_until(lambda: w.app.processEvents() or w.project.job is None)

    w.reload(1)
    w.copy_button.click()
    assert w.current.number == 3
    w.select_button.click()
    assert w.abort_button.isEnabled() and not w.start_button.isEnabled()
    wait()
    w.tabs.setCurrentIndex(1)
    assert w.reasons.rowCount() == len(REASONS) + 1
    w.start_button.click()
    wait()
    assert w.current.state == DONE and w.tabs.currentIndex() == 3 and w.run_a.currentData() == 3
    assert w.project.run(3).info["ergebnisse"] == w.project.run(1).info["ergebnisse"]
    w.copy_button.click()
    mark = hang_in_child(tmp_path, monkeypatch, "erste Laufzeiten")
    w.start_button.click()
    wait_until(lambda: w.app.processEvents() or mark.exists())
    w.abort_button.click()
    assert w.current.number == 4 and w.current.state == ABORTED and w.run_a.findData(4) == -1
    assert not w.messages


def test_window_gives_a_built_model_to_the_run_that_asked(window):
    w = window
    a, b = (w.project.copy_run(w.project.run(1), n) for n in ("a", "b"))
    w.reload(a.number)
    for edit, text in zip(w.build_edits, ("200", "8", "")):
        edit.setText(text)
    w.build_button.click()
    w.list.setCurrentRow(3)
    assert w.current.number == b.number
    wait_until(lambda: w.app.processEvents() or w.project.job is None)
    assert [w.project.model_of(w.project.run(r.number).cfg)["nummer"] for r in (a, b)] == [2, 1]
    assert w.current.number == b.number and not w.messages


def test_window_asks_before_it_leaves_a_calculation(window, tmp_path, monkeypatch, finished):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    w, asked = window, []
    shutil.copytree(finished, tmp_path / "zweites")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path / "zweites"))
    answer = [QMessageBox.StandardButton.No]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or answer[0])
    w.reload(w.project.copy_run(w.project.run(1), "rechnet").number)
    mark = hang_in_child(tmp_path, monkeypatch, "erste Laufzeiten")
    w.start_button.click()
    wait_until(lambda: w.app.processEvents() or mark.exists())
    first = w.project
    w.open_project()
    assert w.project is first and first.job is not None and len(asked) == 1
    assert not w.close() and first.job is not None and len(asked) == 2
    answer[0] = QMessageBox.StandardButton.Yes
    w.open_project()
    assert w.project.folder.name == "zweites" and w.progress.text() == "" and w.run_b.currentData() is None
    assert read_json(first.folder / "laeufe/003_rechnet/lauf.json")["zustand"] == ABORTED


def test_window_keeps_what_was_typed_before_closing(window):
    w = window
    run = w.project.copy_run(w.project.run(1), "getippt")
    w.reload(run.number)
    w.fields["inversion.damping_ratio"].widget.setText("0,7")
    w.project.close = lambda: None               # the fixture closes it
    project = w.project
    assert w.close() and read_json(run.folder / "aufruf.json")["inversion"]["damping_ratio"] == 0.7
    w._edited()                                  # the focus leaves the field after the window has closed
    del project.close
    w.project = project
    assert not w.messages


def test_click_on_a_residual_with_a_trace_without_onset(window):
    from types import SimpleNamespace
    w = window
    w.reload(1)
    w.tabs.setCurrentIndex(1)
    drawn(w, w.pick_plot)
    p, axes = w.picks, w.pick_plot.figure.axes
    assert np.isnan(p.start).any()
    n = int(np.nonzero(p.used)[0][10])
    for ax, y in ((axes[0], p.pick[n]), (axes[1], p.start[n])):
        w.pick_text.setText("")
        x, y = ax.transData.transform((w.grid.receivers[p.receiver[n] - 1, 0], y))
        w._clicked_pick(SimpleNamespace(inaxes=ax, x=x, y=y))
        assert f"Receiver {p.receiver[n]}:" in w.pick_text.text() and "used" in w.pick_text.text()
        w.shot.setCurrentIndex(0)
        w._draw()
        assert "Receiver" not in w.pick_text.text()                            # not the values of the picture before


def test_window_finishes_a_run_that_ended_just_before_the_abort(window):
    w = window
    w.reload(w.project.copy_run(w.project.run(1), "knapp").number)
    w.start_button.click()
    w.timer.stop()                               # the window has not looked since
    w.project.job.steps.clear()
    w.project.job.process.wait(60)
    w.project.job.steps.append("invert")
    w.project.job.poll()
    w.project.job.process.wait(120)
    w.abort()
    assert w.current.number == 3 and w.current.state == DONE and w.progress.text() == "" and w.run_a.currentData() == 3
    w.reload(w.project.copy_run(w.project.run(1), "baut").number)
    for edit, text in zip(w.build_edits, ("200", "8", "")):
        edit.setText(text)
    w.build_button.click()
    w.timer.stop()
    w.project.job.process.wait(60)
    w.abort()
    assert w.project.model_of(w.project.run(4).cfg)["nummer"] == 2 and not w.messages


def test_window_waits_for_a_locked_state_file(window, locked_state):
    w = window
    w.reload(w.project.copy_run(w.project.run(1), "gesperrt").number)
    w.start_button.click()
    locked_state.append(1)
    wait_until(lambda: w.app.processEvents() or "Waiting" in w.progress.text())
    w.abort_button.click()
    assert "lauf.json" in w.messages.pop() and w.timer.isActive() and w.abort_button.isEnabled()
    locked_state.clear()
    wait_until(lambda: w.app.processEvents() or w.project.job is None)
    assert w.current.state == DONE and not w.messages


def test_window_repairs_a_call_file_with_two_faults(window):
    w = window
    run = w.project.copy_run(w.project.run(1), "zwei Fehler")
    write_json(run.folder / "aufruf.json", changed(changed(run.cfg, "inversion.min_hits", 0), "inversion.bias_offset_max_m", 0))
    w.reload(3)
    for key, text in (("inversion.min_hits", "3"), ("inversion.bias_offset_max_m", "5")):
        w.fields[key].widget.setText(text)
        w._edited()
    assert w.project.run(3).problems() == [] and not w.messages


def test_window_names_what_was_checked(window, exchange, tmp_path):
    w = window
    assert "units" in w.checks.text().split("Not checked")[1] and "checksums" not in w.checks.text()
    w.set_project(Project.from_exchange(tmp_path / "linie", exchange / "austausch", exchange / "gitter"))
    assert "checksums, units" in w.checks.text() and "Not checked" not in w.checks.text()


def test_window_stores_two_entries_that_only_fit_together(window):
    w = window
    run = w.project.copy_run(w.project.run(1), "zwei Felder")
    w.reload(run.number)
    low, high, hits = (w.fields[f"inversion.{k}"] for k in ("min_offset_m", "max_offset_m", "min_hits"))
    for field, text in ((high, "8"), (low, "9"), (hits, "7")):
        field.widget.setText(text)
        w._edited()
    stored = read_json(run.folder / "aufruf.json")["inversion"]
    assert stored["max_offset_m"] == 8.0 and stored["min_offset_m"] != 9.0
    assert "larger than" in high.fault.text() and low.widget.text() == "9" and not w.start_button.isEnabled()
    w.tabs.setCurrentIndex(3)
    w.reload()                                   # the same run again: what was typed stays
    assert low.widget.text() == "9" and hits.widget.text() == "7"
    high.widget.setText("12")
    w._edited()
    stored = read_json(run.folder / "aufruf.json")["inversion"]
    assert (stored["min_offset_m"], stored["max_offset_m"], stored["min_hits"]) == (9.0, 12.0, 7)
    assert high.fault.isHidden() and w.start_button.isEnabled() and not w.messages


def test_window_says_what_it_did_not_store_when_the_run_changes(window):
    w = window
    w.reload(w.project.copy_run(w.project.run(1), "verlassen").number)
    w.fields["inversion.cell_m"].widget.setText("0")
    w.list.setCurrentRow(0)                      # the focus leaves the field
    w.list.setCurrentRow(2)
    w.fields["inversion.cell_m"].widget.setText("0")
    w._edited()
    w.list.setCurrentRow(0)
    assert "Cell size" in w.statusBar().currentMessage() and w.fields["inversion.cell_m"].fault.isHidden()
    w.list.setCurrentRow(2)
    assert float(w.fields["inversion.cell_m"].widget.text()) == w.current.cfg["inversion"]["cell_m"] and not w.messages


def test_window_shows_faults_of_building_and_of_a_new_project_in_place(window, exchange, tmp_path):
    from tools.denise_tomo_gui.window import NewProject
    w = window
    w.reload(w.project.copy_run(w.project.run(1), "bauen").number)
    for text, expected in (("abc", "not a number"), ("0", "above 0")):
        w.build_edits[0].setText(text)
        w.build_button.click()
        assert expected in w.build_fault.text() and not w.build_fault.isHidden() and w.project.job is None
    dialog = NewProject(w)
    dialog._create()
    assert all("choose" in dialog.faults[k].text() for k in ("exchange", "target"))
    assert not any(dialog.faults[k].text() for k in ("grid", "call", "picks", "wave"))
    for key, path in (("exchange", exchange / "austausch"), ("grid", tmp_path / "nichts"), ("target", tmp_path / "neu")):
        dialog.edits[key].setText(str(path))
    dialog._create()
    assert "not exist" in dialog.faults["grid"].text() and not dialog.faults["exchange"].text() and not (tmp_path / "neu").exists()
    dialog.edits["grid"].setText(str(exchange / "austausch"))
    dialog._create()
    assert "gitter.json is missing" in dialog.fault.text() and dialog.project is None
    dialog.edits["grid"].setText(str(exchange / "gitter"))
    dialog._create()
    assert dialog.project is not None and not dialog.fault.text() and not w.messages
    dialog.project.close()


def test_dialog_builds_the_grid_from_two_csv_files(window, exchange, tmp_path):
    from tools.denise_tomo_gui.window import NewProject
    w = window
    dialog = NewProject(w)
    dialog.radios["tables"].setChecked(True)
    dialog._create()
    assert all("choose" in dialog.faults[k].text() for k in ("picks", "geometry", "wave", "phase", "target"))
    assert dialog.parts[0][0] == "" and not dialog.faults["exchange"].text() and dialog.edits["exchange"].parent().parent().isHidden()
    dialog.edits["picks"].setText(str(exchange / "tabellen/trace_geometry.csv"))           # the two files exchanged
    dialog.edits["geometry"].setText(str(exchange / "tabellen/first_breaks.csv"))
    dialog.edits["wave"].setCurrentIndex(1)
    dialog.edits["phase"].setCurrentIndex(1)
    dialog.edits["t0"].setText("x")
    dialog.show_grid()
    assert "not a number" in dialog.faults["t0"].text() and not dialog.faults["target"].text()
    dialog.edits["t0"].setText("20")
    dialog.show_grid()
    assert "PICK_TIME_MS is missing" in dialog.faults["picks"].text()
    dialog.edits["picks"].setText(str(exchange / "tabellen/first_breaks.csv"))
    dialog.edits["geometry"].setText(str(exchange / "tabellen/trace_geometry.csv"))
    dialog.edits["dh"].setText("4")
    dialog.show_grid()
    assert "smaller than that" in dialog.faults["dh"].text() and "No grid" in dialog.fault.text()
    dialog.edits["dh"].setText("")
    dialog.show_grid()
    assert not dialog.fault.text() and dialog.faults["dh"].isHidden() and "0.5" in dialog.edits["dh"].placeholderText()
    assert "650 picks" in dialog.notes.text() and "294 x 116" in dialog.notes.text() and drawn(w, dialog.plot) == 1
    dialog.edits["depth"].setText("30")          # the picture no longer fits
    assert not dialog.notes.text() and dialog.edits["dh"].placeholderText() == "from the stations"
    dialog.edits["target"].setText(str(tmp_path / "csv"))
    dialog._create()
    assert dialog.project is not None and not dialog.fault.text()
    w.set_project(dialog.project)
    assert "two CSV files" in w.checks.text() and "Not checked" in w.checks.text() and "station 101" in w.shot.itemText(1)
    assert w.project.info["angaben"] == {"wellenart": "SH", "pick_phase": "einsatzbeginn", "zeitnullpunkt_ms": 20.0} and not w.messages


def test_window_warns_of_shots_beside_the_line(window, exchange, tmp_path):
    w = window
    assert w.shift_note.isHidden()
    files = beside_the_line(exchange, tmp_path / "daneben")
    w.set_project(Project.from_tables(tmp_path / "neu", files / "first_breaks.csv", files / "trace_geometry.csv", "SH",
                                      "einsatzbeginn", 20.0))
    field = w.fields["inversion.constant_c_ms"]
    assert field.widget.text() == "0" and not w.shift_note.isHidden() and "near the surface" in w.shift_note.text()
    assert "beside the line" in w.checks.text()
    field.widget.setText("")
    w._edited()
    assert w.current.cfg["inversion"]["constant_c_ms"] is None and "Enter 0" in w.shift_note.text()
    w.set_project(Project.from_exchange(tmp_path / "gerade", exchange / "austausch"))
    assert w.shift_note.isHidden() and not w.messages


def test_window_warns_of_times_in_seconds(window, exchange, tmp_path):
    w = window
    w.set_project(Project.from_exchange(tmp_path / "richtig", exchange / "austausch"))
    assert w.model_note.isHidden() and not w.kernel_note.isHidden() and w.kernel_note.text() == settings.kernel(w.current.cfg)
    files = tmp_path / "sekunden"
    shutil.copytree(exchange / "tabellen", files)
    name = next(c for c in csv.DictReader((files / "first_breaks.csv").read_text(encoding="utf-8").splitlines()).fieldnames
                if c.upper() == "PICK_TIME_MS")
    all_rows(files / "first_breaks.csv", name, lambda row: f"{float(row[name]) / 1000:.7f}")
    w.set_project(Project.from_tables(tmp_path / "neu", files / "first_breaks.csv", files / "trace_geometry.csv", "SH",
                                      "einsatzbeginn", 0.02))
    assert not w.model_note.isHidden() and "times in ms" in w.model_note.text() and w.start_button.isEnabled()
    assert not w.messages


def test_dialog_with_an_exchange_folder_needs_no_grid_folder(window, exchange, tmp_path):
    from tools.denise_tomo_gui.window import NewProject
    dialog = NewProject(window)
    dialog.edits["exchange"].setText(str(exchange / "austausch"))
    dialog.edits["grid"].setText(str(exchange / "gitter"))
    assert not dialog.show_button.isEnabled() and not dialog.edits["dh"].isEnabled()
    dialog.edits["grid"].setText("")
    assert dialog.show_button.isEnabled() and dialog.edits["dh"].isEnabled()
    dialog.edits["target"].setText(str(tmp_path / "neu"))
    dialog._create()
    assert dialog.project is not None and dialog.project.info["basis"]["grid"] == {"nx": 294, "ny": 116, "dh": 0.5}
    dialog.project.close()


# --- language -------------------------------------------------------------


def test_every_message_of_the_exchange_reader_has_an_english_text():
    """The reader keeps its German messages; here each of them, as it stands in the source, is put through ``english``."""
    import ast

    from tools.denise_tomo import exchange as reader
    from tools.denise_tomo_gui.messages import english
    found = []
    for node in ast.walk(ast.parse(Path(reader.__file__).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and getattr(node.exc.func, "id", "") == "ExchangeError":
            arg = node.exc.args[1]
            found.append([p.value if isinstance(p, ast.Constant) else None
                          for p in (arg.values if isinstance(arg, ast.JoinedStr) else [arg])])
    assert len(found) > 35
    for parts in found:
        texts = [str(reader.ExchangeError("a.csv", "".join(word if p is None else p for p in parts), 3))
                 for word in ("7", "Quelle", "keine Spur", "mehrere Spuren (Zeilen 3, 4)")]
        known = [english(text) for text in texts if english(text) != text]
        assert known, texts[0]
        assert all(k.startswith("a.csv, line 3: ") for k in known) and not {"ist", "fehlt", "steht", "muss"} & set(known[0].split())


def test_the_display_texts_are_english():
    """No German letters or quotation marks in what the package shows; the keys of the project files stay German."""
    from tools.denise_tomo_gui import messages
    folder = Path(messages.__file__).parent
    for path in sorted(folder.glob("*.py")):
        if path.name != "messages.py":
            text = path.read_text(encoding="utf-8").replace('(("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss"))', "")
            assert not set(text) & set("äöüßÄÖÜ„"), path.name
