"""FELD-PRUEFKETTE-01: exchange folder and check report (docs/feld_pruefkette_01_contract.md, section 7).

The whole chain with ``denise`` is in tests/physics/test_feld_pruefkette_check.py.
"""

from __future__ import annotations

import csv
import json
import os
import math
import shutil
import struct

import numpy as np
import pytest

from tests.utilities import feld_pruefkette_case as case
from tools.denise_tomo import eikonal
from tools.denise_tomo.cli import main


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    base = tmp_path_factory.mktemp("pruefkette")
    old = os.environ.get("DENISE_TOMO_KERNEL")
    if shutil.which(os.environ.get("CC") or "gcc"):
        os.environ["DENISE_TOMO_KERNEL"] = str(base / ("_eikonal.dll" if os.name == "nt" else "_eikonal.so"))
        eikonal._LIB = None
        eikonal.build_kernel()
    case.write_grid_files(base)
    case.write_exchange(base / "exchange", case.picks())
    yield base
    eikonal._LIB = None
    if old is None:
        os.environ.pop("DENISE_TOMO_KERNEL", None)
    else:
        os.environ["DENISE_TOMO_KERNEL"] = old


def rows(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def run(root, out, *, folder="exchange", start=None, **extra) -> int:
    cfg = {"title": "Test", "exchange": folder, "output_dir": out, **case.OPTIONS, **extra}
    if start is not None:
        cfg["start_model"] = start
    return main(["report", str(case.write_json(root / f"{out}.json", cfg))])


def result(root, out) -> dict:
    return json.loads((root / out / "pruefbericht.json").read_text(encoding="utf-8"))


def altered(root, name, change):
    """Copy of the exchange folder with ``change(picks)`` applied and new checksums."""
    folder = root / name
    shutil.copytree(root / "exchange", folder)
    picks = rows(folder / "picks.csv")
    change(picks)
    case.write_table(folder / "picks.csv", picks)
    case.seal(folder)
    return name


def snapshot(folder) -> dict:
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.name != "lauf.json"}


TRUE_START = {**{k: v for k, v in case.START.items() if k != "built_from"}, "velocity": "model/true.vs"}


def shift_group(picks):
    for p in picks:
        if p["FFID"] == "1006" and 30 <= int(p["CHANNEL"]) <= 34:
            p["PICK_TIME_MS"] = f"{float(p['PICK_TIME_MS']) + 12.0:.3f}"


def test_f1_two_runs_are_byte_identical(root):
    assert run(root, "f1a", start=TRUE_START) == 0
    assert run(root, "f1b", start=TRUE_START) == 0
    a, b = snapshot(root / "f1a"), snapshot(root / "f1b")
    assert a == b and "pruefbericht.md" in a and "startmodell_reste.csv" in a
    # the picks are the travel times of this model plus noise
    for row in result(root, "f1a")["start_model"]["classes"]:
        assert abs(row["all"]["median_ms"]) < 1.5


def edit(name, line, old, new):
    def change(folder):
        lines = (folder / name).read_text(encoding="utf-8").split("\n")
        assert old in lines[line - 1]
        lines[line - 1] = lines[line - 1].replace(old, new, 1)
        (folder / name).write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return change


def repeat(name, line, old="", new=""):
    def change(folder):
        lines = (folder / name).read_text(encoding="utf-8").split("\n")
        lines.insert(-1, lines[line - 1].replace(old, new, 1))
        (folder / name).write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return change


def drop_line(name, line):
    def change(folder):
        lines = (folder / name).read_text(encoding="utf-8").split("\n")
        del lines[line - 1]
        (folder / name).write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return change


def field(name, line, column, value):
    """Set one field; ``line`` counts the header as line 1."""
    def change(folder):
        table = rows(folder / name)
        table[line - 2][column] = value
        case.write_table(folder / name, table)
    return change


def second_pick_of_a_pair(folder):
    for name, new in (("spuren.csv", {"FFID": "1099", "DATEI": "1001.sgy", "SPUR": "900"}), ("picks.csv", {"FFID": "1099"})):
        table = rows(folder / name)
        table.append({**next(r for r in table if r["FFID"] == "1001" and r["CHANNEL"] == "4"), **new})
        case.write_table(folder / name, table)


def nothing(folder):
    pass


# picks.csv line 2: FFID 1001, CHANNEL 4, stations 101 -> 102; 650 picks, 663 traces
FAULTS = {
    **{f"missing {key}": (nothing, {key: None}, ("austausch.json", key)) for key in (
        "zeitnullpunkt_ms", "pick_phase", "komponente", "einheiten", "hoehenbezug", "statik", "wellenart", "linie",
        "ausgeschlossen", "herkunft", "unc_art")},
    "old version": (nothing, {"format_version": 3}, ("austausch.json", "format_version")),
    "unknown unit": (nothing, {"einheiten": {"laenge": "ft", "zeit": "ms"}}, ("austausch.json", "'ft'")),
    "unknown phase": (nothing, {"pick_phase": "irgendwo"}, ("austausch.json", "irgendwo")),
    "no trace": (drop_line("spuren.csv", 3), {}, ("picks.csv, Zeile 2", "keine Spur")),
    "two traces": (repeat("spuren.csv", 3, "1001.sgy,6", "1001.sgy,99"), {}, ("picks.csv, Zeile 2", "mehrere Spuren")),
    "trace used twice": (repeat("spuren.csv", 3), {}, ("spuren.csv, Zeile 665", "Zeile 3")),
    "doubled pick": (repeat("picks.csv", 2), {}, ("picks.csv, Zeile 652", "Zeile 2")),
    "other stations": (edit("spuren.csv", 3, "101,102", "101,103"), {}, ("picks.csv, Zeile 2", "spuren.csv, Zeile 3")),
    "station missing": (drop_line("stationen.csv", 16), {}, ("picks.csv, Zeile 2", "Empfänger 102")),
    "offset": (edit("picks.csv", 2, ",2.5", ",9.5"), {}, ("picks.csv, Zeile 2", "OFFSET_M")),
    "not a number": (edit("picks.csv", 5, "1001,", "x,"), {}, ("picks.csv, Zeile 5", "FFID")),
    "file unknown": (edit("spuren.csv", 4, "1001.sgy", "fremd.sgy"), {}, ("spuren.csv, Zeile 4", "fremd.sgy")),
    "station twice": (repeat("stationen.csv", 2), {}, ("stationen.csv, Zeile 66", "Zeile 2")),
    "doubled column": (edit("picks.csv", 1, "UNC_MS", "PICK_TIME_MS"), {}, ("picks.csv, Zeile 1", "PICK_TIME_MS steht doppelt")),
    "line coordinate": (field("stationen.csv", 3, "U_M", "10.60"), {}, ("stationen.csv, Zeile 3", "U_M")),
    "pair twice": (second_pick_of_a_pair, {}, ("picks.csv, Zeile 652", "Stationspaar 101 - 102 steht schon in Zeile 2")),
    "trace zero": (field("spuren.csv", 3, "SPUR", "0"), {}, ("spuren.csv, Zeile 3", "SPUR")),
    "not finite": (field("picks.csv", 4, "PICK_TIME_MS", "nan"), {}, ("picks.csv, Zeile 4", "PICK_TIME_MS ist nicht endlich")),
    "shot with two sources": (field("spuren.csv", 5, "SRC_STATION", "105"), {}, ("spuren.csv, Zeile 5", "FFID 1001", "105")),
}


@pytest.mark.parametrize("name", FAULTS)
def test_f2_violation_stops_without_report(root, tmp_path, capsys, name):
    change, info, message = FAULTS[name]
    folder = tmp_path / "exchange"
    shutil.copytree(root / "exchange", folder)
    change(folder)
    case.seal(folder, **info)
    out = tmp_path / "out"
    out.mkdir()
    (out / "pruefbericht.md").write_text("older report", encoding="utf-8")
    assert run(tmp_path, "out") != 0
    text = capsys.readouterr().err
    for part in message:
        assert part in text, text
    assert not (out / "pruefbericht.md").exists() and not (out / "pruefbericht.json").exists()


def test_f2_doubled_statement_in_the_description(root, tmp_path, capsys):
    shutil.copytree(root / "exchange", tmp_path / "exchange")
    path = tmp_path / "exchange/austausch.json"
    path.write_text(path.read_text(encoding="utf-8").replace('{', '{"zeitnullpunkt_ms": 0,', 1), encoding="utf-8")
    assert run(tmp_path, "out") != 0
    assert "austausch.json: Angabe zeitnullpunkt_ms steht doppelt" in capsys.readouterr().err


@pytest.mark.parametrize("table", ["picks.csv", "stationen.csv", "spuren.csv", "dateien.csv"])
def test_f2_checksum(root, tmp_path, capsys, table):
    shutil.copytree(root / "exchange", tmp_path / "exchange")
    with open(tmp_path / "exchange" / table, "a", encoding="utf-8") as stream:
        stream.write("\n")
    assert run(tmp_path, "out") != 0
    text = capsys.readouterr().err
    assert table in text and "Prüfsumme" in text and not (tmp_path / "out").exists()


def test_f3_f4_shifted_group_is_found_and_its_correction_is_visible(root):
    assert run(root, "f4_before") == 0
    assert result(root, "f4_before")["groups"]["found"] == []
    altered(root, "exchange_f4", shift_group)
    assert run(root, "f4_shifted", folder="exchange_f4", compare="f4_before") == 0
    shifted = result(root, "f4_shifted")
    (group,) = shifted["groups"]["found"]
    assert (group["ffid"], group["channels"], group["src"]) == (1006, [30, 31, 32, 33, 34], 121)
    assert (group["rec"], group["file"], group["traces"]) == ([128, 129, 130, 131, 132], "1006.sgy", [32, 33, 34, 35, 36])
    assert abs(group["shift_ms"] - 12.0) < 2.0
    change = rows(root / "f4_shifted" / "aenderung.csv")
    assert [(r["ART"], r["FFID"], r["CHANNEL"], r["DIFFERENZ_MS"]) for r in change] == [
        ("geändert", "1006", str(c), "12.0") for c in range(30, 35)]
    assert shifted["change"]["picks_sha256_before"] != shifted["change"]["picks_sha256_after"]
    # corrected again: the difference shows the way back, and the first report returns byte for byte
    assert run(root, "f4_back", compare="f4_shifted") == 0
    assert [r["DIFFERENZ_MS"] for r in rows(root / "f4_back" / "aenderung.csv")] == ["-12.0"] * 5
    assert run(root, "f4_after") == 0
    assert snapshot(root / "f4_after") == snapshot(root / "f4_before")


def test_f3_group_towards_the_other_side_and_with_the_other_sign(root):
    def earlier(picks):
        for p in picks:
            if p["FFID"] == "1006" and 8 <= int(p["CHANNEL"]) <= 12:
                p["PICK_TIME_MS"] = f"{float(p['PICK_TIME_MS']) - 12.0:.3f}"

    altered(root, "exchange_f3", earlier)
    assert run(root, "f3_other", folder="exchange_f3") == 0
    (group,) = result(root, "f3_other")["groups"]["found"]
    assert (group["ffid"], group["channels"], group["src"]) == (1006, [8, 9, 10, 11, 12], 121)
    assert (group["rec"], group["direction"]) == ([106, 107, 108, 109, 110], -1)
    assert (group["file"], group["traces"]) == ("1006.sgy", [10, 11, 12, 13, 14])
    assert abs(group["shift_ms"] + 12.0) < 2.0


def late(ms, *channels):
    """Fault: ``ms`` on the given channels of shot 1006 (source 121, channels 24 to 53 towards +u)."""
    def change(picks):
        for p in picks:
            if p["FFID"] == "1006" and int(p["CHANNEL"]) in channels:
                p["PICK_TIME_MS"] = f"{float(p['PICK_TIME_MS']) + ms:.3f}"
    return change


def groups_of(root, name, *changes):
    # the noise alone gives three single jumps at other shots; only shot 1006 is looked at
    altered(root, f"exchange_{name}", lambda picks: [change(picks) for change in changes])
    assert run(root, name, folder=f"exchange_{name}") == 0
    return [(g["channels"], g["note"]) for g in result(root, name)["groups"]["found"]], [
        s for s in rows(root / name / "spruenge.csv") if s["FFID"] == "1006"]


def test_f3_two_groups_do_not_make_a_third_between_them(root):
    found, singles = groups_of(root, "two", late(12.0, *range(30, 35), *range(40, 45)))
    assert found == [([30, 31, 32, 33, 34], "benachbart"), ([40, 41, 42, 43, 44], "benachbart")] and singles == []
    assert {r["HINWEIS"] for r in rows(root / "two/pickgruppen.csv")} == {"benachbart"}
    assert "Kanäle dazwischen" in (root / "two/pruefbericht.md").read_text(encoding="utf-8")


def test_f3_jumps_that_do_not_pair_off_are_marked(root):
    # late from 30 to 34 and again from 40 to the end: three jumps, two readings
    found, singles = groups_of(root, "odd", late(12.0, *range(30, 35), *range(40, 54)))
    assert found == [([30, 31, 32, 33, 34], "mehrdeutig"), ([35, 36, 37, 38, 39], "mehrdeutig")] and singles == []
    assert "Mehrdeutig" in (root / "odd/pruefbericht.md").read_text(encoding="utf-8")


def test_single_jumps_are_listed_with_their_trace(root):
    # known limits of the rule: the end of a side, unequal jumps, a channel without pick beside the group
    found, singles = groups_of(root, "end", late(12.0, *range(30, 54)))
    assert found == [] and [(s["FFID"], s["CHANNEL"], s["REC_STATION"], s["DATEI"], s["SPUR"]) for s in singles] == [
        ("1006", "29", "127", "1006.sgy", "31")]
    assert abs(float(singles[0]["SPRUNG_MS"]) - 12.0) < 2.0
    found, singles = groups_of(root, "unequal", late(20.0, *range(30, 35)), late(12.0, *range(35, 54)))
    assert found == [] and [s["CHANNEL"] for s in singles] == ["29", "34"]
    found, singles = groups_of(root, "gap", late(12.0, *range(30, 35)),
                               lambda picks: picks.remove(next(p for p in picks if p["FFID"] == "1006" and p["CHANNEL"] == "29")))
    assert found == [] and [s["CHANNEL"] for s in singles] == ["34"]


def test_changes_name_new_and_removed_picks(root):
    assert run(root, "whole") == 0
    altered(root, "exchange_less", lambda picks: picks.pop(6))
    assert run(root, "less", folder="exchange_less", compare="whole") == 0
    assert run(root, "more", compare="less") == 0
    for name, kind, empty in (("less", "entfernt", "ZEIT_NEU_MS"), ("more", "neu", "ZEIT_ALT_MS")):
        (row,) = rows(root / name / "aenderung.csv")
        assert (row["ART"], row["FFID"], row["CHANNEL"], row[empty], row["DIFFERENZ_MS"]) == (kind, "1001", "10", "", "")


def medians(root, name, column):
    return [c[column]["median_ms"] for c in result(root, name)["start_model"]["classes"] if c[column]["n"]]


def test_start_residuals_sign_direction_and_warning(root):
    def towards_plus(picks):
        for p in picks:
            if int(p["REC_STATION"]) > int(p["SRC_STATION"]):
                p["PICK_TIME_MS"] = f"{float(p['PICK_TIME_MS']) + 15.0:.3f}"

    altered(root, "exchange_plus", towards_plus)
    assert run(root, "plus", folder="exchange_plus", start=TRUE_START) == 0
    assert all(abs(v - 15.0) < 1.5 for v in medians(root, "plus", "plus")) and all(abs(v) < 1.5 for v in medians(root, "plus", "minus"))
    assert all("plus" in c["warning"] and "minus" not in c["warning"] for c in result(root, "plus")["start_model"]["classes"])
    assert "Startmodell: 5 Offsetklassen über 10 ms" in result(root, "plus")["warnings"]
    # what depends on the direction does not stay with a station
    assert all(abs(float(r["REST_MS"])) < 1.5 for r in rows(root / "plus/stationen_reste.csv"))
    # pick minus computed time minus constant
    assert run(root, "constant", start={**TRUE_START, "constant_c_ms": 5.0}) == 0
    assert all(abs(v + 5.0) < 1.5 for v in medians(root, "constant", "all"))


def test_start_residuals_of_control_group_and_stations(root):
    block = {"111", "112", "113", "136", "137", "138"}

    def change(picks):
        for p in picks:
            ms = (30.0 if {p["SRC_STATION"], p["REC_STATION"]} & block else 0.0) + (9.0 if p["SRC_STATION"] == "121" else 0.0)
            p["PICK_TIME_MS"] = f"{float(p['PICK_TIME_MS']) + ms:.3f}"

    altered(root, "exchange_ctl", change)
    assert run(root, "ctl", folder="exchange_ctl", start=TRUE_START) == 0
    assert all(abs(v - 30.0) < 3.0 for v in medians(root, "ctl", "control")) and all(abs(v) < 3.0 for v in medians(root, "ctl", "rest"))
    rest = {(r["ART"], r["STATION"]): float(r["REST_MS"]) for r in rows(root / "ctl/stationen_reste.csv")}
    assert abs(rest["Quelle", "121"] - 9.0) < 2.0 and abs(rest["Empfänger", "121"]) < 2.0


def test_geometry_signs(root):
    assert run(root, "signs") == 0
    table = {(r["ART"], r["STATION"]): r for r in rows(root / "signs/geometrie.csv")}
    assert float(table["Empfänger", "126"]["QUERABSTAND_M"]) == 4.0          # left of the line, seen towards +u
    # a source 3 m below the ground lies 3 m deeper in the grid
    folder = root / "exchange_deep"
    shutil.copytree(root / "exchange", folder)
    line = 2 + [r["STATION"] for r in rows(folder / "stationen.csv")].index("121")
    field("stationen.csv", line, "TIEFE_M", "3.0")(folder)
    case.seal(folder)
    text = (root / "source/src.dat").read_text(encoding="ascii").split("\n")
    part = text[6].split()
    part[2] = f"{float(part[2]) + 3.0:.4f}"
    text[6] = " ".join(part)
    (root / "source/deep.dat").write_text("\n".join(text), encoding="ascii")
    assert run(root, "deep", folder="exchange_deep", start={**TRUE_START, "sources": "source/deep.dat"}) == 0
    assert run(root, "deep", folder="exchange_deep", start=TRUE_START) != 0


def test_source_and_receiver_of_one_number_apart(root, tmp_path):
    folder = root / "exchange_apart"
    shutil.copytree(root / "exchange", folder)
    stations = rows(folder / "stationen.csv")
    moved = next(r for r in stations if (r["ART"], r["STATION"]) == ("Quelle", "121"))
    moved["X_M"], moved["Y_M"] = f"{float(moved['X_M']) - 10 * case.UY:.2f}", f"{float(moved['Y_M']) + 10 * case.UX:.2f}"
    at = {r["STATION"]: (float(r["X_M"]), float(r["Y_M"])) for r in stations if r["ART"] == "Empfänger"}
    picks = rows(folder / "picks.csv")
    for p in picks:
        if p["SRC_STATION"] == "121":
            x, y = at[p["REC_STATION"]]
            p["OFFSET_M"] = f"{math.hypot(x - float(moved['X_M']), y - float(moved['Y_M'])):.2f}"
    case.write_table(folder / "stationen.csv", stations)
    case.write_table(folder / "picks.csv", picks)
    case.seal(folder)
    assert run(root, "together") == 0 and result(root, "together")["reciprocity"]["farthest"]["distance_m"] == 0.0
    assert run(root, "apart", folder="exchange_apart") == 0
    assert "Gegenrichtungen: Quelle und Empfänger 121 liegen 10.0 m auseinander" in result(root, "apart")["warnings"]


def write_su(path, data, dt):
    with open(path, "wb") as stream:
        for n, x in enumerate(np.asarray(data, dtype="<f4")):
            head = bytearray(240)
            struct.pack_into("<i", head, 12, n + 1)
            struct.pack_into("<HH", head, 114, len(x), round(dt * 1e6))
            stream.write(bytes(head) + x.tobytes())


def test_check_run_levels_noise_and_file_identity(root):
    """A made-up check run: levels 1/r (observed) and 1/r^2 (computed), noise 1 % of the nearest class level."""
    folder = root / "made_up"
    folder.mkdir()
    picks = {(int(p["SRC_STATION"]), int(p["REC_STATION"])): p for p in rows(root / "exchange/picks.csv")}
    dt, t = 0.001, 0.001 * (np.arange(500) + 1)
    lines = ["shot,receiver,offset_m,kinematic_ms,M1_ms,M2_deg,M3,M4_ms,same_phase"]
    for shot, k in enumerate(case.CHECK_SHOTS, 1):
        seen, made = np.zeros((case.NSTATION, 500)), np.zeros((case.NSTATION, 500))
        for r in range(case.NSTATION):
            if r == k:
                continue
            p = picks[case.FIRST + k, case.FIRST + r]
            d = float(p["OFFSET_M"])
            pick = (float(p["PICK_TIME_MS"]) - case.T0_MS) * 1e-3
            late_part = t >= pick - 0.005
            # five times stronger in the 5 samples before the pick: the window must begin 5 ms before it
            seen[r] = np.where(late_part, np.where(t < pick, 500.0, 100.0) / d, 0.04 * (-1.0) ** np.arange(500))
            made[r] = np.where(late_part, 1e4 / d ** 2, 0.0)
            lines.append(f"{shot},{r + 1},{d:.3f},0.0,0.0,0,1.0,0.0,1")
        write_su(folder / f"seen.shot{shot}", seen, dt)
        write_su(folder / f"made.shot{shot}", made, dt)
    (folder / "check_traces.csv").write_text("\n".join(lines) + "\n", encoding="ascii")
    edges = [[0, 25], [25, 50], [50, 200]]
    offsets = np.array([float(line.split(",")[2]) for line in lines[1:]])
    classes = [{"offset_m": e, "n": int(((offsets > e[0]) & (offsets <= e[1])).sum()), "kinematic_median_ms": 0.0, "M2_median_deg": 0.0,
                "same_phase_fraction": 1.0} for e in edges]

    def digest(path):
        return case.hashlib.sha256((root / path).read_bytes()).hexdigest()

    summary = {"inputs": {"sources": {"sha256": digest("source/src_check.dat")}, "receivers": {"sha256": digest("receiver/rec.dat")}},
               "window_s": [0.005, 0.06], "classes": classes}
    case.write_json(folder / "check.json", summary)
    spec = {"output_dir": "made_up", "sources": "source/src_check.dat", "observed": "made_up/seen.shot{shot}",
            "synthetic": "made_up/made.shot{shot}"}
    assert run(root, "levels", start=TRUE_START, check=spec) == 0
    got = result(root, "levels")["check"]
    middle = [np.median(offsets[(offsets > a) & (offsets <= b)]) for a, b in edges]
    for c, d in zip(got["classes"], middle):
        # 1/r and 1/r^2: the median level is the level of the median offset, up to the mean of two neighbours
        assert abs(c["observed_db"] + 20 * math.log10(d / middle[0])) < 0.3 and abs(c["synthetic_db"] + 40 * math.log10(d / middle[0])) < 0.6
        assert abs(c["noise_percent"] / (0.04 * d / math.sqrt((5 * 25 + 60) / 65)) - 1.0) < 0.03
    assert len(got["wave_files"]) == 4 and got["reversed"] == []
    # geometry of another run, and a trace without a pick
    summary["inputs"]["sources"]["sha256"] = digest("source/src.dat")
    case.write_json(folder / "check.json", summary)
    assert run(root, "levels", start=TRUE_START, check=spec) != 0


def test_f5_reciprocity_finds_a_one_sided_phase(root):
    def late(picks):
        for p in picks:
            if int(p["REC_STATION"]) > int(p["SRC_STATION"]) and float(p["OFFSET_M"]) >= 50.0:
                p["PICK_TIME_MS"] = f"{float(p['PICK_TIME_MS']) + 8.0:.3f}"

    assert run(root, "f5_clean") == 0
    classes = result(root, "f5_clean")["reciprocity"]["classes"]
    assert [c["offset_m"][0] for c in classes] == [0, 25, 50, 75, 100] and sum(c["n"] for c in classes) == 78
    assert all(abs(c["median_ms"]) <= 1.0 and not c["warning"] for c in classes)
    altered(root, "exchange_f5", late)
    assert run(root, "f5_late", folder="exchange_f5") == 0
    for c in result(root, "f5_late")["reciprocity"]["classes"]:
        fault = 8.0 if c["offset_m"][0] >= 50 else 0.0
        assert abs(c["median_ms"] - fault) <= 1.0 and c["warning"] == (fault > 0)


def test_f8_control_group_is_fixed_before_the_model_is_read(root, capsys):
    assert run(root, "f8", start={**TRUE_START, "velocity": "model/missing.vs"}) != 0
    assert "missing.vs" in capsys.readouterr().err
    assert not (root / "f8" / "pruefbericht.md").exists() and not (root / "f8" / "pruefbericht.json").exists()
    control = rows(root / "f8" / "kontrolle.csv")
    block = {111, 112, 113, 136, 137, 138}
    assert len(control) == 650
    assert all((r["KONTROLLE"] == "1") == bool({int(r["SRC_STATION"]), int(r["REC_STATION"])} & block) for r in control)
    group = {(r["SRC_STATION"], r["REC_STATION"]): r["KONTROLLE"] for r in control}
    assert all(group.get((b, a), v) == v for (a, b), v in group.items())


def test_export_and_independence_of_the_control_group(root):
    cfg = case.configs(root)
    assert main(["export", str(cfg["export"])]) == 0
    everything, rest = rows(root / "export/picks_alle.csv"), rows(root / "export/picks_ohne_kontrolle.csv")
    picks = rows(root / "exchange/picks.csv")
    assert len(everything) == 650 and 0 < len(rest) < 650
    assert all(abs(float(a["PICK_TIME_MS"]) + case.T0_MS - float(b["PICK_TIME_MS"])) < 1e-6 for a, b in zip(everything, picks))
    assert len(rows(root / "export/picks_pruefrechnung.csv")) == 100
    for name, independent in (("picks_ohne_kontrolle.csv", True), ("picks_alle.csv", False), (None, False)):
        start = dict(TRUE_START, **({"built_from": f"export/{name}"} if name else {}))
        assert run(root, "independence", start=start) == 0
        r = result(root, "independence")
        assert r["start_model"]["control"]["independent"] is independent
        assert ("Kontrollgruppen am Startmodell nicht unabhängig" in r["warnings"]) is not independent
    # an empty control group is never independent
    nobody = {"first_station": 0, "period": 1000, "start": 900, "length": 3}
    assert run(root, "independence", start=dict(TRUE_START, built_from="export/picks_alle.csv"), control=nobody) == 0
    r = result(root, "independence")
    assert r["start_model"]["control"]["independent"] is False and "Kontrollgruppe leer" in r["warnings"]
    # a part of the export proves nothing, and a file that export did not write from this folder stops the report
    text = (root / "export/picks_ohne_kontrolle.csv").read_text(encoding="utf-8")
    head, first, second = text.split("\n")[:3]
    for name, body, stops in (("part", f"{head}\n{first}\n", False), ("hand", "FFID,CHANNEL\n1001,4\n", True),
                              ("old_times", text.replace(first, first.replace(",0.5", "9,0.5")), True),
                              ("foreign", text.replace(second, "9" + second), True)):
        (root / f"export/{name}.csv").write_text(body, encoding="utf-8", newline="\n")
        assert (run(root, "independence", start=dict(TRUE_START, built_from=f"export/{name}.csv")) != 0) is stops
        if not stops:
            assert result(root, "independence")["start_model"]["control"]["independent"] is False
    # a stopped export leaves no older files behind
    bad = json.loads(cfg["export"].read_text(encoding="utf-8"))
    assert main(["export", str(case.write_json(root / "bad_export.json", {**bad, "exchange": "nowhere"}))]) != 0
    assert not (root / "export/picks_alle.csv").exists() and not (root / "export/zuordnung.json").exists()


def test_picks_before_time_zero_are_counted_not_fatal(root):
    def early(picks):
        picks[7]["PICK_TIME_MS"] = "20.0"

    altered(root, "exchange_early", early)
    assert run(root, "early", folder="exchange_early") == 0
    counts = result(root, "early")["counts"]
    assert (counts["rows"], counts["used"], counts["before_time_zero"]) == (650, 649, 1)


def test_an_existing_report_is_kept_without_overwrite(root, capsys):
    assert run(root, "keep") == 0
    before = snapshot(root / "keep")
    assert run(root, "keep", overwrite=False) != 0
    assert "overwrite" in capsys.readouterr().err and snapshot(root / "keep") == before


def test_psv_p_folder_is_accepted(root):
    shutil.copytree(root / "exchange", root / "exchange_psv")
    case.seal(root / "exchange_psv", wellenart="PSV-P", komponente="vertikal", hoehenbezug="unbekannt (Test)", unc_art="vereinbart")
    assert run(root, "psv", folder="exchange_psv", start=TRUE_START) == 0
    assert "Vs und Dichte sind Annahmen" in (root / "psv/pruefbericht.md").read_text(encoding="utf-8")
    assert result(root, "psv")["warnings"][:2] == ["Höhenbezug unbekannt",
                                                   "Unsicherheiten sind vereinbarte Richtwerte, nicht gemessen"]
