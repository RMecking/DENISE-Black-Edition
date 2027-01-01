"""Checks V1-V12 of docs/qc_laufvergleich_01_contract.md on small artificial files. No solver runs."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from tools.denise_compare.call import CallError, load_call
from tools.denise_compare.cli import main
from tools.denise_compare.figures import Axes, thin
from tools.denise_compare.measures import NEGLIGIBLE_WEIGHT, VALUES, cells, lagged_correlation, neighbour_ratios, per_shot, trace_measures, window_weights
from tools.denise_compare.report import _median_better, scrub
from tools.denise_compare.runs import RECORDS

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("laufvergleich_reference", Path(__file__).with_name("laufvergleich_reference.py"))
assert SPEC and SPEC.loader
reference = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reference)

NX, NY, DH, DT, COUNT = 24, 12, 1.0, 1.0e-3, 300
SOURCES = [(4.0, 1.0), (10.0, 1.0), (16.0, 1.0), (20.0, 1.0)]
RECEIVERS = [(3.0, 1.0), (7.0, 1.0), (12.0, 1.0), (18.0, 1.0), (22.0, 1.0)]


def _su(path: Path, source: tuple[float, float], receivers: list[tuple[float, float]], data: np.ndarray, *, dt_us: int = 1000, delrt: int = 0) -> None:
    blob = bytearray()
    for place, samples in zip(receivers, data):
        header = bytearray(240)
        struct.pack_into("<h", header, 70, -1000)
        struct.pack_into("<iiii", header, 72, *(round(1000 * value) for value in (*source, *place)))
        struct.pack_into("<h", header, 108, delrt)
        struct.pack_into("<HH", header, 114, len(samples), dt_us)
        blob += header + np.asarray(samples, dtype="<f4").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)


def _deck(path: Path, filler: dict[int, object] = {}, **values: object) -> None:
    base = {
        "MODE": 0, "PHYSICS": 5, "NX": NX, "NY": NY, "DH": DH, "TIME": COUNT * DT, "DT": DT, "QUELLART": 3, "SIGNAL_FILE": "source/signal",
        "TS": 0.1, "FC_SPIKE_1": 0, "FC_SPIKE_2": 0, "ORDER_SPIKE": 2, "LOG": 1, "DATA_DIR": "../obs/line",
        "SOURCE_FILE": "source/all.dat", "MFILE": "model/start", "SEISMO": 1, "READMOD": 1, "NDT": 1, "SEIS_FILE_VY": "su/none", "ITERMAX": 0, "INVMAT1": 1,
        "INV_MOD_OUT": 1, "INV_MODELFILE": "inv/none", "VSUPPERLIM": 900, "VSLOWERLIM": 50, "MISFIT_LOG_FILE": "log/none", "OPT_BOUNDS": 0,
        "NKK_FLOOR": 0.001, "SH_WINDOWS_FILE": "-",
    }
    base.update(values)
    lines = ["# artificial deck"]
    lines += [f"({RECORDS[number]}) = {base[RECORDS[number]]}" if number in RECORDS else f"(FILLER_{number}) = {filler.get(number, 0)}" for number in range(1, 209)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _model(prefix: Path, values: np.ndarray) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    values.T.astype("<f4").tofile(f"{prefix}.vs")


def _pick(source: tuple[float, float], receiver: tuple[float, float]) -> float:
    return 0.05 + math.dist(source, receiver) / 400.0


def _traces(source: tuple[float, float], late: float = 1.0, early: float = 1.0, shift: float = 0.0) -> np.ndarray:
    """Two pulses per receiver; the late one lies 90 ms after the first."""

    times = np.arange(1, COUNT + 1) * DT
    pulse = lambda center, width: (1 - 2 * ((times - center) / width) ** 2) * np.exp(-(((times - center) / width) ** 2))
    return np.array([early * pulse(_pick(source, place) + 0.02 + shift, 0.008) + 0.2 * late * pulse(_pick(source, place) + 0.11 + shift, 0.01) for place in RECEIVERS])


def _with_error(data: np.ndarray, size: float) -> np.ndarray:
    times = np.arange(1, COUNT + 1) * DT
    return data + size * np.sin(2 * np.pi * 45 * times)


class Case:
    """Two runs in one folder; A misses the late pulse partly, B fits better."""

    def __init__(self, root: Path):
        self.root = root
        self.work = root / "work"
        table = "\n".join([str(len(SOURCES))] + [f"{x} 0 {y} 0 20 1 0 1" for x, y in SOURCES]) + "\n"
        (self.work / "source").mkdir(parents=True)
        (self.work / "source" / "all.dat").write_text(table)
        (self.work / "source" / "train.dat").write_text("\n".join(["2", *table.splitlines()[1:3]]) + "\n")
        self.signal("signal", 1.0)
        (root / "obs").mkdir()
        (root / "obs" / "source.dat").write_text(table)
        (root / "obs" / "receiver.dat").write_text("".join(f"{x} {y}\n" for x, y in RECEIVERS))
        for shot, source in enumerate(SOURCES, start=1):
            _su(root / "obs" / f"line_y.su.shot{shot}", source, RECEIVERS, _traces(source))
            (root / "obs" / f"pick_{shot}.dat").write_text("".join(f"{_pick(source, place):.6f}\n" for place in RECEIVERS))
        start = np.full((NY, NX), 300.0)
        true = start.copy()
        true[4:8, 8:14] = 200.0
        _model(self.work / "model" / "start", start)
        _model(self.work / "model" / "true", true)
        self.runs = {"A": self.run("E", start + 0.2 * (true - start), 0.02), "B": self.run("Z", start + 0.7 * (true - start), 0.004)}
        self.call = {
            "format": 1, "title": "Künstlicher Fall", "output": "bericht",
            "observed": {"traces": "obs/line", "sources": "obs/source.dat", "receivers": "obs/receiver.dat", "picks": "obs/pick_"},
            "runs": self.runs, "start_model": "work/model/start", "true_model": "work/model/true", "area_mask": None,
            "windows": [{"name": "früh", "from_s": -0.01, "to_s": 0.06}, {"name": "spät", "from_s": 0.07, "to_s": 0.15}],
            "flank_per_s2": 100000, "offset_classes_m": [0, 6, 30], "filter": None, "max_lag_s": 0.012, "min_snr": None,
            "roles": {"inversion": "1-2", "source": "", "development": "", "final": "3, 4"}, "shot_labels": {"3": "107"},
            "decision": {"measure": "one_minus_c", "min_relative": 0.2, "min_absolute": 0.001, "min_shot_share": 0.75, "min_shots": 2, "model_min_absolute": 0.02},
            "examples": {"shots": [3], "offsets_m": [2, 8]},
        }

    def signal(self, name: str, size: float) -> None:
        for shot in range(1, len(SOURCES) + 1):
            (self.work / "source" / f"{name}_shot_{shot}.dat").write_text(f"0\n{size}\n0\n")

    def run(self, name: str, model: np.ndarray, error: float) -> dict:
        work = self.work
        for stage in (1, 2):
            for iteration in (1, 2):
                _model(work / "inv" / f"F_{name}_stage_{stage}_it_{iteration}", model)
        rows = [f"0.1 0 0.1 0.1 {j} {j - 1} {j - 1} {j} {stage}" for stage, j in ((1, 9.0), (1, 8.0), (2, 5.0), (2, 4.0))]
        (work / "log").mkdir(exist_ok=True)
        (work / "log" / f"misfit_{name}").write_text("\n".join(rows) + "\n")
        out = [" This is program DENISE Black-Edition"] + [f"       FWI-stage {stage} of 2 " for stage in (1, 2)]
        out += [f"Exact SH stage summary: stage {stage} state MAX_ITERATIONS subcase none" for stage in (1, 2)] + ["Total real time of program: 1.0 seconds."]
        (work / f"out_{name}.txt").write_text("\n".join(out) + "\n")
        _deck(work / "par" / f"F_{name}.inp", MODE=1, ITERMAX=2, SOURCE_FILE="source/train.dat", INV_MODELFILE=f"inv/F_{name}", MISFIT_LOG_FILE=f"log/misfit_{name}")
        _deck(work / "par" / f"H_{name}.inp", MFILE=f"inv/F_{name}_stage_2_it_2", SEIS_FILE_VY=f"su/H_{name}_y.su")
        for shot, source in enumerate(SOURCES, start=1):
            self.synthetic(name, shot, _with_error(_traces(source), error * (1 + 0.1 * shot)))
        return {"name": name, "folder": "work", "fwi": f"par/F_{name}.inp", "stdout": f"out_{name}.txt", "workflow": None, "model": None,
                "forward": f"par/H_{name}.inp", "evaluation": None}

    def synthetic(self, name: str, shot: int, data: np.ndarray, receivers: list[tuple[float, float]] = RECEIVERS, **header: int) -> None:
        _su(self.work / "su" / f"H_{name}_y.su.shot{shot}", SOURCES[shot - 1], receivers, data, **header)

    def compare(self) -> tuple[int, dict]:
        path = self.root / "vergleich.json"
        path.write_text(json.dumps(self.call), encoding="utf-8")
        code = main([str(path)])
        result = self.root / self.call["output"] / "ergebnis.json"
        return code, json.loads(result.read_text(encoding="utf-8")) if result.is_file() else {}

    def rows(self) -> dict[tuple[int, int, str], dict[str, str]]:
        with (self.root / "bericht" / "spuren.csv").open(encoding="utf-8", newline="") as stream:
            return {(int(row["schuss"]), int(row["empfaenger"]), row["fenster"]): row for row in csv.DictReader(stream)}

    def report(self) -> str:
        return (self.root / "bericht" / "bericht.html").read_text(encoding="utf-8")


@pytest.fixture
def case(tmp_path: Path) -> Case:
    return Case(tmp_path)


def _tree(folder: Path) -> dict[str, str]:
    return {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.rglob("*")) if path.is_file()}


def _refused(case: Case, *words: str) -> None:
    code, result = case.compare()
    assert code == 1
    assert result["data"]["verdict"] == "nicht auswertbar"
    reasons = " ".join(result["data"]["reasons"])
    assert all(word in reasons for word in words), reasons
    assert not result["cells"]


def test_complete_comparison_names_the_better_run(case: Case) -> None:
    code, result = case.compare()
    assert code == 0
    assert result["headline"] == "Vergleich mit Wellenformen"
    assert result["data"]["verdict"] == "B" and result["model"]["verdict"] == "B"
    assert result["data"]["deciding_role"] == "final"
    assert result["model"]["errors"] == pytest.approx({"A": 0.8, "B": 0.3}, abs=1e-6)
    assert [run["status"] for run in result["runs"].values()] == ["vollständig"] * 2
    assert result["runs"]["A"]["history"][-1] == {"stage": 2, "iteration": 2, "j_before": 4, "j_after": 3}
    report = case.report()
    for heading in ("1 · Urteil", "2 · Eingang", "3 · Wellenformen", "4 · Verlauf und Modell", "Was dagegen spricht", "3 (Feld 107)"):
        assert heading in report


def test_v1_forward_run_of_the_other_model_is_refused(case: Case) -> None:
    case.runs["A"]["forward"] = "par/H_Z.inp"
    _refused(case, "Lauf A", "inv/F_Z_stage_2_it_2", "inv/F_E_stage_2_it_2")


def test_v1_copy_with_identical_bytes_is_accepted(case: Case) -> None:
    (case.work / "model" / "copy.vs").write_bytes((case.work / "inv" / "F_E_stage_2_it_2.vs").read_bytes())
    for suffix in ("rho", "qs"):
        (case.work / "model" / f"copy.{suffix}").write_bytes(b"0000")
        (case.work / "inv" / f"F_E_stage_2_it_2.{suffix}").write_bytes(b"0000")
    _deck(case.work / "par" / "H_E.inp", MFILE="model/copy", SEIS_FILE_VY="su/H_E_y.su")
    assert case.compare()[0] == 0
    (case.work / "model" / "copy.rho").write_bytes(b"0001")
    _refused(case, "model/copy")


def test_v2_repeated_receiver_is_refused(case: Case) -> None:
    data = _traces(SOURCES[2])
    case.synthetic("E", 3, data, [RECEIVERS[0], RECEIVERS[0], *RECEIVERS[2:]])
    _refused(case, "Lauf A, Schuss 3", "x = 3 m", "mehrfach", "fehlen", "x = 7 m")


def test_v2_order_in_the_file_does_not_matter(case: Case) -> None:
    case.compare()
    before = case.rows()
    data = _with_error(_traces(SOURCES[2]), 0.02 * 1.3)
    case.synthetic("E", 3, data[::-1], RECEIVERS[::-1])
    assert case.compare()[0] == 0
    assert case.rows() == before


@pytest.mark.parametrize("change", ["interval", "count", "start"])
def test_v3a_other_time_axis_is_refused(case: Case, change: str) -> None:
    data = _traces(SOURCES[1])
    header = {"interval": {"dt_us": 500}, "count": {}, "start": {"delrt": 10}}[change]
    case.synthetic("Z", 2, data[:, :-1] if change == "count" else data, **header)
    _refused(case, "Lauf B, Schuss 2", "Zeitachse")


@pytest.mark.parametrize("samples", [5, -5])
def test_v3b_shift_is_found_with_its_sign(case: Case, samples: int) -> None:
    for shot, source in enumerate(SOURCES, start=1):
        case.synthetic("Z", shot, _traces(source, shift=samples * DT))
    case.compare()
    assert all(float(row["B_lag_ms"]) == pytest.approx(samples * DT * 1000, abs=0.5) for row in case.rows().values() if row["fenster"] == "früh")


@pytest.mark.parametrize("settings, sample", [(None, 0), ({"low_hz": 5, "high_hz": 60, "order": 4}, -1)])
def test_v3c_sample_outside_the_objective_changes_nothing(case: Case, settings: dict | None, sample: int) -> None:
    case.call["filter"] = settings
    case.call["windows"].append({"name": "alles", "from_s": -1, "to_s": 1})
    case.compare()
    before = case.rows()
    data = _with_error(_traces(SOURCES[2]), 0.02 * 1.3)
    data[:, sample] = 1e6
    case.synthetic("E", 3, data)
    case.compare()
    assert case.rows() == before


def test_v4_reversed_trace_is_the_only_one_reported(case: Case) -> None:
    data = _with_error(_traces(SOURCES[3]), 0.004)
    data[1] *= -1
    case.synthetic("Z", 4, data)
    case.compare()
    assert {key[:2] for key, row in case.rows().items() if "1" in (row["A_polarity_suspect"], row["B_polarity_suspect"])} == {(4, 2)}
    assert "Verdacht auf Umpolung" in case.report()


def test_v5_stopped_run_is_named_incomplete(case: Case) -> None:
    (case.work / "out_E.txt").write_text("       FWI-stage 1 of 2 \n")
    log = case.work / "log" / "misfit_E"
    log.write_text("\n".join(log.read_text().splitlines()[:2]) + "\n")
    _deck(case.work / "par" / "H_E.inp", MFILE="inv/F_E_stage_1_it_2", SEIS_FILE_VY="su/H_E_y.su")
    code, result = case.compare()
    run = result["runs"]["A"]
    assert code == 0 and run["status"] == "unvollständig" and run["last_complete_state"] == "inv/F_E_stage_1_it_2"
    assert any("Schlusszeile" in note for note in run["notes"]) and any("1 von 2 Stufen" in note for note in run["notes"])
    assert "unvollständig" in case.report().split("2 · Eingang")[0]


def test_v5_missing_models_are_reported(case: Case) -> None:
    (case.work / "inv" / "F_E_stage_2_it_2.vs").unlink()
    (case.work / "inv" / "F_Z_stage_1_it_2.vs").unlink()
    _deck(case.work / "par" / "H_E.inp", MFILE="inv/F_E_stage_2_it_1", SEIS_FILE_VY="su/H_E_y.su")
    runs = case.compare()[1]["runs"]
    assert runs["A"]["status"] == "unvollständig" and runs["A"]["last_complete_state"] == "inv/F_E_stage_2_it_1"
    assert runs["B"]["status"] == "vollständig" and any("Stufe 1" in note and "Iteration 2" in note for note in runs["B"]["notes"])


def test_v5_without_standard_output_the_end_is_unknown(case: Case) -> None:
    case.runs["A"]["stdout"] = None
    assert case.compare()[1]["runs"]["A"]["status"] == "unbekannt"


@pytest.mark.parametrize("settings", [None, {"low_hz": 5, "high_hz": 60, "order": 4}])
@pytest.mark.parametrize("measure", ["one_minus_c", "relative_error"])
def test_v6a_independent_calculation_agrees(case: Case, settings: dict | None, measure: str) -> None:
    case.call["filter"] = settings
    case.call["decision"]["measure"] = measure
    _, result = case.compare()
    second = reference.evaluate(case.root / "vergleich.json")
    rows = {key: row for key, row in case.rows().items() if row["zustand"] == "zählt"}
    names = [window["name"] for window in case.call["windows"]]
    assert len(rows) == len(second["traces"]) == len(SOURCES) * len(RECEIVERS) * 2
    for (shot, receiver, window), expected in second["traces"].items():
        row = rows[shot, receiver, names[window]]
        assert float(row["energieanteil"]) == pytest.approx(expected["energy_share"], abs=1e-9)
        for side in "AB":
            for name in ("relative_error", "correlation", "one_minus_c", "rms_ratio", "best_correlation", "lag_ms"):
                assert float(row[f"{side}_{name}"]) == pytest.approx(expected[side][name], abs=1e-9), (shot, receiver, window, side, name)
    assert result["data"]["verdict"] == second["verdict"]


def test_v7_same_call_twice_gives_the_same_bytes(case: Case) -> None:
    case.compare()
    first = _tree(case.root / "bericht")
    case.compare()
    assert _tree(case.root / "bericht") == first and len(first) == 4


@pytest.mark.parametrize("sides", ["A", "B", "AB"])
def test_v8_without_forward_run_there_is_no_judgement_on_the_data(case: Case, sides: str) -> None:
    for side in sides:
        case.runs[side]["forward"] = None
    code, result = case.compare()
    assert code == 1 and result["headline"] == "Vergleich ohne Wellenformen"
    assert result["data"]["verdict"] == "nicht auswertbar" and result["model"]["verdict"] == "B"
    assert [side in " ".join(result["data"]["reasons"]) for side in ("Lauf A", "Lauf B")] == ["A" in sides, "B" in sides]


def test_v8_single_missing_shot_is_refused(case: Case) -> None:
    (case.work / "su" / "H_Z_y.su.shot4").unlink()
    _refused(case, "Lauf B", "Schuss 4", "fehlt")


def test_v8_shot_without_synthetics_in_both_runs_is_only_reported(case: Case) -> None:
    lines = (case.work / "source" / "all.dat").read_text().splitlines()
    (case.work / "source" / "all.dat").write_text("\n".join(["3", *lines[1:4]]) + "\n")
    case.call["decision"]["min_shots"] = 1
    code, result = case.compare()
    assert code == 0 and result["missing_synthetics"] == [4]
    assert {key[0] for key in case.rows()} == {1, 2, 3}


def test_v10_run_folders_stay_untouched(case: Case) -> None:
    before = _tree(case.work), _tree(case.root / "obs")
    case.compare()
    assert (_tree(case.work), _tree(case.root / "obs")) == before


@pytest.mark.parametrize("target", ["work", "work/bericht", "obs/bericht", "fremd"])
def test_v10_output_among_other_files_is_refused(case: Case, target: str) -> None:
    (case.root / "fremd").mkdir()
    (case.root / "fremd" / "notiz.txt").write_text("bleibt")
    before = _tree(case.root)
    case.call["output"] = target
    code, _ = case.compare()
    after = _tree(case.root)
    del after["vergleich.json"]
    assert code == 2 and after == before


def test_v11a_start_model_loses_and_a_run_equals_itself(case: Case) -> None:
    _deck(case.work / "par" / "H_start.inp", MFILE="model/start", SEIS_FILE_VY="su/H_start_y.su")
    for shot, source in enumerate(SOURCES, start=1):
        case.synthetic("start", shot, _with_error(_traces(source), 0.05))
    empty = {"fwi": None, "stdout": None, "workflow": None, "evaluation": None}
    case.runs["A"] = {"name": "Start", "folder": "work", "model": "model/start", "forward": "par/H_start.inp", **empty}
    code, result = case.compare()
    assert code == 0 and result["data"]["verdict"] == "B" and result["model"]["verdict"] == "B"
    case.runs["A"] = case.runs["B"]
    code, result = case.compare()
    assert code == 0 and result["data"]["verdict"] == "nicht unterscheidbar" and result["model"]["verdict"] == "nicht unterscheidbar"
    values = [value for cells in result["cells"].values() for cell in cells for value in cell["differences"].values()]
    assert values and set(values) == {0}


def _opposed(case: Case) -> None:
    for shot, source in enumerate(SOURCES, start=1):
        case.synthetic("E", shot, _traces(source, late=-1.0))
        case.synthetic("Z", shot, _traces(source, early=-1.0))


def test_rule_opposed_cells(case: Case) -> None:
    _opposed(case)
    assert case.compare()[1]["data"]["verdict"] == "gegenläufig"


def test_rule_no_decision_and_too_few_shots(case: Case) -> None:
    decision = case.call["decision"]
    case.call["decision"] = None
    code, result = case.compare()
    assert code == 0 and result["data"]["verdict"] == result["model"]["verdict"] == "keine Rangfolge"
    case.call["decision"] = {**decision, "min_shots": 3}
    code, result = case.compare()
    assert code == 1 and result["data"]["verdict"] == "nicht auswertbar" and "3 Schüsse" in result["data"]["reasons"][0]


def test_rule_roles(case: Case) -> None:
    case.call["roles"] = {"inversion": "1-2", "source": "3-4", "development": "", "final": ""}
    _, result = case.compare()
    assert result["data"]["deciding_role"] == "inversion"
    assert any("keine Vorhersage" in note for note in result["data"]["notes"])
    case.call["roles"] = {"inversion": "", "source": "1-4", "development": "", "final": ""}
    code, result = case.compare()
    assert code == 1 and result["data"]["verdict"] == "nicht auswertbar"


def test_excluded_traces_keep_their_reason(case: Case) -> None:
    data = _traces(SOURCES[0])
    data[2] = 0.0
    _su(case.root / "obs" / "line_y.su.shot1", SOURCES[0], RECEIVERS, data)
    case.call["windows"].append({"name": "danach", "from_s": 5, "to_s": 6})
    case.call["offset_classes_m"] = [0, 6, 17]
    case.call["min_snr"] = {"ratio": 2.0, "noise_s": [-0.04, -0.02]}
    assert case.compare()[0] == 0
    rows = case.rows()
    assert rows[1, 3, "früh"]["zustand"] == "keine gemessene Energie"
    assert rows[1, 5, "früh"]["zustand"] == "außerhalb der Offsetklassen"
    assert rows[1, 1, "danach"]["zustand"] == "Fenster außerhalb der Aufnahme"
    assert rows[1, 1, "früh"]["zustand"] == "zählt"


def test_different_source_signals_are_reported_not_refused(case: Case) -> None:
    case.signal("other", 2.0)
    _deck(case.work / "par" / "H_E.inp", MFILE="inv/F_E_stage_2_it_2", SEIS_FILE_VY="su/H_E_y.su", SIGNAL_FILE="source/other")
    code, result = case.compare()
    assert code == 0 and any("Quellsignale sind verschieden" in note for note in result["data"]["notes"])


def test_evaluation_of_another_model_is_not_shown(case: Case) -> None:
    (case.work / "log" / "ev.objective").write_text("# x\n1 0 60 5 1 2.5\n1 0 60 5 sum 2.5\n")
    _deck(case.work / "par" / "O_E.inp", MODE=1, MFILE="inv/F_E_stage_2_it_2", MISFIT_LOG_FILE="log/ev")
    case.runs["A"]["evaluation"] = "par/O_E.inp"
    assert case.compare()[1]["runs"]["A"]["program_objective"] == {"1": 2.5}
    _deck(case.work / "par" / "O_E.inp", MODE=1, MFILE="inv/F_Z_stage_2_it_2", MISFIT_LOG_FILE="log/ev")
    run = case.compare()[1]["runs"]["A"]
    assert run["program_objective"] is None and any("gehört nicht" in note for note in run["notes"])


def test_call_file_is_checked(case: Case) -> None:
    path = case.root / "vergleich.json"
    for change in (
        {"unbekannt": 1}, {"format": 2}, {"offset_classes_m": [5, 5]}, {"roles": {"inversion": "1", "source": "", "development": "", "final": "1"}},
        {"roles": {"inversion": "1-\u00b2", "source": "", "development": "", "final": ""}},
        {"roles": {"inversion": "\u00b2-3", "source": "", "development": "", "final": ""}},
        {"windows": []}, {"filter": {"low_hz": 0, "high_hz": 0, "order": 4}}, {"true_model": "work/model/fehlt"},
    ):
        path.write_text(json.dumps({**case.call, **change}), encoding="utf-8")
        with pytest.raises(CallError):
            load_call(path)
    del case.call["windows"]
    assert case.compare()[0] == 2


def test_stopped_call_leaves_no_old_report(case: Case) -> None:
    assert case.compare()[0] == 0
    case.call["roles"]["final"] = "3-9"
    code, result = case.compare()
    assert code == 2 and result == {}


def test_deck_with_shifted_records_is_refused(case: Case, capsys: pytest.CaptureFixture[str]) -> None:
    path = case.work / "par" / "H_E.inp"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:9] + ["(EXTRA) = 1.0"] + lines[10:]) + "\n")
    assert case.compare()[0] == 2
    assert "Satz 9 heißt '(EXTRA)', erwartet wird DH" in capsys.readouterr().err


def test_shot_computed_for_one_run_only_is_refused(case: Case) -> None:
    lines = (case.work / "source" / "all.dat").read_text().splitlines()
    (case.work / "source" / "three.dat").write_text("\n".join(["3", *lines[1:4]]) + "\n")
    _deck(case.work / "par" / "H_E.inp", MFILE="inv/F_E_stage_2_it_2", SEIS_FILE_VY="su/H_E_y.su", SOURCE_FILE="source/three.dat")
    _refused(case, "Schuss 4 wurde nur für Lauf B")


@pytest.mark.parametrize("a, b, better", [
    ([1.0] * 4, [0.7] * 4, "B"),
    ([0.7] * 4, [1.0] * 4, "A"),
    ([1.0] * 4, [0.85] * 4, None),  # below the relative minimum
    ([0.02] * 4, [0.012] * 4, None),  # below the absolute minimum
    ([1.0] * 4, [0.5, 0.5, 0.5, 1.1], "B"),  # three of four shots
    ([1.0] * 5, [0.5, 0.5, 0.5, 1.1, 1.1], None),  # three of five shots
    ([0.05] * 4, [0.0393] * 4, "B"),  # 21 % of the larger, 27 % of the smaller value
    ([1.0] * 4, [0.81] * 4, None),  # 19 % of the larger, 23 % of the smaller value: the reference is the other run
    ([0.81] * 4, [1.0] * 4, None),
    ([1.0] * 4, [1.0] * 4, None),
])
def test_rule_each_minimum_counts(a: list[float], b: list[float], better: str | None) -> None:
    rows = [{"shot": shot, "role": "final", "class": 0, "side": "beide", "window": 0, "traces": 3, "energy_share": 0.5,
             "A_one_minus_c": x, "B_one_minus_c": y, "difference_one_minus_c": y - x} for shot, (x, y) in enumerate(zip(a, b))]
    rule = {"min_relative": 0.2, "min_absolute": 0.01, "min_shot_share": 0.75, "min_shots": 4}
    assert [cell["better"] for cell in cells(rows, "final", "one_minus_c", rule)] == [better]


def test_share_of_shots_is_not_lost_by_rounding() -> None:
    rows = [{"shot": shot, "role": "final", "class": 0, "side": "beide", "window": 0, "traces": 3, "energy_share": 0.5,
             "A_one_minus_c": 1.0, "B_one_minus_c": b, "difference_one_minus_c": b - 1.0} for shot, b in enumerate([0.5] * 14 + [1.1] * 11)]
    rule = {"min_relative": 0.2, "min_absolute": 0.01, "min_shot_share": 0.56, "min_shots": 4}  # 0.56 * 25 is above 14 in floating point
    assert [cells(rows, "final", "one_minus_c", {**rule, "min_shot_share": share})[0]["better"] for share in (0.56, 0.57)] == ["B", None]


def _verdict_page(case: Case) -> str:
    return case.report().split("2 · Eingang")[0]


def _forward(case: Case, name: str, filler: dict[int, object] = {}, **values: object) -> None:
    _deck(case.work / "par" / f"H_{name}.inp", filler, **{"MFILE": f"inv/F_{name}_stage_2_it_2", "SEIS_FILE_VY": f"su/H_{name}_y.su", **values})


def _stored_signal(case: Case, model: str, size: float) -> None:
    for shot, source in enumerate(SOURCES, start=1):
        _su(case.work / f"{model}_source_signal.0.su.shot{shot}", source, [source], np.array([[0.0, size, 0.0, 0.0]]))


def _same_signal(result: dict) -> bool | None:
    return next(row["ok"] for row in result["identity"] if row["name"] == "Dasselbe Quellsignal")


def test_source_signal_kinds_follow_the_program(case: Case) -> None:
    assert _same_signal(case.compare()[1]) is True
    case.signal("copy", 1.0)
    _forward(case, "E", SIGNAL_FILE="source/copy")
    result = case.compare()[1]
    assert _same_signal(result) is True and result["forward_differences"] == []
    (case.work / "source" / "signal").write_text("same file for both, not read by the program")
    case.signal("other", 2.0)
    (case.work / "source" / "other").write_text("same file for both, not read by the program")
    _forward(case, "E", SIGNAL_FILE="source/other")
    assert _same_signal(case.compare()[1]) is False
    (case.work / "source" / "other_shot_2.dat").unlink()
    assert _same_signal(case.compare()[1]) is None
    for kind, changed, expected in ((6, {"FC_SPIKE_2": 40}, False), (6, {"ORDER_SPIKE": 4}, False), (7, {"TS": 0.2}, False), (1, {"FC_SPIKE_2": 40}, True), (7, {}, True)):
        _forward(case, "E", QUELLART=kind, **changed)
        _forward(case, "Z", QUELLART=kind)
        assert _same_signal(case.compare()[1]) is expected, (kind, changed)


def test_stored_source_signals(case: Case) -> None:
    _stored_signal(case, "inv/F_E_stage_2_it_2", 1.0)
    _stored_signal(case, "inv/F_Z_stage_2_it_2", 1.0)
    assert _same_signal(case.compare()[1]) is True
    case.signal("other", 2.0)
    _forward(case, "E", SIGNAL_FILE="source/other")
    assert _same_signal(case.compare()[1]) is None  # the files agree, the parameters do not
    _stored_signal(case, "inv/F_E_stage_2_it_2", 2.0)
    assert _same_signal(case.compare()[1]) is False


def test_stored_signal_shared_by_both_forward_runs_proves_nothing(case: Case) -> None:
    case.signal("other", 2.0)
    _stored_signal(case, "inv/F_E_stage_2_it_2", 1.0)
    _deck(case.work / "par" / "H_other.inp", MFILE="inv/F_E_stage_2_it_2", SEIS_FILE_VY="su/H_Z_y.su", SIGNAL_FILE="source/other")
    case.runs["B"] = {**case.runs["A"], "name": "E, anderes Signal", "forward": "par/H_other.inp"}
    _, result = case.compare()
    assert _same_signal(result) is False and any("Quellsignale sind verschieden" in note for note in result["data"]["notes"])


def test_forward_runs_with_other_physics_are_named_on_the_first_page(case: Case) -> None:
    assert case.compare()[1]["forward_differences"] == []
    _forward(case, "Z", {28: 1, 3: 4})
    _, result = case.compare()
    assert [item["name"] for item in result["forward_differences"]] == ["FILLER_3 (Satz 3)", "FILLER_28 (Satz 28)"]
    notes = " ".join(result["data"]["notes"])
    assert "nicht nur im Modell" in notes and "Lauf B: Die Vorwärtsrechnung rechnet nicht wie die FWI. FILLER_28 (Satz 28): FWI 0, vorwärts 1" in notes
    assert "FILLER_28 (Satz 28)" in _verdict_page(case)


@pytest.mark.parametrize("number", [116, 117, 118, 119])
def test_other_conversion_of_q_is_named_even_if_both_forward_runs_share_it(case: Case, number: int) -> None:
    for name in ("E", "Z"):
        _deck(case.work / "par" / f"F_{name}.inp", {number: 1}, MODE=1, ITERMAX=2, SOURCE_FILE="source/train.dat", INV_MODELFILE=f"inv/F_{name}", MISFIT_LOG_FILE=f"log/misfit_{name}")
    _, result = case.compare()
    assert result["forward_differences"] == []
    for side in "AB":
        assert f"Lauf {side}: Die Vorwärtsrechnung rechnet nicht wie die FWI. FILLER_{number} (Satz {number}): FWI 1, vorwärts 0" in " ".join(result["data"]["notes"])


def test_absent_optional_records_and_other_spelling_are_no_difference(case: Case) -> None:
    path = case.work / "par" / "H_Z.inp"
    lines = path.read_text().splitlines()[:178]
    path.write_text("\n".join(lines).replace("(DH) = 1.0", "(DH) = 1") + "\n")
    assert case.compare()[1]["forward_differences"] == []


def test_deck_names_may_hold_an_equals_sign(case: Case) -> None:
    path = case.work / "par" / "H_E.inp"
    path.write_text(path.read_text().replace("(MODE) = 0", "(forward_modelling_only=0;FWI=1;RTM=2)_(MODE) = 0"))
    assert case.compare()[0] == 0


def test_first_page_gives_the_true_reason(case: Case) -> None:
    for shot, source in enumerate(SOURCES, start=1):
        case.synthetic("E", shot, _traces(source, late=-1.0))
        case.synthetic("Z", shot, _with_error(_traces(source), 0.0001))
    case.call["decision"]["min_absolute"] = 0.001
    _, result = case.compare()
    assert result["data"]["verdict"] == "B"
    page = _verdict_page(case)
    assert "Fenster früh: Im Median der Unterschiede je Schuss ist A um" in page and "statt mindestens 0,001" in page
    case.call["offset_classes_m"] = [0, 15, 30]  # only shot 4 has a receiver beyond 15 m
    case.call["decision"]["min_shots"] = 2
    case.compare()
    page = _verdict_page(case)
    assert "2 von 4 Verbindungen aus Offsetklasse und Fenster zählen nicht: weniger als 2 Schüsse" in page
    assert "Zählt nicht: 1 statt mindestens 2 Schüsse" in page


def test_undecided_page_says_what_was_missing(case: Case) -> None:
    case.call["decision"]["min_absolute"] = 5.0
    _, result = case.compare()
    assert result["data"]["verdict"] == "nicht unterscheidbar"
    page = _verdict_page(case)
    assert "Die größten Unterschiede" in page and "statt mindestens 5" in page and "nicht, dass die Läufe gleich sind" in page
    largest = max(result["cells"]["final"], key=lambda cell: abs(cell["median_difference"]))
    assert f"Im Median der Unterschiede je Schuss ist {'B' if largest['median_difference'] < 0 else 'A'} um" in page.split("Die größten Unterschiede")[1].split("</li>")[0]


def test_missing_share_of_shots_is_named(case: Case) -> None:
    case.call["roles"] = {"inversion": "", "source": "", "development": "", "final": "1-4"}
    case.call["windows"] = [{"name": "spät", "from_s": 0.07, "to_s": 0.15}]
    case.call["offset_classes_m"] = [0, 30]
    for shot, source in enumerate(SOURCES, start=1):
        case.synthetic("E", shot, _with_error(_traces(source), 0.02))
        case.synthetic("Z", shot, _traces(source) if shot < 3 else _with_error(_traces(source), 0.021))
    _, result = case.compare()
    assert result["data"]["verdict"] == "nicht unterscheidbar"
    assert "nur in 2 von 4 Schüssen besser" in _verdict_page(case)


@pytest.mark.parametrize("truth", [True, False])
def test_nothing_against_the_better_run(case: Case, truth: bool) -> None:
    if not truth:
        case.call["true_model"] = None
    case.compare()
    page = _verdict_page(case)
    assert "ist A im Median der Unterschiede je Schuss besser." in page and ("Auch der Modellfehler" in page) is truth


def test_synthetics_that_are_all_zero_are_refused(case: Case) -> None:
    case.synthetic("E", 3, np.zeros((len(RECEIVERS), COUNT)))
    _refused(case, "Lauf A, Schuss 3", "sind 0")


def test_reversed_or_weak_synthetics_are_named_on_the_first_page(case: Case) -> None:
    for shot, source in enumerate(SOURCES, start=1):
        case.synthetic("E", shot, -_with_error(_traces(source), 0.02))
        case.synthetic("Z", shot, 1e-3 * _traces(source))
    _, result = case.compare()
    notes = " ".join(result["data"]["notes"])
    assert "Lauf A: Verdacht auf Umpolung bei 100 %" in notes and "Lauf B: sehr schwache Synthetik bei 100 %" in notes
    rows = case.rows().values()
    assert {row["B_weak_synthetic"] for row in rows} == {"1"} and {row["A_weak_synthetic"] for row in rows} == {"0"}


@pytest.mark.parametrize("name", ["inv/F_E_stage_2_it_2", "model/true", "model/start"])
def test_models_with_invalid_values_are_not_judged(case: Case, name: str) -> None:
    values = np.fromfile(case.work / f"{name}.vs", dtype="<f4")
    values[5] = np.nan
    values.tofile(case.work / f"{name}.vs")
    code, result = case.compare()
    assert code == 0 and result["model"]["verdict"] == "nicht bestimmt" and "keine Zahlen" in result["model"]["reasons"][0]


def test_filter_corner_above_half_the_sampling_rate_is_a_call_error(case: Case, capsys: pytest.CaptureFixture[str]) -> None:
    case.call["filter"] = {"low_hz": 0, "high_hz": 500, "order": 4}
    assert case.compare() == (2, {})
    assert "halben Abtastfrequenz" in capsys.readouterr().err


def test_damaged_reports_of_the_program_are_skipped(case: Case) -> None:
    (case.work / "log" / "misfit_E.windows").write_text("1 1 1 x\n")
    (case.work / "log" / "ev.objective").write_text("1 0 60\n")
    _deck(case.work / "par" / "O_E.inp", MODE=1, MFILE="inv/F_E_stage_2_it_2", MISFIT_LOG_FILE="log/ev")
    case.runs["A"]["evaluation"] = "par/O_E.inp"
    code, result = case.compare()
    assert code == 0 and sum("beschädigt" in note for note in result["runs"]["A"]["notes"]) == 2


def test_fault_of_the_tool_is_no_finished_report(case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    assert case.compare()[0] == 0
    monkeypatch.setattr("tools.denise_compare.report._csv", lambda rows: rows[10**6])
    assert case.compare() == (2, {})


@pytest.mark.parametrize("fault", [False, True])
def test_result_file_that_cannot_be_removed_ends_the_call(case: Case, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fault: bool) -> None:
    assert case.compare()[0] == 0
    unlink, held = Path.unlink, [not fault]

    def guarded(path: Path, missing_ok: bool = False) -> None:
        if path.name == "spuren.csv" and held[0]:
            raise PermissionError(13, "in use")
        unlink(path, missing_ok=missing_ok)

    def failing(call: object) -> dict:
        held[0] = True
        (case.root / "bericht" / "spuren.csv").write_text("x")
        raise RuntimeError("fault")

    monkeypatch.setattr(Path, "unlink", guarded)
    if fault:
        monkeypatch.setattr("tools.denise_compare.cli.compare", failing)
    assert case.compare() == (2, {})
    assert "spuren.csv im Ausgabeordner lässt sich nicht löschen" in capsys.readouterr().err
    assert [path.name for path in (case.root / "bericht").iterdir()] == ["spuren.csv"]


def test_closing_line_must_follow_the_last_start(case: Case) -> None:
    path = case.work / "out_E.txt"
    done = path.read_text()
    for start in ("       FWI-stage 1 of 2 \n", " This is program DENISE Black-Edition\n"):
        path.write_text(done + start)
        assert case.compare()[1]["runs"]["A"]["status"] == "unvollständig"
    path.write_text(start + done)
    assert case.compare()[1]["runs"]["A"]["status"] == "vollständig"


def test_log_in_a_file_leaves_the_end_open(case: Case) -> None:
    path = case.work / "out_E.txt"
    path.write_text(path.read_text().replace("Total real time", "Other line"))
    _deck(case.work / "par" / "F_E.inp", MODE=1, ITERMAX=2, SOURCE_FILE="source/train.dat", INV_MODELFILE="inv/F_E", MISFIT_LOG_FILE="log/misfit_E", LOG=0)
    run = case.compare()[1]["runs"]["A"]
    assert run["status"] == "unbekannt" and any("LOG ist nicht 1" in note for note in run["notes"])


def test_model_of_an_earlier_run_is_no_final_state(case: Case) -> None:
    path = case.work / "out_E.txt"
    lines = [line for line in path.read_text().splitlines() if "summary: stage 2" not in line]
    path.write_text("\n".join(lines[:-1] + [" Reached the abort criterion of pro=0.01", lines[-1]]) + "\n")
    run = case.compare()[1]["runs"]["A"]
    assert run["status"] == "unvollständig" and run["last_complete_state"] == "inv/F_E_stage_2_it_1"
    assert any("früheren Lauf" in note for note in run["notes"])


@pytest.mark.parametrize("every, state, status", [(1, "inv/F_E_stage_2_it_1", "unvollständig"), (0, "inv/F_E_stage_2", "vollständig")])
def test_stage_model_after_a_pro_end(case: Case, every: int, state: str, status: str) -> None:
    path = case.work / "out_E.txt"
    path.write_text(path.read_text().replace("Exact SH stage summary: stage 1", " Reached the abort criterion of pro=0.01\nExact SH stage summary: stage 1"))
    _deck(case.work / "par" / "F_E.inp", MODE=1, ITERMAX=2, SOURCE_FILE="source/train.dat", INV_MODELFILE="inv/F_E", MISFIT_LOG_FILE="log/misfit_E", INV_MOD_OUT=every)
    (case.work / "inv" / "F_E_stage_2_it_2.vs").replace(case.work / "inv" / "F_E_stage_2.vs")
    _forward(case, "E", MFILE=state)
    run = case.compare()[1]["runs"]["A"]
    assert (run["last_complete_state"], run["status"]) == (state, status)
    assert any("F_E_stage_2: " in note and "früheren Lauf" in note for note in run["notes"]) is (every == 1)


def test_pro_end_stands_against_the_later_summary(case: Case) -> None:
    path = case.work / "out_E.txt"
    path.write_text(path.read_text().replace("Exact SH stage summary: stage 1", " Reached the abort criterion of pro=0.01\nExact SH stage summary: stage 1").replace("MAX_ITERATIONS", "CONVERGED"))
    run = case.compare()[1]["runs"]["A"]
    assert run["stages"]["2"]["end"] == "PRO-Regel erfüllt" and run["stages"]["1"]["end"] != "PRO-Regel erfüllt"
    assert run["last_complete_state"] == "inv/F_E_stage_2_it_1"


def test_control_shots_in_the_inversion_are_named(case: Case) -> None:
    assert not any("Als Kontrolle" in note for note in case.compare()[1]["data"]["notes"])
    _deck(case.work / "par" / "F_Z.inp", MODE=1, ITERMAX=2, INV_MODELFILE="inv/F_Z", MISFIT_LOG_FILE="log/misfit_Z", DATA_DIR="su/other")
    notes = case.compare()[1]["data"]["notes"]
    assert any(note.startswith("Lauf B: Als Kontrolle") and "(3, 4)" in note for note in notes)
    assert any(note.startswith("Lauf B: Die FWI las ihre Messdaten unter su/other") for note in notes)


def test_other_objective_is_named(case: Case) -> None:
    path = case.work / "out_E.txt"
    path.write_text(path.read_text().replace("Total real", "Exact SH misfit: stage 1 LNORM 8\nTotal real"))
    assert any("LNORM 8" in note for note in case.compare()[1]["data"]["notes"])


def test_role_precedence_and_named_fallback(case: Case) -> None:
    case.call["roles"] = {"inversion": "1-2", "source": "", "development": "3-4", "final": ""}
    assert case.compare()[1]["data"]["deciding_role"] == "development"
    case.call["roles"] = {"inversion": "1", "source": "", "development": "2", "final": "3-4"}
    case.call["decision"]["min_shots"] = 1
    for shot in (3, 4):
        _su(case.root / "obs" / f"line_y.su.shot{shot}", SOURCES[shot - 1], RECEIVERS, np.zeros((len(RECEIVERS), COUNT)))
    data = case.compare()[1]["data"]
    assert data["deciding_role"] == "development"
    assert any("Abschlussprüfung: Kein Schuss dieser Rolle ist auswertbar (3, 4)" in note for note in data["notes"])


def test_lag_at_the_edge_is_marked_and_left_out_of_the_median(case: Case) -> None:
    case.call["max_lag_s"] = 0.004
    case.call["windows"] = [{"name": "früh", "from_s": -0.01, "to_s": 0.06}]
    case.call["offset_classes_m"] = [0, 30]
    shifted, plain = _traces(SOURCES[2], shift=6 * DT), _traces(SOURCES[2], shift=DT)
    case.synthetic("Z", 3, np.vstack([shifted[:3], plain[3:]]))
    case.compare()
    assert [case.rows()[3, receiver, "früh"]["B_lag_at_edge"] for receiver in range(1, 6)] == ["1", "1", "1", "0", "0"]
    with (case.root / "bericht" / "schuesse.csv").open(encoding="utf-8", newline="") as stream:
        row = next(row for row in csv.DictReader(stream) if (row["schuss"], row["seite"]) == ("3", "beide"))
    assert float(row["B_lag_ms"]) == pytest.approx(1.0) and row["B_lag_at_edge"] == "3"


def test_equal_correlations_take_the_smallest_shift() -> None:
    d = np.zeros(200)
    d[100] = 1.0
    u = np.zeros(200)
    u[[92, 103]] = 1.0  # both shifts fit equally well with a window that holds one spike at a time
    result = trace_measures(d, u, np.where(np.abs(np.arange(200) - 100) <= 1, 1.0, 0.0), 1e-3, 10)
    assert result["best_correlation"] == pytest.approx(1.0) and result["lag_ms"] == pytest.approx(3.0)


def test_offset_class_holds_its_lower_edge(case: Case) -> None:
    case.call["offset_classes_m"] = [0, 6, 30]
    case.compare()
    with (case.root / "bericht" / "spuren.csv").open(encoding="utf-8", newline="") as stream:
        found = {(float(row["offset_m"]), row["offsetklasse_m"]) for row in csv.DictReader(stream)}
    assert (6.0, "6-30") in found and (6.0, "0-6") not in found


def test_area_mask_is_read_in_model_order(case: Case) -> None:
    model = np.full((NY, NX), 300.0)
    model[4:8, 8:14] = 200.0
    model[0, NX - 1] = 500.0  # an error of A outside the mask
    _model(case.work / "inv" / "F_E_stage_2_it_2", model)
    mask = np.zeros((NY, NX), dtype=np.uint8)
    mask[4:8, 8:14] = 1
    mask.T.tofile(case.root / "mask.u8")
    case.call["area_mask"] = "mask.u8"
    assert case.compare()[1]["model"]["errors"] == pytest.approx({"A": 0.0, "B": 0.3}, abs=1e-6)


def test_v3a_interval_must_agree_with_the_time_step(case: Case) -> None:
    for shot, source in enumerate(SOURCES, start=1):
        _su(case.root / "obs" / f"line_y.su.shot{shot}", source, RECEIVERS, _traces(source), dt_us=2000)
        for name in ("E", "Z"):
            case.synthetic(name, shot, _traces(source), dt_us=2000)
    _refused(case, "NDT mal DT")


def test_paths_with_spaces_are_shortened() -> None:
    for text, short in (
        ("D:/meine daten/lauf 1/obs", "…/obs"), ("\\\\server\\meine daten\\obs", "…/obs"), ("/srv/daten/obs und", "…/obs und"),
        ("Schüsse 9 / 1 / 0", "Schüsse 9 / 1 / 0"), ("su/obs_V", "su/obs_V"), ("B / A / C", "B / A / C"),
    ):
        assert scrub(text) == short


def _subset(case: Case, name: str, shots: list[int]) -> None:
    """A forward run with its own source list: the program numbers its shots from 1 in the order of that list."""

    lines = (case.work / "source" / "all.dat").read_text().splitlines()
    (case.work / "source" / f"{name}.dat").write_text("\n".join([str(len(shots)), *(lines[shot] for shot in shots)]) + "\n")
    folder = case.work / "su"
    kept = {shot: (folder / f"H_{name}_y.su.shot{shot}").read_bytes() for shot in shots}
    for path in folder.glob(f"H_{name}_y.su.shot*"):
        path.unlink()
    for number, shot in enumerate(shots, start=1):
        (folder / f"H_{name}_y.su.shot{number}").write_bytes(kept[shot])
        signal = case.work / "source" / f"signal_{name}_shot_{number}.dat"
        signal.write_bytes((case.work / "source" / f"signal_shot_{shot}.dat").read_bytes())
    _forward(case, name, SOURCE_FILE=f"source/{name}.dat", SIGNAL_FILE=f"source/signal_{name}")


def test_shot_numbers_follow_the_source_list_of_each_forward_run(case: Case) -> None:
    case.compare()
    before = {key: row for key, row in case.rows().items() if key[0] in (2, 3)}
    case.call["roles"] = {"inversion": "2", "source": "", "development": "", "final": "3"}
    case.call["decision"]["min_shots"] = 1
    (case.work / "source" / "signal_shot_2.dat").write_text("0\n3\n0\n")
    _subset(case, "E", [3, 2])
    _subset(case, "Z", [2, 3])
    code, result = case.compare()
    assert code == 0 and _same_signal(result) is True  # shot 2 has another signal, but the same one in both runs
    assert case.rows() == before


def test_every_second_sample_is_stored(case: Case) -> None:
    case.call["windows"] = [{"name": "früh", "from_s": -0.01, "to_s": 0.06}]
    for shot, source in enumerate(SOURCES, start=1):
        _su(case.root / "obs" / f"line_y.su.shot{shot}", source, RECEIVERS, _traces(source)[:, 1::2], dt_us=2000)
        case.synthetic("E", shot, _with_error(_traces(source), 0.02)[:, 1::2], dt_us=2000)
        case.synthetic("Z", shot, _traces(source, shift=4 * DT)[:, 1::2], dt_us=2000)
    for name in ("E", "Z"):
        _forward(case, name, NDT=2)
        _deck(case.work / "par" / f"F_{name}.inp", MODE=1, ITERMAX=2, SOURCE_FILE="source/train.dat", INV_MODELFILE=f"inv/F_{name}", MISFIT_LOG_FILE=f"log/misfit_{name}", NDT=2)
    assert case.compare()[0] == 0
    assert all(float(row["B_lag_ms"]) == pytest.approx(4.0) for row in case.rows().values())
    second = reference.evaluate(case.root / "vergleich.json")
    for (shot, receiver, _), expected in second["traces"].items():
        assert float(case.rows()[shot, receiver, "früh"]["A_relative_error"]) == pytest.approx(expected["A"]["relative_error"], abs=1e-9)


def test_log_of_a_run_with_a_time_filter_has_eleven_columns(case: Case) -> None:
    path = case.work / "log" / "misfit_E"
    path.write_text("\n".join(f"0.1 0 0.1 0.1 {j} {j - 1} {j - 1} {j} 5.0 20.0 {stage}" for stage, j in ((1, 9.0), (1, 8.0), (2, 5.0), (2, 4.0))) + "\n")
    run = case.compare()[1]["runs"]["A"]
    assert run["status"] == "vollständig"
    assert run["history"] == [{"stage": s, "iteration": i, "j_before": j, "j_after": j - 1} for s, i, j in ((1, 1, 9), (1, 2, 8), (2, 1, 5), (2, 2, 4))]
    path.write_text("0.1 0 0.1 0.1 9 8 8 9 5.0 1\n")
    assert case.compare()[0] == 2


def _measured(shot: int, receiver: int, a: float, b: float, edge: bool = False) -> dict:
    values = lambda value, marked: {**{name: value for name in VALUES}, "lag_at_edge": marked, "polarity_suspect": False, "weak_synthetic": False}
    return {"shot": shot, "role": "final", "class": 0, "side": "links", "window": 0, "receiver": receiver, "status": "zählt", "energy_share": 0.5,
            "A": values(a, edge), "B": values(b, False)}


def test_medians_are_formed_as_the_contract_says() -> None:
    rows = per_shot([_measured(1, 1, 1.0, 0.0), _measured(1, 2, 2.0, 5.0, edge=True), _measured(1, 3, 9.0, 1.0), {**_measured(1, 4, 99.0, 99.0), "status": "Signal zu schwach"}])
    both = next(row for row in rows if row["side"] == "beide")
    assert (both["A_one_minus_c"], both["B_one_minus_c"], both["difference_one_minus_c"], both["traces"]) == (2.0, 1.0, -1.0, 3)
    assert (both["A_lag_ms"], both["B_lag_ms"], both["A_lag_at_edge"]) == (5.0, 0.5, 1)
    shots = [_measured(shot, 1, a, b) for shot, (a, b) in enumerate([(1.0, 0.5), (2.0, 5.0), (9.0, 1.0)], start=1)]
    cell = cells(per_shot(shots), "final", "one_minus_c", None)[0]
    assert (cell["median_A"], cell["median_B"], cell["median_difference"]) == (2.0, 1.0, -0.5)  # not the difference of the medians
    assert (cell["quartile_low"], cell["quartile_high"]) == (-4.25, 1.25)
    assert (cell["shots_B_smaller"], cell["shots_A_smaller"], cell["shots_equal"]) == (2, 1, 0)


def test_model_needs_its_minimum_difference(case: Case) -> None:
    case.call["decision"]["model_min_absolute"] = 0.49
    assert case.compare()[1]["model"]["verdict"] == "B"
    case.call["decision"]["model_min_absolute"] = 0.51
    assert case.compare()[1]["model"]["verdict"] == "nicht unterscheidbar"


def test_signal_to_noise_excludes_only_weak_traces(case: Case) -> None:
    data = _traces(SOURCES[2])
    times = np.arange(1, COUNT + 1) * DT
    pick = _pick(SOURCES[2], RECEIVERS[1])
    data[1] += 0.9 * np.sin(2 * np.pi * 60 * times) * (times < pick - 0.015)
    _su(case.root / "obs" / "line_y.su.shot3", SOURCES[2], RECEIVERS, data)
    case.call["min_snr"] = {"ratio": 2.0, "noise_s": [-0.04, -0.02]}
    _, result = case.compare()
    weak = {key[:2] for key, row in case.rows().items() if row["zustand"] == "Signal zu schwach"}
    assert weak == {(3, 2)} and not case.rows()[3, 2, "früh"]["A_one_minus_c"]
    assert "2-Fache des Rauschens von −40 bis −20 ms" in case.report()
    case.call["min_snr"]["noise_s"] = [-9, -8]
    case.compare()
    assert {row["zustand"] for row in case.rows().values()} == {"Rauschen nicht bestimmbar"}


@pytest.mark.parametrize("run", ["obs", "E"])
def test_samples_that_are_no_numbers_are_refused(case: Case, run: str) -> None:
    data = _traces(SOURCES[2])
    data[1, 7] = np.nan
    if run == "obs":
        _su(case.root / "obs" / "line_y.su.shot3", SOURCES[2], RECEIVERS, data)
    else:
        case.synthetic(run, 3, data)
    _refused(case, "Schuss 3", "keine Zahlen")


@pytest.mark.parametrize("change", [{"MODE": 1}, {"PHYSICS": 1}, {"SEISMO": 0}, {"READMOD": 0}])
def test_other_kind_of_forward_run_is_refused(case: Case, change: dict) -> None:
    _forward(case, "E", **change)
    code, result = case.compare()
    assert code == 1 and result["data"]["verdict"] == "nicht auswertbar" and result["data"]["reasons"]


def test_grids_of_a_and_b_must_agree(case: Case) -> None:
    for prefix, values in (("H", {"MFILE": "inv/F_E_stage_2_it_2", "SEIS_FILE_VY": "su/H_E_y.su"}), ("F", {"MODE": 1, "ITERMAX": 2, "INV_MODELFILE": "inv/F_E", "MISFIT_LOG_FILE": "log/misfit_E"})):
        _deck(case.work / "par" / f"{prefix}_E.inp", DH=1.5, **values)
    _refused(case, "A und B haben verschiedene Gitter")


@pytest.mark.parametrize("shift, refused", [(0.02, True), (0.0, False)])
def test_source_in_the_header_must_be_the_listed_one(case: Case, shift: float, refused: bool) -> None:
    x, y = SOURCES[2]
    _su(case.work / "su" / "H_E_y.su.shot3", (x + shift, y), RECEIVERS, _with_error(_traces(SOURCES[2]), 0.02))
    code, result = case.compare()
    assert (code == 1 and "Quelle bei" in " ".join(result["data"]["reasons"])) if refused else code == 0


@pytest.mark.parametrize("run", ["obs", "E"])
def test_receiver_five_millimetres_away_is_another_place(case: Case, run: str) -> None:
    places = [RECEIVERS[0], (RECEIVERS[1][0] + 0.005, RECEIVERS[1][1]), *RECEIVERS[2:]]
    if run == "obs":
        _su(case.root / "obs" / "line_y.su.shot3", SOURCES[2], places, _traces(SOURCES[2]))
    else:
        case.synthetic(run, 3, _traces(SOURCES[2]), places)
    _refused(case, "Schuss 3", "x = 7")


@pytest.mark.parametrize("floor, weak", [(0.001, "0"), (0.01, "1")])
def test_weak_synthetic_follows_the_floor_of_the_program(case: Case, floor: float, weak: str) -> None:
    for shot, source in enumerate(SOURCES, start=1):
        case.synthetic("E", shot, 0.05 * _traces(source))
    _deck(case.work / "par" / "F_E.inp", MODE=1, ITERMAX=2, SOURCE_FILE="source/train.dat", INV_MODELFILE="inv/F_E", MISFIT_LOG_FILE="log/misfit_E", NKK_FLOOR=floor)
    case.compare()
    assert {row["A_weak_synthetic"] for row in case.rows().values()} == {weak}


def test_report_shows_which_settings_made_it(case: Case) -> None:
    for name in ("E", "Z"):
        (case.work / f"windows_{name}.dat").write_text(f"1 1 -0.02 0.1 1e5 0 100 1 - - # {name}\n")
        _deck(case.work / "par" / f"F_{name}.inp", MODE=1, ITERMAX=2, SOURCE_FILE="source/train.dat", INV_MODELFILE=f"inv/F_{name}", MISFIT_LOG_FILE=f"log/misfit_{name}", SH_WINDOWS_FILE=f"windows_{name}.dat")
    _, first = case.compare()
    checksum = hashlib.sha256((case.root / "vergleich.json").read_bytes()).hexdigest()
    assert first["call"] == {"file": "vergleich.json", "sha256": checksum} and first["settings"] == case.call
    assert checksum in case.report() and checksum[:16] in _verdict_page(case)
    names = set(first["files_sha256"])
    expected = {"Aufruf: vergleich.json", "Lauf A: windows_E.dat", "Lauf A: windows_Z.dat", "Lauf A: source/train.dat", "Lauf A: source/signal_shot_1.dat"}
    assert expected <= names, expected - names
    case.call["decision"]["min_absolute"] = 5.0
    assert case.compare()[1]["call"]["sha256"] != checksum


@pytest.mark.parametrize("change", [{"min_relative": 0, "min_absolute": 0}, {"model_min_absolute": 0}])
def test_rule_without_a_minimum_difference_is_refused(case: Case, change: dict) -> None:
    case.call["decision"].update(change)
    assert case.compare() == (2, {})


def test_one_of_the_two_minima_is_enough(case: Case) -> None:
    case.call["decision"]["min_absolute"] = 0
    assert case.compare()[0] == 0


def test_measure_and_objective_that_do_not_match_are_named(case: Case) -> None:
    path = case.work / "out_E.txt"
    path.write_text(path.read_text().replace("Total real", "Exact SH misfit: stage 1 LNORM 2\nTotal real"))
    note = lambda: [item for item in case.compare()[1]["data"]["notes"] if "Das entscheidende Maß gehört zu" in item]
    assert len(note()) == 1 and re.search("<th[^>]*>LNORM</th>", case.report())
    case.call["decision"]["measure"] = "relative_error"
    assert note() == []


def test_output_in_the_folder_of_the_picks_is_refused(case: Case) -> None:
    (case.root / "picks").mkdir()
    for path in (case.root / "obs").glob("pick_*"):
        path.rename(case.root / "picks" / path.name)
    case.call["observed"]["picks"] = "picks/pick_"
    assert case.compare()[0] == 0
    case.call["output"] = "picks/bericht"
    assert case.compare()[0] == 2 and not (case.root / "picks" / "bericht").exists()


def test_missing_model_after_a_pro_end_names_the_cause(case: Case) -> None:
    path = case.work / "out_E.txt"
    path.write_text(path.read_text().replace("Exact SH stage summary: stage 1", " Reached the abort criterion of pro=0.01\nExact SH stage summary: stage 1"))
    (case.work / "inv" / "F_E_stage_2_it_2.vs").unlink()
    _forward(case, "E", MFILE="inv/F_E_stage_2_it_1")
    assert any("PRO-Regel; dann schreibt das Programm" in note for note in case.compare()[1]["runs"]["A"]["notes"])


@pytest.mark.parametrize("low, high", [(0.05, 0.09), (-0.01, 0.02), (0.17, 0.3)])
def test_lag_search_follows_the_definition(low: float, high: float) -> None:
    random = np.random.default_rng(7)
    d, u, reach = random.standard_normal(200), random.standard_normal(200), 12
    w = window_weights(np.arange(1, 201) * DT, low, high, 1.0e5)
    w[w <= NEGLIGIBLE_WEIGHT] = 0.0
    expected = []
    for lag in range(-reach, reach + 1):
        moved = np.array([u[n + lag] if 0 <= n + lag < 200 else 0.0 for n in range(200)])
        expected.append(np.sum(w * moved * w * d) / np.sqrt(np.sum((w * moved) ** 2) * np.sum((w * d) ** 2)))
    np.testing.assert_allclose(lagged_correlation(w * d, u, w, reach), expected, rtol=0, atol=1e-13)


def test_neighbours_are_the_counting_traces_beside_a_trace() -> None:
    assert neighbour_ratios([1.0, 1.0, 1.0]) == [None] * 3  # two neighbours are too few
    ratios = neighbour_ratios([2.0, None, 4.0, 0.1, 4.0, 4.0, 4.0, 4.0, 100.0])
    assert ratios[1] is None and ratios[3] == pytest.approx(0.1 / 4.0)
    assert ratios[0] == pytest.approx(0.5)  # the first trace has neighbours on one side only; the four next that count
    assert neighbour_ratios([1000.0, 40.0, 30.0, 20.0, 10.0, 51.0, 11.0, 21.0, 31.0, 41.0, 2000.0])[5] == pytest.approx(51.0 / 25.5)  # four on each side
    assert neighbour_ratios([1.0] * 4) == [1.0] * 4  # three neighbours are enough


def test_the_notice_begins_at_a_tenth_of_the_neighbours(case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.denise_compare import compare

    seen = []
    monkeypatch.setattr(compare, "neighbour_ratios", lambda norms: seen.append(neighbour_ratios(norms)) or seen[-1])
    case.compare()
    ratio = seen[4][2]  # shot 3, first window, receiver 3
    for wanted, weak in ((0.099, "1"), (0.101, "0")):
        data = _traces(SOURCES[2])
        data[2] *= wanted / ratio
        _su(case.root / "obs" / "line_y.su.shot3", SOURCES[2], RECEIVERS, data)
        case.compare()
        assert case.rows()[3, 3, "früh"]["schwache_messspur"] == weak


@pytest.mark.parametrize("factor, weak", [(0.01, True), (0.5, False)])
def test_weak_observed_trace_is_named_and_still_counts(case: Case, factor: float, weak: bool) -> None:
    before = case.compare()[1]
    data = _traces(SOURCES[2])
    data[2] *= factor
    _su(case.root / "obs" / "line_y.su.shot3", SOURCES[2], RECEIVERS, data)
    after = case.compare()[1]
    rows = case.rows()
    assert {key for key, row in rows.items() if row["schwache_messspur"] == "1"} == ({(3, 3, "früh"), (3, 3, "spät")} if weak else set())
    assert rows[3, 3, "früh"]["zustand"] == "zählt" and rows[3, 3, "früh"]["A_one_minus_c"]
    assert after["data"] == before["data"] and [cell["traces"] for cell in after["cells"]["final"]] == [cell["traces"] for cell in before["cells"]["final"]]
    assert ("Auffällig schwache Messspuren" in case.report()) is weak
    if weak:
        assert "<td class=n>3</td><td>früh</td><td class=n>1 von 4</td><td class=n>0,01" in case.report() and "3 (Feld 107)" in case.report()


def test_traces_that_do_not_count_are_not_named_weak(case: Case) -> None:
    data = _traces(SOURCES[2])
    data[2] = 0.0
    _su(case.root / "obs" / "line_y.su.shot3", SOURCES[2], RECEIVERS, data)
    case.compare()
    assert case.rows()[3, 3, "früh"]["schwache_messspur"] == "" and "Auffällig schwache" not in case.report()


@pytest.mark.parametrize("low, expected", [(50, (2, 24)), (0, (1, 1))])
def test_grid_points_on_a_bound_and_beyond_are_counted_apart(case: Case, low: int, expected: tuple[int, int]) -> None:
    model = np.full((NY, NX), 300.0)
    if low:
        model[0] = 40.0  # air above the ground, never limited by the program
        model[5, 3:5] = 50.0
    else:
        model[5, 3], model[5, 4] = 0.0, -1.0
    model[6, 3:6], model[7, 3] = 900.0, 901.0
    _model(case.work / "inv" / "F_E_stage_2_it_2", model)
    _deck(case.work / "par" / "F_E.inp", MODE=1, ITERMAX=2, SOURCE_FILE="source/train.dat", INV_MODELFILE="inv/F_E", MISFIT_LOG_FILE="log/misfit_E", VSLOWERLIM=low)
    bounds = case.compare()[1]["model"]["at_bounds"]
    assert (bounds["A"]["at_lower"], bounds["A"]["below_lower"], bounds["A"]["at_upper"], bounds["A"]["above_upper"]) == (*expected, 3, 1)
    assert [bounds["B"][key] for key in ("at_lower", "below_lower", "at_upper", "above_upper")] == [0, 0, 0, 0]
    cells_ = "".join(f"<td class=n>{value}</td>" for value in (low, *expected, 900, 3, 1))
    assert f"<td>A</td>{cells_}" in case.report()
    assert "es verwirft die Änderung und behält den alten Wert" in case.report()


def test_long_lines_are_thinned_without_losing_a_peak() -> None:
    values = np.sin(np.arange(20000) / 700.0)
    values[12345], values[777] = 5.0, -5.0
    kept = thin(np.arange(20000) // 100, values)
    values[[0, 1, 2, -3, -2, -1]] = [0.5, 1.0, 0.0, 0.0, 1.0, 0.5]  # both ends lie between the extremes of their columns
    kept = thin(np.arange(20000) // 100, values)
    assert {0, 777, 12345, 19999} <= set(kept.tolist()) and kept.size <= 2 * 200 + 2 and np.all(np.diff(kept) > 0)
    drawn = {}
    for count in (300, 20000):
        axes = Axes((0, 0, 100, 50), (0.0, 1.0), (-5.0, 5.0))
        axes.line(np.linspace(0, 1, count), values[:count], "#000000")
        drawn[count] = [tuple(map(float, point.split(","))) for point in re.search(r"points='([^']*)'", axes.body[0])[1].split()]
    assert len(drawn[300]) == 300 and len(drawn[20000]) <= 204  # a short line keeps every sample
    assert (min(y for _, y in drawn[20000]), max(y for _, y in drawn[20000])) == (0.0, 50.0)
    gap = values.copy()
    gap[5000] = np.nan
    for xs, ys in ((np.linspace(1, 0, 20000), values), (np.linspace(0, 1, 20000), gap)):  # not rising, or with a gap: nothing is left out
        axes = Axes((0, 0, 100, 50), (0.0, 1.0), (-5.0, 5.0))
        axes.line(xs, ys, "#000000")
        assert len(re.search(r"points='([^']*)'", axes.body[0])[1].split()) == 20000


def test_median_of_the_differences_is_not_mixed_up_with_the_two_medians() -> None:
    sentence = _median_better({"median_difference": -0.0038, "median_A": 0.3611, "median_B": 0.3645}, "B")
    assert sentence == "Im Median der Unterschiede je Schuss ist B um 0,0038 besser (Mediane der Läufe: A 0,3611, B 0,3645)"


def test_the_clear_differences_name_the_median_of_the_differences(case: Case) -> None:
    case.compare()
    assert re.search(r"B ist klar besser: [^<]*; [^<]* ist im Median der Unterschiede je Schuss um [^<]* besser \(Mediane der Läufe: A ", _verdict_page(case))


def test_v12_results_and_public_files_hold_no_private_paths(case: Case) -> None:
    case.compare()
    text = "".join(path.read_text(encoding="utf-8") for path in (case.root / "bericht").iterdir())
    assert str(case.root) not in text and case.root.as_posix() not in text
    files = [*(ROOT / "tools" / "denise_compare").glob("*.py"), ROOT / "docs" / "qc_laufvergleich_01_contract.md", Path(__file__), Path(reference.__file__)]
    pattern = re.compile(r"[A-Za-z]:[\\/](?:Users|home)|/home/|\b[FC]:\\", re.IGNORECASE)
    for path in files:
        body = "\n".join(line for line in path.read_text(encoding="utf-8").splitlines() if "re.compile" not in line)
        assert not pattern.search(body), path.name


@pytest.mark.parametrize("name, state, status", [
    ("F_E_stage_2_it_2", "inv/F_E_stage_2_it_2", "vollständig"),        # the program names the model of the last iteration
    ("F_E_stage_2", "inv/F_E_stage_2_it_1", "unvollständig"),           # another name: the file is not from this run
])
def test_model_named_at_a_pro_end_counts(case: Case, name: str, state: str, status: str) -> None:
    path = case.work / "out_E.txt"
    path.write_text(path.read_text().replace("Exact SH stage summary: stage 1",
        f"Model at the stage end: stage 2 iteration 2 file inv/{name}\n Reached the abort criterion of pro=0.01\nExact SH stage summary: stage 1"))
    _forward(case, "E", MFILE=state)
    run = case.compare()[1]["runs"]["A"]
    assert run["stages"]["2"]["end"] == "PRO-Regel erfüllt"
    assert (run["last_complete_state"], run["status"]) == (state, status)
    assert any("früheren Lauf" in note for note in run["notes"]) is (status == "unvollständig")


def test_stage_model_of_an_earlier_run_does_not_count_beside_a_named_one(case: Case) -> None:
    path = case.work / "out_E.txt"
    path.write_text(path.read_text().replace("Exact SH stage summary: stage 1",
        "Model at the stage end: stage 2 iteration 2 file inv/F_E_stage_2_it_2\n Reached the abort criterion of pro=0.01\nExact SH stage summary: stage 1"))
    (case.work / "inv" / "F_E_stage_2.vs").write_bytes((case.work / "inv" / "F_E_stage_1_it_1.vs").read_bytes())
    run = case.compare()[1]["runs"]["A"]
    assert (run["last_complete_state"], run["status"]) == ("inv/F_E_stage_2_it_2", "vollständig")
    assert any("F_E_stage_2: " in note and "andere Modelldatei" in note for note in run["notes"])


def test_named_model_that_is_missing_is_reported_without_the_old_cause(case: Case) -> None:
    path = case.work / "out_E.txt"
    path.write_text(path.read_text().replace("Exact SH stage summary: stage 1",
        "Model at the stage end: stage 2 iteration 2 file inv/F_E_stage_2_it_2\n Reached the abort criterion of pro=0.01\nExact SH stage summary: stage 1"))
    (case.work / "inv" / "F_E_stage_2_it_2.vs").unlink()
    _forward(case, "E", MFILE="inv/F_E_stage_2_it_1")
    run = case.compare()[1]["runs"]["A"]
    assert run["status"] == "unvollständig"
    assert any("wurde nicht gespeichert" in note for note in run["notes"]) and not any("dann schreibt das Programm" in note for note in run["notes"])
