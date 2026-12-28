"""SH-FENSTER-01, program level (docs/sh_fenster_01_contract.md, section 7).

Case: 32x32 nodes, five shots, six receivers, observed data of a MODE-0 run
with a slow patch (fixture of SH-K8), pick files with the arrival of every
shot.  Limits as fixed in the contract.

G1   (optional, DENISE_FENSTER_BASE_BINARY) runs without a table equal the base
     binary bytewise;
G2   one window in the table equals TIMEWIN 1 in every output file;
G3   J of two and three windows equals the weighted sum of the single runs;
G4   so does the raw gradient;
G5   the raw gradient against central differences of J (Vs, two windows);
G6   an observation window changes no output of an inversion;
G7   the source signal depends on window 1 only;
G8   correlation, energy share and J against an independent calculation from
     seismograms of a separate forward run;
G9   the sum of the report equals J, the counts equal the trace rows;
G10  two processes against one, shot groups against one group;
G11  forbidden input stops before the first iteration and writes nothing;
G12  (extended) the source signal from all windows is found by G7.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from tests.test_sh_k8_shot_parallel import (
    ALL_RECORDS, C, GAIN, NSHOTS, RECEIVERS, SOURCES, _lines, _make_case, _mpirun, _ok, _outputs,
    _parameter, without_bound_count)
from tests.test_sh_s2_data_operators import CELLS, DT, NS, WORKFLOW_HEADER, _direction
from tests.utilities.fwi_gradient import read_su_float_samples
from tests.utilities.psv_p3_records import records_text

NTR = len(RECEIVERS)
FLOOR = 1.0e-3
EARLY = "1 1 -0.010 0.030 20000 0 1000 {} - -"
LATE = "1 2 0.030 0.085 20000 25 1000 {} - -"
MIDDLE = "1 3 0.085 0.100 20000 0 130 {} - -"
COLUMNS = WORKFLOW_HEADER.split()
DEFAULTS = dict(zip(COLUMNS, (
    0.0, 0, 0.0, 20.0, 4, 0, 20000.0, 0.0, 0.0, 0, 1, 1, 1, 0, 0.5, 0.5, 0, 5, 0, 0, 0, 0.1, 0, 0,
    65.0, 1, 1, 0, 0, 0)))
FILTER = {"TIME_FILT": 1, "FC_high": 14.0}


def _row(**values) -> str:
    assert set(values) <= set(COLUMNS)
    return " ".join(str({**DEFAULTS, **values}[c]) for c in COLUMNS)


def _with_picks(case: dict) -> dict:
    """Pick files own_<shot>.dat with the straight-ray arrival of the pulse."""
    root = case["root"]
    for s, (sx, sy) in enumerate(SOURCES, 1):
        if case["readrec"] == 2:
            keep = [i for i in range(NTR) if i != (s - 1) % NTR]
        else:
            keep = range(NTR)
        (root / f"picks/own_{s}.dat").write_text("".join(
            f"{_pick(s, i):.6f}\n" for i in keep), encoding="ascii")
    return case


def _offset(shot: int, i: int) -> float:
    (sx, sy), (x, y) = SOURCES[shot - 1], RECEIVERS[i]
    return math.hypot(sx - x, sy - y)


def _pick(shot: int, i: int) -> float:
    return round(0.060 + _offset(shot, i) / 2000.0, 6)


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory, denise_binary: Path, mpiexec: str) -> dict:
    return _with_picks(_make_case(tmp_path_factory.mktemp("sh_fenster"), denise_binary, mpiexec,
                                  readrec=1))


@pytest.fixture(scope="module")
def readrec2_case(tmp_path_factory: pytest.TempPathFactory, denise_binary: Path,
                  mpiexec: str) -> dict:
    return _with_picks(_make_case(tmp_path_factory.mktemp("sh_fenster_rr2"), denise_binary,
                                  mpiexec, readrec=2))


def _records(scope: int, table: str | None) -> str:
    """Records 146-207 at their defaults, 208 unless table is None."""
    text = records_text(146) + "# record 175 (not used)\nRESERVED_175 =0\n"
    text += f"NKK_SCOPE ={scope}\nNKK_FLOOR =0.0\n"
    if table is None:
        return text
    return text + "".join(f"RESERVED_{k} =0\n" for k in range(178, 208)) + f"SH_WINDOWS_FILE ={table}\n"


def _run(case: dict, tag: str, table: list[str] | None, *, rows=None, itermax: int = 0,
         ranks: int = 1, groups: int = 1, scope: int = 0, record: str | None = None,
         mode: int = 1, picks: str = "picks/own_", modules: bool = False,
         model: str = "model/start", legacy: dict | None = None, binary: Path | None = None):
    """One run; table: rows of the window table, None: no record 208."""
    root = case["root"]
    for name in ("objective", "windows", "window_traces"):
        (root / f"log/misfit.{name}").unlink(missing_ok=True)
    workflow = root / f"wf_{tag}.inp"
    workflow.write_text(WORKFLOW_HEADER + "\n" + "\n".join(rows or [_row()]) + "\n",
                        encoding="ascii")
    if table is not None:
        (root / f"table_{tag}.dat").write_text("# windows\n" + "\n".join(table) + "\n",
                                                encoding="ascii")
        record = record or f"table_{tag}.dat"
    # OPT_PRECOND = 2, A and B need one receiver file for all shots (base rules)
    options = (dict(records={}) if not modules else
               dict(records=ALL_RECORDS, lbfgs=1, precond=2) if case["readrec"] == 1 else
               dict(records={**C, **GAIN}, lbfgs=1, precond=1))
    base = case["legacy"] if modules else {"READREC": case["readrec"]}
    parameter = root / f"{tag}.inp"
    _parameter(parameter, mode=mode, model=model, output=f"model/{tag}", itermax=itermax,
               nprocx=ranks, legacy={**base, "PICKS_FILE": picks, **(legacy or {})}, **options)
    with parameter.open("a", encoding="ascii", newline="\n") as fp:
        fp.write(_records(scope, record))
    return _mpirun(case, parameter, workflow, ranks * groups, binary)


def _objective(case: dict) -> tuple[list[float], float]:
    rows = [ln.split() for ln in (case["root"] / "log/misfit.objective").read_text().splitlines()
            if not ln.startswith("#")]
    assert [r[4] for r in rows] == [str(k) for k in range(1, NSHOTS + 1)] + ["sum"]
    return [float(r[5]) for r in rows[:-1]], float(rows[-1][5])


def _j(case: dict, tag: str, table, **kwargs) -> float:
    _ok(_run(case, tag, table, **kwargs))
    return _objective(case)[1]


def _report(case: dict) -> list[dict]:
    lines = (case["root"] / "log/misfit.windows").read_text().splitlines()
    assert lines[:2] == ["# DENISE SH windows, format 1",
                         "# stage iteration window weight misfit weighted_misfit share traces negative"]
    names = ("stage", "iteration", "window", "weight", "misfit", "weighted", "share", "traces",
             "negative")
    return [dict(zip(names, (float(v) for v in ln.split()))) for ln in lines[2:]]


def _traces(case: dict) -> dict:
    """(stage, iteration, shot, window, trace) -> (offset, correlation, share)."""
    lines = (case["root"] / "log/misfit.window_traces").read_text().splitlines()
    assert lines[:2] == ["# DENISE SH window traces, format 1",
                         "# stage iteration shot window trace offset_m correlation energy_share"]
    rows = [ln.split() for ln in lines[2:]]
    values = {tuple(int(v) for v in r[:5]): tuple(float(v) for v in r[5:]) for r in rows}
    assert len(values) == len(rows)
    return values


def _gradient(case: dict, tag: str) -> dict[str, np.ndarray]:
    return {s: np.fromfile(case["root"] / f"model/{tag}_stage_1_it_1.grad_{s}", "<f4").astype(float)
            for s in ("vs", "rho", "qs")}


def _same_outputs(case: dict, reference: dict, tag: str, *, but=()) -> int:
    got = _outputs(case, tag)
    assert sorted(got) == sorted(reference)
    assert [k for k in reference if reference[k] != got[k] and k not in but] == []
    return len(got)


# G2 --------------------------------------------------------------------------

G2_ROWS = {
    "plain": ({}, None),
    "filter_mute": ({**FILTER, "OFFSET_MUTE": 1, "OFFSETC": 65.0}, None),
    "near_mute": ({"OFFSET_MUTE": 2, "OFFSETC": 30.0}, None),
    "estimated_source": ({**FILTER, "STF_INV": 3, "EPS_STF": 0.01}, None),
    "estimated_near_source": ({**FILTER, "STF_INV": 3, "EPS_STF": 0.01, "OFFSETC_STF": 45.0}, None),
}


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(G2_ROWS))
def test_g2_one_window_equals_timewin_1(case: dict, name: str) -> None:
    columns = G2_ROWS[name][0]
    run = _run(case, f"g2t_{name}", None, itermax=2, modules=True, rows=[
        _row(TIME_WIN=1, **{"TWIN-": 0.010, "TWIN+": 0.033}, **columns)])
    _ok(run)
    reference = _outputs(case, f"g2t_{name}")
    lines = _lines(run.stdout)
    run = _run(case, f"g2w_{name}", ["1 1 -0.010 0.033 20000 0 1000 1 - -"], itermax=2,
               modules=True, rows=[_row(**columns)])
    _ok(run)
    count = _same_outputs(case, reference, f"g2w_{name}")
    kept = [ln for ln in _lines(run.stdout)[0]
            if not ln.startswith(("Exact SH windows", "Exact SH data operators"))]
    assert kept == [ln for ln in lines[0] if not ln.startswith("Exact SH data operators")]
    assert _lines(run.stdout)[1] == lines[1]
    print(f"FENSTER-G2 {name}: {count} files equal")


# G3, G4, G9 ------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("columns", [{}, FILTER], ids=["plain", "filter"])
@pytest.mark.parametrize("weights", [(0.7, 13.0), (1.3, 40.0, 5.5)], ids=["two", "three"])
def test_g3_g4_sum_of_the_single_runs(case: dict, weights, columns: dict) -> None:
    rows = [_row(**columns)]
    lines = [EARLY, LATE, MIDDLE][:len(weights)]
    single, gradients = [], []
    for k, line in enumerate(lines, 1):
        alone = [line.replace(f"1 {k} ", "1 1 ", 1).format(1)]
        single.append(_j(case, f"g3s_{k}", alone, rows=rows))
        assert single[-1] > 1.0e-6
        _ok(_run(case, f"g4s_{k}", alone, rows=rows, itermax=1))
        gradients.append(_gradient(case, f"g4s_{k}"))
    table = [line.format(w) for line, w in zip(lines, weights)]
    got = _j(case, "g3", table, rows=rows)
    # the table holds binary32 weights
    lam = [float(np.float32(w)) for w in weights]
    want = math.fsum(w * j for w, j in zip(lam, single))
    shots, total = _objective(case)
    report = _report(case)
    assert abs(math.fsum(r["weighted"] for r in report) - total) <= 1.0e-12 * total      # G9
    assert abs(math.fsum(r["share"] for r in report) - 1.0) <= 1.0e-12
    for r, j, w in zip(report, single, lam):
        assert (r["stage"], r["iteration"]) == (1, 0) and abs(r["weight"] - w) <= 1.0e-8 * w
        assert abs(r["misfit"] - j) <= 1.0e-12 * j
        assert abs(r["weighted"] - w * j) <= 1.0e-12 * w * j
    assert abs(got - want) <= 1.0e-12 * want
    _ok(_run(case, "g4", table, rows=rows, itermax=1))
    gradient = _gradient(case, "g4")
    errors = {}
    for s, g in gradient.items():
        reference = sum(w * part[s] for w, part in zip(lam, gradients))
        errors[s] = float(np.abs(g - reference).max() / np.abs(reference).max())
        assert np.abs(gradients[1][s]).max() > 0.0
    print(f"FENSTER-G3 rel {abs(got - want) / want:.2e}; G4 {errors}; J {single}")
    # 1e-6 until 2026-12-28, below the binary32 noise of the chain: contract section 7
    assert max(errors.values()) <= 5.0e-6


# G5 --------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("columns", [{}, FILTER], ids=["plain", "filter"])
def test_g5_gradient_against_central_differences(case: dict, columns: dict) -> None:
    """Vs only, a strong and a weak window whose weight makes both count."""
    rows, table = [_row(**columns)], [EARLY.format(8.0), LATE.format(1.0)]
    root = case["root"]
    _ok(_run(case, "g5", table, rows=rows, itermax=1))
    share = [r["share"] for r in _report(case)]
    assert min(share) > 0.1
    direction = np.array(_direction()["vs"])
    slope = float(_gradient(case, "g5")["vs"] @ direction)
    base = np.fromfile(root / "model/start.vs", "<f4").astype(float)
    assert base.size == CELLS
    errors = []
    for eps in (0.2, 0.1):
        values = {}
        for step in (2, 1, -1, -2):
            prefix = root / f"model/g5_{step}"
            (base + step * eps * direction).astype("<f4").tofile(f"{prefix}.vs")
            for s in ("rho", "qs"):
                shutil.copyfile(root / f"model/start.{s}", f"{prefix}.{s}")
            values[step] = _j(case, f"g5d{step}", table, rows=rows, model=f"model/g5_{step}")
        quotient = (8.0 * (values[1] - values[-1]) - (values[2] - values[-2])) / (12.0 * eps)
        errors.append(abs(quotient - slope) / abs(slope))
    print(f"FENSTER-G5 share {share} slope {slope:.5e} errors {errors}")
    assert max(errors) <= 5.0e-3


# G6, G7 ----------------------------------------------------------------------

STF_ROWS = [_row(STF_INV=3, EPS_STF=0.01, **FILTER)]


@pytest.mark.integration
@pytest.mark.parametrize("rows", [[_row(**FILTER), _row(LNORM=2)], STF_ROWS],
                         ids=["two_stages", "estimated_source"])
def test_g6_observation_window_changes_nothing(case: dict, rows) -> None:
    table = [EARLY.format(1), LATE.format(20)]
    _ok(_run(case, "g6a", table, rows=rows, itermax=2, modules=True))
    reference = _outputs(case, "g6a")
    report = _report(case)
    _ok(_run(case, "g6b", table + ["1 3 -0.02 0.1 500 0 1000 0 picks/pick_ -"], rows=rows, itermax=2,
             modules=True))
    count = _same_outputs(case, reference, "g6b")
    extended = _report(case)
    assert [r for r in extended if r["window"] < 3] == report
    observed = [r for r in extended if r["window"] == 3]
    assert len(observed) == 2 and all(r["weighted"] == 0.0 and r["misfit"] > 0.0 for r in observed)
    print(f"FENSTER-G6 {count} files equal")


def _signals(case: dict, tag: str, table, **kwargs) -> bytes:
    _ok(_run(case, tag, table, rows=STF_ROWS, itermax=1, **kwargs))
    raw = (case["root"] / f"model/{tag}_stage_1_it_1.stf").read_bytes()
    assert np.abs(np.frombuffer(raw, "<f4")).max() > 0.0
    return raw


@pytest.mark.integration
def test_g7_source_signal_from_window_1(case: dict) -> None:
    first = _signals(case, "g7a", [EARLY.format(1)])
    assert _signals(case, "g7b", [EARLY.format(3), LATE.format(20)]) == first
    assert _signals(case, "g7c", ["1 1 -0.01 0.085 20000 0 1000 1 - -"]) != first


# G8, G9 ----------------------------------------------------------------------

def _seismograms(case: dict, name: str) -> list[np.ndarray]:
    return [np.array(read_su_float_samples(case["root"] / f"su/{name}_y.su.shot{s}", NTR, NS))
            .reshape(NTR, NS) for s in range(1, NSHOTS + 1)]


KILL = np.zeros((NSHOTS, NTR), int)
KILL[1] = 1                                   # shot 2 has no trace in window 2
KILL[3, 4] = KILL[0, 1] = 1


@pytest.mark.integration
def test_g8_g9_report_against_an_independent_calculation(case: dict) -> None:
    """Three windows with own picks, offset limits, a kill file with an empty
    shot, an end behind the record and a window that some traces reach only
    behind the record.  Synthetics from a separate MODE-0 run in a model with
    Vs reduced by a third, so that some correlations are negative."""
    root = case["root"]
    slow = np.fromfile(root / "model/start.vs", "<f4") * np.float32(2.0 / 3.0)
    slow.astype("<f4").tofile(root / "model/slow.vs")
    for s in ("rho", "qs"):
        shutil.copyfile(root / f"model/start.{s}", root / f"model/slow.{s}")
    # window 3: later picks for the far receivers, partly behind the record
    late_picks = [[round(0.120 + 0.00055 * _offset(s, i), 6) for i in range(NTR)]
                  for s in range(1, NSHOTS + 1)]
    for s, values in enumerate(late_picks, 1):
        (root / f"picks/late_{s}.dat").write_text("".join(f"{v:.6f}\n" for v in values),
                                                   encoding="ascii")
    (root / "picks/kill.dat").write_text("\n".join(" ".join(map(str, r)) for r in KILL) + "\n",
                                         encoding="ascii")
    own = [[_pick(s, i) for i in range(NTR)] for s in range(1, NSHOTS + 1)]
    windows = [(-0.010, 0.030, 20000.0, 0.0, 1000.0, 0.8, own, None),
               (0.030, 0.085, 20000.0, 28.0, 90.0, 6.0, own, KILL),
               (0.005, 0.030, 5000.0, 20.0, 170.0, 0.0, late_picks, None)]
    table = ["1 1 -0.010 0.030 20000 0 1000 0.8 - -",
             "1 2 0.030 0.085 20000 28 90 6 picks/own_ picks/kill.dat",
             "1 3 0.005 0.030 5000 20 170 0 picks/late_ -"]
    run = _run(case, "g8", table, model="model/slow")
    _ok(run)
    _, total = _objective(case)
    report, got = _report(case), _traces(case)
    forward = _run(case, "g8f", None, mode=0, model="model/slow",
                   legacy={"SEIS_FILE_VY": "su/slow_y.su"})
    assert forward.returncode == 0, forward.stdout[-3000:]
    synthetic, observed = _seismograms(case, "slow"), _seismograms(case, "observed")

    dt, t = float(np.float32(DT)), np.arange(1, NS + 1) * float(np.float32(DT))
    want, j, negative, cut, outside = {}, [], [0, 0, 0], [0, 0, 0], [0, 0, 0]
    for v, (start, end, flank, near, far, weight, picks, kill) in enumerate(windows):
        start, end, weight = (float(np.float32(x)) for x in (start, end, weight))
        for s in range(NSHOTS):
            pairs = {}
            for i in range(NTR):
                offset = _offset(s + 1, i)
                if not near <= offset < far or (kill is not None and kill[s, i]):
                    continue
                lo = float(np.float32(picks[s][i])) + start
                hi = float(np.float32(picks[s][i])) + end
                if not np.any((t[1:] >= lo) & (t[1:] <= hi)):
                    outside[v] += 1
                    continue
                cut[v] += hi > NS * dt
                gap = np.maximum(np.maximum(lo - t, t - hi), 0.0)
                w = np.exp(-flank * gap ** 2)[1:]
                pairs[i] = (w * synthetic[s][i, 1:], w * observed[s][i, 1:],
                            float(np.sum(observed[s][i, 1:] ** 2)))
            if not pairs:
                continue
            eps = FLOOR * np.mean([np.linalg.norm(b) for _, b, _ in pairs.values()])
            for i, (a, b, energy) in pairs.items():
                c = float(a @ b / (math.sqrt(a @ a + eps ** 2) * np.linalg.norm(b)))
                want[(1, 0, s + 1, v + 1, i + 1)] = (_offset(s + 1, i), c, float(b @ b) / energy)
                negative[v] += c < 0.0
                if weight:
                    j.append(weight * (1.0 - c))
    assert cut[2] > 0 and outside[2] > 0 and not any(k[2] == 2 and k[3] == 2 for k in want)
    assert sum(negative) > 0
    assert sorted(got) == sorted(want)
    worst = [max(abs(got[k][q] - want[k][q]) for k in want) for q in range(3)]
    print(f"FENSTER-G8 offset {worst[0]:.1e} correlation {worst[1]:.1e} share {worst[2]:.1e} "
          f"J {total:.6e} rel {abs(total - math.fsum(j)) / total:.1e} negative {negative} "
          f"cut {cut} outside {outside}")
    assert worst[0] <= 1.0e-4 and max(worst[1:]) <= 1.0e-6
    assert abs(total - math.fsum(j)) <= 1.0e-6 * total
    for v, r in enumerate(report):                                                      # G9
        mine = [value for key, value in got.items() if key[3] == v + 1]
        assert r["traces"] == len(mine) and r["negative"] == negative[v]
        assert abs(r["misfit"] - math.fsum(1.0 - c for _, c, _ in mine)) <= 1.0e-12 * r["misfit"]
    assert abs(math.fsum(r["weighted"] for r in report) - total) <= 1.0e-12 * total
    lines = [ln for ln in run.stdout.splitlines() if ln.startswith("Exact SH windows: stage 1")]
    assert len(lines) == 3
    assert "shots_without_trace 1 " in lines[1]
    assert lines[2].endswith(f"cut_at_record_end {cut[2]} outside_record {outside[2]}")


@pytest.mark.integration
def test_reports_of_several_stages(case: dict) -> None:
    """A stage without rows writes no report rows; the trace file belongs to
    the first iteration of every stage."""
    table = [EARLY.format(1), "3 1 0.03 0.085 20000 25 1000 1 - -", "3 2 -0.01 0.03 20000 0 60 0 - -"]
    run = _run(case, "stages", table, rows=[_row(), _row(LNORM=2), _row(**FILTER)], itermax=2)
    _ok(run)
    rows = [(r["stage"], r["iteration"], r["window"]) for r in _report(case)]
    assert rows == [(1, 1, 1), (1, 2, 1), (3, 1, 1), (3, 1, 2), (3, 2, 1), (3, 2, 2)]
    assert {k[:2] for k in _traces(case)} == {(1, 1), (3, 1)}
    misfit = [ln.split() for ln in (case["root"] / "log/misfit").read_text().splitlines() if ln.strip()]
    assert len(misfit) == 6 and all(float(r[6]) < float(r[4]) for r in misfit)
    for r in _report(case):
        if r["weight"] and r["iteration"] == 1:
            logged = float(misfit[int(2 * (r["stage"] - 1))][4])
            assert abs(r["weighted"] - logged) <= 1.0e-6 * logged


@pytest.mark.integration
def test_stage_without_rows_is_unchanged(case: dict) -> None:
    """Rows for stage 2 only: every file of stage 1 equals the run without a
    table (contract section 1)."""
    rows = [_row(LNORM=2, OFFSET_MUTE=1, **FILTER), _row(**FILTER)]
    first = {}
    for tag, table in (("rest_a", None), ("rest_b", [EARLY.format(1).replace("1 1", "2 1", 1),
                                                     LATE.format(20).replace("1 2", "2 2", 1)])):
        _ok(_run(case, tag, table, rows=rows, itermax=2, modules=True))
        first[tag] = {k: v for k, v in _outputs(case, tag).items() if "stage_1" in k}
    assert len(first["rest_a"]) > 10
    assert first["rest_a"] == first["rest_b"]


# G10 -------------------------------------------------------------------------

@pytest.mark.integration
def test_g10_two_processes(case: dict) -> None:
    table = [EARLY.format(1), LATE.format(20), "1 3 0 0.09 9000 0 1000 0 - -"]
    one = _j(case, "g10a", table, rows=[_row(**FILTER)])
    traces = _traces(case)
    two = _j(case, "g10b", table, rows=[_row(**FILTER)], ranks=2)
    print(f"FENSTER-G10 rel {abs(two - one) / one:.1e}")
    assert abs(two - one) <= 1.0e-6 * one
    other = _traces(case)
    assert sorted(other) == sorted(traces)
    assert max(abs(other[k][1] - traces[k][1]) for k in traces) <= 1.0e-6


@pytest.mark.integration
@pytest.mark.parametrize("readrec", [1, 2])
@pytest.mark.parametrize("rows", [[_row(**FILTER)], STF_ROWS], ids=["given_source", "estimated"])
def test_g10_shot_groups_bitwise(case: dict, readrec2_case: dict, readrec: int, rows) -> None:
    used = case if readrec == 1 else readrec2_case
    root = used["root"]
    counts = [NTR if readrec == 1 else NTR - 1] * NSHOTS
    (root / "picks/kill_g10.dat").write_text("\n".join(
        " ".join("1" if (s, i) in ((0, 2), (3, 0)) else "0" for i in range(n))
        for s, n in enumerate(counts)) + "\n", encoding="ascii")
    table = [EARLY.format(1), LATE.format(20).replace("- -", "picks/own_ picks/kill_g10.dat"),
             "1 3 0 0.09 9000 0 1000 0 - -"]
    runs = {}
    for groups in (1, 2):
        run = _run(used, f"g10g{groups}", table, rows=rows, itermax=2, modules=True, groups=groups)
        _ok(run)
        runs[groups] = (_outputs(used, f"g10g{groups}"), _lines(run.stdout),
                        [(root / f"log/misfit.{n}").read_bytes() for n in ("windows", "window_traces")])
    assert sorted(runs[1][0]) == sorted(runs[2][0])
    assert [k for k in runs[1][0] if runs[1][0][k] != runs[2][0][k]] == []
    assert runs[1][1:] == runs[2][1:]
    assert max(int(ln.split()[4]) for ln in runs[1][2][1].decode().splitlines()[2:]) == counts[0]


# G11 -------------------------------------------------------------------------

TWO = [EARLY.format(1), LATE.format(1)]
REJECTED = {
    "table_missing": (None, dict(record="nowhere.dat"), "the table file nowhere.dat cannot be opened"),
    "two_entries": (None, dict(record="a.dat b.dat"), "the line has more than one entry after '='"),
    "entry_missing": ([TWO[0], TWO[1][:-2]], {}, "line 3 has 9 entries; 10 are required"),
    "stage_missing": ([TWO[0], "2" + EARLY.format(1)[1:]], {}, "stage 2 does not exist"),
    "seven_windows": ([TWO[0], "1 7 0.03 0.05 20000 0 1000 1 - -"], {}, "windows are numbered 1 to 6"),
    "window_gap": ([TWO[0], MIDDLE.format(1)], {}, "numbered 1 to n without gaps"),
    "negative_weight": ([TWO[0], LATE.format(-1)], {}, "weight must be >= 0"),
    "no_positive_weight": ([EARLY.format(0)], {}, "stage 1 needs a window with weight > 0"),
    "from_after_to": (["1 1 0.03 0.01 20000 0 1000 1 - -"], {}, "from must be smaller than to"),
    "lnorm_2": (TWO, dict(rows=[_row(LNORM=2)]), "requires LNORM 5 (configured: 2)"),
    "lnorm_8": (TWO, dict(rows=[_row(LNORM=8, **FILTER)]), "requires LNORM 5 (configured: 8)"),
    "per_shot": (TWO, dict(scope=1), "requires NKK_SCOPE (record 176) 0 (configured: 1)"),
    "timewin": (TWO, dict(rows=[_row(TIME_WIN=1)]), "requires TIMEWIN 0 in the workflow file"),
    "inv_stf_1": (TWO, dict(rows=[_row(STF_INV=1)]), "LNORM = 5 (normalized cross-correlation) "
                  "does not work with INV_STF = 1"),
    "source_from_observation": ([EARLY.format(0), LATE.format(1)], dict(rows=STF_ROWS),
                                "window 1, which needs weight > 0"),
    "source_empty_shot": (["1 1 -0.01 0.03 20000 100 1000 1 - -"], dict(rows=STF_ROWS),
                          "has no trace in window 1 for the source estimation"),
    "overlap": ([TWO[0], "1 2 0.029 0.08 20000 0 1000 1 - -"], {}, "windows 1 and 2 overlap on shot 1"),
    "overlap_second_stage": ([TWO[0], "2 1 0 0.03 20000 0 1000 1 - -", "2 2 0.02 0.05 20000 0 1000 1 - -"],
                             dict(rows=[_row(), _row()]), "stage 2: windows 1 and 2 overlap"),
    "never_a_trace": ([TWO[0], "1 2 0.03 0.08 20000 900 1000 1 - -"], {},
                      "stage 1 window 2 has no trace in any shot"),
    "muted_everywhere": ([TWO[0], "1 2 0.03 0.08 20000 80 1000 1 - -"],
                         dict(rows=[_row(OFFSET_MUTE=1, OFFSETC=70.0)]),
                         "stage 1 window 2 has no trace in any shot"),
    "picks": ([EARLY.format(1).replace("- -", "picks/nowhere_ -")], {},
              "the pick file picks/nowhere_1.dat cannot be read"),
    "kill": ([EARLY.format(1).replace("- -", "- picks/nowhere.dat")], {},
             "the kill file picks/nowhere.dat cannot be opened"),
    "forward_run": (TWO, dict(mode=0), "record 208 (SH_WINDOWS_FILE) must be absent, empty or '-'"),
}


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(REJECTED))
def test_g11_rejected_before_the_first_iteration(case: dict, name: str) -> None:
    table, options, reason = REJECTED[name]
    root = case["root"]
    models = {p.name: p.read_bytes() for p in (root / "model").iterdir() if p.is_file()}
    legacy = {"SEIS_FILE_VY": "su/g11_y.su"} if options.get("mode") == 0 else {}
    run = _run(case, f"g11_{name}", table, itermax=1, legacy=legacy, **options)
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout, run.stdout[-3000:]
    assert reason in run.stdout, run.stdout[-3000:]
    assert "TDFWI ITERATION" not in run.stdout
    assert {p.name: p.read_bytes() for p in (root / "model").iterdir() if p.is_file()} == models
    assert not list((root / "log").glob("misfit*"))


@pytest.mark.integration
def test_g11_two_processes_agree_on_the_stop(case: dict) -> None:
    run = _run(case, "g11_ranks", [TWO[0], "1 2 0.029 0.08 20000 0 1000 1 - -"], ranks=2, itermax=1)
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout
    assert "windows 1 and 2 overlap on shot 1" in run.stdout


@pytest.mark.integration
@pytest.mark.parametrize("record", ["", "-", "   "], ids=["empty", "dash", "blanks"])
def test_record_208_switched_off(case: dict, record: str) -> None:
    """Empty and '-' equal the absent record; also for the forward run."""
    rows = [_row(TIME_WIN=1, **{"TWIN-": 0.01, "TWIN+": 0.03})]
    _ok(_run(case, "off_a", None, rows=rows, itermax=1))
    reference = _outputs(case, "off_a")
    run = _run(case, "off_b", None, rows=rows, itermax=1, record=record)
    _ok(run)
    _same_outputs(case, reference, "off_b")
    assert "Exact SH windows" not in run.stdout
    assert not list((case["root"] / "log").glob("misfit.window*"))
    forward = _run(case, "off_f", None, mode=0, record=record, legacy={"SEIS_FILE_VY": "su/off_y.su"})
    assert forward.returncode == 0, forward.stdout[-2000:]


# G12 -------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.extended
def test_g12_source_signal_from_all_windows_is_found(
        case: dict, repository_root: Path, tmp_path: Path) -> None:
    """The seventh fault: a copy of the program whose source estimation adds
    the weights of the second window must fail G7."""
    for name in ("src", "include", "libcseife"):
        shutil.copytree(repository_root / name, tmp_path / name,
                        ignore=shutil.ignore_patterns(".cuda"))
    (tmp_path / "bin").mkdir()
    path = tmp_path / "src/SH/visco_sh_exact_stf_shot.c"
    text = path.read_text(encoding="ascii")
    old = "(*data_weight)[(size_t)(i - 1) * ns + (n - 1)];"
    assert text.count(old) == 1
    path.write_text(text.replace(old, old[:-1] + " + (visco_sh_exact_windows() != NULL && "
                                 "visco_sh_exact_windows()->count > 1 ? (*data_weight)[(size_t)"
                                 "(nrec_local + i - 1) * ns + (n - 1)] : 0.0);"), encoding="ascii")
    for command in (["make", "-C", str(tmp_path / "libcseife")],
                    ["make", "-j4", "-C", str(tmp_path / "src"), "denise"]):
        done = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert done.returncode == 0, done.stdout[-3000:]
    faulty = tmp_path / "bin/denise"
    first = _signals(case, "g12a", [EARLY.format(1)], binary=faulty)
    assert first == _signals(case, "g12c", [EARLY.format(1)])
    assert _signals(case, "g12b", [EARLY.format(3), LATE.format(20)], binary=faulty) != first


# G1 --------------------------------------------------------------------------

BASE_BINARY = os.environ.get("DENISE_FENSTER_BASE_BINARY")
WINDOW = {"TIME_WIN": 1, "TWIN-": 0.01, "TWIN+": 0.03}
G1_ROWS = {
    "l2": [_row(LNORM=2), _row(LNORM=2, **FILTER)],
    "l2_window": [_row(LNORM=2, **WINDOW), _row(LNORM=2, OFFSET_MUTE=1, **WINDOW, **FILTER)],
    "ncc": [_row(), _row(**FILTER)],
    "ncc_window": [_row(**WINDOW), _row(OFFSET_MUTE=2, OFFSETC=25.0, **WINDOW, **FILTER)],
    "agc": [_row(LNORM=8, **FILTER), _row(LNORM=16, **FILTER)],
    "agc_window": [_row(LNORM=8, **WINDOW, **FILTER)],
    "l2_source": [_row(LNORM=2, STF_INV=3, EPS_STF=0.01, **WINDOW, **FILTER),
                  _row(LNORM=2, STF_INV=1, EPS_STF=0.01, **FILTER)],
    "ncc_source": [_row(STF_INV=3, EPS_STF=0.01, **WINDOW, **FILTER)],
    "agc_source": [_row(LNORM=8, STF_INV=3, EPS_STF=0.01, **FILTER)],
}


@pytest.mark.integration
@pytest.mark.optional_prerequisite
@pytest.mark.skipif(not BASE_BINARY, reason="DENISE_FENSTER_BASE_BINARY (binary of 27fd3c1b) not set")
@pytest.mark.parametrize("ranks,groups", [(1, 1), (2, 1), (1, 2)])
@pytest.mark.parametrize("name", sorted(G1_ROWS))
def test_g1_without_a_table_equal_to_the_base(case: dict, name: str, ranks: int,
                                              groups: int) -> None:
    results = {}
    for which, binary in (("base", Path(BASE_BINARY)), ("new", case["binary"])):
        tag = f"g1_{which}"
        run = _run(case, tag, None, rows=G1_ROWS[name], itermax=2, modules=True, ranks=ranks,
                   groups=groups, binary=binary)
        _ok(run)
        results[which] = (_outputs(case, tag), _lines(without_bound_count(run).stdout))
        _ok(_run(case, tag, None, rows=G1_ROWS[name], ranks=ranks, groups=groups, binary=binary))
        results[which][0]["objective"] = (case["root"] / "log/misfit.objective").read_bytes()
    base, new = results["base"], results["new"]
    assert sorted(base[0]) == sorted(new[0])
    assert [k for k in base[0] if base[0][k] != new[0][k]] == []
    assert base[1] == new[1]
    print(f"FENSTER-G1 {name} ranks {ranks} groups {groups}: {len(new[0])} files equal")
