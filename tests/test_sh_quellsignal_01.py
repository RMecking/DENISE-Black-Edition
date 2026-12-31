"""SH-QUELLSIGNAL-01: equal trace weights (record 209) and lower offset limit
(record 210) of the source estimation of INV_STF 3
(docs/sh_quellsignal_01_contract.md, section 6; limits fixed before the first
run).

Case: fixture of SH-FENSTER-01 (32x32 nodes, five shots, six receivers) with
observed data of the same program, changed as real data are: strong near
traces, one reversed and one nearly empty trace.

by hand  the numerical example of the definition;
G1   without the records, and with both 0, every output is bytewise equal;
     (optional, DENISE_QUELLSIGNAL_BASE_BINARY) also to the previous program;
G2   the signal against an independent dense solution;
G3   the shape of the signal does not depend on the strength of a recorded trace;
G4   traces below the limit do not enter the signal; the limits themselves;
G5   an empty trace is left out, a nearly empty one follows the formula;
G6   true model and clean data: shape and amplitude of the true signal;
G7   the raw gradient against central differences of J with the fixed signal;
G8   the signal is fixed in a stage and estimated again in the next one;
G9   two processes, shot groups;
G10  with a window table the signal belongs to window 1;
G11  forbidden input stops before the first iteration and writes nothing;
G12  (extended) seven faults in copies of the program are found.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

from tests.test_sh_fenster_01 import (  # noqa: F401  (fixtures are used by name)
    EARLY, FILTER, G1_ROWS, LATE, NTR, _gradient, _j, _offset, _pick, _row, _run, _seismograms,
    case, readrec2_case)
from tests.test_sh_k8_shot_parallel import NSHOTS, _lines, _ok, _outputs, without_bound_count
from tests.test_sh_s2_data_operators import (  # noqa: F401
    DT, NS, TIME, _direction, _f32, _filter, _signal_file, harness)
from tests.test_sh_s3_stf import _program_ricker, dense_estimate

EPS_STF = 1.0e-3
NW = int(round(0.5 * TIME / DT))
MIN, MAX = 25.0, 110.0                       # leaves 4 to 6 traces of a shot
SOURCE = {"STF_INV": 3, "EPS_STF": EPS_STF}
WINDOW = {"TIME_WIN": 1, "GAMMA": 2000.0, "TWIN-": 0.02, "TWIN+": 0.05}
LINE = re.compile(r"Exact SH STF: stage (\d+) shot (\d+) STF_TRACE_NORM (\d) STF_OFFSET_MIN (\S+) "
                  r"weakest trace (\d+) strength/median (\S+) amplitude factor (\S+)")
EPS_LINE = re.compile(r"Exact SH STF: stage (\d+) shot (\d+) eps (\S+) traces (\d+) of (\d+)")


def _go(case: dict, tag: str, *, norm=1, low=MIN, table=None, data="su/observed", **kwargs):
    """A run with records 209-210; they follow record 208 in the same text."""
    record = "-" if table is None else f"table_{tag}.dat"
    legacy = {"DATA_DIR": data, **kwargs.pop("legacy", {})}
    return _run(case, tag, table, legacy=legacy,
                record=f"{record}\nSTF_TRACE_NORM ={norm}\nSTF_OFFSET_MIN ={low}", **kwargs)


def _read(case: dict, tag: str, stage: int = 1, it: int = 1, nw: int = NW) -> np.ndarray:
    raw = np.fromfile(case["root"] / f"model/{tag}_stage_{stage}_it_{it}.stf", "<f4")
    assert raw.size == NSHOTS * nw and np.all(np.isfinite(raw))
    return raw.reshape(NSHOTS, nw).astype(float)


def _signal(case: dict, tag: str, rows=None, itermax: int = 1, **kwargs) -> np.ndarray:
    run = _go(case, tag, rows=rows or [_row(OFFSETC_STF=MAX, **SOURCE)], itermax=itermax, **kwargs)
    _ok(run)
    return _read(case, tag)


def _write_data(case: dict, name: str, change) -> str:
    """su/<name>_y.su.shot<k>: observed traces x[shot][trace] changed by
    change(shot 1.., trace 0.., samples)."""
    for s in range(1, NSHOTS + 1):
        raw = bytearray((case["root"] / f"su/observed_y.su.shot{s}").read_bytes())
        size = 240 + 4 * NS
        assert len(raw) == NTR * size
        for i in range(NTR):
            x = np.frombuffer(bytes(raw[i * size + 240:(i + 1) * size]), "<f4").astype(float)
            raw[i * size + 240:(i + 1) * size] = np.asarray(change(s, i, x), "<f4").tobytes()
        (case["root"] / f"su/{name}_y.su.shot{s}").write_bytes(raw)
    return f"su/{name}"


def _real(s: int, i: int, x: np.ndarray) -> np.ndarray:
    """Near traces four times stronger, one reversed, one nearly empty trace
    of each shot, small noise."""
    rng = np.random.default_rng(100 * s + i)
    noise = rng.standard_normal(NS) * np.abs(x).max()
    if i == (s + 2) % NTR:
        return 0.002 * (x + 0.5 * noise)
    y = x * (4.0 if _offset(s, i) < 40.0 else 1.0 + 0.2 * i) + 0.02 * noise
    return -y if i == s % NTR else y


def _impulse(case: dict, harness: Path, tmp: Path, columns: dict, model: str) -> list[np.ndarray]:
    """Traces of a forward run with the (filtered) unit impulse as source."""
    x = [1.0] + [0.0] * (NS - 1)
    if columns.get("TIME_FILT"):
        _, (x,) = _filter(harness, tmp, [x], order=4, fc_high=columns["FC_high"], fc_low=0.0, dt=DT)
    for s in range(1, NSHOTS + 1):
        _signal_file(case["root"] / f"source/unit_shot_{s}.dat", x)
    run = _run(case, "unit", None, mode=0, model=model, legacy={
        "SEIS_FILE_VY": "su/unit_y.su", "QUELLART": 3, "SIGNAL_FILE": "source/unit"})
    assert run.returncode == 0, run.stdout[-3000:]
    return _seismograms(case, "unit")


def _reference(g, d, s: int, columns: dict, *, norm: int, low: float, high: float) -> dict:
    """Section 2 of the contract, written down independently: normalised rows,
    dense normal equations, median amplitude."""
    t = np.arange(1, NS + 1) * _f32(DT)
    w = np.ones((NTR, NS))
    if columns.get("TIME_WIN"):
        for i in range(NTR):
            lo, hi = _f32(_pick(s, i)) - _f32(0.02), _f32(_pick(s, i)) + _f32(0.05)
            w[i] = np.exp(-2000.0 * np.maximum(np.maximum(lo - t, t - hi), 0.0) ** 2)
    if columns.get("TIME_FILT"):
        w[:, -1] = 0.0
    w[:, 0] = 0.0
    return _solve(g, d, w, [low <= _offset(s, i) < high for i in range(NTR)], norm, NW, _f32(EPS_STF))


def _solve(g, d, w, inside, norm: int, nw: int, eps_rel: float) -> dict:
    a, b = np.linalg.norm(w * g, axis=1), np.linalg.norm(w * d, axis=1)
    use = [i for i in range(len(g)) if inside[i] and a[i] > 0 and b[i] > 0]
    ratio = b[use] / a[use]
    we, de = np.zeros_like(w), d.copy()
    for i in use:
        we[i] = w[i] / a[i] if norm else w[i]
        if norm:
            de[i] = d[i] * a[i] / b[i]
    v, eps, *_ = dense_estimate(g, de, we, nw, eps_rel=eps_rel)
    factor = 1.0
    if norm:
        made = [np.linalg.norm(w[i] * np.convolve(g[i], v)[:g.shape[1]]) for i in use]
        factor = float(np.median(b[use] / made))
    return dict(v=factor * v, eps=eps, factor=factor, used=len(use),
                weakest=use[int(np.argmin(ratio))] + 1, strength=ratio.min() / np.median(ratio))


def _against_reference(case: dict, harness: Path, tmp: Path, tag: str, columns: dict, *, norm=1,
                       low=MIN, high=MAX, data="su/observed", lnorm=5, binary=None) -> float:
    """Largest relative error of the signals of all shots."""
    g = _impulse(case, harness, tmp, columns, "model/start")
    observed = _seismograms(case, Path(data).name)
    if columns.get("TIME_FILT"):
        observed = [np.array(_filter(harness, tmp, [list(x) for x in d], order=4,
                                     fc_high=columns["FC_high"], fc_low=0.0, dt=DT)[1]) for d in observed]
    run = _go(case, tag, norm=norm, low=low, data=data, itermax=1, binary=binary,
              rows=[_row(LNORM=lnorm, OFFSETC_STF=high if high < 1000 else 0.0, **SOURCE, **columns)])
    _ok(run)
    v, errors = _read(case, tag), []
    lines = {int(m[1]): m for m in LINE.findall(run.stdout)}
    eps = {int(m[1]): m for m in EPS_LINE.findall(run.stdout)}
    assert sorted(lines) == sorted(eps) == list(range(1, NSHOTS + 1))
    for s in range(1, NSHOTS + 1):
        want = _reference(g[s - 1], observed[s - 1], s, columns, norm=norm, low=low, high=high)
        errors.append(np.linalg.norm(v[s - 1] - want["v"]) / np.linalg.norm(want["v"]))
        if binary is None:
            assert (int(eps[s][3]), int(eps[s][4])) == (want["used"], NTR)
            assert abs(float(eps[s][2]) - want["eps"]) <= 1.0e-5 * want["eps"]
            assert int(lines[s][2]) == norm and int(lines[s][4]) == want["weakest"]
            assert abs(float(lines[s][5]) - want["strength"]) <= 1.0e-4 * want["strength"]
            assert abs(float(lines[s][6]) - want["factor"]) <= 1.0e-4 * want["factor"]
    return max(errors)


def test_definition_by_hand() -> None:
    """Numerical example of contract section 2 (signal of one sample, eps 0);
    the program is compared with the same function in G2."""
    g = np.array([[0, 1, 0], [0, 1, 1], [0, 1, 0], [0, 1, 0]], float)
    d = np.array([[0, 4, 0], [0, 1, 1], [0, 0, 0.01], [0, 2, 0]], float)
    w = np.ones_like(g)
    w[:, 0] = 0.0
    new = _solve(g, d, w, [True] * 4, 1, 1, 0.0)
    assert abs(new["v"][0] / new["factor"] - 0.75) <= 1.0e-14
    assert abs(new["factor"] - 2.0) <= 1.0e-13 and abs(new["v"][0] - 1.5) <= 1.0e-13
    assert new["used"] == 4 and new["weakest"] == 3
    assert abs(_solve(g, d, w, [True] * 4, 0, 1, 0.0)["v"][0] - 1.6) <= 1.0e-14
    recorded_only = dense_estimate(g, d, w / np.linalg.norm(d, axis=1)[:, None], 1, eps=0.0)[0]
    assert abs(recorded_only[0] - 1.75 / 10001.3125) <= 1.0e-12


# G1 --------------------------------------------------------------------------

G1 = {**G1_ROWS, "ncc_near": [_row(OFFSETC_STF=45.0, **SOURCE, **FILTER)] * 2}


def _g1(case: dict, tag: str, go, **kwargs):
    run = go(case, tag, itermax=2, modules=True, **kwargs)
    _ok(run)
    files = _outputs(case, tag), _lines(without_bound_count(run).stdout)
    _ok(go(case, tag, **{k: v for k, v in kwargs.items()}))
    files[0]["objective"] = (case["root"] / "log/misfit.objective").read_bytes()
    return files


@pytest.mark.integration
@pytest.mark.parametrize("name", ["l2_source", "ncc_near", "ncc_window"])
def test_g1_zero_equals_absent(case: dict, name: str) -> None:
    absent = _g1(case, "z_a", lambda c, t, **k: _run(c, t, None, **k), rows=G1[name])
    zero = _g1(case, "z_b", lambda c, t, **k: _go(c, t, norm=0, low=0.0, **k), rows=G1[name])
    assert len(absent[0]) > 20 and absent == zero


BASE_BINARY = os.environ.get("DENISE_QUELLSIGNAL_BASE_BINARY")


@pytest.mark.integration
@pytest.mark.optional_prerequisite
@pytest.mark.skipif(not BASE_BINARY, reason="DENISE_QUELLSIGNAL_BASE_BINARY (binary of f487855) not set")
@pytest.mark.parametrize("ranks,groups", [(1, 1), (2, 1), (1, 2)])
@pytest.mark.parametrize("name", sorted(G1))
def test_g1_equal_to_the_base(case: dict, name: str, ranks: int, groups: int) -> None:
    results = [_g1(case, tag, lambda c, t, **k: _run(c, t, None, **k), rows=G1[name], ranks=ranks,
                   groups=groups, binary=binary)
               for tag, binary in (("b_a", Path(BASE_BINARY)), ("b_b", case["binary"]))]
    assert results[0] == results[1]
    print(f"QUELLSIGNAL-G1 {name} ranks {ranks} groups {groups}: {len(results[0][0])} files equal")


# G2 --------------------------------------------------------------------------

G2 = {
    "norm_limits": ({}, dict()),
    "norm_only": ({}, dict(low=0.0, high=1.0e9)),
    "norm_window": (WINDOW, dict()),
    "norm_filter_window": ({**WINDOW, **FILTER}, dict()),
    "limit_only": ({}, dict(norm=0)),
    "limit_only_l2": ({**WINDOW, **FILTER}, dict(norm=0, lnorm=2, high=1.0e9)),
}


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(G2))
def test_g2_signal_against_an_independent_solution(case: dict, harness: Path, tmp_path: Path,
                                                   name: str) -> None:
    columns, options = G2[name]
    data = _write_data(case, "real", _real)
    error = _against_reference(case, harness, tmp_path, f"g2_{name}", columns, data=data, **options)
    print(f"QUELLSIGNAL-G2 {name}: {error:.2e}")
    assert error <= 1.0e-4


# G3, G4, G5 ------------------------------------------------------------------

def _shape(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.integration
def test_g3_strength_of_a_recorded_trace_does_not_matter(case: dict) -> None:
    factor = np.random.default_rng(7).uniform(-2.0, 2.0, (NSHOTS, NTR))
    data = _write_data(case, "scaled", lambda s, i, x: x * 10.0 ** factor[s - 1, i])
    first, second = _signal(case, "g3a"), _signal(case, "g3b", data=data)
    error = np.linalg.norm(_shape(first) - _shape(second), axis=1).max()
    print(f"QUELLSIGNAL-G3 {error:.2e}")
    assert error <= 1.0e-5
    plain = [_signal(case, f"g3{k}", data=d, norm=0) for k, d in (("c", "su/observed"), ("d", data))]
    assert np.linalg.norm(_shape(plain[0]) - _shape(plain[1]), axis=1).max() > 1.0e-3   # control


@pytest.mark.integration
@pytest.mark.parametrize("norm", [0, 1])
def test_g4_traces_below_the_limit_are_left_out(case: dict, norm: int) -> None:
    low, rows = MIN, [_row(**SOURCE)]
    near = [(s, i) for s in range(1, NSHOTS + 1) for i in range(NTR) if _offset(s, i) < low]
    assert near == [(2, 1), (4, 4)]
    data = _write_data(case, "near", lambda s, i, x: 50.0 * np.roll(x, 9) if (s, i) in near else x)
    a, b = _signal(case, "g4a", rows, norm=norm, low=low), _signal(case, "g4b", rows, norm=norm,
                                                                low=low, data=data)
    assert np.array_equal(a, b)
    a, b = _signal(case, "g4c", rows, norm=norm, low=0.0), _signal(case, "g4d", rows, norm=norm,
                                                                low=0.0, data=data)
    assert not np.array_equal(a, b)                                                      # control


def _counts_at_the_limit(case: dict, binary=None) -> list[int]:
    """Shot 2 at x = 120 m has receiver 2 (120 m) at an offset of exactly 20 m."""
    assert _offset(2, 1) == 20.0
    counts = []
    for low in (20.0, 20.001):
        run = _go(case, "g4e", low=low, rows=[_row(**SOURCE)], itermax=1, binary=binary)
        _ok(run)
        counts.append({int(m[1]): int(m[3]) for m in EPS_LINE.findall(run.stdout)}[2])
    return counts


def _counts_at_the_upper_limit(case: dict, binary=None) -> list[int]:
    """OFFSETC_STF equal to the binary32 offset of receiver 5 of shot 1, and
    the next larger number."""
    high = np.float32(_offset(1, 4))
    counts = []
    for limit in (high, np.nextafter(high, np.float32(1.0e9))):
        run = _go(case, "g4u", rows=[_row(OFFSETC_STF=f"{limit:.9g}", **SOURCE)], itermax=1, binary=binary)
        _ok(run)
        counts.append({int(m[1]): int(m[3]) for m in EPS_LINE.findall(run.stdout)}[1])
    return counts


@pytest.mark.integration
def test_g4_the_limit_itself_belongs_to_the_estimation(case: dict) -> None:
    assert _counts_at_the_limit(case) == [NTR, NTR - 1]


@pytest.mark.integration
def test_g4_the_upper_limit_itself_does_not(case: dict) -> None:
    assert _counts_at_the_upper_limit(case) == [NTR - 2, NTR - 1]


@pytest.mark.integration
def test_g4_blanks_after_the_value_are_accepted(case: dict) -> None:
    plain = _signal(case, "g4p")
    assert np.array_equal(plain, _signal(case, "g4q", norm="1 \t ", low=f"{MIN} \r"))


@pytest.mark.integration
def test_g5_empty_and_nearly_empty_traces(case: dict, harness: Path, tmp_path: Path) -> None:
    rows, table = [_row(**SOURCE)], ["1 1 -0.02 0.05 2000 0 1000 1 - {}"]
    empty = {(1, 2), (3, 0), (4, 5)}
    data = _write_data(case, "empty", lambda s, i, x: 0.0 * x if (s, i) in empty else x)
    (case["root"] / "picks/kill_g5.dat").write_text("\n".join(
        " ".join(str(int((s, i) in empty)) for i in range(NTR)) for s in range(1, NSHOTS + 1)) + "\n",
        encoding="ascii")
    a = _signal(case, "g5a", rows, low=0.0, data=data, table=[table[0].format("-")])
    b = _signal(case, "g5b", rows, low=0.0, table=[table[0].format("picks/kill_g5.dat")])
    c = _signal(case, "g5c", rows, low=0.0, table=[table[0].format("-")])
    assert np.array_equal(a, b) and not np.array_equal(a, c)

    def weak(s, i, x):
        return 0.001 * np.abs(x).max() * np.random.default_rng(s).standard_normal(NS) if (s, i) in empty else x
    error = _against_reference(case, harness, tmp_path, "g5d", {}, data=_write_data(case, "weak", weak))
    print(f"QUELLSIGNAL-G5 nearly empty: {error:.2e}")
    assert error <= 1.0e-4


# G6 --------------------------------------------------------------------------

@pytest.mark.integration
def test_g6_true_model_and_clean_data(case: dict) -> None:
    nw = int(round(0.17 / DT))
    _ok(_go(case, "g6", model="model/true", rows=[_row(OFFSETC_STF=MAX, **SOURCE)], itermax=1,
            legacy={"STF_LENGTH": 0.17}))
    v, true = _read(case, "g6", nw=nw), _program_ricker()[:nw]
    amplitude = v @ true / (true @ true)
    shape = [np.linalg.norm(x - a * true) / np.linalg.norm(a * true) for x, a in zip(v, amplitude)]
    print(f"QUELLSIGNAL-G6 shape {max(shape):.2e} amplitude {amplitude.min():.4f} {amplitude.max():.4f}")
    assert max(shape) <= 0.02 and 0.95 <= amplitude.min() and amplitude.max() <= 1.05


# G7 --------------------------------------------------------------------------

def _fixed_signal(case: dict, tag: str, columns: dict, binary=None) -> tuple[dict, float]:
    """Runs the estimation, writes its signals as source files and returns the
    options of runs with that known source, and |J - J_known| / J."""
    root, data = case["root"], _write_data(case, "real", _real)
    estimated = dict(rows=[_row(OFFSETC_STF=MAX, **SOURCE, **columns)], data=data, binary=binary)
    _ok(_go(case, tag, itermax=1, **estimated))
    v = _read(case, tag)
    for s in range(1, NSHOTS + 1):
        _signal_file(root / f"source/fixed_shot_{s}.dat", list(v[s - 1]) + [0.0] * (NS - NW))
    known = dict(rows=[_row(**columns)], legacy={"DATA_DIR": data, "QUELLART": 3,
                                                 "SIGNAL_FILE": "source/fixed"})
    _ok(_go(case, f"{tag}j", **estimated))
    j = float((root / "log/misfit.objective").read_text().split()[-1])
    return known, abs(j - _j(case, f"{tag}k", None, **known)) / j


@pytest.mark.integration
@pytest.mark.parametrize("direction", ["pattern", "gradient"])
@pytest.mark.parametrize("columns", [{}, {**WINDOW, **FILTER}], ids=["plain", "filter_window"])
def test_g7_gradient_against_central_differences(case: dict, columns: dict, direction: str) -> None:
    """J of the perturbed models with the signal of the unperturbed one as a
    known source.  Steps of SH-S3; with "pattern" the slope of the plain case
    is small and the binary32 noise of J dominates below 0.2 (contract 6)."""
    root = case["root"]
    known, difference = _fixed_signal(case, "g7", columns)
    assert difference <= 1.0e-6
    gradient = _gradient(case, "g7")["vs"]
    step_of = (np.array(_direction()["vs"]) if direction == "pattern"
               else 4.0 * gradient / np.abs(gradient).max())
    slope = float(gradient @ step_of)
    base = np.fromfile(root / "model/start.vs", "<f4").astype(float)
    values = {}
    for k in (4, 2, 1, -1, -2, -4):
        (base + 0.2 * k * step_of).astype("<f4").tofile(root / f"model/g7_{k}.vs")
        for s in ("rho", "qs"):
            shutil.copyfile(root / f"model/start.{s}", root / f"model/g7_{k}.{s}")
        values[k] = _j(case, f"g7d{k}", None, model=f"model/g7_{k}", **known)
    errors = [abs((8.0 * (values[k] - values[-k]) - (values[2 * k] - values[-2 * k])) / (2.4 * k)
                  - slope) / abs(slope) for k in (2, 1)]
    print(f"QUELLSIGNAL-G7 {direction} slope {slope:.5e} errors {errors[0]:.1e} {errors[1]:.1e}")
    assert max(errors) <= 5.0e-3


# G8, G9, G10 -----------------------------------------------------------------

STAGES = [_row(OFFSETC_STF=MAX, **SOURCE, **{**FILTER, "FC_high": f}) for f in (10.0, 14.0)]


def _reload_error(case: dict, tag: str, binary=None) -> float:
    """Signals of stage 2 against a run that starts there with its model."""
    rows = [_row(OFFSETC_STF=MAX, **SOURCE, **{**FILTER, "FC_high": 10.0}),
            _row(OFFSETC_STF=MAX, **SOURCE, **WINDOW, **FILTER)]
    _ok(_go(case, tag, rows=rows, itermax=2, binary=binary))
    second = _read(case, tag, 2, 1)
    alone = _signal(case, f"{tag}r", rows[1:], model=f"model/{tag}_stage_1_it_2", binary=binary)
    return float(np.linalg.norm(second - alone) / np.linalg.norm(alone))


@pytest.mark.integration
def test_g8_fixed_in_a_stage(case: dict) -> None:
    run = _go(case, "g8", rows=STAGES, itermax=2)
    _ok(run)
    v = {(s, i): _read(case, "g8", s, i) for s in (1, 2) for i in (1, 2)}
    assert np.array_equal(v[1, 1], v[1, 2]) and np.array_equal(v[2, 1], v[2, 2])
    assert not np.array_equal(v[1, 1], v[2, 1])
    assert len(LINE.findall(run.stdout)) == 2 * NSHOTS
    rows = [ln.split() for ln in (case["root"] / "log/misfit").read_text().splitlines() if ln.strip()]
    assert len(rows) == 4 and all(float(r[6]) < float(r[4]) for r in rows)
    assert rows[1][4] == rows[0][6] and rows[3][4] == rows[2][6]
    error = _reload_error(case, "g8b")
    print(f"QUELLSIGNAL-G8 stage 2 against a run from its start: {error:.1e}")
    assert error <= 1.0e-6


@pytest.mark.integration
def test_g9_two_processes(case: dict) -> None:
    out = {}
    for ranks in (1, 2):
        _ok(_go(case, f"g9j{ranks}", rows=STAGES[:1], ranks=ranks))
        out[ranks] = float((case["root"] / "log/misfit.objective").read_text().split()[-1])
        out[-ranks] = _signal(case, f"g9v{ranks}", STAGES[:1], ranks=ranks)
    rel = np.linalg.norm(out[-1] - out[-2]) / np.linalg.norm(out[-1])
    print(f"QUELLSIGNAL-G9 J {abs(out[1] - out[2]) / out[1]:.1e} signal {rel:.1e}")
    assert abs(out[1] - out[2]) <= 1.0e-6 * out[1] and rel <= 1.0e-6


@pytest.mark.integration
@pytest.mark.parametrize("readrec", [1, 2])
def test_g9_shot_groups_bitwise(case: dict, readrec2_case: dict, readrec: int) -> None:
    used, runs = case if readrec == 1 else readrec2_case, []
    low = MIN if readrec == 1 else 0.0
    rows = STAGES if readrec == 1 else [_row(**SOURCE, **FILTER)] * 2
    for groups in (1, 2):
        run = _go(used, f"g9g{groups}", rows=rows, low=low, itermax=2, modules=True, groups=groups)
        _ok(run)
        lines = _lines(run.stdout)
        ordered = [ln for ln in lines[0] if not LINE.match(ln)]
        runs.append((_outputs(used, f"g9g{groups}"), ordered, lines[1],
                     sorted(m for m in LINE.findall(run.stdout))))
    assert len(runs[0][3]) == 2 * NSHOTS
    assert runs[0] == runs[1]


@pytest.mark.integration
def test_g10_signal_from_window_1(case: dict) -> None:
    rows = [_row(OFFSETC_STF=MAX, **SOURCE, **FILTER)]
    first = _signal(case, "g10a", rows, table=[EARLY.format(1)])
    assert np.array_equal(_signal(case, "g10b", rows, table=[EARLY.format(3), LATE.format(20)]), first)
    assert not np.array_equal(_signal(case, "g10c", rows, table=["1 1 -0.01 0.085 20000 0 1000 1 - -"]),
                              first)


# G11 -------------------------------------------------------------------------

STF = _row(OFFSETC_STF=MAX, **SOURCE)
REJECTED = {
    "norm_2": (dict(norm=2), "STF_TRACE_NORM must be 0 or 1"),
    "norm_negative": (dict(norm=-1), "STF_TRACE_NORM must be 0 or 1"),
    "norm_text": (dict(norm="yes"), "record 209 STF_TRACE_NORM is not a number"),
    "norm_half": (dict(norm="0.5"), "record 209 STF_TRACE_NORM must be 0 or 1 with nothing after it"),
    "norm_minus_half": (dict(norm="-0.5"), "record 209 STF_TRACE_NORM must be 0 or 1 with nothing after it"),
    "norm_one_and_a_half": (dict(norm="1.5"), "record 209 STF_TRACE_NORM must be 0 or 1 with nothing after it"),
    "norm_with_a_letter": (dict(norm="1x"), "record 209 STF_TRACE_NORM must be 0 or 1 with nothing after it"),
    "norm_with_a_comment": (dict(norm="1   # on"), "record 209 STF_TRACE_NORM must be 0 or 1 with nothing after it"),
    "limit_decimal_comma": (dict(low="25,5"), "record 210 STF_OFFSET_MIN must be one number with a decimal point"),
    "limit_unit": (dict(norm=0, low="25 m"), "record 210 STF_OFFSET_MIN must be one number with a decimal point"),
    "limit_negative": (dict(low=-1.0), "STF_OFFSET_MIN must be finite and >= 0"),
    "limit_nan": (dict(low="nan"), "STF_OFFSET_MIN must be finite and >= 0"),
    "limit_inf": (dict(low="inf"), "STF_OFFSET_MIN must be finite and >= 0"),
    "limit_text": (dict(low="near"), "record 210 STF_OFFSET_MIN is not a number"),
    "limits_equal": (dict(low=MAX), "STF_OFFSET_MIN must be smaller than OFFSETC_STF"),
    "limits_second_stage": (dict(rows=[STF, _row(OFFSETC_STF=20.0, **SOURCE)]),
                            "at stage 2 (INV_STF 3, OFFSETC_STF 20"),
    "known_source": (dict(rows=[_row()]), "need at least one stage with INV_STF 3"),
    "known_source_limit": (dict(rows=[_row(LNORM=2)], norm=0), "need at least one stage with INV_STF 3"),
    "inv_stf_1": (dict(rows=[_row(LNORM=2, STF_INV=1)], norm=0), "work with INV_STF 0 or 3 only"),
    "inv_stf_1_later": (dict(rows=[STF, _row(LNORM=2, STF_INV=1)]), "work with INV_STF 0 or 3 only"),
    "lnorm_2": (dict(rows=[_row(LNORM=2, **SOURCE)]), "STF_TRACE_NORM 1 requires LNORM 5"),
    "lnorm_8": (dict(rows=[_row(LNORM=8, **SOURCE, **FILTER)]), "STF_TRACE_NORM 1 requires LNORM 5"),
    "lnorm_16": (dict(rows=[_row(LNORM=16, **SOURCE, **FILTER)]), "STF_TRACE_NORM 1 requires LNORM 5"),
    "few_traces": (dict(low=30.0), "3 of 6 traces left for the source estimation"),
    "few_traces_limit": (dict(low=30.0, norm=0), "need at least 4"),
    "few_in_window": (dict(low=30.0, table=[EARLY.format(1)]),
                      "traces in window 1 for the source estimation"),
    "forward_run": (dict(mode=0), "records 209-210 (STF_TRACE_NORM, STF_OFFSET_MIN) must be 0"),
    "forward_run_limit": (dict(mode=0, norm=0), "records 209-210"),
    "psv": (dict(legacy={"PHYSICS": 1}), "records 209-210 (STF_TRACE_NORM, STF_OFFSET_MIN) must be 0"),
}


@pytest.mark.integration
@pytest.mark.parametrize("name,ranks", [(n, 1) for n in sorted(REJECTED)] + [("few_traces", 2),
                                                                        ("limits_equal", 2)])
def test_g11_rejected_before_the_first_model(case: dict, name: str, ranks: int) -> None:
    options, reason = REJECTED[name]
    root, options = case["root"], {"rows": [STF], **options}
    models = {p.name: p.read_bytes() for p in (root / "model").iterdir() if p.is_file()}
    if options.get("mode") == 0:
        options["legacy"] = {"SEIS_FILE_VY": "su/g11_y.su"}
    (root / "log/misfit").unlink(missing_ok=True)
    run = _go(case, f"g11_{name}", itermax=1, ranks=ranks, **options)
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout, run.stdout[-3000:]
    assert reason in run.stdout, run.stdout[-3000:]
    after = {p.name: p.read_bytes() for p in (root / "model").iterdir() if p.is_file()}
    if not name.startswith("few_traces"):          # found in the first evaluation, contract section 4
        assert "TDFWI ITERATION" not in run.stdout
        assert after == models
    assert not [n for n in after if n not in models and re.search(r"_it_\d+\.(vs|rho|qs|stf)$", n)]


# G12 -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def copy(repository_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("sh_quellsignal_copy")
    for name in ("src", "include", "libcseife"):
        shutil.copytree(repository_root / name, target / name, ignore=shutil.ignore_patterns(".cuda"))
    (target / "bin").mkdir()
    done = subprocess.run(["make", "-C", str(target / "libcseife")], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert done.returncode == 0, done.stdout[-3000:]
    return target


NORMALISE = """                w[n] /= gn;
                sel->d[(size_t)i * p->nt + n] = (float)((double)d[n] * (gn / dn));
"""
FAULTS = {
    "recorded_strength_only": (NORMALISE, """                w[n] /= dn;
                sel->d[(size_t)i * p->nt + n] = d[n];
"""),
    "strength_without_window": (
        "        dn = weighted_norm(w, d, p->nt);\n",
        "        for (dn = 0.0, n = 1; n < p->nt; ++n) dn += (double)d[n] * (double)d[n];\n"
        "        dn = sqrt(dn);\n"),
    "limit_in_the_objective": (
        "        selection_free(&sel);\n    }\n    if ((MPI_Bcast(head",
        "        { extern float DH;\n"
        "          for (i = 1; *data_weight && (i <= nrec_local); ++i)\n"
        "            if (!visco_sh_exact_stf_offset_used(visco_sh_exact_trace_offset(acq->recpos,\n"
        "                    acq->recpos_loc[3][i], acq->srcpos[1][ishot], acq->srcpos[2][ishot], DH)))\n"
        "              for (n = 0; n < ns; ++n) (*data_weight)[(size_t)(i - 1) * ns + n] = 0.0; }\n"
        "        selection_free(&sel);\n    }\n    if ((MPI_Bcast(head"),
    "no_amplitude": ("for (n = 0; n < nw; ++n) v[n] *= stfs.scale[ishot];", "stfs.scale[ishot] = 1.0;"),
    "limit_excluded": ("(offset >= STF_OFFSET_MIN)", "(offset > STF_OFFSET_MIN)"),
    "upper_limit_included": ("(offset < OFFSETC_STF)", "(offset <= OFFSETC_STF)"),
    "weights_of_the_previous_stage": (
        "            if (local == 0) local = selection_build(&sel, &p, offset, normalise);\n",
        "            if (local == 0) local = selection_build(&sel, &p, offset, normalise);\n"
        "            { static double *old[64];\n"
        "              if (old[ishot]) memcpy(sel.w, old[ishot], size * sizeof(double));\n"
        "              else memcpy(old[ishot] = (double *)malloc(size * sizeof(double)), sel.w,\n"
        "                          size * sizeof(double)); }\n"),
}


@pytest.mark.extended
@pytest.mark.parametrize("name", sorted(FAULTS))
def test_g12_faults_are_found(case: dict, harness: Path, tmp_path: Path, copy: Path,
                              name: str) -> None:
    """The check named below must miss its limit with the faulty program."""
    path = copy / "src/SH/visco_sh_exact_stf_shot.c"
    original = path.read_bytes()
    text, (old, new) = original.decode("ascii").replace("\r\n", "\n"), FAULTS[name]
    assert text.count(old) == 1
    try:
        path.write_text(text.replace(old, new), encoding="ascii")
        done = subprocess.run(["make", "-j4", "-C", str(copy / "src"), "denise"], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert done.returncode == 0, done.stdout[-3000:]
    finally:
        path.write_bytes(original)
    binary = copy / "bin/denise"
    if name == "limit_excluded":                                                         # G4
        assert _counts_at_the_limit(case, binary) == [NTR - 1, NTR - 1]
    elif name == "upper_limit_included":                                                 # G4
        assert _counts_at_the_upper_limit(case, binary) == [NTR - 1, NTR - 1]
    elif name == "limit_in_the_objective":                                               # G7
        _, difference = _fixed_signal(case, "g12", WINDOW, binary)
        assert difference > 1.0e-3
    elif name == "weights_of_the_previous_stage":                                        # G8
        assert _reload_error(case, "g12", binary) > 1.0e-3
    else:                                                                                # G2
        data = _write_data(case, "real", _real)
        assert _against_reference(case, harness, tmp_path, "g12c", WINDOW, data=data) <= 1.0e-4
        error = _against_reference(case, harness, tmp_path, "g12", WINDOW, binary=binary, data=data)
        print(f"QUELLSIGNAL-G12 {name}: {error:.1e}")
        assert error > 1.0e-3
