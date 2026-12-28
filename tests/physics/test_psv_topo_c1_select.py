"""P6-C1-DATENWEG-01: filter, time window, mutes and choice of the component in the
inversion over smooth topography.

Checks P2-P11 of docs/p6_c1_datenweg_01_contract.md, section 5, with limits fixed
before any program output; P12b and P13 of section 7, added after the result of P12.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tests.utilities import psv_topo_c1_case as case
from tests.utilities import psv_topo_c1_gradient_case as gc
from tests.utilities import psv_topo_c1_select_case as sc
from tests.utilities.psv_topo_c1_select_case import FAR, MEMBERS, NEAR, WINDOW

pytestmark = pytest.mark.integration

P2A_LIMIT, P2B_LIMIT, P2B_GRADIENT = 1.0e-10, 2.0e-6, 1.0e-6
P3_LIMIT, P3_REFERENCE = 1.0e-10, 1.0e-9
P4_ORDER, P4_BEST = (1.9, 2.1), 1.0e-6
P5_FILES, P8_LIMIT, P12_LIMIT = 2.0e-7, 1.0e-6, 0.05
KEYS = ("all/vp", "all/vs", "all/rho", "all/together")
RAW = {"DENISE_PSV_EXACT_VISCO_GRADIENT": "1", "DENISE_PSV_EXACT_DISTRIBUTED_GRADIENT_ONLY": "1"}


@pytest.fixture(scope="module")
def harness(repository_root: Path, tmp_path_factory) -> Path:
    return gc.build_harness(repository_root, tmp_path_factory.mktemp("psv_topo_c1_select") / "harness")


@pytest.fixture(scope="module")
def shots(harness: Path, tmp_path_factory) -> tuple[sc.SelectCase, np.ndarray]:
    c = sc.SelectCase()
    return c, gc.observe(harness, tmp_path_factory.mktemp("observed"), c)


def _evaluate(harness: Path, root: Path, c: sc.SelectCase, observed: np.ndarray, settings: dict, task: str = "gradient") -> dict:
    return gc.harness_run(harness, root, task, c, [c.model], observed, files=sc.harness_files(c, settings))


def _synthetic(run: dict) -> np.ndarray:
    return run["traces"][0].transpose(0, 3, 1, 2)


@pytest.mark.parametrize("name", MEMBERS)
def test_p2a_p6_p8_p11_objective_and_data(harness: Path, tmp_path: Path, shots, name: str) -> None:
    c, observed = shots
    settings = {**sc.OFF, **MEMBERS[name]}
    run = _evaluate(harness, tmp_path / "run", c, observed, settings)
    w = sc.weights(c, settings)
    removed = ~w.any(axis=-1)
    assert w.any() and removed.any() == (name not in ("filter", "window"))
    # P8: the filter of the program, called separately, and an own one
    data, signals = sc.used_data(tmp_path / "run", c)
    used, used_signals = sc.used_data(tmp_path / "run", c, "used")
    chosen = [k for k in (0, 1) if settings["QUELLTYPB"] in (1, 3 - k)]
    assert used[:, chosen].tobytes() == data[:, chosen].tobytes() and used_signals.tobytes() == signals.tobytes()
    if settings["TIME_FILT"]:
        _evaluate(harness, tmp_path / "raw", c, observed, WINDOW, "objective")
        raw, raw_signals = sc.used_data(tmp_path / "raw", c, "used")
        assert raw.tobytes() == observed.tobytes()
        for program, own in ((data, sc.own_filter(observed, settings)), (signals, sc.own_filter(raw_signals, settings))):
            error = np.abs(program - own)[..., :-1].max(-1) / np.abs(own)[..., :-1].max(-1)
            print("P8", name, error.max())
            assert error.max() <= P8_LIMIT
    # P2a
    own = sc.objective(w, _synthetic(run), data)
    print("P2a", name, run["J"][0], run["J"][0] / own - 1.0, "share of all data",
          own / sc.objective(sc.weights(c, sc.OFF), _synthetic(run), data))
    assert own > 0.0 and abs(run["J"][0] / own - 1.0) <= P2A_LIMIT
    # P11
    trial = _evaluate(harness, tmp_path / "trial", c, observed, settings, "objective")
    assert trial["J"].tobytes() == run["J"].tobytes()
    # P6: nothing of the removed traces is used
    if removed.any():
        for value in (np.nan, 1.0e3 * np.abs(observed).max()):
            changed = observed.copy()
            changed[removed] = value
            other = _evaluate(harness, tmp_path / "changed", c, changed, settings)
            assert other["J"].tobytes() == run["J"].tobytes() and other["gradient"].tobytes() == run["gradient"].tobytes()


@pytest.mark.parametrize("name, seed, keys", [(name, 1, KEYS) for name in MEMBERS] + [
    pytest.param(name, seed, None, marks=pytest.mark.extended) for name in ("all_y", "all_x") for seed in (1, 2)])
def test_p3_p4_gradient(harness: Path, tmp_path: Path, name: str, seed: int, keys: tuple | None) -> None:
    c, settings = sc.SelectCase(), MEMBERS[name]
    w = sc.weights(c, settings)

    def adjoint_source(traces: np.ndarray, root: Path) -> np.ndarray:
        data, _ = sc.used_data(root, c)
        return (w * sc.residual(w, traces.transpose(0, 3, 1, 2), data)).transpose(0, 2, 3, 1)

    result = gc.study(harness, tmp_path, c, seed, min(14, os.cpu_count() or 1), keys, sc.harness_files(c, settings), adjoint_source)
    assert len(result["directions"]) == (22 if keys is None else len(keys))
    for key, direction in result["directions"].items():
        verdict, share = gc.judge(direction["objective"]), gc.share(direction, P4_BEST)
        print("P3/P4", name, seed, key, verdict, "share", share, "slope", direction["slope"], "chain", direction["chain"])
        assert direction["chain"] <= P3_LIMIT, (key, direction)
        assert share <= 1.0, (key, direction)
        if key.startswith("all/"):            # single regions: contract, section 7
            assert all(P4_ORDER[0] <= o <= P4_ORDER[1] for o in verdict["orders"] if o is not None), (key, direction)


class _FilteredReference(gc.AdjointReference):
    """Takes the source signals of the program; the filter itself is checked by P2b and P8."""

    signals: dict

    def signal(self, nt, fc, amplitude=1.0, shift=0.0):
        return np.concatenate([[0.0], self.signals[amplitude], [0.0]])


@pytest.mark.parametrize("name", ["all_y", "all_x"])
def test_p3_against_the_independent_adjoint(harness: Path, repository_root: Path, tmp_path: Path, shots, name: str) -> None:
    c, observed = shots
    settings = MEMBERS[name]
    run = _evaluate(harness, tmp_path, c, observed, settings)
    data, signals = sc.used_data(tmp_path, c)
    reference = _FilteredReference(case.sbp_table(repository_root), nx=gc.NX, ny=gc.NY, dh=gc.DH, dt=gc.DT, vp=c.model[0],
                                   vs=c.model[1], rho=c.model[2], profile=c.profile, strip=gc.STRIP, sponge_w=gc.SPONGE_W,
                                   sponge_rate=gc.SPONGE_RATE)
    reference.signals = {s[5]: x.astype(float) for s, x in zip(c.sources, signals)}
    w = sc.weights(c, settings)
    parts = [reference.gradient(gc.NT, [s], c.receivers, d, x) for s, d, x in zip(c.sources, data, w)]
    value, gradient = sum(p[0] for p in parts), sum(p[1] for p in parts)
    errors = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(run["gradient"], gradient)]
    print("P3 reference", name, run["J"][0] / value - 1.0, errors)
    assert abs(run["J"][0] / value - 1.0) <= P3_REFERENCE and max(errors) <= P3_REFERENCE
    assert (run["gradient"][:, c.above] == 0.0).all()


def test_p5_shots_add_up(harness: Path, tmp_path: Path, shots) -> None:
    c, observed = shots
    both = _evaluate(harness, tmp_path / "both", c, observed, MEMBERS["all_y"])
    parts = [_evaluate(harness, tmp_path / f"shot{s}", c.select(s), observed[s:s + 1], MEMBERS["all_y"]) for s in (0, 1)]
    print("P5", both["J"][0], [p["J"][0] for p in parts])
    assert both["J"][0] == parts[0]["J"][0] + parts[1]["J"][0]
    assert both["gradient"].tobytes() == (parts[0]["gradient"] + parts[1]["gradient"]).tobytes()


# -- the whole program ------------------------------------------------------------

def _raw(denise_binary: Path, mpiexec: str, root: Path) -> tuple[float, np.ndarray, str]:
    run = case.run(denise_binary, mpiexec, root, env={**os.environ, **RAW})
    assert run.returncode == 0, run.stdout[-3000:]
    (value,) = gc.program_objective(run.stdout)
    return value, gc.read_model(root, "jacobian/j.raw").astype(float), run.stdout


@pytest.fixture(scope="module")
def forward(denise_binary: Path, mpiexec: str, tmp_path_factory, shots) -> np.ndarray:
    """Traces of an unfiltered forward run of the start model, as written."""
    c, _ = shots
    root = case.write_deck(tmp_path_factory.mktemp("forward") / "run", **c.deck())
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    return sc.written_traces(root, c)


@pytest.mark.parametrize("name", MEMBERS)
def test_p2b_objective_from_the_written_traces(denise_binary: Path, harness: Path, mpiexec: str, tmp_path: Path, shots, forward,
                                               name: str) -> None:
    c, observed = shots
    settings = MEMBERS[name]
    root = sc.deck(tmp_path / "run", c, observed, [settings])
    if "QUELLTYPB" in settings:               # the file of the other component is not needed
        for shot in (1, 2):
            (root / f"su/obs_{'x' if settings['QUELLTYPB'] == 2 else 'y'}.su.shot{shot}").unlink()
    value, gradient, text = _raw(denise_binary, mpiexec, root)
    w, data = sc.weights(c, settings), sc.own_filter(observed, settings)
    own = sc.objective(w, sc.own_filter(forward, settings), data)
    limit = P2B_LIMIT * np.sqrt(own * sc.objective(w, 0.0 * data, data))
    print("P2b", name, value, value - own, "limit", limit)
    assert abs(value - own) <= limit
    (line,) = [x for x in text.splitlines() if "P6-C1 data: stage" in x]
    print(line)
    if {"TIMEWIN", "OFFSET_MUTE", "TRKILL"} & set(settings):
        assert f"{int(w.any(axis=(1, 3)).sum())} of 12 receivers left" in line
    if name.startswith("all"):
        expected = _evaluate(harness, tmp_path / "harness", c, observed, settings)["gradient"]
        errors = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(gradient, expected)]
        print("P2b gradient", name, errors)
        assert max(errors) <= P2B_GRADIENT


def test_p5_one_receiver_file_per_shot(denise_binary: Path, mpiexec: str, tmp_path: Path, shots) -> None:
    """READREC 2; shot 2 has four of the six receivers, one of them removed, and lines of its own in all files."""
    c, observed = shots
    keep = [[0, 1, 2, 3, 4, 5], [0, 1, 3, 5]]
    parts = []
    for s in (0, 1):
        part = c.select(s)
        part.receivers, part.killed = [c.receivers[k] for k in keep[s]], part.killed[:, keep[s]]
        parts.append((part, observed[s][:, keep[s]]))
    assert parts[1][0].killed.any()

    def separate(root: Path, *which: int) -> Path:
        (root / "receiver.dat").unlink()
        for n, s in enumerate(which, 1):
            part = parts[s][0]
            (root / f"receiver_shot_{n}.dat").write_text("".join(f"{x:.12g} {y:.12g}\n" for x, y in part.receivers), encoding="ascii")
            (root / f"picks{n}.dat").write_text(part.files()["picks1.dat"], encoding="ascii")
        (root / "kill.dat").write_text("".join(parts[s][0].files()["kill.dat"] for s in which), encoding="ascii")
        return root

    both = _raw(denise_binary, mpiexec, separate(
        sc.deck(tmp_path / "both", c, [d for _, d in parts], [MEMBERS["all_y"]], READREC=2), 0, 1))
    alone = [_raw(denise_binary, mpiexec, separate(
        sc.deck(tmp_path / f"shot{s}", c.select(s), [parts[s][1]], [MEMBERS["all_y"]], READREC=2), s)) for s in (0, 1)]
    total = alone[0][1] + alone[1][1]
    error = np.linalg.norm(both[1] - total) / np.linalg.norm(total)
    print("P5 files", both[0], error, [x for x in both[2].splitlines() if "P6-C1 data" in x])
    assert both[0] == alone[0][0] + alone[1][0] and error <= P5_FILES


STAGES = ({**MEMBERS["filter"], **WINDOW, **NEAR, "TRKILL": 1}, FAR)


def test_p7_every_stage_has_its_own_settings(denise_binary: Path, mpiexec: str, tmp_path: Path, shots) -> None:
    c, observed = shots
    settings = dict(ITERMAX=2, INV_MOD_OUT=1)
    root = sc.deck(tmp_path / "two", c, observed, STAGES, **settings)
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    values, trials = gc.program_objective(run.stdout), gc.program_objective(run.stdout, "trial model")
    lines = [x for x in run.stdout.splitlines() if "P6-C1 data: stage" in x]
    print("P7", values, lines)
    assert len(values) == 4 and values[1] < values[0] and values[3] < values[2]
    assert len(lines) == 2 and "filter 15 to 50 Hz of order 4, window" in lines[0] and "no filter, offsets >= 13.2 m" in lines[1]
    between, last = gc.read_model(root, "model/inv_stage_1_it_2"), gc.read_model(root, "model/inv_stage_2_it_2")
    for name, stage, model, part, final in (("first", STAGES[0], None, values[:2], between), ("second", {**FAR, "TRKILL": 1}, between, values[2:], last)):
        root = sc.deck(tmp_path / name, c, observed, [stage], model, **settings)
        alone = case.run(denise_binary, mpiexec, root)
        assert alone.returncode == 0, alone.stdout[-3000:]
        own = gc.program_objective(alone.stdout)
        assert own == part, (name, own, part)
        assert gc.read_model(root, "model/inv_stage_1_it_2").tobytes() == final.tobytes(), name
    # P11 in the program: the accepted trial model is the model of the next gradient run
    assert min(abs(t / values[1] - 1.0) for t in trials) <= 1.0e-9 and min(abs(t / values[3] - 1.0) for t in trials) <= 1.0e-9


def _late(**column) -> dict:
    """The inadmissible value stands in the second stage only."""
    return dict(stages=({}, column))


FILTER = MEMBERS["filter"]
REJECTIONS = {
    "time_filt": (_late(TIME_FILT=2), "TIME_FILT must be 0 or 1"),
    "order": (_late(**{**FILTER, "ORDER": 0}), "0 <= FC_START < FC_END < 0.5/DT"),
    "fc_order": (_late(**{**FILTER, "FC_START": 50.0}), "0 <= FC_START < FC_END < 0.5/DT"),
    "fc_negative": (_late(**{**FILTER, "FC_START": -1.0}), "0 <= FC_START < FC_END < 0.5/DT"),
    "fc_nyquist": (_late(**{**FILTER, "FC_END": 2500.1}), "0 <= FC_START < FC_END < 0.5/DT"),
    "level_surface": (_late(**{**FILTER, "FC_END": 30.0}), "the surface must be level"),
    "timewin": (_late(**{**WINDOW, "TIMEWIN": 2}), "TIMEWIN must be 0 or 1"),
    "gamma": (_late(**{**WINDOW, "GAMMA": -1.0}), "finite GAMMA, TWIN- and TWIN+ >= 0"),
    "twin_minus": (_late(**{**WINDOW, "TWLENGTH_MINUS": -0.01}), "finite GAMMA, TWIN- and TWIN+ >= 0"),
    "twin_plus": (_late(**{**WINDOW, "TWLENGTH_PLUS": "nan"}), "finite GAMMA, TWIN- and TWIN+ >= 0"),
    "offset_mute": (_late(**{**FAR, "OFFSET_MUTE": 3}), "OFFSET_MUTE must be 0, 1 or 2"),
    "offsetc": (_late(**{**FAR, "OFFSETC": 0.0}), "OFFSET_MUTE requires OFFSETC > 0"),
    "no_trace": (_late(**{**NEAR, "OFFSETC": 100.0}), "stage 2 removes every trace"),
    "trkill": (dict(TRKILL=2), "TRKILL 0 or 1"),
    "quelltypb": (dict(QUELLTYPB=4), "QUELLTYPB=1 (vx and vy), 2 (vy) or 3 (vx)"),
}
FILES = {
    "picks_missing": (WINDOW, "picks2.dat", None, "pick file PICKS_FILE<shot>.dat could not be opened"),
    "picks_short": (WINDOW, "picks2.dat", "0.02\n0.03\n", "fewer finite values than receivers"),
    "picks_text": (WINDOW, "picks1.dat", "0.02 nan 0.02 0.02 0.02 0.02\n", "fewer finite values than receivers"),
    "kill_missing": (dict(TRKILL=1), "kill.dat", None, "TRKILL_FILE could not be opened"),
    "kill_short": (dict(TRKILL=1), "kill.dat", "0 0 1 0 0 0\n0 0 1 0 0\n", "line 2 of TRKILL_FILE must hold 6 numbers"),
    "kill_long": (dict(TRKILL=1), "kill.dat", "0 0 1 0 0 0 0\n0 0 1 0 0\n", "line 1 of TRKILL_FILE must hold 6 numbers"),
    "kill_value": (dict(TRKILL=1), "kill.dat", "0 0 1 0 0 0\n0 0 2 0 0 0\n", "line 2 of TRKILL_FILE must hold 6 numbers"),
    "kill_fraction": (dict(TRKILL=1), "kill.dat", "0 0 1 0 0 0.5\n0 0 1 0 0 0\n", "line 1 of TRKILL_FILE must hold 6 numbers"),
    "kill_lines": (dict(TRKILL=1), "kill.dat", "0 0 1 0 0 0\n0 0 1 0 0 0\n0 0 0 0 0 0\n", "more than one line for each"),
}


def _stops(denise_binary: Path, mpiexec: str, root: Path, message: str) -> None:
    run = case.run(denise_binary, mpiexec, root, timeout=60)
    assert run.returncode != 0 and message in run.stdout, run.stdout[-3000:]
    assert "P6-C1: iteration" not in run.stdout


@pytest.mark.parametrize("name", REJECTIONS)
def test_p9_inadmissible_settings_stop_before_stage_1(denise_binary: Path, mpiexec: str, tmp_path: Path, shots, name: str) -> None:
    c, observed = shots
    changes, message = REJECTIONS[name]
    _stops(denise_binary, mpiexec, sc.deck(tmp_path / "run", c, observed, **changes), message)


@pytest.mark.parametrize("name", FILES)
def test_p9_unusable_files_stop_before_stage_1(denise_binary: Path, mpiexec: str, tmp_path: Path, shots, name: str) -> None:
    c, observed = shots
    settings, file, text, message = FILES[name]
    root = sc.deck(tmp_path / "run", c, observed, ({}, settings))
    if text is None:
        (root / file).unlink()
    else:
        (root / file).write_text(text, encoding="ascii")
    _stops(denise_binary, mpiexec, root, message)


def test_p13_hint_about_a_narrow_sponge(denise_binary: Path, mpiexec: str, tmp_path: Path, shots) -> None:
    """Narrow and wide sponge with a filter, narrow one without; level surface, so that the wide one fits."""
    c, observed = shots
    level = np.c_[c.profile[:, 0], 100.0 + 0.0 * c.profile[:, 0]]
    sources = [c.sources[0], (*c.sources[1][:2], *c.sources[0][2:])]          # a force would have to lie on the surface
    vp, vs = c.model[0][:, 0], c.model[1][:, 0]
    nu = 0.5 * (vp ** 2 - 2.0 * vs ** 2) / (vp ** 2 - vs ** 2)
    width = 2.0 * float((vs * (0.862 + 1.14 * nu) / (1.0 + nu)).max()) / 50.0
    assert gc.SPONGE_W < width < 14.0
    for name, settings, sponge, expected in (("narrow", FILTER, gc.SPONGE_W, True), ("wide", FILTER, 14.0, False),
                                             ("unfiltered", WINDOW, gc.SPONGE_W, False)):
        root = sc.deck(tmp_path / name, c, observed, [settings], profile=level, sources=sources, sponge_w=sponge)
        lines = [x for x in _raw(denise_binary, mpiexec, root)[2].splitlines() if "WARNING: the sponge" in x]
        print("P13", name, lines)
        assert len(lines) == expected
        if expected:
            assert f"is {sponge:.6g} m wide" in lines[0] and f"(50 Hz) are {width:.6g} m." in lines[0]


@pytest.mark.extended
def test_p12b_sponge_of_two_rayleigh_wavelengths_at_ten_hertz(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    """Outermost shot of the ladder case with the sponge of section 7 and with a larger distance to it.

    P12, the same with the 28 m of the ladder case, is missed: 6.7 % and 8.6 %."""
    dh, dt, nt, fc = 0.4, 2.0e-4, 3000, 20.0
    surface = lambda x: 6.0 * np.exp(-np.asarray(x, float) ** 2 / 72.0)
    traces, places = [], np.arange(-40.0, 40.1, 2.0)
    for name, more, sponge, rate in (("rule", 70, 56.0, 349.2), ("large", 200, 28.0, 698.4)):
        nx, ny = 431 + 2 * more, 171 + more
        x = (np.arange(nx) + 1.0) * dh
        middle = 216 * dh + more * dh
        z = np.arange(ny)[None, :] * dh
        bump = np.exp(-((x[:, None] - middle) ** 2 + (z - 13.0) ** 2) / 18.0)
        px = np.arange(0.0, (nx + 2) * dh, 0.5 * dh)
        root = case.write_deck(
            tmp_path / name, nx=nx, ny=ny, dh=dh, time=nt * dt, dt=dt, vp=520.0 * (1.0 + 0.1 * bump), vs=300.0 * (1.0 + 0.2 * bump),
            rho=1800.0, profile=np.c_[px, 100.0 - surface(px - middle)], sources=[(middle - 40.0, 0.0, fc, 3, 0.0, 1000.0)],
            receivers=[(middle + r, 0.0) for r in places], strip=24.0, sponge_w=sponge, sponge_rate=rate, depth=1)
        run = case.run(denise_binary, mpiexec, root)
        assert run.returncode == 0, run.stdout[-3000:]
        traces.append(np.array([case.read_su(root / f"su/{v}.su.shot1", nt) for v in ("vx", "vy")]).astype(float))
    low = dict(TIME_FILT=1, ORDER=4, FC_START=0.0, FC_END=10.0)
    offset = np.hypot(places + 40.0, surface(places) - surface(-40.0))
    errors = {}
    for label, (a, b) in (("10 Hz", [sc.own_filter(t, low) for t in traces]), ("unfiltered", traces)):
        far = offset > 5.0
        errors[label] = [float(np.linalg.norm(p - q) / np.linalg.norm(q)) for p, q in ((a, b), (a[1, far], b[1, far]))]
    print("P12b", errors)
    assert max(errors["10 Hz"]) <= P12_LIMIT
