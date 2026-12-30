"""P6-C1-GLAETTUNG-01: smoothing of the search direction over topography.

Checks P1-P7 of docs/p6_c1_glaettung_01_contract.md, section 5.  The limits were
fixed there before any program output.  The comparison with the base program (P1) and
the faults put in on purpose (P8) are recorded in section 7 there; the unit part of P6
is in tests/test_psv_p2_lbfgs.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from tests.test_psv_p2_lbfgs import LBFGS, Reference
from tests.test_sh_spatfilter_01_unit import harness as operator_harness  # noqa: F401  (fixture)
from tests.test_sh_spatfilter_01_unit import run as run_operator
from tests.utilities import psv_topo_c1_case as case
from tests.utilities import psv_topo_c1_gradient_case as gc
from tests.utilities import psv_topo_c1_smooth_case as sm

pytestmark = pytest.mark.integration

STEP_LIMIT = 1.0e-5          # P3
SYMMETRY_LIMIT = 1.0e-5      # P4
RECURSION_LIMIT = 1.0e-4     # P6, program
WD, WD1, FREQUENCY = 0.5, 0.3, 30.0
LOWER, UPPER = (450.0, 290.0), (680.0, 390.0)        # Vp, Vs: cells at their bounds from the start
DEPTH = dict(SWS_TAPER_GRAD_TOPO=1, TOPOTAPER_LENGTH=3.0, RECTAPER_FLOOR=0.01)
BOUNDS = dict(OPT_BOUNDS=1, VPLOWERLIM=LOWER[0], VSLOWERLIM=LOWER[1], VPUPPERLIM=UPPER[0], VSUPPERLIM=UPPER[1])


@pytest.fixture(scope="module")
def valley(repository_root: Path, tmp_path_factory) -> tuple[gc.Case, np.ndarray]:
    root = tmp_path_factory.mktemp("smooth")
    c = gc.Case("V")
    return c, gc.observe(gc.build_harness(repository_root, root / "harness"), root / "observed", c)


def column(mode: int, **changes) -> dict:
    return {**gc.STAGE, "SPATFILTER": mode, "WD_DAMP": WD, "WD_DAMP1": WD1, "FC_END": FREQUENCY, **changes}


def bounded(c: gc.Case) -> np.ndarray:
    model = c.model.astype("<f4")
    for k in range(2):
        model[k] = np.clip(model[k], np.float32(LOWER[k]), np.float32(UPPER[k]))
    return model


def invert(binary: Path, mpiexec: str, root: Path, valley, mode: int, model=None, stage: dict | None = None,
           later: tuple = (), **settings):
    """One run; returns its directory and its output."""
    c, observed = valley
    gc.fwi_deck(root, c, observed, model, stages=(column(mode, **(stage or {})), *later),
                **{**dict(OPT_STEP_SCALING=3, INV_MOD_OUT=1, OPT_DIAG_OUT=1), **settings})
    run = case.run(binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    return root, run.stdout


def results(root: Path) -> dict[str, bytes]:
    """Models, diagnostic fields and report of a run."""
    files = [*(root / "model").glob("inv*"), *(root / "jacobian").glob("j_p2*"), root / "jacobian/j.active_fwi.json"]
    assert len(files) > 6
    return {str(f.relative_to(root)): f.read_bytes() for f in files}


def objectives(text: str) -> list[str]:
    return re.findall(r"P6-C1: iteration \d+, (?:gradient|trial model): J \S+", text)


SETTINGS = {
    "descent": dict(ITERMAX=3),
    "lbfgs": dict(ITERMAX=3, OPT_LBFGS=1, **BOUNDS, **DEPTH),
}


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_p1_switched_off_the_other_columns_have_no_effect(denise_binary: Path, mpiexec: str, tmp_path: Path, valley,
                                                          name: str) -> None:
    model = bounded(valley[0])
    plain, text = invert(denise_binary, mpiexec, tmp_path / "plain", valley, 0, model,
                         dict(WD_DAMP=0.0, WD_DAMP1=0.0, FC_END=0.0), **SETTINGS[name])
    other, text_other = invert(denise_binary, mpiexec, tmp_path / "other", valley, 0, model,
                               dict(WD_DAMP=-3.0, WD_DAMP1=7.0), **SETTINGS[name])
    assert results(plain) == results(other) and objectives(text) == objectives(text_other)
    assert "P6-C1 smoothing" not in text + text_other


@pytest.fixture(scope="module")
def first_steps(denise_binary: Path, mpiexec: str, tmp_path_factory, valley) -> dict:
    """One iteration without smoothing: raw gradient and J."""
    return dict(zip(("root", "text"), invert(denise_binary, mpiexec, tmp_path_factory.mktemp("off") / "run", valley, 0,
                                             bounded(valley[0]))))


STEPS = {
    "constant_width": (3, dict()),
    "width_per_cell": (4, dict()),
    "class_scaling": (3, dict(OPT_STEP_SCALING=2, **DEPTH)),
    "scaling_per_class": (4, dict(OPT_STEP_SCALING=4, **DEPTH)),
    "depth_weight_and_bounds": (3, dict(**DEPTH, **BOUNDS)),
    "per_cell_depth_and_bounds": (4, dict(**DEPTH, **BOUNDS)),
    "source_taper": (3, dict(SWS_TAPER_CIRCULAR_PER_SHOT=1, SRTSHAPE=3, SRTRADIUS=3.0)),
}


@pytest.mark.parametrize("name", sorted(STEPS))
def test_p2_p3_gradient_unchanged_and_first_step(denise_binary: Path, mpiexec: str, tmp_path: Path, valley, first_steps,
                                                 name: str) -> None:
    """Raw gradient and J bitwise; the step against the formula of section 4."""
    c, free = valley[0], ~valley[0].fixed
    mode, settings = STEPS[name]
    model = bounded(c)
    root, text = invert(denise_binary, mpiexec, tmp_path / "run", valley, mode, model, **settings)
    for k in sm.CLASSES:
        file = f"jacobian/j_p2_stage_1_it_1.grad.{k}"
        assert (root / file).read_bytes() == (first_steps["root"] / file).read_bytes()
    assert objectives(text)[0] == objectives(first_steps["text"])[0]
    gradient = sm.diagnostic(root, "grad", 1)
    field = sm.diagnostic(root, "tapered", 1) if "SRTSHAPE" in settings else gradient
    weight = sm.depth_weight(free, gc.DH, 3.0, 0.01) if "RECTAPER_FLOOR" in settings else np.ones(free.shape)
    stop = np.zeros(gradient.shape, bool)
    if "OPT_BOUNDS" in settings:
        stop = sm.blocked(model, gradient, tuple(zip(LOWER, UPPER)), free)
        assert stop.any(axis=(1, 2)).all()
    smooth = sm.smoothers(mode, WD, WD1, FREQUENCY, model, free, gc.DH)
    want = sm.fallback(field, model, model, settings.get("OPT_STEP_SCALING", 3), smooth, weight, stop, free)
    got = sm.diagnostic(root, "step", 1)
    for k in range(2):
        error = np.abs(got[k] - want[k]).max() / np.abs(want[k]).max()
        print("P3", name, sm.CLASSES[k], f"{error:.2e}")
        assert error <= STEP_LIMIT
    assert not got[:, c.fixed].any() and not got[stop].any()
    lines = re.findall(r"P6-C1 smoothing: stage 1 SPATFILTER (\d) (v[ps]): reference frequency (\S+) Hz, "
                       r"mean velocity (\S+) m/s, sigma_x (\S+) to (\S+) cells, sigma_z (\S+) to (\S+) cells", text)
    assert [(int(line[0]), line[1], float(line[2])) for line in lines] == [(mode, "vp", FREQUENCY), (mode, "vs", FREQUENCY)]
    for line, s, k in zip(lines, smooth, range(2)):
        assert float(line[3]) == pytest.approx(model[k][free].astype(float).mean(), rel=1e-7)
        assert [float(v) for v in line[4:]] == pytest.approx(
            [s.sx[free].min(), s.sx[free].max(), s.sz[free].min(), s.sz[free].max()], rel=1e-6)


def test_p3_every_stage_has_its_own_widths(denise_binary: Path, mpiexec: str, tmp_path: Path, valley) -> None:
    """The second stage takes mode, frequency and velocities of its own; the third is not smoothed."""
    free, start = ~valley[0].fixed, bounded(valley[0])
    root, text = invert(denise_binary, mpiexec, tmp_path / "run", valley, 3, start,
                        later=(column(4, FC_END=20.0), column(0)), **DEPTH)
    model = gc.read_model(root, "model/inv_stage_1_it_1")
    assert (model[:2, free] != start[:2, free]).any()
    means = re.findall(r"P6-C1 smoothing: stage (\d) SPATFILTER (\d) v[ps]: reference frequency (\S+) Hz, mean velocity (\S+) m/s", text)
    assert [m[:3] for m in means] == [("1", "3", "30")] * 2 + [("2", "4", "20")] * 2
    weight, none = sm.depth_weight(free, gc.DH, 3.0, 0.01), np.zeros((2, gc.NX, gc.NY), bool)
    for k in range(2):
        assert float(means[2 + k][3]) == pytest.approx(model[k][free].astype(float).mean(), rel=1e-7)
    plain = [lambda v: v] * 2
    last = gc.read_model(root, "model/inv_stage_2_it_1")
    for stage, base, smooth in ((2, model, sm.smoothers(4, WD, WD1, 20.0, model, free, gc.DH)), (3, last, plain)):
        want = sm.fallback(sm.diagnostic(root, "grad", 1, stage), base, base, 3, smooth, weight, none, free)
        got = sm.diagnostic(root, "step", 1, stage)
        for k in range(2):
            assert np.abs(got[k] - want[k]).max() <= STEP_LIMIT * np.abs(want[k]).max()


@pytest.mark.parametrize("mode", [3, 4])
def test_p3_p4_operator_on_the_mask_of_the_valley(operator_harness: Path, tmp_path: Path, valley, mode: int) -> None:  # noqa: F811
    c, free = valley[0], ~valley[0].fixed
    rng = np.random.default_rng(20261229)
    u, v = rng.normal(size=(2, gc.NX, gc.NY))
    outside = np.where(free, v, 1.0e6)
    for k in range(2):
        status, _, statuses, (su, sv, so) = run_operator(
            operator_harness, tmp_path / str(k), mask=free.T.astype("<f4"), primary=c.model[k].T, rho=c.model[2].T,
            vectors=[u.T, v.T, outside.T], mode=mode, params=(WD, WD1, FREQUENCY, gc.DH))
        assert status == 0 and statuses == [0, 0, 0]
        want = sm.smoothers(mode, WD, WD1, FREQUENCY, c.model, free, gc.DH)[k](v)
        error = np.abs(sv.T - want).max() / np.abs(want).max()
        a, b = float((u * free * sv.T).sum()), float((v * free * su.T).sum())
        print("P3/P4", mode, sm.CLASSES[k], f"{error:.2e} {abs(a - b) / abs(a):.2e}")
        assert error <= STEP_LIMIT and abs(a - b) <= SYMMETRY_LIMIT * abs(a)
        assert float((u * free * su.T).sum()) >= 0 and float((v * free * sv.T).sum()) >= 0
        assert not sv.T[~free].any() and np.array_equal(sv, so)


@pytest.mark.parametrize("mode", [3, 4])
@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_p5_fixed_cells_and_values_above_the_surface(denise_binary: Path, mpiexec: str, tmp_path: Path, valley, mode: int,
                                                     name: str) -> None:
    c, model = valley[0], bounded(valley[0])
    root, text = invert(denise_binary, mpiexec, tmp_path / "run", valley, mode, model, **SETTINGS[name])
    changed = model.copy()
    changed[:, c.above] *= np.float32(0.8)
    if "OPT_BOUNDS" in SETTINGS[name]:                 # the program wants the start model inside the bounds everywhere
        for k in range(2):
            changed[k][c.above] = np.float32(LOWER[k])
    other, text_other = invert(denise_binary, mpiexec, tmp_path / "other", valley, mode, changed, **SETTINGS[name])
    assert objectives(text) == objectives(text_other) and len(gc.program_objective(text)) == 3
    for iteration in (1, 2, 3):
        name_ = f"model/inv_stage_1_it_{iteration}"
        a, b = gc.read_model(root, name_), gc.read_model(other, name_)
        assert a[:, c.fixed].tobytes() == model[:, c.fixed].astype("<f4").tobytes()
        assert b[:, c.fixed].tobytes() == changed[:, c.fixed].astype("<f4").tobytes()
        assert a[:, ~c.above].tobytes() == b[:, ~c.above].tobytes()
    values = gc.program_objective(text)
    assert values[2] < values[1] < values[0] and gc.program_objective(text, "trial model")[-1] < values[2]


@pytest.mark.parametrize("mode", [3, 4])
def test_p6_lbfgs_of_the_program_against_the_recursion(denise_binary: Path, mpiexec: str, tmp_path: Path, valley,
                                                       mode: int) -> None:
    """Five iterations with depth weight and bounds, local scaling x = m / m_s."""
    c, free = valley[0], ~valley[0].fixed
    start = bounded(c)
    root, text = invert(denise_binary, mpiexec, tmp_path / "run", valley, mode, start, ITERMAX=5, OPT_LBFGS=1, OPT_LBFGS_M=3,
                        **BOUNDS, **DEPTH)
    actions = re.findall(r"Exact PSV L-BFGS: stage 1 iteration \d+ action (\S+)", text)
    assert actions[0] == "sd_empty" and actions.count("lbfgs") >= 3, actions
    smooth = sm.smoothers(mode, WD, WD1, FREQUENCY, start, free, gc.DH)
    weight = sm.depth_weight(free, gc.DH, 3.0, 0.01)
    reference = Reference(3, free)
    reference.smooth = lambda field: np.array([smooth[k](field[k]) for k in range(2)])
    reference.begin(start[:2].astype(float), local=True)
    for iteration, action in enumerate(actions, 1):
        model = (start if iteration == 1 else gc.read_model(root, f"model/inv_stage_1_it_{iteration - 1}"))[:2]
        gradient = sm.diagnostic(root, "grad", iteration)
        stop = sm.blocked(model, gradient, tuple(zip(LOWER, UPPER)), free)
        top = [float(np.abs(model[k][free]).max()) for k in range(2)]
        plain = sm.fallback(gradient, model, start, 3, smooth, weight, stop, free)
        want, report = reference.step(model.astype(float), gradient, gradient, weight, top, plain,
                                      blocked=stop.astype(float), raw_pairs=True)
        assert (report["action"] == LBFGS) == (action == "lbfgs")
        got = sm.diagnostic(root, "step", iteration)
        for k in range(2):
            error = np.abs(got[k] - want[k]).max() / np.abs(want[k]).max()
            print("P6", mode, iteration, action, sm.CLASSES[k], int(stop[k].sum()), f"{error:.2e}")
            assert error <= RECURSION_LIMIT
        assert stop.any() and not got[stop].any()


REJECTIONS = {
    "mode_1": (dict(SPATFILTER=1), {}, "SPATFILTER must be 0, 3 or 4"),
    "mode_2": (dict(SPATFILTER=2), {}, "SPATFILTER must be 0, 3 or 4"),
    "mode_5": (dict(SPATFILTER=5), {}, "SPATFILTER must be 0, 3 or 4"),
    "mode_negative": (dict(SPATFILTER=-1), {}, "SPATFILTER must be 0, 3 or 4"),
    "width_0": (dict(WD_DAMP=0.0), {}, "WD_DAMP must be finite and > 0"),
    "width_nan": (dict(WD_DAMP="nan"), {}, "WD_DAMP must be finite and > 0"),
    "width_z_0": (dict(SPATFILTER=4, WD_DAMP1=0.0), {}, "WD_DAMP1 must be finite and > 0 with SPATFILTER 4"),
    "width_z_inf": (dict(SPATFILTER=4, WD_DAMP1="inf"), {}, "WD_DAMP1 must be finite and > 0 with SPATFILTER 4"),
    "frequency_0": (dict(FC_END=0.0), {}, "FC_END must be finite and > 0; without a filter it only sets the width"),
    "frequency_inf": (dict(FC_END="inf"), {}, "FC_END must be finite and > 0; without a filter it only sets the width"),
    "no_scaling": (dict(), dict(OPT_STEP_SCALING=0), "OPT_STEP_SCALING must not be 0"),
}


@pytest.mark.parametrize("name", sorted(REJECTIONS))
def test_p7_inadmissible_input_aborts(denise_binary: Path, mpiexec: str, tmp_path: Path, valley, name: str) -> None:
    c, observed = valley
    stage, settings, message = REJECTIONS[name]
    stage = {**column(3), **stage}
    root = gc.fwi_deck(tmp_path / "run", c, observed, stages=(gc.STAGE, stage), **settings)
    run = case.run(denise_binary, mpiexec, root, timeout=60)
    text = f"P6-C1 smoothing: stage 2, SPATFILTER {stage['SPATFILTER']}: {message}."
    assert run.returncode != 0 and text in run.stdout, run.stdout[-3000:]
    assert "P6-C1: iteration" not in run.stdout
