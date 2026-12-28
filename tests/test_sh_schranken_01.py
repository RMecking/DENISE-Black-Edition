"""SH-SCHRANKEN-01, driver level (docs/sh_schranken_01_contract.md 8) on the
32x32 SH-LBFGS-01 fixture (DH 10 m, Vs 2000 m/s, a slow patch of 1900 m/s,
CPML 6 cells), the SH-TOPO-FS-01 fixture and the SH-K8 fixture:

G1   OPT_BOUNDS 0 bitwise equal to the base binary
     (DENISE_SCHRANKEN_BASE_BINARY)
G3   logged step against the written models, J of the accepted trial against
     the next iteration; G5 blocked cells; G11 density and Q unchanged
G7   without contact to the bounds bitwise equal to OPT_BOUNDS 0
G8   rejected combinations
G9   1x1 against 2x1 and 1x2; shot groups
G10  air layer of 40 m/s, with mask file and with SH_TOPO_FS
G12  derivative of J along the executed step
G14  named stage ends with record 137 = 0 and 1

The rules themselves are checked in tests/test_sh_schranken_01_unit.py.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re

import numpy as np
import pytest

from tests.test_sh_k8_shot_parallel import (  # noqa: F401  (k8_case is used by name)
    ALL_ROWS as K8_ROWS, _assert_equal_runs as k8_equal, _fwi as k8_fwi, _ok as k8_ok, k8_case)
from tests.test_sh_lbfgs_01 import (  # noqa: F401  (driver_case is used by name)
    DRIVER_N, MODEL_SUFFIXES, SCALED_EPS, _lbfgs_log, _run_denise, _write_parameter,
    _write_workflow, driver_case)
from tests.test_sh_mask_01 import _file_mask, _ok, _patch, _switches, _write_mask_files
from tests.test_sh_precond_topo_01 import _append_records
from tests.test_sh_spatfilter_01 import _row, topo_case  # noqa: F401  (topo_case by name)
from tests.test_sh_topo_fs_01 import FW as TOPO_FW, _fwi_deck, _run
from tests.utilities import sh_topo_fs_case as topo

N = DRIVER_N
FW = 6
BASE_BINARY = os.environ.get("DENISE_SCHRANKEN_BASE_BINARY")
VS_ONLY = {"OPT_WEIGHT_RHO": "0.0", "OPT_WEIGHT_Q": "0.0"}
WIDE = (100.0, 5000.0)
TIGHT = (1998.5, 2001.0)             # contact within the first iterations
AT_UPPER = (1900.0, 2000.0)          # the whole start model sits on the upper bound

LINE = re.compile(
    r"Exact SH bounds: stage (\d+) iteration (\d+) alpha (\S+) clamped (\d+) blocked (\d+) "
    r"at_lower (\d+) at_upper (\d+) free (\d+) changed (\d+) trials (\d+) forwards (\d+) "
    r"parabola (\d) g\.s (\S+) J0 (\S+) J (\S+) state (\w+)")
KEYS = ("stage", "iteration", "alpha", "clamped", "blocked", "at_lower", "at_upper", "free",
        "changed", "trials", "forwards", "parabola", "gts", "j0", "j", "state")
OLD_LINE = re.compile(r"Exact SH bounds: stage (\d+) iteration (\d+) OPT_BOUNDS 0 "
                      r"reset_lower (\d+) reset_upper (\d+)")
END = re.compile(r"Exact SH stage end: stage (\d+) iteration (\d+) state (\w+) subcase (\w+)")
SUMMARY = re.compile(r"Exact SH stage summary: stage (\d+) state (\w+) subcase (\w+)")


def _fwi(case: dict, name: str, *, bounds=TIGHT, mode: int = 1, fail_next: int = 0,
         rows=None, itermax: int = 1, nprocx: int = 1, nprocy: int = 1, scaling: int = 1,
         precond: int = 0, lbfgs: int = 0, model: str = "model/start", legacy: dict | None = None,
         eps_scale: float = SCALED_EPS, diag: int = 1, binary: Path | None = None):
    root = case["root"]
    parameter = root / f"{name}.inp"
    _write_parameter(parameter, records=133, mode=1, model_prefix=model, grad_method=0,
                     inv_mod_out=1, inv_model_file=f"model/{name}", itermax=itermax,
                     nprocx=nprocx, nprocy=nprocy, eps_scale=eps_scale, scaling=scaling,
                     diag=diag, precond=precond, lbfgs=lbfgs)
    _patch(parameter, {**VS_ONLY, "VSLOWERLIM": bounds[0], "VSUPPERLIM": bounds[1],
                       "MISFIT_LOG_FILE": f"log/misfit_{name}", **(legacy or {})})
    _append_records(parameter, {"OPT_BOUNDS": mode, "OPT_LS_FAIL_NEXT_STAGE": fail_next})
    workflow = root / f"wf_{name}.inp"
    _write_workflow(workflow, rows or [_row()])
    return _run_denise(binary or case["binary"], case["mpiexec"], root, parameter, workflow,
                       ranks=nprocx * nprocy)


def _log(run) -> list[dict]:
    out = []
    for m in LINE.finditer(run.stdout):
        out.append({k: (v if k == "state" else float(v) if k in ("alpha", "gts", "j0", "j")
                        else int(v)) for k, v in zip(KEYS, m.groups())})
    return out


def _read(path: Path) -> np.ndarray:
    """[x, y] like the model files."""
    return np.fromfile(path, dtype="<f4").reshape(N, N)


def _field(case: dict, name: str, iteration: int, suffix: str, stage: int = 1) -> np.ndarray:
    return _read(case["root"] / f"model/{name}_stage_{stage}_it_{iteration}.{suffix}")


def _write_model(case: dict, name: str, vs: np.ndarray) -> str:
    root = case["root"]
    vs.astype("<f4").tofile(root / f"model/{name}.vs")
    for s in ("rho", "qs"):
        (root / f"model/{name}.{s}").write_bytes((root / f"model/start.{s}").read_bytes())
    return f"model/{name}"


def _j(case: dict, name: str) -> list[list[str]]:
    return [ln.split() for ln in (case["root"] / f"log/misfit_{name}").read_text().splitlines()
            if ln.strip()]


def _mask(file_mask: bool) -> np.ndarray:
    mask = np.zeros((N, N), bool)
    mask[FW:N - FW, FW:N - FW] = True
    return mask & (np.array(_file_mask()).T == 1.0) if file_mask else mask


# G3, G5, G11 -----------------------------------------------------------------

CONFIGS = {
    "plain": dict(),
    "max_norm": dict(scaling=2),
    "mask_taper_precond_lbfgs": dict(precond=2, lbfgs=1, mask=True),
    "smoothing_lbfgs": dict(precond=2, lbfgs=1, rows=[_row(spatfilter=3, wd=1.2)]),
}


@pytest.mark.integration
@pytest.mark.parametrize("config", sorted(CONFIGS))
def test_g3_g5_g11_three_iterations_with_contact(driver_case: dict, config: str) -> None:
    options = dict(CONFIGS[config])
    masked = options.pop("mask", False)
    if masked:
        options["legacy"] = _switches(
            driver_case, mask=_write_mask_files(driver_case["root"], "g3", _file_mask()),
            radius=25.0)
    name = f"g3_{config}"
    run = _fwi(driver_case, name, itermax=3, **options)
    _ok(run)
    log = _log(run)
    assert [r["iteration"] for r in log] == [1, 2, 3]
    base = _read(driver_case["root"] / "model/start.vs")
    free = _mask(masked)
    if masked:                                          # the source taper adds a few cells
        free &= _field(driver_case, name, 1, "update_mask") == 1.0
    lower, upper = TIGHT
    for k, row in enumerate(log):
        it = row["iteration"]
        g = _field(driver_case, name, it, "grad_vs").astype(np.float64)
        step = _field(driver_case, name, it, "step_vs")
        blocked = _field(driver_case, name, it, "blocked")
        model = _field(driver_case, name, it, "vs")
        # G5
        want = free & (((base <= lower) & (g > 0.0)) | ((base >= upper) & (g < 0.0)))
        assert np.array_equal(blocked == 1.0, want), it
        assert np.all(step[want] == 0.0)
        # projection of the logged step length (9 digits identify the binary32)
        trial = base - np.float32(row["alpha"]) * step
        expected = np.where(free & (step != 0.0), np.clip(trial, np.float32(lower),
                                                          np.float32(upper)), base)
        assert np.array_equal(model, expected), it
        # G3: executed step
        s = model.astype(np.float64) - base
        assert row["changed"] == np.count_nonzero(s)
        assert row["gts"] == pytest.approx(math.fsum((g * s).ravel()), rel=1e-11)
        assert row["clamped"] == np.count_nonzero(free & ((trial < lower) | (trial > upper)))
        assert row["free"] == free.sum() and row["blocked"] == want.sum()
        assert row["at_lower"] == np.count_nonzero(model[free] <= lower)
        assert row["at_upper"] == np.count_nonzero(model[free] >= upper)
        assert row["gts"] < 0.0 and row["j"] <= row["j0"] + 1.0e-4 * row["gts"]
        if k:
            assert row["j0"] == pytest.approx(log[k - 1]["j"], rel=1.0e-6)
        assert np.array_equal(model[~free], base[~free])
        # G11
        for suffix in ("rho", "qs"):
            assert np.array_equal(_field(driver_case, name, it, suffix),
                                  _read(driver_case["root"] / f"model/start.{suffix}"))
        base = model
    assert sum(r["clamped"] for r in log) > 0 and sum(r["blocked"] for r in log) > 0
    assert [m[1:] for m in SUMMARY.findall(run.stdout)] == [("MAX_ITERATIONS", "none")]
    if options.get("lbfgs"):
        assert any(a["action"] == "lbfgs" and r["blocked"] > 0
                   for a, r in zip(_lbfgs_log(run), log))
    print("G3", config, [(r["clamped"], r["blocked"], r["at_lower"], r["at_upper"], r["forwards"])
                         for r in log],
          "J chain", max(abs(b["j0"] - a["j"]) / a["j"] for a, b in zip(log, log[1:])))


# G7 --------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("lbfgs", [0, 1])
def test_g7_without_contact_equal_to_the_old_mode(driver_case: dict, lbfgs: int) -> None:
    runs = {}
    for mode in (0, 1):
        name = f"g7_{lbfgs}_{mode}"
        runs[mode] = _fwi(driver_case, name, bounds=WIDE, mode=mode, itermax=3, precond=2,
                          lbfgs=lbfgs, rows=[_row(pro=0.0)])
        _ok(runs[mode])
    log = _log(runs[1])
    # precondition of the statement (contract 8, G7)
    assert len(log) == 3
    assert all(r["clamped"] == r["blocked"] == 0 and r["parabola"] == 1 for r in log), log
    root = driver_case["root"]
    old = {p.name.replace(f"g7_{lbfgs}_0", "X"): p for p in (root / "model").glob(f"g7_{lbfgs}_0_*")}
    new = {p.name.replace(f"g7_{lbfgs}_1", "X"): p for p in (root / "model").glob(f"g7_{lbfgs}_1_*")}
    assert old and {k for k in new if not k.endswith(".blocked")} == set(old)
    for key in old:
        assert old[key].read_bytes() == new[key].read_bytes(), key
    assert [r[:4] for r in _j(driver_case, f"g7_{lbfgs}_0")] == \
        [r[:4] for r in _j(driver_case, f"g7_{lbfgs}_1")]
    assert OLD_LINE.findall(runs[0].stdout) == [("1", str(k), "0", "0") for k in (1, 2, 3)]


# G8 --------------------------------------------------------------------------

NAN = float("nan")
REJECTED = {
    "value": (dict(mode=2), "OPT_BOUNDS"),
    "invmat1": (dict(legacy={"INVMAT1": 3}, model="model/start_mu"), "requires INVMAT1 = 1"),
    "no_scaling": (dict(scaling=0, legacy={"OPT_WEIGHT_RHO": "1.0", "OPT_WEIGHT_Q": "1.0"}),
                   "requires OPT_STEP_SCALING 1 or 2"),
    "rho_active": (dict(legacy={"OPT_WEIGHT_RHO": "1.0"}), "density and Q to be inactive, but stage 1"),
    "q_active_stage_2": (dict(legacy={"OPT_WEIGHT_Q": "1.0"}, late_q=True),
                         "density and Q to be inactive, but stage 2"),
    "bounds_equal": (dict(bounds=(2000.0, 2000.0)), "0 < VSLOWERLIM < VSUPPERLIM"),
    "bounds_nan": (dict(bounds=(1000.0, NAN)), "0 < VSLOWERLIM < VSUPPERLIM"),
    "lower_zero": (dict(bounds=(0.0, 3000.0)), "0 < VSLOWERLIM < VSUPPERLIM"),
    "start_outside": (dict(bounds=(1000.0, 1999.0)),
                      "400 free cells of the start model lie outside VSLOWERLIM 1000 .. "
                      "VSUPPERLIM 1999 (first: i 7 j 7 Vs 2000)"),
    "next_stage_alone": (dict(mode=0, fail_next=1),
                         "(record 137) = 1 requires OPT_BOUNDS (record 136) = 1"),
    "next_stage_value": (dict(fail_next=2), "OPT_LS_FAIL_NEXT_STAGE"),
}


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(REJECTED))
def test_g8_rejected_combinations(driver_case: dict, name: str) -> None:
    options, message = REJECTED[name]
    options = dict(options)
    if options.pop("late_q", False):                   # Q inactive in stage 1, active in stage 2
        late, on = _row().split(), _row().split()
        late[12] = "99"
        options["rows"] = [" ".join(late), " ".join(on)]
    run = _fwi(driver_case, f"g8_{name}", nprocx=2 if name == "start_outside" else 1, **options)
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout, run.stdout[-3000:]
    assert message in run.stdout, run.stdout[-3000:]
    assert "TDFWI ITERATION" not in run.stdout
    assert not list((driver_case["root"] / "model").glob(f"g8_{name}_*"))


@pytest.mark.integration
def test_g8_weights_with_late_start_are_inactive(driver_case: dict) -> None:
    """Weight 1, but the classes would start after ITERMAX (contract 2)."""
    row = _row().split()
    row[11] = row[12] = "5"
    run = _fwi(driver_case, "g8_late", rows=[" ".join(row)],
               legacy={"OPT_WEIGHT_RHO": "1.0", "OPT_WEIGHT_Q": "1.0"})
    _ok(run)
    assert len(_log(run)) == 1


@pytest.mark.integration
@pytest.mark.parametrize("mode", [0, 1])
def test_negative_itermax_still_does_nothing(driver_case: dict, mode: int) -> None:
    """docs/sh_objective_only_01_contract.md: no iteration, no model, no error."""
    name = f"g8_negative_{mode}"
    run = _fwi(driver_case, name, mode=mode, fail_next=mode, itermax=-1)
    _ok(run)
    assert "TDFWI ITERATION" not in run.stdout and "Exact SH stage" not in run.stdout
    assert not list((driver_case["root"] / "model").glob(f"{name}_*"))
    assert not (driver_case["root"] / f"log/misfit_{name}").exists()


# G9 --------------------------------------------------------------------------

@pytest.mark.integration
def test_g9_decompositions(driver_case: dict) -> None:
    """First iteration with the whole start model on the upper bound.  The smoothing
    carries the direction into the blocked cells: the driver has to clear it again and
    to restore the norm (contract section 4, steps 3 and 4)."""
    reference = None
    inside = _mask(False)
    start = _read(driver_case["root"] / "model/start.vs").astype(np.float64)[inside]
    norm = np.sqrt(np.mean(start ** 2))                 # RMS of the base model, weight 1
    for px, py in ((1, 1), (2, 1), (1, 2)):
        name = f"g9_{px}{py}"
        run = _fwi(driver_case, name, bounds=AT_UPPER, nprocx=px, nprocy=py, precond=2,
                   rows=[_row(spatfilter=3, wd=1.2)])
        _ok(run)
        row = _log(run)[0]
        step, blocked = (_field(driver_case, name, 1, s).astype(np.float64)
                         for s in ("step_vs", "blocked"))
        assert 0 < row["blocked"] < row["free"]
        assert row["changed"] > 0 and np.any(step != 0.0)
        assert np.all(step[blocked == 1.0] == 0.0)
        rms = np.sqrt(np.mean(step[inside & (blocked == 0.0)] ** 2))
        assert abs(rms / norm - 1.0) <= 1.0e-6, (rms, norm)
        if reference is None:
            reference = step, blocked, row
            continue
        spread = np.abs(step - reference[0]).max() / np.abs(reference[0]).max()
        print(f"G9 {px}x{py}: blocked {row['blocked']} largest difference {spread:.1e}")
        assert spread <= 1.0e-6
        assert np.array_equal(blocked, reference[1])
        assert row["blocked"] == reference[2]["blocked"]


@pytest.mark.integration
def test_g9_shot_groups_bitwise_equal(k8_case: dict) -> None:
    kwargs = dict(rows=K8_ROWS, records={"OPT_BOUNDS": 1, "OPT_LS_FAIL_NEXT_STAGE": 1},
                  legacy={**VS_ONLY, "VSLOWERLIM": 1990.0, "VSUPPERLIM": 2004.0})
    ref = k8_fwi(k8_case, "g9_b1", groups=1, **kwargs)
    k8_ok(ref)
    log = _log(ref)
    assert {r["stage"] for r in log} == {1, 2} and any(r["blocked"] > 0 for r in log), log
    run = k8_fwi(k8_case, "g9_b2", groups=2, **kwargs)
    k8_ok(run)
    assert LINE.findall(run.stdout) == LINE.findall(ref.stdout)
    assert k8_equal(k8_case, "g9_b1", ref, "g9_b2", run) > 0


# G10 -------------------------------------------------------------------------

@pytest.mark.integration
def test_g10_air_layer_with_mask_file(driver_case: dict) -> None:
    root = driver_case["root"]
    vs = _read(root / "model/start.vs").copy()
    vs[:, :9] = 40.0                                      # rows j = 1..9, fixed by the mask file
    model = _write_model(driver_case, "g10_start", vs)
    mask = _write_mask_files(root, "g10", _file_mask())
    run = _fwi(driver_case, "g10", itermax=2, precond=2, lbfgs=1, model=model,
               legacy=_switches(driver_case, mask=mask))
    _ok(run)
    log = _log(run)
    assert len(log) == 2 and sum(r["clamped"] for r in log) > 0
    fixed = ~_mask(True)
    for it in (1, 2):
        now = _field(driver_case, "g10", it, "vs")
        assert np.array_equal(now[fixed], vs[fixed]) and np.all(now[:, :9] == 40.0)
        assert not np.array_equal(now[~fixed], vs[~fixed])
        assert now[~fixed].min() >= TIGHT[0] and now[~fixed].max() <= TIGHT[1]
    # the same model without the mask file is rejected with the hint
    run = _fwi(driver_case, "g10_nomask", model=model)
    assert "free cells of the start model lie outside" in run.stdout
    assert "with the mask file (SWS_TAPER_FILE = 1)" in run.stdout
    assert "TDFWI ITERATION" not in run.stdout


@pytest.mark.integration
def test_g10_topography_without_mask_file(topo_case: dict) -> None:
    c = topo_case
    root, nx, ny = c["root"], c["nx"], c["ny"]
    row = topo.workflow_row().split()
    row[13], row[14] = "3", "0.5"                          # smoothing reaches across the surface
    topo.write_workflow(root / "wf_g10.inp", [" ".join(row)])
    deck = _fwi_deck(c, "g10", "model/start", 2, OPT_LBFGS=1, OPT_PRECOND=2, SWS_TAPER_FILE=0,
                     OPT_BOUNDS=1, VSLOWERLIM=299.0, VSUPPERLIM=440.0)
    run = _run(c["binary"], c["mpiexec"], root, deck, workflow="wf_g10.inp")
    assert run.returncode == 0, run.stdout[-4000:]
    log = _log(run)
    air = c["soil"] < 0.5
    inner = np.zeros((nx, ny), bool)
    inner[TOPO_FW:nx - TOPO_FW, TOPO_FW:ny - TOPO_FW] = True
    start = np.fromfile(root / "model/start.vs", dtype="<f4").reshape(nx, ny)
    assert len(log) == 2 and sum(r["clamped"] for r in log) > 0
    assert all(r["free"] == np.count_nonzero(inner & ~air) for r in log)
    for it in (1, 2):
        now = topo.read_field(root / f"model/g10_stage_1_it_{it}.vs", nx, ny)
        assert np.all(now[air] == 40.0), it
        assert np.array_equal(now[~inner], start[~inner]), it
        assert now[inner & ~air].min() >= 299.0


# G12 -------------------------------------------------------------------------

def _objective(case: dict, name: str, vs: np.ndarray) -> float:
    """J of a model: J0 of the first iteration."""
    run = _fwi(case, name, model=_write_model(case, name, vs), bounds=WIDE, diag=0)
    _ok(run)
    return _log(run)[0]["j0"]


@pytest.mark.integration
@pytest.mark.parametrize("where", ["inside", "at_the_bound"])
def test_g12_derivative_along_the_executed_step(driver_case: dict, where: str) -> None:
    """d/dt J(base + t s) at t = 0 against the logged g.s; s is scaled to a
    largest change of 8 m/s (as in SH-MASK-01, M7)."""
    name = f"g12_{where}"
    bounds, limit = (WIDE, 5.0e-3) if where == "inside" else (AT_UPPER, 1.0e-2)
    run = _fwi(driver_case, name, bounds=bounds, precond=2)
    _ok(run)
    row = _log(run)[0]
    base = _read(driver_case["root"] / "model/start.vs").astype(np.float64)
    s = _field(driver_case, name, 1, "vs").astype(np.float64) - base
    h = 8.0 / np.abs(s).max()
    if where == "inside":
        assert row["clamped"] == row["blocked"] == 0
        points, weights = (-2, -1, 1, 2), (1 / 12, -8 / 12, 8 / 12, -1 / 12)
    else:
        assert row["blocked"] > 0 and s.max() <= 0.0      # only inward moves are left
        points, weights = (0, 1, 2, 3), (-11 / 6, 3.0, -1.5, 1 / 3)
    j = [_objective(driver_case, f"{name}_{k}", base + k * h * s) for k in points]
    derivative = sum(w * v for w, v in zip(weights, j)) / h
    error = abs(derivative - row["gts"]) / abs(row["gts"])
    print(f"G12 {where}: g.s {row['gts']:.6e} differences {derivative:.6e} rel {error:.2e}")
    assert row["gts"] < 0.0 and error <= limit


# G14 -------------------------------------------------------------------------

def _stage_model(case: dict, name: str, stage: int) -> dict:
    return {s: (case["root"] / f"model/{name}_stage_{stage}.{s}").read_bytes()
            for s in MODEL_SUFFIXES}


@pytest.fixture(scope="module")
def all_blocked(driver_case: dict) -> str:
    """Mask file whose free cells all want to rise in iteration 1."""
    run = _fwi(driver_case, "g14_gradient", bounds=WIDE)
    _ok(run)
    g = _field(driver_case, "g14_gradient", 1, "grad_vs")
    grid = [[1.0 if g[x, y] < 0.0 else 0.0 for x in range(N)] for y in range(N)]
    assert sum(map(sum, grid)) > 20
    return _write_mask_files(driver_case["root"], "g14", grid)


@pytest.mark.integration
@pytest.mark.parametrize("fail_next", [0, 1])
def test_g14_all_cells_blocked(driver_case: dict, all_blocked: str, fail_next: int) -> None:
    name = f"g14_blocked_{fail_next}"
    run = _fwi(driver_case, name, bounds=AT_UPPER, fail_next=fail_next, itermax=2,
               rows=[_row(), _row()], legacy=_switches(driver_case, mask=all_blocked))
    ends = END.findall(run.stdout)
    if fail_next == 0:
        assert run.returncode != 0 and ends == [("1", "1", "STATIONARY", "all_blocked")]
        assert "stage 1 ended in iteration 1 as STATIONARY (all_blocked)" in run.stdout
        assert not (driver_case["root"] / f"model/{name}_stage_1.vs").exists()
        return
    _ok(run)                                              # STATIONARY is not an error
    assert ends == [(str(k), "1", "STATIONARY", "all_blocked") for k in (1, 2)]
    assert SUMMARY.findall(run.stdout) == [(str(k), "STATIONARY", "all_blocked") for k in (1, 2)]
    for stage in (1, 2):
        for suffix, raw in _stage_model(driver_case, name, stage).items():
            assert raw == driver_case["start_bytes"][f".{suffix}"], (stage, suffix)
    assert not (driver_case["root"] / f"log/misfit_{name}").read_text().strip()


@pytest.mark.integration
@pytest.mark.parametrize("fail_next", [0, 1])
def test_g14_no_acceptable_trial(driver_case: dict, fail_next: int) -> None:
    """One trial only (STEPMAX 0) with a step that is far too large; with
    record 137 = 1 on two processes."""
    name = f"g14_armijo_{fail_next}"
    run = _fwi(driver_case, name, bounds=(1500.0, 2500.0), fail_next=fail_next, itermax=2,
               rows=[_row(), _row()], eps_scale=0.3, legacy={"STEPMAX": 0}, nprocx=1 + fail_next)
    ends = END.findall(run.stdout)
    assert run.returncode != 0
    if fail_next == 0:
        assert ends == [("1", "1", "LINESEARCH_FAILED", "armijo")], run.stdout[-3000:]
        assert not (driver_case["root"] / f"model/{name}_stage_1.vs").exists()
        return
    assert ends == [(str(k), "1", "LINESEARCH_FAILED", "armijo") for k in (1, 2)]
    assert SUMMARY.findall(run.stdout) == [(str(k), "LINESEARCH_FAILED", "armijo") for k in (1, 2)]
    assert "2 of 2 stages ended in LINESEARCH_FAILED" in run.stdout
    for stage in (1, 2):
        for suffix, raw in _stage_model(driver_case, name, stage).items():
            assert raw == driver_case["start_bytes"][f".{suffix}"], (stage, suffix)


@pytest.mark.integration
def test_g14_later_stage_continues_from_the_last_accepted_model(driver_case: dict) -> None:
    """Stage 1 ends in iteration 2 or later or by ITERMAX; stage 2 starts from
    exactly its last accepted model."""
    name = "g14_next"
    run = _fwi(driver_case, name, fail_next=1, itermax=2, rows=[_row(), _row()], precond=2, lbfgs=1)
    log = _log(run)
    first = [r for r in log if r["stage"] == 1]
    second = [r for r in log if r["stage"] == 2]
    assert first and second and len(SUMMARY.findall(run.stdout)) == 2
    last = _field(driver_case, name, first[-1]["iteration"], "vs")
    assert second[0]["j0"] == pytest.approx(first[-1]["j"], rel=1.0e-6)
    step = _field(driver_case, name, 1, "step_vs", stage=2)
    now = _field(driver_case, name, 1, "vs", stage=2)
    free = _mask(False)
    trial = np.clip(last - np.float32(second[0]["alpha"]) * step, np.float32(TIGHT[0]),
                    np.float32(TIGHT[1]))
    assert np.array_equal(now, np.where(free & (step != 0.0), trial, last))


# G1 --------------------------------------------------------------------------

BASE_CONFIGS = {
    "plain": dict(),
    "mask_taper_precond": dict(precond=2, mask=True),
    "lbfgs_smoothing": dict(precond=2, lbfgs=1, rows=[_row(spatfilter=3, wd=1.2), _row()]),
    "two_processes": dict(precond=2, lbfgs=1, nprocx=2),
}


@pytest.mark.integration
@pytest.mark.optional_prerequisite
@pytest.mark.skipif(not BASE_BINARY, reason="DENISE_SCHRANKEN_BASE_BINARY not set")
@pytest.mark.parametrize("bounds", [WIDE, TIGHT], ids=["wide", "tight"])
@pytest.mark.parametrize("config", sorted(BASE_CONFIGS))
def test_g1_old_mode_bitwise_equal_to_base(driver_case: dict, config: str, bounds) -> None:
    options = dict(BASE_CONFIGS[config])
    if options.pop("mask", False):
        options["legacy"] = _switches(
            driver_case, mask=_write_mask_files(driver_case["root"], "g1", _file_mask()),
            radius=55.0)
    tag = f"{config}_{int(bounds[0])}"
    files, lines = {}, {}
    for which, binary in (("base", Path(BASE_BINARY)), ("cand", None)):
        name = f"g1_{which}_{tag}"
        run = _fwi(driver_case, name, mode=0, bounds=bounds, itermax=3, binary=binary, **options)
        _ok(run)
        files[which] = {p.name.replace(name, "X"): p.read_bytes()
                        for p in (driver_case["root"] / "model").glob(f"{name}_*")}
        files[which]["misfit"] = "\n".join(" ".join(r) for r in _j(driver_case, name)).encode()
        lines[which] = [ln.strip().replace(name, "X") for ln in run.stdout.splitlines()
                        if ln.startswith("Exact SH") and "OPT_BOUNDS 0" not in ln]
        resets = OLD_LINE.findall(run.stdout)
        assert bool(resets) == (which == "cand")
    assert len(files["base"]) > 10 and files["base"].keys() == files["cand"].keys()
    for key in files["base"]:
        assert files["base"][key] == files["cand"][key], key
    assert lines["base"] == lines["cand"]
    if bounds is TIGHT:
        assert any(int(lo) + int(hi) > 0 for _, _, lo, hi in resets)
    print(tag, "files", len(files["base"]), "resets", [(int(a), int(b)) for *_, a, b in resets])
