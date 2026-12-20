"""SH-SPATFILTER-01: smoothing of the search direction in the exact visco-SH
FWI (docs/sh_spatfilter_01_contract.md), driver level on the 32x32
SH-LBFGS-01 fixture (DH 10 m, Vs 2000 m/s, CPML 6 cells):

P1  SPATFILTER 0 bitwise equal to the base binary (DENISE_SPATFILTER_BASE_BINARY);
P2  raw gradient of iteration 1 unchanged by the filter;
F1  fallback direction = P^(1/2) S P^(1/2) g up to the class scale, against the
    independent reference (contract 4);
F2  stage log: sigma and Cbar as contract 3;
P4  models after one iteration on 1x1 and 2x2 within 4 ulp; step spread between
    decompositions not larger than with SPATFILTER 0;
P5  CUDA against CPU with the filter, steps within the SH-CUDA-01 gradient
    limit (relative L2 1e-3); P1 on CUDA against a base denise_cuda
    (DENISE_SPATFILTER_BASE_CUDA_BINARY), both need denise_cuda and a device;
P6  L-BFGS with the filter: Euclidean descent value (E5), J decreases, fixed
    cells unchanged, two stages with modes 3 and 4;
T1  SH_TOPO_FS 1 without a mask file (review note B3, finding B1): every air
    node is outside M (contract 3), so the step is exactly 0 in air, air
    model values stay unchanged and Cbar is the mean Vs over the soil cells
    of the update mask; fallback and L-BFGS step, OPT_PRECOND 0 and 2;
G1  parallel shot groups (SH-K8): two groups bitwise equal to one group;
C1  configuration aborts before the first iteration, naming the violated
    condition (review note B5).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import struct

import numpy as np
import pytest

from tests.test_sh_lbfgs_01 import (  # noqa: F401  (driver_case is used by name)
    DRIVER_N, MODEL_SUFFIXES, SCALED_EPS, _files, _grids, _lbfgs_log, _read_native,
    _run_denise, _to_grid, _write_parameter, _write_workflow, driver_case)
from tests.test_sh_mask_01 import _file_mask, _misfit, _ok, _patch, _switches, _write_mask_files
from tests.test_sh_k8_shot_parallel import (  # noqa: F401  (k8_case is used by name)
    ALL_ROWS as K8_ROWS, _assert_equal_runs as k8_equal, _fwi as k8_fwi, _ok as k8_ok, k8_case)
from tests.test_sh_topo_fs_01 import FW as TOPO_FW, _fwi_deck, _run, _topo_case
from tests.utilities import sh_spatfilter_01_reference as ref
from tests.utilities import sh_topo_fs_case as topo

N = DRIVER_N
DH = 10.0
BASE_BINARY = os.environ.get("DENISE_SPATFILTER_BASE_BINARY")
BASE_CUDA_BINARY = os.environ.get("DENISE_SPATFILTER_BASE_CUDA_BINARY")
CUDA_RELATIVE_L2 = 1.0e-3             # SH-CUDA-01, raw gradient per class
GRAD_SUFFIXES = ("grad_vs", "grad_rho", "grad_qs")
STEP_SUFFIXES = ("step_vs", "step_rho", "step_qs")
DIRECTION_TOLERANCE = 1.0e-5          # F1: max abs diff / max abs reference
FILTER_LINE = re.compile(
    r"Exact SH spatial filter: stage (\d+) SPATFILTER (\d) WD_DAMP (\S+) WD_DAMP1 (\S+) "
    r"FC_high (\S+) Cbar (\S+) sigma_x (\S+) \.\. (\S+) cells \((\S+) \.\. (\S+) m\) "
    r"sigma_z (\S+) \.\. (\S+) cells")


def _row(*, spatfilter: int = 0, wd: float = 0.5, wd1: float = 0.5, pro: float = 0.0,
         fc_high: float = 20.0) -> str:
    values = [pro, 0, 0, fc_high, 2, 0, 1, 0, 0, 0, 0, 0, 0,
              spatfilter, wd, wd1, 0, 2, 0, 0, 0, 0.1, 0, 0, 10, 1, 1, 0, 0, 0]
    return " ".join(str(v) for v in values)


def _fwi(case: dict, name: str, rows: list[str], *, itermax: int = 1, nprocx: int = 1,
         nprocy: int = 1, scaling: int = 1, precond: int = 2, lbfgs: int = 0,
         legacy: dict | None = None, binary: Path | None = None, env: dict | None = None):
    output = f"model/{name}"
    root = case["root"]
    parameter = root / f"{name}.inp"
    _write_parameter(parameter, records=133, mode=1, model_prefix="model/start",
                     grad_method=0, inv_mod_out=1, inv_model_file=output, itermax=itermax,
                     nprocx=nprocx, nprocy=nprocy, eps_scale=SCALED_EPS, scaling=scaling,
                     diag=1, precond=precond, lbfgs=lbfgs)
    if legacy:
        _patch(parameter, legacy)
    workflow = root / f"wf_{name}.inp"
    _write_workflow(workflow, rows)
    misfit = root / "log/misfit"
    if misfit.exists():
        misfit.unlink()
    if env is None:
        run = _run_denise(binary or case["binary"], case["mpiexec"], root, parameter, workflow,
                          ranks=nprocx * nprocy)
    else:
        saved = dict(os.environ)
        os.environ.update(env)
        try:
            run = _run_denise(binary or case["binary"], case["mpiexec"], root, parameter,
                              workflow, ranks=nprocx * nprocy)
        finally:
            os.environ.clear()
            os.environ.update(saved)
    return run, output


def _masked(case: dict, tag: str) -> dict:
    return _switches(case, mask=_write_mask_files(case["root"], tag, _file_mask()), radius=55.0)


def _np(grid) -> np.ndarray:
    return np.array(grid, dtype=np.float64)


def _outputs(root: Path, output: str) -> dict:
    name = Path(output).name
    return {p.name.replace(name, "X"): p.read_bytes()
            for p in sorted((root / "model").glob(f"{name}_*"))}


def _ulps(a: np.ndarray, b: np.ndarray) -> int:
    ia = a.astype(np.float32).view(np.int32).astype(np.int64)
    ib = b.astype(np.float32).view(np.int32).astype(np.int64)
    return int(np.abs(ia - ib).max())


# P1 --------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.skipif(not BASE_BINARY, reason="DENISE_SPATFILTER_BASE_BINARY not set")
@pytest.mark.parametrize("config", ["sd_scaled", "precond_lbfgs_mask_taper"])
@pytest.mark.parametrize("procs", [(1, 1), (2, 2)])
def test_p1_spatfilter_0_bitwise_equal_to_base(driver_case: dict, config: str, procs) -> None:
    root = driver_case["root"]
    kwargs = {"sd_scaled": dict(scaling=1, precond=0),
              "precond_lbfgs_mask_taper": dict(scaling=1, precond=2, lbfgs=1,
                                               legacy=_masked(driver_case, "p1"))}[config]
    tag = f"{config}_{procs[0]}x{procs[1]}"
    rows = [_row(), _row()]
    base, bout = _fwi(driver_case, f"p1_base_{tag}", rows, itermax=2, nprocx=procs[0],
                      nprocy=procs[1], binary=Path(BASE_BINARY), **kwargs)
    _ok(base)
    base_log = _misfit(driver_case)
    cand, cout = _fwi(driver_case, f"p1_cand_{tag}", rows, itermax=2, nprocx=procs[0],
                      nprocy=procs[1], **kwargs)
    _ok(cand)
    assert [r[:-1] for r in _misfit(driver_case)] == [r[:-1] for r in base_log]
    a, b = _outputs(root, bout), _outputs(root, cout)
    assert a and a.keys() == b.keys()
    for key in a:
        assert a[key] == b[key], key
    assert "Exact SH spatial filter" not in cand.stdout


# P2, F1, F2 ------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("mode", [3, 4])
@pytest.mark.parametrize("precond", [2, 0])
def test_p2_f1_f2_first_iteration(driver_case: dict, mode: int, precond: int) -> None:
    legacy = _masked(driver_case, f"f1_{mode}_{precond}")
    off, oout = _fwi(driver_case, f"f1_off_{mode}_{precond}", [_row()], precond=precond,
                     legacy=legacy)
    _ok(off)
    on, out = _fwi(driver_case, f"f1_on_{mode}_{precond}", [_row(spatfilter=mode, wd=1.2, wd1=0.8)],
                   precond=precond, legacy=legacy)
    _ok(on)
    # P2: raw gradient bitwise unchanged
    fa = _files(driver_case, oout, 1, GRAD_SUFFIXES)
    fb = _files(driver_case, out, 1, GRAD_SUFFIXES)
    for s in GRAD_SUFFIXES:
        assert fa[s].read_bytes() == fb[s].read_bytes(), s
    # F2: log line
    lines = FILTER_LINE.findall(on.stdout)
    assert len(lines) == 1
    line = [float(x) if k else int(x) for k, x in enumerate(lines[0])]
    vs = 2000.0                            # constant start model
    sx = ref.widths(mode, float(np.float32(1.2)), float(np.float32(0.8)), 20.0, DH,
                    np.full((N, N), vs), np.ones((N, N)))[0][0, 0]
    sz = ref.widths(mode, float(np.float32(1.2)), float(np.float32(0.8)), 20.0, DH,
                    np.full((N, N), vs), np.ones((N, N)))[1][0, 0]
    assert line[1] == mode and math.isclose(line[5], vs, rel_tol=1e-6)
    assert math.isclose(line[6], sx, rel_tol=1e-6) and math.isclose(line[7], sx, rel_tol=1e-6)
    assert math.isclose(line[10], sz, rel_tol=1e-6) and math.isclose(line[11], sz, rel_tol=1e-6)
    # F1: direction against the reference
    grads = [_np(g) for g in _grids(driver_case, out, 1, GRAD_SUFFIXES)]
    steps = [_np(g) for g in _grids(driver_case, out, 1, STEP_SUFFIXES)]
    mask = _np(_grids(driver_case, out, 1, ("update_mask",))[0])
    metric = _np(_grids(driver_case, out, 1, ("precond" if precond else "taper",))[0])
    sxf = np.full((N, N), sx); szf = np.full((N, N), sz)
    active = 0
    for g, st in zip(grads, steps):
        if not np.any(st):
            continue
        active += 1
        work = np.sqrt(metric) * ref.apply_s(np.sqrt(metric) * g, mask, sxf, szf)
        a = st / np.abs(st).max()
        b = work / np.abs(work).max() * np.sign(np.sum(st * work))
        assert np.abs(a - b).max() <= DIRECTION_TOLERANCE
        assert np.all(st[mask != 1.0] == 0.0)
    assert active >= 1


# P4 --------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("mode", [3, 4])
def test_p4_decomposition(driver_case: dict, mode: int) -> None:
    """Models after iteration 1 within 4 ulp on 1x1 and 2x2. The raw gradient already
    differs between decompositions (several hundred ulp in near-zero cells with the
    filter off, about 1e-7 of the field maximum), so steps are compared relative to
    their maximum and may not spread more than the same case with SPATFILTER 0.
    The filter itself is bitwise decomposition-independent (unit P4)."""
    legacy = _masked(driver_case, f"p4_{mode}")
    spread = {}
    for m in (0, mode):
        res = []
        for px, py in ((1, 1), (2, 2)):
            run, out = _fwi(driver_case, f"p4_{mode}_{m}_{px}{py}",
                            [_row(spatfilter=m, wd=1.2, wd1=0.8)], nprocx=px, nprocy=py,
                            legacy=legacy)
            _ok(run)
            res.append(out)
        a = _grids(driver_case, res[0], 1, STEP_SUFFIXES)
        b = _grids(driver_case, res[1], 1, STEP_SUFFIXES)
        spread[m] = [float(np.abs(_np(x) - _np(y)).max() / np.abs(_np(x)).max())
                     if np.any(x) else 0.0 for x, y in zip(a, b)]
        if m == mode:
            for x, y in zip(_grids(driver_case, res[0], 1, MODEL_SUFFIXES),
                            _grids(driver_case, res[1], 1, MODEL_SUFFIXES)):
                assert _ulps(_np(x), _np(y)) <= 4
    base_max = max(spread[0])
    assert base_max > 0.0
    assert max(spread[mode]) <= base_max, (spread[mode], spread[0])


# P5 --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cuda_binary(repository_root: Path) -> Path:
    configured = os.environ.get("DENISE_CUDA_BIN")
    binary = Path(configured) if configured else repository_root / "bin" / "denise_cuda"
    if not binary.is_file():
        pytest.skip("denise_cuda is not built (make -C src denise_cuda)")
    if shutil.which("nvidia-smi") is None:
        pytest.skip("no CUDA device is visible")
    return binary


CUDA_ENV = {"DENISE_SH_BACKEND": "cuda"}


@pytest.mark.integration
@pytest.mark.optional_prerequisite
@pytest.mark.parametrize("mode", [3, 4])
def test_p5_cuda_against_cpu(driver_case: dict, cuda_binary: Path, mode: int) -> None:
    legacy = _masked(driver_case, f"p5_{mode}")
    row = [_row(spatfilter=mode, wd=1.2, wd1=0.8), _row(spatfilter=mode, wd=1.2, wd1=0.8)]
    cpu, cout = _fwi(driver_case, f"p5_cpu_{mode}", row, itermax=2, lbfgs=1, legacy=legacy)
    _ok(cpu)
    gpu, gout = _fwi(driver_case, f"p5_gpu_{mode}", row, itermax=2, lbfgs=1, legacy=legacy,
                     binary=cuda_binary, env=CUDA_ENV)
    _ok(gpu)
    assert "Exact SH history CUDA" in gpu.stdout
    assert FILTER_LINE.findall(gpu.stdout) == FILTER_LINE.findall(cpu.stdout)
    for stage in (1, 2):
        for it in (1, 2):
            for suffixes in (GRAD_SUFFIXES, STEP_SUFFIXES):
                a = _grids(driver_case, cout, it, suffixes, stage)
                b = _grids(driver_case, gout, it, suffixes, stage)
                for s, x, y in zip(suffixes, a, b):
                    x, y = _np(x), _np(y)
                    assert np.all(np.isfinite(y))
                    norm = float(np.linalg.norm(x))
                    if norm == 0.0:
                        assert not np.any(y), (stage, it, s)
                        continue
                    assert float(np.linalg.norm(x - y)) <= CUDA_RELATIVE_L2 * norm, (stage, it, s)


@pytest.mark.integration
@pytest.mark.optional_prerequisite
@pytest.mark.skipif(not BASE_CUDA_BINARY, reason="DENISE_SPATFILTER_BASE_CUDA_BINARY not set")
def test_p1_cuda_spatfilter_0_bitwise_equal_to_base(driver_case: dict, cuda_binary: Path) -> None:
    root = driver_case["root"]
    kwargs = dict(scaling=1, precond=2, lbfgs=1, legacy=_masked(driver_case, "p1c"))
    rows = [_row(), _row()]
    base, bout = _fwi(driver_case, "p1c_base", rows, itermax=2, binary=Path(BASE_CUDA_BINARY),
                      env=CUDA_ENV, **kwargs)
    _ok(base)
    base_log = _misfit(driver_case)
    cand, cout = _fwi(driver_case, "p1c_cand", rows, itermax=2, binary=cuda_binary,
                      env=CUDA_ENV, **kwargs)
    _ok(cand)
    assert "Exact SH history CUDA" in cand.stdout
    assert [r[:-1] for r in _misfit(driver_case)] == [r[:-1] for r in base_log]
    a, b = _outputs(root, bout), _outputs(root, cout)
    assert a and a.keys() == b.keys()
    for key in a:
        assert a[key] == b[key], key


# P6 --------------------------------------------------------------------------

@pytest.mark.integration
def test_p6_lbfgs_two_stages_modes_3_and_4(driver_case: dict) -> None:
    root = driver_case["root"]
    legacy = _masked(driver_case, "p6")
    rows = [_row(spatfilter=3, wd=1.2), _row(spatfilter=4, wd=1.2, wd1=0.8)]
    run, out = _fwi(driver_case, "p6", rows, itermax=3, lbfgs=1, legacy=legacy)
    _ok(run)
    assert [int(l[0]) for l in FILTER_LINE.findall(run.stdout)] == [1, 2]
    log = _lbfgs_log(run)
    assert "lbfgs" in [l["action"] for l in log]
    mask = _np(_grids(driver_case, out, 1, ("update_mask",))[0])
    start = [_np(_to_grid(_read_native(driver_case["start"].with_suffix(f".{s}"))))
             for s in MODEL_SUFFIXES]
    for entry in log:
        if entry["action"] != "lbfgs":
            continue
        st, it = entry["stage"], entry["iteration"]
        grads = [_np(g) for g in _grids(driver_case, out, it, GRAD_SUFFIXES, st)]
        steps = [_np(g) for g in _grids(driver_case, out, it, STEP_SUFFIXES, st)]
        # E5: descent = g.d / (|g| |d|) with x-space g = sigma_c grad, d = step / sigma_c
        # (kappa > 0 drops out); sigma_c from the stage log.
        sig = [float(x) for x in re.search(
            rf"Exact SH L-BFGS: stage {st} sigma (\S+) (\S+) (\S+)", run.stdout).groups()]
        gd = gg = dd = 0.0
        for c in range(3):
            if not np.any(steps[c]):
                continue
            g = sig[c] * grads[c][mask == 1.0]
            d = steps[c][mask == 1.0] / sig[c]
            gd += float(g @ d); gg += float(g @ g); dd += float(d @ d)
        assert math.isclose(entry["descent"], gd / math.sqrt(gg * dd), rel_tol=1e-4)
        assert entry["descent"] > 0.0
    for stage, its in ((1, 3), (2, 3)):
        for it in range(1, its + 1):
            models = [_np(g) for g in _grids(driver_case, out, it, MODEL_SUFFIXES, stage)]
            for c in range(3):
                fixed = mask != 1.0
                assert np.array_equal(models[c][fixed].astype(np.float32),
                                      start[c][fixed].astype(np.float32))
    rows_log = _misfit(driver_case)
    assert float(rows_log[-1][5]) < float(rows_log[0][4])


# T1 --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def topo_case(tmp_path_factory: pytest.TempPathFactory, denise_binary: Path, mpiexec: str) -> dict:
    c = _topo_case(tmp_path_factory.mktemp("sh_spatfilter_topo"), 4)
    run = _run(denise_binary, mpiexec, c["root"], "true.inp")
    assert run.returncode == 0, run.stdout[-4000:]
    c["binary"], c["mpiexec"] = denise_binary, mpiexec
    return c


@pytest.mark.integration
@pytest.mark.parametrize("precond", [0, 2])
def test_t1_topography_without_mask_file_keeps_air_fixed(topo_case: dict, precond: int) -> None:
    c = topo_case
    root, nx, ny = c["root"], c["nx"], c["ny"]
    name = f"t1_{precond}"
    row = topo.workflow_row().split()
    row[13], row[14] = "3", "0.5"              # SPATFILTER 3, WD_DAMP 0.5
    topo.write_workflow(root / f"wf_{name}.inp", [" ".join(row)])
    deck = _fwi_deck(c, name, "model/start", 2, OPT_LBFGS=1, OPT_PRECOND=precond,
                     SWS_TAPER_FILE=0)
    run = _run(c["binary"], c["mpiexec"], root, deck, workflow=f"wf_{name}.inp")
    assert run.returncode == 0, run.stdout[-4000:]
    air = c["soil"] < 0.5
    assert air.any()
    lines = FILTER_LINE.findall(run.stdout)
    assert len(lines) == 1
    # update mask without a mask file: CPML frame of FW cells on all four sides
    mask = np.zeros((nx, ny))
    mask[TOPO_FW:nx - TOPO_FW, TOPO_FW:ny - TOPO_FW] = 1.0
    start_vs = np.fromfile(root / "model/start.vs", dtype="<f4").reshape(nx, ny)
    cells = (mask == 1.0) & ~air
    assert math.isclose(float(lines[0][5]), float(np.mean(start_vs[cells].astype(np.float64))),
                        rel_tol=1e-6)
    actions = [m["action"] for m in _lbfgs_log(run)]
    assert actions[:2] == ["sd_empty", "lbfgs"], actions
    starts = {s: np.fromfile(root / f"model/start.{s}", dtype="<f4").reshape(nx, ny)
              for s in MODEL_SUFFIXES}
    for it in (1, 2):
        prefix = root / f"model/{name}_stage_1_it_{it}"
        moved = 0
        for s in STEP_SUFFIXES:
            st = topo.read_field(Path(f"{prefix}.{s}"), nx, ny)
            assert np.all(st[air] == 0.0), (it, s, int(np.count_nonzero(st[air])))
            moved += int(np.count_nonzero(st[~air]))
        assert moved > 0, it
        for s in MODEL_SUFFIXES:
            m = topo.read_field(Path(f"{prefix}.{s}"), nx, ny)
            assert np.array_equal(m[air], starts[s][air]), (it, s)


# G1 --------------------------------------------------------------------------

def _k8_rows() -> list[str]:
    rows = []
    for mode, row in zip((3, 4), K8_ROWS):
        values = row.split()
        values[13], values[14], values[15] = str(mode), "1.2", "0.8"
        rows.append(" ".join(values))
    return rows


@pytest.mark.integration
def test_g1_shot_groups_bitwise_equal(k8_case: dict) -> None:
    """Parallel shot groups (SH-K8) with the filter: modes 3 and 4 in two
    stages, two groups bitwise equal to one group (all outputs and log lines).
    The filter gathers over the group communicator (contract 3, arithmetic)."""
    rows = _k8_rows()
    ref = k8_fwi(k8_case, "g1_sf_g1", groups=1, rows=rows)
    k8_ok(ref)
    assert [int(l[0]) for l in FILTER_LINE.findall(ref.stdout)] == [1, 2]
    assert "lbfgs" in ref.stdout
    run = k8_fwi(k8_case, "g1_sf_g2", groups=2, rows=rows)
    k8_ok(run)
    assert FILTER_LINE.findall(run.stdout) == FILTER_LINE.findall(ref.stdout)
    assert k8_equal(k8_case, "g1_sf_g1", ref, "g1_sf_g2", run) > 0


# C1 --------------------------------------------------------------------------

ABORTS = {
    "one": dict(row=dict(spatfilter=1), says="SPATFILTER must be 0, 3 or 4"),
    "two": dict(row=dict(spatfilter=2), says="SPATFILTER must be 0, 3 or 4"),
    "five": dict(row=dict(spatfilter=5), says="SPATFILTER must be 0, 3 or 4"),
    "wd_zero": dict(row=dict(spatfilter=3, wd=0.0), says="WD_DAMP must be finite and > 0"),
    "wd_nan": dict(row=dict(spatfilter=3, wd="nan"), says="WD_DAMP must be finite and > 0"),
    "wd1_zero_mode4": dict(row=dict(spatfilter=4, wd1=0.0),
                           says="WD_DAMP1 must be finite and > 0 with SPATFILTER 4"),
    "fc_zero": dict(row=dict(spatfilter=3, fc_high=0.0), says="FC_high must be finite and > 0"),
    "no_scaling": dict(row=dict(spatfilter=3), scaling=0, precond=0,
                       says="OPT_STEP_SCALING must be != 0"),
}


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(ABORTS))
def test_c1_configuration_aborts(driver_case: dict, name: str) -> None:
    spec = ABORTS[name]
    row = _row(**spec["row"])
    run, out = _fwi(driver_case, f"c1_{name}", [_row(), row], nprocx=2,
                    scaling=spec.get("scaling", 1), precond=spec.get("precond", 2))
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout, run.stdout[-3000:]
    assert "SPATFILTER=" in run.stdout and "at stage 2" in run.stdout, run.stdout[-3000:]
    assert spec["says"] in run.stdout, run.stdout[-3000:]   # review note B5
    assert "TDFWI ITERATION" not in run.stdout
    assert not list((driver_case["root"] / "model").glob(f"{Path(out).name}_*"))
