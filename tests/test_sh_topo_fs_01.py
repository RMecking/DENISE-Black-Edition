"""SH-TOPO-FS-01: staircase traction-free surface of the exact visco-SH path
(docs/sh_topo_fs_01_contract.md, checks of section 5).

A  dot products of the surface maps V, S against their transposes (harness);
B  soil-mask rejections name the violated condition (harness);
C  SH_TOPO_FS = 0: MODE 0 output bytewise that of a deck without records 200/201;
D  configuration guards, sources and receivers on air nodes;
E  flat mask against FREE_SURF after the row shift, MODE 0, bitwise;
F  the same in MODE 1: objective bitwise, gradient on soil cells equal, 0 in air;
G  gradient against central differences for cells at the surface;
H  directional derivative of the objective along a random soil direction,
   and per parameter over the first two soil rows;
I  stability over 200000 steps (extended);
J  CUDA (stage 3b) against the CPU: seismograms, objective and gradients
   bitwise, full storage and segmented replay (needs denise_cuda and a device).

E and F keep the bottom CPML out of reach of any energy within TIME: the base
computes the bottom CPML profile from absolute depths, so two grids of
different height round it differently (about 1 ulp once energy arrives).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import os
import shutil
import subprocess

import numpy as np
import pytest

from tests.utilities import sh_topo_fs_case as case

FW = 10
DH = 1.0
CONTRACT = "docs/sh_topo_fs_01_contract.md"

# contract section 5, fixed before candidate outputs; never widen
DOT_TOLERANCE = 1.0e-6
CELL_TOLERANCE = 1.0e-2
DIRECTION_TOLERANCE = 5.0e-3


def _run(binary: Path, mpiexec: str, root: Path, deck: str, workflow: str = "wf.inp",
         ranks: int = 1, env: dict | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([mpiexec, "--oversubscribe", "-n", str(ranks), str(binary), deck, workflow],
                          cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=1800, env=env)


def _ok(run: subprocess.CompletedProcess[str]) -> None:
    assert run.returncode == 0, run.stdout[-4000:]


def _dirs(root: Path) -> Path:
    for name in ("model", "source", "receiver", "su", "log", "mask"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def _air(soil: np.ndarray, value: float, a: np.ndarray) -> np.ndarray:
    return np.where(soil > 0.5, a, value).astype("<f4")


def _sources(path: Path, points, fc: float = 15.0) -> None:
    path.write_text(f"{len(points)}\n" + "".join(
        f"{i * DH:.4f} 0.0 {j * DH:.4f} 0.0 {fc} 1.0 0.0 1\n" for i, j in points), encoding="ascii")


def _receivers(path: Path, points) -> None:
    path.write_text("".join(f"{i * DH:.4f} {j * DH:.4f}\n" for i, j in points), encoding="ascii")


# -- A, B: harness --------------------------------------------------------------

@pytest.fixture(scope="module")
def harness(tmp_path_factory: pytest.TempPathFactory, repository_root: Path) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler, "mpicc is required for the SH-TOPO-FS-01 harness"
    output = tmp_path_factory.mktemp("sh_topo_fs_01") / "harness"
    run = subprocess.run(
        [compiler, "-std=c99", "-O2", "-fcommon", "-I", str(repository_root / "include"),
         str(repository_root / "tests/utilities/sh_topo_fs_harness.c"),
         str(repository_root / "src/SH/sh_topo_fs.c"), str(repository_root / "src/util.c"),
         "-o", str(output), "-lm"], cwd=repository_root, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert run.returncode == 0, run.stdout
    return output


def _harness(harness: Path, mpiexec: str, mask: np.ndarray, root: Path, fd: int, seed: int = 7):
    nx, ny = mask.shape
    path = root / f"mask_{seed}.bin"
    mask.astype("<f4").tofile(path)
    return subprocess.run([mpiexec, "-n", "1", str(harness), str(path), str(nx), str(ny), str(fd),
                           str(FW), str(seed)], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=120)


@pytest.mark.integration
@pytest.mark.parametrize("fd", [4, 8])
@pytest.mark.parametrize("shape", ["flat", "s45", "s30", "hillstep"])
def test_a_surface_maps_are_transposed_exactly(harness: Path, mpiexec: str, tmp_path: Path,
                                                fd: int, shape: str) -> None:
    nx, ny = 120, 90
    top = case.top_rows(nx, shape, FW, fd // 2, ny)
    for seed in (7, 11):
        run = _harness(harness, mpiexec, case.soil_mask(top, ny), tmp_path, fd, seed)
        assert run.returncode == 0, run.stdout
        result = json.loads(run.stdout.strip().splitlines()[-1])
        assert result["velocity_rel"] <= DOT_TOLERANCE, result
        assert result["stress_rel"] <= DOT_TOLERANCE, result
        assert result["soil_changed"] == 0, result
        assert result["air_nodes"] == int((case.soil_mask(top, ny) == 0).sum())


def _rejection_masks(fd: int):
    h = fd // 2
    nx, ny = 120, 90
    base = case.top_rows(nx, "flat", FW, h, ny) + 10
    out = {}
    t = base.copy(); t[50:50 + 2 * h - 2] += 6
    out["notch"] = (case.soil_mask(t, ny), "an air run between two soil runs is narrower than 2h - 1 nodes")
    t = base.copy(); t[50:50 + h - 1] -= 6
    out["ridge"] = (case.soil_mask(t, ny), "a soil run that ends at a vertical face is narrower than h nodes")
    t = base.copy(); t[40] = FW + h
    out["top_cpml"] = (case.soil_mask(t, ny), "soil or a mirror node in the top CPML")
    t = base.copy(); t[0:h - 1] -= 6
    out["left_edge"] = (case.soil_mask(t, ny), "a soil run that ends at a vertical face is narrower than h nodes")
    t = base.copy(); t[-(h - 1):] += 6
    out["right_edge_air"] = (case.soil_mask(t, ny), "a vertical face is closer than h nodes to the right edge")
    m = case.soil_mask(base, ny); m[60, base[60] + 3] = 0.0
    out["overhang"] = (m, "air below soil: the mask is not a height function")
    m = case.soil_mask(base, ny); m[60, 80] = 0.5
    out["value"] = (m, "a value is not exactly 0 or 1")
    m = case.soil_mask(base, ny); m[70, :] = 0.0
    out["no_soil"] = (m, "a column has no soil node")
    return out


@pytest.mark.integration
@pytest.mark.parametrize("fd", [4, 8])
@pytest.mark.parametrize("name", ["notch", "ridge", "top_cpml", "left_edge", "right_edge_air",
                                  "overhang", "value", "no_soil"])
def test_b_mask_rejections_name_the_condition(harness: Path, mpiexec: str, tmp_path: Path,
                                              fd: int, name: str) -> None:
    mask, message = _rejection_masks(fd)[name]
    run = _harness(harness, mpiexec, mask, tmp_path, fd)
    assert run.returncode != 0
    assert message in run.stdout, run.stdout


@pytest.mark.integration
def test_b_boundary_widths_are_accepted(harness: Path, mpiexec: str, tmp_path: Path) -> None:
    """Exactly 2h - 1 air nodes and exactly h soil nodes pass (hillstep holds both)."""
    for fd in (4, 8):
        top = case.top_rows(120, "hillstep", FW, fd // 2, 90)
        run = _harness(harness, mpiexec, case.soil_mask(top, 90), tmp_path, fd)
        assert run.returncode == 0, run.stdout


# -- program cases ----------------------------------------------------------------

def _model(nx: int, ny: int, soil: np.ndarray, *, true: bool):
    """Start model: Vs increasing with depth below the local surface.  True
    model: two shallow anomalies 6-9 m below the surface, so their scattering
    returns within TIME."""
    x = np.arange(1, nx + 1)[:, None] * DH
    top = np.argmax(soil > 0.5, axis=1)[:, None] * DH          # depth of the first soil row
    z = np.arange(ny)[None, :] * DH - top                      # depth below the surface
    vs = 300.0 + 1.5 * np.clip(z, 0.0, None) + np.zeros((nx, ny))
    rho = 1800.0 + 0.0 * vs
    qs = 50.0 + 0.0 * vs
    if true:
        a = np.exp(-(((x - 0.4 * nx) / 7.0) ** 2 + ((z - 6.0) / 3.0) ** 2))
        b = np.exp(-(((x - 0.65 * nx) / 6.0) ** 2 + ((z - 9.0) / 3.0) ** 2))
        vs = vs - 40.0 * a + 25.0 * b
        rho = rho + 100.0 * b
        qs = qs - 15.0 * a
    return (_air(soil, 40.0, vs), _air(soil, 1600.0, rho), _air(soil, 30.0, qs))


def _common(nx: int, ny: int, fd: int, **extra):
    values = dict(NX=nx, NY=ny, FD_ORDER=fd, DH=DH, FW=FW, TIME=0.25, DT=0.0005,
                  FPML=15.0, SOURCE_FILE="source/src.dat", REC_FILE="receiver/rec",
                  DATA_DIR="su/observed", TESTSHOTS="1, 2, 1")
    values.update(extra)
    return values


def _topo_case(root: Path, fd: int, shape: str = "hillstep") -> dict:
    """Topography case: two shots near the surface, receivers one row below it."""
    _dirs(root)
    nx, ny = 120, 90
    h = fd // 2
    top = case.top_rows(nx, shape, FW, h, ny)
    soil = case.soil_mask(top, ny)
    soil.tofile(root / "mask/soil.bin")
    case.write_model(root / "model/true", *_model(nx, ny, soil, true=True))
    case.write_model(root / "model/start", *_model(nx, ny, soil, true=False))
    _sources(root / "source/src.dat", [(40, top[39] + 2), (85, top[84] + 2)])
    _receivers(root / "receiver/rec.dat", [(i, top[i - 1] + 1) for i in range(15, 107, 4)])
    case.write_workflow(root / "wf.inp", [case.workflow_row()])
    case.write_deck(root / "true.inp", topo=1, MODE=0, MFILE="model/true",
                    SEIS_FILE_VY="su/observed_y.su", **_common(nx, ny, fd))
    return {"root": root, "nx": nx, "ny": ny, "fd": fd, "top": top, "soil": soil}


def _fwi_deck(c: dict, name: str, model: str, itermax: int, **extra) -> str:
    deck = f"{name}.inp"
    case.write_deck(c["root"] / deck, topo=1, MODE=1, MFILE=model, ITERMAX=itermax,
                    SEIS_FILE_VY=f"su/{name}_y.su", INV_MODELFILE=f"model/{name}",
                    MISFIT_LOG_FILE=f"log/misfit_{name}", **_common(c["nx"], c["ny"], c["fd"], **extra))
    return deck


def _objective(binary: Path, mpiexec: str, c: dict, name: str, model: str) -> float:
    _ok(_run(binary, mpiexec, c["root"], _fwi_deck(c, name, model, 0)))
    rows = [ln.split() for ln in (c["root"] / f"log/misfit_{name}.objective").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    return float([r for r in rows if r[4] == "sum"][0][5])


def _gradient(binary: Path, mpiexec: str, c: dict, name: str):
    run = _run(binary, mpiexec, c["root"], _fwi_deck(c, name, "model/start", 1))
    _ok(run)
    prefix = c["root"] / f"model/{name}_stage_1_it_1"
    grads = {s: case.read_field(Path(f"{prefix}.grad_{s}"), c["nx"], c["ny"])
             for s in ("vs", "rho", "qs")}
    return grads, run


@pytest.fixture(scope="module", params=[4, 8], ids=["fd4", "fd8"])
def topo_case(request, tmp_path_factory, denise_binary: Path, mpiexec: str) -> dict:
    c = _topo_case(tmp_path_factory.mktemp(f"sh_topo_fd{request.param}"), request.param)
    _ok(_run(denise_binary, mpiexec, c["root"], "true.inp"))
    c["grad"], c["grad_run"] = _gradient(denise_binary, mpiexec, c, "g")
    c["binary"], c["mpiexec"] = denise_binary, mpiexec
    return c


@pytest.mark.integration
def test_c_switch_off_is_bytewise_the_deck_without_records(tmp_path: Path, denise_binary: Path,
                                                           mpiexec: str) -> None:
    c = _topo_case(tmp_path, 4)
    for name, topo in (("old", None), ("off", 0)):
        case.write_deck(tmp_path / f"{name}.inp", topo=topo, MODE=0, MFILE="model/true",
                        SEIS_FILE_VY=f"su/{name}_y.su", **_common(c["nx"], c["ny"], 4))
        _ok(_run(denise_binary, mpiexec, tmp_path, f"{name}.inp"))
    for k in (1, 2):
        assert (tmp_path / f"su/old_y.su.shot{k}").read_bytes() == \
               (tmp_path / f"su/off_y.su.shot{k}").read_bytes()


GUARDS = {
    "value": (dict(topo=2), "record 200 (SH_TOPO_FS) must be 0 or 1"),
    "free_surf": (dict(FREE_SURF=1), "SH_TOPO_FS=1 requires PHYSICS=5"),
    "fd6": (dict(FD_ORDER=6), "SH_TOPO_FS=1 requires PHYSICS=5"),
    "elastic": (dict(L=0, FL="0.0"), "SH_TOPO_FS=1 requires PHYSICS=5"),
    "nproc": (dict(NPROCX=2), "SH_TOPO_FS=1 requires PHYSICS=5"),
    "file": (dict(topo_file="mask/missing.bin"), "the file is missing or cannot be read"),
    "source_air": (dict(SOURCE_FILE="source/air.dat"), "a source lies on an air node"),
    "receiver_air": (dict(REC_FILE="receiver/air"), "a receiver lies on an air node"),
    "mode2": (dict(MODE=2), "SH_TOPO_FS=1 requires PHYSICS=5"),
    "boundary": (dict(BOUNDARY=1), "SH_TOPO_FS=1 requires PHYSICS=5"),
    "no_cpml": (dict(FW=0), "SH_TOPO_FS=1 requires PHYSICS=5"),
    "physics": (dict(PHYSICS=2), "SH_TOPO_FS=1 requires PHYSICS=5"),
    "update_mask_air": (dict(MODE=1, ITERMAX=1, SWS_TAPER_FILE=1, TFILE="mask/upd",
                             INV_MODELFILE="model/g", MISFIT_LOG_FILE="log/misfit_g"),
                        "the update mask is not 0 on every air node of the soil mask"),
}


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(GUARDS))
def test_d_configuration_guards(tmp_path: Path, denise_binary: Path, mpiexec: str, name: str) -> None:
    c = _topo_case(tmp_path, 4)
    top = c["top"]
    _sources(tmp_path / "source/air.dat", [(40, top[39] - 1)])
    _receivers(tmp_path / "receiver/air.dat", [(20, top[19] + 1), (60, top[59] - 1)])
    # update mask 1 everywhere, air included (contract condition 5)
    for suffix in ("u", "rho"):
        np.ones((c["nx"], c["ny"]), "<f4").tofile(tmp_path / f"mask/upd_{suffix}.bin")
    change, message = GUARDS[name]
    change = dict(change)
    topo = change.pop("topo", 1)
    topo_file = change.pop("topo_file", "mask/soil.bin")
    mode = change.pop("MODE", 0)
    model = "model/start" if mode == 1 else "model/true"
    values = _common(c["nx"], c["ny"], 4)
    values.update(change)
    case.write_deck(tmp_path / "g.inp", topo=topo, topo_file=topo_file, MODE=mode, MFILE=model,
                    SEIS_FILE_VY="su/g_y.su", **values)
    run = _run(denise_binary, mpiexec, tmp_path, "g.inp", ranks=2 if name == "nproc" else 1)
    assert run.returncode != 0
    assert message in run.stdout, run.stdout[-3000:]
    assert not (tmp_path / "su/g_y.su.shot1").exists()


def _flat_pair(root: Path, fd: int, mode1: bool) -> dict:
    """Flat mask from row J0 against FREE_SURF on the soil part; the bottom is
    deeper than any energy reaches within TIME (see the module docstring)."""
    _dirs(root)
    nx, nys, h = 120, 70, fd // 2
    j0 = FW + h + 6
    nyt = nys + j0 - 1
    soil_t = np.zeros((nx, nyt), "<f4"); soil_t[:, j0 - 1:] = 1.0
    soil_t.tofile(root / "mask/soil.bin")
    for model in ("true", "start"):
        vs, rho, qs = _model(nx, nys, np.ones((nx, nys), "<f4"), true=(model == "true"))
        case.write_model(root / f"model/fs_{model}", vs, rho, qs)
        pad = lambda a, v: np.concatenate([np.full((nx, j0 - 1), v, "<f4"), a], axis=1)
        case.write_model(root / f"model/topo_{model}", pad(vs, 40.0), pad(rho, 1600.0), pad(qs, 30.0))
    src = [(40, 3), (85, 2)]
    rec = [(i, j) for j in (1, 2, 6) for i in range(15, 107, 6)]
    _sources(root / "source/fs.dat", src)
    _sources(root / "source/topo.dat", [(i, j + j0 - 1) for i, j in src])
    _receivers(root / "receiver/fs.dat", rec)
    _receivers(root / "receiver/topo.dat", [(i, j + j0 - 1) for i, j in rec])
    case.write_workflow(root / "wf.inp", [case.workflow_row()])
    for geo, ny, fs, topo in (("fs", nys, 1, 0), ("topo", nyt, 0, 1)):
        common = _common(nx, ny, fd, TIME=0.16, SOURCE_FILE=f"source/{geo}.dat",
                         REC_FILE=f"receiver/{geo}", FREE_SURF=fs, DATA_DIR=f"su/obs_{geo}")
        case.write_deck(root / f"{geo}_true.inp", topo=topo, MODE=0, MFILE=f"model/{geo}_true",
                        SEIS_FILE_VY=f"su/obs_{geo}_y.su", **common)
        case.write_deck(root / f"{geo}_g.inp", topo=topo, MODE=1, ITERMAX=1,
                        MFILE=f"model/{geo}_start", SEIS_FILE_VY=f"su/{geo}_g_y.su",
                        INV_MODELFILE=f"model/{geo}_g", MISFIT_LOG_FILE=f"log/misfit_{geo}", **common)
    return {"root": root, "nx": nx, "nys": nys, "nyt": nyt, "j0": j0}


@pytest.mark.integration
@pytest.mark.parametrize("fd", [4, 8])
def test_e_flat_mask_equals_free_surf_mode0(tmp_path: Path, denise_binary: Path, mpiexec: str,
                                            fd: int) -> None:
    p = _flat_pair(tmp_path, fd, False)
    for geo in ("fs", "topo"):
        _ok(_run(denise_binary, mpiexec, tmp_path, f"{geo}_true.inp"))
    for k in (1, 2):
        a = case.su_data(tmp_path / f"su/obs_fs_y.su.shot{k}")
        b = case.su_data(tmp_path / f"su/obs_topo_y.su.shot{k}")
        assert a.shape == b.shape and a.tobytes() == b.tobytes()
        assert np.abs(a).max() > 0.0


@pytest.mark.integration
@pytest.mark.parametrize("fd", [4, 8])
def test_f_flat_mask_equals_free_surf_mode1(tmp_path: Path, denise_binary: Path, mpiexec: str,
                                            fd: int) -> None:
    p = _flat_pair(tmp_path, fd, True)
    for geo in ("fs", "topo"):
        _ok(_run(denise_binary, mpiexec, tmp_path, f"{geo}_true.inp"))
        _ok(_run(denise_binary, mpiexec, tmp_path, f"{geo}_g.inp"))
    j_fs = (tmp_path / "log/misfit_fs").read_text().split()[4]
    j_topo = (tmp_path / "log/misfit_topo").read_text().split()[4]
    assert j_fs == j_topo
    nx, nys, nyt, j0 = p["nx"], p["nys"], p["nyt"], p["j0"]
    for s in ("vs", "rho", "qs"):
        g_fs = case.read_field(tmp_path / f"model/fs_g_stage_1_it_1.grad_{s}", nx, nys)
        g_topo = case.read_field(tmp_path / f"model/topo_g_stage_1_it_1.grad_{s}", nx, nyt)
        assert np.array_equal(g_topo[:, j0 - 1:], g_fs), s
        assert np.all(g_topo[:, :j0 - 1] == 0.0), s
        assert np.abs(g_fs).max() > 0.0, s


def _cells(c: dict):
    """Soil cells at the surface of the hillstep mask (0-based x, y)."""
    top = c["top"] - 1                     # 0-based first soil row
    nx = c["nx"]
    cells = {"flat_row1": (20, top[20]), "flat_row2": (20, top[20] + 1)}
    d = np.diff(top)
    flank = [i for i in range(25, nx - 25) if d[i - 1] == -1 and d[i] == -1]
    i = flank[len(flank) // 2]
    cells["slope_row1"] = (i, top[i])
    cells["slope_row2"] = (i, top[i] + 1)
    step = [i for i in range(nx - 1) if d[i] >= 5 and i > nx // 2][0]   # vertical step down to the right
    cells["step_convex_corner"] = (step, top[step])
    cells["step_face_middle"] = (step, top[step] + 3)
    cells["step_concave_corner"] = (step + 1, top[step + 1])
    cells["step_foot_below_face"] = (step, top[step + 1])
    return cells


class CellToleranceExceeded(AssertionError):
    """Check 4: the central-difference gradient misses CELL_TOLERANCE at one cell."""


G_CELLS = ("flat_row1", "flat_row2", "slope_row1", "slope_row2", "step_convex_corner",
           "step_face_middle", "step_concave_corner", "step_foot_below_face")
# Owner decision E1 (2026-12-16, contract section 6, item 3): at these weak Qs cells a
# single-cell Qs step changes J by about 1e-6 relative (some ten float ulp), so check 4
# is limited by FP32 resolution there. Only the (FD order, cell, parameter) combinations
# observed red on the candidate are listed; the limit stays CELL_TOLERANCE, and strict
# xfail reports any of them that passes.
G_FP32_LIMITED = {(4, "flat_row1", "qs"), (4, "flat_row2", "qs"),
                  (4, "step_convex_corner", "qs"), (8, "step_convex_corner", "qs")}


def _g_params():
    for fd in (4, 8):
        for cname in G_CELLS:
            for s in ("vs", "rho", "qs"):
                marks = [pytest.mark.xfail(
                    strict=True, raises=CellToleranceExceeded,
                    reason="SH-TOPO-FS-01 E1 (Owner 2026-12-16): Qs single-cell check limited by "
                           "FP32 resolution; evidence is test_h_surface_rows_direction_per_parameter (fd4-qs, fd8-qs); "
                           "contract section 6, item 3")] if (fd, cname, s) in G_FP32_LIMITED else []
                yield pytest.param(fd, cname, s, marks=marks, id=f"fd{fd}-{cname}-{s}")


@pytest.mark.integration
def test_g_air_gradient_is_exactly_zero(topo_case: dict) -> None:
    c = topo_case
    soil = c["soil"] > 0.5
    # matcopy_SH copies the material halo periodically (row NY+1 = row 1), so
    # the bottom-edge stress locations in the bottom CPML depend on grid row 1;
    # all other air nodes do not enter the discrete forward map.
    air = ~soil
    air[:, 0] = False
    for s, g in c["grad"].items():
        assert np.all(g[air] == 0.0), f"air gradient of {s} not exactly 0"


@pytest.mark.integration
@pytest.mark.parametrize("topo_case, cname, param", list(_g_params()), indirect=["topo_case"])
def test_g_gradient_against_central_differences_at_the_surface(topo_case: dict, cname: str,
                                                                param: str) -> None:
    c = topo_case
    soil = c["soil"] > 0.5
    cells = _cells(c)
    assert tuple(cells) == G_CELLS
    i, j = cells[cname]
    assert soil[i, j], cname
    base = {s: case.read_field(c["root"] / f"model/start.{s}", c["nx"], c["ny"])
            for s in ("vs", "rho", "qs")}
    eps = {"vs": 3.0, "rho": 15.0, "qs": 2.5}
    js = {}
    for k in (2, 1, -1, -2):
        prefix = c["root"] / f"model/p_{cname}_{param}_{k + 2}"
        fields = {q: base[q].copy() for q in base}
        fields[param][i, j] += k * eps[param]
        case.write_model(prefix, fields["vs"], fields["rho"], fields["qs"])
        js[k] = _objective(c["binary"], c["mpiexec"], c, f"j_{cname}_{param}_{k + 2}",
                           f"model/p_{cname}_{param}_{k + 2}")
    fd = (8.0 * (js[1] - js[-1]) - (js[2] - js[-2])) / (12.0 * eps[param])
    want = float(c["grad"][param][i, j])
    error = abs(fd - want) / abs(want)
    print(json.dumps({f"fd{c['fd']}:{cname}:{param}": (want, fd, error)}))
    if not error <= CELL_TOLERANCE:
        raise CellToleranceExceeded(f"{cname}:{param} gradient {want:.6e} central {fd:.6e} "
                                    f"relative error {error:.3e} > {CELL_TOLERANCE}")


@pytest.mark.integration
def test_h_directional_derivative_along_a_random_soil_direction(topo_case: dict) -> None:
    c = topo_case
    nx, ny = c["nx"], c["ny"]
    soil = c["soil"] > 0.5
    interior = np.zeros_like(soil); interior[FW:nx - FW, :ny - FW] = True
    rng = np.random.default_rng(20261216)
    base = {s: case.read_field(c["root"] / f"model/start.{s}", nx, ny) for s in ("vs", "rho", "qs")}
    scale = {"vs": 1.0, "rho": 5.0, "qs": 0.5}
    p = {}
    for s in base:
        r = rng.standard_normal((nx, ny))
        for _ in range(3):
            r = (r + np.roll(r, 1, 0) + np.roll(r, -1, 0) + np.roll(r, 1, 1) + np.roll(r, -1, 1)) / 5.0
        p[s] = np.where(soil & interior, r / np.abs(r).max() * scale[s], 0.0)
    gp = math.fsum(float((c["grad"][s].astype(float) * p[s]).sum()) for s in base)
    errors = []
    for n, hstep in enumerate((2.0, 1.0)):
        js = {}
        for k in (2, 1, -1, -2):
            name = f"dir{n}_{k + 2}"
            case.write_model(c["root"] / f"model/{name}",
                             *(base[s] + k * hstep * p[s] for s in ("vs", "rho", "qs")))
            js[k] = _objective(c["binary"], c["mpiexec"], c, name, f"model/{name}")
        d = (8.0 * (js[1] - js[-1]) - (js[2] - js[-2])) / (12.0 * hstep)
        errors.append(abs(d - gp) / abs(gp))
    print(f"H fd={c['fd']} <g,p>={gp:.6e} rel_errors={errors}")
    assert max(errors) <= DIRECTION_TOLERANCE, errors


@pytest.mark.integration
@pytest.mark.parametrize("param", ["vs", "rho", "qs"])
def test_h_surface_rows_direction_per_parameter(topo_case: dict, param: str) -> None:
    """Directional derivative along a random direction in one parameter,
    restricted to the first two soil rows below the surface (all columns
    outside the CPML): the surface treatment of each parameter at once."""
    c = topo_case
    nx, ny = c["nx"], c["ny"]
    top = c["top"] - 1
    rows = np.zeros((nx, ny), bool)
    for i in range(FW, nx - FW):
        rows[i, top[i]:top[i] + 2] = True
    rng = np.random.default_rng({"vs": 11, "rho": 12, "qs": 13}[param])
    base = {s: case.read_field(c["root"] / f"model/start.{s}", nx, ny) for s in ("vs", "rho", "qs")}
    scale = {"vs": 3.0, "rho": 15.0, "qs": 2.5}[param]
    p = np.where(rows, rng.uniform(0.5, 1.0, (nx, ny)) * rng.choice([-1.0, 1.0], (nx, ny)), 0.0) * scale
    gp = float((c["grad"][param].astype(float) * p).sum())
    errors = []
    for n, hstep in enumerate((1.0, 0.5)):
        js = {}
        for k in (2, 1, -1, -2):
            name = f"row_{param}{n}_{k + 2}"
            f = {s: base[s].copy() for s in base}
            f[param] = f[param] + k * hstep * p
            case.write_model(c["root"] / f"model/{name}", f["vs"], f["rho"], f["qs"])
            js[k] = _objective(c["binary"], c["mpiexec"], c, name, f"model/{name}")
        d = (8.0 * (js[1] - js[-1]) - (js[2] - js[-2])) / (12.0 * hstep)
        errors.append(abs(d - gp) / abs(gp))
    print(f"H2 fd={c['fd']} {param} cells={int(rows.sum())} <g,p>={gp:.6e} rel_errors={errors}")
    assert max(errors) <= DIRECTION_TOLERANCE, errors


@pytest.mark.integration
@pytest.mark.extended
@pytest.mark.parametrize("fd", [4, 8])
@pytest.mark.parametrize("shape", ["s45", "s30", "hillstep"])
def test_i_stability_over_200000_steps(tmp_path: Path, denise_binary: Path, mpiexec: str,
                                       fd: int, shape: str) -> None:
    """No growth: the late maximum stays below the early one by a wide margin.

    The slopes are excited at 10 Hz, inside the claim of at least 30 points
    per wavelength. At 30 Hz the regular 2 x 2 steps of the s45 staircase keep
    a slow surface mode near 40.8 Hz (about 7 points per wavelength), which
    decays but misses the 1e-3 bound (contract section 6). hillstep uses
    ny = 90: with ny = 120 its mask breaks rule 2 for h = 4 (air run 5 < 7).
    """
    _dirs(tmp_path)
    nx = 120
    ny = 90 if shape == "hillstep" else 120
    fc = 30.0 if shape == "hillstep" else 10.0
    top = case.top_rows(nx, shape, FW, fd // 2, ny)
    soil = case.soil_mask(top, ny)
    soil.tofile(tmp_path / "mask/soil.bin")
    one = np.ones((nx, ny))
    case.write_model(tmp_path / "model/m", _air(soil, 40.0, 300.0 * one),
                     _air(soil, 1600.0, 1800.0 * one), _air(soil, 30.0, 1.0e4 * one))
    _sources(tmp_path / "source/src.dat", [(60, top[59] + 2)], fc=fc)
    _receivers(tmp_path / "receiver/rec.dat",
               [(i, top[i - 1] + dj) for i in range(15, 106, 5) for dj in (0, 1)])
    case.write_workflow(tmp_path / "wf.inp", [case.workflow_row()])
    case.write_deck(tmp_path / "s.inp", topo=1, MODE=0, MFILE="model/m", SEIS_FILE_VY="su/s_y.su",
                    NDT=50, **_common(nx, ny, fd, TIME=200000 * 0.0005, FPML=fc))
    _ok(_run(denise_binary, mpiexec, tmp_path, "s.inp"))
    a = case.su_data(tmp_path / "su/s_y.su.shot1")
    assert np.isfinite(a).all()
    blocks = np.abs(a).reshape(a.shape[0], 20, -1).max(axis=(0, 2))
    print(shape, fd, " ".join(f"{v:.2e}" for v in blocks))
    assert blocks[-1] <= 1.0e-3 * blocks[0]
    assert blocks[10:].max() <= blocks[1:10].max()      # the second half does not grow


# -- J: CUDA (stage 3b) ---------------------------------------------------------

@pytest.fixture(scope="module")
def cuda_binary(repository_root: Path) -> Path:
    configured = os.environ.get("DENISE_CUDA_BIN")
    binary = Path(configured) if configured else repository_root / "bin" / "denise_cuda"
    if not binary.is_file():
        pytest.skip("denise_cuda is not built (make -C src denise_cuda)")
    if shutil.which("nvidia-smi") is None:
        pytest.skip("no CUDA device is visible")
    return binary


@pytest.mark.integration
@pytest.mark.optional_prerequisite
@pytest.mark.parametrize("segments, levels", [(0, None), (7, None), (-1, "2")])
def test_j_cuda_equals_cpu(topo_case: dict, cuda_binary: Path, segments: int, levels) -> None:
    c = topo_case
    env = dict(os.environ, DENISE_SH_BACKEND="cuda")
    if levels:
        env["DENISE_SH_CUDA_LEVELS"] = levels
    name = f"cu{segments + 1}"
    case.write_deck(c["root"] / f"{name}_fwd.inp", topo=1, MODE=0, MFILE="model/true",
                    SEIS_FILE_VY=f"su/{name}_y.su", **_common(c["nx"], c["ny"], c["fd"]))
    run = _run(cuda_binary, c["mpiexec"], c["root"], f"{name}_fwd.inp", env=env)
    _ok(run)
    assert "Exact SH history CUDA" in run.stdout
    for k in (1, 2):
        assert (c["root"] / f"su/observed_y.su.shot{k}").read_bytes() == \
               (c["root"] / f"su/{name}_y.su.shot{k}").read_bytes()
    deck = _fwi_deck(c, name, "model/start", 1, SH_EXACT_SEGMENTS=segments)
    _ok(_run(cuda_binary, c["mpiexec"], c["root"], deck, env=env))
    assert (c["root"] / f"log/misfit_{name}").read_text().split()[4] == \
           (c["root"] / "log/misfit_g").read_text().split()[4]
    for s in ("vs", "rho", "qs"):
        a = (c["root"] / f"model/g_stage_1_it_1.grad_{s}").read_bytes()
        b = (c["root"] / f"model/{name}_stage_1_it_1.grad_{s}").read_bytes()
        assert a == b, s


@pytest.mark.integration
@pytest.mark.optional_prerequisite
@pytest.mark.parametrize("fd", [4, 8])
def test_j_cuda_flat_mask_equals_free_surf(tmp_path: Path, denise_binary: Path, mpiexec: str,
                                           cuda_binary: Path, fd: int) -> None:
    """Addition 1 of stage 1 on CUDA: the flat mask on the device equals
    FREE_SURF on the CPU after the row shift (MODE 0 data, MODE 1 objective
    and soil gradient), air gradient 0."""
    p = _flat_pair(tmp_path, fd, True)
    env = dict(os.environ, DENISE_SH_BACKEND="cuda")
    _ok(_run(denise_binary, mpiexec, tmp_path, "fs_true.inp"))
    _ok(_run(denise_binary, mpiexec, tmp_path, "fs_g.inp"))
    _ok(_run(cuda_binary, mpiexec, tmp_path, "topo_true.inp", env=env))
    _ok(_run(cuda_binary, mpiexec, tmp_path, "topo_g.inp", env=env))
    for k in (1, 2):           # data parts (the headers carry the shifted depths)
        a = case.su_data(tmp_path / f"su/obs_fs_y.su.shot{k}")
        b = case.su_data(tmp_path / f"su/obs_topo_y.su.shot{k}")
        assert a.shape == b.shape and a.tobytes() == b.tobytes()
    assert (tmp_path / "log/misfit_fs").read_text().split()[4] == \
           (tmp_path / "log/misfit_topo").read_text().split()[4]
    nx, nys, nyt, j0 = p["nx"], p["nys"], p["nyt"], p["j0"]
    for s in ("vs", "rho", "qs"):
        g_fs = case.read_field(tmp_path / f"model/fs_g_stage_1_it_1.grad_{s}", nx, nys)
        g_topo = case.read_field(tmp_path / f"model/topo_g_stage_1_it_1.grad_{s}", nx, nyt)
        assert np.array_equal(g_topo[:, j0 - 1:], g_fs), s
        assert np.all(g_topo[:, :j0 - 1] == 0.0), s
