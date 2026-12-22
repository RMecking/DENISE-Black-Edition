"""P6-C1-VORWAERTS-01: elastic P/SV forward run on the curvilinear grid.

Checks K2, K3, K6 and K7 of docs/p6_c1_vorwaerts_01_contract.md, section 7.
The limits were fixed there before any program output.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.utilities import psv_topo_c1_case as case

pytestmark = pytest.mark.integration

K2_ONE_STEP, K2_RUN = 1.0e-6, 1.0e-5
K3_LIMIT = 1.0e-9
K6_GROWTH = 1.0e-10
CONSERVATION = 1.0e-12
VP, VS, RHO, FC = 520.0, 300.0, 1800.0, 20.0


def valley(width: float, depth: float = 6.0, sigma: float = 12.0, step: float = 0.5):
    x = np.arange(0.0, width + 2 * step, step)
    return np.c_[x, 100.0 - depth * np.exp(-((x - 0.5 * width) / sigma) ** 2)]


def valley_deck(**changes) -> dict:
    deck = dict(nx=321, ny=121, dh=0.5, time=0.2, dt=2.0e-4, vp=VP, vs=VS, rho=RHO, profile=valley(160.0),
                sources=[(55.3, 4.1, FC)], receivers=[(60.0, 3.2), (72.7, 6.9), (80.1, 9.0), (97.25, 12.4), (110.0, 25.0)],
                strip=0.0, sponge_w=20.0, sponge_rate=700.0)
    deck.update(changes)
    return deck


def relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)


@pytest.fixture(scope="module")
def harness(repository_root: Path, tmp_path_factory) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler, "mpicc is required for the P6-C1 harness"
    output = tmp_path_factory.mktemp("psv_topo_c1") / "harness"
    sources = ["tests/utilities/psv_topo_c1_harness.c", "src/PSV/psv_topo_c1_sbp.c", "src/PSV/psv_topo_c1_setup.c",
               "src/PSV/psv_topo_c1_step.c", "src/PSV/psv_topo_c1.c", "src/PSV/update_v_PML_PSV.c", "src/PSV/update_s_elastic_PML_PSV.c",
               "src/av_mue.c", "src/av_rho.c", "src/holbergcoeff.c", "src/util.c"]
    run = subprocess.run([compiler, "-std=gnu99", "-O2", "-fcommon", "-I", str(repository_root / "include"),
                          *(str(repository_root / s) for s in sources), "-o", str(output), "-lm"],
                         text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert run.returncode == 0, run.stdout
    return output


def _harness(harness: Path, mpiexec: str, root: Path, *args) -> dict:
    run = subprocess.run([mpiexec, "-n", "1", str(harness), *map(str, args)], cwd=root, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_k2_one_step_equals_the_fd4_kernels(harness: Path, mpiexec: str, tmp_path: Path, seed: int) -> None:
    result = _harness(harness, mpiexec, tmp_path, "step", 80, 60, seed)
    assert max(result.values()) <= K2_ONE_STEP, result


def test_k2_flat_run_equals_the_existing_forward_run(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    dh, nx, ny = 0.5, 241, 161
    nodes = [(80, 70), (105, 90), (131, 60), (140, 92)]
    common = dict(nx=nx, ny=ny, dh=dh, time=0.075, dt=2.0e-4, vp=VP, vs=VS, rho=RHO,
                  profile=[(0.0, 3.0), (60.0, 3.0), (200.0, 3.0)], sources=[(121 * dh, 81 * dh, 60.0)])
    nt = 375
    base = case.write_deck(tmp_path / "base", topo=0, receivers=[(i * dh, j * dh) for i, j in nodes], **common)
    topo = case.write_deck(tmp_path / "topo", strip=10.0, sponge_w=2.0, sponge_rate=1.0, **common,
                           receivers=[((i + 0.5) * dh, j * dh) for i, j in nodes] + [(i * dh, (j + 0.5) * dh) for i, j in nodes])
    for root in (base, topo):
        run = case.run(denise_binary, mpiexec, root)
        assert run.returncode == 0, run.stdout[-3000:]
    read = lambda root, name: case.read_su(root / f"su/{name}.su.shot1", nt).astype(float)
    for name, part in (("vx", slice(0, 4)), ("vy", slice(4, 8))):
        a, b = read(topo, name)[part], read(base, name)
        assert np.abs(b).max() > 0
        # traces on a symmetry axis of the source vanish and are not compared
        live = np.linalg.norm(b, axis=1) > 1e-3 * np.linalg.norm(b, axis=1).max()
        assert live.sum() >= 3
        error = relative(a[live], b[live])
        print("K2 run", name, error)
        assert error.max() <= K2_RUN, error


@pytest.mark.parametrize("model", ["homogeneous", "layered"])
def test_k3_program_equals_the_independent_reference(denise_binary: Path, harness: Path, mpiexec: str, repository_root: Path,
                                                      tmp_path: Path, model: str) -> None:
    deck = valley_deck()
    if model == "layered":
        rows = np.arange(deck["ny"])
        for key, low in (("vp", 900.0), ("vs", 500.0), ("rho", 2000.0)):
            deck[key] = np.where(rows < 17, deck[key], low)
        deck["dt"], deck["time"] = 1.0e-4, 0.12
    nt = int(round(deck["time"] / deck["dt"]))
    root = case.write_deck(tmp_path / "run", **deck)
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    keys = ("nx", "ny", "dh", "dt", "vp", "vs", "rho", "profile", "strip", "sponge_w", "sponge_rate")
    reference = case.Reference(case.sbp_table(repository_root), **{k: deck[k] for k in keys})
    vx, vy = reference.run(nt, deck["sources"], deck["receivers"])
    # the limit is below the resolution of the float32 output: compare the
    # unrounded samples of the shot driver, and the program output to one unit
    # in the last place
    x, y, fc = deck["sources"][0]
    _harness(harness, mpiexec, root, "shot", deck["nx"], deck["ny"], deck["dh"], deck["dt"], nt, deck["strip"],
             deck["sponge_w"], deck["sponge_rate"], x, y, fc, len(deck["receivers"]))
    traces = np.fromfile(root / "traces.f64").reshape(-1, nt, 2)
    for k, (name, b) in enumerate((("vx", vx), ("vy", vy))):
        error = relative(traces[:, :, k], b)
        print("K3", model, name, error)
        assert error.max() <= K3_LIMIT, error
        a = case.read_su(root / f"su/{name}.su.shot1", nt)
        assert (np.abs(a - traces[:, :, k]) <= np.spacing(np.abs(a)) + K3_LIMIT * np.abs(b).max()).all()
    report = case.read_report(root / "su/vx.su.topo_c1.shot1")
    assert report["j_min"] == pytest.approx(reference.jmin, rel=1e-12)
    x = report["receiver"][:, 1]
    assert np.allclose(x, [r[0] for r in deck["receivers"]], rtol=0, atol=1e-12)


@pytest.mark.parametrize("shape,sign", [("valley", -1.0), ("hill", 1.0)])
def test_k6_energy_is_conserved_and_the_bound_covers_the_operator(harness: Path, mpiexec: str, repository_root: Path,
                                                                  tmp_path: Path, shape: str, sign: float) -> None:
    x = np.arange(-1.0, 40.0, 0.5)
    h = sign * 3.0 * np.exp(-((x - 7.0) / 1.8) ** 2)
    np.savetxt(tmp_path / "p.txt", np.c_[x, h])
    long = _harness(harness, mpiexec, tmp_path, "energy", 121, 81, 0.25, 1.0, 20000, 3, "p.txt", 12)
    assert long["drift"] <= CONSERVATION and long["change"] > 0.1, long
    # exact spectral norm of the same operator with a uniform material
    n, m = 29, 25
    result = _harness(harness, mpiexec, tmp_path, "norm", n, m, 0.5, 1.0, 1, 1, "p.txt", 11.5)
    reference = case.Reference(case.sbp_table(repository_root), nx=n, ny=m, dh=0.5, dt=1e-9, vp=1500.0, vs=700.0, rho=1900.0,
                               profile=np.c_[x, h], strip=11.5, sponge_w=1e-3, sponge_rate=1.0)
    a = reference.dense_A()
    exact = math.sqrt(np.abs(a).sum(0).max() * np.abs(a).sum(1).max())
    assert result["omega"] == pytest.approx(exact, rel=1e-10)
    assert np.linalg.norm(a, 2) <= result["omega"]


def test_k6_time_step_rule_and_long_run(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    deck = valley_deck(nx=201, ny=101, profile=valley(100.0, sigma=6.0, depth=3.0), sources=[(38.0, 5.0, 40.0)], receivers=[(50.0, 8.0)],
                       sponge_w=12.0, time=0.01)
    probe = case.write_deck(tmp_path / "probe", **deck)
    run = case.run(denise_binary, mpiexec, probe)
    assert run.returncode == 0, run.stdout[-3000:]
    limit = case.read_report(probe / "su/vx.su.topo_c1.shot1")["dt_max"]
    above = case.write_deck(tmp_path / "above", **{**deck, "dt": 1.0001 * limit})
    run = case.run(denise_binary, mpiexec, above)
    assert run.returncode != 0 and "exceeds the admissible time step" in run.stdout, run.stdout[-3000:]
    transit = 20.0 * 100.0 / VS
    at = case.write_deck(tmp_path / "at", **{**deck, "dt": limit, "time": transit})
    run = case.run(denise_binary, mpiexec, at)
    assert run.returncode == 0, run.stdout[-3000:]
    n, energy = case.read_report(at / "su/vx.su.topo_c1.shot1")["energy"].T
    assert n[-1] * limit > 0.99 * transit
    energy = energy[n * limit > 5.0 / 40.0]
    growth = (energy[1:] / energy[:-1] - 1.0).max()
    print("K6 growth", growth, "decay", energy[-1] / energy[0])
    assert energy.min() > 0 and growth <= K6_GROWTH


REJECTIONS = {
    "mode": (dict(MODE=1), "MODE=0 are required"),
    "physics": (dict(PHYSICS=4), "PHYSICS=1 and MODE=0"),
    "visco": (dict(L=1), "L=0 is required"),
    "fd8": (dict(FD_ORDER=8), "requires FDORDER=4"),
    "holberg": (dict(MAX_RELATIVE_ERROR=1), "requires FDORDER=4"),
    "invmat": (dict(INVMAT1=3), "INVMAT1=1 and READMOD=1"),
    "readmod": (dict(READMOD=0), "INVMAT1=1 and READMOD=1"),
    "cpml": (dict(FW=10), "FW=0 (no CPML)"),
    "periodic": (dict(BOUNDARY=1), "BOUNDARY=0"),
    "free_surf": (dict(FREE_SURF=1), "brings its own free surface"),
    "sh_topo": (dict(SH_TOPO_FS=1), "SH_TOPO_FS"),
    "snap": (dict(SNAP=1), "SNAP=0"),
    "seismo": (dict(SEISMO=2), "SEISMO=1"),
    "switch": (dict(topo=2), "record 202 (PSV_TOPO_C1) must be 0 or 1"),
    "sponge": (dict(sponge_w=0.0), "records 205-206"),
    "rate": (dict(sponge_rate=0.0), "records 205-206"),
    "off_but_set": (dict(topo=0), "must be 0 with PSV_TOPO_C1=0"),
    "no_file": (dict(PSV_TOPO_FILE="topo/none.txt"), "could not be opened"),
    "short_profile": (dict(profile=valley(160.0)[:-20]), "the profile is not extended"),
    "order": (dict(profile=valley(160.0)[::-1]), "x must increase strictly"),
    "two_points": (dict(profile=[(0, 1), (200, 1)]), "at least 3 points"),
    "nan": (dict(profile=[(0, 1), (100, float("nan")), (200, 1)]), "two finite numbers"),
    "jacobian": (dict(strip=10.0), "smallest Jacobian"),
    "strip_sponge": (dict(strip=45.0), "reaches into the bottom sponge"),
    "slope_edge": (dict(profile=valley(160.0, sigma=30.0)), "must be level"),
    "source_shallow": (dict(sources=[(80.0, 6.8, FC)]), "normal depth"),
    "receiver_air": (dict(receivers=[(80.0, 5.0)]), "normal depth"),
    "receiver_sponge": (dict(receivers=[(15.0, 5.0)]), "lies in the sponge"),
    "source_type": (dict(sources=[(55.0, 5.0, FC, 2)]), "explosive sources only"),
    "same_node": (dict(receivers=[(60.0, 5.0), (60.05, 5.0)]), "number of receivers differs"),
    "fluid_material": (dict(vs=0.0), ""),
    "time_step": (dict(dt=4.0e-4), "exceeds the admissible time step"),
}


@pytest.mark.parametrize("name", sorted(REJECTIONS))
def test_k7_inadmissible_input_aborts(denise_binary: Path, mpiexec: str, tmp_path: Path, name: str) -> None:
    changes, message = REJECTIONS[name]
    root = case.write_deck(tmp_path / "run", **valley_deck(**{"time": 0.002, **changes}))
    run = case.run(denise_binary, mpiexec, root, timeout=60)
    assert run.returncode != 0 and message in run.stdout, run.stdout[-3000:]
    assert not list((root / "su").glob("*.su.shot*"))


def test_k7_domain_decomposition_and_cuda_abort(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    import os
    root = case.write_deck(tmp_path / "split", **valley_deck(time=0.002, NPROCX=2))
    run = case.run(denise_binary, mpiexec, root, ranks=2, timeout=60)
    assert run.returncode != 0 and "NPROCX=NPROCY=1" in run.stdout, run.stdout[-3000:]
    root = case.write_deck(tmp_path / "cuda", **valley_deck(time=0.002))
    run = case.run(denise_binary, mpiexec, root, env={**os.environ, "DENISE_PSV_BACKEND": "cuda"}, timeout=60)
    assert run.returncode != 0 and "CUDA backend" in run.stdout, run.stdout[-3000:]
