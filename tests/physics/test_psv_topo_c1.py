"""P6-C1-VORWAERTS-01: elastic P/SV forward run on the curvilinear grid.

Checks K2, K3, K6 and K7 of docs/p6_c1_vorwaerts_01_contract.md, section 7,
the SBP table, a small frozen SPECFEM2D reference (section 10) and the
checks N3 and N5 of the boundary table (section 11); checks A3c, A5b, A6 and A8
of docs/p6_c1_oberflaeche_01_contract.md, section 5, for receivers on the surface;
checks B2, B4, B5b, B9 and B11-B13 of docs/p6_c1_oberflaeche_02_contract.md, section 5, for
forces there.  The limits were fixed there before any program output.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.utilities import lamb_line_force as lamb
from tests.utilities import psv_topo_c1_case as case

pytestmark = pytest.mark.integration

K2_ONE_STEP, K2_RUN = 1.0e-6, 1.0e-5
K3_LIMIT = 1.0e-9
K6_GROWTH = 1.0e-10
CONSERVATION = 1.0e-12
TABLE = 1.0e-13
K4_LAG, K4_AMPLITUDE, K4_L2 = 0.02, 0.05, 0.10
A8_LIMIT = 1.0e-5
B4_WORK, B4_ORDER, B2_P_WAVE = 1.0e-10, (1.9, 2.1), 0.10
B11_LIMIT, B11_SHARE = 1.0e-6, 0.10
SHALLOW = (0.0, 0.1, 0.25, 0.49, 0.51, 0.75)          # in DH
VP, VS, RHO, FC = 520.0, 300.0, 1800.0, 20.0


def test_sbp_table_satisfies_its_defining_conditions(repository_root: Path) -> None:
    n = 24
    m = case.sbp_matrices(case.sbp_table(repository_root), n)
    r, h = np.arange(n + 1.0) / n, np.r_[0.0, np.arange(n) + 0.5, n] / n
    power = lambda x, k: x ** k if k >= 0 else np.zeros_like(x)
    assert (m["H"] > 0).all() and (m["Hh"] > 0).all()
    for k in range(4):
        assert m["H"] @ r ** k / n == pytest.approx(1.0 / (k + 1), abs=TABLE)
        assert m["Hh"] @ h ** k / n == pytest.approx(1.0 / (k + 1), abs=TABLE)
    inner_r, inner_h = slice(4, n - 3), slice(6, n - 4)
    for name, x, y, inner, order, inside in (("D", h, r, inner_r, 2, 4), ("Dh", r, h, inner_h, 2, 4),
                                             ("P", h, r, inner_r, 1, 3), ("Ph", r, h, inner_h, 1, 3)):
        for k in range(inside + 1):
            exact = k * power(y, k - 1) if name[0] == "D" else y ** k
            error = np.abs(m[name] @ x ** k * (n if name[0] == "D" else 1) - exact)
            assert error[inner].max() <= n * TABLE, (name, k)
            if k <= order:
                assert error.max() <= n * TABLE, (name, k)


@pytest.mark.parametrize("slope", [0.0, 45.0])
@pytest.mark.parametrize("ratio", [1.45, 4.0])
def test_boundary_table_has_no_low_frequency_surface_oscillation(repository_root: Path, ratio: float, slope: float) -> None:
    """Section 11, N3 (excerpt): P-SV eigenfrequencies of a closed column, DH = Vs = rho = 1, horizontal wavenumber k."""
    n, rows = 48, 6
    m = case.sbp_matrices(case.sbp_table(repository_root), n)
    h, hh, eye, eye_h = m["H"], m["Hh"], np.eye(n + 1), np.eye(n + 2)
    dm, dhm = m["D"] - m["B"].T / h[:, None], m["Dh"] - m["B"] / hh[:, None]
    # square root of the elastic matrix for sxx, syy with mu = 1
    p, q = math.sqrt(2.0 * ratio ** 2 - 2.0), math.sqrt(2.0)
    d, e, g = 0.5 * (p + q), 0.5 * (p - q), -math.tan(math.radians(slope))
    # physical Rayleigh wave: x = (c_R/Vs)^2
    x = np.roots([1.0, -8.0, 24.0 - 16.0 / ratio ** 2, -16.0 * (1.0 - 1.0 / ratio ** 2)])
    rayleigh = math.sqrt(min(v.real for v in x if abs(v.imag) < 1e-9 and 0.0 < v.real < 1.0)) * math.cos(math.radians(slope))
    edge = np.r_[np.arange(n + 1), np.arange(n + 2) - 0.5]
    edge = (edge < rows - 0.5) | (edge > n - rows + 0.5)
    lowest = []
    for k in (0.0, 0.2, 0.6):
        dx = 2j * (9.0 / 8.0 * math.sin(0.5 * k) - math.sin(1.5 * k) / 24.0)
        px = 9.0 / 8.0 * math.cos(0.5 * k) - math.cos(1.5 * k) / 8.0
        a, b = dx * eye + px * g * dm @ m["Ph"], dx * eye_h + px * g * dhm @ m["P"]
        operator = np.vstack([np.hstack([d * a, e * a, dm]), np.hstack([e * dhm, d * dhm, b])])
        operator = np.sqrt(np.r_[h, hh])[:, None] * operator / np.sqrt(np.r_[h, h, hh])
        u, frequency, _ = np.linalg.svd(operator)
        share = (np.abs(u[edge, :len(frequency)]) ** 2).sum(0)
        physical = (k > 0.0) & (np.abs(frequency - rayleigh * k) < 0.04 * frequency + 0.02)
        lowest.append(frequency[(share > 0.7) & (frequency > 1e-4) & ~physical].min(initial=math.inf))
    print("N3", ratio, slope, lowest)
    assert min(lowest) >= 1.0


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
        # no trace may vanish on a symmetry axis of the source
        assert (np.linalg.norm(b, axis=1) > 1e-3 * np.linalg.norm(b, axis=1).max()).all()
        error = relative(a, b)
        print("K2 run", name, error)
        assert error.max() <= K2_RUN, error


@pytest.mark.parametrize("model", ["homogeneous", "layered", "shallow"])
def test_k3_program_equals_the_independent_reference(denise_binary: Path, harness: Path, mpiexec: str, repository_root: Path,
                                                      tmp_path: Path, model: str) -> None:
    deck = valley_deck()
    if model == "shallow":                  # A3c: vertical depths between 0 and 1 DH, level part and slopes
        places = [(x + 1.13 * k, f) for x in (42.1, 68.3, 88.2) for k, f in enumerate(SHALLOW)]
        deck["receivers"] = [(x, 0.5 + 6.0 * math.exp(-((x - 80.0) / 12.0) ** 2) + 0.5 * f) for x, f in places]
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


def test_k4_frozen_specfem2d_valley(denise_binary: Path, mpiexec: str, repository_root: Path, tmp_path: Path) -> None:
    """Section 10: eight SPECFEM2D traces, small domain, no fit, limits of K4; A5b: six more on the surface."""
    dh, dt, nx, ny, x0, peak, rayleigh = 0.1838, 1.16e-4, 747, 290, -68.5, 1.5 / FC, 275.9
    depth = lambda x: 6.0 * np.exp(-x ** 2 / 72.0)
    slope = lambda x: -x / 36.0 * depth(x)

    def point(foot: float, normal: float) -> tuple[float, float]:
        c = math.hypot(1.0, slope(foot))
        return foot - normal * slope(foot) / c - x0 + dh, depth(foot) + normal / c + dh

    table = np.loadtxt(repository_root / "tests/fixtures/psv_topo_c1_specfem2d_valley.txt")
    surface = np.loadtxt(repository_root / "tests/fixtures/psv_topo_c1_specfem2d_surface.txt")
    assert (surface[:, 0] == table[:, 0]).all()
    t, frozen = 1e-3 * table[:, 0], np.c_[table[:, 1:], surface[:, 1:]].T.reshape(7, 2, -1)
    feet = [(-18.0, 0.5), (0.0, 0.5), (12.0, 0.5), (6.0, 3.5), (-18.0, 0.0), (0.0, 0.0), (12.0, 0.0)]
    x = np.arange(-1.0, nx * dh + 1.0, 0.1)
    nt = int(math.ceil(t[-1] / dt)) + 2
    root = case.write_deck(tmp_path / "run", nx=nx, ny=ny, dh=dh, dt=dt, time=nt * dt, vp=VP, vs=VS, rho=RHO,
                           profile=np.c_[x + dh, -depth(x + x0)], sources=[(*point(-30.0, 1.0), FC)],
                           receivers=[point(*f) for f in feet], strip=24.0, sponge_w=27.6, sponge_rate=698.4)
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    nt = int(case.read_report(root / "su/vx.su.topo_c1.shot1")["nt"])
    path = np.linspace(-30.0, 30.0, 6001)
    arc = np.concatenate([[0.0], np.cumsum(np.diff(path) * np.hypot(1.0, slope(0.5 * (path[1:] + path[:-1]))))])
    for k, name in enumerate(("vx", "vy")):
        samples = case.read_su(root / f"su/{name}.su.shot1", nt).astype(float)
        for i, (foot, below) in enumerate(feet):
            a = -dt / (2 * dh ** 2) * np.interp(t, dt * np.arange(1, nt + 1), samples[i])
            u = (t - peak - np.interp(foot, path, arc) / rayleigh) / peak
            window = np.where(np.abs(u) <= 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)
            a, b = a * window, frozen[i, k] * window
            c = np.correlate(a, b, "full")
            j = int(np.argmax(c))
            lag = j - len(t) + 1 + 0.5 * (c[j - 1] - c[j + 1]) / (c[j - 1] - 2 * c[j] + c[j + 1])
            lag *= (t[1] - t[0]) * FC
            amplitude = np.abs(a).max() / np.abs(b).max() - 1
            l2 = np.linalg.norm(a - b) / np.linalg.norm(b)
            print("K4 frozen", name, foot, below, f"lag {lag:.5f} amplitude {amplitude:.5f} L2 {l2:.5f}")
            assert abs(lag) <= K4_LAG and abs(amplitude) <= K4_AMPLITUDE and l2 <= K4_L2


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


@pytest.mark.extended
def test_k6_long_run_with_the_steep_valley_next_to_the_sponge(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    """Section 11, N5: valley of K4, 0.1 m further to the left the program rejects the slope before the sponge."""
    centre, x = 44.8, np.arange(0.0, 101.05, 0.1)
    deck = lambda c, **k: valley_deck(**{**dict(nx=201, ny=101, time=0.01, profile=np.c_[x, 100.0 - 6.0 * np.exp(-(x - c) ** 2 / 72.0)],
                                                sources=[(24.0, 5.0, 40.0)], receivers=[(50.0, 8.0)], sponge_w=12.0), **k})
    run = case.run(denise_binary, mpiexec, case.write_deck(tmp_path / "closer", **deck(centre - 0.1)))
    assert run.returncode != 0 and "surface must be level" in run.stdout, run.stdout[-3000:]
    probe = case.write_deck(tmp_path / "probe", **deck(centre))
    run = case.run(denise_binary, mpiexec, probe)
    assert run.returncode == 0, run.stdout[-3000:]
    limit = case.read_report(probe / "su/vx.su.topo_c1.shot1")["dt_max"]
    transit = 20.0 * 100.0 / VS
    at = case.write_deck(tmp_path / "at", **deck(centre, dt=limit, time=transit))
    run = case.run(denise_binary, mpiexec, at)
    assert run.returncode == 0, run.stdout[-3000:]
    n, energy = case.read_report(at / "su/vx.su.topo_c1.shot1")["energy"].T
    assert n[-1] * limit > 0.99 * transit
    energy = energy[n * limit > 5.0 / 40.0]
    growth = (energy[1:] / energy[:-1] - 1.0).max()
    print("K6 next to the sponge: growth", growth, "decay", energy[-1] / energy[0])
    assert energy.min() > 0 and growth <= K6_GROWTH


REJECTIONS = {
    "mode": (dict(MODE=2), "MODE=0 or 1 are required"),
    "physics": (dict(PHYSICS=4), "PHYSICS=1 and MODE=0"),
    "visco": (dict(L=1), "L=0 is required"),
    "fd8": (dict(FD_ORDER=8), "requires FDORDER=4"),
    "holberg": (dict(MAX_RELATIVE_ERROR=1), "requires FDORDER=4"),
    "invmat": (dict(INVMAT1=3), "INVMAT1=1 and READMOD=1"),
    "readmod": (dict(READMOD=0), "INVMAT1=1 and READMOD=1"),
    "cpml": (dict(FW=10), "FW=0 (no CPML)"),
    "periodic": (dict(BOUNDARY=1), "BOUNDARY=0"),
    "free_surf_exact": (dict(FREE_SURF=1, FREE_SURF_EXACT=1), "brings its own free surface"),
    "fluid_contact": (dict(FLUID_CONTACT=1), "brings its own free surface"),
    "streamer": (dict(N_STREAMER=1), "N_STREAMER=0"),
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
    "receiver_just_above": (dict(receivers=[(80.0, 6.499)]), "has normal depth -0.001 m"),
    "receiver_surface_sponge": (dict(receivers=[(15.0, 0.0)], depth=1), "lies in the sponge"),
    "receiver_bottom_sponge": (dict(receivers=[(80.0, 45.0)]), "lies in the sponge"),
    "source_on_the_surface": (dict(sources=[(80.0, 0.0, FC)], depth=1), "normal depth"),
    "source_depth_shallow": (dict(sources=[(72.0, 0.5, FC)], depth=1), "normal depth"),
    "depth_negative": (dict(receivers=[(60.0, -0.1)], depth=1), "the depth below the surface must be >= 0"),
    "depth_negative_source": (dict(sources=[(55.3, -4.1, FC)], depth=1), "the depth below the surface must be >= 0"),
    "depth_value": (dict(depth=2), "record 207 (PSV_TOPO_DEPTH) must be 0 or 1"),
    "depth_without_topo": (dict(topo=0, sponge_w=0.0, sponge_rate=0.0, depth=1), "must be 0 with PSV_TOPO_C1=0"),
    "depth_refrecy": (dict(REFREC="0.0,0.5", depth=1), "REFRECY=0 is required"),
    "source_type": (dict(sources=[(55.0, 5.0, FC, 5)]), "supports the source types 1"),
    "source_type_fraction": (dict(sources=[(80.0, 0.0, FC, 2.7)], depth=1), "supports the source types 1"),
    "force_buried": (dict(sources=[(55.0, 5.0, FC, 2)]), "a force must lie on the surface"),
    "force_just_below": (dict(sources=[(80.0, 6.501, FC, 3)]), "is a force 0.00099"),    # 1 mm, read in single precision
    "force_above": (dict(sources=[(80.0, 6.0, FC, 4, 10.0)]), "has normal depth -0.5 m"),
    "force_sponge": (dict(sources=[(15.0, 0.0, FC, 3)], depth=1), "lies in the sponge"),
    "same_node": (dict(receivers=[(60.0, 5.0), (60.05, 5.0)]), "number of receivers differs"),
    "fluid_material": (dict(vs=0.0), "the soil needs Vs > 0"),
    "time_step": (dict(dt=4.0e-4), "exceeds the admissible time step"),
}


@pytest.mark.parametrize("name", sorted(REJECTIONS))
def test_k7_inadmissible_input_aborts(denise_binary: Path, mpiexec: str, tmp_path: Path, name: str) -> None:
    changes, message = REJECTIONS[name]
    root = case.write_deck(tmp_path / "run", **valley_deck(**{"time": 0.002, **changes}))
    run = case.run(denise_binary, mpiexec, root, timeout=60)
    assert run.returncode != 0 and message in run.stdout, run.stdout[-3000:]
    assert not list((root / "su").glob("*.su.shot*"))


def test_a8_depth_below_the_surface_equals_the_position(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    surface = lambda x: 6.0 * math.exp(-((x - 80.0) / 12.0) ** 2)
    x = np.arange(0.0, 161.05, 0.1)
    source, receivers = (55.3, 3.6), [(60.0, 0.0), (72.77, 0.0), (80.0, 0.0), (88.25, 0.2), (97.25, 9.3), (72.7, 3.3)]
    decks = dict(depth=dict(depth=1, sources=[(*source, FC)], receivers=receivers),
                 shifted=dict(depth=1, sources=[(*source, FC)], receivers=[(a - 7.3, b) for a, b in receivers], REFREC="7.3,0.0"),
                 y=dict(sources=[(source[0], 0.5 + surface(source[0]) + source[1], FC)],
                        receivers=[(a, 0.5 + surface(a) + b) for a, b in receivers]))
    out = {}
    for name, changes in decks.items():
        root = case.write_deck(tmp_path / name, **valley_deck(profile=np.c_[x, [100.0 - surface(v) for v in x]], **changes))
        run = case.run(denise_binary, mpiexec, root)
        assert run.returncode == 0, run.stdout[-3000:]
        report = case.read_report(root / "su/vx.su.topo_c1.shot1")
        raw = [(root / f"su/{c}.su.shot1").read_bytes() for c in ("vx", "vy")]
        nt = int(report["nt"])
        out[name] = report, [np.frombuffer(r, np.dtype([("head", "V240"), ("data", "<f4", (nt,))])) for r in raw]
    (a, traces), (b, expected) = out["depth"], out["y"]
    assert np.abs(a["receiver"][:, 2] - b["receiver"][:, 2]).max() < 1e-6 and (a["receiver"][:3, 3:] == 0.0).all()
    assert np.abs(a["source"][:, 2] - b["source"][:, 2]).max() < 1e-6
    for name in ("depth", "shifted"):
        for one, two in zip(out[name][1], expected):
            error = relative(one["data"].astype(float), two["data"].astype(float))
            print("A8", name, error)
            assert error.max() <= A8_LIMIT
            head = [np.frombuffer(v["head"].tobytes(), np.uint8).reshape(-1, 240) for v in (one, two)]
            if name == "shifted":              # bytes 61-64, swdep: angle seen from the shifted reference point
                head = [np.delete(v, range(60, 64), axis=1) for v in head]
            assert np.array_equal(*head)


def test_a6b_blank_last_line_and_source_exactly_one_cell_deep(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    traces = []
    for end in ("", "\n"):
        root = case.write_deck(tmp_path / f"line{len(end)}", **valley_deck(depth=1, time=0.02, sources=[(55.3, 3.6, FC)],
                                                                         receivers=[(60.0, 0.0), (72.77, 3.0)]))
        with open(root / "receiver.dat", "a", encoding="ascii") as file:
            file.write(end)
        run = case.run(denise_binary, mpiexec, root)
        assert run.returncode == 0, run.stdout[-3000:]
        traces.append([(root / f"su/{c}.su.shot1").read_bytes() for c in ("vx", "vy")])
    assert traces[0] == traces[1]
    # level ground 17 m below a hill; float32 rounds these four positions towards the surface
    surface = lambda x: 17.0 - 17.0 * math.exp(-((x - 80.0) / 12.0) ** 2)
    x = np.arange(0.0, 161.05, 0.1)
    hill = dict(profile=np.c_[x, [17.0 - surface(v) for v in x]], strip=39.0, dt=1.0e-4, time=0.02, depth=1, receivers=[(120.0, 3.0)])
    feet = (35.95, 38.15, 40.85, 41.85)
    assert all(float(np.float32(1.0 + surface(v))) - 1.0 - surface(v) < -5e-7 for v in feet)
    run = case.run(denise_binary, mpiexec, case.write_deck(tmp_path / "exact", **valley_deck(sources=[(v, 0.5, FC) for v in feet], **hill)))
    assert run.returncode == 0, run.stdout[-3000:]
    run = case.run(denise_binary, mpiexec, case.write_deck(tmp_path / "above", **valley_deck(sources=[(feet[1], 0.495, FC)], **hill)))
    assert run.returncode != 0 and "normal depth 0.495" in run.stdout, run.stdout[-3000:]


@pytest.mark.parametrize("depth", [0, 1])
@pytest.mark.parametrize("line", ["comment", "one_number"])
def test_a6c_receiver_file_not_readable_to_its_end_aborts(denise_binary: Path, mpiexec: str, tmp_path: Path, line: str, depth: int) -> None:
    root = case.write_deck(tmp_path / "run", **valley_deck(time=0.002, **(dict(depth=1, sources=[(55.3, 3.6, FC)]) if depth else {})))
    path = root / "receiver.dat"
    lines = path.read_text(encoding="ascii").splitlines()
    lines.insert(*((2, "# second group") if line == "comment" else (5, "115.0")))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    run = case.run(denise_binary, mpiexec, root, timeout=60)
    assert run.returncode != 0 and f"after {2 if line == 'comment' else 5} receivers there is" in run.stdout, run.stdout[-3000:]
    assert not list((root / "su").glob("*.su.shot*"))


@pytest.mark.parametrize("split", ["NPROCX", "NPROCY"])
def test_k7_domain_decomposition_aborts(denise_binary: Path, mpiexec: str, tmp_path: Path, split: str) -> None:
    root = case.write_deck(tmp_path / "split", **valley_deck(time=0.002, nx=320, ny=120, **{split: 2}))
    run = case.run(denise_binary, mpiexec, root, ranks=2, timeout=60)
    assert run.returncode != 0 and "NPROCX=NPROCY=1" in run.stdout, run.stdout[-3000:]


def test_k7_receiver_file_without_last_line_end_aborts(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    root = case.write_deck(tmp_path / "run", **valley_deck(time=0.002))
    path = root / "receiver.dat"
    path.write_text(path.read_text(encoding="ascii").rstrip("\n"), encoding="ascii")
    run = case.run(denise_binary, mpiexec, root, timeout=60)
    assert run.returncode != 0 and "the last line needs a line end" in run.stdout, run.stdout[-3000:]


def test_unresolved_curvature_warns(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    for name, sigma, expected in (("sharp", 2.0, True), ("smooth", 12.0, False)):
        deck = valley_deck(time=0.002, dt=1.0e-4, profile=valley(160.0, depth=1.0, sigma=sigma), receivers=[(60.0, 3.2)])
        run = case.run(denise_binary, mpiexec, case.write_deck(tmp_path / name, **deck), timeout=60)
        assert run.returncode == 0, run.stdout[-3000:]
        assert ("radius of curvature is below 6 DH" in run.stdout) is expected


def test_k7_cuda_aborts(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    import os
    root = case.write_deck(tmp_path / "cuda", **valley_deck(time=0.002))
    run = case.run(denise_binary, mpiexec, root, env={**os.environ, "DENISE_PSV_BACKEND": "cuda"}, timeout=60)
    assert run.returncode != 0 and "CUDA backend" in run.stdout, run.stdout[-3000:]


# -- forces on the surface (docs/p6_c1_oberflaeche_02_contract.md, section 5) --------------

def surface_y(x: float) -> float:
    """Input y of the surface of ``valley_deck`` (DH = 0.5 m)."""
    return 0.5 + 6.0 * math.exp(-((x - 80.0) / 12.0) ** 2)


def force_deck(kind: int, angle: float = 0.0, **changes) -> dict:
    x = float(np.float32(70.3))                # slope of 23 degrees, between the nodes
    return valley_deck(**{**dict(sources=[(x, surface_y(x), 60.0, kind, angle)], time=0.09, sponge_w=6.0,
                                 receivers=[(v, surface_y(v)) for v in (x, 60.0, 66.13, 80.1, 88.4, 100.0)]), **changes})


def _shot(harness: Path, mpiexec: str, root: Path, deck: dict) -> np.ndarray:
    """Unrounded traces [receiver, sample, component] of the shot driver."""
    nt = int(round(deck["time"] / deck["dt"]))
    case.write_deck(root, **deck)
    # all digits, as in the reference
    (root / "receiver.dat").write_text("".join(f"{x:.17g} {y:.17g}\n" for x, y in deck["receivers"]), encoding="ascii")
    x, y, fc, kind, angle, *_ = case.full_source(deck["sources"][0])
    _harness(harness, mpiexec, root, "shot", deck["nx"], deck["ny"], deck["dh"], deck["dt"], nt, deck["strip"],
             deck["sponge_w"], deck["sponge_rate"], x, y, fc, len(deck["receivers"]), kind, angle)
    return np.fromfile(root / "traces.f64").reshape(-1, nt, 2)


@pytest.mark.parametrize("kind, angle", [(2, 0.0), pytest.param(3, 0.0, marks=pytest.mark.extended), (4, 35.0)])
def test_b5b_force_equals_the_loaded_boundary_of_the_reference(harness: Path, mpiexec: str, repository_root: Path, tmp_path: Path,
                                                               kind: int, angle: float) -> None:
    deck = force_deck(kind, angle)
    traces = _shot(harness, mpiexec, tmp_path / "run", deck)
    keys = ("nx", "ny", "dh", "dt", "vp", "vs", "rho", "profile", "strip", "sponge_w", "sponge_rate")
    reference = case.Reference(case.sbp_table(repository_root), **{k: deck[k] for k in keys})
    for k, b in enumerate(reference.run(traces.shape[1], deck["sources"], deck["receivers"])):
        error = relative(traces[:, :, k], b)
        print("B5b", kind, "xy"[k], error)
        assert error.max() <= K3_LIMIT, error


def test_b4b_energy_equals_the_work_of_the_force(harness: Path, mpiexec: str, tmp_path: Path) -> None:
    """The first receiver lies at the force; the waves do not reach the sponge within the run."""
    deck = force_deck(4, 35.0)
    v = _shot(harness, mpiexec, tmp_path / "run", deck)[0]
    report = case.read_report(tmp_path / "run/harness.topo_c1.shot1")
    (n, energy), dt, dh, (direction,) = report["energy"].T, report["dt"], report["dh"], report["force"][:, 2:]
    assert (n == np.arange(1, len(v))).all()
    ts = 1.5 / 60.0
    tau = np.pi * (np.arange(1, len(v) + 1) * dt - ts) / ts
    s = np.r_[0.0, (1.0 - 4.0 * tau ** 2) * np.exp(-2.0 * tau ** 2)]
    force, v = 0.5 * (s[1:] + s[:-1]), np.r_[[[0.0, 0.0]], v]
    work = np.cumsum(dt / dh ** 2 * force * (0.5 * (v[1:] + v[:-1]) @ direction))[:-1]
    error = np.abs(energy - work).max() / energy.max()
    print("B4b", error, "largest", energy.max(), "last", energy[-1])
    assert energy[-1] > 0.1 * energy.max() > 0.0 and error <= B4_WORK


def test_b4c_order_in_time(harness: Path, mpiexec: str, tmp_path: Path) -> None:
    runs = [_shot(harness, mpiexec, tmp_path / f"part{k}", force_deck(4, 35.0, dt=2.0e-4 / k))[:, k - 1::k] for k in (1, 2, 4)]
    orders = np.log2(np.linalg.norm(runs[0] - runs[1], axis=1) / np.linalg.norm(runs[1] - runs[2], axis=1))
    print("B4c", orders)
    assert (B4_ORDER[0] <= orders).all() and (orders <= B4_ORDER[1]).all()


def test_b4a_long_run_after_a_force(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    deck = valley_deck(nx=201, ny=101, profile=valley(100.0, sigma=6.0, depth=3.0), sources=[(46.0, 0.0, 40.0, 4, 35.0)],
                       receivers=[(50.0, 0.0)], sponge_w=12.0, time=0.01, depth=1)
    probe = case.write_deck(tmp_path / "probe", **deck)
    run = case.run(denise_binary, mpiexec, probe)
    assert run.returncode == 0, run.stdout[-3000:]
    limit, transit = case.read_report(probe / "su/vx.su.topo_c1.shot1")["dt_max"], 20.0 * 100.0 / VS
    at = case.write_deck(tmp_path / "at", **{**deck, "dt": limit, "time": transit})
    run = case.run(denise_binary, mpiexec, at)
    assert run.returncode == 0, run.stdout[-3000:]
    n, energy = case.read_report(at / "su/vx.su.topo_c1.shot1")["energy"].T
    assert n[-1] * limit > 0.99 * transit
    energy = energy[n * limit > 5.0 / 40.0]
    growth = (energy[1:] / energy[:-1] - 1.0).max()
    print("B4a growth", growth, "decay", energy[-1] / energy[0])
    assert energy.min() > 0 and growth <= K6_GROWTH


def _program(denise_binary: Path, mpiexec: str, root: Path, sources, signal=None, **changes) -> np.ndarray:
    """Traces [component, receiver, sample] of the whole program, all sources in one run."""
    deck = force_deck(2, sources=sources, RUN_MULTIPLE_SHOTS=0, **changes)
    case.write_deck(root, **deck)
    if signal is not None:
        (root / "wavelet").mkdir()
        (root / "wavelet/source_shot_1.dat").write_text("".join(f"{v:.9e}\n" for v in signal), encoding="ascii")
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    nt = int(round(deck["time"] / deck["dt"]))
    return np.stack([case.read_su(root / f"su/{name}.su.shot1", nt).astype(float) for name in ("vx", "vy")])


def test_b11_sources_at_once_equal_the_sum_of_single_runs(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    """Every source has its own position, type, signal, amplitude and time shift."""
    sources = [(55.3, 4.1, 50.0, 1, 0.0, 2.0e-3, 0.003), (70.3, surface_y(70.3), 60.0, 3, 0.0, 1.7),
               (86.41, surface_y(86.41), 45.0, 4, 60.0, 1.5, 0.0052)]
    single = [_program(denise_binary, mpiexec, tmp_path / f"single{k}", [s]) for k, s in enumerate(sources)]
    together = _program(denise_binary, mpiexec, tmp_path / "together", sources)
    for k in range(2):
        size = np.linalg.norm(together[k])
        shares = [np.linalg.norm(part[k]) / size for part in single]
        error = np.linalg.norm(together[k] - sum(part[k] for part in single)) / size
        print("B11", "xy"[k], error, "shares", shares)
        assert min(shares) >= B11_SHARE and error <= B11_LIMIT


@pytest.mark.parametrize("name", ["shift", "file"])
def test_b12_b13_time_shift_and_signal_file_of_a_force(denise_binary: Path, mpiexec: str, tmp_path: Path, name: str) -> None:
    """A shift of 50 steps delays the traces by 50 samples; the same signal from a file gives the same traces."""
    source = (70.3, surface_y(70.3), 60.0, 4, 35.0, 2.5)
    b = _program(denise_binary, mpiexec, tmp_path / "plain", [source])
    if name == "shift":
        a, b = _program(denise_binary, mpiexec, tmp_path / name, [(*source, 0.01)])[..., 50:], b[..., :-50]
    else:
        ts = 1.5 / 60.0
        tau = np.pi * (np.arange(1, b.shape[-1] + 1) * 2.0e-4 - ts) / ts
        a = _program(denise_binary, mpiexec, tmp_path / name, [source], (1.0 - 4.0 * tau ** 2) * np.exp(-2.0 * tau ** 2), QUELLART=3)
    for k in range(2):
        error = np.linalg.norm(a[k] - b[k]) / np.linalg.norm(b[k])
        print("B12/B13", name, "xy"[k], error)
        assert error <= B11_LIMIT


def packet(a: np.ndarray, b: np.ndarray, t: np.ndarray, centre: float, half: float) -> tuple[float, float, float, float]:
    """Windowed a against b: correlation at the lag of largest magnitude within half a period, lag in periods,
    amplitude error, relative L2."""
    u = (t - centre) / half
    window = np.where(np.abs(u) <= 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)
    a, b, dt = a * window, b * window, t[1] - t[0]
    c = np.correlate(a, b, "full") / (np.linalg.norm(a) * np.linalg.norm(b))
    lags = np.arange(len(c)) - len(t) + 1
    j = int(np.argmax(np.where(np.abs(lags) * dt * FC <= 0.5, np.abs(c), -1.0)))
    lag = lags[j] + 0.5 * (c[j - 1] - c[j + 1]) / (c[j - 1] - 2 * c[j] + c[j + 1])
    return c[j], lag * dt * FC, np.abs(a).max() / np.abs(b).max() - 1.0, np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("kind, angle, amplitude", [(3, 0.0, 1.0), (4, 30.0, 2.5)])
def test_b2_lamb_problem(denise_binary: Path, mpiexec: str, tmp_path: Path, kind: int, angle: float, amplitude: float) -> None:
    """Level ground, closed solution, 15 points per Rayleigh wavelength at 50 Hz, no fit."""
    dh, dt, x0, distances, peak = 0.3678, 2.4e-4, 42.0, (15.0, 30.0, 45.0, 60.0, 75.0, 90.0), 1.5 / FC
    root = case.write_deck(tmp_path / "run", nx=470, ny=240, dh=dh, dt=dt, time=0.5, vp=VP, vs=VS, rho=RHO,
                           profile=[(-1.0, 3.0), (80.0, 3.0), (200.0, 3.0)], sources=[(x0, 0.0, FC, kind, angle, amplitude)],
                           receivers=[(x0 + d, 0.0) for d in distances], sponge_w=27.6, sponge_rate=698.4, depth=1)
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    nt = int(case.read_report(root / "su/vx.su.topo_c1.shot1")["nt"])
    traces = [case.read_su(root / f"su/{name}.su.shot1", nt).astype(float) for name in ("vx", "vy")]
    t = dt * np.arange(1, nt + 1)
    a = math.radians(angle)
    for i, d in enumerate(distances):
        exact = lamb.velocity(d, t, vp=VP, vs=VS, rho=RHO, fc=FC, fx=-amplitude * math.sin(a), fz=amplitude * math.cos(a))
        for k in range(2):
            sign, lag, size, l2 = packet(traces[k][i], exact[k], t, peak + d / 275.9, peak)
            early = packet(traces[k][i], exact[k], t, peak + d / VP, 1.0 / FC)[3] if d >= 60.0 else 0.0
            print("B2", kind, "xy"[k], d, f"correlation {sign:.5f} lag {lag:.5f} amplitude {size:.5f} L2 {l2:.5f} P {early:.5f}")
            assert sign > 0 and abs(lag) <= K4_LAG and abs(size) <= K4_AMPLITUDE and l2 <= K4_L2 and early <= B2_P_WAVE
