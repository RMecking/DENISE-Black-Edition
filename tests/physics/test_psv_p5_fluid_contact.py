"""PSV-P-5 stage 2: record 184 FLUID_CONTACT (flat fluid/solid contact).

Targeted checks of the forward modelling with the contact switched on
(the reference case is tests/physics/test_psv_p5_scholte_reference.py):

* admissibility: the record and the model are checked before time stepping
  (value range, envelope, CUDA backend, flat seafloor, no fluid below solid,
  lossless water vp > 0, rho > 0, Qp = Qs = 0, receivers in solid rows, and
  vs = 0 without the record in the exact path);
* homogeneous water (all cells vs = 0) against an independent acoustic
  staggered-grid calculation in numpy (float64, same grid, coefficients,
  source and receiver sampling, written from the textbook pressure-velocity
  equations); relative difference <= 1e-5 of the trace maximum, before any
  wave reaches the absorbing frame;
* water over solid: 1x1 and 2x2 domains give byte-identical seismograms with
  a subdomain boundary just above and just below the seafloor row.
"""

from __future__ import annotations

import math
from array import array
from pathlib import Path

import numpy as np
import pytest

from tests.cases.homogeneous_psv import HomogeneousPSVConfig, _parameter_lines
from tests.utilities.fwi_gradient import read_su_float_samples
from tests.utilities.psv_p3_records import records_text
from tests.utilities.runner import result_summary, run_denise


pytestmark = [pytest.mark.integration]

WATER = (1500.0, 0.0, 1000.0, 0.0, 0.0)          # vp, vs, rho, qp, qs
SOLID = (1837.0, 1061.0, 1960.0, 100.0, 100.0)
HOLBERG_01 = {4: (1.1382, -0.046414), 8: (1.2257, -0.099537, 0.018063, -0.0026274)}


def _write(directory: Path, *, nx: int, ny: int, dh: float, dt: float, time: float,
           order: int, cells, source: tuple[float, float], fc: float,
           receivers: tuple[tuple[float, float], ...], nprocx: int = 1, nprocy: int = 1,
           fluid_contact: int | None = 1, free_surface: bool = False,
           free_surf_exact: int = 0, fw: int = 10) -> None:
    """``cells(i, j)`` -> (vp, vs, rho, qp, qs), global 1-based indices."""
    for name in ("model", "su", "log", "snap", "wavelet", "jacobian", "taper",
                 "picked_times", "trace_kill", "gravity", "observed"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    values = [cells(i, j) for i in range(1, nx + 1) for j in range(1, ny + 1)]  # y fastest
    for k, name in enumerate(("vp", "vs", "rho", "qp", "qs")):
        with (directory / "model" / f"current.{name}").open("wb") as stream:
            array("f", [v[k] for v in values]).tofile(stream)
    (directory / "source.dat").write_text(
        f"1\n{source[0]} 0.0 {source[1]} 0.0 {fc} 1.0 0.0 1\n", encoding="ascii")
    (directory / "receiver.dat").write_text("".join(f"{a} {b}\n" for a, b in receivers),
                                            encoding="ascii")
    base = HomogeneousPSVConfig(
        nx=nx, ny=ny, dh_m=dh, time_s=time, dt_s=dt, vp_m_s=SOLID[0], vs_m_s=SOLID[1],
        density_kg_m3=SOLID[2], source_x_m=source[0], source_y_m=source[1],
        source_frequency_hz=fc, source_type=1, receivers_m=receivers, fd_order=order,
        max_relative_error=1, absorbing_width_gridpoints=fw, damping_velocity_m_s=SOLID[0],
        pml_frequency_hz=fc, free_surface=free_surface)
    records = _parameter_lines(base, nprocx, nprocy)
    for k, record in enumerate(records):
        key = record.split("=", 1)[0].strip()
        replacement = {"MODE": "MODE =0", "MFILE": "MFILE =model/current",
                       "FL": f"FL ={fc}", "SEIS_FORMAT": "SEIS_FORMAT =1",
                       "SEIS_FILE_VX": "SEIS_FILE_VX =su/synthetic_x.su",
                       "SEIS_FILE_VY": "SEIS_FILE_VY =su/synthetic_y.su",
                       "INVMAT1": "INVMAT1 =1"}.get(key)
        if replacement:
            records[k] = replacement
    records[24] = " L =1"
    text = "# PSV-P-5 stage 2\n" + "".join(
        f"# positional parameter {k:03d}\n{r}\n" for k, r in enumerate(records, start=1))
    text += records_text(116, FREE_SURF_EXACT=free_surf_exact)
    if fluid_contact is not None:
        text += "".join(f"# record {n} (other package, placeholder)\nRESERVED_{n} =0\n"
                        for n in range(175, 184))
        text += f"# record 184\nFLUID_CONTACT ={fluid_contact}\n"
    (directory / "denise.inp").write_text(text, encoding="ascii")
    (directory / "workflow.inp").write_text(
        "PRO TIME_FILT FC_low FC_high ORDER TIME_WIN GAMMA TWIN- TWIN+ "
        "INV_VP_ITER INV_VS_ITER INV_RHO_ITER INV_QS_ITER SPATFILTER WD_DAMP "
        "WD_DAMP1 EPRECOND LNORM ROWI STF_INV OFFSETC_STF EPS_STF NORMALIZE "
        "OFFSET_MUTE OFFSETC SCALERHO SCALEQS ENV GAMMA_GRAV N_ORDER\n"
        "0.01 0 0.0 0.0 4 0 0.0 0.0 0.0 1 1 1 0 0 0.0 0.0 0 2 0 0 0.0 "
        "0.0 0 0 0.0 1.0 1.0 0 0.0 0\n", encoding="ascii")


def _run(directory, repository_root, denise_binary, mpiexec, *, ranks=1, env=None,
         monkeypatch=None):
    if env and monkeypatch is not None:
        for key, value in env.items():
            monkeypatch.setenv(key, value)
    return run_denise(repository_root=repository_root, case_directory=directory,
                      denise_binary=denise_binary, mpiexec=mpiexec, ranks=ranks,
                      configuration={"package": "PSV-P-5", "stage": "2"},
                      timeout_seconds=600.0)


def _output(directory: Path) -> str:
    text = (directory / "stdout.txt").read_text(encoding="utf-8", errors="replace")
    text += (directory / "stderr.txt").read_text(encoding="utf-8", errors="replace")
    for log in sorted((directory / "log").glob("*")):
        if log.is_file():
            text += log.read_text(encoding="utf-8", errors="replace")
    return text


# ---------------------------------------------------------------- admissibility
SMALL = dict(nx=40, ny=40, dh=10.0, dt=0.0005, time=0.01, order=4, fc=10.0,
             source=(200.0, 100.0), receivers=((150.0, 250.0), (250.0, 250.0)))
SEAFLOOR = 21                                  # first solid row of the small model


def _layered(i, j, seafloor=SEAFLOOR):
    return WATER if j < seafloor else SOLID


REJECTIONS = {
    "record_value": (dict(fluid_contact=2), "record 184 (FLUID_CONTACT) must be 0 or 1"),
    "legacy_surface": (dict(free_surface=True),
                       "FLUID_CONTACT=1 requires PHYSICS=1"),
    "pocket": (dict(cells=lambda i, j: WATER if (j < SEAFLOOR or (j == 30 and i == 20))
                    else SOLID), "fluid cell (vs = 0) below solid"),
    "not_flat": (dict(cells=lambda i, j: _layered(i, j, SEAFLOOR + (i > 20))),
                 "the seafloor is not flat"),
    "lossy_water": (dict(cells=lambda i, j: (1500.0, 0.0, 1000.0, 50.0, 0.0)
                         if j < SEAFLOOR else SOLID), "Qp = Qs = 0 (lossless water)"),
    "zero_density": (dict(cells=lambda i, j: (1500.0, 0.0, 0.0, 0.0, 0.0)
                          if j < SEAFLOOR else SOLID), "rho > 0"),
    "receiver_in_water": (dict(receivers=((150.0, 150.0),)), "receiver 1 lies in the water"),
    "exact_surface_without_record": (
        dict(fluid_contact=None, free_surface=True, free_surf_exact=1,
             cells=lambda i, j: (1500.0, 0.0, 1000.0, 100.0, 100.0) if j < SEAFLOOR else SOLID),
        "record 184 FLUID_CONTACT = 0"),
}


@pytest.mark.parametrize("name", sorted(REJECTIONS))
def test_inadmissible_input_is_rejected(name, tmp_path, repository_root, denise_binary, mpiexec):
    changes, message = REJECTIONS[name]
    spec = dict(SMALL, cells=_layered)
    spec.update(changes)
    _write(tmp_path, **spec)
    result = _run(tmp_path, repository_root, denise_binary, mpiexec)
    assert result.returncode != 0, result_summary(result)
    assert message in _output(tmp_path), result_summary(result)


def test_cuda_backend_is_refused(tmp_path, repository_root, denise_binary, mpiexec, monkeypatch):
    _write(tmp_path, **dict(SMALL, cells=_layered))
    result = _run(tmp_path, repository_root, denise_binary, mpiexec,
                  env={"DENISE_PSV_BACKEND": "cuda"}, monkeypatch=monkeypatch)
    assert result.returncode != 0, result_summary(result)
    assert "not available on the CUDA backend" in _output(tmp_path), result_summary(result)


@pytest.mark.parametrize("order", (4, 8))
def test_contact_run_reports_the_seafloor(order, tmp_path, repository_root, denise_binary,
                                          mpiexec):
    _write(tmp_path, **dict(SMALL, cells=_layered, order=order))
    result = _run(tmp_path, repository_root, denise_binary, mpiexec)
    assert result.returncode == 0, result_summary(result)
    text = _output(tmp_path)
    assert (f"PSV-P-5 fluid contact: on, flat seafloor at global row {SEAFLOOR} "
            f"(first solid row, {40 * (SEAFLOOR - 1)} fluid cells), FDORDER {order}.") in text


# ------------------------------------------------------------ homogeneous water
WATER_CASE = dict(nx=240, ny=240, dh=5.0, dt=0.0005, time=0.4, fc=15.0, fw=20,
                  source=(600.0, 600.0))
WATER_RECEIVERS = tuple((5.0 * (120 + k), 600.0) for k in range(10, 41, 5)) + \
    tuple((600.0, 5.0 * (120 + k)) for k in range(10, 41, 5)) + \
    tuple((5.0 * (120 + k), 5.0 * (120 + k)) for k in range(10, 29, 6))


def _ricker(nt: int, dt: float, fc: float) -> np.ndarray:
    """DENISE QUELLART=1 (wavelet.c), t = n DT for n = 1..NT; index 0 unused."""
    t = np.arange(nt + 1) * dt
    ts = 1.0 / fc
    tau = math.pi * (t - 1.5 * ts) / (1.5 * ts)
    s = (1.0 - 4.0 * tau * tau) * np.exp(-2.0 * tau * tau)
    s[0] = 0.0
    return s


def acoustic_reference(*, nx, ny, dh, dt, nt, order, vp, rho, source_ij, receivers_ij, fc):
    """Independent pressure-velocity staggered-grid solution (float64).

    p at (i, j), vx at (i + 1/2, j), vy at (i, j + 1/2); per step
    v += dt/rho D p, p += rho vp^2 dt D.v, then the explosive source adds
    (s(n+1) - s(n-1))/dt to p at its cell, then v is recorded.  Rigid zero
    padding outside the model; the comparison window ends before any wave can
    return from the absorbing frame of the program.
    """
    hc = HOLBERG_01[order]
    h = len(hc)
    pad = h + 1
    shape = (ny + 2 * pad, nx + 2 * pad)
    p, vx, vy = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    J = slice(pad, pad + ny)
    I = slice(pad, pad + nx)

    def sh(a, dj, di):
        return a[pad + dj:pad + dj + ny, pad + di:pad + di + nx]

    s = _ricker(nt + 1, dt, fc)
    si, sj = source_ij
    out_x = np.zeros((len(receivers_ij), nt))
    out_y = np.zeros((len(receivers_ij), nt))
    kv = dt / (rho * dh)
    kp = rho * vp * vp * dt / dh
    for n in range(1, nt + 1):
        px = sum(c * (sh(p, 0, m + 1) - sh(p, 0, -m)) for m, c in enumerate(hc))
        py = sum(c * (sh(p, m + 1, 0) - sh(p, -m, 0)) for m, c in enumerate(hc))
        vx[J, I] += kv * px
        vy[J, I] += kv * py
        dvx = sum(c * (sh(vx, 0, m) - sh(vx, 0, -m - 1)) for m, c in enumerate(hc))
        dvy = sum(c * (sh(vy, m, 0) - sh(vy, -m - 1, 0)) for m, c in enumerate(hc))
        p[J, I] += kp * (dvx + dvy)
        if n == 1:
            amp = s[2] / dt
        elif n < nt:
            amp = (s[n + 1] - s[n - 1]) / dt
        else:
            amp = -s[n - 1] / dt
        p[pad + sj - 1, pad + si - 1] += amp
        for k, (ri, rj) in enumerate(receivers_ij):
            out_x[k, n - 1] = vx[pad + rj - 1, pad + ri - 1]
            out_y[k, n - 1] = vy[pad + rj - 1, pad + ri - 1]
    return out_x, out_y


@pytest.mark.parametrize("order", (4, 8))
def test_homogeneous_water_matches_acoustic_reference(order, tmp_path, repository_root,
                                                      denise_binary, mpiexec):
    c = WATER_CASE
    _write(tmp_path, nx=c["nx"], ny=c["ny"], dh=c["dh"], dt=c["dt"], time=c["time"],
           order=order, cells=lambda i, j: WATER, source=c["source"], fc=c["fc"],
           receivers=WATER_RECEIVERS, fw=c["fw"])
    result = _run(tmp_path, repository_root, denise_binary, mpiexec)
    assert result.returncode == 0, result_summary(result)
    assert f"PSV-P-5 fluid contact: on, fluid only ({c['nx'] * c['ny']} cells" in \
        _output(tmp_path)
    nt = round(c["time"] / c["dt"])
    n = len(WATER_RECEIVERS)
    # window: no reflection from the inner frame edge can reach a receiver
    inner = c["fw"] * c["dh"]
    sx, sy = c["source"]
    for x, y in WATER_RECEIVERS:
        to_frame = min(sx - inner, sy - inner, c["nx"] * c["dh"] - inner - sx,
                       c["ny"] * c["dh"] - inner - sy)
        back = min(x - inner, y - inner, c["nx"] * c["dh"] - inner - x,
                   c["ny"] * c["dh"] - inner - y)
        assert (to_frame + back) / WATER[0] > 1.25 * c["time"]
    ref_x, ref_y = acoustic_reference(
        nx=c["nx"], ny=c["ny"], dh=c["dh"], dt=c["dt"], nt=nt, order=order, vp=WATER[0],
        rho=WATER[2], source_ij=(round(sx / c["dh"]), round(sy / c["dh"])),
        receivers_ij=[(round(x / c["dh"]), round(y / c["dh"])) for x, y in WATER_RECEIVERS],
        fc=c["fc"])
    for component, reference in (("x", ref_x), ("y", ref_y)):
        got = np.array(read_su_float_samples(tmp_path / "su" / f"synthetic_{component}.su.shot1",
                                             n, nt), dtype=float).reshape(n, nt)
        scale = np.abs(reference).max()
        error = np.abs(got - reference).max() / scale
        print(f"PSV-P-5 water FD{order} v{component}: max rel. difference {error:.3e}")
        assert error <= 1e-5, (component, error)


# ------------------------------------------------------- domain decomposition
@pytest.mark.parametrize("order", (4, 8))
@pytest.mark.parametrize("seafloor", (40, 41))
def test_contact_is_independent_of_the_domain_decomposition(order, seafloor, tmp_path,
                                                            repository_root, denise_binary,
                                                            mpiexec):
    """NY = 80 on 2x2 ranks: rows 1-40 / 41-80.  Seafloor 41 puts the contact
    row pair (40, 41) across the subdomain boundary, seafloor 40 just above it."""
    spec = dict(nx=80, ny=80, dh=10.0, dt=0.0008, time=0.4, order=order, fc=12.0,
                source=(370.0, 300.0), fw=10,
                cells=lambda i, j: _layered(i, j, seafloor),
                receivers=tuple((10.0 * i, 10.0 * seafloor) for i in range(15, 70, 3)) +
                tuple((10.0 * i, 10.0 * (seafloor + 6)) for i in range(15, 70, 9)))
    outputs = {}
    for layout in ((1, 1), (2, 2)):
        directory = tmp_path / f"{layout[0]}x{layout[1]}"
        _write(directory, nprocx=layout[0], nprocy=layout[1], **spec)
        result = _run(directory, repository_root, denise_binary, mpiexec,
                      ranks=layout[0] * layout[1])
        assert result.returncode == 0, result_summary(result)
        outputs[layout] = {c: (directory / "su" / f"synthetic_{c}.su.shot1").read_bytes()
                           for c in ("x", "y")}
    for component in ("x", "y"):
        assert outputs[(1, 1)][component] == outputs[(2, 2)][component], component
    n = len(spec["receivers"])
    nt = round(spec["time"] / spec["dt"])
    vy = np.array(read_su_float_samples(tmp_path / "1x1" / "su" / "synthetic_y.su.shot1",
                                        n, nt), dtype=float)
    assert np.all(np.isfinite(vy)) and np.abs(vy).max() > 0.0
