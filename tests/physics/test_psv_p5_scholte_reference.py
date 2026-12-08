"""PSV-P-5 physical reference PSV-P5-REF-SCHOLTE (frozen 2026-12-07).

Role: the fluid/solid contact of the program (zero shear corner, mu = 0 in
the water; owner decision 2026-12-07, proposal item 1 (b)) against an
independent oracle.  Fixed before any fluid-contact candidate output:

* water Vp=1500 m/s, rho=1000 kg/m^3, lossless (Q files 0 -> tau = 0);
  solid Vp=1837, Vs=1061 m/s, rho=1960 kg/m^3, Qp=Qs=1000, L=1, FL=fc=10 Hz,
  Q_PARAMETERIZATION_MODE=1, band 5-15 Hz step 1 Hz; flat interface, water
  in the upper half; CPML (FW=20) on all four sides, no free surface,
  MODE=0 forward, FLUID_CONTACT (record 184) = 1;
* explosion two rows above the first solid row; receivers every cell in the
  first solid row from 15 to 40 Scholte wavelengths; vy is measured;
* G = 10, 15, 20 points per Scholte wavelength at fc; FD_ORDER 8 judged,
  FD_ORDER 4 reported; MAX_RELATIVE_ERROR=1; DT = 0.1 DH / 1837 m/s;
* oracle and measurement: tests/utilities/psv_p5_scholte_reference.py.

Criteria (FD8), err = c_meas/c_phys - 1:
  |err(G=20)| <= 1 %,  |err(G=10)| <= 3 %,  |err| strictly decreasing in G.
"""

from __future__ import annotations

import json
import math
from array import array
from pathlib import Path

import numpy as np
import pytest

from tests.cases.homogeneous_psv import HomogeneousPSVConfig, _parameter_lines
from tests.utilities import psv_p5_scholte_reference as ref
from tests.utilities.fwi_gradient import read_su_float_samples
from tests.utilities.psv_p3_records import records_text
from tests.utilities.runner import result_summary, run_denise


def test_oracle_is_consistent():
    """Secular equation and 3x3 boundary system agree; rho_f -> 0 gives Rayleigh."""
    o = ref.oracle_checks()
    assert o["det_ratio"] < 1e-12
    assert abs(o["no_fluid_limit"] / o["rayleigh"] - 1.0) < 1e-9
    assert 0.0 < o["c_elastic"] < min(ref.VS, ref.VF)
    assert abs(o["c_imag"]) < 1e-12
    assert abs(o["c_phys"] / o["c_elastic"] - 1.0) < 1e-3   # Q = 1000 shifts very little


def _synthetic(c: dict, c_fc: float, slope: float):
    """Ricker-spectrum pulses, phase speed c(f) = c_fc (1 + slope (f - fc)/fc)."""
    x = np.array(c["receivers_i"], dtype=float) * c["dh"]
    xs = c["source_i"] * c["dh"]
    n, dt = c["nt"], c["dt"]
    nfft = 1 << int(math.ceil(math.log2(4 * n)))
    f = np.fft.rfftfreq(nfft, dt)
    w = f * f * np.exp(-(f / ref.FC) ** 2)
    cf = c_fc * (1.0 + slope * (f - ref.FC) / ref.FC)
    cf[cf <= 0.0] = c_fc
    traces = [np.fft.irfft(w * np.exp(-2j * math.pi * f * (ref.T_PEAK + (xr - xs) / cf)),
                           nfft)[1:n + 1] for xr in x]
    return np.array(traces), x, xs


@pytest.mark.parametrize("points", ref.POINTS)
def test_measurement_meets_the_bounds_on_synthetic_pulses(points):
    """Pre-freeze check (lesson of P-4): the measurement, applied to pulses with
    a known phase speed, is far inside the bounds.  Non-dispersive pulses with
    a speed 3 % off c_phys: <= 1e-6.  Phase speed changing by +-2 % per fc
    (much stronger than the grid dispersion at G >= 10 with FD8): <= 25 % of
    the finest bound."""
    c = ref.case(8, points)
    c_phys = ref.phase_velocity_physical()
    for delta in (-0.03, 0.0, 0.03):
        for slope, bound in ((0.0, 1e-6), (0.02, 0.25 * ref.TOL_FINEST),
                             (-0.02, 0.25 * ref.TOL_FINEST)):
            c_true = c_phys * (1.0 + delta)
            traces, x, xs = _synthetic(c, c_true, slope)
            measured = ref.measure(traces, x, dt=c["dt"], x_source=xs, c_guess=c_phys)
            assert abs(measured / c_true - 1.0) <= bound, (delta, slope, measured / c_true - 1.0)


def _write(directory: Path, c: dict) -> None:
    for name in ("model", "su", "log", "snap", "wavelet", "jacobian", "taper",
                 "picked_times", "trace_kill", "gravity", "observed"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    nx, ny, first = c["nx"], c["ny"], c["first_solid"]
    column = {
        "vp": [ref.VF] * (first - 1) + [ref.VP] * (ny - first + 1),
        "vs": [0.0] * (first - 1) + [ref.VS] * (ny - first + 1),
        "rho": [ref.RHOF] * (first - 1) + [ref.RHO] * (ny - first + 1),
        "qp": [0.0] * (first - 1) + [ref.Q] * (ny - first + 1),
        "qs": [0.0] * (first - 1) + [ref.Q] * (ny - first + 1),
    }
    for name, values in column.items():      # x-major, y fastest
        with (directory / "model" / f"current.{name}").open("wb") as stream:
            array("f", values * nx).tofile(stream)
    dh = c["dh"]
    (directory / "source.dat").write_text(
        f"1\n{c['source_i'] * dh} 0.0 {c['source_j'] * dh} 0.0 {ref.FC} 1.0 0.0 1\n",
        encoding="ascii")
    y = c["row"] * dh
    receivers = tuple((i * dh, y) for i in c["receivers_i"])
    (directory / "receiver.dat").write_text("".join(f"{a} {b}\n" for a, b in receivers),
                                            encoding="ascii")
    base = HomogeneousPSVConfig(
        nx=nx, ny=ny, dh_m=dh, time_s=c["time"], dt_s=c["dt"], vp_m_s=ref.VP,
        vs_m_s=ref.VS, density_kg_m3=ref.RHO, source_x_m=c["source_i"] * dh,
        source_y_m=c["source_j"] * dh, source_frequency_hz=ref.FC, source_type=1,
        receivers_m=receivers, fd_order=c["order"],
        max_relative_error=ref.MAX_RELATIVE_ERROR, absorbing_width_gridpoints=ref.FW,
        damping_velocity_m_s=ref.VP, pml_frequency_hz=ref.FC, free_surface=False,
    )
    records = _parameter_lines(base, 1, 1)
    for k, record in enumerate(records):
        key = record.split("=", 1)[0].strip()
        replacement = {"MODE": "MODE =0", "MFILE": "MFILE =model/current",
                       "FL": f"FL ={ref.FL}", "SEIS_FORMAT": "SEIS_FORMAT =1",
                       "SEIS_FILE_VX": "SEIS_FILE_VX =su/synthetic_x.su",
                       "SEIS_FILE_VY": "SEIS_FILE_VY =su/synthetic_y.su",
                       "INVMAT1": "INVMAT1 =1"}.get(key)
        if replacement:
            records[k] = replacement
    records[24] = " L =1"
    text = "# PSV-P5-REF-SCHOLTE\n" + "".join(
        f"# positional parameter {k:03d}\n{r}\n" for k, r in enumerate(records, start=1))
    text += records_text(116, Q_PARAMETERIZATION_MODE=1, Q_APPROX_FMIN=ref.BAND[0],
                         Q_APPROX_FMAX=ref.BAND[1], Q_APPROX_DF=ref.BAND[2])
    text += "".join(f"# record {n} (other package, placeholder)\nRESERVED_{n} =0\n"
                    for n in range(175, 184))
    text += "# record 184\nFLUID_CONTACT =1\n"
    (directory / "denise.inp").write_text(text, encoding="ascii")
    (directory / "workflow.inp").write_text(
        "PRO TIME_FILT FC_low FC_high ORDER TIME_WIN GAMMA TWIN- TWIN+ "
        "INV_VP_ITER INV_VS_ITER INV_RHO_ITER INV_QS_ITER SPATFILTER WD_DAMP "
        "WD_DAMP1 EPRECOND LNORM ROWI STF_INV OFFSETC_STF EPS_STF NORMALIZE "
        "OFFSET_MUTE OFFSETC SCALERHO SCALEQS ENV GAMMA_GRAV N_ORDER\n"
        "0.01 0 0.0 0.0 4 0 0.0 0.0 0.0 1 1 1 0 0 0.0 0.0 0 2 0 0 0.0 "
        "0.0 0 0 0.0 1.0 1.0 0 0.0 0\n", encoding="ascii")


@pytest.mark.integration
@pytest.mark.extended
def test_scholte_reference(tmp_path_factory, repository_root, denise_binary, mpiexec):
    root = tmp_path_factory.mktemp("psv_p5_scholte")
    results = {}
    c_phys = ref.phase_velocity_physical()
    for order in ref.ORDERS:
        for points in ref.POINTS:
            c = ref.case(order, points)
            directory = root / f"fd{order}_g{points}"
            _write(directory, c)
            result = run_denise(
                repository_root=repository_root, case_directory=directory,
                denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                configuration={"package": "PSV-P-5", "case": "PSV-P5-REF-SCHOLTE"},
                timeout_seconds=3600.0)
            assert result.returncode == 0, result_summary(result)
            n = len(c["receivers_i"])
            traces = np.array(read_su_float_samples(directory / "su" / "synthetic_y.su.shot1",
                                                    n, c["nt"])).reshape(n, c["nt"])
            x = np.array(c["receivers_i"], dtype=float) * c["dh"]
            x_source = c["source_i"] * c["dh"]
            results[(order, points)] = {
                "c_meas": ref.measure(traces, x, dt=c["dt"], x_source=x_source,
                                      c_guess=c_phys)}
    results, failures = ref.evaluate(results)
    report = {f"fd{o}_g{g}": r for (o, g), r in results.items()}
    (root / "scholte_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PSV-P5-REF-SCHOLTE:", json.dumps(report))
    assert not failures, failures
