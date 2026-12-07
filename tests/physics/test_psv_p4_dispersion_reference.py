"""PSV-P-4 physical reference PSV-P4-REF-DISPERSION (frozen 2026-12-06).

Role: grid dispersion of the FD4 and FD8 (Holberg 0.1 %) velocity-stress
kernels the exact visco-PSV path uses, against an independent oracle.  Fixed
before any FD8 candidate output (owner decision 2026-12-06; criterion (ii)
replaced by owner decision the same day, before the freeze):

* homogeneous medium Vp=2000 m/s, Vs=1000 m/s, rho=2000 kg/m^3, Qp=Qs=1000,
  L=1, FL=fc=10 Hz, Q_PARAMETERIZATION_MODE=1, band 5-15 Hz step 1 Hz;
  CPML (FW=20) on all four sides, no free surface; MODE=0 forward;
* P: explosive source, vx; S: vertical force, vy; receivers every cell on
  the source row from 6 to 36 wavelengths;
* G = 4, 6, 8, 12 points per wavelength of the measured wave at fc,
  FD_ORDER 4 and 8, MAX_RELATIVE_ERROR=1; DT = 0.025 DH / Vp in every run;
* oracle and measurement: tests/utilities/psv_p4_dispersion_reference.py.

Criteria, for P and S:
  (i)   |c_meas/c_pred - 1| <= max(0.2 |c_pred/c_phys - 1|, 5e-4) in every run;
  (ii)  |err(FD8, G=4)| <= 0.1 % and |err(FD4, G=4)| >= 10 |err(FD8, G=4)|
        (same grid and time step, so the time error is common to both);
  (iii) |err(FD8, G=6)| <= 0.2 %;
with err = c_meas/c_phys - 1.  The CPML reflection is reported, not judged.
"""

from __future__ import annotations

import json
import math
from array import array
from pathlib import Path

import numpy as np
import pytest

from tests.cases.homogeneous_psv import HomogeneousPSVConfig, _parameter_lines
from tests.utilities import psv_p4_dispersion_reference as ref
from tests.utilities.fwi_gradient import read_su_float_samples
from tests.utilities.psv_p3_records import records_text
from tests.utilities.runner import result_summary, run_denise


def test_oracle_predicts_the_frozen_criteria_are_attainable():
    """The oracle alone (no DENISE output) must not make a criterion impossible."""
    results = {}
    for wave in ("P", "S"):
        for order in ref.ORDERS:
            for points in ref.POINTS:
                p = ref.prediction(ref.case(wave, order, points))
                results[(wave, order, points)] = dict(p, c_meas=p["c_pred"])
    _, failures = ref.evaluate(results)
    assert not failures, failures


def test_measurement_recovers_a_known_phase_velocity():
    """Synthetic Ricker pulses with a prescribed phase velocity and 1/sqrt(r)."""
    c = ref.case("S", 8, 6)
    c_true = 997.3
    x = np.array(c["receivers_i"], dtype=float) * c["dh"]
    x_source = c["source_i"] * c["dh"]
    t = np.arange(1, c["nt"] + 1) * c["dt"]
    traces = []
    for xr in x:
        arg = (math.pi * ref.FC * (t - ref.T_PEAK - (xr - x_source) / c_true)) ** 2
        traces.append((1.0 - 2.0 * arg) * np.exp(-arg) / math.sqrt(xr - x_source))
    measured = ref.measure(np.array(traces), x, dt=c["dt"], x_source=x_source,
                           c_guess=c_true * 1.002)
    # window bias with a 0.2 % wrong guess is about 1e-6, far below the 5e-4 floor
    assert abs(measured / c_true - 1.0) < 1.0e-5


def _write(directory: Path, c: dict) -> None:
    for name in ("model", "su", "log", "snap", "wavelet", "jacobian", "taper",
                 "picked_times", "trace_kill", "gravity", "observed"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    values = {"vp": ref.VP, "vs": ref.VS, "rho": ref.RHO, "qp": ref.Q, "qs": ref.Q}
    for name, value in values.items():
        with (directory / "model" / f"current.{name}").open("wb") as stream:
            array("f", [value] * (c["nx"] * c["ny"])).tofile(stream)
    dh, y = c["dh"], c["row"] * c["dh"]
    (directory / "source.dat").write_text(
        f"1\n{c['source_i'] * dh} 0.0 {y} 0.0 {ref.FC} 1.0 0.0 {c['source_type']}\n",
        encoding="ascii")
    receivers = tuple((i * dh, y) for i in c["receivers_i"])
    (directory / "receiver.dat").write_text("".join(f"{a} {b}\n" for a, b in receivers),
                                            encoding="ascii")
    base = HomogeneousPSVConfig(
        nx=c["nx"], ny=c["ny"], dh_m=dh, time_s=c["time"], dt_s=c["dt"], vp_m_s=ref.VP,
        vs_m_s=ref.VS, density_kg_m3=ref.RHO, source_x_m=c["source_i"] * dh, source_y_m=y,
        source_frequency_hz=ref.FC, source_type=c["source_type"], receivers_m=receivers,
        fd_order=c["order"], max_relative_error=ref.MAX_RELATIVE_ERROR,
        absorbing_width_gridpoints=ref.FW, damping_velocity_m_s=ref.VP,
        pml_frequency_hz=ref.FC, free_surface=False,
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
    text = "# PSV-P4-REF-DISPERSION\n" + "".join(
        f"# positional parameter {k:03d}\n{r}\n" for k, r in enumerate(records, start=1))
    text += records_text(116, Q_PARAMETERIZATION_MODE=1, Q_APPROX_FMIN=ref.BAND[0],
                         Q_APPROX_FMAX=ref.BAND[1], Q_APPROX_DF=ref.BAND[2])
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
def test_dispersion_reference(tmp_path_factory, repository_root, denise_binary, mpiexec):
    root = tmp_path_factory.mktemp("psv_p4_dispersion")
    results, reflection = {}, {}
    for wave in ("P", "S"):
        for order in ref.ORDERS:
            for points in ref.POINTS:
                c = ref.case(wave, order, points)
                directory = root / f"{wave}_fd{order}_g{points}"
                _write(directory, c)
                result = run_denise(
                    repository_root=repository_root, case_directory=directory,
                    denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                    configuration={"package": "PSV-P-4", "case": "PSV-P4-REF-DISPERSION"},
                    timeout_seconds=1800.0)
                assert result.returncode == 0, result_summary(result)
                n = len(c["receivers_i"])
                name = "synthetic_x.su.shot1" if wave == "P" else "synthetic_y.su.shot1"
                traces = np.array(read_su_float_samples(directory / "su" / name, n, c["nt"])
                                  ).reshape(n, c["nt"])
                p = ref.prediction(c)
                x = np.array(c["receivers_i"], dtype=float) * c["dh"]
                x_source = c["source_i"] * c["dh"]
                p["c_meas"] = ref.measure(traces, x, dt=c["dt"], x_source=x_source,
                                          c_guess=p["c_phys"])
                results[(wave, order, points)] = p
                # reported only: largest amplitude after the direct window at the
                # nearest receiver, relative to the direct peak
                t = np.arange(1, c["nt"] + 1) * c["dt"]
                arrival = ref.T_PEAK + (x[0] - x_source) / p["c_phys"]
                late = t > arrival + 2.0 * ref.WINDOW_HALF
                reflection[f"{wave}_fd{order}_g{points}"] = float(
                    np.max(np.abs(traces[0][late])) / np.max(np.abs(traces[0])))
    results, failures = ref.evaluate(results)
    report = {f"{w}_fd{o}_g{g}": r for (w, o, g), r in results.items()}
    report["late_amplitude_nearest_receiver"] = reflection
    (root / "dispersion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PSV-P4-REF-DISPERSION:", json.dumps(report))
    assert not failures, failures
