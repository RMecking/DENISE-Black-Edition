"""PSV-P-3 evidence 6: physical reference PSV-P3-REF-RAYLEIGH.

Role: physics of the free surface (Rayleigh phase velocity, polarisation,
attenuation), not the discretisation; the discretisation is secured by the
stage-0 oracle and the M9 limit (evidence 5).  Frozen before any candidate
output (rev2, question 4; audit 08, section 2.7; task packet 3):

* homogeneous half-space Vs=1000 m/s, Vp=1732.05 m/s, rho=2000 kg/m^3;
  DH=1.15 m (40 points per Rayleigh wavelength at fc=20 Hz), DT=2.5e-4 s;
  CPML left/right/bottom; explosive source in row j=3; vx/vy receivers in
  row j=1 from 5 to 15 Rayleigh wavelengths, spacing lambda/4;
* arms: E (Qp=Qs=1e5, effectively elastic) and V (Qp=Qs=20); L=1,
  FL=20 Hz, Q_PARAMETERIZATION_MODE=1, band 10-30 Hz step 1 Hz;
* measurement at 16, 18, 20, 22, 24 Hz: phase regression over all receivers,
  log-amplitude regression; Ricker-centred windows of +-2/fc;
* control: the same E case with FREE_SURF=0 shows no Rayleigh wave
  (windowed peak at the farthest receiver below 10 % of the E arm).

Tolerances (rev2): phase velocity +-0.3 %; H/V +-1.5 %; vx/vy phase
+-5 degrees; E amplitude ratio over the array 1 +- 3 %; V spatial Q_R +-10 %.
"""

from __future__ import annotations

import json
import math
import os
from array import array
from pathlib import Path

import numpy as np
import pytest

from tests.cases.homogeneous_psv import HomogeneousPSVConfig, _parameter_lines
from tests.utilities.fwi_gradient import read_su_float_samples
from tests.utilities import psv_p3_rayleigh_reference as ref
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

VS, VP, RHO = 1000.0, 1732.05, 2000.0
FC, FL, BAND = 20.0, 20.0, (10.0, 30.0, 1.0)
DH, DT = 1.15, 2.5e-4
NX, NY, FW = 700, 140, 20
TIME = 0.95
SOURCE_X = 46.0
FREQS = (16.0, 18.0, 20.0, 22.0, 24.0)
TOL = {"phase_velocity": 0.003, "hv": 0.015, "phase_deg": 5.0,
       "amplitude_ratio": 0.03, "q_spatial": 0.10, "control": 0.10}
ARMS = {"E": 1.0e5, "V": 20.0}


def _c_rayleigh_elastic() -> float:
    return ref.complex_rayleigh_speed(VP + 0j, VS + 0j).real


def _receivers():
    lam = _c_rayleigh_elastic() / FC
    offsets = [lam * (5.0 + 0.25 * k) for k in range(41)]
    return [(SOURCE_X + o, DH) for o in offsets]


def _write(directory: Path, *, q: float, free_surface: bool) -> None:
    for name in ("model", "su", "log", "snap", "wavelet", "jacobian", "taper",
                 "picked_times", "trace_kill", "gravity", "observed"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    values = {"vp": VP, "vs": VS, "rho": RHO, "qp": q, "qs": q}
    for name, value in values.items():
        with (directory / "model" / f"current.{name}").open("wb") as stream:
            array("f", [value] * (NX * NY)).tofile(stream)
    (directory / "source.dat").write_text(f"1\n{SOURCE_X} 0.0 {3 * DH} 0.0 {FC} 1.0 0.0 1\n", encoding="ascii")
    (directory / "receiver.dat").write_text("".join(f"{x} {y}\n" for x, y in _receivers()), encoding="ascii")
    base = HomogeneousPSVConfig(
        nx=NX, ny=NY, dh_m=DH, time_s=TIME, dt_s=DT, vp_m_s=VP, vs_m_s=VS,
        density_kg_m3=RHO, source_x_m=SOURCE_X, source_y_m=3 * DH,
        source_frequency_hz=FC, source_type=1, receivers_m=tuple(_receivers()),
        fd_order=4, absorbing_width_gridpoints=FW, damping_velocity_m_s=VP,
        pml_frequency_hz=FC, free_surface=free_surface,
    )
    records = _parameter_lines(base, 1, 1)
    for k, record in enumerate(records):
        key = record.split("=", 1)[0].strip()
        if key == "MODE":
            records[k] = "MODE =0"
        elif key == "MFILE":
            records[k] = "MFILE =model/current"
        elif key == "FL":
            records[k] = f"FL ={FL}"
        elif key == "SEIS_FORMAT":
            records[k] = "SEIS_FORMAT =1"
        elif key == "SEIS_FILE_VX":
            records[k] = "SEIS_FILE_VX =su/synthetic_x.su"
        elif key == "SEIS_FILE_VY":
            records[k] = "SEIS_FILE_VY =su/synthetic_y.su"
        elif key == "INVMAT1":
            records[k] = "INVMAT1 =1"
    records[24] = " L =1"
    text = "# PSV-P3-REF-RAYLEIGH\n" + "".join(
        f"# positional parameter {k:03d}\n{r}\n" for k, r in enumerate(records, start=1))
    text += ("# positional parameter 116\nQ_PARAMETERIZATION_MODE =1\n"
             f"# positional parameter 117\nQ_APPROX_FMIN ={BAND[0]}\n"
             f"# positional parameter 118\nQ_APPROX_FMAX ={BAND[1]}\n"
             f"# positional parameter 119\nQ_APPROX_DF ={BAND[2]}\n")
    (directory / "denise.inp").write_text(text, encoding="ascii")
    (directory / "workflow.inp").write_text(
        "PRO TIME_FILT FC_low FC_high ORDER TIME_WIN GAMMA TWIN- TWIN+ "
        "INV_VP_ITER INV_VS_ITER INV_RHO_ITER INV_QS_ITER SPATFILTER WD_DAMP "
        "WD_DAMP1 EPRECOND LNORM ROWI STF_INV OFFSETC_STF EPS_STF NORMALIZE "
        "OFFSET_MUTE OFFSETC SCALERHO SCALEQS ENV GAMMA_GRAV N_ORDER\n"
        "0.01 0 0.0 0.0 4 0 0.0 0.0 0.0 1 1 1 0 0 0.0 0.0 0 2 0 0 0.0 "
        "0.0 0 0 0.0 1.0 1.0 0 0.0 0\n", encoding="ascii")


def _run(directory, repository_root, denise_binary, mpiexec):
    result = run_denise(repository_root=repository_root, case_directory=directory,
                        denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                        configuration={"package": "PSV-P-3", "case": "PSV-P3-REF-RAYLEIGH"},
                        timeout_seconds=900.0)
    assert result.returncode == 0, result_summary(result)
    n, nt = len(_receivers()), round(TIME / DT)
    vx = np.array(read_su_float_samples(directory / "su" / "synthetic_x.su.shot1", n, nt)).reshape(n, nt)
    vy = np.array(read_su_float_samples(directory / "su" / "synthetic_y.su.shot1", n, nt)).reshape(n, nt)
    return vx, vy


def _vx_positions():
    return np.array([math.floor(x / DH + 0.5) * DH for x, _ in _receivers()])


def _measure(vx, vy):
    source_i = math.floor(SOURCE_X / DH + 0.5)
    return ref.measure(vx, vy, _vx_positions(), dt=DT, freqs=FREQS,
                       x_source=(source_i - 0.5) * DH, c_guess=_c_rayleigh_elastic(),
                       t_peak=1.5 / FC, half=2.0 / FC)


@pytest.fixture(scope="module")
def runs(tmp_path_factory, repository_root, denise_binary, mpiexec):
    root = tmp_path_factory.mktemp("psv_p3_rayleigh")
    previous = os.environ.get("DENISE_PSV_EXACT_FREE_SURFACE")
    os.environ["DENISE_PSV_EXACT_FREE_SURFACE"] = "1"
    try:
        out = {}
        for arm, q in ARMS.items():
            directory = root / arm
            _write(directory, q=q, free_surface=True)
            out[arm] = _run(directory, repository_root, denise_binary, mpiexec)
        directory = root / "control"
        _write(directory, q=ARMS["E"], free_surface=False)
        out["control"] = _run(directory, repository_root, denise_binary, mpiexec)
    finally:
        if previous is None:
            os.environ.pop("DENISE_PSV_EXACT_FREE_SURFACE", None)
        else:
            os.environ["DENISE_PSV_EXACT_FREE_SURFACE"] = previous
    return root, out


def test_rayleigh_reference(runs):
    root, out = runs
    report, failures = {}, []
    for arm, q in ARMS.items():
        measured = _measure(*out[arm])
        report[arm] = {}
        for f, m in measured.items():
            t = ref.targets(f, vp=VP, vs=VS, rho=RHO, qp=q, qs=q, fl=FL, band=BAND, dh=DH)
            row = {"measured": m, "target": t}
            dc = m["phase_velocity"] / t["phase_velocity"] - 1.0
            row["phase_velocity_error"] = dc
            if abs(dc) > TOL["phase_velocity"]:
                failures.append(f"{arm} {f} Hz phase velocity {dc:+.4%}")
            if arm == "E":
                dh = m["hv"] / t["hv"] - 1.0
                dp = m["phase_vx_vy_deg"] - t["phase_vx_vy_deg"]
                da = m["amplitude_ratio"] - 1.0
                row.update(hv_error=dh, phase_error_deg=dp, amplitude_error=da)
                if abs(dh) > TOL["hv"]:
                    failures.append(f"E {f} Hz H/V {dh:+.3%}")
                if abs(dp) > TOL["phase_deg"]:
                    failures.append(f"E {f} Hz vx/vy phase {dp:+.2f} deg")
                if abs(da) > TOL["amplitude_ratio"]:
                    failures.append(f"E {f} Hz amplitude ratio {da:+.3%}")
            else:
                q_meas = t["wavenumber"] / (2.0 * m["alpha"])
                dq = q_meas / t["q_spatial"] - 1.0
                row.update(q_spatial_measured=q_meas, q_spatial_error=dq)
                if abs(dq) > TOL["q_spatial"]:
                    failures.append(f"V {f} Hz spatial Q_R {dq:+.2%}")
            report[arm][f] = row
    vx_fs, vx_ctrl = out["E"][0], out["control"][0]
    peak = lambda v: float(np.max(np.abs(v[-1] * ref.taper_window(
        v.shape[1], DT, 1.5 / FC + (_vx_positions()[-1] - SOURCE_X) / _c_rayleigh_elastic(), 2.0 / FC))))
    ratio = peak(vx_ctrl) / peak(vx_fs)
    report["control_ratio"] = ratio
    if ratio > TOL["control"]:
        failures.append(f"control ratio {ratio:.3f}")
    (root / "rayleigh_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("PSV-P3-REF-RAYLEIGH:", json.dumps(report, default=float))
    assert not failures, failures
