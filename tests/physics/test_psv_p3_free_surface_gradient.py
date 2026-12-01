"""PSV-P-3 evidence 2: exact visco-PSV gradient with a flat free surface.

Central finite differences of the production objective (J = 0.5 sum r^2,
sample one excluded, as in the frozen M7c oracle) against the raw physical
Vp/Vs/rho/Qp/Qs gradient of the exact path, with FREE_SURF=1, a source in
row j=2 and receivers in rows j=1 and j=2.  Directions are confined to the
four surface rows (all five classes and joint) and, as a control, to the
interior (joint).  Qp != Qs.  The objective is evaluated with MODE=0 and
DENISE_PSV_EXACT_FREE_SURFACE=1, i.e. with the same surface operator.  The
same gradient on 2x2 ranks must be byte-identical to 1x1.

Thresholds are the frozen M7c ones (2 % relative, sign agreement).
"""

from __future__ import annotations

import json
import math
import os
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import pytest

from tests.cases.homogeneous_psv import HomogeneousPSVConfig, _parameter_lines
from tests.utilities.fwi_gradient import read_su_float_samples
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

EPSILONS = (0.02, 0.01, 0.005)
PHYSICAL_FIELDS = ("vp", "vs", "rho", "qp", "qs")
GREEN_RELATIVE_ERROR_MAX = 0.02
SURFACE_ROWS = 4


@dataclass(frozen=True)
class Config:
    nx: int = 48
    ny: int = 40
    dh_m: float = 10.0
    time_s: float = 0.24
    dt_s: float = 0.0004
    vp_m_s: float = 2900.0
    vs_m_s: float = 1550.0
    rho_kg_m3: float = 1950.0
    qp: float = 38.0
    qs: float = 23.0
    source_x_m: float = 180.0
    source_y_m: float = 20.0        # row j=2
    source_frequency_hz: float = 13.0
    receivers_m: tuple[tuple[float, float], ...] = (
        (260.0, 10.0), (300.0, 20.0), (340.0, 10.0), (380.0, 20.0)
    )

    @property
    def cell_count(self) -> int:
        return self.nx * self.ny

    @property
    def samples_per_trace(self) -> int:
        return round(self.time_s / self.dt_s)


def _replace(records: list[str], key: str, value: str) -> None:
    matches = [i for i, record in enumerate(records) if record.split("=", 1)[0].strip() == key]
    assert len(matches) == 1, f"expected exactly one {key} record"
    records[matches[0]] = f"{key} ={value}"


def _records(config: Config, *, mode: int, nprocx: int, nprocy: int) -> list[str]:
    base = HomogeneousPSVConfig(
        nx=config.nx, ny=config.ny, dh_m=config.dh_m, time_s=config.time_s,
        dt_s=config.dt_s, vp_m_s=config.vp_m_s, vs_m_s=config.vs_m_s,
        density_kg_m3=config.rho_kg_m3, source_x_m=config.source_x_m,
        source_y_m=config.source_y_m, source_frequency_hz=config.source_frequency_hz,
        source_type=4, receivers_m=config.receivers_m, fd_order=4,
        absorbing_width_gridpoints=8, damping_velocity_m_s=config.vp_m_s,
        pml_frequency_hz=config.source_frequency_hz, free_surface=True,
    )
    records = _parameter_lines(base, nprocx, nprocy)
    overrides = {
        "MODE": str(mode), "MFILE": "model/current", "L": "1", "FL": "10.0",
        "SEIS_FORMAT": "1", "SEIS_FILE_VX": "su/synthetic_x.su",
        "SEIS_FILE_VY": "su/synthetic_y.su", "ITERMAX": "1",
        "JACOBIAN": "jacobian/gradient", "DATA_DIR": "observed",
        "INVMAT1": "1", "GRAD_FORM": "2", "QUELLTYPB": "1",
        "GRAD_METHOD": "1", "NLBFGS": "1", "DTINV": "1",
        "INV_MOD_OUT": "0", "MODEL_FILTER": "0", "GRAD_FILTER": "0",
    }
    for key, value in overrides.items():
        _replace(records, key, value)
    records[24] = " L =1"   # read_par drops the first character of a line
    return records


def _workflow() -> str:
    return (
        "PRO TIME_FILT FC_low FC_high ORDER TIME_WIN GAMMA TWIN- TWIN+ "
        "INV_VP_ITER INV_VS_ITER INV_RHO_ITER INV_QS_ITER SPATFILTER WD_DAMP "
        "WD_DAMP1 EPRECOND LNORM ROWI STF_INV OFFSETC_STF EPS_STF NORMALIZE "
        "OFFSET_MUTE OFFSETC SCALERHO SCALEQS ENV GAMMA_GRAV N_ORDER\n"
        "0.01 0 0.0 0.0 4 0 0.0 0.0 0.0 1 1 1 0 0 0.0 0.0 0 2 0 0 0.0 "
        "0.0 0 0 0.0 1.0 1.0 0 0.0 0\n"
    )


def _write_case(directory: Path, config: Config, model: Mapping[str, Sequence[float]],
                mode: int, observed: Path | None = None, nprocx: int = 1, nprocy: int = 1) -> None:
    for name in ("model", "su", "log", "snap", "wavelet", "jacobian", "taper",
                 "picked_times", "trace_kill", "gravity", "observed"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    for name in PHYSICAL_FIELDS:
        with (directory / "model" / f"current.{name}").open("wb") as stream:
            array("f", model[name]).tofile(stream)
    (directory / "source.dat").write_text(
        f"1\n{config.source_x_m} 0.0 {config.source_y_m} 0.0 {config.source_frequency_hz} 1.0 20.0 4\n",
        encoding="ascii")
    (directory / "receiver.dat").write_text(
        "".join(f"{x} {y}\n" for x, y in config.receivers_m), encoding="ascii")
    records = _records(config, mode=mode, nprocx=nprocx, nprocy=nprocy)
    (directory / "denise.inp").write_text(
        "# PSV-P-3 free-surface gradient\n" + "".join(
            f"# positional parameter {k:03d}\n{r}\n" for k, r in enumerate(records, start=1)),
        encoding="ascii")
    (directory / "workflow.inp").write_text(_workflow(), encoding="ascii")
    if observed is not None:
        for component in ("x", "y"):
            (directory / f"observed_{component}.su.shot1").write_bytes(
                (observed / "su" / f"synthetic_{component}.su.shot1").read_bytes())


def _grid_pattern(config: Config, *, phase: float, cx: float, rows: str) -> list[float]:
    """Column-major (x outer) unit-peak weights; ``rows`` = surface/interior."""
    values = []
    for ix in range(config.nx):
        x = (ix + 0.5) / config.nx
        for iy in range(config.ny):
            if rows == "surface":
                depth = math.exp(-iy / 2.0) if iy < SURFACE_ROWS else 0.0
            else:
                y = (iy + 0.5) / config.ny
                depth = math.exp(-((y - 0.45) ** 2) / 0.03)
            lateral = math.exp(-((x - cx) ** 2) / 0.06)
            values.append(depth * lateral * (0.65 + 0.35 * math.sin(5.0 * x + 3.0 * iy + phase)))
    peak = max(abs(v) for v in values)
    return [v / peak for v in values]


def _reference_model(config: Config) -> dict[str, list[float]]:
    refs = {"vp": config.vp_m_s, "vs": config.vs_m_s, "rho": config.rho_kg_m3,
            "qp": config.qp, "qs": config.qs}
    amps = {"vp": 0.04, "vs": 0.05, "rho": 0.03, "qp": 0.15, "qs": 0.18}
    out = {}
    for k, (name, ph) in enumerate((("vp", 0.1), ("vs", 1.1), ("rho", 2.2), ("qp", 2.9), ("qs", 4.0))):
        pattern = _grid_pattern(config, phase=ph, cx=0.5, rows="interior")
        out[name] = [refs[name] * (1.0 + amps[name] * w) for w in pattern]
    return out


def _target_model(model, config: Config) -> dict[str, list[float]]:
    frac = {"vp": 0.025, "vs": 0.03, "rho": 0.02, "qp": 0.10, "qs": 0.12}
    out = {}
    for name, ph in (("vp", 0.3), ("vs", 1.5), ("rho", 2.4), ("qp", 3.2), ("qs", 4.4)):
        near = _grid_pattern(config, phase=ph, cx=0.6, rows="surface")
        out[name] = [v * (1.0 + frac[name] * w) for v, w in zip(model[name], near)]
    return out


def _directions(config: Config) -> dict[str, dict[str, list[float]]]:
    near = {name: _grid_pattern(config, phase=ph, cx=0.55, rows="surface")
            for name, ph in (("vp", 0.7), ("vs", 1.8), ("rho", 2.7), ("qp", 3.5), ("qs", 4.6))}
    deep = {name: _grid_pattern(config, phase=ph, cx=0.5, rows="interior")
            for name, ph in (("vp", 0.4), ("vs", 1.4), ("rho", 2.3), ("qp", 3.1), ("qs", 4.2))}
    out = {f"surface_{name}": {name: near[name]} for name in PHYSICAL_FIELDS}
    out["surface_joint"] = near
    out["interior_joint"] = deep
    return out


def _perturb(model, direction, eps):
    result = {name: list(values) for name, values in model.items()}
    for name, weights in direction.items():
        result[name] = [v * (1.0 + eps * w) for v, w in zip(model[name], weights)]
    return result


def _forward(directory: Path, repository_root, denise_binary, mpiexec, config: Config):
    result = run_denise(repository_root=repository_root, case_directory=directory,
                        denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                        configuration={"package": "PSV-P-3", "mode": 0}, timeout_seconds=120.0)
    assert result.returncode == 0, result_summary(result)
    n = len(config.receivers_m)
    return {c: read_su_float_samples(directory / "su" / f"synthetic_{c}.su.shot1", n, config.samples_per_trace)
            for c in ("x", "y")}


def _objective(synthetic, observed, config: Config) -> float:
    n = len(config.receivers_m)
    total = []
    for c in ("x", "y"):
        for trace in range(n):
            for s in range(1, config.samples_per_trace):
                k = trace * config.samples_per_trace + s
                d = synthetic[c][k] - observed[c][k]
                total.append(d * d)
    return 0.5 * math.fsum(total)


@pytest.fixture(scope="module")
def exact_surface_forward():
    previous = os.environ.get("DENISE_PSV_EXACT_FREE_SURFACE")
    os.environ["DENISE_PSV_EXACT_FREE_SURFACE"] = "1"
    yield
    if previous is None:
        os.environ.pop("DENISE_PSV_EXACT_FREE_SURFACE", None)
    else:
        os.environ["DENISE_PSV_EXACT_FREE_SURFACE"] = previous


@pytest.fixture(scope="module")
def fd_measurements(tmp_path_factory, repository_root, denise_binary, mpiexec, exact_surface_forward):
    root = tmp_path_factory.mktemp("psv_p3_free_surface_gradient")
    config = Config()
    model = _reference_model(config)
    obs_dir = root / "observed_truth"
    _write_case(obs_dir, config, _target_model(model, config), mode=0)
    observed = _forward(obs_dir, repository_root, denise_binary, mpiexec, config)
    results = {}
    for name, direction in _directions(config).items():
        rows = []
        for eps in EPSILONS:
            obj = {}
            for sign in (-1.0, 1.0):
                d = root / "fd" / name / f"eps_{sign * eps:+.4f}"
                _write_case(d, config, _perturb(model, direction, sign * eps), mode=0)
                obj[sign] = _objective(_forward(d, repository_root, denise_binary, mpiexec, config), observed, config)
            rows.append({"epsilon": eps, "derivative": (obj[1.0] - obj[-1.0]) / (2.0 * eps)})
        stable = [rows[-2]["derivative"], rows[-1]["derivative"]]
        spread = abs(stable[1] - stable[0]) / max(abs(stable[0]), abs(stable[1]), 1e-30)
        results[name] = {"rows": rows, "derivative": math.fsum(stable) / 2.0, "spread": spread}
    (root / "fd_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"root": root, "config": config, "model": model, "observed": obs_dir, "results": results}


def _gradient(fd, repository_root, denise_binary, mpiexec, monkeypatch, *, nprocx, nprocy, tag):
    config = fd["config"]
    directory = fd["root"] / f"gradient_{tag}"
    _write_case(directory, config, fd["model"], mode=1, observed=fd["observed"], nprocx=nprocx, nprocy=nprocy)
    monkeypatch.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
    result = run_denise(repository_root=repository_root, case_directory=directory,
                        denise_binary=denise_binary, mpiexec=mpiexec, ranks=nprocx * nprocy,
                        configuration={"package": "PSV-P-3", "mode": 1}, timeout_seconds=180.0)
    assert result.returncode == 0, result_summary(result)
    return {name: (directory / "jacobian" / f"gradient.raw.{name}").read_bytes() for name in PHYSICAL_FIELDS}


def _products(fd, raw):
    grads = {}
    for name in PHYSICAL_FIELDS:
        values = array("f")
        values.frombytes(raw[name])
        grads[name] = values
    return {
        dname: math.fsum(g * m * w for field, weights in direction.items()
                         for g, m, w in zip(grads[field], fd["model"][field], weights))
        for dname, direction in _directions(fd["config"]).items()
    }


def test_fd_reference_is_stable(fd_measurements):
    for name, entry in fd_measurements["results"].items():
        assert math.isfinite(entry["derivative"]) and abs(entry["derivative"]) > 1e-14, name
        assert entry["spread"] <= GREEN_RELATIVE_ERROR_MAX, name


def test_surface_gradient_matches_central_differences_1x1_and_2x2(
        fd_measurements, repository_root, denise_binary, mpiexec, monkeypatch):
    serial = _gradient(fd_measurements, repository_root, denise_binary, mpiexec, monkeypatch,
                       nprocx=1, nprocy=1, tag="1x1")
    products = _products(fd_measurements, serial)
    report = {}
    for name, entry in fd_measurements["results"].items():
        ref, ana = entry["derivative"], products[name]
        err = abs(ana - ref) / max(abs(ana), abs(ref), 1e-30)
        report[name] = {"fd": ref, "analytic": ana, "relative_error": err}
    (fd_measurements["root"] / "gradient_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PSV-P-3 free-surface gradient:", json.dumps(report, sort_keys=True))
    for name, row in report.items():
        assert row["analytic"] * row["fd"] > 0.0, f"{name}: wrong sign"
        assert row["relative_error"] <= GREEN_RELATIVE_ERROR_MAX, name
    distributed = _gradient(fd_measurements, repository_root, denise_binary, mpiexec, monkeypatch,
                            nprocx=2, nprocy=2, tag="2x2")
    for name in PHYSICAL_FIELDS:
        assert distributed[name] == serial[name], f"{name}: 2x2 gradient differs from 1x1"
