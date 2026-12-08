"""PSV-P-5 stage 3: exact visco-PSV gradient with the fluid/solid contact.

Water (vs = 0, Q files 0, record 184 = 1) in rows 1..J-1 over a solid from
row J = 21; the 2x2 layout splits rows 1-20 / 21-40, so the subdomain
boundary lies exactly between the last water and the first solid row.
Explosive source in the water, receivers in the first two solid rows.

Evidence, thresholds as frozen for M7c / P-3 / P-4 (fixed before any run):

* central finite differences of the production objective (J = 0.5 sum r^2,
  sample one excluded; MODE=0 with the same operators) against the raw
  physical gradient for directions in the water rows above the seafloor
  (vp, rho), the first solid rows at the seafloor (all five classes) and
  deeper solid rows (all five), plus joint directions: 2 % relative, same
  sign;
* in the water the raw vs, Qp and Qs gradients are exactly 0 (fixed
  parameters, dM/dvs = 0 at vs = 0), every value is finite;
* the 2x2 gradient is byte-identical to 1x1;
* program dot test (DENISE_PSV_EXACT_DOT_TEST) on 1x1 and 2x2: relative
  difference <= 1e-4.

Cases: FD4 and FD8 with CPML on all sides; FD4 with a free surface on top
of the water (record 170 for the MODE=0 objective).
"""

from __future__ import annotations

import json
import math
from array import array
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.cases.homogeneous_psv import HomogeneousPSVConfig, _parameter_lines
from tests.utilities.fwi_gradient import read_su_float_samples
from tests.utilities.psv_p3_records import records_text
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

EPSILONS = (0.02, 0.01, 0.005)
FIELDS = ("vp", "vs", "rho", "qp", "qs")
GREEN_RELATIVE_ERROR_MAX = 0.02
DOT_RELATIVE_MAX = 1.0e-4
SEAFLOOR = 21


@dataclass(frozen=True)
class Config:
    order: int = 4
    free_surface: bool = False
    nx: int = 48
    ny: int = 40
    dh: float = 10.0
    time: float = 0.24
    dt: float = 0.0004
    fc: float = 13.0
    source: tuple[float, float] = (170.0, 170.0)          # water row 17
    receivers: tuple[tuple[float, float], ...] = tuple(
        (x, y) for x in (250.0, 290.0, 330.0, 370.0) for y in (210.0, 220.0))

    @property
    def nt(self) -> int:
        return round(self.time / self.dt)


CASES = {"fd4": Config(), "fd8": Config(order=8), "fd4_fs": Config(free_surface=True)}


def _pattern(cfg: Config, *, phase: float, cx: float, rows: range) -> list[float]:
    """x-major (y fastest) unit-peak weights, nonzero only in ``rows`` (1-based)."""
    values = []
    for ix in range(cfg.nx):
        x = (ix + 0.5) / cfg.nx
        for j in range(1, cfg.ny + 1):
            if j not in rows:
                values.append(0.0)
                continue
            lateral = math.exp(-((x - cx) ** 2) / 0.06)
            values.append(lateral * (0.65 + 0.35 * math.sin(5.0 * x + 3.0 * j + phase)))
    peak = max(abs(v) for v in values)
    return [v / peak for v in values]


WATER_ROWS = range(1, SEAFLOOR)
SOLID_ROWS = range(SEAFLOOR, 41)


def _reference_model(cfg: Config) -> dict[str, list[float]]:
    water = {"vp": 1500.0, "vs": 0.0, "rho": 1000.0, "qp": 0.0, "qs": 0.0}
    solid = {"vp": 1900.0, "vs": 1050.0, "rho": 1950.0, "qp": 38.0, "qs": 23.0}
    amps = {"vp": 0.04, "vs": 0.05, "rho": 0.03, "qp": 0.15, "qs": 0.18}
    out = {}
    for name, ph in (("vp", 0.1), ("vs", 1.1), ("rho", 2.2), ("qp", 2.9), ("qs", 4.0)):
        wet = _pattern(cfg, phase=ph, cx=0.5, rows=WATER_ROWS)
        dry = _pattern(cfg, phase=ph + 0.5, cx=0.5, rows=SOLID_ROWS)
        column = []
        for k, (a, b) in enumerate(zip(wet, dry)):
            j = k % cfg.ny + 1
            column.append(water[name] * (1.0 + 0.5 * amps[name] * a) if j < SEAFLOOR
                          else solid[name] * (1.0 + amps[name] * b))
        out[name] = column
    return out


def _target_model(model, cfg: Config) -> dict[str, list[float]]:
    frac = {"vp": 0.025, "vs": 0.03, "rho": 0.02, "qp": 0.10, "qs": 0.12}
    near = range(SEAFLOOR - 4, SEAFLOOR + 4)
    out = {}
    for name, ph in (("vp", 0.3), ("vs", 1.5), ("rho", 2.4), ("qp", 3.2), ("qs", 4.4)):
        w = _pattern(cfg, phase=ph, cx=0.6, rows=near)
        out[name] = [v * (1.0 + frac[name] * x) for v, x in zip(model[name], w)]
    return out


def _directions(cfg: Config) -> dict[str, dict[str, list[float]]]:
    above = range(SEAFLOOR - 3, SEAFLOOR)
    at = range(SEAFLOOR, SEAFLOOR + 2)
    below = range(SEAFLOOR + 4, SEAFLOOR + 8)
    out = {}
    for tag, rows, names in (("above", above, ("vp", "rho")), ("at", at, FIELDS),
                             ("below", below, FIELDS)):
        group = {name: _pattern(cfg, phase=0.7 + k, cx=0.55, rows=rows)
                 for k, name in enumerate(names)}
        for name in names:
            out[f"{tag}_{name}"] = {name: group[name]}
        out[f"{tag}_joint"] = group
    return out


def _perturb(model, direction, eps):
    result = {name: list(values) for name, values in model.items()}
    for name, weights in direction.items():
        result[name] = [v * (1.0 + eps * w) for v, w in zip(model[name], weights)]
    return result


WORKFLOW_HEADER = (
    "PRO TIME_FILT FC_low FC_high ORDER TIME_WIN GAMMA TWIN- TWIN+ "
    "INV_VP_ITER INV_VS_ITER INV_RHO_ITER INV_QS_ITER SPATFILTER WD_DAMP "
    "WD_DAMP1 EPRECOND LNORM ROWI STF_INV OFFSETC_STF EPS_STF NORMALIZE "
    "OFFSET_MUTE OFFSETC SCALERHO SCALEQS ENV GAMMA_GRAV N_ORDER\n")
ALL_ACTIVE = ("0.01 0 0.0 0.0 4 0 0.0 0.0 0.0 1 1 1 0 0 0.0 0.0 0 2 0 0 0.0 "
              "0.0 0 0 0.0 1.0 1.0 0 0.0 0\n")
VP_VS_ONLY = ("0.01 0 0.0 0.0 4 0 0.0 0.0 0.0 1 1 99 99 0 0.0 0.0 0 2 0 0 0.0 "
              "0.0 0 0 0.0 1.0 1.0 0 0.0 0\n")


def _write(directory: Path, cfg: Config, model, *, mode: int, observed: Path | None = None,
           nprocx: int = 1, nprocy: int = 1, positional=None, optional=None,
           workflow: str = ALL_ACTIVE) -> None:
    for name in ("model", "su", "log", "snap", "wavelet", "jacobian", "taper",
                 "picked_times", "trace_kill", "gravity", "observed"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    for name in FIELDS:
        with (directory / "model" / f"current.{name}").open("wb") as stream:
            array("f", model[name]).tofile(stream)
    (directory / "source.dat").write_text(
        f"1\n{cfg.source[0]} 0.0 {cfg.source[1]} 0.0 {cfg.fc} 1.0 0.0 1\n", encoding="ascii")
    (directory / "receiver.dat").write_text("".join(f"{x} {y}\n" for x, y in cfg.receivers),
                                            encoding="ascii")
    base = HomogeneousPSVConfig(
        nx=cfg.nx, ny=cfg.ny, dh_m=cfg.dh, time_s=cfg.time, dt_s=cfg.dt, vp_m_s=1900.0,
        vs_m_s=1050.0, density_kg_m3=1950.0, source_x_m=cfg.source[0],
        source_y_m=cfg.source[1], source_frequency_hz=cfg.fc, source_type=1,
        receivers_m=cfg.receivers, fd_order=cfg.order, absorbing_width_gridpoints=8,
        damping_velocity_m_s=1900.0, pml_frequency_hz=cfg.fc, free_surface=cfg.free_surface)
    records = _parameter_lines(base, nprocx, nprocy)
    overrides = {
        "MODE": str(mode), "MFILE": "model/current", "FL": "10.0",
        "SEIS_FORMAT": "1", "SEIS_FILE_VX": "su/synthetic_x.su",
        "SEIS_FILE_VY": "su/synthetic_y.su", "ITERMAX": "1",
        "JACOBIAN": "jacobian/gradient", "DATA_DIR": "observed",
        "INVMAT1": "1", "GRAD_FORM": "2", "QUELLTYPB": "1",
        "GRAD_METHOD": "1", "NLBFGS": "1", "DTINV": "1",
        "INV_MOD_OUT": "0", "MODEL_FILTER": "0", "GRAD_FILTER": "0",
    }
    overrides.update(positional or {})
    for key, value in overrides.items():
        matches = [i for i, r in enumerate(records) if r.split("=", 1)[0].strip() == key]
        assert len(matches) == 1, key
        records[matches[0]] = f"{key} ={value}"
    records[24] = " L =1"   # read_par drops the first character of a line
    text = "# PSV-P-5 fluid-contact gradient\n" + "".join(
        f"# positional parameter {k:03d}\n{r}\n" for k, r in enumerate(records, start=1))
    text += records_text(116, FREE_SURF_EXACT=int(cfg.free_surface), **dict(optional or {}))
    text += "".join(f"# record {n} (other package, placeholder)\nRESERVED_{n} =0\n"
                    for n in range(175, 184))
    text += "# record 184\nFLUID_CONTACT =1\n"
    (directory / "denise.inp").write_text(text, encoding="ascii")
    (directory / "workflow.inp").write_text(WORKFLOW_HEADER + workflow, encoding="ascii")
    if observed is not None:
        for c in ("x", "y"):
            (directory / f"observed_{c}.su.shot1").write_bytes(
                (observed / "su" / f"synthetic_{c}.su.shot1").read_bytes())


def _forward(directory: Path, cfg: Config, repository_root, denise_binary, mpiexec):
    result = run_denise(repository_root=repository_root, case_directory=directory,
                        denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                        configuration={"package": "PSV-P-5", "mode": 0}, timeout_seconds=120.0)
    assert result.returncode == 0, result_summary(result)
    n = len(cfg.receivers)
    return {c: read_su_float_samples(directory / "su" / f"synthetic_{c}.su.shot1", n, cfg.nt)
            for c in ("x", "y")}


def _objective(synthetic, observed, cfg: Config) -> float:
    total = []
    for c in ("x", "y"):
        for trace in range(len(cfg.receivers)):
            for s in range(1, cfg.nt):
                k = trace * cfg.nt + s
                d = synthetic[c][k] - observed[c][k]
                total.append(d * d)
    return 0.5 * math.fsum(total)


@pytest.fixture(scope="module", params=sorted(CASES))
def fd_case(request, tmp_path_factory, repository_root, denise_binary, mpiexec):
    cfg = CASES[request.param]
    root = tmp_path_factory.mktemp(f"psv_p5_gradient_{request.param}")
    model = _reference_model(cfg)
    observed = root / "observed_truth"
    _write(observed, cfg, _target_model(model, cfg), mode=0)
    obs = _forward(observed, cfg, repository_root, denise_binary, mpiexec)
    results = {}
    for name, direction in _directions(cfg).items():
        rows = []
        for eps in EPSILONS:
            obj = {}
            for sign in (-1.0, 1.0):
                d = root / "fd" / name / f"eps_{sign * eps:+.4f}"
                _write(d, cfg, _perturb(model, direction, sign * eps), mode=0)
                obj[sign] = _objective(_forward(d, cfg, repository_root, denise_binary, mpiexec),
                                       obs, cfg)
            rows.append({"epsilon": eps, "derivative": (obj[1.0] - obj[-1.0]) / (2.0 * eps)})
        stable = [rows[-2]["derivative"], rows[-1]["derivative"]]
        spread = abs(stable[1] - stable[0]) / max(abs(stable[0]), abs(stable[1]), 1e-30)
        results[name] = {"rows": rows, "derivative": math.fsum(stable) / 2.0, "spread": spread}
    (root / "fd_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"name": request.param, "cfg": cfg, "root": root, "model": model,
            "observed": observed, "results": results}


def _gradient(case, repository_root, denise_binary, mpiexec, monkeypatch, *, layout, tag,
              dot=False):
    cfg = case["cfg"]
    directory = case["root"] / f"gradient_{tag}"
    _write(directory, cfg, case["model"], mode=1, observed=case["observed"],
           nprocx=layout[0], nprocy=layout[1])
    monkeypatch.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
    if dot:
        monkeypatch.setenv("DENISE_PSV_EXACT_DOT_TEST", "1")
    else:
        monkeypatch.delenv("DENISE_PSV_EXACT_DOT_TEST", raising=False)
    result = run_denise(repository_root=repository_root, case_directory=directory,
                        denise_binary=denise_binary, mpiexec=mpiexec,
                        ranks=layout[0] * layout[1],
                        configuration={"package": "PSV-P-5", "mode": 1}, timeout_seconds=300.0)
    assert result.returncode == 0, result_summary(result)
    return directory


def _raw(directory: Path) -> dict[str, bytes]:
    return {name: (directory / "jacobian" / f"gradient.raw.{name}").read_bytes()
            for name in FIELDS}


def test_fd_reference_is_stable(fd_case):
    for name, entry in fd_case["results"].items():
        assert math.isfinite(entry["derivative"]) and abs(entry["derivative"]) > 1e-14, name
        assert entry["spread"] <= GREEN_RELATIVE_ERROR_MAX, name


def test_contact_gradient_matches_central_differences_1x1_and_2x2(
        fd_case, repository_root, denise_binary, mpiexec, monkeypatch):
    cfg = fd_case["cfg"]
    serial = _raw(_gradient(fd_case, repository_root, denise_binary, mpiexec, monkeypatch,
                            layout=(1, 1), tag="1x1"))
    grads = {}
    for name in FIELDS:
        values = array("f")
        values.frombytes(serial[name])
        grads[name] = values
        assert all(math.isfinite(v) for v in values), name
    for name in ("vs", "qp", "qs"):
        wet = [grads[name][k] for k in range(cfg.nx * cfg.ny) if k % cfg.ny + 1 < SEAFLOOR]
        assert all(v == 0.0 for v in wet), f"{name}: nonzero gradient in the water"
    report = {}
    for dname, direction in _directions(cfg).items():
        ana = math.fsum(g * m * w for field, weights in direction.items()
                        for g, m, w in zip(grads[field], fd_case["model"][field], weights))
        ref = fd_case["results"][dname]["derivative"]
        err = abs(ana - ref) / max(abs(ana), abs(ref), 1e-30)
        report[dname] = {"fd": ref, "analytic": ana, "relative_error": err}
    (fd_case["root"] / "gradient_report.json").write_text(json.dumps(report, indent=2),
                                                          encoding="utf-8")
    print(f"PSV-P-5 contact gradient {fd_case['name']}:", json.dumps(report, sort_keys=True))
    for dname, row in report.items():
        assert row["analytic"] * row["fd"] > 0.0, f"{dname}: wrong sign"
        assert row["relative_error"] <= GREEN_RELATIVE_ERROR_MAX, dname
    distributed = _raw(_gradient(fd_case, repository_root, denise_binary, mpiexec, monkeypatch,
                                 layout=(2, 2), tag="2x2"))
    for name in FIELDS:
        assert distributed[name] == serial[name], f"{name}: 2x2 gradient differs from 1x1"


@pytest.mark.parametrize("layout", [(1, 1), (2, 2)], ids=["1x1", "2x2"])
def test_contact_program_dot_product(fd_case, repository_root, denise_binary, mpiexec,
                                     monkeypatch, layout):
    cfg = fd_case["cfg"]
    directory = _gradient(fd_case, repository_root, denise_binary, mpiexec, monkeypatch,
                          layout=layout, tag=f"dot_{layout[0]}x{layout[1]}", dot=True)
    report = json.loads((directory / "jacobian" / "gradient.dot_test.json").read_text())
    print(f"PSV-P-5 dot test {fd_case['name']} {layout}:", json.dumps(report, sort_keys=True))
    assert report["free_surface"] == int(cfg.free_surface) and report["nt"] == cfg.nt
    assert abs(report["j_dm_dot_r"]) > 0.0
    assert report["relative_difference"] <= DOT_RELATIVE_MAX


FWI_SETTINGS = {
    "plain": dict(positional={"ITERMAX": "2", "INV_MODELFILE": "model/inv"}, optional={},
                  workflow=ALL_ACTIVE),
    "projected": dict(positional={"ITERMAX": "2", "INV_MODELFILE": "model/inv",
                                  "VPLOWERLIM": "1600.0", "VSLOWERLIM": "500.0"},
                      optional={"OPT_STEP_SCALING": 2, "OPT_BOUNDS": 1}, workflow=VP_VS_ONLY),
}


@pytest.mark.parametrize("setting", sorted(FWI_SETTINGS))
def test_fwi_keeps_the_water_fixed(setting, tmp_path, repository_root, denise_binary, mpiexec,
                                   monkeypatch):
    """Two exact FWI iterations with the contact: the five parameters of every
    water cell are unchanged (bit for bit), the solid is updated, all values
    finite.  'projected': P-2 direction with OPT_BOUNDS=1 and a vp lower bound
    above the water velocity, which the fluid cells must not see."""
    cfg = CASES["fd4"]
    model = _reference_model(cfg)
    observed = tmp_path / "observed"
    _write(observed, cfg, _target_model(model, cfg), mode=0)
    _forward(observed, cfg, repository_root, denise_binary, mpiexec)
    run = tmp_path / "fwi"
    _write(run, cfg, model, mode=1, observed=observed, **FWI_SETTINGS[setting])
    for key in ("DENISE_PSV_EXACT_VISCO_GRADIENT", "DENISE_PSV_EXACT_DOT_TEST"):
        monkeypatch.delenv(key, raising=False)
    result = run_denise(repository_root=repository_root, case_directory=run,
                        denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                        configuration={"package": "PSV-P-5", "mode": 1, "fwi": setting},
                        timeout_seconds=300.0)
    assert result.returncode == 0, result_summary(result)
    changed_solid = 0
    for name in FIELDS:
        values = array("f")
        values.frombytes((run / "model" / f"inv_stage_1_it_2.{name}").read_bytes())
        start = array("f", model[name])
        assert len(values) == len(start), name
        assert all(math.isfinite(v) for v in values), name
        for k, (new, old) in enumerate(zip(values, start)):
            if k % cfg.ny + 1 < SEAFLOOR:
                assert new == old, f"{name}: water cell {k} changed"
            elif new != old:
                changed_solid += 1
    assert changed_solid > 0
