"""PSV-P-4 stage 2a: FD_ORDER=8 (Holberg 0.1 %) in the exact visco-PSV path,
CPU, without free surface (docs/psv_p4_fd8.md).

Evidence, with thresholds taken over unchanged from the frozen M7c / PSV-P-3
checks before the first FD8 run:

1. replay: the gradient with segmented checkpoint replay is byte-identical to
   the full-storage gradient.  The unrecorded checkpoint pass runs the FD8
   bulk fast path of update_s, the recording replay the case-8 loop, so this
   also shows that both give the same bits;
2. program dot test on 1x1 and 2x2 ranks: relative difference <= 1e-4;
3. central differences of the production objective for Vp, Vs, rho, Qp, Qs
   and a joint direction: <= 2 % relative and the same sign; the 2x2
   gradient is byte-identical to 1x1;
4. CFL: a DT between the FD8 and the FD4 stability limits is rejected with
   FD_ORDER=8 and accepted with FD_ORDER=4.
"""

from __future__ import annotations

import json
import math
import re
from array import array
from pathlib import Path

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

DOT_RELATIVE_MAX = 1.0e-4          # PSV-P-3 dot test
GREEN_RELATIVE_ERROR_MAX = 0.02    # frozen M7c
EPSILONS = (0.02, 0.01, 0.005)
# Holberg 0.1 % (MAX_RELATIVE_ERROR=1): gamma = sum |hc_k|
GAMMA_FD4 = 1.1382 + 0.046414
GAMMA_FD8 = 1.2257 + 0.099537 + 0.018063 + 0.0026274

CONFIG = g.Config(
    nx=48, ny=48, source_y_m=200.0,
    receivers_m=((260.0, 120.0), (300.0, 160.0), (340.0, 120.0), (380.0, 160.0)),
)


def _pattern(phase: float, cx: float) -> list[float]:
    return g._grid_pattern(CONFIG, phase=phase, cx=cx, rows="interior")


def _target(model):
    frac = {"vp": 0.025, "vs": 0.03, "rho": 0.02, "qp": 0.10, "qs": 0.12}
    out = {}
    for name, ph in (("vp", 0.3), ("vs", 1.5), ("rho", 2.4), ("qp", 3.2), ("qs", 4.4)):
        w = _pattern(ph, 0.6)
        out[name] = [v * (1.0 + frac[name] * x) for v, x in zip(model[name], w)]
    return out


def _directions():
    deep = {name: _pattern(ph, 0.5)
            for name, ph in (("vp", 0.7), ("vs", 1.8), ("rho", 2.7), ("qp", 3.5), ("qs", 4.6))}
    out = {f"interior_{name}": {name: deep[name]} for name in g.PHYSICAL_FIELDS}
    out["interior_joint"] = deep
    return out


def _set(directory: Path, **values) -> None:
    path = directory / "denise.inp"
    text = path.read_text(encoding="ascii")
    for key, value in values.items():
        text, n = re.subn(rf"^{key} =.*$", f"{key} ={value}", text, flags=re.M)
        assert n == 1, key
    path.write_text(text, encoding="ascii")


def _write(directory: Path, model, *, mode: int, observed: Path | None = None,
           nprocx: int = 1, nprocy: int = 1, fd_order: int = 8) -> None:
    g._write_case(directory, CONFIG, model, mode=mode, observed=observed,
                  nprocx=nprocx, nprocy=nprocy, exact_surface=False)
    _set(directory, FD_ORDER=fd_order, FREE_SURF=0)


def _run(directory: Path, repository_root, denise_binary, mpiexec, *, ranks=1, timeout=300.0):
    return run_denise(repository_root=repository_root, case_directory=directory,
                      denise_binary=denise_binary, mpiexec=mpiexec, ranks=ranks,
                      configuration={"package": "PSV-P-4", "stage": "2a"},
                      timeout_seconds=timeout)


def _forward(directory, repository_root, denise_binary, mpiexec):
    result = _run(directory, repository_root, denise_binary, mpiexec)
    assert result.returncode == 0, result_summary(result)
    n = len(CONFIG.receivers_m)
    return {c: g.read_su_float_samples(directory / "su" / f"synthetic_{c}.su.shot1", n,
                                       CONFIG.samples_per_trace) for c in ("x", "y")}


@pytest.fixture(scope="module")
def fd8_case(tmp_path_factory, repository_root, denise_binary, mpiexec):
    root = tmp_path_factory.mktemp("psv_p4_fd8_exact")
    model = g._reference_model(CONFIG)
    observed = root / "observed_truth"
    _write(observed, _target(model), mode=0)
    data = _forward(observed, repository_root, denise_binary, mpiexec)
    return {"root": root, "model": model, "observed": observed, "data": data}


def _gradient(case, repository_root, denise_binary, mpiexec, monkeypatch, *, tag,
              nprocx=1, nprocy=1, env=None):
    directory = case["root"] / f"gradient_{tag}"
    _write(directory, case["model"], mode=1, observed=case["observed"],
           nprocx=nprocx, nprocy=nprocy)
    monkeypatch.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
    for key in ("DENISE_PSV_EXACT_SEGMENTS", "DENISE_PSV_EXACT_FULL_STORAGE_REFERENCE",
                "DENISE_PSV_EXACT_DOT_TEST"):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    result = _run(directory, repository_root, denise_binary, mpiexec, ranks=nprocx * nprocy)
    assert result.returncode == 0, result_summary(result)
    return directory


def _raw(directory: Path) -> dict[str, bytes]:
    return {name: (directory / "jacobian" / f"gradient.raw.{name}").read_bytes()
            for name in g.PHYSICAL_FIELDS}


def test_fd8_segmented_replay_equals_full_storage(fd8_case, repository_root, denise_binary,
                                                  mpiexec, monkeypatch):
    full = _gradient(fd8_case, repository_root, denise_binary, mpiexec, monkeypatch, tag="full",
                     env={"DENISE_PSV_EXACT_FULL_STORAGE_REFERENCE": "1"})
    segmented = _gradient(fd8_case, repository_root, denise_binary, mpiexec, monkeypatch,
                          tag="segmented", env={"DENISE_PSV_EXACT_SEGMENTS": "8"})
    a, b = _raw(full), _raw(segmented)
    for name in g.PHYSICAL_FIELDS:
        assert any(array("f", a[name])), name
        assert a[name] == b[name], f"{name}: segmented replay differs from full storage"


@pytest.mark.parametrize("layout", [(1, 1), (2, 2)], ids=["1x1", "2x2"])
def test_fd8_program_dot_product(fd8_case, repository_root, denise_binary, mpiexec,
                                 monkeypatch, layout):
    directory = _gradient(fd8_case, repository_root, denise_binary, mpiexec, monkeypatch,
                          tag=f"dot_{layout[0]}x{layout[1]}", nprocx=layout[0], nprocy=layout[1],
                          env={"DENISE_PSV_EXACT_DOT_TEST": "1", "DENISE_PSV_EXACT_SEGMENTS": "8"})
    report = json.loads((directory / "jacobian" / "gradient.dot_test.json").read_text())
    print("PSV-P-4 FD8 dot test", layout, json.dumps(report, sort_keys=True))
    assert report["free_surface"] == 0 and report["nt"] == CONFIG.samples_per_trace
    assert abs(report["j_dm_dot_r"]) > 0.0
    assert report["relative_difference"] <= DOT_RELATIVE_MAX


def _objective(synthetic, observed) -> float:
    n = len(CONFIG.receivers_m)
    total = []
    for c in ("x", "y"):
        for trace in range(n):
            for s in range(1, CONFIG.samples_per_trace):
                k = trace * CONFIG.samples_per_trace + s
                d = synthetic[c][k] - observed[c][k]
                total.append(d * d)
    return 0.5 * math.fsum(total)


def test_fd8_gradient_matches_central_differences_1x1_and_2x2(
        fd8_case, repository_root, denise_binary, mpiexec, monkeypatch):
    root, model = fd8_case["root"], fd8_case["model"]
    fd = {}
    for name, direction in _directions().items():
        rows = []
        for eps in EPSILONS:
            obj = {}
            for sign in (-1.0, 1.0):
                d = root / "fd" / name / f"eps_{sign * eps:+.4f}"
                _write(d, g._perturb(model, direction, sign * eps), mode=0)
                obj[sign] = _objective(_forward(d, repository_root, denise_binary, mpiexec),
                                       fd8_case["data"])
            rows.append((obj[1.0] - obj[-1.0]) / (2.0 * eps))
        spread = abs(rows[-1] - rows[-2]) / max(abs(rows[-1]), abs(rows[-2]), 1e-30)
        assert spread <= GREEN_RELATIVE_ERROR_MAX, (name, rows)
        fd[name] = math.fsum(rows[-2:]) / 2.0
    serial = _raw(_gradient(fd8_case, repository_root, denise_binary, mpiexec, monkeypatch,
                            tag="1x1"))
    grads = {name: array("f", serial[name]) for name in g.PHYSICAL_FIELDS}
    report = {}
    for name, direction in _directions().items():
        ana = math.fsum(gv * m * w for field, weights in direction.items()
                        for gv, m, w in zip(grads[field], model[field], weights))
        err = abs(ana - fd[name]) / max(abs(ana), abs(fd[name]), 1e-30)
        report[name] = {"fd": fd[name], "analytic": ana, "relative_error": err}
    (root / "gradient_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PSV-P-4 FD8 gradient:", json.dumps(report, sort_keys=True))
    for name, row in report.items():
        assert row["analytic"] * row["fd"] > 0.0, f"{name}: wrong sign"
        assert row["relative_error"] <= GREEN_RELATIVE_ERROR_MAX, name
    distributed = _raw(_gradient(fd8_case, repository_root, denise_binary, mpiexec, monkeypatch,
                                 tag="2x2", nprocx=2, nprocy=2))
    for name in g.PHYSICAL_FIELDS:
        assert distributed[name] == serial[name], f"{name}: 2x2 gradient differs from 1x1"


def _stability_limit(stdout: str) -> float:
    match = re.search(r"stability limit for timestep DT is\s+([0-9.eE+-]+)", stdout)
    assert match, "checkfd did not report the stability limit"
    return float(match.group(1))


def test_fd8_cfl_rejection(tmp_path, repository_root, denise_binary, mpiexec):
    model = g._reference_model(CONFIG)
    probe = tmp_path / "probe"
    _write(probe, model, mode=0, fd_order=4)
    result = _run(probe, repository_root, denise_binary, mpiexec)
    assert result.returncode == 0, result_summary(result)
    limit4 = _stability_limit(Path(result.stdout_path).read_text())
    limit8 = limit4 * GAMMA_FD4 / GAMMA_FD8
    dt = math.sqrt(limit4 * limit8)            # between the two limits
    outcome = {}
    for order in (4, 8):
        d = tmp_path / f"fd{order}"
        _write(d, model, mode=0, fd_order=order)
        _set(d, DT=f"{dt:.9g}", TIME=f"{40 * dt:.9g}")
        r = _run(d, repository_root, denise_binary, mpiexec)
        outcome[order] = (r.returncode, Path(r.stdout_path).read_text())
    assert outcome[4][0] == 0, outcome[4][1][-2000:]
    assert outcome[8][0] != 0
    assert "unstable" in outcome[8][1]
    assert _stability_limit(outcome[8][1]) == pytest.approx(limit8, rel=1e-4)
