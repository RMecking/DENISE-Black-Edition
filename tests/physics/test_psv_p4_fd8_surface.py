"""PSV-P-4 stage 2b: FD_ORDER=8 with the exact free surface (record 170),
CPU (docs/psv_p4_fd8.md, option (c): full FD8 surface).

The PSV-P-3 free-surface checks are repeated unchanged with FD_ORDER=8:
same grid, model, target, directions, source/receiver rows (rows 1-2, i.e.
inside the four FD8 ghost rows) and the same thresholds, fixed before the
first FD8 surface run:

1. program dot test on 1x1 and 2x2 ranks: relative difference <= 1e-4
   (segmented replay, direction weighted toward rows 1-4);
2. central differences of the production objective for the surface
   directions (Vp, Vs, rho, Qp, Qs, joint) and an interior joint direction:
   <= 2 % relative and the same sign; the 2x2 gradient is byte-identical to
   1x1.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.physics.test_psv_p4_fd8_exact import _set
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

DOT_RELATIVE_MAX = 1.0e-4          # PSV-P-3 dot test
GREEN_RELATIVE_ERROR_MAX = 0.02    # frozen M7c / PSV-P-3
EPSILONS = (0.02, 0.01, 0.005)
CONFIG = g.Config()


def _write(directory: Path, model, *, mode: int, observed: Path | None = None,
           nprocx: int = 1, nprocy: int = 1) -> None:
    g._write_case(directory, CONFIG, model, mode=mode, observed=observed,
                  nprocx=nprocx, nprocy=nprocy)
    _set(directory, FD_ORDER=8)


def _run(directory: Path, repository_root, denise_binary, mpiexec, *, ranks=1, timeout=300.0):
    return run_denise(repository_root=repository_root, case_directory=directory,
                      denise_binary=denise_binary, mpiexec=mpiexec, ranks=ranks,
                      configuration={"package": "PSV-P-4", "stage": "2b"},
                      timeout_seconds=timeout)


def _forward(directory, repository_root, denise_binary, mpiexec):
    result = _run(directory, repository_root, denise_binary, mpiexec)
    assert result.returncode == 0, result_summary(result)
    n = len(CONFIG.receivers_m)
    return {c: g.read_su_float_samples(directory / "su" / f"synthetic_{c}.su.shot1", n,
                                       CONFIG.samples_per_trace) for c in ("x", "y")}


@pytest.fixture(scope="module")
def surface_case(tmp_path_factory, repository_root, denise_binary, mpiexec):
    root = tmp_path_factory.mktemp("psv_p4_fd8_surface")
    model = g._reference_model(CONFIG)
    observed = root / "observed_truth"
    _write(observed, g._target_model(model, CONFIG), mode=0)
    data = _forward(observed, repository_root, denise_binary, mpiexec)
    return {"root": root, "config": CONFIG, "model": model, "observed": observed, "data": data}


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


@pytest.mark.parametrize("layout", [(1, 1), (2, 2)], ids=["1x1", "2x2"])
def test_fd8_surface_program_dot_product(surface_case, repository_root, denise_binary, mpiexec,
                                         monkeypatch, layout):
    directory = _gradient(surface_case, repository_root, denise_binary, mpiexec, monkeypatch,
                          tag=f"dot_{layout[0]}x{layout[1]}", nprocx=layout[0], nprocy=layout[1],
                          env={"DENISE_PSV_EXACT_DOT_TEST": "1"})
    report = json.loads((directory / "jacobian" / "gradient.dot_test.json").read_text())
    print("PSV-P-4 FD8 surface dot test", layout, json.dumps(report, sort_keys=True))
    assert report["free_surface"] == 1 and report["nt"] == CONFIG.samples_per_trace
    assert report["segments"] > 1
    assert abs(report["j_dm_dot_r"]) > 0.0
    assert report["relative_difference"] <= DOT_RELATIVE_MAX


def test_fd8_surface_gradient_matches_central_differences_1x1_and_2x2(
        surface_case, repository_root, denise_binary, mpiexec, monkeypatch):
    root, model = surface_case["root"], surface_case["model"]
    fd = {}
    for name, direction in g._directions(CONFIG).items():
        rows = []
        for eps in EPSILONS:
            obj = {}
            for sign in (-1.0, 1.0):
                d = root / "fd" / name / f"eps_{sign * eps:+.4f}"
                _write(d, g._perturb(model, direction, sign * eps), mode=0)
                obj[sign] = g._objective(_forward(d, repository_root, denise_binary, mpiexec),
                                         surface_case["data"], CONFIG)
            rows.append((obj[1.0] - obj[-1.0]) / (2.0 * eps))
        spread = abs(rows[-1] - rows[-2]) / max(abs(rows[-1]), abs(rows[-2]), 1e-30)
        assert spread <= GREEN_RELATIVE_ERROR_MAX, (name, rows)
        fd[name] = math.fsum(rows[-2:]) / 2.0
    serial = _raw(_gradient(surface_case, repository_root, denise_binary, mpiexec, monkeypatch,
                            tag="1x1"))
    products = g._products(surface_case, serial)
    report = {}
    for name in fd:
        ana = products[name]
        err = abs(ana - fd[name]) / max(abs(ana), abs(fd[name]), 1e-30)
        report[name] = {"fd": fd[name], "analytic": ana, "relative_error": err}
    (root / "gradient_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PSV-P-4 FD8 surface gradient:", json.dumps(report, sort_keys=True))
    for name, row in report.items():
        assert row["analytic"] * row["fd"] > 0.0, f"{name}: wrong sign"
        assert row["relative_error"] <= GREEN_RELATIVE_ERROR_MAX, name
    distributed = _raw(_gradient(surface_case, repository_root, denise_binary, mpiexec,
                                 monkeypatch, tag="2x2", nprocx=2, nprocy=2))
    for name in g.PHYSICAL_FIELDS:
        assert distributed[name] == serial[name], f"{name}: 2x2 gradient differs from 1x1"
