"""Settings that the exact visco-PSV FWI without topography refuses.

One unfiltered shot with QUELLTYPB 2 or 3 ended in a segmentation fault, because
the reverse run reads both components and only one was allocated.  SPATFILTER had
no effect on this path, without a message.  Both exist only with PSV_TOPO_C1.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.physics import test_visco_psv_physical_gradient_oracle as oracle
from tests.physics.test_m8e2c5_cuda_active_fwi import _set_parameters, _set_workflow
from tests.utilities.psv_topo_c1_case import run

pytestmark = pytest.mark.integration

COMPONENT = "requires QUELLTYPB=1 (both components)"
SMOOTHING = "SPATFILTER must be 0"
REFUSED = {"vy_only": (dict(QUELLTYPB=2), [{}], COMPONENT), "vx_only": (dict(QUELLTYPB=3), [{}], COMPONENT),
           "pressure": (dict(QUELLTYPB=4), [{}], COMPONENT),
           "smoothing_3": ({}, [dict(SPATFILTER=3)], SMOOTHING), "smoothing_4": ({}, [dict(SPATFILTER=4)], SMOOTHING),
           "smoothing_later": ({}, [{}, dict(SPATFILTER=1)], SMOOTHING)}


@pytest.fixture(scope="module")
def observed(tmp_path_factory: pytest.TempPathFactory, denise_binary: Path, mpiexec: str):
    config = oracle.ViscoPSVOracleConfig()
    model = oracle._reference_model(config)
    root = tmp_path_factory.mktemp("flat") / "truth"
    oracle._write_case(root, config=config, model=oracle._target_model(model, config), mode=0)
    done = run(denise_binary, mpiexec, root, timeout=60)
    assert done.returncode == 0, done.stdout[-3000:]
    return config, model, root


def _case(root: Path, observed, parameters: dict, stages: list[dict]) -> None:
    config, model, truth = observed
    oracle._write_case(root, config=config, model=model, mode=1, observed=truth)
    _set_parameters(root, **parameters)
    path = root / "workflow.inp"
    plain, rows = path.read_text(encoding="ascii"), []
    for stage in stages:
        path.write_text(plain, encoding="ascii")
        _set_workflow(root, **stage)
        head, row = path.read_text(encoding="ascii").splitlines()
        rows.append(row)
    path.write_text("\n".join([head, *rows]) + "\n", encoding="ascii")


@pytest.mark.parametrize("name", REFUSED)
def test_refused_before_the_first_iteration(denise_binary: Path, mpiexec: str, tmp_path: Path, observed, name: str) -> None:
    parameters, stages, message = REFUSED[name]
    _case(tmp_path / "fwi", observed, parameters, stages)
    done = run(denise_binary, mpiexec, tmp_path / "fwi", timeout=60)
    assert done.returncode != 0 and message in done.stdout, done.stdout[-3000:]
    assert "Segmentation fault" not in done.stdout and "TDFWI ITERATION" not in done.stdout
    assert not list((tmp_path / "fwi").rglob("*_stage_1*"))


def test_both_components_without_smoothing_still_run(denise_binary: Path, mpiexec: str, tmp_path: Path, observed) -> None:
    _case(tmp_path / "fwi", observed, dict(QUELLTYPB=1), [dict(SPATFILTER=0)])
    done = run(denise_binary, mpiexec, tmp_path / "fwi", timeout=60)
    assert done.returncode == 0 and "TDFWI ITERATION" in done.stdout, done.stdout[-3000:]
    assert list((tmp_path / "fwi").rglob("*_stage_1_it_1.vs"))
