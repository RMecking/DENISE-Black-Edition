"""Model written at the end of a stage in the exact visco-SH FWI.

After every stage the model of the last iteration in MISFIT_LOG_FILE has to be
on disk, whether the stage ends by stagnation (PRO) or with ITERMAX, and for
both values of INV_MOD_OUT.  Before, it was missing for PRO with INV_MOD_OUT 1
(only the last iteration) and for ITERMAX with INV_MOD_OUT 0 (no model at all).
The run that ended correctly before, ITERMAX with INV_MOD_OUT 1, is the reference.
"""

from __future__ import annotations

import re

import pytest

from tests.test_sh_lbfgs_01 import (  # noqa: F401  (driver_case is a fixture)
    SCALED_EPS, _run_denise, _workflow_row, _write_parameter, _write_workflow, driver_case,
)
from tests.test_sh_mask_01 import _patch

pytestmark = pytest.mark.integration

LAST = 3                                  # iterations of every stage in all runs
SUFFIXES = ("vs", "rho", "qs")
LINE = re.compile(r"^Model at the stage end: stage (\d+) iteration (\d+) file (\S+)$", re.M)
ENDS = {"pro": (10.0, 5), "itermax": (0.0, LAST)}


def _fwi(case: dict, name: str, pro: float, itermax: int, out: int):
    parameter, workflow = case["root"] / f"{name}.inp", case["root"] / f"wf_{name}.inp"
    _write_parameter(parameter, records=133, mode=1, model_prefix="model/start", grad_method=0, inv_mod_out=out,
                     inv_model_file=f"model/{name}", itermax=itermax, eps_scale=SCALED_EPS, scaling=1)
    _patch(parameter, {"MISFIT_LOG_FILE": f"log/misfit_{name}", "MIN_ITER": 1})
    _write_workflow(workflow, [_workflow_row(pro=pro)] * 2)
    run = _run_denise(case["binary"], case["mpiexec"], case["root"], parameter, workflow)
    assert run.returncode == 0, run.stdout[-3000:]
    log = case["root"] / f"log/misfit_{name}"
    return run.stdout, [line.split() for line in log.read_text().splitlines()] if log.exists() else []


@pytest.fixture(scope="module")
def runs(driver_case: dict) -> dict:
    return {(end, out): _fwi(driver_case, f"{end}_{out}", *ENDS[end], out) for end in ENDS for out in (0, 1)}


@pytest.mark.parametrize("out", [0, 1])
@pytest.mark.parametrize("end", ENDS)
def test_last_model_of_every_stage_is_written(driver_case: dict, runs: dict, end: str, out: int) -> None:
    stdout, rows = runs[end, out]
    assert [row[-1] for row in rows] == ["1"] * LAST + ["2"] * LAST
    assert stdout.count("Reached the abort criterion of pro") == (2 if end == "pro" else 0)
    model = driver_case["root"] / "model"
    name = f"{end}_{out}"
    for stage in (1, 2):
        last = f"{name}_stage_{stage}" + (f"_it_{LAST}" if out else "")
        for suffix in SUFFIXES:
            want = (model / f"itermax_1_stage_{stage}_it_{LAST}.{suffix}").read_bytes()
            assert (model / f"{last}.{suffix}").read_bytes() == want
        assert want != b"" and (model / f"{last}.vs").read_bytes() != (model / f"itermax_1_stage_{stage}_it_{LAST - 1}.vs").read_bytes()
    expected = {f"{name}_stage_{s}" + (f"_it_{k}" if out else "") + f".{x}"
                for s in (1, 2) for k in (range(1, LAST + 1) if out else [0]) for x in SUFFIXES}
    assert {path.name for path in model.glob(f"{name}_stage_*") if path.suffix[1:] in SUFFIXES} == expected


@pytest.mark.parametrize("out", [0, 1])
@pytest.mark.parametrize("end", ENDS)
def test_output_names_the_model_of_the_stage_end(runs: dict, end: str, out: int) -> None:
    """tools/denise_compare reads this line."""
    name = f"{end}_{out}"
    assert LINE.findall(runs[end, out][0]) == [(str(s), str(LAST), f"model/{name}_stage_{s}" + (f"_it_{LAST}" if out else "")) for s in (1, 2)]


def test_objective_does_not_depend_on_the_output(runs: dict) -> None:
    rows = [run[1] for run in runs.values()]
    assert all(row == rows[0] for row in rows)


@pytest.mark.parametrize("out", [0, 1])
def test_objective_only_run_writes_no_model(driver_case: dict, out: int) -> None:
    stdout, rows = _fwi(driver_case, f"only_{out}", 0.0, 0, out)
    assert rows == [] and not LINE.findall(stdout)
    assert not list((driver_case["root"] / "model").glob(f"only_{out}_stage_*.vs"))
