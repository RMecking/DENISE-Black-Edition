"""PSV-P-2b: switches that other paths must reject (docs/psv_p2b.md 1).

- The exact visco-SH FWI accepts record 136 OPT_BOUNDS = 1 only under the
  conditions of docs/sh_schranken_01_contract.md 2; this deck has
  OPT_STEP_SCALING 0 and is still rejected.
- The legacy per-shot source taper (record 74 outside the exact visco-PSV
  path) rejects SRTSHAPE = 3 with a message that names where sin^2 exists.
"""
from __future__ import annotations
from pathlib import Path
import pytest

from tests.test_sh_opt_scale_01 import (
    _assert_configuration_abort, _fwi_parameter, _prepare_driver_case, _run_denise,
    _write_workflow,
)
from tests.cases.psv_fwi_gradient import (
    PSVFWIGradientConfig, baseline_model, generate_case, target_model,
)
from tests.physics.test_psv_invmat2_rejected import _set_record
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

SH_MESSAGE = ("Exact viscoelastic SH FWI: OPT_BOUNDS = 1 requires OPT_STEP_SCALING 1 or 2 "
              "(update mask).")
TAPER_MESSAGE = ("SWS_TAPER_CIRCULAR_PER_SHOT: SRTSHAPE must be 1 or 2 on the legacy per-shot "
                 "taper; SRTSHAPE = 3 (sin^2) exists only on the exact visco-PSV FWI path "
                 "(record 74) and the exact visco-SH FWI path (record 73).")
# records 128..136 after the SH writer's record 127, at their defaults
TRAILING_RECORDS = (("OPT_PRECOND", 0), ("OPT_PRECOND_EPS", 0.005), ("OPT_ALPHA_ADAPT", 0),
                    ("OPT_ALPHA_ADAPT_FACTOR", 2.0), ("OPT_LBFGS", 0), ("OPT_LBFGS_M", 5),
                    ("STF_LENGTH", -1.0), ("SH_EXACT_SEGMENTS", 0))


def sh_parameter(case, name, output, bounds, nprocx=1):
    parameter = _fwi_parameter(case, name, records=127, output=output, nprocx=nprocx)
    text = parameter.read_text(encoding="ascii")
    text += "".join(f"({n}) = {v}\n" for n, v in TRAILING_RECORDS)
    text += f"(OPT_BOUNDS) = {bounds}\n"
    parameter.write_text(text, encoding="ascii", newline="\n")
    return parameter


@pytest.mark.parametrize("nprocx", [1, 2])
def test_exact_sh_rejects_opt_bounds(tmp_path: Path, denise_binary: Path, mpiexec: str,
                                     nprocx: int) -> None:
    case = _prepare_driver_case(tmp_path, denise_binary, mpiexec)
    _write_workflow(case["workflow"])
    output = "model/must_not_be_accepted"
    parameter = sh_parameter(case, "bounds_1", output, 1, nprocx=nprocx)
    run = _run_denise(denise_binary, mpiexec, case["root"], parameter, case["workflow"],
                      ranks=nprocx)
    assert SH_MESSAGE in run.stdout, run.stdout[-3000:]
    _assert_configuration_abort(run, case, output)
    assert "TDFWI ITERATION" not in run.stdout


def test_exact_sh_accepts_opt_bounds_zero(tmp_path: Path, denise_binary: Path,
                                          mpiexec: str) -> None:
    """Control: the same file with OPT_BOUNDS = 0 runs; the records parse."""
    case = _prepare_driver_case(tmp_path, denise_binary, mpiexec)
    _write_workflow(case["workflow"])
    parameter = sh_parameter(case, "bounds_0", "model/accepted", 0)
    run = _run_denise(denise_binary, mpiexec, case["root"], parameter, case["workflow"])
    assert run.returncode == 0, run.stdout[-3000:]
    assert SH_MESSAGE not in run.stdout
    assert "TDFWI ITERATION" in run.stdout


@pytest.fixture(scope="module")
def legacy_observed(tmp_path_factory, repository_root, denise_binary, mpiexec):
    config = PSVFWIGradientConfig()
    directory = tmp_path_factory.mktemp("legacy_taper") / "observed"
    generate_case(directory, model=target_model(config, ("vp",)), config=config, mode=0)
    result = run_denise(repository_root=repository_root, case_directory=directory,
                        denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                        configuration=config.as_metadata() | {"role": "observed"},
                        timeout_seconds=90.0)
    assert result.returncode == 0, result_summary(result)
    return config, directory


@pytest.mark.parametrize("shape, rejected", [(3, True), (1, False)])
def test_legacy_per_shot_taper_shape(tmp_path, repository_root, denise_binary, mpiexec,
                                     legacy_observed, shape, rejected):
    config, observed = legacy_observed
    directory = tmp_path / f"fwi_shape_{shape}"
    generate_case(directory, model=baseline_model(config), config=config, mode=1,
                  grad_form=2, data_components=1,
                  observed_x=observed / "su/synthetic_x.su.shot1",
                  observed_y=observed / "su/synthetic_y.su.shot1")
    _set_record(directory, "SWS_TAPER_CIRCULAR_PER_SHOT", "1")
    _set_record(directory, "SRTSHAPE", str(shape))
    result = run_denise(repository_root=repository_root, case_directory=directory,
                        denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                        configuration=config.as_metadata() | {"role": f"shape_{shape}"},
                        timeout_seconds=120.0)
    output = result.stdout_path.read_text(encoding="utf-8", errors="replace")
    output += result.stderr_path.read_text(encoding="utf-8", errors="replace")
    if rejected:
        assert result.returncode != 0
        assert TAPER_MESSAGE in output, result_summary(result)
    else:
        assert TAPER_MESSAGE not in output
        assert result.returncode == 0, result_summary(result)
