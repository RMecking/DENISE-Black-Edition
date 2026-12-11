"""SH-PRECOND-TOPO-01 (docs/sh_precond_topo_01_contract.md, section 2) as
changed by PSV-OPT-WERKZEUGE-01 (docs/psv_opt_werkzeuge_01.md, Owner
acceptance 2026-12-11): records 139-140 (receiver taper) exist only on the
exact visco-SH FWI path and the exact visco-PSV FWI rejects them if not 0;
records 138 and 141-145 are qualified on PSV (W2, W1), and the parameters
141 and 143-145 of the depth weight are rejected while its switch 142 is
off.  All records at 0 are accepted.  The new uses are tested in
tests/physics/test_psv_opt_werkzeuge_01.py.
"""
from __future__ import annotations


import pytest

from tests.physics.test_psv_p2_search_direction import (  # noqa: F401  (fixtures)
    PRECONDITIONED, experiment, make_case,
)
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

MESSAGE = ("Exact visco PSV FWI: records 139-140 (SWS_TAPER_GRAD_RECEIVERS, RECTAPER_RADIUS) "
           "must be 0")
MESSAGE_TOPO_OFF = ("Exact visco PSV FWI: records 141 and 143-145 (RECTAPER_FLOOR, TOPOTAPER_LENGTH, "
                    "TOPOTAPER_EXP, TOPOTAPER_CLIP) must be 0 unless SWS_TAPER_GRAD_TOPO = 1")
RECORDS = (("OPT_PRECOND_REC_TERM", 0), ("SWS_TAPER_GRAD_RECEIVERS", 0),
           ("RECTAPER_RADIUS", 0.0), ("RECTAPER_FLOOR", 0.0), ("SWS_TAPER_GRAD_TOPO", 0),
           ("TOPOTAPER_LENGTH", 0.0), ("TOPOTAPER_EXP", 0.0), ("TOPOTAPER_CLIP", 0.0))


def _run(e, name: str, updates: dict):
    case = make_case(e, name, records=dict(PRECONDITIONED))
    path = case / "denise.inp"
    text = "# positional parameter 137\nOPT_LS_FAIL_NEXT_STAGE =0\n"
    text += "".join(f"# positional parameter {number}\n{key} ={updates.get(key, value)}\n"
                    for number, (key, value) in enumerate(RECORDS, start=138))
    path.write_text(path.read_text(encoding="ascii") + text, encoding="ascii")
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", "cpu")
        env.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
        env.setenv("DENISE_PSV_EXACT_SEGMENTS", "4")
        env.delenv("DENISE_PSV_EXACT_DISTRIBUTED_GRADIENT_ONLY", raising=False)
        run = run_denise(repository_root=e["repository_root"], case_directory=case,
                         denise_binary=e["denise_binary"], mpiexec=e["mpiexec"], ranks=1,
                         configuration={"gate": "SH-PRECOND-TOPO-01", "case": name},
                         timeout_seconds=600.0)
    return run, run.stdout_path.read_text(errors="replace") + \
        run.stderr_path.read_text(errors="replace")


@pytest.mark.parametrize("key,value", [("SWS_TAPER_GRAD_RECEIVERS", 1),
                                       ("RECTAPER_RADIUS", 5.0)])
def test_exact_psv_rejects_records_139_and_140(experiment, key: str, value) -> None:
    run, text = _run(experiment, f"topo_guard_{key.lower()}", {key: value})
    assert run.returncode != 0, result_summary(run)
    assert MESSAGE in text, result_summary(run)
    assert "TDFWI ITERATION" not in text


@pytest.mark.parametrize("key,value", [("RECTAPER_FLOOR", 0.2), ("TOPOTAPER_LENGTH", 5.0),
                                       ("TOPOTAPER_EXP", 2.0), ("TOPOTAPER_CLIP", 50.0)])
def test_exact_psv_rejects_depth_weight_parameters_without_switch(experiment, key: str,
                                                                  value) -> None:
    run, text = _run(experiment, f"topo_guard_off_{key.lower()}", {key: value})
    assert run.returncode != 0, result_summary(run)
    assert MESSAGE_TOPO_OFF in text, result_summary(run)
    assert "TDFWI ITERATION" not in text


def test_exact_psv_accepts_records_138_to_145_at_zero(experiment) -> None:
    run, text = _run(experiment, "topo_guard_zero", {})
    assert run.returncode == 0, result_summary(run)
    assert MESSAGE not in text and MESSAGE_TOPO_OFF not in text
