"""PSV-PRO-01: stage end by stagnation (PRO) in the exact visco-PSV FWI
(docs/psv_p2c.md 3a, Owner decisions E1-E4 of 2026-12-16).

The expected stage end is predicted from the objective J(k) of a run with
the rule off (PRO = 0), read from its misfit.log (column 5, the objective
over all shots at the start of iteration k); the rule is written down here
and shares no code with the implementation.  Before the rule acts the run
is bitwise that of the run with PRO = 0.  After the end, stage 2 must equal
a one-stage run that starts from the written model, which shows that the
optimizer memory (L-BFGS pairs, initial step) starts empty.
"""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pytest
from tests.physics.test_visco_psv_physical_gradient_oracle import PHYSICAL_FIELDS
from tests.physics.test_psv_p2_search_direction import experiment  # noqa: F401  (fixture)
from tests.physics.test_psv_p2b_bounds import BOUNDED_LBFGS, VP_CAP
from tests.physics.test_psv_p2c_linesearch import (
    ACCEPTED, BOUNDED, STAGE_END, SUMMARY, TWO_STAGES, lifecycle, model, persisted,
    inv_modelfile, run_case,
)
from tests.utilities.runner import result_summary

pytestmark = pytest.mark.integration

ITERMAX = 6
PARAMETERS = {"ITERMAX": ITERMAX, "MIN_ITER": 0, "STEPMAX": 8}   # STEPMAX 1 stalls stage 2
def flow(pro: float) -> dict:
    """PRO for every stage; rho and Q stay fixed beyond ITERMAX (the step
    scaling of the R8 setting requires it; make_case sets them active at 5)."""
    return dict(PRO=repr(float(pro)), INV_RHO_ITER=99, INV_QS_ITER=99)


PRO_LINE = re.compile(r"Exact PSV PRO rule: stage (\d+) iteration (\d+) J (\S+) "
                      r"relative_decrease (\S+) PRO (\S+) MIN_ITER (\d+) stop (\d)")


def misfit_rows(case: Path) -> list:
    """(stage, J) per accepted iteration; J is column 5 (base objective)."""
    rows = []
    for line in (case / "misfit.log").read_text().splitlines():
        values = line.split()
        rows.append((int(values[-1]), float(values[4])))
    return rows


def stage_objectives(case: Path, stage: int) -> list:
    return [j for s, j in misfit_rows(case) if s == stage]


def decreases(j: list) -> dict:
    """k -> (J(k-2) - J(k)) / |J(k-2)| for k >= 3 (1-based iterations)."""
    return {k: (j[k - 3] - j[k - 1]) / abs(j[k - 3]) for k in range(3, len(j) + 1)}


def predicted_end(j: list, pro: float, min_iter: int) -> int:
    """First k with k > MIN_ITER, k >= 3 and decrease <= PRO (FP32 PRO), else 0."""
    threshold = float(np.float32(pro))
    for k, d in decreases(j).items():
        if k > min_iter and d <= threshold:
            return k
    return 0


def assert_models_equal(case_a, stage_a, case_b, stage_b, iterations, config):
    for i in iterations:
        got, want = model(case_a, config, stage_a, i), model(case_b, config, stage_b, i)
        for f in PHYSICAL_FIELDS:
            assert got[f].tobytes() == want[f].tobytes(), (stage_a, i, f)


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def rule_off(experiment):
    """L-BFGS with bounds, two stages, PRO = 0: every stage runs to ITERMAX."""
    case, run, stdout, _ = run_case(experiment, "pro_off", records=BOUNDED_LBFGS,
                                    parameters=PARAMETERS, stages=TWO_STAGES,
                                    workflow=flow(0.0))
    assert run.returncode == 0, result_summary(run)
    return case, stdout


@pytest.fixture(scope="module")
def threshold(rule_off):
    """A PRO between the decreases at k = 3 and k = 4 of stage 1 of the
    rule-off run, so that the rule predicts the end after iteration 4."""
    case, _ = rule_off
    d = decreases(stage_objectives(case, 1))
    assert d[3] > d[4] > 0.0, f"fixture: stage 1 decreases are not falling: {d}"
    pro = float(np.float32(0.5 * (d[3] + d[4])))
    assert predicted_end(stage_objectives(case, 1), pro, 0) == 4
    return pro


@pytest.fixture(scope="module")
def rule_on(experiment, threshold):
    case, run, stdout, stderr = run_case(experiment, "pro_on", records=BOUNDED_LBFGS,
                                         parameters=PARAMETERS, stages=TWO_STAGES,
                                         workflow=flow(threshold))
    assert run.returncode == 0, result_summary(run)
    return case, stdout


# ------------------------------------------------------------ the rule acts

def test_stage_ends_in_the_predicted_iteration(experiment, rule_off, rule_on, threshold):
    e = experiment; config = e["config"]
    off, _ = rule_off
    on, stdout = rule_on
    ends = STAGE_END.findall(stdout)
    assert ends[0] == ("1", "4", "CONVERGED", "none"), ends
    # stage 1 up to the end is bitwise the rule-off run
    assert_models_equal(on, 1, off, 1, range(1, 5), config)
    assert stage_objectives(on, 1) == stage_objectives(off, 1)[:4]
    assert not list(on.glob(f"{inv_modelfile(on)}_stage_1_it_5.*"))
    # stage 2 starts with iteration 1
    assert re.search(r"Exact PSV PRO rule: stage 2 iteration 1 ", stdout)
    # the end in stage 2 is also the predicted one (or ITERMAX); stage 2 has
    # no rule-off counterpart, so its J are taken at full precision from the
    # rule lines (checked against misfit.log below)
    j2 = [float(j) for st, _, j, *_ in PRO_LINE.findall(stdout) if st == "2"]
    k2 = predicted_end(j2, threshold, 0)
    expected_2 = ("2", str(k2), "CONVERGED", "none") if k2 else \
        ("2", str(ITERMAX), "MAX_ITERATIONS", "none")
    assert ends == [ends[0], expected_2]
    assert len(j2) == (k2 or ITERMAX)
    assert SUMMARY.findall(stdout) == [("1", "CONVERGED", "none"),
                                       ("2", expected_2[2], "none")]
    assert len(ACCEPTED.findall(stdout)) == len(misfit_rows(on))


def test_rule_lines_and_report_follow_the_rule(rule_on, threshold):
    case, stdout = rule_on
    rows = PRO_LINE.findall(stdout)
    assert rows, "no PRO rule line"
    by_stage = {}
    for stage, iteration, j, d, pro, min_iter, stop in rows:
        by_stage.setdefault(int(stage), []).append((int(iteration), float(j), d, int(stop)))
        assert float(pro) == pytest.approx(threshold, rel=1e-8) and min_iter == "0"
    for stage, entries in by_stage.items():
        assert [i for i, *_ in entries] == list(range(1, len(entries) + 1))
        js = [j for _, j, _, _ in entries]
        for i, j, d, stop in entries:
            if i < 3:
                assert d == "none" and stop == 0
                continue
            expected = (js[i - 3] - js[i - 1]) / abs(js[i - 3])
            assert float(d) == pytest.approx(expected, rel=1e-8)
            assert stop == int(expected <= float(np.float32(threshold)))
        assert [s for *_, s in entries].count(1) <= 1
        # the J of the line is the misfit.log objective (column 5, %e)
        logged = stage_objectives(case, stage)
        assert np.allclose(js, logged, rtol=1e-6, atol=0)
    last = lifecycle(case)
    block = last["pro_rule"]
    assert block["recorded"] is True and block["min_iter"] == 0
    assert block["objective"] == last["base_objective"]
    assert "p2c" not in last          # P-2c stays off


def test_next_stage_starts_with_empty_memory(experiment, rule_on, threshold):
    """Stage 2 equals a one-stage run from the written model of iteration 4
    of stage 1 (fresh L-BFGS memory, EPS_SCALE start)."""
    e = experiment; config = e["config"]
    on, stdout = rule_on
    written = model(on, config, 1, 4)
    ref, run, ref_stdout, _ = run_case(e, "pro_stage2_reference", records=BOUNDED_LBFGS,
                                       parameters=PARAMETERS, stages=TWO_STAGES[1:],
                                       workflow=flow(threshold), model=written)
    assert run.returncode == 0, result_summary(run)
    n2 = len(stage_objectives(on, 2))
    assert stage_objectives(ref, 1) == stage_objectives(on, 2)
    assert_models_equal(on, 2, ref, 1, range(1, n2 + 1), config)
    lbfgs = re.findall(r"Exact PSV L-BFGS: stage 2 iteration (\d+) action (\S+)", stdout)
    lbfgs_ref = re.findall(r"Exact PSV L-BFGS: stage 1 iteration (\d+) action (\S+)", ref_stdout)
    assert lbfgs == lbfgs_ref and lbfgs


def test_rule_at_itermax_names_converged(experiment, rule_off, threshold):
    """Owner decision 2026-12-17 (review H1): if the rule acts exactly in
    iteration ITERMAX, the state is CONVERGED, not MAX_ITERATIONS.  One stage
    with ITERMAX = 4, the iteration the rule predicts; up to there the run is
    bitwise the rule-off run."""
    e = experiment; config = e["config"]
    off, _ = rule_off
    case, run, stdout, _ = run_case(e, "pro_at_itermax", records=BOUNDED_LBFGS,
                                    parameters=dict(PARAMETERS, ITERMAX=4),
                                    stages=TWO_STAGES[:1], workflow=flow(threshold))
    assert run.returncode == 0, result_summary(run)
    assert STAGE_END.findall(stdout) == [("1", "4", "CONVERGED", "none")]
    assert SUMMARY.findall(stdout) == [("1", "CONVERGED", "none")]
    assert "MAX_ITERATIONS" not in stdout
    assert [stop for st, *_, stop in PRO_LINE.findall(stdout)] == ["0", "0", "0", "1"]
    assert stage_objectives(case, 1) == stage_objectives(off, 1)[:4]
    assert_models_equal(case, 1, off, 1, range(1, 5), config)
    assert lifecycle(case)["pro_rule"]["converged"] is True


# --------------------------------------------- the rule does not act or is off

def test_min_iter_at_itermax_runs_every_iteration(experiment, rule_off, threshold):
    """PRO > 0 with MIN_ITER = ITERMAX: models as with PRO = 0; the stage
    lines name MAX_ITERATIONS (E4) with P-2c off."""
    e = experiment; config = e["config"]
    off, _ = rule_off
    case, run, stdout, _ = run_case(e, "pro_min_iter", records=BOUNDED_LBFGS,
                                    parameters=dict(PARAMETERS, MIN_ITER=ITERMAX),
                                    stages=TWO_STAGES, workflow=flow(threshold))
    assert run.returncode == 0, result_summary(run)
    assert (case / "misfit.log").read_bytes() == (off / "misfit.log").read_bytes()
    for s in (1, 2):
        assert_models_equal(case, s, off, s, range(1, ITERMAX + 1), config)
    assert STAGE_END.findall(stdout) == [("1", str(ITERMAX), "MAX_ITERATIONS", "none"),
                                         ("2", str(ITERMAX), "MAX_ITERATIONS", "none")]
    assert SUMMARY.findall(stdout) == [("1", "MAX_ITERATIONS", "none"),
                                       ("2", "MAX_ITERATIONS", "none")]
    assert "CONVERGED" not in stdout
    assert all(stop == "0" for *_, stop in PRO_LINE.findall(stdout))


def test_rule_off_writes_no_new_output(rule_off):
    """E3/E4: PRO = 0 with P-2c off prints nothing of PSV-PRO-01 or P-2c."""
    case, stdout = rule_off
    for line in ("Exact PSV PRO rule:", "Exact PSV stage end:", "Exact PSV stage summary:",
                 "Exact PSV line search:"):
        assert line not in stdout
    last = lifecycle(case)
    assert "pro_rule" not in last and "p2c" not in last
    assert [s for s, _ in misfit_rows(case)] == [1] * ITERMAX + [2] * ITERMAX


def test_failed_line_search_with_record_137_comes_before_the_rule(experiment, threshold):
    """Every trial violates vp/vs: LINESEARCH_FAILED in both stages, no J is
    recorded, no CONVERGED; the run ends with the P-2c error."""
    # the deck of vpvs_case (test_psv_p2c_linesearch), with PRO > 0
    case, run, stdout, stderr = run_case(
        experiment, "pro_failed_next_on", records=BOUNDED, record_137=1, stages=TWO_STAGES,
        parameters={"STEPMAX": 3, "VPUPPERLIM": VP_CAP, "ITERMAX": 3, "MIN_ITER": 0},
        workflow=flow(threshold))
    assert run.returncode != 0, result_summary(run)
    assert STAGE_END.findall(stdout) == [("1", "1", "LINESEARCH_FAILED", "vpvs"),
                                         ("2", "1", "LINESEARCH_FAILED", "vpvs")]
    assert SUMMARY.findall(stdout) == [("1", "LINESEARCH_FAILED", "vpvs"),
                                       ("2", "LINESEARCH_FAILED", "vpvs")]
    assert "2 of 2 stages ended in LINESEARCH_FAILED" in stdout + stderr
    assert "CONVERGED" not in stdout and not PRO_LINE.findall(stdout)
    block = lifecycle(case)["pro_rule"]
    assert block["recorded"] is False and block["relative_decrease"] is None
    assert block["converged"] is False
    assert not persisted(case)


# ------------------------------------------------------------- MPI layout

def test_rule_ends_in_the_same_iteration_under_mpi(experiment, rule_on, threshold):
    e = experiment; config = e["config"]
    reference, ref_stdout = rule_on
    case, run, stdout, _ = run_case(e, "pro_on_2_1", layout=(2, 1), records=BOUNDED_LBFGS,
                                    parameters=PARAMETERS, stages=TWO_STAGES,
                                    workflow=flow(threshold))
    assert run.returncode == 0, result_summary(run)
    assert STAGE_END.findall(stdout) == STAGE_END.findall(ref_stdout)
    assert PRO_LINE.findall(stdout) == PRO_LINE.findall(ref_stdout)
    assert (case / "misfit.log").read_bytes() == (reference / "misfit.log").read_bytes()
    for s in (1, 2):
        n = len(stage_objectives(reference, s))
        assert_models_equal(case, s, reference, s, range(1, n + 1), config)
