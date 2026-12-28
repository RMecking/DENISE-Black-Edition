"""PSV-P-2c: adaptive initial step and named stage ends of the exact
visco-PSV line search (docs/psv_p2c.md).

The rule values are written down from the contract (FP32 of
min(EPS_SCALE, factor * previous accepted alpha), EPS_SCALE at the start
of every stage); they share no code with the implementation.  The
identity with the switches off is checked against binaries of the base
commit (DENISE_P2C_BASE_BINARY, DENISE_P2C_BASE_CUDA_BINARY).
"""
from __future__ import annotations
import json
import os
import re
from pathlib import Path
import numpy as np
import pytest
from tests.physics.test_visco_psv_physical_gradient_oracle import PHYSICAL_FIELDS
from tests.physics.test_visco_psv_distributed_gradient import _read_floats
from tests.physics.test_psv_p2_search_direction import (  # noqa: F401  (fixtures)
    ACTIVE, PRECONDITIONED, experiment, f32, make_case,
)
from tests.physics.test_psv_p2b_bounds import VP_CAP, BOUNDED_LBFGS, violates
from tests.physics.test_m8e2c5_cuda_active_fwi import cuda_denise_binary  # noqa: F401
from tests.test_sh_opt_scale_01 import (
    _assert_configuration_abort, _prepare_driver_case, _run_denise, _write_workflow,
)
from tests.physics.test_psv_p2b_interfaces import sh_parameter
from tests.utilities.runner import run_denise, result_summary

pytestmark = pytest.mark.integration

BOUNDED = dict(PRECONDITIONED, OPT_BOUNDS=1)
ADAPTIVE = dict(BOUNDED, OPT_ALPHA_ADAPT=1, OPT_ALPHA_ADAPT_FACTOR=2.0)
TWO_STAGES = (18.0, 18.0)
LINE = re.compile(r"Exact PSV line search: stage (\d+) iteration (\d+) alpha_start (\S+) "
                  r"trials (\d+) trial_forwards (\d+) vpvs_rejected (\d+)")
ACCEPTED = re.compile(r"Exact visco PSV accepted alpha (\S+): J")
STAGE_END = re.compile(r"Exact PSV stage end: stage (\d+) iteration (\d+) state (\S+) subcase (\S+)")
SUMMARY = re.compile(r"Exact PSV stage summary: stage (\d+) state (\S+) subcase (\S+)")
NEW_LINES = ("Exact PSV line search:", "Exact PSV stage end:", "Exact PSV stage summary:")


def add_record_137(case: Path, value) -> None:
    """Record 137 directly after record 136 (written by make_case)."""
    path = case / "denise.inp"
    text = path.read_text(encoding="ascii")
    assert text.rstrip().endswith("OPT_BOUNDS =1") or "OPT_BOUNDS =" in text.splitlines()[-1]
    path.write_text(text + f"# positional parameter 137\nOPT_LS_FAIL_NEXT_STAGE ={value}\n",
                    encoding="ascii")


def run_case(e, name, *, record_137=None, backend="cpu", binary=None, layout=(1, 1),
             **kwargs):
    case = make_case(e, name, layout=layout, **kwargs)
    if record_137 is not None:
        add_record_137(case, record_137)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", backend)
        env.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
        env.setenv("DENISE_PSV_EXACT_SEGMENTS", "4")
        env.setenv("DENISE_CUDA_PSV_EXACT_FWI_REPORT_FILE", str(case / "cuda.json"))
        env.delenv("DENISE_PSV_EXACT_DISTRIBUTED_GRADIENT_ONLY", raising=False)
        run = run_denise(repository_root=e["repository_root"], case_directory=case,
                         denise_binary=binary or e["denise_binary"], mpiexec=e["mpiexec"],
                         ranks=layout[0] * layout[1],
                         configuration={"gate": "PSV-P-2c", "backend": backend, "case": name},
                         timeout_seconds=600.0)
    stdout = run.stdout_path.read_text(errors="replace")
    stderr = run.stderr_path.read_text(errors="replace")
    return case, run, stdout, stderr


def lifecycle(case: Path) -> dict:
    return json.loads((case / "jacobian" / "gradient.active_fwi.json").read_text())


def inv_modelfile(case: Path) -> str:
    lines = [l for l in (case / "denise.inp").read_text().splitlines()
             if l.split("=")[0].strip().endswith("INV_MODELFILE")]
    assert len(lines) == 1
    return lines[0].split("=", 1)[1].strip()


def persisted(case: Path) -> list:
    return list(case.glob(inv_modelfile(case) + "_stage_*"))


def model(case: Path, config, stage: int, iteration: int) -> dict:
    prefix = case / f"{inv_modelfile(case)}_stage_{stage}_it_{iteration}"
    return {f: _read_floats(Path(f"{prefix}.{f}"), config.cell_count) for f in PHYSICAL_FIELDS}


def files(case: Path, folder: str) -> dict:
    """Bytes of every file; the checkpoint report holds wall-clock timings,
    which are dropped from it (every other key stays compared)."""
    out = {}
    for p in sorted((case / folder).glob("*")):
        if not p.is_file():
            continue
        if p.name.endswith("segmented_gradient.json"):
            report = json.loads(p.read_text())
            out[p.name] = {k: v for k, v in report.items() if not k.endswith("_seconds")}
        else:
            out[p.name] = p.read_bytes()
    return out


def normalized(text: str, name: str) -> list:
    return [line.replace(name, "<case>") for line in text.splitlines()
            if "Total real time of program" not in line and "CPU time of program" not in line]


def fmt(alpha: float) -> str:
    return f"{alpha:.8e}"


def rule(eps: float, factor: float, iteration: int, previous: float) -> float:
    """docs/psv_p2c.md 2 (= docs/sh_precond_01_contract.md 2.5), FP32."""
    eps = f32(eps)
    if iteration <= 1 or not np.isfinite(previous) or previous <= 0.0:
        return eps
    candidate = f32(float(np.float32(factor)) * f32(previous))
    return candidate if candidate < eps else eps


# ---------------------------------------------------------------- fixtures

ADAPT_PARAMETERS = {"ITERMAX": 4, "EPS_SCALE": 0.5, "STEPMAX": 8}


@pytest.fixture(scope="module")
def adaptive(experiment):
    """Large EPS_SCALE: the first trial is rejected at least once, so the
    initial step falls below EPS_SCALE (min branch) and grows again."""
    e = experiment
    case, run, stdout, stderr = run_case(e, "adaptive", records=ADAPTIVE,
                                         parameters=ADAPT_PARAMETERS, stages=TWO_STAGES,
                                         workflow=dict(PRO=0.0))
    assert run.returncode == 0, result_summary(run)
    return case, stdout


@pytest.fixture(scope="module")
def adaptive_off(experiment):
    e = experiment
    case, run, stdout, stderr = run_case(e, "adaptive_off", records=BOUNDED,
                                         parameters=ADAPT_PARAMETERS, stages=TWO_STAGES,
                                         workflow=dict(PRO=0.0))
    assert run.returncode == 0, result_summary(run)
    return case, stdout


# ------------------------------------------------------- rule in the driver

def test_initial_step_follows_the_rule(experiment, adaptive):
    """Every iteration starts at the rule value; stage 2 starts again at
    EPS_SCALE; the min branch is exercised; STEPMAX halvings count from the
    start of the iteration."""
    case, stdout = adaptive
    rows = [(int(s), int(i), a, int(t), int(f)) for s, i, a, t, f, _ in LINE.findall(stdout)]
    accepted = ACCEPTED.findall(stdout)
    assert len(rows) == 2 * ADAPT_PARAMETERS["ITERMAX"] == len(accepted)
    previous = 0.0
    for (stage, iteration, start, trials, forwards), taken in zip(rows, accepted):
        expected = rule(ADAPT_PARAMETERS["EPS_SCALE"], 2.0, iteration, previous)
        assert start == fmt(expected), (stage, iteration)
        assert 1 <= trials <= ADAPT_PARAMETERS["STEPMAX"] + 1
        assert taken == fmt(expected / 2.0 ** (trials - 1)), (stage, iteration)
        previous = float(taken)
    starts = [float(r[2]) for r in rows]
    assert any(s < f32(ADAPT_PARAMETERS["EPS_SCALE"]) for s in starts), \
        "fixture: the min branch is not reached; raise EPS_SCALE"
    assert rows[ADAPT_PARAMETERS["ITERMAX"]][1] == 1 and \
        float(rows[ADAPT_PARAMETERS["ITERMAX"]][2]) == f32(ADAPT_PARAMETERS["EPS_SCALE"])
    last = lifecycle(case)
    trial_alphas = [t["alpha"] for t in last["trials"]]
    assert trial_alphas == [last["p2c"]["alpha_start"] / 2.0 ** k for k in range(len(trial_alphas))]


def test_adaptive_run_against_the_switch_off_run(experiment, adaptive, adaptive_off):
    """With SCALEFAC = 2 the adaptive trials are a tail of the switch-off
    halving sequence EPS_SCALE / 2^k, so the adaptive run accepts the same
    alpha with fewer trials, or a smaller one when a larger alpha of the
    full sequence would also have been accepted.  Up to the first iteration
    with a different accepted alpha the models are bitwise equal; in each of
    those iterations the adaptive run needs at most as many trials, and in
    at least one strictly fewer (the forward runs it saves)."""
    e = experiment; config = e["config"]
    case, stdout = adaptive
    off_case, off_stdout = adaptive_off
    on_alpha = [float(a) for a in ACCEPTED.findall(stdout)]
    off_alpha = [float(a) for a in ACCEPTED.findall(off_stdout)]
    on_rows, off_trials = LINE.findall(stdout), off_trial_counts(off_stdout)
    assert len(on_alpha) == len(off_alpha) == len(on_rows) == len(off_trials)
    differ = next((k for k, (a, b) in enumerate(zip(on_alpha, off_alpha)) if a != b),
                  len(on_alpha))
    saved = 0
    for k in range(differ):
        s, i = int(on_rows[k][0]), int(on_rows[k][1])
        got, want = model(case, config, s, i), model(off_case, config, s, i)
        for f in PHYSICAL_FIELDS:
            assert got[f].tobytes() == want[f].tobytes(), (s, i, f)
        assert int(on_rows[k][3]) <= off_trials[k], (s, i)
        saved += off_trials[k] - int(on_rows[k][3])
    for k in range(differ, min(differ + 1, len(on_alpha))):
        assert on_alpha[k] < off_alpha[k]
    assert saved > 0, "fixture: the adaptive start saves no trial; raise EPS_SCALE"


VPVS_LINE = re.compile(r"Exact PSV vp/vs check: stage \d+ iteration \d+ rejected trials \d+ of (\d+)")


def off_trial_counts(stdout: str) -> list:
    """Trials per iteration of a switch-off run (P-2b diagnostic line)."""
    return [int(n) for n in VPVS_LINE.findall(stdout)]


def test_adaptive_equals_off_when_every_first_trial_is_accepted(experiment):
    """EPS_SCALE small enough that every first trial is accepted: the
    adaptive start is EPS_SCALE every time and the models are bitwise those
    of the switch-off run."""
    e = experiment; config = e["config"]
    parameters = {"ITERMAX": 3, "EPS_SCALE": 0.005, "STEPMAX": 4}
    off, run_off, out_off, _ = run_case(e, "small_off", records=BOUNDED, parameters=parameters,
                                        workflow=dict(PRO=0.0))
    on, run_on, out_on, _ = run_case(e, "small_on", records=ADAPTIVE, parameters=parameters,
                                     workflow=dict(PRO=0.0))
    assert run_off.returncode == 0 and run_on.returncode == 0
    assert [int(t) for *_, t, _, _ in LINE.findall(out_on)] == [1, 1, 1], \
        "fixture: a first trial was rejected; lower EPS_SCALE"
    assert (off / "misfit.log").read_bytes() == (on / "misfit.log").read_bytes()
    for iteration in (1, 2, 3):
        got, want = model(on, config, 1, iteration), model(off, config, 1, iteration)
        for f in PHYSICAL_FIELDS:
            assert got[f].tobytes() == want[f].tobytes(), (iteration, f)


def test_diagnostics_match_the_written_models(experiment, adaptive):
    e = experiment; config = e["config"]
    case, stdout = adaptive
    last = lifecycle(case); block = last["p2c"]
    n = ADAPT_PARAMETERS["ITERMAX"]
    base, new = model(case, config, 2, n - 1), model(case, config, 2, n)
    for k, f in enumerate(ACTIVE):
        b = np.asarray(base[f], dtype=np.float64); m = np.asarray(new[f], dtype=np.float64)
        expected = float(np.max(np.abs(b - m) / np.abs(b)))
        assert block["max_relative_change"][f] == pytest.approx(expected, rel=1e-15, abs=0)
    assert block["accepted_alpha"] == last["accepted_alpha"]
    assert block["trials"] == len(last["trials"]) == last["alphas_attempted"]
    assert block["trial_forwards"] == last["trial_forwards_max"]
    assert block["clamped_values"] == last["p2b_projected_line_search"]["trials"][-1]["clamped_values"]
    assert block["vpvs_rejected_trials"] == last["p2b_projected_line_search"]["vpvs_rejected_trials"]
    assert block["lbfgs_pairs_stored"] == block["lbfgs_pairs_skipped"] == block["lbfgs_fallbacks"] == 0


def test_lbfgs_pairs_are_counted_per_stage(experiment):
    e = experiment
    case, run, stdout, _ = run_case(e, "adaptive_lbfgs",
                                    records=dict(BOUNDED_LBFGS, OPT_ALPHA_ADAPT=1),
                                    parameters={"ITERMAX": 3}, workflow=dict(PRO=0.0))
    assert run.returncode == 0, result_summary(run)
    actions = re.findall(r"Exact PSV L-BFGS: stage 1 iteration (\d+) action (\S+) pair (\S+)", stdout)
    block = lifecycle(case)["p2c"]
    assert block["lbfgs_pairs_stored"] == sum(a[2] == "stored" for a in actions)
    assert block["lbfgs_pairs_skipped"] == sum(a[2] == "skipped" for a in actions)
    assert block["lbfgs_fallbacks"] == sum(a[1] == "sd_fallback" for a in actions)
    assert block["lbfgs_pairs_stored"] >= 1


# ------------------------------------------------------- named stage ends

def test_regular_stage_end_is_max_iterations(adaptive):
    case, stdout = adaptive
    n = ADAPT_PARAMETERS["ITERMAX"]
    assert STAGE_END.findall(stdout) == [("1", str(n), "MAX_ITERATIONS", "none"),
                                         ("2", str(n), "MAX_ITERATIONS", "none")]
    assert SUMMARY.findall(stdout) == [("1", "MAX_ITERATIONS", "none"),
                                       ("2", "MAX_ITERATIONS", "none")]
    assert lifecycle(case)["p2c"]["stage_end"] == {"state": "MAX_ITERATIONS", "subcase": "none"}
    assert "CONVERGED" not in stdout


def test_switch_off_writes_no_new_output(adaptive_off):
    case, stdout = adaptive_off
    for line in NEW_LINES:
        assert line not in stdout
    assert "p2c" not in lifecycle(case)


def vpvs_case(e, name, records, record_137=None, stages=TWO_STAGES, itermax=2):
    """Every trial violates the vp/vs condition (VPUPPERLIM below 2/sqrt(3) vs
    in some cell, as in the P-2b abort test)."""
    model0 = e["model"]
    capped = np.minimum(np.asarray(model0["vp"], dtype=np.float32), np.float32(VP_CAP))
    assert violates(capped, np.asarray(model0["vs"], dtype=np.float32)).any()
    return run_case(e, name, records=records, record_137=record_137, stages=stages,
                    parameters={"STEPMAX": 3, "VPUPPERLIM": VP_CAP, "ITERMAX": itermax},
                    workflow=dict(PRO=0.0))


def test_linesearch_failed_aborts_by_default_and_is_named(experiment):
    e = experiment
    case, run, stdout, stderr = vpvs_case(e, "failed_abort", ADAPTIVE)
    text = stdout + stderr
    assert run.returncode != 0, result_summary(run)
    assert "every trial violates the vp/vs condition" in text
    assert re.search(r" 4 of 4 trials violate vp > 0, vs > 0, vp/vs > 2/sqrt\(3\)", text)
    assert STAGE_END.findall(stdout) == [("1", "1", "LINESEARCH_FAILED", "vpvs")]
    assert not SUMMARY.findall(stdout)
    report = lifecycle(case)
    assert report["p2c"]["stage_end"] == {"state": "LINESEARCH_FAILED", "subcase": "vpvs"}
    assert report["accepted_alpha"] is None and report["accepted_objective"] is None
    assert report["persisted_prefix"] == "" and report["p2_first_trial_accepted"] is False
    assert "accepted alpha" not in text
    assert not persisted(case)


def test_record_137_ends_the_stage_and_the_run_fails(experiment):
    e = experiment
    case, run, stdout, stderr = vpvs_case(e, "failed_next", BOUNDED, record_137=1)
    text = stdout + stderr
    assert run.returncode != 0, result_summary(run)
    assert STAGE_END.findall(stdout) == [("1", "1", "LINESEARCH_FAILED", "vpvs"),
                                         ("2", "1", "LINESEARCH_FAILED", "vpvs")]
    assert SUMMARY.findall(stdout) == [("1", "LINESEARCH_FAILED", "vpvs"),
                                       ("2", "LINESEARCH_FAILED", "vpvs")]
    assert "2 of 2 stages ended in LINESEARCH_FAILED" in text
    assert "every trial violates the vp/vs condition" not in text   # not the P-2b abort
    assert len(re.findall(r"TDFWI ITERATION 1\b", stdout)) == 2      # stage 2 was entered
    assert "TDFWI ITERATION 2" not in stdout                         # stage 1 ended at it 1
    assert not persisted(case)
    misfit = case / "misfit.log"
    assert not misfit.exists() or misfit.read_text().strip() == ""


CONTINUE_PARAMETERS = {"ITERMAX": 3, "EPS_SCALE": 2.0, "STEPMAX": 0}
CONTINUE_STAGES = (5.0, 40.0)


def test_record_137_continues_from_the_last_accepted_written_model(experiment):
    """Review 2026-11-30 (test gap of 4.3): with record 137 = 1 stage 1
    fails after at least one accepted iteration; stage 2 starts from the
    last accepted model, which is the written model file of stage 1, and
    accepts iterations.  Checked bit for bit against a one-stage run of
    stage 2 that starts from that written file.  The run ends with an error.

    On this small deck every stage stalls after two accepted iterations
    (each stage restarts at EPS_SCALE and 8 trials reach EPS_SCALE/128), so
    stage 2 fails later as well; no small deck was found in which stage 2
    reaches MAX_ITERATIONS after a failed stage 1."""
    e = experiment; config = e["config"]
    case, run, stdout, stderr = run_case(e, "next_after_accepted", records=BOUNDED, record_137=1,
                                         parameters=CONTINUE_PARAMETERS, stages=CONTINUE_STAGES,
                                         workflow=dict(PRO=0.0))
    ends = STAGE_END.findall(stdout)
    assert run.returncode != 0, result_summary(run)
    assert ends[0][0] == "1" and ends[0][2] == "LINESEARCH_FAILED", ends
    failed_at = int(ends[0][1])
    assert failed_at >= 2, "fixture: stage 1 must accept at least one iteration before it fails"
    last = failed_at - 1
    rows = (case / "misfit.log").read_text().splitlines()
    assert len(rows) == len(ACCEPTED.findall(stdout))    # one row per accepted iteration
    assert [r.split()[-1] for r in rows[:last]] == ["1"] * last
    stage_2_rows = rows[last:]
    assert stage_2_rows and all(r.split()[-1] == "2" for r in stage_2_rows), \
        "fixture: stage 2 must accept at least one iteration"
    assert not list(case.glob(f"{inv_modelfile(case)}_stage_1_it_{failed_at}.*"))
    assert "stages ended in LINESEARCH_FAILED" in stdout + stderr

    # stage 2 alone, started from the written model of the last accepted iteration of stage 1
    written = model(case, config, 1, last)
    reference, run_ref, out_ref, err_ref = run_case(
        e, "next_reference", records=BOUNDED, record_137=1, parameters=CONTINUE_PARAMETERS,
        stages=CONTINUE_STAGES[1:], workflow=dict(PRO=0.0), model=written)
    ref_rows = (reference / "misfit.log").read_text().splitlines()
    assert [r.split()[:-1] for r in stage_2_rows] == [r.split()[:-1] for r in ref_rows]
    n2 = len(stage_2_rows)
    for i in range(1, n2 + 1):
        got, want = model(case, config, 2, i), model(reference, config, 1, i)
        for f in PHYSICAL_FIELDS:
            assert got[f].tobytes() == want[f].tobytes(), (i, f)
    ref_ends = STAGE_END.findall(out_ref)
    assert [(i, s, u) for st, i, s, u in ends if st == "2"] == [(i, s, u) for _, i, s, u in ref_ends]
    assert SUMMARY.findall(stdout)[0] == ("1", "LINESEARCH_FAILED", ends[0][3])


def test_record_137_alone_keeps_the_p2b_step(experiment, adaptive_off):
    """137 = 1 without failure: models and misfit as with 137 = 0."""
    e = experiment; config = e["config"]
    off_case, _ = adaptive_off
    case, run, stdout, _ = run_case(e, "next_no_failure", records=BOUNDED, record_137=1,
                                    parameters=ADAPT_PARAMETERS, stages=TWO_STAGES,
                                    workflow=dict(PRO=0.0))
    assert run.returncode == 0, result_summary(run)
    assert (case / "misfit.log").read_bytes() == (off_case / "misfit.log").read_bytes()
    for s in (1, 2):
        for i in range(1, ADAPT_PARAMETERS["ITERMAX"] + 1):
            got, want = model(case, config, s, i), model(off_case, config, s, i)
            for f in PHYSICAL_FIELDS:
                assert got[f].tobytes() == want[f].tobytes(), (s, i, f)
    assert SUMMARY.findall(stdout) == [("1", "MAX_ITERATIONS", "none"),
                                       ("2", "MAX_ITERATIONS", "none")]


# ------------------------------------------------------------ rejections

REJECTIONS = [
    ("adapt_unbounded", dict(records=dict(PRECONDITIONED, OPT_ALPHA_ADAPT=1)), None,
     "OPT_ALPHA_ADAPT = 1 and OPT_LS_FAIL_NEXT_STAGE = 1 require OPT_BOUNDS = 1"),
    ("next_unbounded", dict(records=dict(PRECONDITIONED)), 1,
     "OPT_ALPHA_ADAPT = 1 and OPT_LS_FAIL_NEXT_STAGE = 1 require OPT_BOUNDS = 1"),
    ("adapt_2", dict(records=dict(BOUNDED, OPT_ALPHA_ADAPT=2)), None,
     "OPT_ALPHA_ADAPT must be 0 or 1"),
    ("next_2", dict(records=dict(BOUNDED)), 2, "OPT_LS_FAIL_NEXT_STAGE must be 0 or 1"),
    ("factor_small", dict(records=dict(ADAPTIVE, OPT_ALPHA_ADAPT_FACTOR=0.5)), None,
     "OPT_ALPHA_ADAPT_FACTOR must be finite and >= 1"),
    ("eps_zero", dict(records=ADAPTIVE, parameters={"EPS_SCALE": 0.0}), None,
     "requires a finite EPS_SCALE > 0"),
]


@pytest.mark.parametrize("name,settings,record_137,message", REJECTIONS,
                         ids=[r[0] for r in REJECTIONS])
def test_unqualified_settings_are_rejected_before_the_first_iteration(
        experiment, name, settings, record_137, message):
    e = experiment
    case, run, stdout, stderr = run_case(e, f"reject_{name}", record_137=record_137, **settings)
    assert run.returncode != 0, result_summary(run)
    assert message in stdout + stderr, result_summary(run)
    assert "TDFWI ITERATION" not in stdout


def test_exact_sh_rejects_record_137(tmp_path: Path, denise_binary: Path, mpiexec: str) -> None:
    """Without OPT_BOUNDS = 1 (docs/sh_schranken_01_contract.md 2)."""
    case = _prepare_driver_case(tmp_path, denise_binary, mpiexec)
    _write_workflow(case["workflow"])
    output = "model/must_not_be_accepted"
    parameter = sh_parameter(case, "next_1", output, 0)
    parameter.write_text(parameter.read_text(encoding="ascii") + "(OPT_LS_FAIL_NEXT_STAGE) = 1\n",
                         encoding="ascii", newline="\n")
    run = _run_denise(denise_binary, mpiexec, case["root"], parameter, case["workflow"])
    assert ("Exact viscoelastic SH FWI: OPT_LS_FAIL_NEXT_STAGE (record 137) = 1 requires "
            "OPT_BOUNDS (record 136) = 1." in run.stdout), run.stdout[-3000:]
    _assert_configuration_abort(run, case, output)
    assert "TDFWI ITERATION" not in run.stdout


# ------------------------------------------------- layouts and backends

@pytest.mark.parametrize("layout", [(2, 1), (1, 2)])
def test_adaptive_run_is_bitwise_mpi_invariant(experiment, adaptive, layout):
    e = experiment; config = e["config"]
    reference, ref_stdout = adaptive
    case, run, stdout, _ = run_case(e, f"adaptive_{layout[0]}_{layout[1]}", layout=layout,
                                    records=ADAPTIVE, parameters=ADAPT_PARAMETERS,
                                    stages=TWO_STAGES, workflow=dict(PRO=0.0))
    assert run.returncode == 0, result_summary(run)
    assert LINE.findall(stdout) == LINE.findall(ref_stdout)
    assert (case / "misfit.log").read_bytes() == (reference / "misfit.log").read_bytes()
    for s in (1, 2):
        for i in range(1, ADAPT_PARAMETERS["ITERMAX"] + 1):
            got, want = model(case, config, s, i), model(reference, config, s, i)
            for f in PHYSICAL_FIELDS:
                assert got[f].tobytes() == want[f].tobytes(), (s, i, f)


@pytest.mark.optional_prerequisite
def test_adaptive_run_cpu_cuda_bitwise(experiment, adaptive, cuda_denise_binary):
    e = experiment; config = e["config"]
    reference, ref_stdout = adaptive
    case, run, stdout, _ = run_case(e, "adaptive_cuda", backend="cuda", binary=cuda_denise_binary,
                                    records=ADAPTIVE, parameters=ADAPT_PARAMETERS,
                                    stages=TWO_STAGES, workflow=dict(PRO=0.0))
    assert run.returncode == 0, result_summary(run)
    assert LINE.findall(stdout) == LINE.findall(ref_stdout)
    for s in (1, 2):
        for i in range(1, ADAPT_PARAMETERS["ITERMAX"] + 1):
            got, want = model(case, config, s, i), model(reference, config, s, i)
            for f in PHYSICAL_FIELDS:
                assert got[f].tobytes() == want[f].tobytes(), (s, i, f)


# -------------------------------------------- identity with the base build

IDENTITY = [
    ("bounded", dict(records=BOUNDED, parameters=ADAPT_PARAMETERS, stages=TWO_STAGES,
                     workflow=dict(PRO=0.0))),
    ("bounded_lbfgs", dict(records=BOUNDED_LBFGS, parameters={"ITERMAX": 3},
                           workflow=dict(PRO=0.0))),
    ("factor_without_adapt", dict(records=dict(BOUNDED, OPT_ALPHA_ADAPT_FACTOR=3.0),
                                  parameters={"ITERMAX": 2}, workflow=dict(PRO=0.0))),
    ("unbounded", dict(records=PRECONDITIONED, parameters={"ITERMAX": 2},
                       workflow=dict(PRO=0.0))),
]


@pytest.mark.optional_prerequisite   # needs base-commit binaries (frozen external input)
@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("name,settings", IDENTITY, ids=[i[0] for i in IDENTITY])
def test_switch_off_matches_the_base_binary(experiment, request, backend, name, settings):
    """With OPT_ALPHA_ADAPT = 0 and record 137 absent every output equals the
    base build: all model and jacobian files, misfit.log and stdout."""
    e = experiment
    variable = "DENISE_P2C_BASE_BINARY" if backend == "cpu" else "DENISE_P2C_BASE_CUDA_BINARY"
    base_binary = os.environ.get(variable)
    if not base_binary:
        pytest.skip(f"{variable} is not set")
    binary = e["denise_binary"] if backend == "cpu" else request.getfixturevalue("cuda_denise_binary")
    new_name, old_name = f"id_new_{name}_{backend}", f"id_base_{name}_{backend}"
    new, run_new, out_new, err_new = run_case(e, new_name, backend=backend, binary=binary, **settings)
    old, run_old, out_old, err_old = run_case(e, old_name, backend=backend,
                                              binary=Path(base_binary), **settings)
    assert run_new.returncode == run_old.returncode == 0, result_summary(run_new)
    assert files(new, "model") == files(old, "model")
    assert files(new, "jacobian") == files(old, "jacobian")
    assert (new / "misfit.log").read_bytes() == (old / "misfit.log").read_bytes()
    assert normalized(out_new, new_name) == normalized(out_old, old_name)


@pytest.mark.optional_prerequisite
def test_switch_off_abort_matches_the_base_binary(experiment):
    """The P-2b abort (every trial violates vp/vs): same messages and the
    same files as the base build."""
    e = experiment
    base_binary = os.environ.get("DENISE_P2C_BASE_BINARY")
    if not base_binary:
        pytest.skip("DENISE_P2C_BASE_BINARY is not set")
    new, run_new, out_new, err_new = vpvs_case(e, "id_new_abort", BOUNDED)
    old, run_old, out_old, err_old = run_case(
        e, "id_base_abort", binary=Path(base_binary), records=BOUNDED, stages=TWO_STAGES,
        parameters={"STEPMAX": 3, "VPUPPERLIM": VP_CAP, "ITERMAX": 2}, workflow=dict(PRO=0.0))
    assert run_new.returncode != 0 and run_old.returncode != 0
    assert normalized(out_new, "id_new_abort") == normalized(out_old, "id_base_abort")
    assert normalized(err_new, "id_new_abort") == normalized(err_old, "id_base_abort")
    assert files(new, "model") == files(old, "model")
    assert files(new, "jacobian") == files(old, "jacobian")
