"""PSV-P-2: mechanical B3-S2 assessment (R1-R9) on synthetic inputs.

No solver is run.  The rules come from the frozen criteria file; the
synthetic arm data are chosen around those thresholds.
"""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("psv_p2_b3s2", ROOT / "benchmarks" / "psv_p2_b3s2.py")
b3s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b3s2)

RULES = b3s2.load_rules()
BANDS = tuple(RULES["bands"])
UPPER = "upper_0_1km"


def test_rules_are_read_from_the_frozen_criteria():
    assert (RULES["r3"], RULES["r4"], RULES["r5"], RULES["r6"], RULES["r9"]) == \
        (0.05, 0.03, 0.005, 0.30, 0.25)
    assert RULES["pro"] == 0.0 and RULES["iterations"] == 25
    assert RULES["stages_hz"] == (2.5, 3.5, 5.0)
    assert RULES["mask_columns"] == (21, 980) and RULES["mask_rows"] == (21, 284)
    assert (RULES["near_source_m"], RULES["near_receiver_m"]) == (400.0, 200.0)
    assert RULES["limits"]["vp"] == [0.0, 5000.0] and RULES["limits"]["vs"] == [350.0, 4000.0]


def test_no_threshold_literal_in_the_assessment():
    """Thresholds enter only through load_rules (criteria file)."""
    source = (ROOT / "benchmarks" / "psv_p2_b3s2.py").read_text()
    body = source[source.index("def assess("):source.index("# Case preparation")]
    for literal in ("0.05", "0.03", "0.005", "0.3", "0.25", "5 %", "30 %"):
        assert literal not in body, literal


def errors(vs_upper=1.0, vp_upper=1.0, rest=1.0):
    e = {f: {b: rest for b in BANDS} for f in ("vp", "vs")}
    e["vs"][UPPER] = vs_upper; e["vp"][UPPER] = vp_upper
    return e


def passing_arm(training_end=(8.0, 7.0, 6.0), vs_upper=0.90):
    return dict(
        status="complete",
        objectives={str(s): dict(start=dict(training=10.0, control=5.0),
                                 end=dict(training=training_end[s - 1], control=4.0))
                    for s in (1, 2, 3)},
        errors=dict(start=errors(), final=errors(vs_upper=vs_upper, vp_upper=0.95)),
        update_share=0.5, first_trial_share=0.8)


def arms():
    return dict(A=passing_arm(), B=passing_arm(),
                C=passing_arm(training_end=(9.0, 8.0, 7.0), vs_upper=0.99),
                D=passing_arm(),
                X=dict(status="complete", relative_change_rms=dict(vp=0.1, vs=0.01)))


def verdicts(result):
    return {k: result[k]["verdict"] for k in [f"R{i}" for i in range(1, 8)] + ["qualification"]}


def test_all_met_qualifies():
    result = b3s2.assess(RULES, arms())
    assert set(verdicts(result).values()) == {"met"}
    assert result["R9"]["expectation_held"] is True and result["R9"]["report_only"]


def miss(key):
    a = arms(); d = a["D"]
    if key == "R1":
        d["objectives"]["2"]["start"]["training"] = 7.0         # end 7.0 is not lower
    elif key == "R2":
        d["objectives"]["3"]["end"]["control"] = 5.0
    elif key == "R3":
        d["errors"]["final"]["vs"][UPPER] = 0.951               # 4.9 % < 5 %
    elif key == "R4":
        d["errors"]["final"]["vp"][UPPER] = 0.971               # 2.9 % < 3 %
    elif key == "R5":
        d["errors"]["final"]["vp"]["lower_below_2km"] = 1.0051  # 0.51 % > 0.5 %
    elif key == "R6":
        d["update_share"] = 0.29
    elif key == "R7":
        d["objectives"]["1"]["end"]["training"] = 9.5           # above C (9.0)
    return a


@pytest.mark.parametrize("key", ["R1", "R2", "R3", "R4", "R5", "R6", "R7"])
def test_each_criterion_missed_alone(key):
    v = verdicts(b3s2.assess(RULES, miss(key)))
    assert v[key] == "missed" and v["qualification"] == "missed"
    assert all(value == "met" for name, value in v.items() if name not in (key, "qualification"))


def test_thresholds_are_inclusive_where_the_criteria_say_at_least():
    a = arms(); d = a["D"]
    d["errors"]["final"]["vs"][UPPER] = 1.0 - RULES["r3"]
    d["errors"]["final"]["vp"][UPPER] = 1.0 - RULES["r4"]
    d["update_share"] = RULES["r6"]
    d["errors"]["final"]["vs"]["middle_1_2km"] = 1.0 + RULES["r5"]
    v = verdicts(b3s2.assess(RULES, a))
    assert v["R3"] == v["R4"] == v["R5"] == v["R6"] == "met"


def test_abort_of_d_misses_r1_to_r7():
    a = arms(); a["D"] = dict(status="error_exit")
    v = verdicts(b3s2.assess(RULES, a))
    assert all(v[f"R{i}"] == "missed" for i in range(1, 8)) and v["qualification"] == "missed"


def test_abort_of_c_misses_r7_only():
    a = arms(); a["C"] = dict(status="error_exit")
    v = verdicts(b3s2.assess(RULES, a))
    assert v["R7"] == "missed" and v["qualification"] == "missed"
    assert all(v[f"R{i}"] == "met" for i in range(1, 7))


def test_time_or_memory_limit_is_an_abort():
    """Criteria rev. 4 (D-1): an end by a time or memory limit is an abort."""
    assert "time or memory limit" in RULES["abort_rule"]
    a = arms(); a["D"] = dict(status="external_stop")
    v = verdicts(b3s2.assess(RULES, a))
    assert all(v[f"R{i}"] == "missed" for i in range(1, 8)) and v["qualification"] == "missed"
    a = arms(); a["C"] = dict(status="external_stop")
    v = verdicts(b3s2.assess(RULES, a))
    assert v["R7"] == "missed" and v["qualification"] == "missed"
    assert all(v[f"R{i}"] == "met" for i in range(1, 7))


def test_no_third_verdict():
    for case in ("R1", "R3", "R7"):
        result = b3s2.assess(RULES, miss(case))
        assert {result[f"R{i}"]["verdict"] for i in range(1, 8)} <= {"met", "missed"}


def test_r9_is_report_only():
    a = arms(); a["X"]["relative_change_rms"] = dict(vp=0.1, vs=0.05)
    result = b3s2.assess(RULES, a)
    assert result["R9"]["expectation_held"] is False
    assert result["qualification"]["verdict"] == "met"


# --- metrics on a small synthetic grid with the frozen geometry rules -------

def small_rules():
    rules = copy.deepcopy(RULES)
    rules["grid"] = dict(rules["grid"], nx=40, ny=30)
    rules["mask_columns"], rules["mask_rows"] = (3, 38), (3, 28)
    rules["bands"] = {"upper_0_1km": [3, 10], "middle_1_2km": [11, 20], "lower_below_2km": [21, 28]}
    rules["training_x_m"] = (100.0,)
    rules["source_depth_m"], rules["receiver_depth_m"] = 50.0, 50.0
    rules["near_source_m"], rules["near_receiver_m"] = 60.0, 20.0
    return rules


def test_model_errors_use_mask_and_band():
    rules = small_rules(); truth = {f: np.full((40, 30), 2.0) for f in ("vp", "vs")}
    model = {f: truth[f].copy() for f in truth}
    model["vs"][:, 21:28] = 3.0          # rows 22..28: inside the lower band only
    model["vs"][0, :] = 99.0             # column 1: outside the mask
    e = b3s2.model_errors(model, truth, rules)
    assert e["vs"]["upper_0_1km"] == 0.0 and e["vs"]["middle_1_2km"] == 0.0
    assert e["vs"]["lower_below_2km"] == pytest.approx(np.sqrt(7 / 8) * 0.5)


def test_update_energy_share_excludes_the_near_zone():
    rules = small_rules(); zone = b3s2.near_zone(rules)
    # receiver row band |y - 50| <= 20 m: rows 3..7 (y = 30..70 m)
    assert zone[20, 2:7].all() and not zone[20, 7]
    # source at x = 100 m (column 10), depth 50 m: radius 60 m
    assert zone[9, 10] and not zone[20, 15]
    start = np.full((40, 30), 1000.0); final = start.copy()
    final[20, 15] += 3.0                 # outside the near zone
    final[9, 8] += 4.0                   # inside (receiver band and source disc)
    assert b3s2.update_energy_share(start, final, rules) == pytest.approx(9 / 25)


# --- S-4: run status from synthetic case directories ------------------------

def write_run(case, *, returncode=0, stop_reason=None, rows=75, last_model=True,
              run_json=True, stdout=True):
    (case / "model").mkdir(parents=True)
    if stdout:
        (case / "stdout.log").write_text("")
    if run_json:
        (case / "run.json").write_text(b3s2.json.dumps(dict(returncode=returncode,
                                                             stop_reason=stop_reason)))
    (case / "misfit.log").write_text("".join("row\n" for _ in range(rows)))
    if last_model:
        (case / "model" / "inverted_stage_3_it_25.vs").write_bytes(b"")
    return case


@pytest.mark.parametrize("name,settings,status", [
    ("complete", {}, "complete"),
    ("never_started", dict(run_json=False, stdout=False), "not_run"),
    ("harness_ended", dict(run_json=False), "harness_abort"),
    ("time_limit", dict(stop_reason="wall budget 100 s", returncode=-15), "external_stop"),
    ("memory_limit", dict(stop_reason="host RSS budget 40 GiB", returncode=-15), "external_stop"),
    ("rows_missing", dict(rows=74), "error_exit"),
    ("rows_extra", dict(rows=76), "error_exit"),
    ("last_model_missing", dict(last_model=False), "error_exit"),
    ("solver_error", dict(returncode=1, rows=30, last_model=False), "error_exit"),
    # criteria rev. 5 (S-1): completeness is decided by models and rows
    ("complete_nonzero_code", dict(returncode=1), "complete"),
    ("incomplete_zero_code", dict(returncode=0, rows=50), "error_exit"),
    ("limit_stop_with_all_files", dict(stop_reason="wall budget 100 s", returncode=0),
     "external_stop"),
])
def test_run_status(tmp_path, name, settings, status):
    case = write_run(tmp_path / name, **settings)
    assert b3s2.run_status(case, RULES) == status


def test_nonzero_code_after_complete_run_is_reported(tmp_path):
    case = write_run(tmp_path / "late_error", returncode=1)
    (case / "stderr.log").write_text("ok\nmpiexec has exited due to process rank 0\n")
    assert "nonzero return code" in RULES["complete_rule"]
    assert b3s2.run_status(case, RULES) == "complete"
    report = b3s2.run_report(case)
    assert report["returncode"] == 1 and "exited" in report["cause"]
    assert b3s2.run_report(write_run(tmp_path / "fine"))["cause"] is None


def test_cause_is_the_run_time_error_not_a_file_name(tmp_path):
    """P-2b.1: the source-signal file name is no cause; the DENISE message and
    the first CUDA failure are (logs as in the V2 and V2b sandbox runs)."""
    case = write_run(tmp_path / "v2", returncode=1, rows=30, last_model=False)
    (case / "stdout.log").write_text(
        " PE 0 outputs source time function in SU format to start/model_source_signal.0.su.shot5\n"
        "Message from PE 0\nR U N - T I M E  E R R O R: \n"
        "context destruction: CUDA PSV FD4/L1 failure during source energy destroy cudaFree at x.cu:2633\n"
        "...now exiting to system.\n")
    (case / "stderr.log").write_text(
        "CUDA PSV FD4/L1 failure during adjoint kernel launch at x.cu:920: cudaErrorUnknown\n"
        "CUDA PSV FD4/L1 failure during destroy cudaFree at x.cu:1092: cudaErrorUnknown\n"
        "MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD\n")
    cause = b3s2.run_report(case)["cause"]
    assert cause.startswith("context destruction: CUDA PSV FD4/L1 failure during source energy")
    assert "first CUDA failure: CUDA PSV FD4/L1 failure during adjoint kernel launch" in cause
    case = write_run(tmp_path / "v2b", returncode=1, rows=30, last_model=False)
    (case / "stdout.log").write_text(
        " PE 0 outputs source time function in SU format to start/model_source_signal.0.su.shot5\n"
        "Message from PE 0\nR U N - T I M E  E R R O R: \n"
        " Exact visco PSV line search found no strictly descending valid Trial. \n"
        "...now exiting to system.\n")
    assert b3s2.run_report(case)["cause"] == (
        "Exact visco PSV line search found no strictly descending valid Trial.")
    case = write_run(tmp_path / "silent", returncode=1, rows=30, last_model=False)
    (case / "stdout.log").write_text(" PE 0 outputs source time function to start/model_source_signal.0.su.shot2\n")
    assert b3s2.run_report(case)["cause"] == "not recognisable from the logs"


@pytest.mark.parametrize("status", ["not_run", "harness_abort", "error_exit", "external_stop"])
def test_every_incomplete_status_of_d_is_an_abort(status):
    a = arms(); a["D"] = dict(status=status)
    assert b3s2.assess(RULES, a)["qualification"]["verdict"] == "missed"


# --- H-a: comparable runs ----------------------------------------------------

def runs(tmp_path, entries, monkeypatch):
    for name, info in entries.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(b3s2.json.dumps(info))
    monkeypatch.setattr(b3s2, "CRITERIA", tmp_path / "criteria.json")
    (tmp_path / "criteria.json").write_text("{}")
    return b3s2.sha(tmp_path / "criteria.json")


def run_info(criteria, **changes):
    info = dict(binary="/x/bin/denise_cuda", binary_sha256="b1", criteria_sha256=criteria,
                harness_sha256="h1", segments=8)
    info.update(changes)
    return info


def test_identical_runs_pass(tmp_path, monkeypatch):
    criteria = runs(tmp_path, {}, monkeypatch)
    for name in ("arm-C", "arm-D", "eval-start-stage1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(b3s2.json.dumps(run_info(criteria)))
    cpu = tmp_path / "cpu-four-D"; cpu.mkdir()
    (cpu / "run.json").write_text(b3s2.json.dumps(
        run_info(criteria, binary="/x/bin/denise", binary_sha256="c1")))
    identity = b3s2.check_run_identity(tmp_path)
    assert identity["binary_sha256:denise_cuda"] == "b1" and identity["segments"] == "8"


@pytest.mark.parametrize("change", [dict(binary_sha256="b2"), dict(harness_sha256="h2"),
                                    dict(segments=16), dict(criteria_sha256="old")])
def test_mixed_runs_are_rejected(tmp_path, monkeypatch, change):
    criteria = runs(tmp_path, {}, monkeypatch)
    for name, extra in (("arm-C", {}), ("arm-D", change)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(b3s2.json.dumps(run_info(criteria, **extra)))
    with pytest.raises(SystemExit):
        b3s2.check_run_identity(tmp_path)


# --- S-2/S-3: calibration arithmetic -----------------------------------------

def test_calibration_summary_uses_stepmax_plus_one_trials():
    s = b3s2.calibration_summary(RULES, t1=400.0, t2=700.0, trials2=2, forward7=70.0,
                                 j_start=1.0, j_truth=5e-7, peak_rss_bytes=35 * 1024 ** 3)
    f5 = 70.0 * 5 / 7
    assert s["timing"]["max_trials"] == RULES["stepmax"] + 1 == 7
    assert s["timing"]["gradient_seconds_estimate"] == pytest.approx(300.0 - 2 * f5)
    assert s["timing"]["arm_worst_case_seconds"] == pytest.approx(400.0 + 74 * (300.0 - 2 * f5 + 7 * f5))
    assert s["proposal"]["arm_wall_seconds"] == pytest.approx(1.5 * s["timing"]["arm_worst_case_seconds"])
    assert s["truth_check"]["passed"] and s["truth_check"]["limit"] == 1e-6
    bad = b3s2.calibration_summary(RULES, t1=400.0, t2=700.0, trials2=2, forward7=70.0,
                                   j_start=1.0, j_truth=2e-6, peak_rss_bytes=1)
    assert not bad["truth_check"]["passed"]
