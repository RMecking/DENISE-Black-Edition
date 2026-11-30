"""PSV-P-2c: decision rules of the initial step and the named stage ends
(docs/psv_p2c.md 2, 3).

``src/PSV/visco_psv_exact_linesearch.c`` is driven through a C harness
without wave propagation.  The expected values are written down from the
rules in the document, not computed with the unit.  The adaptive branch
calls the unchanged SH rule ``visco_sh_exact_initial_alpha``
(docs/sh_precond_01_contract.md 2.5), which is linked in as it is.
"""
from __future__ import annotations
from pathlib import Path
import shutil
import subprocess
import numpy as np
import pytest

RUNNING, CONVERGED, MAX_ITERATIONS, STATIONARY, LINESEARCH_FAILED, NUMERICAL_ERROR = range(6)
(NONE, NO_DESCENT, ARMIJO, VPVS, NO_VALID_TRIAL, NO_STEP, ALL_BLOCKED,
 NONFINITE) = range(8)


@pytest.fixture(scope="module")
def harness(tmp_path_factory, repository_root: Path) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler, "mpicc is required for the PSV-P-2c rule harness (the SH rule includes fd.h)"
    output = tmp_path_factory.mktemp("psv_p2c_rules") / "harness"
    run = subprocess.run(
        [compiler, "-std=c99", "-O2", "-fcommon", "-Wall", "-Wextra",
         "-I", str(repository_root / "include"),
         str(repository_root / "tests/utilities/psv_p2c_linesearch_harness.c"),
         str(repository_root / "src/PSV/visco_psv_exact_linesearch.c"),
         str(repository_root / "src/PSV/visco_psv_exact_bounds.c"),
         str(repository_root / "src/SH/visco_sh_exact_precond.c"),
         str(repository_root / "src/SH/visco_sh_exact_step_scaling.c"),
         "-o", str(output), "-lm"],
        cwd=repository_root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert run.returncode == 0, run.stdout
    return output


def call(harness: Path, lines):
    run = subprocess.run([str(harness)], input="".join(f"{l}\n" for l in lines),
                         text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert run.returncode == 0, run.stderr
    out = run.stdout.splitlines()
    assert len(out) == len(lines)
    return out


def f32(x: float) -> float:
    return float(np.float32(x))


def test_switch_off_is_the_p2b_start_bitwise(harness):
    """adaptive = 0: (double)EPS_SCALE for EPS_SCALE > 0, else 0.01, whatever
    the iteration, the factor and the previous alpha."""
    cases = [((0.01, 0, 2.0, 1, 0.0), f32(0.01)), ((0.01, 0, 2.0, 7, 0.0025), f32(0.01)),
             ((0.08, 0, 3.0, 4, 1e-9), f32(0.08)), ((0.0, 0, 2.0, 3, 0.005), 0.01),
             ((-1.0, 0, 2.0, 1, 0.005), 0.01), ((0.3, 0, 0.5, 2, 0.1), f32(0.3))]
    out = call(harness, [f"alpha {e!r} {a} {c!r} {i} {p!r}" for (e, a, c, i, p), _ in cases])
    assert [float(x) for x in out] == [v for _, v in cases]


def test_adaptive_rule_of_the_sh_contract(harness):
    """adaptive = 1: EPS_SCALE in iteration 1 and for a non-positive or
    non-finite previous alpha, else min(EPS_SCALE, FP32(factor * previous))."""
    eps = f32(0.08)
    cases = [((0.08, 1, 2.0, 1, 0.01), eps),                 # first iteration of a stage
             ((0.08, 1, 2.0, 2, 0.0), eps),                  # no history
             ((0.08, 1, 2.0, 2, -0.01), eps),
             ((0.08, 1, 2.0, 2, float("nan")), eps),
             ((0.08, 1, 2.0, 2, float("inf")), eps),
             ((0.08, 1, 2.0, 2, f32(0.08)), eps),            # factor * prev > eps: capped
             ((0.08, 1, 2.0, 2, f32(0.04)), eps),            # = eps exactly
             ((0.08, 1, 2.0, 2, f32(0.08) / 4), f32(0.08) / 2),   # min branch
             ((0.08, 1, 2.0, 9, f32(0.08) / 64), f32(0.08) / 32),
             ((0.08, 1, 1.0, 3, f32(0.08) / 8), f32(0.08) / 8),   # factor 1: no growth
             ((0.08, 1, 3.0, 3, f32(0.08) / 8), f32(3.0 * (f32(0.08) / 8))),
             ((0.01, 1, 2.0, 5, f32(0.01) / 2), f32(0.01))]
    out = call(harness, [f"alpha {e!r} {a} {c!r} {i} {p!r}" for (e, a, c, i, p), _ in cases])
    assert [float(x) for x in out] == [v for _, v in cases]


def test_failure_state_and_subcase(harness):
    """Order of the P-2b messages: every trial vp/vs-invalid first, then the
    bounds reason; stationary is its own state, not a failure."""
    cases = [((4, 4, 0, 0, 0), (LINESEARCH_FAILED, VPVS)),
             ((1, 1, 0, 0, 0), (LINESEARCH_FAILED, VPVS)),
             ((3, 4, 0, 0, 0), (LINESEARCH_FAILED, NO_VALID_TRIAL)),
             ((0, 4, 0, 0, 0), (LINESEARCH_FAILED, NO_VALID_TRIAL)),
             ((0, 0, 0, 0, 0), (LINESEARCH_FAILED, NO_VALID_TRIAL)),
             ((0, 4, 4, 0, 0), (STATIONARY, NO_STEP)),
             ((1, 4, 3, 0, 0), (STATIONARY, NO_STEP)),
             ((0, 4, 4, 2, 0), (LINESEARCH_FAILED, NO_DESCENT)),
             ((0, 4, 4, 4, 1), (LINESEARCH_FAILED, ARMIJO)),
             ((2, 7, 5, 5, 5), (LINESEARCH_FAILED, ARMIJO))]
    out = call(harness, [f"failure {v} {t} {a} {m} {d}" for (v, t, a, m, d), _ in cases])
    assert [tuple(int(x) for x in line.split()) for line in out] == [e for _, e in cases]


def test_only_record_137_continues_and_only_for_two_states(harness):
    lines, expected = [], []
    for state in range(6):
        for flag in (0, 1):
            lines.append(f"continues {state} {flag}")
            expected.append(int(flag == 1 and state in (STATIONARY, LINESEARCH_FAILED)))
    assert [int(x) for x in call(harness, lines)] == expected


def test_failure_states_are_never_success(harness):
    out = call(harness, [f"failed {s}" for s in range(6)])
    assert [int(x) for x in out] == [0, 0, 0, 0, 1, 1]


def test_names(harness):
    assert call(harness, [f"state {s}" for s in range(7)]) == [
        "RUNNING", "CONVERGED", "MAX_ITERATIONS", "STATIONARY", "LINESEARCH_FAILED",
        "NUMERICAL_ERROR", "UNKNOWN"]
    assert call(harness, [f"stop {s}" for s in range(9)]) == [
        "none", "no_descent", "armijo", "vpvs", "no_valid_trial", "no_step",
        "all_blocked", "nonfinite", "unknown"]
