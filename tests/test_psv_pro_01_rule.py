"""PSV-PRO-01: stage end by stagnation in the exact visco-PSV FWI
(docs/psv_p2c.md 3a, Owner decisions E1-E4 of 2026-12-16).

``visco_psv_exact_pro_stagnated`` in ``src/PSV/visco_psv_exact_linesearch.c``
is driven through a C harness without wave propagation.  The expected
decisions are written down from the rule, not computed with the unit:

* the stage ends after iteration k if PRO > 0, k > MIN_ITER, k >= 3, J(k)
  and J(k-2) are recorded and finite, J(k-2) != 0, and
  (J(k-2) - J(k)) / |J(k-2)| <= PRO;
* the decrease is signed (E2): an increase of J ends the stage;
* PRO <= 0 switches the rule off (E3).
"""
from __future__ import annotations
from pathlib import Path
import math
import shutil
import subprocess
import numpy as np
import pytest


@pytest.fixture(scope="module")
def harness(tmp_path_factory, repository_root: Path) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler, "mpicc is required for the PSV-PRO-01 rule harness (the SH rule includes fd.h)"
    output = tmp_path_factory.mktemp("psv_pro_rule") / "harness"
    run = subprocess.run(
        [compiler, "-std=c99", "-O2", "-fcommon", "-Wall", "-Wextra",
         "-I", str(repository_root / "include"),
         str(repository_root / "tests/utilities/psv_pro_rule_harness.c"),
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


def check(harness, pro, min_iter, values):
    line = f"check {pro!r} {min_iter} {len(values)} " + " ".join(str(v) for v in values)
    stop, decrease = call(harness, [line])[0].split()
    return int(stop), float(decrease)


def stage(harness, pro, min_iter, values):
    line = f"stage {pro!r} {min_iter} " + " ".join(str(v) for v in values)
    return int(call(harness, [line])[0])


def test_stagnation_at_the_third_iteration(harness):
    # (100 - 96) / 100 = 0.04 <= 0.05
    assert check(harness, 0.05, 0, [100.0, 98.0, 96.0]) == (1, (100.0 - 96.0) / 100.0)
    assert stage(harness, 0.05, 0, [100.0, 98.0, 96.0, 95.0]) == 3
    # (100 - 80) / 100 = 0.2 > 0.05: the stage goes on
    assert check(harness, 0.05, 0, [100.0, 90.0, 80.0]) == (0, (100.0 - 80.0) / 100.0)


def test_later_stagnation_in_a_falling_sequence(harness):
    # k=3: 0.2, k=4: (90-79)/90 = 0.122, k=5: (80-78)/80 = 0.025 <= 0.05
    assert stage(harness, 0.05, 0, [100.0, 90.0, 80.0, 79.0, 78.0, 77.9]) == 5


def test_never_before_the_third_iteration(harness):
    """Owner decision 2: at least three iterations per stage, whatever MIN_ITER."""
    for min_iter in (0, 1, 2):
        for values in ([100.0], [100.0, 100.0]):
            stop, decrease = check(harness, 0.5, min_iter, values)
            assert stop == 0 and math.isnan(decrease)
        assert stage(harness, 0.5, min_iter, [100.0, 100.0, 100.0]) == 3


def test_min_iter_delays_the_rule(harness):
    """The rule is not evaluated for k <= MIN_ITER; earliest end MIN_ITER + 1."""
    stop, decrease = check(harness, 0.05, 3, [100.0, 98.0, 96.0])
    assert stop == 0 and math.isnan(decrease)
    # k=4: (98 - 95) / 98 <= 0.05
    assert stage(harness, 0.05, 3, [100.0, 98.0, 96.0, 95.0, 94.0]) == 4
    assert stage(harness, 0.05, 5, [100.0] * 8) == 6
    # MIN_ITER >= ITERMAX (R8, B3 ladders): the rule never acts in the stage
    assert stage(harness, 0.05, 20, [100.0] * 20) == 0


def test_increase_ends_the_stage_signed(harness):
    """E2: signed decrease.  (100 - 105) / 100 = -0.05 <= 0.01 ends the stage;
    with the absolute value of the SH helper (0.05 > 0.01) it would not."""
    assert check(harness, 0.01, 0, [100.0, 90.0, 105.0]) == (1, (100.0 - 105.0) / 100.0)
    assert stage(harness, 0.01, 0, [100.0, 90.0, 105.0]) == 3


def test_threshold_is_inclusive(harness):
    # 0.5 is exact in FP32 and FP64: (100 - 50) / 100 = 0.5 <= 0.5
    assert check(harness, 0.5, 0, [100.0, 70.0, 50.0]) == (1, 0.5)
    stop, decrease = check(harness, 0.5, 0, [100.0, 70.0, 49.0])
    assert stop == 0 and decrease == (100.0 - 49.0) / 100.0


def test_pro_is_compared_as_the_fp32_input(harness):
    """PRO is read as float; 0.01f is slightly below 0.01, so a decrease of
    exactly 0.01 in double does not end the stage."""
    assert float(np.float32(0.01)) < 0.01
    stop, decrease = check(harness, 0.01, 0, [100.0, 99.5, 99.0])
    assert decrease == (100.0 - 99.0) / 100.0 and stop == 0
    assert check(harness, 0.01, 0, [100.0, 99.5, 99.1])[0] == 1


def test_pro_zero_or_negative_switches_the_rule_off(harness):
    """E3: PRO <= 0 means rule off, even for an exactly constant J."""
    for pro in (0.0, -0.0, -0.1, float("nan")):
        stop, decrease = check(harness, pro, 0, [100.0, 100.0, 100.0])
        assert stop == 0 and math.isnan(decrease)
        assert stage(harness, pro, 0, [100.0] * 10) == 0


def test_zero_old_objective_is_no_end(harness):
    stop, decrease = check(harness, 0.5, 0, [0.0, 1.0, 0.0])
    assert stop == 0 and math.isnan(decrease)
    # J(1) = 0 with J(3) > 0: (0 - 1) / 0 would be -inf <= PRO and end the
    # stage if the J(k-2) != 0 guard were missing (review H2)
    stop, decrease = check(harness, 0.5, 0, [0.0, 1.0, 1.0])
    assert stop == 0 and math.isnan(decrease)
    assert stage(harness, 0.5, 0, [0.0, 1.0, 1.0]) == 0


def test_non_finite_values_are_no_end(harness):
    for values in (["nan", 1.0, 1.0], [1.0, 1.0, "nan"], ["inf", 1.0, 1.0], [1.0, 1.0, "inf"]):
        stop, decrease = check(harness, 0.5, 0, values)
        assert stop == 0 and math.isnan(decrease)


def test_missing_entries(harness):
    """No J(k) (e.g. after a failed line search) or no J(k-2): no end."""
    stop, decrease = check(harness, 0.05, 0, [100.0, 99.0, "-"])
    assert stop == 0 and math.isnan(decrease)
    stop, decrease = check(harness, 0.05, 0, ["-", 100.0, 99.0])
    assert stop == 0 and math.isnan(decrease)
    # J(k-1) is not used: (100 - 99) / 100 = 0.01 <= 0.05
    assert check(harness, 0.05, 0, [100.0, "-", 99.0]) == (1, (100.0 - 99.0) / 100.0)
    # k=3 has no J(1); k=4: (100 - 98.9) / 100 <= 0.05
    assert stage(harness, 0.05, 0, ["-", 100.0, 99.0, 98.9]) == 4


def test_uses_only_k_and_k_minus_2_in_a_long_stage(harness):
    """The three-slot history keeps k and k-2 after many iterations."""
    values = [1000.0 / (1.0 + i) for i in range(9)] + [1000.0 / 8.0 * 0.999]
    # k=10: J(8) = 125, J(10) = 124.875 -> (125 - 124.875) / 125 = 0.001
    stop, decrease = check(harness, 0.002, 0, values)
    assert stop == 1 and decrease == (values[7] - values[9]) / values[7]
    # every earlier step falls by more than 0.2 over two iterations
    assert stage(harness, 0.002, 0, values) == 10
