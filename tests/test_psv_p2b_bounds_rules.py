"""PSV-P-2b: decision rules of the projected line search (docs/psv_p2b.md 3, 4).

``src/PSV/visco_psv_exact_bounds.c`` is driven through a C harness without
wave propagation. The expected values are written down from the rules in
the document, not computed with the unit.
"""
from __future__ import annotations
from pathlib import Path
import math
import shutil
import subprocess
import numpy as np
import pytest

NO_STEP, NOT_DESCENDING, EVALUATE = 0, 1, 2
FAIL_INVALID, FAIL_STATIONARY, FAIL_NO_DESCENT, FAIL_ARMIJO = 0, 1, 2, 3


@pytest.fixture(scope="module")
def harness(tmp_path_factory, repository_root: Path) -> Path:
    compiler = shutil.which("cc") or shutil.which("gcc")
    assert compiler, "a C compiler is required for the PSV-P-2b rule harness"
    output = tmp_path_factory.mktemp("psv_p2b_bounds") / "harness"
    run = subprocess.run(
        [compiler, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
         "-I", str(repository_root / "include"),
         str(repository_root / "tests/utilities/psv_p2b_bounds_harness.c"),
         str(repository_root / "src/PSV/visco_psv_exact_bounds.c"),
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


def test_armijo_constant(harness):
    assert float(call(harness, ["c1"])[0]) == 1.0e-4


def test_projection_clamps_to_the_fp32_bounds_and_counts(harness):
    low, high = float(np.float32(1500.3)), float(np.float32(4200.7))
    cases = [(1000.0, low, 1), (1500.0, low, 1), (low, low, 0), (3000.0, 3000.0, 0),
             (high, high, 0), (4300.0, high, 1), (1.0e30, high, 1)]
    out = call(harness, [f"project {v!r} 1500.3 4200.7" for v, _, _ in cases])
    for (value, expected, clamped), line in zip(cases, out):
        result, count = line.split()
        assert float(result) == expected, value
        assert int(count) == clamped, value


def test_trial_outcome(harness):
    cases = [((0, -1.0), NO_STEP), ((0, 1.0), NO_STEP), ((-3, -1.0), NO_STEP),
             ((5, 0.0), NOT_DESCENDING), ((5, 2.0), NOT_DESCENDING),
             ((5, "nan"), NOT_DESCENDING), ((5, "-inf"), NOT_DESCENDING),
             ((1, -1e-300), EVALUATE), ((5, -3.5), EVALUATE)]
    out = call(harness, [f"trial {c} {g}" for (c, g), _ in cases])
    assert [int(x) for x in out] == [e for _, e in cases]


def test_armijo_acceptance_on_the_executed_step(harness):
    j0, gts = 10.0, -2.0
    bound = j0 + 1.0e-4 * gts                       # 9.9998
    cases = [(bound, 1), (math.nextafter(bound, 0.0), 1),
             (math.nextafter(bound, 20.0), 0),
             (9.99999, 0),                             # strict decrease, not sufficient
             (j0, 0), ("nan", 0), ("inf", 0), (0.0, 1)]
    out = call(harness, [f"accept {j!r} {j0!r} {gts!r}" if not isinstance(j, str)
                         else f"accept {j} {j0!r} {gts!r}" for j, _ in cases])
    assert [int(x) for x in out] == [e for _, e in cases]


def test_failure_reason_is_distinct(harness):
    cases = [((0, 0, 0), FAIL_INVALID), ((3, 0, 0), FAIL_STATIONARY),
             ((3, 2, 0), FAIL_NO_DESCENT), ((3, 2, 1), FAIL_ARMIJO),
             ((7, 7, 7), FAIL_ARMIJO)]
    out = call(harness, [f"failure {a} {b} {c}" for (a, b, c), _ in cases])
    assert [int(x) for x in out] == [e for _, e in cases]


def test_blocked_cells(harness):
    """Blocked: at the lower bound with g > 0 (the step -alpha p goes down),
    at the upper bound with g < 0. Interior cells and cells whose gradient
    points inward are free."""
    cases = [((1500, 1500, 4000, 1.0), 1), ((1500, 1500, 4000, -1.0), 0),
             ((1500, 1500, 4000, 0.0), 0), ((4000, 1500, 4000, -1.0), 1),
             ((4000, 1500, 4000, 1.0), 0), ((4000, 1500, 4000, 0.0), 0),
             ((2500, 1500, 4000, 1.0), 0), ((2500, 1500, 4000, -1.0), 0),
             ((1400, 1500, 4000, 1.0), 1), ((4100, 1500, 4000, -1.0), 1)]
    out = call(harness, [f"blocked {v} {l} {h} {g}" for (v, l, h, g), _ in cases])
    assert [int(x) for x in out] == [e for _, e in cases]


# H-1 (Owner decision 2026-11-27): vp > 0, vs > 0 and vp/vs > 2/sqrt(3).
# 2/sqrt(3) * 1000 = 1154.7005383792515290..., written down here as a
# decimal; the FP32 neighbours of that value decide the strict comparison.
VPVS_1000 = 1154.7005383792515290


def test_vpvs_admissibility(harness):
    above = float(np.nextafter(np.float32(VPVS_1000), np.float32(2000.0)))
    below = float(np.nextafter(np.float32(VPVS_1000), np.float32(0.0)))
    nearest = float(np.float32(VPVS_1000))
    assert below < VPVS_1000 < above
    cases = [((2900.0, 1550.0), 1), ((above, 1000.0), 1), ((below, 1000.0), 0),
             ((nearest, 1000.0), int(nearest > VPVS_1000)),
             ((1155.0, 1000.0), 1), ((1154.7, 1000.0), 0), ((1000.0, 1000.0), 0),
             ((2.0 * above, 2000.0), 1), ((2.0 * below, 2000.0), 0),
             ((1500.0, 0.0), 0), ((0.0, 0.0), 0), ((0.0, 1000.0), 0),
             ((-1200.0, -1000.0), 0), ((1500.0, -1.0), 0),
             (("nan", 1000.0), 0), ((1500.0, "nan"), 0),
             (("inf", 1000.0), 0), ((1.0e-30, 1.0e-31), 1), ((1.0e30, 1.0e29), 1)]
    out = call(harness, [f"admissible {vp} {vs}" for (vp, vs), _ in cases])
    assert [int(x) for x in out] == [e for _, e in cases]
