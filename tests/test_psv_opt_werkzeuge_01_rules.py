"""PSV-OPT-WERKZEUGE-01: pure helpers of the optimizer tools
(docs/psv_opt_werkzeuge_01.md).

``src/PSV/visco_psv_exact_opt_tools.c`` is driven through a C harness
without MPI or wave propagation.  Expected values are written down from the
formulas of the document (W1 depth weight, W2 receiver-line term, W3
parabola and search rules), not computed with the unit.
"""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

BACKTRACK, ENLARGE, PARABOLA, DONE = range(4)


@pytest.fixture(scope="module")
def harness(tmp_path_factory, repository_root: Path) -> Path:
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("mpicc")
    assert compiler, "a C compiler is required for the PSV-OPT-WERKZEUGE-01 harness"
    output = tmp_path_factory.mktemp("psv_opt_werkzeuge_01") / "harness"
    run = subprocess.run(
        [compiler, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
         "-I", str(repository_root / "include"),
         str(repository_root / "tests/utilities/psv_opt_werkzeuge_01_harness.c"),
         str(repository_root / "src/PSV/visco_psv_exact_opt_tools.c"),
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


def h(x: float) -> str:
    return float(x).hex()


def f32(x: float) -> float:
    return float(np.float32(x))


def ulp32(x: float) -> float:
    return float(np.spacing(np.float32(abs(x))))


# ---- W1 -------------------------------------------------------------------

def topo_reference(z, length, floor, exponent, clip):
    """SH topography taper T and depth gain G, both stored as float, product
    in double (docs/sh_precond_topo_01_contract.md 5/5a)."""
    if z >= length:
        taper = 1.0
    else:
        s = math.sin(math.pi * z / (2.0 * length))
        taper = floor + (1.0 - floor) * s * s
    taper = f32(taper)
    if exponent == 0.0:
        return taper
    gain = 1.0 if z <= length else f32((min(z, clip) / length) ** exponent)
    return f32(taper * gain)


W1_CASES = [(z, 100.0, 0.1, p, 400.0) for p in (0.0, 1.0, 2.0)
            for z in (0.0, 10.0, 20.0, 50.0, 80.0, 99.0, 100.0, 120.0, 260.0, 400.0, 1000.0)]


def test_depth_weight_matches_closed_form(harness):
    out = call(harness, [f"topo {h(z)} {h(L)} {h(f)} {h(p)} {h(c)}" for z, L, f, p, c in W1_CASES])
    for (z, L, f, p, c), got in zip(W1_CASES, out):
        expected = topo_reference(z, L, f, p, c)
        assert abs(float.fromhex(got) - expected) <= ulp32(expected), (z, p, got, expected)


def test_depth_weight_shape(harness):
    """Damped, not masked: W(0) = f > 0; W = 1 from z = L on for p = 0;
    the legacy exponent 2 gives (z/L)^2 below L, constant beyond the clip."""
    out = call(harness, [f"topo {h(z)} {h(L)} {h(f)} {h(p)} {h(c)}" for z, L, f, p, c in W1_CASES])
    got = {(z, p): float.fromhex(v) for (z, _, _, p, _), v in zip(W1_CASES, out)}
    for p in (0.0, 1.0, 2.0):
        assert got[(0.0, p)] == f32(0.1)
        values = [got[(z, p)] for z, *_ in W1_CASES if _[2] == p]
        assert values == sorted(values)                      # monotone in depth
    assert got[(120.0, 0.0)] == 1.0 and got[(1000.0, 0.0)] == 1.0
    assert got[(260.0, 2.0)] == pytest.approx(2.6 ** 2, rel=1e-6)
    assert got[(400.0, 2.0)] == got[(1000.0, 2.0)] == pytest.approx(16.0, rel=1e-6)


@pytest.mark.parametrize("args", [(-1.0, 100.0, 0.1, 0.0, 0.0), (0.0, 0.0, 0.1, 0.0, 0.0),
                                  (0.0, 100.0, 0.0, 0.0, 0.0), (0.0, 100.0, 1.0, 0.0, 0.0),
                                  (0.0, 100.0, 0.1, -1.0, 0.0), (0.0, 100.0, 0.1, 2.0, 50.0),
                                  (float("nan"), 100.0, 0.1, 0.0, 0.0),
                                  (0.0, 100.0, 0.1, 2.0, float("inf"))])
def test_depth_weight_rejects_invalid_arguments(harness, args):
    assert float.fromhex(call(harness, ["topo " + " ".join(h(a) for a in args)])[0]) == -1.0


# ---- W2 -------------------------------------------------------------------

def test_receiver_line_term_matches_closed_form(harness):
    cases = [(gi, gj, 20.0, 180.0) for gi in (1, 20, 100, 180, 200) for gj in (1, 5, 24, 80)]
    out = call(harness, [f"line {i} {j} {h(a)} {h(b)}" for i, j, a, b in cases])
    for (i, j, a, b), got in zip(cases, out):
        expected = f32(math.asinh((b - i) / j) - math.asinh((a - i) / j))
        assert expected > 0.0
        assert abs(float.fromhex(got) - expected) <= ulp32(expected), (i, j)


# ---- W3: parabola ----------------------------------------------------------

@pytest.mark.parametrize("c,m,d,xs", [(3.0, 1.5, 5.0, (0.5, 1.0, 2.0)),
                                      (0.25, 0.3, 1.0, (0.0, 0.5, 1.0)),
                                      (1e4, 0.0123, 2.0, (0.005, 0.01, 0.04))])
def test_vertex_of_an_analytic_quadratic(harness, c, m, d, xs):
    f = [c * (x - m) ** 2 + d for x in xs]
    out = call(harness, ["vertex " + " ".join(h(v) for pair in zip(xs, f) for v in pair)])
    assert out[0].startswith("ok ")
    got = float.fromhex(out[0][3:])
    assert got == f32(got) and got == pytest.approx(m, rel=1e-7)   # binary32 step


@pytest.mark.parametrize("points", [
    ((0.0, 1.0), (1.0, 2.0), (2.0, 1.0)),       # concave
    ((0.0, 1.0), (1.0, 1.0), (2.0, 1.0)),       # flat
    ((0.0, 3.0), (1.0, 2.0), (2.0, 1.5)),       # convex, vertex beyond x2
    ((0.0, 2.0), (1.0, 1.0), (2.0, 2.0)),       # vertex exactly at x1
    ((1.0, 1.0), (0.0, 0.0), (2.0, 4.0)),       # not sorted
    ((0.0, float("nan")), (1.0, 0.0), (2.0, 1.0)),
])
def test_vertex_rejections(harness, points):
    assert call(harness, ["vertex " + " ".join(h(v) for p in points for v in p)]) == ["no"]


# ---- W3: search rules -------------------------------------------------------

def run_search(harness, j0, factor, objective, start, trials=12, valid=lambda a: True):
    """Drive the state with J(alpha); acceptance J < j0 (the Armijo slope
    term is the caller's).  Returns the list of (alpha, line)."""
    lines = [f"begin {h(j0)} {h(factor)}"]
    alpha = start
    history = []
    for _ in range(trials):
        ev = valid(alpha)
        value = objective(alpha) if ev else 0.0
        acc = int(ev and value < j0)
        lines.append(f"trial {h(alpha)} {int(ev)} {h(value)} {acc}")
        out = call(harness, lines)
        history.append((alpha, out[-1]))
        if out[-1].startswith("end"):
            break
        alpha = float.fromhex(out[-1].split()[1])
    return history


def test_enlargement_brackets_and_the_vertex_is_taken(harness):
    J = lambda a: (a - 1.5) ** 2 + 5.0
    history = run_search(harness, J(0.0), 2.0, J, 0.25)
    alphas = [a for a, _ in history]
    assert alphas == [0.25, 0.5, 1.0, 2.0, pytest.approx(1.5, rel=1e-12)]
    assert history[3][1].split()[2] == str(PARABOLA)
    assert history[-1][1] == "end 4"        # the vertex trial is the best


def test_backtracking_then_parabola(harness):
    J = lambda a: (a - 0.3) ** 2 + 1.0
    history = run_search(harness, J(0.0), 2.0, J, 1.0)
    alphas = [a for a, _ in history]
    assert alphas == [1.0, 0.5, pytest.approx(0.3, rel=1e-7)]
    assert history[0][1].split()[2:] == [str(BACKTRACK), "-1"]
    assert history[-1][1] == "end 2"


def test_backtracking_without_objective_keeps_the_halved_step(harness):
    J = lambda a: (a - 0.3) ** 2 + 1.0
    history = run_search(harness, J(0.0), 2.0, J, 1.0, valid=lambda a: a < 1.0)
    assert [a for a, _ in history] == [1.0, 0.5]
    assert history[-1][1] == "end 1"


def test_enlargement_stops_at_an_invalid_trial(harness):
    J = lambda a: (a - 3.0) ** 2
    history = run_search(harness, J(0.0), 2.0, J, 0.5, valid=lambda a: a <= 1.0)
    assert [a for a, _ in history] == [0.5, 1.0, 2.0]
    assert history[-1][1] == "end 1"


def test_no_accepted_trial_halves_like_p2b(harness):
    J = lambda a: 10.0 + a
    history = run_search(harness, 10.0, 2.0, J, 1.0, trials=5)
    assert [a for a, _ in history] == [1.0, 0.5, 0.25, 0.125, 0.0625]
    assert all(line.split()[3] == "-1" for _, line in history)


def test_first_best_kept_on_ties(harness):
    """An enlarged trial with an equal objective ends the enlargement; the
    vertex trial (1.5) is not better either, so the first best is kept."""
    J = lambda a: 10.0 - min(a, 1.0)
    history = run_search(harness, 10.0, 2.0, J, 0.5)
    assert [a for a, _ in history] == [0.5, 1.0, 2.0, 1.5]
    assert history[-1][1] == "end 1"


def test_linear_objective_gives_no_vertex(harness):
    J = lambda a: 10.0 - a
    history = run_search(harness, 10.0, 2.0, J, 0.5, trials=4)
    assert [a for a, _ in history] == [0.5, 1.0, 2.0, 4.0]
    assert all(line.split()[2] == str(ENLARGE) for _, line in history)
