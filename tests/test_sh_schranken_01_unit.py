"""SH-SCHRANKEN-01, unit level (docs/sh_schranken_01_contract.md 7 and 8).

The production units (free cells, blocking, direction, L-BFGS, trial state,
projection, both line searches) are linked into
tests/utilities/sh_schranken_01_harness.c; only the objective is replaced.
The expected values come from this file and from the two independent
references sh_schranken_01_reference.py (exact KKT point) and
sh_lbfgs_01_reference.py (two-loop recursion).

G2   projection of single cells
G3   executed step and objective of the accepted trial
G4   L-BFGS direction with blocked cells
G5   cells at a bound
G6   small case with a known bounded minimum
G13  symmetry of the direction operator with fixed blocked cells
G14  line-search and stage-end rules
G15  seven faults put into copies of the sources are found
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from tests.utilities import sh_lbfgs_01_reference as lref
from tests.utilities import sh_schranken_01_reference as kkt

LOWER, UPPER = 200.0, 400.0
SOURCES = (
    "src/SH/visco_sh_exact_bounds.c", "src/SH/step_length_est_sh_visc_exact_bounds.c",
    "src/SH/visco_sh_exact_lbfgs.c", "src/SH/step_length_est_sh_visc_exact.c",
    "src/SH/visco_sh_exact_trial_state.c", "src/SH/visco_sh_exact_step_scaling.c",
    "src/SH/visco_sh_exact_precond.c", "src/SH/visco_sh_exact_spatfilter.c",
    "src/PSV/visco_psv_exact_bounds.c", "src/PSV/visco_psv_exact_linesearch.c",
    "src/q_parameterization.c", "src/calc_opt_step.c", "src/solvelin.c", "src/util.c",
)
HARNESS = "tests/utilities/sh_schranken_01_harness.c"
ENV = {**os.environ, "OMPI_MCA_rmaps_base_oversubscribe": "1"}


def f32(x) -> float:
    return float(np.float32(x))


def _build(root: Path, output: Path, replaced: dict | None = None) -> Path:
    compiler = shutil.which("mpicc")
    if compiler is None:
        pytest.skip("mpicc not available")
    objects = output.parent / "objects"
    objects.mkdir(exist_ok=True)

    def compile_one(name: str) -> str:
        changed = (replaced or {}).get(name)
        # one object per source; a changed copy gets its own
        target = (output.parent / f"{output.name}_{Path(name).stem}.o" if changed
                  else objects / f"{Path(name).stem}.o")
        if changed or not target.exists():
            done = subprocess.run([compiler, "-std=gnu99", "-O2", "-fcommon", "-w", "-I",
                                   str(root / "include"), "-c", str(changed or root / name),
                                   "-o", str(target)], text=True, capture_output=True)
            assert done.returncode == 0, done.stderr[-3000:]
        return str(target)

    with ThreadPoolExecutor(4) as pool:
        files = list(pool.map(compile_one, (HARNESS, *SOURCES)))
    run = subprocess.run([compiler, *files, "-o", str(output), "-lm"], text=True,
                         capture_output=True)
    assert run.returncode == 0, run.stderr[-3000:]
    return output


@pytest.fixture(scope="module")
def build_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("sh_schranken_unit")


@pytest.fixture(scope="module")
def harness(build_dir: Path, repository_root: Path) -> Path:
    return _build(repository_root, build_dir / "harness")


def _call(harness: Path, operation: str, case: Path, *args, ranks: int = 1,
          name: str = "out") -> list[list[str]]:
    out = case.parent / f"{case.stem}_{name}.txt"
    command = [str(harness), operation, str(case), str(out), *map(str, args)]
    if ranks > 1:
        mpi = shutil.which("mpirun")
        if mpi is None:
            pytest.skip("mpirun not available")
        command = [mpi, "--oversubscribe", "-n", str(ranks), *command]
    run = subprocess.run(command, text=True, capture_output=True, timeout=120, env=ENV)
    if run.returncode != 0:                  # not an AssertionError: see test_g15
        raise RuntimeError(run.stdout[-2000:] + run.stderr[-2000:])
    return [line.split() for line in out.read_text().splitlines()]


def _h(token: str) -> float:
    return float.fromhex(token)


def _write_case(path: Path, nx: int, ny: int, cells, *, eps: float = 0.02,
                scalefac: float = 2.0, stepmax: int = 8, memory: int = 5) -> Path:
    """cells: (mask, value, a, b, p) in reading order."""
    assert len(cells) == nx * ny
    lines = [f"{nx} {ny} {LOWER} {UPPER} {eps} {scalefac} {stepmax} {memory}"]
    lines += [f"{int(m)} {float(v)!r} {float(a)!r} {float(b)!r} {float(p)!r}"
              for m, v, a, b, p in cells]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def test_reference_is_the_frozen_one(repository_root: Path) -> None:
    """Contract 7: the reference was fixed before the production code."""
    contract = (repository_root / "docs/sh_schranken_01_contract.md").read_text(encoding="utf-8")
    raw = (repository_root / "tests/utilities/sh_schranken_01_reference.py").read_bytes()
    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    assert digest == "0f64555471818373d0a872783f8b9f988afc1c5d3c27fe2a608dc641787d0678"
    assert digest in contract


# ------------------------------------------------------------ G2, G3, G5

ALPHA = 0.5
BELOW, ABOVE = f32(np.nextafter(np.float32(200), np.float32(0))), \
    f32(np.nextafter(np.float32(400), np.float32(1000)))
# mask, base, step, raw gradient, expected trial, expected blocked, name
CELLS = [
    (1, 300.0, 10.0, 1.0, 295.0, 0, "inside"),
    (1, 300.0, 200.0, 1.0, 200.0, 0, "exactly onto the lower bound"),
    (1, 300.0, -200.0, -1.0, 400.0, 0, "exactly onto the upper bound"),
    (1, 300.0, 500.0, 1.0, 200.0, 0, "below: set to the bound"),
    (1, 300.0, -500.0, -1.0, 400.0, 0, "above: set to the bound"),
    (1, 200.0, 8.0, 2.0, 200.0, 1, "at the lower bound, outwards"),
    (1, 200.0, -8.0, -2.0, 204.0, 0, "at the lower bound, inwards"),
    (1, 400.0, -8.0, -2.0, 400.0, 1, "at the upper bound, outwards"),
    (1, 400.0, 8.0, 2.0, 396.0, 0, "at the upper bound, inwards"),
    (1, 200.0, 0.0, 0.0, 200.0, 0, "at the bound, no gradient"),
    (1, 200.0, 0.0, 2.0, 200.0, 1, "at the bound, outwards, step 0"),
    (0, 40.0, 0.0, 3.0, 40.0, 0, "fixed below the bounds"),
    (0, 900.0, 0.0, -3.0, 900.0, 0, "fixed above the bounds"),
    (0, 40.0, 30.0, 3.0, 40.0, 0, "fixed, although a step is there"),
    (0, 200.0, 5.0, 3.0, 200.0, 0, "fixed on the bound is not blocked"),
    (1, 250.0, 7.0, 0.3, f32(np.float32(250) - np.float32(3.5)), 0, "inside, small step"),
]


def _cells(harness: Path, tmp_path: Path, cells=CELLS, alpha=ALPHA, scaling=1):
    case = _write_case(tmp_path / "cells.txt", 4, len(cells) // 4,
                       [(m, v, a, b, 1.0) for m, v, a, b, *_ in cells])
    lines = _call(harness, "cells", case, alpha, scaling)
    return {row[0]: row[1:] for row in lines if row[0] != "cell"}, \
        [row[1:] for row in lines if row[0] == "cell"]


def test_g2_projection_of_single_cells(harness: Path, tmp_path: Path) -> None:
    _, rows = _cells(harness, tmp_path)
    for (mask, base, step, grad, trial, blocked, name), row in zip(CELLS, rows):
        assert _h(row[0]) == trial, name
        assert int(row[1]) == blocked, name
        assert _h(row[2]) == (0.0 if blocked else f32(grad)), name


def test_g2_start_cells_outside_the_bounds(harness: Path, tmp_path: Path) -> None:
    head, _ = _cells(harness, tmp_path)
    assert head["outside"][:3] == ["0", "0", "0"]
    cells = [list(c) for c in CELLS]
    cells[6][1], cells[9][1] = BELOW, ABOVE
    head, _ = _cells(harness, tmp_path, cells)
    # first cell in reading order: cell 7 -> column 3, row 2
    assert head["outside"][:3] == ["2", "3", "2"]
    assert _h(head["outside"][3]) == BELOW


def test_g3_g5_executed_step(harness: Path, tmp_path: Path) -> None:
    head, rows = _cells(harness, tmp_path)
    steps = [_h(r[0]) - c[1] for r, c in zip(rows, CELLS)]
    gts = math.fsum(f32(c[3]) * s for c, s in zip(CELLS, steps))
    assert _h(head["step"][0]) == pytest.approx(gts, rel=1e-15)
    assert int(head["step"][1]) == sum(s != 0.0 for s in steps)
    assert int(head["step"][2]) == 4          # two outside, two at the bound outwards
    assert head["step"][3] == "0" and head["again"][3] == "1"
    # G5: outward 0, inward possible
    named = {c[6]: s for c, s in zip(CELLS, steps)}
    assert named["at the lower bound, outwards"] == 0.0
    assert named["at the upper bound, outwards"] == 0.0
    assert named["at the lower bound, inwards"] == 4.0
    assert named["at the upper bound, inwards"] == -4.0
    free = [c for c in CELLS if c[0] == 1]
    assert [int(v) for v in head["counts"]] == [
        len(free), sum(c[5] for c in free),
        sum(1 for c in free if not c[5] and c[3] != 0.0),
        sum(c[1] <= LOWER for c in free), sum(c[1] >= UPPER for c in free)]
    # The old mode has no notion of a fixed cell; it resets every cell whose
    # step leads outside, here also the two fixed cells that carry a step.
    outside = [f32(np.float32(c[1]) - np.float32(ALPHA) * np.float32(c[2])) for c in CELLS]
    assert [int(v) for v in head["resets"]] == [
        sum(v < LOWER and c[2] != 0.0 for v, c in zip(outside, CELLS)),
        sum(v > UPPER and c[2] != 0.0 for v, c in zip(outside, CELLS))] == [4, 2]


@pytest.mark.parametrize("scaling", [1, 2])
def test_g5_norm_without_the_blocked_cells(harness: Path, tmp_path: Path, scaling: int) -> None:
    _, rows = _cells(harness, tmp_path, scaling=scaling)
    before = np.array([c[2] for c in CELLS if c[0] == 1], dtype=np.float64)
    after = np.array([_h(r[3]) for r, c in zip(rows, CELLS) if c[0] == 1])
    blocked = np.array([bool(c[5]) for c in CELLS if c[0] == 1])
    assert np.all(after[blocked] == 0.0)
    if scaling == 1:
        assert np.sqrt(np.mean(after[~blocked] ** 2)) == pytest.approx(
            np.sqrt(np.mean(before ** 2)), rel=1e-6)
    else:
        assert np.abs(after[~blocked]).max() == pytest.approx(np.abs(before).max(), rel=1e-6)
    ratio = after[~blocked & (before != 0.0)] / before[~blocked & (before != 0.0)]
    assert np.ptp(ratio) <= 1e-6 * ratio.max() and ratio.min() > 0.0


# ---------------------------------------------------------------- G6, G3, G4

FIELDS = ("base", "gradient", "blocked", "step", "model")


def _small_case(path: Path, *, metric: bool = False) -> tuple[Path, dict]:
    r = kkt.reference()
    nx, ny = r["nx"] + 2, r["ny"] + 2
    cells = []
    for y in range(ny):
        for x in range(nx):
            if 0 < x < nx - 1 and 0 < y < ny - 1:
                k = (y - 1) * r["nx"] + x - 1
                p = 0.6 + 0.4 * math.sin(0.7 * k) ** 2 if metric else 1.0
                cells.append((1, r["start"], r["a"][k], r["c"][k], f32(p)))
            else:
                cells.append((0, r["ring"], 0.0, 0.0, 1.0))
    r["cells"], r["shape"] = cells, (ny, nx)
    return _write_case(path, nx, ny, cells), r


def _optimise(harness: Path, case: Path, r: dict, *, new=1, lbfgs=1, smooth=0, scaling=1,
              iterations=60, px=1, py=1, name="out") -> dict:
    lines = _call(harness, "opt", case, new, lbfgs, smooth, scaling, iterations, px, py,
                  ranks=px * py, name=name)
    keys = ("alpha", "j0", "j", "gts", "blocked", "clamped", "changed", "forwards", "action",
            "pair", "pairs", "gamma", "descent")
    rows = []
    for line in lines:
        if line[0] == "iteration":
            values = [_h(v) if "x" in v or "nan" in v or "inf" in v else int(v)
                      for v in line[2:]]
            rows.append(dict(zip(keys, values)))
    end = [line[2:] for line in lines if line[0] == "end"]
    raw = np.fromfile(case.parent / f"{case.stem}_{name}.txt.bin", dtype="<f4")
    fields = raw.reshape(len(rows), len(FIELDS), *r["shape"])
    return {"rows": rows, "end": end, "raw": raw,
            **{f: fields[:, k] for k, f in enumerate(FIELDS)}}


def _common_checks(run: dict, r: dict) -> None:
    """Bounds, fixed ring, falling J, executed step (G3), blocked cells (G5)."""
    inner = np.zeros(r["shape"], bool)
    inner[1:-1, 1:-1] = True
    a = np.array([c[2] for c in r["cells"]]).reshape(r["shape"])
    c = np.array([f32(x[3]) for x in r["cells"]]).reshape(r["shape"])   # as the harness reads it

    def objective(m):
        m = m.astype(np.float64)
        d = 0.5 * np.sum((a * (m - c) ** 2)[inner])
        return d + 0.25 * (np.sum(np.diff(m[1:-1, 1:-1], axis=0) ** 2)
                           + np.sum(np.diff(m[1:-1, 1:-1], axis=1) ** 2))

    for k, row in enumerate(run["rows"]):
        base, model = run["base"][k], run["model"][k]
        assert np.all(model[~inner] == np.float32(r["ring"])), k
        assert model[inner].min() >= LOWER and model[inner].max() <= UPPER, k
        assert row["j"] < row["j0"], k
        if k:
            assert row["j0"] == run["rows"][k - 1]["j"], k
            assert np.array_equal(base, run["model"][k - 1]), k
        assert objective(model) == pytest.approx(row["j"], rel=1e-12)
        s = model.astype(np.float64) - base
        g = run["gradient"][k].astype(np.float64)
        assert row["gts"] == pytest.approx(math.fsum((g * s).ravel()), rel=1e-12), k
        assert row["j"] <= row["j0"] + 1.0e-4 * row["gts"] and row["gts"] < 0.0, k
        assert row["changed"] == np.count_nonzero(s), k
        want = inner & (((base <= LOWER) & (g > 0.0)) | ((base >= UPPER) & (g < 0.0)))
        assert np.array_equal(run["blocked"][k] == 1.0, want), k
        assert row["blocked"] == want.sum()
        assert np.all(run["step"][k][want] == 0.0) and np.all(s[want] == 0.0), k


def test_g6_small_case_reaches_the_bounded_minimum(harness: Path, tmp_path: Path) -> None:
    case, r = _small_case(tmp_path / "small.txt")
    run = _optimise(harness, case, r)
    _common_checks(run, r)
    model = run["model"][-1][1:-1, 1:-1].ravel().astype(np.float64)
    assert np.abs(model - np.array(r["solution"])).max() <= 0.2
    assert np.flatnonzero(model <= LOWER).tolist() == r["at_lower"]
    assert np.flatnonzero(model >= UPPER).tolist() == r["at_upper"]
    g = np.array([float(x) for x in kkt.gradient([kkt.F(v) for v in model.tolist()],
                                                 *kkt.problem())])
    assert np.all(g[r["at_lower"]] > 0.0) and np.all(g[r["at_upper"]] < 0.0)
    assert any(row["blocked"] > 0 and row["action"] == 3 for row in run["rows"])
    if run["end"]:
        assert run["end"][0] in (["LINESEARCH_FAILED", "armijo"], ["STATIONARY", "no_step"])
    print("G6: iterations", len(run["rows"]), "end", run["end"],
          "distance", np.abs(model - np.array(r["solution"])).max(),
          "J - J*", run["rows"][-1]["j"] - r["objective"],
          "forwards", sum(row["forwards"] for row in run["rows"]))
    # report only: the cell reset of the old mode on the same case
    old = _optimise(harness, case, r, new=0, name="old")
    m = old["model"][-1][1:-1, 1:-1].ravel()
    print("G6 old mode: iterations", len(old["rows"]), "end", old["end"],
          "distance", np.abs(m - np.array(r["solution"])).max(),
          "J - J*", old["rows"][-1]["j"] - r["objective"])


@pytest.mark.parametrize("options", [dict(lbfgs=0), dict(smooth=1), dict(scaling=2),
                                     dict(smooth=1, lbfgs=0)],
                         ids=["no_lbfgs", "smoothing", "max_norm", "smoothing_no_lbfgs"])
def test_g6_variants_keep_bounds_ring_and_descent(harness: Path, tmp_path: Path,
                                                  options: dict) -> None:
    case, r = _small_case(tmp_path / "small.txt", metric=True)
    run = _optimise(harness, case, r, **options)
    _common_checks(run, r)
    assert len(run["rows"]) >= 5
    assert any(row["blocked"] > 0 for row in run["rows"])


def _lbfgs_reference(run: dict, r: dict) -> list[dict]:
    """Two-loop recursion of docs/sh_lbfgs_01_contract.md with the blocked
    entries of contract 4; pairs from the stored models and gradients."""
    ny, nx = r["shape"]
    mask = np.array([c[0] for c in r["cells"]]).reshape(ny, nx) == 1
    p = np.array([c[4] for c in r["cells"]], np.float32).reshape(ny, nx)[mask].astype(np.float64)
    sigma = float(np.sqrt(np.mean(run["base"][0][mask].astype(np.float64) ** 2)))
    pairs, out = [], []
    for k in range(len(run["rows"])):
        base = run["base"][k][mask].astype(np.float64)
        g = run["gradient"][k][mask].astype(np.float64)
        blocked = run["blocked"][k][mask] == 1.0
        code = 0
        if k:
            s = ((base - run["base"][k - 1][mask]) / sigma).astype(np.float32).astype(np.float64)
            y = (sigma * (g - run["gradient"][k - 1][mask])).astype(np.float32).astype(np.float64)
            code = 2
            if s @ y > lref.CURVATURE_THRESHOLD * math.sqrt((s @ s) * (y @ y)):
                pairs = [*pairs, (s, y)][-5:]
                code = 1
        entry = {"pair": code, "pairs": len(pairs), "step": None}
        if pairs:
            gx = np.where(blocked, 0.0, sigma * g)
            # q starts with 0 on blocked entries, r ends with 0 there
            d, gamma = lref.two_loop(pairs, p.tolist(), gx.tolist())
            d = np.where(blocked, 0.0, np.array(d))
            gd, gdg, ddd = gx @ d, np.sum(p * gx * gx), np.sum(d * d / p)
            entry["gamma"] = gamma
            entry["descent"] = gd / math.sqrt(gdg * ddd)
            if gd > lref.DESCENT_THRESHOLD * math.sqrt(gdg * ddd):
                kappa = 1.0 / math.sqrt(np.sum(d * d) / np.count_nonzero(~blocked))
                step = np.zeros((ny, nx))
                step[mask] = sigma * kappa * d
                entry["step"] = step
            else:
                pairs = []
        out.append(entry)
    return out


def _check_g4(run: dict, r: dict) -> dict:
    reference = _lbfgs_reference(run, r)
    seen = {"blocked": 0, "changed": 0, "error": 0.0}
    for k, (row, want) in enumerate(zip(run["rows"], reference)):
        assert row["pair"] == want["pair"], k
        if want["step"] is None:
            continue
        assert row["action"] == 3 and row["pairs"] == want["pairs"], k
        assert row["gamma"] == pytest.approx(want["gamma"], rel=1e-6), k
        assert row["descent"] == pytest.approx(want["descent"], rel=1e-6), k
        got = run["step"][k].astype(np.float64)
        error = np.abs(got - want["step"]).max() / np.abs(want["step"]).max()
        seen["error"] = max(seen["error"], float(error))
        assert error <= 1.0e-6, k
        seen["blocked"] += row["blocked"] > 0
        seen["changed"] += (row["blocked"] > 0 and row["pairs"] > 1 and
                            not np.array_equal(run["blocked"][k], run["blocked"][k - 1]))
    return seen


def test_g4_lbfgs_direction_with_blocked_cells(harness: Path, tmp_path: Path) -> None:
    case, r = _small_case(tmp_path / "small.txt", metric=True)
    run = _optimise(harness, case, r)
    _common_checks(run, r)
    seen = _check_g4(run, r)
    print("G4", seen)
    assert seen["blocked"] >= 3 and seen["changed"] >= 1, seen


def test_g4_unusable_pair_is_skipped(harness: Path, tmp_path: Path) -> None:
    """Every fifth free cell has negative curvature: the early pairs have
    s.y <= 0 and are left out, later ones are used with blocked cells."""
    case, r = _small_case(tmp_path / "small.txt", metric=True)
    free = 0
    for k, (mask, start, a, c, p) in enumerate(r["cells"]):
        free += mask
        if mask and free % 5 == 0:
            r["cells"][k] = (mask, start, -30.0, 310.0 if free % 2 else 290.0, p)
    case = _write_case(tmp_path / "nonconvex.txt", *reversed(r["shape"]), r["cells"])
    run = _optimise(harness, case, r)
    _common_checks(run, r)
    seen = _check_g4(run, r)
    codes = [row["pair"] for row in run["rows"]]
    print("G4 unusable pair", seen, codes)
    assert 2 in codes and 1 in codes[codes.index(2):], codes
    assert seen["blocked"] >= 3, seen


def test_g4_decomposition(harness: Path, tmp_path: Path) -> None:
    """Three iterations with blocked cells and smoothing on 1x1 and 2x2."""
    case, r = _small_case(tmp_path / "small.txt", metric=True)
    for smooth in (0, 1):
        a = _optimise(harness, case, r, smooth=smooth, iterations=6, name=f"a{smooth}")
        b = _optimise(harness, case, r, smooth=smooth, iterations=6, px=2, py=2,
                      name=f"b{smooth}")
        assert any(row["blocked"] > 0 for row in a["rows"])
        assert [x["blocked"] for x in a["rows"]] == [x["blocked"] for x in b["rows"]]
        for k in range(len(a["rows"])):
            assert np.abs(a["step"][k].astype(float) - b["step"][k]).max() <= \
                1.0e-6 * np.abs(a["step"][k]).max(), (smooth, k)


# ----------------------------------------------------------------------- G13

@pytest.mark.parametrize("smooth", [0, 1])
def test_g13_operator_with_blocked_cells_is_symmetric(harness: Path, tmp_path: Path,
                                                      smooth: int) -> None:
    nx, ny = 10, 8
    rng = np.random.default_rng(20261227)
    mask = np.zeros((ny, nx)); mask[1:-1, 1:-1] = 1
    blocked = (rng.random((ny, nx)) < 0.25) & (mask == 1)
    u, v = (rng.standard_normal((ny, nx)).astype(np.float32) for _ in range(2))
    p = (0.3 + 0.7 * rng.random((ny, nx))).astype(np.float32)
    case = _write_case(tmp_path / "symm.txt", nx, ny,
                       list(zip(mask.ravel(), blocked.ravel(), u.ravel(), v.ravel(), p.ravel())))
    lines = _call(harness, "symm", case, smooth)
    keep = (mask == 1) & ~blocked
    applied = []
    for tag in "uv":
        rows = [[_h(t) for t in line[1:]] for line in lines if line[0] == tag]
        work, step = (np.array([row[k] for row in rows]).reshape(ny, nx) for k in (0, 1))
        assert np.all(step[blocked] == 0.0) and np.any(step[keep] != 0.0)
        if smooth:
            assert np.any(work[blocked] != 0.0)       # step 3 of contract 4 is needed
        ratio = step[keep] / work[keep]
        assert np.ptp(ratio) <= 1e-5 * abs(ratio).max()
        applied.append(np.where(keep, work, 0.0))
    au, av = applied
    left, right = float(np.sum(v * au)), float(np.sum(u * av))
    scale = math.sqrt(float(np.sum(u * au)) * float(np.sum(v * av)))
    print(f"G13 smoothing {smooth}: {abs(left - right) / scale:.1e}")
    assert abs(left - right) <= 1.0e-5 * scale
    assert float(np.sum(u * au)) > 0.0


# ---------------------------------------------------------- line search, G14

def _search(harness: Path, tmp_path: Path, script, *, alpha0=0.1, scale=2.0, retries=4,
            new=1, cells=None):
    """J = 1 + c1 a + c2 a^2 + c3 exp(-((a - a0)/w)^2) of the step length."""
    cells = cells or [(1, 300.0, 10.0, 0.01, 1.0)] * 4
    case = _write_case(tmp_path / "search.txt", 2, 2, cells)
    lines = _call(harness, "search", case, alpha0, scale, retries, *script, new)
    evaluated = [(_h(l[1]), _h(l[2])) for l in lines if l[0] == "evaluated"]
    last = lines[-1]
    if not new:
        return evaluated, last
    keys = ("state", "subcase", "alpha", "j", "gts", "trials", "forwards", "bracketed",
            "parabola", "changed", "clamped")
    values = [v if k < 2 else (_h(v) if k < 5 else int(v)) for k, v in enumerate(last[1:])]
    return evaluated, dict(zip(keys, values))


def test_g3_search_takes_the_best_evaluated_trial(harness: Path, tmp_path: Path) -> None:
    # smooth parabola with minimum at 0.13: J(0.1) > J(0.15) < J(0.225)
    evaluated, out = _search(harness, tmp_path, (-0.26, 1.0, 0.0, 0.0, 1.0))
    assert [a for a, _ in evaluated[:3]] == pytest.approx([0.1, 0.15, 0.225], rel=1e-6)
    assert out["state"] == "RUNNING" and out["parabola"] == 1 and out["bracketed"] == 1
    assert out["alpha"] == pytest.approx(0.13, rel=1e-5)
    assert (out["alpha"], out["j"]) == min(evaluated, key=lambda t: t[1])
    assert out["forwards"] == len(evaluated) == 4 and out["trials"] == 4
    # old mode: same step lengths, same result
    _, old = _search(harness, tmp_path, (-0.26, 1.0, 0.0, 0.0, 1.0), new=0)
    assert _h(old[1]) == out["alpha"]


def test_g3_parabola_point_is_only_a_trial(harness: Path, tmp_path: Path) -> None:
    """A hill at the computed minimum: the point is evaluated and rejected."""
    script = (-0.26, 1.0, 0.5, 0.13, 0.002)
    evaluated, out = _search(harness, tmp_path, script)
    assert len(evaluated) == 4 and evaluated[3][0] == pytest.approx(0.13, rel=1e-4)
    assert evaluated[3][1] > 1.0                         # worse than the base model
    assert out["state"] == "RUNNING" and out["parabola"] == 0
    assert (out["alpha"], out["j"]) == min(evaluated, key=lambda t: t[1])


def test_g14_no_acceptable_trial(harness: Path, tmp_path: Path) -> None:
    evaluated, out = _search(harness, tmp_path, (0.5, 0.0, 0.0, 0.0, 1.0), retries=4)
    assert (out["state"], out["subcase"]) == ("LINESEARCH_FAILED", "armijo")
    assert len(evaluated) == 5 == out["forwards"]        # STEPMAX + 1
    assert [a for a, _ in evaluated] == [f32(0.1) / 2 ** k for k in range(5)]


def test_g14_decrease_below_armijo_is_not_enough(harness: Path, tmp_path: Path) -> None:
    """g.s = -0.4 alpha; J falls by less than 1e-4 of it."""
    _, out = _search(harness, tmp_path, (-0.3e-4, 0.0, 0.0, 0.0, 1.0))
    assert (out["state"], out["subcase"]) == ("LINESEARCH_FAILED", "armijo")
    _, out = _search(harness, tmp_path, (-0.5e-4, 0.0, 0.0, 0.0, 1.0))
    assert out["state"] == "RUNNING"


def test_g14_no_step_and_no_descent(harness: Path, tmp_path: Path) -> None:
    # every free cell sits on the bound and wants to leave: no step
    evaluated, out = _search(harness, tmp_path, (-1.0, 0.0, 0.0, 0.0, 1.0),
                             cells=[(1, 200.0, 10.0, 0.01, 1.0)] * 4)
    assert (out["state"], out["subcase"]) == ("STATIONARY", "no_step")
    assert not evaluated and out["trials"] == 1 and out["forwards"] == 0
    # the step goes uphill: no forward run, search ends when nothing moves
    evaluated, out = _search(harness, tmp_path, (-1.0, 0.0, 0.0, 0.0, 1.0),
                             cells=[(1, 300.0, -10.0, 0.01, 1.0)] * 4)
    assert (out["state"], out["subcase"]) == ("LINESEARCH_FAILED", "no_descent")
    assert not evaluated and out["forwards"] == 0 and out["trials"] > 5


def test_g14_growing_ends_when_every_cell_is_at_its_bound(harness: Path, tmp_path: Path) -> None:
    """300 -> 200 at alpha 0.1; larger steps give the same model."""
    evaluated, out = _search(harness, tmp_path, (-1.0, 0.0, 0.0, 0.0, 1.0),
                             cells=[(1, 300.0, 1500.0, 0.01, 1.0)] * 4, retries=9)
    assert out["state"] == "RUNNING" and out["clamped"] == 4
    assert len(evaluated) == 1 and out["alpha"] == f32(0.1)


# ----------------------------------------------------------------------- G15

BOUNDS = "src/SH/visco_sh_exact_bounds.c"
SEARCH = "src/SH/step_length_est_sh_visc_exact_bounds.c"
LBFGS = "src/SH/visco_sh_exact_lbfgs.c"

FAULTS = {
    "fixed_cells_projected": (BOUNDS, [(
        """            if ((b->free_cells[j][i] != 1.0f) || (step == 0.0f) ||
                    (trial->alpha == 0.0f)) {
                trial->trial_primary[j][i] = base;
                continue;
            }
""", "")]),
    "sign_of_the_blocking_rule": (BOUNDS, [(
        "base[j][i], b->lower, b->upper, g);", "base[j][i], b->lower, b->upper, -g);")]),
    "blocking_only_before_the_smoothing": (BOUNDS, [(
        "if (b->blocked[j][i] == 1.0f) { step[j][i] = 0.0f; continue; }",
        "if (b->blocked[j][i] == 1.0f) continue;")]),
    "descent_from_the_planned_step": (BOUNDS, [(
        "gts += (double)gradient[j][i] * ((double)now - (double)base);",
        "gts -= (double)gradient[j][i] * (double)trial->alpha *\n"
        "                    (double)trial->optimizer_step_primary[j][i];")]),
    "norm_counts_blocked_cells": (BOUNDS, [(
        "sqrt((norm[0] / global_cells[0]) / (norm[1] / global_cells[1]))",
        "sqrt(norm[0] / norm[1])")]),
    "parabola_point_without_check": (SEARCH, [(
        "s.best.parabola_selected = (s.best.alpha == selected);",
        "s.best.parabola_selected = 1;\n"
        "                s.best.alpha = selected;\n"
        "                s.best.objective = value;\n"
        "                s.best.step = step;")]),
    "pairs_from_the_planned_step": (LBFGS, None),
}


def _planned_pairs(text: str) -> str:
    """The pair s of the Vs class from base - alpha * step (kept by the
    harness) instead of the model difference."""
    old = "double now = (double)v->base[c][j][i];"
    assert text.count(old) == 1, text.count(old)
    text = text.replace(old, "double now = (double)(c == 0 ? harness_planned[j][i] : "
                             "v->base[c][j][i]);")
    assert text.count('#include "fd.h"\n') == 1
    return text.replace('#include "fd.h"\n', '#include "fd.h"\nextern float **harness_planned;\n')


@pytest.fixture(scope="module")
def faulty(build_dir: Path, repository_root: Path, harness: Path):
    def make(name: str) -> Path:
        source, changes = FAULTS[name]
        text = (repository_root / source).read_bytes().decode("utf-8").replace("\r\n", "\n")
        if changes is None:
            text = _planned_pairs(text)
        else:
            for old, new in changes:
                assert text.count(old) == 1, (name, text.count(old))
                text = text.replace(old, new)
        copy = build_dir / f"fault_{name}_{Path(source).name}"
        copy.write_text(text, encoding="utf-8", newline="\n")
        return _build(repository_root, build_dir / f"fault_{name}", {source: copy})
    return make


def _found(check, *args) -> bool:
    """True if an assertion of the check fails; a crash is an error here."""
    try:
        check(*args)
    except AssertionError:
        return True
    return False


# fault -> the check that must fail; the same check passes on the real sources
DETECTORS = {
    "fixed_cells_projected": test_g2_projection_of_single_cells,
    "sign_of_the_blocking_rule": test_g2_projection_of_single_cells,
    "blocking_only_before_the_smoothing": lambda h, d: test_g13_operator_with_blocked_cells_is_symmetric(h, d, 1),
    "descent_from_the_planned_step": test_g3_g5_executed_step,
    "norm_counts_blocked_cells": lambda h, d: test_g5_norm_without_the_blocked_cells(h, d, 1),
    "parabola_point_without_check": test_g3_parabola_point_is_only_a_trial,
    "pairs_from_the_planned_step": test_g4_lbfgs_direction_with_blocked_cells,
}


@pytest.mark.parametrize("name", sorted(FAULTS))
def test_g15_fault_is_found(faulty, harness: Path, tmp_path: Path, name: str) -> None:
    check = DETECTORS[name]
    assert not _found(check, harness, tmp_path), "the check fails on the real sources"
    assert _found(check, faulty(name), tmp_path), "the fault was not found"
