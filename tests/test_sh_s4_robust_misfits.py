"""SH-S4: normalized cross-correlation (LNORM 5) in the exact viscoelastic SH
FWI, per trace (record 176 NKK_SCOPE 0) or per shot (1), with the relative
floor of record 177 (docs/sh_s4_robust_misfits.md; Owner decisions F1-F6 of
2026-12-05, fixed before candidate output).

Unit level (src/SH/exact_sh_misfit.h through tests/utilities/sh_s4_ncc_harness.c):
U1  the objective against an independent formula, both scopes, with and
    without weights, a dead and a fully muted trace, 1, 2 and 3 ranks;
U2  the adjoint source against fourth-order central differences of the
    objective in data space (exactly representable perturbations);
U3  mutation probes: wrong variants of the header fail U1, U2 or the rank check.

Driver level (32x32 fixture of SH-S2, real exact path):
D1  directional derivative of the raw gradient against central differences of
    J (Vs, rho, Q together), both scopes, alone and with filter, window and
    mute, 1 and 2 ranks; INV_STF 3 against the same objective with the fixed
    signal given as a source file;
D2  the logged J against an independent offline reference;
D3  a global factor 2 on the observed data leaves J and the gradient bytewise
    unchanged (both scopes); per-receiver gains leave the per-trace J unchanged
    up to the floor and change the per-shot J;
D4  multi-stage run L2 -> NCC with L-BFGS: stage lines, descent, path equality;
D5  shot groups: G = 1 against G > 1 bytewise with NCC on (K-8 fixture);
D6  rejections before the first iteration;
D7  (optional, DENISE_S4_BASE_BINARY) LNORM 2 everywhere bytewise equal to the
    base binary, with G = 1 and G = 2.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess

import pytest

from tests.test_sh_k8_shot_parallel import (
    ALL_RECORDS as K8_RECORDS, _lines as k8_lines, _make_case as k8_make_case,
    _mpirun as k8_mpirun, _outputs as k8_outputs, _parameter as k8_parameter,
    without_bound_count)
from tests.test_sh_s2_data_operators import (
    CELLS, DT, HARNESS_SOURCES as S2_HARNESS_SOURCES, MODES, NS, PICKS, RECEIVER_GRID,
    WORKFLOW_HEADER, _direction, _f32, _filter, _misfit_rows, _parameter as s2_parameter,
    _read_model, _reference_weights, _run, _signal_file, _write_model)
from tests.test_sh_s3_stf import EPS_STF
from tests.utilities.fwi_gradient import read_su_float_samples
from tests.utilities.psv_p3_records import records_text

N = 32
NTR = 6
SCOPES = {"trace": 0, "shot": 1}

# ----------------------------------------------------------------- unit level

NCC_HEADER = "src/SH/exact_sh_misfit.h"
NCC_HARNESS = "tests/utilities/sh_s4_ncc_harness.c"


def _compile_ncc(repository_root: Path, out: Path, include_dir: Path) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler
    done = subprocess.run([compiler, "-std=c99", "-O2", "-I", str(include_dir),
                           str(repository_root / NCC_HARNESS), "-o", str(out), "-lm"],
                          cwd=repository_root, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    assert done.returncode == 0, done.stdout
    return out


@pytest.fixture(scope="module")
def ncc_harness(tmp_path_factory: pytest.TempPathFactory, repository_root: Path) -> Path:
    return _compile_ncc(repository_root, tmp_path_factory.mktemp("sh_s4_unit") / "ncc",
                        repository_root / "src/SH")


def _ncc_run(exe: Path, tmp: Path, mpiexec: str, scope: int, floor: float, syn, obs, w,
             ranks: int = 1, tag: str = "x"):
    ntr, nt = len(syn), len(syn[0])
    src, dst = tmp / f"{tag}_in.bin", tmp / f"{tag}_out.bin"
    blob = struct.pack("=4i", scope, ntr, nt, 0 if w is None else 1) + struct.pack("=d", floor)
    blob += struct.pack(f"={ntr * nt}f", *(v for tr in syn for v in tr))
    blob += struct.pack(f"={ntr * nt}f", *(v for tr in obs for v in tr))
    if w is not None:
        blob += struct.pack(f"={ntr * nt}d", *(v for tr in w for v in tr))
    src.write_bytes(blob)
    done = subprocess.run([mpiexec, "--oversubscribe", "-n", str(ranks), str(exe), str(src),
                           str(dst)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=120)
    assert done.returncode == 0, done.stdout
    raw = dst.read_bytes()
    values = struct.unpack(f"={1 + ntr * nt}d", raw)
    return values[0], [list(values[1 + i * nt:1 + (i + 1) * nt]) for i in range(ntr)]


def _ncc_reference(scope: int, floor: float, syn, obs, w) -> float:
    """Independent formula of the contract: a = W s, b = W d over the samples
    k = 2..NT; traces with |b| = 0 are left out; eps = floor * mean |b_i|
    (per trace) or floor * |B| (per shot); J = sum_u 1 - a.b / (n_a |b|),
    n_a = sqrt(a.a + eps^2)."""
    units = []
    for i, (s, d) in enumerate(zip(syn, obs)):
        ws = [1.0] * len(s) if w is None else w[i]
        a = [ws[k] * s[k] for k in range(1, len(s))]
        b = [ws[k] * d[k] for k in range(1, len(s))]
        if math.fsum(x * x for x in b) > 0.0:
            units.append((a, b))
    if not units:
        return 0.0
    if scope == 1:
        units = [([x for a, _ in units for x in a], [x for _, b in units for x in b])]
        eps = floor * math.sqrt(math.fsum(x * x for x in units[0][1]))
    else:
        eps = floor * math.fsum(math.sqrt(math.fsum(x * x for x in b)) for _, b in units) / len(units)
    total = []
    for a, b in units:
        na = math.sqrt(math.fsum(x * x for x in a) + eps * eps)
        nb = math.sqrt(math.fsum(x * x for x in b))
        total.append(1.0 - math.fsum(x * y for x, y in zip(a, b)) / (na * nb))
    return math.fsum(total)


def _dyadic(x: float) -> float:
    """Multiple of 2^-20 below 4 in magnitude: exact in binary32 also after
    adding the difference steps +-h, +-2h with h = 2^-10."""
    return max(-3.5, min(3.5, round(x * 2 ** 20) / 2 ** 20))


def _unit_data(seed: int, ntr: int = 7, nt: int = 48, weighted: bool = True):
    rng = random.Random(seed)
    obs = [[_dyadic(rng.gauss(0.0, 1.0)) for _ in range(nt)] for _ in range(ntr)]
    gains = [0.5, 1.0, 2.0, 0.25, 1.5, 0.75, 1.0]
    syn = [[_dyadic(g * (0.8 * d + 0.3 * rng.gauss(0.0, 1.0))) for d in tr]
           for g, tr in zip(gains, obs)]
    obs[2] = [0.0] * nt                              # dead observed trace
    w = None
    if weighted:
        w = [[rng.uniform(0.2, 1.0) for _ in range(nt)] for _ in range(ntr)]
        for k in range(nt // 3):
            w[1][k] = 0.0                            # partly windowed trace
        w[4] = [0.0] * nt                            # fully muted trace
        for tr in w:
            tr[-1] = 0.0                             # last sample under TIME_FILT 1
    return syn, obs, w


UNIT_CASES = [(scope, weighted) for scope in (0, 1) for weighted in (False, True)]


@pytest.mark.parametrize("scope,weighted", UNIT_CASES)
def test_u1_objective_matches_the_independent_formula(ncc_harness: Path, tmp_path: Path,
                                                      mpiexec: str, scope: int,
                                                      weighted: bool) -> None:
    syn, obs, w = _unit_data(11 + scope, weighted=weighted)
    j_ref = _ncc_reference(scope, 1.0e-3, syn, obs, w)
    assert j_ref > 0.0
    bars = {}
    for ranks in (1, 2, 3):
        j, bars[ranks] = _ncc_run(ncc_harness, tmp_path, mpiexec, scope, 1.0e-3, syn, obs, w,
                                  ranks, tag=f"r{ranks}")
        assert abs(j - j_ref) <= 1.0e-13 * max(1.0, abs(j_ref)), (ranks, j, j_ref)
    scale = max(abs(v) for tr in bars[1] for v in tr)
    for ranks in (2, 3):
        worst = max(abs(x - y) for t1, t2 in zip(bars[1], bars[ranks]) for x, y in zip(t1, t2))
        assert worst <= 1.0e-13 * scale, (ranks, worst)
    # left-out entries: sample 1, the dead trace and (weighted) the muted trace
    assert all(tr[0] == 0.0 for tr in bars[1])
    assert all(v == 0.0 for v in bars[1][2])
    if weighted:
        assert all(v == 0.0 for v in bars[1][4])


FD_ENTRIES = [(0, 5), (0, 30), (1, 3), (1, 40), (3, 47), (5, 1), (6, 20), (2, 10), (4, 12), (6, 0)]


def _fd_check(exe: Path, tmp: Path, mpiexec: str, scope: int, syn, obs, w) -> list[float]:
    """Relative errors |fd - bar| / max|bar| at FD_ENTRIES, fourth-order
    central differences with h = 2^-10 (exact in binary32)."""
    _, bar = _ncc_run(exe, tmp, mpiexec, scope, 1.0e-3, syn, obs, w, tag="bar")
    scale = max(abs(v) for tr in bar for v in tr)
    assert scale > 0.0
    h = 2.0 ** -10
    errors = []
    for i, k in FD_ENTRIES:
        js = {}
        for step in (2, 1, -1, -2):
            pert = [list(tr) for tr in syn]
            pert[i][k] = syn[i][k] + step * h
            assert _f32(pert[i][k]) == pert[i][k]
            js[step], _ = _ncc_run(exe, tmp, mpiexec, scope, 1.0e-3, pert, obs, w,
                                   tag=f"fd{step}")
        fd = (8.0 * (js[1] - js[-1]) - (js[2] - js[-2])) / (12.0 * h)
        errors.append(abs(fd - bar[i][k]) / scale)
    return errors


@pytest.mark.parametrize("scope,weighted", UNIT_CASES)
def test_u2_adjoint_source_matches_data_space_differences(ncc_harness: Path, tmp_path: Path,
                                                          mpiexec: str, scope: int,
                                                          weighted: bool) -> None:
    syn, obs, w = _unit_data(23 + scope, weighted=weighted)
    errors = _fd_check(ncc_harness, tmp_path, mpiexec, scope, syn, obs, w)
    print(f"S4-U2 scope={scope} weighted={weighted} max_rel_error={max(errors):.3e}")
    assert max(errors) <= 1.0e-8, errors


MUTATIONS = {
    "adjoint_without_normalization_term": (
        "bar[(size_t)n * nrec + i] = wn * (c2 * a - c1 * b);",
        "bar[(size_t)n * nrec + i] = wn * (-c1 * b);"),
    "adjoint_without_weight": (
        "bar[(size_t)n * nrec + i] = wn * (c2 * a - c1 * b);",
        "bar[(size_t)n * nrec + i] = (c2 * a - c1 * b);"),
    "floor_from_the_synthetic": (
        "if (bb > 0.0) { local[0] += sqrt(bb); local[1] += 1.0; }",
        "if (bb > 0.0) { local[0] += sqrt(aa); local[1] += 1.0; }"),
    "shot_value_on_every_rank": (
        "if (rank == 0) objective = 1.0 - global[0] / (na * nb);",
        "objective = 1.0 - global[0] / (na * nb);"),
    "dead_trace_in_the_shot_sums": (
        "} else if (bb > 0.0) {\n            local[0] += ab;",
        "} else {\n            local[0] += ab;"),
    "first_sample_included": (
        "    for (n = 1; n < nt; ++n) {\n        double wn = (w == NULL) ? 1.0 : w[(size_t)i * nt + n];\n"
        "        double a = wn * (double)syn[i + 1][n + 1];\n        double b = wn * (double)obs[i + 1][n + 1];\n"
        "        *ab",
        "    for (n = 0; n < nt; ++n) {\n        double wn = (w == NULL) ? 1.0 : w[(size_t)i * nt + n];\n"
        "        double a = wn * (double)syn[i + 1][n + 1];\n        double b = wn * (double)obs[i + 1][n + 1];\n"
        "        *ab"),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_u3_mutation_probes_are_detected(repository_root: Path, tmp_path: Path, mpiexec: str,
                                         name: str) -> None:
    """Each wrong variant of the header must fail U1 (formula, ranks) or U2."""
    old, new = MUTATIONS[name]
    header = (repository_root / NCC_HEADER).read_text(encoding="ascii")
    assert header.count(old) >= 1, name
    mutated_dir = tmp_path / "mutated"
    mutated_dir.mkdir()
    (mutated_dir / "exact_sh_misfit.h").write_text(header.replace(old, new, 1), encoding="ascii")
    exe = _compile_ncc(repository_root, tmp_path / "ncc_mutated", mutated_dir)
    detected = []
    for scope, weighted in UNIT_CASES:
        syn, obs, w = _unit_data(11 + scope, weighted=weighted)
        j_ref = _ncc_reference(scope, 1.0e-3, syn, obs, w)
        for ranks in (1, 2):
            j, _ = _ncc_run(exe, tmp_path, mpiexec, scope, 1.0e-3, syn, obs, w, ranks,
                            tag=f"m{ranks}")
            if abs(j - j_ref) > 1.0e-13 * max(1.0, abs(j_ref)):
                detected.append(f"U1 scope {scope} weighted {weighted} ranks {ranks}")
        if not detected:
            syn, obs, w = _unit_data(23 + scope, weighted=weighted)
            if max(_fd_check(exe, tmp_path, mpiexec, scope, syn, obs, w)) > 1.0e-8:
                detected.append(f"U2 scope {scope} weighted {weighted}")
        if detected:
            break
    print(f"S4-U3 {name}: detected by {detected}")
    assert detected, name


# --------------------------------------------------------------- driver level


def _row(*, lnorm=5, inv_stf=0, normalize=0, pro=0.0, time_filt=0, fc_low=0.0, fc_high=20.0,
         order=2, timewin=0, gamma=1.0, twm=0.0, twp=0.0, mute=0, offsetc=10.0) -> str:
    values = [pro, time_filt, fc_low, fc_high, order, timewin, gamma, twm, twp, 0, 1, 1, 1,
              0, 0.5, 0.5, 0, lnorm, 0, inv_stf, 0, EPS_STF, normalize, mute, offsetc, 1, 1, 0,
              0, 0]
    return " ".join(str(v) for v in values)


def _s4_records(start: int, scope="0", floor="0.0") -> str:
    """Records start..177; 175 is not used (placeholder)."""
    return (records_text(start) + "# record 175 (not used)\nRESERVED_175 =0\n"
            f"# record 176\nNKK_SCOPE ={scope}\n# record 177\nNKK_FLOOR ={floor}\n")


def _parameter(path: Path, *, scope="0", floor="0.0", replace: dict | None = None,
               **kwargs) -> None:
    s2_parameter(path, **kwargs)
    text = path.read_text(encoding="ascii") + _s4_records(134, scope, floor)
    for old, new in (replace or {}).items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path.write_text(text, encoding="ascii", newline="\n")


def _workflow(case: dict, tag: str, rows: list[str]) -> Path:
    path = case["root"] / f"wf_{tag}.inp"
    path.write_text(WORKFLOW_HEADER + "\n" + "\n".join(rows) + "\n", encoding="ascii")
    return path


def _ok(run) -> None:
    assert run.returncode == 0 and "MPI_ABORT" not in run.stdout, run.stdout[-4000:]


def _fwi(case: dict, tag: str, workflow: Path, *, model="model/start", ranks=1, scope="0",
         floor="0.0", itermax=1, lbfgs=0, replace=None, want_gradient=False):
    parameter = case["root"] / f"{tag}.inp"
    _parameter(parameter, mode=1, model=model, output=f"model/{tag}", nprocx=ranks,
               itermax=itermax, lbfgs=lbfgs, scope=scope, floor=floor, replace=replace)
    run = _run(case, parameter, workflow, ranks)
    _ok(run)
    rows = _misfit_rows(case)
    grad = None
    if want_gradient:
        grad = {s: _read_model(case["root"] / f"model/{tag}_stage_1_it_1.grad_{s}")
                for s in ("vs", "rho", "qs")}
    return float(rows[0][4]), grad, run


@pytest.fixture(scope="module")
def s4_case(tmp_path_factory: pytest.TempPathFactory, denise_binary: Path, mpiexec: str) -> dict:
    """The SH-S2 32x32 fixture: one shot, six receivers, observed data of the
    true model (slow patch), homogeneous start model."""
    root = tmp_path_factory.mktemp("sh_s4_case")
    for name in ("model", "source", "receiver", "su", "log", "picks"):
        (root / name).mkdir(parents=True, exist_ok=True)
    true_vs = [1900.0 if 18 <= x <= 22 and 18 <= y <= 22 else 2000.0
               for x in range(N) for y in range(N)]
    for prefix, vs in (("true", true_vs), ("start", [2000.0] * CELLS)):
        _write_model(root / f"model/{prefix}.vs", vs)
        _write_model(root / f"model/{prefix}.rho", [2000.0] * CELLS)
        _write_model(root / f"model/{prefix}.qs", [80.0] * CELLS)
    (root / "source/one.dat").write_text("1\n160 0 160 0 20 1 0 1\n", encoding="ascii")
    (root / "receiver/line.dat").write_text(
        "100 160\n120 160\n140 160\n180 160\n200 160\n220 160\n", encoding="ascii")
    (root / "picks/pick_1.dat").write_text("".join(f"{p:.6f}\n" for p in PICKS), encoding="ascii")
    case = {"root": root, "binary": denise_binary, "mpiexec": mpiexec}
    forward = root / "forward.inp"
    _parameter(forward, mode=0, model="model/true")
    run = _run(case, forward, _workflow(case, "plain", [_row(lnorm=2, pro=0.01)]))
    assert run.returncode == 0, run.stdout
    case["start"] = {s: (root / f"model/start.{s}").read_bytes() for s in ("vs", "rho", "qs")}
    return case


def _directional_errors(case: dict, tag: str, workflow: Path, grad, *, ranks=1, scope="0",
                        replace=None) -> tuple[float, list[float]]:
    root = case["root"]
    direction = _direction()
    base = {s: _read_model(root / f"model/start.{s}") for s in ("vs", "rho", "qs")}
    d_ad = math.fsum(g * d for s in ("vs", "rho", "qs") for g, d in zip(grad[s], direction[s]))
    assert abs(d_ad) > 0.0
    errors = []
    # as SH-S2: fourth-order central differences, eps 0.2 and 0.1, tolerance 5e-3
    for eps in (0.2, 0.1):
        js = {}
        for step in (2, 1, -1, -2):
            prefix = root / f"model/p_{tag}_{step}"
            for s in ("vs", "rho", "qs"):
                _write_model(prefix.with_suffix(f".{s}"),
                             [b + step * eps * d for b, d in zip(base[s], direction[s])])
            js[step], _, _ = _fwi(case, f"f_{tag}_{step}", workflow, model=f"model/p_{tag}_{step}",
                                  ranks=ranks, scope=scope, replace=replace)
        d_fd = (8.0 * (js[1] - js[-1]) - (js[2] - js[-2])) / (12.0 * eps)
        errors.append(abs(d_fd - d_ad) / abs(d_ad))
    return d_ad, errors


D1_CASES = [("trace", "base", 1), ("shot", "base", 1), ("trace", "combined", 1),
            ("shot", "combined", 1), ("trace", "combined", 2), ("shot", "combined", 2),
            ("trace", "bandpass", 1)]


@pytest.mark.integration
@pytest.mark.parametrize("scope,ops,ranks", D1_CASES)
def test_d1_gradient_matches_central_differences(s4_case: dict, scope: str, ops: str,
                                                 ranks: int) -> None:
    tag = f"d1_{scope}_{ops}_{ranks}"
    workflow = _workflow(s4_case, tag, [_row(**MODES[ops])])
    j0, grad, run = _fwi(s4_case, f"g_{tag}", workflow, ranks=ranks,
                         scope=str(SCOPES[scope]), want_gradient=True)
    assert (f"Exact SH misfit: stage 1 LNORM 5 (normalized cross-correlation) scope {scope} "
            "floor 1.000000e-03") in run.stdout
    d_ad, errors = _directional_errors(s4_case, tag, workflow, grad, ranks=ranks,
                                       scope=str(SCOPES[scope]))
    print(f"S4-D1 {tag} J0={j0:.6e} D_ad={d_ad:.6e} rel_errors={errors}")
    assert max(errors) <= 5.0e-3, errors


@pytest.mark.integration
@pytest.mark.parametrize("scope", ["trace", "shot"])
def test_d1_fixed_stage_signal_gradient(s4_case: dict, scope: str) -> None:
    """INV_STF 3 with LNORM 5: the signal B v estimated (weighted L2) at the
    stage's first evaluation is fixed, so the exact gradient is that of the
    correlation with the known source v.  J of the INV_STF 3 run equals J with
    v given as source file (QUELLART 3) and INV_STF 0; the gradient of the
    INV_STF 3 run matches central differences of the latter."""
    root = s4_case["root"]
    ops = MODES["lowpass"]
    tag = f"d1s_{scope}"
    j0, grad, run = _fwi(s4_case, f"g_{tag}", _workflow(s4_case, tag, [_row(inv_stf=3, **ops)]),
                         scope=str(SCOPES[scope]), want_gradient=True)
    assert "D_forward" not in run.stdout
    raw = (root / f"model/g_{tag}_stage_1_it_1.stf").read_bytes()
    nw = len(raw) // 4
    v = list(struct.unpack(f"={nw}f", raw))
    assert any(x != 0.0 for x in v)
    _signal_file(root / f"source/{tag}_shot_1.dat", v + [0.0] * (NS - nw))
    replace = {"(QUELLART) = 1\n": "(QUELLART) = 3\n",
               "(SIGNAL_FILE) = source/signal.dat\n": f"(SIGNAL_FILE) = source/{tag}\n"}
    known = _workflow(s4_case, f"{tag}_known", [_row(inv_stf=0, **ops)])
    j_known, _, _ = _fwi(s4_case, f"k_{tag}", known, scope=str(SCOPES[scope]), replace=replace)
    assert abs(j_known - j0) <= 1.0e-6 * abs(j0), (j_known, j0)
    d_ad, errors = _directional_errors(s4_case, tag, known, grad, scope=str(SCOPES[scope]),
                                       replace=replace)
    print(f"S4-D1-STF3 {scope} J0={j0:.6e} D_ad={d_ad:.6e} rel_errors={errors}")
    assert max(errors) <= 5.0e-3, errors


@pytest.fixture(scope="module")
def s2_filter(tmp_path_factory: pytest.TempPathFactory, repository_root: Path) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler
    exe = tmp_path_factory.mktemp("sh_s4_filter") / "sh_s2_harness"
    done = subprocess.run([compiler, "-std=c99", "-O2", "-fcommon",
                           "-I", str(repository_root / "include"),
                           "-I", str(repository_root / "libcseife"),
                           *(str(repository_root / s) for s in S2_HARNESS_SOURCES),
                           "-o", str(exe), "-lm"],
                          cwd=repository_root, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    assert done.returncode == 0, done.stdout
    return exe


@pytest.mark.integration
@pytest.mark.parametrize("scope,ops,ranks", [("trace", "base", 1), ("shot", "base", 1),
                                             ("trace", "combined", 1), ("shot", "combined", 1),
                                             ("trace", "combined", 2), ("shot", "combined", 2),
                                             ("trace", "mute_near", 1)])
def test_d2_objective_matches_an_independent_reference(s4_case: dict, s2_filter: Path,
                                                       tmp_path: Path, scope: str, ops: str,
                                                       ranks: int) -> None:
    """J_ref from a MODE-0 forward at the start model, the harness filter on
    source and observed data, the independent SH-S2 weight formula and the
    independent NCC formula.  Tolerances fixed before the first run: relative
    1e-5 without filter (7-digit log; 1 - c amplifies the float noise of the
    forward paths compared with the 2e-6 of SH-S2), 1e-4 with filter (offline
    Ricker in double, as SH-S2)."""
    root = s4_case["root"]
    o = MODES[ops]
    filtered = o.get("time_filt", 0) == 1
    tag = f"d2_{scope}_{ops}_{ranks}"
    j_log, _, _ = _fwi(s4_case, tag, _workflow(s4_case, tag, [_row(**o)]), ranks=ranks,
                       scope=str(SCOPES[scope]))
    filter_args = dict(order=o.get("order", 2), fc_high=o.get("fc_high", 20.0),
                       fc_low=o.get("fc_low", 0.0), dt=DT)
    parameter = root / f"ref_{tag}.inp"
    if filtered:
        ts = 1.0 / 20.0
        ricker = [(1.0 - 4.0 * tau * tau) * math.exp(-2.0 * tau * tau)
                  for tau in (math.pi * (nt * DT - 1.5 * ts) / (1.5 * ts) for nt in range(1, NS + 1))]
        _, (source,) = _filter(s2_filter, tmp_path, [ricker], tag="src", **filter_args)
        _signal_file(root / f"source/ref_{tag}_shot_1.dat", source)
        _parameter(parameter, mode=0, model="model/start", quellart=3, seis_vy=f"su/ref_{tag}_y.su",
                   replace={"(SIGNAL_FILE) = source/signal.dat\n":
                            f"(SIGNAL_FILE) = source/ref_{tag}\n"})
    else:
        _parameter(parameter, mode=0, model="model/start", seis_vy=f"su/ref_{tag}_y.su")
    run = _run(s4_case, parameter, _workflow(s4_case, "plain", [_row(lnorm=2, pro=0.01)]))
    assert run.returncode == 0, run.stdout
    raw_s = read_su_float_samples(root / f"su/ref_{tag}_y.su.shot1", NTR, NS)
    raw_d = read_su_float_samples(root / "su/observed_y.su.shot1", NTR, NS)
    synthetic = [raw_s[i * NS:(i + 1) * NS] for i in range(NTR)]
    observed = [raw_d[i * NS:(i + 1) * NS] for i in range(NTR)]
    if filtered:
        _, observed = _filter(s2_filter, tmp_path, observed, tag="obs", **filter_args)
    kept, weights = _reference_weights(NS, DT, 10.0, o.get("timewin", 0), o.get("gamma", 1.0),
                                       o.get("twm", 0.0), o.get("twp", 0.0), o.get("mute", 0),
                                       o.get("offsetc", 10.0), 160.0, 160.0, RECEIVER_GRID, PICKS,
                                       mask_last=1 if filtered else 0)
    j_ref = _ncc_reference(SCOPES[scope], 1.0e-3, synthetic, observed, weights)
    rel = abs(j_log - j_ref) / j_ref
    print(f"S4-D2 {tag} kept={kept} J_log={j_log:.7e} J_ref={j_ref:.9e} rel={rel:.3e}")
    assert rel <= (1.0e-4 if filtered else 1.0e-5), (j_log, j_ref)


def _scaled_observed(case: dict, name: str, gains: list[float]) -> None:
    """su/<name>_y.su.shot1 = observed traces times per-trace gains (powers of
    two: exact in binary32)."""
    root = case["root"]
    raw = (root / "su/observed_y.su.shot1").read_bytes()
    size = 240 + 4 * NS
    assert len(raw) == NTR * size
    out = bytearray()
    for i, g in enumerate(gains):
        trace = raw[i * size:(i + 1) * size]
        samples = struct.unpack(f"={NS}f", trace[240:])
        scaled = [g * v for v in samples]
        assert all(_f32(x) == x for x in scaled)
        out += trace[:240] + struct.pack(f"={NS}f", *scaled)
    (root / f"su/{name}_y.su.shot1").write_bytes(bytes(out))


@pytest.mark.integration
def test_d3_scaling_of_the_observed_data(s4_case: dict) -> None:
    """Contract section 2 (scaling).  The floor eps scales with the observed
    data but acts in the synthetic norm n_a, so J is invariant to a data
    factor only up to the floor term (about eps^2 / (2 |a|^2) per unit).
    With NKK_FLOOR 1e-9, eps^2 lies below the double rounding of a.a, and a
    global factor 2 on the observed data leaves J and the gradient bytewise
    unchanged in both scopes; L2 changes (control).  The shift with the
    default floor is printed (report only).  Per-receiver gains: per trace J
    unchanged to 1e-9 relative with NKK_FLOOR 1e-9; per shot J changes.
    Corrected oracle: the first form of this test asserted the invariance
    with the default floor, which the contract formula does not give
    (documented in the S-4 report)."""
    _scaled_observed(s4_case, "global2", [2.0] * NTR)
    gains = [0.5, 2.0, 1.0, 4.0, 0.5, 2.0]
    _scaled_observed(s4_case, "gains", gains)
    workflow = _workflow(s4_case, "d3", [_row(**MODES["combined"])])
    l2 = _workflow(s4_case, "d3_l2", [_row(lnorm=2, **MODES["combined"])])

    def run(tag, data, scope, floor="0.0", wf=workflow):
        replace = {"(DATA_DIR) = su/observed\n": f"(DATA_DIR) = su/{data}\n"}
        j, grad, _ = _fwi(s4_case, tag, wf, scope=scope, floor=floor, replace=replace,
                          want_gradient=True)
        return j, grad

    for scope in ("0", "1"):
        j1, g1 = run(f"d3_clean_{scope}", "observed", scope, floor="1e-9")
        j2, g2 = run(f"d3_global_{scope}", "global2", scope, floor="1e-9")
        assert j1 == j2 and g1 == g2, (scope, j1, j2)
        d1, _ = run(f"d3_default_clean_{scope}", "observed", scope)
        d2, _ = run(f"d3_default_global_{scope}", "global2", scope)
        print(f"S4-D3 scope={scope} floor 1e-3: J clean={d1:.7e} global2={d2:.7e} "
              f"(floor 1e-9: J={j1:.7e})")
    j_l2_1, _ = run("d3_l2_clean", "observed", "0", wf=l2)
    j_l2_2, _ = run("d3_l2_global", "global2", "0", wf=l2)
    assert j_l2_2 > 1.5 * j_l2_1
    j_clean, _ = run("d3_tiny_clean", "observed", "0", floor="1e-9")
    j_gains, _ = run("d3_tiny_gains", "gains", "0", floor="1e-9")
    assert abs(j_gains - j_clean) <= 1.0e-9 * j_clean, (j_clean, j_gains)
    j_shot_clean, _ = run("d3_shot_clean", "observed", "1")
    j_shot_gains, _ = run("d3_shot_gains", "gains", "1")
    assert abs(j_shot_gains - j_shot_clean) > 1.0e-2 * j_shot_clean
    print(f"S4-D3 trace J clean={j_clean:.7e} gains={j_gains:.7e}; "
          f"shot J clean={j_shot_clean:.7e} gains={j_shot_gains:.7e}")


@pytest.mark.integration
def test_d4_multi_stage_l2_then_ncc(s4_case: dict) -> None:
    rows = [_row(lnorm=2, time_filt=1, fc_high=8.0, order=4),
            _row(lnorm=5, time_filt=1, fc_high=12.0, order=4, timewin=1, gamma=2000.0,
                 twm=0.01, twp=0.02),
            _row(lnorm=5, inv_stf=3, time_filt=1, fc_high=18.0, order=4)]
    workflow = _workflow(s4_case, "d4", rows)
    parameter = s4_case["root"] / "d4.inp"
    _parameter(parameter, mode=1, model="model/start", output="model/d4", itermax=2, lbfgs=1,
               scope="0", floor="0.002")
    run = _run(s4_case, parameter, workflow)
    _ok(run)
    assert "Exact SH misfit: stage 1 LNORM 2 (L2) scope trace floor 2.000000e-03" in run.stdout
    for stage in (2, 3):
        assert (f"Exact SH misfit: stage {stage} LNORM 5 (normalized cross-correlation) "
                "scope trace floor 2.000000e-03") in run.stdout
        assert f"Exact SH L-BFGS: stage {stage} sigma" in run.stdout
    misfit = _misfit_rows(s4_case)
    assert len(misfit) == 6 and [int(r[-1]) for r in misfit] == [1, 1, 2, 2, 3, 3]
    for r in misfit:
        assert float(r[0]) > 0.0 and float(r[6]) < float(r[4])     # accepted, J decreases
    # path equality: objective path (line search) and objective/gradient path
    for current, following in ((misfit[0], misfit[1]), (misfit[2], misfit[3]),
                               (misfit[4], misfit[5])):
        assert following[4] == current[6], (current, following)
    # NCC values are bounded: per trace at most 2 per trace
    assert all(float(r[4]) <= 2.0 * NTR for r in misfit[2:])


@pytest.mark.integration
def test_d4_lnorm2_prints_no_misfit_line(s4_case: dict) -> None:
    _, _, run = _fwi(s4_case, "d4_l2", _workflow(s4_case, "d4_l2", [_row(lnorm=2)]))
    assert "Exact SH misfit" not in run.stdout


# D5: shot groups --------------------------------------------------------------

def _k8_fwi(case: dict, tag: str, rows: list[str], *, groups: int, nprocx: int = 1,
            scope="0", floor="0.0", binary: Path | None = None):
    root = case["root"]
    workflow = root / f"wfs4_{tag}.inp"
    workflow.write_text(WORKFLOW_HEADER + "\n" + "\n".join(rows) + "\n", encoding="ascii")
    parameter = root / f"s4_{tag}.inp"
    k8_parameter(parameter, mode=1, model="model/start", output=f"model/{tag}", itermax=2,
                 nprocx=nprocx, lbfgs=1, precond=2, records=K8_RECORDS, legacy=case["legacy"])
    with parameter.open("a", encoding="ascii", newline="\n") as f:
        f.write(_s4_records(146, scope, floor))
    return k8_mpirun(case, parameter, workflow, groups * nprocx, binary)


def _assert_equal(case: dict, ref_tag: str, ref_run, tag: str, run) -> int:
    ref, got = k8_outputs(case, ref_tag), k8_outputs(case, tag)
    assert sorted(got) == sorted(ref), sorted(set(got) ^ set(ref))
    differing = [k for k in ref if ref[k] != got[k]]
    assert not differing, differing
    assert k8_lines(run.stdout) == k8_lines(ref_run.stdout)
    return len(ref)


@pytest.fixture(scope="module")
def s4_k8_case(tmp_path_factory: pytest.TempPathFactory, denise_binary: Path,
               mpiexec: str) -> dict:
    return k8_make_case(tmp_path_factory.mktemp("sh_s4_k8"), denise_binary, mpiexec, readrec=1)


NCC_ROWS = [_row(lnorm=5, inv_stf=3, time_filt=1, fc_high=10.0, order=4, timewin=1, gamma=2000.0,
                 twm=0.01, twp=0.02, mute=1, offsetc=65.0),
            _row(lnorm=5, inv_stf=0, time_filt=1, fc_high=16.0, order=4)]


@pytest.mark.integration
@pytest.mark.parametrize("scope,nprocx,groups", [("0", 1, (2, 3)), ("1", 1, (2,)),
                                                 ("1", 2, (2,))])
def test_d5_shot_groups_bitwise_equal_with_ncc(s4_k8_case: dict, scope: str, nprocx: int,
                                               groups) -> None:
    ref_tag = f"d5_s{scope}_x{nprocx}_g1"
    ref_run = _k8_fwi(s4_k8_case, ref_tag, NCC_ROWS, groups=1, nprocx=nprocx, scope=scope)
    _ok(ref_run)
    assert "Exact SH misfit: stage 2 LNORM 5" in ref_run.stdout
    misfit = [ln.split() for ln in k8_outputs(s4_k8_case, ref_tag)["misfit"].decode().splitlines()
              if ln.strip()]
    assert [int(r[-1]) for r in misfit] == [1, 1, 2, 2]
    assert all(float(r[6]) < float(r[4]) for r in misfit)
    for g in groups:
        tag = f"d5_s{scope}_x{nprocx}_g{g}"
        run = _k8_fwi(s4_k8_case, tag, NCC_ROWS, groups=g, nprocx=nprocx, scope=scope)
        _ok(run)
        count = _assert_equal(s4_k8_case, ref_tag, ref_run, tag, run)
        print(f"S4-D5 scope={scope} NPROCX={nprocx} G={g} files={count} bytewise equal to G=1")


# D6: rejections --------------------------------------------------------------

REJECTIONS = {
    "lnorm_1": (dict(lnorm=1), {}, "LNORM=1 at stage 1; supported values: 2 or 5"),
    "lnorm_3": (dict(lnorm=3), {}, "LNORM=3 at stage 1; supported values: 2 or 5"),
    "lnorm_4": (dict(lnorm=4), {}, "LNORM=4 at stage 1; supported values: 2 or 5"),
    "lnorm_6": (dict(lnorm=6), {}, "LNORM=6 at stage 1; supported values: 2 or 5"),
    "lnorm_7": (dict(lnorm=7), {}, "LNORM=7 at stage 1; supported values: 2 or 5"),
    "lnorm_8": (dict(lnorm=8), {}, "LNORM=8 at stage 1; supported values: 2 or 5"),
    "inv_stf_1": (dict(inv_stf=1), {}, "LNORM = 5 (normalized cross-correlation) does not work "
                  "with INV_STF = 1"),
    "normalize_1": (dict(normalize=1), {}, "LNORM = 5 requires NORMALIZE = 0"),
    "scope_2": ({}, dict(scope="2"), "NKK_SCOPE (record 176) must be 0 (per trace) or 1"),
    "floor_negative": ({}, dict(floor="-0.001"), "NKK_FLOOR (record 177) must be finite and >= 0"),
    "scope_text": ({}, dict(scope="abc"), "SH-S4 record 176 NKK_SCOPE is not a number"),
    "floor_text": ({}, dict(floor="x"), "SH-S4 record 177 NKK_FLOOR is not a number"),
}


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(REJECTIONS) + ["second_stage_lnorm_3"])
def test_d6_rejected_before_the_first_iteration(s4_case: dict, name: str) -> None:
    root = s4_case["root"]
    if name == "second_stage_lnorm_3":
        rows, records, reason = [_row(), _row(lnorm=3)], {}, "LNORM=3 at stage 2"
    else:
        row, records, reason = REJECTIONS[name]
        rows = [_row(**row)]
    workflow = _workflow(s4_case, f"d6_{name}", rows)
    parameter = root / f"d6_{name}.inp"
    _parameter(parameter, mode=1, model="model/start", output=f"model/d6_{name}", **records)
    misfit = root / "log/misfit"
    run = _run(s4_case, parameter, workflow)
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout, run.stdout[-3000:]
    assert reason in run.stdout, run.stdout[-3000:]
    assert "TDFWI ITERATION" not in run.stdout
    assert not misfit.exists()
    for s, raw in s4_case["start"].items():
        assert (root / f"model/start.{s}").read_bytes() == raw
    assert not list((root / "model").glob(f"d6_{name}_*"))


@pytest.mark.integration
@pytest.mark.parametrize("records", [dict(scope="1"), dict(floor="0.01")])
def test_d6_records_outside_the_exact_sh_fwi_are_rejected(s4_case: dict, records: dict) -> None:
    parameter = s4_case["root"] / "d6_mode0.inp"
    _parameter(parameter, mode=0, model="model/true", seis_vy="su/d6_mode0_y.su", **records)
    run = _run(s4_case, parameter, _workflow(s4_case, "plain", [_row(lnorm=2, pro=0.01)]))
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout, run.stdout[-3000:]
    assert "SH-S4 records 176-177 (NKK_SCOPE, NKK_FLOOR) must be 0 outside the exact " \
           "visco-SH FWI" in run.stdout


def test_d0_contract_and_wiring(repository_root: Path) -> None:
    contract = (repository_root / "docs/sh_s4_robust_misfits.md").read_text(encoding="utf-8")
    assert contract.startswith("# S-4 contract: robust objectives in the exact viscoelastic SH FWI")
    for wrapper in ("src/SH/obj_sh_visc_exact.c", "src/SH/grad_obj_sh_visc_exact.c"):
        source = (repository_root / wrapper).read_text()
        assert "!exact_sh_s4_config_valid()" in source
        assert "shot_request.ncc_floor = exact_sh_s4_floor();" in source
    for shot in ("src/SH/obj_sh_visc_exact_shot.c", "src/SH/grad_obj_sh_visc_exact_shot.c"):
        assert "exact_sh_ncc_shot(denise_sh_group_comm()" in (repository_root / shot).read_text()


# D7: LNORM 2 against the base binary -------------------------------------------

BASE_BINARY = os.environ.get("DENISE_S4_BASE_BINARY")


@pytest.mark.integration
@pytest.mark.optional_prerequisite
@pytest.mark.skipif(not BASE_BINARY, reason="DENISE_S4_BASE_BINARY (binary of 8c022c3b) not set")
def test_d7_lnorm2_bitwise_equal_to_the_base(s4_case: dict, s4_k8_case: dict) -> None:
    base = Path(BASE_BINARY)
    root = s4_case["root"]
    rows = [_row(lnorm=2, time_filt=1, fc_high=fc, order=4, timewin=1, gamma=2000.0, twm=0.01,
                 twp=0.02, mute=1, offsetc=45.0) for fc in (8.0, 14.0)]
    workflow = _workflow(s4_case, "d7", rows)
    outputs = {}
    for name, binary in (("new", s4_case["binary"]), ("base", base)):
        parameter = root / f"d7_{name}.inp"
        _parameter(parameter, mode=1, model="model/start", output=f"model/d7_{name}", itermax=2,
                   lbfgs=1, nprocx=2)
        (root / "log/misfit").unlink(missing_ok=True)
        run = subprocess.run([s4_case["mpiexec"], "--oversubscribe", "-n", "2", str(binary),
                              str(parameter), str(workflow)], cwd=root, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
        _ok(run)
        files = {p.name.replace(f"d7_{name}", "TAG", 1): p.read_bytes()
                 for p in (root / "model").glob(f"d7_{name}_*")}
        files["misfit"] = (root / "log/misfit").read_bytes()
        outputs[name] = (files, [ln for ln in without_bound_count(run).stdout.splitlines()
                                 if ln.startswith("Exact SH")])
    assert sorted(outputs["new"][0]) == sorted(outputs["base"][0])
    assert [k for k in outputs["base"][0] if outputs["base"][0][k] != outputs["new"][0][k]] == []
    assert outputs["new"][1] == outputs["base"][1]
    # K-8 fixture, all modules, G = 2 (base and new)
    k8_rows = [_row(lnorm=2, inv_stf=1, time_filt=1, fc_high=fc, order=4, timewin=1, gamma=2000.0,
                    twm=0.01, twp=0.02, mute=1, offsetc=65.0) for fc in (10.0, 16.0)]
    runs = {name: _k8_fwi(s4_k8_case, f"d7_{name}", k8_rows, groups=2, binary=binary)
            for name, binary in (("new", s4_k8_case["binary"]), ("base", base))}
    for run in runs.values():
        _ok(run)
    runs = {name: without_bound_count(run) for name, run in runs.items()}
    count = _assert_equal(s4_k8_case, "d7_base", runs["base"], "d7_new", runs["new"])
    print(f"S4-D7 LNORM 2: S-2 fixture {len(outputs['new'][0])} files, K-8 fixture G=2 "
          f"{count} files bytewise equal to the base binary")
