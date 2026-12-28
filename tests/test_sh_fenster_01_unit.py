"""SH-FENSTER-01, unit level (docs/sh_fenster_01_contract.md): the normalized
cross-correlation over several windows of a trace and the window table.

Misfit (src/SH/exact_sh_misfit.h):
M1  objective, per-trace values and window weights against an independent
    formula, 1 to 3 ranks; a window with weight 0 changes no bit;
M2  the receiver source against central differences of the objective;
M3  one window with weight 1 equals the misfit of LNORM 5 in every bit.
Table (src/SH/visco_sh_exact_windows.c):
T1  the weights of every shot, window and trace against an independent
    calculation, with own picks, offset limits, kill file, OFFSET_MUTE,
    TIME_FILT and windows at the end of the record;
T2  every violation of the table format and of the window rules stops with its
    message, and allowed neighbours pass.
F   six of the seven built-in faults of check G12 are found here; the seventh
    (source signal from all windows) needs the program
    (tests/test_sh_fenster_01.py).
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import shutil
import struct
import subprocess

import pytest

HARNESS = "tests/utilities/sh_fenster_01_harness.c"
MISFIT_HEADER = "src/SH/exact_sh_misfit.h"
TABLE_SOURCE = "src/SH/visco_sh_exact_windows.c"
OPERATORS = "src/SH/visco_sh_exact_data_operators.c"
FLOOR = 1.0e-3


def _compile(repository_root: Path, out: Path, *, header: Path | None = None,
             table: Path | None = None) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler
    first = [] if header is None else ["-I", str(header)]
    done = subprocess.run(
        [compiler, "-std=gnu99", "-O2", "-fcommon", *first, "-I", str(repository_root / "src/SH"),
         "-I", str(repository_root / "include"), str(repository_root / HARNESS),
         str(table or repository_root / TABLE_SOURCE), str(repository_root / OPERATORS),
         "-o", str(out), "-lm"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert done.returncode == 0, done.stdout
    return out


@pytest.fixture(scope="module")
def harness(tmp_path_factory: pytest.TempPathFactory, repository_root: Path) -> Path:
    return _compile(repository_root, tmp_path_factory.mktemp("sh_fenster_unit") / "harness")


# --------------------------------------------------------------------- misfit

def _f32(value: float) -> float:
    return struct.unpack("=f", struct.pack("=f", value))[0]


def _misfits(exe: Path, tmp: Path, mpiexec: str, problems, *, ranks: int = 1,
             single: bool = False) -> list:
    """Evaluates every (factor, syn, obs, w) in one start of the program:
    J, receiver source, per-trace values, bytes of J and source."""
    names = []
    for k, (factor, syn, obs, w) in enumerate(problems):
        ntr, nt = len(syn), len(syn[0])
        flat_w = [v for window in w for trace in window for v in trace]
        names += [tmp / f"in_{k}.bin", tmp / f"out_{k}.bin"]
        names[-2].write_bytes(
            struct.pack("=4id", len(factor), ntr, nt, int(single), FLOOR)
            + struct.pack(f"={len(factor)}d", *factor)
            + struct.pack(f"={ntr * nt}f", *(v for tr in syn for v in tr))
            + struct.pack(f"={ntr * nt}f", *(v for tr in obs for v in tr))
            + struct.pack(f"={len(flat_w)}d", *flat_w))
    done = subprocess.run([mpiexec, "--oversubscribe", "-n", str(ranks), str(exe), "misfit",
                           *map(str, names)], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=120)
    assert done.returncode == 0, done.stdout
    results = []
    for (factor, syn, _, _), path in zip(problems, names[1::2]):
        ntr, nt = len(syn), len(syn[0])
        raw = path.read_bytes()
        path.unlink()
        values = struct.unpack(f"={len(raw) // 8}d", raw)
        bar = [values[1 + i * nt:1 + (i + 1) * nt] for i in range(ntr)]
        rest = values[1 + ntr * nt:]
        trace = [[rest[(v * ntr + i) * 3:(v * ntr + i) * 3 + 3] for i in range(ntr)]
                 for v in range(len(factor))]
        results.append((values[0], bar, trace, raw[:8 * (1 + ntr * nt)]))
    return results


def _reference(factor, syn, obs, w):
    """Contract section 4, written independently: J and per window and trace
    (energy present, correlation, energy)."""
    total, table = [], []
    for lam, window in zip(factor, w):
        pairs = [([wk * x for wk, x in zip(wt[1:], s[1:])], [wk * x for wk, x in zip(wt[1:], d[1:])])
                 for wt, s, d in zip(window, syn, obs)]
        norms = [math.sqrt(math.fsum(x * x for x in b)) for _, b in pairs]
        live = [n for n in norms if n > 0.0]
        rows = []
        for (a, b), norm in zip(pairs, norms):
            if norm == 0.0:
                rows.append((0.0, 0.0, 0.0))
                continue
            eps = FLOOR * math.fsum(live) / len(live)
            size = math.sqrt(math.fsum(x * x for x in a) + eps * eps)
            c = math.fsum(x * y for x, y in zip(a, b)) / (size * norm)
            rows.append((1.0, c, norm * norm))
            total.append(lam * (1.0 - c))
        table.append(rows)
    return math.fsum(total), table


def _data(seed: int, ntr: int = 6, nt: int = 48):
    """Traces with a strong early and a weak late phase; three windows: early,
    late (some traces missing), and one that covers everything.  Samples are
    multiples of 2^-20, so that difference steps are exact in binary32."""
    rng = random.Random(seed)
    cut = nt // 2

    def dyadic(x: float) -> float:
        return round(max(-3.5, min(3.5, x)) * 2 ** 20) / 2 ** 20

    obs = [[dyadic(rng.gauss(0.0, 1.0) * (1.0 if k < cut else 0.01)) for k in range(nt)]
           for _ in range(ntr)]
    syn = [[dyadic((0.8 if k < cut else -0.3) * d + 0.3 * (1.0 if k < cut else 0.01)
                   * rng.gauss(0.0, 1.0)) for k, d in enumerate(tr)] for tr in obs]
    obs[2] = [0.0] * nt                                        # dead observed trace
    early = [[1.0 if k < cut else math.exp(-0.5 * (k - cut + 1) ** 2) for k in range(nt)]
             for _ in range(ntr)]
    late = [[1.0 if k >= cut else math.exp(-0.5 * (cut - k) ** 2) for k in range(nt)]
            for _ in range(ntr)]
    late[0] = [0.0] * nt
    late[4] = [0.0] * nt
    broad = [[rng.uniform(0.2, 1.0) for _ in range(nt)] for _ in range(ntr)]
    return syn, obs, [early, late, broad]


CASES = {"two": ([1.0, 2.5], [0, 1]), "three": ([0.7, 1.9, 0.4], [0, 1, 2]),
         "late_first": ([3.0, 0.5], [1, 0])}


def _m1_errors(exe: Path, tmp: Path, mpiexec: str, all_ranks=(1,)) -> list[str]:
    errors = []
    syn, obs, windows = _data(5)
    problems = [(factor, syn, obs, [windows[k] for k in use]) for factor, use in CASES.values()]
    results = {ranks: _misfits(exe, tmp, mpiexec, problems, ranks=ranks) for ranks in all_ranks}
    for k, name in enumerate(CASES):
        want, table = _reference(*problems[k])
        scale = max(abs(x) for tr in results[1][k][1] for x in tr)
        for ranks in all_ranks:
            got, bar, trace, _ = results[ranks][k]
            if abs(got - want) > 1.0e-13 * want:
                errors.append(f"{name} ranks {ranks} J {got} {want}")
            for v, i in ((v, i) for v in range(len(table)) for i in range(len(syn))):
                if any(abs(g - r) > 1.0e-13 * max(1.0, abs(r))
                       for g, r in zip(trace[v][i], table[v][i])):
                    errors.append(f"{name} ranks {ranks} window {v} trace {i}")
            if max(abs(x - y) for a, b in zip(bar, results[1][k][1]) for x, y in zip(a, b)) \
                    > 1.0e-13 * scale:
                errors.append(f"{name} ranks {ranks} source")
    return errors


def _step(k: int) -> float:
    return 2.0 ** -10 if k < 24 else 2.0 ** -16


def _m2_error(exe: Path, tmp: Path, mpiexec: str) -> float:
    """Largest |difference quotient - source| / max|source| at some entries."""
    factor, use = CASES["two"]
    syn, obs, windows = _data(9)
    w = [windows[k] for k in use]
    problems = [(factor, syn, obs, w)]
    # early samples, the overlap of the flanks, late samples, left-out traces
    entries = ((1, 6), (3, 23), (5, 24), (1, 30), (3, 47), (0, 40), (2, 10), (4, 35))
    for i, k in entries:
        for step in (2, 1, -1, -2):
            moved = [list(tr) for tr in syn]
            moved[i][k] = syn[i][k] + step * _step(k)
            assert _f32(moved[i][k]) == moved[i][k]
            problems.append((factor, moved, obs, w))
    results = _misfits(exe, tmp, mpiexec, problems)
    bar = results[0][1]
    scale = max(abs(v) for tr in bar for v in tr)
    late_scale = max(abs(v) for tr in bar for v in tr[len(syn[0]) // 2 + 4:])
    worst = 0.0
    for m, (i, k) in enumerate(entries):
        values, h = [r[0] for r in results[1 + 4 * m:5 + 4 * m]], _step(k)
        quotient = (8.0 * (values[1] - values[2]) - (values[0] - values[3])) / (12.0 * h)
        worst = max(worst, abs(quotient - bar[i][k]) / (scale if k < 28 else late_scale))
    return worst


def _observation_errors(exe: Path, tmp: Path, mpiexec: str, ranks: int = 1) -> list[str]:
    """A window with weight 0 in any position leaves J and the source as they
    are, bit for bit, and its values are still reported."""
    syn, obs, (early, late, broad) = _data(5)
    problems = [([1.0, 2.5], syn, obs, [early, late])]
    for position in range(3):
        factor, w = [1.0, 2.5], [early, late]
        factor.insert(position, 0.0)
        w.insert(position, broad)
        problems.append((factor, syn, obs, w))
    want, *results = _misfits(exe, tmp, mpiexec, problems, ranks=ranks)
    errors = []
    for position, got in enumerate(results):
        if got[3] != want[3]:
            errors.append(f"weight 0 at position {position} changes J or the source")
        table = _reference(*problems[position + 1])[1]
        if any(abs(got[2][position][i][1] - table[position][i][1]) > 1.0e-13 for i in range(6)):
            errors.append(f"report of the observation window at position {position}")
    return errors


def test_m1_objective_and_trace_values(harness: Path, tmp_path: Path, mpiexec: str) -> None:
    assert _m1_errors(harness, tmp_path, mpiexec, (1, 2, 3)) == []


def test_m1_source_is_the_sum_of_the_single_windows(harness: Path, tmp_path: Path,
                                                    mpiexec: str) -> None:
    """Check G4s: weighted sum of the sources, before the binary32 wavefields."""
    syn, obs, windows = _data(5)
    alone = [r[1] for r in _misfits(harness, tmp_path, mpiexec,
                                    [([1.0], syn, obs, [w]) for w in windows])]
    problems = [(factor, syn, obs, [windows[k] for k in use]) for factor, use in CASES.values()]
    for (factor, use), (_, bar, _, _) in zip(CASES.values(),
                                             _misfits(harness, tmp_path, mpiexec, problems)):
        scale = max(abs(v) for tr in bar for v in tr)
        worst = max(abs(value - math.fsum(lam * alone[k][i][n] for lam, k in zip(factor, use)))
                    for i, tr in enumerate(bar) for n, value in enumerate(tr))
        assert worst <= 1.0e-13 * scale


@pytest.mark.parametrize("ranks", [1, 3])
def test_m1_observation_window_changes_no_bit(harness: Path, tmp_path: Path, mpiexec: str,
                                              ranks: int) -> None:
    """Check G6 at the receiver source.  Does not show the dependence of a sum
    on the length of the MPI reduction (contract section 7)."""
    assert _observation_errors(harness, tmp_path, mpiexec, ranks) == []


def test_m2_receiver_source(harness: Path, tmp_path: Path, mpiexec: str) -> None:
    error = _m2_error(harness, tmp_path, mpiexec)
    print(f"FENSTER-M2 largest relative error {error:.3e}")
    assert error <= 1.0e-7


def test_m3_one_window_equals_lnorm_5(harness: Path, tmp_path: Path, mpiexec: str) -> None:
    syn, obs, windows = _data(5)
    problems = [([1.0], syn, obs, [window]) for window in windows]
    for one, plain in zip(_misfits(harness, tmp_path, mpiexec, problems),
                          _misfits(harness, tmp_path, mpiexec, problems, single=True)):
        assert one[3] == plain[3]


# ---------------------------------------------------------------------- table

NT, DT, DH = 200, 1.0e-3, 0.5
SHOTS = [(10.0, 5.0), (30.0, 5.0), (55.0, 5.0)]
RECEIVERS = [(24, 10), (40, 10), (60, 10), (80, 10), (100, 10), (120, 10)]       # nodes
PICKS = [[0.02 + 0.001 * abs(x * DH - s[0]) for x, _ in RECEIVERS] for s in SHOTS]
OWN = [[0.05 + 0.002 * i for i in range(len(RECEIVERS))] for _ in SHOTS]
KILL = [[0, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0]]


def _write_files(tmp: Path) -> None:
    for name, values in (("pick_", PICKS), ("own_", OWN)):
        for shot, row in enumerate(values, 1):
            (tmp / f"{name}{shot}.dat").write_text("".join(f"{v:.6f}\n" for v in row),
                                                    encoding="ascii")
    (tmp / "kill.dat").write_text("\n".join(" ".join(map(str, r)) for r in KILL) + "\n",
                                  encoding="ascii")


def _table(exe: Path, tmp: Path, text: str, *, stagemax=1, stage=1, time_filt=0, mute=0,
           offsetc=0.0, inv_stf=0, offsetc_stf=0.0, lnorm=5, scope=0, timewin=0, nt=NT):
    _write_files(tmp) if not (tmp / "kill.dat").exists() else None
    (tmp / "table.dat").write_bytes(text.encode("ascii"))
    (tmp / "setup.txt").write_text(
        f"{stagemax} {stage} {len(SHOTS)} {len(RECEIVERS)} {nt} {DT} {DH}\n"
        f"{time_filt} {mute} {offsetc} {inv_stf} {offsetc_stf} {lnorm} {scope} {timewin}\n"
        "pick_\n" + "".join(f"{x} {y}\n" for x, y in SHOTS)
        + "".join(f"{x} {y}\n" for x, y in RECEIVERS), encoding="ascii")
    out = tmp / "weights.bin"
    out.unlink(missing_ok=True)
    done = subprocess.run([str(exe), "table", "table.dat", "setup.txt", "weights.bin"], cwd=tmp,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    assert done.returncode == 0, done.stdout
    weights = None
    if out.exists():
        raw = out.read_bytes()
        weights = struct.unpack(f"={len(raw) // 8}d", raw)
    return done.stdout, weights


def _expected_weights(rows, *, time_filt=0, mute=0, offsetc=0.0):
    """Contract section 3, independent.  rows: from, to, flank, offset_min,
    offset_max, picks, kill (or None).  Returns weights and the counts traces,
    empty shots, cut, outside per window."""
    dt = _f32(DT)
    last = NT - 1 if time_filt else NT
    out, counts = [], [[0, 0, 0, 0] for _ in rows]
    for shot, (sx, sy) in enumerate(SHOTS):
        for v, (start, end, flank, near, far, picks, kill) in enumerate(rows):
            used = 0
            for i, (gx, gy) in enumerate(RECEIVERS):
                offset = math.hypot(gx * DH - sx, gy * DH - sy)          # exact here
                lo = _f32(float(f"{picks[shot][i]:.6f}")) + _f32(start)
                hi = _f32(float(f"{picks[shot][i]:.6f}")) + _f32(end)
                on = near <= offset < far and not (kill and kill[shot][i])
                on = on and not (mute == 1 and offset >= offsetc) and not (mute == 2 and offset <= offsetc)
                inside = any(lo <= k * dt <= hi for k in range(2, last + 1))
                if not (on and inside):
                    counts[v][3] += on
                    out += [0.0] * NT
                    continue
                used += 1
                counts[v][0] += 1
                counts[v][2] += hi > last * dt
                for k in range(1, NT + 1):
                    gap = max(lo - k * dt, k * dt - hi, 0.0)
                    out.append(0.0 if k > last else math.exp(-_f32(flank) * gap * gap))
            counts[v][1] += used == 0
    return out, counts


T1_TABLE = """# stage window from to flank offset_min offset_max weight picks kill
  1  2   0.030  0.080  2000  10  40  2.0  -     kill.dat   # late, kill list
  1  1  -0.010  0.030  1000   0  25  1.0  -     -

  1  3   0.100  0.300   500  12.5  60  0.0  own_  -
"""
T1_ROWS = [(-0.010, 0.030, 1000.0, 0.0, 25.0, PICKS, None),
           (0.030, 0.080, 2000.0, 10.0, 40.0, PICKS, KILL),
           (0.100, 0.300, 500.0, 12.5, 60.0, OWN, None)]
T1_SETTINGS = [{}, {"time_filt": 1}, {"mute": 1, "offsetc": 30.0}, {"mute": 2, "offsetc": 12.5}]


def _t1_errors(exe: Path, tmp: Path, settings: dict) -> list[str]:
    stdout, got = _table(exe, tmp, T1_TABLE, **settings)
    if got is None:
        return [stdout]
    want, counts = _expected_weights(T1_ROWS, **settings)
    errors = []
    if len(got) != len(want) or max(abs(g - w) for g, w in zip(got, want)) > 1.0e-6:
        errors.append("weights")
    for v, (traces, empty, cut, outside) in enumerate(counts):
        line = (f"traces {traces} shots_without_trace {empty} cut_at_record_end {cut} "
                f"outside_record {outside}")
        if not any(f"window {v + 1} from" in ln and ln.endswith(line)
                   for ln in stdout.splitlines()):
            errors.append(f"counts of window {v + 1}: {line}")
    return errors


@pytest.mark.parametrize("settings", T1_SETTINGS, ids=["plain", "filter", "far_mute", "near_mute"])
def test_t1_weights_and_counts(harness: Path, tmp_path: Path, settings: dict) -> None:
    assert _t1_errors(harness, tmp_path, settings) == []


def test_t1_case_covers_the_rules() -> None:
    """The reference case contains an empty shot, cut and left-out traces."""
    _, counts = _expected_weights(T1_ROWS)
    assert counts[1][1] == 1 and counts[2][2] > 0
    late = [(0.170, 0.300, 500.0, 0.0, 60.0, PICKS, None)]
    assert _expected_weights(late)[1][0][3] > 0


def test_t1_window_behind_the_record_is_left_out(harness: Path, tmp_path: Path) -> None:
    rows = [(0.170, 0.300, 500.0, 0.0, 60.0, PICKS, None)]
    stdout, got = _table(harness, tmp_path, "1 1 0.17 0.3 500 0 60 1 - -\n")
    want, counts = _expected_weights(rows)
    assert max(abs(g - w) for g, w in zip(got, want)) <= 1.0e-6
    assert f"outside_record {counts[0][3]}" in stdout


def test_t1_table_syntax_variants(harness: Path, tmp_path: Path) -> None:
    """CR/LF, tabs, a comment behind the entries and a last line without end."""
    _, want = _table(harness, tmp_path, "1 1 -0.01 0.03 1000 0 25 1 - -\n1 2 0.03 0.08 2000 10 40 2 - -\n")
    _, got = _table(harness, tmp_path, "# x\r\n1\t2\t0.03 0.08 2000 10 40 2 - - # y\r\n\r\n"
                                       "1 1 -1e-2 3e-2 1.0e3 0.0 25. 1.0 - -")
    assert want is not None and got == want


GOOD = "1 1 -0.01 0.03 1000 0 60 1 - -\n"
VIOLATIONS = {
    "empty": ("# only a comment\n", {}, "has no row"),
    "nine_entries": ("1 1 -0.01 0.03 1000 0 60 1 -\n", {}, "line 1 has 9 entries; 10 are required"),
    "eleven_entries": (GOOD + "1 2 0.03 0.08 1000 0 60 1 - - x\n", {}, "line 2 has 11 entries"),
    "stage_text": ("a 1 -0.01 0.03 1000 0 60 1 - -\n", {}, "stage and window must be integers"),
    "window_fraction": ("1 1.5 -0.01 0.03 1000 0 60 1 - -\n", {}, "stage and window must be integers"),
    "stage_0": ("0 1 -0.01 0.03 1000 0 60 1 - -\n", {}, "stage 0 does not exist"),
    "stage_2_of_1": (GOOD + "2 1 -0.01 0.03 1000 0 60 1 - -\n", {},
                     "line 2: stage 2 does not exist; the workflow file has 1 stage(s)"),
    "window_7": (GOOD + "1 7 0.03 0.08 1000 0 60 1 - -\n", {}, "window 7; windows are numbered 1 to 6"),
    "window_0": ("1 0 -0.01 0.03 1000 0 60 1 - -\n", {}, "window 0; windows are numbered 1 to 6"),
    "window_twice": (GOOD + GOOD, {}, "window 1 of stage 1 is given twice"),
    "window_gap": (GOOD + "1 3 0.03 0.08 1000 0 60 1 - -\n", {}, "numbered 1 to n without gaps"),
    "from_text": ("1 1 x 0.03 1000 0 60 1 - -\n", {}, "from is not a finite number"),
    "to_nan": ("1 1 -0.01 nan 1000 0 60 1 - -\n", {}, "to is not a finite number"),
    "from_equal_to": ("1 1 0.03 0.03 1000 0 60 1 - -\n", {}, "from must be smaller than to"),
    "flank_0": ("1 1 -0.01 0.03 0 0 60 1 - -\n", {}, "flank must be > 0"),
    "offset_order": ("1 1 -0.01 0.03 1000 60 60 1 - -\n", {}, "0 <= offset_min < offset_max"),
    "offset_negative": ("1 1 -0.01 0.03 1000 -1 60 1 - -\n", {}, "0 <= offset_min < offset_max"),
    "weight_negative": ("1 1 -0.01 0.03 1000 0 60 -1 - -\n", {}, "weight must be >= 0"),
    "all_weights_0": ("1 1 -0.01 0.03 1000 0 60 0 - -\n", {}, "stage 1 needs a window with weight > 0"),
    "lnorm": (GOOD, {"lnorm": 2}, "requires LNORM 5 (configured: 2)"),
    "scope": (GOOD, {"scope": 1}, "requires NKK_SCOPE (record 176) 0 (configured: 1)"),
    "inv_stf": (GOOD, {"inv_stf": 1}, "requires INV_STF 0 or 3 (configured: 1)"),
    "timewin": (GOOD, {"timewin": 1}, "requires TIMEWIN 0 in the workflow file (configured: 1)"),
    "stf_observation": ("1 1 -0.01 0.03 1000 0 60 0 - -\n1 2 0.03 0.08 1000 0 60 1 - -\n",
                        {"inv_stf": 3}, "window 1, which needs weight > 0"),
    "stf_empty_shot": ("1 1 -0.01 0.03 1000 0 60 1 - kill.dat\n", {"inv_stf": 3},
                       "shot 2 has no trace in window 1 for the source estimation"),
    "stf_offset": (GOOD, {"inv_stf": 3, "offsetc_stf": 1.5},
                   "shot 1 has no trace in window 1 for the source estimation"),
    "no_trace": (GOOD + "1 2 0.03 0.08 1000 500 600 1 - -\n", {}, "window 2 has no trace in any shot"),
    "no_trace_muted": ("1 1 -0.01 0.03 1000 30 60 1 - -\n", {"mute": 1, "offsetc": 20.0},
                       "window 1 has no trace in any shot"),
    "no_sample": ("1 1 0.5 0.6 1000 0 60 1 - -\n", {}, "window 1 has no trace in any shot"),
    "overlap": (GOOD + "1 2 0.0299 0.08 1000 0 60 1 - -\n", {},
                "windows 1 and 2 overlap on shot 1, trace 1"),
    "overlap_other_picks": (GOOD + "1 2 0.0 0.02 1000 0 60 1 own_ -\n", {}, "windows 1 and 2 overlap"),
    "picks_missing": ("1 1 -0.01 0.03 1000 0 60 1 nowhere_ -\n", {},
                      "the pick file nowhere_1.dat cannot be read or holds fewer than 6 finite times"),
    "picks_short": ("1 1 -0.01 0.03 1000 0 60 1 short_ -\n", {}, "the pick file short_1.dat"),
    "kill_missing": ("1 1 -0.01 0.03 1000 0 60 1 - nowhere.dat\n", {},
                     "the kill file nowhere.dat cannot be opened"),
    "kill_short": ("1 1 -0.01 0.03 1000 0 60 1 - kill_short.dat\n", {},
                   "needs one row per shot with a number 0 or 1 per receiver (shot 3, receiver 6)"),
    "kill_value": ("1 1 -0.01 0.03 1000 0 60 1 - kill_two.dat\n", {}, "(shot 1, receiver 2)"),
    "kill_long": ("1 1 -0.01 0.03 1000 0 60 1 - kill_long.dat\n", {},
                  "holds more numbers than shots and receivers"),
}


@pytest.fixture(scope="module")
def table_files(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("sh_fenster_table")
    _write_files(tmp)
    (tmp / "short_1.dat").write_text("0.1\n0.1\n", encoding="ascii")
    text = (tmp / "kill.dat").read_text()
    (tmp / "kill_short.dat").write_text(text.rstrip()[:-1], encoding="ascii")
    (tmp / "kill_two.dat").write_text(text.replace("1", "2", 1), encoding="ascii")
    (tmp / "kill_long.dat").write_text(text + "0\n", encoding="ascii")
    return tmp


@pytest.mark.parametrize("name", sorted(VIOLATIONS))
def test_t2_violations_stop_with_their_message(harness: Path, table_files: Path, name: str) -> None:
    text, settings, reason = VIOLATIONS[name]
    stdout, weights = _table(harness, table_files, text, **settings)
    assert weights is None
    last = stdout.splitlines()[-1]
    assert " -1 Exact viscoelastic SH FWI: SH_WINDOWS_FILE (record 208): " in last
    assert reason in last, last


ALLOWED = {
    "common_end": GOOD + "1 2 0.03 0.08 1000 0 60 1 - -\n",
    "observation_overlaps": GOOD + "1 2 0.0 0.08 1000 0 60 0 - -\n",
    "overlap_on_disjoint_offsets": "1 1 -0.01 0.03 1000 0 20 1 - -\n1 2 0.0 0.08 1000 20 60 1 - -\n",
    "six_windows": "".join(f"1 {k} {0.01 * k:g} {0.01 * (k + 1):g} 1000 0 60 1 - -\n"
                           for k in range(1, 7)),
}


@pytest.mark.parametrize("name", sorted(ALLOWED))
def test_t2_allowed_neighbours_pass(harness: Path, table_files: Path, name: str) -> None:
    stdout, weights = _table(harness, table_files, ALLOWED[name])
    assert weights is not None, stdout


# --------------------------------------------------------------------- faults

FAULTS = {
    "weight_forgotten": (MISFIT_HEADER, "if (factor[v] > 0.0) total += factor[v] * objective;",
                         "if (factor[v] > 0.0) total += objective;"),
    "weight_forgotten_in_the_source": (
        MISFIT_HEADER, "double part = factor * (wn * (c2 * a - c1 * b));",
        "double part = wn * (c2 * a - c1 * b);"),
    "eps_from_all_windows": (
        MISFIT_HEADER, "eps = floor_rel * (global[2 * v] / global[2 * v + 1]);",
        "{ double s = 0.0, m = 0.0; int u; for (u = 0; u < count; ++u) { s += global[2 * u]; "
        "m += global[2 * u + 1]; } eps = floor_rel * (s / m); }"),
    "source_overwritten": (MISFIT_HEADER, "*entry = (*entry == 0.0) ? part : *entry + part;",
                           "*entry = part;"),
    "observation_window_in_the_source": (
        MISFIT_HEADER, "if (!(factor[v] > 0.0)) continue;       /* observation window */\n",
        "if (!(factor[v] > 0.0)) { if (bar != NULL) exact_sh_ncc_trace_adjoint_add(i, nrec, nt, "
        "syn, obs, w, 1.0, 1.0 / (na * nb), ab / (na * na * na * nb), bar); continue; }\n"),
    "picks_of_the_first_window": (
        TABLE_SOURCE, "double pick = (double)row->picks[shot][global];",
        "double pick = (double)table.stages[1].row[0].picks[shot][global];"),
    "killed_traces_counted": (
        TABLE_SOURCE, "    if ((row->killed != NULL) && row->killed[shot][global]) return TRACE_LEFT_OUT;\n",
        ""),
}


@pytest.mark.parametrize("name", sorted(FAULTS))
def test_f_built_in_faults_are_found(repository_root: Path, tmp_path: Path, mpiexec: str,
                                     name: str) -> None:
    path, old, new = FAULTS[name]
    text = (repository_root / path).read_text(encoding="ascii")
    assert text.count(old) == 1
    changed = tmp_path / "changed" / Path(path).name
    changed.parent.mkdir()
    changed.write_text(text.replace(old, new), encoding="ascii")
    if path == MISFIT_HEADER:
        # the table source includes the header from its own directory: copy it too
        table = changed.parent / Path(TABLE_SOURCE).name
        table.write_bytes((repository_root / TABLE_SOURCE).read_bytes())
        exe = _compile(repository_root, tmp_path / "harness", header=changed.parent, table=table)
    else:
        exe = _compile(repository_root, tmp_path / "harness", table=changed)
    found = _m1_errors(exe, tmp_path, mpiexec) + _observation_errors(exe, tmp_path, mpiexec)
    error = _m2_error(exe, tmp_path, mpiexec)
    if error > 1.0e-7:
        found.append(f"source error {error:.3e}")
    found += _t1_errors(exe, tmp_path, {})
    print(f"FENSTER-G12 {name}: {found[:3]}")
    assert found
