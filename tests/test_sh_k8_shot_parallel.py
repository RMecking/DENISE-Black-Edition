"""SH-K8: shot groups in the exact viscoelastic SH FWI
(docs/sh_k8_shot_parallel_contract.md; criteria fixed by the Owner on
2026-12-03 before candidate output).

Driver level on a 32x32 case with five shots and observed data of a MODE-0
run.  G = np / (NPROCX * NPROCY) shot groups; every test with several groups
uses at most four processes.

K1  every output (model, gradient, step, energy, preconditioner, taper and
    .stf files, the misfit log and the exact-path log lines) of a run with
    all selectable modules switched on is bytewise equal for G = 1, 2, 3, 4
    (NPROCX 1) and for G = 1, 2 (NPROCX 2);
K2  segmented history (SH_EXACT_SEGMENTS > 0) with G = 2 equals full storage
    with G = 1, and a reload of the second stage with G = 2 equals G = 1;
K3  READREC = 2 (per-shot receivers) and INVMAT1 = 3, G = 1 against G = 2;
K4  rejections before the first iteration: G > number of shots, G > 1 with
    RUN_MULTIPLE_SHOTS = 0, a history beyond the node memory with G = 2;
K5  the shot-group line and the node memory sum include the round buffers;
K6  (optional, DENISE_K8_BASE_BINARY) G = 1 against the base binary:
    OPT_PRECOND = 0 bytewise equal; OPT_PRECOND = 2 the raw gradient of the
    first iteration bytewise equal, the later differences are measured and
    printed (Owner decision 1: E is formed per shot, then added in shot
    order).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import struct
import subprocess

import pytest

from tests.test_sh_mask_01 import _file_mask, _patch, _switches, _write_mask_files
from tests.test_sh_precond_topo_01 import A, B, C, GAIN, TRAILING as TOPO_TRAILING
from tests.test_sh_s2_data_operators import (
    CELLS, PICKS, TRAILING as S2_TRAILING, WORKFLOW_HEADER, _write_model)
from tests.test_sh_s3_stf import _row
from tests.utilities.sh_fwi_fixture import write_sh_parameter

N = 32
SOURCES = tuple((x, 140.0) for x in (80.0, 120.0, 160.0, 200.0, 240.0))
RECEIVERS = ((100, 160), (120, 160), (140, 160), (180, 160), (200, 160), (220, 160))
NSHOTS = len(SOURCES)
EXCLUDED = ("Exact SH history", "Exact SH shot groups", "Exact SH replay")
SHOT_LINE = re.compile(r"^Exact SH STF: stage \d+ shot \d+ eps ")
LEGACY_LOG = re.compile(r"opteps_vp|L2t\[1\]|epst1\[1\]")
GROUP_LINE = re.compile(r"Exact SH shot groups: groups (\d+) processes_per_group (\d+) "
                        r"shots (\d+) rounds (\d+) round_buffer_GiB_per_process (\S+)")
HISTORY_LINE = re.compile(r"Exact SH history: SH_EXACT_SEGMENTS (-?\d+) segments (\d+) "
                          r"history_GiB_per_process (\S+) full_storage_GiB_per_process (\S+) "
                          r"node_GiB (\S+) physical_GiB (\S+) ranks_on_node (\d+)")


def _sources_text(sources) -> str:
    return f"{len(sources)}\n" + "".join(f"{x:g} 0 {y:g} 0 20 1 0 1\n" for x, y in sources)


def _receivers_text(receivers) -> str:
    return "".join(f"{x} {y}\n" for x, y in receivers)


def _parameter(path: Path, *, mode: int, model: str, output: str = "model/out",
               itermax: int = 1, nprocx: int = 1, nprocy: int = 1, lbfgs: int = 0,
               precond: int = 0, invmat1: int = 1, nshots: int = NSHOTS,
               records: dict | None = None, legacy: dict | None = None,
               time: float = 0.2) -> None:
    """Records 1-145: the frozen fixture, the S-2 trailing records 120-133 and
    records 134-145 of SH-PRECOND-TOPO-01."""
    write_sh_parameter(path, mode=mode, model_prefix=model, grad_method=0, inv_mod_out=1,
                       inv_model_file=output, itermax=itermax, nprocx=nprocx, nprocy=nprocy,
                       eps_scale=0.01, invmat1=invmat1)
    text = path.read_text(encoding="ascii")
    for old, new in (("(TIME) = 0.08\n", f"(TIME) = {time}\n"),
                     ("(PICKS_FILE) = picks/unused\n", "(PICKS_FILE) = picks/pick_\n"),
                     ("(MIN_ITER) = 1\n", f"(MIN_ITER) = {itermax}\n"),
                     ("(TESTSHOTS) = 1, 1, 1\n", f"(TESTSHOTS) = 1, {nshots}, 1\n")):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    trailing = dict(S2_TRAILING)
    trailing.update({"OPT_LBFGS": str(lbfgs), "OPT_PRECOND": str(precond)})
    text += "".join(f"({k}) = {trailing[k]}\n" for k, _ in S2_TRAILING)
    values = records or {}
    assert set(values) <= {name for name, _ in TOPO_TRAILING}
    text += "".join(f"({k}) = {values.get(k, default)}\n" for k, default in TOPO_TRAILING)
    path.write_text(text, encoding="ascii", newline="\n")
    if legacy:
        _patch(path, legacy)


def _mpirun(case: dict, parameter: Path, workflow: Path, ranks: int,
            binary: Path | None = None) -> subprocess.CompletedProcess[str]:
    misfit = case["root"] / "log/misfit"
    if misfit.exists():
        misfit.unlink()
    return subprocess.run([case["mpiexec"], "--oversubscribe", "-n", str(ranks),
                           str(binary or case["binary"]), str(parameter), str(workflow)],
                          cwd=case["root"], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=1200)


def _make_case(root: Path, denise_binary: Path, mpiexec: str, *, readrec: int) -> dict:
    for name in ("model", "source", "receiver", "su", "log", "picks"):
        (root / name).mkdir(parents=True, exist_ok=True)
    true_vs = [1900.0 if 18 <= x <= 22 and 18 <= y <= 22 else 2000.0
               for x in range(N) for y in range(N)]
    for prefix, vs in (("true", true_vs), ("start", [2000.0] * CELLS)):
        _write_model(root / f"model/{prefix}.vs", vs)
        _write_model(root / f"model/{prefix}.rho", [2000.0] * CELLS)
        _write_model(root / f"model/{prefix}.qs", [80.0] * CELLS)
    # INVMAT1 = 3 start model (mu = rho vs^2)
    _write_model(root / "model/start_mu.mu", [2000.0 * 2000.0 ** 2] * CELLS)
    for s in ("vs", "rho", "qs"):
        (root / f"model/start_mu.{s}").write_bytes((root / f"model/start.{s}").read_bytes())
    (root / "source/one.dat").write_text(_sources_text(SOURCES), encoding="ascii")
    (root / "source/three.dat").write_text(_sources_text(SOURCES[:3]), encoding="ascii")
    (root / "receiver/line.dat").write_text(_receivers_text(RECEIVERS), encoding="ascii")
    for k in range(1, NSHOTS + 1):
        # READREC = 2: shot k misses receiver k (different counts and positions).
        keep = [i for i in range(len(RECEIVERS)) if i != (k - 1) % len(RECEIVERS)]
        (root / f"receiver/line_shot_{k}.dat").write_text(
            _receivers_text([RECEIVERS[i] for i in keep]), encoding="ascii")
        picks = [PICKS[i] for i in keep] if readrec == 2 else PICKS
        (root / f"picks/pick_{k}.dat").write_text("".join(f"{p:.6f}\n" for p in picks),
                                                   encoding="ascii")
    case = {"root": root, "binary": denise_binary, "mpiexec": mpiexec, "readrec": readrec}
    mask = _write_mask_files(root, "k8", _file_mask())
    case["legacy"] = {**_switches(case, mask=mask, radius=25.0), "READREC": readrec}
    wf = root / "wf_forward.inp"
    wf.write_text(WORKFLOW_HEADER + "\n" + _row(inv_stf=0) + "\n", encoding="ascii")
    forward = root / "forward.inp"
    _parameter(forward, mode=0, model="model/true", legacy={"READREC": readrec})
    run = _mpirun(case, forward, wf, 1)
    assert run.returncode == 0, run.stdout[-3000:]
    assert (root / f"su/observed_y.su.shot{NSHOTS}").exists()
    return case


@pytest.fixture(scope="module")
def k8_case(tmp_path_factory: pytest.TempPathFactory, denise_binary: Path, mpiexec: str) -> dict:
    return _make_case(tmp_path_factory.mktemp("sh_k8_case"), denise_binary, mpiexec, readrec=1)


@pytest.fixture(scope="module")
def k8_readrec2_case(tmp_path_factory: pytest.TempPathFactory, denise_binary: Path,
                     mpiexec: str) -> dict:
    return _make_case(tmp_path_factory.mktemp("sh_k8_rr2"), denise_binary, mpiexec, readrec=2)


ALL_ROWS = [_row(pro=0.0, inv_stf=1, time_filt=1, fc_high=fc, order=4, timewin=1, gamma=2000.0,
                 twm=0.01, twp=0.02, mute=1, offsetc=65.0) for fc in (10.0, 16.0)]
ALL_RECORDS = {**A, **B, **C, **GAIN}


def _fwi(case: dict, tag: str, *, groups: int, nprocx: int = 1, nprocy: int = 1,
         rows=None, records: dict | None = None, legacy: dict | None = None,
         model: str = "model/start", itermax: int = 2, lbfgs: int = 1, precond: int = 2,
         binary: Path | None = None, **kwargs):
    root = case["root"]
    workflow = root / f"wfk8_{tag}.inp"
    workflow.write_text(WORKFLOW_HEADER + "\n" + "\n".join(rows or ALL_ROWS) + "\n",
                        encoding="ascii")
    parameter = root / f"k8_{tag}.inp"
    _parameter(parameter, mode=1, model=model, output=f"model/{tag}", itermax=itermax,
               nprocx=nprocx, nprocy=nprocy, lbfgs=lbfgs, precond=precond,
               records=ALL_RECORDS if records is None else records,
               legacy={**case["legacy"], **(legacy or {})}, **kwargs)
    return _mpirun(case, parameter, workflow, groups * nprocx * nprocy, binary)


def _ok(run) -> None:
    assert run.returncode == 0 and "MPI_ABORT" not in run.stdout, run.stdout[-4000:]


def _outputs(case: dict, tag: str) -> dict[str, bytes]:
    root = case["root"]
    files = {p.name.replace(tag, "TAG", 1): p.read_bytes()
             for p in (root / "model").glob(f"{tag}_*") if p.is_file()}
    files["misfit"] = (root / "log/misfit").read_bytes()
    return files


def _lines(stdout: str) -> tuple[list[str], list[str]]:
    """Exact-path and legacy log lines of MYID 0 in order; the per-shot STF
    lines of the group roots as a sorted list (their interleaving between
    groups is not deterministic)."""
    ordered, shots = [], []
    for ln in stdout.splitlines():
        ln = ln.strip()
        if SHOT_LINE.match(ln):
            shots.append(ln)
        elif (ln.startswith("Exact SH") and not ln.startswith(EXCLUDED)) or LEGACY_LOG.search(ln):
            ordered.append(ln)
    return ordered, sorted(shots)


BOUND_COUNT = re.compile(r"Exact SH bounds: stage \d+ iteration \d+ OPT_BOUNDS 0 "
                         r"reset_lower \d+ reset_upper \d+")


def without_bound_count(run):
    """The run for a comparison with a base binary older than SH-SCHRANKEN-01: without the
    lines that count the reset cells of the old bound rule.  Only this complete line is
    dropped; every other line, also of the projected bounds, stays."""
    kept = [ln for ln in run.stdout.splitlines(keepends=True)
            if not BOUND_COUNT.fullmatch(ln.strip())]
    return subprocess.CompletedProcess(run.args, run.returncode, "".join(kept), run.stderr)


def test_without_bound_count_drops_only_this_line() -> None:
    count = "Exact SH bounds: stage 1 iteration 2 OPT_BOUNDS 0 reset_lower 0 reset_upper 7"
    others = ["Exact SH bounds: OPT_BOUNDS 1 VSLOWERLIM 1.0e+02 VSUPPERLIM 4.5e+02", count + " x",
              "Exact SH bounds: stage 1 iteration 2 alpha 1.0e-02 clamped 4 blocked 7",
              count.replace("BOUNDS 0", "BOUNDS 1"), "Exact SH L-BFGS: stage 1 iteration 2"]
    text = "\n".join([others[0], count, " " + count, *others[1:]]) + "\n"
    run = without_bound_count(subprocess.CompletedProcess([], 0, text))
    assert run.stdout.splitlines() == others


def _assert_equal_runs(case: dict, ref_tag: str, ref_run, tag: str, run) -> int:
    ref, got = _outputs(case, ref_tag), _outputs(case, tag)
    assert sorted(got) == sorted(ref), sorted(set(got) ^ set(ref))
    differing = [k for k in ref if ref[k] != got[k]]
    assert not differing, differing
    assert _lines(run.stdout) == _lines(ref_run.stdout)
    return len(ref)


def _assert_rejected(run, case: dict, tag: str, reason: str) -> None:
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout, run.stdout[-3000:]
    assert reason in run.stdout, run.stdout[-3000:]
    assert "TDFWI ITERATION" not in run.stdout
    assert not (case["root"] / "log/misfit").exists()
    assert not list((case["root"] / "model").glob(f"{tag}_*"))


# K1 --------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("nprocx,groups", [(1, (2, 3, 4)), (2, (2,))])
def test_k1_all_modules_bitwise_equal_over_groups(k8_case: dict, nprocx: int, groups) -> None:
    ref_tag = f"k1_x{nprocx}_g1"
    ref_run = _fwi(k8_case, ref_tag, groups=1, nprocx=nprocx)
    _ok(ref_run)
    ref = _outputs(k8_case, ref_tag)
    for suffix in ("vs", "rho", "qs", "grad_vs", "step_vs", "energy", "precond",
                   "update_mask", "taper", "stf"):
        assert f"TAG_stage_2_it_2.{suffix}" in ref, suffix
    assert "TAG_stage_1_it_1.rterm" in ref
    misfit = [ln.split() for ln in ref["misfit"].decode().splitlines() if ln.strip()]
    assert [int(r[-1]) for r in misfit] == [1, 1, 2, 2]
    assert all(float(r[6]) < float(r[4]) for r in misfit)
    assert "lbfgs" in ref_run.stdout
    assert _lines(ref_run.stdout)[1]                 # per-shot STF lines of the group roots
    for g in groups:
        tag = f"k1_x{nprocx}_g{g}"
        run = _fwi(k8_case, tag, groups=g, nprocx=nprocx)
        _ok(run)
        count = _assert_equal_runs(k8_case, ref_tag, ref_run, tag, run)
        m = GROUP_LINE.search(run.stdout)
        assert m and (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))) == \
            (g, nprocx, NSHOTS, -(-NSHOTS // g))
        print(f"K8-K1 NPROCX={nprocx} G={g} files={count} bytewise equal to G=1")


# K2 --------------------------------------------------------------------------

@pytest.mark.integration
def test_k2_segmented_history_and_reload(k8_case: dict) -> None:
    full = _fwi(k8_case, "k2_full_g1", groups=1)
    _ok(full)
    seg = _fwi(k8_case, "k2_seg3_g2", groups=2,
               records={**ALL_RECORDS, "SH_EXACT_SEGMENTS": 3})
    _ok(seg)
    assert re.search(r"Exact SH replay: segments 3 ", seg.stdout)
    _assert_equal_runs(k8_case, "k2_full_g1", full, "k2_seg3_g2", seg)
    reload = {}
    for g in (1, 2):
        tag = f"k2_reload_g{g}"
        reload[g] = _fwi(k8_case, tag, groups=g, rows=[ALL_ROWS[1]],
                         model="model/k2_full_g1_stage_1_it_2")
        _ok(reload[g])
    _assert_equal_runs(k8_case, "k2_reload_g1", reload[1], "k2_reload_g2", reload[2])
    print("K8-K2 segmented G=2 == full G=1; reload G=2 == G=1")


# K3 --------------------------------------------------------------------------

@pytest.mark.integration
def test_k3_readrec2_per_shot_receivers(k8_readrec2_case: dict) -> None:
    case = k8_readrec2_case
    # OPT_PRECOND = 2, A and B need one receiver file for all shots (base rules)
    records = {**C, **GAIN}
    runs = {g: _fwi(case, f"k3_rr2_g{g}", groups=g, records=records, precond=1)
            for g in (1, 2)}
    for run in runs.values():
        _ok(run)
    _assert_equal_runs(case, "k3_rr2_g1", runs[1], "k3_rr2_g2", runs[2])


@pytest.mark.integration
def test_k3_invmat3_rms_scaling_and_alpha_adapt(k8_case: dict) -> None:
    # L-BFGS needs OPT_STEP_SCALING = 1 (base rule): steepest descent here
    runs = {g: _fwi(k8_case, f"k3_mu_g{g}", groups=g, invmat1=3, model="model/start_mu",
                    records={}, lbfgs=0,
                    legacy={"OPT_STEP_SCALING": 2, "OPT_ALPHA_ADAPT": 1})
            for g in (1, 2)}
    for run in runs.values():
        _ok(run)
    _assert_equal_runs(k8_case, "k3_mu_g1", runs[1], "k3_mu_g2", runs[2])


@pytest.mark.integration
def test_k3_fixed_stage_source_fd8_mechanisms_free_surface(k8_case: dict) -> None:
    """INV_STF = 3, FD order 8, two mechanisms, free surface; G = 3 (uneven)."""
    rows = [_row(pro=0.0, inv_stf=3, time_filt=1, fc_high=fc, order=4) for fc in (10.0, 16.0)]
    legacy = {"FD_ORDER": 8, "L": 2, "FL": "5.0 10.0", "FREE_SURF": 1}
    runs = {g: _fwi(k8_case, f"k3_fs_g{g}", groups=g, rows=rows, records={}, legacy=legacy)
            for g in (1, 3)}
    for run in runs.values():
        _ok(run)
    _assert_equal_runs(k8_case, "k3_fs_g1", runs[1], "k3_fs_g3", runs[3])


def test_k0_contract_and_build_wiring(repository_root: Path) -> None:
    contract = (repository_root / "docs/sh_k8_shot_parallel_contract.md").read_text(
        encoding="utf-8")
    assert contract.startswith("# K-8 contract: shot groups in the exact viscoelastic SH FWI")
    assert "visco_sh_exact_shot_groups.c" in (repository_root / "src/Makefile").read_text()
    header = (repository_root / "include/fd.h").read_text()
    for name in ("visco_sh_exact_shot_comm_impl", "visco_sh_exact_group_count_impl",
                 "visco_sh_exact_group_index_impl", "visco_sh_exact_round_gather_impl"):
        assert re.search(rf"{name}\([^;]*\)\s*__attribute__\(\(weak\)\);", header), name
    driver = (repository_root / "src/SH/FWI_SH_visc.c").read_text()
    assert "shot-group support is not linked" in driver


# K4 --------------------------------------------------------------------------

@pytest.mark.integration
def test_k4_more_groups_than_shots_is_rejected(k8_case: dict) -> None:
    run = _fwi(k8_case, "k4_g4_three", groups=4, nshots=3,
               legacy={"SOURCE_FILE": "source/three.dat"})
    _assert_rejected(run, k8_case, "k4_g4_three",
                     "4 shot groups (NCOLORS = np / (NPROCX*NPROCY)) for 3 shot(s)")


@pytest.mark.integration
def test_k4_simultaneous_sources_allow_one_group(k8_case: dict) -> None:
    run = _fwi(k8_case, "k4_sim_g2", groups=2, nshots=1, legacy={"RUN_MULTIPLE_SHOTS": 0})
    _assert_rejected(run, k8_case, "k4_sim_g2",
                     "2 shot groups (NCOLORS = np / (NPROCX*NPROCY)) for 1 shot(s); "
                     "at most one group per shot (RUN_MULTIPLE_SHOTS=0)")


@pytest.mark.integration
def test_k4_history_beyond_node_memory_with_groups(k8_case: dict) -> None:
    """Full storage with TIME 4000 s (8e6 steps, about 100 GiB per process)."""
    run = _fwi(k8_case, "k4_mem_g2", groups=2, rows=[_row(pro=0.0, inv_stf=0)], itermax=1,
               lbfgs=0, precond=0, records={}, time=4000.0)
    _assert_rejected(run, k8_case, "k4_mem_g2", "parameter record 135")
    assert GROUP_LINE.search(run.stdout)


# K5 --------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("nprocx,groups", [(1, 4), (2, 2)])
def test_k5_memory_report_includes_round_buffers(k8_case: dict, nprocx: int, groups: int) -> None:
    tag = f"k5_x{nprocx}_g{groups}"
    run = _fwi(k8_case, tag, groups=groups, nprocx=nprocx, rows=[_row(pro=0.0, inv_stf=0)],
               itermax=1, lbfgs=0, precond=0, records={})
    _ok(run)
    m = GROUP_LINE.search(run.stdout)
    assert m
    nx_local = N // nprocx
    round_bytes = (groups + 1) * 4 * nx_local * N * 4
    assert m.group(5) == f"{round_bytes / 2**30:.3f}"
    h = HISTORY_LINE.search(run.stdout)
    assert h and int(h.group(7)) == groups * nprocx
    per_process = float(h.group(3)) * 2**30 + round_bytes
    # node_GiB is printed with three decimals
    assert abs(float(h.group(5)) - groups * nprocx * per_process / 2**30) <= 0.0006 + \
        groups * nprocx * 0.0005


# K6 --------------------------------------------------------------------------

BASE_BINARY = os.environ.get("DENISE_K8_BASE_BINARY")


def _max_rel(a: bytes, b: bytes) -> float:
    x = struct.unpack(f"={len(a) // 4}f", a)
    y = struct.unpack(f"={len(b) // 4}f", b)
    scale = max(max(abs(v) for v in x), 1e-30)
    return max(abs(p - q) for p, q in zip(x, y)) / scale


@pytest.mark.integration
@pytest.mark.skipif(not BASE_BINARY, reason="DENISE_K8_BASE_BINARY not set")
@pytest.mark.parametrize("nprocx", [1, 2])
def test_k6_one_group_against_the_base(k8_case: dict, nprocx: int) -> None:
    base_records = {}                      # the base knows the same records 1-145
    off = {}
    for name, binary in (("base", Path(BASE_BINARY)), ("cand", None)):
        tag = f"k6_off_{name}_x{nprocx}"
        run = _fwi(k8_case, tag, groups=1, nprocx=nprocx, precond=0, records=base_records,
                   binary=binary)
        _ok(run)
        off[name] = (tag, without_bound_count(run))
    _assert_equal_runs(k8_case, off["base"][0], off["base"][1], off["cand"][0], off["cand"][1])
    on = {}
    for name, binary in (("base", Path(BASE_BINARY)), ("cand", None)):
        tag = f"k6_on_{name}_x{nprocx}"
        run = _fwi(k8_case, tag, groups=1, nprocx=nprocx, binary=binary)
        _ok(run)
        on[name] = _outputs(k8_case, tag)
    assert sorted(on["base"]) == sorted(on["cand"])
    for suffix in ("grad_vs", "grad_rho", "grad_qs"):
        key = f"TAG_stage_1_it_1.{suffix}"
        assert on["base"][key] == on["cand"][key], key
    first = [ln.split() for ln in on["base"]["misfit"].decode().splitlines() if ln.strip()][0]
    first_c = [ln.split() for ln in on["cand"]["misfit"].decode().splitlines() if ln.strip()][0]
    assert first[4] == first_c[4]
    for key in sorted(on["base"]):
        if key == "misfit" or key.endswith(".stf"):
            continue
        if on["base"][key] != on["cand"][key]:
            print(f"K8-K6 NPROCX={nprocx} {key} max_rel {_max_rel(on['base'][key], on['cand'][key]):.3e}")
    print(f"K8-K6 NPROCX={nprocx} misfit base/cand:\n{on['base']['misfit'].decode()}"
          f"{on['cand']['misfit'].decode()}")
