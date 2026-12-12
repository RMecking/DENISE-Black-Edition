"""FWI-OBJECTIVE-ONLY-01: ITERMAX = 0 evaluates the objective of the loaded
model on the exact viscoelastic SH path (docs/sh_objective_only_01_contract.md).

Driver level on the 32x32 cases of SH-K8 (five shots, observed data of a
MODE-0 run):

N1  the sum row equals the objective of the first FWI gradient evaluation
    (L2t[1]) in every bit, and the shot rows its shot values: L2, normalized cross-correlation per trace and per
    shot, stage filter with window and mute, estimated source signal, per-shot
    receivers, INVMAT1 3, a simultaneous source.  The FWI value is taken with
    all digits from a copy of the program that is linked with
    tests/utilities/sh_objective_only_probe.c;
N2  the sum row is the sum of the shot rows in shot order; shot groups and
    single processes give the same file bytewise;
N3  no gradient, model, step or source-signal file, no misfit log; every file
    that existed before the run is unchanged;
N4  (optional, DENISE_OO_BASE_BINARY) FWI runs are bytewise equal to the base;
N5  a deck whose line search fails has no misfit row in the FWI and a value
    here;
N6  rejections, non-finite values, and ITERMAX > 0 writes no objective file;
G1  (optional, DENISE_OO_CUDA_BINARY) CUDA against CPU within 1e-3.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

import pytest

from tests.test_sh_k8_shot_parallel import (
    ALL_RECORDS, NSHOTS, _make_case, _mpirun, _ok, _outputs, _parameter)
from tests.test_sh_s2_data_operators import WORKFLOW_HEADER
from tests.test_sh_s4_robust_misfits import _row
from tests.utilities.psv_p3_records import records_text

HEADER = ["# DENISE SH objective only, format 1",
          "# stage fc_low_Hz fc_high_Hz lnorm shot objective"]
PROBE = re.compile(r"^OO-PROBE gradient status 0 objective (\S+)$", re.M)
SHOT_PROBE = re.compile(r"^OO-PROBE shot (\d+) status 0 objective (\S+)$", re.M)
COMBINED = dict(time_filt=1, fc_high=12.0, order=4, timewin=1, gamma=2000.0, twm=0.01,
                twp=0.02, mute=1, offsetc=65.0)
STAGES = {
    "l2": dict(lnorm=2),
    "ncc": dict(lnorm=5),
    "l2_filter": dict(lnorm=2, time_filt=1, fc_low=4.0, fc_high=12.0, order=4),
    "l2_combined": dict(lnorm=2, **COMBINED),
    "ncc_combined": dict(lnorm=5, **COMBINED),
    "l2_stf1": dict(lnorm=2, inv_stf=1, **COMBINED),
    "ncc_stf3": dict(lnorm=5, inv_stf=3, **COMBINED),
    # two stages in a row with a fixed signal: each stage estimates its own
    "l2_stf3": dict(lnorm=2, inv_stf=3, **COMBINED),
    "l2_stf3_high": dict(lnorm=2, inv_stf=3, **{**COMBINED, "fc_high": 18.0}),
}


@pytest.fixture(scope="module")
def probe_binary(tmp_path_factory: pytest.TempPathFactory, repository_root: Path,
                 denise_binary: Path) -> Path:
    """The program of this tree with the gradient wrapper reported in full
    precision; objects that are up to date are reused."""
    assert shutil.which("make") and shutil.which("mpicc")
    tree = tmp_path_factory.mktemp("oo_probe")
    for name in ("src", "include", "libcseife"):
        shutil.copytree(repository_root / name, tree / name,
                        ignore=shutil.ignore_patterns(".cuda"))
    (tree / "bin").mkdir()
    probe = tree / "probe.o"
    for command in (
            ["mpicc", "-O2", "-fcommon", "-I", str(tree / "include"), "-c",
             str(repository_root / "tests/utilities/sh_objective_only_probe.c"), "-o", str(probe)],
            ["make", "-C", str(tree / "libcseife")],
            ["make", "-j4", "-C", str(tree / "src"), "denise",
             f"LFLAGS={probe} -Wl,--wrap=visco_sh_exact_objective_gradient "
             "-Wl,--wrap=visco_sh_exact_objective_gradient_shot "
             "-lm -lcseife -lfftw3 -lstdc++"]):
        done = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
        assert done.returncode == 0, done.stdout[-3000:]
    return tree / "bin/denise"


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory, denise_binary: Path, mpiexec: str) -> dict:
    return _make_case(tmp_path_factory.mktemp("sh_oo"), denise_binary, mpiexec, readrec=1)


@pytest.fixture(scope="module")
def readrec2_case(tmp_path_factory: pytest.TempPathFactory, denise_binary: Path,
                  mpiexec: str) -> dict:
    return _make_case(tmp_path_factory.mktemp("sh_oo_rr2"), denise_binary, mpiexec, readrec=2)


def _deck(case: dict, tag: str, rows: list[str], itermax: int, *, scope: int = 0,
          legacy: dict | None = None, **kwargs) -> tuple[Path, Path]:
    workflow = case["root"] / f"wf_{tag}.inp"
    workflow.write_text(WORKFLOW_HEADER + "\n" + "\n".join(rows) + "\n", encoding="ascii")
    parameter = case["root"] / f"{tag}.inp"
    _parameter(parameter, mode=1, model=kwargs.pop("model", "model/start"),
               output=f"model/{tag}", itermax=itermax, records=kwargs.pop("records", {}),
               legacy={**case["legacy"], **(legacy or {})}, **kwargs)
    with parameter.open("a", encoding="ascii", newline="\n") as fp:     # records 146..177
        fp.write(records_text(146) + "# record 175 (not used)\nRESERVED_175 =0\n"
                 f"# record 176\nNKK_SCOPE ={scope}\n# record 177\nNKK_FLOOR =0.0\n")
    return parameter, workflow


def _objective_path(case: dict) -> Path:
    return case["root"] / "log/misfit.objective"


def _run(case: dict, tag: str, rows: list[str], itermax: int, *, ranks: int = 1,
         binary: Path | None = None, **kwargs):
    _objective_path(case).unlink(missing_ok=True)
    return _mpirun(case, *_deck(case, tag, rows, itermax, **kwargs), ranks, binary)


def _table(case: dict, nshots: int = NSHOTS) -> list[dict]:
    """The stages of the objective file, with the checks of N2 on the sum."""
    lines = _objective_path(case).read_text(encoding="ascii").splitlines()
    assert lines[:2] == HEADER
    rows = [ln.split() for ln in lines[2:]]
    assert len(rows) % (nshots + 1) == 0
    stages = []
    for first in range(0, len(rows), nshots + 1):
        block = rows[first:first + nshots + 1]
        assert [r[4] for r in block] == [str(k) for k in range(1, nshots + 1)] + ["sum"]
        assert len({tuple(r[:4]) for r in block}) == 1
        assert int(block[0][0]) == first // (nshots + 1) + 1
        shots = [float(r[5]) for r in block[:-1]]
        total = 0.0
        for value in shots:
            total += value
        assert total == float(block[-1][5])
        assert all(value > 0.0 for value in shots)
        stages.append({"fc": (float(block[0][1]), float(block[0][2])), "lnorm": int(block[0][3]),
                       "shots": shots, "sum": total})
    return stages


def _fwi_value(run) -> float:
    values = PROBE.findall(run.stdout)
    assert values, run.stdout[-3000:]
    return float(values[0])


def test_n0_contract_and_wiring(repository_root: Path) -> None:
    contract = (repository_root / "docs/sh_objective_only_01_contract.md").read_text(
        encoding="utf-8")
    for line in HEADER:
        assert line in contract
    driver = (repository_root / "src/SH/FWI_SH_visc.c").read_text()
    branch = driver.index("visco_sh_exact_objective_shots(&exact_objective_request")
    loop = driver.index("while(iter<=ITERMAX){")
    assert driver.index("visco_sh_exact_stf_stage_begin(") < branch < loop
    assert "continue;" in driver[branch:loop]
    # the line search keeps the evaluation without shot values
    objective = (repository_root / "src/SH/obj_sh_visc_exact.c").read_text()
    assert "return visco_sh_exact_objective_shots(request, result, NULL);" in objective


# N1, N2 ----------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("scope", [0, 1])
def test_n1_every_stage_equals_the_fwi_start_value(case: dict, probe_binary: Path,
                                                   scope: int) -> None:
    """One objective-only run over all stages against one FWI run per stage."""
    names = [n for n in STAGES if scope == 0 or n.startswith("ncc")]
    run = _run(case, f"n1_s{scope}", [_row(**STAGES[n]) for n in names], 0, scope=scope)
    _ok(run)
    assert "TDFWI ITERATION" not in run.stdout
    table = _table(case)
    assert len(table) == len(names)
    # no gradient evaluation is made, and the probe itself changes nothing
    written = _objective_path(case).read_bytes()
    probed = _run(case, f"n1_s{scope}", [_row(**STAGES[n]) for n in names], 0, scope=scope,
                  binary=probe_binary)
    _ok(probed)
    assert "OO-PROBE" not in probed.stdout
    assert _objective_path(case).read_bytes() == written
    for k, name in enumerate(names):
        settings = STAGES[name]
        filtered = settings.get("time_filt", 0) == 1
        assert table[k]["lnorm"] == settings["lnorm"]
        assert table[k]["fc"] == ((settings.get("fc_low", 0.0), settings["fc_high"])
                                  if filtered else (0.0, 0.0))
        fwi = _run(case, f"n1_fwi_{name}_s{scope}", [_row(**settings)], 1, scope=scope,
                   binary=probe_binary)
        value = _fwi_value(fwi)
        logged = (case["root"] / "log/misfit").read_text().split()[4]
        print(f"OO-N1 scope={scope} {name}: objective only {table[k]['sum']:.17g} "
              f"FWI {value:.17g} log {logged}")
        assert table[k]["sum"] == value
        # every value stands at its own shot (with INV_STF and LNORM 2 the FWI
        # takes the value of the source estimation, which the probe cannot see)
        if settings["lnorm"] == 5 or not settings.get("inv_stf"):
            shots = [(int(n), float(v)) for n, v in SHOT_PROBE.findall(fwi.stdout)]
            assert shots == list(enumerate(table[k]["shots"], start=1))
            assert len(set(table[k]["shots"])) == NSHOTS
        assert f"{table[k]['sum']:e}" == logged
    # every stage has its own operators; only the first estimate of a fixed
    # signal (INV_STF 3) is the one of INV_STF 1 by definition
    sums = {name: stage["sum"] for name, stage in zip(names, table)}
    if scope == 0:
        assert sums.pop("l2_stf3") == sums["l2_stf1"]
    assert len(set(sums.values())) == len(sums)


@pytest.mark.integration
def test_n1_per_shot_receivers(readrec2_case: dict, probe_binary: Path) -> None:
    rows = [_row(**STAGES["l2_combined"])]
    _ok(_run(readrec2_case, "rr2", rows, 0))
    total = _table(readrec2_case)[0]["sum"]
    assert total == _fwi_value(_run(readrec2_case, "rr2_fwi", rows, 1, binary=probe_binary))


@pytest.mark.integration
def test_n1_invmat3_free_surface_and_mechanisms(case: dict, probe_binary: Path) -> None:
    rows = [_row(**STAGES["l2_filter"])]
    for tag, kwargs in (
            ("mu", dict(model="model/start_mu", invmat1=3)),
            ("fs", dict(legacy={"FD_ORDER": 8, "L": 2, "FL": "5.0 10.0", "FREE_SURF": 1}))):
        _ok(_run(case, f"n1_{tag}", rows, 0, **kwargs))
        total = _table(case)[0]["sum"]
        assert total == _fwi_value(_run(case, f"n1_{tag}_fwi", rows, 1, binary=probe_binary,
                                        **kwargs)), tag


@pytest.mark.integration
def test_n1_simultaneous_source_is_one_shot(case: dict, probe_binary: Path) -> None:
    (case["root"] / "source/single.dat").write_text("1\n160 0 140 0 20 1 0 1\n", encoding="ascii")
    kwargs = dict(nshots=1, legacy={"RUN_MULTIPLE_SHOTS": 0, "SOURCE_FILE": "source/single.dat"})
    rows = [_row(**STAGES["l2"])]
    _ok(_run(case, "sim", rows, 0, **kwargs))
    stage = _table(case, nshots=1)[0]
    assert stage["shots"] == [stage["sum"]]
    assert stage["sum"] == _fwi_value(_run(case, "sim_fwi", rows, 1, binary=probe_binary, **kwargs))


@pytest.mark.integration
@pytest.mark.parametrize("nprocx,groups", [(1, (2, 3)), (2, (2,))])
def test_n2_shot_groups_give_the_same_file(case: dict, nprocx: int, groups) -> None:
    """One file per domain decomposition, as in SH-K8; between decompositions
    only the rounding of the sums over subdomains differs."""
    rows = [_row(**STAGES[n]) for n in ("l2", "ncc_combined", "l2_stf1")]
    files = {}
    for g in (1, *groups):
        run = _run(case, f"n2_x{nprocx}_g{g}", rows, 0, ranks=g * nprocx, nprocx=nprocx,
                   precond=2, lbfgs=1, records=ALL_RECORDS)
        _ok(run)
        files[g] = _objective_path(case).read_bytes()
        assert len(_table(case)) == 3
    assert len(set(files.values())) == 1


# N3 --------------------------------------------------------------------------

def _tree(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


@pytest.mark.integration
def test_n3_only_the_objective_file_is_new(case: dict) -> None:
    root = case["root"]
    rows = [_row(**STAGES[n]) for n in ("l2", "l2_stf1")]
    parameter, workflow = _deck(case, "n3", rows, 0, precond=2, lbfgs=1, records=ALL_RECORDS)
    _objective_path(case).unlink(missing_ok=True)
    (root / "log/misfit").write_text("an older misfit log\n", encoding="ascii")
    # the model reader writes its copy <MFILE>.denise.* in every run
    for path in root.glob("model/start.denise.*"):
        path.unlink()
    for path in root.glob("log/denise.*"):
        path.unlink()
    before = _tree(root)
    run = subprocess.run([case["mpiexec"], "--oversubscribe", "-n", "1", str(case["binary"]),
                          str(parameter), str(workflow)], cwd=root, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
    _ok(run)
    after = _tree(root)
    assert {k: after.get(k) for k in before} == before
    new = sorted(set(after) - set(before))
    assert "log/misfit.objective" in new
    unexpected = [n for n in new if n != "log/misfit.objective" and
                  not n.startswith(("model/start.denise.", "log/denise."))]
    assert not unexpected, unexpected
    assert "Exact SH objective only: ITERMAX 0" in run.stdout
    for text in ("TDFWI ITERATION", "L2t[1]", "opteps_vp"):
        assert text not in run.stdout
    # the header is renewed by the next run: no rows of an older run survive
    _ok(_mpirun(case, *_deck(case, "n3b", rows[:1], 0), 1))
    assert len(_table(case)) == 1


# N4 --------------------------------------------------------------------------

BASE_BINARY = os.environ.get("DENISE_OO_BASE_BINARY")


@pytest.mark.integration
@pytest.mark.optional_prerequisite
@pytest.mark.skipif(not BASE_BINARY, reason="DENISE_OO_BASE_BINARY not set")
@pytest.mark.parametrize("ranks,nprocx", [(1, 1), (2, 1), (2, 2)])
def test_n4_fwi_outputs_equal_the_base(case: dict, ranks: int, nprocx: int) -> None:
    rows = [_row(**STAGES[n]) for n in ("l2_combined", "ncc", "l2_stf1")]
    files = {}
    for name, binary in (("base", Path(BASE_BINARY)), ("cand", None)):
        tag = f"n4_{name}_{ranks}{nprocx}"
        run = _run(case, tag, rows, 2, ranks=ranks, nprocx=nprocx, precond=2, lbfgs=1,
                   records=ALL_RECORDS, binary=binary)
        _ok(run)
        files[name] = _outputs(case, tag)
    assert sorted(files["base"]) == sorted(files["cand"])
    assert [k for k in files["base"] if files["base"][k] != files["cand"][k]] == []
    print(f"OO-N4 ranks={ranks} NPROCX={nprocx}: {len(files['base'])} files bytewise equal")


# N5 --------------------------------------------------------------------------

@pytest.mark.integration
def test_n5_failed_line_search_still_has_a_value(case: dict, probe_binary: Path) -> None:
    """STEPMAX 0 and a first step that raises J: the FWI stops in the line
    search and loses the value it already had; ITERMAX 0 reports it."""
    rows = [_row(**STAGES["l2"])]
    switches = dict(legacy={"EPS_SCALE": 0.4, "STEPMAX": 0})
    fwi = _run(case, "n5_fwi", rows, 1, binary=probe_binary, **switches)
    assert fwi.returncode != 0 or "MPI_ABORT was invoked" in fwi.stdout
    assert "Exact physical-Q SH line search failed" in fwi.stdout, fwi.stdout[-3000:]
    log = case["root"] / "log/misfit"
    assert not log.exists() or log.read_text().strip() == ""
    value = _fwi_value(fwi)
    _ok(_run(case, "n5", rows, 0, **switches))
    assert _table(case)[0]["sum"] == value
    print(f"OO-N5 FWI line search failed, objective only {value:.17g}")


# N6 --------------------------------------------------------------------------

@pytest.mark.integration
def test_n6_iterations_write_no_objective_file(case: dict) -> None:
    _ok(_run(case, "n6_fwi", [_row(**STAGES["l2"])], 1))
    assert not _objective_path(case).exists()
    assert (case["root"] / "log/misfit").read_text().strip()


@pytest.mark.integration
def test_n6_rejections_before_the_first_shot(case: dict) -> None:
    # the configuration checks of the FWI stay in force
    run = _run(case, "n6_lnorm", [_row(lnorm=7)], 0)
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout
    assert "LNORM=7 at stage 1" in run.stdout
    assert not _objective_path(case).exists()
    # an output file that cannot be written stops the run before any stage
    run = _run(case, "n6_path", [_row(**STAGES["l2_combined"])], 0,
               legacy={"MISFIT_LOG_FILE": "missing_folder/misfit"})
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout
    assert "<MISFIT_LOG_FILE>.objective cannot be written" in run.stdout
    assert "Exact SH data operators: stage 1" not in run.stdout


@pytest.mark.integration
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("value", ["nan", "inf"])
def test_n6_a_non_finite_value_is_an_error(case: dict, ranks: int, value: str) -> None:
    """One bad sample in the observed data of shot 3: the run stops and names
    the shot; no row of that stage is written."""
    root = case["root"]
    for k in range(1, NSHOTS + 1):
        shutil.copyfile(root / f"su/observed_y.su.shot{k}", root / f"su/bad_y.su.shot{k}")
    bad = root / "su/bad_y.su.shot3"
    raw = bytearray(bad.read_bytes())
    struct.pack_into("=f", raw, 240 + 4 * 200, float(value))      # trace 1, sample 201
    bad.write_bytes(raw)
    run = _run(case, f"n6_{value}_{ranks}", [_row(**STAGES["l2"])], 0, ranks=ranks,
               legacy={"DATA_DIR": "su/bad"})
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout
    assert "the objective of stage 1 is not finite (first at shot 3" in run.stdout, \
        run.stdout[-3000:]
    assert _objective_path(case).read_text(encoding="ascii").splitlines() == HEADER


# G1 --------------------------------------------------------------------------

CUDA_BINARY = os.environ.get("DENISE_OO_CUDA_BINARY")


@pytest.mark.integration
@pytest.mark.optional_prerequisite
@pytest.mark.skipif(not CUDA_BINARY, reason="DENISE_OO_CUDA_BINARY not set")
def test_g1_cuda_matches_the_cpu(case: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [_row(**STAGES[n]) for n in STAGES]
    _ok(_run(case, "g1_cpu", rows, 0))
    cpu = _table(case)
    monkeypatch.setenv("DENISE_SH_BACKEND", "cuda")
    run = _run(case, "g1_gpu", rows, 0, binary=Path(CUDA_BINARY))
    _ok(run)
    assert "Exact SH history CUDA: device" in run.stdout
    for name, a, b in zip(STAGES, cpu, _table(case)):
        worst = max(abs(x - y) / x for x, y in zip(a["shots"], b["shots"]))
        print(f"OO-G1 {name}: worst shot {worst:.3e} sum {abs(a['sum'] - b['sum']) / a['sum']:.3e}")
        assert worst <= 1.0e-3
        assert abs(a["sum"] - b["sum"]) <= 1.0e-3 * a["sum"]
