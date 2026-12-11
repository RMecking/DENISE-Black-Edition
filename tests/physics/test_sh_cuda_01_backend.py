"""SH-CUDA-01: selection, rejection and CPU/GPU equivalence of the CUDA path of the exact
viscoelastic SH FWI (docs/sh_cuda_01_contract.md; criteria frozen in the SH-CUDA-01 decision of
09.12.2026 and its addendum on the J limit).

Without a GPU (hosted CI):
C1  the plain denise stops on DENISE_SH_BACKEND=cuda before the first forward run, with a message
    (no silent CPU fallback);
C2  an unknown DENISE_SH_BACKEND value stops before the first forward run;
C3  DENISE_SH_BACKEND=cpu is bytewise equal to running without the variable.

With denise_cuda and exactly one visible CUDA device (optional prerequisite, skipped otherwise):
G1  32 x 32 S-2 driver case, FD4 with free surface (L 4) and FD8 with CPML on all sides (L 3):
    GPU against CPU with one process: traces relative L2 <= 1e-4, J relative <= 1e-3, raw
    gradient per class (Vs, rho, Q) relative L2 <= 1e-3, all values finite (criterion);
    bitwise equality is reported as a diagnosis only;
G2  full storage = plan A (automatic) = plan A with 7 segments = plan B = repetition, bytewise;
G3  two processes with DENISE_SH_BACKEND=cuda stop before the first forward run.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from tests.test_sh_k5_checkpoint_replay import _parameter
from tests.test_sh_s2_data_operators import (  # noqa: F401  (fixture is used by name)
    WORKFLOW_HEADER, s2_case)
from tests.test_sh_s3_stf import _row
from tests.test_m8e1b2a_cuda_psv_forward import _find_nvcc

pytestmark = pytest.mark.integration

ROW = _row(pro=0.0, inv_stf=0)
GRADIENTS = ("grad_vs", "grad_rho", "grad_qs")
CASES = {
    "fd4fs": dict(fdorder=4, mechanisms=4, free_surface=1),
    "fd8cpml": dict(fdorder=8, mechanisms=3, free_surface=0),
}


def _run(case: dict, binary: Path, tag: str, *, mode: int, backend: str | None,
         ranks: int = 1, segments: int = -1, env_extra=None, **kwargs):
    root = case["root"]
    workflow = root / f"wfcuda_{tag}.inp"
    workflow.write_text(WORKFLOW_HEADER + "\n" + ROW + "\n", encoding="ascii")
    parameter = root / f"cuda_{tag}.inp"
    _parameter(parameter, segments=segments, mode=mode, model="model/start",
               output=f"model/{tag}", seis_vy=f"su/{tag}_y.su", nprocx=ranks, **kwargs)
    misfit = root / "log/misfit"
    if misfit.exists():
        misfit.unlink()
    env = {k: v for k, v in os.environ.items()
           if k not in ("DENISE_SH_BACKEND", "DENISE_SH_CUDA_LEVELS", "DENISE_SH_CUDA_TIMING",
                        "DENISE_SH_EXACT_SEGMENTS_VERIFY")}
    if backend is not None:
        env["DENISE_SH_BACKEND"] = backend
    env.update(env_extra or {})
    return subprocess.run([case["mpiexec"], "--oversubscribe", "-n", str(ranks), str(binary),
                           str(parameter), str(workflow)], cwd=root, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900, env=env)


def _ok(run) -> None:
    assert run.returncode == 0 and "MPI_ABORT" not in run.stdout, run.stdout[-3000:]


def _stopped_before_forward(run, message: str) -> None:
    assert run.returncode != 0 or "MPI_ABORT" in run.stdout, run.stdout[-3000:]
    assert message in run.stdout, run.stdout[-3000:]
    assert "Starting simulation" not in run.stdout
    assert "TDFWI ITERATION" not in run.stdout


def _outputs(case: dict, tag: str) -> dict[str, bytes]:
    root = case["root"]
    files = {p.name.replace(tag, "TAG", 1): p.read_bytes()
             for p in (root / "model").glob(f"{tag}_*") if p.is_file()}
    files["misfit"] = (root / "log/misfit").read_bytes()
    return files


def _floats(raw: bytes) -> list[float]:
    return list(struct.unpack(f"={len(raw) // 4}f", raw))


def _su_samples(path: Path) -> list[float]:
    raw, out, k = path.read_bytes(), [], 0
    while k < len(raw):                       # SU: 240-byte header, ns in bytes 114-115
        ns = struct.unpack_from("=H", raw, k + 114)[0]
        out.extend(struct.unpack_from(f"={ns}f", raw, k + 240))
        k += 240 + 4 * ns
    return out


def _rel(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b) and len(a) > 0
    den = math.fsum(x * x for x in a)
    num = math.fsum((x - y) ** 2 for x, y in zip(a, b))
    assert den > 0.0
    return math.sqrt(num / den)


def _j(files: dict[str, bytes]) -> float:
    rows = [ln.split() for ln in files["misfit"].decode("ascii").splitlines() if ln.strip()]
    return float(rows[0][4])


# --------------------------------------------------------------------------- without a GPU
def test_c1_plain_denise_rejects_cuda(s2_case: dict) -> None:
    run = _run(s2_case, s2_case["binary"], "c1", mode=1, backend="cuda", **CASES["fd4fs"])
    _stopped_before_forward(run, "DENISE_SH_BACKEND=cuda needs the denise_cuda program")
    assert "does not fall back to the CPU" in run.stdout


def test_c2_unknown_backend_value_is_rejected(s2_case: dict) -> None:
    run = _run(s2_case, s2_case["binary"], "c2", mode=1, backend="gpu", **CASES["fd4fs"])
    _stopped_before_forward(run, "Unknown DENISE_SH_BACKEND='gpu' (allowed: cpu, cuda)")


def test_c3_cpu_selector_is_bytewise_equal_to_unset(s2_case: dict) -> None:
    for mode in (0, 1):
        ref_tag, cpu_tag = f"c3u_m{mode}", f"c3c_m{mode}"
        _ok(_run(s2_case, s2_case["binary"], ref_tag, mode=mode, backend=None, **CASES["fd4fs"]))
        if mode == 0:
            ref = (s2_case["root"] / f"su/{ref_tag}_y.su.shot1").read_bytes()
        else:
            ref = _outputs(s2_case, ref_tag)
        _ok(_run(s2_case, s2_case["binary"], cpu_tag, mode=mode, backend="cpu", **CASES["fd4fs"]))
        if mode == 0:
            assert (s2_case["root"] / f"su/{cpu_tag}_y.su.shot1").read_bytes() == ref
        else:
            got = _outputs(s2_case, cpu_tag)
            assert sorted(got) == sorted(ref) and len(ref) > 3
            assert [k for k in ref if ref[k] != got[k]] == []


# --------------------------------------------------------------------------- with a GPU
@pytest.fixture(scope="module")
def cuda_case(s2_case: dict, repository_root: Path) -> dict:
    make, nvcc = shutil.which("make"), _find_nvcc()
    if not make or not nvcc:
        pytest.skip("CUDA build toolchain is unavailable")
    archs = os.environ.get("DENISE_CUDA_ARCHS", "86")
    for command in ([make, "-C", "libcseife"],
                    [make, "-C", "src", "denise_cuda", f"NVCC={nvcc}", f"CUDA_ARCHS={archs}"]):
        build = subprocess.run(command, cwd=repository_root, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, check=False)
        assert build.returncode == 0, build.stdout[-3000:]
    binary = repository_root / "bin" / "denise_cuda"
    assert binary.is_file()
    probe = _run(s2_case, binary, "probe", mode=0, backend="cuda", **CASES["fd4fs"])
    if ("needs exactly one visible CUDA device" in probe.stdout
            or "device query failed" in probe.stdout):
        pytest.skip("exactly one visible CUDA device is required")
    _ok(probe)
    return dict(s2_case, cuda=binary)


@pytest.mark.optional_prerequisite
@pytest.mark.parametrize("name", sorted(CASES))
def test_g1_gpu_matches_cpu_with_one_process(cuda_case: dict, name: str) -> None:
    kw = CASES[name]
    traces, files = {}, {}
    for side, binary, backend in (("cpu", cuda_case["binary"], None),
                                  ("gpu", cuda_case["cuda"], "cuda")):
        tag = f"g1_{name}_{side}"
        _ok(_run(cuda_case, binary, f"{tag}_fwd", mode=0, backend=backend, **kw))
        traces[side] = _su_samples(cuda_case["root"] / f"su/{tag}_fwd_y.su.shot1")
        run = _run(cuda_case, binary, tag, mode=1, backend=backend, **kw)
        _ok(run)
        if side == "gpu":
            assert "Exact SH history CUDA: device" in run.stdout
        files[side] = _outputs(cuda_case, tag)
    cpu, gpu = files["cpu"], files["gpu"]
    assert sorted(cpu) == sorted(gpu)
    values = {"traces": _rel(traces["cpu"], traces["gpu"]),
              "J": abs(_j(cpu) - _j(gpu)) / abs(_j(cpu))}
    for g in GRADIENTS:
        key = f"TAG_stage_1_it_1.{g}"
        a, b = _floats(cpu[key]), _floats(gpu[key])
        assert all(math.isfinite(x) for x in a + b)
        values[g] = _rel(a, b)
    assert all(math.isfinite(x) for x in traces["cpu"] + traces["gpu"])
    limits = {"traces": 1e-4, "J": 1e-3, "grad_vs": 1e-3, "grad_rho": 1e-3, "grad_qs": 1e-3}
    for key, limit in limits.items():
        assert values[key] <= limit, (name, key, values[key], limit)
    bitwise = traces["cpu"] == traces["gpu"] and all(cpu[k] == gpu[k] for k in cpu)
    print(f"SH-CUDA-01 G1 {name} {values} bitwise_all_outputs={bitwise} (diagnosis)")


@pytest.mark.optional_prerequisite
def test_g2_memory_plans_are_bytewise_equal(cuda_case: dict) -> None:
    kw = CASES["fd4fs"]
    variants = (("full", 0, None, "plan full_storage"),
                ("auto", -1, None, "plan A_one_level"),
                ("a7", 7, None, "plan A_one_level segments 7 "),
                ("b", -1, {"DENISE_SH_CUDA_LEVELS": "2"}, "plan B_two_levels"),
                ("rep", 0, None, "plan full_storage"))
    ref = None
    for label, segments, extra, plan in variants:
        tag = f"g2_{label}"
        run = _run(cuda_case, cuda_case["cuda"], tag, mode=1, backend="cuda", segments=segments,
                   env_extra=extra, **kw)
        _ok(run)
        assert plan in run.stdout, (label, [ln for ln in run.stdout.splitlines() if "CUDA" in ln])
        got = _outputs(cuda_case, tag)
        if ref is None:
            ref = got
            assert len(ref) > 3
            continue
        assert sorted(got) == sorted(ref)
        assert [k for k in ref if ref[k] != got[k]] == [], label


@pytest.mark.optional_prerequisite
def test_g3_two_processes_are_rejected(cuda_case: dict) -> None:
    run = _run(cuda_case, cuda_case["cuda"], "g3", mode=1, backend="cuda", ranks=2,
               **CASES["fd4fs"])
    _stopped_before_forward(run, "DENISE_SH_BACKEND=cuda needs exactly one process")
