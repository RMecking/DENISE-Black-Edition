"""SH-CUDA-01: build wiring and test router of the CUDA SH path (docs/sh_cuda_01_contract.md).

Runs without a GPU and without a compiled DENISE (hosted CI, non-physics selection):

W1  the SH kernel is compiled without contraction (--fmad=false) and without fast math;
W2  the plain denise links sh_backend.c (CPU only, stops on DENISE_SH_BACKEND=cuda), and the
    denise_cuda target replaces it by the copy compiled with -DDENISE_ENABLE_CUDA_SH plus the
    SH kernel object, so that both programs link the backend (no silent CPU fallback in either);
W3  the router tests/utilities/sh_cuda_route.sh sends exactly the configurations that the
    preflight of src/SH/sh_backend.c releases to the CUDA program, and everything else to the CPU.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest


def _makefile(repository_root: Path) -> str:
    return (repository_root / "src" / "Makefile").read_text(encoding="utf-8")


def _rule(text: str, target: str) -> str:
    match = re.search(rf"^{re.escape(target)}:[^\n]*\n((?:\t[^\n]*\n)+)", text, re.MULTILINE)
    assert match, f"no rule for {target}"
    return match.group(0)


def test_w1_sh_kernel_is_compiled_without_contraction(repository_root: Path) -> None:
    text = _makefile(repository_root)
    assert "CUDA_SH_OBJ = $(CUDA_BUILD_DIR)/sh_visc_exact.o" in text
    rule = _rule(text, "$(CUDA_SH_OBJ)")
    assert "CUDA/sh_visc_exact.cu" in rule
    assert "--fmad=false" in rule
    assert "fast_math" not in rule and "fast-math" not in rule
    assert "CUDA_PSV_FMAD" not in rule      # independent of the PSV switch


def test_w2_both_programs_link_the_sh_backend(repository_root: Path) -> None:
    text = _makefile(repository_root)
    sh_sources = text[text.index("# add SH source files"):]
    sh_sources = sh_sources[:sh_sources.index("\n\n")]
    assert re.search(r"^\s*sh_backend\.c \\$", sh_sources, re.MULTILINE), "sh_backend.c not in denise"
    cuda_obj = re.search(r"^CUDA_DENISE_OBJ = (.*?)(?<!\\)\n", text, re.MULTILINE | re.DOTALL)
    assert cuda_obj
    body = cuda_obj.group(1)
    assert re.search(r"\$\(filter-out [^)]*\bsh_backend\.o\b[^)]*,\$\(DENISE_OBJ\)\)", body)
    assert "$(CUDA_SH_BACKEND_OBJ)" in body and "$(CUDA_SH_OBJ)" in body
    assert "CUDA_SH_BACKEND_OBJ = $(CUDA_BUILD_DIR)/sh_backend_cuda.o" in text
    rule = _rule(text, "$(CUDA_SH_BACKEND_OBJ)")
    assert "SH/sh_backend.c" in rule and "-DDENISE_ENABLE_CUDA_SH" in rule
    source = (repository_root / "src" / "SH" / "sh_backend.c").read_text(encoding="utf-8")
    assert "#ifndef DENISE_ENABLE_CUDA_SH" in source
    assert "does not fall back to the CPU" in source


ROUTER = Path("tests/utilities/sh_cuda_route.sh")


@pytest.fixture()
def router(repository_root: Path, tmp_path: Path) -> dict:
    if shutil.which("bash") is None:
        pytest.skip("bash is unavailable")
    script = repository_root / ROUTER
    assert script.is_file()
    if os.name != "nt":   # used directly as --denise-bin, so it must be executable
        assert os.access(script, os.X_OK), f"{script} is not executable"
    fakes = {}
    for name in ("cpu", "cuda"):
        fake = tmp_path / f"fake_{name}"
        fake.write_text(f"#!/usr/bin/env bash\necho \"{name} backend=${{DENISE_SH_BACKEND:-unset}} args=$*\"\n",
                        encoding="ascii", newline="\n")
        fake.chmod(0o755)
        fakes[name] = fake
    return {"script": script, "fakes": fakes, "root": tmp_path}


def _route(router: dict, records: dict[str, str], *, style: str = "paren", env_extra=None) -> str:
    base = {"PHYSICS": "5", "MODE": "1", "L": "4", "FD_ORDER": "4", "NPROCX": "1", "NPROCY": "1",
            "BOUNDARY": "0", "SNAP": "0", "SEISMO": "1"}
    base.update(records)
    par = router["root"] / "case.inp"
    if style == "paren":
        par.write_text("".join(f"text ({k}) = {v}\n" for k, v in base.items()), encoding="ascii")
    else:
        par.write_text("".join(f" {k} ={v}\n" for k, v in base.items()), encoding="ascii")
    env = {k: v for k, v in os.environ.items()
           if k not in ("DENISE_SH_BACKEND", "DENISE_SH_EXACT_SEGMENTS_VERIFY",
                        "OMPI_COMM_WORLD_SIZE", "PMI_SIZE")}
    env.update(ROUTE_CPU=str(router["fakes"]["cpu"]), ROUTE_CUDA=str(router["fakes"]["cuda"]),
               ROUTE_LOG=str(router["root"] / "route.log"), DENISE_SH_BACKEND="cpu")
    env.update(env_extra or {})
    result = subprocess.run(["bash", str(router["script"]), str(par), "wf.inp"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, timeout=60)
    assert result.returncode == 0, result.stdout
    return result.stdout.strip()


def test_w3_router_sends_released_cases_to_cuda(router: dict) -> None:
    for style in ("paren", "plain"):
        for records in ({}, {"MODE": "0"}, {"FD_ORDER": "8"}, {"L": "1"}, {"L": "64"}):
            out = _route(router, records, style=style)
            assert out.startswith("cuda backend=cuda args="), (style, records, out)
            assert out.endswith("wf.inp"), out


def test_w3_router_keeps_everything_else_on_the_cpu(router: dict) -> None:
    for records in ({"PHYSICS": "2"}, {"MODE": "2"}, {"MODE": "3"}, {"L": "0"}, {"FD_ORDER": "2"},
                    {"FD_ORDER": "6"}, {"NPROCX": "2"}, {"NPROCY": "2"}, {"BOUNDARY": "1"},
                    {"SNAP": "1"}, {"SEISMO": "2"}):
        out = _route(router, records)
        assert out.startswith("cpu backend=unset"), (records, out)
    assert _route(router, {}, env_extra={"OMPI_COMM_WORLD_SIZE": "2"}).startswith("cpu backend=unset")
    assert _route(router, {}, env_extra={"DENISE_SH_EXACT_SEGMENTS_VERIFY": "1"}).startswith(
        "cpu backend=unset")
    log = (router["root"] / "route.log").read_text(encoding="ascii").splitlines()
    assert len(log) == 13 and all(line.startswith("cpu ") for line in log)
