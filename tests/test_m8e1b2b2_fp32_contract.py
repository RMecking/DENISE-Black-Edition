"""Freeze the narrow paired FD4/L=1 PSV factor-two precision contract."""

from __future__ import annotations

import re
from pathlib import Path


def test_fd4_gsls_factor_two_is_fp32_and_stress_remains_mixed(
    repository_root: Path,
) -> None:
    cpu_source = (
        repository_root / "src/PSV/update_s_visc_PML_PSV.c"
    ).read_text(encoding="utf-8")
    cuda_source = (
        repository_root / "src/CUDA/psv_fd4_l1.cu"
    ).read_text(encoding="utf-8")

    cpu_fd4 = cpu_source.split("case 4:", 1)[1].split("case 6:", 1)[0]

    # PSV-P-4: the CUDA stress kernel is templated on the half order H.  The
    # FD4 instance (H=2) is the common stress update plus the H==2 branch of
    # the memory update; FD8 (H=4) takes the else branch.
    kernel = cuda_source.split(
        "__global__ void stress_fd_l1", 1
    )[1].split("\n}\n", 1)[0]
    common, branches = kernel.split("if(H==2) {", 1)
    cuda_fd4_memory, cuda_fd8_memory = branches.split("} else {", 1)
    cuda_fd4 = common + cuda_fd4_memory
    # FD4 runs the H=2 instance: every order other than 8 is rejected by
    # validate_config, so the else branch of the launch is FD4 only.
    launch = cuda_source.split("int launch_stress(", 1)[1].split("\n}\n", 1)[0]
    assert re.search(
        r"if\(c->config\.fdorder==8\)\s*stress_fd_l1<4><<<.*?else\s*stress_fd_l1<2><<<",
        launch, re.S)
    assert re.search(
        r"\(c->fdorder\s*!=\s*4\s*&&\s*c->fdorder\s*!=\s*8\)", cuda_source)

    expected = (
        (cpu_fd4, (
            ("2.0", "f[j][i]", "vyy"),
            ("2.0", "f[j][i]", "vxx"),
            ("2.0f", "d[j][i][l]", "vyy"),
            ("2.0f", "d[j][i][l]", "vxx"),
        )),
        (cuda_fd4, (
            ("2.0", "d.f[q]", "vyy"),
            ("2.0", "d.f[q]", "vxx"),
            ("2.0f", "d.d1[q]", "vyy"),
            ("2.0f", "d.d1[q]", "vxx"),
        )),
        # FD8 mirrors the legacy CPU case-8 branch (2.0, double)
        (cuda_fd8_memory, (
            ("2.0", "d.d1[q]", "vyy"),
            ("2.0", "d.d1[q]", "vxx"),
        )),
    )
    for region, expressions in expected:
        for factor, coefficient, derivative in expressions:
            pattern = (
                rf"(?<![\w.]){re.escape(factor)}(?![\w.])"
                rf"\s*\*\s*{re.escape(coefficient)}\s*\*\s*{derivative}\b"
            )
            assert len(re.findall(pattern, region)) == 1
    # the FD4 memory update carries no double factor two
    assert not re.findall(r"(?<![\w.])2\.0(?![\w.])\s*\*\s*d\.d1\[q\]", cuda_fd4)
