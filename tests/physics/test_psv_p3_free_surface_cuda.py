"""PSV-P-3 evidence 4: CPU against CUDA with the flat free surface.

The default (no-FMA) CUDA build and the CPU build run the exact visco-PSV
path with FREE_SURF=1 on the same case (explosive source in row j=2,
receivers in rows j=1-2, Qp != Qs, 32 replay segments):

* forward modelling with the exact surface: seismograms byte-identical;
* exact raw gradient (MODE=1): all five raw gradient files byte-identical.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.physics.test_m8e2c5_cuda_active_fwi import cuda_denise_binary  # noqa: F401
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration


def _explosive(directory: Path) -> None:
    source = directory / "source.dat"
    lines = source.read_text(encoding="ascii").splitlines()
    fields = lines[1].split()
    fields[-1] = "1"
    source.write_text(lines[0] + "\n" + " ".join(fields) + "\n", encoding="ascii")


def _run(directory, binary, repository_root, mpiexec, backend, monkeypatch):
    monkeypatch.setenv("DENISE_PSV_BACKEND", backend)
    result = run_denise(repository_root=repository_root, case_directory=directory,
                        denise_binary=binary, mpiexec=mpiexec, ranks=1,
                        configuration={"package": "PSV-P-3", "backend": backend},
                        timeout_seconds=300.0)
    assert result.returncode == 0, result_summary(result)


def _case(directory, model, mode, observed=None):
    config = g.Config()
    g._write_case(directory, config, model, mode=mode, observed=observed)
    _explosive(directory)


@pytest.mark.optional_prerequisite   # needs a CUDA toolchain and GPU (absent in Hosted CI)
def test_cpu_and_cuda_are_byte_identical_with_free_surface(
        tmp_path, repository_root, denise_binary, cuda_denise_binary, mpiexec, monkeypatch):
    config = g.Config()
    model = g._reference_model(config)
    seismograms = {}
    for backend, binary in (("cpu", denise_binary), ("cuda", cuda_denise_binary)):
        directory = tmp_path / f"forward_{backend}"
        _case(directory, g._target_model(model, config), mode=0)
        _run(directory, binary, repository_root, mpiexec, backend, monkeypatch)
        seismograms[backend] = {c: (directory / "su" / f"synthetic_{c}.su.shot1").read_bytes()
                                for c in ("x", "y")}
    assert seismograms["cpu"] == seismograms["cuda"]

    monkeypatch.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
    gradients = {}
    for backend, binary in (("cpu", denise_binary), ("cuda", cuda_denise_binary)):
        directory = tmp_path / f"gradient_{backend}"
        _case(directory, model, mode=1, observed=tmp_path / "forward_cpu")
        _run(directory, binary, repository_root, mpiexec, backend, monkeypatch)
        gradients[backend] = {name: (directory / "jacobian" / f"gradient.raw.{name}").read_bytes()
                              for name in g.PHYSICAL_FIELDS}
    for name in g.PHYSICAL_FIELDS:
        assert gradients["cpu"][name] == gradients["cuda"][name], name
