"""PSV-P-4 stage 2c: CPU against CUDA with FD_ORDER=8.

The default (no-FMA) CUDA build and the CPU build run the exact visco-PSV
path with FD_ORDER=8 on the P-4 cases (explosive source, Qp != Qs), without
free surface (source and receivers at depth) and with the exact free
surface of record 170 (source in row j=2, receivers in rows j=1-2):

* forward modelling: seismograms byte-identical;
* exact raw gradient (MODE=1): all five raw gradient files byte-identical.

Same criterion as the FD4 evidence of PSV-P-3 (test_psv_p3_free_surface_cuda).
"""

from __future__ import annotations

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.physics import test_psv_p4_fd8_exact as exact
from tests.physics import test_psv_p4_fd8_surface as surface
from tests.physics.test_m8e2c5_cuda_active_fwi import cuda_denise_binary  # noqa: F401
from tests.physics.test_psv_p3_free_surface_cuda import _explosive
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

CASES = {
    "nofs": (exact.CONFIG, exact._write, exact._target),
    "fs": (surface.CONFIG, surface._write, lambda m: g._target_model(m, surface.CONFIG)),
}


def _run(directory, binary, repository_root, mpiexec, backend, monkeypatch):
    monkeypatch.setenv("DENISE_PSV_BACKEND", backend)
    result = run_denise(repository_root=repository_root, case_directory=directory,
                        denise_binary=binary, mpiexec=mpiexec, ranks=1,
                        configuration={"package": "PSV-P-4", "backend": backend},
                        timeout_seconds=300.0)
    assert result.returncode == 0, result_summary(result)


@pytest.mark.optional_prerequisite   # needs a CUDA toolchain and GPU (absent in Hosted CI)
@pytest.mark.parametrize("case", sorted(CASES))
def test_fd8_cpu_and_cuda_are_byte_identical(case, tmp_path, repository_root, denise_binary,
                                             cuda_denise_binary, mpiexec,  # noqa: F811
                                             monkeypatch):
    config, write, target = CASES[case]
    model = g._reference_model(config)
    backends = (("cpu", denise_binary), ("cuda", cuda_denise_binary))
    for key in ("DENISE_PSV_EXACT_SEGMENTS", "DENISE_PSV_EXACT_FULL_STORAGE_REFERENCE",
                "DENISE_PSV_EXACT_DOT_TEST", "DENISE_PSV_EXACT_VISCO_GRADIENT"):
        monkeypatch.delenv(key, raising=False)
    seismograms = {}
    for backend, binary in backends:
        directory = tmp_path / f"forward_{backend}"
        write(directory, target(model), mode=0)
        _explosive(directory)
        _run(directory, binary, repository_root, mpiexec, backend, monkeypatch)
        seismograms[backend] = {c: (directory / "su" / f"synthetic_{c}.su.shot1").read_bytes()
                                for c in ("x", "y")}
    assert any(seismograms["cpu"]["y"])
    assert seismograms["cpu"] == seismograms["cuda"]

    monkeypatch.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
    gradients = {}
    for backend, binary in backends:
        directory = tmp_path / f"gradient_{backend}"
        write(directory, model, mode=1, observed=tmp_path / "forward_cpu")
        _explosive(directory)
        _run(directory, binary, repository_root, mpiexec, backend, monkeypatch)
        gradients[backend] = {name: (directory / "jacobian" / f"gradient.raw.{name}").read_bytes()
                              for name in g.PHYSICAL_FIELDS}
    for name in g.PHYSICAL_FIELDS:
        assert gradients["cpu"][name] == gradients["cuda"][name], name
