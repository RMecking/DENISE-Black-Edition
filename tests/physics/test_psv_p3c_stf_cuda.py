"""PSV-P-3c: CPU against CUDA with an estimated source signal.

The estimation runs on the host from the impulse traces; the device gets
the finished signal like a known one.  The combined case of
test_psv_p3c_stf (INV_STF = 1, frequency filter, time window, near-offset
mute, trace kill, G1 trace norm, free surface, two shots) must give the same
signal file, the same objective and byte-identical raw gradients on the CPU
and on the default (no-FMA) CUDA build.  A source type other than the
explosion is rejected on CUDA.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.physics import test_psv_p3b_data_selection as p3b
from tests.physics import test_psv_p3c_stf as p3c
from tests.physics.test_m8e2c5_cuda_active_fwi import cuda_denise_binary  # noqa: F401
from tests.utilities.runner import result_summary

pytestmark = pytest.mark.integration


def _truth(tmp_path, repository_root, binary, mpiexec, model) -> Path:
    truth = tmp_path / "truth"
    p3b._prepare(truth, g._target_model(model, p3c._config()), case=None, mode=0)
    result = p3b._run(truth, repository_root, binary, mpiexec, gradient=False)
    assert result.returncode == 0, result_summary(result)
    return truth


@pytest.mark.optional_prerequisite   # needs a CUDA toolchain and GPU (absent in Hosted CI)
def test_cpu_and_cuda_agree_with_estimated_source(
        tmp_path, repository_root, denise_binary, cuda_denise_binary, mpiexec):
    model = g._reference_model(p3c._config())
    truth = _truth(tmp_path, repository_root, denise_binary, mpiexec, model)
    runs = {}
    for backend, binary in (("cpu", denise_binary), ("cuda", cuda_denise_binary)):
        d = tmp_path / f"combined_{backend}"
        p3c._prepare(d, model, p3c.CASES["combined"], observed=truth)
        runs[backend] = p3c._gradient_run(d, repository_root, binary, mpiexec, backend=backend)
    assert runs["cpu"]["stf"] == runs["cuda"]["stf"]
    assert runs["cpu"]["objective"] == runs["cuda"]["objective"]
    for f in g.PHYSICAL_FIELDS:
        assert runs["cpu"]["raw"][f] == runs["cuda"]["raw"][f], f


@pytest.mark.optional_prerequisite
def test_cuda_rejects_a_force_source_with_estimation(
        tmp_path, repository_root, denise_binary, cuda_denise_binary, mpiexec):
    model = g._reference_model(p3c._config())
    truth = _truth(tmp_path, repository_root, denise_binary, mpiexec, model)
    d = tmp_path / "force_cuda"
    p3c._prepare(d, model, p3c.CASES["plain"], observed=truth)
    p3c._sources(d, 3)
    result = p3b._run(d, repository_root, cuda_denise_binary, mpiexec, backend="cuda")
    assert result.returncode != 0, result_summary(result)
    output = (Path(result.stdout_path).read_text(encoding="utf-8", errors="replace") +
              Path(result.stderr_path).read_text(encoding="utf-8", errors="replace"))
    assert "INV_STF != 0 on CUDA supports source type 1" in output, result_summary(result)
