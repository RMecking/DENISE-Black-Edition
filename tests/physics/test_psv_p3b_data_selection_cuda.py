"""PSV-P-3b: CPU against CUDA with the combined data selection.

The combined case of test_psv_p3b_data_selection (frequency filter, time
window, near-offset mute, trace kill, G1 trace norm, free surface, two
shots) must give byte-identical raw gradients on the CPU and on the default
(no-FMA) CUDA build, and the same objective.
"""

from __future__ import annotations

import math

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.physics import test_psv_p3b_data_selection as p3b
from tests.physics.test_m8e2c5_cuda_active_fwi import cuda_denise_binary  # noqa: F401
from tests.utilities.runner import result_summary

pytestmark = pytest.mark.integration


@pytest.mark.optional_prerequisite   # needs a CUDA toolchain and GPU (absent in Hosted CI)
def test_cpu_and_cuda_agree_with_combined_selection(
        tmp_path, repository_root, denise_binary, cuda_denise_binary, mpiexec):
    config = p3b._config()
    model = g._reference_model(config)
    truth = tmp_path / "truth"
    p3b._prepare(truth, g._target_model(model, config), case=None, mode=0)
    result = p3b._run(truth, repository_root, denise_binary, mpiexec, gradient=False)
    assert result.returncode == 0, result_summary(result)
    runs = {}
    for backend, binary in (("cpu", denise_binary), ("cuda", cuda_denise_binary)):
        d = tmp_path / f"combined_{backend}"
        p3b._prepare(d, model, case="combined", observed=truth)
        runs[backend] = p3b._gradient_run(d, repository_root, binary, mpiexec, backend=backend)
    for f in g.PHYSICAL_FIELDS:
        assert runs["cpu"]["raw"][f] == runs["cuda"]["raw"][f], f
    assert math.isclose(runs["cpu"]["objective"], runs["cuda"]["objective"], rel_tol=1e-12)
