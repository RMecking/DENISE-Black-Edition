"""PSV-P-3 evidence 1: program dot-product test with the free surface.

The exact visco-PSV gradient run (FREE_SURF=1, 600 steps, segmented replay
with 32 segments) is repeated with DENISE_PSV_EXACT_DOT_TEST=1.  After the
production reverse pass the program propagates a deterministic direction of
the native coefficients (f, g, d, e, fipjp, dip, prip, prjp; weighted toward
the surface rows) with a tangent-linear forward built from the production
step kernels, and reports <J dm, r> next to <dm, J^T r>.

Threshold (fixed before the first run): the tangent runs in FP32 through the
production kernels, the reverse in FP64.  FP32 rounding over ~600 steps is
expected near sqrt(600) * 6e-8 ~ 1.5e-6 relative; 1e-4 keeps a factor of
about 60 while an omitted or wrong surface transpose changes the product at
the percent level (direction weighted toward rows 1-4).
"""

from __future__ import annotations

import json

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

DOT_RELATIVE_MAX = 1.0e-4


def test_program_dot_product_with_free_surface(tmp_path, repository_root, denise_binary,
                                               mpiexec, monkeypatch):
    config = g.Config()
    model = g._reference_model(config)
    monkeypatch.setenv("DENISE_PSV_EXACT_FREE_SURFACE", "1")
    observed = tmp_path / "observed"
    g._write_case(observed, config, g._target_model(model, config), mode=0)
    g._forward(observed, repository_root, denise_binary, mpiexec, config)
    run = tmp_path / "dot"
    g._write_case(run, config, model, mode=1, observed=observed)
    monkeypatch.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
    monkeypatch.setenv("DENISE_PSV_EXACT_DOT_TEST", "1")
    result = run_denise(repository_root=repository_root, case_directory=run,
                        denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                        configuration={"package": "PSV-P-3", "role": "dot"},
                        timeout_seconds=300.0)
    assert result.returncode == 0, result_summary(result)
    report = json.loads((run / "jacobian" / "gradient.dot_test.json").read_text())
    print("PSV-P-3 program dot test:", json.dumps(report, sort_keys=True))
    assert report["free_surface"] == 1 and report["nt"] == config.samples_per_trace
    assert report["segments"] > 1
    assert abs(report["j_dm_dot_r"]) > 0.0
    assert report["relative_difference"] <= DOT_RELATIVE_MAX
