"""PSV-P-3: with a free surface the search direction reaches the top rows.

The P-2 update mask leaves the FW CPML cells unchanged.  With FREE_SURF=1 the
top FW rows are model cells (no top CPML); the scaled search direction must
be nonzero there, while it stays zero in the side and bottom CPML cells.
Found by the ladder case PSV-FS-LAND-01 (01.12.2026): before the fix the top
FW rows were never updated.
"""

from __future__ import annotations

from array import array

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

OPTIONAL_RECORDS = (            # records 116..137 in parser order
    ("Q_PARAMETERIZATION_MODE", 0), ("Q_APPROX_FMIN", 1.0), ("Q_APPROX_FMAX", 10.0),
    ("Q_APPROX_DF", 0.25),
    ("MIGRATION_SOURCE_PREFIX", "unused_a"), ("MIGRATION_DATA_PREFIX", "unused_b"),
    ("MIGRATION_IMAGE_PREFIX", "unused_c"),
    ("OPT_STEP_SCALING", 3), ("OPT_WEIGHT_PRIMARY", 1.0), ("OPT_WEIGHT_RHO", 1.0),
    ("OPT_WEIGHT_Q", 1.0), ("OPT_DIAG_OUT", 1), ("OPT_PRECOND", 0),
    ("OPT_PRECOND_EPS", 0.005), ("OPT_ALPHA_ADAPT", 0),
    ("OPT_ALPHA_ADAPT_FACTOR", 2.0), ("OPT_LBFGS", 0), ("OPT_LBFGS_M", 5),
    ("STF_LENGTH", -1.0), ("SH_EXACT_SEGMENTS", 0), ("OPT_BOUNDS", 1),
)


def test_search_direction_reaches_surface_rows(tmp_path, repository_root, denise_binary,
                                               mpiexec, monkeypatch):
    config = g.Config()
    model = g._reference_model(config)
    monkeypatch.setenv("DENISE_PSV_EXACT_FREE_SURFACE", "1")
    observed = tmp_path / "observed"
    g._write_case(observed, config, g._target_model(model, config), mode=0)
    g._forward(observed, repository_root, denise_binary, mpiexec, config)
    run = tmp_path / "update"
    g._write_case(run, config, model, mode=1, observed=observed)
    deck = run / "denise.inp"
    deck.write_text(deck.read_text(encoding="ascii") + "".join(
        f"# optional record\n{name} ={value}\n" for name, value in OPTIONAL_RECORDS),
        encoding="ascii")
    flow = (run / "workflow.inp").read_text(encoding="ascii").splitlines()
    header, values = flow[0].split(), flow[1].split()
    for key, value in (("INV_VP_ITER", "0"), ("INV_VS_ITER", "0"),
                       ("INV_RHO_ITER", "999999"), ("INV_QS_ITER", "999999")):
        values[header.index(key)] = value
    (run / "workflow.inp").write_text(flow[0] + "\n" + " ".join(values) + "\n", encoding="ascii")
    monkeypatch.delenv("DENISE_PSV_EXACT_VISCO_GRADIENT", raising=False)
    result = run_denise(repository_root=repository_root, case_directory=run,
                        denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                        configuration={"package": "PSV-P-3", "role": "update-mask"},
                        timeout_seconds=300.0)
    assert result.returncode == 0, result_summary(result)
    step = array("f")
    with (run / "jacobian" / "gradient_p2_stage_1_it_1.step.vs").open("rb") as stream:
        step.fromfile(stream, config.cell_count)
    fw = 8                                   # absorbing_width_gridpoints of the case
    column = lambda ix: step[ix * config.ny:(ix + 1) * config.ny]
    interior = [column(ix) for ix in range(fw, config.nx - fw)]
    assert max(abs(c[0]) for c in interior) > 0.0, "row 1 is not updated"
    assert max(abs(v) for c in interior for v in c[:fw]) > 0.0
    assert all(v == 0.0 for ix in range(fw) for v in column(ix))
    assert all(v == 0.0 for c in interior for v in c[config.ny - fw:])
