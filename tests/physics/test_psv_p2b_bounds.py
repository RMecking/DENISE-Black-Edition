"""PSV-P-2b: projected line search of the exact visco-PSV FWI (docs/psv_p2b.md 3).

References are recomputed here in double precision from the files the driver
writes (base model, search direction, raw gradient); they share no code with
the implementation.
"""
from __future__ import annotations
import json
import math
import numpy as np
import pytest
from tests.physics.test_visco_psv_physical_gradient_oracle import PHYSICAL_FIELDS
from tests.physics.test_visco_psv_distributed_gradient import _read_floats
from tests.physics.test_psv_p2_search_direction import (  # noqa: F401  (fixtures)
    ACTIVE, PRECONDITIONED, diag, experiment, f32, masked,
)

pytestmark = pytest.mark.integration
C1 = 1.0e-4
LIMIT_NAMES = dict(vp=("VPLOWERLIM", "VPUPPERLIM"), vs=("VSLOWERLIM", "VSUPPERLIM"))


def arrays(case, config, result):
    base = {f: np.array(_read_floats(case / "model" / f"current.{f}", config.cell_count),
                        dtype=np.float64) for f in ACTIVE}
    step = {f: np.array(diag(case, "step", f, config), dtype=np.float64) for f in ACTIVE}
    model = {f: np.array(result["model"][f], dtype=np.float64) for f in ACTIVE}
    raw = {f: np.array(result["raw"][f], dtype=np.float64) for f in ACTIVE}
    return base, step, model, raw


def check_executed_step(result, base, model, raw):
    lifecycle = result["lifecycle"]
    search = lifecycle["p2b_projected_line_search"]
    accepted = search["trials"][-1]
    gts = math.fsum(float(x) for f in ACTIVE for x in raw[f] * (model[f] - base[f]))
    assert gts < 0.0
    assert accepted["gts"] == pytest.approx(gts, rel=1e-12)
    moved = np.zeros(base[ACTIVE[0]].shape, dtype=bool)
    for f in ACTIVE:
        moved |= model[f] != base[f]
    assert accepted["changed_cells"] == int(np.count_nonzero(moved))
    assert search["armijo_c1"] == C1
    assert lifecycle["accepted_objective"] <= lifecycle["base_objective"] + C1 * accepted["gts"]
    return accepted


@pytest.fixture(scope="module")
def projected(experiment):
    """One active bound: the first trial of the unbounded rule would cross it."""
    e = experiment; config = e["config"]
    case, free = e["active"]("bounds_free", records=dict(PRECONDITIONED, OPT_BOUNDS=1))
    base, step, _, _ = arrays(case, config, free)
    alpha0 = free["lifecycle"]["trials"][0]["alpha"]
    trial = {f: base[f] - alpha0 * step[f] for f in ACTIVE}
    for f in ACTIVE:                       # a bound between the base and the first trial
        if trial[f].min() < base[f].min():
            limit = ("lower", LIMIT_NAMES[f][0], float(f32(0.5 * (trial[f].min() + base[f].min()))))
            break
        if trial[f].max() > base[f].max():
            limit = ("upper", LIMIT_NAMES[f][1], float(f32(0.5 * (trial[f].max() + base[f].max()))))
            break
    else:
        pytest.fail("no class leaves the range of its base model in the first trial")
    field = next(f for f in ACTIVE if limit[1] in LIMIT_NAMES[f])
    bounded = e["active"]("bounds_active", records=dict(PRECONDITIONED, OPT_BOUNDS=1),
                          parameters={limit[1]: limit[2]})
    return dict(free=(case, free), bounded=bounded, limit=limit, field=field)


def test_wide_bounds_equal_the_base_rule(experiment, projected):
    """Bounds that no trial reaches: the projected search accepts the same
    trial as the strict-decrease rule, bit for bit, and reports the executed
    step g_raw.s of the stored model."""
    e = experiment; config = e["config"]
    case, free = projected["free"]
    _, plain = e["active"]("bounds_off", records=PRECONDITIONED)
    for f in PHYSICAL_FIELDS:
        assert free["model"][f].tobytes() == plain["model"][f].tobytes(), f
        assert free["raw"][f].tobytes() == plain["raw"][f].tobytes(), f
    assert "p2b_projected_line_search" not in plain["lifecycle"]
    base, _, model, raw = arrays(case, config, free)
    accepted = check_executed_step(free, base, model, raw)
    assert accepted["clamped_values"] == 0


def test_projection_keeps_cells_inside_and_stores_the_evaluated_model(experiment, projected):
    """Contract 3: m_trial = P(m - alpha p) bit for bit, no cell outside the
    bound, executed step = model difference, Armijo on that step."""
    e = experiment; config = e["config"]
    case, result = projected["bounded"]
    side, name, value = projected["limit"]; f = projected["field"]
    base, step, model, raw = arrays(case, config, result)
    alpha = result["lifecycle"]["accepted_alpha"]
    for g in ACTIVE:
        expected = base[g] - alpha * step[g]
        if g == f:
            expected = np.maximum(expected, value) if side == "lower" else np.minimum(expected, value)
        assert np.array_equal(model[g], expected.astype(np.float32).astype(np.float64)), g
    assert (model[f] >= value).all() if side == "lower" else (model[f] <= value).all()
    accepted = check_executed_step(result, base, model, raw)
    assert accepted["clamped_values"] > 0
    assert int(np.count_nonzero(model[f] == value)) >= accepted["clamped_values"]
    # the unbounded first trial is what the projection changed
    assert result["lifecycle"]["trials"][0]["alpha"] == projected["free"][1]["lifecycle"]["trials"][0]["alpha"]


def test_reported_misfit_is_the_misfit_of_the_stored_model(experiment, projected):
    """A restart from the stored model starts at the reported accepted J."""
    e = experiment; config = e["config"]
    case, result = projected["bounded"]
    side, name, value = projected["limit"]
    prefix = case / result["lifecycle"]["persisted_prefix"]
    stored = {g: list(_read_floats(prefix.parent / f"{prefix.name}.{g}", config.cell_count))
              for g in PHYSICAL_FIELDS}
    _, restart = e["active"]("bounds_restart", records=dict(PRECONDITIONED, OPT_BOUNDS=1),
                             parameters={name: value}, model=stored)
    assert restart["lifecycle"]["base_objective"] == result["lifecycle"]["accepted_objective"]
