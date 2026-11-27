"""PSV-P-2b: projected line search of the exact visco-PSV FWI (docs/psv_p2b.md 3).

References are recomputed here in double precision from the files the driver
writes (base model, search direction, raw gradient); they share no code with
the implementation.
"""
from __future__ import annotations
import json
import math
import re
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
    assert accepted["gts"] == pytest.approx(gts, rel=1e-12, abs=0)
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


# ---------------------------------------------------------------- P-2b.3
from tests.physics.test_psv_p2_search_direction import (  # noqa: E402,F401
    QUASI_NEWTON, DIAGNOSTICS, base_model, cuda_denise_binary, grid, lbfgs_log,
    scaled_reference,
)
from tests.test_psv_p2_lbfgs import Reference, LBFGS  # noqa: E402

BOUNDED_LBFGS = dict(QUASI_NEWTON, OPT_BOUNDS=1)
BOUNDS_LINE = re.compile(
    r"Exact PSV bounds: stage (\d+) iteration (\d+) at bound vp (\d+)/(\d+) vs (\d+)/(\d+) "
    r"blocked vp (\d+)/(\d+) vs (\d+)/(\d+) residence vp (\d+) vs (\d+)")
ENTRIES_LINE = re.compile(
    r"Exact PSV L-BFGS bounds: stage (\d+) iteration (\d+) blocked entries (\d+) restarts (\d+)")


def deck(case):
    """name = value records of the written parameter file."""
    values = {}
    for line in (case / "denise.inp").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            name, value = line.split("=", 1)
            values[name.strip()] = value.strip()
    return values


def limits(case):
    d = deck(case)
    return {f: (float(f32(float(d[lo]))), float(f32(float(d[hi]))))
            for f, (lo, hi) in LIMIT_NAMES.items()}


def blocked_cells(base, raw, low, high, mask):
    """D2 rule, written from docs/psv_p2b.md 4: at the lower bound with
    g_raw > 0 or at the upper bound with g_raw < 0."""
    base, raw = np.asarray(base), np.asarray(raw)
    lower = mask & (base <= low) & (raw > 0.0)
    upper = mask & (base >= high) & (raw < 0.0)
    return lower, upper, mask & (base <= low), mask & (base >= high)


@pytest.fixture(scope="module")
def bounded_lbfgs(experiment, projected):
    side, name, value = projected["limit"]
    return experiment["active"]("bounds_lbfgs", records=BOUNDED_LBFGS,
                                parameters={"ITERMAX": 3, name: value},
                                workflow=dict(PRO=0.0))


def joint_fallback(field, base, stage_model, mask):
    """OPT_STEP_SCALING = 3 (docs/psv_p2b.md 2): u_c = m_s^2 q_c with m_s the
    model at the stage start (frozen), one common factor so that
    max_c max|u_c| / modelmax_c = 1, modelmax_c of the current base."""
    u = [np.where(mask, ms * ms * q, 0.0) for q, ms in zip(field, stage_model)]
    ratio = max(float(np.abs(x[mask]).max()) / float(np.abs(b[mask]).max())
                for x, b in zip(u, base))
    return [np.where(mask, f32_array(f32_array(x) / ratio), 0.0) for x in u]


def replay(case, config, iterations=3, *, joint=False, lbfgs=True):
    """Iteration by iteration through the recursive-BFGS reference with the
    projection Z and raw-gradient pairs.  joint: OPT_STEP_SCALING = 3 with
    m_s frozen at the stage start (fallback and L-BFGS variables)."""
    mask_list = masked(config); mask = np.array(mask_list)
    mask_grid = grid([float(m) for m in mask_list], config)
    bound = limits(case)
    stage_model = [np.array(v, dtype=np.float64) for v in base_model(case, config, 1)]
    reference = Reference(5, mask_grid); rows = []
    for k in range(1, iterations + 1):
        base = [np.array(v, dtype=np.float64) for v in base_model(case, config, k)]
        raw = [np.array(diag(case, "grad", f, config, k), dtype=np.float64) for f in ACTIVE]
        tapered = [np.array(diag(case, "tapered", f, config, k), dtype=np.float64) for f in ACTIVE]
        p = np.array(diag(case, "precond", "all", config, k), dtype=np.float64)
        cells = [blocked_cells(b, g, *bound[f], mask) for b, g, f in zip(base, raw, ACTIVE)]
        blocked = [lower | upper for lower, upper, _, _ in cells]
        field = [np.where(x, 0.0, f32_array(p * t)) for x, t in zip(blocked, tapered)]
        if joint:
            fallback = joint_fallback(field, base, stage_model, mask)
        else:
            fallback = [np.array(scaled_reference(list(q), list(b), mask_list))
                        for q, b in zip(field, base)]
        model_max = [float(np.abs(b[mask]).max()) for b in base]
        stack = lambda group: np.stack([grid(list(v), config) for v in group])
        if not lbfgs:
            want, report = stack(fallback), dict(action=0, pairs_used=0, blocked_entries=0)
        else:
            if k == 1:
                reference.begin(stack(base), local=joint)
            want, report = reference.step(stack(base), stack(tapered), stack(raw),
                                          grid(list(p), config), model_max, stack(fallback),
                                          blocked=stack([x.astype(float) for x in blocked]),
                                          raw_pairs=True)
        got = stack([diag(case, "step", f, config, k) for f in ACTIVE])
        rows.append(dict(want=want, got=got, report=report, fallback=stack(fallback),
                         blocked=stack([x.astype(float) for x in blocked]), cells=cells))
    return rows


def f32_array(values):
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def test_blocked_cells_are_removed_and_lbfgs_matches_reference(experiment, bounded_lbfgs):
    """P-2b.3 at driver level: blocked cells carry no step, the fallback is
    the class-max direction of the projected field, the L-BFGS direction is
    Z H Z g with raw-gradient pairs; every iteration is a projected step."""
    e = experiment; config = e["config"]
    case, result = bounded_lbfgs
    rows = replay(case, config)
    assert any(r["blocked"].sum() > 0 for r in rows), "no blocked cell in three iterations"
    entries = [dict(zip(("stage", "iter", "entries", "restarts"), map(int, m.groups())))
               for m in ENTRIES_LINE.finditer(result["stdout"])]
    for row in rows:
        assert np.all(row["got"][row["blocked"] != 0] == 0.0)
        if row["report"]["action"] == LBFGS:
            for c in range(2):
                scale = np.abs(row["want"][c]).max()
                assert np.abs(row["got"][c] - row["want"][c]).max() <= 1e-6 * scale
        else:
            assert np.array_equal(row["got"], row["fallback"])
    assert any(r["report"]["action"] == LBFGS for r in rows)
    assert [x["entries"] for x in entries] == [r["report"]["blocked_entries"] for r in rows]
    bound = limits(case)
    for k in (1, 2, 3):
        model = base_model(case, config, k + 1) if k < 3 else \
            [result["model"][f] for f in ACTIVE]
        for f, values in zip(ACTIVE, model):
            low, high = bound[f]
            assert min(values) >= low and max(values) <= high, (k, f)


def test_bound_diagnostics_match_the_written_fields(experiment, bounded_lbfgs):
    """D3: counts and location of the bound cells, residence and update
    energy, recomputed from the base models, raw gradients and acquisition."""
    e = experiment; config = e["config"]
    case, result = bounded_lbfgs
    rows = replay(case, config)
    printed = [tuple(map(int, m.groups())) for m in BOUNDS_LINE.finditer(result["stdout"])]
    assert [p[1] for p in printed] == [1, 2, 3]
    mask = np.array(masked(config))
    residence = {f: np.zeros(mask.shape, dtype=int) for f in ACTIVE}
    for row, line in zip(rows, printed):
        want = []
        for f, (lower, upper, at_lower, at_upper) in zip(ACTIVE, row["cells"]):
            residence[f] = np.where(at_lower | at_upper, residence[f] + 1, 0)
            want.append((int(at_lower.sum()), int(at_upper.sum()),
                         int(lower.sum()), int(upper.sum()), int(residence[f].max())))
        assert line[2:6] == (want[0][0], want[0][1], want[1][0], want[1][1])
        assert line[6:10] == (want[0][2], want[0][3], want[1][2], want[1][3])
        assert line[10:12] == (want[0][4], want[1][4])
    diagnostics = result["lifecycle"]["p2b_diagnostics"]
    nx, ny = config.nx, config.ny
    for f, (lower, upper, at_lower, at_upper) in zip(ACTIVE, rows[-1]["cells"]):
        got = diagnostics[f]
        assert (got["at_lower"], got["at_upper"], got["blocked_lower"], got["blocked_upper"]) == \
            (int(at_lower.sum()), int(at_upper.sum()), int(lower.sum()), int(upper.sum()))
        for name, cells in (("first_blocked_lower", lower), ("first_blocked_upper", upper)):
            # file order n = (i-1)*ny + (j-1); report index (j-1)*nx + (i-1)
            index = [(n % ny) * nx + n // ny for n in np.flatnonzero(cells)]
            assert got[name] == (min(index) if index else -1), (f, name)
        assert got["max_residence"] == int(residence[f].max())
    # update energy of the last iteration
    d = deck(case); dh = float(d["DH"]); radius = float(d["SRTRADIUS"])
    sources = [tuple(map(float, line.split()))
               for line in (case / "source.dat").read_text().splitlines()[1:] if line.strip()]
    receivers = [tuple(map(float, line.split()))
                 for line in (case / "receiver.dat").read_text().splitlines() if line.strip()]
    base = base_model(case, config, 3)
    energy = np.zeros(mask.shape)
    for f, b in zip(ACTIVE, base):
        energy += (np.array(result["model"][f], dtype=np.float64) - np.array(b, dtype=np.float64)) ** 2
    n = np.arange(mask.size); gi = n // ny + 1; gj = n % ny + 1
    x, y = dh * gi, dh * gj
    near = lambda px, py: np.hypot(x - px, y - py) < radius
    source = np.zeros(mask.shape, dtype=bool)
    for s in sources:
        source |= near(s[0], s[2])
    receiver = np.zeros(mask.shape, dtype=bool)
    for r in receivers:
        receiver |= near(dh * math.floor(r[0] / dh + 0.5), dh * math.floor(r[1] / dh + 0.5))
    total = math.fsum(energy)
    assert diagnostics["update_energy"] == pytest.approx(total, rel=1e-12, abs=0)
    assert diagnostics["source_zone_share"] == pytest.approx(math.fsum(energy[source]) / total, rel=1e-12, abs=0)
    assert diagnostics["receiver_zone_share"] == pytest.approx(math.fsum(energy[receiver]) / total, rel=1e-12, abs=0)
    assert diagnostics["zone_radius"] == radius
    bounds = result["lifecycle"]["p2b_lbfgs_bounds"]
    assert bounds["restarts"] == sum(1 for r in rows if r["report"]["action"] == 2)


@pytest.mark.parametrize("layout", [(2, 1), (1, 2), (2, 2)])
def test_projected_search_is_bitwise_mpi_invariant(experiment, projected, layout):
    """Projection, blocked cells and the class-max direction are cell-local:
    the bounded fallback run is byte-identical on every layout."""
    e = experiment; config = e["config"]
    side, name, value = projected["limit"]
    reference_case, reference = projected["bounded"]
    case, result = e["active"](f"bounds_active_{layout[0]}_{layout[1]}", layout=layout,
                               records=dict(PRECONDITIONED, OPT_BOUNDS=1),
                               parameters={name: value})
    for f in ACTIVE:
        assert diag(case, "step", f, config).tobytes() == \
            diag(reference_case, "step", f, config).tobytes(), f
    for f in PHYSICAL_FIELDS:
        assert result["model"][f].tobytes() == reference["model"][f].tobytes(), f
    got = result["lifecycle"]["p2b_projected_line_search"]["trials"]
    want = reference["lifecycle"]["p2b_projected_line_search"]["trials"]
    assert [(t["changed_cells"], t["clamped_values"]) for t in got] == \
        [(t["changed_cells"], t["clamped_values"]) for t in want]
    for a, b in zip(got, want):
        assert a["gts"] == pytest.approx(b["gts"], rel=1e-12, abs=0)


@pytest.mark.parametrize("layout", [(2, 1), (1, 2)])
def test_bounded_lbfgs_mpi_within_tolerance(experiment, projected, bounded_lbfgs, layout):
    e = experiment; config = e["config"]
    side, name, value = projected["limit"]
    reference_case, reference = bounded_lbfgs
    case, result = e["active"](f"bounds_lbfgs_{layout[0]}_{layout[1]}", layout=layout,
                               records=BOUNDED_LBFGS, parameters={"ITERMAX": 3, name: value},
                               workflow=dict(PRO=0.0))
    assert [(r["action"], r["pair"], r["pairs"]) for r in lbfgs_log(result["stdout"])] == \
        [(r["action"], r["pair"], r["pairs"]) for r in lbfgs_log(reference["stdout"])]
    assert BOUNDS_LINE.findall(result["stdout"]) == BOUNDS_LINE.findall(reference["stdout"])
    for iteration in (1, 2, 3):
        for f in ACTIVE:
            got = diag(case, "step", f, config, iteration)
            want = diag(reference_case, "step", f, config, iteration)
            scale = max(abs(v) for v in want)
            assert max(abs(a - b) for a, b in zip(got, want)) <= 1e-6 * scale, (iteration, f)


@pytest.mark.optional_prerequisite
def test_bounded_runs_cpu_cuda_bitwise(experiment, projected, bounded_lbfgs, cuda_denise_binary):
    e = experiment; config = e["config"]
    side, name, value = projected["limit"]
    for label, records, parameters, workflow, (reference_case, reference), iterations in (
            ("bounds_active_cuda", dict(PRECONDITIONED, OPT_BOUNDS=1), {name: value}, None,
             projected["bounded"], 1),
            ("bounds_lbfgs_cuda", BOUNDED_LBFGS, {"ITERMAX": 3, name: value}, dict(PRO=0.0),
             bounded_lbfgs, 3)):
        kwargs = dict(records=records, parameters=parameters)
        if workflow:
            kwargs["workflow"] = workflow
        case, result = e["active"](label, backend="cuda", binary=cuda_denise_binary, **kwargs)
        for iteration in range(1, iterations + 1):
            for kind, names in DIAGNOSTICS:
                for n in names:
                    assert diag(case, kind, n, config, iteration).tobytes() == \
                        diag(reference_case, kind, n, config, iteration).tobytes(), \
                        (label, iteration, kind, n)
        for f in PHYSICAL_FIELDS:
            assert result["model"][f].tobytes() == reference["model"][f].tobytes(), (label, f)
        assert result["misfit"] == reference["misfit"], label


# ------------------------------------------------- review M-2: joint_local
JOINT_BOUNDED = dict(PRECONDITIONED, OPT_STEP_SCALING=3, OPT_BOUNDS=1)


def first_trial_bound(case, config, result):
    """A bound between the base model and the first trial of a free run."""
    base, step, _, _ = arrays(case, config, result)
    alpha0 = result["lifecycle"]["trials"][0]["alpha"]
    for f in ACTIVE:
        trial = base[f] - alpha0 * step[f]
        if trial.min() < base[f].min():
            return ("lower", LIMIT_NAMES[f][0], float(f32(0.5 * (trial.min() + base[f].min()))))
        if trial.max() > base[f].max():
            return ("upper", LIMIT_NAMES[f][1], float(f32(0.5 * (trial.max() + base[f].max()))))
    pytest.fail("no class leaves the range of its base model in the first trial")


@pytest.fixture(scope="module")
def joint_bound(experiment):
    case, free = experiment["active"]("joint_free", records=JOINT_BOUNDED)
    return first_trial_bound(case, experiment["config"], free)


def check_joint_replay(case, config, result, rows):
    assert any(r["blocked"].sum() > 0 for r in rows[1:]), "no blocked cell after iteration 1"
    for row in rows:
        assert np.all(row["got"][row["blocked"] != 0] == 0.0)
    bound = limits(case)
    for f in ACTIVE:
        low, high = bound[f]
        assert min(result["model"][f]) >= low and max(result["model"][f]) <= high, f


def test_joint_local_fallback_keeps_the_stage_model_frozen(experiment, joint_bound):
    """OPT_STEP_SCALING = 3 with bounds, no L-BFGS, three iterations: every
    direction is the joint closed form with m_s = model at the stage start,
    bit for bit; m_s = current base (a refreshed scaling) would differ."""
    e = experiment; config = e["config"]
    side, name, value = joint_bound
    case, result = e["active"]("joint_bounds_sd", records=JOINT_BOUNDED,
                               parameters={"ITERMAX": 3, name: value}, workflow=dict(PRO=0.0))
    rows = replay(case, config, joint=True, lbfgs=False)
    check_joint_replay(case, config, result, rows)
    mask = np.array(masked(config))
    for k, row in enumerate(rows, start=1):
        assert np.array_equal(row["got"], row["want"]), k
    # the test separates frozen from refreshed m_s in iterations 2 and 3
    for k in (2, 3):
        base = [np.array(v, dtype=np.float64) for v in base_model(case, config, k)]
        raw = [np.array(diag(case, "grad", f, config, k), dtype=np.float64) for f in ACTIVE]
        tapered = [np.array(diag(case, "tapered", f, config, k), dtype=np.float64) for f in ACTIVE]
        p = np.array(diag(case, "precond", "all", config, k), dtype=np.float64)
        bound = limits(case)
        blocked = [lower | upper for lower, upper, _, _ in
                   (blocked_cells(b, g, *bound[f], mask) for b, g, f in zip(base, raw, ACTIVE))]
        field = [np.where(x, 0.0, f32_array(p * t)) for x, t in zip(blocked, tapered)]
        refreshed = joint_fallback(field, base, base, mask)
        got = [np.array(diag(case, "step", f, config, k), dtype=np.float64) for f in ACTIVE]
        assert any(not np.array_equal(a, b) for a, b in zip(got, refreshed)), k


def test_joint_local_lbfgs_with_bounds_matches_reference(experiment, joint_bound):
    """OPT_STEP_SCALING = 3, L-BFGS and bounds over three iterations: the
    L-BFGS variables x = m / m_s use the m_s of the stage start."""
    e = experiment; config = e["config"]
    side, name, value = joint_bound
    case, result = e["active"]("joint_bounds_lbfgs", records=dict(JOINT_BOUNDED, OPT_LBFGS=1,
                                                                    OPT_LBFGS_M=5),
                               parameters={"ITERMAX": 3, name: value}, workflow=dict(PRO=0.0))
    rows = replay(case, config, joint=True)
    check_joint_replay(case, config, result, rows)
    assert any(r["report"]["action"] == LBFGS for r in rows)
    for k, row in enumerate(rows, start=1):
        if row["report"]["action"] == LBFGS:
            for c in range(2):
                scale = np.abs(row["want"][c]).max()
                assert np.abs(row["got"][c] - row["want"][c]).max() <= 1e-6 * scale, (k, c)
        else:
            assert np.array_equal(row["got"], row["fallback"]), k
