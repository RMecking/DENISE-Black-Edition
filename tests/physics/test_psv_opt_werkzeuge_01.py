"""PSV-OPT-WERKZEUGE-01: optimizer tools of the exact visco-PSV FWI.

Contract: docs/psv_opt_werkzeuge_01.md.  Driver-level evidence on the P-2
experiment (tests/physics/test_psv_p2_search_direction.py); references are
recomputed here from the files the driver writes and from the formulas of
the document, sharing no code with the implementation.

  W1  depth weight below the top of the solid (records 141-145)
  W2  receiver-line term of the illumination preconditioner (record 138 = 2)
  W3  parabolic line search with enlargement (record 199)
  W4  per-class step scaling (OPT_STEP_SCALING = 4)
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from tests.physics.test_psv_p2_search_direction import (  # noqa: F401  (fixtures)
    ACTIVE, EPS, FW, PRECONDITIONED, QUASI_NEWTON, SOURCE_CELLS, cells, diag, experiment,
    f32, grid, lbfgs_log, make_case, masked, operators, outputs, run_active,
    scaled_reference, taper_reference,
)
from tests.physics.test_visco_psv_distributed_gradient import _read_floats
from tests.physics.test_visco_psv_physical_gradient_oracle import PHYSICAL_FIELDS
from tests.test_psv_p2_lbfgs import LBFGS, Reference
from tests.utilities.psv_p3_records import KNOWN
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

# Records 137-199 in parser order; 138-145 and 199 with their names, the
# rest with the program defaults (KNOWN) or placeholders (value 0).
HIGH = {n: KNOWN[n] for n in KNOWN if 137 <= n <= 174}
HIGH[199] = ("OPT_LS_PARABOLA", 0)


def high_records(**updates) -> str:
    names = {name for name, _ in HIGH.values()}
    assert set(updates) <= names, set(updates) - names
    lines = []
    for number in range(137, 200):
        if number in HIGH:
            name, value = HIGH[number]
            lines.append(f"# record {number}\n{name} ={updates.get(name, value)}\n")
        else:
            lines.append(f"# record {number} (other package, placeholder)\nRESERVED_{number} =0\n")
    return "".join(lines)


def prepare_case(e, name, *, records, high=None, **kwargs) -> Path:
    # records 120-136 must be written so that the lines from 137 on count right
    case = make_case(e, name, records=dict(records or {}), **kwargs)
    path = case / "denise.inp"
    path.write_text(path.read_text(encoding="ascii") + high_records(**(high or {})),
                    encoding="ascii")
    return case


def active(e, name, *, records, high=None, layout=(1, 1), **kwargs):
    case = prepare_case(e, name, records=records, high=high, layout=layout, **kwargs)
    stdout = run_active(case, e, layout=layout)
    return case, dict(outputs(case, e["config"]), stdout=stdout)


def run_raw(e, name, *, records, high=None, backend="cpu", **kwargs):
    case = prepare_case(e, name, records=records, high=high, **kwargs)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", backend)
        env.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
        env.setenv("DENISE_PSV_EXACT_SEGMENTS", "4")
        env.delenv("DENISE_PSV_EXACT_DISTRIBUTED_GRADIENT_ONLY", raising=False)
        run = run_denise(repository_root=e["repository_root"], case_directory=case,
                         denise_binary=e["denise_binary"], mpiexec=e["mpiexec"], ranks=1,
                         configuration={"gate": "PSV-OPT-WERKZEUGE-01", "case": name},
                         timeout_seconds=600.0)
    return run, run.stdout_path.read_text(errors="replace") + \
        run.stderr_path.read_text(errors="replace")


def ulp32(x: float) -> float:
    return float(np.spacing(np.float32(abs(x))))


def topo_reference(z, length, floor, exponent, clip):
    """docs/psv_opt_werkzeuge_01.md W1 (the SH taper T and gain G)."""
    if z >= length:
        taper = 1.0
    else:
        s = math.sin(math.pi * z / (2.0 * length))
        taper = floor + (1.0 - floor) * s * s
    taper = f32(taper)
    if exponent == 0.0:
        return taper
    gain = 1.0 if z <= length else f32((min(z, clip) / length) ** exponent)
    return f32(taper * gain)


def depth_below_top(config, j):
    """Without free surface and fluid the first updated row is FW + 1."""
    return config.dh_m * max(0, j - (FW + 1))


W1_GAIN = dict(SWS_TAPER_GRAD_TOPO=1, TOPOTAPER_LENGTH=50.0, RECTAPER_FLOOR=0.1,
               TOPOTAPER_EXP=2.0, TOPOTAPER_CLIP=200.0)
W1_ZONE = dict(SWS_TAPER_GRAD_TOPO=1, TOPOTAPER_LENGTH=50.0, RECTAPER_FLOOR=0.1)
PROJECTED = dict(PRECONDITIONED, OPT_STEP_SCALING=3, OPT_BOUNDS=1)
COMBINED_HIGH = dict(W1_GAIN, OPT_PRECOND_REC_TERM=2, OPT_LS_PARABOLA=1)


# ---- "aus" -------------------------------------------------------------------

@pytest.mark.parametrize("label,records", [
    ("plain", dict()),
    ("projected_lbfgs", dict(PROJECTED, OPT_LBFGS=1)),
])
def test_records_at_zero_are_bitwise_identical(experiment, label, records):
    """All new switches off: outputs equal those of the deck without the
    records 137-199, byte for byte (lifecycle report, misfit, model, raw
    gradient, every diagnostic field)."""
    e = experiment; config = e["config"]
    settings = dict(parameters=dict(ITERMAX=2), workflow=dict(PRO=0.0))
    without = e["active"](f"off_without_{label}", records=dict(records), **settings)
    with_records = active(e, f"off_with_{label}", records=dict(records), **settings)
    (case_a, a), (case_b, b) = without, with_records
    assert a["lifecycle_bytes"] == b["lifecycle_bytes"]
    assert a["misfit"] == b["misfit"]
    for f in PHYSICAL_FIELDS:
        assert a["model"][f].tobytes() == b["model"][f].tobytes(), f
        assert a["raw"][f].tobytes() == b["raw"][f].tobytes(), f
    files_a = sorted(p.name for p in (case_a / "jacobian").glob("*_p2_*"))
    assert files_a == sorted(p.name for p in (case_b / "jacobian").glob("*_p2_*"))
    for name in files_a:
        assert (case_a / "jacobian" / name).read_bytes() == \
            (case_b / "jacobian" / name).read_bytes(), name
    for key in ("w3_parabola", "w4_class_ratio", "w4_lbfgs_kappa"):
        assert key not in b["lifecycle"]
    assert "Exact PSV depth weight" not in b["stdout"]


@pytest.mark.optional_prerequisite   # needs a base-commit binary (frozen external input)
def test_records_at_zero_match_the_base_binary(experiment):
    """"aus" against the build of the base commit (a3d1a36b) on the active
    P-2 path (taper, preconditioner, L-BFGS, bounds, local scaling).  Local
    evidence: DENISE_OPT_BASE_BINARY names the base binary; skipped otherwise."""
    base = os.environ.get("DENISE_OPT_BASE_BINARY")
    if not base:
        pytest.skip("DENISE_OPT_BASE_BINARY is not set")
    e = experiment
    settings = dict(records=dict(PROJECTED, OPT_LBFGS=1), parameters=dict(ITERMAX=3),
                    workflow=dict(PRO=0.0))
    new_case, new = e["active"]("base_identity_new", **settings)
    old_case, old = e["active"]("base_identity_old", binary=Path(base), **settings)
    assert new["lifecycle_bytes"] == old["lifecycle_bytes"]
    assert new["misfit"] == old["misfit"]
    for f in PHYSICAL_FIELDS:
        assert new["model"][f].tobytes() == old["model"][f].tobytes(), f
        assert new["raw"][f].tobytes() == old["raw"][f].tobytes(), f
    for path in sorted((old_case / "jacobian").glob("*_p2_*")):
        assert (new_case / "jacobian" / path.name).read_bytes() == path.read_bytes(), path.name

    def normalized(stdout, name):
        return [line.replace(name, "<case>") for line in stdout.splitlines()
                if "Total real time of program" not in line]
    assert normalized(new["stdout"], "base_identity_new") == \
        normalized(old["stdout"], "base_identity_old")


# ---- W1 ----------------------------------------------------------------------

@pytest.mark.parametrize("label,setting", [("gain", W1_GAIN), ("zone", W1_ZONE)])
def test_depth_weight_field_and_direction_match_closed_form(experiment, operators,
                                                            label, setting):
    """W = T(z) G(z) on the updated cells, z below the first updated row of
    the column; the direction is the P-2 direction of (float)(W * (float)(P q)).
    Precondition, raw gradient and gradient file are unchanged."""
    e = experiment; config = e["config"]; mask = masked(config)
    case, result = active(e, f"w1_{label}", records=PRECONDITIONED, high=setting)
    pre_case, _ = operators["preconditioned"]; _, off = e["off"]
    weight = diag(case, "topo", "all", config)
    for w, (i, j), m in zip(weight, cells(config), mask):
        if not m:
            continue
        expected = topo_reference(depth_below_top(config, j), setting["TOPOTAPER_LENGTH"],
                                  f32(setting["RECTAPER_FLOOR"]),
                                  setting.get("TOPOTAPER_EXP", 0.0),
                                  setting.get("TOPOTAPER_CLIP", 0.0))
        assert abs(w - expected) <= ulp32(expected), (i, j, w, expected)
    top = [w for w, (i, j), m in zip(weight, cells(config), mask) if m and j == FW + 1]
    assert top and all(w == f32(setting["RECTAPER_FLOOR"]) for w in top)   # damped, not 0
    precond = diag(case, "precond", "all", config)
    assert precond.tobytes() == diag(pre_case, "precond", "all", config).tobytes()
    gp = 0.0
    for f in ACTIVE:
        tapered = diag(case, "tapered", f, config)
        base = _read_floats(case / "model" / f"current.{f}", config.cell_count)
        q = [f32(float(w) * f32(float(p) * float(g)))
             for w, p, g in zip(weight, precond, tapered)]
        step = diag(case, "step", f, config)
        assert list(step) == scaled_reference(q, base, mask), f
        assert diag(case, "grad", f, config).tobytes() == off["raw"][f].tobytes(), f
        gp += math.fsum(float(g) * float(s) for g, s in zip(result["raw"][f], step))
    for f in PHYSICAL_FIELDS:
        assert result["raw"][f].tobytes() == off["raw"][f].tobytes(), f
    lifecycle = result["lifecycle"]
    assert gp > 0.0 and lifecycle["p2_gp"] == pytest.approx(gp, rel=1e-12, abs=0)
    assert lifecycle["accepted_objective"] < lifecycle["base_objective"]
    assert "Exact PSV depth weight: SWS_TAPER_GRAD_TOPO 1" in result["stdout"]


def test_depth_weight_enters_the_lbfgs_metric(experiment):
    """With L-BFGS the initial metric is gamma * P * W (contract W1); the
    driver direction matches the independent recursive-BFGS reference."""
    e = experiment; config = e["config"]
    case, result = active(e, "w1_lbfgs", records=QUASI_NEWTON, high=W1_GAIN,
                          parameters=dict(ITERMAX=3), workflow=dict(PRO=0.0))
    log = lbfgs_log(result["stdout"])
    assert [row["action"] for row in log] == ["sd_empty", "lbfgs", "lbfgs"]
    mask_list = masked(config); mask = grid([float(m) for m in mask_list], config)
    reference = Reference(5, mask)
    weight = diag(case, "topo", "all", config)
    for k in (1, 2, 3):
        base = [_read_floats(case / "model" / (f"current.{f}" if k == 1 else
                                               f"unused_stage_1_it_{k - 1}.{f}"),
                             config.cell_count) for f in ACTIVE]
        raw = [diag(case, "grad", f, config, k) for f in ACTIVE]
        field = [diag(case, "tapered", f, config, k) for f in ACTIVE]
        p = diag(case, "precond", "all", config, k)
        metric = [f32(float(a) * float(w)) for a, w in zip(p, weight)]
        fallback = [scaled_reference([f32(float(w) * f32(float(a) * float(g)))
                                      for w, a, g in zip(weight, p, values)], b, mask_list)
                    for values, b in zip(field, base)]
        model_max = [max(abs(b) for b, m in zip(values, mask_list) if m) for values in base]
        arrays = [np.stack([grid(v, config) for v in group])
                  for group in (base, field, raw, fallback)]
        if k == 1:
            reference.begin(arrays[0])
        want, report = reference.step(arrays[0], arrays[1], arrays[2], grid(metric, config),
                                      model_max, arrays[3])
        got = np.stack([grid(diag(case, "step", f, config, k), config) for f in ACTIVE])
        if report["action"] != LBFGS:
            assert np.array_equal(got, arrays[3]), k
            continue
        for c in range(2):
            scale = np.abs(want[c]).max()
            assert np.abs(got[c] - want[c]).max() <= 1e-6 * scale, (k, c)
        assert log[k - 1]["gamma"] == pytest.approx(report["gamma"], rel=2e-6, abs=0)


# ---- W2 ----------------------------------------------------------------------

def test_receiver_line_term_matches_closed_form(experiment):
    """P = 1 / (sqrt(E) R + eps W_max) with R the receiver-line term
    asinh((x_max - I)/J) - asinh((x_min - I)/J) (SH-PRECOND-01 mode 2) and
    W_max over the updated cells outside the source-taper zone (P-2 3.3)."""
    e = experiment; config = e["config"]; mask = masked(config)
    case, result = active(e, "w2_line", records=PRECONDITIONED,
                          high=dict(OPT_PRECOND_REC_TERM=2))
    _, off = e["off"]
    energy = diag(case, "energy", "all", config)
    precond = diag(case, "precond", "all", config)
    columns = [round(x / config.dh_m) for x, _ in config.receivers_m]
    x_min, x_max = min(columns), max(columns)
    assert x_min < x_max
    term = [f32(math.asinh((x_max - i) / j) - math.asinh((x_min - i) / j))
            for i, j in cells(config)]
    assert all(r > 0.0 for r in term)
    weight = [math.sqrt(en) * r for en, r in zip(energy, term)]
    tapers = [taper_reference(config, source) for source in SOURCE_CELLS]
    zone = [t0 < 1.0 or t1 < 1.0 for t0, t1 in zip(*tapers)]
    w_max = max(w for w, m, z in zip(weight, mask, zone) if m and not z)
    eps = f32(EPS)
    for got, w, m in zip(precond, weight, mask):
        if not m:
            assert got == 0.0
        else:
            assert got == pytest.approx(1.0 / (w + eps * w_max), rel=2e-6)
    assert f"OPT_PRECOND_REC_TERM 2 (line) receivers {len(config.receivers_m)}" in result["stdout"]
    for f in PHYSICAL_FIELDS:
        assert result["raw"][f].tobytes() == off["raw"][f].tobytes(), f
    assert result["lifecycle"]["accepted_objective"] < result["lifecycle"]["base_objective"]


def test_record_138_value_1_is_the_receiver_sum(experiment, operators):
    """Value 1 has the SH meaning (receiver-sum term), which is the PSV term of
    value 0: the run is byte-identical to the preconditioned P-2 run."""
    e = experiment; config = e["config"]
    case, result = active(e, "w2_sum", records=PRECONDITIONED, high=dict(OPT_PRECOND_REC_TERM=1))
    pre_case, pre = operators["preconditioned"]
    assert diag(case, "precond", "all", config).tobytes() == \
        diag(pre_case, "precond", "all", config).tobytes()
    assert result["lifecycle_bytes"] == pre["lifecycle_bytes"]
    for f in PHYSICAL_FIELDS:
        assert result["model"][f].tobytes() == pre["model"][f].tobytes(), f


# ---- W4 ----------------------------------------------------------------------

def test_per_class_scaling_matches_closed_form(experiment):
    """OPT_STEP_SCALING = 4: u_c = M m_s^2 (P q_c) as for 3, divided by its own
    ratio max|u_c| / modelmax_c, so that each class reaches 1."""
    e = experiment; config = e["config"]; mask = masked(config)
    case, result = active(e, "w4_sd", records=dict(PRECONDITIONED, OPT_STEP_SCALING=4))
    _, off = e["off"]
    precond = diag(case, "precond", "all", config)
    lifecycle = result["lifecycle"]
    for k, f in enumerate(ACTIVE):
        tapered = diag(case, "tapered", f, config)
        base = _read_floats(case / "model" / f"current.{f}", config.cell_count)
        model_max = max(abs(float(b)) for b, m in zip(base, mask) if m)
        u = [float(b) * float(b) * f32(float(p) * float(g)) if m else 0.0
             for b, p, g, m in zip(base, precond, tapered, mask)]
        ratio = max(abs(x) / model_max for x in u)
        assert lifecycle["w4_class_ratio"][f] == pytest.approx(ratio, rel=1e-12)
        step = diag(case, "step", f, config)
        assert list(step) == [f32(f32(x) / ratio) for x in u], f
        assert max(abs(float(s)) for s in step) / model_max == pytest.approx(1.0, rel=1e-6)
    for f in PHYSICAL_FIELDS:
        assert result["raw"][f].tobytes() == off["raw"][f].tobytes(), f
    assert lifecycle["p2_gp"] > 0.0
    assert lifecycle["accepted_objective"] < lifecycle["base_objective"]


def test_per_class_scaling_of_the_lbfgs_direction(experiment):
    """W4 with L-BFGS: the quasi-Newton direction of the reference (local
    scaling x = m / m_s) with kappa_c per class, max|step_c| / modelmax_c = 1."""
    e = experiment; config = e["config"]
    case, result = active(e, "w4_lbfgs", records=dict(QUASI_NEWTON, OPT_STEP_SCALING=4),
                          parameters=dict(ITERMAX=3), workflow=dict(PRO=0.0))
    log = lbfgs_log(result["stdout"])
    kappas = [line.split() for line in result["stdout"].splitlines()
              if line.startswith("Exact PSV L-BFGS per-class scaling:")]
    assert [row["action"] for row in log] == ["sd_empty", "lbfgs", "lbfgs"]
    assert len(kappas) == 2
    mask_list = masked(config); mask = grid([float(m) for m in mask_list], config)
    reference = Reference(5, mask)
    for k in (1, 2, 3):
        base = [_read_floats(case / "model" / (f"current.{f}" if k == 1 else
                                               f"unused_stage_1_it_{k - 1}.{f}"),
                             config.cell_count) for f in ACTIVE]
        raw = [diag(case, "grad", f, config, k) for f in ACTIVE]
        field = [diag(case, "tapered", f, config, k) for f in ACTIVE]
        p = diag(case, "precond", "all", config, k)
        got = np.stack([grid(diag(case, "step", f, config, k), config) for f in ACTIVE])
        model_max = [max(abs(b) for b, m in zip(values, mask_list) if m) for values in base]
        arrays = [np.stack([grid(v, config) for v in group]) for group in (base, field, raw)]
        if k == 1:
            reference.begin(arrays[0], local=True)
        want, report = reference.step(arrays[0], arrays[1], arrays[2], grid(p, config),
                                      model_max, got)
        for c in range(2):
            assert np.abs(got[c]).max() / model_max[c] == pytest.approx(1.0, rel=1e-6), (k, c)
        if k == 1:
            continue
        assert report["action"] == LBFGS
        kappa_c = (float(kappas[k - 2][-3]), float(kappas[k - 2][-1]))
        for c in range(2):
            expected = want[c] * (kappa_c[c] / report["kappa"])
            scale = np.abs(expected).max()
            assert np.abs(got[c] - expected).max() <= 2e-6 * scale, (k, c)
    assert result["lifecycle"]["w4_lbfgs_kappa"]["vp"] > 0.0


# ---- W3 ----------------------------------------------------------------------

def parabola_vertex(points):
    (x0, f0), (x1, f1), (x2, f2) = points
    curvature = ((f2 - f1) / (x2 - x1) - (f1 - f0) / (x1 - x0)) / (x2 - x0)
    if not curvature > 0.0:
        return None
    num = (x1 - x0) ** 2 * (f1 - f2) - (x1 - x2) ** 2 * (f1 - f0)
    den = (x1 - x0) * (f1 - f2) - (x1 - x2) * (f1 - f0)
    v = f32(x1 - 0.5 * num / den)   # binary32, as the trial steps
    tol = 1e-6 * abs(x1)
    if not (x0 < v < x2) or min(abs(v - x0), abs(v - x1), abs(v - x2)) <= tol:
        return None
    return v


def replay_w3(j0, factor, trials):
    """Independent replay of the W3 rules on the recorded trials: returns the
    expected alpha of every trial after the first and the selected index."""
    phase, best, expected = "backtrack", None, []
    for n, trial in enumerate(trials):
        alpha, ev = trial["alpha"], trial["forward_executed"]
        obj, acc = trial["objective"], trial["accepted"]
        if acc and (best is None or obj < trials[best]["objective"]):
            best = n
        nxt = None
        if phase == "backtrack":
            if not acc:
                nxt = alpha / factor
            elif n == 0:
                phase, nxt = "enlarge", alpha * factor
            elif trials[n - 1]["forward_executed"]:
                nxt = parabola_vertex([(0.0, j0), (alpha, obj),
                                       (trials[n - 1]["alpha"], trials[n - 1]["objective"])])
                phase = "parabola" if nxt is not None else "done"
            else:
                phase = "done"
        elif phase == "enlarge":
            if acc and best == n:
                nxt = alpha * factor
            elif ev and best is not None:
                b = best
                first = (0.0, j0) if b == 0 else (trials[b - 1]["alpha"], trials[b - 1]["objective"])
                nxt = parabola_vertex([first, (trials[b]["alpha"], trials[b]["objective"]),
                                       (alpha, obj)])
                phase = "parabola" if nxt is not None else "done"
            else:
                phase = "done"
        else:
            phase = "done"
        expected.append(nxt)
    return expected, best


def test_parabolic_line_search_follows_its_rules(experiment):
    e = experiment; config = e["config"]; mask = masked(config)
    case, result = active(e, "w3", records=PROJECTED, high=dict(OPT_LS_PARABOLA=1),
                          parameters=dict(STEPMAX=6))
    lifecycle = result["lifecycle"]
    trials = lifecycle["trials"]
    j0 = lifecycle["base_objective"]
    expected, best = replay_w3(j0, 2.0, trials)
    for n in range(1, len(trials)):
        assert expected[n - 1] is not None, n
        assert trials[n]["alpha"] == pytest.approx(expected[n - 1], rel=1e-15), n
    assert len(trials) >= 2                      # the first accepted trial does not end it
    assert best is not None
    assert lifecycle["w3_parabola"]["selected_trial"] == best + 1
    assert lifecycle["accepted_alpha"] == trials[best]["alpha"]
    assert lifecycle["accepted_objective"] == trials[best]["objective"]
    assert lifecycle["accepted_objective"] == min(t["objective"] for t in trials if t["accepted"])
    assert lifecycle["accepted_objective"] < j0
    # the persisted model is the projected trial at the selected alpha
    text = (case / "denise.inp").read_text(encoding="ascii")
    limits = {}
    for line in text.splitlines():
        key = line.split("=")[0].strip()
        if key in ("VPLOWERLIM", "VPUPPERLIM", "VSLOWERLIM", "VSUPPERLIM"):
            limits[key] = f32(float(line.split("=")[1]))
    alpha = lifecycle["accepted_alpha"]
    for f, (low, high) in (("vp", ("VPLOWERLIM", "VPUPPERLIM")), ("vs", ("VSLOWERLIM", "VSUPPERLIM"))):
        base = np.array(_read_floats(case / "model" / f"current.{f}", config.cell_count),
                        dtype=np.float64)
        step = np.array(diag(case, "step", f, config), dtype=np.float64)
        want = np.clip(base - alpha * step, limits[low], limits[high]).astype(np.float32)
        assert result["model"][f].tobytes() == want.tobytes(), f
    assert "Exact PSV parabolic line search:" in result["stdout"]


VP_LIMIT = 3040.0    # just above the start model (3030.5): the trials clamp differently


def test_budget_before_the_vertex_trial_is_reported(experiment):
    """Review findings 1 and 2: if STEPMAX ends the search before the vertex
    trial, no vertex trial is reported, and the P-2c diagnostics describe the
    selected trial, not the last one."""
    e = experiment
    records = dict(PROJECTED, OPT_ALPHA_ADAPT=1, OPT_ALPHA_ADAPT_FACTOR=2.0)
    _, full = active(e, "w3_budget_full", records=records, high=dict(OPT_LS_PARABOLA=1),
                     parameters=dict(STEPMAX=8, VPUPPERLIM=VP_LIMIT))
    vertex = full["lifecycle"]["w3_parabola"]["vertex_trial"]
    assert vertex >= 3                           # else the case tests nothing
    assert vertex == len(full["lifecycle"]["trials"])
    _, cut = active(e, "w3_budget_cut", records=records, high=dict(OPT_LS_PARABOLA=1),
                    parameters=dict(STEPMAX=vertex - 2, VPUPPERLIM=VP_LIMIT))
    differs = False
    for life in (full["lifecycle"], cut["lifecycle"]):
        projected = life["p2b_projected_line_search"]["trials"]
        selected = life["w3_parabola"]["selected_trial"]
        assert life["p2c"]["clamped_values"] == projected[selected - 1]["clamped_values"]
        differs |= projected[selected - 1]["clamped_values"] != projected[-1]["clamped_values"]
    assert differs                               # else finding 1 is not covered
    life = cut["lifecycle"]
    assert life["trials"] == full["lifecycle"]["trials"][:vertex - 1]
    assert life["w3_parabola"]["trials"] == vertex - 1
    assert life["w3_parabola"]["vertex_trial"] == 0
    assert "vertex trial 0" in cut["stdout"]


def test_parabolic_line_search_is_off_by_default_bitwise(experiment):
    """Record 199 = 0 on the projected path: the P-2b line search byte for byte."""
    e = experiment
    (_, a), (_, b) = (e["active"]("w3_off_without", records=PROJECTED),
                      active(e, "w3_off_with", records=PROJECTED))
    assert a["lifecycle_bytes"] == b["lifecycle_bytes"]
    for f in PHYSICAL_FIELDS:
        assert a["model"][f].tobytes() == b["model"][f].tobytes(), f


# ---- all tools, domain decomposition ------------------------------------------

@pytest.fixture(scope="module")
def combined(experiment):
    return active(experiment, "combined_1_1", records=dict(PROJECTED, OPT_STEP_SCALING=4),
                  high=COMBINED_HIGH, parameters=dict(STEPMAX=6))


@pytest.mark.parametrize("layout", [(2, 1), (1, 2), (2, 2)])
def test_combined_tools_are_bitwise_mpi_invariant(experiment, combined, layout):
    """W1 + W2 + W3 + W4 (steepest descent): 1x1 and the decompositions write
    the same weight, preconditioner, direction, trial steps and decisions and
    model, bit for bit.  The objective values themselves are not bitwise
    across decompositions in y on the base either (order of the residual sum;
    observed relative difference ~1e-15), so they are compared to 1e-12."""
    e = experiment; config = e["config"]
    case, result = active(e, f"combined_{layout[0]}_{layout[1]}", layout=layout,
                          records=dict(PROJECTED, OPT_STEP_SCALING=4), high=COMBINED_HIGH,
                          parameters=dict(STEPMAX=6))
    reference_case, reference = combined
    for kind, names in (("topo", ("all",)), ("precond", ("all",)), ("energy", ("all",)),
                        ("tapered", ACTIVE), ("step", ACTIVE), ("grad", ACTIVE)):
        for name in names:
            assert diag(case, kind, name, config).tobytes() == \
                diag(reference_case, kind, name, config).tobytes(), (kind, name)
    got, want = result["lifecycle"]["trials"], reference["lifecycle"]["trials"]
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert {k: v for k, v in a.items() if k != "objective"} == \
            {k: v for k, v in b.items() if k != "objective"}
        assert a["objective"] == pytest.approx(b["objective"], rel=1e-12)
    assert result["lifecycle"]["w3_parabola"] == reference["lifecycle"]["w3_parabola"]
    assert result["lifecycle"]["accepted_alpha"] == reference["lifecycle"]["accepted_alpha"]
    for f in PHYSICAL_FIELDS:
        assert result["model"][f].tobytes() == reference["model"][f].tobytes(), f


def test_combined_tools_keep_the_raw_gradient(experiment, combined):
    e = experiment
    _, result = combined; _, off = e["off"]
    for f in PHYSICAL_FIELDS:
        assert result["raw"][f].tobytes() == off["raw"][f].tobytes(), f
    lifecycle = result["lifecycle"]
    assert lifecycle["accepted_objective"] < lifecycle["base_objective"]
    assert set(lifecycle) >= {"w3_parabola", "w4_class_ratio"}


# ---- rejections ---------------------------------------------------------------

REJECTIONS = [
    ("rec_term_3", dict(records=PRECONDITIONED, high=dict(OPT_PRECOND_REC_TERM=3)),
     "OPT_PRECOND_REC_TERM (record 138) must be 0 or 1"),
    ("rec_term_without_precond", dict(records=dict(OPT_STEP_SCALING=2),
                                      high=dict(OPT_PRECOND_REC_TERM=2)),
     "OPT_PRECOND_REC_TERM (record 138) != 0 requires OPT_PRECOND = 2"),
    ("topo_2", dict(records=PRECONDITIONED, high=dict(W1_ZONE, SWS_TAPER_GRAD_TOPO=2)),
     "SWS_TAPER_GRAD_TOPO (record 142) must be 0 or 1"),
    ("topo_unscaled", dict(records=dict(), high=W1_ZONE),
     "SWS_TAPER_GRAD_TOPO = 1 requires OPT_STEP_SCALING = 2, 3 or 4"),
    ("topo_length", dict(records=PRECONDITIONED, high=dict(W1_ZONE, TOPOTAPER_LENGTH=5.0)),
     "TOPOTAPER_LENGTH (record 143) must be finite and >= DH"),
    ("topo_floor_zero", dict(records=PRECONDITIONED, high=dict(W1_ZONE, RECTAPER_FLOOR=0.0)),
     "RECTAPER_FLOOR (record 141) must be finite, > 0 and < 1"),
    ("topo_floor_one", dict(records=PRECONDITIONED, high=dict(W1_ZONE, RECTAPER_FLOOR=1.0)),
     "RECTAPER_FLOOR (record 141) must be finite, > 0 and < 1"),
    ("topo_exp", dict(records=PRECONDITIONED, high=dict(W1_ZONE, TOPOTAPER_EXP=-1.0)),
     "TOPOTAPER_EXP (record 144) must be finite and >= 0"),
    ("topo_clip", dict(records=PRECONDITIONED, high=dict(W1_GAIN, TOPOTAPER_CLIP=20.0)),
     "TOPOTAPER_CLIP (record 145) must be finite and >= TOPOTAPER_LENGTH"),
    ("topo_clip_unused", dict(records=PRECONDITIONED, high=dict(W1_ZONE, TOPOTAPER_CLIP=200.0)),
     "TOPOTAPER_CLIP (record 145) must be 0 when TOPOTAPER_EXP = 0"),
    ("parabola_2", dict(records=PROJECTED, high=dict(OPT_LS_PARABOLA=2)),
     "OPT_LS_PARABOLA (record 199) must be 0 or 1"),
    ("parabola_unbounded", dict(records=PRECONDITIONED, high=dict(OPT_LS_PARABOLA=1)),
     "OPT_LS_PARABOLA = 1 requires OPT_BOUNDS = 1"),
    ("receiver_taper", dict(records=PRECONDITIONED, high=dict(SWS_TAPER_GRAD_RECEIVERS=1)),
     "records 139-140 (SWS_TAPER_GRAD_RECEIVERS, RECTAPER_RADIUS) must be 0"),
]


@pytest.mark.parametrize("name,settings,message", REJECTIONS, ids=[r[0] for r in REJECTIONS])
def test_inadmissible_settings_are_rejected(experiment, name, settings, message):
    run, text = run_raw(experiment, f"reject_{name}", **settings)
    assert run.returncode != 0, result_summary(run)
    assert message in text, result_summary(run)
    assert "TDFWI ITERATION" not in text


@pytest.mark.parametrize("name,records,high", [
    ("w1", "PRECONDITIONED", W1_ZONE),
    ("w2", "PRECONDITIONED", dict(OPT_PRECOND_REC_TERM=2)),
    ("w3", "PROJECTED", dict(OPT_LS_PARABOLA=1)),
    ("w4", "SCALED", {}),
])
def test_tools_are_rejected_on_the_cuda_backend(experiment, name, records, high):
    """The check runs before any backend is opened, so no GPU is needed."""
    table = dict(PRECONDITIONED=PRECONDITIONED, PROJECTED=PROJECTED,
                 SCALED=dict(OPT_STEP_SCALING=4))
    run, text = run_raw(experiment, f"reject_cuda_{name}", records=table[records], high=high,
                        backend="cuda")
    assert run.returncode != 0, result_summary(run)
    assert "are not qualified on the CUDA backend" in text, result_summary(run)
    assert "TDFWI ITERATION" not in text


# ---- W1 with the fluid/solid contact (record 184) ------------------------------

def test_depth_weight_starts_at_the_seafloor(tmp_path, repository_root, denise_binary, mpiexec,
                                             monkeypatch):
    """With record 184 the top of the solid is the first row below the water
    (SEAFLOOR): W = f there, the depth counts from it, the water stays fixed,
    and all tools together run on the contact deck (B3 situation)."""
    from tests.physics.test_psv_p5_fluid_gradient import (
        CASES, FIELDS, SEAFLOOR, VP_VS_ONLY, _forward, _reference_model, _target_model,
        _write)
    cfg = CASES["fd4"]
    model = _reference_model(cfg)
    observed = tmp_path / "observed"
    _write(observed, cfg, _target_model(model, cfg), mode=0)
    _forward(observed, cfg, repository_root, denise_binary, mpiexec)
    run = tmp_path / "fwi"
    setting = dict(W1_GAIN, TOPOTAPER_LENGTH=30.0, TOPOTAPER_CLIP=120.0)
    _write(run, cfg, model, mode=1, observed=observed, workflow=VP_VS_ONLY,
           positional={"ITERMAX": "2", "INV_MODELFILE": "model/inv",
                       "VPLOWERLIM": "1600.0", "VSLOWERLIM": "500.0", "STEPMAX": "6"},
           optional=dict(setting, OPT_STEP_SCALING=4, OPT_BOUNDS=1, OPT_DIAG_OUT=1))
    path = run / "denise.inp"
    path.write_text(path.read_text(encoding="ascii") + "".join(
        f"# record {n} (other package, placeholder)\nRESERVED_{n} =0\n" for n in range(185, 199))
        + "# record 199\nOPT_LS_PARABOLA =1\n", encoding="ascii")
    for key in ("DENISE_PSV_EXACT_VISCO_GRADIENT", "DENISE_PSV_EXACT_DOT_TEST"):
        monkeypatch.delenv(key, raising=False)
    result = run_denise(repository_root=repository_root, case_directory=run,
                        denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                        configuration={"package": "PSV-OPT-WERKZEUGE-01", "fluid": True},
                        timeout_seconds=300.0)
    assert result.returncode == 0, result_summary(result)
    weight = _read_floats(run / "jacobian" / "gradient_p2_stage_1_it_1.topo.all",
                          cfg.nx * cfg.ny)
    for k, w in enumerate(weight):
        i, j = k // cfg.ny + 1, k % cfg.ny + 1
        if not (FW < i <= cfg.nx - FW and SEAFLOOR <= j <= cfg.ny - FW):
            continue                                   # CPML or water: not updated
        expected = topo_reference(cfg.dh * (j - SEAFLOOR), 30.0, f32(0.1), 2.0, 120.0)
        assert abs(w - expected) <= ulp32(expected), (i, j, w, expected)
        if j == SEAFLOOR:
            assert w == f32(0.1)
    changed_solid = 0
    for name in FIELDS:
        values = _read_floats(run / "model" / f"inv_stage_1_it_2.{name}", cfg.nx * cfg.ny)
        for k, (new, old) in enumerate(zip(values, model[name])):
            if k % cfg.ny + 1 < SEAFLOOR:
                assert new == f32(old), f"{name}: water cell {k} changed"
            elif new != f32(old):
                changed_solid += 1
    assert changed_solid > 0
    stdout = result.stdout_path.read_text()
    assert "Exact PSV depth weight: SWS_TAPER_GRAD_TOPO 1" in stdout
    assert "Exact PSV parabolic line search:" in stdout
