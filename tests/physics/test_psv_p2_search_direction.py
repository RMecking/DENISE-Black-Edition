"""PSV-P-2: search direction of the exact visco-PSV FWI.

Contract: docs/psv_p2_search_direction.md.  References are recomputed here in
double precision from the files the driver writes; they share no code with
the implementation.
"""
from __future__ import annotations
import json
import math
import os
import re
import struct
from pathlib import Path
import numpy as np
import pytest
from tests.physics.test_visco_psv_physical_gradient_oracle import (
    EPSILONS, GREEN_RELATIVE_ERROR_MAX, PHYSICAL_FIELDS, ViscoPSVOracleConfig,
    _directions, _perturb, _reference_model, _target_model,
)
from tests.physics.test_m8e2c5_cuda_active_fwi import (
    _set_parameters, _set_workflow, cuda_denise_binary,
)
from tests.physics.test_visco_psv_distributed_gradient import _read_floats
from tests.physics.test_psv_multishot_frequency import prepare, run
from tests.test_psv_p2_lbfgs import Reference, LBFGS, STORED
from tests.utilities.runner import run_denise, result_summary

pytestmark = pytest.mark.integration
ACTIVE = ("vp", "vs")
FW = 8
# Records 120..136 in parser order (135 is SH_EXACT_SEGMENTS of SH-K-5,
# 136 OPT_BOUNDS of P-2b).  The source taper uses the legacy records 74-77.
OPTIONAL_RECORDS = (
    ("MIGRATION_SOURCE_PREFIX", "unused_a"), ("MIGRATION_DATA_PREFIX", "unused_b"),
    ("MIGRATION_IMAGE_PREFIX", "unused_c"),
    ("OPT_STEP_SCALING", 0), ("OPT_WEIGHT_PRIMARY", 1.0), ("OPT_WEIGHT_RHO", 1.0),
    ("OPT_WEIGHT_Q", 1.0), ("OPT_DIAG_OUT", 0), ("OPT_PRECOND", 0),
    ("OPT_PRECOND_EPS", 0.005), ("OPT_ALPHA_ADAPT", 0),
    ("OPT_ALPHA_ADAPT_FACTOR", 2.0), ("OPT_LBFGS", 0), ("OPT_LBFGS_M", 5),
    ("STF_LENGTH", -1.0), ("SH_EXACT_SEGMENTS", 0), ("OPT_BOUNDS", 0),
)
# legacy records of the source taper (D5): set through _set_parameters
TAPER_KEYS = ("SWS_TAPER_CIRCULAR_PER_SHOT", "SRTSHAPE", "SRTRADIUS", "FILTSIZE")


def f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def add_optional_records(directory: Path, **updates) -> None:
    names = [name for name, _ in OPTIONAL_RECORDS]
    assert set(updates) <= set(names)
    text = "".join(f"# positional parameter {number}\n{name} ={updates.get(name, value)}\n"
                   for number, (name, value) in enumerate(OPTIONAL_RECORDS, start=120))
    path = directory / "denise.inp"
    path.write_text(path.read_text(encoding="ascii") + text, encoding="ascii")


def set_workflow_rows(directory: Path, **updates) -> None:
    """Apply the updates to every workflow stage."""
    path = directory / "workflow.inp"
    lines = path.read_text(encoding="ascii").splitlines()
    names = lines[0].split()
    for row in range(1, len(lines)):
        values = lines[row].split()
        for name, value in updates.items():
            values[names.index(name)] = str(value)
        lines[row] = " ".join(values)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def make_case(e, name, *, records=None, workflow=None, parameters=None,
              layout=(1, 1), fixed_rho_q=True, shots=(0, 1), model=None,
              stages=(18.0,)):
    case = e["root"] / name
    prepare(case, e["config"], model or e["model"], observed=e["truth"],
            layout=layout, shots=shots, stages=stages)
    if fixed_rho_q:
        set_workflow_rows(case, INV_RHO_ITER=5, INV_QS_ITER=5)
    if workflow:
        set_workflow_rows(case, **workflow)
    if records is not None:
        taper = {k: v for k, v in records.items() if k in TAPER_KEYS}
        records = {k: v for k, v in records.items() if k not in TAPER_KEYS}
        parameters = dict(parameters or {}, **taper)
    if parameters:
        _set_parameters(case, **parameters)
    if records is not None:
        add_optional_records(case, **records)
    return case


def outputs(case: Path, config) -> dict:
    lifecycle_path = case / "jacobian" / "gradient.active_fwi.json"
    lifecycle = json.loads(lifecycle_path.read_text())
    prefix = case / lifecycle["persisted_prefix"]
    return {
        "lifecycle": lifecycle, "lifecycle_bytes": lifecycle_path.read_bytes(),
        "misfit": (case / "misfit.log").read_bytes(),
        "model": {f: _read_floats(Path(f"{prefix}.{f}"), config.cell_count)
                  for f in PHYSICAL_FIELDS},
        "raw": {f: _read_floats(case / "jacobian" / f"gradient.raw.{f}", config.cell_count)
                for f in PHYSICAL_FIELDS},
    }


def diag(case: Path, kind: str, field: str, config, iteration: int = 1, stage: int = 1):
    return _read_floats(case / "jacobian" /
                        f"gradient_p2_stage_{stage}_it_{iteration}.{kind}.{field}",
                        config.cell_count)


def run_active(case: Path, e, *, backend="cpu", binary=None, layout=(1, 1),
               extra_env=None) -> str:
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", backend)
        env.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
        env.setenv("DENISE_PSV_EXACT_SEGMENTS", "4")
        for key, value in (extra_env or {}).items():
            env.setenv(key, value)
        env.setenv("DENISE_CUDA_PSV_EXACT_FWI_REPORT_FILE", str(case / "cuda.json"))
        env.delenv("DENISE_PSV_EXACT_DISTRIBUTED_GRADIENT_ONLY", raising=False)
        result = run_denise(repository_root=e["repository_root"], case_directory=case,
                            denise_binary=binary or e["denise_binary"], mpiexec=e["mpiexec"],
                            ranks=layout[0] * layout[1],
                            configuration={"gate": "PSV-P-2", "backend": backend},
                            timeout_seconds=240.0)
    assert result.returncode == 0, result_summary(result)
    return result.stdout_path.read_text()


def masked(config) -> list[bool]:
    """File order: x outer, y inner (1-based global indices)."""
    return [FW < i <= config.nx - FW and FW < j <= config.ny - FW
            for i in range(1, config.nx + 1) for j in range(1, config.ny + 1)]


@pytest.fixture(scope="module")
def experiment(tmp_path_factory, repository_root, denise_binary, mpiexec):
    root = tmp_path_factory.mktemp("psv_p2")
    config = ViscoPSVOracleConfig(); model = _reference_model(config)
    truth = root / "truth"
    prepare(truth, config, _target_model(model, config), mode=0, filtered=False)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", "cpu")
        r = run_denise(repository_root=repository_root, case_directory=truth,
                       denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                       configuration={"role": "truth", "gate": "PSV-P-2"}, timeout_seconds=120)
    assert r.returncode == 0, result_summary(r)
    e = dict(root=root, config=config, model=model, truth=truth,
             repository_root=repository_root, denise_binary=denise_binary, mpiexec=mpiexec)

    def active(name, *, backend="cpu", binary=None, layout=(1, 1), extra_env=None, **kwargs):
        case = make_case(e, name, layout=layout, **kwargs)
        stdout = run_active(case, e, backend=backend, binary=binary, layout=layout,
                            extra_env=extra_env)
        return case, dict(outputs(case, config), stdout=stdout)
    e["active"] = active
    e["off"] = active("off", fixed_rho_q=True)
    e["scaled"] = active("scaled", records=dict(OPT_STEP_SCALING=2, OPT_DIAG_OUT=1))
    return e


def test_defaults_are_bitwise_identical_without_and_with_records(experiment):
    """F1 (record part): inactive records change nothing, whatever their values."""
    e = experiment
    _, reference = e["off"]
    _, explicit = e["active"]("defaults", records=dict(
        OPT_PRECOND_EPS=0.5, OPT_LBFGS_M=7, SRTRADIUS=50.0, SRTSHAPE=3, FILTSIZE=0))
    assert explicit["lifecycle_bytes"] == reference["lifecycle_bytes"]
    assert explicit["misfit"] == reference["misfit"]
    for f in PHYSICAL_FIELDS:
        assert explicit["model"][f].tobytes() == reference["model"][f].tobytes(), f
        assert explicit["raw"][f].tobytes() == reference["raw"][f].tobytes(), f
    assert not any(key.startswith("p2_") for key in reference["lifecycle"])
    assert not list((e["off"][0] / "jacobian").glob("*_p2_*"))


def test_masked_maximum_scaling_matches_closed_form(experiment):
    """Contract 3.2 and 3.5 against an independent double reference."""
    e = experiment; config = e["config"]
    case, result = e["scaled"]; _, off = e["off"]
    mask = masked(config); lifecycle = result["lifecycle"]
    alpha = lifecycle["accepted_alpha"]; gp = 0.0
    for f in PHYSICAL_FIELDS:
        # The raw gradient is untouched by the direction operators.
        assert result["raw"][f].tobytes() == off["raw"][f].tobytes(), f
    for f in ACTIVE:
        gradient = diag(case, "grad", f, config); step = diag(case, "step", f, config)
        base = _read_floats(case / "model" / f"current.{f}", config.cell_count)
        assert gradient.tobytes() == result["raw"][f].tobytes(), f
        field_max = max(abs(g) for g, m in zip(gradient, mask) if m)
        model_max = max(abs(b) for b, m in zip(base, mask) if m)
        assert lifecycle["p2_masked_field_maxima"][f] == field_max
        assert lifecycle["p2_masked_model_maxima"][f] == model_max
        expected = [f32(g * model_max / field_max) if m else 0.0
                    for g, m in zip(gradient, mask)]
        assert list(step) == expected, f
        assert all(s == 0.0 for s, m in zip(step, mask) if not m)
        assert max(abs(s) for s in step) == pytest.approx(model_max, rel=1e-6)
        gp += math.fsum(g * s for g, s in zip(gradient, step))
        # Trial m - alpha*p in double, stored as binary32.
        assert list(result["model"][f]) == [f32(b - alpha * s) for b, s in zip(base, step)], f
    for f in ("rho", "qp", "qs"):
        base = _read_floats(case / "model" / f"current.{f}", config.cell_count)
        assert result["model"][f].tobytes() == base.tobytes(), f
    assert gp > 0.0
    assert lifecycle["p2_gp"] == pytest.approx(gp, rel=1e-12, abs=0)
    assert lifecycle["accepted_objective"] < lifecycle["base_objective"]
    assert lifecycle["base_objective"] == off["lifecycle"]["base_objective"]
    assert isinstance(lifecycle["p2_first_trial_accepted"], bool)
    # The masked direction differs from the base direction (CPML cells moved before).
    assert result["model"]["vs"].tobytes() != off["model"]["vs"].tobytes()


def test_diagnostics_are_absent_without_request(experiment):
    e = experiment
    case, result = e["active"]("scaled_quiet", records=dict(OPT_STEP_SCALING=2))
    assert not list((case / "jacobian").glob("*_p2_*"))
    for f in PHYSICAL_FIELDS:
        assert result["model"][f].tobytes() == e["scaled"][1]["model"][f].tobytes(), f


@pytest.mark.parametrize("layout", [(2, 1), (1, 2), (2, 2)])
def test_masked_direction_is_bitwise_mpi_invariant(experiment, layout):
    e = experiment; config = e["config"]
    case, result = e["active"](f"scaled_{layout[0]}_{layout[1]}", layout=layout,
                               records=dict(OPT_STEP_SCALING=2, OPT_DIAG_OUT=1))
    reference_case, reference = e["scaled"]
    for f in ACTIVE:
        assert diag(case, "step", f, config).tobytes() == \
            diag(reference_case, "step", f, config).tobytes(), f
    for f in PHYSICAL_FIELDS:
        assert result["model"][f].tobytes() == reference["model"][f].tobytes(), f


@pytest.mark.optional_prerequisite
def test_masked_direction_cpu_cuda_bitwise(experiment, cuda_denise_binary):
    e = experiment; config = e["config"]
    case, result = e["active"]("scaled_cuda", backend="cuda", binary=cuda_denise_binary,
                               records=dict(OPT_STEP_SCALING=2, OPT_DIAG_OUT=1))
    cpu_case, _ = e["scaled"]
    # Reference on the CPU with the same CUDA-built host code path is the
    # production claim of P-1: equal bytes for gradient, direction and model.
    cpu = e["scaled"][1]
    for f in ACTIVE:
        assert diag(case, "grad", f, config).tobytes() == diag(cpu_case, "grad", f, config).tobytes(), f
        assert diag(case, "step", f, config).tobytes() == diag(cpu_case, "step", f, config).tobytes(), f
    for f in PHYSICAL_FIELDS:
        assert result["model"][f].tobytes() == cpu["model"][f].tobytes(), f


RADIUS = 60.0
EPS = 0.05
SOURCE_CELLS = ((18, 17), (24, 22))
TAPER = dict(SWS_TAPER_CIRCULAR_PER_SHOT=1, SRTSHAPE=3, SRTRADIUS=RADIUS, FILTSIZE=0)
TAPERED = dict(OPT_STEP_SCALING=2, OPT_DIAG_OUT=1, **TAPER)
PRECONDITIONED = dict(TAPERED, OPT_PRECOND=2, OPT_PRECOND_EPS=EPS)
DIAGNOSTICS = (("tapered", ACTIVE), ("step", ACTIVE), ("energy", ("all",)),
               ("precond", ("all",)))


def cells(config):
    return [(i, j) for i in range(1, config.nx + 1) for j in range(1, config.ny + 1)]


def taper_reference(config, source):
    values = []
    for i, j in cells(config):
        r = config.dh_m * math.sqrt((i - source[0]) ** 2 + (j - source[1]) ** 2)
        values.append(0.0 if r == 0.0 else 1.0 if r >= RADIUS
                      else math.sin(3.141592653589793 * r / (2.0 * RADIUS)) ** 2)
    return values


def scaled_reference(field, base, mask):
    field_max = max(abs(q) for q, m in zip(field, mask) if m)
    model_max = max(abs(b) for b, m in zip(base, mask) if m)
    return [f32(q * model_max / field_max) if m else 0.0 for q, m in zip(field, mask)]


@pytest.fixture(scope="module")
def operators(experiment):
    e = experiment
    singles = []
    for shot in (0, 1):
        case = make_case(e, f"single_{shot}", shots=(shot,))
        singles.append(run(case, e["repository_root"], e["denise_binary"], e["mpiexec"]))
    return dict(singles=singles,
                tapered=e["active"]("tapered", records=TAPERED),
                preconditioned=e["active"]("preconditioned", records=PRECONDITIONED))


def test_source_taper_is_a_separate_per_shot_sum(experiment, operators):
    """Contract 3.1: G = sum_s (float)(T_s g_s); the raw sum is untouched."""
    e = experiment; config = e["config"]; mask = masked(config)
    case, result = operators["tapered"]; _, off = e["off"]
    tapers = [taper_reference(config, source) for source in SOURCE_CELLS]
    assert all(0.0 <= value <= 1.0 for taper in tapers for value in taper)
    gp = 0.0
    for f in PHYSICAL_FIELDS:
        assert result["raw"][f].tobytes() == off["raw"][f].tobytes(), f
    for f in ACTIVE:
        shots = [single["gradients"][f] for single in operators["singles"]]
        assert [f32(a + b) for a, b in zip(*shots)] == list(result["raw"][f])
        tapered = diag(case, "tapered", f, config)
        expected = [f32(f32(t0 * g0) + f32(t1 * g1))
                    for t0, t1, g0, g1 in zip(*tapers, *shots)]
        scale = max(abs(value) for value in expected)
        assert max(abs(a - b) for a, b in zip(tapered, expected)) <= 3e-7 * scale, f
        outside = [t0 == 1.0 and t1 == 1.0 for t0, t1 in zip(*tapers)]
        assert any(outside) and not all(outside)
        assert all(a == b for a, b, o in zip(tapered, result["raw"][f], outside) if o)
        for (si, sj), other in zip(SOURCE_CELLS, (1, 0)):
            index = (si - 1) * config.ny + (sj - 1)
            # at a source cell only the other shot contributes
            assert tapered[index] == pytest.approx(
                f32(tapers[other][index] * shots[other][index]), rel=1e-6, abs=1e-30)
        base = _read_floats(case / "model" / f"current.{f}", config.cell_count)
        step = diag(case, "step", f, config)
        assert list(step) == scaled_reference(tapered, base, mask), f
        gp += math.fsum(g * s for g, s in zip(result["raw"][f], step))
    lifecycle = result["lifecycle"]
    assert gp > 0.0 and lifecycle["p2_gp"] == pytest.approx(gp, rel=1e-12, abs=0)
    assert lifecycle["accepted_objective"] < lifecycle["base_objective"]
    assert lifecycle["base_objective"] == off["lifecycle"]["base_objective"]


def test_illumination_preconditioner_matches_closed_form(experiment, operators):
    """Contract 3.3 recomputed from the written energy and the geometry."""
    e = experiment; config = e["config"]; mask = masked(config)
    case, result = operators["preconditioned"]; _, off = e["off"]
    energy = diag(case, "energy", "all", config)
    precond = diag(case, "precond", "all", config)
    receivers = [(round(x / config.dh_m), round(y / config.dh_m))
                 for x, y in config.receivers_m]
    tapers = [taper_reference(config, source) for source in SOURCE_CELLS]
    zone = [t0 < 1.0 or t1 < 1.0 for t0, t1 in zip(*tapers)]
    assert all(value >= 0.0 for value in energy) and max(energy) > 0.0
    weight = [math.sqrt(en) * sum(1.0 / math.sqrt((i - ri) ** 2 + (j - rj) ** 2 + 1.0)
                                  for ri, rj in receivers)
              for en, (i, j) in zip(energy, cells(config))]
    w_max = max(w for w, m, z in zip(weight, mask, zone) if m and not z)
    eps = f32(EPS)
    for got, w, m in zip(precond, weight, mask):
        if not m:
            assert got == 0.0
        else:
            assert got == pytest.approx(1.0 / (w + eps * w_max), rel=2e-6)
            assert 0.0 < got <= (1.0 + 1e-6) / (eps * w_max)
    # Better illuminated cells are damped: the source cells are below the mean.
    mean = math.fsum(p for p, m in zip(precond, mask) if m) / sum(mask)
    for si, sj in SOURCE_CELLS:
        assert precond[(si - 1) * config.ny + (sj - 1)] < mean
    for f in PHYSICAL_FIELDS:
        assert result["raw"][f].tobytes() == off["raw"][f].tobytes(), f
    gp = 0.0
    for f in ACTIVE:
        tapered = diag(case, "tapered", f, config)
        assert tapered.tobytes() == diag(operators["tapered"][0], "tapered", f, config).tobytes()
        base = _read_floats(case / "model" / f"current.{f}", config.cell_count)
        q = [f32(p * g) for p, g in zip(precond, tapered)]
        step = diag(case, "step", f, config)
        assert list(step) == scaled_reference(q, base, mask), f
        gp += math.fsum(g * s for g, s in zip(result["raw"][f], step))
    lifecycle = result["lifecycle"]
    assert gp > 0.0 and lifecycle["p2_gp"] == pytest.approx(gp, rel=1e-12, abs=0)
    assert lifecycle["accepted_objective"] < lifecycle["base_objective"]


def test_joint_local_direction_matches_closed_form(experiment, operators):
    """P-2b.1, OPT_STEP_SCALING = 3: u_c = M m_s^2 (P q_c) with m_s the model at
    the stage start, one common factor so that max_c max|u_c| / modelmax_c = 1.
    The raw gradient is unchanged."""
    e = experiment; config = e["config"]; mask = masked(config)
    case, result = e["active"]("joint_local", records=dict(PRECONDITIONED, OPT_STEP_SCALING=3))
    _, off = e["off"]
    precond = diag(case, "precond", "all", config)
    assert precond.tobytes() == diag(operators["preconditioned"][0], "precond", "all",
                                     config).tobytes()
    u, ratio = {}, 0.0
    for f in ACTIVE:
        tapered = diag(case, "tapered", f, config)
        base = _read_floats(case / "model" / f"current.{f}", config.cell_count)
        model_max = max(abs(float(b)) for b, m in zip(base, mask) if m)
        u[f] = [float(b) * float(b) * f32(float(p) * float(g)) if m else 0.0
                for b, p, g, m in zip(base, precond, tapered, mask)]
        ratio = max(ratio, max(abs(x) / model_max for x in u[f]))
    gp = 0.0
    for f in ACTIVE:
        step = diag(case, "step", f, config)
        assert list(step) == [f32(f32(x) / ratio) for x in u[f]], f
        gp += math.fsum(float(g) * float(s) for g, s in zip(result["raw"][f], step))
    for f in PHYSICAL_FIELDS:
        assert result["raw"][f].tobytes() == off["raw"][f].tobytes(), f
    lifecycle = result["lifecycle"]
    assert gp > 0.0 and lifecycle["p2_gp"] == pytest.approx(gp, rel=1e-12, abs=0)
    assert lifecycle["accepted_objective"] < lifecycle["base_objective"]


def test_energy_holds_the_gradient_forward_only(experiment, operators):
    """E holds exactly one forward pass per shot (3.3).

    (a) Iteration 2 equals a restart from the iteration-1 model: E is reset
    per gradient and the trial forwards of iteration 1 do not enter it.
    (b) Checkpoint replay (four segments) gives the same E bits as full
    storage, which has no replay: replay does not enter E.
    """
    e = experiment; config = e["config"]
    full, _ = e["active"]("energy_full_storage", records=PRECONDITIONED,
                          extra_env={"DENISE_PSV_EXACT_FULL_STORAGE_REFERENCE": "1"})
    replayed = operators["preconditioned"][0]

    def replay_steps(case):
        report = json.loads((case / "jacobian" / "gradient.segmented_gradient.json").read_text())
        return report["replayed_forward_steps"]
    assert replay_steps(replayed) > 0 and replay_steps(full) == 0
    for name in ("energy", "precond"):
        assert diag(full, name, "all", config).tobytes() == \
            diag(replayed, name, "all", config).tobytes(), name
    two, result = e["active"]("energy_two_iterations", records=PRECONDITIONED,
                              parameters=dict(ITERMAX=2), workflow=dict(PRO=0.0))
    first = {f: list(_read_floats(two / "model" / f"unused_stage_1_it_1.{f}", config.cell_count))
             for f in PHYSICAL_FIELDS}
    restart, _ = e["active"]("energy_restart", records=PRECONDITIONED, model=first)
    for kind, names in DIAGNOSTICS:
        for name in names:
            assert diag(two, kind, name, config, 2).tobytes() == \
                diag(restart, kind, name, config).tobytes(), (kind, name)
    assert diag(two, "energy", "all", config, 2).tobytes() != \
        diag(two, "energy", "all", config).tobytes()


@pytest.mark.parametrize("layout", [(2, 1), (1, 2), (2, 2)])
def test_operators_are_bitwise_mpi_invariant(experiment, operators, layout):
    e = experiment; config = e["config"]
    case, result = e["active"](f"preconditioned_{layout[0]}_{layout[1]}", layout=layout,
                               records=PRECONDITIONED)
    reference_case, reference = operators["preconditioned"]
    for kind, names in DIAGNOSTICS:
        for name in names:
            assert diag(case, kind, name, config).tobytes() == \
                diag(reference_case, kind, name, config).tobytes(), (kind, name)
    for f in PHYSICAL_FIELDS:
        assert result["model"][f].tobytes() == reference["model"][f].tobytes(), f


@pytest.mark.optional_prerequisite
def test_operators_cpu_cuda_bitwise(experiment, operators, cuda_denise_binary):
    e = experiment; config = e["config"]
    case, result = e["active"]("preconditioned_cuda", backend="cuda",
                               binary=cuda_denise_binary, records=PRECONDITIONED)
    reference_case, reference = operators["preconditioned"]
    for kind, names in DIAGNOSTICS:
        for name in names:
            assert diag(case, kind, name, config).tobytes() == \
                diag(reference_case, kind, name, config).tobytes(), (kind, name)
    for f in PHYSICAL_FIELDS:
        assert result["model"][f].tobytes() == reference["model"][f].tobytes(), f


QUASI_NEWTON = dict(PRECONDITIONED, OPT_LBFGS=1, OPT_LBFGS_M=5)
LBFGS_LINE = re.compile(
    r"Exact PSV L-BFGS: stage (\d+) iteration (\d+) action (\S+) pair (\S+) pairs (\d+) "
    r"curvature (\S+) gamma (\S+) descent (\S+) raw (\S+) kappa (\S+) sigma (\S+) (\S+)")


def lbfgs_log(stdout: str) -> list[dict]:
    rows = []
    for match in LBFGS_LINE.finditer(stdout):
        values = match.groups()
        rows.append(dict(stage=int(values[0]), iteration=int(values[1]), action=values[2],
                         pair=values[3], pairs=int(values[4]),
                         **{name: float(value) for name, value in zip(
                             ("curvature", "gamma", "descent", "raw", "kappa"), values[5:10])},
                         sigma=(float(values[10]), float(values[11]))))
    return rows


def grid(values, config):
    """File order (x outer) to an array [j][i]."""
    return np.array(values, dtype=np.float64).reshape(config.nx, config.ny).T


def base_model(case: Path, config, iteration: int):
    if iteration == 1:
        return [_read_floats(case / "model" / f"current.{f}", config.cell_count) for f in ACTIVE]
    return [_read_floats(case / "model" / f"unused_stage_1_it_{iteration - 1}.{f}",
                         config.cell_count) for f in ACTIVE]


def lbfgs_reference(case: Path, config, iterations: int, *, tapered=True, precond=True):
    """Replay the driver run through the independent recursive-BFGS reference."""
    mask_list = masked(config); mask = grid([float(m) for m in mask_list], config)
    reference = Reference(5, mask); rows = []
    for k in range(1, iterations + 1):
        base = base_model(case, config, k)
        raw = [diag(case, "grad", f, config, k) for f in ACTIVE]
        field = [diag(case, "tapered", f, config, k) for f in ACTIVE] if tapered else raw
        p = diag(case, "precond", "all", config, k) if precond else None
        fallback = [scaled_reference([f32(a * b) for a, b in zip(p, g)] if precond else g,
                                     b, mask_list) for g, b in zip(field, base)]
        model_max = [max(abs(b) for b, m in zip(values, mask_list) if m) for values in base]
        arrays = [np.stack([grid(v, config) for v in group]) for group in (base, field, raw, fallback)]
        if k == 1:
            reference.begin(arrays[0])
        want, report = reference.step(arrays[0], arrays[1], arrays[2],
                                      grid(p, config) if precond else None, model_max, arrays[3])
        got = np.stack([grid(diag(case, "step", f, config, k), config) for f in ACTIVE])
        rows.append(dict(want=want, got=got, report=report, fallback=arrays[3]))
    return rows


@pytest.fixture(scope="module")
def quasi_newton(experiment):
    return experiment["active"]("lbfgs", records=QUASI_NEWTON, parameters=dict(ITERMAX=3),
                                workflow=dict(PRO=0.0))


def test_lbfgs_driver_matches_reference(experiment, operators, quasi_newton):
    """Contract 3.4 at driver level, replayed from the written files."""
    e = experiment; config = e["config"]
    case, result = quasi_newton
    log = lbfgs_log(result["stdout"])
    assert [(row["iteration"], row["action"], row["pair"], row["pairs"]) for row in log] == [
        (1, "sd_empty", "none", 0), (2, "lbfgs", "stored", 1), (3, "lbfgs", "stored", 2)]
    # iteration 1 is the preconditioned fallback direction, bit for bit
    for f in ACTIVE:
        assert diag(case, "step", f, config).tobytes() == \
            diag(operators["preconditioned"][0], "step", f, config).tobytes()
    rows = lbfgs_reference(case, config, 3)
    for row, printed in zip(rows, log):
        report = row["report"]
        if report["action"] != LBFGS:
            assert np.array_equal(row["got"], row["fallback"])
            continue
        assert report["pair"] == STORED
        for c in range(2):
            scale = np.abs(row["want"][c]).max()
            assert np.abs(row["got"][c] - row["want"][c]).max() <= 1e-6 * scale
        for name in ("curvature", "gamma", "descent", "kappa"):
            assert printed[name] == pytest.approx(report[name], rel=2e-6, abs=0), name
        assert printed["raw"] == pytest.approx(report["raw_descent"], rel=2e-6, abs=0)
        assert printed["raw"] > 0.0
        # the quasi-Newton direction differs from the fallback direction
        assert not np.array_equal(row["got"], row["fallback"])
    history = [(float(v[4]), float(v[7])) for v in
               (line.split() for line in (case / "misfit.log").read_text().splitlines())]
    assert len(history) == 3 and all(accepted < base for base, accepted in history)
    lifecycle = result["lifecycle"]
    assert lifecycle["p2_lbfgs"]["action"] == LBFGS and lifecycle["p2_gp"] > 0.0
    for f in PHYSICAL_FIELDS:
        assert result["raw"][f].tobytes() != b""
    for f in ("rho", "qp", "qs"):
        start = _read_floats(case / "model" / f"current.{f}", config.cell_count)
        assert result["model"][f].tobytes() == start.tobytes(), f


def test_lbfgs_without_taper_and_preconditioner(experiment):
    e = experiment; config = e["config"]
    case, result = e["active"]("lbfgs_plain", parameters=dict(ITERMAX=2), workflow=dict(PRO=0.0),
                               records=dict(OPT_STEP_SCALING=2, OPT_DIAG_OUT=1, OPT_LBFGS=1))
    log = lbfgs_log(result["stdout"])
    assert [(row["action"], row["pairs"]) for row in log] == [("sd_empty", 0), ("lbfgs", 1)]
    rows = lbfgs_reference(case, config, 2, tapered=False, precond=False)
    for c in range(2):
        scale = np.abs(rows[1]["want"][c]).max()
        assert np.abs(rows[1]["got"][c] - rows[1]["want"][c]).max() <= 1e-6 * scale


@pytest.mark.parametrize("layout", [(2, 1), (1, 2)])
def test_lbfgs_driver_mpi_within_tolerance(experiment, quasi_newton, layout):
    e = experiment; config = e["config"]
    case, result = e["active"](f"lbfgs_{layout[0]}_{layout[1]}", layout=layout,
                               records=QUASI_NEWTON, parameters=dict(ITERMAX=3),
                               workflow=dict(PRO=0.0))
    reference_case, reference = quasi_newton
    assert [(row["action"], row["pair"], row["pairs"]) for row in lbfgs_log(result["stdout"])] == \
        [(row["action"], row["pair"], row["pairs"]) for row in lbfgs_log(reference["stdout"])]
    for iteration in (1, 2, 3):
        for f in ACTIVE:
            got = diag(case, "step", f, config, iteration)
            want = diag(reference_case, "step", f, config, iteration)
            scale = max(abs(value) for value in want)
            assert max(abs(a - b) for a, b in zip(got, want)) <= 1e-6 * scale, (iteration, f)


@pytest.mark.optional_prerequisite
def test_lbfgs_driver_cpu_cuda_bitwise(experiment, quasi_newton, cuda_denise_binary):
    e = experiment; config = e["config"]
    case, result = e["active"]("lbfgs_cuda", backend="cuda", binary=cuda_denise_binary,
                               records=QUASI_NEWTON, parameters=dict(ITERMAX=3),
                               workflow=dict(PRO=0.0))
    reference_case, reference = quasi_newton
    for iteration in (1, 2, 3):
        for kind, names in DIAGNOSTICS:
            for name in names:
                assert diag(case, kind, name, config, iteration).tobytes() == \
                    diag(reference_case, kind, name, config, iteration).tobytes(), (iteration, kind, name)
    for f in PHYSICAL_FIELDS:
        assert result["model"][f].tobytes() == reference["model"][f].tobytes(), f
    assert result["misfit"] == reference["misfit"]


def test_stage_restart_is_bitwise_identical(experiment):
    """No L-BFGS state crosses a stage boundary (contract 3.4, F6)."""
    e = experiment; config = e["config"]
    settings = dict(records=QUASI_NEWTON, parameters=dict(ITERMAX=2), workflow=dict(PRO=0.0))
    two, result = e["active"]("lbfgs_two_stages", stages=(12.0, 18.0), **settings)
    log = lbfgs_log(result["stdout"])
    assert [(row["stage"], row["iteration"], row["action"]) for row in log] == [
        (1, 1, "sd_empty"), (1, 2, "lbfgs"), (2, 1, "sd_empty"), (2, 2, "lbfgs")]
    middle = {f: list(_read_floats(two / "model" / f"unused_stage_1_it_2.{f}", config.cell_count))
              for f in PHYSICAL_FIELDS}
    restart, restarted = e["active"]("lbfgs_restart", stages=(18.0,), model=middle, **settings)
    for iteration in (1, 2):
        for kind, names in DIAGNOSTICS:
            for name in names:
                assert diag(two, kind, name, config, iteration, stage=2).tobytes() == \
                    diag(restart, kind, name, config, iteration).tobytes(), (iteration, kind, name)
        for f in PHYSICAL_FIELDS:
            assert (two / "model" / f"unused_stage_2_it_{iteration}.{f}").read_bytes() == \
                (restart / "model" / f"unused_stage_1_it_{iteration}.{f}").read_bytes(), f
    second = [row for row in log if row["stage"] == 2]
    for a, b in zip(second, lbfgs_log(restarted["stdout"])):
        assert {k: v for k, v in a.items() if k != "stage"} == \
            {k: v for k, v in b.items() if k != "stage"}


@pytest.mark.optional_prerequisite   # needs base-commit binaries (frozen external input)
@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_defaults_match_the_base_binary(experiment, request, backend):
    """F1: with every switch off the outputs equal those of the base build.

    Local evidence: needs binaries of the base commit, named by
    DENISE_P2_BASE_BINARY / DENISE_P2_BASE_CUDA_BINARY; skipped otherwise.
    """
    e = experiment
    variable = "DENISE_P2_BASE_BINARY" if backend == "cpu" else "DENISE_P2_BASE_CUDA_BINARY"
    base_binary = os.environ.get(variable)
    if not base_binary:
        pytest.skip(f"{variable} is not set")
    binary = e["denise_binary"] if backend == "cpu" else request.getfixturevalue("cuda_denise_binary")
    _, new = e["active"](f"identity_new_{backend}", backend=backend, binary=binary,
                         fixed_rho_q=False)
    _, old = e["active"](f"identity_base_{backend}", backend=backend, binary=Path(base_binary),
                         fixed_rho_q=False)
    assert new["lifecycle_bytes"] == old["lifecycle_bytes"]
    assert new["misfit"] == old["misfit"]
    for f in PHYSICAL_FIELDS:
        assert new["model"][f].tobytes() == old["model"][f].tobytes(), f
        assert new["raw"][f].tobytes() == old["raw"][f].tobytes(), f
    assert "Exact PSV L-BFGS" not in new["stdout"]
    accepted = [line for line in new["stdout"].splitlines() if "accepted alpha" in line]
    assert accepted and accepted == [line for line in old["stdout"].splitlines()
                                     if "accepted alpha" in line]

    # Whole stdout (review N1: the silent pre-check of all stages prints
    # nothing): equal up to the case directory name and the wall-clock line.
    def normalized(stdout, case_name):
        return [line.replace(case_name, "<case>") for line in stdout.splitlines()
                if "Total real time of program" not in line]
    assert normalized(new["stdout"], f"identity_new_{backend}") == \
        normalized(old["stdout"], f"identity_base_{backend}")


# F2 test-method correction in two steps (Owner decisions 2026-11-25).
#  1. Frozen P-1 steps (.02, .01, .005): qs spread 2.38 % > 2 %, FAIL.
#  2. Option B, mean of the rows at .02 and .01 (commit 9931026): vs
#     (error 2.84 %, spread 3.37 %) and joint (2.02 %, 2.40 %) FAIL by
#     truncation; the qs rounding interpretation was confirmed.
#  3. Now: Richardson extrapolation for all six directions,
#     D4 = (4 D(.01) - D(.02)) / 3, compared with the analytic value at the
#     unchanged 2 % tolerance; this is the only criterion.  Reported only:
#     |D4 - D(.01)| / |D4| and D4 from the pair .04/.02.  The rule was fixed
#     after the single differences were visible (no blind test); safeguards
#     are the 5 % falsification per class and the independent review.  A
#     direction that misses 2 % is reported as not met; nothing is adjusted.
LOW_VS_CURVE = (0.08, 0.04, 0.02, 0.01, 0.005)
LOW_VS_ASSESSED = (0.02, 0.01)
LOW_VS_SECOND = (0.04, 0.02)
LOW_VS_HISTORY = [
    {"step": "frozen P-1 steps", "pair": [0.01, 0.005], "direction": "qs",
     "relative_error": 0.01206881815878987, "window_spread": 0.023769860491235455,
     "verdict": "FAIL"},
    {"step": "option B mean of .02/.01", "commit": "9931026",
     "failures": {"vs": [0.0284, 0.0337], "joint": [0.0202, 0.0240]},
     "verdict": "FAIL"},
]
# Rounding floor: J along the qs direction at delta = k * 1e-4, k = -3..3,
# quadratic least-squares fit; sigma_J = residual standard deviation.  The
# predicted standard deviation of one central difference is
# sigma_J / (sqrt(2) * eps).  Frozen consistency rule for the interpretation
# "rounding noise": the measured relative deviation d of the qs row at
# eps = .005 satisfies d <= 3 * p and p >= d / 10, p the predicted relative
# standard deviation at .005.  Otherwise the correction is not applicable.
NOISE_STEPS = tuple(k * 1.0e-4 for k in range(-3, 4))
FALSIFICATION_SCALE = 1.05


def test_raw_gradient_central_differences_at_low_vs(tmp_path_factory, repository_root,
                                                    denise_binary, mpiexec):
    """F2: the raw gradient at B3-S2-like material (Vs/Vp = 0.25).

    Directions and tolerance are those of the frozen P-1 test.  Step sizes
    follow the documented test-method correction above (not an original
    PASS).  The operators of this package never enter the raw gradient.
    """
    root = tmp_path_factory.mktemp("psv_p2_low_vs")
    config = ViscoPSVOracleConfig(vs_m_s=725.0)
    assert config.vs_m_s / config.vp_m_s == 0.25
    model = _reference_model(config)
    truth = root / "truth"
    prepare(truth, config, _target_model(model, config), mode=0, filtered=False)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", "cpu")
        r = run_denise(repository_root=repository_root, case_directory=truth,
                       denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                       configuration={"role": "truth", "gate": "PSV-P-2-low-vs"},
                       timeout_seconds=120)
    assert r.returncode == 0, result_summary(r)

    def calculate(name, candidate):
        case = root / name
        prepare(case, config, candidate, observed=truth)
        return run(case, repository_root, denise_binary, mpiexec)

    def richardson(rows, pair):
        coarse, fine = pair
        assert coarse == 2 * fine
        return (4.0 * rows[fine] - rows[coarse]) / 3.0

    def assess(analytic, rows):
        d4 = richardson(rows, LOW_VS_ASSESSED)
        error = abs(analytic - d4) / max(abs(analytic), abs(d4), 1e-30)
        consistency = abs(d4 - rows[LOW_VS_ASSESSED[1]]) / max(abs(d4), 1e-30)
        return d4, error, consistency

    base = calculate("base", model); measurements = {}
    directions = _directions(config)
    for name, direction in directions.items():
        analytic = math.fsum(g * m * w for field, weights in direction.items()
                             for g, m, w in zip(base["gradients"][field], model[field], weights))
        per_class = {field: math.fsum(g * m * w for g, m, w in zip(
            base["gradients"][field], model[field], weights))
            for field, weights in direction.items()}
        rows = {}
        for eps in LOW_VS_CURVE:
            plus = calculate(f"{name}_{eps}_plus", _perturb(model, direction, eps))
            minus = calculate(f"{name}_{eps}_minus", _perturb(model, direction, -eps))
            rows[eps] = (plus["objective"] - minus["objective"]) / (2 * eps)
        fd, error, spread = assess(analytic, rows)
        second = richardson(rows, LOW_VS_SECOND)
        falsification = {}
        for field, contribution in per_class.items():
            wrong = analytic + (FALSIFICATION_SCALE - 1.0) * contribution
            wrong_error = assess(wrong, rows)[1]
            share = abs(contribution) / max(abs(analytic), 1e-30)
            falsification[field] = dict(
                class_share=share, wrong_relative_error=wrong_error,
                detected=wrong_error > GREEN_RELATIVE_ERROR_MAX,
                testable=(FALSIFICATION_SCALE - 1.0) * share > 2 * GREEN_RELATIVE_ERROR_MAX)
        measurements[name] = dict(
            analytic=analytic, richardson=fd, relative_error=error,
            report_d4_minus_d001=spread, report_second_d4=second,
            report_second_d4_error=abs(analytic - second) / max(abs(analytic), abs(second), 1e-30),
            # reported only (review recommendation): h^2 convergence ratio
            # (D(2h) - A) / (D(h) - A), about 4 for O(h^2) towards A
            report_h2_ratio={f"{2 * h}/{h}": (rows[2 * h] - analytic) / (rows[h] - analytic)
                             if rows[h] != analytic else None
                             for h in LOW_VS_CURVE if 2 * h in rows},
            curve={str(eps): dict(derivative=value,
                                  relative_deviation=abs(value - analytic) / abs(analytic))
                   for eps, value in rows.items()},
            falsification=falsification)

    noise_direction = directions["qs"]
    objectives = [calculate(f"noise_{k}", _perturb(model, noise_direction, delta))["objective"]
                  for k, delta in enumerate(NOISE_STEPS)]
    design = np.array([[1.0, d, d * d] for d in NOISE_STEPS])
    values = np.array(objectives)
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    residual = values - design @ coefficients
    sigma_j = float(np.sqrt((residual @ residual) / (len(values) - 3)))

    def richardson_sd(pair, analytic):
        coarse, fine = pair
        fine_sd = sigma_j / (math.sqrt(2.0) * fine)
        coarse_sd = sigma_j / (math.sqrt(2.0) * coarse)
        return math.sqrt(16.0 * fine_sd ** 2 + coarse_sd ** 2) / 3.0 / abs(analytic)

    qs = measurements["qs"]
    floor = dict(
        steps=list(NOISE_STEPS), objectives=objectives, sigma_J=sigma_j,
        relative_sigma_J=sigma_j / abs(coefficients[0]),
        fitted_slope=float(coefficients[1]), analytic_qs=qs["analytic"],
        predicted_relative_sd={str(eps): sigma_j / (math.sqrt(2.0) * eps) / abs(m["analytic"])
                               for eps in LOW_VS_CURVE for m in (qs,)},
        predicted_relative_sd_all_directions={
            name: {str(eps): sigma_j / (math.sqrt(2.0) * eps) / abs(entry["analytic"])
                   for eps in LOW_VS_CURVE}
            for name, entry in measurements.items()},
        predicted_relative_sd_richardson={
            name: {"/".join(map(str, pair)): richardson_sd(pair, entry["analytic"])
                   for pair in (LOW_VS_ASSESSED, LOW_VS_SECOND)}
            for name, entry in measurements.items()},
        richardson_prediction_note="qs prediction 0.84 % fixed before evaluation (2.4x below 2 %)")
    measured = qs["curve"]["0.005"]["relative_deviation"]
    predicted = floor["predicted_relative_sd"]["0.005"]
    floor.update(measured_relative_deviation_qs_0_005=measured,
                 ratio_measured_over_predicted=measured / predicted,
                 rule="d <= 3 p and p >= d / 10",
                 consistent=measured <= 3.0 * predicted and predicted >= measured / 10.0)
    evidence = dict(history=LOW_VS_HISTORY, rule="D4=(4D(.01)-D(.02))/3 within 2 %",
                    assessed_steps=list(LOW_VS_ASSESSED),
                    tolerance=GREEN_RELATIVE_ERROR_MAX, measurements=measurements,
                    rounding_floor=floor,
                    note="test-method correction in two steps (option B, then Richardson); "
                         "rule fixed after the single differences were visible; not an original PASS")
    (root / "low_vs_fd.json").write_text(json.dumps(evidence, indent=2))
    target = os.environ.get("DENISE_P2_EVIDENCE_DIR")
    if target:
        Path(target).mkdir(parents=True, exist_ok=True)
        (Path(target) / "low_vs_fd.json").write_text(json.dumps(evidence, indent=2))
    # The rounding interpretation must hold before the correction is applied.
    assert floor["consistent"], floor
    failures = {name: entry["relative_error"] for name, entry in measurements.items()
                if not (entry["analytic"] * entry["richardson"] > 0.0 and
                        entry["relative_error"] <= GREEN_RELATIVE_ERROR_MAX)}
    assert not failures, failures
    # Falsification: a 5 % error in any class block of its own direction fails.
    for field in PHYSICAL_FIELDS:
        check = measurements[field]["falsification"][field]
        assert check["testable"] and check["detected"], (field, check)


REJECTIONS = [
    ("taper_vert", dict(parameters=dict(SWS_TAPER_GRAD_VERT=1)), "are not implemented on the exact path"),
    ("taper_hor", dict(parameters=dict(SWS_TAPER_GRAD_HOR=1)), "are not implemented on the exact path"),
    ("taper_sources", dict(parameters=dict(SWS_TAPER_GRAD_SOURCES=1)), "are not implemented on the exact path"),
    ("taper_file", dict(parameters=dict(SWS_TAPER_FILE=1)), "are not implemented on the exact path"),
    ("taper_shot_2", dict(records=dict(OPT_STEP_SCALING=2, SWS_TAPER_CIRCULAR_PER_SHOT=2)),
     "SWS_TAPER_CIRCULAR_PER_SHOT must be 0 or 1"),
    ("taper_shape_1", dict(records=dict(OPT_STEP_SCALING=2, SWS_TAPER_CIRCULAR_PER_SHOT=1, SRTSHAPE=1)),
     "requires SRTSHAPE = 3"),
    ("taper_filtsize", dict(records=dict(OPT_STEP_SCALING=2, SWS_TAPER_CIRCULAR_PER_SHOT=1, SRTSHAPE=3,
                                         FILTSIZE=-1)), "FILTSIZE must be >= 0"),
    # PSV-OPT-WERKZEUGE-01: value 4 (W4, per-class scaling) is qualified
    ("scaling_1", dict(records=dict(OPT_STEP_SCALING=1)), "OPT_STEP_SCALING must be 0, 2, 3 or 4"),
    ("scaling_5", dict(records=dict(OPT_STEP_SCALING=5)), "OPT_STEP_SCALING must be 0, 2, 3 or 4"),
    ("bounds_2", dict(records=dict(OPT_STEP_SCALING=2, OPT_BOUNDS=2)), "OPT_BOUNDS must be 0 or 1"),
    ("bounds_unscaled", dict(records=dict(OPT_BOUNDS=1)), "require OPT_STEP_SCALING = 2 or 3"),
    ("precond_1", dict(records=dict(OPT_STEP_SCALING=2, OPT_PRECOND=1)), "OPT_PRECOND must be 0 or 2"),
    ("lbfgs_2", dict(records=dict(OPT_STEP_SCALING=2, OPT_LBFGS=2)), "OPT_LBFGS must be 0 or 1"),
    ("diag_2", dict(records=dict(OPT_STEP_SCALING=2, OPT_DIAG_OUT=2)), "OPT_DIAG_OUT must be 0 or 1"),
    ("weight_primary", dict(records=dict(OPT_WEIGHT_PRIMARY=0.5)), "OPT_WEIGHT_*"),
    ("weight_rho", dict(records=dict(OPT_WEIGHT_RHO=0.0)), "OPT_WEIGHT_*"),
    ("weight_q", dict(records=dict(OPT_WEIGHT_Q=2.0)), "OPT_WEIGHT_*"),
    ("alpha_adapt", dict(records=dict(OPT_ALPHA_ADAPT=1)), "OPT_ALPHA_ADAPT"),
    ("precond_unscaled", dict(records=dict(OPT_PRECOND=2)), "require OPT_STEP_SCALING = 2 or 3"),
    ("lbfgs_unscaled", dict(records=dict(OPT_LBFGS=1)), "require OPT_STEP_SCALING = 2 or 3"),
    ("taper_unscaled", dict(records=dict(SWS_TAPER_CIRCULAR_PER_SHOT=1, SRTSHAPE=3)),
     "require OPT_STEP_SCALING = 2 or 3"),
    ("diag_unscaled", dict(records=dict(OPT_DIAG_OUT=1)), "require OPT_STEP_SCALING = 2 or 3"),
    ("eps_zero", dict(records=dict(OPT_PRECOND_EPS=0.0)), "OPT_PRECOND_EPS"),
    ("eps_large", dict(records=dict(OPT_PRECOND_EPS=1.5)), "OPT_PRECOND_EPS"),
    ("memory_zero", dict(records=dict(OPT_LBFGS_M=0)), "OPT_LBFGS_M"),
    ("memory_large", dict(records=dict(OPT_LBFGS_M=21)), "OPT_LBFGS_M"),
    ("radius_small", dict(records=dict(OPT_STEP_SCALING=2, SWS_TAPER_CIRCULAR_PER_SHOT=1, SRTSHAPE=3,
                                       SRTRADIUS=5.0)), "SRTRADIUS must be finite"),
    ("rho_active", dict(records=dict(OPT_STEP_SCALING=2), workflow=dict(INV_RHO_ITER=1)), "rho and Q fixed"),
    ("q_active", dict(records=dict(OPT_STEP_SCALING=2), workflow=dict(INV_QS_ITER=1)), "rho and Q fixed"),
    ("vs_late", dict(records=dict(OPT_STEP_SCALING=2), workflow=dict(INV_VS_ITER=2)), "rho and Q fixed"),
    ("vp_late", dict(records=dict(OPT_STEP_SCALING=2), workflow=dict(INV_VP_ITER=2)), "rho and Q fixed"),
    ("receivers_per_shot", dict(records=dict(OPT_STEP_SCALING=2, OPT_PRECOND=2, **TAPER),
                                parameters=dict(READREC=2)), "READREC != 2"),
    # Owner decision 2026-11-25 (review M2): only the tested combinations.
    ("precond_without_taper", dict(records=dict(OPT_STEP_SCALING=2, OPT_PRECOND=2)),
     "OPT_PRECOND = 2 requires SWS_TAPER_CIRCULAR_PER_SHOT = 1"),
    ("lbfgs_precond_without_taper",
     dict(records=dict(OPT_STEP_SCALING=2, OPT_LBFGS=1, OPT_PRECOND=2)),
     "OPT_PRECOND = 2 requires SWS_TAPER_CIRCULAR_PER_SHOT = 1"),
    ("lbfgs_taper_without_precond",
     dict(records=dict(OPT_STEP_SCALING=2, OPT_LBFGS=1, **TAPER)),
     "OPT_LBFGS = 1 is qualified only with neither or both"),
    # P-1 rejections that also guard this package (EPRECOND, GRAD_METHOD)
    ("legacy_precond", dict(workflow=dict(EPRECOND=1)), "no model filtering, preconditioning"),
    ("legacy_lbfgs", dict(parameters=dict(GRAD_METHOD=2)), "no model filtering, preconditioning"),
]


@pytest.mark.parametrize("name,settings,message", REJECTIONS, ids=[r[0] for r in REJECTIONS])
def test_unqualified_settings_are_rejected_before_the_first_iteration(
        experiment, name, settings, message):
    e = experiment
    case = make_case(e, f"reject_{name}", **settings)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", "cpu")
        result = run_denise(repository_root=e["repository_root"], case_directory=case,
                            denise_binary=e["denise_binary"], mpiexec=e["mpiexec"], ranks=1,
                            configuration={"gate": "PSV-P-2-reject", "case": name},
                            timeout_seconds=120)
    assert result.returncode != 0, result_summary(result)
    output = result.stdout_path.read_text() + result.stderr_path.read_text()
    assert message in output, result_summary(result)
    assert not (case / "jacobian" / "gradient.active_fwi.json").exists()
    assert not list((case / "model").glob("unused_stage_*"))


def _set_stage_row(case: Path, stage: int, **values):
    lines = (case / "workflow.inp").read_text().splitlines()
    names = lines[0].split()
    row = lines[stage].split()
    for key, value in values.items():
        row[names.index(key)] = str(value)
    lines[stage] = " ".join(row)
    (case / "workflow.inp").write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("name,records,row,message", [
    ("p2_rho_stage_2", dict(OPT_STEP_SCALING=2), dict(INV_RHO_ITER=1), "rho and Q fixed"),
])
def test_later_stage_rejection_precedes_stage_one(experiment, name, records, row, message):
    """Review N1 (Owner variant A): the P-2 rules of contract section 5 are
    checked for every workflow row before stage 1 starts.  P-1 rules stay per
    stage as in the base (see the frozen P-1 second-stage guard test)."""
    e = experiment
    case = make_case(e, f"reject_{name}", records=records, stages=(12.0, 18.0))
    _set_stage_row(case, 2, **row)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", "cpu")
        result = run_denise(repository_root=e["repository_root"], case_directory=case,
                            denise_binary=e["denise_binary"], mpiexec=e["mpiexec"], ranks=1,
                            configuration={"gate": "PSV-P-2-reject", "case": name},
                            timeout_seconds=120)
    assert result.returncode != 0, result_summary(result)
    output = result.stdout_path.read_text() + result.stderr_path.read_text()
    assert message in output, result_summary(result)
    assert "FWI-stage 1 of 2" not in output
    assert not (case / "jacobian" / "gradient.active_fwi.json").exists()
    assert not list((case / "model").glob("unused_stage_*"))
    assert not list((case / "jacobian").glob("*_p2_stage_*"))


def test_rejection_is_collective_on_two_ranks(experiment):
    e = experiment
    case = make_case(e, "reject_two_ranks", layout=(2, 1), records=dict(OPT_STEP_SCALING=1))
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", "cpu")
        result = run_denise(repository_root=e["repository_root"], case_directory=case,
                            denise_binary=e["denise_binary"], mpiexec=e["mpiexec"], ranks=2,
                            configuration={"gate": "PSV-P-2-reject", "case": "two_ranks"},
                            timeout_seconds=120)
    assert result.returncode != 0, result_summary(result)
    assert not (case / "jacobian" / "gradient.active_fwi.json").exists()
