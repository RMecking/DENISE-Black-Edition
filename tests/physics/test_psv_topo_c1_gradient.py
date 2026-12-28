"""P6-C1-GRADIENT-01: exact gradient of the P/SV run over smooth topography.

Checks P3-P12 of docs/p6_c1_gradient_01_contract.md, section 7.  The limits
were fixed there before any program output; section 8 corrects the measure of P4.
The last parts hold the checks A3, A3c, A4, A7 and A8b of
docs/p6_c1_oberflaeche_01_contract.md, section 5, for receivers on the surface and
B3 and B5-B8 of docs/p6_c1_oberflaeche_02_contract.md, section 5, for forces there;
section 9 there: B14 and B15, several shots with a signal of their own.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.utilities import psv_topo_c1_case as case
from tests.utilities import psv_topo_c1_gradient_case as gc

pytestmark = pytest.mark.integration

P3_LIMIT = 1.0e-10
P4_ORDER, P4_BEST = (1.9, 2.1), 1.0e-6
P9_LIMIT = 1.0e-9
P11_LIMIT = 1.0e-4
RAW = {"DENISE_PSV_EXACT_VISCO_GRADIENT": "1", "DENISE_PSV_EXACT_DISTRIBUTED_GRADIENT_ONLY": "1"}


@pytest.fixture(scope="module")
def harness(repository_root: Path, tmp_path_factory) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler, "mpicc is required for the P6-C1 harness"
    output = tmp_path_factory.mktemp("psv_topo_c1_gradient") / "harness"
    sources = ["tests/utilities/psv_topo_c1_gradient_harness.c", "src/PSV/psv_topo_c1_sbp.c", "src/PSV/psv_topo_c1_setup.c",
               "src/PSV/psv_topo_c1_step.c", "src/PSV/psv_topo_c1.c", "src/PSV/psv_topo_c1_adjoint.c", "src/util.c"]
    run = subprocess.run([compiler, "-std=gnu99", "-O2", "-fcommon", "-I", str(repository_root / "include"),
                          *(str(repository_root / s) for s in sources), "-o", str(output), "-lm"],
                         text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert run.returncode == 0, run.stdout
    return output


@pytest.fixture(scope="module")
def valley(harness: Path, tmp_path_factory) -> tuple[gc.Case, np.ndarray]:
    c = gc.Case("V")
    return c, gc.observe(harness, tmp_path_factory.mktemp("valley"), c)


@pytest.mark.parametrize("name", ["V", "S", "E"])
def test_p3_dot_products_of_one_step_and_of_the_material_map(harness: Path, tmp_path: Path, name: str) -> None:
    c = gc.Case(name)
    result = gc.harness_run(harness, tmp_path, "dots", c, [c.model])
    print("P3", name, result)
    for a, b in result.values():
        assert abs(a / b - 1.0) <= P3_LIMIT, result


@pytest.mark.parametrize("name, seed", [("V", 1)] + [pytest.param(n, s, marks=pytest.mark.extended)
                                                     for n in "VSE" for s in (1, 2, 3) if (n, s) != ("V", 1)])
def test_p3_to_p7_gradient_and_linearized_data(harness: Path, tmp_path: Path, name: str, seed: int) -> None:
    """Two shots, 22 directions: every region and class alone and all together."""
    _taylor(harness, tmp_path, gc.Case(name), seed, None)


def _taylor(harness: Path, tmp_path: Path, c: gc.Case, seed: int, keys: tuple | None) -> None:
    name = c.name
    result = gc.study(harness, tmp_path, c, seed, min(14, os.cpu_count() or 1), keys)
    assert result["contrast"] >= 0.1
    assert len(result["directions"]) == ((25 if "source" in c.regions else 22) if keys is None else len(keys))
    for key, direction in result["directions"].items():
        assert direction["chain"] <= P3_LIMIT, (key, direction)
        for kind in ("objective", "data"):
            verdict = gc.judge(direction[kind])
            # J: measure of section 8, relative to the admissible error
            error = gc.share(direction, P4_BEST) if kind == "objective" else verdict["best"] / P4_BEST
            print(name, seed, key, kind, verdict, "slope", direction["slope"], "share", error, "chain", direction["chain"])
            assert error <= 1.0, (key, kind, direction)
            assert all(P4_ORDER[0] <= o <= P4_ORDER[1] for o in verdict["orders"] if o is not None), (key, kind, direction)


def _p9(repository_root: Path, c: gc.Case, observed: np.ndarray, run: dict) -> gc.AdjointReference:
    """J and gradient of the program against the independent adjoint."""
    reference = gc.AdjointReference(case.sbp_table(repository_root), nx=gc.NX, ny=gc.NY, dh=gc.DH, dt=gc.DT, vp=c.model[0],
                                    vs=c.model[1], rho=c.model[2], profile=c.profile, strip=gc.STRIP,
                                    sponge_w=gc.SPONGE_W, sponge_rate=gc.SPONGE_RATE)
    value, gradient = 0.0, np.zeros_like(c.model)
    for shot in range(len(c.sources)):
        part = reference.gradient(gc.NT, [c.sources[shot]], c.receivers, observed[shot])
        value, gradient = value + part[0], gradient + part[1]
    errors = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(run["gradient"], gradient)]
    print("P9", run["J"][0] / value - 1.0, errors)
    assert abs(run["J"][0] / value - 1.0) <= P9_LIMIT and max(errors) <= P9_LIMIT
    return reference


def test_p8_p9_p12_against_the_independent_adjoint(harness: Path, repository_root: Path, tmp_path: Path, valley) -> None:
    c, observed = valley
    run = gc.harness_run(harness, tmp_path / "gradient", "gradient", c, [c.model], observed)
    trial = gc.harness_run(harness, tmp_path / "objective", "objective", c, [c.model], observed)
    assert run["J"][0] == trial["J"][0]
    assert c.above.any() and (run["gradient"][:, c.above] == 0.0).all()
    assert (run["gradient"][:, ~c.fixed] != 0.0).all()
    _p9(repository_root, c, observed, run)


def test_p3_p9_receivers_at_the_sponge(harness: Path, repository_root: Path, tmp_path: Path) -> None:
    """Order of residual and sponge in the reverse run; no other case has a receiver next to the sponge."""
    c = gc.Case("V")
    c.receivers = list(gc.AT_SPONGE)
    observed = gc.observe(harness, tmp_path / "observed", c)
    run = gc.harness_run(harness, tmp_path / "gradient", "gradient", c, [c.model], observed)
    reference = _p9(repository_root, c, observed, run)
    _, at_vx, at_vy = reference.acquisition(gc.NT, [c.sources[0]], c.receivers)
    for x, y in zip(at_vx, at_vy):
        damped = [reference.sp[k][nodes][weights != 0.0].min() for k, (nodes, weights) in (("vx", x), ("vy", y))]
        assert min(damped) < 1.0, damped
    residual = run["traces"][0] - observed.transpose(0, 2, 3, 1)
    residual[:, :, 0] = 0.0
    directions = c.directions(1)
    keys = ("all/together", "sponge/vp", "sponge/vs")
    tangents = gc.harness_run(harness, tmp_path / "tangent", "tangent", c, [c.model, *(directions[k] for k in keys)],
                              observed)["traces"]
    for key, tangent in zip(keys, tangents):
        chain = abs(float((tangent * residual).sum()) / float((run["gradient"] * directions[key]).sum()) - 1.0)
        print("P3 at the sponge", key, chain)
        assert chain <= P3_LIMIT, key


def test_p10_number_of_segments_does_not_change_a_bit(harness: Path, tmp_path: Path, valley) -> None:
    c, observed = valley
    runs = [gc.harness_run(harness, tmp_path / name, "gradient", c, [c.model], observed,
                           {"DENISE_PSV_EXACT_SEGMENTS": name}) for name in ("", "1", "7", str(gc.NT))]
    for run in runs[1:]:
        assert run["J"].tobytes() == runs[0]["J"].tobytes()
        assert run["gradient"].tobytes() == runs[0]["gradient"].tobytes()


def test_p10_storage_limit_aborts_before_the_first_step(denise_binary: Path, mpiexec: str, tmp_path: Path, valley) -> None:
    c, observed = valley
    root = gc.fwi_deck(tmp_path / "run", c, observed, time=16000 * gc.DT)
    run = case.run(denise_binary, mpiexec, root, env={**os.environ, "DENISE_PSV_EXACT_SEGMENTS": "1"}, timeout=60)
    assert run.returncode != 0 and "GB for checkpoints and records" in run.stdout, run.stdout[-3000:]
    assert "P6-C1: iteration" not in run.stdout
    root = gc.fwi_deck(tmp_path / "zero", c, observed)
    run = case.run(denise_binary, mpiexec, root, env={**os.environ, "DENISE_PSV_EXACT_SEGMENTS": "0"}, timeout=60)
    assert run.returncode != 0 and "must be a positive integer" in run.stdout, run.stdout[-3000:]


def _late(**column) -> tuple:
    """The inadmissible value stands in the second stage only."""
    return dict(stages=(gc.STAGE, {**gc.STAGE, **column}))


REJECTIONS = {
    "time_filt": (_late(TIME_FILT=1, FC_END=40.0, ORDER=4), "TIME_FILT=0 and INV_STF=0"),
    "inv_stf": (_late(INV_STF=1), "TIME_FILT=0 and INV_STF=0"),
    "timewin": (_late(TIMEWIN=1), "TIMEWIN=0 and OFFSET_MUTE=0"),
    "offset_mute": (_late(OFFSET_MUTE=1), "TIMEWIN=0 and OFFSET_MUTE=0"),
    "normalize": (_late(NORMALIZE=1), "NORMALIZE=0 and N_ORDER=0"),
    "n_order": (_late(N_ORDER=1), "NORMALIZE=0 and N_ORDER=0"),
    "lnorm": (_late(LNORM=5), "LNORM=2 and ROWI=0"),
    "rowi": (_late(ROWI=1), "LNORM=2 and ROWI=0"),
    "eprecond": (_late(EPRECOND=3), "EPRECOND=0 and SPATFILTER=0"),
    "spatfilter": (_late(SPATFILTER=1), "EPRECOND=0 and SPATFILTER=0"),
    "rho": (_late(INV_RHO_ITER=1), "only Vp and Vs are inverted"),
    "qs": (_late(INV_QS_ITER=1), "only Vp and Vs are inverted"),
    "trkill": (dict(TRKILL=1), "TRKILL=0 and DATA_WEIGHT=0"),
    "data_weight": (dict(DATA_WEIGHT=1), "DATA_WEIGHT"),
    "grad_form": (dict(GRAD_FORM=1), "GRAD_FORM=2 and QUELLTYPB=1"),
    "quelltypb": (dict(QUELLTYPB=2), "GRAD_FORM=2 and QUELLTYPB=1"),
    "timelapse": (dict(TIMELAPSE=1), "TIMELAPSE=0 and GRAVITY=0"),
    "gravity": (dict(GRAVITY=1), "TIMELAPSE=0 and GRAVITY=0"),
    "grad_method": (dict(GRAD_METHOD=2), "GRAD_METHOD=1"),
    "model_filter": (dict(MODEL_FILTER=1), "MODEL_FILTER=0"),
    "grad_filter": (dict(GRAD_FILTER=1), "GRAD_FILTER=0"),
    "precond_2": (dict(OPT_PRECOND=2), "OPT_PRECOND=0"),
    "dtinv": (dict(DTINV=2), "DTINV=1 and NDT=1"),
    "ndt": (dict(NDT=2), "DTINV=1 and NDT=1"),
    "write_stf": (dict(WRITE_STF=1), "WRITE_STF=0 and RTM_SHOT=0"),
    "rtm_shot": (dict(RTM_SHOT=1), "WRITE_STF=0 and RTM_SHOT=0"),
    "idx": (dict(IDX=2), "IDX=1 and IDY=1"),
    "idy": (dict(IDY=2), "IDX=1 and IDY=1"),
    "single_run": (dict(RUN_MULTIPLE_SHOTS=0), "RUN_MULTIPLE_SHOTS=1 is required"),
    "visco": (dict(L=1), "L=0 is required"),
    "time_step": (dict(dt=4.0e-4), "exceeds the admissible time step"),
}


@pytest.mark.parametrize("name", sorted(REJECTIONS))
def test_p10_inadmissible_input_aborts(denise_binary: Path, mpiexec: str, tmp_path: Path, valley, name: str) -> None:
    c, observed = valley
    changes, message = REJECTIONS[name]
    run = case.run(denise_binary, mpiexec, gc.fwi_deck(tmp_path / "run", c, observed, **changes), timeout=60)
    assert run.returncode != 0 and message in run.stdout, run.stdout[-3000:]
    assert "P6-C1: iteration" not in run.stdout


def test_p10_two_processes_and_the_cuda_backend_abort(denise_binary: Path, mpiexec: str, tmp_path: Path, valley) -> None:
    c, observed = valley
    root = gc.fwi_deck(tmp_path / "groups", c, observed)
    run = case.run(denise_binary, mpiexec, root, ranks=2, timeout=60)
    assert run.returncode != 0 and "NCOLORS=1" in run.stdout, run.stdout[-3000:]
    root = gc.fwi_deck(tmp_path / "cuda", c, observed)
    run = case.run(denise_binary, mpiexec, root, env={**os.environ, "DENISE_PSV_BACKEND": "cuda"}, timeout=60)
    assert run.returncode != 0 and "CUDA backend" in run.stdout, run.stdout[-3000:]


@pytest.mark.parametrize("settings", [
    dict(OPT_STEP_SCALING=2), dict(OPT_STEP_SCALING=0), dict(OPT_STEP_SCALING=3, OPT_LBFGS=1, OPT_BOUNDS=1),
    dict(OPT_STEP_SCALING=2, SWS_TAPER_CIRCULAR_PER_SHOT=1, SRTSHAPE=3, SRTRADIUS=3.0),
    dict(OPT_STEP_SCALING=2, SWS_TAPER_GRAD_TOPO=1, RECTAPER_FLOOR=0.1, TOPOTAPER_LENGTH=5.0)],
    ids=["per_class", "global", "lbfgs_bounds", "source_taper", "depth_taper"])
def test_p8_three_iterations_keep_the_fixed_cells(denise_binary: Path, mpiexec: str, tmp_path: Path, valley,
                                                  settings: dict) -> None:
    """Every way to build the search direction and the trial model."""
    c, observed = valley
    root = gc.fwi_deck(tmp_path / "run", c, observed, ITERMAX=3, INV_MOD_OUT=1, **settings)
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    values, trials = gc.program_objective(run.stdout), gc.program_objective(run.stdout, "trial model")
    print("P8", values, trials)
    assert len(values) == 3 and values[2] < values[1] < values[0] and trials[-1] < values[2]
    start = gc.read_model(root, "model/m")
    for iteration in (1, 2, 3):
        model = gc.read_model(root, f"model/inv_stage_1_it_{iteration}")
        assert model[:, c.fixed].tobytes() == start[:, c.fixed].tobytes()
        assert model[2].tobytes() == start[2].tobytes()
        assert (model[:2, ~c.fixed] != start[:2, ~c.fixed]).any(axis=1).all()
    report = json.loads((root / "jacobian/j.active_fwi.json").read_text(encoding="ascii"))
    assert report["model_maxima"]["qp"] == report["model_maxima"]["qs"] == 0
    assert not list((root / "model").glob("*.q[ps]"))
    for shot in (1, 2):
        geometry = case.read_report(root / f"jacobian/j.topo_c1.shot{shot}")
        assert geometry["receiver"].shape == (6, 5) and geometry["energy"].size == 0


def test_trial_model_above_the_time_step_rule_shortens_the_step(harness: Path, denise_binary: Path, mpiexec: str,
                                                                 tmp_path: Path) -> None:
    """Contract, section 5: the fastest cells lie next to a source and have to become faster."""
    c = gc.Case("V")
    x, z = (np.arange(gc.NX) + 1.0)[:, None] * gc.DH, np.arange(gc.NY)[None, :] * gc.DH
    fast = ((x - c.sources[0][0]) ** 2 + (z + gc.DH - c.sources[0][1]) ** 2 <= 1.0) & ~c.fixed
    model, target = c.model.copy(), c.model.copy()
    model[0][fast] *= 2.0
    target[0][fast] *= 2.015                   # still admissible at 0.99 of the rule
    probe = case.write_deck(tmp_path / "probe", **c.deck(model, dt=1.0e-4, time=0.002))
    assert case.run(denise_binary, mpiexec, probe).returncode == 0
    dt = 0.99 * case.read_report(probe / "su/vx.su.topo_c1.shot1")["dt_max"]
    observed = gc.observe(harness, tmp_path / "observed", c, target, dt)
    root = gc.fwi_deck(tmp_path / "run", c, observed, model, dt=dt, time=gc.NT * dt, EPS_SCALE=0.05, VPUPPERLIM=2000.0)
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    trials = json.loads((root / "jacobian/j.active_fwi.json").read_text(encoding="ascii"))["trials"]
    print([(t["alpha"], t["valid"], t["accepted"]) for t in trials])
    assert not trials[0]["valid"] and not trials[0]["forward_executed"]
    accepted = [t for t in trials if t["accepted"]]
    assert len(accepted) == 1 and accepted[0]["valid"] and accepted[0]["alpha"] < trials[0]["alpha"]


def test_p11_whole_program_over_float32_files(denise_binary: Path, mpiexec: str, tmp_path: Path, valley) -> None:
    c, observed = valley
    direction = c.directions(1)["all/together"]

    def run(name: str, model: np.ndarray) -> tuple[float, Path]:
        root = gc.fwi_deck(tmp_path / name, c, observed, model)
        out = case.run(denise_binary, mpiexec, root, env={**os.environ, **RAW})
        assert out.returncode == 0, out.stdout[-3000:]
        (value,) = gc.program_objective(out.stdout)
        return value, root

    _, root = run("base", c.model)
    gradient = gc.read_model(root, "jacobian/j.raw").astype(float)
    assert (gradient[:, c.above] == 0.0).all()
    ratio = []
    for h in (1e-3, 5e-4):
        (a, plus), (b, minus) = run(f"plus{h}", c.model + h * direction), run(f"minus{h}", c.model - h * direction)
        step = gc.read_model(plus, "model/m").astype(float) - gc.read_model(minus, "model/m").astype(float)
        ratio.append((a - b) / (gradient * step).sum())
    value = (4.0 * ratio[1] - ratio[0]) / 3.0
    print("P11", ratio, value)
    assert abs(value - 1.0) <= P11_LIMIT


# -- receivers on the surface (docs/p6_c1_oberflaeche_01_contract.md, section 5) -----------

A7_SEPARATE, A8_GRADIENT = 1.0e-8, 1.0e-4
SURFACE_KEYS = ("all/vp", "all/vs", "all/rho", "surface/vp", "surface/vs", "surface/rho", "near/vs", "all/together")


@pytest.fixture(scope="module")
def surface_valley(harness: Path, tmp_path_factory) -> tuple[gc.Case, np.ndarray]:
    c = gc.Case("V", surface=True)
    return c, gc.observe(harness, tmp_path_factory.mktemp("surface_valley"), c)


@pytest.mark.parametrize("name", ["V", "S", "E"])
def test_a3_sampling_and_injection_at_the_surface(harness: Path, tmp_path: Path, name: str) -> None:
    c = gc.Case(name, surface=True)
    result = gc.harness_run(harness, tmp_path, "dots", c, [c.model])
    print("A3", name, result)
    for a, b in result.values():
        assert abs(a / b - 1.0) <= P3_LIMIT, result


def test_a3c_sampling_and_injection_between_the_surface_and_one_cell(harness: Path, tmp_path: Path) -> None:
    c = gc.Case("V", surface=True)
    c.receivers = [(x, y + f * gc.DH) for (x, y), f in zip(c.receivers, (0.0, 0.1, 0.25, 0.49, 0.51, 0.75))]
    a, b = gc.harness_run(harness, tmp_path, "dots", c, [c.model])["sampling"]
    print("A3c", a, b)
    assert abs(a / b - 1.0) <= P3_LIMIT


@pytest.mark.parametrize("name", ["V", pytest.param("S", marks=pytest.mark.extended)])
def test_a3_against_the_independent_adjoint(harness: Path, repository_root: Path, tmp_path: Path, name: str) -> None:
    c = gc.Case(name, surface=True)
    observed = gc.observe(harness, tmp_path / "observed", c)
    run = gc.harness_run(harness, tmp_path / "gradient", "gradient", c, [c.model], observed)
    reference = _p9(repository_root, c, observed, run)
    _, at_vx, at_vy = reference.acquisition(gc.NT, [c.sources[0]], c.receivers)
    for nodes, weights in at_vx + at_vy:
        assert (nodes[0][weights != 0.0] == 0).all()
    assert (run["gradient"][:, c.above] == 0.0).all()


@pytest.mark.parametrize("name, seed, keys", [("V", 1, SURFACE_KEYS)] + [
    pytest.param(n, s, None, marks=pytest.mark.extended) for n in "VS" for s in (1, 2, 3)])
def test_a4_gradient_and_linearized_data(harness: Path, tmp_path: Path, name: str, seed: int, keys: tuple | None) -> None:
    _taylor(harness, tmp_path, gc.Case(name, surface=True), seed, keys)


def _raw(denise_binary: Path, mpiexec: str, root: Path) -> tuple[float, np.ndarray]:
    """J and raw gradient of one evaluation with the whole program."""
    run = case.run(denise_binary, mpiexec, root, env={**os.environ, **RAW})
    assert run.returncode == 0, run.stdout[-3000:]
    (value,) = gc.program_objective(run.stdout)
    return value, gc.read_model(root, "jacobian/j.raw")


def _receiver_files(root: Path, receivers) -> Path:
    """READREC = 2: one file per shot instead of the common one."""
    (root / "receiver.dat").unlink()
    for shot, points in enumerate(receivers, 1):
        (root / f"receiver_shot_{shot}.dat").write_text("".join(f"{x:.12g} {y:.12g}\n" for x, y in points), encoding="ascii")
    return root


def test_a7_one_receiver_file_per_shot(harness: Path, denise_binary: Path, mpiexec: str, tmp_path: Path, surface_valley) -> None:
    c, observed = surface_valley
    common = _raw(denise_binary, mpiexec, gc.fwi_deck(tmp_path / "common", c, observed))
    root = _receiver_files(gc.fwi_deck(tmp_path / "single", c, observed, READREC=2), [c.receivers, c.receivers])
    single = _raw(denise_binary, mpiexec, root)
    assert single[0] == common[0] and single[1].tobytes() == common[1].tobytes()
    # different receivers: the second shot drops two of them
    parts, files, data = [], [], []
    for shot, drop in enumerate(((), (3, 4))):
        keep = [k for k in range(len(c.receivers)) if k not in drop]
        part = gc.Case("V", surface=True)
        part.sources, part.receivers = [c.sources[shot]], [c.receivers[k] for k in keep]
        data.append(observed[shot][:, keep])
        files.append(part.receivers)
        parts.append(gc.harness_run(harness, tmp_path / f"part{shot}", "gradient", part, [c.model], data[-1][None]))
    value, gradient = _raw(denise_binary, mpiexec, _receiver_files(gc.fwi_deck(tmp_path / "different", c, data, READREC=2), files))
    expected, total = sum(p["J"][0] for p in parts), sum(p["gradient"] for p in parts)
    error = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(gradient.astype(float), total)]
    print("A7", value / expected - 1.0, "gradient", error)
    assert value != common[0] and abs(value / expected - 1.0) <= A7_SEPARATE


def test_a8_depth_below_the_surface_in_an_inversion(denise_binary: Path, mpiexec: str, tmp_path: Path, surface_valley) -> None:
    c, observed = surface_valley
    value, gradient = _raw(denise_binary, mpiexec, gc.fwi_deck(tmp_path / "y", c, observed))
    below = lambda x, y: float(y - gc.DH - gc.depth("V", x)[0])
    root = gc.fwi_deck(tmp_path / "depth", c, observed, depth=1, receivers=[(x, 0.0) for x, _ in c.receivers],
                       sources=[(x, below(x, y), fc) for x, y, fc in c.sources])
    other, changed = _raw(denise_binary, mpiexec, root)
    error = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(changed.astype(float), gradient.astype(float))]
    print("A8b", other / value - 1.0, error)
    assert abs(other / value - 1.0) <= A8_GRADIENT and max(error) <= A8_GRADIENT


# -- forces on the surface (docs/p6_c1_oberflaeche_02_contract.md, section 5) --------------

B3_LIMIT, B8_LIMIT = 1.0e-10, 1.0e-6
FORCE_KEYS = ("all/rho", "source/vp", "source/vs", "source/rho", "all/together")


@pytest.fixture(scope="module")
def force_valley(harness: Path, tmp_path_factory) -> tuple[gc.Case, np.ndarray]:
    c = gc.Case("V", surface=True, force=True)
    return c, gc.observe(harness, tmp_path_factory.mktemp("force_valley"), c)


@pytest.mark.parametrize("name", ["S", "E"])
def test_b3_exchange_of_force_and_receiver(harness: Path, tmp_path: Path, name: str) -> None:
    c = gc.Case(name)
    c.model[2, (np.arange(gc.NX) + 1.0) * gc.DH > 40.0] *= 1.5
    # the source file is read in single precision: the same places for the receivers
    c.receivers = [gc.point(name, float(np.float32(x)), 0.0) for x in (36.2, 44.4)]
    c.sources = [(*p, gc.FC, kind) for p in c.receivers for kind in (2, 3)]
    traces = gc.harness_run(harness, tmp_path, "objective", c, [c.model])["traces"][0].reshape(2, 2, 2, gc.NT, 2)
    for a in range(2):
        for b in range(2):
            there, back = traces[0, b, 1, :, a], traces[1, a, 0, :, b]      # force b at A, component a at B and reversed
            error = np.linalg.norm(there - back) / np.linalg.norm(back)
            print("B3", name, "xy"[a] + "xy"[b], error)
            assert np.abs(back).max() > 0.0 and error <= B3_LIMIT


def test_b5b_b7_forces_against_the_independent_adjoint(harness: Path, repository_root: Path, tmp_path: Path, force_valley) -> None:
    c, observed = force_valley
    run = gc.harness_run(harness, tmp_path / "gradient", "gradient", c, [c.model], observed)
    trial = gc.harness_run(harness, tmp_path / "objective", "objective", c, [c.model], observed)
    assert run["J"][0] == trial["J"][0]
    assert c.above.any() and (run["gradient"][:, c.above] == 0.0).all()
    _p9(repository_root, c, observed, run)


@pytest.mark.parametrize("name, seed, keys", [("V", 1, FORCE_KEYS)] + [
    pytest.param(n, s, None, marks=pytest.mark.extended) for n in "VS" for s in (1, 2, 3)])
def test_b5_b6_gradient_and_linearized_data(harness: Path, tmp_path: Path, name: str, seed: int, keys: tuple | None) -> None:
    _taylor(harness, tmp_path, gc.Case(name, surface=True, force=True), seed, keys)


def test_b8_whole_program_with_forces(harness: Path, denise_binary: Path, mpiexec: str, tmp_path: Path, force_valley) -> None:
    c, observed = force_valley
    expected = gc.harness_run(harness, tmp_path / "gradient", "gradient", c, [c.model], observed)
    value, gradient = _raw(denise_binary, mpiexec, gc.fwi_deck(tmp_path / "raw", c, observed))
    error = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(gradient.astype(float), expected["gradient"])]
    print("B8", value / expected["J"][0] - 1.0, error)
    assert abs(value / expected["J"][0] - 1.0) <= B8_LIMIT and max(error) <= B8_LIMIT
    root = gc.fwi_deck(tmp_path / "run", c, observed, ITERMAX=3, INV_MOD_OUT=1)
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    values, trials = gc.program_objective(run.stdout), gc.program_objective(run.stdout, "trial model")
    print("B8", values, trials)
    assert len(values) == 3 and values[2] < values[1] < values[0] and trials[-1] < values[2]
    start, model = gc.read_model(root, "model/m"), gc.read_model(root, "model/inv_stage_1_it_3")
    assert model[:, c.fixed].tobytes() == start[:, c.fixed].tobytes()


# -- several shots, each with its own signal (docs/p6_c1_oberflaeche_02_contract.md, section 9) -----

B14_LIMIT, B14_SHARE = 1.0e-6, 0.1


@pytest.fixture(scope="module")
def two_signals(repository_root: Path) -> tuple[gc.Case, list, np.ndarray, float, np.ndarray]:
    """Explosion below and inclined force on the surface with own frequency, amplitude and time shift; the traces
    of the true model, J and the gradient of the start model are those of the independent run in Python.
    The time shifts are no whole numbers of time steps, so rounding them would be noticed."""
    c = gc.Case("V", surface=True)
    c.sources = [(*gc.point("V", 27.0, 2.0), 60.0, 1, 0.0, 2.0e-3, 0.00313), (*gc.point("V", 43.0, 0.0), 70.0, 4, 35.0, 1.7, 0.01047)]

    def reference(model: np.ndarray) -> gc.AdjointReference:
        return gc.AdjointReference(case.sbp_table(repository_root), nx=gc.NX, ny=gc.NY, dh=gc.DH, dt=gc.DT, vp=model[0],
                                   vs=model[1], rho=model[2], profile=c.profile, strip=gc.STRIP, sponge_w=gc.SPONGE_W,
                                   sponge_rate=gc.SPONGE_RATE)

    true, start = reference(c.target), reference(c.model)
    observed = np.array([true.run(gc.NT, [s], c.receivers) for s in c.sources])
    parts = [start.gradient(gc.NT, [s], c.receivers, data.astype("<f4")) for s, data in zip(c.sources, observed)]
    values = np.array([part[0] for part in parts])
    print("B14 shares of the shots in J", values / values.sum())
    assert (values / values.sum()).min() >= B14_SHARE
    # as in the program with the time step and the shift in single precision
    signals = [start.signal(gc.NT, s[2], shift=s[6])[1:-1] for s in c.sources]
    return c, signals, observed, float(values.sum()), parts[0][1] + parts[1][1]


@pytest.mark.parametrize("name", ["built_in", "file"])
def test_b14_b15_every_shot_has_its_own_signal(denise_binary: Path, mpiexec: str, tmp_path: Path, two_signals, name: str) -> None:
    """Forward run, J, gradient and trial models: B14 with the time shifts of the source file, B15 with the
    same signals from one file per shot and no shift in the source file."""
    c, signals, observed, value, gradient = two_signals
    changes = {} if name == "built_in" else dict(QUELLART=3, sources=[s[:6] for s in c.sources])

    def add_files(root: Path) -> Path:
        if name == "file":
            (root / "wavelet").mkdir()
            for shot, signal in enumerate(signals, 1):
                (root / f"wavelet/source_shot_{shot}.dat").write_text("".join(f"{v:.9e}\n" for v in signal), encoding="ascii")
        return root

    root = add_files(case.write_deck(tmp_path / "forward", **c.deck(c.target, **changes)))
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    for shot in (1, 2):
        for k, component in enumerate(("vx", "vy")):
            expected = observed[shot - 1, k]
            traces = case.read_su(root / f"su/{component}.su.shot{shot}", gc.NT).astype(float)
            error = np.linalg.norm(traces - expected) / np.linalg.norm(expected)
            print("B14/B15 traces", name, shot, component, error)
            assert error <= B14_LIMIT
    result = _raw(denise_binary, mpiexec, add_files(gc.fwi_deck(tmp_path / "raw", c, observed, **changes)))
    error = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(result[1].astype(float), gradient)]
    print("B14/B15", name, result[0] / value - 1.0, error)
    assert abs(result[0] / value - 1.0) <= B14_LIMIT and max(error) <= B14_LIMIT
    root = add_files(gc.fwi_deck(tmp_path / "run", c, observed, ITERMAX=2, **changes))
    run = case.run(denise_binary, mpiexec, root)
    assert run.returncode == 0, run.stdout[-3000:]
    values, trials = gc.program_objective(run.stdout), gc.program_objective(run.stdout, "trial model")
    print("B14/B15", name, values, trials)
    assert len(values) == 2 and values[1] < values[0]
    assert min(abs(trial / values[1] - 1.0) for trial in trials) <= B14_LIMIT
