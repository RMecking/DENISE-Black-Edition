"""PSV-P-3c: source time function estimation in the exact visco-PSV FWI
(INV_STF 1 and 3, with free surface; docs/psv_p3c_stf.md).

Objective (owner decision 2026-12-05, proposal PSV-P3C-VORSCHLAG):

    Phi_s = min_v 1/2 sum_{vx,vy} sum_trace sum_k (W (g * v - B d))^2 + eps_s/2 |v|^2,

one signal v per shot for both components, W the P-3b weight, g the
receiver traces of the impulse forward F(m; B e_1).

Evidence (criteria fixed before candidate output, S-3 values):

* A1  the production Phi equals an independent offline Phi: impulse traces
      of MODE-0 runs (QUELLART 3), the legacy filter, this file's own
      weights and a dense numpy solve (2e-6 unfiltered, 1e-4 filtered);
      the logged eps_s and the .stf signal agree as well;
* A2  the raw gradient (variable projection) matches central differences of
      the offline Phi with eps frozen at the unperturbed model (P-3 2 %,
      sign agreement; the error curve over three steps is printed);
* A3  at the true model with same-solver data, B v equals B w_true within
      1e-3 (relative L2), for an explosion and a vertical force;
* A5  1x1 and 2x2 ranks give the same objective, signal and gradient bytes;
* A6  a two-stage run with line search writes the signals, logs the solver
      and the runtime check, and INV_STF = 3 keeps the signal of a stage;
* invalid settings fail closed.

INV_STF = 0 is compared bitwise with the base outside this file (candidate
report); CPU against CUDA lives in test_psv_p3c_stf_cuda.py.
"""

from __future__ import annotations

import json
import math
import re
from array import array
from pathlib import Path

import numpy as np
import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.physics import test_psv_p3b_data_selection as p3b
from tests.physics.test_m8e2c5_cuda_active_fwi import _set_parameters, _set_workflow
from tests.test_sh_s2_data_operators import _filter, _signal_file, harness  # noqa: F401
from tests.test_sh_s3_stf import dense_estimate
from tests.utilities.fwi_gradient import read_su_float_samples
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

EPS_STF = 1.0e-3
A1_TOLERANCE = {False: 2.0e-6, True: 1.0e-4}     # unfiltered / filtered (S-3)
GRADIENT_TOLERANCE = 0.02                        # P-3 / M7c
FD_EPSILONS = (0.02, 0.01, 0.005)                # curve; 0.01 and 0.005 are asserted
RECOVERY_TOLERANCE = 1.0e-3                      # S-3 A3
# Owner decision 2026-12-05: the unfiltered explosion is recovered with a
# smaller EPS_STF.  Its derivative injection lets high frequencies dominate
# trace(A), so EPS_STF 1e-3 biases the band below 40 Hz (measured 1.7e-2;
# 1e-4 -> 1.9e-3, 1e-5 -> 2.0e-4).  The threshold is unchanged.
A3_EPS_STF = {("plain", 1): 1.0e-5}
UNFILTERED_WARNING = "Exact PSV STF: WARNING stage 1 is unfiltered (TIME_FILT 0) with an explosion"
FILTER = dict(order=4, fc_high=20.0, fc_low=0.0)
SHOTS, RECEIVERS = p3b.SHOTS, p3b.RECEIVERS

CASES = {
    "plain": dict(workflow=dict(STF_INV=1, EPS_STF=EPS_STF)),
    "combined": dict(workflow=dict(p3b.TIMEWIN, STF_INV=1, EPS_STF=EPS_STF, OFFSET_MUTE=2,
                                   OFFSETC=70.0),
                     parameters=dict(TRKILL=1),
                     records=dict(DATA_WEIGHT=1, DATA_WEIGHT_EPS=0.05), filtered=True),
    "fixed_offset": dict(workflow=dict(STF_INV=3, EPS_STF=EPS_STF, OFFSETC_STF=130.0)),
}


def _config() -> g.Config:
    return p3b._config()


def _ns() -> int:
    return _config().samples_per_trace


def _dt() -> float:
    return _config().dt_s


def _f32(value: float) -> float:
    return array("f", [value])[0]


def _nw(stf_length: float | None) -> int:
    ns = _ns()
    length = 0.5 * _config().time_s if stf_length is None else stf_length
    return min(max(int(math.floor(length / _dt() + 0.5)), 0), ns)


def _apply(directory: Path, spec: dict, *, stf_length: float | None = None) -> None:
    text = (directory / "denise.inp").read_text(encoding="ascii")
    records = dict(spec.get("records", {}))
    if stf_length is not None:
        records["STF_LENGTH"] = stf_length
    for key, value in records.items():
        lines = [l for l in text.splitlines() if l.split("=", 1)[0].strip() == key]
        assert len(lines) == 1, key
        text = text.replace(lines[0], f"{key} ={value}")
    (directory / "denise.inp").write_text(text, encoding="ascii")
    _set_parameters(directory, INV_MODELFILE="model/inv", **spec.get("parameters", {}))
    if spec.get("filtered"):
        _set_workflow(directory, TIME_FILT=1, FC_low=FILTER["fc_low"], FC_high=FILTER["fc_high"],
                      ORDER=FILTER["order"])
    if spec.get("workflow"):
        _set_workflow(directory, **spec["workflow"])


def _prepare(directory: Path, model, spec: dict, *, observed: Path | None = None, mode: int = 1,
             layout=(1, 1), stf_length: float | None = None) -> None:
    p3b._prepare(directory, model, case=None, observed=observed, mode=mode, layout=layout)
    _apply(directory, spec, stf_length=stf_length)


def _gradient_run(directory: Path, repository_root, binary, mpiexec, *, layout=(1, 1),
                  backend="cpu") -> dict:
    out = p3b._gradient_run(directory, repository_root, binary, mpiexec, layout=layout,
                            backend=backend)
    out["stf"] = (directory / "model" / "inv_stage_1_it_1.stf").read_bytes()
    return out


def _read_stf(raw: bytes, nw: int) -> np.ndarray:
    assert len(raw) == 4 * nw * len(SHOTS)
    return np.frombuffer(raw, "=f4").astype(np.float64).reshape(len(SHOTS), nw)


def _logged_eps(stdout: str) -> list[float]:
    values = [float(m.group(2)) for m in re.finditer(
        r"Exact PSV STF: stage 1 shot (\d+) eps (\S+) receivers", stdout)]
    assert len(values) == len(SHOTS), stdout[-2000:]
    return values


def _filtered(harness_exe: Path, tmp: Path, traces: list[list[float]], tag: str) -> list[list[float]]:
    status, out = _filter(harness_exe, tmp, traces, dt=_dt(), tag=tag, **FILTER)
    assert status == 0
    return out


def _impulse_traces(root: Path, harness_exe: Path, tmp: Path, model, spec: dict, tag: str,
                    repository_root, binary, mpiexec, *, source_type: int = 1) -> dict:
    """g of every shot: receiver traces of F(m; B e_first), MODE 0, QUELLART 3
    (first = 2 for the explosion, 1 for forces; owner decision 2026-12-05)."""
    ns = _ns()
    impulse = [0.0] * ns
    impulse[_first(source_type) - 1] = 1.0
    if spec.get("filtered"):
        impulse = _filtered(harness_exe, tmp, [impulse], f"imp_{tag}")[0]
    d = root / f"impulse_{tag}"
    p3b._prepare(d, model, case=None, mode=0)
    _set_parameters(d, QUELLART=3, SIGNAL_FILE="wavelet/imp")
    _sources(d, source_type)
    for n in range(1, len(SHOTS) + 1):
        _signal_file(d / "wavelet" / f"imp_shot_{n}.dat", impulse)
    result = p3b._run(d, repository_root, binary, mpiexec, gradient=False)
    assert result.returncode == 0, result_summary(result)
    return _stacked(d, "synthetic")


def _sources(directory: Path, source_type: int) -> None:
    (directory / "source.dat").write_text(
        f"{len(SHOTS)}\n" + "".join(f"{x} 0.0 {y} 0.0 13.0 1.0 20.0 {source_type}\n"
                                    for x, y in SHOTS), encoding="ascii")


def _stacked(directory: Path, prefix: str) -> dict:
    ns, ntr = _ns(), len(RECEIVERS)
    out = {}
    for n in range(1, len(SHOTS) + 1):
        rows = []
        for c in ("x", "y"):
            raw = read_su_float_samples(directory / "su" / f"{prefix}_{c}.su.shot{n}", ntr, ns)
            rows.extend(raw[i * ns:(i + 1) * ns] for i in range(ntr))
        out[n] = np.array(rows, dtype=np.float64)
    return out


def _observed(truth: Path, harness_exe: Path, tmp: Path, spec: dict, tag: str) -> dict:
    data = _stacked(truth, "synthetic")
    if spec.get("filtered"):
        data = {n: np.array(_filtered(harness_exe, tmp, [list(r) for r in rows], f"obs_{tag}_{n}"))
                for n, rows in data.items()}
    return data


def _weights(spec: dict, n: int, observed: np.ndarray) -> np.ndarray:
    """W(trace, k) of shot n for the stacked vx/vy traces, from this file's
    own formulas (P-3b contract: window, masks, G1/G2, sample 1, and sample
    NT under TIME_FILT)."""
    ns, dt, ntr = _ns(), _dt(), len(RECEIVERS)
    workflow = {k: (_f32(v) if isinstance(v, float) else v)
                for k, v in spec.get("workflow", {}).items()}
    records = {k: (_f32(v) if isinstance(v, float) else v)
               for k, v in spec.get("records", {}).items()}
    kill_on = spec.get("parameters", {}).get("TRKILL", 0) == 1
    shot = SHOTS[n - 1]
    picks = p3b._picks(shot)
    offsets = [p3b._offset(shot, r) for r in RECEIVERS]

    def sample(trace, k):
        if k == 1 or (spec.get("filtered") and k == ns):
            return 0.0
        if workflow.get("TIME_WIN") != 1:
            return 1.0
        t = k * _f32(dt)
        lo, hi = picks[trace] - workflow["TWIN-"], picks[trace] + workflow["TWIN+"]
        x = t - hi if t > hi else (t - lo if t < lo else 0.0)
        return 1.0 if x == 0.0 else math.exp(-workflow["GAMMA"] * x * x)

    kept = []
    for trace, offset in enumerate(offsets):
        mute = workflow.get("OFFSET_MUTE", 0)
        muted = ((mute == 1 and offset >= workflow["OFFSETC"]) or
                 (mute == 2 and offset <= workflow["OFFSETC"]))
        kept.append(not muted and not (kill_on and p3b.KILL[n - 1][trace] == 1))
    trace_weight = [1.0 if k else 0.0 for k in kept]
    if records.get("DATA_WEIGHT") == 1:
        norms = [math.sqrt(math.fsum((sample(tr, k) * observed[c * ntr + tr][k - 1]) ** 2
                                     for c in (0, 1) for k in range(1, ns + 1)))
                 for tr in range(ntr)]
        peak = max(nm for nm, k in zip(norms, kept) if k)
        floor = records["DATA_WEIGHT_EPS"] * peak
        trace_weight = [1.0 / max(nm, floor) if k else 0.0 for nm, k in zip(norms, kept)]
    w = np.array([[trace_weight[tr] * sample(tr, k) for k in range(1, ns + 1)]
                  for tr in range(ntr)])
    return np.vstack([w, w])


def _estimation_weights(spec: dict, n: int, w: np.ndarray) -> np.ndarray | None:
    offsetc = spec.get("workflow", {}).get("OFFSETC_STF", 0.0)
    if spec["workflow"].get("STF_INV") != 3 or offsetc <= 0.0:
        return None
    shot, ntr = SHOTS[n - 1], len(RECEIVERS)
    use = np.array([p3b._offset(shot, r) < _f32(offsetc) for r in RECEIVERS], dtype=float)
    return w * np.concatenate([use, use])[:, None]


def _first(source_type: int) -> int:
    """First sample of the support: the explosion injects the centred time
    derivative, so its sample 1 is fixed to 0 (owner decision 2026-12-05)."""
    return 2 if source_type == 1 else 1


def _offline_phi(spec: dict, impulse: dict, observed: dict, nw: int, eps=None, v_fixed=None,
                 source_type: int = 1):
    """Sum over shots of D + E with a dense solve over samples first..nw;
    eps (and, for INV_STF = 3, the signal) per shot frozen if given.  The
    signals are returned on the full window 1..nw."""
    first = _first(source_type)
    total, epses, signals = 0.0, [], []
    for n in range(1, len(SHOTS) + 1):
        w = _weights(spec, n, observed[n])
        v, e, dterm, eterm, _ = dense_estimate(
            impulse[n], observed[n], w, nw - first + 1, eps_rel=_f32(EPS_STF),
            eps=None if eps is None else eps[n - 1], w_est=_estimation_weights(spec, n, w),
            v_fixed=None if v_fixed is None else v_fixed[n - 1][first - 1:])
        total += dterm + eterm
        epses.append(e)
        signals.append(np.concatenate([np.zeros(first - 1), v]))
    return total, epses, signals


def _runtime_checks(stdout: str) -> list[float]:
    return [float(x) for x in re.findall(
        r"Exact PSV STF: shot \d+ D_forward \S+ D_estimator \S+ rel (\S+)", stdout)]


@pytest.fixture(scope="module")
def experiment(tmp_path_factory, repository_root, denise_binary, mpiexec):
    root = tmp_path_factory.mktemp("psv_p3c_stf")
    config = _config()
    model = g._reference_model(config)
    truth = root / "truth"
    p3b._prepare(truth, g._target_model(model, config), case=None, mode=0)
    result = p3b._run(truth, repository_root, denise_binary, mpiexec, gradient=False)
    assert result.returncode == 0, result_summary(result)

    def calculate(name, case, candidate=model, layout=(1, 1)):
        d = root / name
        _prepare(d, candidate, CASES[case], observed=truth, layout=layout)
        return _gradient_run(d, repository_root, denise_binary, mpiexec, layout=layout)

    return dict(root=root, model=model, truth=truth, calculate=calculate,
                runs={case: calculate(f"base_{case}", case) for case in CASES})


@pytest.mark.parametrize("case", list(CASES))
def test_objective_matches_the_independent_offline_phi(experiment, harness, tmp_path, case,
                                                       repository_root, denise_binary, mpiexec):
    """A1."""
    e, spec = experiment, CASES[case]
    run = e["runs"][case]
    nw = _nw(None)
    impulse = _impulse_traces(e["root"], harness, tmp_path, e["model"], spec, f"a1_{case}",
                              repository_root, denise_binary, mpiexec)
    observed = _observed(e["truth"], harness, tmp_path, spec, f"a1_{case}")
    phi, epses, signals = _offline_phi(spec, impulse, observed, nw)
    rel = abs(run["objective"] - phi) / phi
    logged = _logged_eps(run["stdout"])
    rel_eps = max(abs(a - b) / b for a, b in zip(logged, epses))
    stf = _read_stf(run["stf"], nw)
    rel_v = max(np.linalg.norm(stf[i] - signals[i]) / np.linalg.norm(signals[i])
                for i in range(len(SHOTS)))
    checks = _runtime_checks(run["stdout"])
    print(f"P3C-A1 {case} Phi={run['objective']:.9e} Phi_ref={phi:.9e} rel={rel:.2e} "
          f"rel_eps={rel_eps:.2e} rel_v={rel_v:.2e} runtime_checks={checks}")
    assert "Exact PSV STF: stage 1 INV_STF" in run["stdout"]
    # Added after the explosion finding (2026-12-05): the offline Phi uses the
    # same impulse construction, so the true forward of B v must agree as well.
    assert len(checks) == len(SHOTS) and max(checks) <= 1e-4, checks
    assert np.all(stf[:, 0] == 0.0)                      # explosion: v(1) = 0
    # Review H2/H3 (2026-12-05): no runtime-check warning; the warning on an
    # unfiltered explosion stage with EPS_STF > 1e-4 appears exactly there.
    assert "WARNING shot" not in run["stdout"]
    assert (UNFILTERED_WARNING in run["stdout"]) == (not spec.get("filtered")), case
    assert rel <= A1_TOLERANCE[bool(spec.get("filtered"))]
    assert rel_eps <= 1e-5
    assert rel_v <= 1e-4


@pytest.mark.parametrize("case", ["plain", "combined", "fixed_offset"])
def test_gradient_matches_central_differences_of_phi(experiment, harness, tmp_path, case,
                                                     repository_root, denise_binary, mpiexec):
    """A2: <grad, dm> of the raw gradient against central differences of the
    offline Phi, eps frozen at the unperturbed model (as S-3)."""
    e, spec = experiment, CASES[case]
    nw = _nw(None)
    direction = g._directions(_config())["surface_joint"]
    grads = {}
    for f in g.PHYSICAL_FIELDS:
        values = array("f")
        values.frombytes(e["runs"][case]["raw"][f])
        grads[f] = values
    analytic = math.fsum(gv * m * w for field, weights in direction.items()
                         for gv, m, w in zip(grads[field], e["model"][field], weights))
    observed = _observed(e["truth"], harness, tmp_path, spec, f"a2_{case}")
    g0 = _impulse_traces(e["root"], harness, tmp_path, e["model"], spec, f"a2_{case}_0",
                         repository_root, denise_binary, mpiexec)
    _, eps0, v0 = _offline_phi(spec, g0, observed, nw)
    fixed = v0 if spec["workflow"].get("STF_INV") == 3 else None
    rows = {}
    for h in FD_EPSILONS:
        phis = []
        for sign in (1, -1):
            gp = _impulse_traces(e["root"], harness, tmp_path,
                                 g._perturb(e["model"], direction, sign * h), spec,
                                 f"a2_{case}_{h}_{sign}", repository_root, denise_binary, mpiexec)
            phis.append(_offline_phi(spec, gp, observed, nw, eps=eps0, v_fixed=fixed)[0])
        rows[h] = (phis[0] - phis[1]) / (2.0 * h)
    curve = {h: abs(analytic - fd) / max(abs(analytic), abs(fd), 1e-30) for h, fd in rows.items()}
    print(f"P3C-A2 {case} analytic={analytic:.6e} fd={json.dumps(rows)} curve={json.dumps(curve)}")
    for h in FD_EPSILONS[1:]:
        assert math.isfinite(rows[h]) and abs(rows[h]) > 1e-14
        assert analytic * rows[h] > 0.0, (case, "wrong sign")
        assert curve[h] <= GRADIENT_TOLERANCE, (case, curve)


def _program_ricker(fc: float, delay: float) -> np.ndarray:
    """QUELLART 1 of src/wavelet.c with tshift = delay, binary32."""
    ns, dt = _ns(), _dt()
    fc32 = np.float32(fc)
    ts = np.float32(1.0) / fc32
    out = []
    for nt in range(1, ns + 1):
        t = np.float32(nt) * np.float32(dt)
        tau = np.float32(math.pi) * (t - np.float32(1.5) * ts - np.float32(delay)) / (np.float32(1.5) * ts)
        out.append(float(np.float32((np.float32(1.0) - np.float32(4.0) * tau * tau)
                                    * np.exp(np.float32(-2.0) * tau * tau))))
    return np.array(out)


def _true_signal() -> np.ndarray:
    """w_true: not a program wavelet (amplitude 1.6, a delayed negative side
    lobe); support within 0.2 s."""
    return 1.6 * _program_ricker(20.0, 0.0) - 0.8 * _program_ricker(20.0, 0.02)


@pytest.mark.parametrize("case,source_type", [("plain", 1), ("plain", 3), ("combined", 1)])
def test_true_model_recovers_the_true_source(experiment, harness, tmp_path, case, source_type,
                                             repository_root, denise_binary, mpiexec):
    """A3: same-solver data from w_true (QUELLART 3) at the true model; B v
    equals B w_true within 1e-3 (S-3 threshold); STF_LENGTH 0.2 s."""
    e, spec = experiment, CASES[case]
    if (case, source_type) in A3_EPS_STF:
        spec = dict(spec, workflow=dict(spec["workflow"], EPS_STF=A3_EPS_STF[(case, source_type)]))
    stf_length = 0.2
    nw = _nw(stf_length)
    w_true = _true_signal()
    assert np.max(np.abs(w_true[nw:])) < 1e-11
    model = g._target_model(e["model"], _config())
    data = e["root"] / f"a3_data_{case}_{source_type}"
    p3b._prepare(data, model, case=None, mode=0)
    _set_parameters(data, QUELLART=3, SIGNAL_FILE="wavelet/true")
    _sources(data, source_type)
    for n in range(1, len(SHOTS) + 1):
        _signal_file(data / "wavelet" / f"true_shot_{n}.dat", list(w_true))
    result = p3b._run(data, repository_root, denise_binary, mpiexec, gradient=False)
    assert result.returncode == 0, result_summary(result)
    d = e["root"] / f"a3_{case}_{source_type}"
    _prepare(d, model, spec, observed=data, stf_length=stf_length)
    _sources(d, source_type)
    run = _gradient_run(d, repository_root, denise_binary, mpiexec)
    stf = _read_stf(run["stf"], nw)
    errors = []
    for n in range(len(SHOTS)):
        v = np.concatenate([stf[n], np.zeros(_ns() - nw)])
        if spec.get("filtered"):
            bv, bw = _filtered(harness, tmp_path, [list(v), list(w_true)], f"a3_{case}_{n}")
            bv, bw = np.array(bv[:-1]), np.array(bw[:-1])    # legacy last sample unfiltered
        else:
            bv, bw = v, w_true
        errors.append(float(np.linalg.norm(bv - bw) / np.linalg.norm(bw)))
    print(f"P3C-A3 {case} type={source_type} EPS_STF={spec['workflow']['EPS_STF']:g} "
          f"rel_L2(Bv, Bw_true)={errors}")
    assert "WARNING shot" not in run["stdout"]
    assert UNFILTERED_WARNING not in run["stdout"]      # 1e-5, a force, or filtered
    assert max(errors) <= RECOVERY_TOLERANCE


def test_decomposition_gives_identical_phi_signal_and_gradient(experiment):
    """A5: estimation on MYID 0 from the gathered global traces."""
    e = experiment
    serial = e["runs"]["combined"]
    distributed = e["calculate"]("combined_2x2", "combined", layout=(2, 2))
    assert distributed["stf"] == serial["stf"]
    assert distributed["objective"] == serial["objective"]
    for f in g.PHYSICAL_FIELDS:
        assert distributed["raw"][f] == serial["raw"][f], f


def test_known_source_prints_no_estimation_line_or_warning(experiment, repository_root,
                                                           denise_binary, mpiexec):
    """Review H2/H3: with INV_STF = 0 (unfiltered explosion, EPS_STF 1e-3 in
    the row) neither an estimation line nor a warning is printed."""
    e = experiment
    d = e["root"] / "known_source"
    _prepare(d, e["model"], dict(workflow=dict(STF_INV=0, EPS_STF=EPS_STF)), observed=e["truth"])
    run = p3b._gradient_run(d, repository_root, denise_binary, mpiexec)
    assert "Exact PSV STF" not in run["stdout"]
    assert not list((d / "model").glob("*.stf"))


def _two_stage(directory: Path, inv_stf: int, offsetc_stf: float = 0.0) -> None:
    lines = (directory / "workflow.inp").read_text(encoding="ascii").splitlines()
    names, values = lines[0].split(), lines[1].split()
    rows = []
    for stage, (filt, fc) in enumerate(((1, 12.0), (1, 20.0)), 1):
        row = list(values)
        for key, value in (("TIME_FILT", filt), ("FC_low", 0.0), ("FC_high", fc), ("ORDER", 4),
                           ("STF_INV", inv_stf), ("EPS_STF", EPS_STF),
                           ("OFFSETC_STF", offsetc_stf)):
            row[names.index(key)] = str(value)
        rows.append(" ".join(row))
    (directory / "workflow.inp").write_text("\n".join([lines[0], *rows]) + "\n", encoding="ascii")


@pytest.mark.parametrize("inv_stf,offsetc_stf", [(1, 0.0), (3, 130.0)])
def test_multi_stage_run_with_estimated_source(experiment, repository_root, denise_binary, mpiexec,
                                               inv_stf, offsetc_stf):
    """A6: two filter stages, two iterations each, line search: accepted
    steps, .stf output per gradient evaluation, solver and runtime-check
    lines; INV_STF = 3 keeps the signal within a stage."""
    e = experiment
    d = e["root"] / f"a6_{inv_stf}"
    _prepare(d, e["model"], CASES["plain"], observed=e["truth"])
    _set_parameters(d, ITERMAX=2)
    _two_stage(d, inv_stf, offsetc_stf)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", "cpu")
        result = run_denise(repository_root=repository_root, case_directory=d,
                            denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                            configuration={"package": "PSV-P-3c"}, timeout_seconds=900.0)
    assert result.returncode == 0, result_summary(result)
    stdout = Path(result.stdout_path).read_text(encoding="utf-8", errors="replace")
    nw = _nw(None)
    signals = {}
    for stage in (1, 2):
        assert f"Exact PSV STF: stage {stage} INV_STF {inv_stf}" in stdout
        for it in (1, 2):
            path = d / "model" / f"inv_stage_{stage}_it_{it}.stf"
            if path.exists():
                signals[(stage, it)] = _read_stf(path.read_bytes(), nw)
    assert (1, 1) in signals and (2, 1) in signals, sorted(signals)
    relres = [float(x) for x in re.findall(r"Exact PSV STF: stage \d+ it \d+ shot \d+ .* relres (\S+)",
                                           stdout)]
    checks = [float(x) for x in re.findall(r"Exact PSV STF: shot \d+ D_forward \S+ D_estimator \S+ rel (\S+)",
                                           stdout)]
    print(f"P3C-A6 INV_STF={inv_stf} files={sorted(signals)} max_relres={max(relres):.2e} "
          f"max_check={max(checks):.2e}")
    assert relres and max(relres) <= 1e-11
    assert checks and max(checks) <= 1e-4
    models = sorted(p.name for p in (d / "model").glob("inv_stage_*_it_*.vs"))
    assert models, "no accepted step"
    if inv_stf == 3:
        for stage in (1, 2):
            if (stage, 2) in signals:
                assert np.array_equal(signals[(stage, 1)], signals[(stage, 2)])


@pytest.mark.parametrize("label,workflow,parameters,records,message", [
    ("inv_stf_2", dict(STF_INV=2), {}, {}, "INV_STF must be 0, 1 or 3"),
    ("eps0", dict(STF_INV=1, EPS_STF=0.0), {}, {}, "INV_STF != 0 requires EPS_STF > 0"),
    ("offsetc_negative", dict(STF_INV=3, EPS_STF=EPS_STF, OFFSETC_STF=-1.0), {}, {},
     "INV_STF != 0 requires EPS_STF > 0"),
    ("offsetc_with_vp", dict(STF_INV=1, EPS_STF=EPS_STF, OFFSETC_STF=100.0), {}, {},
     "OFFSETC_STF = 0 with INV_STF = 1"),
    ("support0", dict(STF_INV=1, EPS_STF=EPS_STF), {}, dict(STF_LENGTH=1e-5),
     "STF_LENGTH (record 134) of at least one sample"),
    ("explosion_one_sample", dict(STF_INV=1, EPS_STF=EPS_STF), {}, dict(STF_LENGTH=0.0004),
     "with an explosion needs STF_LENGTH (record 134) of at least two samples"),
    ("no_trace", dict(STF_INV=3, EPS_STF=EPS_STF, OFFSETC_STF=1.0), {}, {},
     "no trace (or no weight) left for the source estimation"),
    ("moment_tensor", dict(STF_INV=1, EPS_STF=EPS_STF), dict(source_type=5), {},
     "defined for source types 1-4 only"),
])
def test_stf_configuration_fails_closed(experiment, repository_root, denise_binary, mpiexec,
                                        label, workflow, parameters, records, message):
    e = experiment
    d = e["root"] / f"reject_{label}"
    _prepare(d, e["model"], dict(workflow=workflow, records=records), observed=e["truth"])
    if "source_type" in parameters:
        _sources(d, parameters["source_type"])
    result = p3b._run(d, repository_root, denise_binary, mpiexec)
    assert result.returncode != 0, result_summary(result)
    output = (Path(result.stdout_path).read_text(encoding="utf-8", errors="replace") +
              Path(result.stderr_path).read_text(encoding="utf-8", errors="replace"))
    assert message in output, (label, result_summary(result))
