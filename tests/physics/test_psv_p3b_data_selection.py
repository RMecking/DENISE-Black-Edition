"""PSV-P-3b: data selection in the exact visco-PSV FWI (with free surface).

Objective (owner decision 2026-12-03, docs/psv_p3b_data_selection.md):

    J = 1/2 sum_shot sum_{vx,vy} sum_trace sum_k (W (s - B d))^2,
    W = a * w_T(k) * m(trace) * m_k(k),   adjoint source W^2 r.

Evidence (task packet, integration gate):

* the production objective equals an independent offline J_ref computed
  from MODE=0 seismograms with weights from this file's own formulas
  (time window, offset mute, trace kill, G1 trace norm, G2 offset power);
* the raw gradient matches central differences of the production objective
  for every operator alone and for a filtered combination, with the free
  surface (P-3 tolerance 2 %, sign agreement);
* the combination is byte-identical on 1x1 and 2x2 ranks;
* invalid settings fail closed; one stage line names the settings.

CPU against CUDA lives in test_psv_p3b_data_selection_cuda.py.
"""

from __future__ import annotations

import json
import math
from array import array
from pathlib import Path

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.physics.test_m8e2c5_cuda_active_fwi import _set_parameters, _set_workflow
from tests.utilities.fwi_gradient import read_su_float_samples
from tests.utilities.runner import result_summary, run_denise

pytestmark = pytest.mark.integration

GREEN_RELATIVE_ERROR_MAX = 0.02           # P-3 / M7c tolerance
OBJECTIVE_RELATIVE_TOLERANCE = 2e-6       # SH-S2 J_ref tolerance (unfiltered)
FD_EPSILONS = (0.01, 0.005)
SHOTS = ((180.0, 20.0), (240.0, 20.0))    # explosions in row j=2
RECEIVERS = ((100.0, 10.0), (140.0, 20.0), (220.0, 10.0), (260.0, 20.0),
             (300.0, 10.0), (340.0, 20.0), (380.0, 10.0))
KILL = ((0, 0, 1, 0, 0, 0, 0), (0, 0, 0, 0, 0, 1, 0))
TIMEWIN = dict(TIME_WIN=1, GAMMA=400.0, **{"TWIN-": 0.02, "TWIN+": 0.05})

CASES = {
    "timewin": dict(workflow=TIMEWIN),
    "offset": dict(workflow=dict(OFFSET_MUTE=1, OFFSETC=150.0)),
    "trkill": dict(parameters=dict(TRKILL=1)),
    "g1": dict(records=dict(DATA_WEIGHT=1, DATA_WEIGHT_EPS=0.05)),
    "g2": dict(records=dict(DATA_WEIGHT=2, DATA_WEIGHT_POWER=1.0, DATA_WEIGHT_REF=50.0)),
    "combined": dict(workflow=dict(TIMEWIN, OFFSET_MUTE=2, OFFSETC=70.0),
                     parameters=dict(TRKILL=1),
                     records=dict(DATA_WEIGHT=1, DATA_WEIGHT_EPS=0.05), filtered=True),
}
UNFILTERED = [name for name, case in CASES.items() if not case.get("filtered")]


def _config() -> g.Config:
    return g.Config(receivers_m=RECEIVERS)


def _offset(shot, receiver) -> float:
    """binary32 as legacy calc_res (receiver positions are multiples of DH)."""
    f = lambda v: array("f", [v])[0]   # noqa: E731
    dx, dy = f(f(shot[0]) - f(receiver[0])), f(f(shot[1]) - f(receiver[1]))
    return f(math.sqrt(f(f(dx * dx) + f(dy * dy))))


def _f32(value: float) -> float:
    return array("f", [value])[0]


def _picks(shot) -> list[float]:
    """First-arrival picks as written to and read back (binary32) by the program."""
    return [_f32(float(f"{0.02 + _offset(shot, r) / 2900.0:.9g}")) for r in RECEIVERS]


def _prepare(directory: Path, model, *, case: str | None, observed: Path | None = None,
             mode: int = 1, layout=(1, 1)) -> None:
    spec = CASES.get(case, {}) if case else {}
    g._write_case(directory, _config(), model, mode=mode, nprocx=layout[0], nprocy=layout[1],
                  optional=spec.get("records"))
    (directory / "source.dat").write_text(
        f"{len(SHOTS)}\n" + "".join(f"{x} 0.0 {y} 0.0 13.0 1.0 20.0 1\n" for x, y in SHOTS),
        encoding="ascii")
    for n, shot in enumerate(SHOTS, 1):
        (directory / "picked_times" / f"picks_{n}.dat").write_text(
            "".join(f"{p:.9g}\n" for p in _picks(shot)), encoding="ascii")
    (directory / "trace_kill" / "kill.dat").write_text(
        "".join(" ".join(map(str, row)) + "\n" for row in KILL), encoding="ascii")
    _set_parameters(directory, PICKS_FILE="picked_times/picks_", TRKILL_FILE="trace_kill/kill.dat",
                    **spec.get("parameters", {}))
    if spec.get("filtered"):
        _set_workflow(directory, TIME_FILT=1, FC_low=0.0, FC_high=20.0, ORDER=4)
    if spec.get("workflow"):
        _set_workflow(directory, **spec["workflow"])
    if observed is not None:
        for n in range(1, len(SHOTS) + 1):
            for c in ("x", "y"):
                (directory / f"observed_{c}.su.shot{n}").write_bytes(
                    (observed / "su" / f"synthetic_{c}.su.shot{n}").read_bytes())


def _run(directory: Path, repository_root, binary, mpiexec, *, layout=(1, 1), gradient=True,
         backend="cpu"):
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DENISE_PSV_BACKEND", backend)
        if gradient:
            env.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1")
            env.setenv("DENISE_PSV_EXACT_SEGMENTS", "4")
            env.setenv("DENISE_PSV_EXACT_DISTRIBUTED_GRADIENT_ONLY", "1")
            env.setenv("DENISE_CUDA_PSV_EXACT_FWI_REPORT_FILE", str(directory / "cuda.json"))
        result = run_denise(repository_root=repository_root, case_directory=directory,
                            denise_binary=binary, mpiexec=mpiexec, ranks=layout[0] * layout[1],
                            configuration={"package": "PSV-P-3b", "backend": backend},
                            timeout_seconds=300.0)
    return result


def _gradient_run(directory, repository_root, binary, mpiexec, *, layout=(1, 1), backend="cpu"):
    result = _run(directory, repository_root, binary, mpiexec, layout=layout, backend=backend)
    assert result.returncode == 0, result_summary(result)
    if backend == "cuda":
        objective = json.loads((directory / "cuda.json").read_text())["base_objective"]
    else:
        name = ("gradient.segmented_gradient.json" if layout == (1, 1)
                else "gradient.segmented_gradient.rank0.json")
        objective = json.loads((directory / "jacobian" / name).read_text())["global_objective"]
    raw = {f: (directory / "jacobian" / f"gradient.raw.{f}").read_bytes() for f in g.PHYSICAL_FIELDS}
    stdout = Path(result.stdout_path).read_text(encoding="utf-8", errors="replace")
    return {"objective": objective, "raw": raw, "stdout": stdout}


def _seismograms(directory: Path) -> dict:
    config = _config()
    ns = config.samples_per_trace
    return {(n, c): read_su_float_samples(directory / "su" / f"synthetic_{c}.su.shot{n}",
                                          len(RECEIVERS), ns)
            for n in range(1, len(SHOTS) + 1) for c in ("x", "y")}


def _reference_objective(case: str, synthetic: dict, observed: dict) -> float:
    """Independent J_ref = 1/2 sum (W (s - d))^2 of an unfiltered case."""
    spec = CASES[case]
    config = _config()
    ns, dt = config.samples_per_trace, config.dt_s
    workflow = spec.get("workflow", {})
    records = spec.get("records", {})
    kill_on = spec.get("parameters", {}).get("TRKILL", 0) == 1
    f32 = _f32
    workflow = {k: (f32(v) if isinstance(v, float) else v) for k, v in workflow.items()}
    records = {k: (f32(v) if isinstance(v, float) else v) for k, v in records.items()}
    terms = []
    for n, shot in enumerate(SHOTS, 1):
        picks = _picks(shot)
        offsets = [_offset(shot, r) for r in RECEIVERS]

        def sample_weight(trace, k):    # k = 1..ns, physical sample
            if k == 1:
                return 0.0
            if workflow.get("TIME_WIN") != 1:
                return 1.0
            t = k * f32(dt)
            lo, hi = picks[trace] - workflow["TWIN-"], picks[trace] + workflow["TWIN+"]
            d = t - hi if t > hi else (t - lo if t < lo else 0.0)
            return 1.0 if d == 0.0 else math.exp(-workflow["GAMMA"] * d * d)

        kept = []
        for trace, offset in enumerate(offsets):
            mute = workflow.get("OFFSET_MUTE", 0)
            muted = ((mute == 1 and offset >= workflow["OFFSETC"]) or
                     (mute == 2 and offset <= workflow["OFFSETC"]))
            kept.append(not muted and not (kill_on and KILL[n - 1][trace] == 1))
        weight = [1.0 if k else 0.0 for k in kept]
        if records.get("DATA_WEIGHT") == 2:
            ref, power = records["DATA_WEIGHT_REF"], records["DATA_WEIGHT_POWER"]
            weight = [(max(o, ref) / ref) ** power if k else 0.0 for o, k in zip(offsets, kept)]
        if records.get("DATA_WEIGHT") == 1:
            norms = [math.sqrt(math.fsum((sample_weight(tr, k) * observed[(n, c)][tr * ns + k - 1]) ** 2
                                         for c in ("x", "y") for k in range(1, ns + 1)))
                     for tr in range(len(RECEIVERS))]
            peak = max(nm for nm, k in zip(norms, kept) if k)
            floor = records["DATA_WEIGHT_EPS"] * peak
            weight = [1.0 / max(nm, floor) if k else 0.0 for nm, k in zip(norms, kept)]
        for c in ("x", "y"):
            for tr in range(len(RECEIVERS)):
                for k in range(1, ns + 1):
                    r = f32(synthetic[(n, c)][tr * ns + k - 1] - observed[(n, c)][tr * ns + k - 1])
                    w = weight[tr] * sample_weight(tr, k)
                    terms.append((w * r) ** 2)
    return 0.5 * math.fsum(terms)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory, repository_root, denise_binary, mpiexec):
    root = tmp_path_factory.mktemp("psv_p3b_data_selection")
    config = _config()
    model = g._reference_model(config)
    truth = root / "truth"
    _prepare(truth, g._target_model(model, config), case=None, mode=0)
    result = _run(truth, repository_root, denise_binary, mpiexec, gradient=False)
    assert result.returncode == 0, result_summary(result)
    start = root / "start_forward"
    _prepare(start, model, case=None, mode=0)
    result = _run(start, repository_root, denise_binary, mpiexec, gradient=False)
    assert result.returncode == 0, result_summary(result)

    def calculate(name, case, candidate=model, layout=(1, 1)):
        d = root / name
        _prepare(d, candidate, case=case, observed=truth, layout=layout)
        return _gradient_run(d, repository_root, denise_binary, mpiexec, layout=layout)

    return dict(root=root, model=model, truth=truth, start=start, calculate=calculate,
                observed=_seismograms(truth), synthetic=_seismograms(start),
                runs={case: calculate(f"base_{case}", case) for case in CASES})


@pytest.mark.parametrize("case", UNFILTERED)
def test_objective_matches_independent_reference(experiment, case):
    e = experiment
    reference = _reference_objective(case, e["synthetic"], e["observed"])
    production = e["runs"][case]["objective"]
    assert reference > 0.0
    assert math.isclose(production, reference, rel_tol=OBJECTIVE_RELATIVE_TOLERANCE), (
        case, production, reference)


def test_selection_changes_the_objective_and_logs_the_stage(experiment):
    e = experiment
    values = {case: run["objective"] for case, run in e["runs"].items()}
    assert len({round(v, 12) for v in values.values()}) == len(values), values
    for case, run in e["runs"].items():
        lines = [l for l in run["stdout"].splitlines() if "Exact PSV data selection: stage 1" in l]
        assert len(lines) == 1, case
    kept = {case: int(e["runs"][case]["stdout"].split("kept traces ")[1].split()[0])
            for case in CASES}
    total = len(SHOTS) * len(RECEIVERS)
    assert kept["timewin"] == kept["g1"] == kept["g2"] == total
    assert kept["trkill"] == total - 2
    assert 0 < kept["offset"] < total and 0 < kept["combined"] < total


@pytest.mark.parametrize("case", list(CASES))
def test_gradient_matches_central_differences(experiment, case):
    e = experiment
    directions = g._directions(_config())
    names = ["surface_joint"] + (["interior_joint"] if case == "combined" else [])
    report = {}
    grads = {}
    for f in g.PHYSICAL_FIELDS:
        values = array("f")
        values.frombytes(e["runs"][case]["raw"][f])
        grads[f] = values
    for name in names:
        direction = directions[name]
        analytic = math.fsum(gv * m * w for field, weights in direction.items()
                             for gv, m, w in zip(grads[field], e["model"][field], weights))
        rows = []
        for eps in FD_EPSILONS:
            plus = e["calculate"](f"{case}_{name}_{eps}_p", case, g._perturb(e["model"], direction, eps))
            minus = e["calculate"](f"{case}_{name}_{eps}_m", case, g._perturb(e["model"], direction, -eps))
            rows.append((plus["objective"] - minus["objective"]) / (2.0 * eps))
        fd = math.fsum(rows) / 2.0
        spread = abs(rows[1] - rows[0]) / max(abs(rows[0]), abs(rows[1]), 1e-30)
        error = abs(analytic - fd) / max(abs(analytic), abs(fd), 1e-30)
        report[name] = dict(fd=fd, analytic=analytic, rows=rows, spread=spread, relative_error=error)
        assert math.isfinite(fd) and abs(fd) > 1e-14, (case, name)
        assert spread <= GREEN_RELATIVE_ERROR_MAX, (case, name, rows)
        assert analytic * fd > 0.0, (case, name, "wrong sign")
        assert error <= GREEN_RELATIVE_ERROR_MAX, (case, name, report[name])
    print("PSV-P-3b gradient", case, json.dumps(report, sort_keys=True))


def test_combined_selection_is_byte_identical_on_2x2(experiment):
    e = experiment
    serial = e["runs"]["combined"]
    distributed = e["calculate"]("combined_2x2", "combined", layout=(2, 2))
    for f in g.PHYSICAL_FIELDS:
        assert distributed["raw"][f] == serial["raw"][f], f
    assert math.isclose(distributed["objective"], serial["objective"], rel_tol=1e-12)


@pytest.mark.parametrize("label,workflow,parameters,records,message", [
    ("timewin2", dict(TIME_WIN=2), {}, {}, "TIMEWIN must be 0 or 1"),
    ("normalize", dict(NORMALIZE=1), {}, {}, "transformed/weighted residuals are not qualified"),
    ("offsetc0", dict(OFFSET_MUTE=1, OFFSETC=0.0), {}, {}, "OFFSET_MUTE requires OFFSETC > 0"),
    ("weight3", {}, {}, dict(DATA_WEIGHT=3), "record 171 DATA_WEIGHT must be 0, 1 or 2"),
    ("eps0", {}, {}, dict(DATA_WEIGHT=1, DATA_WEIGHT_EPS=0.0), "DATA_WEIGHT=1 requires 0 < DATA_WEIGHT_EPS"),
    ("ref0", {}, {}, dict(DATA_WEIGHT=2, DATA_WEIGHT_POWER=1.0, DATA_WEIGHT_REF=0.0),
     "DATA_WEIGHT=2 requires DATA_WEIGHT_REF"),
    ("g2_overflow", {}, {}, dict(DATA_WEIGHT=2, DATA_WEIGHT_POWER=4.0, DATA_WEIGHT_REF=1e-10),
     "weighted residual W^2 r is not finite"),
    ("weight_text", {}, {}, dict(DATA_WEIGHT="G1"), "record 171 DATA_WEIGHT is not a number"),
    ("all_muted", dict(OFFSET_MUTE=1, OFFSETC=1.0), {}, {}, "removes every trace of the stage"),
    ("readrec2_mute", dict(OFFSET_MUTE=1, OFFSETC=150.0), dict(READREC=2), {},
     "OFFSET_MUTE and TRKILL are not qualified with READREC=2"),
    ("missing_picks", dict(TIME_WIN=1), dict(PICKS_FILE="picked_times/absent_"), {},
     "pick file PICKS_FILE<shot>.dat could not be opened"),
    ("short_kill", {}, dict(TRKILL=1, TRKILL_FILE="trace_kill/short.dat"), {},
     "TRKILL_FILE needs NSRC x NTR values 0 or 1"),
])
def test_invalid_selection_fails_closed(experiment, repository_root, denise_binary, mpiexec,
                                        label, workflow, parameters, records, message):
    e = experiment
    d = e["root"] / f"reject_{label}"
    _prepare(d, e["model"], case=None, observed=e["truth"])
    (d / "trace_kill" / "short.dat").write_text("0 0 0\n", encoding="ascii")
    if records:
        text = (d / "denise.inp").read_text(encoding="ascii")
        for key, value in records.items():
            lines = [l for l in text.splitlines() if l.split("=", 1)[0].strip() == key]
            assert len(lines) == 1, key
            text = text.replace(lines[0], f"{key} ={value}")
        (d / "denise.inp").write_text(text, encoding="ascii")
    if parameters:
        _set_parameters(d, **parameters)
    if workflow:
        _set_workflow(d, **workflow)
    result = _run(d, repository_root, denise_binary, mpiexec)
    assert result.returncode != 0, result_summary(result)
    output = (Path(result.stdout_path).read_text(encoding="utf-8", errors="replace") +
              Path(result.stderr_path).read_text(encoding="utf-8", errors="replace"))
    assert message in output, (label, result_summary(result))


RECORD_NAMES = {170: "FREE_SURF_EXACT", 171: "DATA_WEIGHT", 172: "DATA_WEIGHT_EPS",
                173: "DATA_WEIGHT_POWER"}


def _deck_ending_after(directory: Path, record: int, newline: str, *, final_newline: bool = True,
                       extra: tuple[str, ...] = ()) -> None:
    """Cut denise.inp after ``record``, append the ``extra`` lines, and write
    it with ``newline`` line ends, with or without a final one."""
    lines = (directory / "denise.inp").read_text(encoding="ascii").splitlines()
    prefix = f"{RECORD_NAMES[record]} ="
    index = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    assert len(index) == 1, record
    lines = lines[:index[0] + 1] + list(extra)
    text = newline.join(lines) + (newline if final_newline else "")
    (directory / "denise.inp").write_bytes(text.encode("ascii"))


@pytest.mark.parametrize("record,newline,final_newline,extra", [
    *[(r, n, True, ()) for r in (170, 171, 172, 173) for n in ("\n", "\r\n")],
    (170, "\n", False, ()), (173, "\r\n", False, ()),
    (170, "\n", True, ("",)),                 # trailing empty line
    (171, "\r\n", True, (" \t", "")),         # trailing white-space lines
    (170, "\n", True, ("# end",)),            # closing comment line (delta review 3)
])
def test_deck_ending_before_record_174_keeps_the_defaults(experiment, repository_root, denise_binary,
                                                          mpiexec, record, newline, final_newline, extra):
    """Delta-review finding: records 171-174 are optional.  A deck that ends
    after record 170-173 (LF, CRLF, no final newline, or trailing white
    space) starts and gives the forward seismograms of the full deck."""
    e = experiment
    label = ({"\n": "lf", "\r\n": "crlf"}[newline] + ("" if final_newline else "_nonl")
             + (f"_ws{len(extra)}" if extra else "")
             + "".join(ch if ch.isalnum() else "_" for ch in "|".join(extra)))
    d = e["root"] / f"deck_end_{record}_{label}"
    _prepare(d, e["model"], case=None, mode=0)
    _deck_ending_after(d, record, newline, final_newline=final_newline, extra=extra)
    result = _run(d, repository_root, denise_binary, mpiexec, gradient=False)
    assert result.returncode == 0, result_summary(result)
    names = sorted(p.name for p in (e["start"] / "su").iterdir())
    assert names
    for name in names:
        assert (d / "su" / name).read_bytes() == (e["start"] / "su" / name).read_bytes(), name


@pytest.mark.parametrize("record,line,final_newline,message", [
    *[(170, text, nl, "record 171 DATA_WEIGHT is not a number")
      for text in ("DATA_WEIGHT =G1", "=", "1") for nl in (True, False)],
    (173, "1", True, "record 174 DATA_WEIGHT_REF is not a number"),
    (173, "=", False, "record 174 DATA_WEIGHT_REF is not a number"),
    # documented limit (owner decision 2026-12-04): rejected with a hint
    (170, " X =0", True, "record 171 DATA_WEIGHT is not a number (check the value; a line after "
                         "record 170 must not be indented with a one-character name)"),
])
def test_present_non_numeric_last_record_is_rejected(experiment, repository_root, denise_binary,
                                                     mpiexec, record, line, final_newline, message):
    """A present last line that is not ``NAME =number`` is rejected, also a
    single character (delta review 2)."""
    e = experiment
    d = e["root"] / f"deck_end_bad_{record}_{len(line)}{line[0] == '='}_{int(final_newline)}"
    _prepare(d, e["model"], case=None, mode=0)
    _deck_ending_after(d, record, "\n", final_newline=final_newline, extra=(line,))
    result = _run(d, repository_root, denise_binary, mpiexec, gradient=False)
    assert result.returncode != 0, result_summary(result)
    output = (Path(result.stdout_path).read_text(encoding="utf-8", errors="replace") +
              Path(result.stderr_path).read_text(encoding="utf-8", errors="replace"))
    assert message in output, result_summary(result)


def test_single_unfiltered_shot_ignores_the_testshot_selection(experiment, repository_root,
                                                               denise_binary, mpiexec):
    """Review finding 1: with a data selection, an unfiltered single shot is
    always in J, as in the line search, so J and the adjoint source agree
    whatever TESTSHOTS says."""
    e = experiment
    runs = {}
    for name, testshots in (("included", "1,1,1"), ("excluded", "2,2,1")):
        d = e["root"] / f"single_shot_{name}"
        _prepare(d, e["model"], case="timewin", observed=e["truth"])
        (d / "source.dat").write_text(f"1\n{SHOTS[0][0]} 0.0 {SHOTS[0][1]} 0.0 13.0 1.0 20.0 1\n",
                                      encoding="ascii")
        _set_parameters(d, TESTSHOTS=testshots)
        runs[name] = _gradient_run(d, repository_root, denise_binary, mpiexec)
    assert runs["included"]["objective"] > 0.0
    assert runs["excluded"]["objective"] == runs["included"]["objective"]
    for f in g.PHYSICAL_FIELDS:
        assert runs["excluded"]["raw"][f] == runs["included"]["raw"][f], f


def test_acoustic_fwi_keeps_its_own_residual(experiment, repository_root, denise_binary, mpiexec):
    """Review finding 2: FWI_AC shares calc_res_PSV; with TIMEWIN=1 it must
    keep the historical residual and never enter the P-3b selection."""
    e = experiment
    truth, fwi = e["root"] / "acoustic_truth", e["root"] / "acoustic_fwi"
    _prepare(truth, g._target_model(e["model"], _config()), case=None, mode=0)
    _prepare(fwi, e["model"], case="timewin")
    for d, extra in ((truth, {}), (fwi, dict(QUELLTYPB=4))):
        text = (d / "denise.inp").read_text(encoding="ascii")
        (d / "denise.inp").write_text(text.replace("FREE_SURF_EXACT =1", "FREE_SURF_EXACT =0"),
                                      encoding="ascii")
        _set_parameters(d, PHYSICS=2, SEISMO=2, SEIS_FILE_P="su/synthetic_p.su", **extra)
    result = _run(truth, repository_root, denise_binary, mpiexec, gradient=False)
    assert result.returncode == 0, result_summary(result)
    for n in range(1, len(SHOTS) + 1):
        (fwi / f"observed_p.su.shot{n}").write_bytes(
            (truth / "su" / f"synthetic_p.su.shot{n}").read_bytes())
    result = _run(fwi, repository_root, denise_binary, mpiexec, gradient=False)
    assert result.returncode == 0, result_summary(result)
    assert "Exact PSV data selection" not in Path(result.stdout_path).read_text(
        encoding="utf-8", errors="replace")
