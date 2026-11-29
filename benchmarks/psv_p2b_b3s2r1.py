"""B3-S2-R1 harness of PSV-P-2b (run proposal 2026-11-28, Owner decision 2026-11-28).

This is a thin wrapper around `benchmarks/psv_p2_b3s2.py`, the frozen P-2
harness: the same commands (build-filter, prepare, observe, run, evalcases,
calibration, assess), the same metrics and the same R1-R9 assessment,
with three differences:

- the criteria file is `benchmarks/psv_p2b_criteria.json`;
- the arms are C-R1, D-R1 and X-R1 (case names arm-C, arm-D, arm-X), with
  the settings blocks listed in the criteria entry "arm_settings";
- the source taper uses the legacy records 74-77 named in the criteria
  settings (on this program there are no OPT_TAPER_SRC records).

`prepare` also writes the stage-3 pre-run case `pre-D-stage1` (arm D-R1,
first stage only, all its iterations) and removes the P-2 cases that are
not part of the proposal (`cal-D`, `cpu-four-D`).  No solver is launched by
any command except `run`, which needs an explicit budget and the reference
to the Owner's release.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import psv_p2_b3s2 as base  # noqa: E402

CRITERIA = base.W / "benchmarks" / "psv_p2b_criteria.json"
ARMS = ("C", "D", "X")
PRE_RUN = "pre-D-stage1"
DROPPED = ("cal-D", "cpu-four-D")
_write_case = base.write_case
_run = base.run
_prepare = base.prepare


def _rules():
    return json.loads(CRITERIA.read_text(encoding="utf-8"))


def write_case(directory, rules, *, mode, model, shots_x, backend, arm=None,
               stages=None, iterations=None, stage_source=None):
    """P-2 deck writer, then the P-2b records of the arm (criteria settings)."""
    job = _write_case(directory, rules, mode=mode, model=model, shots_x=shots_x,
                      backend=backend, arm=arm, stages=stages, iterations=iterations,
                      stage_source=stage_source)
    if arm:
        records = base.arm_records(rules, arm)
        path = directory / "denise.inp"
        path.write_text(base.replace_parameters(path.read_text(), records))
    return job


def run(name, wall_seconds, rss_gib, release, segments):
    _run(name, wall_seconds, rss_gib, release, segments)
    path = base.root() / name / "run.json"
    if path.exists():
        info = json.loads(path.read_text())
        info["r1_harness_sha256"] = base.sha(__file__)
        base.save(path, info)


def prepare(models_dir):
    _prepare(models_dir)
    rules = base.load_rules(); r = base.root()
    jobs = json.loads((r / "jobs.json").read_text())
    for name in DROPPED:
        jobs.pop(name, None); shutil.rmtree(r / name, ignore_errors=True)
    jobs[PRE_RUN] = write_case(r / PRE_RUN, rules, mode=1, model=r / "models" / "start-b",
                               shots_x=rules["training_x_m"], backend="cuda", arm="D",
                               stages=rules["stages_hz"][:1], iterations=rules["iterations"])
    jobs[PRE_RUN]["input_sha256"] = base.bindings(r / PRE_RUN)
    base.save(r / "jobs.json", jobs)
    prep = json.loads((r / "preparation.json").read_text())
    prep["r1_harness_sha256"] = base.sha(__file__)
    base.save(r / "preparation.json", prep)


def install():
    """Point the P-2 harness at the P-2b criteria, arms and deck writer."""
    base.CRITERIA = CRITERIA
    base.load_rules.__defaults__ = (CRITERIA,)
    base.ARMS = ARMS
    base.ARM_SETTINGS = {arm: tuple(blocks) for arm, blocks in _rules()["arm_settings"].items()}
    base.write_case = write_case
    base.run = run
    base.prepare = prepare


if __name__ == "__main__":
    install()
    base.main()
