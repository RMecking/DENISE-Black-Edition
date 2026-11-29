"""PSV-P-2b: decks of the B3-S2-R1 harness (no solver run).

The expected records are written down from the Owner decision of
2026-11-28 (run proposal, section 5), not read from the criteria file."""
from __future__ import annotations
import importlib
import json
import sys
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))


@pytest.fixture(scope="module")
def harness():
    base = importlib.import_module("psv_p2_b3s2")
    saved = dict(CRITERIA=base.CRITERIA, defaults=base.load_rules.__defaults__, ARMS=base.ARMS,
                 ARM_SETTINGS=base.ARM_SETTINGS, write_case=base.write_case, run=base.run,
                 prepare=base.prepare)
    r1 = importlib.import_module("psv_p2b_b3s2r1")
    r1.install()
    yield base, r1
    base.CRITERIA = saved["CRITERIA"]; base.load_rules.__defaults__ = saved["defaults"]
    base.ARMS = saved["ARMS"]; base.ARM_SETTINGS = saved["ARM_SETTINGS"]
    base.write_case = saved["write_case"]; base.run = saved["run"]; base.prepare = saved["prepare"]


def deck(path: Path) -> dict:
    values = {}
    for line in (path / "denise.inp").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            left, right = line.rsplit("=", 1)
            values[base_name(left.strip())] = right.strip()
    return values


def base_name(left):
    if left.endswith(")") and "(" in left:
        return left[left.rindex("(") + 1:-1]
    return left


COMMON = dict(SWS_TAPER_CIRCULAR_PER_SHOT=1, SRTSHAPE=3, SRTRADIUS=200.0, FILTSIZE=0,
              OPT_PRECOND=2, OPT_PRECOND_EPS=0.005, OPT_STEP_SCALING=3, OPT_BOUNDS=1)
LBFGS = dict(OPT_LBFGS=1, OPT_LBFGS_M=5)


@pytest.mark.parametrize("arm,lbfgs", [("C", False), ("D", True), ("X", True)])
def test_arm_decks_carry_the_decided_records(harness, tmp_path, arm, lbfgs):
    base, r1 = harness
    rules = base.load_rules()
    assert rules["limits"] == {"vp": [1400.0, 5000.0], "vs": [350.0, 3000.0],
                               "rho": [1000.0, 3000.0]}
    model = tmp_path / "model"; model.mkdir()
    for field in base.FIELDS:
        (model / f"model.{field}").write_bytes(b"\0" * 4)
    base.write_case(tmp_path / "case", rules, mode=1, model=model,
                    shots_x=rules["training_x_m"], backend="cuda", arm=arm)
    d = deck(tmp_path / "case")
    expected = dict(COMMON, STEPMAX=12, **(LBFGS if lbfgs else dict(OPT_LBFGS=0)))
    for key, value in expected.items():
        assert float(d[key]) == float(value), (arm, key, d[key])
    for key, value in dict(VPLOWERLIM=1400.0, VPUPPERLIM=5000.0, VSLOWERLIM=350.0,
                           VSUPPERLIM=3000.0).items():
        assert float(d[key]) == value, key
    assert "OPT_TAPER_SRC" not in (tmp_path / "case" / "denise.inp").read_text()
    rows = (tmp_path / "case" / "workflow.inp").read_text().splitlines()
    assert len(rows) == 1 + len(rules["stages_hz"])


def test_unchanged_reconstruction_criteria(harness):
    base, r1 = harness
    new = json.loads(r1.CRITERIA.read_text())
    old = json.loads((REPO / "benchmarks/psv_p2_criteria.json").read_text())
    for key in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R9", "amendment_rev_2",
                "amendment_rev_3", "amendment_rev_4", "amendment_rev_5"):
        assert new["reconstruction_b3s2"][key] == old["reconstruction_b3s2"][key], key
    for key in ("grid", "model_sha256", "source_sha256", "acquisition", "physics"):
        assert new["b3s2"][key] == old["b3s2"][key], key
    for key in ("stages_hz", "filter_order", "iterations_per_stage", "eps_scale", "scalefac"):
        assert new["b3s2"]["inversion"][key] == old["b3s2"]["inversion"][key], key
    assert new["evaluation"] == old["evaluation"]
    # rev 2 of the P-2b criteria (Owner decision 2026-11-28): STEPMAX 12 instead of 6
    assert old["b3s2"]["inversion"]["stepmax"] == 6 and new["b3s2"]["inversion"]["stepmax"] == 12
    assert set(base.ARMS) == {"C", "D", "X"}


def test_prepare_adds_the_pre_run_and_drops_the_p2_extras(harness, tmp_path, monkeypatch):
    """prepare calls the P-2 preparation once (not itself), then writes the
    stage-3 pre-run case and removes cal-D and cpu-four-D."""
    base, r1 = harness
    assert base.prepare is r1.prepare and r1._prepare is not r1.prepare
    root = tmp_path / "root"; monkeypatch.setenv("DENISE_P2_B3S2_ROOT", str(root))
    calls = []

    def p2_prepare(models_dir):
        calls.append(models_dir)
        (root / "models" / "start-b").mkdir(parents=True)
        for field in base.FIELDS:
            (root / "models" / "start-b" / f"model.{field}").write_bytes(b"\0" * 4)
        for name in ("cal-D", "cpu-four-D"):
            (root / name).mkdir()
        base.save(root / "jobs.json", {"cal-D": {}, "cpu-four-D": {}, "arm-D": {}})
        base.save(root / "preparation.json", {})
    monkeypatch.setattr(r1, "_prepare", p2_prepare)
    r1.prepare("models-dir")
    assert calls == ["models-dir"]
    jobs = json.loads((root / "jobs.json").read_text())
    assert set(jobs) == {"arm-D", r1.PRE_RUN}
    assert not (root / "cal-D").exists() and not (root / "cpu-four-D").exists()
    pre = jobs[r1.PRE_RUN]
    rules = base.load_rules()
    assert pre["arm"] == "D" and pre["stages_hz"] == list(rules["stages_hz"][:1])
    assert pre["iterations"] == rules["iterations"] and pre["mode"] == 1
    assert float(deck(root / r1.PRE_RUN)["OPT_LBFGS"]) == 1.0
    assert "r1_harness_sha256" in json.loads((root / "preparation.json").read_text())
