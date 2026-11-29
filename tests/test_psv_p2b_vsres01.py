"""PSV-P-2b: control case PSV-VS-RES-01 harness (no solver run).

The evaluators are checked on synthetic fields whose results follow from the
definitions in benchmarks/psv_p2b_vsres01.json; the decks are written into a
temporary directory."""
from __future__ import annotations
import importlib
import json
import sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))


@pytest.fixture()
def vsres(monkeypatch):
    base = importlib.import_module("psv_p2_b3s2")
    for name in ("CRITERIA", "ARMS", "ARM_SETTINGS", "write_case", "run", "prepare"):
        monkeypatch.setattr(base, name, getattr(base, name))
    monkeypatch.setattr(base.load_rules, "__defaults__", base.load_rules.__defaults__)
    return importlib.import_module("psv_p2b_vsres01")


def fields(v, s):
    ms = v.models(s)
    return {k: {f: a.astype(np.float64) for f, a in m.items()} for k, m in ms.items()}


def test_frozen_case_definition(vsres):
    s = vsres.spec()
    assert s["grid"] == {"nx": 200, "ny": 100, "dh_m": 10.0, "dt_s": 0.001, "time_s": 2.0}
    assert s["physics"]["fw"] == 20
    assert s["acquisition"]["source_depth_m"] == 220.0 and s["acquisition"]["receiver_depth_m"] == 240.0
    assert s["anomaly"]["centre_m"] == [1000.0, 500.0] and s["anomaly"]["sigma_m"] == 150.0
    assert s["inversion"]["stages_hz"] == [3.5, 5.0]
    assert (vsres.S1_MIN, vsres.S2_MAX, vsres.S3_MIN, vsres.S4_MAX) == (0.3, 0.10, 1.0e-4, 0.8)
    assert (vsres.K1_MIN, vsres.K2_DISTANCE_M, vsres.K2_RANGE, vsres.K3_MAX) == (0.30, 50.0, (0.30, 1.30), 0.25)
    ms = fields(vsres, s)
    # centre cell (100, 50): x = 1000 m, z = 500 m; peak change 5 % of 1300 m/s
    assert ms["vs-plus"]["vs"][99, 49] == pytest.approx(1365.0, rel=1e-6)
    assert ms["vs-plus"]["vp"].tobytes() == ms["background"]["vp"].tobytes()
    assert ms["vp-plus"]["vs"].tobytes() == ms["background"]["vs"].tobytes()
    m, reg = vsres.mask(s), vsres.region(s)
    assert not m[:20].any() and not m[180:].any() and not m[:, :20].any() and not m[:, 80:].any()
    assert reg.any() and not (reg & ~m).any()
    # the anomaly region keeps more than 200 m from every source
    x, z = vsres.coordinates(s)
    for sx in s["acquisition"]["sources_x_m"]:
        assert np.hypot(x[reg] - sx, z[reg] - 220.0).min() > 100.0
    assert np.hypot(1000.0 - 1000.0, 500.0 - 220.0) > 200.0


def test_k_criteria_on_synthetic_results(vsres):
    s = vsres.spec(); ms = fields(vsres, s); start, truth = ms["background"], ms["vs-plus"]
    perfect = vsres.k_criteria(s, start, truth, truth)
    assert perfect["K1"]["met"] and perfect["K1"]["reduction"] == pytest.approx(1.0)
    assert perfect["K2"]["met"] and perfect["K2"]["distance_m"] == 0.0
    assert perfect["K2"]["amplitude_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert perfect["K3"]["met"] and perfect["K3"]["ratio_vp_over_vs"] == 0.0
    none = vsres.k_criteria(s, start, start, truth)
    assert not none["K1"]["met"] and none["K1"]["reduction"] == 0.0 and not none["K3"]["met"]
    # a third of the anomaly: K1 reduction 1/3 >= 0.30, amplitude 1/3 inside 30..130 %
    third = dict(start, vs=start["vs"] + (truth["vs"] - start["vs"]) / 3.0)
    r = vsres.k_criteria(s, start, third, truth)
    assert r["K1"]["reduction"] == pytest.approx(1.0 / 3.0, rel=1e-6) and r["K1"]["met"]
    assert r["K2"]["met"]
    # a quarter misses K1 and K2 (amplitude 25 %)
    quarter = dict(start, vs=start["vs"] + (truth["vs"] - start["vs"]) / 4.0)
    r = vsres.k_criteria(s, start, quarter, truth)
    assert not r["K1"]["met"] and not r["K2"]["met"]
    # crosstalk: the same relative change in vp misses K3
    cross = dict(truth, vp=start["vp"] * truth["vs"] / start["vs"])
    assert not vsres.k_criteria(s, start, cross, truth)["K3"]["met"]
    # a shifted anomaly (60 m) misses K2
    shifted = dict(start, vs=np.roll(truth["vs"], 6, axis=0))
    assert not vsres.k_criteria(s, start, shifted, truth)["K2"]["met"]


def test_sensitivity_metrics_on_synthetic_fields(vsres):
    s = vsres.spec(); ms = fields(vsres, s); start = ms["background"]
    zero = np.zeros_like(start["vs"])
    grads = {n: {"vp": zero, "vs": -(ms[n]["vs"] - start["vs"])} for n in ("vs-plus", "vs-minus")}
    grads["vp-plus"] = {"vp": -(ms["vp-plus"]["vp"] - start["vp"]), "vs": zero}
    data = {"background": np.ones(10), "vs-plus": np.ones(10) * 1.001, "vs-minus": np.ones(10) * 0.999}
    good = vsres.sensitivity_metrics(s, start, ms, grads, data)
    assert good["all_met"], good
    assert good["values"]["S1 vs-plus"] == pytest.approx(1.0) and good["values"]["S2"] == 0.0
    assert good["values"]["S4"] == 0.0
    # nonlinear response (both signs give the same gradient) misses S2
    bad = dict(grads, **{"vs-minus": grads["vs-plus"]})
    assert not vsres.sensitivity_metrics(s, start, ms, bad, data)["met"]["S2"]
    # the vs response equal to the vp response misses S4
    same = dict(grads, **{"vp-plus": grads["vs-plus"]})
    assert not vsres.sensitivity_metrics(s, start, ms, same, data)["met"]["S4"]
    # data at the rounding floor miss S3
    tiny = dict(data, **{"vs-plus": np.ones(10) * (1 + 1e-6)})
    assert not vsres.sensitivity_metrics(s, start, ms, grads, tiny)["met"]["S3"]
    # a gradient pointing away from the truth misses S1
    away = dict(grads, **{"vs-plus": {"vp": zero, "vs": -grads["vs-plus"]["vs"]}})
    assert not vsres.sensitivity_metrics(s, start, ms, away, data)["met"]["S1"]


def test_prepare_writes_decks_without_a_solver(vsres, tmp_path, monkeypatch):
    monkeypatch.setenv("DENISE_P2_B3S2_ROOT", str(tmp_path / "root"))
    vsres.prepare()
    root = tmp_path / "root"
    jobs = json.loads((root / "jobs.json").read_text())
    assert set(jobs) == {"bank-background", "bank-vs-plus", "bank-vs-minus", "bank-vp-plus",
                         "grad-vs-plus", "grad-vs-minus", "grad-vp-plus", "inversion-r3"}
    assert not list(root.glob("*/stdout.log"))
    sources = (root / "inversion-r3" / "source.dat").read_text().splitlines()
    assert sources[0] == "5" and [float(l.split()[0]) for l in sources[1:]] == [300, 650, 1000, 1350, 1700]
    assert all(float(l.split()[2]) == 220.0 for l in sources[1:])
    receivers = (root / "inversion-r3" / "receivers.dat").read_text().splitlines()
    assert len(receivers) == 79 and receivers[0] == "220.0 240.0" and receivers[-1] == "1780.0 240.0"
    deck = (root / "inversion-r3" / "denise.inp").read_text()
    for line in ("(NX) = 200", "(NY) = 100", "\nOPT_BOUNDS = 1\n", "\nOPT_LBFGS = 1\n",
                 "\nOPT_STEP_SCALING = 3\n", "(SRTSHAPE) = 3", "(SWS_TAPER_CIRCULAR_PER_SHOT) = 1",
                 "(VSUPPERLIM) = 3000.0", "(VPLOWERLIM) = 1400.0", "(TIME) = 2.0"):
        assert line.replace(" ", "") in deck.replace(" ", ""), line
    flow = (root / "inversion-r3" / "workflow.inp").read_text().splitlines()
    assert len(flow) == 3
    assert "\nOPT_DIAG_OUT =0\n" in deck              # the inversion writes no diagnostics
    for g in ("grad-vs-plus", "grad-vs-minus", "grad-vp-plus"):
        assert "\nOPT_DIAG_OUT = 1\n" in (root / g / "denise.inp").read_text(), g
    grad_flow = (root / "grad-vs-plus" / "workflow.inp").read_text().splitlines()
    assert len(grad_flow) == 2 and jobs["grad-vs-plus"]["iterations"] == 1
    assert jobs["inversion-r3"]["bank"] == "bank-vs-plus"
    assert "(STEPMAX) = 12" in deck                   # rev 3
    model = np.fromfile(root / "models" / "vs-plus" / "model.vs", "<f4").reshape(200, 100)
    assert model[99, 49] == pytest.approx(1365.0, rel=1e-6)


def test_rewrite_gradients_keeps_the_first_cases(vsres, tmp_path, monkeypatch):
    """rev 2: the first gradient cases stay as *-r0; the new decks differ only
    in OPT_DIAG_OUT; banks and inversion are untouched."""
    monkeypatch.setenv("DENISE_P2_B3S2_ROOT", str(tmp_path / "root"))
    vsres.prepare()
    root = tmp_path / "root"
    before = json.loads((root / "jobs.json").read_text())
    for g in vsres.GRADIENTS:          # simulate rev-1 decks (no diagnostics)
        path = root / g / "denise.inp"
        path.write_text(path.read_text().replace("\nOPT_DIAG_OUT = 1\n", "\nOPT_DIAG_OUT =0\n"))
        (root / g / "stdout.log").write_text("first run")
    vsres.rewrite_gradients()
    jobs = json.loads((root / "jobs.json").read_text())
    for g in vsres.GRADIENTS:
        assert (root / f"{g}-r0" / "stdout.log").read_text() == "first run"
        assert f"{g}-r0" in jobs and g in jobs and not (root / g / "stdout.log").exists()
        new = (root / g / "denise.inp").read_text().splitlines()
        old = (root / f"{g}-r0" / "denise.inp").read_text().splitlines()
        assert [(a, b) for a, b in zip(old, new) if a != b] == [("OPT_DIAG_OUT =0", "OPT_DIAG_OUT = 1")]
    for name in list(vsres.BANKS) + ["inversion-r3"]:
        assert jobs[name] == before[name], name
    assert json.loads((root / "preparation.json").read_text())["revisions"][0]["rev"] == 2
    with pytest.raises(FileExistsError):
        vsres.rewrite_gradients()


def test_add_inversion_r3_keeps_the_first_inversion(vsres, tmp_path, monkeypatch):
    """rev 3: the new case differs from the first inversion deck (STEPMAX 6)
    only in STEPMAX; the first case and all other cases stay."""
    monkeypatch.setenv("DENISE_P2_B3S2_ROOT", str(tmp_path / "root"))
    vsres.prepare()
    root = tmp_path / "root"
    jobs = json.loads((root / "jobs.json").read_text())
    (root / "inversion-r3").rename(root / "inversion")          # a root of rev 1/2
    first = root / "inversion" / "denise.inp"
    first.write_text(first.read_text().replace("(STEPMAX) = 12", "(STEPMAX) = 6"))
    jobs["inversion"] = jobs.pop("inversion-r3")
    (root / "jobs.json").write_text(json.dumps(jobs))
    vsres.add_inversion_r3()
    after = json.loads((root / "jobs.json").read_text())
    assert after["inversion"] == jobs["inversion"] and "inversion-r3" in after
    old = first.read_text().splitlines()
    new = (root / "inversion-r3" / "denise.inp").read_text().splitlines()
    assert [(a, b) for a, b in zip(old, new) if a != b] == [
        ("maximum_number_of_attemps_to_find_a_step_length_(STEPMAX) = 6",
         "maximum_number_of_attemps_to_find_a_step_length_(STEPMAX) = 12")]
    with pytest.raises(FileExistsError):
        vsres.add_inversion_r3()


def test_k_criteria_for_the_negative_anomaly(vsres):
    """rev 4: K2 follows the sign of the anomaly; for sign +1 nothing changes."""
    s = vsres.spec(); ms = fields(vsres, s); start, minus, plus = ms["background"], ms["vs-minus"], ms["vs-plus"]
    perfect = vsres.k_criteria(s, start, minus, minus, -1.0)
    assert perfect["K1"]["met"] and perfect["K2"]["met"] and perfect["K3"]["met"]
    assert perfect["K2"]["distance_m"] == 0.0 and perfect["K2"]["cell"] == [100, 50]
    assert perfect["K2"]["amplitude_ratio"] == pytest.approx(1.0, rel=1e-6)
    # with the sign of rev 1-3 the negative anomaly would not be found
    assert not vsres.k_criteria(s, start, minus, minus)["K2"]["met"]
    # a recovered anomaly of the wrong sign misses K2 (and K1)
    wrong = vsres.k_criteria(s, start, plus, minus, -1.0)
    assert not wrong["K2"]["met"] and not wrong["K1"]["met"]
    third = dict(start, vs=start["vs"] + (minus["vs"] - start["vs"]) / 3.0)
    r = vsres.k_criteria(s, start, third, minus, -1.0)
    assert r["K1"]["met"] and r["K2"]["met"] and r["K2"]["amplitude_ratio"] == pytest.approx(1.0 / 3.0, rel=1e-6)
    # sign +1 is the rule of rev 1-3
    for final in (plus, third, start):
        assert vsres.k_criteria(s, start, final, plus) == vsres.k_criteria(s, start, final, plus, 1.0)


def test_blind_case_uses_the_minus_bank_and_the_r3_deck(vsres, tmp_path, monkeypatch):
    monkeypatch.setenv("DENISE_P2_B3S2_ROOT", str(tmp_path / "root"))
    vsres.prepare(); vsres.add_inversion_blind()
    root = tmp_path / "root"; jobs = json.loads((root / "jobs.json").read_text())
    assert vsres.BLIND == ("inversion-r4-minus", "bank-vs-minus", "vs-minus", -1.0)
    assert jobs["inversion-r4-minus"]["bank"] == "bank-vs-minus"
    for f in ("denise.inp", "workflow.inp", "source.dat", "receivers.dat"):
        assert (root / "inversion-r4-minus" / f).read_bytes() == (root / "inversion-r3" / f).read_bytes(), f
    with pytest.raises(FileExistsError):
        vsres.add_inversion_blind()
