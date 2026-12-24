"""S6-STARTMODELL-01: tests of the start-model tool (contract docs/s6_startmodell_01_contract.md).

Synthetic cases only.  The full reference R1 runs with the ``extended`` marker.
Note: the hosted non-physics CI step selects ``-m 'not integration'`` only, so the
``extended`` R1 tests run there too (they build the C kernel with gcc; about
2.5 minutes for this file).  Excluding them there would be a CI decision, not a
change of these tests.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from tools.denise_case.model_io import read_grid, write_grid
from tools.denise_tomo import core, eikonal, reference
from tools.denise_tomo.check import check, trace_measures
from tools.denise_tomo.core import (ConfigError, _constant_de, fd_onsets, build, gradient_times, invert,
                                    write_invert_outputs)
from tools.denise_tomo.mask import check_mask, depth_below_terrain
from tools.denise_tomo.picks import PickError, read_denise_picks, read_seissorc_csv
from tools.denise_tomo.rays import CoarseGrid, sensitivity


def _compiler():
    import os
    return os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")


@pytest.fixture(scope="module")
def c_kernel(tmp_path_factory):
    if not _compiler():
        pytest.skip("no C compiler on this machine; the NumPy kernel is tested alone")
    import os
    lib = tmp_path_factory.mktemp("kernel") / ("_eikonal.dll" if os.name == "nt" else "_eikonal.so")
    old = os.environ.get("DENISE_TOMO_KERNEL")
    os.environ["DENISE_TOMO_KERNEL"] = str(lib)
    eikonal._LIB = None
    eikonal.build_kernel()
    yield eikonal.c_kernel()
    eikonal._LIB = None
    if old is None:
        del os.environ["DENISE_TOMO_KERNEL"]
    else:
        os.environ["DENISE_TOMO_KERNEL"] = old


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------


def test_homogeneous_exact_numpy():
    dh, nx, ny = 0.1, 80, 50
    v = np.full((ny, nx), 300.0)
    tt = eikonal.solve(1 / v, np.ones((ny, nx), bool), dh, [(2.05, 1.0), (6.0, 4.0)], backend="numpy")
    x = (np.arange(nx) + 1) * dh
    y = (np.arange(ny) + 1) * dh
    for k, (xs, ys) in enumerate(tt.sources):
        ta = np.hypot(x[None, :] - xs, y[:, None] - ys) / 300.0
        assert np.max(np.abs(tt.field(k) - ta)) < 1e-12


def test_gradient_second_order_numpy_small():
    dh, nx, ny = 0.1, 200, 80
    y = (np.arange(ny) + 1) * dh
    v = np.repeat((200 + 10 * y)[:, None], nx, axis=1)
    tt = eikonal.solve(1 / v, np.ones((ny, nx), bool), dh, [(5.0, 0.3)], backend="numpy")
    x = (np.arange(nx) + 1) * dh
    X, Y = np.meshgrid(x, y)
    r = np.hypot(X - 5.0, Y - 0.3)
    ta = np.arccosh(1 + 100 * r ** 2 / (2 * (200 + 3.0) * (200 + 10 * Y))) / 10
    m = r >= 1.0
    assert np.max(np.abs(tt.field(0)[m] - ta[m]) / ta[m]) < 1e-4


def test_c_kernel_bitwise_equal_numpy(c_kernel):
    soil, x, y = reference.staircase_plane(30.0, 0.1, 30.0, 30.0)
    s = np.full(soil.shape, 1 / 300.0)
    s[150:, :] = 1 / 450.0
    top = np.argmax(soil, axis=0)
    src = [(x[40], y[top[40]]), (x[150], y[top[150] + 30])]
    for order in (1, 2):
        a = eikonal.solve(s, soil, 0.1, src, order=order, backend="c")
        b = eikonal.solve(s, soil, 0.1, src, order=order, backend="numpy", batch=1)
        assert np.array_equal(np.isfinite(a.tau), np.isfinite(b.tau))
        m = np.isfinite(a.tau)
        assert np.array_equal(a.tau[m], b.tau[m])


def test_source_off_soil_is_refused():
    soil = np.ones((20, 20), bool)
    soil[:5] = False
    with pytest.raises(eikonal.EikonalError):
        eikonal.solve(np.full((20, 20), 1e-3), soil, 1.0, [(5.0, 2.0)], backend="numpy")


# ---------------------------------------------------------------------------
# mask, picks
# ---------------------------------------------------------------------------


def test_mask_rules():
    soil = np.zeros((40, 30), bool)
    soil[20:, :] = True
    assert check_mask(soil, fw=10, fdorder=4) == []
    assert any("rule 1" in e for e in check_mask(soil, fw=19, fdorder=4))
    bad = soil.copy()
    bad[25, 10] = False
    assert any("height function" in e for e in check_mask(bad))
    notch = soil.copy()
    notch[20:22, 10:12] = False
    assert any("rule 2" in e for e in check_mask(notch, fw=5, fdorder=4))
    assert any("rule 4" in e for e in check_mask(soil, points=[("receiver 1", 5.0, 10.0)], dh=1.0))
    d = depth_below_terrain(soil, 0.5)
    assert d[20, 0] == 0.0 and d[30, 0] == 5.0


def test_denise_picks(tmp_path):
    (tmp_path / "p1.dat").write_text("0.01\n0\nnan\n", encoding="ascii")
    t, sig = read_denise_picks(str(tmp_path / "p"), 1, 3)
    assert t[0, 0] == 0.01 and np.isnan(t[0, 1]) and np.isnan(t[0, 2]) and np.isnan(sig).all()
    with pytest.raises(PickError):
        read_denise_picks(str(tmp_path / "p"), 1, 4)


def test_seissorc_csv(tmp_path):
    path = tmp_path / "picks.csv"
    path.write_text("FFID,CHANNEL,SRC_ID,REC_ID,SOFFSET,PICK_TIME_MS,ORIGIN,CONFIDENCE,UNCERTAINTY_MS\n"
                    "7,1,1,2,1.0,12.5,manual,,0.5\n7,2,2,1,1.0,20.0,manual,,\n", encoding="utf-8")
    t, sig = read_seissorc_csv(str(path), 2, 2)
    assert t[0, 1] == pytest.approx(0.0125) and sig[0, 1] == 0.5
    assert t[1, 0] == pytest.approx(0.02) and np.isnan(sig[1, 0])
    assert np.isnan(t[0, 0]) and np.isnan(t[1, 1])
    path.write_text("FFID,CHANNEL,SRC_ID,REC_ID,PICK_TIME_MS\n7,1,1,1,5\n7,1,1,1,6\n", encoding="utf-8")
    with pytest.raises(PickError):
        read_seissorc_csv(str(path), 1, 1)


# ---------------------------------------------------------------------------
# rays
# ---------------------------------------------------------------------------


def test_ray_integral_equals_travel_time():
    dh, nx, ny = 0.1, 200, 80
    y = (np.arange(ny) + 1) * dh
    s = 1 / np.repeat((200 + 10 * y)[:, None], nx, axis=1)
    soil = np.ones((ny, nx), bool)
    x = (np.arange(nx) + 1) * dh
    for i in range(nx):
        soil[:int(round(max(0.0, 2.0 - 0.15 * abs(x[i] - 10.0)) / dh)), i] = False
    top = np.argmax(soil, axis=0)
    src = [(x[40], y[top[40]])]
    tt = eikonal.solve(s, soil, dh, src, backend="numpy")
    rec = np.array([[x[i], y[top[i]]] for i in range(5, 195, 10)])
    rr = sensitivity(tt, np.zeros(len(rec), int), np.arange(len(rec)), rec, s, CoarseGrid(nx, ny, dh, 1.0))
    t = tt.at(0, rec[:, 0], rec[:, 1])
    rs = np.asarray(rr.G.sum(1)).ravel()
    m = t > 0.005
    assert rr.failed == 0
    assert np.all(np.abs(rs[m] / t[m] - 1) < 0.02)


# ---------------------------------------------------------------------------
# build and invert on a small synthetic case (travel times from the solver: a tool test, not R2)
# ---------------------------------------------------------------------------


def _small_case(root: Path):
    dh, nx, ny = 0.25, 160, 60
    x = (np.arange(nx) + 1) * dh
    surf = 3.0 + np.maximum(0, 2.0 - 0.2 * np.abs(x - 20))
    top = np.round(surf / dh).astype(int) - 1
    soil = np.zeros((ny, nx), bool)
    for i in range(nx):
        soil[top[i]:, i] = True
    d = (np.arange(ny)[:, None] - top[None, :]) * dh
    vt = np.where(soil, 220 + 12 * np.maximum(d, 0), 40.0)
    vt = np.where(soil & (np.abs(x - 20)[None, :] < 8) & (d >= 1.5) & (d <= 4.5), vt * 1.3, vt)
    write_grid(root / "mask.bin", soil.astype(np.float32))
    src = [((i + 1) * dh, (top[i] + 1) * dh) for i in range(8, 152, 16)]
    rec = [((i + 1) * dh, (top[i] + 1) * dh) for i in range(4, 156, 3)]
    (root / "src.dat").write_text(f"{len(src)}\n" + "".join(f"{a} 0.0 {b} 0.0 25.0 1.0 0.0 1\n" for a, b in src), encoding="ascii")
    (root / "rec.dat").write_text("".join(f"{a} {b}\n" for a, b in rec), encoding="ascii")
    tt = eikonal.solve(np.where(soil, 1 / vt, 1.0), soil, dh, src, backend="numpy")
    R = np.array(rec)
    for k in range(len(src)):
        t = tt.at(k, R[:, 0], R[:, 1]) + 0.002
        (root / f"pick{k + 1}.dat").write_text("".join(f"{v:.7f}\n" for v in t), encoding="ascii")
    cfg = {"grid": {"nx": nx, "ny": ny, "dh": dh}, "wave": "SH", "mask": "mask.bin", "sources": "src.dat",
           "receivers": "rec.dat", "picks": {"format": "denise", "prefix": "pick"},
           "build": {"out_prefix": "built", "vmax_m_s": 600, "rho": {"value": 1800}, "qs": 30,
                     "air": {"vs": 40, "rho": 1.25, "qs": 1000}},
           "model": {"velocity_in": "built.vs", "velocity_out": "tomo.vs"},
           "inversion": {"mode": "absolute", "cell_m": 1.0, "smoothing": [[30, 30]], "min_hits": 5,
                         "backend": "numpy", "max_passes": 3},
           "output_dir": "out"}
    (root / "tomo.json").write_text(json.dumps(cfg), encoding="utf-8")
    return cfg, soil, vt


def test_gradient_times_limits():
    assert gradient_times(300.0, 0.0, np.array([30.0]), 0.0, 0.0)[0] == pytest.approx(0.1)
    assert gradient_times(300.0, 1e-4, np.array([30.0]), 0.0, 0.0)[0] == pytest.approx(0.1, rel=1e-5)


def test_build_and_invert_small_case(tmp_path):
    cfg, soil, vt = _small_case(tmp_path)
    b = build(cfg, tmp_path)
    assert 200 < b["v0_m_s"] < 300 and 0 < b["g_1_s"] < 30
    vb = read_grid(tmp_path / "built.vs", cfg["grid"]["nx"], cfg["grid"]["ny"])
    assert np.all(vb[~soil] == np.float32(40.0))
    res = invert(cfg, tmp_path, progress=lambda m: None)
    summary = write_invert_outputs(res, cfg, tmp_path)
    r = summary["results"][0]
    assert r["history"][0]["rms_ms"] > 2 * r["rms_end_ms"]
    v = read_grid(tmp_path / "tomo.vs", cfg["grid"]["nx"], cfg["grid"]["ny"])
    supported = read_grid(tmp_path / "out" / "supported.bin", cfg["grid"]["nx"], cfg["grid"]["ny"]) > 0
    # S3/S4 by construction: unsupported soil keeps the start value, air keeps its value exactly
    assert np.array_equal(v[soil & ~supported], vb[soil & ~supported])
    assert np.array_equal(v[~soil], vb[~soil])
    assert (tmp_path / "out" / "report.md").read_text(encoding="utf-8").startswith("# Startmodell-Korrektur")


# ---------------------------------------------------------------------------
# fixed constant (TOMO-FIXC-01, contract section 12)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fixc_case(tmp_path_factory, request):
    """Small flat case; formula picks of a slow cover (150 over 300 m/s) with a true constant of 2 ms.
    Uses the C kernel where a compiler exists, otherwise the (bitwise equal, slower) NumPy kernel."""
    if _compiler():
        request.getfixturevalue("c_kernel")
    root = tmp_path_factory.mktemp("fixc")
    dh, nx, ny = 0.5, 60, 24
    soil = np.repeat((np.arange(ny) >= 1)[:, None], nx, axis=1)
    write_grid(root / "mask.bin", soil.astype(np.float32))
    xs, xr = np.array([5.0, 15.0, 25.0]), np.arange(2.0, 29.5, 1.0)
    (root / "src.dat").write_text("3\n" + "".join(f"{x} 0.0 1.0 0.0 25.0 1.0 0.0 1\n" for x in xs), encoding="ascii")
    (root / "rec.dat").write_text("".join(f"{x} 1.0\n" for x in xr), encoding="ascii")
    for k, x in enumerate(xs):
        r = np.abs(xr - x)
        t = np.minimum(r / 150.0, r / 300.0 + 0.020) + 0.002
        (root / f"pick{k + 1}.dat").write_text("".join(f"{v:.7f}\n" for v in t), encoding="ascii")
    cfg = {"grid": {"nx": nx, "ny": ny, "dh": dh}, "wave": "SH", "mask": "mask.bin", "sources": "src.dat",
           "receivers": "rec.dat", "picks": {"format": "denise", "prefix": "pick"}, "overwrite": True,
           "offset_classes_m": [0.55, 5, 30],
           "build": {"out_prefix": "start", "v0_m_s": 180, "g_1_s": 10, "overwrite": True, "qs": 30,
                     "air": {"vs": 40, "rho": 1.25, "qs": 1000}},
           "model": {"velocity_in": "start.vs", "velocity_out": "tomo.vs"},
           "inversion": {"mode": "absolute", "cell_m": 1.0, "smoothing": [[10, 10]], "min_hits": 3,
                         "max_passes": 1},
           "output_dir": "out"}
    build(cfg, root)
    return root, cfg


def _run_fixc(case, name, **inversion):
    root, cfg = case
    cfg = json.loads(json.dumps(cfg))
    cfg["inversion"].update(inversion)
    cfg["model"]["velocity_out"] = f"{name}.vs"
    cfg["output_dir"] = f"out_{name}"
    summary = write_invert_outputs(invert(cfg, root, progress=lambda m: None), cfg, root)
    return summary, (root / f"{name}.vs").read_bytes(), (root / f"out_{name}" / "report.md").read_text(encoding="utf-8")


def test_constant_missing_or_null_is_estimated(fixc_case):
    a, model_a, text = _run_fixc(fixc_case, "missing")
    b, model_b, _ = _run_fixc(fixc_case, "null", constant_c_ms=None)
    assert model_a == model_b
    for s in (a, b):
        assert s["constant_c_source"] == "estimated" and s["near_offset_check"] is None
        h = s["results"][0]["history"][1]
        assert h["unknowns"] == h["free_nodes"] + 1
    # the start value must not pass for the result: the report shows the total shift as well
    total = a["results"][0]["absolute_total_shift_ms"]
    assert abs(total - a["constant_c_ms"]) > 0.01
    assert f"nur Startwert: {a['constant_c_ms']:.2f} ms" in text and "(geschätzt)" not in text
    assert f"Geschätzte Gesamtverschiebung (Startwert und freie Verschiebung): {total:.2f} ms." in text
    assert "Hinweis" not in text


@pytest.mark.parametrize("value", [2.0, 0, 0.0, -1.5])
def test_fixed_constant_is_held_without_a_free_unknown(fixc_case, value):
    s, _, text = _run_fixc(fixc_case, f"fixed_{value}", constant_c_ms=value)
    r = s["results"][0]
    assert s["constant_c_source"] == "fixed" and s["constant_c_ms"] == value
    assert r["absolute_total_shift_ms"] == value and r["absolute_shift_ms"] == 0.0
    h = r["history"][1]
    assert h["unknowns"] == h["free_nodes"] > 0
    assert f"Konstante c: {value:.2f} ms (fest vorgegeben)" in text and "Gesamtverschiebung" not in text


@pytest.mark.parametrize("value", [2.0, 0, 0.0])
def test_build_uses_the_fixed_constant(fixc_case, value):
    root, cfg = fixc_case
    cfg = json.loads(json.dumps(cfg))
    del cfg["build"]["v0_m_s"], cfg["build"]["g_1_s"]
    free = build(dict(cfg, build=dict(cfg["build"], out_prefix="b_free")), root)["estimate"]
    cfg["inversion"]["constant_c_ms"] = value
    fixed = build(dict(cfg, build=dict(cfg["build"], out_prefix="b_fixed")), root)["estimate"]
    assert free["constant_c_source"] == "estimated" and free["shift_ms"] != value
    assert fixed["constant_c_source"] == "fixed" and fixed["shift_ms"] == value
    assert (fixed["v0_m_s"], fixed["g_1_s"]) != (free["v0_m_s"], free["g_1_s"])


@pytest.mark.parametrize("value", ["8", True, False, float("nan"), float("inf"), [8.0]])
def test_invalid_constant_is_refused(fixc_case, value):
    root, cfg = fixc_case
    cfg = dict(cfg, inversion=dict(cfg["inversion"], constant_c_ms=value))
    for command in (build, invert):
        with pytest.raises(ConfigError, match="constant_c_ms must be a finite number"):
            command(cfg, root)


@pytest.mark.parametrize("mode", [{"mode": "relative"}, {}])
@pytest.mark.parametrize("value", [8.0, 0])
def test_fixed_constant_is_refused_in_the_relative_mode(fixc_case, mode, value):
    root, cfg = fixc_case
    cfg = dict(cfg, inversion={"constant_c_ms": value, **mode})
    for command in (build, invert):
        with pytest.raises(ConfigError, match="needs inversion.mode = absolute"):
            command(cfg, root)


def test_relative_report_keeps_the_estimated_constant():
    s = {"mode": "relative", "constant_c_source": "estimated", "constant_c_ms": 26.64}
    assert _constant_de(s) == "Konstante c: 26.64 ms (geschätzt)"


def test_fixed_constant_near_offset_warning(fixc_case):
    s, _, text = _run_fixc(fixc_case, "near_ok", constant_c_ms=2.0)
    assert s["near_offset_check"]["warning"] is False and "Hinweis" not in text
    # with -20 ms the near residuals lie beyond max_abs_residual_ms; the check still sees them
    s, _, text = _run_fixc(fixc_case, "near_bad", constant_c_ms=-20.0, max_abs_residual_ms=15.0)
    near = s["near_offset_check"]
    assert near["warning"] is True and near["median_ms"] > 15.0
    assert s["results"][0]["classes_before"][0]["n"] < near["n"]
    assert "**Hinweis:**" in text and "Er zeigt nicht, welches davon abweicht" in text
    with pytest.raises(ConfigError, match="no picks left"):
        _run_fixc(fixc_case, "none", constant_c_ms=500.0)


def test_without_options_the_reported_numbers_stay(fixc_case):
    """Rms per pass and report fields of commit 05f912d3.  Checksums would not do: the last digits of the model
    differ between NumPy/SciPy versions and between the two kernels."""
    s = _run_fixc(fixc_case, "pinned", max_passes=5)[0]
    r = s["results"][0]
    assert [h["rms_ms"] for h in r["history"]] == pytest.approx(
        [11.523195587550388, 4.266534204528958, 1.7504670348326297, 1.1727405867971712, 1.190068205434847], rel=1e-6)
    assert r["absolute_total_shift_ms"] == pytest.approx(5.608287593059266, rel=1e-6)
    assert r["stop"] == "residual grew; pass rejected"
    assert sorted(s) == ["backend", "command", "constant_c_ms", "constant_c_source", "contract", "dispersion", "inputs",
                         "mode", "n_obs", "near_offset_check", "order", "results", "solver", "start_solver_sets",
                         "surface_skin", "wave"]
    assert sorted(r) == ["absolute_shift_ms", "absolute_total_shift_ms", "classes_after", "classes_before",
                         "coverage_length", "damping", "history", "model", "rms_end_ms", "roughness", "smoothing", "stop",
                         "supported", "supported_fraction_of_soil", "velocity_change"]
    assert sorted(r["history"][0]) == ["median_ms", "pass", "rms_ms"]
    assert all(sorted(h) == ["accepted", "failed_rays", "free_nodes", "max_change", "median_ms", "pass", "rms_ms",
                             "unknowns"] for h in r["history"][1:])


# ---------------------------------------------------------------------------
# step halving (TOMO-SCHRITT-01, contract section 13)
# ---------------------------------------------------------------------------

def _script_times(monkeypatch, make):
    """Replace the travel times of the trials: ``make(call, T, pick)`` gets the true ones; returns the call list."""
    original, calls = core._times, []

    def scripted(tt, inp, obs_s, obs_r):
        calls.append(None)
        return make(len(calls), original(tt, inp, obs_s, obs_r), inp.picks[obs_s, obs_r])

    monkeypatch.setattr(core, "_times", scripted)
    return calls


def _script_rms(monkeypatch, rms_ms):
    """With the constant fixed at 2 ms the residual of trial ``n`` is ``rms_ms[n]`` on every trace."""
    return _script_times(monkeypatch, lambda n, T, pick: pick - 0.002 - rms_ms[n - 1] * 1e-3)


@pytest.mark.parametrize("value", ["4", True, False, 2.0, -1, 5, [1]])
def test_invalid_step_halvings_are_refused(fixc_case, value):
    root, cfg = fixc_case
    with pytest.raises(ConfigError, match="step_halvings must be an integer from 0 to 4"):
        invert(dict(cfg, inversion=dict(cfg["inversion"], step_halvings=value)), root)


def test_without_step_halvings_nothing_changes(fixc_case, monkeypatch):
    calls = _script_times(monkeypatch, lambda n, T, pick: T + 1.0)
    root, _ = fixc_case
    files = []
    for option in ({}, {"step_halvings": None}, {"step_halvings": 0}):
        s, model, text = _run_fixc(fixc_case, "halving_off", **option)
        assert s["results"][0]["stop"] == "residual grew; pass rejected"
        assert "step_halvings" not in s and "trials" not in s["results"][0]["history"][1] and "Schritt" not in text
        files.append([model] + [f.read_bytes() for f in sorted((root / "out_halving_off").iterdir())])
    assert files[0] == files[1] == files[2] and len(files[0]) > 5
    assert len(calls) == 3      # one trial per run


@pytest.mark.parametrize("rejected", [0, 1, 2, 3, 4])
def test_first_better_trial_is_taken_with_the_halved_step(fixc_case, monkeypatch, rejected):
    root, cfg = fixc_case
    full, model_full, _ = _run_fixc(fixc_case, "halving_ref")
    calls = _script_times(monkeypatch, lambda n, T, pick: T + (1.0 if n <= rejected else 0.0))
    s, model, text = _run_fixc(fixc_case, "halving_on", step_halvings=4)
    r, factor = s["results"][0], 0.5 ** rejected
    h = r["history"][1]
    assert h["accepted"] and h["step_factor"] == factor and h["trials"] == rejected + 1 == len(calls)
    assert len(h["rejected_rms_ms"]) == rejected and all(v > r["history"][0]["rms_ms"] for v in h["rejected_rms_ms"])
    assert s["step_halvings"] == 4 and "höchstens 4 Halbierungen" in text and f" {factor:g} | {rejected + 1} |" in text
    if not rejected:
        assert model == model_full
    # the slowness change and the free shift are those of the full step times the factor
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    v0, v1, v = (read_grid(root / f, nx, ny)[1:].astype(float) for f in ("start.vs", "halving_ref.vs", "halving_on.vs"))
    assert np.abs(v0 / v1 - 1).max() > 0.05
    assert np.allclose(v0 / v - 1, factor * (v0 / v1 - 1), rtol=0, atol=1e-6)
    shift = full["results"][0]["absolute_shift_ms"]
    assert abs(shift) > 0.01 and r["absolute_shift_ms"] == pytest.approx(factor * shift, rel=1e-12)


@pytest.mark.parametrize("halvings", [1, 4])
def test_all_trials_rejected_keeps_the_model(fixc_case, monkeypatch, halvings):
    root, cfg = fixc_case
    calls = _script_times(monkeypatch, lambda n, T, pick: T + 1.0)
    s, model, text = _run_fixc(fixc_case, "halving_none", step_halvings=halvings, max_passes=3)
    r = s["results"][0]
    assert r["stop"] == "residual grew; pass rejected" and len(calls) == halvings + 1 and len(r["history"]) == 2
    h = r["history"][1]
    assert not h["accepted"] and h["trials"] == halvings + 1 and h["step_factor"] == 0.5 ** halvings
    assert model == (root / "start.vs").read_bytes() and r["absolute_shift_ms"] == 0.0
    assert r["rms_end_ms"] == r["history"][0]["rms_ms"]
    assert "Rest wuchs; letzter Durchgang verworfen" in text


def test_step_halving_and_the_stop_rules(fixc_case, monkeypatch):
    """After a shortened pass the 5 % and 1 % rules do not count, and the next pass starts with the full step."""
    opts = {"constant_c_ms": 2.0, "sigma_ms": 0.001, "max_passes": 3, "step_halvings": 4}
    start = _run_fixc(fixc_case, "stop_ref", constant_c_ms=2.0)[0]["results"][0]["history"][0]["rms_ms"]

    def run(factors, **more):
        with monkeypatch.context() as m:
            calls = _script_rms(m, [f * start for f in factors])
            r = _run_fixc(fixc_case, "stop", **{**opts, **more})[0]["results"][0]
        assert len(calls) == len(factors)
        return r["stop"], [h["step_factor"] for h in r["history"][1:]], r["history"]

    # little gain: a full step stops, a shortened one goes on; the full step after it stops again
    assert run([0.98])[:2] == ("rms fell by less than 5 %", [1.0])
    assert run([2.0, 0.98, 0.97])[:2] == ("rms fell by less than 5 %", [0.5, 1.0])
    # small model change with a large gain
    stop, steps, history = run([0.5], max_change_per_pass=0.005)
    assert (stop, steps) == ("largest model change below 1 %", [1.0]) and history[1]["max_change"] < 0.01
    assert run([2.0, 0.5, 0.2], max_change_per_pass=0.005)[:2] == ("largest model change below 1 %", [0.5, 1.0])
    # the two other rules count for every pass
    assert run([2.0, 0.98, 2.0, 2.0, 0.97, 2.0, 0.96])[:2] == ("max_passes", [0.5, 0.25, 0.5])
    assert run([2.0, 1e-6])[:2] == ("rms below the mean pick uncertainty", [0.5])


@pytest.mark.parametrize("fixed", [True, False])
def test_a_zero_step_is_tried_once(fixc_case, monkeypatch, fixed):
    """Halving a zero step repeats the same trial; a pass with a zero step is still rejected."""
    root, _ = fixc_case
    calls = _script_times(monkeypatch, lambda n, T, pick: T + 1.0)
    options = {"constant_c_ms": 2.0} if fixed else {}
    monkeypatch.setattr(core, "lsqr", lambda A, b, **k: (np.zeros(A.shape[1]),))
    s, model, text = _run_fixc(fixc_case, "halving_zero", step_halvings=4, **options)
    r = s["results"][0]
    h = r["history"][1]
    assert len(calls) == 1 and h["trials"] == 1 and h["step_factor"] == 1.0 and len(h["rejected_rms_ms"]) == 1
    assert r["stop"] == "residual grew; pass rejected" and h["max_change"] == 0.0
    assert model == (root / "start.vs").read_bytes()
    if not fixed:           # a step of the shift alone is no zero step
        calls.clear()
        monkeypatch.setattr(core, "lsqr", lambda A, b, **k: (np.append(np.zeros(A.shape[1] - 1), 1.0),))
        s = _run_fixc(fixc_case, "halving_zero", step_halvings=4)[0]
        assert len(calls) == 5 and s["results"][0]["history"][1]["trials"] == 5


# ---------------------------------------------------------------------------
# patience of the 5 % rule (TOMO-ABBRUCH-01, contract section 14)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["2", True, False, 2.0, 0, -1, 6, [2]])
def test_invalid_gain_patience_is_refused(fixc_case, value):
    root, cfg = fixc_case
    with pytest.raises(ConfigError, match="gain_patience must be an integer from 1 to 5"):
        invert(dict(cfg, inversion=dict(cfg["inversion"], gain_patience=value)), root)


def test_without_gain_patience_nothing_changes(fixc_case):
    root, _ = fixc_case
    files = []
    for option in ({}, {"gain_patience": None}, {"gain_patience": 1}):
        s, model, text = _run_fixc(fixc_case, "patience_off", max_passes=4, step_halvings=2, **option)
        assert "gain_patience" not in s and "low_gain_passes" not in s["results"][0]["history"][1]
        assert "Geduld" not in text and "in Folge" not in text
        files.append([model] + [f.read_bytes() for f in sorted((root / "out_patience_off").iterdir())])
    assert files[0] == files[1] == files[2] and len(files[0]) > 5


LOW, GREW, SMALL, SIGMA, LAST = ("rms fell by less than 5 %", "residual grew; pass rejected", "largest model change below 1 %",
                                 "rms below the mean pick uncertainty", "max_passes")


@pytest.mark.parametrize("patience, factors, stop, counts, steps, more", [
    # exactly n full passes in a row below 5 %
    (1, [0.98], LOW, None, [1], {}),
    (2, [0.98, 0.97], LOW, [1, 2], [1, 1], {}),
    (3, [0.98, 0.97, 0.96], LOW, [1, 2, 3], [1, 1, 1], {}),
    (5, [0.98, 0.97, 0.96, 0.95, 0.94], LOW, [1, 2, 3, 4, 5], [1] * 5, {}),
    # a pass that gains 5 % or more starts the count again
    (2, [0.98, 0.5, 0.49, 0.48], LOW, [1, 0, 1, 2], [1] * 4, {}),
    # a shortened pass below 5 % neither counts nor resets; one with 5 % or more resets
    (2, [0.98, 2.0, 0.97, 0.96], LOW, [1, 1, 2], [1, 0.5, 1], {}),
    (2, [2.0, 0.98, 0.97, 0.96], LOW, [0, 1, 2], [0.5, 1, 1], {}),
    (2, [0.98, 2.0, 0.5, 0.49, 0.48], LOW, [1, 0, 1, 2], [1, 0.5, 1, 1], {}),
    # the other rules stop as before
    (2, [0.98, 2.0], GREW, [1, 1], [1, 1], {"step_halvings": 0}),
    (2, [0.98], SMALL, [1], [1], {"max_change_per_pass": 0.005}),
    (2, [0.98], SIGMA, [1], [1], {"sigma": 0.99}),
    (3, [0.98, 0.97], LAST, [1, 2], [1, 1], {"max_passes": 2}),
])
def test_patience_and_the_stop_rules(fixc_case, monkeypatch, patience, factors, stop, counts, steps, more):
    start = _run_fixc(fixc_case, "patience_ref", constant_c_ms=2.0)[0]["results"][0]["history"][0]["rms_ms"]
    options = {"constant_c_ms": 2.0, "max_passes": 8, "step_halvings": 4, "gain_patience": patience, **more}
    options["sigma_ms"] = options.pop("sigma", 1e-3) * start
    calls = _script_rms(monkeypatch, [f * start for f in factors])
    s, _, text = _run_fixc(fixc_case, "patience", **options)
    r = s["results"][0]
    history = r["history"][1:]
    assert r["stop"] == stop and len(calls) == len(factors)
    assert [h.get("step_factor", 1.0) for h in history] == steps
    if patience == 1:
        assert "gain_patience" not in s and "low_gain_passes" not in history[0]
        return
    assert [h["low_gain_passes"] for h in history] == counts and s["gain_patience"] == patience
    assert f"erst nach {patience} vollen Durchgängen in Folge" in text and "| unter 5 % in Folge |" in text
    table = [line for line in text.splitlines() if line.startswith("|")][:len(history) + 3]
    assert len({line.count("|") for line in table}) == 1 and table[-1].endswith(f" {counts[-1]} |")


def test_each_smoothing_counts_its_flat_passes_anew(fixc_case, monkeypatch):
    root, cfg = fixc_case
    start = _run_fixc(fixc_case, "anew_ref", constant_c_ms=2.0)[0]["results"][0]["history"][0]["rms_ms"]
    calls = _script_rms(monkeypatch, [f * start for f in (0.5, 0.49, 0.98, 0.97)])
    iv = dict(cfg["inversion"], constant_c_ms=2.0, sigma_ms=1e-3 * start, smoothing=[[5, 5], [10, 10]], max_passes=2,
              gain_patience=2)
    cfg = dict(cfg, inversion=iv, output_dir="out_anew", model=dict(cfg["model"], velocity_out="anew.vs"))
    first, second = write_invert_outputs(invert(cfg, root, progress=lambda m: None), cfg, root)["results"]
    # the first smoothing ends with one flat pass; carried over, it would end the second after a single pass
    assert [h["low_gain_passes"] for h in first["history"][1:]] == [0, 1] and first["stop"] == LAST
    assert [h["low_gain_passes"] for h in second["history"][1:]] == [1, 2] and second["stop"] == LOW
    assert len(calls) == 4


# K3 of contract sections 12 to 14: the reported numbers, held against unnoticed change.  This is NOT a passed
# K3: its criterion is missed, and so is S3b (rms of XH at most 7.2 ms).  Arm XP (section 14) was known beforehand.
K3_REPORTED = {        # base (m), total constant (ms), rms at the end (ms), mean v in the cover (m/s), steps
    "F": (10.0, 25.519, 3.988, 1019.7, [1.0, 1.0, 1.0]),
    "X": (7.5, 8.0, 14.389, 995.5, [1.0, 1.0]),
    "FH": (10.0, 25.519, 3.988, 1019.7, [1.0, 1.0, 0.0625]),
    "XH": (15.0, 8.0, 10.574, 756.1, [1.0, 0.5, 0.5, 0.5, 1.0]),
    "XP": (17.5, 8.0, 0.525, 692.8, [1.0, 0.5, 0.5, 0.5] + 6 * [1.0]),
}


@pytest.mark.parametrize("arm", list(K3_REPORTED))
def test_k3_keeps_the_reported_numbers(c_kernel, tmp_path, arm):
    from tests.utilities import s6_fixc_case as k3
    k3.write_case(tmp_path)
    r = k3.run_arm(tmp_path, arm)
    base, constant, rms, mean, steps = K3_REPORTED[arm]
    assert r["base_median_m"] == base and r["steps"] == steps
    assert r["total_shift_ms"] == pytest.approx(constant, abs=0.05)
    assert r["rms_end_ms"] == pytest.approx(rms, abs=0.05)
    assert r["cover_v_mean_m_s"] == pytest.approx(mean, abs=1.0)


# ``extended`` alone would not keep this case out of the hosted run, which selects ``not integration`` here
@pytest.mark.extended
@pytest.mark.skipif(not os.environ.get("DENISE_TOMO_K4"), reason="set DENISE_TOMO_K4=1 to run the slow case K4")
def test_k4_keeps_the_reported_numbers(c_kernel, tmp_path):
    """K4 of contract section 14.  NOT a passed K4: the base error of 4 m misses its limit A4a of 2 m."""
    from tests.utilities import s6_fixc_case as k4
    k4.write_case(tmp_path, k4.K4)
    r = k4.run_arm(tmp_path, "XP", k4.K4)
    assert r["base_median_m"] == 14.0 and r["steps"] == [1.0, 1.0, 0.25, 0.25, 0.5] + 8 * [1.0]
    assert r["rms_end_ms"] == pytest.approx(1.120, abs=0.05) and r["stop"] == "rms fell by less than 5 %"
    assert r["cover_v_mean_m_s"] == pytest.approx(560.9, abs=1.0)


# ---------------------------------------------------------------------------
# check measures
# ---------------------------------------------------------------------------


def _ricker(t, f, t0):
    a = (math.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def test_trace_measures_shift_and_rotation():
    dt = 0.002
    t = (np.arange(400) + 1) * dt
    p = _ricker(t, 10.0, 0.3)
    w = np.ones_like(t)
    lags = np.arange(-25, 26)
    k, phi, m3 = trace_measures(_ricker(t, 10.0, 0.32), w, p, lags)
    assert k == 10 and m3 < 0.9
    from scipy.signal import hilbert
    rot = np.cos(np.radians(90)) * p - np.sin(np.radians(90)) * np.imag(hilbert(p))
    k, phi, m3 = trace_measures(rot, w, p, lags)
    assert abs(phi - 90) <= 5 and abs(m3) < 0.2


def _write_su(path: Path, data: np.ndarray, dt: float, shot: int) -> None:
    with open(path, "wb") as f:
        for r, tr in enumerate(data):
            h = bytearray(240)
            struct.pack_into("<i", h, 0, r + 1)
            struct.pack_into("<i", h, 8, shot)
            struct.pack_into("<i", h, 12, r + 1)
            struct.pack_into("<H", h, 114, data.shape[1])
            struct.pack_into("<H", h, 116, int(round(dt * 1e6)))
            f.write(bytes(h))
            f.write(tr.astype("<f4").tobytes())


def test_fd_onset_ignores_energy_at_the_trace_end(tmp_path):
    """The envelope must not wrap around: a strong arrival cut off at the end of the
    trace may not move the onset to t = 0 (circular FFT Hilbert transform)."""
    dt, ns = 0.0005, 500
    t = (np.arange(ns) + 1) * dt
    tr = _ricker(t, 25.0, 0.08) + 3.0 * _ricker(t, 25.0, ns * dt)
    _write_su(tmp_path / "a.su.shot1", tr[None, :], dt, 1)
    on = fd_onsets("a.su.shot{shot}", tmp_path, 1, 1)[0, 0]
    assert 0.03 < on < 0.08


def test_fd_onset_first_break_rule_finds_a_weak_precursor(tmp_path):
    """E11: with rule "first_break" the FD onset is the first sample above 2 % of the
    nearby peak, like the picks; the envelope rule sees only the strong later arrival."""
    dt, ns = 0.0005, 600
    t = (np.arange(ns) + 1) * dt
    k0 = 100                                    # weak arrival starts after sample k0
    weak = np.where((t > (k0 + 1) * dt) & (t < (k0 + 1) * dt + 0.010), 0.05, 0.0)   # 5 % box, 10 ms
    tr = weak + _ricker(t, 25.0, 0.09)
    _write_su(tmp_path / "a.su.shot1", tr[None, :], dt, 1)
    env = fd_onsets("a.su.shot{shot}", tmp_path, 1, 1)[0, 0]
    fb = fd_onsets("a.su.shot{shot}", tmp_path, 1, 1, rule="first_break")[0, 0]
    assert env > (k0 + 2) * dt + 0.005
    assert abs(fb - (k0 + 2) * dt) <= dt
    with pytest.raises(Exception):
        fd_onsets("a.su.shot{shot}", tmp_path, 1, 1, rule="nope")


def test_check_end_to_end_flags_rotated_far_offsets(tmp_path):
    """Observed = synthetic delayed by 3 ms; beyond 25 m also rotated by 90 degrees.

    The envelope onset does not see a phase rotation, so the kinematics are met in
    every class while the phase is met only up to 25 m (contract section 6)."""
    from scipy.signal import hilbert
    dt, ns = 0.0005, 600
    t = (np.arange(ns) + 1) * dt
    rx = np.arange(2.0, 41.0, 1.0)
    (tmp_path / "src.dat").write_text("1\n1.0 0.0 0.5 0.0 25.0 1.0 0.0 1\n", encoding="ascii")
    (tmp_path / "rec.dat").write_text("".join(f"{x} 0.5\n" for x in rx), encoding="ascii")
    off = rx - 1.0
    syn = np.stack([_ricker(t, 25.0, 0.05 + o / 300.0) for o in off])
    obs = np.stack([_ricker(t, 25.0, 0.053 + o / 300.0) for o in off])
    far = off > 25.0
    obs[far] = -np.imag(hilbert(obs[far], axis=1))
    _write_su(tmp_path / "syn.su.shot1", syn, dt, 1)
    _write_su(tmp_path / "obs.su.shot1", obs, dt, 1)
    picks = fd_onsets("obs.su.shot{shot}", tmp_path, 1, len(rx))
    (tmp_path / "pick1.dat").write_text("".join(f"{v:.7f}\n" for v in picks[0]), encoding="ascii")
    cfg = {"grid": {"nx": 450, "ny": 20, "dh": 0.1}, "wave": "SH", "sources": "src.dat", "receivers": "rec.dat",
           "picks": {"format": "denise", "prefix": "pick"}, "output_dir": "out",
           "check": {"observed": "obs.su.shot{shot}", "synthetic": "syn.su.shot{shot}", "f_start_hz": 15.0,
                     "offsetc_stf_m": 15.0}}
    summary = check(cfg, tmp_path, progress=lambda m: None)
    rows = {tuple(r["offset_m"]): r for r in summary["classes"]}
    assert rows[(0.55, 10)]["kinematics_met"] and rows[(0.55, 10)]["phase_met"]
    assert rows[(10, 25)]["kinematics_met"] and rows[(10, 25)]["phase_met"]
    assert rows[(25, 40)]["kinematics_met"] and not rows[(25, 40)]["phase_met"]
    assert abs(rows[(25, 40)]["M2_median_deg"]) >= 60
    assert summary["constant_c_traces"] == 5      # offsets 1..5 m
    # without traces below bias_offset_max check goes on with c = 0 and says so
    cfg["inversion"] = {"bias_offset_max_m": 0.6}
    said = []
    summary = check(cfg, tmp_path, progress=said.append)
    assert summary["constant_c_traces"] == 0 and summary["constant_c_ms"] == 0.0
    assert any("constant c set to 0" in m for m in said)
    assert "keine nahen Spuren" in (tmp_path / "out" / "check.md").read_text(encoding="utf-8")
    # a prescribed constant (contract section 13) needs no near traces; the one of invert is another quantity
    raw_median = {tuple(r["offset_m"]): r["kinematic_median_ms"] for r in summary["classes"] if r["n"]}
    cfg["inversion"].update(mode="absolute", constant_c_ms=50.0)
    assert check(cfg, tmp_path, progress=lambda m: None) == summary
    for value in (2.0, 0):
        cfg["check"]["constant_c_ms"] = value
        said = []
        fixed = check(cfg, tmp_path, progress=said.append)
        assert fixed["constant_c_ms"] == value and fixed["constant_c_source"] == "fixed"
        assert not any("warning" in m for m in said)
        for r in fixed["classes"]:
            if r["n"]:
                assert r["kinematic_median_ms"] == pytest.approx(raw_median[tuple(r["offset_m"])] - value, abs=1e-9)
        assert f"Konstante c {value:.2f} ms (vorgegeben)." in (tmp_path / "out" / "check.md").read_text(encoding="utf-8")
    for value in ("2", True, float("nan")):
        cfg["check"]["constant_c_ms"] = value
        with pytest.raises(ConfigError, match="check.constant_c_ms must be a finite number"):
            check(cfg, tmp_path, progress=lambda m: None)


# F3 (contract section 10): grid of known rotations and shifts on far traces
F3_SHIFTS_MS = (-5.0, 0.0, 3.0, 8.0)
F3_ROTATIONS = (-90.0, -45.0, 0.0, 30.0, 60.0)
F3_COMBINED = ((-45.0, 3.0), (30.0, 8.0), (60.0, -5.0), (-90.0, 8.0))


def test_check_recovers_known_rotations_and_shifts(tmp_path):
    from scipy.signal import hilbert
    dt, ns = 0.0005, 800
    t = (np.arange(ns) + 1) * dt
    cases = [(0.0, tau) for tau in F3_SHIFTS_MS] + [(phi, 0.0) for phi in F3_ROTATIONS] + list(F3_COMBINED)
    near = np.arange(2.0, 15.0, 1.0)
    far = 16.0 + 2.0 * np.arange(len(cases))
    rx = np.concatenate([near, far]) + 1.0
    off = rx - 1.0
    (tmp_path / "src.dat").write_text("1\n1.0 0.0 0.5 0.0 25.0 1.0 0.0 1\n", encoding="ascii")
    (tmp_path / "rec.dat").write_text("".join(f"{x} 0.5\n" for x in rx), encoding="ascii")
    syn = np.stack([_ricker(t, 25.0, 0.05 + o / 300.0) for o in off])
    obs = syn.copy()
    for n, (phi, tau) in enumerate(cases):
        r = near.size + n
        u = _ricker(t, 25.0, 0.05 + off[r] / 300.0 + tau * 1e-3)
        a = np.radians(phi)
        obs[r] = np.cos(a) * u - np.sin(a) * np.imag(hilbert(u, N=2048)[:ns])
    _write_su(tmp_path / "syn.su.shot1", syn, dt, 1)
    _write_su(tmp_path / "obs.su.shot1", obs, dt, 1)
    picks = fd_onsets("obs.su.shot{shot}", tmp_path, 1, len(rx))
    (tmp_path / "pick1.dat").write_text("".join(f"{v:.7f}\n" for v in picks[0]), encoding="ascii")
    f = 15.0
    cfg = {"grid": {"nx": 800, "ny": 20, "dh": 0.1}, "wave": "SH", "sources": "src.dat", "receivers": "rec.dat",
           "picks": {"format": "denise", "prefix": "pick"}, "output_dir": "out",
           "check": {"observed": "obs.su.shot{shot}", "synthetic": "syn.su.shot{shot}", "f_start_hz": f,
                     "offsetc_stf_m": 15.0}}
    summary = check(cfg, tmp_path, progress=lambda m: None)
    rows = np.genfromtxt(tmp_path / "out" / "check_traces.csv", delimiter=",", names=True)
    by_rec = {int(r["receiver"]): r for r in rows}
    T = 1.0 / f
    sample_ms = summary["decimated_dt_s"] * 1e3
    report = []
    for n, (phi, tau) in enumerate(cases):
        r = by_rec[near.size + n + 1]
        report.append((phi, tau, r["M1_ms"], r["M2_deg"], r["M4_ms"]))
        if phi == 0.0:
            assert abs(r["M1_ms"] - tau) <= sample_ms + 1e-9, report[-1]
            assert abs(r["M4_ms"]) <= T / 16 * 1e3, report[-1]
        if tau == 0.0 and abs(phi) <= 60.0:
            assert abs(r["M2_deg"] - phi) <= 5.0, report[-1]
    print("F3 (phi, tau, M1, M2, M4):", report)


# ---------------------------------------------------------------------------
# reference R1 (contract section 7), fixed limits
# ---------------------------------------------------------------------------


@pytest.mark.extended
def test_r1a_gradient_limits(c_kernel):
    errs = {}
    for h in (0.2, 0.1, 0.05):
        errs[h], _ = reference.r1a_case(h, backend="c")
    assert max(c["rel_error"].max() for c in errs[0.1]) <= 3e-3
    assert max(c["abs_error_s"].max() for c in errs[0.1]) <= 0.25e-3     # contract section 10
    orders, _ = reference.r1a_order(errs)
    assert min(orders) >= 1.5


@pytest.mark.extended
def test_r1b_two_layers_limit(c_kernel):
    c = reference.r1b_case(0.1, backend="c")
    assert c["rel_error"].max() <= 5e-3
    assert c["abs_error_s"].max() <= 0.25e-3


@pytest.mark.extended
@pytest.mark.parametrize("angle", [0.0, 15.0, 30.0, 45.0])
def test_r1c_slope_limit(c_kernel, angle):
    c = reference.r1c_case(angle, 0.1, backend="c")
    assert c["rel_error"].max() <= 1e-2
    assert c["abs_error_s"].max() <= 0.25e-3
