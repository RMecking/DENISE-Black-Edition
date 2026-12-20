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
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from tools.denise_case.model_io import read_grid, write_grid
from tools.denise_tomo import eikonal, reference
from tools.denise_tomo.check import check, trace_measures
from tools.denise_tomo.core import fd_onsets, build, gradient_times, invert, write_invert_outputs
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
