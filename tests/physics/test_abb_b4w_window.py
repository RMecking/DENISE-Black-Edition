"""B4-W gates: data window, control shots and QC gathers of the A-2 LSRTM,
docs/abb_b4w_window.md (records 187-195).

Expected values come from the definition (NumPy) on the unchanged M9 J/J^T API
or from the plain top mute of A-2; the CGLS driver under test is never its own
reference.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.physics import test_m9b1_elastic_psv_born_production as m9b1
from tests.physics import test_m9c_elastic_psv_migration_driver as canonical
from tests.physics.test_abb_a2_lsrtm import (A2_NAMES, D, F, JT_BOUND, MUTE, Options, Result, born_data,
                                             experiment, image, lib, mode2)  # noqa: F401 (lib is a fixture)
from tests.utilities.elastic_psv_born_reference import lambda_reflector

# Window of the small fixture (offsets are multiples of 10 m up to 80 m):
# band 1 for |h| <= 30 m, cos^2 ramp to 50 m; shift grows by 1e-4 s/m beyond
# 20 m, capped at 7 ms (mute shift 4 ms, ramp 2 ms, NT * DT = 12 ms).
WIN = dict(offset_min=0.0, offset_max=30.0, offset_taper=20.0, shift_slope=1e-4, shift_knee=20.0, shift_max=0.007)
NEUTRAL = dict(offset_min=0.0, offset_max=0.0, offset_taper=0.0, shift_slope=0.0, shift_knee=0.0, shift_max=0.0)
B4W_NAMES = ('RTM_WINDOW', 'RTM_OFFSET_MIN', 'RTM_OFFSET_MAX', 'RTM_OFFSET_TAPER', 'RTM_SHIFT_SLOPE',
             'RTM_SHIFT_KNEE', 'RTM_SHIFT_MAX', 'LSRTM_CONTROL_STRIDE', 'RTM_QC_STRIDE')


def offsets(exp, s):
    """Signed offsets DH (i_r - i_s) of shot s, receivers in request order."""
    si = exp.sources[s][0]
    return np.array([exp.dh * (i - si) for i, _ in exp.receivers])


def ref_window(background, h, nt, dt, a, shift, taper, w):
    """W[t, r] from the definition in docs/abb_b4w_window.md."""
    e = np.abs(background[:, :, 0].astype(np.float64)) + np.abs(background[:, :, 1].astype(np.float64))
    t = (np.arange(nt) + 1) * dt
    pick = np.array([t[np.argmax(e[:, r] >= a * e[:, r].max())] for r in range(e.shape[1])])
    ah = np.abs(h)
    sh = shift + w['shift_slope'] * np.maximum(ah - w['shift_knee'], 0.0)
    if w['shift_max'] > 0:
        sh = np.minimum(sh, w['shift_max'])
    x = t[:, None] - pick[None, :] - sh[None, :]
    top = np.where(x < 0, 0.0, np.where(x >= taper, 1.0, np.sin(np.pi * x / (2 * taper)) ** 2))
    lo, hi, L = w['offset_min'], w['offset_max'], w['offset_taper']
    band = np.ones_like(ah)
    if L > 0:
        band = np.where(ah < lo, np.where(ah > lo - L, np.cos(np.pi * (lo - ah) / (2 * L)) ** 2, 0.0), band)
        if hi > 0:
            band = np.where(ah > hi, np.where(ah < hi + L, np.cos(np.pi * (ah - hi) / (2 * L)) ** 2, 0.0), band)
    else:
        band = np.where((ah >= lo) & ((hi == 0) | (ah < hi)), 1.0, 0.0)
    return top * band[None, :]


def wrun(api, exp, data, *, iterations=0, residual=0, precondition=0, kappa=0.1, common=0, mute=MUTE,
         window=0, win=None, control=0, qc=0, dt=None):
    owner = canonical.RequestOwner(exp, data)
    mu32 = np.ascontiguousarray(exp.mu, np.float32)
    w = dict(NEUTRAL, **(win or {}))
    opt = Options(iterations, residual, precondition, kappa, D(), mu32.ctypes.data_as(F), common,
                  mute[0], mute[1], mute[2], mute[3], exp.nt, exp.dt if dt is None else dt,
                  window, w['offset_min'], w['offset_max'], w['offset_taper'], w['shift_slope'],
                  w['shift_knee'], w['shift_max'], control, qc)
    res = Result()
    status = api.denise_elastic_psv_lsrtm(C.byref(owner.request), C.byref(opt), C.byref(res))
    if status != 0:
        return None
    cells, shape = exp.nx * exp.ny, (exp.ny, exp.nx)
    arr = lambda ptr, n=cells: np.ctypeslib.as_array(ptr, (n,)).copy()
    k = res.iterations_done
    nd = exp.nt * len(exp.receivers) * 2
    out = dict(raw=(arr(res.image_lambda_raw).reshape(shape), arr(res.image_mu_raw).reshape(shape)),
               w=None if not res.w_common else arr(res.w_common).reshape(shape),
               done=k, stopped=res.stopped, true_misfit=res.true_misfit, control_shots=res.control_shots,
               control_true=res.control_true_misfit, eps=res.eps_common, qc={})
    if k:
        out['it_l'] = arr(res.iterate_lambda, k * cells).reshape((k,) + shape)
        out['it_m'] = arr(res.iterate_mu, k * cells).reshape((k,) + shape)
        out['misfit'] = arr(res.misfit, k + 1)
        out['adj'] = arr(res.adjoint_relative, k)
        if res.control_misfit:
            out['control'] = arr(res.control_misfit, k + 1)
    for q in range(res.qc_count):
        get = lambda p: np.ctypeslib.as_array(p[q], (nd,)).copy().reshape(exp.nt, len(exp.receivers), 2)
        out['qc'][res.qc_shot[q]] = dict(weight=get(res.qc_weight), background=get(res.qc_background),
                                         born=get(res.qc_born))
    api.denise_elastic_psv_lsrtm_result_destroy(C.byref(res))
    return out


def lambda_mu_data(api, exp, seed):
    rng = np.random.default_rng(seed)
    ops = [m9b1.Operator(api, exp, s) for s in range(len(exp.sources))]
    background = [op.prepare() for op in ops]
    data = []
    for op, f in zip(ops, background):
        born = op.j(lambda_reflector(exp), (0.3 * lambda_reflector(exp)).astype(np.float32))
        noise = 0.05 * np.std(born) * rng.standard_normal(born.shape)
        data.append((f.astype(np.float64) + born + noise).astype(np.float32))
    return ops, background, data


# ---------------------------------------------------------------------------
def test_window_weight_known_answer_and_qc_gathers(lib):
    """Band factor 1 / 0.5 / 0 at |h| = 0 / 20 / 40 m; whole weight against the
    definition; QC background and Born gathers against the M9 operator API."""
    exp = experiment()
    ops, background, data = lambda_mu_data(lib, exp, 187)
    got = wrun(lib, exp, data, iterations=2, residual=1, window=1, win=WIN, qc=1)
    assert got is not None and sorted(got['qc']) == [0, 1, 2]
    seen = set()
    for s, op in enumerate(ops):
        h = offsets(exp, s)
        qc = got['qc'][s]
        assert np.array_equal(qc['weight'][:, :, 0], qc['weight'][:, :, 1])
        ref = ref_window(background[s], h, exp.nt, exp.dt, *MUTE[1:], WIN)
        np.testing.assert_allclose(qc['weight'][:, :, 0], ref, rtol=0, atol=1e-6)
        assert qc['background'].tobytes() == background[s].tobytes()
        born = op.j(got['it_l'][-1].astype(np.float32), got['it_m'][-1].astype(np.float32))
        assert qc['born'].tobytes() == born.tobytes()
    # Band alone (no offset shift): on the last sample the top weight is 1
    # wherever the plain mute is open, so the weight is the band factor.
    band_only = dict(offset_max=10.0, offset_taper=20.0)
    got = wrun(lib, exp, data, iterations=1, residual=1, window=1, win=band_only, qc=1)
    for s in range(len(ops)):
        h = offsets(exp, s)
        top = ref_window(background[s], h, exp.nt, exp.dt, *MUTE[1:], NEUTRAL)[-1]
        last = got['qc'][s]['weight'][-1, :, 0].astype(np.float64)
        for r, a in enumerate(np.abs(h)):
            expected = {0: 1.0, 20: 0.5, 40: 0.0, 60: 0.0, 80: 0.0}.get(int(round(a)))
            if expected is not None and top[r] == 1.0:
                assert abs(last[r] - expected) <= 1e-7, (s, r, a, last[r])
                seen.add(int(round(a)))
    for op in ops:
        op.close()
    assert {0, 20, 40} <= seen   # the fixture reaches all three band values (|h| >= 60 m stays muted)


def test_neutral_window_is_bitwise_the_plain_mute(lib):
    exp = experiment()
    _, _, data = lambda_mu_data(lib, exp, 188)
    a = wrun(lib, exp, data, iterations=3, residual=1, precondition=1, common=1)
    b = wrun(lib, exp, data, iterations=3, residual=1, precondition=1, common=1, window=1, win=NEUTRAL)
    for key in ('it_l', 'it_m', 'misfit', 'adj', 'w'):
        assert a[key].tobytes() == b[key].tobytes(), key
    assert a['raw'][0].tobytes() == b['raw'][0].tobytes() and a['true_misfit'] == b['true_misfit']


def test_offset_classes_partition_the_rtm_image(lib):
    """Hard classes [0, 20), [20, 40), [40, inf) of J^T W^2 d add up to the full image."""
    exp = experiment()
    _, _, data = lambda_mu_data(lib, exp, 189)
    full = wrun(lib, exp, data, residual=1, window=1, win=NEUTRAL)['raw']
    parts = [wrun(lib, exp, data, residual=1, window=1, win=dict(offset_min=lo, offset_max=hi))['raw']
             for lo, hi in ((0.0, 20.0), (20.0, 40.0), (40.0, 0.0))]
    for c in range(2):
        total = sum(p[c] for p in parts)
        assert np.linalg.norm(total - full[c]) <= 1e-6 * np.linalg.norm(full[c]), c
        assert all(np.linalg.norm(p[c]) > 0 for p in parts)


def test_window_operator_dot_product_and_solver(lib):
    exp = experiment()
    data = born_data(lib, exp, lambda_reflector(exp), np.zeros_like(exp.mu))
    got = wrun(lib, exp, data, iterations=5, precondition=1, common=1, window=1, win=WIN)
    assert np.all(got['adj'] <= JT_BOUND), got['adj']
    assert got['stopped'] == 0 and np.all(np.diff(got['misfit']) < 0), got['misfit']
    m = 1.0 / np.sqrt(got['w'] + got['eps'])
    rng = np.random.default_rng(190)
    x = rng.standard_normal((2, exp.ny, exp.nx)) * 1e7
    lhs = rhs = 0.0
    for s in range(len(exp.sources)):
        y = rng.standard_normal((exp.nt, len(exp.receivers), 2)).astype(np.float32)
        op = m9b1.Operator(lib, exp, s); background = op.prepare()
        w = ref_window(background, offsets(exp, s), exp.nt, exp.dt, *MUTE[1:], WIN)[:, :, None]
        jx = (op.j((m * x[0]).astype(np.float32), (m * x[1]).astype(np.float32)).astype(np.float64) * w)
        gl, gm = op.jt((y.astype(np.float64) * w).astype(np.float32))
        op.close()
        lhs += float(np.sum(jx * y.astype(np.float64)))
        rhs += float(np.sum(x[0] * m * gl) + np.sum(x[1] * m * gm))
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs)) <= JT_BOUND


def test_control_shots_are_held_out_of_the_illumination(lib):
    """Shot 1 is the control shot for stride 3; W and the raw image equal a run without it."""
    exp = experiment()
    _, _, data = lambda_mu_data(lib, exp, 191)
    got = wrun(lib, exp, data, iterations=1, residual=1, precondition=1, common=1, window=1, win=WIN, control=3)
    sub = replace(exp, sources=exp.sources[1:])
    ref = wrun(lib, sub, data[1:], iterations=1, residual=1, precondition=1, common=1, window=1, win=WIN)
    assert got['control_shots'] == 1
    assert got['w'].tobytes() == ref['w'].tobytes()
    assert got['raw'][0].tobytes() == ref['raw'][0].tobytes()
    assert got['misfit'][0] == ref['misfit'][0]


def test_solver_matches_numpy_cgls_with_window_and_control_shot(lib):
    """min 1/2 ||W (J y - (d - F))||^2 over shots 2, 3; shot 1 (stride 3) carries
    r_c = W (d - F) - W J y_k. FP64 CGLS from the definition on the J/J^T API."""
    exp = experiment()
    ops, background, data = lambda_mu_data(lib, exp, 192)
    n = 4
    got = wrun(lib, exp, data, iterations=n, residual=1, window=1, win=WIN, control=3)
    assert got['done'] == n and got['stopped'] == 0
    w = [ref_window(f, offsets(exp, s), exp.nt, exp.dt, *MUTE[1:], WIN) for s, f in enumerate(background)]
    b = [d - f for d, f in zip(data, background)]                       # FP32 subtraction, as d_refl
    wd = lambda x, s: x.astype(np.float64) * w[s][:, :, None]
    inv, ctl = [1, 2], [0]
    jy = lambda p, s: wd(ops[s].j(p[0].astype(np.float32), p[1].astype(np.float32)), s)
    def at(r):
        g = np.zeros((2, exp.ny, exp.nx))
        for s in inv:
            gl, gm = ops[s].jt(wd(r[s], s).astype(np.float32)); g[0] += gl; g[1] += gm
        return g
    mu_fluid = exp.mu == 0.0
    r = {s: wd(b[s], s) for s in range(3)}
    y = np.zeros((2, exp.ny, exp.nx)); sv = at(r); sv[1][mu_fluid] = 0; p = sv.copy(); gamma = float(np.sum(sv * sv))
    half = lambda idx: 0.5 * sum(float(np.sum(r[s] ** 2)) for s in idx)
    misfit, control, iterates = [half(inv)], [half(ctl)], []
    for _ in range(n):
        q = {s: jy(p, s) for s in range(3)}
        alpha = gamma / sum(float(np.sum(q[s] ** 2)) for s in inv)
        y = y + alpha * p
        r = {s: r[s] - alpha * q[s] for s in range(3)}
        sv = at(r); sv[1][mu_fluid] = 0; g_new = float(np.sum(sv * sv)); p = sv + (g_new / gamma) * p; gamma = g_new
        misfit.append(half(inv)); control.append(half(ctl)); iterates.append(y.copy())
    true = {s: float(np.sum((wd(b[s], s) - jy(y, s)) ** 2)) for s in range(3)}
    for op in ops:
        op.close()
    np.testing.assert_allclose(got['misfit'], misfit, rtol=1e-6, atol=0)
    np.testing.assert_allclose(got['control'], control, rtol=1e-6, atol=0)
    assert control[-1] < control[0]          # the held-out shot is explained too
    assert abs(got['true_misfit'] - 0.5 * (true[1] + true[2])) <= 1e-6 * got['true_misfit']
    assert abs(got['control_true'] - 0.5 * true[0]) <= 1e-6 * got['control_true']
    for k in range(n):
        for name, c in (('it_l', 0), ('it_m', 1)):
            ref = iterates[k][c]
            assert np.linalg.norm(got[name][k] - ref) <= 1e-6 * np.linalg.norm(ref), (k, name)


@pytest.mark.parametrize('kw', [
    dict(window=2),
    dict(window=1, mute=(0, 0.0, 0.0, 0.0)),
    dict(window=1, win=dict(offset_min=-1.0)),
    dict(window=1, win=dict(offset_min=40.0, offset_max=30.0)),
    dict(window=1, win=dict(offset_taper=-1.0)),
    dict(window=1, win=dict(shift_slope=-1e-4)),
    dict(window=1, win=dict(shift_knee=-1.0)),
    dict(window=1, win=dict(shift_max=0.001)),       # below the mute shift
    dict(window=0, win=dict(offset_max=30.0)),       # window settings without the window
    dict(control=1, iterations=1),
    dict(control=3, iterations=0),
    dict(qc=-1, iterations=1),
    dict(qc=1, iterations=0),
])
def test_invalid_window_options_fail(lib, kw):
    exp = experiment()
    data = born_data(lib, exp, lambda_reflector(exp), np.zeros_like(exp.mu))
    kw = dict(kw); kw.setdefault('iterations', 1)
    assert wrun(lib, exp, data, **kw) is None


# ---------------------------------------------------------------------------
# Executable MODE=2 (records 187-195)
def b4w_deck(directory: Path, a2, b4w, a3=None):
    path = directory / 'denise.inp'
    a2 = tuple(a2) + (0,) * (10 - len(a2))
    lines = [f'# record {n}\nA_PLACEHOLDER_{n} =0\n' for n in range(123, 154)]
    lines += [f'# record {n}\n{k} ={v}\n' for n, (k, v) in enumerate(zip(A2_NAMES, a2), start=154)]
    a3 = a3 or (0, 0, 0, 0, 0)
    lines += [f'# record {n}\n{k} ={v}\n' for n, (k, v) in enumerate(zip(
        ('RFWI_ITER', 'RFWI_SMOOTH', 'RFWI_PARAM', 'RFWI_STEP', 'RFWI_CGLS'), a3), start=164)]
    lines += [f'# record {n}\nB_PLACEHOLDER_{n} =0\n' for n in range(169, 187)]
    lines += [f'# record {n}\n{k} ={v}\n' for n, (k, v) in enumerate(zip(B4W_NAMES, b4w), start=187)]
    path.write_text(path.read_text() + ''.join(lines))


A2_RUN = (3, 1, 0, 0, 0, 0, 1, '0.0099999998', '0.004', '0.002')
B4W_RUN = (1, 0, 30, 20, '0.0001', 20, '0.007', 3, 1)


def f32(v):
    return float(np.float32(v))


@pytest.fixture(scope='module')
def b4w_data(lib):
    out = {}
    for kind in ('interior', 'active_cpml'):
        exp = experiment(kind)
        _, _, data = lambda_mu_data(lib, exp, 193)
        out[kind] = (exp, data)
    # Pure Born data (no F(m0) inside): CPU and CUDA can be compared without the
    # FP32 cancellation of d - F, whose small F difference (~5e-7) would be
    # amplified by |F| / |d - F| (as for A-2 with RTM_DATA_RESIDUAL = 1).
    exp = experiment('active_cpml')
    out['active_cpml_born'] = (exp, born_data(lib, exp, lambda_reflector(exp), np.zeros_like(exp.mu)))
    return out


def write_case(directory, b4w_data, kind='interior'):
    exp, data = b4w_data[kind]
    canonical._write_mode2_case(directory, exp, data)
    return exp, data


def qc_file(directory, shot, name, exp):
    return np.fromfile(directory / 'image' / f'm9c.lsrtm_qc.shot_{shot}.{name}.bin', np.float32).reshape(
        exp.nt, len(exp.receivers))


@pytest.mark.integration
def test_mode2_window_control_qc_match_library(tmp_path, lib, denise_binary, b4w_data):
    exp, data = write_case(tmp_path, b4w_data)
    b4w_deck(tmp_path, A2_RUN, B4W_RUN)
    p = mode2(tmp_path, denise_binary)
    assert p.returncode == 0, p.stdout
    win = dict(offset_min=0.0, offset_max=30.0, offset_taper=20.0, shift_slope=f32(0.0001),
               shift_knee=20.0, shift_max=f32(0.007))
    ref = wrun(lib, exp, data, iterations=3, residual=1, mute=(1, f32(0.0099999998), f32(0.004), f32(0.002)),
               window=1, win=win, control=3, qc=1, dt=f32(exp.dt))
    assert image(tmp_path, 'image_lambda_raw', exp).tobytes() == ref['raw'][0].tobytes()
    assert image(tmp_path, 'lsrtm_lambda', exp).tobytes() == ref['it_l'][2].tobytes()
    assert image(tmp_path, 'lsrtm_mu', exp).tobytes() == ref['it_m'][2].tobytes()
    text = (tmp_path / 'image' / 'm9c.lsrtm_misfit.txt').read_text()
    assert '# RTM_WINDOW 1' in text and '# B4-W control shots (held out): 1' in text
    rows = [l.split() for l in text.splitlines() if l.startswith('c')]
    assert [float(r[1]) for r in rows] == [float(f'{v:.17g}') for v in ref['control']]
    for s in range(len(exp.sources)):
        q = ref['qc'][s]
        assert qc_file(tmp_path, s + 1, 'weight', exp).tobytes() == np.ascontiguousarray(q['weight'][:, :, 0]).tobytes()
        for c, comp in enumerate(('vx', 'vy')):
            assert qc_file(tmp_path, s + 1, f'background.{comp}', exp).tobytes() == \
                np.ascontiguousarray(q['background'][:, :, c]).tobytes()
            assert qc_file(tmp_path, s + 1, f'born.{comp}', exp).tobytes() == \
                np.ascontiguousarray(q['born'][:, :, c]).tobytes()


@pytest.mark.integration
def test_mode2_records_zero_change_nothing(tmp_path, denise_binary, b4w_data):
    first, second = tmp_path / 'a', tmp_path / 'b'
    for d in (first, second):
        d.mkdir(); write_case(d, b4w_data)
    b4w_deck(first, A2_RUN, (0,) * 9)
    b4w_deck(second, A2_RUN, (1, 0, 0, 0, 0, 0, 0, 0, 0))   # neutral window
    assert mode2(first, denise_binary).returncode == 0 and mode2(second, denise_binary).returncode == 0
    for n in ('image_lambda_raw', 'image_mu_raw', 'lsrtm_lambda', 'lsrtm_mu'):
        assert (first / 'image' / f'm9c.{n}.bin').read_bytes() == (second / 'image' / f'm9c.{n}.bin').read_bytes()
    assert not any('lsrtm_qc' in q.name for q in (first / 'image').iterdir())


@pytest.mark.integration
@pytest.mark.parametrize('b4w,fragment', [
    ((2, 0, 0, 0, 0, 0, 0, 0, 0), 'RTM_WINDOW (record 187)'),
    ((0, 0, 30, 0, 0, 0, 0, 0, 0), 'records 188-193 must be 0'),
    ((1, -1, 0, 0, 0, 0, 0, 0, 0), 'RTM_OFFSET_MIN (record 188)'),
    ((1, 40, 30, 0, 0, 0, 0, 0, 0), 'RTM_OFFSET_MAX (record 189)'),
    ((1, 0, 0, -1, 0, 0, 0, 0, 0), 'RTM_OFFSET_TAPER (record 190)'),
    ((1, 0, 0, 0, -1, 0, 0, 0, 0), 'RTM_SHIFT_SLOPE (record 191)'),
    ((1, 0, 0, 0, 0, -1, 0, 0, 0), 'RTM_SHIFT_KNEE (record 192)'),
    ((1, 0, 0, 0, 0, 0, '0.001', 0, 0), 'RTM_SHIFT_MAX (record 193)'),
    ((0, 0, 0, 0, 0, 0, 0, 1, 0), 'LSRTM_CONTROL_STRIDE (record 194)'),
    ((0, 0, 0, 0, 0, 0, 0, 0, -1), 'RTM_QC_STRIDE (record 195)'),
])
def test_mode2_invalid_b4w_records_fail_closed(tmp_path, denise_binary, b4w_data, b4w, fragment):
    write_case(tmp_path, b4w_data)
    b4w_deck(tmp_path, A2_RUN, b4w)
    p = mode2(tmp_path, denise_binary)
    assert p.returncode != 0 and fragment in p.stdout, p.stdout
    assert not (tmp_path / 'image' / 'm9c.image_lambda_raw.bin').exists()


@pytest.mark.integration
def test_mode2_window_needs_topmute_and_lsrtm(tmp_path, denise_binary, b4w_data):
    a, b = tmp_path / 'a', tmp_path / 'b'
    for d in (a, b):
        d.mkdir(); write_case(d, b4w_data)
    b4w_deck(a, (3, 1, 0, 0, 0, 0), (1, 0, 30, 0, 0, 0, 0, 0, 0))
    b4w_deck(b, (0, 1, 0, 0, 0, 0, 1, '0.01', '0.004', '0.002'), (1, 0, 30, 0, 0, 0, 0, 0, 1))
    pa, pb = mode2(a, denise_binary), mode2(b, denise_binary)
    assert pa.returncode != 0 and 'needs RTM_TOPMUTE' in pa.stdout, pa.stdout
    assert pb.returncode != 0 and 'RTM_QC_STRIDE (record 195)' in pb.stdout, pb.stdout


@pytest.mark.integration
@pytest.mark.parametrize('mode', (0, 1))
def test_b4w_records_rejected_outside_m9_mode2(tmp_path, denise_binary, b4w_data, mode):
    write_case(tmp_path, b4w_data)
    b4w_deck(tmp_path, (0,) * 10, (0, 0, 0, 0, 0, 0, 0, 0, 2))
    t = (tmp_path / 'denise.inp').read_text()
    (tmp_path / 'denise.inp').write_text(t.replace('MODE =2', f'MODE ={mode}'))
    p = mode2(tmp_path, denise_binary)
    assert p.returncode != 0 and 'B4-W records 187-195' in p.stdout, p.stdout


@pytest.mark.integration
def test_mode2_a3_rejects_the_window(tmp_path, denise_binary, b4w_data):
    write_case(tmp_path, b4w_data)
    b4w_deck(tmp_path, (1, 1, 0, 0, 0, 0, 1, '0.01', '0.004', '0.002'), B4W_RUN, a3=(1, 30, 0, '0.02', 2))
    p = mode2(tmp_path, denise_binary)
    assert p.returncode != 0 and 'A-3 does not use the B4-W window' in p.stdout, p.stdout


@pytest.mark.integration
@pytest.mark.parametrize('top', ((2, 1), (2, 2)))
def test_mode2_mpi_window_matches_serial(tmp_path, denise_binary, b4w_data, top):
    serial, mpi = tmp_path / 's', tmp_path / 'm'
    b4w = (1, 0, 150, 50, '0.0001', 100, 0, 2, 1)   # active_cpml: offsets up to 330 m; shot 1 is control
    for d in (serial, mpi):
        d.mkdir(); exp, _ = write_case(d, b4w_data, 'active_cpml')
        b4w_deck(d, (3, 1, 0, 0, 0, 0, 1, '0.01', '0.004', '0.002'), b4w)
    a, b = mode2(serial, denise_binary), mode2(mpi, denise_binary, top)
    assert a.returncode == 0, a.stdout
    assert b.returncode == 0, b.stdout
    for name in ('image_lambda_raw', 'lsrtm_lambda', 'lsrtm_mu'):
        x, y = image(serial, name, exp), image(mpi, name, exp)
        assert np.linalg.norm(x - y) <= 1e-9 * np.linalg.norm(x), name
    rows = lambda d: [float(l.split()[1]) for l in (d / 'image' / 'm9c.lsrtm_misfit.txt').read_text().splitlines()
                      if l.startswith('c')]
    np.testing.assert_allclose(rows(mpi), rows(serial), rtol=1e-9)
    for s in (1, 2):
        assert np.max(np.abs(qc_file(serial, s, 'weight', exp) - qc_file(mpi, s, 'weight', exp))) <= 1e-6
        for name in ('background.vx', 'born.vy'):
            x, y = qc_file(serial, s, name, exp), qc_file(mpi, s, name, exp)
            assert np.linalg.norm(x - y) <= 1e-6 * np.linalg.norm(x), (s, name)


@pytest.fixture(scope='session')
def cuda_binary(denise_binary):
    candidate = denise_binary.with_name('denise_cuda')
    if not candidate.is_file():
        pytest.skip(f'CUDA executable prerequisite unavailable: {candidate}')
    return candidate


@pytest.mark.integration
@pytest.mark.optional_prerequisite
def test_mode2_cuda_window_matches_cpu(tmp_path, denise_binary, cuda_binary, b4w_data):
    cpu, gpu = tmp_path / 'c', tmp_path / 'g'
    b4w = (1, 0, 150, 50, '0.0001', 100, 0, 2, 1)
    for d in (cpu, gpu):
        d.mkdir(); exp, _ = write_case(d, b4w_data, 'active_cpml_born')
        b4w_deck(d, (3, 0, 0, 0, 0, 0, 1, '0.01', '0.004', '0.002'), b4w)   # d itself, no d - F
    a, b = mode2(cpu, denise_binary), mode2(gpu, cuda_binary)
    assert a.returncode == 0, a.stdout
    assert b.returncode == 0, b.stdout
    for name in ('image_lambda_raw', 'lsrtm_lambda', 'lsrtm_mu'):
        x, y = image(cpu, name, exp), image(gpu, name, exp)
        assert np.linalg.norm(x - y) <= 1e-4 * np.linalg.norm(x), name
    for s in (1, 2):
        assert np.max(np.abs(qc_file(cpu, s, 'weight', exp) - qc_file(gpu, s, 'weight', exp))) <= 1e-6
