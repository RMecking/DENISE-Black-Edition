"""A-2 gates: LSRTM (CGLS) on the M9 Born operator, docs/abb_a2_lsrtm.md.

Expected values come from the definitions (NumPy) or from the unchanged M9
operator API; the CGLS driver under test is never its own reference.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import replace
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from tests.physics import test_m9b1_elastic_psv_born_production as m9b1
from tests.physics import test_m9c_elastic_psv_migration_driver as canonical
from tests.utilities.elastic_psv_born_reference import lambda_reflector, make_experiment

D = C.POINTER(C.c_double)
F = C.POINTER(C.c_float)
JT_BOUND = 6e-5  # frozen M9 J^T bound (docs/m9d3_elastic_psv_free_surface.md)


class Options(C.Structure):
    _fields_ = [('iterations', C.c_int), ('data_residual', C.c_int), ('precondition', C.c_int),
                ('kappa', C.c_double), ('taper', D), ('mu', F), ('want_common_map', C.c_int),
                ('topmute', C.c_int), ('mute_threshold', C.c_double), ('mute_shift', C.c_double),
                ('mute_taper', C.c_double), ('nt', C.c_int), ('dt', C.c_double),
                # B4-W (records 187-195), 0 = off
                ('window', C.c_int), ('offset_min', C.c_double), ('offset_max', C.c_double),
                ('offset_taper', C.c_double), ('shift_slope', C.c_double), ('shift_knee', C.c_double),
                ('shift_max', C.c_double), ('control_stride', C.c_int), ('qc_stride', C.c_int)]


class Result(C.Structure):
    _fields_ = [('cells', C.c_size_t), ('image_lambda_raw', D), ('image_mu_raw', D),
                ('w_common', D), ('w_lambda', D), ('w_mu', D),
                ('eps_common', C.c_double), ('eps_lambda', C.c_double), ('eps_mu', C.c_double),
                ('iterations_done', C.c_int), ('iterate_lambda', D), ('iterate_mu', D),
                ('misfit', D), ('adjoint_relative', D), ('true_misfit', C.c_double), ('stopped', C.c_int),
                # B4-W control shots and QC gathers
                ('control_shots', C.c_int), ('control_misfit', D), ('control_true_misfit', C.c_double),
                ('qc_count', C.c_int), ('qc_shot', C.POINTER(C.c_int)), ('qc_weight', C.POINTER(F)),
                ('qc_background', C.POINTER(F)), ('qc_born', C.POINTER(F))]


@pytest.fixture(scope='session')
def lib(tmp_path_factory, repository_root: Path):
    out = tmp_path_factory.mktemp('a2') / 'libdenise_a2.so'
    cc = shutil.which('cc') or shutil.which('gcc')
    subprocess.run([cc, '-std=c99', '-O2', '-Wall', '-Wextra', '-Werror', '-pedantic', '-fPIC', '-shared',
                    '-I', str(repository_root / 'include'),
                    *(str(repository_root / 'src/PSV' / n) for n in (
                        'elastic_psv_born.c', 'elastic_psv_migration.c',
                        'elastic_psv_image_conditioning.c', 'elastic_psv_lsrtm.c')),
                    '-lm', '-o', str(out)], check=True)
    api = C.CDLL(str(out))
    api.denise_elastic_psv_lsrtm.argtypes = [C.POINTER(canonical.MigrationRequest), C.POINTER(Options), C.POINTER(Result)]
    api.denise_elastic_psv_lsrtm_last_error.restype = C.c_char_p
    api.denise_elastic_psv_lsrtm_result_destroy.argtypes = [C.POINTER(Result)]
    api.denise_elastic_psv_receiver_taper.argtypes = [C.c_int, C.c_int, C.c_double, C.c_int,
                                                      C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_double, C.c_double, D]
    api.denise_elastic_psv_migrate.argtypes = [C.POINTER(canonical.MigrationRequest), C.POINTER(canonical.MigrationResult)]
    api.denise_elastic_psv_migration_result_destroy.argtypes = [C.POINTER(canonical.MigrationResult)]
    api.denise_elastic_psv_migration_last_error.restype = C.c_char_p
    api.denise_elastic_psv_born_create.argtypes = [C.POINTER(m9b1.Config), C.POINTER(C.c_void_p)]
    api.denise_elastic_psv_born_prepare.argtypes = [C.c_void_p, F]
    api.denise_elastic_psv_born_apply_j.argtypes = [C.c_void_p, F, F, F]
    api.denise_elastic_psv_born_apply_jt.argtypes = [C.c_void_p, F, D, D]
    api.denise_elastic_psv_born_copy_strain.argtypes = [C.c_void_p, C.c_int, F]
    api.denise_elastic_psv_born_destroy.argtypes = [C.POINTER(C.c_void_p)]
    api.denise_elastic_psv_born_last_error.restype = C.c_char_p
    return api


def experiment(kind='interior', fluid=False):
    exp = make_experiment(kind)
    if kind == 'interior':
        exp = replace(exp, sources=((17, 16), (25, 22), (21, 19)))
    if fluid:
        mu = exp.mu.copy(); mu[:6] = 0.0
        exp = replace(exp, mu=mu)
    return exp


def born_data(api, exp, dl, dm):
    data = []
    for s in range(len(exp.sources)):
        op = m9b1.Operator(api, exp, s)
        op.prepare(); data.append(op.j(dl, dm)); op.close()
    return data


def run(api, exp, data, *, iterations=0, residual=0, precondition=0, kappa=0.1, taper=None, common=0, mute=None, dt=None):
    owner = canonical.RequestOwner(exp, data)
    mu32 = np.ascontiguousarray(exp.mu, np.float32)
    t = None if taper is None else np.ascontiguousarray(taper, np.float64)
    m = mute or (0, 0.0, 0.0, 0.0)
    opt = Options(iterations, residual, precondition, kappa,
                  t.ctypes.data_as(D) if t is not None else D(), mu32.ctypes.data_as(F), common,
                  m[0], m[1], m[2], m[3], exp.nt, exp.dt if dt is None else dt)
    res = Result()
    status = api.denise_elastic_psv_lsrtm(C.byref(owner.request), C.byref(opt), C.byref(res))
    assert status == 0, api.denise_elastic_psv_lsrtm_last_error().decode()
    cells, shape = exp.nx * exp.ny, (exp.ny, exp.nx)
    arr = lambda ptr, n=cells: None if not ptr else np.ctypeslib.as_array(ptr, (n,)).copy()
    k = res.iterations_done
    out = dict(raw=(arr(res.image_lambda_raw).reshape(shape), arr(res.image_mu_raw).reshape(shape)),
               w=None if not res.w_common else arr(res.w_common).reshape(shape),
               wl=None if not res.w_lambda else arr(res.w_lambda).reshape(shape),
               wm=None if not res.w_mu else arr(res.w_mu).reshape(shape),
               eps=(res.eps_common, res.eps_lambda, res.eps_mu), done=k, stopped=res.stopped,
               true_misfit=res.true_misfit)
    if k:
        out['it_l'] = arr(res.iterate_lambda, k * cells).reshape((k,) + shape)
        out['it_m'] = arr(res.iterate_mu, k * cells).reshape((k,) + shape)
        out['misfit'] = arr(res.misfit, k + 1)
        out['adj'] = arr(res.adjoint_relative, k)
    api.denise_elastic_psv_lsrtm_result_destroy(C.byref(res))
    return out


def ref_taper(nx, ny, dh, ri, rj, radius, floor):
    j, i = np.mgrid[:ny, :nx]
    t = np.ones((ny, nx))
    for a, b in zip(ri, rj):
        r = dh * np.sqrt((i - a) ** 2.0 + (j - b) ** 2.0)
        tk = np.where(r < radius, floor + (1 - floor) * np.sin(np.pi * r / (2 * radius)) ** 2, 1.0)
        t = np.minimum(t, tk)
    return t


def ref_class_maps(api, exp):
    wl = np.zeros((exp.ny, exp.nx)); wm = np.zeros_like(wl)
    for s in range(len(exp.sources)):
        op = m9b1.Operator(api, exp, s); op.prepare()
        slot = np.empty((4, exp.ny, exp.nx), np.float32)
        a, b = np.zeros_like(wl), np.zeros_like(wl)
        for t in range(exp.nt):
            assert api.denise_elastic_psv_born_copy_strain(op.context, t, slot.ctypes.data_as(F)) == 0
            q = slot.astype(np.float64)
            tt = q[0] + q[3]; u = q[2] + q[1]
            a = a + 2.0 * (tt * tt)
            sm = 4.0 * (q[0] * q[0]); sm = sm + 4.0 * (q[3] * q[3]); sm = sm + u * u
            b = b + sm
        op.close()
        wl = wl + a; wm = wm + b
    return wl, wm


def ref_mute_weights(background, nt, dt, a, shift, taper):
    """W[t, r] from the definition: pick at a * max(|F_vx| + |F_vy|), sin^2 ramp."""
    e = np.abs(background[:, :, 0].astype(np.float64)) + np.abs(background[:, :, 1].astype(np.float64))
    t = (np.arange(nt) + 1) * dt
    pick = np.array([t[np.argmax(e[:, r] >= a * e[:, r].max())] for r in range(e.shape[1])])
    x = t[:, None] - pick[None, :] - shift
    w = np.where(x < 0, 0.0, np.where(x >= taper, 1.0, np.sin(np.pi * x / (2 * taper)) ** 2))
    return w


def muted(x, w):
    return (x.astype(np.float64) * w[:, :, None]).astype(np.float32)


MUTE = (1, 0.01, 0.004, 0.002)  # small fixture: NT * DT = 12 ms


def cosine(a, b):
    return float(np.sum(a * b) / math.sqrt(np.sum(a * a) * np.sum(b * b)))


# ---------------------------------------------------------------------------
def test_receiver_taper_matches_definition(lib):
    ri = np.array([3, 10, 11], np.int32); rj = np.array([4, 4, 9], np.int32)
    out = np.empty((15, 20))
    assert lib.denise_elastic_psv_receiver_taper(20, 15, 10.0, 3, ri.ctypes.data_as(C.POINTER(C.c_int)),
                                                 rj.ctypes.data_as(C.POINTER(C.c_int)), 30.0, 0.0, out.ctypes.data_as(D)) == 0
    np.testing.assert_allclose(out, ref_taper(20, 15, 10.0, ri, rj, 30.0, 0.0), rtol=0, atol=2e-16)
    assert out[4, 3] == 0.0 and out[9, 11] == 0.0 and out.max() == 1.0
    for radius, floor in ((5.0, 0.0), (30.0, 1.0), (30.0, -0.1), (float('nan'), 0.0)):
        assert lib.denise_elastic_psv_receiver_taper(20, 15, 10.0, 3, ri.ctypes.data_as(C.POINTER(C.c_int)),
                                                     rj.ctypes.data_as(C.POINTER(C.c_int)), radius, floor, out.ctypes.data_as(D)) != 0


@pytest.mark.parametrize('iterations,precondition', ((0, 0), (3, 0), (3, 1), (3, 2)))
def test_raw_image_is_the_migration_image(lib, iterations, precondition):
    exp = experiment()
    data = born_data(lib, exp, lambda_reflector(exp), np.zeros_like(exp.mu))
    ref, _ = canonical._run(lib, canonical.RequestOwner(exp, data))
    got = run(lib, exp, data, iterations=iterations, precondition=precondition)
    assert got['raw'][0].tobytes() == ref[0].tobytes() and got['raw'][1].tobytes() == ref[1].tobytes()


def test_data_residual_raw_is_jt_of_d_minus_background(lib):
    exp = experiment()
    rng = np.random.default_rng(154)
    data = [rng.standard_normal((exp.nt, len(exp.receivers), 2)).astype(np.float32) for _ in exp.sources]
    expected_l = np.zeros((exp.ny, exp.nx)); expected_m = np.zeros_like(expected_l)
    for s, d in enumerate(data):
        op = m9b1.Operator(lib, exp, s)
        background = op.prepare()
        gl, gm = op.jt(d - background)
        op.close()
        expected_l = expected_l + gl; expected_m = expected_m + gm
    got = run(lib, exp, data, residual=1)
    assert got['raw'][0].tobytes() == expected_l.tobytes()
    assert got['raw'][1].tobytes() == expected_m.tobytes()


def test_first_iterate_is_raw_image_up_to_a_factor(lib):
    exp = experiment()
    data = born_data(lib, exp, lambda_reflector(exp), np.zeros_like(exp.mu))
    got = run(lib, exp, data, iterations=1)
    for k in (0, 1):
        it = got['it_l' if k == 0 else 'it_m'][0]
        assert cosine(it, got['raw'][k]) > 1 - 1e-12


def test_first_iterate_with_common_map_is_the_a1_compensated_image(lib):
    exp = experiment()
    data = born_data(lib, exp, lambda_reflector(exp), np.zeros_like(exp.mu))
    got = run(lib, exp, data, iterations=1, precondition=1, common=1)
    eps = 0.1 * np.median(got['w'])
    assert got['eps'][0] == eps
    compensated = got['raw'][0] / (got['w'] + eps)
    assert cosine(got['it_l'][0], compensated) > 1 - 1e-12


def test_class_maps_match_definition(lib):
    exp = experiment()
    data = born_data(lib, exp, lambda_reflector(exp), np.zeros_like(exp.mu))
    got = run(lib, exp, data, iterations=1, precondition=2)
    wl, wm = ref_class_maps(lib, exp)
    assert got['wl'].tobytes() == wl.tobytes() and got['wm'].tobytes() == wm.tobytes()
    assert got['eps'][1] == 0.1 * np.median(wl) and got['eps'][2] == 0.1 * np.median(wm)


@pytest.mark.parametrize('precondition', (1, 2))
def test_preconditioned_operator_dot_product_with_taper_and_residual(lib, precondition):
    exp = experiment()
    rng = np.random.default_rng(155)
    data = [rng.standard_normal((exp.nt, len(exp.receivers), 2)).astype(np.float32) for _ in exp.sources]
    ri = [i - 1 for i, _ in exp.receivers]; rj = [j - 1 for _, j in exp.receivers]
    taper = ref_taper(exp.nx, exp.ny, exp.dh, ri, rj, 2.5 * exp.dh, 0.0)
    got = run(lib, exp, data, iterations=3, residual=1, precondition=precondition, taper=taper, common=1)
    # The driver's own monitor: <J M p, r> against <p, M J^T r> each iteration.
    assert np.all(got['adj'] <= JT_BOUND), got['adj']
    # Independent dot test of J M with the definition of M on the unchanged API.
    if precondition == 1:
        ml = mm = taper / np.sqrt(got['w'] + got['eps'][0])
    else:
        ml = taper / np.sqrt(got['wl'] + got['eps'][1]); mm = taper / np.sqrt(got['wm'] + got['eps'][2])
    x = rng.standard_normal((2, exp.ny, exp.nx)) * 1e7
    lhs = rhs = 0.0
    for s, d in enumerate(data):
        op = m9b1.Operator(lib, exp, s); op.prepare()
        jx = op.j((ml * x[0]).astype(np.float32), (mm * x[1]).astype(np.float32))
        gl, gm = op.jt(d)
        op.close()
        lhs += float(np.sum(jx.astype(np.float64) * d.astype(np.float64)))
        rhs += float(np.sum(x[0] * ml * gl) + np.sum(x[1] * mm * gm))
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs)) <= JT_BOUND


def test_inverse_crime_solver_converges(lib):
    exp = experiment()
    dl = lambda_reflector(exp)
    data = born_data(lib, exp, dl, np.zeros_like(exp.mu))
    got = run(lib, exp, data, iterations=10, common=1)
    m = got['misfit']
    assert got['stopped'] == 0 and np.all(np.diff(m) < 0), m
    assert m[-1] <= 0.01 * m[0]
    assert abs(got['true_misfit'] - m[-1]) <= 0.01 * m[-1] + 1e-6 * m[0]
    lit = got['w'] > np.median(got['w'])   # illuminated region
    err = [np.linalg.norm((it - dl)[lit]) / np.linalg.norm(dl[lit]) for it in got['it_l']]
    assert err[-1] < err[0], err


def test_taper_and_fluid_lock_cells(lib):
    exp = experiment(fluid=True)
    rng = np.random.default_rng(156)
    data = [rng.standard_normal((exp.nt, len(exp.receivers), 2)).astype(np.float32) for _ in exp.sources]
    ri = [i - 1 for i, _ in exp.receivers]; rj = [j - 1 for _, j in exp.receivers]
    taper = ref_taper(exp.nx, exp.ny, exp.dh, ri, rj, 2.0 * exp.dh, 0.0)
    got = run(lib, exp, data, iterations=2, precondition=1, taper=taper)
    for k in range(2):
        for i, j in zip(ri, rj):
            assert got['it_l'][k][j, i] == 0.0 and got['it_m'][k][j, i] == 0.0
        assert not np.any(got['it_m'][k][:6])


def test_topmute_raw_is_jt_of_w2_dref(lib):
    exp = experiment()
    rng = np.random.default_rng(160)
    data = [rng.standard_normal((exp.nt, len(exp.receivers), 2)).astype(np.float32) for _ in exp.sources]
    expected_l = np.zeros((exp.ny, exp.nx)); expected_m = np.zeros_like(expected_l)
    for s, d in enumerate(data):
        op = m9b1.Operator(lib, exp, s)
        background = op.prepare()
        w = ref_mute_weights(background, exp.nt, exp.dt, *MUTE[1:])
        assert 0 < w.sum() < w.size  # the mute bites in this fixture
        gl, gm = op.jt(muted(muted(d - background, w), w))
        op.close()
        expected_l = expected_l + gl; expected_m = expected_m + gm
    got = run(lib, exp, data, residual=1, mute=MUTE)
    for a, b in ((got['raw'][0], expected_l), (got['raw'][1], expected_m)):
        assert np.linalg.norm(a - b) <= 1e-6 * np.linalg.norm(b)


def test_topmute_operator_dot_product_and_solver(lib):
    exp = experiment()
    data = born_data(lib, exp, lambda_reflector(exp), np.zeros_like(exp.mu))
    got = run(lib, exp, data, iterations=6, precondition=1, common=1, mute=MUTE)
    assert np.all(got['adj'] <= JT_BOUND), got['adj']
    assert got['stopped'] == 0 and np.all(np.diff(got['misfit']) < 0), got['misfit']
    # Independent dot test of W J M against M J^T W with W from the definition.
    m = 1.0 / np.sqrt(got['w'] + got['eps'][0])
    rng = np.random.default_rng(161)
    x = rng.standard_normal((2, exp.ny, exp.nx)) * 1e7
    lhs = rhs = 0.0
    for s in range(len(exp.sources)):
        y = rng.standard_normal((exp.nt, len(exp.receivers), 2)).astype(np.float32)
        op = m9b1.Operator(lib, exp, s); background = op.prepare()
        w = ref_mute_weights(background, exp.nt, exp.dt, *MUTE[1:])
        jx = muted(op.j((m * x[0]).astype(np.float32), (m * x[1]).astype(np.float32)), w)
        gl, gm = op.jt(muted(y, w))
        op.close()
        lhs += float(np.sum(jx.astype(np.float64) * y.astype(np.float64)))
        rhs += float(np.sum(x[0] * m * gl) + np.sum(x[1] * m * gm))
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs)) <= JT_BOUND


def test_solver_matches_numpy_cgls_with_mute_taper_and_residual(lib):
    """Iterates, misfits and true residual against CGLS written from the definition
    (FP64 on the unchanged J/J^T API): min 1/2 ||W (J M y - (d - F))||^2, dm = M y."""
    exp = experiment()
    rng = np.random.default_rng(162)
    ops = [m9b1.Operator(lib, exp, s) for s in range(len(exp.sources))]
    background = [op.prepare() for op in ops]
    dm_true = 0.3 * lambda_reflector(exp)
    data = []
    for op, f in zip(ops, background):
        born = op.j(lambda_reflector(exp), dm_true.astype(np.float32))
        noise = 0.05 * np.std(born) * rng.standard_normal(born.shape)
        data.append((f.astype(np.float64) + born + noise).astype(np.float32))
    ri = [i - 1 for i, _ in exp.receivers]; rj = [j - 1 for _, j in exp.receivers]
    taper = ref_taper(exp.nx, exp.ny, exp.dh, ri, rj, 2.5 * exp.dh, 0.0)
    n = 4
    got = run(lib, exp, data, iterations=n, residual=1, precondition=1, taper=taper, common=1, mute=MUTE)
    assert got['done'] == n and got['stopped'] == 0
    m = taper / np.sqrt(got['w'] + 0.1 * np.median(got['w']))
    w = [ref_mute_weights(f, exp.nt, exp.dt, *MUTE[1:]) for f in background]
    b = [d - f for d, f in zip(data, background)]                       # FP32 subtraction, as d_refl
    wd = lambda x, s: x.astype(np.float64) * w[s][:, :, None]
    def a(p):                                                           # W J M p
        return [wd(op.j((m * p[0]).astype(np.float32), (m * p[1]).astype(np.float32)), s) for s, op in enumerate(ops)]
    def at(r):                                                          # M J^T W r
        g = np.zeros((2, exp.ny, exp.nx))
        for s, op in enumerate(ops):
            gl, gm = op.jt(wd(r[s], s).astype(np.float32)); g[0] += gl; g[1] += gm
        return m * g
    dot = lambda u, v: float(sum(np.sum(x * y) for x, y in zip(u, v)))
    r = [wd(x, s) for s, x in enumerate(b)]
    y = np.zeros((2, exp.ny, exp.nx)); sv = at(r); p = sv.copy(); gamma = float(np.sum(sv * sv))
    misfit, iterates = [0.5 * dot(r, r)], []
    for _ in range(n):
        q = a(p); alpha = gamma / dot(q, q)
        y = y + alpha * p; r = [ri_ - alpha * qi for ri_, qi in zip(r, q)]
        sv = at(r); g_new = float(np.sum(sv * sv)); p = sv + (g_new / gamma) * p; gamma = g_new
        misfit.append(0.5 * dot(r, r)); iterates.append(m * y)
    fit = a(y)
    true = 0.5 * sum(float(np.sum((wd(x, s) - f) ** 2)) for s, (x, f) in enumerate(zip(b, fit)))
    for op in ops:
        op.close()
    np.testing.assert_allclose(got['misfit'], misfit, rtol=1e-6, atol=0)
    assert abs(got['true_misfit'] - true) <= 1e-6 * true
    for k in range(n):
        for name, c in (('it_l', 0), ('it_m', 1)):
            ref = iterates[k][c]
            assert np.linalg.norm(got[name][k] - ref) <= 1e-6 * np.linalg.norm(ref), (k, name)


def test_invalid_options_fail(lib):
    exp = experiment()
    data = born_data(lib, exp, lambda_reflector(exp), np.zeros_like(exp.mu))
    owner = canonical.RequestOwner(exp, data)
    mu32 = np.ascontiguousarray(exp.mu, np.float32)
    for opt in (Options(-1, 0, 0, 0, D(), mu32.ctypes.data_as(F), 0), Options(1, 2, 0, 0, D(), mu32.ctypes.data_as(F), 0),
                Options(1, 0, 3, 0.1, D(), mu32.ctypes.data_as(F), 0), Options(1, 0, 1, 0.0, D(), mu32.ctypes.data_as(F), 0),
                Options(1, 0, 0, 0, D(), F(), 0),
                Options(1, 0, 0, 0, D(), mu32.ctypes.data_as(F), 0, 2, 0.01, 0.0, 0.0, exp.nt, exp.dt),
                Options(1, 0, 0, 0, D(), mu32.ctypes.data_as(F), 0, 1, 1.0, 0.0, 0.0, exp.nt, exp.dt),
                Options(1, 0, 0, 0, D(), mu32.ctypes.data_as(F), 0, 1, 0.01, -1.0, 0.0, exp.nt, exp.dt)):
        res = Result()
        assert lib.denise_elastic_psv_lsrtm(C.byref(owner.request), C.byref(opt), C.byref(res)) != 0
        assert not res.image_lambda_raw


# ---------------------------------------------------------------------------
# Executable MODE=2 (records 154-159)
A2_NAMES = ('LSRTM_ITER', 'RTM_DATA_RESIDUAL', 'LSRTM_PRECOND', 'LSRTM_RECTAPER_RADIUS',
            'LSRTM_RECTAPER_FLOOR', 'LSRTM_PRECOND_EPS', 'RTM_TOPMUTE', 'RTM_TOPMUTE_THRESHOLD',
            'RTM_TOPMUTE_SHIFT', 'RTM_TOPMUTE_TAPER')


def deck(directory: Path, a1=(0, 0, 0, 0), a2=(0, 0, 0, 0, 0, 0), edits=None):
    path = directory / 'denise.inp'
    lines = [f'# record {n}\nA_PLACEHOLDER_{n} =0\n' for n in range(123, 150)]
    lines += [f'# record {n}\n{k} ={v}\n' for n, (k, v) in enumerate(zip(
        ('RTM_ILLUM', 'RTM_ILLUM_EPS', 'RTM_IMAGE_IMPEDANCE', 'RTM_IMAGE_LAPLACE'), a1), start=150)]
    lines += [f'# record {n}\n{k} ={v}\n' for n, (k, v) in enumerate(zip(A2_NAMES, a2), start=154)]
    text = path.read_text() + ''.join(lines)
    for old, new in (edits or {}).items():
        assert old in text
        text = text.replace(old, new)
    path.write_text(text)


def mode2(directory, binary, top=(1, 1)):
    if top != (1, 1):
        t = (directory / 'denise.inp').read_text()
        (directory / 'denise.inp').write_text(t.replace('NPROCX =1', f'NPROCX ={top[0]}').replace('NPROCY =1', f'NPROCY ={top[1]}'))
    return subprocess.run(['mpiexec', '--oversubscribe', '-n', str(top[0] * top[1]), str(binary), 'denise.inp', 'workflow.inp'],
                          cwd=directory, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)


def image(directory, name, exp):
    return np.fromfile(directory / 'image' / f'm9c.{name}.bin', np.float64).reshape(exp.ny, exp.nx)


def case(directory, kind='interior'):
    exp = experiment(kind)
    data = born_data_cached(kind)
    canonical._write_mode2_case(directory, exp, data)
    return exp, data


_DATA = {}


def born_data_cached(kind):
    return _DATA[kind]


@pytest.fixture(autouse=True)
def _data(lib):
    for kind in ('interior', 'active_cpml'):
        if kind not in _DATA:
            exp = experiment(kind)
            _DATA[kind] = born_data(lib, exp, lambda_reflector(exp), np.zeros_like(exp.mu))


@pytest.mark.integration
def test_mode2_lsrtm_matches_library(tmp_path, lib, denise_binary):
    exp, data = case(tmp_path)
    ri = [i - 1 for i, _ in exp.receivers]; rj = [j - 1 for _, j in exp.receivers]
    radius = 2.0 * exp.dh
    deck(tmp_path, a1=(1, '0.100000001', 0, 0), a2=(4, 0, 1, radius, 0, '0.100000001'))
    p = mode2(tmp_path, denise_binary)
    assert p.returncode == 0, p.stdout
    taper = np.empty((exp.ny, exp.nx))
    lib.denise_elastic_psv_receiver_taper(exp.nx, exp.ny, float(np.float32(exp.dh)), len(ri),
                                          np.array(ri, np.int32).ctypes.data_as(C.POINTER(C.c_int)),
                                          np.array(rj, np.int32).ctypes.data_as(C.POINTER(C.c_int)),
                                          float(np.float32(radius)), 0.0, taper.ctypes.data_as(D))
    ref = run(lib, exp, data, iterations=4, precondition=1, kappa=float(np.float32(0.1)), taper=taper, common=1)
    assert image(tmp_path, 'image_lambda_raw', exp).tobytes() == ref['raw'][0].tobytes()
    assert image(tmp_path, 'illumination', exp).tobytes() == ref['w'].tobytes()
    for k in range(4):
        assert image(tmp_path, f'lsrtm_lambda.iter_{k + 1}', exp).tobytes() == ref['it_l'][k].tobytes()
        assert image(tmp_path, f'lsrtm_mu.iter_{k + 1}', exp).tobytes() == ref['it_m'][k].tobytes()
    assert image(tmp_path, 'lsrtm_lambda', exp).tobytes() == ref['it_l'][3].tobytes()
    text = (tmp_path / 'image' / 'm9c.lsrtm_misfit.txt').read_text()
    rows = [l.split() for l in text.splitlines() if l and l[0].isdigit()]
    assert [float(r[1]) for r in rows] == [float(f'{v:.17g}') for v in ref['misfit']]
    assert '# W common min' in text and 'true half_squared_residual' in text


@pytest.mark.integration
def test_mode2_records_off_with_placeholders_keep_a1_outputs(tmp_path, denise_binary):
    first, second = tmp_path / 'a', tmp_path / 'b'
    for d in (first, second):
        d.mkdir(); case(d)
    deck(first, a1=(1, '0.100000001', 1, 1))
    deck(second, a1=(1, '0.100000001', 1, 1), a2=(0, 0, 0, 0, 0, 0))
    assert mode2(first, denise_binary).returncode == 0 and mode2(second, denise_binary).returncode == 0
    names = sorted(p.name for p in (first / 'image').iterdir())
    assert names == sorted(p.name for p in (second / 'image').iterdir())
    assert not any('lsrtm' in n for n in names)
    for n in names:
        assert (first / 'image' / n).read_bytes() == (second / 'image' / n).read_bytes()


@pytest.mark.integration
@pytest.mark.parametrize('a2,fragment', [
    ((-1, 0, 0, 0, 0, 0), 'LSRTM_ITER (record 154)'),
    ((1, 2, 0, 0, 0, 0), 'RTM_DATA_RESIDUAL (record 155)'),
    ((1, 0, 3, 0, 0, 0), 'LSRTM_PRECOND (record 156)'),
    ((0, 0, 1, 0, 0, '0.1'), 'needs LSRTM_ITER'),
    ((1, 0, 1, 0, 0, 0), 'LSRTM_PRECOND_EPS (record 159)'),
    ((1, 0, 0, 0, 0, '0.1'), 'LSRTM_PRECOND_EPS (record 159) must be 0'),
    ((1, 0, 0, 5, 0, 0), 'LSRTM_RECTAPER_RADIUS (record 157)'),
    ((0, 0, 0, 20, 0, 0), 'LSRTM_RECTAPER_RADIUS (record 157)'),
    ((1, 0, 0, 0, '0.1', 0), 'LSRTM_RECTAPER_FLOOR (record 158)'),
    ((1, 0, 0, 20, 1, 0), 'LSRTM_RECTAPER_FLOOR (record 158)'),
    ((0, 0, 0, 0, 0, 0, 2, 0, 0, 0), 'RTM_TOPMUTE (record 160)'),
    ((0, 0, 0, 0, 0, 0, 0, '0.01', 0, 0), 'records 161-163 must be 0'),
    ((0, 0, 0, 0, 0, 0, 1, 0, 0, 0), 'RTM_TOPMUTE_THRESHOLD (record 161)'),
    ((0, 0, 0, 0, 0, 0, 1, '0.01', -1, 0), 'RTM_TOPMUTE_SHIFT (record 162)'),
    ((0, 0, 0, 0, 0, 0, 1, '0.01', 0, -1), 'RTM_TOPMUTE_TAPER (record 163)'),
])
def test_mode2_invalid_records_fail_closed(tmp_path, denise_binary, a2, fragment):
    exp, _ = case(tmp_path)
    deck(tmp_path, a2=a2)
    (tmp_path / 'image' / 'm9c.lsrtm_lambda.bin').write_bytes(b'stale')
    p = mode2(tmp_path, denise_binary)
    assert p.returncode != 0 and fragment in p.stdout, p.stdout
    assert not (tmp_path / 'image' / 'm9c.image_lambda_raw.bin').exists()


@pytest.mark.integration
@pytest.mark.parametrize('mode', (0, 1))
def test_records_rejected_outside_m9_mode2(tmp_path, denise_binary, mode):
    case(tmp_path)
    deck(tmp_path, a2=(2, 0, 0, 0, 0, 0), edits={'MODE =2': f'MODE ={mode}'})
    p = mode2(tmp_path, denise_binary)
    assert p.returncode != 0 and 'A-2 records 154-163' in p.stdout


@pytest.mark.integration
def test_mode2_topmute_lsrtm_matches_library(tmp_path, lib, denise_binary):
    exp, data = case(tmp_path)
    deck(tmp_path, a2=(3, 1, 1, 0, 0, '0.100000001', 1, '0.0099999998', '0.004', '0.002'))
    p = mode2(tmp_path, denise_binary)
    assert p.returncode == 0, p.stdout
    mute = (1, float(np.float32(0.0099999998)), float(np.float32(0.004)), float(np.float32(0.002)))
    ref = run(lib, exp, data, iterations=3, residual=1, precondition=1, kappa=float(np.float32(0.1)), mute=mute,
              dt=float(np.float32(exp.dt)))  # the program holds DT in FP32
    assert image(tmp_path, 'image_lambda_raw', exp).tobytes() == ref['raw'][0].tobytes()
    assert image(tmp_path, 'lsrtm_lambda', exp).tobytes() == ref['it_l'][2].tobytes()
    assert 'RTM_TOPMUTE 1' in (tmp_path / 'image' / 'm9c.lsrtm_misfit.txt').read_text()


@pytest.mark.integration
def test_mode2_residual_rtm_without_lsrtm(tmp_path, lib, denise_binary):
    exp, data = case(tmp_path)
    deck(tmp_path, a2=(0, 1, 0, 0, 0, 0))
    p = mode2(tmp_path, denise_binary)
    assert p.returncode == 0, p.stdout
    ref = run(lib, exp, data, residual=1)
    assert image(tmp_path, 'image_lambda_raw', exp).tobytes() == ref['raw'][0].tobytes()
    assert not any('lsrtm' in q.name for q in (tmp_path / 'image').iterdir())


@pytest.mark.integration
@pytest.mark.parametrize('top', ((2, 1), (2, 2)))
def test_mode2_mpi_lsrtm_matches_serial(tmp_path, denise_binary, top):
    serial, mpi = tmp_path / 's', tmp_path / 'm'
    for d in (serial, mpi):
        d.mkdir(); exp, _ = case(d, 'active_cpml')
        deck(d, a1=(1, '0.100000001', 0, 0), a2=(3, 1, 2, 20, 0, '0.100000001'))
    a, b = mode2(serial, denise_binary), mode2(mpi, denise_binary, top)
    assert a.returncode == 0, a.stdout
    assert b.returncode == 0, b.stdout
    assert (serial / 'image' / 'm9c.illumination.bin').read_bytes() == (mpi / 'image' / 'm9c.illumination.bin').read_bytes()
    for name in ('image_lambda_raw', 'lsrtm_lambda', 'lsrtm_mu', 'lsrtm_lambda.iter_1'):
        x, y = image(serial, name, exp), image(mpi, name, exp)
        assert np.linalg.norm(x - y) <= 1e-9 * np.linalg.norm(x), name


@pytest.fixture(scope='session')
def cuda_binary(denise_binary):
    candidate = denise_binary.with_name('denise_cuda')
    if not candidate.is_file():
        pytest.skip(f'CUDA executable prerequisite unavailable: {candidate}')
    return candidate


@pytest.mark.integration
@pytest.mark.optional_prerequisite
def test_mode2_cuda_lsrtm_matches_cpu(tmp_path, denise_binary, cuda_binary):
    cpu, gpu = tmp_path / 'c', tmp_path / 'g'
    for d in (cpu, gpu):
        d.mkdir(); exp, _ = case(d, 'active_cpml')
        deck(d, a2=(3, 1, 2, 20, 0, '0.100000001'))
    a, b = mode2(cpu, denise_binary), mode2(gpu, cuda_binary)
    assert a.returncode == 0, a.stdout
    assert b.returncode == 0, b.stdout
    rows = [[float(v) for v in l.split()[:2]] for l in (gpu / 'image' / 'm9c.lsrtm_misfit.txt').read_text().splitlines() if l and l[0].isdigit()]
    assert all(rows[k + 1][1] < rows[k][1] for k in range(len(rows) - 1))
    for name in ('image_lambda_raw', 'lsrtm_lambda', 'lsrtm_mu'):
        x, y = image(cpu, name, exp), image(gpu, name, exp)
        assert np.linalg.norm(x - y) <= 1e-4 * np.linalg.norm(x), name
