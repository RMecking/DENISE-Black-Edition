"""A-3 gates: elastic RFWI v1 on the M9 Born operator, docs/abb_a3_rfwi.md.

The production gradient is the partial gradient in z at a fixed image. It is
checked against central differences of the objective, which is evaluated only
through the unchanged M9 J (the gradient code is never its own reference).
Tolerance: the M9b1 dense finite-difference gate (relative 4e-3).
"""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from tests.physics import test_m9b1_elastic_psv_born_production as m9b1
from tests.physics import test_m9c_elastic_psv_migration_driver as canonical
from tests.physics.test_abb_a2_lsrtm import Options, Result
from tests.utilities.elastic_psv_born_reference import (
    deterministic_data, deterministic_model_direction, make_experiment)

D = C.POINTER(C.c_double)
F = C.POINTER(C.c_float)
FD_RELATIVE = 4.0e-3   # M9b1 dense finite-difference gate


class Terms(C.Structure):
    _fields_ = [(n, D) for n in ('as1_lambda', 'as1_mu', 'ats0_lambda', 'ats0_mu',
                                 'h_mu', 'jt_lambda', 'jt_mu')]


class RfwiOptions(C.Structure):
    _fields_ = [('lsrtm', Options), ('cycles', C.c_int), ('sigma', C.c_double), ('mode', C.c_int),
                ('step', C.c_double), ('cgls_steps', C.c_int), ('nx', C.c_int), ('ny', C.c_int),
                ('dh', C.c_double), ('dt', C.c_double), ('lambda0', F), ('mu0', F), ('rho', F)]


class Cycle(C.Structure):
    _fields_ = [('cycle', C.c_int), ('e_a0', C.c_double), ('e_a1', C.c_double), ('e_c', C.c_double),
                ('e_d', C.c_double), ('image_accepted', C.c_int), ('n_eff', C.c_int),
                ('alpha', C.c_double), ('trials', C.c_int), ('max_dv', C.c_double),
                ('background_accepted', C.c_int), ('accepted_total', C.c_int),
                ('check_passed', C.c_int), ('rho', C.c_double), ('norm_as1', C.c_double),
                ('norm_ats0', C.c_double), ('norm_h', C.c_double), ('norm_gz', C.c_double),
                ('params', C.c_int), ('lambda_', F), ('mu', F), ('vp', D), ('vs', D),
                ('image_lambda', D), ('image_mu', D), ('grad_z', D),
                ('term_as1', D), ('term_ats0', D), ('term_h', D)]


class RunResult(C.Structure):
    _fields_ = [('cycles_done', C.c_int), ('stop_reason', C.c_int),
                ('e_initial', C.c_double), ('s0_norm', C.c_double)]


CALLBACK = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(Cycle))


@pytest.fixture(scope='session')
def lib(tmp_path_factory, repository_root: Path):
    out = tmp_path_factory.mktemp('a3') / 'libdenise_a3.so'
    cc = shutil.which('cc') or shutil.which('gcc')
    subprocess.run([cc, '-std=c99', '-O2', '-Wall', '-Wextra', '-Werror', '-pedantic', '-fPIC', '-shared',
                    '-I', str(repository_root / 'include'), '-I', str(repository_root / 'src/PSV'),
                    *(str(repository_root / 'src/PSV' / n) for n in (
                        'elastic_psv_born.c', 'elastic_psv_migration.c',
                        'elastic_psv_image_conditioning.c', 'elastic_psv_lsrtm.c', 'elastic_psv_rfwi.c')),
                    '-lm', '-o', str(out)], check=True)
    api = C.CDLL(str(out))
    api.denise_elastic_psv_born_create.argtypes = [C.POINTER(m9b1.Config), C.POINTER(C.c_void_p)]
    api.denise_elastic_psv_born_prepare.argtypes = [C.c_void_p, F]
    api.denise_elastic_psv_born_apply_j.argtypes = [C.c_void_p, F, F, F]
    api.denise_elastic_psv_born_apply_j_retain.argtypes = [C.c_void_p, F, F, F]
    api.denise_elastic_psv_born_apply_jt.argtypes = [C.c_void_p, F, D, D]
    api.denise_elastic_psv_born_nonlinear.argtypes = [C.c_void_p, F, F, F]
    api.denise_elastic_psv_born_background_gradient.argtypes = [C.c_void_p, F, C.POINTER(Terms)]
    api.denise_elastic_psv_born_destroy.argtypes = [C.POINTER(C.c_void_p)]
    api.denise_elastic_psv_born_last_error.restype = C.c_char_p
    api.denise_elastic_psv_lsrtm.argtypes = [C.POINTER(canonical.MigrationRequest), C.POINTER(Options), C.POINTER(Result)]
    api.denise_elastic_psv_lsrtm_result_destroy.argtypes = [C.POINTER(Result)]
    api.denise_elastic_psv_lsrtm_last_error.restype = C.c_char_p
    api.denise_elastic_psv_rfwi_last_error.restype = C.c_char_p
    api.denise_elastic_psv_rfwi_smooth.argtypes = [C.c_int, C.c_int, C.c_double, C.c_double, C.c_int, D, D]
    api.denise_elastic_psv_rfwi_serial_problem.argtypes = [C.POINTER(canonical.MigrationRequest),
                                                          C.POINTER(RfwiOptions), C.POINTER(C.c_void_p)]
    api.denise_elastic_psv_rfwi_destroy.argtypes = [C.POINTER(C.c_void_p)]
    api.denise_elastic_psv_rfwi_params.argtypes = [C.c_void_p]
    api.denise_elastic_psv_rfwi_model.argtypes = [C.c_void_p, D, F, F, D, D]
    api.denise_elastic_psv_rfwi_chain.argtypes = [C.c_void_p, D, D, D, D]
    api.denise_elastic_psv_rfwi_objective.argtypes = [C.c_void_p, D, D, D]
    api.denise_elastic_psv_rfwi_gradient.argtypes = [C.c_void_p, D, D, D, D, D, D, D, D]
    api.denise_elastic_psv_rfwi_run.argtypes = [C.c_void_p, CALLBACK, C.c_void_p, C.POINTER(RunResult)]
    return api


def p64(a):
    return a.ctypes.data_as(D)


def p32(a):
    return a.ctypes.data_as(F)


def unit(a):
    return a / np.max(np.abs(a))


# ---------------------------------------------------------------------------
# Library level: the three-term background gradient.
# ---------------------------------------------------------------------------
class Context:
    def __init__(self, api, exp, lam, mu, damping, shot=0):
        self.api, self.exp = api, exp
        self.op = m9b1.Operator(api, exp, shot, pml_damping_speed=damping)
        self.op.close()
        self.op.lam = np.ascontiguousarray(lam, np.float32)
        self.op.mu = np.ascontiguousarray(mu, np.float32)
        self.op.config.lambda_ = p32(self.op.lam)
        self.op.config.mu = p32(self.op.mu)
        self.op.context = C.c_void_p()
        assert api.denise_elastic_psv_born_create(C.byref(self.op.config), C.byref(self.op.context)) == 0, \
            api.denise_elastic_psv_born_last_error()
        self.op.prepare()

    def j(self, dl, dm):
        return self.op.j(dl, dm)

    def gradient(self, dl, dm, d_r):
        d = np.empty(self.op.data_shape, np.float32)
        assert self.api.denise_elastic_psv_born_apply_j_retain(
            self.op.context, p32(np.ascontiguousarray(dl, np.float32)),
            p32(np.ascontiguousarray(dm, np.float32)), p32(d)) == 0
        res = np.ascontiguousarray(d.astype(np.float64) - d_r, np.float32)
        arr = {n: np.zeros((self.exp.ny, self.exp.nx)) for n, _ in Terms._fields_}
        terms = Terms(*[p64(arr[n]) for n, _ in Terms._fields_])
        assert self.api.denise_elastic_psv_born_background_gradient(
            self.op.context, p32(res), C.byref(terms)) == 0, self.api.denise_elastic_psv_born_last_error()
        return d, res, arr

    def close(self):
        self.op.close()


def fixed_image(exp):
    dl0, dm0 = deterministic_model_direction(exp, 47)
    return (np.ascontiguousarray(0.05 * exp.lam * unit(dl0), np.float32),
            np.ascontiguousarray(0.05 * exp.mu * unit(dm0), np.float32))


@pytest.mark.parametrize('name', ('interior', 'active_cpml'))
def test_retained_j_is_j_and_jt_term_is_jt(lib, name):
    exp = make_experiment(name)
    damping = float(np.sqrt(np.max((exp.lam + 2 * exp.mu) / exp.rho)))
    bl, bm = fixed_image(exp)
    ctx = Context(lib, exp, exp.lam, exp.mu, damping)
    try:
        jb = ctx.j(bl, bm)
        d_r = deterministic_data(exp, 83).reshape(jb.shape).astype(np.float64) * np.max(np.abs(jb))
        d, res, arr = ctx.gradient(bl, bm, d_r)
        assert d.tobytes() == jb.tobytes()
        gl, gm = ctx.op.jt(res)
        np.testing.assert_allclose(arr['jt_lambda'], gl, rtol=0, atol=1e-12 * np.max(np.abs(gl)))
        np.testing.assert_allclose(arr['jt_mu'], gm, rtol=0, atol=1e-12 * np.max(np.abs(gm)))
    finally:
        ctx.close()


@pytest.mark.parametrize('name', ('interior', 'active_cpml'))
def test_background_gradient_central_differences(lib, name):
    """dE/dm for E = 1/2 ||J(m) b - d_R||^2 at fixed b, all three terms needed."""
    exp = make_experiment(name)
    damping = float(np.sqrt(np.max((exp.lam + 2 * exp.mu) / exp.rho)))
    bl, bm = fixed_image(exp)
    ctx = Context(lib, exp, exp.lam, exp.mu, damping)
    jb = ctx.j(bl, bm)
    d_r = 0.3 * jb.astype(np.float64) + 0.2 * np.max(np.abs(jb)) * unit(
        deterministic_data(exp, 83).reshape(jb.shape))
    _, _, arr = ctx.gradient(bl, bm, d_r)
    ctx.close()

    def objective(lam, mu):
        c = Context(lib, exp, lam, mu, damping)
        r = c.j(bl, bm).astype(np.float64) - d_r
        c.close()
        return 0.5 * float(np.sum(r * r))

    gl = arr['as1_lambda'] + arr['ats0_lambda']
    gm = arr['as1_mu'] + arr['ats0_mu'] + arr['h_mu']
    for which in ('lambda', 'mu'):
        vl, vm = deterministic_model_direction(exp, 11)
        vl = unit(vl) * exp.lam * (which == 'lambda')
        vm = unit(vm) * exp.mu * (which == 'mu')
        eps = 1.0e-2
        fd = (objective(exp.lam + eps * vl, exp.mu + eps * vm)
              - objective(exp.lam - eps * vl, exp.mu - eps * vm)) / (2 * eps)
        pred = float(np.sum(gl * vl) + np.sum(gm * vm))
        assert abs(pred - fd) <= FD_RELATIVE * abs(fd), (which, pred, fd)
        # every term is resolved by the check
        without_ats0 = pred - float(np.sum(arr['ats0_lambda'] * vl) + np.sum(arr['ats0_mu'] * vm))
        assert abs(without_ats0 - fd) > 10 * FD_RELATIVE * abs(fd)
        if which == 'mu':
            without_h = pred - float(np.sum(arr['h_mu'] * vm))
            assert abs(without_h - fd) > 2 * abs(pred - fd)


@pytest.mark.parametrize('name', ('interior', 'active_cpml'))
def test_dot_product_of_the_new_path(lib, name):
    """<L dm, e> = <dm, L^T e> for L = d(J(m) b)/dm and random data e.

    L^T e is the new adjoint path (a, at, H) driven by e. There is no
    tangent-linear code of L, so L dm is a central difference of the
    unchanged J (FP32 data: the step is limited from below by noise)."""
    exp = make_experiment(name)
    damping = float(np.sqrt(np.max((exp.lam + 2 * exp.mu) / exp.rho)))
    bl, bm = fixed_image(exp)
    rng = np.random.default_rng(169)
    ctx = Context(lib, exp, exp.lam, exp.mu, damping)
    jb = ctx.j(bl, bm)
    e = rng.standard_normal(jb.shape).astype(np.float32)
    # residual = J b - d_R = e  <=>  d_R = J b - e
    _, res, arr = ctx.gradient(bl, bm, jb.astype(np.float64) - e.astype(np.float64))
    ctx.close()
    assert np.array_equal(res, e)
    vl, vm = deterministic_model_direction(exp, 5)
    vl = unit(vl) * exp.lam; vm = unit(vm) * exp.mu
    adjoint = float(np.sum((arr['as1_lambda'] + arr['ats0_lambda']) * vl)
                    + np.sum((arr['as1_mu'] + arr['ats0_mu'] + arr['h_mu']) * vm))

    def jb_at(eps):
        c = Context(lib, exp, exp.lam + eps * vl, exp.mu + eps * vm, damping)
        out = c.j(bl, bm).astype(np.float64); c.close(); return out
    eps = 1.0e-2   # as in the library gradient test; smaller steps are FP32-noise limited
    forward = float(np.sum((jb_at(eps) - jb_at(-eps)) / (2 * eps) * e))
    assert abs(forward - adjoint) <= FD_RELATIVE * abs(adjoint), (forward, adjoint)


def test_background_gradient_rejects_unsupported(lib):
    exp = make_experiment('interior')
    ctx = Context(lib, exp, exp.lam, exp.mu, 3000.0)
    try:
        arr = {n: np.zeros((exp.ny, exp.nx)) for n, _ in Terms._fields_}
        terms = Terms(*[p64(arr[n]) for n, _ in Terms._fields_])
        res = np.zeros((exp.nt, len(exp.receivers), 2), np.float32)
        # no retained scattered field yet
        assert lib.denise_elastic_psv_born_background_gradient(ctx.op.context, p32(res), C.byref(terms)) != 0
    finally:
        ctx.close()
    fs = m9b1.Operator(lib, exp, free_surface=1)
    try:
        fs.prepare()
        z = np.zeros((exp.ny, exp.nx), np.float32)
        out = np.empty((exp.nt, len(exp.receivers), 2), np.float32)
        assert lib.denise_elastic_psv_born_apply_j_retain(fs.context, p32(z), p32(z), p32(out)) != 0
        assert b'FREE_SURF' in lib.denise_elastic_psv_born_last_error()
    finally:
        fs.close()


# ---------------------------------------------------------------------------
# Smoothing S and S^T (with edges).
# ---------------------------------------------------------------------------
def smooth(lib, a, dh, sigma, transpose):
    out = np.empty_like(a)
    assert lib.denise_elastic_psv_rfwi_smooth(a.shape[1], a.shape[0], dh, sigma, transpose,
                                              p64(np.ascontiguousarray(a)), p64(out)) == 0
    return out


def test_smoothing_transpose_and_definition(lib):
    rng = np.random.default_rng(165)
    ny, nx, dh, sigma = 23, 31, 4.0, 9.0
    a, b = rng.standard_normal((ny, nx)), rng.standard_normal((ny, nx))
    sa, stb = smooth(lib, a, dh, sigma, 0), smooth(lib, b, dh, sigma, 1)
    assert abs(np.sum(sa * b) - np.sum(a * stb)) <= 1e-13 * np.sqrt(np.sum(sa * sa) * np.sum(b * b))
    # renormalised at the edges: constants are kept
    np.testing.assert_allclose(smooth(lib, np.ones((ny, nx)), dh, sigma, 0), 1.0, rtol=0, atol=1e-14)
    # definition: truncated at 3 sigma, row-normalised, separable
    radius = int(np.floor(3 * sigma / dh))

    def matrix(n):
        m = np.zeros((n, n))
        for i in range(n):
            for k in range(-radius, radius + 1):
                if 0 <= i + k < n:
                    m[i, i + k] = np.exp(-0.5 * (k * dh / sigma) ** 2)
            m[i] /= m[i].sum()
        return m
    sx, sy = matrix(nx), matrix(ny)
    np.testing.assert_allclose(sa, sy @ a @ sx.T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(stb, sy.T @ b @ sx, rtol=0, atol=1e-12)
    assert np.max(np.abs(smooth(lib, a, dh, sigma, 1) - sa)) > 1e-3   # S^T != S at the edges


# ---------------------------------------------------------------------------
# Driver level.
# ---------------------------------------------------------------------------
class Problem:
    def __init__(self, lib, exp, data, *, mode=0, sigma=30.0, mute=(1, 0.01, 0.0, 0.01),
                 precondition=2, kappa=0.1, iterations=3, cgls=2, cycles=2, step=0.02, fluid_rows=0,
                 dt=None):
        self.lib, self.exp = lib, exp
        self.owner = canonical.RequestOwner(exp, data)
        self.lam = np.ascontiguousarray(exp.lam, np.float32)
        self.mu = np.ascontiguousarray(exp.mu, np.float32)
        self.rho = np.ascontiguousarray(exp.rho, np.float32)
        dt = exp.dt if dt is None else dt
        opt = Options(iterations, 1, precondition, kappa, D(), p32(self.mu), 0,
                      mute[0], mute[1], mute[2], mute[3], exp.nt, dt)
        self.options = RfwiOptions(opt, cycles, sigma, mode, step, cgls, exp.nx, exp.ny, exp.dh, dt,
                                   p32(self.lam), p32(self.mu), p32(self.rho))
        self.handle = C.c_void_p()
        status = lib.denise_elastic_psv_rfwi_serial_problem(C.byref(self.owner.request), C.byref(self.options),
                                                            C.byref(self.handle))
        assert status == 0, lib.denise_elastic_psv_rfwi_last_error()
        self.params = lib.denise_elastic_psv_rfwi_params(self.handle)
        self.cells = exp.nx * exp.ny

    def objective(self, z, y):
        e = C.c_double()
        assert self.lib.denise_elastic_psv_rfwi_objective(self.handle, p64(z), p64(y), C.byref(e)) == 0, \
            self.lib.denise_elastic_psv_rfwi_last_error()
        return e.value

    def gradient(self, z, y):
        e, rho = C.c_double(), C.c_double()
        g = np.zeros(self.params * self.cells)
        t = [np.zeros(self.params * self.cells) for _ in range(3)]
        assert self.lib.denise_elastic_psv_rfwi_gradient(self.handle, p64(z), p64(y), C.byref(e), p64(g),
                                                         *[p64(a) for a in t], C.byref(rho)) == 0, \
            self.lib.denise_elastic_psv_rfwi_last_error()
        return e.value, g, t, rho.value

    def model(self, z):
        lam = np.empty(self.cells, np.float32); mu = np.empty_like(lam)
        vp = np.empty(self.cells); vs = np.empty(self.cells)
        assert self.lib.denise_elastic_psv_rfwi_model(self.handle, p64(z), p32(lam), p32(mu), p64(vp), p64(vs)) == 0
        return lam, mu, vp, vs

    def chain(self, z, gl, gm):
        out = np.zeros(self.params * self.cells)
        assert self.lib.denise_elastic_psv_rfwi_chain(self.handle, p64(z), p64(gl), p64(gm), p64(out)) == 0
        return out

    def run(self, arrays=False):
        cycles = []
        n, np_ = self.cells, self.params * self.cells

        def keep(user, info):
            c = info.contents
            row = {k: getattr(c, k) for k, t in Cycle._fields_ if t in (C.c_int, C.c_double)}
            if arrays:
                for k, size in (('vp', n), ('vs', n), ('image_lambda', n), ('image_mu', n),
                                ('grad_z', np_), ('term_as1', np_), ('term_ats0', np_), ('term_h', np_)):
                    row[k] = np.ctypeslib.as_array(getattr(c, k), (size,)).copy()
                for k, size in (('lambda_', n), ('mu', n)):
                    row[k] = np.ctypeslib.as_array(getattr(c, k), (size,)).copy()
            cycles.append(row)
            return 0
        cb = CALLBACK(keep)
        res = RunResult()
        assert self.lib.denise_elastic_psv_rfwi_run(self.handle, cb, None, C.byref(res)) == 0, \
            self.lib.denise_elastic_psv_rfwi_last_error()
        return res, cycles

    def close(self):
        self.lib.denise_elastic_psv_rfwi_destroy(C.byref(self.handle))


def nonlinear_data(lib, exp, lam, mu):
    damping = float(np.sqrt(np.max((exp.lam + 2 * exp.mu) / exp.rho)))
    out = []
    for s in range(len(exp.sources)):
        ctx = Context(lib, exp, exp.lam, exp.mu, damping, shot=s)
        d = np.empty(ctx.op.data_shape, np.float32)
        assert lib.denise_elastic_psv_born_nonlinear(ctx.op.context, p32(np.ascontiguousarray(lam, np.float32)),
                                                     p32(np.ascontiguousarray(mu, np.float32)), p32(d)) == 0
        ctx.close()
        out.append(d)
    return out


def lens_case(lib, fluid_rows=0):
    """Active-CPML fixture: true = start + slow lens + deep reflector."""
    exp = make_experiment('active_cpml')
    if fluid_rows:
        from dataclasses import replace
        mu = exp.mu.copy(); mu[:fluid_rows] = 0.0
        exp = replace(exp, mu=mu, sources=tuple((i, fluid_rows + 4) for i, _ in exp.sources),
                      receivers=tuple((i, fluid_rows + 4) for i, _ in exp.receivers))
    y, x = np.mgrid[:exp.ny, :exp.nx]
    lens = -0.08 * np.exp(-0.5 * (((x - 32) / 6.0) ** 2 + ((y - 24) / 5.0) ** 2))
    vp = np.sqrt((exp.lam + 2 * exp.mu) / exp.rho) * (1 + lens)
    vs = np.sqrt(exp.mu / exp.rho) * (1 + lens)
    lam = exp.rho * (vp ** 2 - 2 * vs ** 2); mu = exp.rho * vs ** 2
    lam[38:40] *= 1.2; mu[38:40] *= 1.2
    return exp, nonlinear_data(lib, exp, lam, mu)


def born_case(lib):
    """Known image b; data = F(m_start) + J(m_lens) b, so E(z = 0) is a pure
    kinematic mismatch of the reflections (the reference-case construction)."""
    exp = make_experiment('active_cpml')
    damping = float(np.sqrt(np.max((exp.lam + 2 * exp.mu) / exp.rho)))
    y, x = np.mgrid[:exp.ny, :exp.nx]
    lens = -0.05 * np.exp(-0.5 * (((x - 32) / 8.0) ** 2 + ((y - 24) / 6.0) ** 2))
    vp = np.sqrt((exp.lam + 2 * exp.mu) / exp.rho) * (1 + lens)
    vs = np.sqrt(exp.mu / exp.rho) * (1 + lens)
    lam_l = exp.rho * (vp ** 2 - 2 * vs ** 2); mu_l = exp.rho * vs ** 2
    bl = np.zeros_like(exp.lam); bm = np.zeros_like(exp.mu)
    bl[38:40] = 0.2 * exp.lam[38:40]; bm[38:40] = 0.2 * exp.mu[38:40]
    bl = np.ascontiguousarray(bl, np.float32); bm = np.ascontiguousarray(bm, np.float32)
    background = nonlinear_data(lib, exp, exp.lam, exp.mu)
    data = []
    for s in range(len(exp.sources)):
        ctx = Context(lib, exp, lam_l, mu_l, damping, shot=s)
        data.append(np.ascontiguousarray(background[s] + ctx.j(bl, bm), np.float32))
        ctx.close()
    return exp, data, np.concatenate([bl.ravel(), bm.ravel()]).astype(np.float64)


@pytest.mark.parametrize('mode', (0, 1, 2))
def test_partial_gradient_in_z_central_differences(lib, mode):
    """Production gradient (fixed y, top mute on) against central differences."""
    exp, data, y = born_case(lib)
    pr = Problem(lib, exp, data, mode=mode, precondition=0, kappa=0.0)
    try:
        n = pr.cells
        z = np.zeros(pr.params * n)
        e0, g, terms, rho = pr.gradient(z, y)
        assert abs(e0 - pr.objective(z, y)) <= 1e-12 * e0   # same J, same E
        assert rho > 0 and np.any(terms[0] != 0) and np.any(terms[1] != 0)
        # H acts only through mu; "Vp frei, Vs fest" does not change mu
        assert np.any(terms[2] != 0) == (mode != 1)
        v = np.concatenate([unit(deterministic_model_direction(exp, 21 + k)[0]).ravel()
                            for k in range(pr.params)]) * 3000.0
        pred = float(np.dot(g, v))
        err = {}
        for eps in (1e-2, 1e-3):   # max |v| eps = 30 m/s and 3 m/s
            fd = (pr.objective(z + eps * v, y) - pr.objective(z - eps * v, y)) / (2 * eps)
            err[eps] = abs(pred - fd) / abs(fd)
        # second-order convergence of the central difference, then the gate
        assert err[1e-3] < 0.2 * err[1e-2], err
        assert err[1e-3] <= FD_RELATIVE, err
    finally:
        pr.close()


@pytest.mark.parametrize('mode', (0, 1, 2))
def test_chain_rule_of_the_modes(lib, mode):
    """g_z = S^T M_w chain(g_lambda, g_mu) against differences of z -> (lambda, mu)."""
    exp, data = lens_case(lib, fluid_rows=6)
    pr = Problem(lib, exp, data, mode=mode, iterations=1)
    try:
        n = pr.cells
        rng = np.random.default_rng(3 + mode)
        z = 50.0 * rng.standard_normal(pr.params * n)
        gl, gm = rng.standard_normal(n), rng.standard_normal(n)
        g = pr.chain(z, gl, gm)
        v = rng.standard_normal(pr.params * n)
        eps = 1.0   # lambda, mu are quadratic in z: the central difference is exact
        lp, mp, vpp, vsp = pr.model(z + eps * v)
        lm, mm, vpm, vsm = pr.model(z - eps * v)
        # differences in double from the velocities (the float cast is not part of the chain)
        rho = exp.rho.ravel()
        dl = rho * ((vpp ** 2 - vpm ** 2) - 2 * (vsp ** 2 - vsm ** 2)) / (2 * eps)
        dm = rho * (vsp ** 2 - vsm ** 2) / (2 * eps)
        fd = float(np.dot(gl, dl) + np.dot(gm, dm))
        assert abs(float(np.dot(g, v)) - fd) <= 1e-8 * abs(fd)
        # water: unchanged and not updated
        lam0, mu0, _, _ = pr.model(np.zeros(pr.params * n))
        water = exp.mu.ravel() == 0
        assert lp[water].tobytes() == lam0[water].tobytes() and np.all(mp[water] == 0)
        assert lam0.tobytes() == np.ascontiguousarray(exp.lam, np.float32).ravel().tobytes()
        assert mu0.tobytes() == np.ascontiguousarray(exp.mu, np.float32).ravel().tobytes()
        if mode == 1:
            assert np.allclose(vsp, vsm)
        if mode == 0:
            solid = ~water
            ratio = vpp[solid] / vsp[solid]
            l32 = np.float32(exp.lam).ravel()[solid].astype(np.float64)
            m32 = np.float32(exp.mu).ravel()[solid].astype(np.float64)
            np.testing.assert_allclose(ratio, np.sqrt((l32 + 2 * m32) / m32), rtol=1e-12)
    finally:
        pr.close()


def test_initial_image_is_the_a2_lsrtm(lib):
    """Cycle 1 (a) is the A-2 CGLS: same true misfit after K steps."""
    exp, data = lens_case(lib)
    owner = canonical.RequestOwner(exp, data)
    mu32 = np.ascontiguousarray(exp.mu, np.float32)
    opt = Options(3, 1, 2, 0.1, D(), p32(mu32), 0, 1, 0.01, 0.0, 0.01, exp.nt, exp.dt)
    res = Result()
    assert lib.denise_elastic_psv_lsrtm(C.byref(owner.request), C.byref(opt), C.byref(res)) == 0
    a2_true = res.true_misfit
    a2_first = np.ctypeslib.as_array(res.misfit, (4,))[0]
    lib.denise_elastic_psv_lsrtm_result_destroy(C.byref(res))
    pr = Problem(lib, exp, data, iterations=3, cycles=1)
    try:
        _, cycles = pr.run()
    finally:
        pr.close()
    assert cycles[0]['e_a0'] == a2_first
    assert cycles[0]['e_a1'] == a2_true


def test_cycles_are_monotone_and_logged(lib):
    exp, data = lens_case(lib)
    pr = Problem(lib, exp, data, cycles=3, cgls=2, iterations=3)
    try:
        res, cycles = pr.run()
    finally:
        pr.close()
    assert res.cycles_done >= 1
    last = None
    for c in cycles:
        assert c['e_a1'] <= c['e_a0']
        if c['background_accepted']:
            assert c['e_c'] < c['e_a1'] and c['e_d'] <= c['e_c'] and c['max_dv'] <= 0.02 * (1 + 1e-12)
        if last is not None:
            assert c['e_a0'] == last['e_c'] and c['e_a1'] == last['e_d']
        assert c['norm_as1'] > 0 and c['norm_ats0'] > 0 and c['norm_h'] > 0 and c['rho'] > 0
        last = c
    assert cycles[-1]['n_eff'] == 3 + 2 * sum(c['check_passed'] for c in cycles)


@pytest.mark.parametrize('bad', ('cycles', 'sigma', 'mode', 'step', 'cgls', 'residual', 'iterations'))
def test_option_rejections(lib, bad):
    exp, data = lens_case(lib)
    kwargs = dict(cycles=1)
    owner = canonical.RequestOwner(exp, data)
    lam = np.ascontiguousarray(exp.lam, np.float32); mu = np.ascontiguousarray(exp.mu, np.float32)
    rho = np.ascontiguousarray(exp.rho, np.float32)
    opt = Options(3, 1, 0, 0.0, D(), p32(mu), 0, 0, 0.0, 0.0, 0.0, exp.nt, exp.dt)
    o = RfwiOptions(opt, 1, 30.0, 0, 0.02, 2, exp.nx, exp.ny, exp.dh, exp.dt, p32(lam), p32(mu), p32(rho))
    if bad == 'cycles': o.cycles = 0
    if bad == 'sigma': o.sigma = 0.0
    if bad == 'mode': o.mode = 3
    if bad == 'step': o.step = 0.25
    if bad == 'cgls': o.cgls_steps = 0
    if bad == 'residual': o.lsrtm.data_residual = 0
    if bad == 'iterations': o.lsrtm.iterations = 0
    h = C.c_void_p()
    assert lib.denise_elastic_psv_rfwi_serial_problem(C.byref(owner.request), C.byref(o), C.byref(h)) != 0
    del kwargs


# ---------------------------------------------------------------------------
# Executable MODE=2 (records 164-168)
from tests.physics.test_abb_a2_lsrtm import deck as a2_deck, mode2 as run_mode2  # noqa: E402

A3_NAMES = ('RFWI_ITER', 'RFWI_SMOOTH', 'RFWI_PARAM', 'RFWI_STEP', 'RFWI_CGLS')
# A-2 records 154-163 for the program runs: LSRTM 3 steps, d_R, class-wise
# preconditioner (eps 0.1) and top mute (threshold 0.01, taper 0.01 s).
A2_RUN = (3, 1, 2, 0, 0, '0.100000001', 1, '0.0099999998', 0, '0.0099999998')
F32 = lambda v: float(np.float32(v))  # noqa: E731  the program holds these records in FP32


def a3_deck(directory, a3=None, a2=A2_RUN, edits=None):
    if a3 is not None:  # records are positional: 160-163 must be present before 164
        a2 = tuple(a2) + (0,) * (10 - len(a2))
    a2_deck(directory, a2=a2, edits=edits)
    if a3 is not None:
        path = directory / 'denise.inp'
        path.write_text(path.read_text() + ''.join(
            f'# record {n}\n{k} ={v}\n' for n, (k, v) in enumerate(zip(A3_NAMES, a3), start=164)))


def lens_program_case(lib, directory):
    exp, data = _LENS.get('case') or _LENS.setdefault('case', lens_case(lib))
    canonical._write_mode2_case(directory, exp, data)
    return exp, data


_LENS = {}


def out(directory, name, dtype=np.float64):
    return np.fromfile(directory / 'image' / f'm9c.{name}.bin', dtype)


@pytest.mark.integration
@pytest.mark.parametrize('mode', (0, 2))
def test_mode2_rfwi_matches_library(tmp_path, lib, denise_binary, mode):
    exp, data = lens_program_case(lib, tmp_path)
    a3_deck(tmp_path, a3=(2, 30, mode, '0.0199999996', 2))
    p = run_mode2(tmp_path, denise_binary)
    assert p.returncode == 0, p.stdout
    pr = Problem(lib, exp, data, mode=mode, sigma=30.0, mute=(1, F32(0.01), 0.0, F32(0.01)), precondition=2,
                 kappa=F32(0.1), iterations=3, cgls=2, cycles=2, step=F32(0.02), dt=F32(exp.dt))
    try:
        res, cycles = pr.run(arrays=True)
    finally:
        pr.close()
    assert len(cycles) == res.cycles_done >= 1
    for c in cycles:
        k = c['cycle']
        for name, key in (('vp', 'vp'), ('vs', 'vs'), ('lambda', 'image_lambda'), ('mu', 'image_mu'),
                          ('grad_z', 'grad_z'), ('gterm_as1', 'term_as1'), ('gterm_ats0', 'term_ats0'),
                          ('gterm_h', 'term_h')):
            assert out(tmp_path, f'rfwi_{name}.iter_{k}').tobytes() == c[key].tobytes(), (name, k)
    last = cycles[-1]
    assert out(tmp_path, 'rfwi_vp').tobytes() == last['vp'].tobytes()
    assert out(tmp_path, 'rfwi_vs').tobytes() == last['vs'].tobytes()
    finals = sorted(q.name for q in (tmp_path / 'image').iterdir() if 'iter_' not in q.name)
    assert finals == ['m9c.rfwi_cycles.txt', 'm9c.rfwi_vp.bin', 'm9c.rfwi_vs.bin'], finals
    text = (tmp_path / 'image' / 'm9c.rfwi_cycles.txt').read_text()
    rows = [l.split() for l in text.splitlines() if l and l[0].isdigit()]
    assert [int(r[0]) for r in rows] == [c['cycle'] for c in cycles]
    for r, c in zip(rows, cycles):
        assert float(r[1]) == float(f"{c['e_a0']:.17g}") and float(r[2]) == float(f"{c['e_a1']:.17g}")
        assert float(r[14]) == float(f"{c['e_c']:.17g}") and float(r[16]) == float(f"{c['e_d']:.17g}")
        assert int(r[13]) == c['background_accepted'] and int(r[15]) == c['check_passed']
    assert f'RFWI_PARAM {mode}' in text and f'E_initial {res.e_initial:.17g}' in text
    assert not any(q.name.startswith('m9c.lsrtm') or 'image_lambda_raw' in q.name
                   for q in (tmp_path / 'image').iterdir())


@pytest.mark.integration
def test_mode2_rfwi_records_off_leave_a2_unchanged(tmp_path, lib, denise_binary):
    first, second = tmp_path / 'a', tmp_path / 'b'
    for d in (first, second):
        d.mkdir(); lens_program_case(lib, d)
    a3_deck(first)                          # records 164-168 absent
    a3_deck(second, a3=(0, 0, 0, 0, 0))     # records 164-168 explicitly 0
    assert run_mode2(first, denise_binary).returncode == 0 and run_mode2(second, denise_binary).returncode == 0
    names = sorted(q.name for q in (first / 'image').iterdir())
    assert names == sorted(q.name for q in (second / 'image').iterdir())
    assert any('lsrtm' in n for n in names) and not any('rfwi' in n for n in names)
    for n in names:
        assert (first / 'image' / n).read_bytes() == (second / 'image' / n).read_bytes()


@pytest.mark.integration
@pytest.mark.parametrize('a3,a2,fragment', [
    ((0, 30, 0, '0.02', 2), A2_RUN, 'RFWI_ITER (record 164)'),
    ((1, 0, 0, '0.02', 2), A2_RUN, 'RFWI_SMOOTH (record 165)'),
    ((1, 30, 3, '0.02', 2), A2_RUN, 'RFWI_PARAM (record 166)'),
    ((1, 30, 0, '0.25', 2), A2_RUN, 'RFWI_STEP (record 167)'),
    ((1, 30, 0, 0, 2), A2_RUN, 'RFWI_STEP (record 167)'),
    ((1, 30, 0, '0.02', 0), A2_RUN, 'RFWI_CGLS (record 168)'),
    ((1, 30, 0, '0.02', 2), (0, 1, 0, 0, 0, 0), 'LSRTM_ITER (record 154)'),
    ((1, 30, 0, '0.02', 2), (3, 0, 0, 0, 0, 0), 'RTM_DATA_RESIDUAL (record 155) = 1'),
])
def test_mode2_rfwi_invalid_records_fail_closed(tmp_path, lib, denise_binary, a3, a2, fragment):
    lens_program_case(lib, tmp_path)
    a3_deck(tmp_path, a3=a3, a2=a2)
    (tmp_path / 'image' / 'm9c.rfwi_vp.bin').write_bytes(b'stale')
    p = run_mode2(tmp_path, denise_binary)
    assert p.returncode != 0 and fragment in p.stdout, p.stdout
    assert not (tmp_path / 'image' / 'm9c.rfwi_cycles.txt').exists()


@pytest.mark.integration
@pytest.mark.parametrize('a3,number', [
    (('invalid', 30, 0, '0.02', 2), 164),
    (('invalid', 0, 0, 0, 0), 164),          # review case: otherwise A-3 off, must not run A-2
    (('invalid',), 164),                     # invalid value on the last line of the file
    ((1, 'invalid', 0, '0.02', 2), 165),
    ((1, 30, 'invalid', '0.02', 2), 166),    # review case: must not run mode 0
    ((1, 30, 0, 'invalid', 2), 167),
    ((1, 30, 0, '0.02', 'invalid'), 168),
])
def test_mode2_rfwi_non_numeric_records_rejected(tmp_path, lib, denise_binary, a3, number):
    lens_program_case(lib, tmp_path)
    a3_deck(tmp_path, a3=a3)
    (tmp_path / 'image' / 'm9c.rfwi_vp.bin').write_bytes(b'stale')
    p = run_mode2(tmp_path, denise_binary)
    name = A3_NAMES[number - 164]
    assert p.returncode != 0 and f'A-3 record {number} {name} is not a number' in p.stdout, p.stdout
    assert sorted(q.name for q in (tmp_path / 'image').iterdir()) == ['m9c.rfwi_vp.bin']
    assert (tmp_path / 'image' / 'm9c.rfwi_vp.bin').read_bytes() == b'stale'


@pytest.mark.integration
@pytest.mark.parametrize('a3,tail', [
    (None, '\n# end of A-2 parameters\n'),        # review case: blank line, then a comment
    (None, '   # end of A-2 parameters\n'),       # indented comment right after record 163
    ((0, 0), '\n# end\n'),                        # deck ending at record 165
    (None, '# a\n\n# b\n   # c\n\n'),             # several comment lines at the end
])
def test_mode2_rfwi_trailing_comments_keep_a2(tmp_path, lib, denise_binary, a3, tail):
    plain, tailed = tmp_path / 'plain', tmp_path / 'tailed'
    for d in (plain, tailed):
        d.mkdir(); lens_program_case(lib, d); a3_deck(d, a3=a3)
    path = tailed / 'denise.inp'
    path.write_text(path.read_text() + tail)
    for d in (plain, tailed):
        p = run_mode2(d, denise_binary)
        assert p.returncode == 0, p.stdout
    names = sorted(q.name for q in (plain / 'image').iterdir())
    assert names == sorted(q.name for q in (tailed / 'image').iterdir())
    assert any('lsrtm' in n for n in names) and not any('rfwi' in n for n in names)
    for n in names:
        assert (plain / 'image' / n).read_bytes() == (tailed / 'image' / n).read_bytes(), n


@pytest.mark.integration
def test_mode2_rfwi_counted_comment_with_number_sets_value(tmp_path, lib, denise_binary):
    # As on 7061c4f and for every other record: a comment that the read loop
    # counts as a record (blank line before it) and that holds "=number" sets
    # the value.  Here it sets RFWI_ITER = 5 with 165-168 absent, so A-3 is on
    # and the record check rejects RFWI_SMOOTH, as for "RFWI_ITER =5".
    lens_program_case(lib, tmp_path)
    a3_deck(tmp_path)
    path = tmp_path / 'denise.inp'
    path.write_text(path.read_text() + '\n#x =5\n')
    p = run_mode2(tmp_path, denise_binary)
    assert p.returncode != 0 and 'RFWI_SMOOTH (record 165)' in p.stdout, p.stdout
    assert not any('rfwi' in q.name or 'lsrtm' in q.name for q in (tmp_path / 'image').iterdir())


@pytest.mark.integration
def test_mode2_rfwi_hash_inside_record_name_keeps_value(tmp_path, lib, denise_binary):
    # Review case: "[#166] =2" in column 1.  The loop consumes "[", the scan
    # reads the token "#166]" and the number 2; the value counts as read.
    plain, hashed = tmp_path / 'plain', tmp_path / 'hashed'
    for d in (plain, hashed):
        d.mkdir(); lens_program_case(lib, d); a3_deck(d, a3=(1, 30, 2, '0.0199999996', 1))
    path = hashed / 'denise.inp'
    text = path.read_text()
    assert text.count('RFWI_PARAM =2') == 1
    path.write_text(text.replace('RFWI_PARAM =2', '[#166] =2'))
    for d in (plain, hashed):
        p = run_mode2(d, denise_binary)
        assert p.returncode == 0, p.stdout
    names = sorted(q.name for q in (plain / 'image').iterdir())
    assert names == sorted(q.name for q in (hashed / 'image').iterdir()) and 'm9c.rfwi_vp.bin' in names
    for n in names:
        assert (plain / 'image' / n).read_bytes() == (hashed / 'image' / n).read_bytes(), n


@pytest.mark.integration
def test_mode2_rfwi_rejects_a1_free_surface_and_mpi(tmp_path, lib, denise_binary):
    for name, kwargs, top, fragment in (
            ('a1', dict(edits=None), (1, 1), 'A-1 records 150-153'),
            ('fs', dict(edits={'FREE_SURF =0': 'FREE_SURF =1'}), (1, 1), 'FREE_SURF'),
            ('mpi', dict(edits=None), (2, 1), 'v1 is serial')):
        d = tmp_path / name; d.mkdir(); lens_program_case(lib, d)
        if name == 'a1':
            a2_deck(d, a1=(1, '0.100000001', 0, 0), a2=A2_RUN)
            (d / 'denise.inp').write_text((d / 'denise.inp').read_text() + ''.join(
                f'# record {n}\n{k} ={v}\n' for n, (k, v) in enumerate(zip(A3_NAMES, (1, 30, 0, '0.02', 2)), start=164)))
        else:
            a3_deck(d, a3=(1, 30, 0, '0.02', 2), **kwargs)
        p = run_mode2(d, denise_binary, top)
        assert p.returncode != 0 and fragment in p.stdout, (name, p.stdout)
        assert not any('rfwi' in q.name for q in (d / 'image').iterdir()), name


@pytest.mark.integration
@pytest.mark.parametrize('mode', (0, 1))
def test_rfwi_records_rejected_outside_m9_mode2(tmp_path, lib, denise_binary, mode):
    lens_program_case(lib, tmp_path)
    a3_deck(tmp_path, a2=(0,) * 6, a3=(1, 30, 0, '0.02', 2), edits={'MODE =2': f'MODE ={mode}'})
    p = run_mode2(tmp_path, denise_binary)
    assert p.returncode != 0 and 'A-3 records 164-168' in p.stdout, p.stdout


@pytest.mark.integration
@pytest.mark.optional_prerequisite
def test_mode2_rfwi_rejected_by_cuda_build(tmp_path, lib, denise_binary):
    cuda = denise_binary.with_name('denise_cuda')
    if not cuda.is_file():
        pytest.skip(f'CUDA executable prerequisite unavailable: {cuda}')
    lens_program_case(lib, tmp_path)
    a3_deck(tmp_path, a3=(1, 30, 0, '0.02', 2))
    p = run_mode2(tmp_path, cuda)
    assert p.returncode != 0 and 'CPU only' in p.stdout, p.stdout
    assert not any('rfwi' in q.name for q in (tmp_path / 'image').iterdir())
