"""A-3 physical reference case (interface Revision 2, section 6), fixed before outputs.

Usage (repository root):

    python3 -m tests.utilities.abb_a3_reference_case <fresh-output-dir>

Homogeneous Vp 2000 / Vs 1155 m/s, rho 2000; reflector +20 % in lambda and mu,
2 cells at z_r = 300 m; one source at x_s = 200 m and one receiver at
x_g = 600 m, both at z = 24 m; NT 1300, DT 0.5 ms, DH 4 m, 241 x 151 cells,
CPML 5 cells on every side (Owner 04.12.2026), otherwise as R-2 (power 4,
fpml 15 Hz, kmax 1). The background is 5 % too slow in Vp and Vs. The image
is fixed: b = the true reflector. Quantity: the partial gradient of mode 0
(g_Vp + g_Vs / kappa, no S) at the start model, smoothed with a Gaussian
sigma = 33 m for the evaluation only.

Data: (1) Born data d_R = J(m_true) b; (2) nonlinear d_R = F(m_true) - F(m_start).
W is the top mute picked on F(m_start) with the R-3 values (a 1 %, Delta
0.05 s, L 0.05 s), so that the direct-wave difference of (2) does not enter;
the same W is used for (1).

Path band: first Fresnel zone of the reflection, points with
|x - s| + |x - g'| <= L + lambda/2 (down-going leg; g' = receiver mirrored at
the reflector) or |x - s'| + |x - g| <= L + lambda/2 (up-going leg), with
L = |s - g'| and lambda = 2000 / 15 m. Criteria per dataset in the rows
z in [0.25, 0.75] z_r, columns x = 40..920 m:
  position: the |g|-weighted centroid left and right of x_sp lies within 45 m
            of its leg in >= 80 % of the rows (both sides);
  sign:     the sum of -g inside the band is positive;
  energy:   sum g^2 inside / sum g^2 outside >= 3.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from tests.physics import test_m9b1_elastic_psv_born_production as m9b1
from tests.utilities.elastic_psv_born_reference import Experiment

ROOT = Path(__file__).resolve().parents[2]
D = C.POINTER(C.c_double)
F = C.POINTER(C.c_float)

NX, NY, DH, DT, NT, FW = 241, 151, 4.0, 5.0e-4, 1300, 5
VP, VS, RHO = 2000.0, 1155.0, 2000.0
XS, XG, ZSR, ZR = 200.0, 600.0, 24.0, 300.0
SLOW = 0.95
MUTE = (0.01, 0.05, 0.05)
SIGMA_EVAL = 33.0
LAMBDA_W = VP / 15.0
WINDOW_M, ROWS_FRACTION, ENERGY_RATIO = 45.0, 0.8, 3.0
DAMPING = VP  # CPML profiles are fixed, independent of the model


class Terms(C.Structure):
    _fields_ = [(n, D) for n in ('as1_lambda', 'as1_mu', 'ats0_lambda', 'ats0_mu',
                                 'h_mu', 'jt_lambda', 'jt_mu')]


def library(build: Path):
    out = build / 'libdenise_a3_ref.so'
    subprocess.run([shutil.which('cc') or 'gcc', '-std=c99', '-O2', '-fPIC', '-shared',
                    '-I', str(ROOT / 'include'), str(ROOT / 'src/PSV/elastic_psv_born.c'),
                    '-lm', '-o', str(out)], check=True)
    api = C.CDLL(str(out))
    api.denise_elastic_psv_born_create.argtypes = [C.POINTER(m9b1.Config), C.POINTER(C.c_void_p)]
    api.denise_elastic_psv_born_prepare.argtypes = [C.c_void_p, F]
    api.denise_elastic_psv_born_apply_j.argtypes = [C.c_void_p, F, F, F]
    api.denise_elastic_psv_born_apply_j_retain.argtypes = [C.c_void_p, F, F, F]
    api.denise_elastic_psv_born_nonlinear.argtypes = [C.c_void_p, F, F, F]
    api.denise_elastic_psv_born_background_gradient.argtypes = [C.c_void_p, F, C.POINTER(Terms)]
    api.denise_elastic_psv_born_destroy.argtypes = [C.POINTER(C.c_void_p)]
    api.denise_elastic_psv_born_last_error.restype = C.c_char_p
    return api


def cell(x):
    return int(round(x / DH)) + 1  # one-based


def lame(vp, vs, rho):
    return rho * (vp * vp - 2.0 * vs * vs), rho * vs * vs


def experiment(scale=1.0):
    rho = np.full((NY, NX), RHO)
    lam, mu = lame(np.full((NY, NX), VP * scale), np.full((NY, NX), VS * scale), rho)
    return Experiment('abb_a3_reference', NX, NY, DH, DT, NT, FW, True, rho, lam, mu,
                      ((cell(XS), cell(ZSR)),), ((cell(XG), cell(ZSR)),),
                      fc=15.0, source_t0=0.1, pml_power=4.0, pml_fpml=15.0)


def reflector(exp):
    z = np.arange(NY) * DH
    rows = (z >= ZR) & (z < ZR + 2 * DH)          # 2 cells from z_r
    dl = np.zeros((NY, NX)); dm = np.zeros((NY, NX))
    dl[rows] = 0.2 * exp.lam[rows]; dm[rows] = 0.2 * exp.mu[rows]
    return np.ascontiguousarray(dl, np.float32), np.ascontiguousarray(dm, np.float32)


class Context:
    def __init__(self, api, exp):
        self.api = api
        self.op = m9b1.Operator(api, exp, 0, pml_damping_speed=DAMPING)
        self.op.prepare()

    def j(self, dl, dm):
        return self.op.j(dl, dm)

    def nonlinear(self, lam, mu):
        d = np.empty(self.op.data_shape, np.float32)
        assert self.api.denise_elastic_psv_born_nonlinear(
            self.op.context, np.ascontiguousarray(lam, np.float32).ctypes.data_as(F),
            np.ascontiguousarray(mu, np.float32).ctypes.data_as(F), d.ctypes.data_as(F)) == 0
        return d

    def gradient(self, dl, dm, residual_of):
        d = np.empty(self.op.data_shape, np.float32)
        assert self.api.denise_elastic_psv_born_apply_j_retain(
            self.op.context, dl.ctypes.data_as(F), dm.ctypes.data_as(F), d.ctypes.data_as(F)) == 0
        res = np.ascontiguousarray(residual_of(d), np.float32)
        arr = {n: np.zeros((NY, NX)) for n, _ in Terms._fields_}
        terms = Terms(*[arr[n].ctypes.data_as(D) for n, _ in Terms._fields_])
        assert self.api.denise_elastic_psv_born_background_gradient(self.op.context, res.ctypes.data_as(F),
                                                                    C.byref(terms)) == 0, \
            self.api.denise_elastic_psv_born_last_error()
        return d, res, arr

    def close(self):
        self.op.close()


def mute_weights(background):
    """A-2 top mute (docs/abb_a2_lsrtm.md) on F(m_start); background (NT, nrec, 2)."""
    a, shift, taper = MUTE
    t = (np.arange(NT) + 1) * np.float32(DT)
    e = np.abs(background[:, :, 0]).astype(np.float64) + np.abs(background[:, :, 1])
    w = np.ones((NT, background.shape[1]))
    for r in range(background.shape[1]):
        k = int(np.argmax(e[:, r] >= a * e[:, r].max()))
        t1 = t[k]
        x = t - t1 - shift
        w[:, r] = np.where(x < 0, 0.0, np.where(x < taper, np.sin(np.pi * x / (2 * taper)) ** 2, 1.0))
    return w[:, :, None]


def gauss_smooth(a, sigma):
    radius = int(3 * sigma / DH)
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) * DH / sigma) ** 2)
    out = a
    for axis in (0, 1):
        num = np.apply_along_axis(lambda v: np.convolve(v, k, 'same'), axis, out)
        den = np.apply_along_axis(lambda v: np.convolve(v, k, 'same'), axis, np.ones_like(out))
        out = num / den
    return out


def mode0(arr, exp):
    gl = arr['as1_lambda'] + arr['ats0_lambda']
    gm = arr['as1_mu'] + arr['ats0_mu'] + arr['h_mu']
    vp = np.sqrt((exp.lam + 2 * exp.mu) / exp.rho); vs = np.sqrt(exp.mu / exp.rho)
    g_vp = 2 * exp.rho * vp * gl
    g_vs = 2 * exp.rho * vs * (gm - 2 * gl)
    return g_vp + g_vs / (vp / vs)


def band():
    z = (np.arange(NY) * DH)[:, None]; x = (np.arange(NX) * DH)[None, :]
    s = np.array([XS, ZSR]); g = np.array([XG, ZSR])
    gp = np.array([XG, 2 * ZR - ZSR]); sp = np.array([XS, 2 * ZR - ZSR])
    length = float(np.hypot(*(s - gp)))
    dist = lambda p: np.hypot(x - p[0], z - p[1])  # noqa: E731
    inside = (dist(s) + dist(gp) <= length + LAMBDA_W / 2) | (dist(sp) + dist(g) <= length + LAMBDA_W / 2)
    return inside, length


def evaluate(g):
    """g: smoothed mode-0 gradient [y][x]."""
    inside, length = band()
    z = np.arange(NY) * DH; x = np.arange(NX) * DH
    rows = np.where((z >= 0.25 * ZR) & (z <= 0.75 * ZR))[0]
    cols = (x >= 40.0) & (x <= 920.0)
    xsp = 0.5 * (XS + XG)
    left = cols & (x < xsp); right = cols & (x > xsp)
    per_row = []
    for j in rows:
        frac = (z[j] - ZSR) / (ZR - ZSR)
        leg_l, leg_r = XS + frac * (xsp - XS), XG - frac * (XG - xsp)
        w = np.abs(g[j])
        cl = float(np.sum(w[left] * x[left]) / np.sum(w[left]))
        cr = float(np.sum(w[right] * x[right]) / np.sum(w[right]))
        per_row.append(dict(z=float(z[j]), centroid_left=cl, leg_left=leg_l, centroid_right=cr, leg_right=leg_r,
                            ok=bool(abs(cl - leg_l) <= WINDOW_M and abs(cr - leg_r) <= WINDOW_M)))
    sel = np.zeros_like(inside); sel[rows] = True; sel &= cols[None, :]
    e_in = float(np.sum(g[sel & inside] ** 2)); e_out = float(np.sum(g[sel & ~inside] ** 2))
    fraction = float(np.mean([r['ok'] for r in per_row]))
    sign_sum = float(-np.sum(g[sel & inside]))
    area = float(np.sum(sel & inside) / np.sum(sel))
    return dict(path_length_m=length, rows=len(rows), position_fraction=fraction,
                sign_sum_minus_g_in_band=sign_sum, energy_in=e_in, energy_out=e_out,
                energy_ratio=e_in / e_out if e_out > 0 else float('inf'), band_area_fraction=area,
                verdict=dict(position=fraction >= ROWS_FRACTION, sign=sign_sum > 0,
                             energy=(e_in / e_out if e_out > 0 else float('inf')) >= ENERGY_RATIO),
                per_row=per_row)


def main(output: Path) -> int:
    output.mkdir(parents=True, exist_ok=False)
    api = library(output)
    true_exp, start_exp = experiment(1.0), experiment(SLOW)
    dl, dm = reflector(true_exp)
    ctx_true = Context(api, true_exp)
    try:
        born = ctx_true.j(dl, dm)
        f_true = ctx_true.nonlinear(true_exp.lam + dl, true_exp.mu + dm)
    finally:
        ctx_true.close()
    ctx = Context(api, start_exp)
    results = {}
    try:
        f_start = ctx.nonlinear(start_exp.lam, start_exp.mu)
        w = mute_weights(f_start)
        datasets = {'born': born.astype(np.float64), 'nonlinear': f_true.astype(np.float64) - f_start}
        for name, d_r in datasets.items():
            jb, res, arr = ctx.gradient(dl, dm, lambda d: w * w * (d.astype(np.float64) - d_r))
            g = mode0(arr, start_exp)
            gs = gauss_smooth(g, SIGMA_EVAL)
            np.save(output / f'g_mode0_{name}.npy', g)
            np.save(output / f'g_mode0_smoothed_{name}.npy', gs)
            for t in ('as1_lambda', 'as1_mu', 'ats0_lambda', 'ats0_mu', 'h_mu'):
                np.save(output / f'term_{t}_{name}.npy', arr[t])
            r = evaluate(gs)
            r['E'] = float(0.5 * np.sum((w * (jb.astype(np.float64) - d_r)) ** 2))
            r['E_muted_dR'] = float(0.5 * np.sum((w * d_r) ** 2))
            r['dR_energy_removed_by_mute'] = float(1 - np.sum((w * d_r) ** 2) / np.sum(d_r ** 2))
            results[name] = r
    finally:
        ctx.close()
    summary = dict(case='A-3 reference case', fixed='interface Revision 2 section 6; CPML 5 cells (Owner 04.12.2026)',
                   source_sha256=hashlib.sha256((ROOT / 'src/PSV/elastic_psv_born.c').read_bytes()).hexdigest(),
                   results=results)
    (output / 'a3_reference_result.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: dict(v['verdict'], position_fraction=v['position_fraction'],
                              energy_ratio=v['energy_ratio'], sign_sum=v['sign_sum_minus_g_in_band'])
                      for k, v in results.items()}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1])))
