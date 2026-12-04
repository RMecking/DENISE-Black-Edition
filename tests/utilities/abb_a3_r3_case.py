"""A-3 small case R-3 "reflectors below a lens" (interface Revision 2, section 4).

Usage (repository root, after building bin/denise):

    python3 -m tests.utilities.abb_a3_r3_case prepare <fresh-dir>
    (run bin/denise in <dir>/arm, <dir>/control and <dir>/a2: mpiexec -n 1 denise denise.inp workflow.inp)
    python3 -m tests.utilities.abb_a3_r3_case transmission <dir>
    python3 -m tests.utilities.abb_a3_r3_case r3d <dir>
    python3 -m tests.utilities.abb_a3_r3_case evaluate <dir>

Fixed before outputs (Revision 2, confirmed 03.12.2026; CPML width 5 cells,
Owner 04.12.2026): 241 x 151 cells, DH 4 m, DT 0.5 ms, NT 1800, Ricker 15 Hz;
CPML on every side, no free surface; 12 sources at x = 120 + 65 k m and
receivers every 8 m at x = 40..920 m, all at z = 24 m (sources rounded to the
nearest cell); background 2000 / 1155 m/s, rho 2000; lens -10 % in Vp and Vs at
(480, 200) m, sigma 60 m; reflectors at 400 m and 520 m, 2 cells, +20 % in
lambda and mu. Data: nonlinear M9 forward of the true model. Start: background
without the lens (arm), or with the lens (null control).
Records: 154 = 10, 155 = 1, 156 = 1 (common map), kappa 0.1, no receiver taper,
top mute a 1 %, Delta 0.05 s, L 0.05 s; 164 = 8, 165 = 40 m, 166 = 0,
167 = 0.02, 168 = 3. MPI 2 x 2 of the interface is replaced by serial runs
(no MPI backend in v1).

Criteria: R3-b Delta_final <= 0.5 Delta_start (reflector 400 m, offsets <= 600 m,
eikonal on Vp at h = 1 m); R3-c Delta_start - Delta_final >= 3 D and
D <= D_abs = 1.0 ms, D = Delta of the null control's final model.
Reported only: reflector 520 m (offsets <= 800 m), image position,
transmission control, R3-d (M9 FWI without image).
"""
from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from tests.physics import test_m9b1_elastic_psv_born_production as m9b1
from tests.physics import test_m9c_elastic_psv_migration_driver as canonical
from tests.physics.test_abb_a2_lsrtm import deck as a2_deck
from tests.utilities.elastic_psv_born_reference import Experiment

ROOT = Path(__file__).resolve().parents[2]
D = C.POINTER(C.c_double)
F = C.POINTER(C.c_float)

NX, NY, DH, DT, NT, FW = 241, 151, 4.0, 5.0e-4, 1800, 5
VP, VS, RHO = 2000.0, 1155.0, 2000.0
LENS = dict(amp=-0.10, xc=480.0, zc=200.0, sigma=60.0)
REFLECTORS = (400.0, 520.0)
SRC_X = tuple(120.0 + 65.0 * k for k in range(12))
REC_X = tuple(np.arange(40.0, 921.0, 8.0))
ZSR = 24.0
DAMPING = VP
KAPPA = '0.100000001'
A2_RECORDS = (10, 1, 1, 0, 0, KAPPA, 1, '0.0099999998', '0.050000001', '0.050000001')
A3_RECORDS = (8, 40, 0, '0.0199999996', 3)
A3_NAMES = ('RFWI_ITER', 'RFWI_SMOOTH', 'RFWI_PARAM', 'RFWI_STEP', 'RFWI_CGLS')
MUTE = (0.01, 0.05, 0.05)
SIGMA_S = 40.0
D_ABS_MS = 1.0


def cell(x):
    return int(np.floor(x / DH + 0.5)) + 1  # one-based


def grid():
    x = np.arange(NX) * DH; z = np.arange(NY) * DH
    return np.meshgrid(x, z)


def lens_factor():
    X, Z = grid()
    return 1.0 + LENS['amp'] * np.exp(-((X - LENS['xc']) ** 2 + (Z - LENS['zc']) ** 2) / (2 * LENS['sigma'] ** 2))


def lame(vp, vs, rho):
    return rho * (vp * vp - 2.0 * vs * vs), rho * vs * vs


def model(with_lens, with_reflectors):
    f = lens_factor() if with_lens else np.ones((NY, NX))
    rho = np.full((NY, NX), RHO)
    lam, mu = lame(VP * f, VS * f, rho)
    if with_reflectors:
        z = np.arange(NY) * DH
        rows = np.zeros(NY, bool)
        for zr in REFLECTORS:
            rows |= (z >= zr) & (z < zr + 2 * DH)
        lam[rows] *= 1.2; mu[rows] *= 1.2
    return rho, lam, mu


def experiment(with_lens=False, with_reflectors=False):
    rho, lam, mu = model(with_lens, with_reflectors)
    return Experiment('abb_a3_r3', NX, NY, DH, DT, NT, FW, True, rho, lam, mu,
                      tuple((cell(x), cell(ZSR)) for x in SRC_X), tuple((cell(x), cell(ZSR)) for x in REC_X),
                      fc=15.0, source_t0=0.1, pml_power=4.0, pml_fpml=15.0)


class Terms(C.Structure):
    _fields_ = [(n, D) for n in ('as1_lambda', 'as1_mu', 'ats0_lambda', 'ats0_mu',
                                 'h_mu', 'jt_lambda', 'jt_mu')]


def library(build: Path):
    out = build / 'libdenise_a3_r3.so'
    if not out.exists():
        subprocess.run([shutil.which('cc') or 'gcc', '-std=c99', '-O2', '-fPIC', '-shared',
                        '-I', str(ROOT / 'include'), str(ROOT / 'src/PSV/elastic_psv_born.c'),
                        '-lm', '-o', str(out)], check=True)
    api = C.CDLL(str(out))
    api.denise_elastic_psv_born_create.argtypes = [C.POINTER(m9b1.Config), C.POINTER(C.c_void_p)]
    api.denise_elastic_psv_born_prepare.argtypes = [C.c_void_p, F]
    api.denise_elastic_psv_born_apply_j.argtypes = [C.c_void_p, F, F, F]
    api.denise_elastic_psv_born_apply_j_retain.argtypes = [C.c_void_p, F, F, F]
    api.denise_elastic_psv_born_apply_jt.argtypes = [C.c_void_p, F, D, D]
    api.denise_elastic_psv_born_background_gradient.argtypes = [C.c_void_p, F, C.POINTER(Terms)]
    api.denise_elastic_psv_born_destroy.argtypes = [C.POINTER(C.c_void_p)]
    api.denise_elastic_psv_born_last_error.restype = C.c_char_p
    return api


def operator(api, exp, shot, lam=None, mu=None):
    """Born context for `shot` on (lam, mu) (default: exp's model); CPML speed fixed."""
    if lam is not None:
        from dataclasses import replace
        exp = replace(exp, lam=np.asarray(lam, np.float64), mu=np.asarray(mu, np.float64))
    return m9b1.Operator(api, exp, shot, pml_damping_speed=DAMPING)


def mute_weights(background):
    """A-2 top mute (docs/abb_a2_lsrtm.md) picked on F(m_start); background (NT, nrec, 2)."""
    a, shift, taper = MUTE
    t = (np.arange(NT) + 1) * float(np.float32(DT))
    e = np.abs(background[:, :, 0]).astype(np.float64) + np.abs(background[:, :, 1])
    w = np.ones((NT, background.shape[1]))
    for r in range(background.shape[1]):
        k = int(np.argmax(e[:, r] >= a * e[:, r].max()))
        x = t - t[k] - float(np.float32(shift))
        tp = float(np.float32(taper))
        w[:, r] = np.where(x < 0, 0.0, np.where(x < tp, np.sin(np.pi * x / (2 * tp)) ** 2, 1.0))
    return w[:, :, None]


def gmat(n, sigma):
    i = np.arange(n)
    w = np.exp(-((i[:, None] - i[None, :]) * DH) ** 2 / (2 * sigma ** 2))
    w[np.abs(i[:, None] - i[None, :]) > int(3 * sigma / DH)] = 0.0
    return w / w.sum(1, keepdims=True)


def smooth_ops(sigma=SIGMA_S):
    gz, gx = gmat(NY, sigma), gmat(NX, sigma)
    return (lambda a: gz @ a @ gx.T), (lambda g: gz.T @ g @ gx)


def mode0_chain(gl, gm, lam, mu, rho, vp0, vs0):
    vp = np.sqrt((lam + 2 * mu) / rho); vs = np.sqrt(mu / rho)
    return 2 * rho * vp * gl + 2 * rho * vs * (gm - 2 * gl) / (vp0 / vs0)


# ---------------------------------------------------------------------------
def prepare(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    api = library(out)
    true = experiment(True, True)
    data = []
    for s in range(len(SRC_X)):
        op = operator(api, true, s)
        try:
            data.append(op.prepare())
        finally:
            op.close()
    np.save(out / 'data.npy', np.stack(data))
    for name, lens in (('arm', False), ('control', True), ('a2', False)):
        d = out / name
        d.mkdir()
        canonical._write_mode2_case(d, experiment(lens, False), data)
        if name == 'a2':
            a2_deck(d, a2=A2_RECORDS)
        else:
            a2_deck(d, a2=A2_RECORDS)
            p = d / 'denise.inp'
            p.write_text(p.read_text() + ''.join(
                f'# record {n}\n{k} ={v}\n' for n, (k, v) in enumerate(zip(A3_NAMES, A3_RECORDS), start=164)))
    geometry = dict(sources_m=[(cell(x) - 1) * DH for x in SRC_X], receivers=len(REC_X), z_m=(cell(ZSR) - 1) * DH)
    (out / 'geometry.json').write_text(json.dumps(geometry, indent=2))
    print(json.dumps(geometry))


# ---------------------------------------------------------------------------
def residual_data(api, out: Path):
    data = np.load(out / 'data.npy')
    start = experiment(False, False)
    d_r, w = [], []
    for s in range(len(SRC_X)):
        op = operator(api, start, s)
        try:
            f0 = op.prepare()
        finally:
            op.close()
        d_r.append(data[s].astype(np.float64) - f0)
        w.append(mute_weights(f0))
    return start, d_r, w


def transmission(out: Path):
    """Start model, initial image (A-2 run): gradient with W and with W = 1."""
    api = library(out)
    start, d_r, w = residual_data(api, out)
    b_l = np.ascontiguousarray(np.fromfile(out / 'a2/image/m9c.lsrtm_lambda.bin').reshape(NY, NX), np.float32)
    b_m = np.ascontiguousarray(np.fromfile(out / 'a2/image/m9c.lsrtm_mu.bin').reshape(NY, NX), np.float32)
    grads = {'with_W': np.zeros((NY, NX)), 'without_mute': np.zeros((NY, NX))}
    kept = total = 0.0
    S, St = smooth_ops()
    vp0 = np.sqrt((start.lam + 2 * start.mu) / start.rho); vs0 = np.sqrt(start.mu / start.rho)
    for s in range(len(SRC_X)):
        kept += float(np.sum((w[s] * d_r[s]) ** 2)); total += float(np.sum(d_r[s] ** 2))
        op = operator(api, start, s)
        try:
            op.prepare()
            jb = np.empty(op.data_shape, np.float32)
            assert api.denise_elastic_psv_born_apply_j_retain(op.context, b_l.ctypes.data_as(F),
                                                              b_m.ctypes.data_as(F), jb.ctypes.data_as(F)) == 0
            for name, weight in (('with_W', w[s] ** 2), ('without_mute', 1.0)):
                res = np.ascontiguousarray(weight * (jb.astype(np.float64) - d_r[s]), np.float32)
                arr = {n: np.zeros((NY, NX)) for n, _ in Terms._fields_}
                terms = Terms(*[arr[n].ctypes.data_as(D) for n, _ in Terms._fields_])
                assert api.denise_elastic_psv_born_background_gradient(op.context, res.ctypes.data_as(F),
                                                                       C.byref(terms)) == 0
                gl = arr['as1_lambda'] + arr['ats0_lambda']; gm = arr['as1_mu'] + arr['ats0_mu'] + arr['h_mu']
                grads[name] += St(mode0_chain(gl, gm, start.lam, start.mu, start.rho, vp0, vs0))
        finally:
            op.close()
    for name, g in grads.items():
        np.save(out / f'transmission_gz_{name}.npy', g)
    result = dict(dR_energy_kept_by_W=kept / total, dR_energy_removed_by_W=1 - kept / total,
                  rel_difference=float(np.linalg.norm(grads['with_W'] - grads['without_mute'])
                                       / np.linalg.norm(grads['with_W'])),
                  cosine=float(np.sum(grads['with_W'] * grads['without_mute'])
                               / np.linalg.norm(grads['with_W']) / np.linalg.norm(grads['without_mute'])))
    (out / 'transmission.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


# ---------------------------------------------------------------------------
def r3d(out: Path, iterations=8, step=float(np.float32(0.02))):
    """M9 FWI without image: E = 1/2 sum ||W (F(m) - d)||^2, same S, mode 0, Armijo."""
    api = library(out)
    data = np.load(out / 'data.npy').astype(np.float64)
    start = experiment(False, False)
    _, _, w = residual_data(api, out)
    vp0 = np.sqrt((start.lam + 2 * start.mu) / start.rho); vs0 = np.sqrt(start.mu / start.rho)
    S, St = smooth_ops()

    def model_of(z):
        u = S(z); vp = vp0 + u; vs = vs0 + u / (vp0 / vs0)
        lam, mu = lame(vp, vs, start.rho)
        return vp, vs, lam, mu

    def objective(lam, mu, grad=False):
        e = 0.0; gl = np.zeros((NY, NX)); gm = np.zeros((NY, NX))
        for s in range(len(SRC_X)):
            op = operator(api, start, s, lam, mu)
            try:
                f = op.prepare().astype(np.float64)
                r = w[s] * (f - data[s]); e += 0.5 * float(np.sum(r * r))
                if grad:
                    a = np.empty((NY, NX)); b = np.empty((NY, NX))
                    res = np.ascontiguousarray(w[s] * r, np.float32)
                    assert api.denise_elastic_psv_born_apply_jt(op.context, res.ctypes.data_as(F),
                                                                a.ctypes.data_as(D), b.ctypes.data_as(D)) == 0
                    gl += a; gm += b
            finally:
                op.close()
        return e, gl, gm

    z = np.zeros((NY, NX)); log = []
    vp, vs, lam, mu = model_of(z)
    for k in range(1, iterations + 1):
        e, gl, gm = objective(lam, mu, True)
        g = St(mode0_chain(gl, gm, lam, mu, start.rho, vp0, vs0))
        scale = float(np.max(np.abs(S(g)) / vp0))
        alpha = step / scale; gtp = -float(np.sum(g * g)); accepted = False
        for trial in range(1, 6):
            zt = z - alpha * g
            vpt, vst, lt, mt = model_of(zt)
            et, _, _ = objective(lt, mt)
            if et <= e + 1e-4 * alpha * gtp:
                z, vp, vs, lam, mu, accepted = zt, vpt, vst, lt, mt, True
                break
            alpha *= 0.5
        log.append(dict(iteration=k, E=e, E_new=et if accepted else e, alpha=alpha if accepted else 0.0,
                        trials=trial, accepted=accepted))
        print(log[-1], flush=True)
        if not accepted:
            break
    np.save(out / 'r3d_vp.npy', vp)
    (out / 'r3d_log.json').write_text(json.dumps(log, indent=2))


# ---------------------------------------------------------------------------
FSM_SOURCE = Path(__file__).with_name('abb_a3_fsm.c')


def fsm_binary(out: Path):
    exe = out / 'fsm'
    if not exe.exists():
        subprocess.run([shutil.which('cc') or 'gcc', '-O2', str(FSM_SOURCE), '-lm', '-o', str(exe)], check=True)
    return exe


def upsample(v, h):
    f = int(round(DH / h)); nx, nz = (NX - 1) * f + 1, (NY - 1) * f + 1
    xf = np.arange(nx) * h / DH; zf = np.arange(nz) * h / DH
    i0 = np.minimum(xf.astype(int), NX - 2); j0 = np.minimum(zf.astype(int), NY - 2); tx = xf - i0; tz = zf - j0
    a = v[np.ix_(j0, i0)]; b = v[np.ix_(j0, i0 + 1)]; c = v[np.ix_(j0 + 1, i0)]; d = v[np.ix_(j0 + 1, i0 + 1)]
    return (a * (1 - tx)[None] * (1 - tz)[:, None] + b * tx[None] * (1 - tz)[:, None]
            + c * (1 - tx)[None] * tz[:, None] + d * tx[None] * tz[:, None]), nx, nz


def refl_times(exe, work, vp, zr, maxoff, h=1.0):
    vf, nx, nz = upsample(vp, h); jr = int(round(zr / h))
    src = [120.0 + 65.0 * k for k in range(12)]; rec = list(np.arange(40.0, 921.0, 8.0))
    vfile = work / 'v.bin'; tfile = work / 't.bin'
    vf.astype(np.float64).tofile(vfile)
    row = {}
    for x in sorted(set(src) | set(rec)):
        subprocess.run([str(exe), str(nx), str(nz), str(h), str(vfile), str(int(round(x / h))),
                        str(int(round(ZSR / h))), str(tfile)], check=True)
        row[x] = np.fromfile(tfile).reshape(nz, nx)[jr]
    return {(s, g): float(np.min(row[s] + row[g])) for s in src for g in rec if abs(g - s) <= maxoff}


def delta_ms(a, b):
    return 1e3 * float(np.sqrt(np.mean([(a[k] - b[k]) ** 2 for k in a])))


def image_position(mu_img):
    x = np.arange(NX) * DH; z = np.arange(NY) * DH
    cols = np.where((x >= 300.0) & (x <= 660.0))[0]
    out = {}
    for zr in REFLECTORS:
        rows = np.where(np.abs(z - zr) <= 60.0)[0]
        depth = np.array([z[rows[int(np.argmax(np.abs(mu_img[rows, i])))]] for i in cols])
        out[f'{int(zr)}'] = dict(mean_m=float(depth.mean()), std_m=float(depth.std()))
    return out


def cycles(path: Path):
    rows = [l.split() for l in path.read_text().splitlines() if l and l[0].isdigit()]
    tail = [l for l in path.read_text().splitlines() if l.startswith('# E_initial')]
    return rows, tail


def evaluate(out: Path):
    exe = fsm_binary(out); work = out / 'eik'; work.mkdir(exist_ok=True)
    vp_true = VP * lens_factor(); vp_start = np.full((NY, NX), VP)
    res = {}
    for zr, maxoff in ((400.0, 600.0), (520.0, 800.0)):
        t_true = refl_times(exe, work, vp_true, zr, maxoff)
        entry = dict(start=delta_ms(refl_times(exe, work, vp_start, zr, maxoff), t_true))
        for arm in ('arm', 'control'):
            f = out / arm / 'image' / 'm9c.rfwi_vp.bin'
            if f.exists():
                entry[arm] = delta_ms(refl_times(exe, work, np.fromfile(f).reshape(NY, NX), zr, maxoff), t_true)
        if (out / 'r3d_vp.npy').exists():
            entry['r3d'] = delta_ms(refl_times(exe, work, np.load(out / 'r3d_vp.npy'), zr, maxoff), t_true)
        res[f'delta_{int(zr)}_ms'] = entry
    d4 = res['delta_400_ms']
    if 'arm' in d4 and 'control' in d4:
        res['verdict'] = {'R3-b': d4['arm'] <= 0.5 * d4['start'],
                          'R3-c_factor': d4['start'] - d4['arm'] >= 3 * d4['control'],
                          'R3-c_D_abs': d4['control'] <= D_ABS_MS}
    for arm in ('arm', 'control'):
        p = out / arm / 'image' / 'm9c.rfwi_cycles.txt'
        if p.exists():
            rows, tail = cycles(p)
            last = int(rows[-1][0])
            res[f'{arm}_cycles'] = dict(rows=rows, closing=tail,
                                        image_position_final=image_position(
                                            np.fromfile(out / arm / 'image' / f'm9c.rfwi_mu.iter_{last}.bin').reshape(NY, NX)))
    a2img = out / 'a2' / 'image' / 'm9c.lsrtm_mu.bin'
    if a2img.exists():
        res['image_position_initial'] = image_position(np.fromfile(a2img).reshape(NY, NX))
    (out / 'r3_result.json').write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if not k.endswith('_cycles')}, indent=2))


if __name__ == '__main__':
    command, directory = sys.argv[1], Path(sys.argv[2])
    {'prepare': prepare, 'transmission': transmission, 'r3d': r3d, 'evaluate': evaluate}[command](directory)
