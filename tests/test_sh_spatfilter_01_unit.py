"""SH-SPATFILTER-01 operator checks P3a-P3e and P4 (filter level).

The production unit src/SH/visco_sh_exact_spatfilter.c is driven through a
small MPI harness (tests/utilities/sh_spatfilter_01_harness.c) and compared
with the independent dense reference tests/utilities/sh_spatfilter_01_reference.py.
Limits from docs/sh_spatfilter_01_contract.md section 5; never widen them.
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest

from tests.utilities import sh_spatfilter_01_reference as ref

CASE_MAGIC = 0x31465053
RESULT_MAGIC = 0x52465053
SYMMETRY_TOLERANCE = 1.0e-5       # P3a, relative
WIDTH_TOLERANCE = 0.02            # P3d, relative to sigma
REFERENCE_TOLERANCE = 1.0e-5      # P3e, max abs diff / max abs reference
DECOMPOSITIONS = [(1, 1), (2, 1), (1, 2), (2, 2)]
NXG, NYG = 24, 18


@pytest.fixture(scope="module")
def harness(tmp_path_factory: pytest.TempPathFactory, repository_root: Path) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler, "mpicc is required for the SH-SPATFILTER-01 harness"
    output = tmp_path_factory.mktemp("sh_spatfilter_01_unit") / "harness"
    command = [compiler, "-std=c99", "-O2", "-fcommon", "-I", str(repository_root / "include"),
               str(repository_root / "tests/utilities/sh_spatfilter_01_harness.c"),
               str(repository_root / "src/SH/visco_sh_exact_spatfilter.c"),
               str(repository_root / "src/SH/visco_sh_exact_step_scaling.c"),
               "-o", str(output), "-lm"]
    run = subprocess.run(command, cwd=repository_root, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert run.returncode == 0, run.stdout
    return output


def _launcher() -> str:
    launcher = shutil.which("mpiexec") or shutil.which("mpirun")
    assert launcher, "an MPI launcher is required"
    return launcher


def topo_mask(nxg: int = NXG, nyg: int = NYG) -> np.ndarray:
    """Soil below a stepped surface with a notch, an interior hole and a
    fixed frame (CPML-like) of 2 cells at the sides and the bottom."""
    m = np.zeros((nyg, nxg), dtype=np.float32)
    top = [3, 3, 3, 4, 4, 5, 6, 6, 7, 8, 8, 8, 2, 2, 8, 8, 7, 6, 5, 5, 4, 4, 4, 4]
    for i in range(nxg):
        m[top[i % len(top)]:, i] = 1.0
    m[:, :2] = 0.0
    m[:, -2:] = 0.0
    m[-2:, :] = 0.0
    m[11:13, 9:11] = 0.0                      # interior hole
    return m


def model(nxg: int = NXG, nyg: int = NYG) -> tuple[np.ndarray, np.ndarray]:
    jj, ii = np.indices((nyg, nxg))
    vs = (200.0 + 15.0 * jj + 4.0 * np.sin(ii)).astype(np.float32)
    rho = np.full((nyg, nxg), 1800.0, dtype=np.float32)
    return vs, rho


def run(harness: Path, workdir: Path, *, mask: np.ndarray, primary: np.ndarray,
        rho: np.ndarray, vectors: list[np.ndarray], mode: int, params: tuple,
        invmat1: int = 1, decomposition: tuple[int, int] = (1, 1)):
    nyg, nxg = mask.shape
    npx, npy = decomposition
    workdir.mkdir(parents=True, exist_ok=True)
    case = workdir / "case.bin"
    with case.open("wb") as s:
        s.write(struct.pack("=8i", CASE_MAGIC, nxg, nyg, npx, npy, mode, invmat1, len(vectors)))
        s.write(struct.pack("=4f", *params))
        for field in (primary, rho, mask):
            s.write(np.ascontiguousarray(field, dtype=np.float32).tobytes())
        for v in vectors:
            s.write(np.ascontiguousarray(v, dtype=np.float64).tobytes())
    result = subprocess.run([_launcher(), "--oversubscribe", "-n", str(npx * npy), str(harness),
                             str(case), str(workdir / "out")], cwd=workdir, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    assert result.returncode == 0, result.stdout
    outs = [np.zeros((nyg, nxg)) for _ in vectors]
    statuses, begin, stats = None, None, None
    for rank in range(npx * npy):
        raw = (workdir / f"out.{rank}").read_bytes()
        h = struct.unpack("=8i", raw[:32])
        assert h[0] == RESULT_MAGIC and h[1] == rank
        _, _, px, py, nx, ny, st, nvec = h
        begin = st if begin is None else begin
        assert st == begin
        st5 = struct.unpack("=5d", raw[32:72])
        stats = st5 if stats is None else stats
        assert st5 == stats or st != 0
        off = 72
        rank_statuses = []
        for k in range(nvec):
            (status,) = struct.unpack("=i", raw[off:off + 4]); off += 4
            block = np.frombuffer(raw[off:off + 8 * nx * ny], dtype=np.float64).reshape(ny, nx)
            off += 8 * nx * ny
            rank_statuses.append(status)
            outs[k][py * ny:(py + 1) * ny, px * nx:(px + 1) * nx] = block
        statuses = rank_statuses if statuses is None else statuses
        assert rank_statuses == statuses            # every rank reports the same
    return begin, stats, statuses, outs


MODE3 = (0.5, 0.5, 20.0, 1.0)      # sigma = 0.5 Cbar / 20 / 4 ~ 2.4 cells
MODE4 = (0.5, 0.3, 20.0, 1.0)      # sigma_x = Vs / 160, sigma_z = 0.3 Vs / 80, floor 1.5


def _widths(mode, params, primary, rho, mask, invmat1=1):
    params = tuple(float(np.float32(p)) for p in params)   # the harness passes float32
    vs = ref.vs_field(primary, rho, invmat1)
    return ref.widths(mode, params[0], params[1], params[2], params[3], vs, mask)


@pytest.mark.parametrize("mode,params", [(3, MODE3), (4, MODE4)])
def test_p3e_operator_against_dense_reference(harness, tmp_path, mode, params):
    mask = topo_mask()
    vs, rho = model()
    rng = np.random.default_rng(17 + mode)
    vectors = [rng.standard_normal(mask.shape) for _ in range(3)]
    begin, stats, statuses, outs = run(harness, tmp_path, mask=mask, primary=vs, rho=rho,
                                       vectors=vectors, mode=mode, params=params)
    assert begin == 0 and statuses == [0, 0, 0]
    sx, sz, cbar = _widths(mode, params, vs, rho, mask)
    m = mask == 1.0
    assert abs(stats[0] - cbar) <= 1e-12 * cbar
    assert abs(stats[1] - sx[m].min()) <= 1e-12 * sx[m].min()
    assert abs(stats[2] - sx[m].max()) <= 1e-12 * sx[m].max()
    assert abs(stats[3] - sz[m].min()) <= 1e-12 * sz[m].min()
    assert abs(stats[4] - sz[m].max()) <= 1e-12 * sz[m].max()
    for v, got in zip(vectors, outs):
        want = ref.apply_s(v, mask, sx, sz)
        assert np.abs(got - want).max() <= REFERENCE_TOLERANCE * np.abs(want).max()


def test_p3e_mode3_with_invmat1_3(harness, tmp_path):
    mask = topo_mask()
    vs, rho = model()
    mu = (rho.astype(np.float64) * vs.astype(np.float64) ** 2).astype(np.float32)
    v = np.random.default_rng(5).standard_normal(mask.shape)
    begin, stats, statuses, (got,) = run(harness, tmp_path, mask=mask, primary=mu, rho=rho,
                                         vectors=[v], mode=3, params=MODE3, invmat1=3)
    assert begin == 0 and statuses == [0]
    sx, sz, cbar = _widths(3, MODE3, mu, rho, mask, invmat1=3)
    assert abs(stats[0] - cbar) <= 1e-6 * cbar
    want = ref.apply_s(v, mask, sx, sz)
    assert np.abs(got - want).max() <= REFERENCE_TOLERANCE * np.abs(want).max()


@pytest.mark.parametrize("mode,params", [(3, MODE3), (4, MODE4)])
def test_p3a_p3b_symmetry_and_positivity(harness, tmp_path, mode, params):
    mask = topo_mask()
    vs, rho = model()
    rng = np.random.default_rng(29 + mode)
    u, v = rng.random(mask.shape), rng.random(mask.shape)
    w = [rng.standard_normal(mask.shape) for _ in range(4)]
    begin, _, statuses, outs = run(harness, tmp_path, mask=mask, primary=vs, rho=rho,
                                   vectors=[u, v, *w], mode=mode, params=params)
    assert begin == 0 and set(statuses) == {0}
    su, sv = outs[0], outs[1]
    left, right = float((u * sv).sum()), float((su * v).sum())
    assert abs(left - right) <= SYMMETRY_TOLERANCE * abs(left)
    for x, sx in zip(w, outs[2:]):
        assert float((x * sx).sum()) >= 0.0


@pytest.mark.parametrize("mode,params", [(3, MODE3), (4, MODE4)])
def test_p3c_nothing_outside_the_mask(harness, tmp_path, mode, params):
    mask = topo_mask()
    vs, rho = model()
    rng = np.random.default_rng(41)
    v = rng.standard_normal(mask.shape)
    v2 = v.copy()
    v2[mask != 1.0] = 1.0e6 * rng.standard_normal(int((mask != 1.0).sum()))
    begin, _, statuses, (a, b) = run(harness, tmp_path, mask=mask, primary=vs, rho=rho,
                                     vectors=[v, v2], mode=mode, params=params)
    assert begin == 0 and statuses == [0, 0]
    assert np.all(a[mask != 1.0] == 0.0)
    assert np.array_equal(a, b)


def test_p3d_impulse_width_far_from_the_edge(harness, tmp_path):
    n = 60
    mask = np.ones((n, n), dtype=np.float32)
    vs = np.full((n, n), 400.0, dtype=np.float32)
    rho = np.full((n, n), 1800.0, dtype=np.float32)
    params = (0.6, 0.6, 20.0, 1.0)           # sigma = 0.6 * 400 / 20 / 4 = 3 cells
    v = np.zeros((n, n)); v[30, 30] = 1.0
    begin, stats, statuses, (resp,) = run(harness, tmp_path, mask=mask, primary=vs, rho=rho,
                                          vectors=[v], mode=3, params=params)
    assert begin == 0 and statuses == [0]
    sigma = stats[1]
    assert abs(sigma - 3.0) < 1e-6
    wx, wz = ref.second_moment_width(resp, 30, 30)
    assert abs(wx - sigma) <= WIDTH_TOLERANCE * sigma
    assert abs(wz - sigma) <= WIDTH_TOLERANCE * sigma


@pytest.mark.parametrize("mode,params", [(3, MODE3), (4, MODE4)])
def test_p4_decomposition_bitwise(harness, tmp_path, mode, params):
    mask = topo_mask()
    vs, rho = model()
    v = np.random.default_rng(3).standard_normal(mask.shape)
    results = [run(harness, tmp_path / f"d{px}{py}", mask=mask, primary=vs, rho=rho,
                   vectors=[v], mode=mode, params=params, decomposition=(px, py))
               for px, py in DECOMPOSITIONS]
    first = results[0]
    for r in results[1:]:
        assert r[0] == 0 and r[2] == [0]
        assert r[1] == first[1]
        assert np.array_equal(r[3][0], first[3][0])


@pytest.mark.parametrize("mode,params,invmat1", [
    (2, MODE3, 1), (5, MODE3, 1), (3, (0.0, 0.5, 20.0, 1.0), 1),
    (3, (0.5, 0.5, 0.0, 1.0), 1), (4, (0.5, 0.0, 20.0, 1.0), 1),
    (3, (float("nan"), 0.5, 20.0, 1.0), 1), (3, MODE3, 2)])
def test_begin_stage_rejections(harness, tmp_path, mode, params, invmat1):
    mask = topo_mask()
    vs, rho = model()
    begin, _, statuses, _ = run(harness, tmp_path, mask=mask, primary=vs, rho=rho,
                                vectors=[np.ones(mask.shape)], mode=mode, params=params,
                                invmat1=invmat1, decomposition=(2, 1))
    assert begin < 0
    assert statuses == [begin]


def test_begin_stage_rejects_a_mask_value_other_than_0_or_1(harness, tmp_path):
    mask = topo_mask()
    mask[8, 8] = 0.5
    vs, rho = model()
    begin, _, _, _ = run(harness, tmp_path, mask=mask, primary=vs, rho=rho,
                         vectors=[np.ones(mask.shape)], mode=3, params=MODE3)
    assert begin < 0


# P6 (E5): the L-BFGS initial metric with an operator callback ---------------

@pytest.fixture(scope="module")
def lbfgs_harness(tmp_path_factory: pytest.TempPathFactory, repository_root: Path) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler, "mpicc is required for the SH-SPATFILTER-01 L-BFGS harness"
    output = tmp_path_factory.mktemp("sh_spatfilter_01_lbfgs") / "harness"
    command = [compiler, "-std=c99", "-O2", "-fcommon", "-I", str(repository_root / "include"),
               str(repository_root / "tests/utilities/sh_spatfilter_01_lbfgs_harness.c"),
               str(repository_root / "src/SH/visco_sh_exact_lbfgs.c"),
               "-o", str(output), "-lm"]
    run = subprocess.run(command, cwd=repository_root, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert run.returncode == 0, run.stdout
    return output


def _lbfgs(harness: Path, variant: int):
    run = subprocess.run([_launcher(), "-n", "1", str(harness), str(variant)], text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    assert run.returncode == 0, run.stdout
    lines = run.stdout.split()
    extra = None
    if "EXTRA" in lines:
        k = lines.index("EXTRA")
        lines, extra = lines[:k], np.array([float(x) for x in lines[k + 1:]])
    status, action, pairs = (int(x) for x in lines[:3])
    descent, *sigma = (float(x) for x in lines[3:7])
    values = np.array([float(x) for x in lines[7:]])
    cells = 6 * 5
    step = values[:3 * cells].reshape(3, 5, 6)
    grad = values[3 * cells:6 * cells].reshape(3, 5, 6)
    mask = values[6 * cells:].reshape(5, 6)
    if extra is not None:
        return status, action, pairs, descent, sigma, step, grad, mask, extra
    return status, action, pairs, descent, sigma, step, grad, mask


def test_p6_identity_operator_keeps_the_direction(lbfgs_harness):
    """S = I gives H0 = D: the direction equals the unchanged path; only the
    descent value switches to the Euclidean form of E5."""
    s0, a0, n0, d0, sig, step0, grad, mask = _lbfgs(lbfgs_harness, 0)
    s1, a1, n1, d1, _, step1, _, _ = _lbfgs(lbfgs_harness, 1)
    assert (s0, a0, s1, a1) == (0, 3, 0, 3) and n0 == n1 >= 1
    scale = np.abs(step0).max()
    assert np.abs(step1 - step0).max() <= 1e-6 * scale
    on = mask == 1.0
    g = np.concatenate([sig[c] * grad[c][on] for c in range(3)])
    d = np.concatenate([step1[c][on] / sig[c] for c in range(3)])
    assert math.isclose(d1, float(g @ d) / math.sqrt(float(g @ g) * float(d @ d)),
                        rel_tol=1e-5)
    # the direction is a descent direction in both forms
    assert d0 > 0.0 and d1 > 0.0


def test_p6_ascent_direction_falls_back(lbfgs_harness):
    status, action, _, descent, _, step, grad, mask = _lbfgs(lbfgs_harness, 2)
    assert status == 0 and action == 2
    assert descent < 0.0
    # the fallback step given in the request is kept unchanged
    jj, ii = np.indices((5, 6))
    precond = (np.float32(0.5) + np.float32(0.1) * ((ii + 1 + 2 * (jj + 1)) % 5).astype(np.float32))
    curv = np.array([3.0e-9, 5.0e-9, 4.0e-6], dtype=np.float32)
    for c in range(3):
        want = (-precond * grad[c].astype(np.float32)) / curv[c] * np.float32(0.4)
        assert np.array_equal(step[c].astype(np.float32), want.astype(np.float32))


def test_p6_callback_failure_is_reported(lbfgs_harness):
    status, *_ = _lbfgs(lbfgs_harness, 3)
    assert status == -40


def test_p6_dense_operator_against_two_loop_reference(lbfgs_harness):
    """Review note B2: a dense symmetric PSD S (not the identity), class weights
    1 / 0.7 / 1.3 and two cells outside E. The step, gamma, kappa and descent
    equal an independent numpy two-loop with H0 = D^(1/2) S D^(1/2)
    (contract 4, SH-LBFGS-01 3.3); tolerances of SH-LBFGS-01 O3."""
    status, action, pairs, descent, sig, step, grad, mask, extra = _lbfgs(lbfgs_harness, 4)
    assert (status, action, pairs) == (0, 3, 1)
    cells = 30
    gamma_c, kappa_c = extra[0], extra[1]
    rest = extra[2:]
    m_prev = rest[:3 * cells].reshape(3, cells)
    g_prev = rest[3 * cells:6 * cells].reshape(3, cells)
    m_k = rest[6 * cells:9 * cells].reshape(3, cells)
    precond = rest[9 * cells:10 * cells]
    w = rest[10 * cells:10 * cells + 3]
    s_op = rest[10 * cells + 3:].reshape(cells, cells)
    assert np.array_equal(s_op, s_op.T) and np.linalg.eigvalsh(s_op).min() > -1e-12
    assert not np.allclose(s_op, np.diag(np.diag(s_op)))
    e = mask.reshape(cells) == 1.0
    assert int((~e).sum()) == 2
    sig = np.array(sig)
    # sigma of the stage start: RMS of the first base model over E
    for c in range(3):
        assert math.isclose(sig[c], math.sqrt(float(np.mean(m_prev[c][e] ** 2))), rel_tol=1e-12)
    g_k = grad.reshape(3, cells)
    f32 = np.float32
    s = np.zeros((3, cells)); y = np.zeros((3, cells))
    for c in range(3):
        s[c][e] = ((m_k[c][e] - m_prev[c][e]) / sig[c]).astype(f32)
        y[c][e] = (sig[c] * (g_k[c][e] - g_prev[c][e])).astype(f32)
    sy = float(np.sum(s * y))
    assert sy > 1e-8 * math.sqrt(float(np.sum(s * s)) * float(np.sum(y * y)))
    rho = 1.0 / sy
    gx = np.zeros((3, cells))
    d_metric = np.zeros((3, cells))
    for c in range(3):
        gx[c][e] = sig[c] * g_k[c][e]
        d_metric[c][e] = float(f32(w[c])) * precond[e]

    def h0(v):
        out = np.zeros_like(v)
        for c in range(3):
            root = np.sqrt(d_metric[c])
            out[c] = np.where(e, root * (s_op @ np.where(e, root * v[c], 0.0)), 0.0)
        return out

    q = gx.copy()
    a = rho * float(np.sum(s * q))
    q -= a * y
    gamma = sy / float(np.sum(y * h0(y)))
    r = gamma * h0(q)
    b = rho * float(np.sum(y * r))
    d = r + (a - b) * s
    gd, gg, dd = float(np.sum(gx * d)), float(np.sum(gx * gx)), float(np.sum(d * d))
    kappa = 1.0 / math.sqrt(dd / (3 * int(e.sum())))
    want = np.where(e, sig[:, None] * kappa * d, 0.0)
    got = step.reshape(3, cells)
    assert np.abs(got - want).max() <= 1e-6 * np.abs(want).max()
    assert np.all(got[:, ~e] == 0.0)
    assert math.isclose(gamma_c, gamma, rel_tol=2e-6)
    assert math.isclose(kappa_c, kappa, rel_tol=2e-6)
    assert math.isclose(descent, gd / math.sqrt(gg * dd), rel_tol=2e-6)
    assert descent > 0.0
    # S is not diagonal, so D S, S D or D would give another direction
    for wrong in (lambda v: np.stack([np.where(e, d_metric[c] * (s_op @ v[c]), 0.0)
                                      for c in range(3)]),
                  lambda v: d_metric * v):
        q2 = gx - a * y
        r2 = (sy / float(np.sum(y * wrong(y)))) * wrong(q2)
        d2 = r2 + (a - rho * float(np.sum(y * r2))) * s
        w2 = np.where(e, sig[:, None] * d2 / math.sqrt(float(np.sum(d2 * d2)) / (3 * int(e.sum()))), 0.0)
        assert np.abs(w2 - want).max() > 1e-3 * np.abs(want).max()
