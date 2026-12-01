"""PSV-P-3 stage 0: frozen FP64 gates for the exact visco-PSV free surface.

These gates are fixed before any production P-3 code exists.  They check the
independent reference in ``tests/utilities/psv_p3_free_surface_reference.py``
(M9d3 closure plus the a3 elimination of the vertical strain rate):
traction, the elastic limit, a1/a3 agreement for Qp = Qs and separation for
Qp != Qs, unit-basis state matrices against the hand transpose, complex-step
material matrices against the hand material cotangents, a multistep J/JT
identity, and a nonlinear finite-difference ladder.

Thresholds are those of the frozen M9d3-0 oracle.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.utilities import psv_p3_free_surface_reference as ref

DOT_MAX = 5.0e-13
MATRIX_MAX = 5.0e-12
TRACTION_MAX = 5.0e-14
EPSILONS = (1.0, 0.5, 0.25, 0.125)
FD_DIRECTION_SCALE = 0.01
FD_REDUCTION_MIN = 3.9
FD_FINAL_MAX = 2.0e-5

ARMS = ("qp_equals_qs", "qp_neq_qs")


def _fixture(arm, **kw):
    return ref.fixture(qp_equals_qs=(arm == "qp_equals_qs"), **kw)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-300))


def _pack(cfg, state):
    batch = np.broadcast_shapes(*[np.shape(state[k]) for k in ref.STATE])
    return np.concatenate([np.broadcast_to(state[k], batch)[..., ref.active_mask(cfg, k)]
                           for k in ref.STATE], axis=-1)


def _unpack(cfg, vec):
    out, offset = {}, 0
    for k in ref.STATE:
        mask = ref.active_mask(cfg, k)
        n = int(mask.sum())
        field = np.zeros(vec.shape[:-1] + (cfg.ny, cfg.nx), dtype=vec.dtype)
        field[..., mask] = vec[..., offset:offset + n]
        out[k] = field
        offset += n
    return out


def _samples_vec(samples):
    return np.stack([v for pair in samples for v in pair], axis=-1)


def _state_matrix(cfg, mat):
    """Dense linear map (state, no source) -> (new state, samples)."""
    n = _pack(cfg, ref.zero_state(cfg)).shape[-1]
    basis = _unpack(cfg, np.eye(n))
    new, samples = ref.forward_step(cfg, basis, mat, 0.0)
    return np.concatenate([_pack(cfg, new), _samples_vec(samples)], axis=-1).T


@pytest.mark.parametrize("arm", ARMS)
def test_surface_is_traction_free_before_projection(arm):
    cfg, mat = _fixture(arm)
    rng = np.random.default_rng(11)
    trace = {}
    state = ref.random_state(cfg, rng)
    new, _ = ref.forward_step(cfg, state, mat, 0.0, project=False, trace=trace)
    scale = max(np.abs(new["sxx"]).max(), np.abs(new["syy"][1:]).max())
    assert np.abs(trace["syy_before_projection"]).max() / scale <= TRACTION_MAX


def test_elastic_limit_is_the_m9_plane_stress_closure():
    """d = e = 0: row-1 sxx increment A*DT*ex and vy ghost slope alpha*ex."""
    cfg, mat = ref.fixture(qp_equals_qs=True)
    for k in ("d", "e", "dip"):
        mat[k] = np.zeros_like(mat[k])
    rng = np.random.default_rng(12)
    state = ref.random_state(cfg, rng)
    for k in ("r", "p", "q"):
        state[k] = np.zeros_like(state[k])
    trace = {}
    new, _ = ref.forward_step(cfg, state, mat, 0.0, trace=trace)
    lam_plus_2mu = mat["g"][0] / cfg.dt
    mu = mat["f"][0] / cfg.dt
    lam = lam_plus_2mu - 2.0 * mu
    a_modulus = 4.0 * mu * (lam + mu) / (lam + 2.0 * mu)
    alpha = lam / (lam + 2.0 * mu)
    ex = trace["vxx"][0]
    increment = new["sxx"][0] - state["sxx"][0]
    assert _rel(increment, a_modulus * cfg.dt * ex) <= TRACTION_MAX
    assert _rel(-trace["ey"], alpha * ex) <= TRACTION_MAX
    assert _rel(trace["vyy"][0], trace["ey"]) <= TRACTION_MAX


def test_qp_equal_qs_a3_equals_a1_and_keeps_q_zero():
    cfg3, mat = ref.fixture(qp_equals_qs=True, surface="a3")
    cfg1, _ = ref.fixture(qp_equals_qs=True, surface="a1")
    rng = np.random.default_rng(13)
    s3 = ref.random_state(cfg3, rng)
    s3["q"][0] = 0.0
    s1 = {k: v.copy() for k, v in s3.items()}
    for _ in range(5):
        s3, _ = ref.forward_step(cfg3, s3, mat, 0.0)
        s1, _ = ref.forward_step(cfg1, s1, mat, 0.0)
    scale = max(np.abs(s3[k]).max() for k in ("sxx", "sxy", "vx", "vy"))
    assert np.abs(s3["q"][0]).max() / np.abs(s3["q"]).max() <= TRACTION_MAX
    for k in ref.STATE:
        assert np.abs(s3[k] - s1[k]).max() / scale <= TRACTION_MAX, k


def test_qp_neq_qs_separates_a3_from_a1():
    """On a source-driven run a3 carries a nonzero surface memory q and its
    data leave the a1 data by far more than FP64 noise (Qp != Qs only)."""
    cfg3, mat = ref.fixture(qp_equals_qs=False, surface="a3")
    cfg1, _ = ref.fixture(qp_equals_qs=False, surface="a1")
    wavelet = ref.ricker(60, cfg3.dt)
    s3, d3 = ref.run(cfg3, mat, 60, wavelet)
    s1, d1 = ref.run(cfg1, mat, 60, wavelet)
    assert _rel(d3, d1) > 1.0e-4
    assert np.abs(s3[-1]["q"][0]).max() > 0.1 * np.abs(s3[-1]["q"]).max()
    assert np.abs(s1[-1]["q"][0]).max() == 0.0


@pytest.mark.parametrize("arm", ARMS)
def test_stencil_and_direct_surface_rows_agree(arm):
    cfg_s, mat = _fixture(arm, surface="a3")
    cfg_d, _ = _fixture(arm, surface="direct")
    state = ref.random_state(cfg_s, np.random.default_rng(15))
    ns, _ = ref.forward_step(cfg_s, state, mat, 0.0)
    nd, _ = ref.forward_step(cfg_d, state, mat, 0.0)
    for k in ref.STATE:
        assert np.abs(ns[k] - nd[k]).max() <= TRACTION_MAX * max(np.abs(ns[k]).max(), 1.0), k


@pytest.mark.parametrize("surface", ("a3", "direct", "none"))
@pytest.mark.parametrize("arm", ARMS)
def test_hand_transpose_matches_unit_basis_matrix(arm, surface):
    cfg, mat = _fixture(arm, surface="a3" if surface == "none" else surface,
                        free_surface=surface != "none")
    matrix = _state_matrix(cfg, mat)
    rng = np.random.default_rng(16)
    for _ in range(3):
        cot = rng.standard_normal(matrix.shape[0])
        n_state = _pack(cfg, ref.zero_state(cfg)).shape[-1]
        bar_new = _unpack(cfg, cot[:n_state])
        sb = cot[n_state:].reshape(-1, 2)
        state = ref.random_state(cfg, rng)
        bar_old, _ = ref.reverse_step(cfg, state, mat, bar_new, [tuple(x) for x in sb])
        hand = _pack(cfg, bar_old)
        assert _rel(hand, matrix.T @ cot) <= MATRIX_MAX
        x = rng.standard_normal(matrix.shape[1])
        y = cot
        lhs, rhs = float(y @ (matrix @ x)), float(hand @ x)
        scale = max(np.linalg.norm(matrix @ x) * np.linalg.norm(y),
                    np.linalg.norm(x) * np.linalg.norm(hand))
        assert abs(lhs - rhs) / scale <= DOT_MAX


def _material_vector(mat):
    return np.concatenate([mat[k].ravel() for k in ref.MATERIAL])


def _material_unpack(cfg, vec):
    n = cfg.nx * cfg.ny
    return {k: vec[..., i * n:(i + 1) * n].reshape(vec.shape[:-1] + (cfg.ny, cfg.nx))
            for i, k in enumerate(ref.MATERIAL)}


@pytest.mark.parametrize("arm", ARMS)
def test_material_cotangents_match_complex_step_matrix(arm):
    cfg, mat = _fixture(arm)
    rng = np.random.default_rng(17)
    state = ref.random_state(cfg, rng, scale=1.0e-3)
    base = _material_vector(mat)
    n = base.size
    hstep = 1.0e-30
    perturbed = base[None, :] + 1j * hstep * np.abs(base)[None, :] * np.eye(n)
    batch = _material_unpack(cfg, perturbed)
    new, samples = ref.forward_step(cfg, state, batch, 0.0)
    out = np.concatenate([_pack(cfg, new), _samples_vec(samples)], axis=-1)
    jac = (out.imag / (hstep * np.abs(base)[:, None])).T  # outputs x materials
    cot = rng.standard_normal(jac.shape[0])
    n_state = _pack(cfg, ref.zero_state(cfg)).shape[-1]
    _, mb = ref.reverse_step(cfg, state, mat, _unpack(cfg, cot[:n_state]),
                             [tuple(x) for x in cot[n_state:].reshape(-1, 2)])
    hand = _material_vector(mb)
    assert _rel(hand, jac.T @ cot) <= MATRIX_MAX


@pytest.mark.parametrize("arm", ARMS)
def test_multistep_material_j_jt_identity(arm):
    cfg, mat = _fixture(arm)
    nt = 40
    wavelet = ref.ricker(nt, cfg.dt)
    rng = np.random.default_rng(18)
    direction = {k: 0.01 * mat[k] * rng.uniform(-1, 1, mat[k].shape) for k in ref.MATERIAL}
    hstep = 1.0e-30
    cmat = {k: mat[k] + 1j * hstep * direction[k] for k in ref.MATERIAL}
    _, cdata = ref.run(cfg, cmat, nt, wavelet)
    jdm = cdata.imag / hstep
    states, _ = ref.run(cfg, mat, nt, wavelet)
    r = rng.standard_normal(jdm.shape)
    grad, _ = ref.reverse_run(cfg, mat, states, r)
    lhs = float(np.sum(jdm * r))
    rhs = float(sum(np.sum(grad[k] * direction[k]) for k in ref.MATERIAL))
    scale = max(np.linalg.norm(jdm) * np.linalg.norm(r),
                np.linalg.norm(_material_vector(grad)) * np.linalg.norm(_material_vector(direction)))
    assert abs(lhs - rhs) / scale <= DOT_MAX


@pytest.mark.parametrize("arm", ARMS)
def test_nonlinear_fd_ladder_for_surface_material(arm):
    """Central FD of 0.5||d||^2 along 1% directions in rows 1-4 only."""
    cfg, mat = _fixture(arm)
    nt = 40
    wavelet = ref.ricker(nt, cfg.dt)
    rng = np.random.default_rng(19)
    rows = np.zeros((cfg.ny, cfg.nx))
    rows[:4] = 1.0
    direction = {k: FD_DIRECTION_SCALE * mat[k] * rng.uniform(-1, 1, mat[k].shape) * rows
                 for k in ("f", "g", "d", "e")}

    def objective(eps):
        m = {k: mat[k] + eps * direction.get(k, 0.0) for k in ref.MATERIAL}
        _, data = ref.run(cfg, m, nt, wavelet)
        return 0.5 * float(np.sum(data * data))

    states, data = ref.run(cfg, mat, nt, wavelet)
    grad, _ = ref.reverse_run(cfg, mat, states, data)
    analytic = float(sum(np.sum(grad[k] * direction[k]) for k in direction))
    errors = []
    for eps in EPSILONS:
        fd = (objective(eps) - objective(-eps)) / (2.0 * eps)
        errors.append(abs(fd - analytic) / abs(analytic))
    for a, b in zip(errors, errors[1:]):
        assert a / b >= FD_REDUCTION_MIN
    assert errors[-1] < FD_FINAL_MAX
