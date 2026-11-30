"""A-1 gates: illumination compensation and impedance image on the M9 migration.

Contract: docs/abb_a1_rtm.md. Every expected value below is computed from the
definition in NumPy (or plain Python for ordered sums), never by calling the
conditioning code under test. Raw images, J and J^T must stay unchanged.
"""
from __future__ import annotations

import ctypes
from dataclasses import replace
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from tests.physics import test_m9b1_elastic_psv_born_production as m9b1
from tests.physics import test_m9c_elastic_psv_migration_driver as canonical
from tests.physics.test_m9c_elastic_psv_migration_driver import migration_library  # noqa: F401
from tests.utilities.elastic_psv_born_reference import make_experiment

F32P = ctypes.POINTER(ctypes.c_float)
F64P = ctypes.POINTER(ctypes.c_double)
VISIT = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, F32P)
KAPPA = np.float32(0.1)


def _p64(a):
    return a.ctypes.data_as(F64P)


def _p32(a):
    return a.ctypes.data_as(F32P)


# --------------------------------------------------------------------------
# Independent definitions (docs/abb_a1_rtm.md)
# --------------------------------------------------------------------------
def ref_accumulate(w, q):
    """w += ((VXX^2 + VYX^2) + VXY^2) + VYY^2 in FP64, element-wise."""
    q = np.asarray(q, dtype=np.float64)
    s = q[0] * q[0]
    s = s + q[1] * q[1]
    s = s + q[2] * q[2]
    s = s + q[3] * q[3]
    return w + s


def ref_epsilon(w, kappa):
    """kappa * median(W) over all cells; even count: mean of the two central values."""
    v = sorted(float(x) for x in np.asarray(w, dtype=np.float64).ravel())
    n = len(v)
    median = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0
    return float(kappa) * median


def ref_impedance(gl, gm, lam, mu, rho):
    lam, mu, rho = (np.asarray(a, dtype=np.float32).astype(np.float64) for a in (lam, mu, rho))
    vp = np.sqrt((lam + 2.0 * mu) / rho)
    vs = np.sqrt(mu / rho)
    return 2.0 * vp * gl, 2.0 * vs * (gm - 2.0 * gl)


def ref_laplacian(a, dh):
    out = np.zeros_like(a)
    c = a[1:-1, 1:-1]
    s = (a[1:-1, 2:] - c) + (a[1:-1, :-2] - c)
    s = s + (a[2:, 1:-1] - c)
    s = s + (a[:-2, 1:-1] - c)
    out[1:-1, 1:-1] = -s / (dh * dh)
    return out


# --------------------------------------------------------------------------
# Libraries
# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def conditioning(tmp_path_factory, repository_root: Path):
    compiler = shutil.which("cc") or shutil.which("gcc")
    assert compiler, "a C99 compiler is required"
    output = tmp_path_factory.mktemp("a1cond") / "libdenise_a1_conditioning.so"
    subprocess.run([
        compiler, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
        "-fPIC", "-shared", "-I", str(repository_root / "include"),
        str(repository_root / "src/PSV/elastic_psv_image_conditioning.c"),
        "-lm", "-o", str(output)], check=True)
    api = ctypes.CDLL(str(output))
    api.denise_elastic_psv_illumination_epsilon.argtypes = [
        F64P, ctypes.c_size_t, ctypes.c_double, F64P]
    api.denise_elastic_psv_image_compensate.argtypes = [
        F64P, F64P, ctypes.c_double, ctypes.c_size_t, F64P]
    api.denise_elastic_psv_image_impedance.argtypes = [
        F64P, F64P, F32P, F32P, F32P, ctypes.c_size_t, F64P, F64P]
    api.denise_elastic_psv_image_laplacian.argtypes = [
        F64P, ctypes.c_int, ctypes.c_int, ctypes.c_double, F64P]
    api.denise_elastic_psv_image_conditioning_last_error.restype = ctypes.c_char_p
    return api


@pytest.fixture(scope="session")
def a1lib(migration_library):  # noqa: F811
    api = migration_library
    api.denise_elastic_psv_migrate_illuminated.argtypes = [
        ctypes.POINTER(canonical.MigrationRequest),
        ctypes.POINTER(canonical.MigrationResult), F64P]
    api.denise_elastic_psv_migrate_illuminated.restype = ctypes.c_int
    api.denise_elastic_psv_born_visit_background.argtypes = [
        ctypes.c_void_p, VISIT, ctypes.c_void_p]
    api.denise_elastic_psv_born_visit_background.restype = ctypes.c_int
    api.denise_elastic_psv_born_copy_strain.argtypes = [ctypes.c_void_p, ctypes.c_int, F32P]
    api.denise_elastic_psv_born_set_replay_segments.argtypes = [ctypes.c_void_p, ctypes.c_int]
    return api


def _rng_images(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape), rng.standard_normal(shape)


# --------------------------------------------------------------------------
# 1. Pure conditioning functions against the definition
# --------------------------------------------------------------------------
@pytest.mark.parametrize("shape", ((7, 9), (6, 8)))
def test_epsilon_compensation_match_definition_bitwise(conditioning, shape):
    rng = np.random.default_rng(150)
    w = rng.random(shape) ** 3 * 1e-4
    w[0, 0] = 0.0  # unilluminated cell stays finite through epsilon
    raw = rng.standard_normal(w.shape)
    eps = ctypes.c_double()
    assert conditioning.denise_elastic_psv_illumination_epsilon(
        _p64(w), w.size, float(KAPPA), ctypes.byref(eps)) == 0
    expected_eps = ref_epsilon(w, float(KAPPA))
    assert eps.value == expected_eps
    out = np.empty_like(raw)
    assert conditioning.denise_elastic_psv_image_compensate(
        _p64(raw), _p64(w), eps.value, w.size, _p64(out)) == 0
    assert out.tobytes() == (raw / (w + expected_eps)).tobytes()


@pytest.mark.parametrize("w,kappa,fragment", [
    (np.zeros((3, 3)), 0.1, "identically zero"),
    (np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [2.0, 3.0, 4.0]]), 0.1, "more than half"),
    (np.full((3, 3), -1.0), 0.1, "negative"),
    (np.full((3, 3), np.nan), 0.1, "nonfinite"),
    (np.ones((3, 3)), 0.0, "finite and positive"),
    (np.ones((3, 3)), -0.1, "finite and positive"),
    (np.ones((3, 3)), float("inf"), "finite and positive"),
])
def test_epsilon_rejects_invalid_input(conditioning, w, kappa, fragment):
    eps = ctypes.c_double(7.0)
    w = np.ascontiguousarray(w)
    assert conditioning.denise_elastic_psv_illumination_epsilon(
        _p64(w), w.size, kappa, ctypes.byref(eps)) != 0
    assert fragment in conditioning.denise_elastic_psv_image_conditioning_last_error().decode()


def test_impedance_matches_fixed_density_chain_rule_including_fluid(conditioning):
    ny, nx = 6, 8
    rng = np.random.default_rng(151)
    rho = np.asarray(1000 + 1500 * rng.random((ny, nx)), np.float32)
    vp = 1500 + 3000 * rng.random((ny, nx))
    vs = vp / (1.7 + rng.random((ny, nx)))
    vs[0, :] = 0.0  # fluid row: mu = 0 exactly
    mu = np.asarray(rho * vs ** 2, np.float32)
    lam = np.asarray(rho * vp ** 2 - 2 * mu.astype(np.float64), np.float32)
    gl, gm = _rng_images((ny, nx), 152)
    gip, gis = np.empty_like(gl), np.empty_like(gl)
    assert conditioning.denise_elastic_psv_image_impedance(
        _p64(gl), _p64(gm), _p32(lam), _p32(mu), _p32(rho), gl.size, _p64(gip), _p64(gis)) == 0
    eip, eis = ref_impedance(gl, gm, lam, mu, rho)
    assert gip.tobytes() == eip.tobytes()
    assert gis.tobytes() == eis.tobytes()
    assert np.all(gis[0] == 0.0)
    # Ip = rho Vp at fixed rho: the Ip image is the Vp image divided by rho.
    g_vp = 2.0 * rho.astype(np.float64) * np.sqrt(
        (lam.astype(np.float64) + 2 * mu.astype(np.float64)) / rho.astype(np.float64)) * gl
    np.testing.assert_allclose(gip, g_vp / rho.astype(np.float64), rtol=1e-14)


def test_impedance_rejects_nonphysical_background(conditioning):
    one = np.ones((3, 3))
    lam = np.full((3, 3), 1e9, np.float32)
    mu = np.full((3, 3), 1e9, np.float32)
    rho = np.full((3, 3), 2000, np.float32)
    rho[1, 1] = 0.0
    out = np.empty_like(one)
    assert conditioning.denise_elastic_psv_image_impedance(
        _p64(one), _p64(one), _p32(lam), _p32(mu), _p32(rho), 9, _p64(out), _p64(out)) != 0


def test_laplacian_matches_five_point_definition_with_zero_frame(conditioning):
    a, _ = _rng_images((9, 12), 153)
    out = np.full_like(a, 99.0)
    assert conditioning.denise_elastic_psv_image_laplacian(_p64(a), 12, 9, 4.0, _p64(out)) == 0
    assert out.tobytes() == ref_laplacian(a, 4.0).tobytes()
    assert not out[0].any() and not out[-1].any() and not out[:, 0].any() and not out[:, -1].any()
    # A linear ramp has zero Laplacian; a constant is annihilated (low wavenumber).
    y, x = np.mgrid[:9, :12]
    ramp = np.ascontiguousarray(3.0 * x - 2.0 * y + 5.0, dtype=np.float64)
    assert conditioning.denise_elastic_psv_image_laplacian(_p64(ramp), 12, 9, 4.0, _p64(out)) == 0
    assert np.max(np.abs(out)) <= 1e-12
    assert conditioning.denise_elastic_psv_image_laplacian(_p64(a), 2, 9, 4.0, _p64(out)) != 0
    assert conditioning.denise_elastic_psv_image_laplacian(_p64(a), 12, 9, 0.0, _p64(out)) != 0


def test_compensation_is_a_symmetric_positive_diagonal(conditioning):
    """P = diag(1/(W+eps)) with eps > 0: <Pa,b> = <a,Pb> and <Pa,a> > 0."""
    rng = np.random.default_rng(154)
    w = rng.random((5, 6)) ** 4
    eps = ctypes.c_double()
    assert conditioning.denise_elastic_psv_illumination_epsilon(
        _p64(w), w.size, 0.1, ctypes.byref(eps)) == 0
    a, b = _rng_images(w.shape, 155)
    pa, pb = np.empty_like(a), np.empty_like(b)
    for x, px in ((a, pa), (b, pb)):
        assert conditioning.denise_elastic_psv_image_compensate(
            _p64(x), _p64(w), eps.value, w.size, _p64(px)) == 0
    assert math.isclose(float(np.sum(pa * b)), float(np.sum(a * pb)), rel_tol=1e-13)
    assert float(np.sum(pa * a)) > 0.0
    assert np.all(1.0 / (w + eps.value) > 0)


# --------------------------------------------------------------------------
# 2. Read-only background visitor
# --------------------------------------------------------------------------
def _visit_all(api, op):
    seen = []

    @VISIT
    def callback(user, timestep, slot):
        cells = op.exp.nx * op.exp.ny
        seen.append((timestep, np.ctypeslib.as_array(slot, shape=(4 * cells,)).copy()))
        return 0
    status = api.denise_elastic_psv_born_visit_background(op.context, callback, None)
    return status, seen


@pytest.mark.parametrize("segments", (0, 1, 3, 7, 24))
def test_visitor_reproduces_copy_strain_in_order(a1lib, segments):
    exp = make_experiment("interior")
    op = m9b1.Operator(a1lib, exp)
    try:
        if segments:
            assert a1lib.denise_elastic_psv_born_set_replay_segments(op.context, segments) == 0
        op.prepare()
        status, seen = _visit_all(a1lib, op)
        assert status == 0
        assert [t for t, _ in seen] == list(range(exp.nt))
        slot = np.empty(4 * exp.nx * exp.ny, np.float32)
        for t, values in seen:
            assert a1lib.denise_elastic_psv_born_copy_strain(op.context, t, _p32(slot)) == 0
            assert values.tobytes() == slot.tobytes()
    finally:
        op.close()


def test_visitor_abort_and_unprepared_fail_closed(a1lib):
    exp = make_experiment("interior")
    op = m9b1.Operator(a1lib, exp)
    try:
        @VISIT
        def stop(user, timestep, slot):
            return 1 if timestep == 5 else 0
        assert a1lib.denise_elastic_psv_born_visit_background(op.context, stop, None) != 0
        assert b"prepared" in a1lib.denise_elastic_psv_born_last_error()
        op.prepare()
        assert a1lib.denise_elastic_psv_born_visit_background(op.context, stop, None) != 0
        assert b"aborted at timestep 5" in a1lib.denise_elastic_psv_born_last_error()
    finally:
        op.close()


def test_visitor_leaves_jt_and_j_bitwise_unchanged(a1lib):
    exp = make_experiment("interior")
    rng = np.random.default_rng(156)
    data = rng.standard_normal((exp.nt, len(exp.receivers), 2)).astype(np.float32)
    dl = rng.standard_normal((exp.ny, exp.nx)).astype(np.float32) * 1e7
    fresh = m9b1.Operator(a1lib, exp)
    walked = m9b1.Operator(a1lib, exp)
    try:
        for op in (fresh, walked):
            assert a1lib.denise_elastic_psv_born_set_replay_segments(op.context, 3) == 0
            op.prepare()
        assert _visit_all(a1lib, walked)[0] == 0
        for a, b in zip(fresh.jt(data), walked.jt(data)):
            assert a.tobytes() == b.tobytes()
        assert fresh.j(dl, np.zeros_like(dl)).tobytes() == walked.j(dl, np.zeros_like(dl)).tobytes()
    finally:
        fresh.close()
        walked.close()


# --------------------------------------------------------------------------
# 3. Illuminated migration driver
# --------------------------------------------------------------------------
def _reference_w(api, exp, owner):
    """Per-shot W from copy_strain, summed in ascending shot order."""
    total = np.zeros((exp.ny, exp.nx))
    for shot in range(len(exp.sources)):
        op = m9b1.Operator(api, exp, shot)
        try:
            op.prepare()
            w = np.zeros((exp.ny, exp.nx))
            slot = np.empty((4, exp.ny, exp.nx), np.float32)
            for t in range(exp.nt):
                assert api.denise_elastic_psv_born_copy_strain(op.context, t, _p32(slot)) == 0
                w = ref_accumulate(w, slot)
            total = total + w
        finally:
            op.close()
    return total


def _run_illuminated(api, owner):
    result = canonical.MigrationResult()
    w = np.empty((owner.request.ny, owner.request.nx))
    status = api.denise_elastic_psv_migrate_illuminated(
        ctypes.byref(owner.request), ctypes.byref(result), _p64(w))
    assert status == 0, api.denise_elastic_psv_migration_last_error().decode()
    shape = (owner.request.ny, owner.request.nx)
    images = tuple(np.ctypeslib.as_array(p, shape=(result.cell_count,)).copy().reshape(shape)
                   for p in (result.image_lambda_raw, result.image_mu_raw))
    replayed = result.replayed_steps
    api.denise_elastic_psv_migration_result_destroy(ctypes.byref(result))
    return images, w, replayed


@pytest.mark.parametrize("case", ("interior", "active_cpml"))
def test_illuminated_driver_keeps_raw_images_and_matches_definition(a1lib, case):
    exp = make_experiment(case)
    if case == "interior":
        exp = replace(exp, sources=((17, 16), (25, 22)))
    data, _ = canonical._migration_data_and_oracle(exp)
    raw, diag = canonical._run(a1lib, canonical.RequestOwner(exp, data))
    images, w, replayed = _run_illuminated(a1lib, canonical.RequestOwner(exp, data))
    for a, b in zip(raw, images):
        assert a.tobytes() == b.tobytes()
    assert replayed == diag["replayed_steps"]  # diagnostics describe J^T, not the walk
    assert w.tobytes() == _reference_w(a1lib, exp, None).tobytes()
    assert np.all(w >= 0) and w.max() > 0


def test_illuminated_driver_rejects_null_map(a1lib):
    exp = make_experiment("interior")
    data, _ = canonical._migration_data_and_oracle(exp)
    owner = canonical.RequestOwner(exp, data)
    result = canonical.MigrationResult()
    assert a1lib.denise_elastic_psv_migrate_illuminated(
        ctypes.byref(owner.request), ctypes.byref(result), F64P()) != 0
    assert b"output map" in a1lib.denise_elastic_psv_migration_last_error()


# --------------------------------------------------------------------------
# 4. Executable MODE=2 (records 150-153)
# --------------------------------------------------------------------------
SWITCH_NAMES = ("RTM_ILLUM", "RTM_ILLUM_EPS", "RTM_IMAGE_IMPEDANCE", "RTM_IMAGE_LAPLACE")


def _with_records(directory: Path, values, *, placeholders=True, extra_edits=None):
    """Append placeholder records 123-149 and A-1 records 150-153."""
    path = directory / "denise.inp"
    text = path.read_text(encoding="ascii")
    lines = []
    if placeholders:
        lines += [f"# positional parameter {n:03d}\nA1_PLACEHOLDER_{n} =0" for n in range(123, 150)]
    if values is not None:
        for n, (name, value) in enumerate(zip(SWITCH_NAMES, values), start=150):
            lines.append(f"# positional parameter {n:03d}\n{name} ={value}")
    text = text + "".join(line + "\n" for line in lines)
    for old, new in (extra_edits or {}).items():
        assert old in text
        text = text.replace(old, new)
    path.write_text(text, encoding="ascii")


def _mode2_case(tmp_path, kind="interior"):
    exp = make_experiment(kind)
    if kind == "interior":
        exp = replace(exp, sources=((17, 16), (25, 22)))
    data, _ = canonical._migration_data_and_oracle(exp)
    paths = canonical._write_mode2_case(tmp_path, exp, data)
    return exp, data, paths


def _run_mode2(directory: Path, binary: Path, ranks=1, top=(1, 1)):
    if top != (1, 1):
        text = (directory / "denise.inp").read_text()
        text = text.replace("NPROCX =1", f"NPROCX ={top[0]}").replace("NPROCY =1", f"NPROCY ={top[1]}")
        (directory / "denise.inp").write_text(text)
    command = ["mpiexec", "--oversubscribe", "-n", str(ranks), str(binary), "denise.inp", "workflow.inp"]
    return subprocess.run(command, cwd=directory, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False, timeout=300)


def _image(directory: Path, name, exp):
    return np.fromfile(directory / "image" / f"m9c.{name}.bin", np.float64).reshape(exp.ny, exp.nx)


def _expected_products(raw_l, raw_m, w, exp, illum, impedance, laplace):
    out = {}
    gl, gm, tag = raw_l, raw_m, "raw"
    if illum:
        eps = ref_epsilon(w, float(KAPPA))
        out["illumination"] = w
        gl, gm, tag = raw_l / (w + eps), raw_m / (w + eps), "illum"
        out["image_lambda_illum"], out["image_mu_illum"] = gl, gm
    if impedance:
        out[f"image_ip_{tag}"], out[f"image_is_{tag}"] = ref_impedance(gl, gm, exp.lam, exp.mu, exp.rho)
    if laplace:
        bases = [k for k in out if k != "illumination"] or None
        if bases is None:
            out["image_lambda_raw_lap"] = ref_laplacian(raw_l, exp.dh)
            out["image_mu_raw_lap"] = ref_laplacian(raw_m, exp.dh)
        else:
            for k in bases:
                out[k + "_lap"] = ref_laplacian(out[k], exp.dh)
    return out


COMBINATIONS = [
    (1, 1, 1),
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (0, 1, 1),
]


@pytest.mark.integration
@pytest.mark.parametrize("illum,impedance,laplace", COMBINATIONS)
def test_mode2_products_match_definition(tmp_path, a1lib, denise_binary, illum, impedance, laplace):
    exp, data, paths = _mode2_case(tmp_path)
    raw_reference, _ = canonical._run(a1lib, canonical.RequestOwner(exp, data))
    w = _reference_w(a1lib, exp, None) if illum else None
    _with_records(tmp_path, (illum, f"{KAPPA:.9g}" if illum else 0, impedance, laplace))
    completed = _run_mode2(tmp_path, denise_binary)
    assert completed.returncode == 0, completed.stdout
    raw_l, raw_m = _image(tmp_path, "image_lambda_raw", exp), _image(tmp_path, "image_mu_raw", exp)
    assert raw_l.tobytes() == raw_reference[0].tobytes()
    assert raw_m.tobytes() == raw_reference[1].tobytes()
    expected = _expected_products(raw_l, raw_m, w, exp, illum, impedance, laplace)
    produced = sorted(p.name for p in (tmp_path / "image").iterdir())
    assert produced == sorted(["m9c.image_lambda_raw.bin", "m9c.image_mu_raw.bin"]
                              + [f"m9c.{k}.bin" for k in expected])
    for name, values in expected.items():
        assert _image(tmp_path, name, exp).tobytes() == np.asarray(values).tobytes(), name
    assert "A-1 image conditioning products" in completed.stdout


@pytest.mark.integration
def test_mode2_switches_off_with_placeholders_is_bitwise_baseline(tmp_path, denise_binary):
    base = tmp_path / "base"
    off = tmp_path / "off"
    for directory in (base, off):
        directory.mkdir()
        exp, data, _ = _mode2_case(directory)
    _with_records(off, (0, 0, 0, 0))
    first = _run_mode2(base, denise_binary)
    second = _run_mode2(off, denise_binary)
    assert first.returncode == 0 and second.returncode == 0, first.stdout + second.stdout
    for name in ("image_lambda_raw", "image_mu_raw"):
        assert (base / "image" / f"m9c.{name}.bin").read_bytes() == (off / "image" / f"m9c.{name}.bin").read_bytes()
    assert sorted(p.name for p in (off / "image").iterdir()) == [
        "m9c.image_lambda_raw.bin", "m9c.image_mu_raw.bin"]
    assert "A-1" not in second.stdout


@pytest.mark.integration
def test_mode2_records_below_150_leave_switches_off(tmp_path, denise_binary):
    """A file that ends before line 150 keeps every A-1 switch at 0."""
    exp, data, _ = _mode2_case(tmp_path)
    path = tmp_path / "denise.inp"
    path.write_text(path.read_text() + "# positional parameter 123\nRTM_ILLUM =1\n")
    completed = _run_mode2(tmp_path, denise_binary)
    assert completed.returncode == 0, completed.stdout
    assert sorted(p.name for p in (tmp_path / "image").iterdir()) == [
        "m9c.image_lambda_raw.bin", "m9c.image_mu_raw.bin"]


@pytest.mark.integration
@pytest.mark.parametrize("values,fragment", [
    ((2, 0, 0, 0), "RTM_ILLUM (record 150) must be 0 or 1"),
    ((1, 0, 0, 0), "RTM_ILLUM_EPS (record 151) must be finite and positive"),
    ((1, -0.1, 0, 0), "RTM_ILLUM_EPS (record 151) must be finite and positive"),
    ((0, 0.1, 0, 0), "RTM_ILLUM_EPS (record 151) must be 0 with RTM_ILLUM=0"),
    ((0, 0, 2, 0), "RTM_IMAGE_IMPEDANCE (record 152) must be 0 or 1"),
    ((0, 0, 0, -1), "RTM_IMAGE_LAPLACE (record 153) must be 0 or 1"),
])
def test_mode2_invalid_records_fail_closed_and_remove_outputs(tmp_path, denise_binary, values, fragment):
    exp, data, paths = _mode2_case(tmp_path)
    _with_records(tmp_path, values)
    for name in ("image_lambda_raw", "image_mu_raw", "illumination", "image_lambda_illum"):
        (tmp_path / "image" / f"m9c.{name}.bin").write_bytes(b"stale")
    completed = _run_mode2(tmp_path, denise_binary)
    assert completed.returncode != 0, completed.stdout
    assert fragment in completed.stdout
    assert not paths["lambda"].exists() and not paths["mu"].exists()


@pytest.mark.integration
def test_mode2_failure_after_switches_on_removes_every_product(tmp_path, denise_binary):
    exp, data, paths = _mode2_case(tmp_path)
    _with_records(tmp_path, (1, f"{KAPPA:.9g}", 1, 1))
    for name in ("illumination", "image_ip_illum_lap"):
        (tmp_path / "image" / f"m9c.{name}.bin").write_bytes(b"stale")
    paths["vx1"].unlink()
    completed = _run_mode2(tmp_path, denise_binary)
    assert completed.returncode != 0
    assert list((tmp_path / "image").iterdir()) == []


@pytest.mark.integration
@pytest.mark.parametrize("mode", (0, 1))
def test_records_rejected_outside_m9_mode2(tmp_path, denise_binary, mode):
    exp, data, _ = _mode2_case(tmp_path)
    _with_records(tmp_path, (0, 0, 1, 0), extra_edits={"MODE =2": f"MODE ={mode}"})
    completed = _run_mode2(tmp_path, denise_binary)
    assert completed.returncode != 0
    assert "A-1 records 150-153" in completed.stdout


@pytest.mark.integration
@pytest.mark.parametrize("top", ((2, 1), (1, 2), (2, 2)))
def test_mode2_mpi_products_match_serial(tmp_path, a1lib, denise_binary, top):
    serial = tmp_path / "serial"
    mpi = tmp_path / "mpi"
    for directory in (serial, mpi):
        directory.mkdir()
        exp, data, _ = _mode2_case(directory, "active_cpml")
        _with_records(directory, (1, f"{KAPPA:.9g}", 1, 1))
    first = _run_mode2(serial, denise_binary)
    second = _run_mode2(mpi, denise_binary, ranks=top[0] * top[1], top=top)
    assert first.returncode == 0, first.stdout
    assert second.returncode == 0, second.stdout
    names = sorted(p.name for p in (serial / "image").iterdir())
    assert names == sorted(p.name for p in (mpi / "image").iterdir())
    assert len(names) == 2 + 1 + 2 + 2 + 4
    # The illumination map has the same per-cell order on every rank: bitwise.
    assert (serial / "image" / "m9c.illumination.bin").read_bytes() == \
        (mpi / "image" / "m9c.illumination.bin").read_bytes()
    for name in names:
        a = np.fromfile(mpi / "image" / name, np.float64)
        b = np.fromfile(serial / "image" / name, np.float64)
        assert np.linalg.norm(a - b) <= 1e-12 * np.linalg.norm(b), name
    # Products on the MPI root follow the definition from its own raw images.
    raw_l = _image(mpi, "image_lambda_raw", exp)
    raw_m = _image(mpi, "image_mu_raw", exp)
    w = _image(mpi, "illumination", exp)
    for name, values in _expected_products(raw_l, raw_m, w, exp, 1, 1, 1).items():
        assert _image(mpi, name, exp).tobytes() == np.asarray(values).tobytes(), name


@pytest.mark.integration
def test_mode2_free_surface_illumination_matches_walk(tmp_path, a1lib, denise_binary):
    from tests.physics import test_m9d3_surface_mode2 as surface
    exp, data, _ = surface.case("oblique")
    owner = surface.owner(exp, data)
    images, w, _ = _run_illuminated(a1lib, owner)
    canonical._write_mode2_case(tmp_path, exp, data)
    _with_records(tmp_path, (1, f"{KAPPA:.9g}", 1, 0), extra_edits={"FREE_SURF =0": "FREE_SURF =1"})
    completed = _run_mode2(tmp_path, denise_binary)
    assert completed.returncode == 0, completed.stdout
    assert _image(tmp_path, "illumination", exp).tobytes() == w.tobytes()
    assert _image(tmp_path, "image_lambda_raw", exp).tobytes() == images[0].tobytes()
    expected = _expected_products(images[0], images[1], w, exp, 1, 1, 0)
    for name, values in expected.items():
        assert _image(tmp_path, name, exp).tobytes() == np.asarray(values).tobytes(), name


# --------------------------------------------------------------------------
# 5. CUDA backend
# --------------------------------------------------------------------------
from tests.physics import test_m9e4_cuda_replay_mode2 as replay_fixture  # noqa: E402
from tests.physics.test_m9e4_cuda_replay_mode2 import replay  # noqa: E402,F401
from tests.physics.test_m9e3_cuda_jt_migration import jt  # noqa: E402,F401
from tests.physics.test_m9e2_cuda_free_surface_born import backends  # noqa: E402,F401


@pytest.fixture(scope="session")
def cuda_a1(replay):  # noqa: F811
    cpu, libs = replay
    for lib in libs.values():
        lib.denise_cuda_m9_illumination.argtypes = [ctypes.c_void_p, F64P, ctypes.c_size_t]
        lib.denise_cuda_m9_migrate_request_illuminated.argtypes = [
            ctypes.POINTER(canonical.MigrationRequest), ctypes.POINTER(canonical.MigrationResult), F64P]
    return cpu, libs, replay_fixture


@pytest.mark.parametrize("mode", ("nofma", "fma"))
@pytest.mark.parametrize("surface", (0, 1))
@pytest.mark.parametrize("segments", (0, 3, 7))
def test_cuda_illumination_matches_its_own_operands_bitwise(cuda_a1, mode, surface, segments):
    from tests.physics import test_m9e1_cuda_elastic_psv_forward as e1
    from tests.physics import test_m9e2_cuda_free_surface_born as e2
    from tests.physics import test_m9e3_cuda_jt_migration as e3
    _, libs, r4 = cuda_a1
    lib = libs[mode]
    cfg, _ = e2.fixture(surface, nt=41, nx=11, ny=9, cpml=True)
    full = e3.create(lib, cfg)
    context = r4.create(lib, cfg, segments) if segments else full
    try:
        e1.check(lib, lib.denise_cuda_m9_prepare(full))
        if segments:
            e1.check(lib, lib.denise_cuda_m9_prepare(context))
        operands = np.empty((cfg.nt, 4, cfg.ny, cfg.nx), np.float32)
        e1.check(lib, lib.denise_cuda_m9_download(full, e1.F(), e1.F(), e1.F(), e1.fp(operands)))
        expected = np.zeros((cfg.ny, cfg.nx))
        for t in range(cfg.nt):
            expected = ref_accumulate(expected, operands[t])
        w = np.empty((cfg.ny, cfg.nx))
        e1.check(lib, lib.denise_cuda_m9_illumination(context, _p64(w), w.size))
        assert w.tobytes() == expected.tobytes()
    finally:
        if segments:
            lib.denise_cuda_m9_destroy(ctypes.byref(context))
        lib.denise_cuda_m9_destroy(ctypes.byref(full))


@pytest.mark.parametrize("case", ("interior", "active_cpml"))
def test_cuda_illuminated_request_matches_cpu(cuda_a1, a1lib, case):
    _, libs, _ = cuda_a1
    lib = libs["nofma"]
    exp = make_experiment(case)
    if case == "interior":
        exp = replace(exp, sources=((17, 16), (25, 22)))
    data, _ = canonical._migration_data_and_oracle(exp)
    cpu_images, cpu_w, _ = _run_illuminated(a1lib, canonical.RequestOwner(exp, data))
    owner = canonical.RequestOwner(exp, data)
    plain = canonical.MigrationResult()
    assert lib.denise_cuda_m9_migrate_request(ctypes.byref(owner.request), ctypes.byref(plain)) == 0
    shape = (exp.ny, exp.nx)
    plain_l = np.ctypeslib.as_array(plain.image_lambda_raw, shape=(plain.cell_count,)).copy()
    lib.denise_cuda_m9_migration_result_destroy(ctypes.byref(plain))
    result = canonical.MigrationResult()
    w = np.empty(shape)
    assert lib.denise_cuda_m9_migrate_request_illuminated(
        ctypes.byref(owner.request), ctypes.byref(result), _p64(w)) == 0, \
        lib.denise_cuda_m9_migration_last_error().decode()
    gl = np.ctypeslib.as_array(result.image_lambda_raw, shape=(result.cell_count,)).copy()
    lib.denise_cuda_m9_migration_result_destroy(ctypes.byref(result))
    assert gl.tobytes() == plain_l.tobytes()  # raw image unchanged by the switch
    # Backend difference only: CPU and CUDA background strains differ in rounding.
    assert np.linalg.norm(w - cpu_w) <= 1e-5 * np.linalg.norm(cpu_w)
    assert np.linalg.norm(gl.reshape(shape) - cpu_images[0]) <= 6e-5 * np.linalg.norm(cpu_images[0])
