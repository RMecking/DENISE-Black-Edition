"""PSV-P-3 evidence 5: undamped limit against the M9 forward operator.

The exact visco-PSV production kernels with the P-3 free surface are run
with zero attenuation (d = e = dip = 0) on a homogeneous half-space without
CPML and compared with the independently verified M9 elastic forward
operator (FREE_SURF=1) on the same grid, source and receivers.  The window
ends before any wave reaches the side or bottom edges, where the two codes
use different (zero versus periodic) halos.

Tolerance, fixed before the first comparison: both codes are FP32 with a
different operation order (DT-scaled lambda/mu operands in M9, g/f
coefficients in DENISE).  Rounding over 250 steps is expected near 1e-6
relative; 1e-4 relative L2 keeps a margin of about 100, while a wrong sign
or a missing ghost term changes the surface data by more than a percent
(review M1 table, 20-40 points per wavelength).  The rest attenuation is
exactly zero here, so it contributes nothing.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.physics.test_m9b1_elastic_psv_born_production import (
    Config as M9Config, F32P, I32P, born_library, _ptr,
)

pytestmark = pytest.mark.integration

RELATIVE_L2_MAX = 1.0e-4

NX, NY, NT = 140, 70, 250
DH, DT = 10.0, 1.0e-3
VP, VS, RHO = 2000.0, 1150.0, 2000.0
SOURCE = (70, 4)                       # one-based (i, j), row 4
RECEIVERS = ((80, 1), (90, 1), (100, 1), (110, 2), (95, 3))


def _ricker(nt, dt, fc=18.0, t0=0.07, amplitude=1.0e6):
    t = np.arange(nt) * dt - t0
    a = (np.pi * fc * t) ** 2
    return (amplitude * (1.0 - 2.0 * a) * np.exp(-a)).astype(np.float32)


@pytest.fixture(scope="module")
def harness(tmp_path_factory, repository_root: Path) -> Path:
    compiler = shutil.which("mpicc")
    if compiler is None:
        pytest.skip("mpicc is required for the P-3 kernel harness")
    exe = tmp_path_factory.mktemp("p3_m9_limit") / "p3_m9_limit"
    result = subprocess.run([
        compiler, "-std=c99", "-O3", "-fcommon", "-I", str(repository_root / "include"),
        str(repository_root / "tests/utilities/psv_p3_m9_limit_harness.c"),
        str(repository_root / "src/PSV/update_v_PML_PSV.c"),
        str(repository_root / "src/PSV/update_s_visc_PML_PSV.c"),
        str(repository_root / "src/PSV/visco_psv_exact_surface.c"),
        str(repository_root / "src/util.c"), "-lm", "-o", str(exe),
    ], text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    return exe


def _production(harness: Path, tmp_path: Path, source: np.ndarray) -> np.ndarray:
    lam = RHO * (VP * VP - 2.0 * VS * VS)
    mu = RHO * VS * VS
    stream = bytearray()
    stream += np.array([NX, NY, NT, SOURCE[0], SOURCE[1], len(RECEIVERS)], np.int32).tobytes()
    stream += np.array([DH, DT, lam, mu, RHO], np.float32).tobytes()
    stream += source.tobytes()
    stream += np.array([i for i, _ in RECEIVERS], np.int32).tobytes()
    stream += np.array([j for _, j in RECEIVERS], np.int32).tobytes()
    (tmp_path / "in.bin").write_bytes(bytes(stream))
    run = subprocess.run([str(harness), str(tmp_path / "in.bin"), str(tmp_path / "out.bin")],
                         text=True, capture_output=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    return np.fromfile(tmp_path / "out.bin", dtype=np.float32).reshape(NT, len(RECEIVERS), 2)


def _m9(api, source: np.ndarray) -> np.ndarray:
    lam = np.full((NY, NX), RHO * (VP * VP - 2.0 * VS * VS), np.float32)
    mu = np.full((NY, NX), RHO * VS * VS, np.float32)
    rho = np.full((NY, NX), RHO, np.float32)
    ri = np.array([i - 1 for i, _ in RECEIVERS], np.int32)
    rj = np.array([j - 1 for _, j in RECEIVERS], np.int32)
    config = M9Config(NX, NY, NT, 0, DH, DT, 0, 3, 4, 1, 1, 1, 0, 1, 2,
                      _ptr(lam), _ptr(mu), _ptr(rho), SOURCE[0] - 1, SOURCE[1] - 1,
                      _ptr(source), len(RECEIVERS), _ptr(ri, I32P), _ptr(rj, I32P),
                      0, 0.0, 0.0, 1.0, 0.0, 0.0)
    context = ctypes.c_void_p()
    assert api.denise_elastic_psv_born_create(ctypes.byref(config), ctypes.byref(context)) == 0, \
        api.denise_elastic_psv_born_last_error().decode()
    try:
        out = np.empty((NT, len(RECEIVERS), 2), np.float32)
        assert api.denise_elastic_psv_born_prepare(context, _ptr(out)) == 0
        return out
    finally:
        api.denise_elastic_psv_born_destroy(ctypes.byref(context))


def test_undamped_surface_equals_m9_forward(harness, born_library, tmp_path):
    source = _ricker(NT, DT)
    production = _production(harness, tmp_path, source).astype(np.float64)
    reference = _m9(born_library, source).astype(np.float64)
    norm = np.linalg.norm(reference)
    assert norm > 0.0
    relative = float(np.linalg.norm(production - reference) / norm)
    surface = float(np.abs(reference[:, :3, :]).max())
    print(f"PSV-P-3 M9 limit: relative L2 {relative:.3e}, surface peak {surface:.3e}")
    assert surface > 0.0
    assert relative <= RELATIVE_L2_MAX
