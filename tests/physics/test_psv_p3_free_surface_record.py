"""PSV-P-3 record 170 FREE_SURF_EXACT (owner decision 2026-12-02, option C).

MODE=0 with FREE_SURF=1 names the surface in stdout: the historical routine
with record 170 = 0 (or absent), the exact surface with 1; record 170 = 1
outside the exact envelope (here L=0) is rejected before any propagation.
"""

from __future__ import annotations

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.utilities.runner import run_denise

pytestmark = pytest.mark.integration


def _forward(tmp_path, name, repository_root, denise_binary, mpiexec, *, exact, elastic=False):
    config = g.Config()
    directory = tmp_path / name
    g._write_case(directory, config, g._reference_model(config), mode=0, exact_surface=exact)
    if elastic:
        deck = directory / "denise.inp"
        deck.write_text(deck.read_text(encoding="ascii").replace(" L =1", " L =0"), encoding="ascii")
    return run_denise(repository_root=repository_root, case_directory=directory,
                      denise_binary=denise_binary, mpiexec=mpiexec, ranks=1,
                      configuration={"package": "PSV-P-3", "role": "record-170"},
                      timeout_seconds=120.0)


def test_record_170_selects_and_names_the_surface(tmp_path, repository_root, denise_binary, mpiexec):
    old = _forward(tmp_path, "historical", repository_root, denise_binary, mpiexec, exact=False)
    new = _forward(tmp_path, "exact", repository_root, denise_binary, mpiexec, exact=True)
    assert old.returncode == 0 and new.returncode == 0
    assert "Free surface (FREE_SURF=1): historical routine" in old.stdout_path.read_text()
    assert "Free surface (FREE_SURF=1): exact visco-PSV surface" in new.stdout_path.read_text()
    # grid rule (owner decision 4): this coarse case has 0.87*Vs_min/(2/TS*DH)
    # = 1348.5/(26*10) = 5.2 < 15 points; warning only with the exact surface
    warning = "WARNING (exact visco PSV free surface): 5.2 grid points per Rayleigh wavelength"
    assert warning in new.stdout_path.read_text()
    assert "WARNING (exact visco PSV free surface)" not in old.stdout_path.read_text()
    old_x = (tmp_path / "historical" / "su" / "synthetic_x.su.shot1").read_bytes()
    new_x = (tmp_path / "exact" / "su" / "synthetic_x.su.shot1").read_bytes()
    assert old_x != new_x


def test_record_170_outside_the_exact_envelope_is_rejected(tmp_path, repository_root,
                                                           denise_binary, mpiexec):
    result = _forward(tmp_path, "elastic", repository_root, denise_binary, mpiexec,
                      exact=True, elastic=True)
    assert result.returncode != 0
    output = result.stdout_path.read_text() + result.stderr_path.read_text()
    assert "record 170 FREE_SURF_EXACT=1 requires" in output
