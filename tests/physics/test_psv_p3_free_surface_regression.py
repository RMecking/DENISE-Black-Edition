"""PSV-P-3 evidence 3: regression of unchanged paths against the base build.

Byte equality with a binary of the base commit (frozen external input,
``DENISE_P3_BASE_BINARY``; skipped when absent, as for P-2b/P-2c):

* the historical paths with FREE_SURF=1 keep Koehn's surface routines:
  viscoelastic and elastic forward modelling (MODE=0) and the elastic
  P/SV FWI gradient (MODE=1, L=0), which is not part of the exact path;
* the exact visco-PSV path with FREE_SURF=0 (raw gradient, MODE=1).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.physics import test_psv_p3_free_surface_gradient as g
from tests.utilities.runner import result_summary, run_denise

pytestmark = [pytest.mark.integration, pytest.mark.optional_prerequisite]


def _base_binary() -> Path:
    value = os.environ.get("DENISE_P3_BASE_BINARY")
    if not value:
        pytest.skip("DENISE_P3_BASE_BINARY is not set")
    return Path(value)


def _write(directory: Path, *, mode: int, free_surface: bool, viscoelastic: bool,
           observed: Path | None = None) -> None:
    config = g.Config()
    model = g._reference_model(config)
    g._write_case(directory, config, model, mode=mode, observed=observed)
    text = (directory / "denise.inp").read_text(encoding="ascii")
    if not free_surface:
        text = text.replace("FREE_SURF =1", "FREE_SURF =0")
    if not viscoelastic:
        text = text.replace(" L =1", " L =0")
    (directory / "denise.inp").write_text(text, encoding="ascii")


def _run(directory: Path, binary: Path, repository_root: Path, mpiexec: str):
    result = run_denise(repository_root=repository_root, case_directory=directory,
                        denise_binary=binary, mpiexec=mpiexec, ranks=1,
                        configuration={"package": "PSV-P-3", "role": "regression"},
                        timeout_seconds=180.0)
    assert result.returncode == 0, result_summary(result)


def _files(directory: Path, sub: str) -> dict[str, bytes]:
    root = directory / sub
    # JSON reports carry wall-clock timings; every numerical output is compared.
    return {p.name: p.read_bytes() for p in sorted(root.iterdir())
            if p.is_file() and p.suffix != ".json"}


@pytest.mark.parametrize("viscoelastic", [True, False], ids=["visco", "elastic"])
def test_historical_forward_with_free_surface_is_unchanged(
        tmp_path, repository_root, denise_binary, mpiexec, viscoelastic, monkeypatch):
    base = _base_binary()
    monkeypatch.delenv("DENISE_PSV_EXACT_FREE_SURFACE", raising=False)
    new, old = tmp_path / "new", tmp_path / "old"
    for directory, binary in ((new, denise_binary), (old, base)):
        _write(directory, mode=0, free_surface=True, viscoelastic=viscoelastic)
        _run(directory, binary, repository_root, mpiexec)
    assert _files(new, "su") == _files(old, "su")


def _observed(tmp_path, repository_root, mpiexec, *, free_surface, viscoelastic) -> Path:
    directory = tmp_path / "observed"
    config = g.Config()
    g._write_case(directory, config, g._target_model(g._reference_model(config), config), mode=0)
    text = (directory / "denise.inp").read_text(encoding="ascii")
    if not free_surface:
        text = text.replace("FREE_SURF =1", "FREE_SURF =0")
    if not viscoelastic:
        text = text.replace(" L =1", " L =0")
    (directory / "denise.inp").write_text(text, encoding="ascii")
    _run(directory, _base_binary(), repository_root, mpiexec)
    return directory


@pytest.mark.parametrize("case", ["elastic_fwi_free_surface", "exact_visco_no_surface"])
def test_gradient_paths_are_unchanged(tmp_path, repository_root, denise_binary, mpiexec,
                                      case, monkeypatch):
    base = _base_binary()
    monkeypatch.delenv("DENISE_PSV_EXACT_FREE_SURFACE", raising=False)
    monkeypatch.setenv("DENISE_PSV_EXACT_VISCO_GRADIENT", "1" if case == "exact_visco_no_surface" else "0")
    free_surface = case == "elastic_fwi_free_surface"
    viscoelastic = case == "exact_visco_no_surface"
    observed = _observed(tmp_path, repository_root, mpiexec,
                         free_surface=free_surface, viscoelastic=viscoelastic)
    new, old = tmp_path / "new", tmp_path / "old"
    for directory, binary in ((new, denise_binary), (old, base)):
        _write(directory, mode=1, free_surface=free_surface, viscoelastic=viscoelastic,
               observed=observed)
        _run(directory, binary, repository_root, mpiexec)
    assert _files(new, "jacobian") == _files(old, "jacobian")
    assert _files(new, "model") == _files(old, "model")
    assert _files(new, "su") == _files(old, "su")
