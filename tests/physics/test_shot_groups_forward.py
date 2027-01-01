"""Forward runs with shot groups (more processes than subdomains).

The viscoelastic PSV run hung at the start: neighbour numbers of a shot group
were used among all processes.  The acoustic, VTI, TTI and elastic SH paths hang
for the same reason and compute every shot in every group; they refuse groups.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest

from tests.physics import test_visco_psv_physical_gradient_oracle as oracle
from tests.physics.test_source_file import CASES, ONE, TWO
from tests.utilities.psv_topo_c1_case import run

pytestmark = pytest.mark.integration


def _visco_psv(denise_binary: Path, mpiexec: str, root: Path, groups: int, nprocx: int) -> dict[str, bytes]:
    config = oracle.ViscoPSVOracleConfig()
    oracle._write_case(root, config=config, model=oracle._reference_model(config), mode=0)
    deck = root / "denise.inp"
    text, found = re.subn(r"^NPROCX *=.*$", f"NPROCX ={nprocx}", deck.read_text(), flags=re.M)
    assert found == 1
    deck.write_text(text)
    first = (root / "source.dat").read_text().splitlines()[1].split()
    second = [*first[:5], "2.0", *first[6:]]
    (root / "source.dat").write_text(f"2\n{' '.join(first)}\n{' '.join(second)}\n")
    done = run(denise_binary, mpiexec, root, timeout=60, ranks=groups * nprocx)
    assert done.returncode == 0, done.stdout[-3000:]
    return {path.name: path.read_bytes() for path in (root / "su").glob("synthetic_*.shot*")}


def test_visco_psv_groups_give_the_same_traces(denise_binary: Path, mpiexec: str, tmp_path: Path) -> None:
    one = _visco_psv(denise_binary, mpiexec, tmp_path / "one", 1, 1)
    assert len(one) == 4 and one["synthetic_y.su.shot1"] != one["synthetic_y.su.shot2"]
    for groups, nprocx in ((2, 1), (2, 2)):
        assert _visco_psv(denise_binary, mpiexec, tmp_path / f"g{groups}x{nprocx}", groups, nprocx) == one


@pytest.mark.parametrize("physics", [2, 3, 4, 5])
def test_other_paths_refuse_groups(denise_binary: Path, mpiexec: str, tmp_path: Path, physics: int) -> None:
    module, config = CASES["sh" if physics == 5 else "psv"]
    module.generate_case(tmp_path, config=replace(config), nprocx=1)
    (tmp_path / "source.dat").write_text(f"2\n{ONE}\n{TWO}\n")
    deck = tmp_path / "denise.inp"
    deck.write_text(re.sub(r"^PHYSICS *=.*$", f"PHYSICS ={physics}", deck.read_text(), flags=re.M))
    done = run(denise_binary, mpiexec, tmp_path, timeout=60, ranks=2)
    assert done.returncode != 0 and "Shot groups (more than NPROCX*NPROCY processes) are not available" in done.stdout
