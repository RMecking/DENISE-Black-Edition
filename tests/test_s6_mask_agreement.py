"""S6-STARTMODELL-01 F6: the soil-mask rules of the program (C) and of the tool (Python)
give the same verdict and the same rule for the same masks (contract section 10).

The C check (``src/SH/sh_topo_fs.c``) stops at the first violated rule and checks
in three stages: values, then column by column (no soil, height function,
rule 1), then row by row (rules 2 and 3).  The tool lists every violated rule.
A defect of an early stage can also break a later rule (an overhang leaves a
narrow soil run), so the test takes the tool's rules of the earliest stage it
reports and asks that this set equals the C rule.
Marked ``integration``: it needs the program's C harness and MPI, so it runs
locally and not in the hosted non-physics CI step."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.test_sh_topo_fs_01 import FW, _harness, _rejection_masks, harness  # noqa: F401  (fixture)
from tests.utilities import sh_topo_fs_case as case
from tools.denise_tomo.mask import MaskError, check_mask, read_mask

# C message -> category of the tool's message
CATEGORY = {
    "a value is not exactly 0 or 1": "value",
    "a column has no soil node": "no soil",
    "air below soil: the mask is not a height function": "height function",
    "soil or a mirror node in the top CPML": "rule 1",
    "soil starts too close to the bottom CPML": "rule 1",
    "a soil run that ends at a vertical face is narrower than h nodes": "rule 2",
    "an air run between two soil runs is narrower than 2h - 1 nodes": "rule 2",
    "a vertical face is closer than h nodes to the left edge": "rule 3",
    "a vertical face is closer than h nodes to the right edge": "rule 3",
}


# stage of each rule in the C check
STAGE = {"value": 0, "no soil": 1, "height function": 1, "rule 1": 1, "rule 2": 2, "rule 3": 2}


def _first_stage(rules: set[str]) -> set[str]:
    first = min(STAGE[r] for r in rules)
    return {r for r in rules if STAGE[r] == first}


def _python_verdict(mask: np.ndarray, root: Path, fd: int) -> set[str]:
    nx, ny = mask.shape
    path = root / "py_mask.bin"
    mask.astype("<f4").tofile(path)
    try:
        soil = read_mask(path, nx, ny)
    except MaskError:
        return {"value"}
    out = set()
    for e in check_mask(soil, fw=FW, fdorder=fd):
        out.add("no soil" if "has no soil node" in e else "height function" if e.startswith("height") else e[:6])
    return out


def _c_verdict(run) -> set[str]:
    if run.returncode == 0:
        return set()
    return {cat for msg, cat in CATEGORY.items() if msg in run.stdout} or {"unknown: " + run.stdout[-300:]}


@pytest.mark.integration
@pytest.mark.parametrize("fd", [4, 8])
@pytest.mark.parametrize("name", ["notch", "ridge", "top_cpml", "left_edge", "right_edge_air",
                                  "overhang", "value", "no_soil"])
def test_rejected_masks_agree(harness: Path, mpiexec: str, tmp_path: Path, fd: int, name: str) -> None:
    mask, _ = _rejection_masks(fd)[name]
    c = _c_verdict(_harness(harness, mpiexec, mask, tmp_path, fd))
    py = _python_verdict(mask, tmp_path, fd)
    assert c and len(c) == 1, c
    assert py, (name, c, py)
    assert _first_stage(py) == c, (name, c, py)


@pytest.mark.integration
@pytest.mark.parametrize("fd", [4, 8])
@pytest.mark.parametrize("shape", ["flat", "s45", "s30", "hillstep"])
def test_accepted_masks_agree(harness: Path, mpiexec: str, tmp_path: Path, fd: int, shape: str) -> None:
    nx, ny = 120, 90
    mask = case.soil_mask(case.top_rows(nx, shape, FW, fd // 2, ny), ny)
    assert _c_verdict(_harness(harness, mpiexec, mask, tmp_path, fd)) == set()
    assert _python_verdict(mask, tmp_path, fd) == set()
