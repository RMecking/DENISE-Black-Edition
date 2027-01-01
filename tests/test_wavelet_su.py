"""src/wavelet_su.c: source wavelets from an SU file (acoustic RTM of plane waves).

The function wrote one value behind its array and did not notice a file with too
few or too short traces.  The returned values of a file that fits stay the same:
first sample 0, then samples 2 to ns of the file.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
NSRC, NS = 2, 7


@pytest.fixture(scope="module")
def harness(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("mpicc")
    if compiler is None:
        pytest.skip("mpicc not found")
    target = tmp_path_factory.mktemp("wavelet_su") / "harness"
    built = subprocess.run([compiler, "-O1", "-fcommon", "-I", str(REPOSITORY_ROOT / "include"),
                            str(REPOSITORY_ROOT / "tests/utilities/wavelet_su_harness.c"),
                            str(REPOSITORY_ROOT / "src/wavelet_su.c"), "-lm", "-o", str(target)],
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert built.returncode == 0, built.stdout
    return target


def _call(harness: Path, root: Path, traces: int, samples: int, stated: int | None = None, ns: int = NS):
    data = np.array([[100 * k + j for j in range(1, samples + 1)] for k in range(1, traces + 1)], "<f4")
    with (root / "w_shot1.su").open("wb") as stream:
        for trace in data:
            head = np.zeros(120, "<u2")
            head[57] = samples if stated is None else stated        # bytes 115-116: samples of the trace
            stream.write(head.tobytes() + trace.tobytes())
    return data, subprocess.run([str(harness), "w", str(NSRC), str(ns)], cwd=root, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


@pytest.mark.parametrize("stated", [None, 0])
def test_values_of_a_fitting_file_and_no_write_behind_the_array(harness: Path, tmp_path: Path, stated: int | None) -> None:
    data, done = _call(harness, tmp_path, NSRC, NS, stated)
    assert done.returncode == 0, done.stdout
    values = np.array([float(line.split()[3]) for line in done.stdout.splitlines() if line.startswith("value")]).reshape(NSRC, NS)
    data[:, 0] = 0.0
    assert np.array_equal(values, data)
    assert "guard intact" in done.stdout and "overwritten" not in done.stdout


@pytest.mark.parametrize("traces, samples, stated, ns, message", [
    (1, NS, None, NS, "trace 2 of 2 is missing"),
    (2, NS - 2, None, NS, f"trace 1 holds {NS - 2} samples, the run needs {NS}"),
    (2, NS + 2, None, NS, f"trace 1 holds {NS + 2} samples, the run needs {NS}"),
    (1, NS - 2, 0, NS, f"trace 1 is shorter than the {NS} samples"),
    (2, 10, None, 60769, "too many time steps"),
])
def test_file_that_does_not_fit_is_refused(harness: Path, tmp_path: Path, traces: int, samples: int,
                                           stated: int | None, ns: int, message: str) -> None:
    _, done = _call(harness, tmp_path, traces, samples, stated, ns)
    assert done.returncode == 3 and message in done.stdout, done.stdout
