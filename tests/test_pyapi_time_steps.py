"""NT of pyapi_denise.py against the rule of the program, NT = iround(TIME / DT) in single precision."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def api(monkeypatch: pytest.MonkeyPatch):
    """The module imports segyio, which only reading seismograms needs; the tests do without it."""
    monkeypatch.setitem(sys.modules, "segyio", types.ModuleType("segyio"))
    monkeypatch.syspath_prepend(str(REPOSITORY_ROOT))
    monkeypatch.delitem(sys.modules, "pyapi_denise", raising=False)
    yield importlib.import_module("pyapi_denise")
    sys.modules.pop("pyapi_denise", None)


@pytest.mark.parametrize("ratio, steps", [(30.0, 30), (30.25, 30), (30.75, 31), (31.0, 31)])
def test_number_of_time_steps_of_a_forward_run(api, ratio: float, steps: int) -> None:
    ones = np.ones((60, 60), "f4")
    run = api.Denise(str(REPOSITORY_ROOT), verbose=0)
    run.set_model(api.Model(2500 * ones, 1400 * ones, 2000 * ones, 10.0))
    run.MODE = 0
    run.TIME = 1.0
    run._calc_nt_dt()
    run.TIME = ratio * run.DT
    run._calc_nt_dt()
    assert run.NT == steps


def test_rounding_in_single_precision(api) -> None:
    """Pairs of both kinds from a fixed random series; the expected value follows src: (int)floor(x + 0.5)."""
    rng = np.random.default_rng(1)
    times, steps = rng.uniform(0.5, 5.0, 20000), rng.uniform(1e-4, 2e-3, 20000)
    x = times.astype("f4") / steps.astype("f4")
    assert x.dtype == np.float32
    want = np.floor(x.astype(float) + 0.5).astype(int)
    assert [api._time_steps(a, b) for a, b in zip(times, steps)] == want.tolist()
    assert np.any(np.floor(times / steps + 0.5) != want) and np.any((times / steps).astype(int) != want)
