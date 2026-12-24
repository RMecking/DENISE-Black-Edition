"""Synthetic cover layers K3 and K4 (docs/s6_startmodell_01_contract.md, sections 12 to 14).

Slow cover layer over a fast half-space.  The picks come from the closed formula
``t = min(x / v1, x / v2 + 2 h sqrt(1 / v1^2 - 1 / v2^2)) + c0`` plus noise, never
from the solver of the tool.  Every number below was fixed before the first run.

    python -m tests.utilities.s6_fixc_case <workdir> [K4] [arm ...]

runs the arms of K3 (or K4), all by default, and prints the measures as JSON.
K3: ``F`` constant estimated, ``X`` fixed at the true 8 ms, ``X3`` / ``X13`` fixed at a
wrong value (report only).  ``FH`` and ``XH`` (TOMO-SCHRITT-01, section 13) are ``F`` and
``X`` with ``step_halvings = 4``.  ``XP`` (TOMO-ABBRUCH-01, section 14) is ``XH`` with
``gain_patience = 2``.  K4 has the arms ``XH``, ``XP`` and ``XP3`` (patience 3, report
only).  Nothing else differs between the arms of a case.

Definitions the proposal of K3 left open: ``sigma_ms`` equals the noise; picks beyond
the largest offset are dead; a column counts if the node at the true base depth is
supported by rays; the base of a column is the first soil depth with
``v >= (v1 + v2) / 2``; the error is ``|median over the columns - h|``.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.denise_case.model_io import read_grid, write_grid
from tools.denise_tomo.core import build, invert, write_invert_outputs

TOP = 1                                   # first soil row (0-based), so the surface lies at y = 2 dh
HALVED, PATIENT = {"step_halvings": 4}, {"step_halvings": 4, "gain_patience": 2}


@dataclass(frozen=True)
class Case:
    dh: float
    nx: int
    ny: int
    v1: float
    v2: float
    h: float
    c0_ms: float
    noise_ms: float
    seed: int
    shots: tuple                          # first, last, spacing of x in m
    receivers: tuple
    counts: tuple                         # number of shots and receivers, guards the two lines above
    offsets: tuple                        # smallest and largest offset in m
    classes: tuple
    max_passes: int
    arms: dict                            # name: options of ``inversion``

    @property
    def delay_ms(self) -> float:
        return 2.0 * self.h * math.sqrt(1.0 / self.v1 ** 2 - 1.0 / self.v2 ** 2) * 1e3

    @property
    def rows(self) -> int:
        """Number of soil rows in the cover."""
        return int(round(self.h / self.dh))


K3 = Case(dh=2.5, nx=240, ny=60, v1=600.0, v2=1500.0, h=15.0, c0_ms=8.0, noise_ms=0.5, seed=20261221,
          shots=(25.0, 575.0, 25.0), receivers=(15.0, 585.0, 5.0), counts=(23, 115), offsets=(10.0, 300.0),
          classes=(10, 25, 50, 100, 200, 300), max_passes=10,
          arms={"F": {}, "X": {"constant_c_ms": 8.0}, "X3": {"constant_c_ms": 3.0}, "X13": {"constant_c_ms": 13.0},
                "FH": HALVED, "XH": {"constant_c_ms": 8.0, **HALVED}, "XP": {"constant_c_ms": 8.0, **PATIENT}})
K4 = Case(dh=2.0, nx=240, ny=50, v1=450.0, v2=1800.0, h=10.0, c0_ms=5.0, noise_ms=1.0, seed=20261224,
          shots=(20.0, 460.0, 20.0), receivers=(12.0, 468.0, 2.0), counts=(23, 229), offsets=(8.0, 240.0),
          classes=(8, 25, 50, 100, 240), max_passes=20,
          arms={"XH": {"constant_c_ms": 5.0, **HALVED}, "XP": {"constant_c_ms": 5.0, **PATIENT},
                "XP3": {"constant_c_ms": 5.0, **PATIENT, "gain_patience": 3}})


def _positions(first: float, last: float, spacing: float) -> np.ndarray:
    return np.arange(first, last + 0.5 * spacing, spacing)


def write_case(root: Path, case: Case = K3) -> None:
    c = case
    depth = (np.arange(c.ny) - TOP) * c.dh
    soil = np.repeat((depth >= 0)[:, None], c.nx, axis=1)
    write_grid(root / "mask.bin", soil.astype(np.float32))
    start = np.where(soil, 900.0 + 4.0 * np.maximum(depth, 0.0)[:, None], 340.0)
    write_grid(root / "start.vp", start.astype(np.float32))
    y = (TOP + 1) * c.dh
    xs, xr = _positions(*c.shots), _positions(*c.receivers)
    assert (len(xs), len(xr)) == c.counts
    (root / "src.dat").write_text(f"{len(xs)}\n" + "".join(f"{x} 0.0 {y} 0.0 30.0 1.0 0.0 1\n" for x in xs), encoding="ascii")
    (root / "rec.dat").write_text("".join(f"{x} {y}\n" for x in xr), encoding="ascii")
    r = np.abs(xr[None, :] - xs[:, None])
    t = np.minimum(r / c.v1, r / c.v2 + c.delay_ms * 1e-3) + c.c0_ms * 1e-3
    t = t + np.random.default_rng(c.seed).normal(0.0, c.noise_ms * 1e-3, t.shape)
    t = np.where(r <= c.offsets[1], t, 0.0)
    for k, row in enumerate(t):
        (root / f"pick{k + 1}.dat").write_text("".join(f"{v:.8f}\n" for v in row), encoding="ascii")


def config(arm: str, case: Case = K3) -> dict:
    c = case
    inversion = {"mode": "absolute", "cell_m": 2 * c.dh, "smoothing": [[50, 10]], "min_hits": 5,
                 "min_offset_m": c.offsets[0], "max_passes": c.max_passes, "sigma_ms": c.noise_ms, **c.arms[arm]}
    return {"grid": {"nx": c.nx, "ny": c.ny, "dh": c.dh}, "wave": "PSV-P", "mask": "mask.bin", "sources": "src.dat",
            "receivers": "rec.dat", "picks": {"format": "denise", "prefix": "pick"}, "overwrite": True,
            "offset_classes_m": list(c.classes),
            "build": {"out_prefix": f"built{arm}", "overwrite": True, "vp_vs_ratio": 2.0,
                      "air": {"vp": 340, "vs": 170, "rho": 1.25}},
            "model": {"velocity_in": "start.vp", "velocity_out": f"tomo{arm}.vp"},
            "inversion": inversion, "output_dir": f"out{arm}"}


def _result(root: Path, arm: str, case: Case) -> tuple[np.ndarray, np.ndarray]:
    """Velocity and support of the soil rows."""
    v = read_grid(root / f"tomo{arm}.vp", case.nx, case.ny)[TOP:].astype(float)
    return v, read_grid(root / f"out{arm}" / "supported.bin", case.nx, case.ny)[TOP:] > 0


def run_arm(root: Path, arm: str, case: Case = K3) -> dict:
    cfg = config(arm, case)
    result = invert(cfg, root, progress=lambda m: None)
    summary = write_invert_outputs(result, cfg, root)
    r = summary["results"][0]
    v, supported = _result(root, arm, case)
    fast = v >= 0.5 * (case.v1 + case.v2)
    base = np.where(fast.any(axis=0), np.argmax(fast, axis=0) * case.dh, np.nan)
    columns = supported[case.rows]
    found = columns & np.isfinite(base)
    cover = supported[:case.rows]
    median = float(np.median(base[found])) if found.any() else None
    return {"arm": arm, "constant_c_ms": summary["constant_c_ms"], "constant_c_source": summary["constant_c_source"],
            "total_shift_ms": r["absolute_total_shift_ms"], "near_offset_check": summary["near_offset_check"],
            "columns": int(columns.sum()), "columns_with_base": int(found.sum()), "base_median_m": median,
            "base_error_m": None if median is None else abs(median - case.h),
            "cover_v_median_m_s": float(np.median(v[:case.rows][cover])),
            "cover_v_mean_m_s": float(np.mean(v[:case.rows][cover])),
            "rms_start_ms": r["history"][0]["rms_ms"], "rms_end_ms": r["rms_end_ms"],
            "passes": len(r["history"]) - 1, "steps": [h.get("step_factor", 1.0) for h in r["history"][1:]],
            "rms_ms": [h["rms_ms"] for h in r["history"]], "stop": r["stop"], "n_obs": summary["n_obs"]}


def model_error(root: Path, arm: str, reference: str, case: Case = K3) -> float:
    """Rms of ``(v - true) / true`` over the nodes that rays support in the arm ``reference``."""
    v, _ = _result(root, arm, case)
    _, supported = _result(root, reference, case)
    true = np.where(np.arange(case.ny - TOP) < case.rows, case.v1, case.v2)[:, None]
    return float(np.sqrt(np.mean(((v - true) / true)[supported] ** 2)))


def estimate(root: Path, arm: str) -> dict:
    """K6: the gradient that ``build`` estimates, with and without the fixed constant."""
    return build(config(arm), root)["estimate"]


def main(argv: list[str]) -> int:
    root = Path(argv[0])
    root.mkdir(parents=True, exist_ok=True)
    case, names = (K4, argv[2:]) if argv[1:2] == ["K4"] else (K3, argv[1:])
    write_case(root, case)
    arms = names or list(case.arms)
    out = {"delay_ms": case.delay_ms, "arms": {a: run_arm(root, a, case) for a in arms}}
    if "XH" in arms:
        out["model_error"] = {a: model_error(root, a, "XH", case) for a in arms}
    if case is K3:
        out["estimate"] = {a: estimate(root, a) for a in arms if a in ("F", "X", "X3", "X13")}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
