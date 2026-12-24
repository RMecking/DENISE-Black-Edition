"""Reference K3 of TOMO-FIXC-01 (docs/s6_startmodell_01_contract.md, section 12).

Slow cover layer over a fast half-space.  The picks come from the closed formula
``t = min(x / v1, x / v2 + 2 h sqrt(1 / v1^2 - 1 / v2^2)) + c0`` plus noise, never
from the solver of the tool.  Every number below was fixed before the first run.

    python -m tests.utilities.s6_fixc_case <workdir> [arm ...]

runs the arms (all by default) and prints the measures as JSON:
``F`` constant estimated, ``X`` fixed at the true 8 ms, ``X3`` / ``X13`` fixed at a
wrong value (report only).  ``FH`` and ``XH`` (TOMO-SCHRITT-01, section 13) are ``F`` and
``X`` with ``step_halvings = 4``; nothing else differs.

Definitions the proposal left open: ``sigma_ms`` equals the noise; picks beyond
300 m are dead; a column counts if the node at the true base depth is supported
by rays; the base of a column is the first soil depth with ``v >= (v1 + v2) / 2``;
the error is ``|median over the columns - h|``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from tools.denise_case.model_io import read_grid, write_grid
from tools.denise_tomo.core import build, invert, write_invert_outputs

DH, NX, NY = 2.5, 240, 60
TOP = 1                                   # first soil row (0-based): y = 5 m
V1, V2, H, C0_MS = 600.0, 1500.0, 15.0, 8.0
NOISE_MS, SEED = 0.5, 20261221
MAX_OFFSET = 300.0
V_BASE = 0.5 * (V1 + V2)
DELAY_MS = 2.0 * H * math.sqrt(1.0 / V1 ** 2 - 1.0 / V2 ** 2) * 1e3
ARMS = {"F": None, "X": C0_MS, "X3": C0_MS - 5.0, "X13": C0_MS + 5.0}
HALVED = {"FH": "F", "XH": "X"}


def write_case(root: Path) -> None:
    depth = (np.arange(NY) - TOP) * DH
    soil = np.repeat((depth >= 0)[:, None], NX, axis=1)
    write_grid(root / "mask.bin", soil.astype(np.float32))
    start = np.where(soil, 900.0 + 4.0 * np.maximum(depth, 0.0)[:, None], 340.0)
    write_grid(root / "start.vp", start.astype(np.float32))
    y = (TOP + 1) * DH
    xs = np.arange(25.0, 576.0, 25.0)
    xr = np.arange(15.0, 586.0, 5.0)
    assert (len(xs), len(xr)) == (23, 115)
    (root / "src.dat").write_text(f"{len(xs)}\n" + "".join(f"{x} 0.0 {y} 0.0 30.0 1.0 0.0 1\n" for x in xs), encoding="ascii")
    (root / "rec.dat").write_text("".join(f"{x} {y}\n" for x in xr), encoding="ascii")
    r = np.abs(xr[None, :] - xs[:, None])
    t = np.minimum(r / V1, r / V2 + DELAY_MS * 1e-3) + C0_MS * 1e-3
    t = t + np.random.default_rng(SEED).normal(0.0, NOISE_MS * 1e-3, t.shape)
    t = np.where(r <= MAX_OFFSET, t, 0.0)
    for k, row in enumerate(t):
        (root / f"pick{k + 1}.dat").write_text("".join(f"{v:.8f}\n" for v in row), encoding="ascii")


def config(arm: str) -> dict:
    inversion = {"mode": "absolute", "cell_m": 5.0, "smoothing": [[50, 10]], "min_hits": 5, "min_offset_m": 10.0,
                 "max_passes": 10, "sigma_ms": NOISE_MS}
    constant = ARMS[HALVED.get(arm, arm)]
    if constant is not None:
        inversion["constant_c_ms"] = constant
    if arm in HALVED:
        inversion["step_halvings"] = 4
    return {"grid": {"nx": NX, "ny": NY, "dh": DH}, "wave": "PSV-P", "mask": "mask.bin", "sources": "src.dat",
            "receivers": "rec.dat", "picks": {"format": "denise", "prefix": "pick"}, "overwrite": True,
            "offset_classes_m": [10, 25, 50, 100, 200, 300],
            "build": {"out_prefix": f"built{arm}", "overwrite": True, "vp_vs_ratio": 2.0,
                      "air": {"vp": 340, "vs": 170, "rho": 1.25}},
            "model": {"velocity_in": "start.vp", "velocity_out": f"tomo{arm}.vp"},
            "inversion": inversion, "output_dir": f"out{arm}"}


def run_arm(root: Path, arm: str) -> dict:
    cfg = config(arm)
    result = invert(cfg, root, progress=lambda m: None)
    summary = write_invert_outputs(result, cfg, root)
    r = summary["results"][0]
    v = read_grid(root / f"tomo{arm}.vp", NX, NY)[TOP:].astype(float)
    supported = read_grid(root / f"out{arm}" / "supported.bin", NX, NY)[TOP:] > 0
    fast = v >= V_BASE
    base = np.where(fast.any(axis=0), np.argmax(fast, axis=0) * DH, np.nan)
    columns = supported[int(round(H / DH))]
    found = columns & np.isfinite(base)
    cover = supported[:int(round(H / DH))]
    median = float(np.median(base[found])) if found.any() else None
    return {"arm": arm, "constant_c_ms": summary["constant_c_ms"], "constant_c_source": summary["constant_c_source"],
            "total_shift_ms": r["absolute_total_shift_ms"], "near_offset_check": summary["near_offset_check"],
            "columns": int(columns.sum()), "columns_with_base": int(found.sum()), "base_median_m": median,
            "base_error_m": None if median is None else abs(median - H),
            "cover_v_median_m_s": float(np.median(v[:int(round(H / DH))][cover])),
            "cover_v_mean_m_s": float(np.mean(v[:int(round(H / DH))][cover])),
            "rms_start_ms": r["history"][0]["rms_ms"], "rms_end_ms": r["rms_end_ms"],
            "passes": len(r["history"]) - 1, "steps": [h.get("step_factor", 1.0) for h in r["history"][1:]],
            "stop": r["stop"], "n_obs": summary["n_obs"]}


def estimate(root: Path, arm: str) -> dict:
    """K6: the gradient that ``build`` estimates, with and without the fixed constant."""
    return build(config(arm), root)["estimate"]


def main(argv: list[str]) -> int:
    root = Path(argv[0])
    root.mkdir(parents=True, exist_ok=True)
    write_case(root)
    arms = argv[1:] or [*ARMS, *HALVED]
    out = {"delay_ms": DELAY_MS, "arms": {a: run_arm(root, a) for a in arms},
           "estimate": {a: estimate(root, a) for a in arms if a in ARMS}}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
