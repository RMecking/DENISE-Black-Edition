"""What the figures show, as arrays; no drawing here (contract section 5)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.denise_case.geometry import read_receivers, read_sources
from tools.denise_case.model_io import read_grid
from tools.denise_tomo.core import REASONS
from tools.denise_tomo.mask import read_mask, surface_rows
from tools.denise_tomo.report import station_residuals

from .project import UP, Project, Run, read_json

REASON_TEXT = dict(zip(REASONS, ("used", "offset too small", "offset too large", "shot excluded", "receiver excluded",
                                 "no onset in the computed trace", "residual too large")))
# reasons of ``core`` why a run stopped
STOP_TEXT = {"max_passes": "maximum number of iterations reached", "residual grew; pass rejected": "residual grew, last iteration rejected",
             "rms fell by less than 5 %": "residual fell by less than 5 %",
             "rms below the mean pick uncertainty": "residual below the mean pick uncertainty",
             "largest model change below 1 %": "largest model change below 1 %"}


@dataclass
class Grid:
    """Geometry of a project: nodes, terrain, points. ``soil`` and all models are ``[row, column]``."""
    nx: int
    ny: int
    dh: float
    soil: np.ndarray
    x: np.ndarray              # m, per column
    y: np.ndarray              # m, per row, downwards
    top: np.ndarray            # y of the first soil node per column
    sources: np.ndarray        # [n, 2]
    receivers: np.ndarray


def load_grid(project: Project) -> Grid:
    base = project.info["basis"]
    nx, ny, dh = int(base["grid"]["nx"]), int(base["grid"]["ny"]), float(base["grid"]["dh"])
    soil = read_mask(project.folder / base["mask"], nx, ny) if base.get("mask") else np.ones((ny, nx), bool)
    return Grid(nx, ny, dh, soil, (np.arange(nx) + 1) * dh, (np.arange(ny) + 1) * dh, (surface_rows(soil) + 1.0) * dh,
                np.array([[s.x_m, s.y_m] for s in read_sources(project.folder / base["sources"])]),
                np.array([[r.x_m, r.y_m] for r in read_receivers(project.folder / base["receivers"])]))


def start_model(project: Project, grid: Grid, cfg: dict) -> np.ndarray:
    """Start model with NaN in air."""
    path = str(cfg["model"]["velocity_in"])
    v = read_grid(project.folder / path[len(UP):], grid.nx, grid.ny).astype(float)
    return np.where(grid.soil, v, np.nan)


@dataclass
class Picks:
    """One entry per pick, in the order of ``auswahl.csv``; times and residuals in ms."""
    shot: np.ndarray           # 1-based
    receiver: np.ndarray
    offset: np.ndarray
    pick: np.ndarray
    reference: np.ndarray      # travel time or onset in the start model plus constant
    sigma: np.ndarray
    start: np.ndarray          # residual against the start model
    end: np.ndarray            # residual at the end, NaN if not used or not calculated
    reason: np.ndarray         # text, see REASONS
    direction: np.ndarray      # sign of receiver x minus source x

    @property
    def used(self) -> np.ndarray:
        return self.reason == "verwendet"

    def counts(self) -> dict:
        return {k: int((self.reason == k).sum()) for k in REASONS}


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="ascii") as stream:
        return list(csv.DictReader(stream))


def load_picks(grid: Grid, run: Run) -> Picks:
    """Selection of a run; with the residuals at the end if the run is finished."""
    rows = _rows(run.results / "auswahl.csv")

    def column(name):
        return np.array([float(r[name]) if r[name] else np.nan for r in rows])

    shot, receiver = (np.array([int(r[k]) for r in rows], dtype=int) for k in ("shot", "receiver"))
    end = np.full(len(rows), np.nan)
    if run.state == "fertig":
        place = {(s, r): n for n, (s, r) in enumerate(zip(shot.tolist(), receiver.tolist()))}
        for r in _rows(run.results / "residuals.csv"):
            end[place[int(r["shot"]), int(r["receiver"])]] = float(r["residual_end_ms"])
    dx = grid.receivers[receiver - 1, 0] - grid.sources[shot - 1, 0]
    return Picks(shot, receiver, column("offset_m"), column("pick_ms"), column("reference_ms"), column("sigma_ms"),
                 column("residual_start_ms"), end, np.array([r["reason"] for r in rows]), np.sign(dx).astype(int))


@dataclass
class Result:
    run: Run
    start: np.ndarray          # m/s, NaN in air
    end: np.ndarray
    supported: np.ndarray      # bool
    length: np.ndarray         # ray length per node in m in the last calculated pass, NaN in air
    bottom: np.ndarray         # y per column: deepest place with enough rays in the last pass, NaN if none
    picks: Picks
    history: list              # accepted and rejected passes as in report.json
    report: dict               # the block of this smoothing in report.json
    summary: dict              # report.json

    @property
    def last_pass(self) -> str:
        """The pass whose rays ``length`` and ``bottom`` show."""
        return "last iteration" if self.history[-1].get("accepted", True) else "last, rejected iteration"

    @property
    def change(self) -> np.ndarray:
        """End minus start in percent of the start."""
        return 100.0 * (self.end - self.start) / self.start


def load_result(project: Project, grid: Grid, run: Run) -> Result:
    folder = run.checked_results()
    summary = read_json(folder / "report.json")
    end = read_grid(run.folder / run.cfg["model"]["velocity_out"], grid.nx, grid.ny).astype(float)
    length = read_grid(folder / "coverage_length.bin", grid.nx, grid.ny).astype(float)
    depth = np.array([float(r["depth_below_terrain_m"] or "nan") for r in _rows(folder / "penetration_depth.csv")])
    return Result(run, start_model(project, grid, run.cfg), np.where(grid.soil, end, np.nan),
                  read_grid(folder / "supported.bin", grid.nx, grid.ny) > 0, np.where(grid.soil, length, np.nan), grid.top + depth,
                  load_picks(grid, run), summary["results"][0]["history"], summary["results"][0], summary)


def without_rays(grid: Grid, result: Result) -> np.ndarray:
    """Soil that had enough rays in no accepted pass and keeps the start model; hatched in the figures. ``supported`` is
    the union over the accepted passes, so it can reach deeper than the rays of the last pass."""
    return grid.soil & ~result.supported


def reciprocal_pairs(grid: Grid, picks: Picks) -> dict:
    """Times of both directions between two places that have a source and a receiver (at most ``2 dh`` apart)."""
    dist = np.hypot(grid.sources[:, None, 0] - grid.receivers[None, :, 0], grid.sources[:, None, 1] - grid.receivers[None, :, 1])
    near = np.argmin(dist, axis=1)
    partner = {k + 1: int(near[k]) + 1 for k in range(len(near)) if dist[k, near[k]] <= 2.0 * grid.dh + 1e-9}
    place = {(s, r): n for n, (s, r) in enumerate(zip(picks.shot.tolist(), picks.receiver.tolist()))}
    a, b = [], []
    shots = sorted(partner, key=lambda s: grid.sources[s - 1, 0])
    for i, s in enumerate(shots):
        for t in shots[i + 1:]:
            one, two = place.get((s, partner[t])), place.get((t, partner[s]))
            if one is not None and two is not None:
                a.append(one)
                b.append(two)
    a, b = np.array(a, dtype=int), np.array(b, dtype=int)
    return {"first": a, "second": b, "offset": picks.offset[a], "difference_ms": picks.pick[a] - picks.pick[b],
            "both_used": picks.used[a] & picks.used[b]}


def station_medians(picks: Picks, values: np.ndarray, edges) -> dict:
    """Median residual per shot and receiver after the median of each offset class and direction is taken off, as in
    ``report``; only picks that are used."""
    m = picks.used & np.isfinite(values)
    if not m.any():
        return {"shot": [], "receiver": []}
    table = {"offset": picks.offset[m], "direction": picks.direction[m], "src": picks.shot[m], "rec": picks.receiver[m]}
    rows, _ = station_residuals(table, values[m], list(edges))
    return {"shot": [r[1:] for r in rows if r[0] == "Quelle"], "receiver": [r[1:] for r in rows if r[0] != "Quelle"]}


def offset_edges(picks: Picks) -> list[float]:
    """Six offset classes of equal width over all picks."""
    return list(np.linspace(0.0, float(picks.offset.max()) if picks.offset.size else 1.0, 7)[1:-1])


def profile(grid: Grid, values: np.ndarray, x_m: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Depth below the terrain, values, and the position of the nearest column."""
    i = int(np.clip(round(x_m / grid.dh) - 1, 0, grid.nx - 1))
    rows = np.nonzero(grid.soil[:, i])[0]
    return (rows - rows[0]) * grid.dh, values[rows, i], float(grid.x[i])


def common_range(grid: Grid, *models: np.ndarray, part: np.ndarray | None = None) -> tuple[float, float]:
    """One colour scale for several models: 1 to 99 % of their values, in ``part`` if it is not empty."""
    m = grid.soil if part is None or not part.any() else part
    v = np.concatenate([a[m & np.isfinite(a)] for a in models])
    low, high = np.percentile(v, [1, 99])
    return (float(low), float(high)) if high > low else (float(low) - 0.5, float(high) + 0.5)
