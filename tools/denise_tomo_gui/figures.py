"""Drawing of the figures with matplotlib on a given ``Figure`` (contract section 5)."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from .data import (REASON_TEXT, Grid, Picks, Result, common_range, offset_edges, profile, reciprocal_pairs, station_medians,
                   without_rays)

INK, MUTED, LINE = "#191919", "#666666", "#e2e2e2"
A, B, START = "#257de0", "#f47230", "#8a8a8a"
AIR = "#ffffff"
SPEED = LinearSegmentedColormap.from_list("speed", ["#e3effe", "#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96",
                                                    "#082850"])
CHANGE = LinearSegmentedColormap.from_list("change", ["#0f4a96", "#338ced", "#9dc8f7", "#efefef", "#f4aaa9", "#eb6263", "#8f1f20"])
NO_LAYER = "Ray depth and ray count do not show a layer boundary."
NO_RAYS = "hatched: not enough rays in any accepted iteration, start model unchanged"


def _axes(ax, title: str, x: str = "", y: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(x, fontsize=9, color=MUTED)
    ax.set_ylabel(y, fontsize=9, color=MUTED)
    ax.tick_params(labelsize=8, colors=MUTED, length=3)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(LINE)


def _plot_axes(ax, title: str, x: str, y: str) -> None:
    _axes(ax, title, x, y)
    ax.grid(True, color=LINE, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(ax, **options) -> None:
    ax.legend(fontsize=8, frameon=False, labelcolor=INK, **options)


def _empty(fig: Figure, text: str) -> None:
    ax = fig.add_subplot()
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, fontsize=11, wrap=True)


def stripes(mask: np.ndarray) -> np.ndarray:
    """RGBA image with one value per node: a veil with diagonal stripes on the nodes of ``mask``, nothing elsewhere."""
    ny, nx = mask.shape
    j, i = np.indices(mask.shape)
    dark = (i / nx * min(60.0, nx / 5.0) + j / ny * min(20.0, ny / 5.0)) % 1.0 < 0.25
    out = np.zeros((ny, nx, 4))
    out[mask] = (1.0, 1.0, 1.0, 0.35)
    out[mask & dark] = (0.1, 0.1, 0.1, 0.55)
    return out


def _section(fig: Figure, ax, grid: Grid, values: np.ndarray, title: str, label: str, *, cmap, norm=None, limits=None,
             hatch: np.ndarray | None = None, bottom: np.ndarray | None = None, points: bool = False):
    """Model section with the terrain; columns and rows are drawn at their true place."""
    h = grid.dh / 2
    extent = (grid.x[0] - h, grid.x[-1] + h, grid.y[-1] + h, grid.y[0] - h)
    options = {"norm": norm} if norm is not None else dict(zip(("vmin", "vmax"), limits))
    image = ax.imshow(np.ma.masked_invalid(values), extent=extent, origin="upper", aspect="auto", cmap=cmap,
                      interpolation="nearest", **options)
    ax.set_facecolor(AIR)
    if hatch is not None and hatch.any():
        ax.imshow(stripes(hatch), extent=extent, origin="upper", aspect="auto", interpolation="nearest", gid="ohne_strahlen")
    ax.plot(grid.x, grid.top - h, color=INK, linewidth=1.2, drawstyle="steps-mid")
    if bottom is not None:
        ax.plot(grid.x, bottom, color=INK, linewidth=1.5, linestyle=(0, (5, 3)), drawstyle="steps-mid",
                path_effects=[withStroke(linewidth=3.5, foreground=AIR)], gid="letzter_durchgang")
    if points:
        ax.plot(grid.receivers[:, 0], grid.receivers[:, 1], linestyle="none", marker="v", markersize=4, color=INK, label="receivers")
        ax.plot(grid.sources[:, 0], grid.sources[:, 1], linestyle="none", marker="*", markersize=9, color=B, label="shots")
        _legend(ax, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    _axes(ax, title, "x (m)", "y in the grid (m)")
    bar = fig.colorbar(image, ax=ax, pad=0.01, fraction=0.04, extend="both")
    bar.set_label(label, fontsize=9, color=MUTED)
    bar.ax.tick_params(labelsize=8, colors=MUTED)
    bar.outline.set_visible(False)
    return image


def _last(result: Result) -> str:
    return f"dashed: depth with enough rays in the {result.last_pass}"


def _change_norm(values: np.ndarray) -> TwoSlopeNorm:
    v = np.abs(values[np.isfinite(values)])
    top = float(np.percentile(v, 99)) if v.size else 1.0
    top = top if top > 0 else 1.0
    return TwoSlopeNorm(0.0, -top, top)


def draw_start(fig: Figure, grid: Grid, model: np.ndarray) -> None:
    _section(fig, fig.add_subplot(), grid, model, "Start model with terrain, shots and receivers", "velocity (m/s)",
             cmap=SPEED, limits=common_range(grid, model), points=True)


def draw_layout(fig: Figure, lay) -> None:
    """The grid that ``grid.plan`` proposes, in metres along the line and in true height."""
    ax = fig.add_subplot()
    h = lay.dh / 2
    x = (np.arange(1, lay.nx + 1)) * lay.dh - lay.u_shift
    level = lay.datum - lay.rows * lay.dh
    bottom = lay.datum - lay.ny * lay.dh - h
    ax.fill_between(x, bottom, level + h, step="mid", color=SPEED(0.12), linewidth=0)
    ax.plot(x, level + h, color=INK, linewidth=1.2, drawstyle="steps-mid")
    a, b, c = x[lay.fw - 1] + h, x[-lay.fw] - h, bottom + lay.fw * lay.dh
    ax.plot([a, a, b, b], [level[lay.fw - 1], c, c, level[-lay.fw]], color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)),
            label="absorbing frame")
    for (_, xy), style in zip(lay.points.values(), ({"marker": "*", "markersize": 9, "color": B, "label": "shots", "zorder": 4},
                                                    {"marker": "v", "markersize": 4, "color": INK, "label": "receivers", "zorder": 3})):
        ax.plot(xy[:, 0] - lay.u_shift, lay.datum - xy[:, 1], linestyle="none", **style)
    ax.set_xlim(x[0] - h, x[-1] + h)
    ax.set_ylim(bottom, lay.datum)
    _axes(ax, "Grid from the stations", "distance along the line (m)", "height (m)")
    _legend(ax, loc="lower right", ncol=3, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)


def _pick_groups(picks: Picks):
    residual = picks.reason == "rest_zu_gross"
    used = picks.used
    yield ~used & ~residual, START, "x", "excluded (offset, shot, receiver, no onset)"
    yield residual, B, "D", "residual too large"
    yield used, A, "o", "used"


def draw_travel_times(fig: Figure, grid: Grid, picks: Picks, shot: int | None = None) -> None:
    """Above: travel-time curves of the picks and of the start model; below: the residuals."""
    above, below = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    which = np.ones(len(picks.shot), bool) if shot is None else picks.shot == shot
    x = grid.receivers[picks.receiver - 1, 0]
    for k in np.unique(picks.shot[which]):
        m = np.nonzero(which & (picks.shot == k))[0]
        m = m[np.argsort(x[m])]
        above.plot(x[m], picks.reference[m], color=INK, linewidth=1.0, alpha=0.7,
                   label="start model" if k == picks.shot[which][0] else None)
    for m, color, marker, name in _pick_groups(picks):
        m = m & which
        if m.any():
            above.plot(x[m], picks.pick[m], linestyle="none", marker=marker, markersize=3.5, color=color, label=f"{name}: {m.sum()}")
            below.plot(x[m], picks.start[m], linestyle="none", marker=marker, markersize=3.5, color=color)
    below.axhline(0.0, color=MUTED, linewidth=1.0)
    above.invert_yaxis()
    _plot_axes(above, "Travel-time curves, " + ("all shots" if shot is None else f"shot {shot}"), "", "time (ms)")
    _plot_axes(below, "Pick minus start model", "x of the receiver (m)", "residual (ms)")
    _legend(above, loc="best")


def draw_residuals(fig: Figure, result: Result) -> None:
    p = result.picks
    used = p.used
    axes = fig.subplots(1, 2, sharey=True, sharex=True)
    for ax, values, title, color in ((axes[0], p.start, "Start", START), (axes[1], p.end, "End", A)):
        v = values[used]
        ax.plot(p.offset[used], v, linestyle="none", marker="o", markersize=3.5, color=color)
        ax.axhline(0.0, color=MUTED, linewidth=1.0)
        _plot_axes(ax, f"{title}: rms {np.sqrt(np.mean(v ** 2)):.2f} ms, {used.sum()} picks", "offset (m)", "residual (ms)")


def draw_reciprocity(fig: Figure, grid: Grid, picks: Picks) -> None:
    pairs = reciprocal_pairs(grid, picks)
    if not pairs["first"].size:
        _empty(fig, "No opposite directions: there are no two places that both have a shot and a receiver.")
        return
    ax = fig.add_subplot()
    used = pairs["both_used"]
    for m, color, name in ((~used, START, "at least one pick not used"), (used, A, "both picks used")):
        if m.any():
            ax.plot(pairs["offset"][m], pairs["difference_ms"][m], linestyle="none", marker="o", markersize=4, color=color,
                    label=f"{name}: {m.sum()}")
    ax.axhline(0.0, color=MUTED, linewidth=1.0)
    _plot_axes(ax, "Forward minus reverse direction for the same pair of places", "offset (m)", "difference of the pick times (ms)")
    _legend(ax, loc="best")


def draw_stations(fig: Figure, picks: Picks, values: np.ndarray, which: str) -> None:
    rows = station_medians(picks, values, offset_edges(picks))
    axes = fig.subplots(2, 1)
    for ax, key, name in ((axes[0], "shot", "shot"), (axes[1], "receiver", "receiver")):
        if rows[key]:
            ax.vlines([r[0] for r in rows[key]], 0.0, [r[2] for r in rows[key]], color=A, linewidth=2.0)
            ax.plot([r[0] for r in rows[key]], [r[2] for r in rows[key]], linestyle="none", marker="o", markersize=4, color=A)
        ax.axhline(0.0, color=MUTED, linewidth=1.0)
        _plot_axes(ax, f"Median residual per {name} ({which}), without the part of offset and direction", f"number of the {name}", "ms")


def draw_models(fig: Figure, grid: Grid, result: Result) -> None:
    axes = fig.subplots(3, 1, sharex=True, sharey=True)
    limits = common_range(grid, result.start, result.end, part=result.supported)
    hatch = without_rays(grid, result)
    _section(fig, axes[0], grid, result.start, "Start", "m/s", cmap=SPEED, limits=limits)
    _section(fig, axes[1], grid, result.end, f"End ({NO_RAYS})", "m/s", cmap=SPEED, limits=limits, hatch=hatch,
             bottom=result.bottom)
    _section(fig, axes[2], grid, result.change, f"Change from the start ({_last(result)})", "%", cmap=CHANGE,
             norm=_change_norm(result.change), hatch=hatch, bottom=result.bottom)
    for ax in axes[:2]:
        ax.set_xlabel("")


def draw_coverage(fig: Figure, grid: Grid, result: Result) -> None:
    length = np.where(result.length > 0, result.length, np.nan)
    _section(fig, fig.add_subplot(), grid, length, f"Rays in the {result.last_pass}. {NO_LAYER}\n{NO_RAYS}\n{_last(result)}",
             "ray length per node (m)", cmap=SPEED, hatch=without_rays(grid, result), bottom=result.bottom,
             limits=(0.0, float(np.nanpercentile(length, 99)) if np.isfinite(length).any() else 1.0))


def depth_zero(grid: Grid, x_m: float) -> float:
    return float(grid.top[int(round(x_m / grid.dh)) - 1])


def draw_profiles(fig: Figure, grid: Grid, a: Result, b: Result | None, positions) -> None:
    axes = np.atleast_1d(fig.subplots(1, len(positions), sharey=True))
    for n, (ax, x_m) in enumerate(zip(axes, positions)):
        depth, start, x = profile(grid, a.start, x_m)
        ax.step(start, depth, where="mid", color=START, linewidth=2.0, label="Start" + (" A" if b is not None else ""))
        for result, color, name in ((a, A, "End" + (" A" if b is not None else "")), (b, B, "End B")):
            if result is None:
                continue
            _, v, _ = profile(grid, result.end, x_m)
            _, rays, _ = profile(grid, result.supported.astype(float), x_m)
            ax.step(v, depth, where="mid", color=color, linewidth=1.0, alpha=0.5)
            ax.step(np.where(rays > 0, v, np.nan), depth, where="mid", color=color, linewidth=2.4, label=name)
            last = result.bottom[int(round(x / grid.dh)) - 1] - depth_zero(grid, x)
            if np.isfinite(last):
                ax.axhline(last, color=color, linewidth=1.5, linestyle=(0, (5, 3)))
        _plot_axes(ax, f"x = {x:g} m", "velocity (m/s)", "depth below terrain (m)" if n == 0 else "")
    axes[0].invert_yaxis()
    _legend(axes[0], loc="lower left")
    fig.suptitle("Depth profiles. Thin: not enough rays in any accepted iteration, start model unchanged.\nDashed: depth with "
                 "enough rays in the last calculated iteration.", x=0.01, ha="left", fontsize=10, color=INK)


def draw_history(fig: Figure, a: Result, b: Result | None = None) -> None:
    above, below = fig.subplots(2, 1, sharex=True)
    for result, color, name in ((a, A, "A"), (b, B, "B")):
        if result is None:
            continue
        good = [h for h in result.history if h.get("accepted", True)]
        bad = [h for h in result.history if not h.get("accepted", True)]
        label = f"run {result.run.folder.name}"
        above.plot([h["pass"] for h in good], [h["rms_ms"] for h in good], color=color, linewidth=2.0, marker="o", markersize=5,
                   label=label)
        below.plot([h["pass"] for h in good[1:]], [100 * h["max_change"] for h in good[1:]], color=color, linewidth=2.0, marker="o",
                   markersize=5)
        for ax, key, factor in ((above, "rms_ms", 1.0), (below, "max_change", 100.0)):
            if bad:
                ax.plot([h["pass"] for h in bad], [factor * h[key] for h in bad], linestyle="none", marker="x", markersize=7,
                        color=color, label=f"{label}: rejected")
    _plot_axes(above, "Residual per iteration", "", "rms (ms)")
    _plot_axes(below, "Largest model change per iteration", "iteration (0 = start model)", "%")
    above.set_ylim(bottom=0.0)
    below.set_ylim(bottom=0.0)
    below.xaxis.get_major_locator().set_params(integer=True)
    _legend(above, loc="best")


def draw_comparison(fig: Figure, grid: Grid, a: Result, b: Result) -> None:
    axes = fig.subplots(3, 1, sharex=True, sharey=True)
    limits = common_range(grid, a.end, b.end, part=a.supported | b.supported)
    own = "" if a.last_pass == b.last_pass else f"\n{_last(a)}"
    _section(fig, axes[0], grid, a.end, f"End A: {a.run.folder.name} ({NO_RAYS}){own}", "m/s", cmap=SPEED, limits=limits,
             hatch=without_rays(grid, a), bottom=a.bottom)
    _section(fig, axes[1], grid, b.end, f"End B: {b.run.folder.name} ({_last(b)})", "m/s", cmap=SPEED, limits=limits,
             hatch=without_rays(grid, b), bottom=b.bottom)
    difference = b.end - a.end
    _section(fig, axes[2], grid, difference, "B minus A (hatched: not enough rays in either run)", "m/s", cmap=CHANGE,
             norm=_change_norm(difference), hatch=without_rays(grid, a) & without_rays(grid, b))
    for ax in axes[:2]:
        ax.set_xlabel("")


def reason_rows(picks: Picks) -> list[tuple[str, int]]:
    """Table beside the travel-time curves; the last row is the sum."""
    counts = picks.counts()
    return [(REASON_TEXT[k], n) for k, n in counts.items()] + [("all picks", sum(counts.values()))]
