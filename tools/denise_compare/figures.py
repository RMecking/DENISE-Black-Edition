"""Small SVG figures with axes and text; colour maps come from the PNG writer of tools/denise_case."""
from __future__ import annotations

import base64
import html
import math
import tempfile
from pathlib import Path

import numpy as np

from tools.denise_case.png import heatmap, write_png

INK, MUTED, GRID = "#191919", "#666666", "#e2e2e2"
COLORS = {"observed": INK, "A": "#257de0", "B": "#f47230", "start": "#8a8a8a", "true": INK}


def text(x: float, y: float, value: str, *, anchor: str = "start", size: int = 12, color: str = MUTED, bold: bool = False) -> str:
    weight = " font-weight='600'" if bold else ""
    return f"<text x='{x:.1f}' y='{y:.1f}' text-anchor='{anchor}' font-size='{size}' fill='{color}'{weight}>{html.escape(value)}</text>"


def number(value: float) -> str:
    text_ = f"{value:.0f}" if 1e4 <= abs(value) < 1e9 else f"{value:.4g}"
    return text_.replace(".", ",").replace("-", "−")


def ticks(low: float, high: float, count: int = 5) -> list[float]:
    span = high - low
    if not span > 0 or not math.isfinite(span):
        return [low]
    raw = span / count
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(factor * power for factor in (1, 2, 2.5, 5, 10) if factor * power >= raw * (1 - 1e-9))
    return [round(index * step, 12) for index in range(math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9) + 1)]


def thin(columns: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Indices that draw the same line: per pixel column the smallest and the largest value, and both ends of the line."""

    edges = np.concatenate([[0], np.flatnonzero(np.diff(columns)) + 1, [columns.size]])
    keep = {0, columns.size - 1}
    for first, last in zip(edges, edges[1:]):
        part = values[first:last]
        keep |= {int(first + np.argmin(part)), int(first + np.argmax(part))}
    return np.array(sorted(keep))


class Axes:
    """One plot area; y grows upwards unless down is set."""

    def __init__(self, box: tuple[float, float, float, float], xlim: tuple[float, float], ylim: tuple[float, float], down: bool = False):
        self.left, self.top, self.width, self.height = box
        self.xlim, self.ylim, self.down = xlim, ylim, down
        self.body: list[str] = []

    def x(self, value: float) -> float:
        return self.left + self.width * (value - self.xlim[0]) / ((self.xlim[1] - self.xlim[0]) or 1.0)

    def y(self, value: float) -> float:
        share = (value - self.ylim[0]) / ((self.ylim[1] - self.ylim[0]) or 1.0)
        return self.top + self.height * (share if self.down else 1.0 - share)

    def frame(self, xlabel: str, ylabel: str, title: str = "", yticks: bool = True, count: int = 5) -> None:
        bottom = self.top + self.height
        for value in ticks(*self.xlim, count):
            self.body.append(f"<line x1='{self.x(value):.1f}' x2='{self.x(value):.1f}' y1='{self.top:.1f}' y2='{bottom:.1f}' stroke='{GRID}'/>")
            self.body.append(text(self.x(value), bottom + 15, number(value), anchor="middle", size=11))
        for value in ticks(*self.ylim, 4) if yticks else []:
            self.body.append(f"<line x1='{self.left:.1f}' x2='{self.left + self.width:.1f}' y1='{self.y(value):.1f}' y2='{self.y(value):.1f}' stroke='{GRID}'/>")
            self.body.append(text(self.left - 6, self.y(value) + 4, number(value), anchor="end", size=11))
        self.body.append(text(self.left + self.width / 2, bottom + 31, xlabel, anchor="middle"))
        if ylabel:
            x, y = self.left - 48, self.top + self.height / 2
            self.body.append(f"<g transform='rotate(-90 {x:.1f} {y:.1f})'>{text(x, y, ylabel, anchor='middle')}</g>")
        if title:
            self.body.append(text(self.left, self.top - 8, title, color=INK, bold=True))

    def line(self, xs: np.ndarray, ys: np.ndarray, color: str, width: float = 1.6, dash: str = "") -> None:
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        if xs.size > 4 * self.width and np.all(np.diff(xs) > 0) and np.isfinite(ys).all():  # finer than the drawing can show
            used = thin(np.floor(self.x(xs)), ys)
            xs, ys = xs[used], ys[used]
        points = " ".join(f"{self.x(float(a)):.1f},{self.y(float(b)):.1f}" for a, b in zip(xs, ys))
        style = f" stroke-dasharray='{dash}'" if dash else ""
        self.body.append(f"<polyline points='{points}' fill='none' stroke='{color}' stroke-width='{width}' stroke-linejoin='round'{style}/>")

    def dot(self, x: float, y: float, color: str, label: str = "", radius: float = 4.0, edge: str = "#ffffff") -> None:
        title = f"<title>{html.escape(label)}</title>" if label else ""
        self.body.append(f"<circle cx='{self.x(x):.1f}' cy='{self.y(y):.1f}' r='{radius}' fill='{color}' stroke='{edge}' stroke-width='1'>{title}</circle>")

    def band(self, low: float, high: float, color: str = "#f1f1f1") -> None:
        low, high = max(low, self.xlim[0]), min(high, self.xlim[1])
        if high > low:
            self.body.insert(0, f"<rect x='{self.x(low):.1f}' y='{self.top:.1f}' width='{self.x(high) - self.x(low):.1f}' height='{self.height:.1f}' fill='{color}'/>")

    def vertical(self, value: float, color: str, dash: str = "") -> None:
        style = f" stroke-dasharray='{dash}'" if dash else ""
        self.body.append(f"<line x1='{self.x(value):.1f}' x2='{self.x(value):.1f}' y1='{self.top:.1f}' y2='{self.top + self.height:.1f}' stroke='{color}'{style}/>")


def legend(x: float, y: float, items: list[tuple[str, str]]) -> str:
    parts = []
    for color, label in items:
        parts.append(f"<line x1='{x:.1f}' x2='{x + 18:.1f}' y1='{y - 4:.1f}' y2='{y - 4:.1f}' stroke='{color}' stroke-width='3'/>")
        parts.append(text(x + 23, y, label, color=INK))
        x += 40 + 7.0 * len(label)
    return "".join(parts)


def svg(width: float, height: float, parts: list[str], label: str) -> str:
    return (
        f"<svg viewBox='0 0 {width:.0f} {height:.0f}' width='{width:.0f}' role='img' aria-label='{html.escape(label, quote=True)}' "
        f"xmlns='http://www.w3.org/2000/svg' font-family='system-ui, sans-serif'>{''.join(parts)}</svg>"
    )


def _data_uri(image: np.ndarray) -> str:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "image.png"
        write_png(path, image)
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def field(
    values: np.ndarray, dh: float, title: str, low: float, high: float, unit: str, *, diverging: bool = False, width: float = 760.0,
) -> tuple[list[str], float]:
    """Map of a model with axes in metres and a colour bar; returns the parts and the used height."""

    ny, nx = values.shape
    plot = width - 190.0
    tall = min(max(plot * ny / nx, 90.0), 320.0)
    axes = Axes((60.0, 26.0, plot, tall), (0.0, nx * dh), (0.0, ny * dh), down=True)
    axes.frame("Ort in m", "Tiefe in m", title)
    image = f"<image x='60' y='26' width='{plot:.1f}' height='{tall:.1f}' preserveAspectRatio='none' style='image-rendering:pixelated' href='{_data_uri(heatmap(values, vmin=low, vmax=high, diverging=diverging))}'/>"
    bar = heatmap(np.linspace(1.0, 0.0, 128)[:, None], vmin=0.0, vmax=1.0, diverging=diverging)
    x = 60.0 + plot + 18.0
    parts = [*axes.body, image, f"<image x='{x:.1f}' y='26' width='14' height='{tall:.1f}' preserveAspectRatio='none' href='{_data_uri(bar)}'/>"]
    for share, value in ((0.0, high), (0.5, (low + high) / 2), (1.0, low)):
        parts.append(text(x + 19, 30 + tall * share, number(value), size=11))
    parts.append(text(x, 18, unit, size=11))
    return parts, tall + 72.0
