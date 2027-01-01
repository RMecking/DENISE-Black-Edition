"""Small parts shared by the window and its dialog."""

from __future__ import annotations

import math

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from . import figures
from .messages import ProjectError

ERRORS = (ProjectError, ValueError, OSError, KeyError, TypeError)
NOTE, FAULT = "color: #666666; font-size: 11px;", "color: #b02a2b;"
WARN = "color: #8a5a00;"


def number_from(text: str) -> float | None:
    """A number with decimal point or comma; ``None`` for an empty field."""
    text = text.strip().replace("−", "-")
    if not text:
        return None
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ProjectError(f"“{text}” is not a number")
    return value


def small(style: str) -> QLabel:
    label = QLabel()
    label.setWordWrap(True)
    label.setStyleSheet(style)
    return label


class Plot(QWidget):
    """One figure with the usual buttons for zooming and saving."""

    def __init__(self):
        super().__init__()
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, 1)

    def draw(self, function, *args, **options) -> None:
        self.figure.clear()
        function(self.figure, *args, **options)
        self.canvas.draw_idle()

    def text(self, text: str) -> None:
        self.draw(figures._empty, text)


def message_of(error: Exception) -> str:
    return f"Entry {error} is missing" if isinstance(error, KeyError) else str(error)
