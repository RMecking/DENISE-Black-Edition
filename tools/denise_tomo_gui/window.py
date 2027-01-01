"""The window (contract sections 1 to 5). All calculations run in ``project``; here is only what is shown and clicked."""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
                               QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
                               QScrollArea, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from . import data, figures, settings
from .dialog import NewProject
from .project import DONE, PREPARED, RUNNING, STATE_TEXT, Project, ProjectError, Run, odd_velocity
from .widgets import ERRORS, FAULT, NOTE, WARN, Plot, message_of, number_from, small

MARK = {DONE: "✓", RUNNING: "▶", PREPARED: "○"}         # every other state: ✗
PICK_FIGURES = ("Travel-time curves", "Forward and reverse direction", "Residual per shot and receiver")
RESULT_FIGURES = ("Start, end, change", "Comparison A and B", "Ray coverage", "Depth profiles", "History", "Residuals before and after",
                  "Residual per shot and receiver", "Forward and reverse direction")
BOTH = ("Comparison A and B",)
# what the project files hold stays in German, so that older projects stay readable
ENTRANCE = {"Austauschordner": "exchange folder", "CSV-Dateien": "two CSV files", "Aufrufdatei": "call file"}


class Field:
    """Input for one setting; what it shows is what stands in the call file."""

    def __init__(self, setting: settings.Setting, changed):
        self.setting = s = setting
        self.value = None
        if s.kind == "choice":
            self.widget = QComboBox()
            for value, text in s.choices:
                self.widget.addItem(text, value)
            self.widget.activated.connect(changed)
        elif s.kind == "pair":
            self.widget = QWidget()
            row = QHBoxLayout(self.widget)
            row.setContentsMargins(0, 0, 0, 0)
            self.edits = [QLineEdit(), QLineEdit()]
            for edit in self.edits:
                edit.editingFinished.connect(changed)
                row.addWidget(edit)
        else:
            self.widget = QLineEdit()
            self.widget.editingFinished.connect(changed)
            if s.optional or s.kind == "numbers":
                self.widget.setPlaceholderText("empty")
        self.widget.setToolTip(s.help)
        self.label = QLabel(s.label + (f" ({s.unit})" if s.unit else ""))
        self.label.setToolTip(s.help)
        self.limits = small(NOTE)                # what the field accepts, beside it
        self.fault = small(FAULT)                # what is wrong with the entry, directly below it
        self.fault.hide()
        self.note = small(NOTE)
        self.note.setText(s.help)

    def show(self, value) -> None:
        s = self.setting
        self.value = value
        if s.kind == "choice":
            self.widget.setCurrentIndex(self.widget.findData(value))
        elif s.kind == "pair":
            for edit, v in zip(self.edits, value[0]):
                edit.setText(settings.number(v))
        elif s.kind == "numbers":
            self.widget.setText(", ".join(str(v) for v in value))
        else:
            self.widget.setText("" if value is None else settings.number(s.factor * value))
        self.limits.setText(("" if value == s.default else "Changed. ") + settings.limits(s))

    def complain(self, text: str) -> None:
        self.fault.setText(text)
        self.fault.setVisible(bool(text))

    def read(self):
        """Value for the call file. An untouched field returns the value that it got, without rounding."""
        s = self.setting
        if s.kind == "choice":
            return self.widget.currentData()
        if s.kind == "pair":
            old = self.value[0] if self.value else [None, None]
            new = [v if v is not None and e.text().strip() == settings.number(v) else number_from(e.text())
                   for e, v in zip(self.edits, old)]
            if None in new:
                raise ProjectError("two values are needed")
            return self.value if new == old else [new]
        text = self.widget.text()
        if s.kind == "numbers":
            parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
            if not all(p.isdigit() for p in parts):
                raise ProjectError("whole numbers separated by commas are needed, for example 7, 12")
            return [int(p) for p in parts]
        shown = "" if self.value is None else settings.number(s.factor * self.value)
        if text.strip() == shown:
            return self.value
        value = number_from(text)
        if value is None:
            if s.optional:
                return None
            raise ProjectError("a value is needed")
        if s.kind == "integer":
            if value != int(value):
                raise ProjectError("a whole number is needed")
            return int(value)
        return value / s.factor

    def enable(self, editable: bool, mode: str) -> None:
        acts = self.setting.mode in (None, mode) or bool(self.fault.text())      # a faulty entry must be open to a change
        edits = self.edits if self.setting.kind == "pair" else [self.widget]
        for edit in edits:
            if isinstance(edit, QLineEdit):      # stays legible when it cannot be changed
                edit.setReadOnly(not editable)
                edit.setEnabled(acts)
                edit.setStyleSheet("" if editable else "background: #f0f0f0;")
            else:
                edit.setEnabled(editable and acts)
        self.label.setEnabled(acts)


class Window(QMainWindow):
    def __init__(self, project: Project | None = None):
        super().__init__()
        self.setWindowTitle("First-break tomography")
        self.resize(1380, 860)
        self.project: Project | None = None
        self.current: Run | None = None
        self.grid = None
        self.filling = False
        self.typed: set[str] = set()             # fields whose entry is not stored, because something is wrong
        self.errors: dict[str, str] = {}
        self.shown = None
        self.fields = {s.key: Field(s, self._edited) for s in settings.SETTINGS}
        menu = self.menuBar().addMenu("Project")
        for text, action in (("New …", self.new_project), ("Open …", self.open_project)):
            menu.addAction(text, action)
        splitter = QSplitter()
        splitter.addWidget(self._runs_side())
        self.tabs = QTabWidget()
        for text, widget in (("Data and start model", self._data_tab()), ("Picks", self._picks_tab()),
                             ("Settings and run", self._settings_tab()), ("Result and comparison", self._result_tab())):
            self.tabs.addTab(widget, text)
        self.tabs.currentChanged.connect(lambda _: self._draw())
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([270, 1110])
        self.setCentralWidget(splitter)
        self.timer = QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._tick)
        self.centralWidget().setEnabled(False)
        self.statusBar().showMessage("Please create or open a project with the menu “Project”.")
        if project is not None:
            self.set_project(project)

    # --- layout ----------------------------------------------------------

    def _runs_side(self) -> QWidget:
        side = QWidget()
        layout = QVBoxLayout(side)
        self.title = QLabel()
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        layout.addWidget(QLabel("Runs"))
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._picked_run)
        layout.addWidget(self.list, 1)
        self.copy_button = QPushButton("Copy run …")
        self.copy_button.setToolTip("Makes a new run with the same settings. The old one stays as it is.")
        self.copy_button.clicked.connect(self.copy_run)
        layout.addWidget(self.copy_button)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.info)
        return side

    def _data_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.checks = QLabel()
        self.checks.setWordWrap(True)
        layout.addWidget(self.checks)
        row = QHBoxLayout()
        row.addWidget(QLabel("Start model of this run"))
        self.models = QComboBox()
        self.models.activated.connect(self._chose_model)
        row.addWidget(self.models, 1)
        self.model_buttons = []
        for text, action in (("Add model file …", self.add_model), ("Assign computed traces …", self.add_traces)):
            button = QPushButton(text)
            button.clicked.connect(action)
            row.addWidget(button)
            self.model_buttons.append(button)
        layout.addLayout(row)
        self.model_note = small(WARN)            # estimated velocities that hint at wrong units
        layout.addWidget(self.model_note)
        box = QGroupBox("Build a new start model: the velocity grows evenly with depth")
        line = QGridLayout(box)
        self.build_edits = []
        for k, (text, hint) in enumerate((("At the surface (m/s)", "Above 0. Empty: estimated from the picks"),
                                          ("Increase (m/s per m)", "0 or more. Empty: estimated from the picks"),
                                          ("At most (m/s)", "Above 0. Empty: no limit"))):
            edit, note = QLineEdit(), small(NOTE)
            note.setText(hint)
            line.addWidget(QLabel(text), 0, 2 * k)
            line.addWidget(edit, 0, 2 * k + 1)
            line.addWidget(note, 1, 2 * k + 1)
            self.build_edits.append(edit)
        self.build_button = QPushButton("Build")
        self.build_button.clicked.connect(self.build_model)
        line.addWidget(self.build_button, 0, 6)
        self.build_fault = small(FAULT)
        self.build_fault.hide()
        line.addWidget(self.build_fault, 2, 0, 1, 7)
        layout.addWidget(box)
        self.start_plot = Plot()
        layout.addWidget(self.start_plot, 1)
        return page

    def _form(self, group: str) -> QScrollArea:
        inner = QWidget()
        layout = QGridLayout(inner)
        row = 0
        for field in self.fields.values():
            if field.setting.group != group:
                continue
            layout.addWidget(field.label, row, 0)
            layout.addWidget(field.widget, row, 1)
            layout.addWidget(field.limits, row, 2)
            layout.addWidget(field.fault, row + 1, 1, 1, 2)
            layout.addWidget(field.note, row + 2, 0, 1, 3)
            row += 3
        layout.setRowStretch(row, 1)
        layout.setColumnStretch(1, 2)
        layout.setColumnStretch(2, 3)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(inner)
        return area

    def _picks_tab(self) -> QWidget:
        page = QSplitter()
        left = QWidget()
        layout = QVBoxLayout(left)
        layout.addWidget(self._form("picks"), 3)
        self.shift_note = small(WARN)            # shots beside the line
        layout.addWidget(self.shift_note)
        self.select_button = QPushButton("Calculate selection")
        self.select_button.setToolTip("Only calculates the travel times in the start model and shows which picks the run uses.")
        self.select_button.clicked.connect(self.calculate_selection)
        self.blocks = [small(FAULT), small(FAULT)]           # why the run cannot start, on both pages with a start button
        layout.addWidget(self.blocks[0])
        layout.addWidget(self.select_button)
        self.reasons = QTableWidget(0, 2)
        self.reasons.setHorizontalHeaderLabels(["What happens to the picks", "Number"])
        self.reasons.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.reasons.verticalHeader().hide()
        self.reasons.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.reasons, 2)
        page.addWidget(left)
        right = QWidget()
        layout = QVBoxLayout(right)
        row = QHBoxLayout()
        self.pick_figure = QComboBox()
        self.pick_figure.addItems(PICK_FIGURES)
        self.shot = QComboBox()
        for box in (self.pick_figure, self.shot):
            box.activated.connect(lambda _: self._draw())
            row.addWidget(box)
        row.addStretch(1)
        layout.addLayout(row)
        self.pick_plot = Plot()
        self.pick_plot.canvas.mpl_connect("button_press_event", self._clicked_pick)
        layout.addWidget(self.pick_plot, 1)
        self.pick_text = QLabel("A click on a pick shows its values.")
        layout.addWidget(self.pick_text)
        page.addWidget(right)
        page.setSizes([470, 640])
        return page

    def _settings_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.method = QLabel()
        self.method.setWordWrap(True)
        layout.addWidget(self.method)
        layout.addWidget(self._form("inversion"), 1)
        self.changed = QLabel()
        self.changed.setWordWrap(True)
        layout.addWidget(self.changed)
        layout.addWidget(self.blocks[1])
        self.kernel_note = small(NOTE)
        layout.addWidget(self.kernel_note)
        row = QHBoxLayout()
        self.start_button, self.abort_button = QPushButton("Start"), QPushButton("Abort")
        self.start_button.clicked.connect(self.start_run)
        self.abort_button.clicked.connect(self.abort)
        self.progress = QLabel()
        for widget in (self.start_button, self.abort_button):
            row.addWidget(widget)
        row.addWidget(self.progress, 1)
        layout.addLayout(row)
        return page

    def _result_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        self.run_a, self.run_b, self.figure_choice = QComboBox(), QComboBox(), QComboBox()
        self.figure_choice.addItems(RESULT_FIGURES)
        self.profile_edit = QLineEdit()
        self.profile_edit.setPlaceholderText("e.g. 100; 250. Empty: middle and quarters")
        self.profile_edit.setToolTip("x in m, several separated by semicolons, at most five")
        self.profile_edit.editingFinished.connect(self._draw)
        for text, widget in (("Run A", self.run_a), ("Run B", self.run_b), ("Figure", self.figure_choice),
                             ("Profiles at x (m)", self.profile_edit)):
            row.addWidget(QLabel(text))
            row.addWidget(widget, 1)
        for box in (self.run_a, self.run_b, self.figure_choice):
            box.activated.connect(lambda _: self._draw())
        self.export_button = QPushButton("Export start model …")
        self.export_button.setToolTip("Writes the end model of run A and the coverage mask into a folder.")
        self.export_button.clicked.connect(self.export)
        row.addWidget(self.export_button)
        layout.addLayout(row)
        self.result_text = QLabel()
        self.result_text.setWordWrap(True)
        layout.addWidget(self.result_text)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Different settings", "Run A", "Run B"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table)
        self.result_plot = Plot()
        layout.addWidget(self.result_plot, 1)
        note = QLabel(figures.NO_LAYER + " A small residual does not prove a correct model.")
        layout.addWidget(note)
        return page

    # --- project ---------------------------------------------------------

    def _try(self, action, *args, title: str = "Not possible"):
        """Result of ``action``, or ``None`` after a message."""
        try:
            return action(*args)
        except ERRORS as error:
            QMessageBox.warning(self, title, message_of(error))
            return None

    def _may_leave(self) -> bool:
        """Store what was typed last; ask if a calculation would be aborted."""
        if self.project is None:
            return True
        self._edited()
        if self.project.job is None:
            return True
        return QMessageBox.question(self, "Calculation running", "A run is still being calculated. Abort it and close the "
                                    "project?") == QMessageBox.StandardButton.Yes

    def new_project(self) -> None:
        if not self._may_leave():
            return
        dialog = NewProject(self)
        if dialog.exec() and dialog.project is not None:
            self.set_project(dialog.project)

    def open_project(self) -> None:
        if not self._may_leave():
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose project folder")
        if folder:
            project = self._try(Project, folder)
            if project is not None:
                self.set_project(project)

    def set_project(self, project: Project) -> None:
        if self.project is not None:
            self.timer.stop()
            self._try(self.project.close)
        self.project, self.current, self.shown, self.typed = project, None, None, set()
        self.progress.setText("")
        self.run_a.clear()
        self.run_b.clear()
        self.grid = data.load_grid(project)
        self.centralWidget().setEnabled(True)
        self.title.setText(f"<b>{project.folder.name}</b>")
        n_shots, n_receivers = project.counts()
        self.shot.clear()
        self.shot.addItem("all shots", None)
        for k in range(1, n_shots + 1):
            self.shot.addItem(self._station("quellen", k, "Shot"), k)
        base = project.info["basis"]
        early = project.info.get("vor_zeitnull", 0)
        kind = project.info["eingang"]
        checked = {"Austauschordner": "checksums, units, stations on the grid, station pairs, terrain mask",
                   "CSV-Dateien": "one trace per pick, positions of the stations, station pairs, straight line, terrain mask. Not checked: "
                   "units (taken as m and ms), origin of the files, wave type, picked phase and time zero as you stated them"}.get(
            kind, "entries of the call file, stations on the grid, terrain mask, picks readable. "
                  "Not checked: units and origin of the picks")
        self.checks.setText(f"<b>Checked when the project was made ({ENTRANCE.get(kind, kind)}):</b> "
                            f"{checked}. Wave {base['wave']}, {n_shots} shots, {n_receivers} receivers, grid {base['grid']['nx']} × "
                            f"{base['grid']['ny']} nodes of {base['grid']['dh']:g} m."
                            + (f" {early} picks lie before time zero and are left out." if early else "")
                            + "".join(" " + note for note in project.info.get("hinweise", [])[1:]))
        self.reload()
        self.statusBar().showMessage("")

    def _station(self, kind: str, number: int, label: str) -> str:
        names = (self.project.info.get("stationen") or {}).get(kind, {})
        station = names.get(str(number))
        return f"{label} {number}" + (f" (station {station})" if station is not None else "")

    def reload(self, number: int | None = None) -> None:
        """Read the runs again and show one of them."""
        runs = self.project.runs()
        if not runs:
            cfg = self.project.default_call()
            if not self.project.model_of(cfg)["spuren"]:
                settings.put(cfg, "inversion.mode", "absolute")
            runs = [self.project.new_run("default", cfg)]
        number = number or (self.current.number if self.current else runs[-1].number)
        self.list.blockSignals(True)
        self.list.clear()
        for run in runs:
            item = QListWidgetItem(f"{MARK.get(run.state, '✗')} {run.number:03d} {run.name} – {STATE_TEXT[run.state]}")
            item.setData(Qt.ItemDataRole.UserRole, run.number)
            if run.state not in MARK:
                item.setForeground(QColor("#b02a2b"))
            self.list.addItem(item)
            if run.number == number:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)
        for box, chosen in ((self.run_a, self.run_a.currentData()), (self.run_b, self.run_b.currentData())):
            box.clear()
            if box is self.run_b:
                box.addItem("–", None)
            for run in runs:
                if run.state == DONE:
                    box.addItem(f"{run.number:03d} {run.name}", run.number)
            box.setCurrentIndex(max(box.findData(chosen), 0) if chosen is not None or box is self.run_b else box.count() - 1)
        self.current = next(r for r in runs if r.number == number)
        self._show_run()

    def _picked_run(self, item, _previous) -> None:
        if item is not None and self.project is not None:
            self.current = self.project.run(item.data(Qt.ItemDataRole.UserRole))
            if self.current.state == DONE:
                self.run_a.setCurrentIndex(self.run_a.findData(self.current.number))
            self._show_run()

    def _show_run(self) -> None:
        run = self.current
        if self.typed and self.shown != run.number:
            self.statusBar().showMessage("Not stored, because something was wrong: "
                                         + ", ".join(settings.LABELS[k] for k in self.fields if k in self.typed), 15000)
        if self.shown != run.number or run.state != PREPARED:
            self.typed = set()
        self.shown = run.number
        self.filling = True
        for key, field in self.fields.items():
            if key not in self.typed:
                field.show(settings.get(run.cfg, key))
        self.filling = False
        self.errors = self._read()[1] if run.state == PREPARED else {}
        for key, field in self.fields.items():
            text = self.errors.get(key, "")
            field.complain(text and f"{text[0].upper()}{text[1:]}." + (" Not stored." if key in self.typed else ""))
        text = self._shift_text(run.cfg)
        self.shift_note.setText(text)
        self.shift_note.setVisible(bool(text))
        self.method.setText("<b>Method:</b> " + settings.method(run.cfg) + "<br>" + settings.STOP_RULES)
        self.models.clear()
        for m in self.project.info["startmodelle"]:
            self.models.addItem(f"{m['nummer']:02d} {m['name']} ({origin_text(m['herkunft'])}"
                                f"{', with computed traces' if m['spuren'] else ''})", m["nummer"])
        model = self.project.model_of(run.cfg)
        self.models.setCurrentIndex(self.models.findData(model["nummer"]) if model else -1)
        text = odd_velocity(run.cfg["wave"], model["herkunft"]) if model else ""
        self.model_note.setText(text)
        self.model_note.setVisible(bool(text))
        text = settings.kernel(run.cfg) if run.state == PREPARED else ""
        self.kernel_note.setText(text)
        self.kernel_note.setVisible(bool(text))
        lines = [f"<b>{run.folder.name}</b>: {STATE_TEXT[run.state]}"]
        if run.info.get("ausgangslauf"):
            lines.append(f"copied from {run.info['ausgangslauf']}")
        if run.info.get("meldung"):
            lines.append(run.info["meldung"])
        if self.project.unreadable:
            lines.append(f"Cannot be read and so not in the list: {', '.join(self.project.unreadable)}")
        if run.state != PREPARED:
            lines.append("The settings are fixed now. Copy the run to change them.")
        self.info.setText("<br>".join(lines))
        parent = next((r for r in self.project.runs() if r.folder.name == run.info.get("ausgangslauf")), None)
        if parent is not None:
            rows = self.project.setting_differences(parent, run)
            self.changed.setText(f"Changed from {parent.folder.name}: "
                                 + ("; ".join(f"{n}: {a} → {b}" for n, a, b in rows) or "nothing"))
        else:
            self.changed.setText("")
        self._enable()
        self._draw()

    def _shift_text(self, cfg: dict) -> str:
        """What shots beside the line do to the time shift of this run."""
        count = self.project.info.get("neben_der_linie", 0)
        if not count or settings.get(cfg, "inversion.mode") != "absolute":
            return ""
        if settings.get(cfg, "inversion.constant_c_ms") is None:
            return ("Shots stand beside the line. “Fixed time shift” is empty: the longer way of the near waves is then taken for a time "
                    "shift, and the velocities become too high, even if the residual is small. Enter 0 if the time zero is right.")
        return (f"Shots stand beside the line ({count} picks with an offset more than 1 % too small). Velocities near the surface can be "
                "wrong. A larger “Offset from” leaves the near picks out.")

    def _enable(self) -> None:
        busy = self.project.job is not None
        prepared = self.current.state == PREPARED
        mode = settings.get(self.current.cfg, "inversion.mode")
        for field in self.fields.values():
            field.enable(prepared and not busy, mode)
        for widget in (self.models, *self.model_buttons, self.build_button, *self.build_edits):
            widget.setEnabled(prepared and not busy)
        blocks = []
        if prepared and not busy:
            blocks = ["Please correct first: " + ", ".join(settings.LABELS.get(k, k) for k in self.errors)] if self.errors \
                else self.current.problems()
        for label in self.blocks:
            label.setText("\n".join(blocks))
            label.setVisible(bool(blocks))
        for button in (self.select_button, self.start_button):
            button.setEnabled(prepared and not busy and not blocks)
        self.abort_button.setEnabled(busy)
        self.export_button.setEnabled(self.run_a.currentData() is not None)

    # --- settings --------------------------------------------------------

    def _read(self) -> tuple[dict, dict[str, str], set[str]]:
        """Settings of the run with what the fields hold, what is wrong with them, and the fields that cannot be read."""
        cfg, errors = copy.deepcopy(self.current.cfg), {}
        for key, field in self.fields.items():
            try:
                settings.put(cfg, key, field.read())
            except ProjectError as error:
                errors[key] = str(error)
        unreadable = set(errors)
        for key, text in settings.faults(cfg, *self.project.counts()):
            errors.setdefault(key, text)
        return cfg, errors, unreadable

    def _edited(self, *_) -> None:
        """Store the fields in the call file of the prepared run. A wrong entry stays in its field with the reason below it
        and is not stored; neither is an entry that does not fit together with it."""
        if self.filling or self.project is None or self.current is None:
            return
        if self.current.state != PREPARED or self.project.job is not None:
            return
        stored, counts = self.current.cfg, self.project.counts()
        cfg, errors, unreadable = self._read()
        good = copy.deepcopy(cfg)
        for key in errors:
            settings.put(good, key, settings.get(stored, key))
        known = {key for key, _ in settings.faults(stored, *counts)}         # a faulty file is put right field by field
        if good != stored and {key for key, _ in settings.faults(good, *counts)} <= known:
            self._try(self.current.update, good)
        self.typed = unreadable | {k for k in self.fields if settings.get(cfg, k) != settings.get(self.current.cfg, k)}
        self._show_run()

    def _chose_model(self, *_) -> None:
        self._try(self.current.update, self.project.choose_model(self.current.cfg, self.models.currentData()))
        self._show_run()

    def add_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose model file (same grid size as the project)")
        if path:
            name, ok = QInputDialog.getText(self, "Model file", "Name of the start model", text=Path(path).stem)
            if ok:
                self._use_model(self._try(self.project.add_model, path, name))

    def _use_model(self, model: dict | None, number: int | None = None) -> None:
        """Give the start model to run ``number``, which need not be the one on show any more."""
        if model is not None:
            run = self.current if number in (None, self.current.number) else self.project.run(number)
            self._try(run.update, self.project.choose_model(run.cfg, model["nummer"]))
        self._show_run()

    def add_traces(self) -> None:
        model = self.project.model_of(self.current.cfg)
        path, _ = QFileDialog.getOpenFileName(self, "Choose the computed traces of shot 1")
        if not path:
            return
        if not path.endswith("1"):
            QMessageBox.warning(self, "Computed traces", "Please choose the file of shot 1. Its name ends with 1.")
            return
        answer = QMessageBox.question(self, "Computed traces", f"Were these traces calculated with denise in start model "
                                      f"{model['nummer']:02d} {model['name']}? The program cannot check it.")
        if answer == QMessageBox.StandardButton.Yes:
            self._use_model(self._try(self.project.add_traces, model["nummer"], path[:-1] + "{shot}"))

    def build_model(self) -> None:
        values, faults = [], []
        for edit, label in zip(self.build_edits, ("At the surface", "Increase", "At most")):
            try:
                values.append(number_from(edit.text()))
            except ProjectError as error:
                faults.append(f"{label}: {error}")
        self.build_for = self.current.number
        started = False
        if not faults:
            try:
                self.project.build_model(*values, self.current.cfg)
                started = True
            except ERRORS as error:
                faults.append(message_of(error))
        self.build_fault.setText("\n".join(faults))
        self.build_fault.setVisible(bool(faults))
        if started:
            self._started("The start model is being built …")

    # --- calculation -----------------------------------------------------

    def copy_run(self) -> None:
        name, ok = QInputDialog.getText(self, "Copy run", "Name of the new run", text=self.current.name)
        if ok:
            run = self._try(self.project.copy_run, self.current, name)
            if run is not None:
                self.reload(run.number)
                self.tabs.setCurrentIndex(2)

    def _begin(self, only_selection: bool) -> None:
        try:
            self.project.start(self.current, only_selection=only_selection)
        except ERRORS as error:
            QMessageBox.warning(self, "Not started", message_of(error))
            self.reload()
            return
        if self.project.job is None:
            self._draw()                         # the selection was up to date
            return
        self.reload()
        self._started("The selection is being calculated …" if only_selection else "The run is being calculated …")

    def calculate_selection(self) -> None:
        self._begin(True)

    def start_run(self) -> None:
        self._begin(False)

    def _started(self, text: str) -> None:
        self.progress.setText(text)
        self.statusBar().showMessage(text)
        self._enable()
        self.timer.start()

    def _tick(self) -> None:
        job = self.project.job
        if job is None:
            self.timer.stop()
            return
        lines = job.message().splitlines()
        if lines:
            self.progress.setText(progress_text(lines[-1]))
            self.statusBar().showMessage(self.progress.text())
        active = self.project.active
        try:
            finished, result = self.project.poll()
        except ERRORS as error:
            finished, result = True, None
            self.timer.stop()
            QMessageBox.warning(self, "The calculation failed", message_of(error))
        if finished:
            self._ended(active, result)
        elif self.project.blocked:
            self._say("The calculation has ended. Waiting: " + self.project.blocked)

    def _say(self, text: str) -> None:
        self.progress.setText(text)
        self.statusBar().showMessage(text)

    def _ended(self, active: Run | None, result) -> None:
        self.timer.stop()
        self._say("")
        if isinstance(result, dict):
            self._use_model(result, self.build_for)
        self.reload()
        if active is not None and active.state not in (PREPARED, DONE):
            QMessageBox.warning(self, "Run not finished", active.info.get("meldung", ""))
        elif active is not None and active.state == DONE and self.current.number == active.number:
            self.run_a.setCurrentIndex(self.run_a.findData(active.number))
            self.tabs.setCurrentIndex(3)
            self._draw()

    def abort(self) -> None:
        job, active = self.project.job, self.project.active
        if job is None:
            return
        self.timer.stop()
        try:
            result = self.project.abort()
        except ERRORS as error:
            result = None
            QMessageBox.warning(self, "Abort", message_of(error))
        if self.project.job is not None:         # the state could not be stored: _tick tries again
            self.timer.start()
        elif job.aborted:
            self._say("Aborted.")
            self.reload()
        else:                                    # it had ended by itself just before the click
            self._ended(active, result)

    def export(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose target folder")
        if folder:
            files = self._try(self.project.export_start_model, self.project.run(self.run_a.currentData()), folder)
            if files:
                QMessageBox.information(self, "Exported", "\n".join(p.name for p in files))

    # --- figures ---------------------------------------------------------

    def _draw(self) -> None:
        if self.project is None or self.current is None:
            return
        try:
            (self._draw_data, self._draw_picks, lambda: None, self._draw_result)[self.tabs.currentIndex()]()
        except ERRORS as error:
            self.statusBar().showMessage(message_of(error))
            (self.start_plot, self.pick_plot, self.pick_plot, self.result_plot)[self.tabs.currentIndex()].text(message_of(error))

    def _draw_data(self) -> None:
        self.start_plot.draw(figures.draw_start, self.grid, data.start_model(self.project, self.grid, self.current.cfg))

    def _draw_picks(self) -> None:
        self.picks = None
        self.pick_text.setText("A click on a pick shows its values.")      # the old values may be of another run
        self.reasons.setRowCount(0)
        if not self.current.selection_is_current():
            self.pick_plot.text("No selection for these settings yet.\nPlease click “Calculate selection”.")
            return
        self.picks = p = data.load_picks(self.grid, self.current)
        rows = figures.reason_rows(p)
        self.reasons.setRowCount(len(rows))
        for k, (text, n) in enumerate(rows):
            self.reasons.setItem(k, 0, QTableWidgetItem(text))
            self.reasons.setItem(k, 1, QTableWidgetItem(str(n)))
        kind = self.pick_figure.currentIndex()
        if kind == 0:
            self.pick_plot.draw(figures.draw_travel_times, self.grid, p, self.shot.currentData())
        elif kind == 1:
            self.pick_plot.draw(figures.draw_reciprocity, self.grid, p)
        else:
            self.pick_plot.draw(figures.draw_stations, p, p.start, "against the start model")

    def _clicked_pick(self, event) -> None:
        p = getattr(self, "picks", None)
        if p is None or event.inaxes is None or self.pick_figure.currentIndex() != 0 or not p.shot.size:
            return
        axes = self.pick_plot.figure.axes
        y = p.pick if event.inaxes is axes[0] else p.start
        points = event.inaxes.transData.transform(list(zip(self.grid.receivers[p.receiver - 1, 0], y)))
        distance = ((points - (event.x, event.y)) ** 2).sum(axis=1) ** 0.5
        if self.shot.currentData() is not None:
            distance[p.shot != self.shot.currentData()] = math.inf
        distance[distance != distance] = math.inf      # no residual: no onset in the computed trace
        n = int(distance.argmin())
        if distance[n] <= 10:
            shot, receiver = self._station("quellen", p.shot[n], "Shot"), self._station("empfaenger", p.receiver[n], "Receiver")
            self.pick_text.setText(f"{shot}, {receiver}: offset {p.offset[n]:.1f} m, pick {p.pick[n]:.2f} ms, residual "
                                   f"{p.start[n]:+.2f} ms, {data.REASON_TEXT[p.reason[n]]}")

    def _result(self, box: QComboBox):
        number = box.currentData()
        return None if number is None else data.load_result(self.project, self.grid, self.project.run(number))

    def _draw_result(self) -> None:
        a, b = self._result(self.run_a), self._result(self.run_b)
        self.table.setRowCount(0)
        self.result_text.setText("")
        if a is None:
            self.result_plot.text("No finished run yet.")
            return
        rows = self.project.compare(a.run, b.run) if b is not None else []
        self.table.setVisible(b is not None)
        self.table.setRowCount(len(rows))
        self.table.setFixedHeight(min(150, 30 * (len(rows) + 1) + 6))
        for k, row in enumerate(rows):
            for c, text in enumerate(row):
                self.table.setItem(k, c, QTableWidgetItem(text))
        self.result_text.setText("<br>".join(f"<b>{name} {r.run.folder.name}:</b> {describe(r)}" for name, r in (("A", a), ("B", b)) if r)
                                 + ("<br>No differences in the settings." if b is not None and not rows else ""))
        kind = self.figure_choice.currentText()
        if kind in BOTH and b is None:
            self.result_plot.text("Please choose run B as well.")
        elif kind == RESULT_FIGURES[0]:
            self.result_plot.draw(figures.draw_models, self.grid, a)
        elif kind == RESULT_FIGURES[1]:
            self.result_plot.draw(figures.draw_comparison, self.grid, a, b)
        elif kind == RESULT_FIGURES[2]:
            self.result_plot.draw(figures.draw_coverage, self.grid, a)
        elif kind == RESULT_FIGURES[3]:
            self.result_plot.draw(figures.draw_profiles, self.grid, a, b, self._positions())
        elif kind == RESULT_FIGURES[4]:
            self.result_plot.draw(figures.draw_history, a, b)
        elif kind == RESULT_FIGURES[5]:
            self.result_plot.draw(figures.draw_residuals, a)
        elif kind == RESULT_FIGURES[6]:
            self.result_plot.draw(figures.draw_stations, a.picks, a.picks.end, "at the end")
        else:
            self.result_plot.draw(figures.draw_reciprocity, self.grid, a.picks)

    def _positions(self) -> list[float]:
        parts = [number_from(p) for p in self.profile_edit.text().split(";") if p.strip()]
        first, last = self.grid.x[0], self.grid.x[-1]
        outside = [p for p in parts if not first <= p <= last]
        if outside:
            raise ProjectError(f"Profiles at x: {outside[0]:g} m is not inside the grid ({first:g} to {last:g} m)")
        return parts[:5] or [first + q * (last - first) for q in (0.25, 0.5, 0.75)]

    def closeEvent(self, event) -> None:
        if self.project is not None:
            if not self._may_leave():
                event.ignore()
                return
            self.timer.stop()
            self._try(self.project.close, title="The state of the run could not be stored")
            self.project = None
        event.accept()


def origin_text(origin: dict) -> str:
    if origin["art"] != "gebaut":
        return "file" if origin["art"] == "Datei" else origin["art"]
    return "built, values estimated from the picks" if origin["geschaetzt"] else "built"


def progress_text(line: str) -> str:
    """Messages of the core; they are in English already, only its word for an iteration differs."""
    return re.sub(r"\bpass\b", "iteration", line) + " …"


def describe(r: data.Result) -> str:
    return (f"{r.summary['n_obs']} picks, residual {r.history[0]['rms_ms']:.2f} → {r.report['rms_end_ms']:.2f} ms (rms), "
            f"{sum(h.get('accepted', True) for h in r.history[1:])} iterations. Stopped: "
            f"{data.STOP_TEXT.get(r.report['stop'], r.report['stop'])}. "
            f"Enough rays in at least one accepted iteration: {100 * r.report['supported_fraction_of_soil']:.0f} % of the soil.")
