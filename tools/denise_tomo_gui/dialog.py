"""Dialog for a new project (contract sections 3 and 10)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QRadioButton, QScrollArea, QSplitter, QVBoxLayout, QWidget)

from tools.denise_tomo.exchange import read_exchange

from . import figures
from .grid import ORDERS, Wish, plan
from .messages import FieldError, ProjectError
from .project import Project, in_english
from .tables import read_tables
from .widgets import ERRORS, FAULT, NOTE, Plot, message_of, number_from, small

EXCHANGE, TABLES, CALL = "exchange", "tables", "call"
ENTRANCES = (
    (EXCHANGE, "Exchange folder of SeisSorc (picks, stations and origin of the data in one folder)"),
    (TABLES, "Two CSV files: picks and geometry"),
    (CALL, "Call file of the command line"),
)
ALL = (EXCHANGE, TABLES, CALL)
GRID_KEYS = ("dh", "depth", "edge", "fw", "fdorder")
WAVES = (("SH", "SH"), ("P in the P/SV model", "PSV-P"), ("SV in the P/SV model", "PSV-S"))
PHASES = (("first break (begin of the onset)", "einsatzbeginn"), ("maximum", "maximum"), ("minimum", "minimum"),
          ("zero crossing", "nulldurchgang"))
# key, label, kind, entrances, help
ROWS = (
    ("", "Data", "head", ALL, ""),
    ("exchange", "Exchange folder", "folder", (EXCHANGE,),
     "Written by SeisSorc with its tomography export. Holds austausch.json, picks.csv, stationen.csv, spuren.csv and dateien.csv."),
    ("picks", "Picks (CSV)", "file", (TABLES,),
     "Columns FFID, CHANNEL, PICK_TIME_MS, optional UNCERTAINTY_MS. In SeisSorc: “Export picks CSV”."),
    ("geometry", "Geometry (CSV)", "file", (TABLES,),
     "One line per trace with FFID, CHANNEL, SRC_X, SRC_Y, SRC_ELEV, REC_X, REC_Y, REC_ELEV in m; optional SRC_DEPTH, SRC_STATION, "
     "REC_STATION. In SeisSorc: the geometry table “trace_geometry”. Both files are joined by FFID and CHANNEL."),
    ("wave", "Wave type", WAVES, (TABLES,), "The wave whose first arrivals were picked."),
    ("phase", "Picked phase", PHASES, (TABLES,), "Only stored with the project. The tomography takes the times as first breaks."),
    ("t0", "Time zero (ms)", "0", (TABLES,),
     "Pick time of the shot instant, 0 if the records start with the shot. It is subtracted; earlier picks are left out."),
    ("call", "Call file", "file", (CALL,),
     "A JSON file with which python -m tools.denise_tomo was run before. It names the grid, the picks and all settings."),
    ("", "Model grid", "head", (EXCHANGE, TABLES), ""),
    ("dh", "Grid spacing (m)", "", (EXCHANGE, TABLES),
     "Empty: about a fifth of the receiver spacing. Must be smaller than the distance between neighbouring stations."),
    ("depth", "Depth below the lowest station (m)", "", (EXCHANGE, TABLES),
     "Empty: a quarter of the largest offset plus the absorbing frame; that is rather shallow. Enter more if rays run along "
     "the lower edge of the model. At least the frame plus 10 nodes."),
    ("edge", "Edge beyond the outer stations (m)", "", (EXCHANGE, TABLES), "Empty: the absorbing frame, which is also the least value."),
    ("fw", "Absorbing frame, FW (nodes)", "20", (EXCHANGE, TABLES), "1 to 500. Take the value of the later denise run."),
    ("fdorder", "Order of the operator, FDORDER", tuple((str(n), n) for n in ORDERS), (EXCHANGE, TABLES),
     "Take the value of the later denise run. FW and FDORDER decide how much room the grid needs around the stations."),
    ("grid", "Grid folder (optional)", "folder", (EXCHANGE,),
     "Only if a grid is there already: the folder with gitter.json, terrain mask, source and receiver files and a start model. Then the "
     "five entries above are not used."),
    ("target", "New project folder", "folder", ALL,
     "An empty or new folder. All inputs are copied into it, the originals stay as they are."),
)


class NewProject(QDialog):
    """Inputs for a new project, with a picture of the grid."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("New project")
        self.resize(1240, 800)
        left = QWidget()
        column = QVBoxLayout(left)
        column.addWidget(QLabel("Where do the data come from?"))
        self.radios, group = {}, QButtonGroup(self)
        for key, text in ENTRANCES:
            self.radios[key] = radio = QRadioButton(text)
            group.addButton(radio)
            column.addWidget(radio)
        self.radios[EXCHANGE].setChecked(True)
        form, last = QFormLayout(), QFormLayout()
        self.edits, self.faults, self.parts = {}, {}, []
        for row in ROWS:
            self._row(last if row[0] == "target" else form, *row)         # the target stays in sight
        column.addLayout(form)
        column.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(left)
        self.plot, self.notes = Plot(), small("")
        self.show_button = QPushButton("Show grid")
        self.show_button.clicked.connect(self.show_grid)
        right = QWidget()
        side = QVBoxLayout(right)
        side.addWidget(self.show_button)
        side.addWidget(self.plot, 1)
        side.addWidget(self.notes)
        splitter = QSplitter()
        splitter.addWidget(self.scroll)
        splitter.addWidget(right)
        splitter.setSizes([640, 600])
        layout = QVBoxLayout(self)
        layout.addWidget(splitter, 1)
        layout.addLayout(last)
        self.fault = small(FAULT)
        self.fault.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.fault)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Check and create")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Close")
        buttons.accepted.connect(self._create)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.project = None
        for radio in self.radios.values():
            radio.toggled.connect(self._enable)
        self.edits["grid"].textChanged.connect(self._enable)
        self._enable()

    def _row(self, form: QFormLayout, key: str, label: str, kind, entrances, help_text: str) -> None:
        if kind == "head":
            head = QLabel(f"<b>{label}</b>")
            head.setContentsMargins(0, 10, 0, 0)
            form.addRow(head)
            self.parts.append((key, entrances, [head]))
            return
        name, box = QLabel(label), QWidget()
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 0, 0, 6)
        column.setSpacing(2)
        if isinstance(kind, tuple):
            edit = QComboBox()
            if key != "fdorder":
                edit.addItem("please choose", None)
            for text, value in kind:
                edit.addItem(text, value)
            if key == "fdorder":
                edit.setCurrentIndex(edit.findData(Wish.fdorder))
            edit.currentIndexChanged.connect(self._changed)
            place = edit
        else:
            edit = place = QLineEdit()
            edit.textChanged.connect(self._changed)
            if kind in ("folder", "file"):
                button = QPushButton("…")
                button.setFixedWidth(32)
                button.clicked.connect(lambda _=False: self._choose(key, kind))
                place = QWidget()
                row = QHBoxLayout(place)
                row.setContentsMargins(0, 0, 0, 0)
                row.addWidget(edit)
                row.addWidget(button)
            else:
                edit.setText(kind)
                edit.setPlaceholderText("from the stations" if key in GRID_KEYS else "")
        fault, note = small(FAULT), small(NOTE)
        note.setText(help_text)
        for part in (place, fault, note):
            column.addWidget(part)
        form.addRow(name, box)
        self.edits[key], self.faults[key] = edit, fault
        self.parts.append((key, entrances, [name, box]))

    @property
    def entrance(self) -> str:
        return next(k for k, radio in self.radios.items() if radio.isChecked())

    def _text(self, key: str) -> str:
        return self.edits[key].text().strip()

    def _prepared(self) -> bool:
        return self.entrance == EXCHANGE and bool(self._text("grid"))

    def _enable(self, *_) -> None:
        for key, entrances, parts in self.parts:
            for part in parts:
                part.setVisible(self.entrance in entrances)
                if key in GRID_KEYS:
                    part.setEnabled(not self._prepared())
        self.show_button.setEnabled(self.entrance != CALL and not self._prepared())
        self._clear()
        self._changed()

    def _changed(self, *_) -> None:
        """What is drawn no longer fits what is entered."""
        if hasattr(self, "project"):             # not while the dialog is being built
            self.plot.text("The grid is a part of the call file." if self.entrance == CALL else "The grid comes from the grid folder."
                           if self._prepared() else "“Show grid” reads the data and draws terrain, stations and grid.")
            self.notes.setText("")
            for key in ("dh", "depth", "edge"):
                self.edits[key].setPlaceholderText("from the stations")

    def _clear(self) -> None:
        self.fault.setText("")
        for label in self.faults.values():
            label.setText("")
            label.hide()

    def _complain(self, key: str, text: str) -> None:
        self.faults[key].setText(text[:1].upper() + text[1:])
        label = self.faults[key]
        label.setMinimumHeight(label.heightForWidth(max(self.edits[key].width(), 200)))      # two lines are cut off otherwise
        label.show()

    def _choose(self, key: str, kind: str) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose folder") if kind == "folder" else QFileDialog.getOpenFileName(
            self, "Choose file", "", "Call file (*.json)" if key == "call" else "CSV files (*.csv *.txt);;All files (*)")[0]
        if path:
            self.edits[key].setText(path)

    def _number(self, key: str, whole: bool = False):
        """An entry as a number; a fault is shown at the field."""
        try:
            value = number_from(self._text(key))
            if whole and (value is None or value != int(value)):
                raise ProjectError("a whole number is needed")
            if key == "t0" and value is None:
                raise ProjectError("a number is needed, 0 if the records start with the shot")
            return int(value) if whole else value
        except ProjectError as error:
            self._complain(key, str(error))
            return None

    def _check(self, target: bool) -> bool:
        """Entries that are missing or do not exist, all at once."""
        self._clear()
        for key, entrances, _ in self.parts:
            if self.entrance not in entrances or key not in ("exchange", "picks", "geometry", "call", "grid", "target", "wave", "phase"):
                continue
            if key in ("wave", "phase"):
                if self.edits[key].currentData() is None:
                    self._complain(key, "Please choose it.")
            elif key == "target":
                if target and not self._text(key):
                    self._complain(key, "Please choose it.")
            elif not self._text(key):
                if key != "grid":
                    self._complain(key, "Please choose it.")
            elif not (Path(self._text(key)).is_file() if key in ("picks", "geometry", "call") else Path(self._text(key)).is_dir()):
                self._complain(key, "It does not exist.")
        self.t0 = self._number("t0") if self.entrance == TABLES else None
        self.wish = None
        if self.entrance != CALL and not self._prepared():
            self.wish = Wish(*(self._number(k) for k in ("dh", "depth", "edge")), self._number("fw", True),
                             self.edits["fdorder"].currentData())
        wrong = [key for key, label in self.faults.items() if label.text()]
        if wrong:
            self._point_to(wrong[0], "")
        return not wrong

    def _point_to(self, key: str, prefix: str) -> None:
        self.fault.setText(prefix + "Please see the red text at the entry.")
        if key != "target":
            self.scroll.ensureWidgetVisible(self.edits[key])

    def _tables(self) -> tuple:
        return (self._text("picks"), self._text("geometry"), self.edits["wave"].currentData(), self.edits["phase"].currentData(), self.t0)

    def _try(self, action, prefix: str):
        try:
            return action()
        except FieldError as error:
            if error.key in self.faults:
                self._complain(error.key, message_of(error))
                self._point_to(error.key, prefix)
            else:
                self.fault.setText(prefix + message_of(error))
        except ERRORS as error:
            self.fault.setText(prefix + message_of(error))
        return None

    def show_grid(self) -> None:
        if not self._check(target=False):
            return

        def read():
            ex = in_english(read_exchange, self._text("exchange")) if self.entrance == EXCHANGE else read_tables(*self._tables())
            return ex, plan(ex, self.wish)

        found = self._try(read, "No grid. ")
        if found is None:
            return
        ex, lay = found
        self.plot.draw(figures.draw_layout, lay)
        for key, value in (("dh", lay.dh), ("depth", lay.depth), ("edge", lay.edge)):
            self.edits[key].setPlaceholderText(f"{value:g} (from the stations)")
        notes = [f"{len(ex.picks)} picks" + (f", {ex.n_before_t0} more before time zero left out" if ex.n_before_t0 else "")
                 + f"; largest offset {max(p['offset'] for p in ex.picks):.0f} m.", *lay.notes]
        self.notes.setText("\n".join(notes))

    def _create(self) -> None:
        if not self._check(target=True):
            return
        target = self._text("target")
        make = {CALL: lambda: Project.from_call(target, self._text("call")),
                TABLES: lambda: Project.from_tables(target, *self._tables(), self.wish),
                EXCHANGE: lambda: Project.from_exchange(target, self._text("exchange"), self._text("grid") or None, self.wish)}
        self.project = self._try(make[self.entrance], "Not created. ")
        if self.project is not None:
            self.accept()
