"""Project folder, start models and runs, without a window (contract section 3)."""

from __future__ import annotations

import copy
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from tools.denise_case.geometry import read_receivers, read_sources
from tools.denise_case.model_io import read_grid, write_grid
from tools.denise_case.seismic import read_su
from tools.denise_tomo.core import REASONS, WAVES, estimate_gradient, load_inputs, pick_reasons, sha256
from tools.denise_tomo.exchange import (PICK_EXPORT_HEADER, RECEIVER, SOURCE, TABLES, ExchangeError, export_rows, match_points,
                                        read_exchange, write_csv)
from tools.denise_tomo.mask import depth_below_terrain, read_mask
from tools.denise_tomo.report import tool_digest

from . import settings
from .grid import SPEC, Wish, beside, beside_note, plan, write, write_spec
from .messages import ProjectError, english
from .tables import read_tables

PREPARED, RUNNING, DONE, ABORTED, INTERRUPTED, FAILED = ("vorbereitet", "laeuft", "fertig", "abgebrochen", "unterbrochen",
                                                         "fehlgeschlagen")
STATE_TEXT = {PREPARED: "prepared", RUNNING: "running", DONE: "finished", ABORTED: "aborted", INTERRUPTED: "interrupted",
              FAILED: "failed"}
ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR, CALL, INFO, LOG = "ergebnis", "aufruf.json", "lauf.json", "meldungen.txt"
SELECTION_FILES = ("auswahl.csv", "auswahl.json")
RESULT_FILES = ("report.json", "report.md", "residuals.csv", "coverage_length.bin", "supported.bin", "penetration_depth.csv")
UP = "../../"                  # from a run folder to the project folder


class Blocked(ProjectError):
    """The state of a run cannot be written at the moment; ``Project.poll`` tries again."""


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, value) -> None:
    """Complete or not at all: a half-written state file would make a run unreadable."""
    part = path.with_name(path.name + ".neu")
    part.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for wait in (0.05, 0.2, 0.5, None):
        try:
            os.replace(part, path)
            return
        except PermissionError:                  # Windows: another program is reading the file
            if wait is None:
                part.unlink(missing_ok=True)
                raise
            time.sleep(wait)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def slug(name: str) -> str:
    text = name.strip().lower()
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        text = text.replace(a, b)
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")[:40] or "run"


def checksums(folder: Path, root: Path) -> dict:
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def reason_text(text: str) -> str:
    """Last message of a failed calculation without the Python part of it."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return re.sub(r"^[\w.]*(Error|Exception): ", "", lines[-1]) if lines else "no message"


def in_english(function, *args):
    try:
        return function(*args)
    except ExchangeError as error:
        raise ProjectError(english(str(error))) from error


class _Lock:
    """Only one program holds a project; the system releases the lock when the program ends."""

    def __init__(self, path: Path):
        self.stream = open(path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(1 << 20)        # beyond the end: the file itself stays readable, e.g. for a copy
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.stream.close()
            raise ProjectError("The project is already open in another window.") from error

    def release(self) -> None:
        self.stream.close()


class Job:
    """Commands of ``tools/denise_tomo`` one after another, each in a process of its own."""

    def __init__(self, steps: list[str], config: Path, log: Path, answer: Path | None = None):
        self.steps, self.config, self.log = list(steps), config, log
        self.answer = answer                     # file for what the command prints at its end
        self.process, self.code, self.aborted = None, None, False
        self._next()

    def _next(self) -> None:
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in (env.get("PYTHONPATH"),) if p])
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        with open(self.log, "ab") as stream, open(self.answer or os.devnull, "wb") as out:
            self.process = subprocess.Popen([sys.executable, "-m", "tools.denise_tomo_gui.worker", str(os.getpid()),
                                             self.steps.pop(0), str(self.config)], cwd=self.config.parent, env=env,
                                            stdin=subprocess.DEVNULL, stdout=out, stderr=stream, **flags)

    def poll(self) -> bool:
        """True once all commands have ended or one has failed; the result is in ``code``."""
        if self.code is not None:
            return True
        code = self.process.poll()
        if code is None:
            return False
        if code == 0 and self.steps and not self.aborted:
            self._next()
            return False
        self.code = code
        return True

    def abort(self) -> None:
        if not self.poll():
            self.aborted = True
            self.steps = []
            self.process.kill()
            self.process.wait(30)
            self.code = -1

    def message(self) -> str:
        return self.log.read_text(encoding="utf-8", errors="replace") if self.log.exists() else ""


class Run:
    def __init__(self, project: "Project", folder: Path):
        self.project, self.folder = project, folder
        self.info, self.cfg = read_json(folder / INFO), read_json(folder / CALL)
        if not isinstance(self.info, dict) or self.info.get("zustand") not in STATE_TEXT or not isinstance(self.info.get("name"), str):
            raise ProjectError(f"{folder.name}/{INFO} is incomplete")
        if not isinstance(self.cfg, dict) or settings.malformed(settings.complete(self.cfg)):
            raise ProjectError(f"{folder.name}/{CALL} has entries that cannot be read")

    @property
    def number(self) -> int:
        return int(self.folder.name[:3])

    @property
    def name(self) -> str:
        return self.info["name"]

    @property
    def state(self) -> str:
        return self.info["zustand"]

    @property
    def results(self) -> Path:
        return self.folder / RESULT_DIR

    def save(self, **changes) -> None:
        info = {**self.info, **changes}
        try:
            write_json(self.folder / INFO, info)
        except OSError as error:
            raise Blocked(f"{self.folder.name}/{INFO} cannot be written, perhaps because another program has the file "
                          f"open ({error.strerror or error}).") from error
        self.info = info                         # only what stands in the file

    def update(self, cfg: dict) -> None:
        """New settings; only as long as the run has not been started."""
        if self.state != PREPARED:
            raise ProjectError(f"Run {self.folder.name} is {STATE_TEXT[self.state]} and is not changed any more. Please "
                               "copy it.")
        if self.project.active is not None and self.project.active.folder == self.folder:
            raise ProjectError("The selection of the picks is being calculated. Please wait or abort.")
        write_json(self.folder / CALL, cfg)
        self.cfg = copy.deepcopy(cfg)

    def problems(self) -> list[str]:
        out = settings.problems(self.cfg, *self.project.counts())
        unknown = settings.unknown_keys(self.cfg)
        if unknown:
            out.append(f"{CALL}: unknown entries: {', '.join(unknown)}")
        model = self.project.model_of(self.cfg)
        if model is None:
            out.append("The start model of the call file does not belong to this project.")
        elif not out:
            low, high = self.project.model_range(model)
            limits = self.cfg["inversion"]["vmin_m_s"], self.cfg["inversion"]["vmax_m_s"]
            if low < limits[0] * (1 - 1e-6) or high > limits[1] * (1 + 1e-6):
                # the core would cut the start model also where there are no rays
                out.append(f"The start model goes from {low:.0f} to {high:.0f} m/s and so beyond “Minimum velocity” or "
                           "“Maximum velocity”. Please widen these limits or choose another start model.")
        if settings.get(self.cfg, "inversion.mode") == "relative":
            traces = model.get("spuren") if model else None
            if not traces:
                out.append("Relative mode: there are no computed traces for this start model. Please give the traces of a denise "
                           "calculation in exactly this model.")
            elif settings.get(self.cfg, "onsets.synthetic") != UP + traces:
                out.append("Relative mode: the given traces do not belong to this start model.")
        return out

    def selection_is_current(self) -> bool:
        return self.info.get("auswahl_aufruf") == sha256(self.folder / CALL) \
            and all((self.results / n).is_file() for n in SELECTION_FILES)

    def checked_results(self) -> Path:
        """Folder of the results of a finished run, after a comparison with the stored checksums."""
        if self.state != DONE:
            raise ProjectError(f"Run {self.folder.name} is {STATE_TEXT[self.state]}. There is no valid result.")
        if checksums(self.results, self.folder) != self.info["ergebnisse"] \
                or sha256(self.folder / CALL) != self.info["aufruf_sha256"]:
            raise ProjectError(f"Run {self.folder.name}: files were changed after the calculation.")
        return self.results


PLAUSIBLE = {"vs": (30.0, 5000.0), "vp": (80.0, 9000.0)}      # m/s at the surface


def odd_velocity(wave: str, origin: dict) -> str:
    """A note if a start model estimated from the picks has a surface velocity that hints at wrong units."""
    if not origin.get("geschaetzt"):
        return ""
    low, high = PLAUSIBLE[WAVES[wave][0]]
    value = origin["oberflaeche_m_s"]
    if low <= value <= high:
        return ""
    shown = settings.number(float(f"{value:.3g}"))
    return (f"The start model estimated from the picks has {shown} m/s at the surface. For this wave {low:g} to {high:g} m/s are "
            "usual. Please check the units: times in ms, coordinates and elevations in m.")


class Project:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        if not (self.folder / "projekt.json").is_file():
            raise ProjectError(f"{self.folder.name} is not a project folder (projekt.json is missing).")
        self.lock = _Lock(self.folder / "projekt.lock")
        self.active: Run | None = None
        self.job: Job | None = None
        self._after = None
        self.blocked = ""                        # why the end of a calculation could not be stored yet
        try:
            self.info = read_json(self.folder / "projekt.json")
            for run in self.runs():
                if run.state == RUNNING:
                    run.save(zustand=INTERRUPTED, beendet=now(), meldung="The run was not completed, for example because the "
                             "window ended before it.")
        except BaseException:
            self.lock.release()
            raise

    def close(self) -> None:
        try:
            self.abort()
        finally:
            self.lock.release()

    # --- creation --------------------------------------------------------

    @staticmethod
    def _new_folder(folder) -> tuple[Path, Path]:
        """Target and the folder in which it is put together: a failed attempt leaves nothing behind."""
        folder = Path(folder).resolve()
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise ProjectError(f"{folder.name} already exists and is not empty.")
        part = folder.with_name(folder.name + ".unfertig")
        if part.exists():
            raise ProjectError(f"{part.name} already exists, probably from an attempt that was stopped. Please look at it and delete it.")
        part.mkdir(parents=True)
        return folder, part

    @classmethod
    def from_exchange(cls, folder, exchange, grid_folder=None, wish: Wish | None = None) -> "Project":
        """Without ``grid_folder`` the grid is built from the stations (contract section 10.2)."""
        exchange = Path(exchange)

        def fetch(part: Path):
            ex = in_english(read_exchange, exchange)
            (part / "eingaben/austausch").mkdir(parents=True)
            for name in ("austausch.json", *TABLES):
                shutil.copyfile(exchange / name, part / "eingaben/austausch" / name)
            return ex

        return cls._from_survey(folder, fetch, "Austauschordner", grid_folder, wish)

    @classmethod
    def from_tables(cls, folder, pick_file, geometry_file, wave: str, phase: str, t0_ms: float, wish: Wish | None = None) -> "Project":
        """Picks and geometry as CSV files (contract section 10.1)."""
        def fetch(part: Path):
            ex = read_tables(pick_file, geometry_file, wave, phase, t0_ms)
            (part / "eingaben/tabellen").mkdir(parents=True)
            shutil.copyfile(pick_file, part / "eingaben/tabellen/picks.csv")
            shutil.copyfile(geometry_file, part / "eingaben/tabellen/geometrie.csv")
            return ex

        return cls._from_survey(folder, fetch, "CSV-Dateien", None, wish)

    @classmethod
    def _from_survey(cls, folder, fetch, entrance: str, grid_folder, wish: Wish | None) -> "Project":
        target, part = cls._new_folder(folder)
        built = grid_folder is None
        try:
            ex = fetch(part)
            wave = ex.info["wellenart"]
            if built:
                layout = plan(ex, wish or Wish())
                grid_folder = part / "gitterbau"
                spec = write(grid_folder, layout)
            else:
                grid_folder = Path(grid_folder)
                spec = cls._read_spec(grid_folder)
            off_line = beside(ex)
            base = cls._copy_grid(part, spec, grid_folder, wave)
            src = np.array([[s.x_m, s.y_m] for s in read_sources(grid_folder / spec["sources"])])
            rec = np.array([[r.x_m, r.y_m] for r in read_receivers(grid_folder / spec["receivers"])])
            dh = float(spec["grid"]["dh"])
            shot, receiver = (in_english(match_points, ex, *kind, spec, dh) for kind in ((SOURCE, src), (RECEIVER, rec)))
            (part / "eingaben/picks").mkdir()
            write_csv(part / "eingaben/picks/picks.csv", PICK_EXPORT_HEADER, export_rows(ex))
            mapping = {"shot": {str(k): v + 1 for k, v in shot.items()}, "receiver": {str(k): v + 1 for k, v in receiver.items()}}
            write_json(part / "eingaben/picks/zuordnung.json", mapping)
            base["picks"] = {"format": "seissorc_csv", "path": "eingaben/picks/picks.csv",
                             "mapping": "eingaben/picks/zuordnung.json", "shot_column": "SRC_STATION",
                             "receiver_column": "REC_STATION"}
            stations = {"quellen": {str(v + 1): k for k, v in shot.items()}, "empfaenger": {str(v + 1): k for k, v in receiver.items()}}
            info = {"format": 1, "angelegt": now(), "eingang": entrance, "basis": base, "vor_zeitnull": ex.n_before_t0,
                    "stationen": stations if ex.info.get("nummeriert", True) else None, "neben_der_linie": off_line}
            if off_line:
                info["hinweise"] = ["", beside_note(off_line, len(ex.picks))]
            name, origin = "Start", {"art": "Datei"}
            if built:
                spec["velocity"] = f"start.{WAVES[wave][0]}"
                name, origin = cls._first_model(part, base, grid_folder / spec["velocity"], spec["air"])
                info["hinweise"] = layout.notes
            if entrance == "CSV-Dateien":
                info["angaben"] = {k: ex.info[k] for k in ("wellenart", "pick_phase", "zeitnullpunkt_ms")}
            model = cls._store_model(part, grid_folder / spec["velocity"], name, 1, origin, base)
            if built:                            # the folder serves as a grid folder for other projects
                spec["velocity"] = "../" + model["datei"].split("/", 1)[1]
                write_spec(part / "eingaben/gitter", spec)
                shutil.rmtree(grid_folder)       # made above in this call
            cls._finish(part, info, [model], spec.get("air"))
        except BaseException:
            shutil.rmtree(part)                  # created above in this call
            raise
        part.rename(target) if not target.exists() else cls._fill(part, target)
        project = cls(target)
        cfg = project.default_call()
        settings.put(cfg, "inversion.mode", "absolute")
        if built:                                # as in the first start model: the time zero is stated
            settings.put(cfg, "inversion.constant_c_ms", 0.0)
        project.new_run("default", cfg)
        return project

    @staticmethod
    def _read_spec(grid_folder: Path) -> dict:
        path = grid_folder / SPEC
        if not path.is_file():
            raise ProjectError("Grid folder: gitter.json is missing")
        spec = settings.read_call(path)
        for key in ("grid", "mask", "sources", "receivers", "u_shift_m", "y_datum_m", "velocity"):
            if key not in spec:
                raise ProjectError(f"gitter.json: entry {key} is missing")
        for key in ("mask", "sources", "receivers", "velocity"):
            if not (grid_folder / spec[key]).is_file():
                raise ProjectError(f"gitter.json: {key}: the file {spec[key]} is missing")
        return spec

    @staticmethod
    def _first_model(part: Path, base: dict, path: Path, air: dict) -> tuple[str, dict]:
        """Velocity that grows with depth, estimated from the picks as ``build`` does it; constant if that fails."""
        cfg = settings.complete(base)
        settings.put(cfg, "inversion.mode", "absolute")
        inp = load_inputs(cfg, part)
        chosen = pick_reasons(cfg, inp) == 0
        try:
            found = estimate_gradient(inp, chosen, 0.0)          # the time zero is stated
            v0, g = found["v0_m_s"], found["g_1_s"]
            failed = not np.isfinite([v0, g]).all()
        except (ValueError, IndexError, np.linalg.LinAlgError):
            failed = True
        if failed:
            known = np.isfinite(inp.picks) & (inp.offset > 0)
            if not known.any():
                raise ProjectError("No pick has an offset above 0. A start model cannot be estimated.")
            v0, g = float(np.median(inp.offset[known] / inp.picks[known])), 0.0
        depth = np.maximum(depth_below_terrain(inp.soil, inp.dh), 0.0)
        write_grid(path, np.where(inp.soil, v0 + g * depth, air[WAVES[base["wave"]][0]]).astype(np.float32))
        origin = {"art": "gebaut", "geschaetzt": True, "oberflaeche_m_s": v0, "zunahme_1_s": g, "obergrenze_m_s": None}
        name = f"{settings.number(round(v0, 2))} constant, no increase with depth found" if failed else \
            f"{settings.number(round(v0, 2))} + {settings.number(round(g, 3))} per m"
        return name, origin

    @classmethod
    def from_call(cls, folder, call_file) -> "Project":
        """Open a call file of ``invert``: one prepared run per smoothing in it."""
        call_file = Path(call_file).resolve()
        cfg, home = settings.read_call(call_file), call_file.parent
        unknown = settings.unknown_keys(cfg)
        if unknown:
            raise ProjectError(f"{call_file.name}: unknown entries: {', '.join(unknown)}. The kernel would pass over them "
                               "without a message. Please correct or delete them.")
        for key in ("grid", "sources", "receivers", "picks", "model.velocity_in"):
            if settings.get(cfg, key) is None:
                raise ProjectError(f"{call_file.name}: entry {key} is missing")
        full = settings.complete(cfg)
        found = [settings.sentence(f) for f in settings.malformed(full)]
        pairs = full["inversion"]["smoothing"]
        if not found:
            count = [len(read(home / cfg[key])) for read, key in ((read_sources, "sources"), (read_receivers, "receivers"))]
            for pair in pairs:
                found += [t for t in settings.problems({**full, "inversion": {**full["inversion"], "smoothing": [pair]}}, *count)
                          if t not in found]
        if found:
            raise ProjectError(f"{call_file.name}: please correct.\n" + "\n".join(found))
        target, part = cls._new_folder(folder)
        try:
            wave = cfg.get("wave", "SH")
            base = cls._copy_grid(part, cfg, home, wave)
            picks = dict(cfg["picks"])
            (part / "eingaben/picks").mkdir(parents=True)
            count = len(read_sources(home / cfg["sources"]))
            stations = len(read_receivers(home / cfg["receivers"]))
            if picks.get("format") == "denise":
                for k in range(1, count + 1):
                    shutil.copyfile(f"{home / picks['prefix']}{k}.dat", part / f"eingaben/picks/pick{k}.dat")
                picks["prefix"] = "eingaben/picks/pick"
            else:
                shutil.copyfile(home / picks["path"], part / "eingaben/picks/picks.csv")
                picks["path"] = "eingaben/picks/picks.csv"
                if picks.get("mapping"):
                    shutil.copyfile(home / picks["mapping"], part / "eingaben/picks/zuordnung.json")
                    picks["mapping"] = "eingaben/picks/zuordnung.json"
            base["picks"] = picks
            if cfg.get("dispersion"):
                base["dispersion"] = dict(cfg["dispersion"])
                if isinstance(cfg["dispersion"].get("q"), str):
                    shutil.copyfile(home / cfg["dispersion"]["q"], part / "eingaben/gitter/dispersion_q.bin")
                    base["dispersion"]["q"] = "eingaben/gitter/dispersion_q.bin"
            model = cls._store_model(part, home / cfg["model"]["velocity_in"], "Start", 1, {"art": "Datei"}, base)
            if settings.get(cfg, "onsets.synthetic"):
                model["spuren"] = cls._store_traces(part, home, cfg["onsets"]["synthetic"], 1, count, stations)
            load_inputs(base, part)              # picks readable, their shots and receivers exist
            cls._finish(part, {"format": 1, "angelegt": now(), "eingang": "Aufrufdatei", "basis": base, "vor_zeitnull": 0,
                               "stationen": None}, [model], settings.get(cfg, "build.air"))
        except BaseException:
            shutil.rmtree(part)                  # created above in this call
            raise
        part.rename(target) if not target.exists() else cls._fill(part, target)
        project = cls(target)
        for pair in pairs:
            call = project.default_call()
            for key in [*settings.BY_KEY, *settings.FIXED]:
                settings.put(call, key, copy.deepcopy(settings.get(full, key)))
            call["inversion"]["smoothing"] = [pair]
            project.new_run(call_file.stem if len(pairs) == 1 else f"{call_file.stem} {pair[0]}/{pair[1]}", call)
        return project

    @staticmethod
    def _fill(part: Path, target: Path) -> None:
        """An empty folder chosen by the user is filled, not replaced."""
        for item in list(part.iterdir()):
            shutil.move(str(item), str(target / item.name))
        part.rmdir()

    @staticmethod
    def _copy_grid(part: Path, spec: dict, home: Path, wave: str) -> dict:
        (part / "eingaben/gitter").mkdir(parents=True)
        base = {"grid": {k: spec["grid"][k] for k in ("nx", "ny", "dh")}, "wave": wave}
        for key, name in (("mask", "maske.bin"), ("sources", "quellen.dat"), ("receivers", "empfaenger.dat")):
            if spec.get(key):
                shutil.copyfile(home / spec[key], part / "eingaben/gitter" / name)
                base[key] = f"eingaben/gitter/{name}"
        base.update({k: spec[k] for k in ("fw", "fdorder") if spec.get(k) is not None})
        load_inputs(base, part, need_picks=False)          # mask rules, points on soil nodes
        return base

    @staticmethod
    def _store_model(root: Path, source: Path, name: str, number: int, origin: dict, base: dict) -> dict:
        nx, ny = int(base["grid"]["nx"]), int(base["grid"]["ny"])
        v = read_grid(source, nx, ny)
        soil = read_mask(root / base["mask"], nx, ny) if base.get("mask") else np.ones((ny, nx), bool)
        if not np.isfinite(v).all() or (v[soil] <= 0).any():
            raise ProjectError(f"{source.name}: the start model must be above 0 everywhere in the soil.")
        main = WAVES[base["wave"]][0]
        folder = root / f"eingaben/startmodelle/{number:02d}_{slug(name)}"
        folder.mkdir(parents=True)
        try:
            shutil.copyfile(source, folder / f"modell.{main}")
        except BaseException:
            shutil.rmtree(folder)                # created above; a rest would block every start
            raise
        return {"nummer": number, "name": name, "datei": f"{folder.relative_to(root).as_posix()}/modell.{main}",
                "herkunft": origin, "spuren": None}

    @staticmethod
    def _store_traces(root: Path, home: Path, pattern: str, number: int, count: int, stations: int) -> str:
        if "{shot}" not in str(pattern):
            raise ProjectError("Computed traces: the file name must hold {shot} at the place of the shot number.")
        sources = [home / str(pattern).format(shot=k) for k in range(1, count + 1)]
        for path in sources:
            if not path.is_file():
                raise ProjectError(f"Computed traces: {path.name} is missing")
            n = len(read_su(path, component="synthetic"))
            if n != stations:
                raise ProjectError(f"Computed traces: {path.name} holds {n} traces, but there are {stations} receivers")
        folder = root / f"eingaben/spuren/{number:02d}"
        folder.mkdir(parents=True)
        try:
            for k, path in enumerate(sources, start=1):
                shutil.copyfile(path, folder / f"spuren.su.shot{k}")
        except BaseException:
            shutil.rmtree(folder)                # created above; a rest would block every start
            raise
        return f"{folder.relative_to(root).as_posix()}/spuren.su.shot{{shot}}"

    @staticmethod
    def _finish(part: Path, info: dict, models: list, air: dict | None) -> None:
        if air is not None and not isinstance(air, dict):
            raise ProjectError("Entry air: a block in braces is expected")
        info.update(startmodelle=models, luft=air)
        (part / "laeufe").mkdir()
        info["pruefsummen"] = checksums(part / "eingaben", part)
        write_json(part / "projekt.json", info)

    # --- inputs ----------------------------------------------------------

    def counts(self) -> tuple[int, int]:
        base = self.info["basis"]
        if not hasattr(self, "_counts"):
            self._counts = (len(read_sources(self.folder / base["sources"])), len(read_receivers(self.folder / base["receivers"])))
        return self._counts

    def verify_inputs(self) -> None:
        found = checksums(self.folder / "eingaben", self.folder)
        known = self.info["pruefsummen"]
        for name in sorted(known.keys() | found.keys()):
            if name not in found:
                raise ProjectError(f"{name} is missing.")
            if name not in known:
                raise ProjectError(f"{name} does not belong to the inputs of the project.")
            if known[name] != found[name]:
                raise ProjectError(f"{name} was changed after the project was made.")

    def _register(self, folder: Path, models: list) -> None:
        """Add the new input ``folder`` and the changed list of start models: both or nothing."""
        try:
            info = {**self.info, "startmodelle": models,
                    "pruefsummen": {**self.info["pruefsummen"], **checksums(folder, self.folder)}}
            write_json(self.folder / "projekt.json", info)
        except BaseException:
            shutil.rmtree(folder)                # created by the caller in the same step
            raise
        self.info = info

    def model_of(self, cfg: dict) -> dict | None:
        path = settings.get(cfg, "model.velocity_in")
        return next((m for m in self.info["startmodelle"] if UP + m["datei"] == path), None)

    def model_range(self, model: dict) -> tuple[float, float]:
        """Lowest and highest velocity in the soil."""
        base = self.info["basis"]
        nx, ny = int(base["grid"]["nx"]), int(base["grid"]["ny"])
        v = read_grid(self.folder / model["datei"], nx, ny)
        if base.get("mask"):
            v = v[read_mask(self.folder / base["mask"], nx, ny)]
        return float(v.min()), float(v.max())

    def choose_model(self, cfg: dict, number: int) -> dict:
        """Copy of ``cfg`` with another start model and with the traces that belong to it."""
        model = self._model(number)
        out = copy.deepcopy(cfg)
        settings.put(out, "model.velocity_in", UP + model["datei"])
        if model["spuren"]:
            settings.put(out, "onsets.synthetic", UP + model["spuren"])
        else:
            out.get("onsets", {}).pop("synthetic", None)
        return out

    def _model(self, number: int) -> dict:
        return next(m for m in self.info["startmodelle"] if m["nummer"] == number)

    def _next_model(self) -> int:
        return max(m["nummer"] for m in self.info["startmodelle"]) + 1

    def add_model(self, path, name: str) -> dict:
        model = self._store_model(self.folder, Path(path), name, self._next_model(), {"art": "Datei"}, self.info["basis"])
        self._register((self.folder / model["datei"]).parent, [*self.info["startmodelle"], model])
        return model

    def add_traces(self, number: int, pattern) -> dict:
        """Computed traces for a start model. That they belong to it is the statement of the user."""
        if self._model(number)["spuren"]:
            raise ProjectError(f"Start model {number} already has computed traces. For other traces please add the same model file "
                               "once more and give it the traces.")
        traces = self._store_traces(self.folder, Path(), str(pattern), number, *self.counts())
        self._register(self.folder / f"eingaben/spuren/{number:02d}",
                       [{**m, "spuren": traces} if m["nummer"] == number else m for m in self.info["startmodelle"]])
        return self._model(number)

    def _air(self) -> float | None:
        """Value of the start model in air; ``None`` without air nodes."""
        base = self.info["basis"]
        if not base.get("mask"):
            return None
        nx, ny = int(base["grid"]["nx"]), int(base["grid"]["ny"])
        air = ~read_mask(self.folder / base["mask"], nx, ny)
        if not air.any():
            return None
        value = (self.info.get("luft") or {}).get(WAVES[base["wave"]][0])
        if value is None:
            value = np.median(read_grid(self.folder / self._model(1)["datei"], nx, ny)[air])
        return float(value)

    def build_model(self, v0: float | None, g: float | None, vmax: float | None, cfg: dict) -> Job:
        """Start model from surface value, gradient and upper limit, with the command ``build``. Empty values of the first
        two are estimated from the picks that ``cfg`` selects."""
        if self.job is not None:
            raise ProjectError("A calculation is already running.")
        for label, value in (("At the surface", v0), ("At most", vmax)):
            if value is not None and not value > 0:
                raise ProjectError(f"{label}: must be above 0")
        if g is not None and g < 0:
            raise ProjectError("Increase with depth: must be at least 0")
        self.verify_inputs()
        number = self._next_model()
        work = self.folder / f"modellbau_{number:02d}"
        if work.exists():
            shutil.rmtree(work)                  # rest of an interrupted build of this project
        work.mkdir()
        base = self._for_call(self.info["basis"], "../")
        main = WAVES[base["wave"]][0]
        call = {**base, "build": {"out_prefix": "modell", "v0_m_s": v0, "g_1_s": g, "vmax_m_s": settings.OPEN if vmax is None else vmax,
                                  "rho": {"value": 1.0}, "air": {"rho": 1.0}},
                "inversion": copy.deepcopy(cfg["inversion"])}
        if v0 is not None and g is not None:
            call.pop("picks")                    # nothing to estimate: no travel times needed
        air = self._air()
        if air is not None:
            call["build"]["air"][main] = air
        write_json(work / CALL, call)

        def done(job: Job) -> dict | None:
            try:
                if job.code != 0:
                    if not job.aborted:
                        raise ProjectError("Start model not built: " + reason_text(job.message()))
                    return None
                used = read_json(work / "antwort.json")
                origin = {"art": "gebaut", "geschaetzt": v0 is None or g is None, "oberflaeche_m_s": used["v0_m_s"],
                          "zunahme_1_s": used["g_1_s"], "obergrenze_m_s": vmax, "aufruf": call}
                name = f"{settings.number(round(used['v0_m_s'], 2))} + {settings.number(round(used['g_1_s'], 3))} per m" \
                    + ("" if vmax is None else f" up to {settings.number(vmax)}")
                model = self._store_model(self.folder, work / f"modell.{main}", name, number, origin, self.info["basis"])
                self._register((self.folder / model["datei"]).parent, [*self.info["startmodelle"], model])
                return model
            finally:
                shutil.rmtree(work)

        self.job, self._after = Job(["build"], work / CALL, work / LOG, work / "antwort.json"), done
        return self.job

    # --- runs ------------------------------------------------------------

    @staticmethod
    def _for_call(base: dict, up: str) -> dict:
        """The common part of the call files with paths relative to a folder below the project folder."""
        out = copy.deepcopy(base)
        for key in ("mask", "sources", "receivers", "picks.path", "picks.prefix", "picks.mapping", "dispersion.q"):
            value = settings.get(out, key)
            if isinstance(value, str):
                settings.put(out, key, up + value)
        return out

    def default_call(self) -> dict:
        cfg = self._for_call(self.info["basis"], UP)
        cfg.update(output_dir=RESULT_DIR, overwrite=False,
                   model={"velocity_in": "", "velocity_out": f"{RESULT_DIR}/modell.{WAVES[cfg['wave']][0]}"})
        return self.choose_model(settings.complete(cfg), 1)

    def runs(self) -> list[Run]:
        """All runs; the names of folders that cannot be read stand in ``unreadable``."""
        out, self.unreadable = [], []
        for p in sorted(p for p in (self.folder / "laeufe").iterdir() if p.is_dir() and re.match(r"\d{3}_", p.name)):
            if self.active is not None and p == self.active.folder:
                out.append(self.active)          # one object per run that is being calculated
                continue
            try:
                out.append(Run(self, p))
            except (OSError, ValueError):
                self.unreadable.append(p.name)
        return out

    def run(self, number: int) -> Run:
        return next(r for r in self.runs() if r.number == number)

    def new_run(self, name: str, cfg: dict, parent: Run | None = None) -> Run:
        numbers = [int(p.name[:3]) for p in (self.folder / "laeufe").iterdir() if re.match(r"\d{3}_", p.name)]
        folder = self.folder / "laeufe" / f"{max(numbers, default=0) + 1:03d}_{slug(name)}"
        try:
            folder.mkdir()
        except FileExistsError as error:
            raise ProjectError(f"{folder.name} already exists. A run never overwrites another one.") from error
        write_json(folder / CALL, cfg)
        write_json(folder / INFO, {"format": 1, "name": name.strip() or "run", "zustand": PREPARED, "angelegt": now(),
                                   "ausgangslauf": parent.folder.name if parent else None})
        return Run(self, folder)

    def copy_run(self, run: Run, name: str) -> Run:
        return self.new_run(name, run.cfg, run)

    def start(self, run: Run, *, only_selection: bool = False) -> None:
        """Start the calculation; ``poll`` carries it on."""
        if self.job is not None:
            raise ProjectError("A calculation is already running.")
        if run.state != PREPARED:
            raise ProjectError(f"Run {run.folder.name} is {STATE_TEXT[run.state]}. A run is calculated only once. Please copy it.")
        if json.dumps(run.cfg) != json.dumps(read_json(run.folder / CALL)):
            raise ProjectError(f"{run.folder.name}/{CALL} was changed outside the window. Please open the project again.")
        found = run.problems()
        if found:
            raise ProjectError("\n".join(found))
        self.verify_inputs()
        others = [p.name for p in run.results.iterdir() if p.name not in SELECTION_FILES] if run.results.exists() else []
        if others:
            raise ProjectError(f"{run.folder.name}/{RESULT_DIR} already holds files ({others[0]}). A run overwrites nothing.")
        steps = [] if run.selection_is_current() else ["select"]
        if steps:
            for name in SELECTION_FILES:         # an outdated selection of this run, which has not been calculated yet
                (run.results / name).unlink(missing_ok=True)
        call = sha256(run.folder / CALL)
        if not only_selection:
            steps.append("invert")
            run.save(zustand=RUNNING, gestartet=now(), aufruf_sha256=call, eingaben=dict(self.info["pruefsummen"]),
                     programm={"tools/denise_tomo sha256": tool_digest(), "python": platform.python_version(),
                               "numpy": np.__version__, "scipy": scipy.__version__, "system": platform.system()})
        if not steps:
            return

        def done(job: Job) -> None:
            self._finish_selection(run, job, call) if only_selection else self._finish_run(run, job, call)

        try:
            self.job, self._after, self.active = Job(steps, run.folder / CALL, run.folder / LOG), done, run
        except OSError as error:
            if not only_selection:
                run.save(zustand=FAILED, beendet=now(), meldung=str(error))
            raise ProjectError(f"The calculation could not be started: {error}") from error

    @staticmethod
    def _finish_selection(run: Run, job: Job, call: str) -> None:
        if job.code == 0:
            run.save(auswahl_aufruf=call)
            return
        for name in SELECTION_FILES:
            (run.results / name).unlink(missing_ok=True)
        if not job.aborted:
            raise ProjectError("Selection not calculated: " + reason_text(job.message()))

    @staticmethod
    def _finish_run(run: Run, job: Job, call: str) -> None:
        if job.aborted:
            run.save(zustand=ABORTED, beendet=now(), meldung="Aborted by the user. There is no result.")
            return
        message = None
        if job.code != 0:
            message = reason_text(job.message())
            summary = run.results / "auswahl.json"
            if summary.is_file() and read_json(summary)["counts"][REASONS[0]] == 0:
                message = "No pick is left. Please see on the page “Picks” which limit excludes them."
        else:
            model = run.folder / run.cfg["model"]["velocity_out"]
            missing = [p.name for p in [model] + [run.results / n for n in RESULT_FILES + SELECTION_FILES] if not p.is_file()]
            if missing:
                message = f"Result file is missing: {missing[0]}"
            elif sha256(run.folder / CALL) != call:
                message = f"{CALL} was changed during the calculation"
            elif read_json(run.results / "report.json")["results"][0]["model"]["sha256"] != sha256(model):
                message = "the model does not fit the report of the calculation"
        if message:
            run.save(zustand=FAILED, beendet=now(), meldung=message)
        else:
            run.save(zustand=DONE, beendet=now(), auswahl_aufruf=call, ergebnisse=checksums(run.results, run.folder))

    def poll(self):
        """Carry on the calculation. ``(False, None)`` while it runs or if there is none, else ``(True, result)``."""
        if self.job is None or not self.job.poll():
            return False, None
        try:
            return True, self._end()
        except Blocked as error:                 # the results are complete; the next call tries again
            self.blocked = str(error)
            return False, None

    def _end(self):
        """Store how the calculation ended. It stays the current one as long as ``lauf.json`` cannot be written."""
        job, run = self.job, self.active
        try:
            try:
                result = self._after(job)
            except OSError as error:
                if run is None or run.state != RUNNING:
                    raise
                run.save(zustand=FAILED, beendet=now(), meldung=f"The result files could not be checked: {error}")
                result = None
        except Blocked:
            raise
        except BaseException:
            self._forget()
            raise
        self._forget()
        return result

    def _forget(self) -> None:
        self.job = self._after = self.active = None
        self.blocked = ""

    def wait(self, timeout: float = 600.0):
        end = time.monotonic() + timeout
        while self.job is not None:
            finished, result = self.poll()
            if finished:
                return result
            if time.monotonic() > end:
                raise TimeoutError("calculation still running")
            time.sleep(0.02)
        return None

    def abort(self):
        """Stop the calculation. One that had just ended by itself is finished in the usual way; returns its result."""
        if self.job is None:
            return None
        self.job.abort()
        return self._end()

    def compare(self, a: Run, b: Run) -> list[tuple[str, str, str]]:
        """Differences of the settings of two finished runs: label, value in ``a``, value in ``b``."""
        a.checked_results(), b.checked_results()
        return self.setting_differences(a, b)

    def setting_differences(self, a: Run, b: Run) -> list[tuple[str, str, str]]:
        def text(run: Run, key: str, value) -> str:
            if key == "model.velocity_in":
                model = self.model_of(run.cfg)
                return f"{model['nummer']:02d} {model['name']}" if model else str(value)
            return settings.show(key, value)
        return [(settings.LABELS.get(k, k), text(a, k, va), text(b, k, vb)) for k, va, vb in settings.differences(a.cfg, b.cfg)]

    def export_start_model(self, run: Run, target) -> list[Path]:
        """Start model for the FWI, its coverage mask and a note on the origin; nothing is overwritten."""
        results, target = run.checked_results(), Path(target).resolve()
        if any(target.is_relative_to(self.folder / n) for n in ("eingaben", "laeufe")):
            raise ProjectError("Please choose a folder outside “eingaben” and “laeufe” of the project. There the files would "
                               "count as a later change.")
        main = WAVES[run.cfg["wave"]][0]
        files = [target / f"start_model.{main}", target / "coverage.bin", target / "start_model.json"]
        taken = [p.name for p in files if p.exists()]
        if taken:
            raise ProjectError(f"{taken[0]} already exists in this folder.")
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run.folder / run.cfg["model"]["velocity_out"], files[0])
        shutil.copyfile(results / "supported.bin", files[1])
        write_json(files[2], {"grid": run.cfg["grid"], "wave": run.cfg["wave"], "run": run.folder.name,
                              "coverage": "1 = enough rays in at least one accepted iteration, 0 = start model unchanged or air",
                              "sha256": {p.name: sha256(p) for p in files[:2]}, "call": run.cfg})
        return files
