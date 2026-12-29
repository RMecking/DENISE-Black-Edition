"""Choice of the data in the inversion over topography: settings of the tests and
an evaluation of the objective that shares no code with the program
(docs/p6_c1_datenweg_01_contract.md, section 5).

Data arrays are [shot, component (vx, vy), receiver, sample]; the traces of the
harness are [shot, receiver, sample, component].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal

from tests.utilities import psv_topo_c1_case as case
from tests.utilities import psv_topo_c1_gradient_case as gc
from tests.utilities.psv_topo_c1_gradient_case import DH, DT, NT

# in the order of select.txt; the last two stand in the deck, the others in the workflow
OFF = dict(TIME_FILT=0, ORDER=0, FC_START=0.0, FC_END=0.0, TIMEWIN=0, GAMMA=0.0, TWLENGTH_MINUS=0.0, TWLENGTH_PLUS=0.0,
           OFFSET_MUTE=0, OFFSETC=0.0, TRKILL=0, QUELLTYPB=1)
WINDOW = dict(TIMEWIN=1, GAMMA=4000.0, TWLENGTH_MINUS=0.004, TWLENGTH_PLUS=0.025)
FAR, NEAR = dict(OFFSET_MUTE=1, OFFSETC=13.2), dict(OFFSET_MUTE=2, OFFSETC=3.6)
MEMBERS = dict(filter=dict(TIME_FILT=1, ORDER=4, FC_START=15.0, FC_END=50.0), window=WINDOW, far=FAR, near=NEAR,
               kill=dict(TRKILL=1), vy=dict(QUELLTYPB=2), vx=dict(QUELLTYPB=3))
MEMBERS["all_y"] = {**MEMBERS["filter"], **WINDOW, **NEAR, **MEMBERS["kill"], **MEMBERS["vy"]}
MEMBERS["all_x"] = {**dict(TIME_FILT=1, ORDER=3, FC_START=0.0, FC_END=50.0), **WINDOW, **FAR, **MEMBERS["kill"], **MEMBERS["vx"]}
KILLED = ((0, 2), (1, 1))                     # (shot, receiver), 0-based


class SelectCase(gc.Case):
    """Valley, receivers on the surface; shot 1 an explosion, shot 2 a vertical force on the surface."""

    def __init__(self):
        super().__init__("V", surface=True)
        self.sources = [(*gc.point("V", 27.0, 2.0), gc.FC, 1, 0.0, 2.0e-3), (*gc.point("V", 43.0, 0.0), gc.FC, 3, 0.0, 1.7)]
        self.killed = np.zeros((2, len(self.receivers)), int)
        self.killed[tuple(zip(*KILLED))] = 1

    def distance(self) -> np.ndarray:
        """Straight distances [shot, receiver]; the source file is read in single precision."""
        return np.array([[np.hypot(x - float(np.float32(s[0])), y - float(np.float32(s[1]))) for x, y in self.receivers]
                         for s in self.sources])

    def picks(self) -> np.ndarray:
        return (0.015 + self.distance() / 520.0).astype("<f4").astype(float)

    def select(self, *shots: int) -> "SelectCase":
        """The case with some of its shots only."""
        out = SelectCase()
        out.sources, out.killed = [self.sources[s] for s in shots], self.killed[list(shots)]
        return out

    def files(self, kill: str = "kill.dat") -> dict[str, str]:
        return {kill: "".join(" ".join(map(str, row)) + "\n" for row in self.killed),
                **{f"picks{s}.dat": "".join(f"{p:.9g}\n" for p in row) for s, row in enumerate(self.picks(), 1)}}


def harness_files(c: SelectCase, settings: dict) -> dict[str, str]:
    return {"select.txt": " ".join(str(v) for v in {**OFF, **settings}.values()) + "\n", **c.files()}


def used_data(root: Path, c: SelectCase, name: str = "separate") -> tuple[np.ndarray, np.ndarray]:
    """Observed data and source signals after the filter, from the harness."""
    raw = np.fromfile(root / f"{name}.f32", "<f4")
    ns, nr = len(c.sources), len(c.receivers)
    return raw[:-ns * NT].reshape(ns, 2, nr, NT), raw[-ns * NT:].reshape(ns, NT)


def weights(c: SelectCase, settings: dict) -> np.ndarray:
    """Square root of e m chi times w, from section 2 of the contract."""
    s = {k: float(np.float32(v)) for k, v in {**OFF, **settings}.items()}
    t = np.arange(1, NT + 1) * float(np.float32(DT))
    out = np.ones((len(c.sources), 2, len(c.receivers), NT))
    if s["TIMEWIN"]:
        p = c.picks()[:, None, :, None]
        outside = np.maximum(np.maximum(p - s["TWLENGTH_MINUS"] - t, t - p - s["TWLENGTH_PLUS"]), 0.0)
        out *= np.exp(-s["GAMMA"] * outside ** 2)
    out[..., 0] = 0.0
    if s["TIME_FILT"]:
        out[..., -1] = 0.0
    d = c.distance()
    if s["OFFSET_MUTE"] == 1:
        out[(d > s["OFFSETC"] - 1e-3 * DH)[:, None].repeat(2, 1)] = 0.0
    if s["OFFSET_MUTE"] == 2:
        out[(d < s["OFFSETC"] + 1e-3 * DH)[:, None].repeat(2, 1)] = 0.0
    if s["TRKILL"]:
        out[(c.killed == 1)[:, None].repeat(2, 1)] = 0.0
    if s["QUELLTYPB"] != 1:
        out[:, 0 if s["QUELLTYPB"] == 2 else 1] = 0.0
    return out


def own_filter(traces: np.ndarray, settings: dict) -> np.ndarray:
    """Butterworth filter from its poles and zeros (bilinear, no prewarping), from rest; last sample unchanged."""
    s = {**OFF, **settings}
    out = np.array(traces, float)
    if s["TIME_FILT"]:
        for kind, corner in (("lowpass", s["FC_END"]), ("highpass", s["FC_START"])):
            if corner > 0.0:
                z, p, k = signal.butter(s["ORDER"], 2.0 * np.pi * corner, kind, analog=True, output="zpk")
                sos = signal.zpk2sos(*signal.bilinear_zpk(z, p, k, 1.0 / float(np.float32(DT))))
                out[..., :-1] = signal.sosfilt(sos, out[..., :-1], axis=-1)
    return out


def residual(w: np.ndarray, synthetic: np.ndarray, data: np.ndarray) -> np.ndarray:
    """w (s - d); data without weight are not looked at."""
    return w * np.where(w != 0.0, synthetic - np.where(w != 0.0, data, 0.0), 0.0)


def objective(w: np.ndarray, synthetic: np.ndarray, data: np.ndarray) -> float:
    return 0.5 * float((residual(w, synthetic, data) ** 2).sum())


def deck(root: Path, c: SelectCase, observed: np.ndarray, stages=({},), model=None, **changes) -> Path:
    """Inversion deck; a stage and ``changes`` may hold the settings above."""
    given = {k: changes.pop(k) for k in ("TRKILL", "QUELLTYPB") if k in changes}
    rows = [{**gc.STAGE, **{k: v for k, v in stage.items() if k not in ("TRKILL", "QUELLTYPB")}} for stage in stages]
    for stage in stages:
        given.update({k: stage[k] for k in ("TRKILL", "QUELLTYPB") if k in stage})
    gc.fwi_deck(root, c, observed, model, rows, **{**dict(TRKILL_FILE="kill.dat", PICKS_FILE="picks"), **given, **changes})
    for name, text in c.files().items():
        (root / name).write_text(text, encoding="ascii")
    return root


def written_traces(root: Path, c: SelectCase) -> np.ndarray:
    return np.array([[case.read_su(root / f"su/{v}.su.shot{s}", NT) for v in ("vx", "vy")]
                     for s in range(1, len(c.sources) + 1)]).astype(float)
