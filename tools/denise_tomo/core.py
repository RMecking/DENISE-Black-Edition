"""Inputs, ``build`` and ``invert`` (contract sections 2-5)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import lsqr

from tools.denise_case.geometry import read_receivers, read_sources
from tools.denise_case.model_io import read_grid, write_grid

from . import eikonal
from .mask import check_mask, depth_below_terrain, read_mask, surface_rows, terrain_depth_at
from .picks import read_picks
from .rays import CoarseGrid, sensitivity

WAVES = {"SH": ("vs", ("vs", "rho", "qs")), "PSV-P": ("vp", ("vp", "vs", "rho", "qp", "qs")),
         "PSV-S": ("vs", ("vp", "vs", "rho", "qp", "qs"))}
DEFAULT_CLASSES = (0.55, 10.0, 25.0, 40.0, 80.0)
NEAR_OFFSET_WARNING_MS = 10.0
REASONS = ("verwendet", "offset_zu_klein", "offset_zu_gross", "schuss_ausgeschlossen", "station_ausgeschlossen",
           "kein_einsatz", "rest_zu_gross")      # of ``select``, in the order in which they are given
NO_PICKS = "no picks left: check the offset range, the excluded shots and receivers and max_abs_residual_ms"
SELECTION_KEYS = ("max_offset_m", "exclude_shots", "exclude_receivers")


class ConfigError(ValueError):
    """Raised for an invalid configuration."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Inputs:
    cfg: dict
    base: Path
    nx: int
    ny: int
    dh: float
    wave: str
    soil: np.ndarray
    sources: np.ndarray        # [nshot, 2]
    receivers: np.ndarray      # [nrec, 2]
    picks: np.ndarray          # [nshot, nrec] s
    sigma: np.ndarray          # [nshot, nrec] ms
    offset: np.ndarray         # [nshot, nrec] m
    files: dict = field(default_factory=dict)


def load_config(path) -> tuple[dict, Path]:
    p = Path(path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    return cfg, p.resolve().parent


def constant_ms(value, name: str) -> float | None:
    """A prescribed constant in ms, or ``None`` if it is missing or null, i.e. to be estimated."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{name} must be a finite number in ms or null, not {value!r}")
    return float(value)


def fixed_constant_ms(cfg: dict) -> float | None:
    """``inversion.constant_c_ms`` (contract section 12): the prescribed constant in ms, or ``None``
    if it is missing or null, i.e. to be estimated.  Zero is a prescribed constant."""
    iv = cfg.get("inversion", {})
    value = constant_ms(iv.get("constant_c_ms"), "inversion.constant_c_ms")
    if value is not None and iv.get("mode", "relative") != "absolute":
        raise ConfigError("inversion.constant_c_ms needs inversion.mode = absolute; "
                          "the relative mode always estimates its constant")
    return value


MAX_STEP_HALVINGS = 4
MAX_GAIN_PATIENCE = 5


def _integer_option(cfg: dict, name: str, lo: int, hi: int) -> int:
    """``inversion.<name>``, an integer from ``lo`` to ``hi``; missing or null means ``lo``, the behaviour without it."""
    value = cfg.get("inversion", {}).get(name)
    if value is None:
        return lo
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ConfigError(f"inversion.{name} must be an integer from {lo} to {hi}, not {value!r}")
    return value


def step_halvings(cfg: dict) -> int:
    """``inversion.step_halvings`` (contract section 13): how often a pass that makes the residual grow
    may be repeated with half the step.  Missing, null or 0: never, the pass is rejected at once."""
    return _integer_option(cfg, "step_halvings", 0, MAX_STEP_HALVINGS)


def gain_patience(cfg: dict) -> int:
    """``inversion.gain_patience`` (contract section 14): how many full passes in a row must gain less than
    5 % before the inversion stops for that reason.  Missing, null or 1: the first one stops it."""
    return _integer_option(cfg, "gain_patience", 1, MAX_GAIN_PATIENCE)


def _path(base: Path, value) -> Path:
    q = Path(value)
    return q if q.is_absolute() else base / q


def load_inputs(cfg: dict, base: Path, *, need_picks: bool = True) -> Inputs:
    try:
        grid = cfg["grid"]
        nx, ny, dh = int(grid["nx"]), int(grid["ny"]), float(grid["dh"])
    except (KeyError, TypeError, ValueError) as error:
        raise ConfigError("config needs grid.nx, grid.ny and grid.dh") from error
    wave = cfg.get("wave", "SH")
    if wave not in WAVES:
        raise ConfigError(f"wave must be one of {sorted(WAVES)}")
    files = {}
    if cfg.get("mask"):
        mp = _path(base, cfg["mask"])
        soil = read_mask(mp, nx, ny)
        files["mask"] = {"path": str(cfg["mask"]), "sha256": sha256(mp)}
    else:
        soil = np.ones((ny, nx), bool)
    sp, rp = _path(base, cfg["sources"]), _path(base, cfg["receivers"])
    sources = np.array([[s.x_m, s.y_m] for s in read_sources(sp)])
    receivers = np.array([[r.x_m, r.y_m] for r in read_receivers(rp)])
    files["sources"] = {"path": str(cfg["sources"]), "sha256": sha256(sp)}
    files["receivers"] = {"path": str(cfg["receivers"]), "sha256": sha256(rp)}
    points = [(f"source {k + 1}", x, y) for k, (x, y) in enumerate(sources)]
    points += [(f"receiver {k + 1}", x, y) for k, (x, y) in enumerate(receivers)]
    errors = check_mask(soil, points=points, dh=dh, fw=cfg.get("fw"), fdorder=cfg.get("fdorder"))
    if errors:
        raise ConfigError("soil mask / geometry: " + "; ".join(errors))
    if need_picks:
        picks, sigma = read_picks(cfg["picks"], len(sources), len(receivers), base)
    else:
        picks = np.full((len(sources), len(receivers)), np.nan)
        sigma = picks.copy()
    offset = np.hypot(receivers[None, :, 0] - sources[:, None, 0], receivers[None, :, 1] - sources[:, None, 1])
    return Inputs(cfg, base, nx, ny, dh, wave, soil, sources, receivers, picks, sigma, offset, files)


def classes_table(offset, values, edges) -> list[dict]:
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (offset > a) & (offset <= b) & np.isfinite(values)
        if m.any():
            v = values[m]
            rows.append({"offset_m": [a, b], "n": int(m.sum()), "median_ms": float(np.median(v) * 1e3),
                         "rms_ms": float(np.sqrt(np.mean(v ** 2)) * 1e3)})
        else:
            rows.append({"offset_m": [a, b], "n": 0, "median_ms": None, "rms_ms": None})
    return rows


# ---------------------------------------------------------------------------
# choice of the picks (docs/tomo_bedienung_01_contract.md, section 2)
# ---------------------------------------------------------------------------


def selection_in_use(cfg: dict) -> dict:
    """The keys of ``SELECTION_KEYS`` that are set."""
    iv = cfg.get("inversion", {})
    return {k: iv[k] for k in SELECTION_KEYS if iv.get(k) not in (None, [])}


def _numbers(iv: dict, name: str, count: int) -> list[int]:
    """1-based numbers of the source or receiver file as 0-based indices."""
    value = iv.get(name)
    if value is None:
        return []
    if not isinstance(value, list) or any(isinstance(k, bool) or not isinstance(k, int) for k in value):
        raise ConfigError(f"inversion.{name} must be a list of integers, not {value!r}")
    if len(set(value)) != len(value) or any(not 1 <= k <= count for k in value):
        raise ConfigError(f"inversion.{name} needs different numbers from 1 to {count}, not {value!r}")
    return [k - 1 for k in value]


def pick_reasons(cfg: dict, inp: Inputs) -> np.ndarray:
    """Index into ``REASONS`` per pick, as far as offset, shot and receiver decide; -1 where there is no pick."""
    iv = cfg.get("inversion", {})
    low = float(iv.get("min_offset_m", 0.55))
    high = iv.get("max_offset_m")
    if high is not None:
        if isinstance(high, bool) or not isinstance(high, (int, float)) or not (math.isfinite(high) and high > low):
            raise ConfigError(f"inversion.max_offset_m must be a finite number above min_offset_m = {low:g}, not {high!r}")
    shots = _numbers(iv, "exclude_shots", len(inp.sources))
    receivers = _numbers(iv, "exclude_receivers", len(inp.receivers))
    out = np.zeros(inp.picks.shape, dtype=int)
    # from the last reason to the first, so that the first that applies stays
    out[:, receivers] = REASONS.index("station_ausgeschlossen")
    out[shots, :] = REASONS.index("schuss_ausgeschlossen")
    if high is not None:
        out[inp.offset > float(high)] = REASONS.index("offset_zu_gross")
    out[~(inp.offset > low)] = REASONS.index("offset_zu_klein")
    out[~np.isfinite(inp.picks)] = -1
    return out


# ---------------------------------------------------------------------------
# FD onsets from SU files
# ---------------------------------------------------------------------------


ONSET_RULES = ("envelope", "first_break")


def first_break_index(x: np.ndarray, k10: int, dt: float, *, back_s: float = 0.030,
                      window_s: float = 0.040, fraction: float = 0.02) -> int:
    """Pick rule "first break" (contract section 10): from the envelope onset ``k10``
    go back ``back_s``, take the peak ``A`` of ``|x|`` up to ``k10 + window_s`` and return
    the first sample at or after the start with ``|x| >= fraction * A``."""
    u = np.abs(np.asarray(x, dtype=float))
    ks = max(0, k10 - int(round(back_s / dt)))
    a = u[ks:k10 + int(round(window_s / dt)) + 1].max()
    if not a > 0:
        return k10
    return ks + int(np.argmax(u[ks:] >= fraction * a))


def fd_onsets(pattern: str, base: Path, nshot: int, nrec: int, *, threshold: float = 0.1,
              rule: str = "envelope") -> np.ndarray:
    """Onset of each unfiltered synthetic trace; sample ``k`` lies at ``(k + 1) dt``.

    ``rule = "envelope"``: first time the envelope reaches ``threshold`` of its maximum.
    ``rule = "first_break"``: the first-break rule of ``first_break_index``, started from
    the envelope onset.  Use the rule the field picks were made with (Owner decision E11).
    ``pattern`` holds ``{shot}``.
    """
    from scipy.signal import hilbert

    from tools.denise_case.seismic import read_su

    if rule not in ONSET_RULES:
        raise ConfigError(f"onsets.rule must be one of {ONSET_RULES}, not {rule!r}")
    on = np.full((nshot, nrec), np.nan)
    for s in range(1, nshot + 1):
        path = _path(base, pattern.format(shot=s))
        traces = read_su(path, component="synthetic")
        if len(traces) != nrec:
            raise ConfigError(f"{path} holds {len(traces)} traces, expected {nrec}")
        for r, tr in enumerate(traces):
            x = tr.samples.astype(float)
            # zero padding: the FFT Hilbert transform is circular, energy at the end
            # of a trace would otherwise leak to t = 0
            nfft = 1 << int(np.ceil(np.log2(2 * x.size)))
            env = np.abs(hilbert(x, N=nfft))[:x.size]
            mx = env.max()
            if mx > 0:
                k = int(np.argmax(env >= threshold * mx))
                if rule == "first_break":
                    k = first_break_index(x, k, tr.dt_s)
                on[s - 1, r] = (k + 1) * tr.dt_s
    return on


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def dispersion_factor(cfg: dict, inp: "Inputs", base: Path, q_default=None):
    """Velocity at the reference frequency divided by the velocity at the pick frequency (F4).

    The viscoelastic paths of ``denise`` read the model velocity as the phase velocity at
    ``FL[1]`` (``prepare_update_s_visc_*``).  For constant Q:
    ``v_ref = v_pick (1 - ln(f_pick / f_ref) / (pi Q))``.  Returns ``(factor, info)``; the
    factor is 1 on air nodes, and ``None`` without ``dispersion.pick_frequency_hz``.
    """
    dsp = cfg.get("dispersion") or {}
    if dsp.get("pick_frequency_hz") is None:
        return None, {"applied": False,
                      "note": "keine Umrechnung: pick_frequency_hz fehlt; das Modell gilt bei der Pick-Frequenz"}
    fp = float(dsp["pick_frequency_hz"])
    fr = float(dsp["reference_frequency_hz"])
    q = dsp.get("q", q_default)
    if q is None:
        raise ConfigError("dispersion needs q (a number or a Q model file)")
    if isinstance(q, str):
        qa = read_grid(_path(base, q), inp.nx, inp.ny).astype(float)
        inp.files["dispersion_q"] = {"path": q, "sha256": sha256(_path(base, q))}
    else:
        qa = np.full((inp.ny, inp.nx), float(q))
    if not (fp > 0 and fr > 0) or np.any(qa[inp.soil] <= 0):
        raise ConfigError("dispersion: frequencies and Q must be positive")
    f = np.where(inp.soil, 1.0 - np.log(fp / fr) / (np.pi * np.where(inp.soil, qa, 1.0)), 1.0)
    if np.any(f <= 0):
        raise ConfigError("dispersion: Q too small for the conversion")
    return f, {"applied": True, "pick_frequency_hz": fp, "reference_frequency_hz": fr,
               "factor_min": float(f[inp.soil].min()), "factor_max": float(f[inp.soil].max())}


def gradient_times(v0, g, r, ds, dr):
    """Analytic first-arrival time in ``v = v0 + g d`` between depths ``ds`` and ``dr`` at distance ``r``."""
    vs = v0 + g * ds
    vr = v0 + g * dr
    if g < 1e-9:
        return r / (0.5 * (vs + vr))
    return np.arccosh(1.0 + g * g * r * r / (2.0 * vs * vr)) / g


def estimate_gradient(inp: Inputs, sel: np.ndarray, constant_ms: float | None = None) -> dict:
    """Least squares (soft-L1) of ``v0``, ``g`` and a constant shift to the picks ``sel``.
    With ``constant_ms`` the shift is held at that value and only ``v0`` and ``g`` are fitted."""
    si, ri = np.nonzero(sel)
    t = inp.picks[sel]
    ds = np.maximum(terrain_depth_at(inp.soil, inp.dh, inp.sources[si, 0], inp.sources[si, 1]), 0.0)
    dr = np.maximum(terrain_depth_at(inp.soil, inp.dh, inp.receivers[ri, 0], inp.receivers[ri, 1]), 0.0)
    r = inp.offset[sel]
    near = r <= np.percentile(r, 30)
    v_init = float(np.median(r[near] / t[near]))

    def res(p):
        return (gradient_times(p[0], p[1], r, ds, dr) + p[2] * 1e-3 - t) * 1e3

    if constant_ms is None:
        x = least_squares(res, [v_init, 1.0, 0.0], bounds=([1.0, 0.0, -100.0], [1e4, 1e3, 100.0]),
                          loss="soft_l1", f_scale=1.0).x
    else:
        fit = least_squares(lambda p: res((p[0], p[1], constant_ms)), [v_init, 1.0], bounds=([1.0, 0.0], [1e4, 1e3]),
                            loss="soft_l1", f_scale=1.0).x
        x = np.array([fit[0], fit[1], constant_ms])
    v0, g, c = (float(q) for q in x)
    return {"v0_m_s": v0, "g_1_s": g, "shift_ms": c,
            "constant_c_source": "estimated" if constant_ms is None else "fixed", "n_picks": int(sel.sum()),
            "rms_ms": float(np.sqrt(np.mean(res(x) ** 2)))}


def build(cfg: dict, base: Path) -> dict:
    constant = fixed_constant_ms(cfg)
    inp = load_inputs(cfg, base, need_picks=bool(cfg.get("picks")))
    b = cfg.get("build", {})
    sel = pick_reasons(cfg, inp) == 0
    est = None
    v0, g = b.get("v0_m_s"), b.get("g_1_s")
    if v0 is None or g is None:
        if not cfg.get("picks"):
            raise ConfigError("build needs v0_m_s and g_1_s or picks to estimate them")
        if not sel.any() and selection_in_use(cfg):
            raise ConfigError(NO_PICKS)
        est = estimate_gradient(inp, sel, constant)
        v0 = est["v0_m_s"] if v0 is None else float(v0)
        g = est["g_1_s"] if g is None else float(g)
    vmax = float(b.get("vmax_m_s", 1e9))
    d = depth_below_terrain(inp.soil, inp.dh)
    v_pick = np.minimum(float(v0) + float(g) * np.maximum(d, 0.0), vmax)
    main, names = WAVES[inp.wave]
    qname = "qs" if main == "vs" else "qp"
    fac, disp = dispersion_factor(cfg, inp, base, b.get(qname))
    v = v_pick * fac if fac is not None else v_pick
    air = b.get("air", {})
    out_prefix = _path(base, b["out_prefix"])
    values = {main: v}
    if inp.wave == "PSV-P" and b.get("vp_vs_ratio"):
        values["vs"] = v / float(b["vp_vs_ratio"])
    if inp.wave == "PSV-S" and b.get("vp_vs_ratio"):
        values["vp"] = v * float(b["vp_vs_ratio"])
    rho = b.get("rho", {"value": 1800.0})
    values["rho"] = np.full(v.shape, float(rho["value"])) if "value" in rho else float(rho["ratio"]) * v
    for q in ("qs", "qp"):
        if q in names and q in b:
            values[q] = np.full(v.shape, float(b[q]))
    written = {}
    for name, arr in values.items():
        arr = np.array(arr, dtype=float)
        if name in air:
            arr[~inp.soil] = float(air[name])
        elif (~inp.soil).any():
            raise ConfigError(f"build.air needs a value for {name} (the mask has air nodes)")
        ident = write_grid(f"{out_prefix}.{name}", arr.astype(np.float32), overwrite=bool(b.get("overwrite", False)))
        written[name] = {"path": f"{b['out_prefix']}.{name}", "sha256": ident.sha256}
    result = {"command": "build", "wave": inp.wave, "v0_m_s": float(v0), "g_1_s": float(g), "vmax_m_s": vmax,
              "estimate": est, "dispersion": disp, "written": written, "inputs": inp.files}
    if cfg.get("picks"):
        s = np.where(inp.soil, 1.0 / v_pick, 1.0)
        tt = eikonal.solve(s, inp.soil, inp.dh, inp.sources, skin=bool(cfg.get("inversion", {}).get("surface_skin", True)))
        tm = np.full(inp.picks.shape, np.nan)
        for k in range(len(inp.sources)):
            tm[k] = tt.at(k, inp.receivers[:, 0], inp.receivers[:, 1])
        shift_ms = est["shift_ms"] if est else (0.0 if constant is None else constant)
        resid = inp.picks - tm - shift_ms * 1e-3
        resid[~sel] = np.nan
        result["eikonal_rms_ms"] = float(np.sqrt(np.nanmean(resid ** 2)) * 1e3)
        result["backend"] = tt.backend
    return result


# ---------------------------------------------------------------------------
# invert
# ---------------------------------------------------------------------------


def _second_differences(cg: CoarseGrid, support: np.ndarray, axis: str) -> sparse.csr_matrix:
    rows, cols, vals = [], [], []
    r = 0
    for ky in range(cg.ncy):
        for kx in range(cg.ncx):
            if axis == "x":
                trip = [(ky, kx - 1), (ky, kx), (ky, kx + 1)]
            else:
                trip = [(ky - 1, kx), (ky, kx), (ky + 1, kx)]
            if not all(0 <= a < cg.ncy and 0 <= b < cg.ncx for a, b in trip):
                continue
            ids = [a * cg.ncx + b for a, b in trip]
            if not all(support[i] for i in ids):
                continue
            rows += [r, r, r]
            cols += ids
            vals += [1.0, -2.0, 1.0]
            r += 1
    return sparse.csr_matrix((vals, (rows, cols)), shape=(r, cg.size))


def _coarse_support(cg: CoarseGrid, soil: np.ndarray) -> np.ndarray:
    jj, ii = np.nonzero(soil)
    idx, wts = cg.weights((ii + 1.0) * cg.dh, (jj + 1.0) * cg.dh)
    sup = np.zeros(cg.size, bool)
    sup[idx[wts > 0]] = True
    return sup


def _times(tt, inp, obs_s, obs_r):
    out = np.empty(len(obs_s))
    for k in np.unique(obs_s):
        m = obs_s == k
        out[m] = tt.at(int(k), inp.receivers[obs_r[m], 0], inp.receivers[obs_r[m], 1])
    return out


def near_offset_check(offset, residual, edges, limit_ms: float = NEAR_OFFSET_WARNING_MS) -> dict | None:
    """Median start residual in the smallest occupied offset class (contract section 12); ``None`` without one."""
    for row in classes_table(offset, residual, edges):
        if row["n"]:
            return {"offset_m": row["offset_m"], "n": row["n"], "median_ms": row["median_ms"], "limit_ms": limit_ms,
                    "warning": bool(abs(row["median_ms"]) > limit_ms)}
    return None


@dataclass
class StartState:
    """What ``invert`` and ``select`` share: inputs, travel times in the start model and the choice of the picks."""
    inp: Inputs
    mode: str
    constant: float | None     # prescribed constant in ms
    main: str
    v0: np.ndarray
    s0: np.ndarray
    s0_ext: np.ndarray
    solve: object
    tt0: object
    T0_all: np.ndarray         # s
    c: float                   # s
    d_all: np.ndarray          # s, residual against the start model
    reason: np.ndarray         # index into REASONS, -1 without a pick
    near_check: dict | None
    disp: dict
    order: int
    solver: str
    skin: bool


def start_state(cfg: dict, base: Path, *, progress=print) -> StartState:
    constant = fixed_constant_ms(cfg)
    inp = load_inputs(cfg, base)
    iv = cfg.get("inversion", {})
    mode = iv.get("mode", "relative")
    if mode not in ("relative", "absolute"):
        raise ConfigError("inversion.mode must be relative or absolute")
    main, _ = WAVES[inp.wave]
    vin = _path(base, cfg["model"]["velocity_in"])
    v0 = read_grid(vin, inp.nx, inp.ny).astype(float)
    inp.files["velocity_in"] = {"path": str(cfg["model"]["velocity_in"]), "sha256": sha256(vin)}
    if not np.all(np.isfinite(v0[inp.soil])) or np.any(v0[inp.soil] <= 0):
        raise ConfigError("start velocity must be positive on soil nodes")
    s0 = np.where(inp.soil, 1.0 / np.where(inp.soil, v0, 1.0), 1.0)
    order = int(iv.get("order", 2))
    solver = iv.get("solver", "eikonal")
    backend = iv.get("backend", "auto")
    skin = bool(iv.get("surface_skin", True))
    if mode == "absolute":
        fac, disp = dispersion_factor(cfg, inp, base)
    else:
        fac, disp = None, {"applied": False,
                           "note": "relativer Modus: die Dispersion steckt in der viskoelastischen FD-Rechnung"}
    # travel times use the pick-frequency slowness s * fac; the model keeps the reference frequency
    sfac = fac if fac is not None else 1.0
    s0_ext = eikonal.surface_skin(s0 * sfac, inp.soil)[0] if skin else s0 * sfac

    def solve(s):
        s = s * sfac
        if solver == "graph":
            return eikonal.graph_solve(s, inp.soil, inp.dh, inp.sources, skin=skin)
        return eikonal.solve(s, inp.soil, inp.dh, inp.sources, order=order, backend=backend, skin=skin)

    max_abs = float(iv.get("max_abs_residual_ms", 60.0)) * 1e-3
    bias_max = float(iv.get("bias_offset_max_m", 5.0))
    near_check = None
    reason = pick_reasons(cfg, inp)
    sel = reason == 0
    progress("travel times in the start model")
    tt0 = solve(s0)
    T0_all = np.full(inp.picks.shape, np.nan)
    for k in range(len(inp.sources)):
        T0_all[k] = tt0.at(k, inp.receivers[:, 0], inp.receivers[:, 1])
    if mode == "relative":
        on = fd_onsets(cfg["onsets"]["synthetic"], base, len(inp.sources), len(inp.receivers),
                       threshold=float(cfg["onsets"].get("threshold", 0.1)),
                       rule=str(cfg["onsets"].get("rule", "envelope")))
        raw = inp.picks - on
        reason[sel & ~np.isfinite(raw)] = REASONS.index("kein_einsatz")
        sel &= np.isfinite(raw)
        near = sel & (inp.offset <= bias_max)
        if not near.any():
            raise ConfigError("no picks below bias_offset_max_m to fix the constant c")
        c = float(np.median(raw[near]))
        d_all = raw - c
    else:
        raw = inp.picks - T0_all
        if constant is None:
            near = sel & (inp.offset <= bias_max)
            c = float(np.median(raw[near])) if near.any() else float(np.median(raw[sel]))
        else:
            c = constant * 1e-3
        d_all = raw - c
        if constant is not None:
            # before the residual limit: a wrong constant must not hide itself by dropping the near picks
            near_check = near_offset_check(inp.offset, np.where(sel, d_all, np.nan),
                                           tuple(cfg.get("offset_classes_m", DEFAULT_CLASSES)))
    small = np.isfinite(d_all) & (np.abs(d_all) < max_abs)
    reason[sel & ~small] = REASONS.index("rest_zu_gross")
    return StartState(inp, mode, constant, main, v0, s0, s0_ext, solve, tt0, T0_all, c, d_all, reason, near_check, disp, order,
                      solver, skin)


def count_reasons(reason: np.ndarray) -> dict:
    return {name: int((reason == k).sum()) for k, name in enumerate(REASONS)}


def used_sigma(cfg: dict, inp: Inputs) -> np.ndarray:
    """Uncertainty per pick in ms: its own, otherwise ``sigma_ms``."""
    return np.where(np.isfinite(inp.sigma), inp.sigma, float(cfg.get("inversion", {}).get("sigma_ms", 1.0)))


def select(cfg: dict, base: Path, *, progress=print) -> dict:
    """The choice of the picks for ``invert`` without an inversion: one line per pick with the reason."""
    out_dir = _path(base, cfg["output_dir"])
    table, summary_file = out_dir / "auswahl.csv", out_dir / "auswahl.json"
    if not cfg.get("overwrite", False) and (table.exists() or summary_file.exists()):
        raise ConfigError(f"{table.name} exists in {cfg['output_dir']}; it is replaced only with overwrite")
    st = start_state(cfg, base, progress=progress)
    inp = st.inp
    sigma = used_sigma(cfg, inp)
    out_dir.mkdir(parents=True, exist_ok=True)

    def number(v, nd):
        return f"{v:.{nd}f}" if np.isfinite(v) else ""

    with open(table, "w", encoding="ascii", newline="\n") as f:
        f.write("shot,receiver,offset_m,pick_ms,reference_ms,sigma_ms,residual_start_ms,reason\n")
        for s, r in zip(*np.nonzero(st.reason >= 0)):
            pick, d = inp.picks[s, r] * 1e3, st.d_all[s, r] * 1e3
            f.write(f"{s + 1},{r + 1},{inp.offset[s, r]:.3f},{pick:.3f},{number(pick - d, 3)},{sigma[s, r]:g},{number(d, 3)},"
                    f"{REASONS[st.reason[s, r]]}\n")
    summary = {"command": "select", "contract": "docs/tomo_bedienung_01_contract.md", "mode": st.mode,
               "n_picks": int((st.reason >= 0).sum()), "counts": count_reasons(st.reason),
               "constant_c_ms": st.c * 1e3 if np.isfinite(st.c) else None,
               "constant_c_source": "estimated" if st.constant is None else "fixed", "near_offset_check": st.near_check,
               "backend": st.tt0.backend, "inputs": inp.files}
    summary_file.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def invert(cfg: dict, base: Path, *, progress=print) -> dict:
    fixed_constant_ms(cfg)
    halvings = step_halvings(cfg)
    patience = gain_patience(cfg)
    st = start_state(cfg, base, progress=progress)
    inp, mode, constant, main, v0, s0, s0_ext = st.inp, st.mode, st.constant, st.main, st.v0, st.s0, st.s0_ext
    solve, tt0, T0_all, c, d_all, near_check = st.solve, st.tt0, st.T0_all, st.c, st.d_all, st.near_check
    disp, order, solver, skin = st.disp, st.order, st.solver, st.skin
    iv = cfg.get("inversion", {})
    free_shift = mode == "absolute" and constant is None
    sel = st.reason == 0
    if not sel.any() and selection_in_use(cfg):
        raise ConfigError(NO_PICKS)
    if not sel.any() and constant is not None:
        raise ConfigError("no picks left: with the fixed constant_c_ms every residual exceeds max_abs_residual_ms")
    obs_s, obs_r = np.nonzero(sel)
    d = d_all[sel]
    sig = used_sigma(cfg, inp)[sel]
    W = sparse.diags(1.0 / sig)
    t_start = T0_all[sel]
    cg = CoarseGrid(inp.nx, inp.ny, inp.dh, float(iv.get("cell_m", 1.0)))
    support = _coarse_support(cg, inp.soil)
    Dxx = _second_differences(cg, support, "x")
    Dzz = _second_differences(cg, support, "z")
    pairs = iv.get("smoothing", [[30.0, 30.0]])
    damping_ratio = float(iv.get("damping_ratio", 0.1))
    min_hits = int(iv.get("min_hits", 10))
    max_passes = int(iv.get("max_passes", 5))
    max_change = float(iv.get("max_change_per_pass", 0.15))
    vmin = float(iv.get("vmin_m_s", 0.0))
    vmax = float(iv.get("vmax_m_s", 1e9))
    mean_sigma = float(np.mean(sig))

    def model_from(x_tot):
        xf = cg.to_fine(x_tot)
        s = s0 * (1.0 + xf)
        v = np.where(inp.soil, np.clip(1.0 / s, vmin, vmax), v0)
        return v, np.where(inp.soil, 1.0 / v, 1.0)

    def residual(T, shift):
        if mode == "relative":
            return d - (T - t_start)
        return d - (T - t_start) - shift

    results = []
    for lx, lz in pairs:
        lx, lz = float(lx), float(lz)
        mu = damping_ratio * max(lx, lz)
        x_tot = np.zeros(cg.size)
        shift = 0.0
        tt = tt0
        T = t_start.copy()
        r = residual(T, shift)
        rms = float(np.sqrt(np.mean(r ** 2)) * 1e3)
        history = [{"pass": 0, "rms_ms": rms, "median_ms": float(np.median(r) * 1e3)}]
        stop = "max_passes"
        low_gain = 0                             # full passes in a row that gained less than 5 %
        free_ever = np.zeros(cg.size, bool)
        free_last = np.zeros(cg.size, bool)
        hits_last = np.zeros(cg.size, int)
        length_last = np.zeros((inp.ny, inp.nx))
        failed_last = 0
        for n in range(1, max_passes + 1):
            progress(f"smoothing ({lx:g}, {lz:g}): pass {n}, rays")
            rr = sensitivity(tt, obs_s, obs_r, inp.receivers, s0_ext, cg)
            free = (rr.hits >= min_hits) & support
            fidx = np.nonzero(free)[0]
            Gf = (rr.G[:, fidx] * 1e3)
            blocks = [W @ Gf]
            if free_shift:
                blocks = [sparse.hstack([W @ Gf, W @ np.ones((len(d), 1))])]
            ncol = fidx.size + (1 if free_shift else 0)

            def pad(M):
                M = M[:, fidx]
                return sparse.hstack([M, sparse.csr_matrix((M.shape[0], 1))]) if free_shift else M

            A = sparse.vstack(blocks + [lx * pad(Dxx), lz * pad(Dzz), mu * pad(sparse.eye(cg.size, format="csr")[fidx])]).tocsr()
            b = np.concatenate([(r * 1e3) / sig, -lx * (Dxx @ x_tot), -lz * (Dzz @ x_tot), -mu * x_tot[fidx]])
            if A.shape[0] != b.size:
                raise RuntimeError("system size mismatch")
            sol = lsqr(A, b, atol=1e-10, btol=1e-10, iter_lim=20000)[0] if ncol else np.zeros(0)
            dx = np.clip(sol[:fidx.size], -max_change, max_change)
            dshift = float(sol[-1]) * 1e-3 if free_shift and ncol else 0.0
            v_old, _ = model_from(x_tot)
            rejected_rms = []
            for k in range(halvings + 1):
                # same rays and same solution of the system; only the length of the step is halved
                factor = 0.5 ** k
                x_new = x_tot.copy()
                x_new[fidx] += factor * dx
                x_new = np.maximum(x_new, -0.9)
                shift_new = shift + factor * dshift
                v_new, s_new = model_from(x_new)
                progress(f"smoothing ({lx:g}, {lz:g}): pass {n}, travel times" + (f", step {factor:g}" if k else ""))
                tt_new = solve(s_new)
                T_new = _times(tt_new, inp, obs_s, obs_r)
                r_new = residual(T_new, shift_new)
                rms_new = float(np.sqrt(np.mean(r_new ** 2)) * 1e3)
                accepted = rms_new < rms
                if accepted:
                    break
                rejected_rms.append(rms_new)
                if not dx.any() and dshift == 0.0:
                    break                        # half of a zero step is the same trial again
            change = float(np.max(np.abs(v_new - v_old)[inp.soil] / v_old[inp.soil]))
            history.append({"pass": n, "rms_ms": rms_new, "median_ms": float(np.median(r_new) * 1e3),
                            "max_change": change, "free_nodes": int(free.sum()), "unknowns": int(ncol), "failed_rays": rr.failed,
                            "accepted": accepted})
            if halvings:
                history[-1].update(step_factor=factor, trials=k + 1, rejected_rms_ms=rejected_rms)
            free_last, hits_last, length_last, failed_last = free, rr.hits, rr.length_fine, rr.failed
            gain = (rms - rms_new) / rms if rms > 0 else 0.0
            shortened = factor < 1.0     # a short step gains little by itself, which says nothing about convergence
            if accepted:
                low_gain = 0 if gain >= 0.05 else low_gain if shortened else low_gain + 1
            if patience > 1:
                history[-1]["low_gain_passes"] = low_gain
            if not accepted:
                stop = "residual grew; pass rejected"
                break
            x_tot, shift, tt, T, r, rms = x_new, shift_new, tt_new, T_new, r_new, rms_new
            free_ever |= free
            if low_gain >= patience and not shortened:
                stop = "rms fell by less than 5 %"
                break
            if rms < mean_sigma:
                stop = "rms below the mean pick uncertainty"
                break
            if change < 0.01 and not shortened:
                stop = "largest model change below 1 %"
                break
        v_fin, _ = model_from(x_tot)
        results.append({"smoothing": [lx, lz], "damping": mu, "history": history, "stop": stop, "x": x_tot,
                        "shift_s": shift, "v": v_fin, "free": free_ever, "hits": hits_last,
                        "length_fine": length_last, "failed_rays": failed_last, "residual": r,
                        "roughness": float(np.sqrt(np.sum((Dxx @ x_tot) ** 2) + np.sum((Dzz @ x_tot) ** 2)))})
    meta = {"mode": mode, "dispersion": disp, "surface_skin": skin, "constant_c_ms": c * 1e3 if constant is None else constant,
            "constant_c_source": "estimated" if constant is None else "fixed", "near_offset_check": near_check,
            "step_halvings": halvings, "gain_patience": patience, "n_obs": int(len(d)), "solver": solver,
            "backend": tt0.backend, "order": order, "main": main, "obs_shot": obs_s, "obs_rec": obs_r,
            "selection": {**selection_in_use(cfg), "counts": count_reasons(st.reason)} if selection_in_use(cfg) else None,
            "d": d, "t_start": t_start, "coarse": cg, "inputs": inp, "v0": v0, "sets_start": tt0.sets}
    return {"meta": meta, "results": results}


def penetration_depth(cg: CoarseGrid, hits: np.ndarray, soil: np.ndarray, min_hits: int) -> np.ndarray:
    """Per fine column: depth below the terrain of the deepest coarse node with ``min_hits`` rays (NaN if none)."""
    top = surface_rows(soil)
    nx = soil.shape[1]
    xs, ys = cg.node_xy()
    ok = hits >= min_hits
    out = np.full(nx, np.nan)
    kx = np.clip(np.round(np.arange(nx) / cg.c).astype(int), 0, cg.ncx - 1)
    H = ok.reshape(cg.ncy, cg.ncx)
    Y = ys.reshape(cg.ncy, cg.ncx)
    for i in range(nx):
        col = np.nonzero(H[:, kx[i]])[0]
        if col.size:
            out[i] = Y[col.max(), kx[i]] - (top[i] + 1.0) * cg.dh
    return out


def write_invert_outputs(res: dict, cfg: dict, base: Path) -> dict:
    """Model(s), coverage, depth of penetration, residual table, report."""
    meta, results = res["meta"], res["results"]
    inp: Inputs = meta["inputs"]
    cg: CoarseGrid = meta["coarse"]
    out_dir = _path(base, cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    overwrite = bool(cfg.get("overwrite", False))
    edges = tuple(cfg.get("offset_classes_m", DEFAULT_CLASSES))
    min_hits = int(cfg.get("inversion", {}).get("min_hits", 10))
    vout = cfg["model"]["velocity_out"]
    summary = {"command": "invert", "contract": "docs/s6_startmodell_01_contract.md", "wave": inp.wave,
               "mode": meta["mode"], "dispersion": meta["dispersion"], "surface_skin": meta["surface_skin"], "solver": meta["solver"], "backend": meta["backend"], "order": meta["order"],
               "constant_c_ms": meta["constant_c_ms"], "constant_c_source": meta["constant_c_source"],
               "near_offset_check": meta["near_offset_check"], "n_obs": meta["n_obs"], "inputs": inp.files,
               "start_solver_sets": meta["sets_start"], "results": []}
    if meta["step_halvings"]:
        summary["step_halvings"] = meta["step_halvings"]
    if meta["gain_patience"] > 1:
        summary["gain_patience"] = meta["gain_patience"]
    if meta["selection"]:
        summary["selection"] = meta["selection"]
    off = inp.offset[meta["obs_shot"], meta["obs_rec"]]
    before = classes_table(off, meta["d"], edges)
    for q, rset in enumerate(results):
        lx, lz = rset["smoothing"]
        tag = "" if len(results) == 1 else f"_lx{lx:g}_lz{lz:g}"
        stem = Path(vout)
        model_rel = str(stem.with_name(stem.stem + tag + stem.suffix)) if tag else vout
        ident = write_grid(_path(base, model_rel), rset["v"].astype(np.float32), overwrite=overwrite)
        free_fine = cg.to_fine(rset["free"].astype(float)) > 0
        cov = write_grid(out_dir / f"coverage_length{tag}.bin", rset["length_fine"].astype(np.float32), overwrite=overwrite)
        supp = write_grid(out_dir / f"supported{tag}.bin", (free_fine & inp.soil).astype(np.float32), overwrite=overwrite)
        depth = penetration_depth(cg, rset["hits"], inp.soil, min_hits)
        with open(out_dir / f"penetration_depth{tag}.csv", "w", encoding="ascii") as f:
            f.write("x_m,depth_below_terrain_m\n")
            for i, dval in enumerate(depth):
                f.write(f"{(i + 1) * inp.dh:.4f},{'' if not np.isfinite(dval) else f'{dval:.3f}'}\n")
        with open(out_dir / f"residuals{tag}.csv", "w", encoding="ascii") as f:
            f.write("shot,receiver,offset_m,pick_s,measure_ms,residual_start_ms,residual_end_ms\n")
            for n in range(len(meta["d"])):
                s, r = meta["obs_shot"][n], meta["obs_rec"][n]
                f.write(f"{s + 1},{r + 1},{off[n]:.3f},{inp.picks[s, r]:.6f},{meta['d'][n] * 1e3:.3f},"
                        f"{meta['d'][n] * 1e3:.3f},{rset['residual'][n] * 1e3:.3f}\n")
        dv = (rset["v"] - meta["v0"])[inp.soil] / meta["v0"][inp.soil]
        summary["results"].append({
            "smoothing": [lx, lz], "damping": rset["damping"], "model": {"path": model_rel, "sha256": ident.sha256},
            "coverage_length": cov.sha256, "supported": supp.sha256, "history": rset["history"], "stop": rset["stop"],
            "absolute_shift_ms": rset["shift_s"] * 1e3,
            "absolute_total_shift_ms": (meta["constant_c_ms"] + rset["shift_s"] * 1e3) if meta["mode"] == "absolute" else None, "roughness": rset["roughness"],
            "rms_end_ms": rset["history"][-1]["rms_ms"] if rset["history"][-1].get("accepted", True) else rset["history"][-2]["rms_ms"],
            "velocity_change": {"median": float(np.median(dv)), "p1": float(np.percentile(dv, 1)),
                                "p99": float(np.percentile(dv, 99)), "min": float(dv.min()), "max": float(dv.max())},
            "supported_fraction_of_soil": float((free_fine & inp.soil).sum() / inp.soil.sum()),
            "classes_before": before, "classes_after": classes_table(off, rset["residual"], edges)})
    (out_dir / "report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out_dir / "report.md").write_text(invert_markdown(summary), encoding="utf-8")
    return summary


STOP_DE = {
    "max_passes": "höchste Zahl der Durchgänge erreicht",
    "residual grew; pass rejected": "Rest wuchs; letzter Durchgang verworfen",
    "rms fell by less than 5 %": "Rest sank um weniger als 5 %",
    "rms below the mean pick uncertainty": "Rest unter der mittleren Pick-Unsicherheit",
    "largest model change below 1 %": "größte Modelländerung unter 1 %",
}


def _stop_de(stop: str) -> str:
    return STOP_DE.get(stop, stop)


def _fmt(v, nd=1):
    return "–" if v is None else f"{v:.{nd}f}"


def _near_offset_de(check: dict | None) -> list[str]:
    if not check or not check["warning"]:
        return []
    return [f"- **Hinweis:** Bei der festen Konstante liegt der Median der Start-Reste bei {check['offset_m'][0]:g}–"
            f"{check['offset_m'][1]:g} m Offset ({check['n']} Spuren) bei {check['median_ms']:+.1f} ms, also mehr als "
            f"{check['limit_ms']:g} ms neben null. Der Wert misst Konstante, Picks und Startmodell zusammen. Er zeigt nicht, "
            "welches davon abweicht: Auch bei richtiger Konstante erscheint der Hinweis, wenn das Startmodell oben nicht "
            "passt, und ohne Hinweis kann die Konstante falsch sein."]


def _constant_de(s: dict) -> str:
    """The constant as text.  Estimated in the absolute mode, ``constant_c_ms`` is only the start value: the free
    shift of the passes comes on top, and the total differs per smoothing."""
    if s["constant_c_source"] == "fixed":
        return f"Konstante c: {s['constant_c_ms']:.2f} ms (fest vorgegeben)"
    if s["mode"] == "relative":
        return f"Konstante c: {s['constant_c_ms']:.2f} ms (geschätzt)"
    return (f"Konstante c, nur Startwert: {s['constant_c_ms']:.2f} ms (Median der Start-Reste); "
            "geschätzte Gesamtverschiebung je Glättung siehe unten")


def _halvings_de(s: dict) -> list[str]:
    n = s.get("step_halvings", 0)
    return [f"- Schrittverkleinerung: höchstens {n} Halbierungen je Durchgang, wenn der Rest wächst."] if n else []


def _patience_de(s: dict) -> list[str]:
    n = s.get("gain_patience", 1)
    return [f"- Geduld: Die 5-%-Regel beendet eine Glättung erst nach {n} vollen Durchgängen in Folge mit weniger als "
            "5 % Gewinn."] if n > 1 else []


def _selection_de(s: dict) -> list[str]:
    sel = s.get("selection")
    if not sel:
        return []
    parts = [f"Offset höchstens {sel['max_offset_m']:g} m"] if "max_offset_m" in sel else []
    for key, name in (("exclude_shots", "ohne Schüsse"), ("exclude_receivers", "ohne Empfänger")):
        if key in sel:
            parts.append(f"{name} {', '.join(str(k) for k in sel[key])}")
    n = sel["counts"]
    return [f"- Auswahl der Picks: {'; '.join(parts)}. Verwendet {n['verwendet']} von {sum(n.values())}."]


def invert_markdown(s: dict) -> str:
    halving = s.get("step_halvings", 0) > 0
    patient = s.get("gain_patience", 1) > 1
    lines = ["# Startmodell-Korrektur (S6-STARTMODELL-01)", "",
             f"- Welle: {s['wave']}; Messgröße: {'relativ (Pick − FD-Einsatz)' if s['mode'] == 'relative' else 'absolut (Pick − Löserzeit)'}",
             f"- Löser: {s['solver']} ({s['backend']}), Ordnung {s['order']}; Spuren: {s['n_obs']}; {_constant_de(s)}",
             *_near_offset_de(s["near_offset_check"]),
             *_selection_de(s),
             *_halvings_de(s),
             *_patience_de(s),
             "- Dispersion: " + (f"umgerechnet von {s['dispersion']['pick_frequency_hz']:g} Hz (Picks) auf "
                                 f"{s['dispersion']['reference_frequency_hz']:g} Hz (FL[1]); Faktor "
                                 f"{s['dispersion']['factor_min']:.4f}–{s['dispersion']['factor_max']:.4f}"
                                 if s['dispersion'].get('applied') else s['dispersion']['note']),
             ""]
    if len(s["results"]) > 1:
        lines += ["## Glättung (L-Kurve)", "", "| Glättung x / z | Rest rms am Ende (ms) | Rauigkeit | Ende |", "|---|---:|---:|---|"]
        for r in s["results"]:
            lines.append(f"| {r['smoothing'][0]:g} / {r['smoothing'][1]:g} | {r['rms_end_ms']:.2f} | {r['roughness']:.3g} | {_stop_de(r['stop'])} |")
        lines.append("")
    for r in s["results"]:
        lines += [f"## Glättung {r['smoothing'][0]:g} / {r['smoothing'][1]:g}", "",
                  f"Modell: `{r['model']['path']}` (sha256 {r['model']['sha256'][:12]}…). Abbruch: {_stop_de(r['stop'])}.", ""]
        if s["mode"] == "absolute" and s["constant_c_source"] == "estimated":
            lines += [f"Geschätzte Gesamtverschiebung (Startwert und freie Verschiebung): {r['absolute_total_shift_ms']:.2f} ms.", ""]
        lines += ["| Durchgang | Rest rms (ms) | Median (ms) | größte Änderung | angenommen |" + (" Schritt | Versuche |" if halving else "")
                  + (" unter 5 % in Folge |" if patient else ""),
                  "|---:|---:|---:|---:|---|" + ("---:|---:|" if halving else "") + ("---:|" if patient else "")]
        for h in r["history"]:
            # computed outside the f-string: nested quotes need Python >= 3.12, CI has 3.10
            change = "" if "max_change" not in h else f"{100 * h['max_change']:.1f} %"
            accepted = "" if "accepted" not in h else ("ja" if h["accepted"] else "nein")
            lines.append(f"| {h['pass']} | {h['rms_ms']:.2f} | {h['median_ms']:.2f} | {change} | {accepted} |"
                         + (f" {h['step_factor']:g} | {h['trials']} |" if "trials" in h else "  |  |" if halving else "")
                         + (f" {h['low_gain_passes']} |" if "low_gain_passes" in h else "  |" if patient else ""))
        vc = r["velocity_change"]
        lines += ["", f"Geschwindigkeitsänderung im Boden: Median {100 * vc['median']:+.1f} %, 1–99 % "
                      f"{100 * vc['p1']:+.1f} … {100 * vc['p99']:+.1f} %, höchstens {100 * vc['max']:+.1f} %. "
                      f"Von Strahlen gestützt: {100 * r['supported_fraction_of_soil']:.0f} % der Bodenknoten; außerhalb bleibt das Startmodell.", "",
                  "| Offset (m) | Spuren | Median vorher | Median nachher | rms vorher | rms nachher |", "|---|---:|---:|---:|---:|---:|"]
        for b, a in zip(r["classes_before"], r["classes_after"]):
            lines.append(f"| {b['offset_m'][0]:g}–{b['offset_m'][1]:g} | {b['n']} | {_fmt(b['median_ms'])} | {_fmt(a['median_ms'])} | "
                         f"{_fmt(b['rms_ms'])} | {_fmt(a['rms_ms'])} |")
        lines.append("")
    lines += ["Die Reste nach der Korrektur stammen aus dem Laufzeitlöser. Maßgeblich ist die Nachrechnung mit `denise` "
              "(Prüfrechnung, danach `check`).", ""]
    return "\n".join(lines)
