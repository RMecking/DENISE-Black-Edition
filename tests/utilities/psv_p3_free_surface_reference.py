"""PSV-P-3 stage 0: independent FP64 reference for the exact viscoelastic
P/SV timestep with a flat free surface (M9d3 closure extended by a3).

The module depends only on NumPy.  It does not import DENISE, M9 or any
other reference.  It reproduces the production timestep order of the exact
viscoelastic P/SV path (FD4, L=1, CPML) on one rank:

    A  velocity update (stress mirrors resolved at stencil use)
    B  receiver sampling
    C  x operands Qxx/Qyx (CPML once), velocity ghosts (a3), y operands
    D  stress, GSLS memory and y-CPML update
    E  additive explosive source (sxx and syy, one cell)
    F  projection syy[j=1] = 0

Indices are DENISE one-based.  Padded arrays are (NY+6, NX+6) with row j at
j+2 and column i at i+2; state arrays hold the owned cells (NY, NX).  The
surface carries the sxx/syy/vx row j=1.  Ghost rows j=0,-1 are algebraic:
stress mirrors syy[1-m]=-syy[1+m], sxy[1-m]=-sxy[m], velocity ghosts

    vx[0]  = vx[2] + 2 DH W,          W = sum_r w_r Qyx[1+r],  w=(35,-35,21,-5)/16
    vy[0]  = vy[1] - DH ey,           vy[-1] = vy[2] - 3 DH ey

with the a3 elimination of the vertical strain rate from syy_new[1] = 0:

    F' = f - h b d,  G' = g - h b e,  h = DT/2,
    ey = -ex + (2 F' ex - h (1 + b c) q_old) / G'.

The surface row is then advanced by the ordinary volume formulas; the FD4
vertical derivative of vy at j=1 reproduces ey because 9/8 - 3/24 = 1.

Every routine accepts an optional leading batch axis and complex arrays, so
unit-basis matrices and complex-step material derivatives are exact.
``reverse_step`` is the hand-written transpose; it is verified against those
matrices in ``tests/test_psv_p3_free_surface_reference.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

HC1, HC2 = 9.0 / 8.0, -1.0 / 24.0
W_EXTRAP = np.array([35.0, -35.0, 21.0, -5.0]) / 16.0

WAVE = ("vx", "vy", "sxx", "syy", "sxy", "r", "p", "q")
PSI_X = ("psi_sxx_x", "psi_sxy_x", "psi_vxx", "psi_vyx")
PSI_Y = ("psi_syy_y", "psi_sxy_y", "psi_vyy", "psi_vxy")
STATE = WAVE + PSI_X + PSI_Y
MATERIAL = ("f", "g", "d", "e", "fipjp", "dip", "prip", "prjp")

# CPML profile used by each psi field: (axis, half-cell profile?)
PSI_PROFILE = {
    "psi_sxx_x": ("x", True), "psi_sxy_x": ("x", False),
    "psi_vxx": ("x", False), "psi_vyx": ("x", True),
    "psi_syy_y": ("y", True), "psi_sxy_y": ("y", False),
    "psi_vyy": ("y", False), "psi_vxy": ("y", True),
}


@dataclass
class Config:
    nx: int
    ny: int
    fw: int
    dt: float
    dh: float
    b: float            # bjm[1] = bip[1] = 1/(1+eta/2)
    c: float            # cjm[1] = cip[1] = 1-eta/2
    free_surface: bool = True
    surface: str = "a3"  # "a3", "direct" (same closure, explicit ey), "a1"
    source: tuple[int, int] | None = None
    receivers: tuple[tuple[int, int], ...] = ()
    profiles: dict = field(default_factory=dict)


def _pad(cfg: Config, interior: np.ndarray) -> np.ndarray:
    shape = interior.shape[:-2] + (cfg.ny + 6, cfg.nx + 6)
    out = np.zeros(shape, dtype=interior.dtype)
    out[..., 3:cfg.ny + 3, 3:cfg.nx + 3] = interior
    return out


def _s(cfg: Config, a: np.ndarray, dj: int, di: int) -> np.ndarray:
    return a[..., 3 + dj:cfg.ny + 3 + dj, 3 + di:cfg.nx + 3 + di]


def _scatter(cfg: Config, a: np.ndarray, dj: int, di: int, v: np.ndarray) -> None:
    a[..., 3 + dj:cfg.ny + 3 + dj, 3 + di:cfg.nx + 3 + di] += v


def profile_masks(cfg: Config):
    """Per-cell CPML index h (0 = inactive) for the x and y axes."""
    i = np.arange(1, cfg.nx + 1)
    j = np.arange(1, cfg.ny + 1)
    hx = np.where(i <= cfg.fw, i, np.where(i >= cfg.nx - cfg.fw + 1, i - cfg.nx + 2 * cfg.fw, 0))
    top = (j <= cfg.fw) & (not cfg.free_surface)
    hy = np.where(top, j, np.where(j >= cfg.ny - cfg.fw + 1, j - cfg.ny + 2 * cfg.fw, 0))
    hx2 = np.broadcast_to(hx[None, :], (cfg.ny, cfg.nx))
    hy2 = np.broadcast_to(hy[:, None], (cfg.ny, cfg.nx))
    return hx2, hy2


def make_profiles(cfg: Config) -> dict:
    """Deterministic, non-trivial CPML coefficients indexed by h=1..2FW."""
    prof = {}
    n = 2 * cfg.fw
    for tag, name in enumerate(("x", "x_half", "y", "y_half"), start=1):
        h = np.arange(0, n + 1, dtype=float)
        prof[name] = {
            "K": 1.0 + 0.07 * tag + 0.031 * h,
            "a": -0.02 - 0.004 * tag - 0.0017 * h,
            "b": 0.70 + 0.01 * tag + 0.009 * h,
        }
    return prof


def _profile(cfg: Config, psi: str):
    axis, half = PSI_PROFILE[psi]
    hx, hy = profile_masks(cfg)
    hh = hx if axis == "x" else hy
    name = axis + ("_half" if half else "")
    p = cfg.profiles[name]
    return hh > 0, p["K"][hh], p["a"][hh], p["b"][hh]


def _cpml(cfg: Config, psi_name: str, raw, psi_old):
    active, K, a, b = _profile(cfg, psi_name)
    psi_new = np.where(active, b * psi_old + a * raw, psi_old)
    corrected = np.where(active, raw / K + psi_new, raw)
    return corrected, psi_new


def _cpml_t(cfg: Config, psi_name: str, corrected_bar, psi_new_bar):
    """Transpose of psi'=b psi+a q (active), q'=q/K+psi'."""
    active, K, a, b = _profile(cfg, psi_name)
    t = corrected_bar + psi_new_bar
    raw_bar = np.where(active, corrected_bar / K + a * t, corrected_bar)
    psi_old_bar = np.where(active, b * t, psi_new_bar)
    return raw_bar, psi_old_bar


def surface_ey(cfg: Config, ex, q_old, f, g, d, e):
    h = 0.5 * cfg.dt
    if cfg.surface == "a1":
        return -(g - 2.0 * f) / g * ex
    fp = f - h * cfg.b * d
    gp = g - h * cfg.b * e
    return -ex + (2.0 * fp * ex - h * (1.0 + cfg.b * cfg.c) * q_old) / gp


def _stress_padded(cfg: Config, s: dict):
    pads = {k: _pad(cfg, s[k]) for k in ("sxx", "syy", "sxy")}
    if cfg.free_surface:
        for m in (1, 2):
            pads["syy"][..., 3 - m, :] = -pads["syy"][..., 3 + m, :]
            pads["sxy"][..., 3 - m, :] = -pads["sxy"][..., 3 + m - 1, :]
    return pads


def forward_step(cfg: Config, state: dict, mat: dict, source_value=0.0,
                 *, project: bool = True, trace: dict | None = None):
    """One production-ordered timestep.  Returns (new_state, samples)."""
    dt, dh, b, c = cfg.dt, cfg.dh, cfg.b, cfg.c
    h = 0.5 * dt
    s = {k: state[k].copy() for k in STATE}
    # A velocity
    pad = _stress_padded(cfg, s)
    sxx_x = HC1 * (_s(cfg, pad["sxx"], 0, 1) - _s(cfg, pad["sxx"], 0, 0)) + HC2 * (_s(cfg, pad["sxx"], 0, 2) - _s(cfg, pad["sxx"], 0, -1))
    sxy_x = HC1 * (_s(cfg, pad["sxy"], 0, 0) - _s(cfg, pad["sxy"], 0, -1)) + HC2 * (_s(cfg, pad["sxy"], 0, 1) - _s(cfg, pad["sxy"], 0, -2))
    sxy_y = HC1 * (_s(cfg, pad["sxy"], 0, 0) - _s(cfg, pad["sxy"], -1, 0)) + HC2 * (_s(cfg, pad["sxy"], 1, 0) - _s(cfg, pad["sxy"], -2, 0))
    syy_y = HC1 * (_s(cfg, pad["syy"], 1, 0) - _s(cfg, pad["syy"], 0, 0)) + HC2 * (_s(cfg, pad["syy"], 2, 0) - _s(cfg, pad["syy"], -1, 0))
    sxx_x, s["psi_sxx_x"] = _cpml(cfg, "psi_sxx_x", sxx_x, s["psi_sxx_x"])
    sxy_x, s["psi_sxy_x"] = _cpml(cfg, "psi_sxy_x", sxy_x, s["psi_sxy_x"])
    syy_y, s["psi_syy_y"] = _cpml(cfg, "psi_syy_y", syy_y, s["psi_syy_y"])
    sxy_y, s["psi_sxy_y"] = _cpml(cfg, "psi_sxy_y", sxy_y, s["psi_sxy_y"])
    fx = sxx_x + sxy_y
    fy = sxy_x + syy_y
    s["vx"] = s["vx"] + dt * mat["prip"] * fx / dh
    s["vy"] = s["vy"] + dt * mat["prjp"] * fy / dh
    # B sampling
    samples = [(s["vx"][..., j - 1, i - 1], s["vy"][..., j - 1, i - 1])
               for (j, i) in cfg.receivers]
    # C operands and ghosts
    vx = _pad(cfg, s["vx"])
    vy = _pad(cfg, s["vy"])
    vxx = (HC1 * (_s(cfg, vx, 0, 0) - _s(cfg, vx, 0, -1)) + HC2 * (_s(cfg, vx, 0, 1) - _s(cfg, vx, 0, -2))) / dh
    vyx = (HC1 * (_s(cfg, vy, 0, 1) - _s(cfg, vy, 0, 0)) + HC2 * (_s(cfg, vy, 0, 2) - _s(cfg, vy, 0, -1))) / dh
    vxx, s["psi_vxx"] = _cpml(cfg, "psi_vxx", vxx, s["psi_vxx"])
    vyx, s["psi_vyx"] = _cpml(cfg, "psi_vyx", vyx, s["psi_vyx"])
    ey = None
    if cfg.free_surface:
        ex = vxx[..., 0, :]
        ey = surface_ey(cfg, ex, state["q"][..., 0, :], mat["f"][..., 0, :], mat["g"][..., 0, :], mat["d"][..., 0, :], mat["e"][..., 0, :])
        wsum = sum(W_EXTRAP[r] * vyx[..., r, :] for r in range(4))
        vx[..., 2, 3:cfg.nx + 3] = vx[..., 4, 3:cfg.nx + 3] + 2.0 * dh * wsum
        vy[..., 2, 3:cfg.nx + 3] = vy[..., 3, 3:cfg.nx + 3] - dh * ey
        vy[..., 1, 3:cfg.nx + 3] = vy[..., 4, 3:cfg.nx + 3] - 3.0 * dh * ey
    vxy = (HC1 * (_s(cfg, vx, 1, 0) - _s(cfg, vx, 0, 0)) + HC2 * (_s(cfg, vx, 2, 0) - _s(cfg, vx, -1, 0))) / dh
    vyy = (HC1 * (_s(cfg, vy, 0, 0) - _s(cfg, vy, -1, 0)) + HC2 * (_s(cfg, vy, 1, 0) - _s(cfg, vy, -2, 0))) / dh
    if cfg.free_surface and cfg.surface == "direct":
        vyy = vyy.copy()
        vyy[..., 0, :] = ey
    vyy, s["psi_vyy"] = _cpml(cfg, "psi_vyy", vyy, s["psi_vyy"])
    vxy, s["psi_vxy"] = _cpml(cfg, "psi_vxy", vxy, s["psi_vxy"])
    if trace is not None:
        trace.update(vxx=vxx, vyx=vyx, vxy=vxy, vyy=vyy, ey=ey, fx=fx, fy=fy)
    # D stress and memory
    f, g, d, e = mat["f"], mat["g"], mat["d"], mat["e"]
    shear = vxy + vyx
    div = vxx + vyy
    sxy = s["sxy"] + mat["fipjp"] * shear + h * s["r"]
    sxx = s["sxx"] + g * div - 2.0 * f * vyy + h * s["p"]
    syy = s["syy"] + g * div - 2.0 * f * vxx + h * s["q"]
    r = b * (s["r"] * c - mat["dip"] * shear)
    p = b * (s["p"] * c - e * div + 2.0 * d * vyy)
    q = b * (s["q"] * c - e * div + 2.0 * d * vxx)
    if cfg.free_surface and cfg.surface == "a1":
        q = q.copy()
        q[..., 0, :] = 0.0
    s["sxy"] = sxy + h * r
    s["sxx"] = sxx + h * p
    s["syy"] = syy + h * q
    s["r"], s["p"], s["q"] = r, p, q
    if trace is not None:
        trace["syy_before_projection"] = s["syy"][..., 0, :].copy()
    # E source
    if cfg.source is not None:
        j, i = cfg.source
        s["sxx"][..., j - 1, i - 1] = s["sxx"][..., j - 1, i - 1] + source_value
        s["syy"][..., j - 1, i - 1] = s["syy"][..., j - 1, i - 1] + source_value
    # F projection
    if cfg.free_surface and project:
        s["syy"] = s["syy"].copy()
        s["syy"][..., 0, :] = 0.0
    return s, samples


def _fd_t(cfg: Config, bar, pattern, scale):
    """Transpose of an FD4 stencil given as ((coef, dj, di), ...)."""
    shape = bar.shape[:-2] + (cfg.ny + 6, cfg.nx + 6)
    out = np.zeros(shape, dtype=bar.dtype)
    for coef, dj, di in pattern:
        _scatter(cfg, out, dj, di, coef * scale * bar)
    return out


# stencils as (coefficient, dj, di)
DX_FWD = ((HC1, 0, 1), (-HC1, 0, 0), (HC2, 0, 2), (-HC2, 0, -1))
DX_BWD = ((HC1, 0, 0), (-HC1, 0, -1), (HC2, 0, 1), (-HC2, 0, -2))
DY_FWD = ((HC1, 1, 0), (-HC1, 0, 0), (HC2, 2, 0), (-HC2, -1, 0))
DY_BWD = ((HC1, 0, 0), (-HC1, -1, 0), (HC2, 1, 0), (-HC2, -2, 0))


def reverse_step(cfg: Config, state_old: dict, mat: dict, bar_new: dict,
                 sample_bars=()):
    """Hand transpose of ``forward_step`` around ``state_old``.

    ``bar_new`` holds cotangents of the new state; ``sample_bars`` holds
    (vx_bar, vy_bar) per receiver.  Returns (bar_old, material_bar) with
    material cotangents for the native coefficients.
    """
    dt, dh, b, c = cfg.dt, cfg.dh, cfg.b, cfg.c
    h = 0.5 * dt
    tr: dict = {}
    forward_step(cfg, state_old, mat, 0.0, trace=tr)
    bn = {k: np.array(bar_new[k], copy=True) for k in STATE}
    dtype = np.result_type(bn["vx"], mat["f"])
    mb = {k: np.zeros(bn["vx"].shape, dtype=dtype) for k in MATERIAL}
    bo = {k: np.zeros(bn[k].shape, dtype=dtype) for k in STATE}
    # F^T: projection consumes the incoming syy cotangent of row 1
    if cfg.free_surface:
        bn["syy"][..., 0, :] = 0.0
    # D^T
    f, g, d, e = mat["f"], mat["g"], mat["d"], mat["e"]
    vxx, vyx, vxy, vyy = tr["vxx"], tr["vyx"], tr["vxy"], tr["vyy"]
    shear, div = vxy + vyx, vxx + vyy
    bsxx, bsyy, bsxy = bn["sxx"], bn["syy"], bn["sxy"]
    lam_r = bn["r"] + h * bsxy
    lam_p = bn["p"] + h * bsxx
    lam_q = bn["q"] + h * bsyy
    if cfg.free_surface and cfg.surface == "a1":
        lam_q = lam_q.copy()
        lam_q[..., 0, :] = 0.0
    bo["sxx"] += bsxx
    bo["syy"] += bsyy
    bo["sxy"] += bsxy
    bo["r"] += h * bsxy + b * c * lam_r
    bo["p"] += h * bsxx + b * c * lam_p
    bo["q"] += h * bsyy + b * c * lam_q
    shear_bar = mat["fipjp"] * bsxy - b * mat["dip"] * lam_r
    div_bar = g * (bsxx + bsyy) - b * e * (lam_p + lam_q)
    vyy_bar = div_bar - 2.0 * f * bsxx + 2.0 * b * d * lam_p
    vxx_bar = div_bar - 2.0 * f * bsyy + 2.0 * b * d * lam_q
    mb["fipjp"] += bsxy * shear
    mb["dip"] += -b * lam_r * shear
    mb["g"] += (bsxx + bsyy) * div
    mb["f"] += -2.0 * (bsxx * vyy + bsyy * vxx)
    mb["e"] += -b * (lam_p + lam_q) * div
    mb["d"] += 2.0 * b * (lam_p * vyy + lam_q * vxx)
    vxy_bar = shear_bar
    vyx_bar = shear_bar.copy()
    # y operands: CPML^T, then FD^T into padded velocity including ghosts
    vyy_raw_bar, bo["psi_vyy"] = _cpml_t(cfg, "psi_vyy", vyy_bar, bn["psi_vyy"])
    vxy_raw_bar, bo["psi_vxy"] = _cpml_t(cfg, "psi_vxy", vxy_bar, bn["psi_vxy"])
    ey_bar = None
    if cfg.free_surface and cfg.surface == "direct":
        ey_bar = vyy_raw_bar[..., 0, :].copy()
        vyy_raw_bar = vyy_raw_bar.copy()
        vyy_raw_bar[..., 0, :] = 0.0
    vx_pad_bar = _fd_t(cfg, vxy_raw_bar, DY_FWD, 1.0 / dh)
    vy_pad_bar = _fd_t(cfg, vyy_raw_bar, DY_BWD, 1.0 / dh)
    vxx_bar = vxx_bar.copy()
    vyx_bar = vyx_bar.copy()
    if cfg.free_surface:
        # ghost^T: vx[0] = vx[2] + 2 DH W
        g0 = vx_pad_bar[..., 2, 3:cfg.nx + 3].copy()
        vx_pad_bar[..., 2, :] = 0.0
        vx_pad_bar[..., 4, 3:cfg.nx + 3] += g0
        for rr in range(4):
            vyx_bar[..., rr, :] += 2.0 * dh * W_EXTRAP[rr] * g0
        # vy[0] = vy[1] - DH ey ; vy[-1] = vy[2] - 3 DH ey
        y0 = vy_pad_bar[..., 2, 3:cfg.nx + 3].copy()
        y1 = vy_pad_bar[..., 1, 3:cfg.nx + 3].copy()
        vy_pad_bar[..., 2, :] = 0.0
        vy_pad_bar[..., 1, :] = 0.0
        vy_pad_bar[..., 3, 3:cfg.nx + 3] += y0
        vy_pad_bar[..., 4, 3:cfg.nx + 3] += y1
        eb = -dh * y0 - 3.0 * dh * y1
        ey_bar = eb if ey_bar is None else ey_bar + eb
        ex = vxx[..., 0, :]
        q0 = state_old["q"][..., 0, :]
        f1, g1, d1, e1 = f[..., 0, :], g[..., 0, :], d[..., 0, :], e[..., 0, :]
        if cfg.surface == "a1":
            vxx_bar[..., 0, :] += -(g1 - 2.0 * f1) / g1 * ey_bar
            mb["f"][..., 0, :] += 2.0 * ex / g1 * ey_bar
            mb["g"][..., 0, :] += -2.0 * f1 * ex / (g1 * g1) * ey_bar
        else:
            fp = f1 - h * b * d1
            gp = g1 - h * b * e1
            n = 2.0 * fp * ex - h * (1.0 + b * c) * q0
            vxx_bar[..., 0, :] += (-1.0 + 2.0 * fp / gp) * ey_bar
            bo["q"][..., 0, :] += -h * (1.0 + b * c) / gp * ey_bar
            mb["f"][..., 0, :] += 2.0 * ex / gp * ey_bar
            mb["d"][..., 0, :] += -2.0 * h * b * ex / gp * ey_bar
            mb["g"][..., 0, :] += -n / (gp * gp) * ey_bar
            mb["e"][..., 0, :] += h * b * n / (gp * gp) * ey_bar
    # x operands: CPML^T, FD^T
    vxx_raw_bar, bo["psi_vxx"] = _cpml_t(cfg, "psi_vxx", vxx_bar, bn["psi_vxx"])
    vyx_raw_bar, bo["psi_vyx"] = _cpml_t(cfg, "psi_vyx", vyx_bar, bn["psi_vyx"])
    vx_pad_bar = vx_pad_bar + _fd_t(cfg, vxx_raw_bar, DX_BWD, 1.0 / dh)
    vy_pad_bar = vy_pad_bar + _fd_t(cfg, vyx_raw_bar, DX_FWD, 1.0 / dh)
    # owned velocity cotangent after the stress phase (halos carry no state)
    bvx = bn["vx"] + _s(cfg, vx_pad_bar, 0, 0)
    bvy = bn["vy"] + _s(cfg, vy_pad_bar, 0, 0)
    # B^T sampling
    for (j, i), (sx, sy) in zip(cfg.receivers, sample_bars):
        bvx[..., j - 1, i - 1] += sx
        bvy[..., j - 1, i - 1] += sy
    # A^T velocity
    bo["vx"] += bvx
    bo["vy"] += bvy
    fx_bar = dt * mat["prip"] * bvx / dh
    fy_bar = dt * mat["prjp"] * bvy / dh
    mb["prip"] += dt * tr["fx"] * bvx / dh
    mb["prjp"] += dt * tr["fy"] * bvy / dh
    sxx_x_raw, bo["psi_sxx_x"] = _cpml_t(cfg, "psi_sxx_x", fx_bar, bn["psi_sxx_x"])
    sxy_y_raw, bo["psi_sxy_y"] = _cpml_t(cfg, "psi_sxy_y", fx_bar, bn["psi_sxy_y"])
    sxy_x_raw, bo["psi_sxy_x"] = _cpml_t(cfg, "psi_sxy_x", fy_bar, bn["psi_sxy_x"])
    syy_y_raw, bo["psi_syy_y"] = _cpml_t(cfg, "psi_syy_y", fy_bar, bn["psi_syy_y"])
    sxx_pad = _fd_t(cfg, sxx_x_raw, DX_FWD, 1.0)
    sxy_pad = _fd_t(cfg, sxy_y_raw, DY_BWD, 1.0) + _fd_t(cfg, sxy_x_raw, DX_BWD, 1.0)
    syy_pad = _fd_t(cfg, syy_y_raw, DY_FWD, 1.0)
    if cfg.free_surface:
        for m in (1, 2):
            syy_pad[..., 3 + m, :] -= syy_pad[..., 3 - m, :]
            sxy_pad[..., 3 + m - 1, :] -= sxy_pad[..., 3 - m, :]
    bo["sxx"] += _s(cfg, sxx_pad, 0, 0)
    bo["syy"] += _s(cfg, syy_pad, 0, 0)
    bo["sxy"] += _s(cfg, sxy_pad, 0, 0)
    return bo, mb


# ---------------------------------------------------------------- fixtures
def material_from_physics(cfg: Config, rho, vp, vs, taup, taus, eta):
    """Native coefficients as production prepares them for L=1, INVMAT1=1.

    sumu = sumpi = 1/2 for L=1 at the relaxation frequency.  Corner and face
    quantities are generic positive fields; they do not enter the surface.
    """
    mu = rho * vs * vs / (1.0 + 0.5 * taus)
    pi = rho * vp * vp / (1.0 + 0.5 * taup)
    return {
        "f": mu * cfg.dt * (1.0 + taus),
        "g": pi * cfg.dt * (1.0 + taup),
        "d": mu * eta * taus,
        "e": pi * eta * taup,
    }


def fixture(nx=8, ny=10, fw=2, *, qp_equals_qs=True, free_surface=True,
            surface="a3", seed=7, source=(4, 4),
            receivers=((1, 3), (2, 6), (3, 5))):
    """Small heterogeneous fixture with left/right/bottom CPML.

    Qp = Qs, or Qp about 2 Qs; with Vp/Vs about 1.75 the bulk relaxation
    strength M taup - 4/3 mu taus stays positive (passive material).
    """
    rng = np.random.default_rng(seed)
    dt, dh, fl = 1.0e-3, 5.0, 12.0
    eta = 2.0 * np.pi * fl * dt
    cfg = Config(nx=nx, ny=ny, fw=fw, dt=dt, dh=dh,
                 b=1.0 / (1.0 + 0.5 * eta), c=1.0 - 0.5 * eta,
                 free_surface=free_surface, surface=surface,
                 source=source, receivers=tuple(receivers))
    cfg.profiles = make_profiles(cfg)
    shape = (ny, nx)
    rho = 2000.0 * (1.0 + 0.05 * rng.uniform(-1, 1, shape))
    vs = 1000.0 * (1.0 + 0.06 * rng.uniform(-1, 1, shape))
    vp = 1.75 * vs * (1.0 + 0.03 * rng.uniform(-1, 1, shape))
    qs = 20.0 * (1.0 + 0.2 * rng.uniform(-1, 1, shape))
    qp = qs.copy() if qp_equals_qs else 2.0 * qs * (1.0 + 0.05 * rng.uniform(-1, 1, shape))
    mat = material_from_physics(cfg, rho, vp, vs, 2.0 / qp, 2.0 / qs, eta)
    mat["fipjp"] = mat["f"] * (1.0 + 0.02 * rng.uniform(-1, 1, shape))
    mat["dip"] = mat["d"] * (1.0 + 0.02 * rng.uniform(-1, 1, shape))
    mat["prip"] = 1.0 / rho * (1.0 + 0.01 * rng.uniform(-1, 1, shape))
    mat["prjp"] = 1.0 / rho * (1.0 + 0.01 * rng.uniform(-1, 1, shape))
    return cfg, mat


def zero_state(cfg: Config, dtype=float) -> dict:
    return {k: np.zeros((cfg.ny, cfg.nx), dtype=dtype) for k in STATE}


def active_mask(cfg: Config, name: str) -> np.ndarray:
    """State entries that carry information (inactive CPML memories do not)."""
    if name in PSI_PROFILE:
        return _profile(cfg, name)[0].copy()
    return np.ones((cfg.ny, cfg.nx), dtype=bool)


def random_state(cfg: Config, rng, scale=1.0) -> dict:
    s = {}
    for k in STATE:
        v = scale * rng.standard_normal((cfg.ny, cfg.nx))
        s[k] = np.where(active_mask(cfg, k), v, 0.0)
    if cfg.free_surface:
        s["syy"][0, :] = 0.0
    return s


def ricker(n, dt, f0=25.0, t0=0.04, amplitude=1.0e3):
    t = np.arange(1, n + 1) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return amplitude * (1.0 - 2.0 * a) * np.exp(-a)


def run(cfg: Config, mat: dict, nt: int, wavelet):
    """Multistep forward from rest; returns states and (nt, nrec, 2) data."""
    dtype = np.result_type(*[mat[k] for k in MATERIAL])
    s = zero_state(cfg, dtype=dtype)
    states, data = [s], []
    for t in range(nt):
        s, samples = forward_step(cfg, s, mat, wavelet[t])
        states.append(s)
        data.append([[sx, sy] for sx, sy in samples])
    return states, np.array(data)


def reverse_run(cfg: Config, mat: dict, states, data_bar):
    """Hand multistep transpose: data cotangent -> native material gradient."""
    bar = zero_state(cfg)
    total = {k: np.zeros((cfg.ny, cfg.nx)) for k in MATERIAL}
    for t in range(len(states) - 2, -1, -1):
        sb = [(data_bar[t, r, 0], data_bar[t, r, 1]) for r in range(len(cfg.receivers))]
        bar, mb = reverse_step(cfg, states[t], mat, bar, sb)
        for k in MATERIAL:
            total[k] = total[k] + mb[k]
    return total, bar
