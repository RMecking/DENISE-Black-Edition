"""PSV-P-4 physical reference PSV-P4-REF-DISPERSION: oracle and measurement.

Frozen before any FD8 candidate output (owner decision 2026-12-06, proposal
item 4 with criterion (ii) replaced on the same day).  Independent of DENISE:
the phase velocity of a plane wave on the staggered velocity-stress grid with
leapfrog time stepping, along a grid axis,

    sin(w dt / 2) = (c dt / dh) * sum_k hc_k sin((2k - 1) kappa dh / 2),

so c_num / c = w dt / (kappa dh * c dt / dh) with kappa = 2 pi / (G dh).  The
physical phase velocity c_phys(fc) follows from the GSLS L=1 modulus of the
program's documented Q mapping (correspondence principle).  The prediction
is c_pred = c_phys * c_num/c with G and the Courant number of the measured
wave taken from c_phys.  The product form neglects the coupling of physical
and numerical dispersion; at Q = 1000 that term is below 1e-6.  The 2D
Hankel near-field phase changes the regression slope by about 1e-5 (below
2 % of the smallest tolerance) and is not modelled.

Measurement: receivers every grid cell from 6 to 36 wavelengths on the
source row; Hann window of half width 2.5/fc around t_peak + x/c_phys;
DFT exactly at fc; phase unwrapped along x and regressed linearly over x;
c_meas = 2 pi fc / |slope|.
"""

from __future__ import annotations

import cmath
import math

import numpy as np

from tests.utilities.psv_p3_rayleigh_reference import gsls_modulus, tau
from tests.utilities.sh_free_surface import holberg_coefficients

# Frozen case definition.
FC = 10.0
VP, VS, RHO = 2000.0, 1000.0, 2000.0
Q = 1000.0
FL = FC
BAND = (5.0, 15.0, 1.0)
COURANT_P = 0.025               # vp * DT / DH in every run
FW = 20
POINTS = (4, 6, 8, 12)          # points per wavelength of the measured wave at fc
ORDERS = (4, 8)
MAX_RELATIVE_ERROR = 1          # Holberg, 0.1 %
NEAR, FAR, MARGIN, HALF_HEIGHT = 6, 36, 4, 8   # in wavelengths
T_PEAK = 1.5 / FC
WINDOW_HALF = 2.5 / FC

# Frozen thresholds.
TOL_ORACLE_RELATIVE = 0.2       # (i) |c_meas/c_pred - 1| <= max(0.2 |err_pred|, 5e-4)
TOL_ORACLE_FLOOR = 5.0e-4
TOL_FD8_G4 = 1.0e-3             # (ii) |err(FD8, G=4)| <= 0.1 %
CONTRAST_G4 = 10.0              # (ii) |err(FD4, G=4)| >= 10 |err(FD8, G=4)|
TOL_FD8_G6 = 2.0e-3             # (iii) |err(FD8, G=6)| <= 0.2 %


def phase_velocity_physical(v: float, *, q: float = Q, fl: float = FL,
                            band=BAND, f: float = FC, rho: float = RHO) -> float:
    modulus = gsls_modulus(rho * v * v, tau(q, fl, band), fl, f)
    v_complex = cmath.sqrt(modulus / rho)
    w = 2.0 * math.pi * f
    return w / (w / v_complex).real


def numerical_ratio(order: int, points: float, courant: float,
                    max_relative_error: int = MAX_RELATIVE_ERROR) -> float:
    """c_num / c for a plane wave along a grid axis."""
    hc = holberg_coefficients(order, max_relative_error)
    kh = 2.0 * math.pi / points
    s = sum(c * math.sin((2 * k + 1) * kh / 2.0) for k, c in enumerate(hc))
    return 2.0 * math.asin(courant * s) / (kh * courant)


def case(wave: str, order: int, points: int) -> dict:
    """Grid, time step and geometry of one run (cell indices 1-based)."""
    v = VP if wave == "P" else VS
    dh = v / (FC * points)
    dt = COURANT_P * dh / VP
    lam = points                                    # cells per wavelength
    nx = 2 * FW + lam * (MARGIN + FAR + MARGIN)
    ny = 2 * FW + lam * 2 * HALF_HEIGHT
    source_i = FW + lam * MARGIN
    row = FW + lam * HALF_HEIGHT
    receivers_i = list(range(source_i + lam * NEAR, source_i + lam * FAR + 1))
    time = (1.5 + FAR + 3.5) / FC
    nt = int(round(time / dt))
    return {"wave": wave, "order": order, "points": points, "v": v, "dh": dh,
            "dt": dt, "nx": nx, "ny": ny, "source_i": source_i, "row": row,
            "receivers_i": receivers_i, "time": nt * dt, "nt": nt,
            "source_type": 1 if wave == "P" else 3}


def prediction(c: dict) -> dict:
    c_phys = phase_velocity_physical(c["v"])
    g_eff = c_phys / (FC * c["dh"])
    courant = c_phys * c["dt"] / c["dh"]
    c_pred = c_phys * numerical_ratio(c["order"], g_eff, courant)
    return {"c_phys": c_phys, "c_pred": c_pred, "err_pred": c_pred / c_phys - 1.0,
            "g_eff": g_eff, "courant_wave": courant}


def hann(n: int, dt: float, centre: float, half: float) -> np.ndarray:
    t = np.arange(1, n + 1) * dt
    w = np.zeros(n)
    inside = np.abs(t - centre) <= half
    w[inside] = 0.5 * (1.0 + np.cos(np.pi * (t[inside] - centre) / half))
    return w


def measure(traces: np.ndarray, x: np.ndarray, *, dt: float, x_source: float,
            c_guess: float, f: float = FC) -> float:
    """traces: (receivers, samples), sample k at time k*dt (k = 1..n)."""
    n = traces.shape[1]
    t = np.arange(1, n + 1) * dt
    kernel = np.exp(-2j * math.pi * f * t)
    spectra = np.array([np.sum(traces[r] * hann(n, dt, T_PEAK + (x[r] - x_source) / c_guess,
                                                 WINDOW_HALF) * kernel)
                        for r in range(traces.shape[0])])
    phase = np.unwrap(np.angle(spectra))
    slope, _ = np.polyfit(x, phase, 1)
    return 2.0 * math.pi * f / abs(slope)


def evaluate(results: dict) -> tuple[dict, list[str]]:
    """results[(wave, order, points)] = {"c_meas": ..., **prediction}."""
    failures = []
    for key, r in results.items():
        r["err_meas"] = r["c_meas"] / r["c_phys"] - 1.0
        r["oracle_deviation"] = r["c_meas"] / r["c_pred"] - 1.0
        bound = max(TOL_ORACLE_RELATIVE * abs(r["err_pred"]), TOL_ORACLE_FLOOR)
        r["oracle_bound"] = bound
        if abs(r["oracle_deviation"]) > bound:
            failures.append(f"(i) {key}: measured/predicted {r['oracle_deviation']:+.3e} > {bound:.1e}")
    for wave in ("P", "S"):
        fd8_g4 = abs(results[(wave, 8, 4)]["err_meas"])
        fd4_g4 = abs(results[(wave, 4, 4)]["err_meas"])
        if fd8_g4 > TOL_FD8_G4:
            failures.append(f"(ii) {wave} FD8 G=4 error {fd8_g4:.3e} > {TOL_FD8_G4}")
        if fd4_g4 < CONTRAST_G4 * fd8_g4:
            failures.append(f"(ii) {wave} FD4 G=4 error {fd4_g4:.3e} < 10 x FD8 {fd8_g4:.3e}")
        fd8_g6 = abs(results[(wave, 8, 6)]["err_meas"])
        if fd8_g6 > TOL_FD8_G6:
            failures.append(f"(iii) {wave} FD8 G=6 error {fd8_g6:.3e} > {TOL_FD8_G6}")
    return results, failures
