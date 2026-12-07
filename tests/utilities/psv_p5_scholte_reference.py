"""PSV-P-5 physical reference PSV-P5-REF-SCHOLTE: oracle and measurement.

Frozen before any fluid-contact candidate output (owner decision 2026-12-07,
proposal PSV-P5-VORSCHLAG-20261207, item 8).  Independent of DENISE.

Physics: a fluid half-space (y < 0) on an elastic half-space (y > 0).  The
interface carries continuity of the normal velocity and of the normal
stress and zero shear traction; the tangential velocity may jump.  Time
harmonic potentials exp(i(kx - wt)) with phase speed c = w/k,
nu_a = sqrt(1 - c^2/vp^2), nu_b = sqrt(1 - c^2/vs^2), nu_f = sqrt(1 - c^2/vf^2):

  solid  phi = A exp(-k nu_a y),  psi = B exp(-k nu_b y)
  fluid  phi = C exp(+k nu_f y)

with u = grad phi + curl(psi e_z).  The three conditions give a 3x3 system
M(c) [A, B, C] = 0; the Scholte speed is the root of det M below all bulk
speeds.  Eliminating B and C gives the classical secular equation

  (2 - c^2/vs^2)^2 - 4 nu_a nu_b + (rho_f/rho) (c^4/vs^4) nu_a / nu_f = 0,

which reduces to the Rayleigh equation for rho_f -> 0.  Both forms are
evaluated and must agree; the Rayleigh limit is checked against the P-3
utility.  Attenuation in the solid enters through complex velocities from
the GSLS L=1 modulus of the program's Q mapping (correspondence principle,
as in P-3 and P-4); the fluid is lossless (owner decision, item 3).  The
phase speed at fc is c_phys = w / Re(k), k = w / c*.

Measurement: as P-4 (receivers every cell, Hann window, DFT at fc,
unwrapped phase regressed over x), on vy in the first solid row, offsets
15 to 40 Scholte wavelengths.  Unlike P-4 the window of each trace is
centred on its own envelope maximum (searched near t_peak + x/c_phys), so
it follows the pulse at its group speed; with a window fixed to the phase
speed, a synthetic pulse whose phase speed changes by 5 % per fc was
measured up to 1 % wrong (pre-freeze check).  An interface wave has no
geometric spreading in 2D.
"""

from __future__ import annotations

import cmath
import math

import numpy as np

from tests.utilities.psv_p3_rayleigh_reference import (complex_rayleigh_speed,
                                                       gsls_modulus, tau)

# Frozen case definition.
FC = 10.0
VF, RHOF = 1500.0, 1000.0              # water
VP, VS, RHO = 1837.0, 1061.0, 1960.0   # soft sea floor (Marmousi-II top solid)
Q = 1000.0                             # solid Qp = Qs; the water has Q = 0 (tau = 0)
FL = FC
BAND = (5.0, 15.0, 1.0)
COURANT = 0.1                          # VP * DT / DH in every run
FW = 20
POINTS = (10, 15, 20)                  # points per Scholte wavelength at fc
ORDERS = (8, 4)                        # FD8 judged, FD4 reported
MAX_RELATIVE_ERROR = 1                 # Holberg, 0.1 %
NEAR, FAR, MARGIN, HALF_HEIGHT = 15, 40, 4, 4   # in Scholte wavelengths
SOURCE_ABOVE = 2                       # explosion this many rows above the first solid row
T_PEAK = 1.5 / FC
WINDOW_HALF = 2.5 / FC
SEARCH_HALF = 1.5 / FC                 # envelope search around T_PEAK + x/c_guess

# Frozen thresholds (owner decision 2026-12-07, item 8), FD8 only.
TOL_FINEST = 1.0e-2                    # |err(G=20)| <= 1 %
TOL_COARSEST = 3.0e-2                  # |err(G=10)| <= 3 %
# and |err| strictly decreasing over G = 10, 15, 20.


def _nu(c, v):
    return cmath.sqrt(1.0 - (c / v) ** 2)


def secular(c, vp=VP, vs=VS, rho=RHO, vf=VF, rhof=RHOF):
    na, nb, nf = _nu(c, vp), _nu(c, vs), _nu(c, vf)
    x = (c / vs) ** 2
    return (2.0 - x) ** 2 - 4.0 * na * nb + (rhof / rho) * x * x * na / nf


def boundary_matrix(c, vp=VP, vs=VS, rho=RHO, vf=VF, rhof=RHOF) -> np.ndarray:
    """Rows: normal velocity, normal stress, shear stress (divided by k, k^2)."""
    na, nb, nf = _nu(c, vp), _nu(c, vs), _nu(c, vf)
    mu = rho * vs * vs
    lam = rho * vp * vp - 2.0 * mu
    return np.array([
        [-na, -1j, -nf],
        [-lam * (c / vp) ** 2 + 2.0 * mu * na * na, 2j * mu * nb, rhof * c * c],
        [-2j * na, 1.0 + nb * nb, 0.0],
    ], dtype=complex)


def _root(f, c0, c1):
    f0, f1 = f(c0), f(c1)
    for _ in range(200):
        c2 = c1 - f1 * (c1 - c0) / (f1 - f0)
        if abs(c2 - c1) < 1e-14 * abs(c1):
            return c2
        c0, f0, c1, f1 = c1, f1, c2, f(c2)
    raise RuntimeError("Scholte iteration did not converge")


def scholte_speed(vp=VP, vs=VS, rho=RHO, vf=VF, rhof=RHOF) -> complex:
    """Root of the secular equation below min(vs, vf), from the Rayleigh side."""
    start = 0.8 * min(abs(vs), abs(vf))
    return _root(lambda c: secular(c, vp, vs, rho, vf, rhof), start, 1.01 * start)


def complex_velocities(f: float = FC) -> tuple[complex, complex]:
    t = tau(Q, FL, BAND)
    vp = cmath.sqrt(gsls_modulus(RHO * VP * VP, t, FL, f) / RHO)
    vs = cmath.sqrt(gsls_modulus(RHO * VS * VS, t, FL, f) / RHO)
    return vp, vs


def phase_velocity_physical(f: float = FC) -> float:
    vp, vs = complex_velocities(f)
    c = scholte_speed(vp, vs)
    w = 2.0 * math.pi * f
    return w / (w / c).real


def oracle_checks() -> dict:
    """Self-consistency of the oracle (no DENISE)."""
    c = scholte_speed()
    det = abs(np.linalg.det(boundary_matrix(c)))
    scale = abs(np.linalg.det(boundary_matrix(0.5 * c)))
    rayleigh = complex_rayleigh_speed(VP, VS)
    no_fluid = scholte_speed(rhof=1.0e-9)
    return {"c_elastic": c.real, "c_imag": c.imag, "det_ratio": det / scale,
            "rayleigh": rayleigh.real, "no_fluid_limit": no_fluid.real,
            "c_phys": phase_velocity_physical()}


def case(order: int, points: int) -> dict:
    """Grid, time step and geometry of one run (cell indices 1-based)."""
    c0 = scholte_speed().real
    dh = c0 / (FC * points)
    dt = COURANT * dh / VP
    lam = points
    nx = 2 * FW + lam * (MARGIN + FAR + MARGIN)
    ny = 2 * FW + lam * 2 * HALF_HEIGHT
    first_solid = FW + lam * HALF_HEIGHT + 1
    source_i = FW + lam * MARGIN
    source_j = first_solid - SOURCE_ABOVE
    receivers_i = list(range(source_i + lam * NEAR, source_i + lam * FAR + 1))
    time = (1.5 + FAR + 3.5) / FC
    nt = int(round(time / dt))
    return {"order": order, "points": points, "c0": c0, "dh": dh, "dt": dt,
            "nx": nx, "ny": ny, "first_solid": first_solid, "source_i": source_i,
            "source_j": source_j, "receivers_i": receivers_i, "row": first_solid,
            "time": nt * dt, "nt": nt}


def hann(n: int, dt: float, centre: float, half: float) -> np.ndarray:
    t = np.arange(1, n + 1) * dt
    w = np.zeros(n)
    inside = np.abs(t - centre) <= half
    w[inside] = 0.5 * (1.0 + np.cos(np.pi * (t[inside] - centre) / half))
    return w


def envelope(trace: np.ndarray) -> np.ndarray:
    """|analytic signal| via the FFT (no SciPy)."""
    n = trace.size
    spec = np.fft.fft(trace)
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[1:(n + 1) // 2] = 2.0
    return np.abs(np.fft.ifft(spec * h))


def window_centres(traces, x, dt, x_source, c_guess):
    """Envelope maximum of each trace within +-SEARCH_HALF of T_PEAK + x/c_guess."""
    n = traces.shape[1]
    t = np.arange(1, n + 1) * dt
    centres = []
    for r in range(traces.shape[0]):
        expected = T_PEAK + (x[r] - x_source) / c_guess
        inside = np.abs(t - expected) <= SEARCH_HALF
        env = envelope(traces[r])
        k = np.flatnonzero(inside)[np.argmax(env[inside])]
        centres.append(t[k])
    return np.array(centres)


def measure(traces: np.ndarray, x: np.ndarray, *, dt: float, x_source: float,
            c_guess: float, f: float = FC) -> float:
    """traces: (receivers, samples), sample k at time k*dt (k = 1..n).

    Each trace is windowed (Hann, half width WINDOW_HALF) around its own
    envelope maximum, searched within +-SEARCH_HALF of T_PEAK + x/c_guess, so
    the window follows the pulse at its group speed; DFT at f, unwrapped
    phase regressed linearly over x, c = 2 pi f / |slope|."""
    n = traces.shape[1]
    t = np.arange(1, n + 1) * dt
    kernel = np.exp(-2j * math.pi * f * t)
    centres = window_centres(traces, x, dt, x_source, c_guess)
    spectra = np.array([np.sum(traces[r] * hann(n, dt, centres[r], WINDOW_HALF) * kernel)
                        for r in range(traces.shape[0])])
    phase = np.unwrap(np.angle(spectra))
    slope, _ = np.polyfit(x, phase, 1)
    return 2.0 * math.pi * f / abs(slope)


def evaluate(results: dict) -> tuple[dict, list[str]]:
    """results[(order, points)] = {"c_meas": ...}; adds err = c_meas/c_phys - 1."""
    c_phys = phase_velocity_physical()
    failures = []
    for r in results.values():
        r["c_phys"] = c_phys
        r["err"] = r["c_meas"] / c_phys - 1.0
    e = [abs(results[(8, g)]["err"]) for g in POINTS]
    if e[-1] > TOL_FINEST:
        failures.append(f"FD8 G={POINTS[-1]} error {e[-1]:.3e} > {TOL_FINEST}")
    if e[0] > TOL_COARSEST:
        failures.append(f"FD8 G={POINTS[0]} error {e[0]:.3e} > {TOL_COARSEST}")
    if not (e[0] > e[1] > e[2]):
        failures.append(f"FD8 error not decreasing with refinement: {e}")
    return results, failures
