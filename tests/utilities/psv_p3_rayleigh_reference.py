"""PSV-P-3 physical reference PSV-P3-REF-RAYLEIGH: analytic targets and the
frozen measurement.  Independent of DENISE: Rayleigh equation with complex
velocities (correspondence principle) from the GSLS L=1 modulus with the
relaxation strength of the program's documented Q mapping
(``tests/utilities/qstd_reference.py``).

Definitions (fixed before any candidate output, audit 08, section 2.7):

* complex Rayleigh slowness from (2 - c^2/vs^2)^2 = 4 a b, a = sqrt(1 - c^2/vp^2),
  b = sqrt(1 - c^2/vs^2), complex vp*, vs* at angular frequency w;
* k_R = w / c*;  phase velocity c = w / Re k_R;  alpha = |Im k_R|;
  spatial Q_R = Re k_R / (2 |Im k_R|);  amplitude ratio exp(-alpha dx);
* GSLS L=1: M(w) = M_ref / (1 + tau/2) * (1 + tau * i w s / (1 + i w s)),
  s = 1 / (2 pi FL); M_ref = rho v^2 is the real modulus at FL;
* H/V of the elastic arm: |vx at the surface| / |vy half a cell deeper|.
"""

from __future__ import annotations

import cmath
import math

import numpy as np

from tests.utilities.qstd_reference import target_q_to_tau


def gsls_modulus(m_ref: float, tau: float, fl: float, f: float) -> complex:
    s = 1.0 / (2.0 * math.pi * fl)
    iws = 1j * 2.0 * math.pi * f * s
    return m_ref / (1.0 + 0.5 * tau) * (1.0 + tau * iws / (1.0 + iws))


def _rayleigh(c, vp, vs):
    a = cmath.sqrt(1.0 - (c / vp) ** 2)
    b = cmath.sqrt(1.0 - (c / vs) ** 2)
    return (2.0 - (c / vs) ** 2) ** 2 - 4.0 * a * b


def complex_rayleigh_speed(vp: complex, vs: complex) -> complex:
    """Secant iteration from the elastic Rayleigh ratio (Poisson start)."""
    c0, c1 = 0.91 * vs, 0.93 * vs
    f0, f1 = _rayleigh(c0, vp, vs), _rayleigh(c1, vp, vs)
    for _ in range(100):
        c2 = c1 - f1 * (c1 - c0) / (f1 - f0)
        if abs(c2 - c1) < 1e-14 * abs(c1):
            return c2
        c0, f0, c1, f1 = c1, f1, c2, _rayleigh(c2, vp, vs)
    raise RuntimeError("Rayleigh iteration did not converge")


def tau(q: float, fl: float, band: tuple[float, float, float]) -> float:
    fmin, fmax, df = band
    return target_q_to_tau(target_q=q, relaxation_frequencies_hz=(fl,),
                           fmin_hz=fmin, fmax_hz=fmax, df_hz=df)


def targets(f: float, *, vp: float, vs: float, rho: float, qp: float, qs: float,
            fl: float, band: tuple[float, float, float], dh: float) -> dict:
    taup, taus = tau(qp, fl, band), tau(qs, fl, band)
    mp = gsls_modulus(rho * vp * vp, taup, fl, f)
    ms = gsls_modulus(rho * vs * vs, taus, fl, f)
    cr = complex_rayleigh_speed(cmath.sqrt(mp / rho), cmath.sqrt(ms / rho))
    w = 2.0 * math.pi * f
    k = w / cr
    out = {
        "phase_velocity": w / k.real,
        "alpha": abs(k.imag),
        "q_spatial": k.real / (2.0 * abs(k.imag)) if k.imag != 0.0 else math.inf,
        "wavenumber": k.real,
    }
    # elastic surface polarisation (z down), vy half a cell below the surface
    vpr, vsr, c = vp, vs, (w / k.real)
    kk = k.real
    qa = kk * math.sqrt(1.0 - (c / vpr) ** 2)
    sb = kk * math.sqrt(1.0 - (c / vsr) ** 2)
    bratio = -2j * kk * qa / (kk * kk + sb * sb)
    ux = 1j * kk + sb * bratio
    z = 0.5 * dh
    uz = -qa * math.exp(-qa * z) + 1j * kk * bratio * math.exp(-sb * z)
    out["hv"] = abs(ux) / abs(uz)
    # rfft(vx)/rfft(vy) for a wave travelling to +x, vy sampled DH/2 to the left
    out["phase_vx_vy_deg"] = -math.degrees(cmath.phase(ux / uz) + kk * 0.5 * dh)
    return out


def taper_window(n: int, dt: float, centre: float, half: float) -> np.ndarray:
    t = np.arange(1, n + 1) * dt
    w = np.zeros(n)
    inside = np.abs(t - centre) <= half
    w[inside] = 0.5 * (1.0 + np.cos(np.pi * (t[inside] - centre) / half))
    return w


def measure(vx: np.ndarray, vy: np.ndarray, x: np.ndarray, *, dt: float,
            freqs, x_source: float, c_guess: float, t_peak: float, half: float) -> dict:
    """vx, vy: (receivers, samples).  Windowed spectra, phase regression over
    all receivers (unwrapped along x), log-amplitude regression."""
    nrec, n = vx.shape
    nfft = 1 << int(math.ceil(math.log2(4 * n)))
    spectra_x, spectra_y = [], []
    for r in range(nrec):
        win = taper_window(n, dt, t_peak + (x[r] - x_source) / c_guess, half)
        spectra_x.append(np.fft.rfft(vx[r] * win, nfft))
        spectra_y.append(np.fft.rfft(vy[r] * win, nfft))
    spectra_x, spectra_y = np.array(spectra_x), np.array(spectra_y)
    fgrid = np.fft.rfftfreq(nfft, dt)
    out = {}
    for f in freqs:
        idx = int(round(f / (fgrid[1] - fgrid[0])))
        fx = fgrid[idx]
        sx, sy = spectra_x[:, idx], spectra_y[:, idx]
        phase = np.unwrap(np.angle(sx))
        slope, _ = np.polyfit(x, phase, 1)
        amp_slope, _ = np.polyfit(x, np.log(np.abs(sx)), 1)
        out[float(fx)] = {
            "phase_velocity": 2.0 * math.pi * fx / abs(slope),
            "alpha": -amp_slope,
            "amplitude_ratio": math.exp(amp_slope * (x[-1] - x[0])),
            "hv": float(np.mean(np.abs(sx) / np.abs(sy))),
            "phase_vx_vy_deg": float(np.degrees(np.angle(np.mean(sx / sy)))),
        }
    return out
