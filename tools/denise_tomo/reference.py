"""Reference R1 of the contract (section 7): the travel-time solver against analytic solutions.

Each case returns the relative errors that the limits apply to.  The set-ups are
fixed by the contract; this module only builds them.
"""

from __future__ import annotations

import math

import numpy as np

from . import eikonal

R1A_V0, R1A_G = 200.0, 10.0


def r1a_case(h: float, backend: str = "auto", solver: str = "eikonal"):
    """``v = 200 + 10 y`` on 100 m x 40 m, sources at the top and at depth; errors on nodes at >= 1 m."""
    nx, ny = int(round(100.0 / h)), int(round(40.0 / h))
    x = (np.arange(nx) + 1.0) * h
    y = (np.arange(ny) + 1.0) * h
    v = np.repeat((R1A_V0 + R1A_G * y)[:, None], nx, axis=1)
    soil = np.ones((ny, nx), bool)
    sources = [(20.0, h), (50.0, 20.0)]
    if solver == "graph":
        tt = eikonal.graph_solve(1.0 / v, soil, h, sources)
    else:
        tt = eikonal.solve(1.0 / v, soil, h, sources, backend=backend)
    X, Y = np.meshgrid(x, y)
    out = []
    for k, (xs, ys) in enumerate(sources):
        r = np.hypot(X - xs, Y - ys)
        vs, vr = R1A_V0 + R1A_G * ys, R1A_V0 + R1A_G * Y
        ta = np.arccosh(1.0 + R1A_G ** 2 * r ** 2 / (2 * vs * vr)) / R1A_G
        m = (r >= 1.0) & (r1a_ray_depth(xs, ys, X, Y) <= 40.0 - 1.0)
        out.append({"source": [xs, ys], "x": X[m], "y": Y[m], "rel_error": np.abs(tt.field(k)[m] - ta[m]) / ta[m],
                    "abs_error_s": np.abs(tt.field(k)[m] - ta[m])})
    return out, tt


def r1a_ray_depth(xs, ys, X, Y):
    """Deepest point of the circular ray between the source and each point (v = v0 + g y).

    The analytic time holds only where this ray stays inside the 40 m model; points
    whose ray would leave it through the bottom are not evaluated.
    """
    a = R1A_V0 / R1A_G
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    dx = X - xs
    with np.errstate(invalid="ignore", divide="ignore"):
        xc = (X ** 2 - xs ** 2 + (Y + a) ** 2 - (ys + a) ** 2) / (2.0 * dx)
    R = np.hypot(xs - xc, ys + a)
    between = (np.minimum(X, xs) <= xc) & (xc <= np.maximum(X, xs)) & (dx != 0)
    return np.where(between, R - a, np.maximum(Y, ys))


def r1a_order(errors_by_h: dict) -> list[float]:
    """Observed orders from the maximum errors on the nodes of the coarsest grid (h, h/2, h/4)."""
    hs = sorted(errors_by_h, reverse=True)
    coarse = hs[0]
    emax = []
    for h in hs:
        vals = []
        for case_c, case_h in zip(errors_by_h[coarse], errors_by_h[h]):
            key = {(round(a, 6), round(b, 6)) for a, b in zip(case_c["x"], case_c["y"])}
            sel = np.array([(round(a, 6), round(b, 6)) in key for a, b in zip(case_h["x"], case_h["y"])])
            vals.append(case_h["rel_error"][sel].max())
        emax.append(max(vals))
    return [math.log2(emax[q] / emax[q + 1]) for q in range(len(emax) - 1)], emax


def r1b_case(h: float = 0.1, backend: str = "auto", solver: str = "eikonal"):
    """200 m/s over 600 m/s, interface at 5 m; source and receivers on the top row."""
    v1, v2, zi = 200.0, 600.0, 5.0
    nx, ny = int(round(100.0 / h)), int(round(20.0 / h))
    y = (np.arange(ny) + 1.0) * h
    s = np.where(y < zi - 1e-9, 1 / v1, np.where(y > zi + 1e-9, 1 / v2, 0.5 * (1 / v1 + 1 / v2)))
    s = np.repeat(s[:, None], nx, axis=1)
    soil = np.ones((ny, nx), bool)
    xs, ys = 10.0, h
    rx = np.arange(12.0, 100.0 - 2.0, 1.0)
    ry = np.full(rx.size, h)
    if solver == "graph":
        tt = eikonal.graph_solve(s, soil, h, [(xs, ys)])
    else:
        tt = eikonal.solve(s, soil, h, [(xs, ys)], backend=backend)
    t = tt.at(0, rx, ry)
    dist = np.abs(rx - xs)
    H = zi - ys
    ic = math.asin(v1 / v2)
    ta = np.minimum(dist / v1, dist / v2 + 2 * H * math.cos(ic) / v1)
    return {"offset": dist, "rel_error": np.abs(t - ta) / ta, "abs_error_s": np.abs(t - ta)}


def staircase_plane(angle_deg: float, h: float = 0.1, nx_m: float = 60.0, ny_m: float = 30.0):
    """Soil below ``y = 5 + tan(angle) (x - 5)`` as a staircase mask; surface nodes per column."""
    nx, ny = int(round(nx_m / h)), int(round(ny_m / h))
    x = (np.arange(nx) + 1.0) * h
    y = (np.arange(ny) + 1.0) * h
    surf = 5.0 + math.tan(math.radians(angle_deg)) * (x - 5.0)
    soil = y[:, None] >= surf[None, :] - 1e-9
    return soil, x, y


def r1c_case(angle_deg: float, h: float = 0.1, backend: str = "auto", solver: str = "eikonal", skin: bool = True):
    """Homogeneous 300 m/s below an inclined plane; source and receivers on surface nodes; errors at >= 2 m."""
    v = 300.0
    span = 60.0 if angle_deg <= 30 else 40.0
    soil, x, y = staircase_plane(angle_deg, h, nx_m=span + 10.0, ny_m=span + 15.0)
    top = np.argmax(soil, axis=0)
    has = soil.any(axis=0)
    cols = np.nonzero(has & (x >= 5.0) & (x <= span) & (top < soil.shape[0] - 20))[0]
    i_src = cols[0] + int(round(5.0 / h))
    xs, ys = x[i_src], y[top[i_src]]
    rec_cols = cols[::max(1, int(round(0.5 / h)))]
    rx, ry = x[rec_cols], y[top[rec_cols]]
    s = np.full(soil.shape, 1.0 / v)
    if solver == "graph":
        tt = eikonal.graph_solve(s, soil, h, [(xs, ys)], skin=skin)
    else:
        tt = eikonal.solve(s, soil, h, [(xs, ys)], backend=backend, skin=skin)
    t = tt.at(0, rx, ry)
    dist = np.hypot(rx - xs, ry - ys)
    m = dist >= 2.0
    return {"distance": dist[m], "rel_error": np.abs(t[m] - dist[m] / v) / (dist[m] / v),
            "abs_error_s": np.abs(t[m] - dist[m] / v)}
