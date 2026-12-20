"""Factored eikonal solver by fast sweeping (contract section 4).

``T = T0 * tau`` with ``T0 = s_src * |x - x_src|``.  The same discrete scheme is
implemented twice: a NumPy kernel that handles several sources at once and a C
kernel (``_eikonal.c``).  Both sweep anti-diagonal by anti-diagonal and update the
nodes of one anti-diagonal from the values at its start (a buffer), so with
``batch = 1`` they give bitwise equal times per source.  With a larger batch the
NumPy kernel tests convergence for the whole batch, and ``tau`` may differ from
the C kernel in the last digits (at most about 3e-12).

Grid convention: arrays are ``[y, x]``; node ``(j, i)`` (0-based) lies at
``x = (i + 1) dh``, ``y = (j + 1) dh``.
"""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

R0_NODES = 2.0
SWEEPS = ((1, 1), (-1, 1), (1, -1), (-1, -1))
PAD = 2
STALL_SETS = 5   # stop a stage when its change has not reached a new minimum for this many sets


class EikonalError(ValueError):
    """Raised for an invalid solver input."""


def node_index(coordinate_m: float, dh: float) -> int:
    """0-based node of a coordinate, the program's ``iround(x / DH)`` minus one."""
    return int(math.floor(coordinate_m / dh + 0.5)) - 1


@dataclass
class TravelTimes:
    """Solution for a set of sources on one grid."""

    tau: np.ndarray          # [nsrc, ny, nx], inf on air nodes
    sources: np.ndarray      # [nsrc, 2] exact (x, y) in m
    s_src: np.ndarray        # [nsrc] slowness at the source node
    soil: np.ndarray         # [ny, nx] bool, propagation domain (soil, plus skin nodes with surface_skin)
    dh: float
    sets: list               # sweep sets per source (or per batch) used
    backend: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.soil.shape

    def t0(self, k: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = x - self.sources[k, 0]
        dy = y - self.sources[k, 1]
        return self.s_src[k] * np.sqrt(dx * dx + dy * dy)

    def field(self, k: int) -> np.ndarray:
        """Travel time of source ``k`` on all nodes (inf in air)."""
        ny, nx = self.shape
        x = (np.arange(nx) + 1.0) * self.dh
        y = (np.arange(ny) + 1.0) * self.dh
        return self.tau[k] * self.t0(k, x[None, :], y[:, None])

    def tau_at(self, k: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """``tau`` interpolated bilinearly over the domain nodes (``soil``) of each point's cell."""
        return interpolate_soil(self.tau[k], self.soil, self.dh, x, y)

    def at(self, k: int, x, y) -> np.ndarray:
        """Travel time of source ``k`` at exact points (bilinear ``tau`` times exact ``T0``)."""
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        tau = self.tau_at(k, x, y)
        return tau * self.t0(k, x, y)


def interpolate_soil(values: np.ndarray, soil: np.ndarray, dh: float, x, y) -> np.ndarray:
    """Bilinear interpolation over the finite soil corners of each point's cell."""
    ny, nx = soil.shape
    fi = np.asarray(x, float) / dh - 1.0
    fj = np.asarray(y, float) / dh - 1.0
    i0 = np.clip(np.floor(fi).astype(int), 0, nx - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, ny - 2)
    wx = np.clip(fi - i0, 0.0, 1.0)
    wy = np.clip(fj - j0, 0.0, 1.0)
    acc = np.zeros(fi.shape)
    wsum = np.zeros(fi.shape)
    for dj, di, w in ((0, 0, (1 - wx) * (1 - wy)), (0, 1, wx * (1 - wy)), (1, 0, (1 - wx) * wy), (1, 1, wx * wy)):
        v = values[j0 + dj, i0 + di]
        ok = soil[j0 + dj, i0 + di] & np.isfinite(v)
        acc += np.where(ok, w * np.where(ok, v, 0.0), 0.0)
        wsum += np.where(ok, w, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wsum > 0, acc / np.where(wsum > 0, wsum, 1.0), np.inf)


def surface_skin(slowness: np.ndarray, soil: np.ndarray):
    """Propagation domain = soil plus one layer of air nodes (4-neighbour dilation).

    In the FWI the staircase surface lies half a node above the first soil node
    (``docs/sh_topo_fs_01_contract.md`` section 4).  Without this layer every
    surface node only sees one-sided updates and slopes that are not 0 or 45 degrees
    accumulate a staircase error.  A skin node gets the mean slowness of its soil
    4-neighbours.  The model is never changed there.
    """
    soil = np.asarray(soil, bool)
    s = np.asarray(slowness, float)
    ps = np.pad(soil, 1, constant_values=False)
    pv = np.pad(np.where(soil, s, 0.0), 1)
    ny, nx = soil.shape
    count = np.zeros((ny, nx))
    total = np.zeros((ny, nx))
    for dj, di in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        m = ps[1 + dj:1 + dj + ny, 1 + di:1 + di + nx]
        count += m
        total += pv[1 + dj:1 + dj + ny, 1 + di:1 + di + nx]
    skin = ~soil & (count > 0)
    domain = soil | skin
    s_ext = np.where(soil, s, np.where(skin, total / np.where(count > 0, count, 1.0), 1.0))
    return s_ext, domain


def _prepare(slowness, soil, dh, sources):
    s = np.asarray(slowness, float)
    soil = np.asarray(soil, bool)
    if s.ndim != 2 or s.shape != soil.shape:
        raise EikonalError("slowness and soil mask must be 2-D arrays of the same shape")
    if dh <= 0:
        raise EikonalError("dh must be positive")
    if not np.all(np.isfinite(s[soil])) or np.any(s[soil] <= 0):
        raise EikonalError("slowness must be finite and positive on soil nodes")
    src = np.asarray(sources, float).reshape(-1, 2)
    ny, nx = s.shape
    s_src = np.empty(len(src))
    for k, (xs, ys) in enumerate(src):
        i, j = node_index(xs, dh), node_index(ys, dh)
        if not (0 <= i < nx and 0 <= j < ny) or not soil[j, i]:
            raise EikonalError(f"source {k + 1} at ({xs}, {ys}) m is not on a soil node")
        s_src[k] = s[j, i]
    return s, soil, src, s_src


# ---------------------------------------------------------------------------
# NumPy kernel
# ---------------------------------------------------------------------------


def boundary_nodes(soil: np.ndarray) -> np.ndarray:
    """Soil nodes with an axis neighbour in air or outside the grid (they also use the diagonal frame)."""
    p = np.pad(soil, 1, constant_values=False)
    inner = p[1:-1, :-2] & p[1:-1, 2:] & p[:-2, 1:-1] & p[2:, 1:-1]
    return soil & ~inner


def _diagonals(soil_upd: np.ndarray):
    """Flat padded indices of updatable nodes per anti-diagonal, per sweep."""
    ny, nx = soil_upd.shape
    pnx = nx + 2 * PAD
    result = []
    for di, dj in SWEEPS:
        lists = []
        for d in range(nx + ny - 1):
            ip = np.arange(max(0, d - (ny - 1)), min(nx - 1, d) + 1)
            jp = d - ip
            i = ip if di > 0 else nx - 1 - ip
            j = jp if dj > 0 else ny - 1 - jp
            keep = soil_upd[j, i]
            if keep.any():
                lists.append(((j[keep] + PAD) * pnx + (i[keep] + PAD)).astype(np.intp))
        result.append(lists)
    return result


def _numpy_solve(s, soil, dh, src, s_src, order, tol, max_sets, batch):
    ny, nx = s.shape
    pnx, pny = nx + 2 * PAD, ny + 2 * PAD
    x = (np.arange(nx) + 1.0) * dh
    y = (np.arange(ny) + 1.0) * dh
    sp = np.zeros((pny, pnx))
    sp[PAD:-PAD, PAD:-PAD] = s
    sp = sp.ravel()
    tau_all = np.full((len(src), ny, nx), np.inf)
    sets_used = []
    r0 = R0_NODES * dh
    for b0 in range(0, len(src), batch):
        bs = src[b0:b0 + batch]
        nb = len(bs)
        T0 = np.full((nb, pny, pnx), np.inf)  # pads: T = tau * T0 = inf
        T0x = np.zeros((nb, pny, pnx))
        T0y = np.zeros((nb, pny, pnx))
        tau = np.full((nb, pny, pnx), np.inf)
        fixed_any = np.zeros((ny, nx), bool)
        fixed = []
        for q, (xs, ys) in enumerate(bs):
            dx = x[None, :] - xs
            dy = y[:, None] - ys
            r = np.sqrt(dx * dx + dy * dy)
            ss = s_src[b0 + q]
            T0[q, PAD:-PAD, PAD:-PAD] = ss * r
            with np.errstate(invalid="ignore", divide="ignore"):
                T0x[q, PAD:-PAD, PAD:-PAD] = np.where(r > 0, ss * dx / np.where(r > 0, r, 1.0), 0.0)
                T0y[q, PAD:-PAD, PAD:-PAD] = np.where(r > 0, ss * dy / np.where(r > 0, r, 1.0), 0.0)
            f = soil & (r <= r0 * (1 + 1e-12))
            fixed.append(f)
            fixed_any |= f
            inner = tau[q, PAD:-PAD, PAD:-PAD]
            inner[f] = 0.5 * (ss + s[f]) / ss   # straight path, trapezoidal slowness
        # nodes fixed for one source are still updated for the others: mask per source
        upd_mask = np.ones((nb, pny * pnx), bool)
        for q in range(nb):
            fp = np.zeros((pny, pnx), bool)
            fp[PAD:-PAD, PAD:-PAD] = fixed[q]
            upd_mask[q] = ~fp.ravel()
        T0, T0x, T0y, tau = (a.reshape(nb, -1) for a in (T0, T0x, T0y, tau))
        diags = _diagonals(soil)
        bndp = np.zeros((pny, pnx), bool)
        bndp[PAD:-PAD, PAD:-PAD] = boundary_nodes(soil)
        bndp = bndp.ravel()
        used = []
        last_delta = []
        for stage_order in ((1,) if order == 1 else (1, 2)):
            n, best, since = 0, np.inf, 0
            while True:
                n += 1
                delta = 0.0
                for lists in diags:
                    for idx in lists:
                        delta = max(delta, _numpy_update(tau, T0, T0x, T0y, sp, idx, pnx, dh, stage_order, upd_mask, bndp))
                if delta < best:
                    best, since = delta, 0
                else:
                    since += 1
                if delta < tol or n >= max_sets or since >= STALL_SETS:
                    break
            used.append(n)
            last_delta.append(delta)
        sets_used.append({"sets": used, "last_change": last_delta})
        tau_all[b0:b0 + nb] = tau.reshape(nb, pny, pnx)[:, PAD:-PAD, PAD:-PAD]
    tau_all[:, ~soil] = np.inf
    return tau_all, sets_used


def _axis(tau, T, idx, step, stage_order):
    tm, tp = T[:, idx - step], T[:, idx + step]
    use_m = tm <= tp
    ta_T = np.where(use_m, tm, tp)
    has = np.isfinite(ta_T)
    sig = np.where(use_m, 1.0, -1.0)
    ta = np.where(use_m, tau[:, idx - step], tau[:, idx + step])
    if stage_order == 2:
        taa_T = np.where(use_m, T[:, idx - 2 * step], T[:, idx + 2 * step])
        taa = np.where(use_m, tau[:, idx - 2 * step], tau[:, idx + 2 * step])
        ok2 = np.isfinite(taa_T) & (taa_T <= ta_T)
    else:
        ok2 = np.zeros(has.shape, bool)
        taa = ta
    return has, sig, ta, taa, ok2


def _frame(h1, s1, c1, t1, h2, s2, c2, t2, d1, d2, t0, s, h):
    """Smallest valid candidate of one frame (same operations, same order as the C kernel)."""
    a1 = d1 + s1 * c1 * t0 / h
    b1 = s1 * t0 * t1 / h
    a2 = d2 + s2 * c2 * t0 / h
    b2 = s2 * t0 * t2 / h
    cand = np.full(t0.shape, np.inf)
    A = a1 * a1 + a2 * a2
    B = a1 * b1 + a2 * b2
    C = b1 * b1 + b2 * b2 - s * s
    disc = B * B - A * C
    tq = (B + np.sqrt(np.where(disc >= 0, disc, 0.0))) / A
    v2 = h1 & h2 & (disc >= 0) & (s1 * (a1 * tq - b1) >= 0) & (s2 * (a2 * tq - b2) >= 0)
    cand = np.where(v2, tq, cand)
    q1 = (b1 + s1 * s) / a1
    q2 = (b2 + s2 * s) / a2
    cand = np.where(h1 & (q1 < cand), q1, cand)
    cand = np.where(h2 & (q2 < cand), q2, cand)
    return cand


def _coeffs(tau, T, idx, step, stage_order):
    has, sig, ta, taa, ok2 = _axis(tau, T, idx, step, stage_order)
    c = np.where(ok2, 1.5, 1.0)
    t = np.where(ok2, (4.0 * ta - taa) * 0.5, ta)
    return has, sig, c, t


def _numpy_update(tau, T0, T0x, T0y, sp, idx, pnx, dh, stage_order, upd_mask, bndp):
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        Tview = _LazyT(tau, T0)
        t0 = T0[:, idx]
        s = sp[idx][None, :]
        hx, sx, cx, tx = _coeffs(tau, Tview, idx, 1, stage_order)
        hy, sy, cy, ty = _coeffs(tau, Tview, idx, pnx, stage_order)
        cand = _frame(hx, sx, cx, tx, hy, sy, cy, ty, T0x[:, idx], T0y[:, idx], t0, s, dh)
        b = bndp[idx]
        if b.any():
            ib = idx[b]
            tb = t0[:, b]
            hu, su, cu, tu = _coeffs(tau, Tview, ib, pnx + 1, 1)
            hw, sw, cw, tw = _coeffs(tau, Tview, ib, -(pnx - 1), 1)
            rs2 = 1.0 / np.sqrt(2.0)
            d1 = (T0x[:, ib] + T0y[:, ib]) * rs2
            d2 = (T0x[:, ib] - T0y[:, ib]) * rs2
            cr = _frame(hu, su, cu, tu, hw, sw, cw, tw, d1, d2, tb, s[:, b], dh * np.sqrt(2.0))
            cb = cand[:, b]
            cb = np.where(cr < cb, cr, cb)
            ct = _triangles(Tview, ib, pnx, s[:, b], dh) / tb
            cand[:, b] = np.where(ct < cb, ct, cb)
        old = tau[:, idx]
        if stage_order == 1:
            new = np.where(cand < old, cand, old)
        else:
            new = np.where(np.isfinite(cand), cand, old)
        new = np.where(upd_mask[:, idx], new, old)
        tau[:, idx] = new
        both_finite = np.isfinite(new) & np.isfinite(old)
        d = np.abs(new - old)
        if np.any(np.isfinite(new) & ~np.isfinite(old)):
            return np.inf
        return float(d[both_finite].max()) if both_finite.any() else 0.0


def _triangles(Tview, ib, pnx, s, h):
    """Unfactored first-order update from the 8 triangles (same operations and order as C)."""
    rs2 = 1.0 / np.sqrt(2.0)
    best = np.full((Tview.tau.shape[0], ib.size), np.inf)
    for a, p in ((1, pnx), (1, -pnx), (-1, -pnx), (-1, pnx), (pnx, -1), (pnx, 1), (-pnx, 1), (-pnx, -1)):
        ta = Tview[:, ib + a]
        tb = Tview[:, ib + a + p]
        ok = np.isfinite(ta) & np.isfinite(tb)
        dl = tb - ta
        q = -dl / (s * h)
        ok &= (q > 0.0) & (q < rs2)
        lam = q / np.sqrt(1.0 - q * q)
        c = ta + lam * dl + s * h * np.sqrt(1.0 + lam * lam)
        c = np.where(ok, c, np.inf)
        best = np.where(c < best, c, best)
    return best


class _LazyT:
    """``T[:, k]`` = ``tau[:, k] * T0[:, k]`` for fancy indices, without a full product."""

    def __init__(self, tau, T0):
        self.tau, self.T0 = tau, T0

    def __getitem__(self, key):
        return self.tau[key] * self.T0[key]


# ---------------------------------------------------------------------------
# C kernel
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
_C_SOURCE = _HERE / "_eikonal.c"


def _library_path() -> Path:
    override = os.environ.get("DENISE_TOMO_KERNEL")
    if override:
        return Path(override)
    suffix = ".dll" if os.name == "nt" else ".so"
    return _HERE / f"_eikonal{suffix}"


def build_kernel(compiler: str | None = None) -> Path:
    """Compile the C kernel next to this module; returns the library path."""
    cc = compiler or os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise EikonalError("no C compiler found (set CC); the NumPy kernel stays in use")
    target = _library_path()
    cmd = [cc, "-O2", "-ffp-contract=off", "-fPIC", "-shared", "-std=c99", "-o", str(target), str(_C_SOURCE), "-lm"]
    subprocess.run(cmd, check=True)
    return target


_LIB = None


def c_kernel():
    """The loaded C kernel, or None if it is not built."""
    global _LIB
    if _LIB is not None:
        return _LIB
    path = _library_path()
    if not path.exists():
        return None
    lib = ctypes.CDLL(str(path))
    fn = lib.s6_eikonal
    dp = ctypes.POINTER(ctypes.c_double)
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, dp, ctypes.POINTER(ctypes.c_ubyte),
                   ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double,
                   ctypes.c_int, ctypes.c_int, dp, ctypes.POINTER(ctypes.c_int), dp]
    fn.restype = ctypes.c_int
    _LIB = fn
    return fn


def _c_solve(fn, s, soil, dh, src, s_src, order, tol, max_sets):
    ny, nx = s.shape
    sc = np.ascontiguousarray(s, dtype=np.float64)
    mc = np.ascontiguousarray(soil, dtype=np.uint8)
    tau_all = np.empty((len(src), ny, nx))
    sets_used = []
    dp = ctypes.POINTER(ctypes.c_double)
    for k, (xs, ys) in enumerate(src):
        out = np.empty((ny, nx))
        sets = (ctypes.c_int * 2)()
        last = (ctypes.c_double * 2)()
        rc = fn(nx, ny, dh, sc.ctypes.data_as(dp), mc.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
                float(xs), float(ys), float(s_src[k]), order, tol, max_sets, STALL_SETS,
                out.ctypes.data_as(dp), sets, last)
        if rc != 0:
            raise EikonalError(f"C kernel failed with code {rc} for source {k + 1}")
        tau_all[k] = out
        nst = 2 if order == 2 else 1
        sets_used.append({"sets": [sets[i] for i in range(nst)], "last_change": [last[i] for i in range(nst)]})
    return tau_all, sets_used


def solve(slowness, soil, dh, sources, *, order: int = 2, tol: float = 1e-12, max_sets: int = 200,
          backend: str = "auto", batch: int = 16, skin: bool = False) -> TravelTimes:
    """First-arrival times of every source on every node of the domain (soil, plus the skin if ``skin``)."""
    if order not in (1, 2):
        raise EikonalError("order must be 1 or 2")
    _, soil0, _, _ = _prepare(slowness, soil, dh, sources)
    if skin:
        slowness, soil = surface_skin(slowness, soil0)
    s, soil, src, s_src = _prepare(slowness, soil, dh, sources)
    fn = c_kernel() if backend in ("auto", "c") else None
    if backend == "c" and fn is None:
        raise EikonalError("C kernel requested but not built (python -m tools.denise_tomo kernel)")
    if fn is not None:
        tau, sets = _c_solve(fn, s, soil, dh, src, s_src, order, tol, max_sets)
        name = "c"
    else:
        tau, sets = _numpy_solve(s, soil, dh, src, s_src, order, tol, max_sets, batch)
        name = "numpy"
    tau[:, ~soil] = np.inf
    return TravelTimes(tau=tau, sources=src, s_src=s_src, soil=soil, dh=float(dh), sets=sets, backend=name)


# ---------------------------------------------------------------------------
# Graph solver (comparison only)
# ---------------------------------------------------------------------------

_GRAPH_NB = ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1))


def graph_solve(slowness, soil, dh, sources, *, skin: bool = False) -> TravelTimes:
    """Shortest paths over 16 neighbours (Dijkstra); comparison only, not a contract solver."""
    import scipy.sparse as sparse
    from scipy.sparse.csgraph import dijkstra

    _, soil0, _, _ = _prepare(slowness, soil, dh, sources)
    if skin:
        slowness, soil = surface_skin(slowness, soil0)
    s, soil, src, s_src = _prepare(slowness, soil, dh, sources)
    ny, nx = s.shape
    idx = -np.ones((ny, nx), int)
    idx[soil] = np.arange(int(soil.sum()))
    jj, ii = np.nonzero(soil)
    rows, cols, w = [], [], []
    for dj, di in _GRAPH_NB:
        j2, i2 = jj + dj, ii + di
        ok = (j2 >= 0) & (j2 < ny) & (i2 >= 0) & (i2 < nx)
        ok[ok] &= soil[j2[ok], i2[ok]]
        rows.append(idx[jj[ok], ii[ok]])
        cols.append(idx[j2[ok], i2[ok]])
        w.append(dh * math.hypot(dj, di) * 0.5 * (s[jj[ok], ii[ok]] + s[j2[ok], i2[ok]]))
    n = int(soil.sum())
    graph = sparse.csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    nodes = [idx[node_index(ys, dh), node_index(xs, dh)] for xs, ys in src]
    dist = dijkstra(graph, directed=False, indices=nodes)
    x = (np.arange(nx) + 1.0) * dh
    y = (np.arange(ny) + 1.0) * dh
    tau = np.full((len(src), ny, nx), np.inf)
    for k, (xs, ys) in enumerate(src):
        t0 = s_src[k] * np.sqrt((x[None, :] - xs) ** 2 + (y[:, None] - ys) ** 2)
        full = np.full((ny, nx), np.inf)
        full[soil] = dist[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            tau[k] = np.where(t0 > 0, full / np.where(t0 > 0, t0, 1.0), 1.0)
    tau[:, ~soil] = np.inf
    return TravelTimes(tau=tau, sources=src, s_src=s_src, soil=soil, dh=float(dh), sets=[], backend="graph")
