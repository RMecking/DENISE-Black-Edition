"""Rays along -grad T and the travel-time sensitivity on a coarse grid (contract section 5).

All rays of one shot are traced together.  A step of ``dh / 2`` goes along
``-grad T`` (bilinear over the propagation domain: soil nodes, plus skin nodes
when ``surface_skin`` is on); if it would leave that domain or not lower ``T``,
the ray moves to the domain neighbour (8 neighbours) of its nearest node with
the smallest ``T``.  The model itself changes on soil nodes only.  Within ``r0`` of the source a straight segment ends it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sparse

from .eikonal import R0_NODES, TravelTimes, interpolate_soil, node_index


@dataclass(frozen=True)
class CoarseGrid:
    """Bilinear coarse grid; node ``(ky, kx)`` at fine 0-based index ``(ky c, kx c)``."""

    nx: int
    ny: int
    dh: float
    cell_m: float

    @property
    def c(self) -> float:
        return self.cell_m / self.dh

    @property
    def ncx(self) -> int:
        return int(np.ceil((self.nx - 1) / self.c)) + 1

    @property
    def ncy(self) -> int:
        return int(np.ceil((self.ny - 1) / self.c)) + 1

    @property
    def size(self) -> int:
        return self.ncx * self.ncy

    def weights(self, x, y):
        """Four coarse node indices and bilinear weights at exact points (m)."""
        u = (np.asarray(x, float) / self.dh - 1.0) / self.c
        w = (np.asarray(y, float) / self.dh - 1.0) / self.c
        kx = np.clip(np.floor(u).astype(int), 0, self.ncx - 2)
        ky = np.clip(np.floor(w).astype(int), 0, self.ncy - 2)
        fx = np.clip(u - kx, 0.0, 1.0)
        fy = np.clip(w - ky, 0.0, 1.0)
        idx = np.stack([ky * self.ncx + kx, ky * self.ncx + kx + 1, (ky + 1) * self.ncx + kx, (ky + 1) * self.ncx + kx + 1], -1)
        wts = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], -1)
        return idx, wts

    def to_fine(self, values: np.ndarray) -> np.ndarray:
        """Bilinear interpolation of coarse node values to every fine node ``[ny, nx]``."""
        x = (np.arange(self.nx) + 1.0) * self.dh
        y = (np.arange(self.ny) + 1.0) * self.dh
        X, Y = np.meshgrid(x, y)
        idx, wts = self.weights(X.ravel(), Y.ravel())
        return (np.asarray(values)[idx] * wts).sum(-1).reshape(self.ny, self.nx)

    def node_xy(self):
        kx, ky = np.meshgrid(np.arange(self.ncx), np.arange(self.ncy))
        return ((kx * self.c + 1.0) * self.dh).ravel(), ((ky * self.c + 1.0) * self.dh).ravel()


def _gradient(T: np.ndarray, soil: np.ndarray, dh: float):
    """Node gradient of T: central where both neighbours are valid, else one-sided."""
    ok = soil & np.isfinite(T)
    g = []
    for axis in (1, 0):
        Tp = np.roll(T, -1, axis)
        Tm = np.roll(T, 1, axis)
        okp = np.roll(ok, -1, axis)
        okm = np.roll(ok, 1, axis)
        if axis == 1:
            okp[:, -1] = False
            okm[:, 0] = False
        else:
            okp[-1, :] = False
            okm[0, :] = False
        with np.errstate(invalid="ignore"):
            central = (Tp - Tm) / (2 * dh)
            fwd = (Tp - T) / dh
            bwd = (T - Tm) / dh
        val = np.where(okp & okm, central, np.where(okp, fwd, np.where(okm, bwd, 0.0)))
        g.append(np.where(ok, val, np.nan))
    return g[0], g[1]


@dataclass
class RayResult:
    rows: np.ndarray          # observation index per ray
    G: sparse.csr_matrix      # [nobs, ncoarse], seconds per unit relative slowness change
    hits: np.ndarray          # [ncoarse] rays with a nonzero entry
    length_fine: np.ndarray   # [ny, nx] ray length per fine node (m)
    failed: int


def trace_shot(tt: TravelTimes, k: int, receivers: np.ndarray, s_start: np.ndarray, coarse: CoarseGrid,
               length_fine: np.ndarray | None = None, max_steps: int | None = None):
    """Trace the rays of shot ``k`` to ``receivers`` ([m, 2]); returns (COO parts, failed mask)."""
    soil, dh = tt.soil, tt.dh
    ny, nx = soil.shape
    T = tt.field(k)
    gx, gy = _gradient(T, soil, dh)
    src = tt.sources[k]
    r0 = R0_NODES * dh
    m = len(receivers)
    p = np.array(receivers, float).reshape(m, 2)
    active = np.ones(m, bool)
    failed = np.zeros(m, bool)
    t_cur = tt.at(k, p[:, 0], p[:, 1])
    rows_l, cols_l, vals_l = [], [], []
    if max_steps is None:
        max_steps = 8 * (nx + ny)
    nb = [(dj, di) for dj in (-1, 0, 1) for di in (-1, 0, 1) if dj or di]

    def record(ids, a, b):
        seg = b - a
        length = np.hypot(seg[:, 0], seg[:, 1])
        mid = 0.5 * (a + b)
        s_mid = interpolate_soil(s_start, soil, dh, mid[:, 0], mid[:, 1])
        s_mid = np.where(np.isfinite(s_mid), s_mid, s_start[np.clip(np.floor(mid[:, 1] / dh + 0.5).astype(int) - 1, 0, ny - 1),
                                                             np.clip(np.floor(mid[:, 0] / dh + 0.5).astype(int) - 1, 0, nx - 1)])
        idx, wts = coarse.weights(mid[:, 0], mid[:, 1])
        rows_l.append(np.repeat(ids, 4))
        cols_l.append(idx.ravel())
        vals_l.append((wts * (length * s_mid)[:, None]).ravel())
        if length_fine is not None:
            ii = np.clip(np.floor(mid[:, 0] / dh + 0.5).astype(int) - 1, 0, nx - 1)
            jj = np.clip(np.floor(mid[:, 1] / dh + 0.5).astype(int) - 1, 0, ny - 1)
            np.add.at(length_fine, (jj, ii), length)

    for _ in range(max_steps):
        ids = np.nonzero(active)[0]
        if ids.size == 0:
            break
        pa = p[ids]
        dist = np.hypot(pa[:, 0] - src[0], pa[:, 1] - src[1])
        end = dist <= r0
        if end.any():
            e = ids[end]
            record(e, p[e], np.broadcast_to(src, (e.size, 2)).copy())
            active[e] = False
        ids = ids[~end]
        if ids.size == 0:
            continue
        pa = p[ids]
        dist = dist[~end]
        g1 = interpolate_soil(gx, soil, dh, pa[:, 0], pa[:, 1])
        g2 = interpolate_soil(gy, soil, dh, pa[:, 0], pa[:, 1])
        gn = np.hypot(g1, g2)
        good = np.isfinite(gn) & (gn > 0)
        step = np.minimum(0.5 * dh, dist)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = pa - (step / np.where(good, gn, 1.0))[:, None] * np.stack([g1, g2], -1)
        qi = np.floor(q[:, 0] / dh + 0.5).astype(int) - 1
        qj = np.floor(q[:, 1] / dh + 0.5).astype(int) - 1
        inside = (qi >= 0) & (qi < nx) & (qj >= 0) & (qj < ny)
        good &= inside
        good[good] &= soil[qj[good], qi[good]]
        tq = np.full(ids.size, np.inf)
        if good.any():
            tq[good] = tt.at(k, q[good, 0], q[good, 1])
        good &= tq < t_cur[ids]
        bad = ~good
        if bad.any():
            pi = np.floor(pa[bad, 0] / dh + 0.5).astype(int) - 1
            pj = np.floor(pa[bad, 1] / dh + 0.5).astype(int) - 1
            best_t = np.full(pi.size, np.inf)
            best = np.zeros((pi.size, 2))
            for dj, di in nb:
                ci, cj = pi + di, pj + dj
                ok = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
                tc = np.full(pi.size, np.inf)
                tc[ok] = np.where(soil[cj[ok], ci[ok]], T[cj[ok], ci[ok]], np.inf)
                upd = tc < best_t
                best_t = np.where(upd, tc, best_t)
                best[upd] = np.stack([(ci[upd] + 1.0) * dh, (cj[upd] + 1.0) * dh], -1)
            stuck = ~(best_t < t_cur[ids[bad]])
            q[bad] = best
            tq[bad] = best_t
            if stuck.any():
                sid = ids[bad][stuck]
                failed[sid] = True
                active[sid] = False
                keep = np.ones(ids.size, bool)
                keep[np.nonzero(bad)[0][stuck]] = False
                ids, pa, q, tq = ids[keep], pa[keep], q[keep], tq[keep]
        if ids.size:
            record(ids, pa, q)
            p[ids] = q
            t_cur[ids] = tq
    failed |= active
    return (np.concatenate(rows_l) if rows_l else np.zeros(0, int),
            np.concatenate(cols_l) if cols_l else np.zeros(0, int),
            np.concatenate(vals_l) if vals_l else np.zeros(0)), failed


def sensitivity(tt: TravelTimes, obs_shot: np.ndarray, obs_rec: np.ndarray, receivers_xy: np.ndarray,
                s_start: np.ndarray, coarse: CoarseGrid) -> RayResult:
    """Sensitivity matrix for observations (shot ``obs_shot[n]``, receiver ``obs_rec[n]``, 0-based)."""
    ny, nx = tt.soil.shape
    length_fine = np.zeros((ny, nx))
    R, C, V = [], [], []
    failed_total = 0
    for k in np.unique(obs_shot):
        sel = np.nonzero(obs_shot == k)[0]
        (r, c, v), failed = trace_shot(tt, int(k), receivers_xy[obs_rec[sel]], s_start, coarse, length_fine)
        R.append(sel[r] if r.size else r)
        C.append(c)
        V.append(v)
        failed_total += int(failed.sum())
        if failed.any():
            # a failed ray contributes nothing
            bad = set(sel[failed].tolist())
            keep = np.array([x not in bad for x in R[-1]], bool) if R[-1].size else np.zeros(0, bool)
            R[-1], C[-1], V[-1] = R[-1][keep], C[-1][keep], V[-1][keep]
    G = sparse.coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
                          shape=(len(obs_shot), coarse.size)).tocsr()
    G.sum_duplicates()
    G.eliminate_zeros()
    hits = np.bincount(G.indices, minlength=coarse.size)
    return RayResult(rows=np.arange(len(obs_shot)), G=G, hits=hits, length_fine=length_fine, failed=failed_total)
