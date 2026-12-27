"""Decks and an independent reference for the P6-C1-VORWAERTS-01 tests
(docs/p6_c1_vorwaerts_01_contract.md).

``Reference`` is the numpy prototype of the operator: dense one-dimensional
matrices (stored sparse), the strain as the explicit weighted transpose of the momentum
operator (the program uses the SBP identities instead), truncated in x.
Arrays are [row, column], 0-based; model arrays are [column, row] as in the
model files.
"""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import numpy as np

from tests.cases.homogeneous_psv import HomogeneousPSVConfig, _parameter_lines
from tests.utilities.psv_p3_records import KNOWN, records_text

SBP_SOURCE = "src/PSV/psv_topo_c1_sbp.c"
C1, C2 = 9.0 / 8.0, -1.0 / 24.0
INTERPOLATION = (-1.0 / 16.0, 9.0 / 16.0, 9.0 / 16.0, -1.0 / 16.0)
STAGE = dict(PRO=0.0, TIME_FILT=0, FC_START=0.0, FC_END=0.0, ORDER=0, TIMEWIN=0, GAMMA=0.0, TWLENGTH_MINUS=0.0,
             TWLENGTH_PLUS=0.0, INV_VP_ITER=0, INV_VS_ITER=0, INV_RHO_ITER=1000, INV_QS_ITER=1000, SPATFILTER=0,
             WD_DAMP=0.0, WD_DAMP1=0.0, EPRECOND=0, LNORM=2, ROWI=0, INV_STF=0, OFFSETC_STF=0.0, EPS_STF=0.0,
             NORMALIZE=0, OFFSET_MUTE=0, OFFSETC=0.0, SCALERHO=1.0, SCALEQS=1.0, ENV=0, GAMMA_GRAV=0.0, N_ORDER=0)


# -- deck -----------------------------------------------------------------------

def write_deck(root: Path, *, nx: int, ny: int, dh: float, time: float, dt: float,
               vp: np.ndarray, vs: np.ndarray, rho: np.ndarray, profile, sources, receivers,
               strip: float = 0.0, sponge_w: float = 0.0, sponge_rate: float = 0.0,
               topo: int = 1, records: bool = True, stages=(), depth: int | None = None, **overrides) -> Path:
    """``profile``: sequence of (x, h); ``sources``: (x, y, fc[, type[, angle[, amplitude[, shift]]]]);
    ``depth``: record 207, None leaves it out;
    ``stages``: workflow rows as changes to ``STAGE``; returns the root."""
    for name in ("model", "su", "log", "topo", "jacobian"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for name, values in (("vp", vp), ("vs", vs), ("rho", rho)):
        np.broadcast_to(np.asarray(values, "<f4"), (nx, ny)).astype("<f4").tofile(root / "model" / f"m.{name}")
    (root / "topo/profile.txt").write_text(
        "# x [m]  height [m]\n" + "".join(f"{x:.12g} {h:.12g}\n" for x, h in profile), encoding="ascii")
    (root / "source.dat").write_text(f"{len(sources)}\n" + "".join(
        f"{x:.9g} 0.0 {y:.9g} {shift} {fc:.9g} {amplitude} {angle} {kind}\n"
        for x, y, fc, kind, angle, amplitude, shift in map(full_source, sources)), encoding="ascii")
    (root / "receiver.dat").write_text("".join(f"{x:.12g} {y:.12g}\n" for x, y in receivers), encoding="ascii")
    config = HomogeneousPSVConfig(nx=nx, ny=ny, dh_m=dh, time_s=time, dt_s=dt, fd_order=4, max_relative_error=0,
                                  absorbing_width_gridpoints=0)
    fixed = {"MFILE": "model/m", "SEIS_FORMAT": 1, "SEIS_FILE_VX": "su/vx.su", "SEIS_FILE_VY": "su/vy.su",
             "SOURCE_FILE": "source.dat", "REC_FILE": "receiver"}
    lines = []
    for line in _parameter_lines(config, 1, 1):
        name = line.split(" =")[0]
        value = overrides.pop(name, fixed.get(name))
        # the deck reader drops the first character of a line: a name needs two
        lines.append(line if value is None else f"{name if len(name) > 1 else 2 * name} ={value}")
    names = {name for name, _ in KNOWN.values()}
    known = {k: overrides.pop(k) for k in list(overrides) if k in names}
    text = "".join(f"# record {k}\n{line}\n" for k, line in enumerate(lines, 1)) + records_text(**known)
    tail = {number: ("RESERVED", 0) for number in range(175, 202)}
    tail[184] = ("FLUID_CONTACT", overrides.pop("FLUID_CONTACT", 0))
    tail[200] = ("SH_TOPO_FS", overrides.pop("SH_TOPO_FS", 0))
    tail[201] = ("SH_TOPO_FS_FILE", "unused")
    tail[202] = ("PSV_TOPO_C1", topo)
    tail[203] = ("PSV_TOPO_FILE", overrides.pop("PSV_TOPO_FILE", "topo/profile.txt"))
    tail[204] = ("PSV_TOPO_STRIP", strip)
    tail[205] = ("PSV_TOPO_SPONGE_W", sponge_w)
    tail[206] = ("PSV_TOPO_SPONGE_RATE", sponge_rate)
    if depth is not None:
        tail[207] = ("PSV_TOPO_DEPTH", depth)
    if overrides:
        raise KeyError(sorted(overrides))
    if records:
        text += "".join(f"# record {k}\n{name} ={value}\n" for k, (name, value) in sorted(tail.items()))
    (root / "denise.inp").write_text(text, encoding="ascii")
    rows = [{**STAGE, **stage} for stage in stages]
    if any(set(row) != set(STAGE) for row in rows):
        raise KeyError("workflow column")
    (root / "workflow.inp").write_text("".join(
        " ".join(map(str, line)) + "\n" for line in ([STAGE] + [row.values() for row in rows])) if rows
        else "# unused in MODE 0\n", encoding="ascii")
    return root


def full_source(source) -> tuple:
    """(x, y, fc, type, angle, amplitude, time shift) with the defaults explosion, 0, 1, 0."""
    return (*source, *(1, 0.0, 1.0, 0.0)[len(source) - 3:])


def run(binary: Path, mpiexec: str, root: Path, env: dict | None = None,
        timeout: float = 900.0, ranks: int = 1) -> subprocess.CompletedProcess[str]:
    return subprocess.run([mpiexec, "--oversubscribe", "-n", str(ranks), str(binary), "denise.inp", "workflow.inp"],
                          cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=timeout, env=env)


def read_su(path: Path, samples: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.dtype([("head", "V240"), ("data", "<f4", (samples,))]))
    return raw["data"]


def read_report(path: Path) -> dict:
    """Report file of section 5: scalars, tables and the energy."""
    out: dict = {"source": [], "force": [], "receiver": [], "surface": [], "energy": []}
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("#") or line.startswith("time "):
            continue
        key, *rest = line.split()
        if isinstance(out.get(key), list):
            out[key].append([float(v) for v in rest])
        else:
            out.update({name: float(value) for name, value in zip(rest[::2], rest[1::2])})
    return {k: np.array(v) if isinstance(v, list) else v for k, v in out.items()}


# -- operators ------------------------------------------------------------------

def sbp_table(repository_root: Path) -> dict[str, np.ndarray]:
    text = (repository_root / SBP_SOURCE).read_text(encoding="ascii")
    out = {}
    for name, shape in (("WH", (4,)), ("WHH", (6,)), ("BD", (4, 6)), ("BP", (4, 6))):
        body = re.search(rf"double {name}\[.*?= \{{(.*?)\}};", text, re.S).group(1)
        out[name] = np.array([float.fromhex(v) for v in re.findall(r"-?0x[0-9a-f.]+p[+-]\d+", body)]).reshape(shape)
    return out


def sbp_matrices(table: dict[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    """D, P (n+2 -> n+1 rows), Dh, Ph and the weights for grid step 1."""
    h, hh = np.ones(n + 1), np.ones(n + 2)
    h[:4], h[-4:] = table["WH"], table["WH"][::-1]
    hh[:6], hh[-6:] = table["WHH"], table["WHH"][::-1]
    d, p = np.zeros((n + 1, n + 2)), np.zeros((n + 1, n + 2))
    for j in range(4, n - 3):
        d[j, j - 1:j + 3] = (-C2, -C1, C1, C2)
        p[j, j - 1:j + 3] = INTERPOLATION
    d[:4, :6], p[:4, :6] = table["BD"], table["BP"]
    d[-4:, -6:], p[-4:, -6:] = -table["BD"][::-1, ::-1], table["BP"][::-1, ::-1]
    b = np.zeros((n + 2, n + 1))
    b[0, 0], b[-1, -1] = -1.0, 1.0
    return dict(H=h, Hh=hh, D=d, P=p, Dh=(b - (h[:, None] * d).T) / hh[:, None], Ph=(h[:, None] * p).T / hh[:, None], B=b)


class Sparse:
    """Row-compressed matrix with ``M @ f``, ``f @ M`` and ``M.T`` for arrays."""

    __array_ufunc__ = None

    def __init__(self, dense: np.ndarray, transpose: "Sparse | None" = None):
        width = max(1, int((dense != 0).sum(1).max()))
        self.index = np.argsort(dense == 0, axis=1, kind="stable")[:, :width]
        self.value = np.take_along_axis(dense, self.index, 1)
        self.T = transpose if transpose is not None else Sparse(dense.T, self)

    def __matmul__(self, f):
        out = self.value[:, 0, None] * f[self.index[:, 0]]
        for k in range(1, self.index.shape[1]):
            out += self.value[:, k, None] * f[self.index[:, k]]
        return out

    def __rmatmul__(self, f):
        return (self.T @ f.T).T


def spline(xs: np.ndarray, ys: np.ndarray):
    """Natural cubic spline by a dense solve; returns f(x) and f'(x), constant beyond the ends."""
    n, h = len(xs), np.diff(xs)
    a, r = np.eye(n), np.zeros(n)
    for k in range(1, n - 1):
        a[k, k - 1:k + 2] = (h[k - 1], 2 * (h[k - 1] + h[k]), h[k])
        r[k] = 6 * ((ys[k + 1] - ys[k]) / h[k] - (ys[k] - ys[k - 1]) / h[k - 1])
    m = np.linalg.solve(a, r)

    def f(x):
        x = np.asarray(x, float)
        k = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, n - 2)
        u, v = (xs[k + 1] - x) / h[k], (x - xs[k]) / h[k]
        y = u * ys[k] + v * ys[k + 1] + ((u ** 3 - u) * m[k] + (v ** 3 - v) * m[k + 1]) * h[k] ** 2 / 6
        d = (ys[k + 1] - ys[k]) / h[k] + ((3 * v * v - 1) * m[k + 1] - (3 * u * u - 1) * m[k]) * h[k] / 6
        out = (x < xs[0]) | (x > xs[-1])
        return np.where(out, np.where(x < xs[0], ys[0], ys[-1]), y), np.where(out, 0.0, d)
    return f


class Reference:
    def __init__(self, table, *, nx, ny, dh, dt, vp, vs, rho, profile, strip, sponge_w, sponge_rate):
        dh, dt = float(np.float32(dh)), float(np.float32(dt))
        self.nx, self.N, self.dh, self.dt = nx, ny - 1, dh, dt
        n = self.N
        px, ph = np.array(profile, float).T
        px = px - dh
        xi, xh = np.arange(nx) * dh, (np.arange(nx) + 0.5) * dh
        height = spline(px, ph)
        inside = (px >= -1e-9 * dh) & (px <= xh[-1])
        top = max(ph[inside].max(), height(xi)[0].max(), height(xh)[0].max())
        self.surface = lambda x: (top - height(x)[0], -height(x)[1])
        (si, dsi), (sh, dsh) = self.surface(xi), self.surface(xh)
        si, sh = np.maximum(si, 0.0), np.maximum(sh, 0.0)
        ed = float(np.float32(strip)) if strip > 0 else max(24.0, 4.0 * max(si.max(), sh.max()))
        self.w = lambda e: np.where(e < ed, (1 - e / ed) ** 2 * (1 + 2 * e / ed), 0.0)
        dw = lambda e: np.where(e < ed, -6 * e / ed ** 2 * (1 - e / ed), 0.0)
        o = sbp_matrices(table, n)
        self.H, self.Hh = o["H"][:, None], o["Hh"][:, None]
        r, rh = np.arange(n + 1) * dh, np.concatenate([[0.0], (np.arange(n) + 0.5) * dh, [n * dh]])
        self.r, self.rh = r, rh
        self.P, self.Ph = o["P"], o["Ph"]
        self.Dm = (o["D"] - o["B"].T / self.H) / dh
        self.Dhm = (o["Dh"] - o["B"] / self.Hh) / dh
        d, p = np.zeros((nx, nx)), np.zeros((nx, nx))             # nodes -> half nodes, truncated
        for i in range(nx):
            for k, (cd, cp) in enumerate(zip((-C2, -C1, C1, C2), INTERPOLATION)):
                if 0 <= i - 1 + k < nx:
                    d[i, i - 1 + k], p[i, i - 1 + k] = cd / dh, cp
        self.dx, self.px = Sparse(d), Sparse(p)
        # what Dm and Dhm subtract at the edges: H^-1 B^T and Hh^-1 B times the stress there
        self.edge_x, self.edge_y = o["B"].T / self.H / dh, o["B"] / self.Hh / dh
        for name in ("P", "Ph", "Dm", "Dhm"):
            setattr(self, name, Sparse(getattr(self, name)))
        jac = lambda s, e: 1.0 + s[None, :] * dw(e)[:, None]
        self.Js, self.Jvx, self.Jvy, self.Jxy = jac(si, r), jac(sh, r), jac(si, rh), jac(sh, rh)
        self.gi = -dsi[None, :] * self.w(rh)[:, None]
        self.gh = -dsh[None, :] * self.w(r)[:, None]
        self.material(vp, vs, rho, r[:, None] + si[None, :] * self.w(r)[:, None], si)
        rate, width = float(np.float32(sponge_rate)), float(np.float32(sponge_w))
        q = lambda a: np.clip((width - a) / width, 0, 1) ** 2 if width > 0 else 0 * a
        side = lambda x: np.exp(-rate * dt * np.maximum(q(x), q(xi[-1] - x)))
        down = lambda e: np.exp(-rate * dt * q(r[-1] - e))
        self.sp = {k: down(e)[:, None] * side(x)[None, :] for k, e, x in
                   (("vx", r, xh), ("vy", rh, xi), ("sxx", r, xi), ("syy", r, xi), ("sxy", rh, xh))}
        self.jmin = min(a.min() for a in (self.Js, self.Jvx, self.Jvy, self.Jxy))

    def material(self, vp, vs, rho, depth, si):
        nx, n, dh = self.nx, self.N, self.dh
        f = depth / dh
        f = np.where(np.abs(f - np.round(f)) < 1e-9, np.round(f), f)
        j0 = np.floor(f).astype(int)
        b = f - j0
        air = (b > 0) & (j0 * dh < si[None, :] - 1e-9 * dh)
        j0, b = np.where(air, j0 + 1, j0), np.where(air, 0.0, b)
        self.cell = j0, b
        i = np.arange(nx)[None, :]
        pick = lambda m: (lambda a: (1 - b) * a[i, j0] + b * a[i, np.minimum(j0 + 1, n)])(
            np.broadcast_to(np.asarray(m, "<f4"), (nx, n + 1)).astype(float))
        a, s, self.rho = pick(vp), pick(vs), pick(rho)
        self.c11, mu = self.rho * a * a, self.rho * s * s
        self.c12 = self.c11 - 2 * mu
        right = lambda m: np.concatenate([m[:, 1:], m[:, -1:]], 1)
        up = lambda m: np.concatenate([m[:1], m], 0)
        down = lambda m: np.concatenate([m, m[-1:]], 0)
        self.rx = 0.5 * (self.rho + right(self.rho))
        self.ry = 0.5 * (up(self.rho) + down(self.rho))
        self.mu = 4 / (1 / up(mu) + 1 / down(mu) + 1 / up(right(mu)) + 1 / down(right(mu)))
        self.vp, self.vs, self.vpmax = a, s, a.max()

    def zeros(self):
        a, b = (self.N + 1, self.nx), (self.N + 2, self.nx)
        return dict(vx=np.zeros(a), vy=np.zeros(b), sxx=np.zeros(a), syy=np.zeros(a), sxy=np.zeros(b))

    def K(self, s):
        kx = (self.Js * s["sxx"]) @ self.dx.T + self.Dm @ (s["sxy"] + (self.gi * (self.Ph @ s["sxx"])) @ self.px.T)
        ky = -(self.Jxy * s["sxy"]) @ self.dx + self.Dhm @ (s["syy"] + (self.gh * (self.P @ s["sxy"])) @ self.px)
        return kx, ky

    def E(self, vx, vy):
        """-(J W)^-1 K^T W v, from the transposes."""
        wx, wy = self.H * vx, self.Hh * vy
        a, b = self.Dm.T @ wx, self.Dhm.T @ wy
        exx = self.Js * (wx @ self.dx) + self.Ph.T @ (self.gi * (a @ self.px))
        gxy = a - self.Jxy * (wy @ self.dx.T) + self.P.T @ (self.gh * (b @ self.px.T))
        return -exx / (self.H * self.Js), -b / (self.H * self.Js), -gxy / (self.Hh * self.Jxy)

    def step(self, u, sources=(), sponge=True, loads=()):
        kx, ky = self.K(u)
        for fx, fy, amp in loads:                                 # in place: K of the gradient case records them
            kx += amp * fx
            ky += amp * fy
        u["vx"] += self.dt / (self.rx * self.Jvx) * kx
        u["vy"] += self.dt / (self.ry * self.Jvy) * ky
        exx, eyy, gxy = self.E(u["vx"], u["vy"])
        u["sxx"] += self.dt * (self.c11 * exx + self.c12 * eyy)
        u["syy"] += self.dt * (self.c12 * exx + self.c11 * eyy)
        u["sxy"] += self.dt * self.mu * gxy
        for idx, w, amp in sources:
            np.add.at(u["sxx"], idx, w * amp)
            np.add.at(u["syy"], idx, w * amp)
        if sponge:
            for k in u:
                u[k] *= self.sp[k]

    def eta(self, x, y):
        s, lo, hi = float(self.surface(x)[0]), 0.0, self.N * self.dh
        if abs(y - s) <= 1e-3 * self.dh:                          # on the surface
            return 0.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if mid + s * float(self.w(np.array(mid))) > y else (mid, hi)
        return 0.5 * (lo + hi)

    def bilinear(self, x, eta, rows, offset):
        fi = (x - offset) / self.dh
        fj = float(np.interp(eta, rows, np.arange(len(rows))))
        fi, fj = (round(v) if abs(v - round(v)) < 1e-9 else v for v in (fi, fj))
        i, j = min(int(math.floor(fi)), self.nx - 2), min(int(math.floor(fj)), len(rows) - 2)
        a, b = fi - i, fj - j
        return (np.array([j, j, j + 1, j + 1]), np.array([i, i + 1, i, i + 1])), \
            np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])

    def acquisition(self, nt, sources, receivers):
        """Positions as in the decks; nodes, weights and samples of the points."""
        src = []
        for x, y, fc, kind, _, amplitude, shift in map(full_source, sources):
            if kind != 1:
                continue
            x, y = float(np.float32(x)), float(np.float32(y))
            s = self.signal(nt, fc, amplitude, shift)
            idx, w = self.bilinear(x - self.dh, self.eta(x - self.dh, y - self.dh), self.r, 0.0)
            src.append((idx, w / (self.H[idx[0], 0] * self.Js[idx]), (s[2:] - s[:-2]) / self.dt))
        pts = [(x - self.dh, self.eta(x - self.dh, y - self.dh)) for x, y in receivers]
        rx = [self.bilinear(x, e, self.r, 0.5 * self.dh) for x, e in pts]
        ry = [self.bilinear(x, e, self.rh, 0.0) for x, e in pts]
        return src, rx, ry

    def signal(self, nt, fc, amplitude=1.0, shift=0.0):
        """Samples n = 0 .. nt + 1 of the Ricker signal, 0 at both ends."""
        ts = 1.5 / float(np.float32(fc))
        tau = np.pi * (np.arange(1, nt + 1) * self.dt - ts - float(np.float32(shift))) / ts
        return amplitude * np.concatenate([[0.0], (1 - 4 * tau ** 2) * np.exp(-2 * tau ** 2), [0.0]])

    def surface_loads(self, nt, sources):
        """Forces on the surface as boundary values of the stress: the traction of the
        force, spread over the nodes, instead of zero in the edge terms."""
        out = []
        for x, y, fc, kind, angle, amplitude, shift in map(full_source, sources):
            if kind == 1:
                continue
            x = float(np.float32(x)) - self.dh
            assert abs(float(np.float32(y)) - self.dh - float(self.surface(x)[0])) <= 1e-3 * self.dh
            a = math.radians(angle)
            fx, fy = {2: (1.0, 0.0), 3: (0.0, 1.0), 4: (-math.sin(a), math.cos(a))}[kind]
            sxy, syy = np.zeros((self.N + 2, self.nx)), np.zeros((self.N + 1, self.nx))
            for stress, part, rows, offset in ((sxy, fx, self.r, 0.5 * self.dh), (syy, fy, self.rh, 0.0)):
                (_, columns), w = self.bilinear(x, 0.0, rows, offset)
                np.add.at(stress[0], columns, -part * w / self.dh)         # outward normal: upwards
            s = self.signal(nt, fc, amplitude, shift)
            out.append((self.edge_x @ sxy, self.edge_y @ syy, 0.5 * (s[1:-1] + s[:-2])))
        return out

    def run(self, nt, sources, receivers):
        """Returns vx, vy [receiver, sample]."""
        src, rx, ry = self.acquisition(nt, sources, receivers)
        loads = self.surface_loads(nt, sources)
        u, vx, vy = self.zeros(), np.zeros((len(rx), nt)), np.zeros((len(rx), nt))
        for n in range(nt):
            self.step(u, [(idx, w, amp[n]) for idx, w, amp in src], loads=[(fx, fy, amp[n]) for fx, fy, amp in loads])
            vx[:, n] = [(u["vx"][idx] * w).sum() for idx, w in rx]
            vy[:, n] = [(u["vy"][idx] * w).sum() for idx, w in ry]
        return vx, vy

    def dense_A(self):
        """Energy-scaled operator A (rows vx, vy; columns the scaled sxx, syy, sxy)."""
        shapes = {k: v.shape for k, v in self.zeros().items()}
        p, q = np.sqrt(self.c11 + self.c12), np.sqrt(self.c11 - self.c12)
        d, o = 0.5 * (p + q) / np.sqrt(self.Js * self.H), 0.5 * (p - q) / np.sqrt(self.Js * self.H)
        m = np.sqrt(self.mu / (self.Jxy * self.Hh))
        lx, ly = np.sqrt(self.H / (self.rx * self.Jvx)), np.sqrt(self.Hh / (self.ry * self.Jvy))
        cols = []
        for k in ("sxx", "syy", "sxy"):
            for c in range(int(np.prod(shapes[k]))):
                e = self.zeros()
                idx = np.unravel_index(c, shapes[k])
                if k == "sxy":
                    e["sxy"][idx] = m[idx]
                else:
                    e[k][idx], e["syy" if k == "sxx" else "sxx"][idx] = d[idx], o[idx]
                kx, ky = self.K(e)
                cols.append(np.concatenate([(lx * kx).ravel(), (ly * ky).ravel()]))
        return np.array(cols).T
