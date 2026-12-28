"""Test cases, perturbations and an independent adjoint for the
P6-C1-GRADIENT-01 tests (docs/p6_c1_gradient_01_contract.md, section 6), for
receivers on the surface (docs/p6_c1_oberflaeche_01_contract.md, section 4) and
for forces there (docs/p6_c1_oberflaeche_02_contract.md, section 4).  Choice of the
data: psv_topo_c1_select_case.py.

Model arrays are [class (Vp, Vs, rho), column, row]; the harness files hold
[class, row, column].
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tests.utilities import psv_topo_c1_case as case

NX, NY, DH, DT, NT, FC = 161, 81, 0.5, 2.0e-4, 600, 60.0
STRIP, SPONGE_W, SPONGE_RATE = 24.0, 6.0, 700.0
CLASSES = ("vp", "vs", "rho")
STEPS = (8e-3, 4e-3, 2e-3, 1e-3, 1e-4, 1e-5)
FLOOR = 1.0e-9                               # a pair counts if its smaller error is above
SOURCES = {"V": ((27.0, 2.0), (43.0, 1.5)), "S": ((30.0, 2.0), (42.0, 1.5)), "E": ((27.0, 2.0), (43.0, 1.5))}
ROUNDING = 10.0 * np.finfo(float).eps        # section 8: times J / h
AT_SPONGE = ((6.51, 4.0), (74.49, 4.0), (30.3, 34.49))      # receivers whose interpolation reaches the sponge
FEET = {"V": (22, 31, 36, 40, 46, 55), "S": (22, 33, 37, 40, 44, 52), "E": (22, 31, 36, 40, 46, 55)}
FORCES = ((3, 0.0), (4, 35.0))                # type and angle of the two shots
SURFACE_FEET = {"V": (22, 31.13, 36.25, 40, 46.4, 55), "S": (22, 33.13, 37.25, 40, 44.4, 52), "E": (22, 31.13, 36.25, 40, 46.4, 55)}


def depth(name: str, x):
    """Depth of the surface below its highest point and its derivative."""
    x = np.asarray(x, float)
    if name == "V":
        d = 6.0 * np.exp(-(x - 40.0) ** 2 / 72.0)
        return d, -(x - 40.0) / 36.0 * d
    if name == "S":
        return 3.0 * (1.0 + np.tanh((x - 40.0) / 5.0)), 0.6 / np.cosh((x - 40.0) / 5.0) ** 2
    return 0.0 * x, 0.0 * x


def point(name: str, foot: float, normal: float) -> tuple[float, float]:
    """Point at ``normal`` metres below the surface, measured at right angles, as in the input files."""
    d, s = depth(name, foot)
    c = float(np.hypot(1.0, s))
    return float(foot - normal * s / c), float(d + normal / c) + DH


def draw(seed: int, low: float) -> np.ndarray:
    return np.random.default_rng(seed).uniform(low, 1.0, (3, NX, NY))


class Case:
    def __init__(self, name: str, surface: bool = False, force: bool = False):
        """``surface``: all receivers on the surface; ``force``: forces on the surface instead of the explosions."""
        self.name = name
        x, z = (np.arange(NX) + 1.0)[:, None] * DH, np.arange(NY)[None, :] * DH
        base = np.array([520.0, 300.0, 1800.0])[:, None, None] * np.ones((3, NX, NY))
        base *= np.where(z >= 10.0, np.array([1.35, 1.35, 1.1])[:, None, None], 1.0)
        bump = np.exp(-((x - 40.0) ** 2 + (z - 14.0) ** 2) / 18.0) * np.array([0.2, 0.2, 0.1])[:, None, None]
        self.model = (base * (1.0 + 0.05 * draw(20261224, -1.0))).astype("<f4").astype(float)
        self.target = (base * (1.0 + 0.03 * draw(99, -1.0)) * (1.0 + bump)).astype("<f4").astype(float)
        self.sources = ([(*point(name, foot, 0.0), FC, *f) for (foot, _), f in zip(SOURCES[name], FORCES)] if force else
                        [(*point(name, *s), FC) for s in SOURCES[name]])
        self.receivers = ([point(name, f, 0.0) for f in SURFACE_FEET[name]] if surface else
                          [point(name, f, 1.0 if k % 2 == 0 else 3.0) for k, f in enumerate(FEET[name])])
        px = np.arange(0.0, (NX + 2) * DH, 0.5 * DH)
        self.profile = np.c_[px, 100.0 - depth(name, px)[0]]
        # as in the program: the highest point of the profile inside the model lies in model row 1
        inside = px[(px >= DH) & (px <= (NX + 0.5) * DH)]
        top = depth(name, x)[0] - depth(name, inside)[0].min()
        self.above = np.broadcast_to(z < top - 1e-9 * DH, (NX, NY))
        edge = SPONGE_W - 1e-6 * DH
        x0, x1 = x - DH, NX * DH - x
        self.sponge = np.broadcast_to((x0 < edge) | (x1 < edge) | (z[0, -1] - z < edge), (NX, NY))
        near = np.zeros((NX, NY), bool)
        for px_, py_, *_ in [*self.sources, *self.receivers]:
            near |= (x - px_) ** 2 + (z + DH - py_) ** 2 <= 1.0
        first = np.zeros((NX, NY), bool)
        first[np.arange(NX), np.argmin(self.above, axis=1)] = True
        z = np.broadcast_to(z, (NX, NY))
        self.regions = dict(all=np.ones((NX, NY), bool), surface=first, strip=z < STRIP, edge=np.abs(z - STRIP) <= 1.0,
                            below=z > STRIP, near=near, sponge=self.sponge)
        if force:                             # first two cells below the surface in the columns next to a force
            below = np.zeros((NX, NY), bool)
            rows = np.argmin(self.above, axis=1)
            for i in np.flatnonzero(np.min([np.abs(x[:, 0] - s[0]) for s in self.sources], axis=0) <= 1.5 * DH):
                below[i, rows[i]:rows[i] + 2] = True
            self.regions["source"] = below
        self.fixed = self.above | self.sponge

    def directions(self, seed: int) -> dict[str, np.ndarray]:
        """The perturbations ``m p`` of one seed for h = 1, every region with every class: 22, with forces 25."""
        p, out = draw(seed, 0.0) * self.model * ~self.above, {}
        for region in self.regions:
            for c, name in enumerate(CLASSES):
                d = np.zeros_like(p)
                d[c] = p[c] * self.regions[region]
                out[f"{region}/{name}"] = d
        out["all/together"] = p
        return out

    def deck(self, model=None, **changes) -> dict:
        model = self.model if model is None else model
        return {**dict(nx=NX, ny=NY, dh=DH, time=NT * DT, dt=DT, vp=model[0], vs=model[1], rho=model[2],
                       profile=self.profile, sources=self.sources, receivers=self.receivers, strip=STRIP,
                       sponge_w=SPONGE_W, sponge_rate=SPONGE_RATE), **changes}


def build_harness(repository_root: Path, output: Path) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler, "mpicc is required for the P6-C1 harness"
    sources = ["tests/utilities/psv_topo_c1_gradient_harness.c", "src/PSV/visco_psv_exact_data_selection.c",
               *(f"src/PSV/psv_topo_c1{s}.c" for s in ("", "_adjoint", "_sbp", "_select", "_setup", "_step")),
               *(f"src/{s}.c" for s in ("apply_tdfilt", "inseis", "rd_sour", "receiver", "timedomain_filt", "util", "wavelet")),
               *(f"libcseife/{s}.c" for s in ("cseife", "cseife_rekfl", "cseife_rfk"))]
    run = subprocess.run([compiler, "-std=gnu99", "-O2", "-fcommon", *(f"-I{repository_root / d}" for d in ("include", "libcseife")),
                          *(str(repository_root / s) for s in sources), "-o", str(output), "-lm"],
                         text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert run.returncode == 0, run.stdout
    return output


def harness_run(harness: Path, root: Path, task: str, c: Case, models, observed=None, env=None, dt: float = DT,
                files: dict | None = None) -> dict:
    """One call of the harness; ``models``: list, the first is the base model; ``files``: further text files."""
    assert not any(case.full_source(s)[6] for s in c.sources), "the harness knows no time shift"
    root.mkdir(parents=True, exist_ok=True)
    (root / "topo").mkdir(exist_ok=True)
    np.asarray(models, float).transpose(0, 1, 3, 2).tofile(root / "models.f64")
    np.array([case.full_source(s)[:6] for s in c.sources], float).tofile(root / "sources.f64")
    ns, nr = len(c.sources), len(c.receivers)
    (np.zeros((ns, 2, nr, NT), "<f4") if observed is None else np.asarray(observed, "<f4")).tofile(root / "observed.f32")
    # all digits: the reference must see the same positions and heights
    (root / "receiver.dat").write_text("".join(f"{x:.17g} {y:.17g}\n" for x, y in c.receivers), encoding="ascii")
    (root / "topo/profile.txt").write_text("".join(f"{x:.17g} {h:.17g}\n" for x, h in c.profile), encoding="ascii")
    for name, text in (files or {}).items():
        (root / name).write_text(text, encoding="ascii")
    run = subprocess.run([str(harness), task, *map(str, (NX, NY, DH, dt, NT, STRIP, SPONGE_W, SPONGE_RATE, ns, nr))],
                         cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600,
                         env={**os.environ, **(env or {})})
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    if task != "dots":
        out["traces"] = np.fromfile(root / "traces.f64").reshape(-1, ns, nr, NT, 2)
        (root / "traces.f64").unlink()
    if task in ("objective", "gradient"):
        out["J"] = np.fromfile(root / "objective.f64")
    if task == "gradient":
        out["gradient"] = np.fromfile(root / "gradient.f64").reshape(3, NY, NX).transpose(0, 2, 1)
    (root / "models.f64").unlink()
    return out


def observe(harness: Path, root: Path, c: Case, target=None, dt: float = DT) -> np.ndarray:
    """Observed data (shot, vx/vy, receiver, sample) in FP32."""
    models = [c.target if target is None else target]
    return harness_run(harness, root, "objective", c, models, dt=dt)["traces"][0].transpose(0, 3, 1, 2).astype("<f4")


def study(harness: Path, root: Path, c: Case, seed: int, workers: int, keys=None, files=None, adjoint_source=None) -> dict:
    """P3-P7 of one case and seed: for every direction the dot product of the
    whole chain and the errors of the central differences of J and of the data.
    ``files``, ``adjoint_source``: choice of the data, traces of the program -> q."""
    observed = observe(harness, root / "observed", c)
    base = harness_run(harness, root / "gradient", "gradient", c, [c.model], observed, files=files)
    residual = base["traces"][0] - observed.transpose(0, 2, 3, 1)
    residual[:, :, 0] = 0.0
    q = residual if adjoint_source is None else adjoint_source(base["traces"][0], root / "gradient")
    directions = {k: d for k, d in c.directions(seed).items() if keys is None or k in keys}
    names = list(directions)
    pairs = [(k, h) for k in names for h in STEPS]

    def tangent(part):
        run = harness_run(harness, root / f"tangent{part}", "tangent", c,
                          [c.model, *(directions[k] for k in names[part::workers])], observed, files=files)
        return dict(zip(names[part::workers], run["traces"]))

    def differences(part):
        mine, out = pairs[part::4 * workers], {}
        if not mine:
            return out
        run = harness_run(harness, root / f"objective{part}", "objective", c,
                          [c.model, *(c.model + s * h * directions[k] for k, h in mine for s in (1, -1))], observed,
                          files=files)
        for n, (k, h) in enumerate(mine):
            a, b = 1 + 2 * n, 2 + 2 * n
            out[k, h] = (run["J"][a] - run["J"][b]) / (2 * h), (run["traces"][a] - run["traces"][b]) / (2 * h)
        return out

    with ThreadPoolExecutor(workers) as pool:
        tangents = {k: v for part in pool.map(tangent, range(min(workers, len(names)))) for k, v in part.items()}
        quotients = {k: v for part in pool.map(differences, range(4 * workers)) for k, v in part.items()}
    out = {}
    for k in names:
        slope, lin = float((base["gradient"] * directions[k]).sum()), tangents[k]
        out[k] = dict(slope=slope, J=float(base["J"][0]), chain=abs(float((lin * q).sum()) / slope - 1.0),
                      objective=[abs(quotients[k, h][0] / slope - 1.0) for h in STEPS],
                      data=[float(np.linalg.norm(quotients[k, h][1] - lin) / np.linalg.norm(lin)) for h in STEPS])
    return dict(J=float(base["J"][0]), contrast=float(np.linalg.norm(residual) / np.linalg.norm(observed)), directions=out)


def judge(errors) -> dict:
    """Orders of the three halvings (None: below the floor) and the best agreement."""
    orders = [float(np.log2(a / b)) if b > FLOOR else None for a, b in zip(errors[:3], errors[1:4])]
    return dict(orders=orders, best=float(min(errors)))


def share(direction: dict, limit: float) -> float:
    """Contract, section 8: error of the quotient of J over the admissible error
    ``limit |slope| + 10 eps J / h``, at the best step width; at most 1 is required."""
    slope = abs(direction["slope"])
    return min(e * slope / (limit * slope + ROUNDING * direction["J"] / h) for e, h in zip(direction["objective"], STEPS))


class AdjointReference(case.Reference):
    """The transposed run written with the transposes of the single matrices.

    No scaled fields and no use of the SBP identities: ``KT`` and ``ET`` are
    the reversed products of ``K`` and ``E`` of the base class."""

    tape: list | None = None

    def K(self, s):
        out = super().K(s)
        if self.tape is not None:
            self.tape.append(out)
        return out

    def E(self, vx, vy):
        out = super().E(vx, vy)
        if self.tape is not None:
            self.tape.append(out)
        return out

    def KT(self, a, b):
        x, y = self.Dm.T @ a, self.Dhm.T @ b
        return (self.Js * (a @ self.dx) + self.Ph.T @ (self.gi * (x @ self.px)), y,
                x - self.Jxy * (b @ self.dx.T) + self.P.T @ (self.gh * (y @ self.px.T)))

    def ET(self, xx, yy, xy):
        xx, yy, xy = -xx / (self.H * self.Js), -yy / (self.H * self.Js), -xy / (self.Hh * self.Jxy)
        a = xy + (self.gi * (self.Ph @ xx)) @ self.px.T
        b = yy + (self.gh * (self.P @ xy)) @ self.px
        return (self.H * ((self.Js * xx) @ self.dx.T + self.Dm @ a),
                self.Hh * (self.Dhm @ b - (self.Jxy * xy) @ self.dx))

    def gradient(self, nt, sources, receivers, observed, weight=1.0):
        """J and its gradient [class, column, row] for one shot; observed: (vx, vy), weight: of the residual."""
        src, rx, ry = self.acquisition(nt, sources, receivers)
        self.tape = []
        vx, vy = self.run(nt, sources, receivers)
        tape, self.tape = self.tape, None
        r = np.array([vx, vy]) - np.asarray(observed, float)
        r[:, :, 0] = 0.0
        value, r = 0.5 * float(((weight * r) ** 2).sum()), weight * weight * r
        a = self.zeros()
        g11, g12, gmu = np.zeros_like(self.c11), np.zeros_like(self.c11), np.zeros_like(self.mu)
        grx, gry = np.zeros_like(self.rx), np.zeros_like(self.ry)
        bx, by = self.dt / (self.rx * self.Jvx), self.dt / (self.ry * self.Jvy)
        for n in range(nt - 1, -1, -1):
            (kx, ky), (exx, eyy, gxy) = tape[2 * n], tape[2 * n + 1]
            for k in range(len(rx)):
                np.add.at(a["vx"], rx[k][0], rx[k][1] * r[0, k, n])
                np.add.at(a["vy"], ry[k][0], ry[k][1] * r[1, k, n])
            for k in a:
                a[k] *= self.sp[k]
            g11 += self.dt * (a["sxx"] * exx + a["syy"] * eyy)
            g12 += self.dt * (a["sxx"] * eyy + a["syy"] * exx)
            gmu += self.dt * a["sxy"] * gxy
            dx, dy = self.ET(self.dt * (self.c11 * a["sxx"] + self.c12 * a["syy"]),
                             self.dt * (self.c12 * a["sxx"] + self.c11 * a["syy"]), self.dt * self.mu * a["sxy"])
            a["vx"] += dx
            a["vy"] += dy
            grx -= a["vx"] * bx / self.rx * kx
            gry -= a["vy"] * by / self.ry * ky
            for k, v in zip(("sxx", "syy", "sxy"), self.KT(bx * a["vx"], by * a["vy"])):
                a[k] += v
        return value, self.to_model(g11, g12, gmu, grx, gry)

    def to_model(self, g11, g12, gmu, grx, gry):
        """Transposed material map: averages, moduli, resampling."""
        nx, n = self.nx, self.N
        shear, density = np.zeros_like(self.c11), np.zeros_like(self.c11)
        mu = self.rho * self.vs ** 2
        i, m = np.arange(nx), np.arange(n + 2)
        right, up, down = np.minimum(i + 1, nx - 1), np.maximum(m - 1, 0), np.minimum(m, n)
        for rows in (up, down):
            np.add.at(density, rows, 0.5 * gry)
            for cols in (i, right):
                np.add.at(shear, np.ix_(rows, cols), gmu * self.mu ** 2 / 4.0 / mu[np.ix_(rows, cols)] ** 2)
        for cols in (i, right):
            np.add.at(density, np.ix_(np.arange(n + 1), cols), 0.5 * grx)
        pi, shear = g11 + g12, shear - 2.0 * g12
        node = np.array([2.0 * self.rho * self.vp * pi, 2.0 * self.rho * self.vs * shear,
                         self.vp ** 2 * pi + self.vs ** 2 * shear + density])
        j0, b = self.cell
        out = np.zeros((3, nx, n + 1))
        cols = np.broadcast_to(i[None, :], j0.shape)
        for c in range(3):
            np.add.at(out[c], (cols, j0), (1.0 - b) * node[c])
            np.add.at(out[c], (cols, np.minimum(j0 + 1, n)), b * node[c])
        return out


# -- the whole program ------------------------------------------------------------

STAGE = dict(PRO=0.0, INV_VP_ITER=1, INV_VS_ITER=1)


def fwi_deck(root: Path, c: Case, observed: np.ndarray, model=None, stages=(STAGE,), **changes) -> Path:
    """MODE = 1 deck; the observed traces are written as SU files."""
    settings = dict(MODE=1, DATA_DIR="su/obs", JACOBIAN="jacobian/j", INV_MODELFILE="model/inv", GRAD_FORM=2,
                    ITERMAX=1, STEPMAX=10, EPS_SCALE=0.01, VPUPPERLIM=1000.0, VPLOWERLIM=200.0, VSUPPERLIM=600.0,
                    VSLOWERLIM=100.0, RHOUPPERLIM=3000.0, RHOLOWERLIM=1000.0, OPT_STEP_SCALING=2,
                    MISFIT_LOG_FILE="log/misfit.log")
    case.write_deck(root, stages=stages, **{**c.deck(model), **settings, **changes})
    head = np.zeros(120, "<i2")
    head[57], head[58] = NT, round(DT * 1e6)
    for shot, data in enumerate(observed, 1):
        for name, traces in zip("xy", data):
            with (root / f"su/obs_{name}.su.shot{shot}").open("wb") as stream:
                for trace in traces:
                    stream.write(head.tobytes() + trace.astype("<f4").tobytes())
    return root


def read_model(root: Path, name: str) -> np.ndarray:
    return np.array([np.fromfile(root / f"{name}.{s}", "<f4").reshape(NX, NY) for s in CLASSES])


def program_objective(text: str, kind: str = "gradient") -> list[float]:
    """J of every gradient run (kind "gradient") or trial step ("trial model")."""
    return [float(line.split(f"{kind}: J ")[1].split(",")[0]) for line in text.splitlines()
            if "P6-C1: iteration" in line and f"{kind}: J " in line]
