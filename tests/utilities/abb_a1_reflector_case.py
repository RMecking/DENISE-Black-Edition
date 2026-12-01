"""A-1 physical reference case R-1 (two flat reflectors), Owner-fixed 30.11.2026.

Usage (repository root, after building bin/denise):

    python3 -m tests.utilities.abb_a1_reflector_case <fresh-output-dir>

Criteria (frozen before any candidate output, docs/abb_a1_rtm.md):
  R-a  image location: in >= 90 % of the columns x = 400..800 m the peak of
       |image| in z_k +- 40 m lies within +- 12 m of z_k (z1 = 200, z2 = 440 m),
       for lambda_illum, Ip_illum, Is_illum, with and without Laplacian.
  R-b  relative amplitude R = median A2 / median A1: compensated (lambda_illum,
       Ip_illum) 0.67 <= R <= 1.5 and |ln R_illum| <= 0.5 |ln R_raw| when
       |ln R_raw| >= 0.2 (otherwise the improvement part is "not informative").
  R-c  raw images with all switches on are bitwise equal to switches off.
Implementation choices recorded before outputs: NX = 301 (31 shots at 40 m
need 1200 m), Born data J dm with dm = n * 0.2 * (lambda0, mu0) for n crossed
interfaces (linearised +10 % Vp and Vs per step, equal reflectivity).
"""
from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from tests.physics import test_m9b1_elastic_psv_born_production as m9b1
from tests.physics import test_m9c_elastic_psv_migration_driver as canonical
from tests.utilities.elastic_psv_born_reference import Experiment

ROOT = Path(__file__).resolve().parents[2]
Z = (200.0, 440.0)
DH = 4.0
COLUMNS = range(100, 201)  # x = 400..800 m
WINDOW_M, LOCATION_M = 40.0, 12.0
KAPPA = "0.100000001"  # FP32 0.1
NAMES = ("RTM_ILLUM", "RTM_ILLUM_EPS", "RTM_IMAGE_IMPEDANCE", "RTM_IMAGE_LAPLACE")


def experiment() -> Experiment:
    nx, ny = 301, 150
    rho = np.full((ny, nx), 2000.0)
    vp, vs = 2000.0, 1155.0
    mu = rho * vs * vs
    lam = rho * (vp * vp - 2.0 * vs * vs)
    sources = tuple((1 + 10 * k, 4) for k in range(31))      # one-based (i, j): j=3 zero-based
    receivers = tuple((1 + i, 4) for i in range(nx))
    return Experiment("abb_a1_r1", nx, ny, DH, 5.0e-4, 1600, 20, True, rho, lam, mu,
                      sources, receivers, fc=15.0, source_t0=0.1, pml_power=4.0, pml_fpml=15.0)


def perturbation(exp):
    z = np.arange(exp.ny)[:, None] * exp.dh
    n = (z >= Z[0]).astype(float) + (z >= Z[1]).astype(float)
    n = np.broadcast_to(n, (exp.ny, exp.nx))
    return 0.2 * n * exp.lam, 0.2 * n * exp.mu


def born_library(build: Path):
    output = build / "libdenise_a1_r1.so"
    subprocess.run([shutil.which("cc") or "gcc", "-std=c99", "-O2", "-fPIC", "-shared",
                    "-I", str(ROOT / "include"), str(ROOT / "src/PSV/elastic_psv_born.c"),
                    "-lm", "-o", str(output)], check=True)
    api = ctypes.CDLL(str(output))
    F = ctypes.POINTER(ctypes.c_float)
    api.denise_elastic_psv_born_last_error.restype = ctypes.c_char_p
    api.denise_elastic_psv_born_create.argtypes = [ctypes.POINTER(m9b1.Config), ctypes.POINTER(ctypes.c_void_p)]
    api.denise_elastic_psv_born_prepare.argtypes = [ctypes.c_void_p, F]
    api.denise_elastic_psv_born_apply_j.argtypes = [ctypes.c_void_p, F, F, F]
    api.denise_elastic_psv_born_destroy.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    return api


def records(directory: Path, values):
    path = directory / "denise.inp"
    lines = [f"# positional parameter {n:03d}\nA1_PLACEHOLDER_{n} =0\n" for n in range(123, 150)]
    lines += [f"# positional parameter {n:03d}\n{name} ={value}\n"
              for n, (name, value) in enumerate(zip(NAMES, values), start=150)]
    path.write_text(path.read_text() + "".join(lines))


def run(directory: Path, binary: Path):
    p = subprocess.run(["mpiexec", "-n", "1", str(binary), "denise.inp", "workflow.inp"],
                       cwd=directory, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (directory / "denise.stdout").write_text(p.stdout)
    if p.returncode:
        raise RuntimeError(p.stdout[-3000:])


def image(directory: Path, name, exp):
    return np.fromfile(directory / "image" / f"m9c.{name}.bin", np.float64).reshape(exp.ny, exp.nx)


def measure(img, exp):
    rows = np.arange(exp.ny)
    out = []
    for zk in Z:
        window = np.abs(rows * exp.dh - zk) <= WINDOW_M
        js = rows[window]
        depth_errors, amplitudes = [], []
        for i in COLUMNS:
            column = np.abs(img[js, i])
            j = int(js[int(np.argmax(column))])
            depth_errors.append(abs(j * exp.dh - zk))
            amplitudes.append(float(np.abs(img[j, i])))
        depth_errors = np.asarray(depth_errors)
        out.append(dict(z_m=zk, fraction_within=float(np.mean(depth_errors <= LOCATION_M)),
                        median_depth_error_m=float(np.median(depth_errors)),
                        max_depth_error_m=float(np.max(depth_errors)),
                        median_amplitude=float(np.median(amplitudes))))
    ratio = out[1]["median_amplitude"] / out[0]["median_amplitude"]
    return dict(reflectors=out, ratio_deep_over_shallow=ratio)


def main(output: Path, binary: Path) -> int:
    output.mkdir(parents=True, exist_ok=False)
    exp = experiment()
    api = born_library(output)
    dl, dm = perturbation(exp)
    data = []
    for shot in range(len(exp.sources)):
        op = m9b1.Operator(api, exp, shot)
        try:
            op.prepare()
            data.append(op.j(dl, dm))
        finally:
            op.close()
        print(f"R-1 Born data shot {shot + 1}/31", file=sys.stderr, flush=True)
    runs = {"on": (1, KAPPA, 1, 1), "impedance_raw": (0, 0, 1, 1), "off": (0, 0, 0, 0)}
    for name, values in runs.items():
        directory = output / name
        directory.mkdir()
        canonical._write_mode2_case(directory, exp, data)
        records(directory, values)
        run(directory, binary)
        print(f"R-1 MODE=2 run {name} done", file=sys.stderr, flush=True)
    on, raw_run, off = (output / k for k in runs)
    metrics = {}
    for label, directory, name in (
            ("lambda_raw", off, "image_lambda_raw"), ("ip_raw", raw_run, "image_ip_raw"),
            ("is_raw", raw_run, "image_is_raw"),
            ("lambda_illum", on, "image_lambda_illum"), ("ip_illum", on, "image_ip_illum"),
            ("is_illum", on, "image_is_illum"),
            ("lambda_illum_lap", on, "image_lambda_illum_lap"), ("ip_illum_lap", on, "image_ip_illum_lap"),
            ("is_illum_lap", on, "image_is_illum_lap")):
        metrics[label] = measure(image(directory, name, exp), exp)
    verdict = {}
    verdict["R-a"] = {k: all(r["fraction_within"] >= 0.9 for r in metrics[k]["reflectors"])
                      for k in ("lambda_illum", "ip_illum", "is_illum",
                                "lambda_illum_lap", "ip_illum_lap", "is_illum_lap")}
    verdict["R-b"] = {}
    for comp, raw in (("lambda_illum", "lambda_raw"), ("ip_illum", "ip_raw")):
        rc, rr = metrics[comp]["ratio_deep_over_shallow"], metrics[raw]["ratio_deep_over_shallow"]
        band = 0.67 <= rc <= 1.5
        informative = abs(math.log(rr)) >= 0.2
        improved = abs(math.log(rc)) <= 0.5 * abs(math.log(rr)) if informative else None
        verdict["R-b"][comp] = dict(ratio_illum=rc, ratio_raw=rr, within_band=band,
                                    improvement=improved, informative=informative,
                                    passed=band and (improved is not False))
    verdict["R-c"] = all(
        (on / "image" / f"m9c.{n}.bin").read_bytes() == (off / "image" / f"m9c.{n}.bin").read_bytes()
        == (raw_run / "image" / f"m9c.{n}.bin").read_bytes()
        for n in ("image_lambda_raw", "image_mu_raw"))
    w = image(on, "illumination", exp)
    summary = dict(case="R-1", grid=[exp.ny, exp.nx], dh=exp.dh, nt=exp.nt, dt=exp.dt,
                   shots=len(exp.sources), metrics=metrics, verdict=verdict,
                   illumination=dict(min=float(w.min()), mean=float(w.mean()), max=float(w.max())))
    (output / "r1_result.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "bin" / "denise"))
