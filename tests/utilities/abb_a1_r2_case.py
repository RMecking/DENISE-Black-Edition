"""A-1 reference case R-2 (two thin layers and a point scatterer), Owner-fixed 30.11.2026.

Usage (repository root, after building bin/denise):

    python3 -m tests.utilities.abb_a1_r2_case <fresh-output-dir> [denise-binary]

Acceptance (fixed before any R-2 output): first the Owner looks at the images
(raw, compensated, impedance, Laplacian); if they do not look like an RTM
image, R-2 fails. Then two criteria on the compensated lambda and Ip images:
  1. peak at the target: in >= 90 % of the columns x = 400..800 m the maximum
     of |image| in layer centre +- 40 m lies within +- 12 m of the centre (both
     layers); the maximum of |image| in the +- 40 m square around the scatterer
     lies within +- 12 m of it in x and z.
  2. both layers similar: median peak deep / shallow between 0.67 and 1.5.
Grid-forced details recorded before outputs: a thin layer is the cells with
|z - zc| <= DH (3 cells), the scatterer the 3 x 3 cells with |x-900|, |z-420| <= DH.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from tests.physics import test_m9b1_elastic_psv_born_production as m9b1
from tests.physics import test_m9c_elastic_psv_migration_driver as canonical
from tests.utilities.abb_a1_reflector_case import KAPPA, born_library, image, records, run
from tests.utilities.elastic_psv_born_reference import Experiment

ROOT = Path(__file__).resolve().parents[2]
DH = 4.0
LAYERS = (300.0, 540.0)
SCATTERER = (900.0, 420.0)
COLUMNS = range(100, 201)  # x = 400..800 m
WINDOW_M, LOCATION_M = 40.0, 12.0


def experiment() -> Experiment:
    nx, ny = 301, 200
    rho = np.full((ny, nx), 2000.0)
    vp, vs = 2000.0, 1155.0
    mu = rho * vs * vs
    lam = rho * (vp * vp - 2.0 * vs * vs)
    sources = tuple((31 + 10 * k, 26) for k in range(25))        # x = 120..1080 m, z = 100 m
    receivers = tuple((i, 26) for i in range(21, 282))            # x = 80..1120 m every 4 m
    return Experiment("abb_a1_r2", nx, ny, DH, 5.0e-4, 1600, 20, True, rho, lam, mu,
                      sources, receivers, fc=15.0, source_t0=0.1, pml_power=4.0, pml_fpml=15.0)


def perturbation(exp):
    z = (np.arange(exp.ny) * exp.dh)[:, None]
    x = (np.arange(exp.nx) * exp.dh)[None, :]
    mask = np.zeros((exp.ny, exp.nx), bool)
    lateral = (x >= 120.0) & (x <= 1080.0)
    for zc in LAYERS:
        mask |= (np.abs(z - zc) <= exp.dh) & lateral
    mask |= (np.abs(x - SCATTERER[0]) <= exp.dh) & (np.abs(z - SCATTERER[1]) <= exp.dh)
    return 0.2 * mask * exp.lam, 0.2 * mask * exp.mu


def layer_metrics(img, exp):
    rows = np.arange(exp.ny)
    out = []
    for zc in LAYERS:
        js = rows[np.abs(rows * exp.dh - zc) <= WINDOW_M]
        errors, amplitudes = [], []
        for i in COLUMNS:
            j = int(js[int(np.argmax(np.abs(img[js, i])))])
            errors.append(abs(j * exp.dh - zc))
            amplitudes.append(float(abs(img[j, i])))
        errors = np.asarray(errors)
        out.append(dict(z_m=zc, fraction_within=float(np.mean(errors <= LOCATION_M)),
                        median_depth_error_m=float(np.median(errors)),
                        median_amplitude=float(np.median(amplitudes))))
    return out


def scatterer_metrics(img, exp):
    xs, zs = SCATTERER
    i0, i1 = int((xs - WINDOW_M) / exp.dh), int((xs + WINDOW_M) / exp.dh)
    j0, j1 = int((zs - WINDOW_M) / exp.dh), int((zs + WINDOW_M) / exp.dh)
    box = np.abs(img[j0:j1 + 1, i0:i1 + 1])
    j, i = np.unravel_index(int(np.argmax(box)), box.shape)
    dx, dz = (i0 + i) * exp.dh - xs, (j0 + j) * exp.dh - zs
    return dict(dx_m=float(dx), dz_m=float(dz), within=bool(abs(dx) <= LOCATION_M and abs(dz) <= LOCATION_M))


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
        print(f"R-2 Born data shot {shot + 1}/{len(exp.sources)}", file=sys.stderr, flush=True)
    runs = {"on": (1, KAPPA, 1, 1), "impedance_raw": (0, 0, 1, 1), "off": (0, 0, 0, 0)}
    for name, values in runs.items():
        directory = output / name
        directory.mkdir()
        canonical._write_mode2_case(directory, exp, data)
        records(directory, values)
        run(directory, binary)
        print(f"R-2 MODE=2 run {name} done", file=sys.stderr, flush=True)
    on, raw_run, off = (output / k for k in runs)
    products = {"lambda_raw": (off, "image_lambda_raw"), "ip_raw": (raw_run, "image_ip_raw"),
                "lambda_illum": (on, "image_lambda_illum"), "ip_illum": (on, "image_ip_illum"),
                "is_illum": (on, "image_is_illum"), "ip_illum_lap": (on, "image_ip_illum_lap")}
    metrics = {}
    for label, (directory, name) in products.items():
        img = image(directory, name, exp)
        layers = layer_metrics(img, exp)
        metrics[label] = dict(layers=layers, scatterer=scatterer_metrics(img, exp),
                              ratio_deep_over_shallow=layers[1]["median_amplitude"] / layers[0]["median_amplitude"])
    verdict = {}
    for label in ("lambda_illum", "ip_illum"):
        m = metrics[label]
        c1 = all(layer["fraction_within"] >= 0.9 for layer in m["layers"]) and m["scatterer"]["within"]
        c2 = 0.67 <= m["ratio_deep_over_shallow"] <= 1.5
        verdict[label] = dict(criterion_1_peak_at_target=c1, criterion_2_layers_similar=c2)
    verdict["visual_acceptance"] = "PENDING (Owner looks at the images first)"
    (output / "r2_result.json").write_text(json.dumps(dict(case="R-2", metrics=metrics, verdict=verdict), indent=2))
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "bin" / "denise"))
