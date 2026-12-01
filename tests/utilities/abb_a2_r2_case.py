"""A-2 reference case R-2 for LSRTM, Owner-fixed 01.12.2026.

Usage (repository root, after building bin/denise):

    python3 -m tests.utilities.abb_a2_r2_case <fresh-output-dir> [denise-binary]

Same model, geometry and Born data as the A-1 case R-2
(tests/utilities/abb_a1_r2_case.py). One MODE=2 run: A-1 compensation on
(for the comparison image) and LSRTM with 10 iterations, common map,
kappa 0.1, no receiver taper, no data residual. First the Owner looks at the
images; then
  L-a  the recursive residual falls in every iteration;
  L-b  deep/shallow median peak ratio of the final LSRTM lambda image is
       closer to 1 than the A-1 compensated image: |ln R| < |ln 0.662|;
  L-c  location criterion 1 of R-2 holds for the final LSRTM lambda image.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from tests.physics import test_m9b1_elastic_psv_born_production as m9b1
from tests.physics import test_m9c_elastic_psv_migration_driver as canonical
from tests.utilities import abb_a1_r2_case as r2
from tests.utilities.abb_a1_reflector_case import born_library, image, run

ROOT = Path(__file__).resolve().parents[2]
KAPPA = '0.100000001'
A1_RATIO = 0.662  # A-1 R-2 criterion 2 value (lambda_illum), fixed reference


def records(directory: Path):
    path = directory / 'denise.inp'
    lines = [f'# record {n}\nA_PLACEHOLDER_{n} =0\n' for n in range(123, 150)]
    a1 = (('RTM_ILLUM', 1), ('RTM_ILLUM_EPS', KAPPA), ('RTM_IMAGE_IMPEDANCE', 0), ('RTM_IMAGE_LAPLACE', 0))
    a2 = (('LSRTM_ITER', 10), ('RTM_DATA_RESIDUAL', 0), ('LSRTM_PRECOND', 1),
          ('LSRTM_RECTAPER_RADIUS', 0), ('LSRTM_RECTAPER_FLOOR', 0), ('LSRTM_PRECOND_EPS', KAPPA))
    lines += [f'# record {n}\n{k} ={v}\n' for n, (k, v) in enumerate(a1 + a2, start=150)]
    path.write_text(path.read_text() + ''.join(lines))


def main(output: Path, binary: Path) -> int:
    output.mkdir(parents=True, exist_ok=False)
    exp = r2.experiment()
    api = born_library(output)
    dl, dm = r2.perturbation(exp)
    data = []
    for shot in range(len(exp.sources)):
        op = m9b1.Operator(api, exp, shot)
        try:
            op.prepare(); data.append(op.j(dl, dm))
        finally:
            op.close()
    directory = output / 'run'
    directory.mkdir()
    canonical._write_mode2_case(directory, exp, data)
    records(directory)
    run(directory, binary)
    text = (directory / 'image' / 'm9c.lsrtm_misfit.txt').read_text()
    rows = [l.split() for l in text.splitlines() if l and l[0].isdigit()]
    misfit = [float(r[1]) for r in rows]
    adjoint = [float(r[2]) for r in rows[1:]]
    metrics = {}
    for label, name in (('a1_lambda_illum', 'image_lambda_illum'), ('lsrtm_lambda', 'lsrtm_lambda'),
                        ('lsrtm_mu', 'lsrtm_mu'), ('raw_lambda', 'image_lambda_raw')):
        img = image(directory, name, exp)
        layers = r2.layer_metrics(img, exp)
        metrics[label] = dict(layers=layers, scatterer=r2.scatterer_metrics(img, exp),
                              ratio_deep_over_shallow=layers[1]['median_amplitude'] / layers[0]['median_amplitude'])
    ls = metrics['lsrtm_lambda']
    verdict = {
        'L-a_residual_falls_every_iteration': all(b < a for a, b in zip(misfit, misfit[1:])),
        'L-b_ratio_closer_to_1_than_A1': abs(math.log(ls['ratio_deep_over_shallow'])) < abs(math.log(A1_RATIO)),
        'L-c_location_criterion_1': all(l['fraction_within'] >= 0.9 for l in ls['layers']) and ls['scatterer']['within'],
        'visual_acceptance': 'PENDING (Owner looks at the images first)',
    }
    summary = dict(case='A-2 R-2', binary_sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
                   misfit=misfit, adjoint_relative=adjoint,
                   header=[l for l in text.splitlines() if l.startswith('#')],
                   metrics=metrics, verdict=verdict)
    (output / 'a2_r2_result.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'bin' / 'denise'))
