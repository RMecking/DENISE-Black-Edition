"""Prepare the B3-S2 benchmark models (PSV-P-2, frozen 2026-11-25).

B3-S2 is derived from the elastic Marmousi2 model (Martin, Wiley and Marfurt
2006; AGL SEG-Y files, 1.25 m sampling).  It is NOT the original truth: the
shear velocity carries a lower bound (Owner decision 2026-11-25).

    truth  : 8x8 box means of the original Vp, Vs and density on a 10 m grid,
             10 km x 3.04 km solid footprint below the water layer, then
             Vs := max(Vs, 420 m/s).
    start B: per field, lateral median of the truth per depth row, smoothed
             vertically with a Gaussian (sigma 200 m, edge values continued).

Usage:
    python psv_p2_b3s2_prepare.py prepare --source-dir DIR --output DIR
    python psv_p2_b3s2_prepare.py hashes  --source-dir DIR --output DIR

`hashes` prints one SHA-256 line per source and model file.  No solver is run.
"""

import argparse
import gzip
import hashlib
import io
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

SOURCE = {
    "vp": ("vp_marmousi-ii.segy.gz",
           "2c7a0c4170c95a15620c2146573711c61a4cef8dc27338ef6c211a81ffa68920"),
    "vs": ("vs_marmousi-ii.segy.gz",
           "c88bec68fc4bd7c6e624737a20ecd3241c90e10512103e28e61b344fb5baed7d"),
    "rho": ("density_marmousi-ii.segy.gz",
            "9832e20ce1f79470fa8c100e79d66566cf8c1c162baa4289f37e7ee0b96f1e67"),
}
FINE_NX, FINE_NZ, FINE_DH = 13601, 2801, 1.25
X_START = 3166            # first fine column; same footprint as the 20 m B3-S2 draft
WATER_SAMPLES = 361       # fine samples with Vs == 0 in every trace (0 .. 450 m)
STRIDE = 8                # 8 x 1.25 m = 10 m
NX, NZ, DH = 1000, 304, 10.0
VS_FLOOR = 420.0
START_SIGMA_M = 200.0
FIELDS = ("vp", "vs", "rho")


def read_source(directory, key):
    name, digest = SOURCE[key]
    data = (Path(directory) / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}")
    record = 240 + 4 * FINE_NZ
    field = np.empty((FINE_NX, FINE_NZ), dtype=np.float64)
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as stream:
        header = stream.read(3600)
        if (len(header) != 3600
                or int.from_bytes(header[3220:3222], "big") != FINE_NZ
                or int.from_bytes(header[3224:3226], "big") != 1):
            raise ValueError("unexpected SEG-Y binary header (IBM float expected)")
        for start in range(0, FINE_NX, 128):
            count = min(128, FINE_NX - start)
            raw = stream.read(count * record)
            if len(raw) != count * record:
                raise ValueError("truncated SEG-Y file")
            words = np.ndarray((count, FINE_NZ), ">u4", raw, 240, (record, 4))
            exponent = ((words >> 24) & 127).astype(np.int32)
            fraction = (words & 0xFFFFFF).astype(np.float64)
            values = np.ldexp(fraction, 4 * (exponent - 64) - 24)
            values[words >> 31 != 0] *= -1.0
            field[start:start + count] = values
        if stream.read(1):
            raise ValueError("trailing SEG-Y data")
    return field


def box_mean(field):
    fine = field[X_START:X_START + NX * STRIDE,
                 WATER_SAMPLES:WATER_SAMPLES + NZ * STRIDE]
    if fine.shape != (NX * STRIDE, NZ * STRIDE):
        raise ValueError("footprint outside the source model")
    return 1000.0 * fine.reshape(NX, STRIDE, NZ, STRIDE).mean(axis=(1, 3))


def build(source_dir):
    raw = {key: read_source(source_dir, key) for key in FIELDS}
    water = np.count_nonzero(raw["vs"] == 0, axis=1)
    if not np.all(water == WATER_SAMPLES):
        raise ValueError("water layer differs from the frozen crop convention")
    truth = {key: box_mean(raw[key]).astype("<f4") for key in FIELDS}
    truth["vs"] = np.maximum(truth["vs"], np.float32(VS_FLOOR))
    start = {}
    for key in FIELDS:
        profile = np.median(truth[key].astype(np.float64), axis=0)
        smooth = gaussian_filter1d(profile, START_SIGMA_M / DH, mode="nearest")
        start[key] = np.repeat(smooth[None, :], NX, axis=0).astype("<f4")
    return {"truth": truth, "start-b": start}


def model_files(output):
    return [Path(output) / "models" / kind / f"model.{key}"
            for kind in ("truth", "start-b") for key in FIELDS]


def prepare(args):
    models = build(args.source_dir)
    for kind, fields in models.items():
        for key, values in fields.items():
            path = Path(args.output) / "models" / kind / f"model.{key}"
            path.parent.mkdir(parents=True, exist_ok=True)
            # DENISE layout: depth runs fastest within each x column.
            values.astype("<f4").tofile(path)
            print(f"{kind}/{key}: min {values.min():.3f} max {values.max():.3f}")


def hashes(args):
    for key in FIELDS:
        name, _ = SOURCE[key]
        digest = hashlib.sha256((Path(args.source_dir) / name).read_bytes()).hexdigest()
        print(f"{digest}  source/{name}")
    for path in model_files(args.output):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{digest}  {path.relative_to(args.output).as_posix()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("prepare", "hashes"))
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else hashes)(args)


if __name__ == "__main__":
    main()
