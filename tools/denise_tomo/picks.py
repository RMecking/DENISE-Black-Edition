"""First-arrival picks in the DENISE format or as a SeisSorc pick CSV (contract section 3).

Result: ``times[nshot, nrec]`` in seconds after the shot instant (NaN = no pick)
and ``sigma_ms[nshot, nrec]`` (NaN = no uncertainty given).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


class PickError(ValueError):
    """Raised for an invalid pick file."""


def read_denise_picks(prefix: str, nshot: int, nrec: int) -> tuple[np.ndarray, np.ndarray]:
    """``<prefix><shot>.dat``, one time per receiver; non-finite or <= 0 means no pick."""
    times = np.full((nshot, nrec), np.nan)
    for s in range(1, nshot + 1):
        path = Path(f"{prefix}{s}.dat")
        if not path.exists():
            raise PickError(f"pick file {path} is missing")
        values = np.array(path.read_text(encoding="ascii").split(), dtype=float)
        if values.size != nrec:
            raise PickError(f"{path} holds {values.size} times, expected {nrec} (one per receiver)")
        values[~np.isfinite(values) | (values <= 0)] = np.nan
        times[s - 1] = values
    return times, np.full((nshot, nrec), np.nan)


def read_seissorc_csv(path: str, nshot: int, nrec: int, *, shot_column: str = "SRC_ID",
                      receiver_column: str = "REC_ID", mapping: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """SeisSorc pick CSV (``PICK_TIME_MS`` and optional ``UNCERTAINTY_MS``).

    Shot and receiver are the 1-based ordinals of the DENISE source and receiver
    files, taken from ``shot_column`` / ``receiver_column`` or, with ``mapping``
    ``{"shot": {key: ordinal}, "receiver": {key: ordinal}}``, translated from them.
    A missing pick is a missing row.
    """
    times = np.full((nshot, nrec), np.nan)
    sigma = np.full((nshot, nrec), np.nan)
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        for name in (shot_column, receiver_column, "PICK_TIME_MS"):
            if name not in fields:
                raise PickError(f"{path} has no column {name}")
        for line, row in enumerate(reader, start=2):
            try:
                skey, rkey = int(row[shot_column]), int(row[receiver_column])
            except ValueError as error:
                raise PickError(f"{path} line {line}: shot and receiver keys must be integers") from error
            if mapping:
                try:
                    skey = int(mapping["shot"][str(skey)])
                    rkey = int(mapping["receiver"][str(rkey)])
                except KeyError as error:
                    raise PickError(f"{path} line {line}: key {error} has no mapping") from error
            if not (1 <= skey <= nshot and 1 <= rkey <= nrec):
                raise PickError(f"{path} line {line}: shot {skey} / receiver {rkey} outside the DENISE geometry")
            if np.isfinite(times[skey - 1, rkey - 1]):
                raise PickError(f"{path} line {line}: second pick for shot {skey}, receiver {rkey}")
            t = float(row["PICK_TIME_MS"]) * 1e-3
            if not np.isfinite(t) or t <= 0:
                raise PickError(f"{path} line {line}: pick time must be finite and positive")
            times[skey - 1, rkey - 1] = t
            u = (row.get("UNCERTAINTY_MS") or "").strip()
            if u:
                sigma[skey - 1, rkey - 1] = float(u)
    return times, sigma


def read_picks(spec: dict, nshot: int, nrec: int, base: Path) -> tuple[np.ndarray, np.ndarray]:
    fmt = spec.get("format")
    if fmt == "denise":
        return read_denise_picks(str(base / spec["prefix"]), nshot, nrec)
    if fmt == "seissorc_csv":
        mapping = None
        if spec.get("mapping"):
            import json
            mapping = json.loads((base / spec["mapping"]).read_text(encoding="utf-8"))
        return read_seissorc_csv(str(base / spec["path"]), nshot, nrec, shot_column=spec.get("shot_column", "SRC_ID"),
                                 receiver_column=spec.get("receiver_column", "REC_ID"), mapping=mapping)
    raise PickError(f"unknown pick format {fmt!r} (denise or seissorc_csv)")
