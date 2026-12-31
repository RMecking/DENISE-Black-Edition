"""Second, independent calculation of the measures and the rule of tools/denise_compare.

It uses nothing of the tool. It reads the call file, the raw SU, source,
receiver and pick files and writes the rules of
docs/qc_laufvergleich_01_contract.md, sections 4 and 5, down once more with
plain loops over traces and lags.

    python tests/applications/laufvergleich_reference.py vergleich.json
"""
from __future__ import annotations

import json
import math
import statistics
import struct
import sys
from pathlib import Path

import numpy as np

SMALL = 1e-300


def deck_value(path: Path, name: str) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"({name})"):
            return line.split("=", 1)[1].split()[0]
    raise KeyError(name)


def table(path: Path, skip: int) -> list[tuple[float, float]]:
    lines = [line.split() for line in path.read_text().splitlines() if line.strip()][skip:]
    return [(float(fields[0]), float(fields[1 if skip == 0 else 2])) for fields in lines]


def su(path: Path) -> dict[tuple[int, int], np.ndarray]:
    """Traces by receiver position in millimetres."""

    blob, start, traces = path.read_bytes(), 0, {}
    while start < len(blob):
        scale = struct.unpack_from("<h", blob, start + 70)[0]
        assert scale == -1000
        x, y = struct.unpack_from("<ii", blob, start + 80)
        count = struct.unpack_from("<H", blob, start + 114)[0]
        traces[x, y] = np.array(struct.unpack_from(f"<{count}f", blob, start + 240), dtype=float)
        start += 240 + 4 * count
    return traces


def biquads(order: int, corner: float, dt: float, high: bool) -> list[tuple[list[float], list[float]]]:
    """Butterworth of even order by the bilinear transform with a pre-warped corner."""

    assert order % 2 == 0
    k, result = math.tan(math.pi * corner * dt), []
    for index in range(order // 2):
        damping = 2.0 * math.sin(math.pi * (2 * index + 1) / (2 * order))
        norm = 1.0 + damping * k + k * k
        numerator = [1.0 / norm, -2.0 / norm, 1.0 / norm] if high else [k * k / norm, 2 * k * k / norm, k * k / norm]
        result.append((numerator, [2.0 * (k * k - 1.0) / norm, (1.0 - damping * k + k * k) / norm]))
    return result


def filtered(values: np.ndarray, sections: list[tuple[list[float], list[float]]]) -> np.ndarray:
    for (b0, b1, b2), (a1, a2) in sections:
        x1 = x2 = y1 = y2 = 0.0
        out = np.zeros_like(values)
        for index, x in enumerate(values):
            y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            out[index], x2, x1, y2, y1 = y, x1, x, y1, y
        values = out
    return values


def measures(d: np.ndarray, u: np.ndarray, w: np.ndarray, reach: int, dt: float) -> dict[str, float]:
    count = d.size
    wd = w * d

    def correlation(k: int) -> float:
        moved = np.zeros(count)
        low, high = max(0, -k), min(count, count - k)
        moved[low:high] = u[low + k : high + k]
        wu = w * moved
        size = math.sqrt(float(wu @ wu)) * math.sqrt(float(wd @ wd))
        return float(wu @ wd) / size if size > SMALL else 0.0

    best_k = 0
    best = correlation(0)
    for k in range(1, reach + 1):
        for candidate in (-k, k):
            value = correlation(candidate)
            if value > best:
                best, best_k = value, candidate
    wu = w * u
    zero = correlation(0)
    return {
        "relative_error": math.sqrt(float((wu - wd) @ (wu - wd)) / float(wd @ wd)), "correlation": zero, "one_minus_c": 1.0 - zero,
        "rms_ratio": math.sqrt(float(wu @ wu) / float(wd @ wd)), "best_correlation": best, "lag_ms": 1000.0 * best_k * dt,
        "at_edge": reach > 0 and abs(best_k) == reach,
    }


def shots_of(text: str) -> list[int]:
    result = []
    for part in filter(None, (item.strip() for item in text.split(","))):
        ends = [int(value) for value in part.split("-")]
        result += range(ends[0], ends[-1] + 1)
    return result


def evaluate(call_path: Path) -> dict:
    call = json.loads(call_path.read_text(encoding="utf-8"))
    root = call_path.resolve().parent
    observed = {key: root / value for key, value in call["observed"].items()}
    sources, receivers = table(observed["sources"], 1), table(observed["receivers"], 0)
    prefix, dt = {}, 0.0
    numbers: dict[str, dict[int, int]] = {}
    for side in "AB":
        folder = root / call["runs"][side]["folder"]
        deck = folder / call["runs"][side]["forward"]
        prefix[side] = folder / deck_value(deck, "SEIS_FILE_VY")
        dt = float(deck_value(deck, "DT")) * int(deck_value(deck, "NDT"))
        own = table(folder / deck_value(deck, "SOURCE_FILE"), 1)
        numbers[side] = {index + 1: own.index(place) + 1 for index, place in enumerate(sources) if place in own}
    sections = []
    if call["filter"]:
        settings = call["filter"]
        if settings["high_hz"]:
            sections += biquads(settings["order"], settings["high_hz"], dt, False)
        if settings["low_hz"]:
            sections += biquads(settings["order"], settings["low_hz"], dt, True)
    reach, edges, traces = int(math.floor(call["max_lag_s"] / dt + 1e-9)), call["offset_classes_m"], {}
    roles = {shot: role for role, text in call["roles"].items() for shot in shots_of(text)}
    for shot, role in sorted(roles.items()):
        if shot not in numbers["A"]:
            continue
        data = {"d": su(Path(f"{observed['traces']}_y.su.shot{shot}"))}
        data.update({side: su(Path(f"{prefix[side]}.shot{numbers[side][shot]}")) for side in "AB"})
        picks = [float(value) for value in Path(f"{observed['picks']}{shot}.dat").read_text().split()]
        for index, place in enumerate(receivers):
            key = (round(1000 * place[0]), round(1000 * place[1]))
            values = {}
            for name in "dAB":
                values[name] = filtered(data[name][key], sections)
                values[name][0] = 0.0
                if sections:
                    values[name][-1] = 0.0
            offset = math.dist(place, sources[shot - 1])
            group = [number for number in range(len(edges) - 1) if edges[number] <= offset < edges[number + 1]]
            for window, limits in enumerate(call["windows"]):
                w = np.empty(values["d"].size)
                for n in range(w.size):
                    t = (n + 1) * dt - picks[index]
                    gap = limits["from_s"] - t if t < limits["from_s"] else t - limits["to_s"] if t > limits["to_s"] else 0.0
                    w[n] = math.exp(-call["flank_per_s2"] * gap * gap)
                wd = w * values["d"]
                if group and float(wd @ wd) > 0:
                    traces[shot, index + 1, window] = {
                        "class": group[0], "role": role, "energy_share": float(wd @ wd) / float(values["d"] @ values["d"]),
                        "A": measures(values["d"], values["A"], w, reach, dt), "B": measures(values["d"], values["B"], w, reach, dt),
                    }
    return {"traces": traces, "verdict": verdict(call, traces)}


def verdict(call: dict, traces: dict) -> str | None:
    rule = call["decision"]
    present = {item["role"] for item in traces.values()}
    role = next(name for name in ("final", "development", "inversion") if name in present)
    better = set()
    counted = False
    for group in range(len(call["offset_classes_m"]) - 1):
        for window in range(len(call["windows"])):
            pairs = []
            for shot in sorted({key[0] for key in traces}):
                items = [item for key, item in traces.items() if key[0] == shot and key[2] == window and item["class"] == group and item["role"] == role]
                if items:
                    pairs.append(tuple(statistics.median(item[side][rule["measure"]] for item in items) for side in "AB"))
            if len(pairs) < rule["min_shots"]:
                continue
            counted = True
            gain = statistics.median(b - a for a, b in pairs)
            for side, size, reference, votes in (
                ("B", -gain, statistics.median(a for a, _ in pairs), sum(b < a for a, b in pairs)),
                ("A", gain, statistics.median(b for _, b in pairs), sum(a < b for a, b in pairs)),
            ):
                if size > 0 and size >= rule["min_absolute"] and size >= rule["min_relative"] * reference and votes / len(pairs) >= rule["min_shot_share"]:
                    better.add(side)
    if not counted:
        return None
    return "gegenläufig" if len(better) == 2 else better.pop() if better else "nicht unterscheidbar"


if __name__ == "__main__":
    print(evaluate(Path(sys.argv[1]))["verdict"])
