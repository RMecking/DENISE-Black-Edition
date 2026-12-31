"""Fixed measures per trace, their aggregation and the decision rule (contract, sections 4 and 5)."""
from __future__ import annotations

from typing import Any

import numpy as np

POLARITY_MARGIN = 0.1
WEAK_FACTOR = 10.0
NEGLIGIBLE_WEIGHT = 1e-12
NEIGHBOURS, FEWEST_NEIGHBOURS, WEAK_SHARE = 4, 3, 0.1
VALUES = ("relative_error", "correlation", "one_minus_c", "rms_ratio", "best_correlation", "lag_ms")
FLAGS = ("lag_at_edge", "polarity_suspect", "weak_synthetic")


def filter_traces(data: np.ndarray, dt_s: float, settings: dict[str, Any] | None) -> np.ndarray:
    """Causal Butterworth along the samples: low pass, then high pass."""

    result = np.asarray(data, dtype=float)
    if settings is None:
        return result
    from scipy.signal import butter, sosfilt

    for kind, corner in (("lowpass", settings["high_hz"]), ("highpass", settings["low_hz"])):
        if corner:
            result = sosfilt(butter(settings["order"], corner, btype=kind, fs=1.0 / dt_s, output="sos"), result, axis=-1)
    return result


def window_weights(times: np.ndarray, low: float, high: float, flank: float) -> np.ndarray:
    distance = np.maximum(np.maximum(low - times, times - high), 0.0)
    return np.where(distance == 0.0, 1.0, np.exp(-flank * distance**2))


def lagged_correlation(wd: np.ndarray, u: np.ndarray, w: np.ndarray, reach: int) -> np.ndarray:
    """c(k) of w(n)·u(n+k) with w(n)·d(n) for k = -reach..reach; u counts as 0 outside its samples."""

    support = np.flatnonzero(w > NEGLIGIBLE_WEIGHT)
    first, last = support[0], support[-1] + 1
    weight = w[first:last]
    padded = np.concatenate([np.zeros(reach), u, np.zeros(reach)])[first : last + 2 * reach]
    norm = np.sqrt(np.correlate(padded**2, weight**2, "valid")) * np.sqrt(np.sum(wd[first:last] ** 2))
    product = np.correlate(padded, weight * wd[first:last], "valid")
    return np.divide(product, norm, out=np.zeros_like(product), where=norm > 0)


def trace_measures(d: np.ndarray, u: np.ndarray, w: np.ndarray, dt_s: float, reach: int) -> dict[str, Any]:
    """Measures of one synthetic trace u against the observed trace d; both already without the samples that do not count."""

    wd, wu = w * d, w * u
    norm_d, norm_u = float(np.sqrt(np.sum(wd**2))), float(np.sqrt(np.sum(wu**2)))
    correlation = float(np.sum(wu * wd)) / (norm_u * norm_d) if norm_u > 0 else 0.0
    lags = np.arange(-reach, reach + 1)
    curve = lagged_correlation(wd, u, w, reach)
    best = max(range(curve.size), key=lambda index: (curve[index], -abs(int(lags[index]))))
    return {
        "relative_error": float(np.sqrt(np.sum((wu - wd) ** 2))) / norm_d,
        "correlation": correlation,
        "one_minus_c": 1.0 - correlation,
        "rms_ratio": norm_u / norm_d,
        "best_correlation": float(curve[best]),
        "lag_ms": float(lags[best]) * dt_s * 1000.0,
        "lag_at_edge": bool(reach and abs(int(lags[best])) == reach),
        "polarity_suspect": bool(float(np.max(-curve)) - float(curve[best]) > POLARITY_MARGIN),
        "norm": norm_u,
    }


def neighbour_ratios(norms: list[float | None]) -> list[float | None]:
    """Observed amplitude of every trace over the median of its neighbours in the receiver list; None if it does not count or has too few."""

    result: list[float | None] = []
    for index, value in enumerate(norms):
        before = [item for item in norms[:index] if item is not None][-NEIGHBOURS:]
        after = [item for item in norms[index + 1 :] if item is not None][:NEIGHBOURS]
        near = before + after
        result.append(value / float(np.median(near)) if value is not None and len(near) >= FEWEST_NEIGHBOURS else None)
    return result


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def per_shot(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Medians over the receivers for every shot, offset class, side and window; side 'beide' holds all of them."""

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for trace in traces:
        if trace["status"] == "zählt":
            for side in (trace["side"], "beide"):
                groups.setdefault((trace["shot"], trace["class"], side, trace["window"]), []).append(trace)
    result = []
    for (shot, offset_class, side, window), items in sorted(groups.items()):
        row: dict[str, Any] = {
            "shot": shot, "role": items[0]["role"], "class": offset_class, "side": side, "window": window, "traces": len(items),
            "energy_share": _median([item["energy_share"] for item in items]),
        }
        inside = [item for item in items if not (item["A"]["lag_at_edge"] or item["B"]["lag_at_edge"])]
        for name in VALUES:
            used = inside if name == "lag_ms" else items
            for run in ("A", "B"):
                row[f"{run}_{name}"] = _median([item[run][name] for item in used])
            a, b = row[f"A_{name}"], row[f"B_{name}"]
            row[f"difference_{name}"] = None if a is None or b is None else b - a
        for name in FLAGS:
            for run in ("A", "B"):
                row[f"{run}_{name}"] = sum(item[run][name] for item in items)
        result.append(row)
    return result


def cells(shots: list[dict[str, Any]], role: str, measure: str, decision: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Paired differences over the shots of one role, and which run is clearly better in each cell."""

    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in shots:
        if row["role"] == role and row["side"] == "beide":
            groups.setdefault((row["class"], row["window"]), []).append(row)
    result = []
    for (offset_class, window), rows in sorted(groups.items()):
        a = np.array([row[f"A_{measure}"] for row in rows])
        b = np.array([row[f"B_{measure}"] for row in rows])
        difference = np.array([row[f"difference_{measure}"] for row in rows])
        cell: dict[str, Any] = {
            "class": offset_class, "window": window, "role": role, "measure": measure, "shots": len(rows),
            "traces": sum(row["traces"] for row in rows), "median_A": float(np.median(a)), "median_B": float(np.median(b)),
            "median_difference": float(np.median(difference)),
            "quartile_low": float(np.percentile(difference, 25)), "quartile_high": float(np.percentile(difference, 75)),
            "shots_B_smaller": int(np.sum(difference < 0)), "shots_A_smaller": int(np.sum(difference > 0)),
            "shots_equal": int(np.sum(difference == 0)),
            "differences": {str(row["shot"]): float(value) for row, value in zip(rows, difference)},
            "energy_share": _median([row["energy_share"] for row in rows]),
        }
        cell["counts"] = decision is not None and len(rows) >= decision["min_shots"]
        cell["better"] = _clearly_better(cell, decision) if cell["counts"] else None
        result.append(cell)
    return result


def _clearly_better(cell: dict[str, Any], decision: dict[str, Any]) -> str | None:
    gain = -cell["median_difference"]
    for run, size, reference, votes in (
        ("B", gain, cell["median_A"], cell["shots_B_smaller"]), ("A", -gain, cell["median_B"], cell["shots_A_smaller"]),
    ):
        if (
            size > 0 and size >= decision["min_absolute"] and size >= decision["min_relative"] * reference
            and votes >= decision["min_shot_share"] * cell["shots"] - 1e-9
        ):
            return run
    return None


def conclusion(table: list[dict[str, Any]]) -> str | None:
    """Conclusion on the data, or None if no cell counts."""

    if not any(cell["counts"] for cell in table):
        return None
    winners = {cell["better"] for cell in table if cell["better"]}
    if winners == {"A", "B"}:
        return "gegenläufig"
    return winners.pop() if winners else "nicht unterscheidbar"
