"""Phase check and start report (contract section 6); report only, nothing is written to a deck."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, hilbert, sosfilt

from tools.denise_case.seismic import read_su

from .core import DEFAULT_CLASSES, _path, constant_ms, fd_onsets, load_inputs, pick_reasons

PHASES = np.radians(np.arange(-180, 180, 5))


def _read_shot(path: Path, nrec: int):
    traces = read_su(path, component="check")
    if len(traces) != nrec:
        raise ValueError(f"{path} holds {len(traces)} traces, expected {nrec}")
    return np.vstack([t.samples.astype(float) for t in traces]), traces[0].dt_s


def _window(t, pick, minus, plus, gamma):
    lo, hi = pick - minus, pick + plus
    dd = np.where(t > hi, t - hi, np.where(t < lo, t - lo, 0.0))
    return np.exp(-gamma * dd ** 2)


def stf_filter(D, S, W, use, k0, nw):
    """Least-squares filter v with W * (S conv v) ~ W * D over the traces ``use`` (lags -k0 .. nw - k0 - 1)."""
    ns = D.shape[1]
    A = np.zeros((nw, nw))
    b = np.zeros(nw)
    for r in np.nonzero(use)[0]:
        g = np.concatenate([S[r, k0:], np.zeros(k0)])
        C = np.zeros((ns, nw))
        for l in range(nw):
            C[l:, l] = g[:ns - l]
        Cw = C * W[r][:, None]
        A += Cw.T @ Cw
        b += Cw.T @ (W[r] * D[r])
    if not np.any(A):
        return None
    return np.linalg.solve(A + 1e-3 * np.mean(np.diag(A)) * np.eye(nw), b)


def trace_measures(wd, w, p, lags):
    """M1 (lag of the local maximum uphill from 0), M2 (best rotation, deg), M3 (zero-lag correlation)."""
    nd = np.linalg.norm(wd)
    wp = w * p
    npp = np.linalg.norm(wp)
    if nd == 0 or npp == 0:
        return np.nan, np.nan, np.nan
    m3 = float(wd @ wp / nd / npp)
    cc = np.empty(lags.size)
    for q, k in enumerate(lags):
        sh = np.roll(p, k)
        if k > 0:
            sh[:k] = 0.0
        elif k < 0:
            sh[k:] = 0.0
        ws = w * sh
        n = np.linalg.norm(ws)
        cc[q] = wd @ ws / nd / n if n > 0 else -np.inf
    k = int(np.nonzero(lags == 0)[0][0])
    while 0 < k < lags.size - 1 and (cc[k + 1] > cc[k] or cc[k - 1] > cc[k]):
        k = k + 1 if cc[k + 1] > cc[k - 1] else k - 1
    hp = np.imag(hilbert(p, N=1 << int(np.ceil(np.log2(2 * p.size)))))[:p.size]
    best, phi = -np.inf, np.nan
    for a in PHASES:
        q = w * (np.cos(a) * p - np.sin(a) * hp)
        n = np.linalg.norm(q)
        c = wd @ q / nd / n if n > 0 else -np.inf
        if c > best:
            best, phi = c, a
    return int(lags[k]), float(np.degrees(phi)), m3


def check(cfg: dict, base: Path, *, progress=print) -> dict:
    ch = cfg["check"]
    # its own setting: here c ties the picks to the FD onsets, in invert to the travel times of the solver
    constant = constant_ms(ch.get("constant_c_ms"), "check.constant_c_ms")
    inp = load_inputs(cfg, base)
    f = float(ch["f_start_hz"])
    T = 1.0 / f
    order = int(ch.get("filter_order", 6))
    minus, plus = float(ch.get("tw_minus_s", 0.005)), float(ch.get("tw_plus_s", 0.15))
    gamma = float(ch.get("gamma", 1e5))
    offc = float(ch.get("offsetc_stf_m", 15.0))
    lag_pre, lag_post = float(ch.get("stf_lag_pre_s", 0.05)), float(ch.get("stf_lag_post_s", 0.2))
    min_offset = float(cfg.get("inversion", {}).get("min_offset_m", 0.55))
    bias_max = float(cfg.get("inversion", {}).get("bias_offset_max_m", 5.0))
    edges = tuple(cfg.get("offset_classes_m", DEFAULT_CLASSES))
    nshot, nrec = inp.picks.shape
    onset = fd_onsets(ch["synthetic"], base, nshot, nrec, threshold=float(cfg.get("onsets", {}).get("threshold", 0.1)),
                       rule=str(cfg.get("onsets", {}).get("rule", "envelope")))
    raw = inp.picks - onset
    use = np.isfinite(raw) & (pick_reasons(cfg, inp) == 0)
    near = use & (inp.offset <= bias_max)
    n_near = int(near.sum())
    if constant is not None:
        c = constant * 1e-3
    else:
        c = float(np.median(raw[near])) if n_near else 0.0
    if constant is None and not n_near:
        # invert stops here; check is report-only, so it goes on with c = 0 and says so
        progress(f"check: warning: no picks with {min_offset:g} m < offset <= {bias_max:g} m, constant c set to 0")
    kin = raw - c
    M1 = np.full((nshot, nrec), np.nan)
    M2 = M1.copy()
    M3 = M1.copy()
    dt_dec = None
    for s in range(nshot):
        progress(f"check: shot {s + 1}")
        D, dt = _read_shot(_path(base, ch["observed"].format(shot=s + 1)), nrec)
        S, dts = _read_shot(_path(base, ch["synthetic"].format(shot=s + 1)), nrec)
        if D.shape != S.shape or abs(dt - dts) > 1e-12:
            raise ValueError(f"shot {s + 1}: observed and synthetic differ in shape or sampling")
        q = max(1, int(np.floor(1.0 / (20.0 * f * dt))))
        sos = butter(order, f, fs=1.0 / dt, output="sos")
        D = sosfilt(sos, D, axis=-1)[:, q - 1::q]
        S = sosfilt(sos, S, axis=-1)[:, q - 1::q]
        dt_dec = dt * q
        t = (np.arange(D.shape[1]) + 1) * dt_dec
        live = use[s] & (np.abs(D).max(1) > 0)
        W = np.zeros_like(D)
        for r in np.nonzero(live)[0]:
            W[r] = _window(t, inp.picks[s, r], minus, plus, gamma)
        k0 = int(round(lag_pre / dt_dec))
        nw = k0 + int(round(lag_post / dt_dec)) + 1
        v = stf_filter(D, S, W, live & (inp.offset[s] < offc), k0, nw)
        if v is None:
            continue
        P = np.stack([np.convolve(np.concatenate([S[r, k0:], np.zeros(k0)]), v)[:D.shape[1]] for r in range(nrec)])
        L = int(round(0.5 * T / dt_dec))
        lags = np.arange(-L, L + 1)
        for r in np.nonzero(live)[0]:
            k, phi, m3 = trace_measures(W[r] * D[r], W[r], P[r], lags)
            if np.isfinite(m3):
                M1[s, r] = k * dt_dec
                M2[s, r] = phi
                M3[s, r] = m3
    M4 = kin - M1
    same = (np.abs(M2) <= 45.0) & (np.abs(M4) <= T / 8)
    valid = use & np.isfinite(M3)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = valid & (inp.offset > a) & (inp.offset <= b)
        n = int(m.sum())
        if n == 0:
            rows.append({"offset_m": [a, b], "n": 0})
            continue
        frac_kin = float(np.mean(np.abs(kin[m]) <= T / 4))
        med_kin = float(np.median(kin[m]))
        frac_same = float(np.mean(same[m]))
        rows.append({"offset_m": [a, b], "n": n, "kinematic_fraction_within_T4": frac_kin,
                     "kinematic_median_ms": med_kin * 1e3, "kinematics_met": bool(frac_kin >= 0.9 and abs(med_kin) <= T / 8),
                     "same_phase_fraction": frac_same, "phase_met": bool(frac_same >= 0.8),
                     "M1_median_ms": float(np.median(M1[m]) * 1e3), "M2_median_deg": float(np.median(M2[m])),
                     "M3_median": float(np.median(M3[m])), "M4_median_ms": float(np.median(M4[m]) * 1e3)})
    out_dir = _path(base, cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "check_traces.csv", "w", encoding="ascii") as fcsv:
        fcsv.write("shot,receiver,offset_m,kinematic_ms,M1_ms,M2_deg,M3,M4_ms,same_phase\n")
        for s, r in zip(*np.nonzero(valid)):
            fcsv.write(f"{s + 1},{r + 1},{inp.offset[s, r]:.3f},{kin[s, r] * 1e3:.3f},{M1[s, r] * 1e3:.3f},"
                       f"{M2[s, r]:.0f},{M3[s, r]:.4f},{M4[s, r] * 1e3:.3f},{int(same[s, r])}\n")
    summary = {"command": "check", "contract": "docs/s6_startmodell_01_contract.md", "f_start_hz": f, "T_ms": T * 1e3,
               "filter_order": order, "window_s": [minus, plus], "gamma": gamma, "offsetc_stf_m": offc,
               "constant_c_ms": c * 1e3, "constant_c_traces": n_near, "decimated_dt_s": dt_dec, "inputs": inp.files, "classes": rows}
    if constant is not None:
        summary.update(constant_c_ms=constant, constant_c_source="fixed")
    (out_dir / "check.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out_dir / "check.md").write_text(check_markdown(summary), encoding="utf-8")
    return summary


def check_markdown(s: dict) -> str:
    T = s["T_ms"]
    lines = ["# Phasenprüfung und Startbericht (S6-STARTMODELL-01)", "",
             f"Startfrequenz {s['f_start_hz']:g} Hz, T = {T:.1f} ms; kausaler Tiefpass Ordnung {s['filter_order']}; "
             f"Fenster Pick − {1e3 * s['window_s'][0]:g} ms … + {1e3 * s['window_s'][1]:g} ms; Konstante c {s['constant_c_ms']:.2f} ms "
             + ("(vorgegeben)." if s.get("constant_c_source") == "fixed"
                else f"(Median aus {s['constant_c_traces']} nahen Spuren)." if s.get("constant_c_traces", 1)
                else "(keine nahen Spuren: c auf 0 gesetzt, Kinematik ohne Abgleich)."), "",
             f"Kinematik erfüllt: mindestens 90 % der Spuren mit |Pick − FD-Einsatz − c| ≤ T/4 ({T / 4:.1f} ms) und |Median| ≤ T/8 ({T / 8:.1f} ms).",
             f"Phase erfüllt: mindestens 80 % der Spuren mit gleicher Phase (|M2| ≤ 45° und |M4| ≤ T/8).", "",
             "| Offset (m) | Spuren | Kinematik | Anteil ≤ T/4 | Median (ms) | Phase | gleiche Phase | M1 (ms) | M2 (°) | M3 |",
             "|---|---:|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in s["classes"]:
        a, b = r["offset_m"]
        if r["n"] == 0:
            lines.append(f"| {a:g}–{b:g} | 0 | – | – | – | – | – | – | – | – |")
            continue
        lines.append(f"| {a:g}–{b:g} | {r['n']} | {'erfüllt' if r['kinematics_met'] else 'nicht erfüllt'} | "
                     f"{100 * r['kinematic_fraction_within_T4']:.0f} % | {r['kinematic_median_ms']:+.1f} | "
                     f"{'erfüllt' if r['phase_met'] else 'nicht erfüllt'} | {100 * r['same_phase_fraction']:.0f} % | "
                     f"{r['M1_median_ms']:+.1f} | {r['M2_median_deg']:+.0f} | {r['M3_median']:+.2f} |")
    lines += ["", "Dieser Bericht ändert keine Einstellung. Ob Offsets beschränkt werden, entscheidet die Anwenderin.", ""]
    return "\n".join(lines)
