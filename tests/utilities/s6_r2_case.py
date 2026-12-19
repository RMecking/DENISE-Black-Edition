"""Reference R2 of S6-STARTMODELL-01 (docs/s6_startmodell_01_contract.md, section 7).

Synthetic hill case.  The picks are FD onsets of ``denise`` MODE 0 runs in the
true model; they never come from the tomography solver.  Usage (needs a built
``denise``, ``mpirun`` and SciPy; minutes of CPU per run)::

    python -m tests.utilities.s6_r2_case <workdir> --wave SH|PSV-P --denise bin/denise

Writes ``<workdir>/r2c_result.json`` (second reference run, contract section 10:
first-break picks, divergence trace for PSV, arms R, Rn, A, An; since the
Owner decision E11, section 11, the FD onsets use the pick rule as well).  The smoothing
list and the evaluated setting are fixed here: ``SMOOTHING``, ``PRIMARY``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tests.utilities import sh_topo_fs_case as case

DH = 0.1
FW = 30
FD = 4
NX = 660                     # 60 m of soil between the frames
NSHOT = 12
REC_STEP = 5                 # every 0.5 m
FC = 25.0
SMOOTHING = [[10, 10], [30, 30], [100, 100]]
PRIMARY = [30, 30]
LIMITS = {"S1": 0.40, "S2": 0.50, "S3": 0.005}
AIR = {"vs": 40.0, "vp": 80.0, "rho": 1600.0, "qs": 30.0, "qp": 30.0}

WAVE = {
    "SH": dict(ny=305, physics=5, free_surf=0, topo=1, dt=8e-5, time=0.35, main="vs",
               files=("vs", "rho", "qs"), comp="y", seismo=1),
    "PSV-P": dict(ny=280, physics=1, free_surf=1, topo=None, dt=5e-5, time=0.22, main="vp",
                  files=("vp", "vs", "rho", "qp", "qs"), comp="div", seismo=3),
}


def top_rows(wave: str) -> np.ndarray:
    """First soil row (1-based) per column: a hill 4 m high (SH) or flat (PSV)."""
    i = np.arange(1, NX + 1)
    if wave == "PSV-P":
        return np.ones(NX, int)
    t = 75.0 - 40.0 * np.exp(-(((i - 0.5 * (NX + 1)) * DH) / 12.0) ** 2)
    t = np.rint(t).astype(int)
    h = FD // 2
    t[:FW + h + 1] = t[FW + h + 1]
    t[-FW - h - 1:] = t[-FW - h - 2]
    return t


def models(wave: str):
    """True and start models, x-major [i, j]; depth below the first soil row."""
    w = WAVE[wave]
    ny = w["ny"]
    top = top_rows(wave)
    j = np.arange(1, ny + 1)[None, :]
    soil = j >= top[:, None]
    d = (j - top[:, None]) * DH
    x = np.arange(1, NX + 1)[:, None] * DH
    xc = 0.5 * (NX + 1) * DH
    base = np.minimum(200.0 + 10.4 * np.clip(d, 0, None), 450.0)
    layer = (np.abs(x - xc) <= 10.0) & (d >= 2.0) & (d <= 6.0)
    vs_true = np.where(layer, 1.3 * base, base)
    vs_start = np.where(d < 8.0, 0.9 * base, base)
    out = {}
    for name, vs in (("true", vs_true), ("start", vs_start)):
        m = {"vs": vs, "vp": 2.0 * vs, "rho": 1800.0 + 0 * vs, "qs": 50.0 + 0 * vs, "qp": 50.0 + 0 * vs}
        out[name] = {k: np.where(soil, m[k], AIR[k]).astype("<f4") for k in w["files"]}
    return soil, top, out


def write_models(prefix: Path, m: dict) -> None:
    for k, a in m.items():
        a.tofile(Path(f"{prefix}.{k}"))


def geometry(wave: str):
    top = top_rows(wave)
    xs = np.linspace(FW + 15, NX - FW - 15, NSHOT).round().astype(int)
    src = [(i, top[i - 1] + 2) for i in xs]
    rec = [(i, top[i - 1] + 1) for i in range(FW + 6, NX - FW - 4, REC_STEP)]
    return src, rec


def write_case(root: Path, wave: str) -> dict:
    w = WAVE[wave]
    for name in ("model", "source", "receiver", "su", "log", "mask", "picks"):
        (root / name).mkdir(parents=True, exist_ok=True)
    soil, top, m = models(wave)
    soil.astype("<f4").tofile(root / "mask/soil.bin")
    write_models(root / "model/true", m["true"])
    write_models(root / "model/start", m["start"])
    src, rec = geometry(wave)
    (root / "source/src.dat").write_text(f"{len(src)}\n" + "".join(
        f"{i * DH:.4f} 0.0 {j * DH:.4f} 0.0 {FC} 1.0 0.0 1\n" for i, j in src), encoding="ascii")
    (root / "receiver/rec.dat").write_text("".join(f"{i * DH:.4f} {j * DH:.4f}\n" for i, j in rec), encoding="ascii")
    case.write_workflow(root / "wf.inp", [case.workflow_row()])
    return {"soil": soil, "src": src, "rec": rec}


def stable_dt(root: Path, wave: str, model: str) -> float:
    """The case's DT, or smaller if the model is faster than the true model (FD4 limit
    DH / (sqrt(2) * 7/6 * cmax), with 10 % for the viscoelastic cmax and 15 % margin)."""
    w = WAVE[wave]
    fast = "vp" if wave == "PSV-P" else "vs"
    vmax = float(np.fromfile(root / f"{model}.{fast}", "<f4").max())
    return min(w["dt"], 0.85 * DH / (np.sqrt(2.0) * 7.0 / 6.0 * 1.1 * vmax))


def deck(root: Path, wave: str, name: str, model: str) -> str:
    w = WAVE[wave]
    path = f"{name}.inp"
    case.write_deck(root / path, topo=w["topo"], MODE=0, PHYSICS=w["physics"], FREE_SURF=w["free_surf"],
                    NX=NX, NY=w["ny"], DH=DH, FW=FW, FD_ORDER=FD, TIME=w["time"],
                    DT=f"{stable_dt(root, wave, model):.4e}",
                    FPML=FC, SOURCE_FILE="source/src.dat", REC_FILE="receiver/rec", MFILE=model,
                    SEISMO=w["seismo"], SEIS_FILE_VX=f"su/{name}_x.su", SEIS_FILE_VY=f"su/{name}_y.su",
                    SEIS_FILE_CURL=f"su/{name}_curl.su", SEIS_FILE_DIV=f"su/{name}_div.su",
                    LOG_FILE=f"log/{name}", TESTSHOTS="1, 12, 1")
    return path


def _model_digest(root: Path, deck_name: str) -> str:
    """sha256 over the model files a deck reads (MFILE + suffixes)."""
    import hashlib
    import re
    text = (root / deck_name).read_text(encoding="ascii")
    prefix = re.search(r"\(MFILE\) = (\S+)", text).group(1)
    h = hashlib.sha256()
    for f in sorted((root / prefix).parent.glob((root / prefix).name + ".*")):
        if f.suffix.lstrip(".") in ("vs", "vp", "rho", "qs", "qp"):
            h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def run(binary: str, mpiexec: str, root: Path, deck_name: str, reuse: bool = False, comp: str = "y") -> None:
    done = root / "log" / f"{deck_name}.stdout"
    digest = _model_digest(root, deck_name)
    stamp = root / "log" / f"{deck_name}.model_sha256"
    if reuse and done.is_file() and stamp.is_file() and stamp.read_text() == digest and all(
            (root / f"su/{deck_name[:-4]}_{comp}.su.shot{s}").is_file() for s in range(1, NSHOT + 1)):
        return
    r = subprocess.run([mpiexec, "--oversubscribe", "-n", "1", binary, deck_name, "wf.inp"], cwd=root,
                       text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=7200)
    (root / "log" / f"{deck_name}.stdout").write_text(r.stdout, encoding="utf-8")
    if r.returncode == 0:
        stamp.write_text(digest)
    if r.returncode != 0:
        raise RuntimeError(f"denise {deck_name} failed:\n{r.stdout[-3000:]}")


def onsets(root: Path, name: str, nrec: int, comp: str = "y", rule: str = "first_break") -> np.ndarray:
    """FD onsets with the rule of the picks (Owner decision E11, contract section 11)."""
    from tools.denise_tomo.core import fd_onsets
    return fd_onsets(f"su/{name}_{comp}.su.shot{{shot}}", root, NSHOT, nrec, rule=rule)


def first_breaks(root: Path, name: str, nrec: int, comp: str) -> np.ndarray:
    """Pick rule "first break" of contract section 10 on the unfiltered trace."""
    return onsets(root, name, nrec, comp, rule="first_break")


NOISE_MS = 1.5
NOISE_SEED = 20261218
LIMITS_A = {"A1": 0.40, "A2": 0.50, "A3": 0.005, "A5_ms": 2.5}
F_PICK, F_REF, Q = 25.0, 5.0, 50.0


def write_picks(root: Path, prefix: str, picks: np.ndarray) -> None:
    for s in range(NSHOT):
        (root / f"picks/{prefix}{s + 1}.dat").write_text(
            "".join(f"{(t if np.isfinite(t) else 0.0):.8f}\n" for t in picks[s]), encoding="ascii")


def c_rms(picks, on, offset):
    raw = picks - on
    near = np.isfinite(raw) & (offset <= 5.0)
    c = float(np.median(raw[near]))
    return rms(raw - c), rms(raw), c


def rms(a) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a * a)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--wave", default="SH", choices=sorted(WAVE))
    ap.add_argument("--denise", required=True)
    ap.add_argument("--mpiexec", default="mpirun")
    ap.add_argument("--reuse", action="store_true", help="keep finished runs of the same deck")
    args = ap.parse_args(argv)
    root = Path(args.workdir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    wave, w = args.wave, WAVE[args.wave]
    comp, main_file = w["comp"], w["main"]
    binary = str(Path(args.denise).resolve())
    repo = Path(__file__).resolve().parents[2]
    geo = write_case(root, wave)
    nrec = len(geo["rec"])
    soil = geo["soil"]
    src = np.array([(i * DH, j * DH) for i, j in geo["src"]])
    rec = np.array([(i * DH, j * DH) for i, j in geo["rec"]])
    offset = np.hypot(rec[None, :, 0] - src[:, None, 0], rec[None, :, 1] - src[:, None, 1])

    def fwd(names_models, reuse=args.reuse):
        with ThreadPoolExecutor(3) as ex:
            list(ex.map(lambda a: run(binary, args.mpiexec, root, deck(root, wave, *a), reuse, comp), names_models))

    fwd([("true", "model/true"), ("start", "model/start")])
    picks = first_breaks(root, "true", nrec, comp)
    write_picks(root, "pick", picks)
    rng = np.random.default_rng(NOISE_SEED)
    noisy = picks + rng.normal(0.0, NOISE_MS * 1e-3, picks.shape)
    write_picks(root, "noisy", noisy)

    base_cfg = {"grid": {"nx": NX, "ny": w["ny"], "dh": DH}, "wave": wave,
                "sources": "source/src.dat", "receivers": "receiver/rec.dat", "overwrite": True}
    if w["topo"]:
        base_cfg.update({"mask": "mask/soil.bin", "fw": FW, "fdorder": FD})
    qname = "qs" if main_file == "vs" else "qp"

    def tool(cmd, cfg, name):
        path = root / f"{name}.json"
        path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "tools.denise_tomo", cmd, str(path)], cwd=repo, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        (root / f"log/{name}.stdout").write_text(r.stdout, encoding="utf-8")
        (root / f"log/{name}.stderr").write_text(r.stderr, encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
        return r.stdout

    # build (arm A start)
    build_cfg = dict(base_cfg, picks={"format": "denise", "prefix": "picks/pick"},
                     build={"out_prefix": "model/build", "vmax_m_s": 5000.0, "rho": {"value": 1800.0},
                            "qs": Q, "qp": Q, "air": AIR, "overwrite": True,
                            **({"vp_vs_ratio": 2.0} if wave == "PSV-P" else {})},
                     dispersion={"pick_frequency_hz": F_PICK, "reference_frequency_hz": F_REF})
    build_report = json.loads(tool("build", build_cfg, "build"))
    fwd([("build", "model/build")])

    arms = {
        "R": dict(mode="relative", start="start", picks="pick", smoothing=SMOOTHING),
        "Rn": dict(mode="relative", start="start", picks="noisy", smoothing=[PRIMARY], sigma=NOISE_MS),
        "A": dict(mode="absolute", start="build", picks="pick", smoothing=SMOOTHING),
        "An": dict(mode="absolute", start="build", picks="noisy", smoothing=[PRIMARY], sigma=NOISE_MS),
    }
    runs = []
    reports = {}
    for arm, a in arms.items():
        inv = {"mode": a["mode"], "cell_m": 1.0, "smoothing": a["smoothing"], "min_hits": 10}
        if "sigma" in a:
            inv["sigma_ms"] = a["sigma"]
        cfg = dict(base_cfg, picks={"format": "denise", "prefix": f"picks/{a['picks']}"},
                   model={"velocity_in": f"model/{a['start']}.{main_file}",
                          "velocity_out": f"model/tomo{arm}.{main_file}"},
                   inversion=inv, output_dir=f"tomo{arm}")
        if a["mode"] == "relative":
            cfg["onsets"] = {"synthetic": f"su/{a['start']}_{comp}.su.shot{{shot}}", "threshold": 0.1,
                             "rule": "first_break"}
        else:
            cfg["dispersion"] = {"pick_frequency_hz": F_PICK, "reference_frequency_hz": F_REF,
                                 "q": f"model/build.{qname}"}
        tool("invert", cfg, f"invert_{arm}")
        rep = json.loads((root / f"tomo{arm}/report.json").read_text(encoding="utf-8"))
        reports[arm] = rep
        for res in rep["results"]:
            name = Path(res["model"]["path"]).stem
            for k in w["files"]:
                if k != main_file:
                    shutil.copyfile(root / f"model/{a['start']}.{k}", root / f"model/{name}.{k}")
            runs.append((arm, a, res, name))
    fwd([(name, f"model/{name}") for _, _, _, name in runs])

    _, _, m = models(wave)
    vt = m["true"][main_file]
    from tools.denise_tomo import eikonal
    fac = 1.0 - np.log(F_PICK / F_REF) / (np.pi * Q)
    vt_pick = np.where(soil, vt / fac, vt).T.astype(float)
    tt_true = eikonal.solve(np.where(soil.T, 1.0 / vt_pick, 1.0), soil.T, DH, [tuple(p) for p in src], skin=True)
    T_true = np.stack([tt_true.at(k, rec[:, 0], rec[:, 1]) for k in range(NSHOT)])
    sel = np.isfinite(picks) & (offset > 0.55)
    shift_true_ms = float(np.median((picks - T_true)[sel]) * 1e3)
    d = np.clip((np.arange(1, w["ny"] + 1)[None, :] - top_rows(wave)[:, None]) * DH, 0, None)
    fit = soil & (d <= 15.0)
    g_line, v0_line = np.polyfit(d[fit], vt[fit].astype(float), 1)

    out = {"wave": wave, "component": comp, "contract": "docs/s6_startmodell_01_contract.md section 10",
           "primary": PRIMARY, "limits_R": LIMITS, "limits_A": LIMITS_A, "n_picks": int(np.isfinite(picks).sum()),
           "onset_rule": "first_break",
           "pick_minus_envelope_onset_true_median_ms": float(np.nanmedian(
               picks - onsets(root, "true", nrec, comp, rule="envelope")) * 1e3),
           "A0": {"build_v0_m_s": build_report["v0_m_s"], "build_g_1_s": build_report["g_1_s"],
                  "line_v0_m_s": float(v0_line), "line_g_1_s": float(g_line),
                  "dispersion": build_report.get("dispersion")},
           "shift_true_ms": shift_true_ms, "results": []}
    base_on = {s_: onsets(root, s_, nrec, comp) for s_ in ("start", "build")}
    for arm, a, res, name in runs:
        v0 = m["start"][main_file] if a["start"] == "start" else np.fromfile(root / f"model/build.{main_file}", "<f4").reshape(NX, w["ny"])
        tag = name[len("tomo" + arm):]
        v = np.fromfile(root / f"model/{name}.{main_file}", "<f4").reshape(NX, w["ny"])
        sup = np.fromfile(root / f"tomo{arm}/supported{tag}.bin", "<f4").reshape(NX, w["ny"]) > 0.5
        on = onsets(root, name, nrec, comp)
        used = noisy if a["picks"] == "noisy" else picks
        e_end, raw_end, c_end = c_rms(used, on, offset)
        e_start, raw_start, c_start = c_rms(used, base_on[a["start"]], offset)
        e_free, _, _ = c_rms(picks, on, offset)
        e_free0, _, _ = c_rms(picks, base_on[a["start"]], offset)
        err0 = rms(((v0 - vt) / vt)[sup])
        err1 = rms(((v - vt) / vt)[sup])
        outside = soil & ~sup
        s3 = float(np.max(np.abs(v[outside] / v0[outside] - 1))) if outside.any() else 0.0
        s4 = bool(np.array_equal(v[~soil].view(np.uint32), v0[~soil].view(np.uint32))) and all(
            (root / f"model/{name}.{k}").read_bytes() == (root / f"model/{a['start']}.{k}").read_bytes()
            for k in w["files"] if k != main_file)
        row = {"arm": arm, "smoothing": res["smoothing"], "model": name, "counts": not arm.endswith("n") and res["smoothing"] == PRIMARY,
               "ratio_1": e_end / e_start, "rms_c_start_ms": e_start * 1e3, "rms_c_end_ms": e_end * 1e3,
               "ratio_1_without_c": raw_end / raw_start, "c_start_ms": c_start * 1e3, "c_end_ms": c_end * 1e3,
               "ratio_1_vs_noise_free_picks": e_free / e_free0,
               "ratio_2": err1 / err0, "model_err_start": err0, "model_err_end": err1,
               "max_change_outside": s3, "bytes_identical": s4, "supported_nodes": int(sup.sum()),
               "ray_rms_start_ms": res["history"][0]["rms_ms"], "ray_rms_end_ms": res["rms_end_ms"], "stop": res["stop"]}
        if a["mode"] == "relative":
            row.update(S1_pass=row["ratio_1"] <= LIMITS["S1"], S2_pass=row["ratio_2"] <= LIMITS["S2"],
                       S3_pass=s3 <= LIMITS["S3"], S4_pass=s4)
        else:
            tot = res["absolute_total_shift_ms"]
            row.update(A1_pass=row["ratio_1"] <= LIMITS_A["A1"], A2_pass=row["ratio_2"] <= LIMITS_A["A2"],
                       A3_pass=s3 <= LIMITS_A["A3"], A4_pass=s4, A5_shift_ms=tot,
                       A5_error_ms=tot - shift_true_ms, A5_pass=abs(tot - shift_true_ms) <= LIMITS_A["A5_ms"])
        out["results"].append(row)
    (root / "r2c_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
