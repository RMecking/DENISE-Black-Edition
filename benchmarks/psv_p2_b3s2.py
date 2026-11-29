#!/usr/bin/env python3
"""B3-S2 campaign for PSV-P-2: arms A/B/C/D/X, external objectives, R1-R9.

Every scientific setting and every threshold is read from the frozen
criteria file `benchmarks/psv_p2_criteria.json` (rev. 3); nothing numerical
that decides a criterion is defined here.  The steps are separate commands:

    build-filter   compile the unchanged production time filter as a helper
    prepare        bind the prepared models, write stage sources and cases
    run CASE       run one solver case under an explicit wall/RSS budget
    observe        copy the observation banks into the inversion cases
    calibration    true-model check and budget proposal from the runs cal-D,
                   eval-start-stage1 and eval-truth-stage1
    evalcases      write the external-objective forward cases of the arms
    assess         compute R1-R9 from the files (no solver)

`run` needs an Owner release of runs and budget; the budget is passed on the
command line and recorded, never defaulted.  Models come from
`benchmarks/psv_p2_b3s2_prepare.py`.  Outputs stay outside the repository
(DENISE_P2_B3S2_ROOT).
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[1]
CRITERIA = W / "benchmarks" / "psv_p2_criteria.json"
TEMPLATE = W / "par"
FIELDS = ("vp", "vs", "rho", "qp", "qs")
ARMS = ("A", "B", "C", "D", "X")
# Records 120..137 in parser order (src/read_par.c), defaults = absent records.
OPTIONAL_RECORDS = (
    ("MIGRATION_SOURCE_PREFIX", "unused_a"), ("MIGRATION_DATA_PREFIX", "unused_b"),
    ("MIGRATION_IMAGE_PREFIX", "unused_c"),
    ("OPT_STEP_SCALING", 0), ("OPT_WEIGHT_PRIMARY", 1.0), ("OPT_WEIGHT_RHO", 1.0),
    ("OPT_WEIGHT_Q", 1.0), ("OPT_DIAG_OUT", 0), ("OPT_PRECOND", 0),
    ("OPT_PRECOND_EPS", 0.005), ("OPT_ALPHA_ADAPT", 0),
    ("OPT_ALPHA_ADAPT_FACTOR", 2.0), ("OPT_LBFGS", 0), ("OPT_LBFGS_M", 5),
    ("STF_LENGTH", -1.0), ("SH_EXACT_SEGMENTS", 0), ("OPT_BOUNDS", 0),
)
# Which settings blocks of the criteria file each arm uses (criteria "arms").
ARM_SETTINGS = {"A": (), "B": ("scaling", "taper"), "C": ("scaling", "taper", "precond"),
                "D": ("scaling", "taper", "precond", "lbfgs"),
                "X": ("scaling", "taper", "precond", "lbfgs")}
NUMBER = r"(\d+(?:\.\d+)?)"
# Calibration (harness checks and budget proposal, not reconstruction criteria).
# Fixed before any run (script review S-3): the external objective of the
# forward at the true model must be at most this fraction of its value at the
# start model; bank (QUELLART 6, observations filtered afterwards) and
# evaluation forward (pre-filtered stage source, QUELLART 3) are the same
# linear operator, so only FP32 rounding remains.
CAL_TRUTH_RATIO_MAX = 1.0e-6
# Budget proposal: reserve factor on the calibrated worst case (Owner releases).
BUDGET_RESERVE = 1.5


# --------------------------------------------------------------------------
# Frozen rules, parsed strictly from the criteria file.

def _one(pattern, text, what):
    found = re.findall(pattern, text)
    if len(found) != 1:
        raise ValueError(f"criteria: cannot read {what} from {text!r}")
    return found[0]


def load_rules(path=CRITERIA):
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    b, inv, acq = c["b3s2"], c["b3s2"]["inversion"], c["b3s2"]["acquisition"]
    ev, rec = c["evaluation"], c["reconstruction_b3s2"]
    rev2, rev3, rev4 = rec["amendment_rev_2"], rec["amendment_rev_3"], rec["amendment_rev_4"]
    rev5 = rec["amendment_rev_5"]
    mask = [int(v) for v in _one(r"columns (\d+)\.\.(\d+), rows (\d+)\.\.(\d+)",
                                 ev["mask"], "mask")]
    near = _one(rf"within {NUMBER} m \(Euclidean\) of a training source, or within "
                rf"{NUMBER} m vertical distance of the receiver row", ev["near_zone"], "near zone")
    receivers = _one(rf"(\d+) receivers, x = (\d+)\.\.(\d+) m every (\d+) m, depth (\d+) m",
                     acq["receivers"], "receivers")
    physics = b["physics"]

    def percent(key, pattern):
        return float(_one(pattern, rec[key]["criterion"], key)) / 100.0
    rules = dict(
        grid=b["grid"], vs_floor=b["vs_floor_m_per_s"], model_sha256=b["model_sha256"],
        stages_hz=tuple(inv["stages_hz"]), filter_order=int(inv["filter_order"]),
        iterations=int(inv["iterations_per_stage"]), eps_scale=inv["eps_scale"],
        stepmax=int(inv["stepmax"]), scalefac=inv["scalefac"], limits=inv["limits"],
        source_depth_m=float(_one(rf"depth {NUMBER} m", acq["source"], "source depth")),
        training_x_m=tuple(float(x) for x in acq["training_x_m"]),
        control_x_m=tuple(float(x) for x in acq["control_x_m"]),
        receiver_count=int(receivers[0]),
        receiver_x_m=(float(receivers[1]), float(receivers[2]), float(receivers[3])),
        receiver_depth_m=float(receivers[4]),
        fw=int(_one(r"FW (\d+)", physics, "FW")),
        damping=float(_one(rf"DAMPING {NUMBER}", physics, "DAMPING")),
        fpml=float(_one(rf"FPML {NUMBER}", physics, "FPML")),
        fl=float(_one(rf"FL {NUMBER} Hz", physics, "FL")),
        q=float(_one(rf"Qp = Qs = {NUMBER}", physics, "Q")),
        mask_columns=(mask[0], mask[1]), mask_rows=(mask[2], mask[3]),
        bands=c["evaluation"]["bands_rows"],
        near_source_m=float(near[0]), near_receiver_m=float(near[1]),
        settings=c["settings"],
        pro=float(_one(rf"PRO = {NUMBER}", rev3["PRO"], "PRO")),
        r3=percent("R3", rf"decreases by at least {NUMBER} % of its start error"),
        r4=percent("R4", rf"decreases by at least {NUMBER} % of its start error"),
        r5=percent("R5", rf"more than {NUMBER} % of its start error above"),
        r6=percent("R6", rf"at least {NUMBER} %"),
        r9=percent("R9", rf"below {NUMBER} % of the masked RMS"),
        abort_rule=rev4["abort"], c_abort_rule=rev3["abort_of_C"],
        complete_rule=rev5["complete"],
        qualification_rule=rev2["qualification"])
    if not ("R1 to R7" in rules["qualification_rule"] and "R1 to R7" in rules["abort_rule"]
            and "time or memory limit" in rules["abort_rule"]
            and "nonzero return code after a complete run is not an abort" in rules["complete_rule"]):
        raise ValueError("criteria: unexpected qualification or abort rule")
    return rules


# --------------------------------------------------------------------------
# Mechanical metrics (FP64 evaluation of FP32 files, 1-based rows/columns).

def read_model(path, rules):
    g = rules["grid"]
    a = np.fromfile(path, dtype="<f4")
    if a.size != g["nx"] * g["ny"] or not np.isfinite(a).all():
        raise ValueError(f"model file {path}: wrong size or not finite")
    return a.reshape(g["nx"], g["ny"]).astype(np.float64)   # [column, row]


def mask_array(rules):
    g = rules["grid"]; m = np.zeros((g["nx"], g["ny"]), dtype=bool)
    (c0, c1), (r0, r1) = rules["mask_columns"], rules["mask_rows"]
    m[c0 - 1:c1, r0 - 1:r1] = True
    return m


def band_rows(rules, band):
    r0, r1 = rules["bands"][band]
    return slice(r0 - 1, r1)


def model_errors(model, truth, rules):
    """Relative L2 against the truth inside mask and band (criteria)."""
    mask = mask_array(rules); out = {}
    for field in ("vp", "vs"):
        out[field] = {}
        for band in rules["bands"]:
            sel = np.zeros_like(mask); sel[:, band_rows(rules, band)] = True; sel &= mask
            d = (model[field] - truth[field])[sel]; t = truth[field][sel]
            out[field][band] = float(math.sqrt(float(np.sum(d * d)) / float(np.sum(t * t))))
    return out


def near_zone(rules):
    g = rules["grid"]; dh = g["dh_m"]
    x = np.arange(1, g["nx"] + 1)[:, None] * dh; y = np.arange(1, g["ny"] + 1)[None, :] * dh
    zone = np.abs(y - rules["receiver_depth_m"]) <= rules["near_receiver_m"]
    zone = np.broadcast_to(zone, (g["nx"], g["ny"])).copy()
    for xs in rules["training_x_m"]:
        zone |= np.hypot(x - xs, y - rules["source_depth_m"]) <= rules["near_source_m"]
    return zone


def update_energy_share(start_vs, final_vs, rules):
    mask = mask_array(rules); d2 = (final_vs - start_vs) ** 2
    total = float(np.sum(d2[mask]))
    return None if total == 0.0 else float(np.sum(d2[mask & ~near_zone(rules)])) / total


def relative_change_rms(start, final, rules):
    mask = mask_array(rules)
    return {f: float(np.sqrt(np.mean(((final[f] - start[f]) / start[f])[mask] ** 2)))
            for f in ("vp", "vs")}


# --------------------------------------------------------------------------
# R1-R9, applied mechanically.  `arms[name]` holds:
#   status: complete | error_exit | external_stop | not_run
#   objectives: {stage: {"start": {"training", "control"}, "end": {...}}}
#   errors: {"start": model_errors, "final": model_errors}
#   update_share, first_trial_share, relative_change_rms

MET, MISSED = "met", "missed"


def _verdict(ok):
    return MET if ok else MISSED


def assess(rules, arms):
    d, c = arms.get("D", {}), arms.get("C", {})
    stages = [str(s) for s in range(1, len(rules["stages_hz"]) + 1)]
    result = {}
    status_d = d.get("status", "not_run")
    if status_d == "complete":
        for key, metric in (("R1", "training"), ("R2", "control")):
            rows = {s: d["objectives"][s]["end"][metric] < d["objectives"][s]["start"][metric]
                    for s in stages}
            result[key] = dict(verdict=_verdict(all(rows.values())), stages=rows)
        e0, ef = d["errors"]["start"], d["errors"]["final"]
        upper = "upper_0_1km"
        for key, field, threshold in (("R3", "vs", rules["r3"]), ("R4", "vp", rules["r4"])):
            gain = (e0[field][upper] - ef[field][upper]) / e0[field][upper]
            result[key] = dict(verdict=_verdict(gain >= threshold), reduction=gain,
                               threshold=threshold)
        worst = {f"{f}/{b}": (ef[f][b] - e0[f][b]) / e0[f][b] for f in ("vp", "vs")
                 for b in rules["bands"]}
        result["R5"] = dict(verdict=_verdict(max(worst.values()) <= rules["r5"]),
                            relative_increase=worst, threshold=rules["r5"])
        share = d.get("update_share")
        result["R6"] = dict(verdict=_verdict(share is not None and share >= rules["r6"]),
                            share=share, threshold=rules["r6"])
    else:
        # criteria rev. 4: an end by a time or memory limit is an abort too
        reason = f"arm D {status_d}: {rules['abort_rule']}"
        for key in ("R1", "R2", "R3", "R4", "R5", "R6"):
            result[key] = dict(verdict=MISSED, reason=reason)
    status_c = c.get("status", "not_run")
    if status_d != "complete":
        result["R7"] = dict(result["R1"])
    elif status_c != "complete":
        result["R7"] = dict(verdict=MISSED, reason=f"arm C {status_c}: {rules['c_abort_rule']}")
    else:
        rows = {s: d["objectives"][s]["end"]["training"] <= c["objectives"][s]["end"]["training"]
                for s in stages}
        vs_ok = (d["errors"]["final"]["vs"]["upper_0_1km"]
                 <= c["errors"]["final"]["vs"]["upper_0_1km"])
        result["R7"] = dict(verdict=_verdict(all(rows.values()) and vs_ok), stages=rows,
                            final_vs_upper_not_above_C=vs_ok)
    verdicts = [result[f"R{k}"]["verdict"] for k in range(1, 8)]
    qualification = MISSED if MISSED in verdicts else MET
    result["R8"] = {name: {key: arms[name].get(key) for key in
                           ("status", "run", "objectives", "errors", "update_share",
                            "first_trial_share")}
                    for name in ("A", "B", "C", "D") if name in arms}
    x = arms.get("X")
    if x and x.get("relative_change_rms"):
        rms = x["relative_change_rms"]
        ratio = rms["vs"] / rms["vp"] if rms["vp"] > 0 else None
        result["R9"] = dict(report_only=True, status=x.get("status"), ratio_vs_over_vp=ratio,
                            expectation_below=rules["r9"],
                            expectation_held=None if ratio is None else ratio < rules["r9"])
    else:
        result["R9"] = dict(report_only=True, status=(x or {}).get("status", "not_run"))
    result["qualification"] = dict(verdict=qualification, rule=rules["qualification_rule"])
    return result


# --------------------------------------------------------------------------
# Case preparation.

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def root():
    value = os.environ.get("DENISE_P2_B3S2_ROOT")
    if not value:
        raise SystemExit("set DENISE_P2_B3S2_ROOT (outside the repository)")
    path = Path(value).resolve()
    if W in path.parents or path == W:
        raise SystemExit("DENISE_P2_B3S2_ROOT must be outside the repository")
    return path


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def _names(left):
    names = {left, left.split("_(", 1)[0]}
    m = re.search(r"\(([^()]*)\)\s*$", left)
    if m:
        names.add(m[1]); names.update(x.strip() for x in m[1].split(","))
    return names


def replace_parameters(text, updates):
    lines = text.splitlines()
    for key, value in updates.items():
        hits = [i for i, line in enumerate(lines) if "=" in line and not line.lstrip().startswith("#")
                and key in _names(line.rsplit("=", 1)[0].strip())]
        if len(hits) != 1:
            raise ValueError((key, hits))
        lines[hits[0]] = lines[hits[0]].rsplit("=", 1)[0].rstrip() + " = " + str(value)
    return "\n".join(lines) + "\n"


def shot_table(rules):
    rows = (TEMPLATE / "source" / "source_OBC_VSP.dat").read_text().splitlines()[1:]
    by_x = {float(r.split()[0]): r.split() for r in rows if r.strip()}
    table = {}
    for x in rules["training_x_m"] + rules["control_x_m"]:
        values = list(by_x[x]); values[2] = f"{rules['source_depth_m']:.1f}"
        table[x] = " ".join(values)
    return table


def receivers_text(rules):
    xs = [float(line.split()[0]) for line in
          (TEMPLATE / "receiver" / "receiver_OBC.dat").read_text().splitlines() if line.strip()]
    first, last, step = rules["receiver_x_m"]
    if len(xs) != rules["receiver_count"] or xs != [first + step * k for k in range(len(xs))] \
            or xs[-1] != last:
        raise ValueError("template receivers differ from the frozen acquisition")
    return "".join(f"{x} {rules['receiver_depth_m']:.1f}\n" for x in xs)


def arm_records(rules, arm):
    values = {}
    for block in ARM_SETTINGS[arm]:
        values.update(rules["settings"][block])
    return values


def write_case(directory, rules, *, mode, model, shots_x, backend, arm=None,
               stages=None, iterations=None, stage_source=None):
    if directory.exists():
        raise FileExistsError(directory)
    for folder in ("su", "log", "model", "jacobian", "snap", "start", "taper", "trace_kill",
                   "picked_times", "gravity", "wavelet"):
        (directory / folder).mkdir(parents=True)
    for field in FIELDS:
        shutil.copyfile(model / f"model.{field}", directory / "start" / f"model.{field}")
    table = shot_table(rules)
    (directory / "source.dat").write_text(
        f"{len(shots_x)}\n" + "\n".join(table[x] for x in shots_x) + "\n")
    (directory / "receivers.dat").write_text(receivers_text(rules))
    g, lim = rules["grid"], rules["limits"]
    layout = (1, 1) if backend == "cuda" else (4, 2)
    stages = stages or rules["stages_hz"]; iterations = iterations or rules["iterations"]
    updates = dict(
        MODE=mode, PHYSICS=1, NPROCX=layout[0], NPROCY=layout[1], FD_ORDER=4,
        max_relative_error=1, NX=g["nx"], NY=g["ny"], DH=g["dh_m"], TIME=g["time_s"],
        DT=g["dt_s"], QUELLART=3 if stage_source else 6, SOURCE_FILE="source.dat",
        REC_FILE="receivers", MFILE="start/model", L=1, FL=rules["fl"], FREE_SURF=0,
        FW=rules["fw"], DAMPING=rules["damping"], FPML=rules["fpml"], NDT=1, DTINV=1,
        GRAD_FORM=2, INVMAT1=1, GRAD_METHOD=1, PCG_BETA=1, ITERMAX=iterations,
        MIN_ITER=iterations, INV_MOD_OUT=1, INV_MODELFILE="model/inverted",
        JACOBIAN="jacobian/gradient", MISFIT_LOG_FILE="misfit.log",
        SEIS_FILE_VX="su/synthetic_x.su", SEIS_FILE_VY="su/synthetic_y.su",
        DATA_DIR="observed", TESTSHOT_START=f"1, {len(shots_x)}, 1",
        SWS_TAPER_GRAD_HOR=0, SWS_TAPER_GRAD_VERT=0, SWS_TAPER_GRAD_SOURCES=0,
        SWS_TAPER_CIRCULAR_PER_SHOT=0, SWS_TAPER_FILE=0, MODEL_FILTER=0, GRAD_FILTER=0,
        LOG=1, STEPMAX=rules["stepmax"], EPS_SCALE=rules["eps_scale"],
        SCALEFAC=rules["scalefac"], VPUPPERLIM=lim["vp"][1], VPLOWERLIM=lim["vp"][0],
        VSUPPERLIM=lim["vs"][1], VSLOWERLIM=lim["vs"][0], RHOUPPERLIM=lim["rho"][1],
        RHOLOWERLIM=lim["rho"][0])
    records = arm_records(rules, arm) if arm else {}
    # P-2b (D5): the frozen criteria name the source taper by the parked
    # candidate's records; on this program it is the legacy per-shot taper.
    if "OPT_TAPER_SRC" in records:
        taper, radius = records.pop("OPT_TAPER_SRC"), records.pop("OPT_TAPER_SRC_RADIUS", 200.0)
        if taper:
            updates.update(SWS_TAPER_CIRCULAR_PER_SHOT=1, SRTSHAPE=3, SRTRADIUS=radius, FILTSIZE=0)
    text = replace_parameters((TEMPLATE / "DENISE_marm_OBC.inp").read_text(), updates)
    text += ("Q_PARAMETERIZATION_MODE =1\nQ_APPROX_FMIN =1.0\nQ_APPROX_FMAX =10.0\n"
             "Q_APPROX_DF =0.25\n")
    text += "".join(f"{name} ={records.get(name, value)}\n" for name, value in OPTIONAL_RECORDS)
    (directory / "denise.inp").write_text(text)
    flow = (TEMPLATE / "FWI_workflow_marmousi.inp").read_text().splitlines()
    header, template = flow[0].split(), flow[1].split(); rows = []
    for fc in stages:
        values = list(template)
        for key, value in dict(PRO=rules["pro"], TIME_FILT=1, FC_low=0.0, FC_high=fc,
                               ORDER=rules["filter_order"], INV_VP_ITER=0, INV_VS_ITER=0,
                               INV_RHO_ITER=999999, INV_QS_ITER=999999, EPRECOND=0,
                               NORMALIZE=0, N_ORDER=0).items():
            values[header.index(key)] = str(value)
        rows.append(" ".join(values))
    (directory / "workflow.inp").write_text(flow[0] + "\n" + "\n".join(rows) + "\n")
    if stage_source:
        text = replace_parameters(text, dict(SIGNAL_FILE="wavelet/external"))
        (directory / "denise.inp").write_text(text)
        for k in range(1, len(shots_x) + 1):
            shutil.copyfile(stage_source, directory / "wavelet" / f"external_shot_{k}.dat")
    return dict(backend=backend, layout=layout, mode=mode, arm=arm, shots_x=list(shots_x),
                stages_hz=list(stages), iterations=iterations,
                model=str(model), stage_source=str(stage_source) if stage_source else None)


def filter_traces(binary, traces, order, high, low, rules, cache):
    a = np.ascontiguousarray(traces, dtype="<f4"); ns = a.shape[-1]; a = a.reshape(-1, ns)
    key = hashlib.sha256(a.tobytes() + repr((order, high, low)).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    src, dst = cache / f"{key}.in.f32", cache / f"{key}.out.f32"
    if not dst.exists():
        a.tofile(src)
        subprocess.run([str(binary), str(ns), str(len(a)), repr(rules["grid"]["dt_s"]),
                        str(order), str(high), str(low), str(src), str(dst),
                        "exact-production-filter"], check=True, timeout=120)
    return np.fromfile(dst, dtype="<f4").reshape(a.shape)


def build_filter():
    r = root(); out = r / "production-filter"
    cmd = ["mpicc", "-O2", "-std=c99", "-fcommon", "-I", str(W / "include"),
           "-I", str(W / "libcseife"), str(W / "benchmarks/psv_multishot_production_filter.c"),
           str(W / "src/apply_tdfilt.c"), str(W / "src/timedomain_filt.c"),
           str(W / "libcseife/libcseife.a"), "-lm", "-o", str(out)]
    r.mkdir(parents=True, exist_ok=True); subprocess.run(cmd, check=True)
    save(r / "production-filter.json", dict(command=cmd, sha256=sha(out), sources={
        p: sha(W / p) for p in ("benchmarks/psv_multishot_production_filter.c",
                                "src/apply_tdfilt.c", "src/timedomain_filt.c")}))


def prepare(models_dir):
    rules = load_rules(); r = root(); models = r / "models"
    if models.exists():
        raise FileExistsError(models)
    for rel, digest in rules["model_sha256"].items():
        if sha(Path(models_dir) / "models" / rel) != digest:
            raise ValueError(f"model hash mismatch: {rel}")
    q = np.full(rules["grid"]["nx"] * rules["grid"]["ny"], rules["q"], dtype="<f4")
    for kind in ("truth", "start-b"):
        (models / kind).mkdir(parents=True)
        for field in ("vp", "vs", "rho"):
            shutil.copyfile(Path(models_dir) / "models" / kind / f"model.{field}",
                            models / kind / f"model.{field}")
        for field in ("qp", "qs"):
            q.tofile(models / kind / f"model.{field}")
    # Arm X observations: true vp, start-B vs and rho (criteria "arms").
    (models / "crosstalk").mkdir()
    for field, kind in (("vp", "truth"), ("vs", "start-b"), ("rho", "start-b"),
                        ("qp", "truth"), ("qs", "truth")):
        shutil.copyfile(models / kind / f"model.{field}", models / "crosstalk" / f"model.{field}")
    # Stage sources: QUELLART 6 spike, shaped as in the template, then the
    # stage filter; FP32 ASCII round trip verified.
    binary = r / "production-filter"; ns = int(round(rules["grid"]["time_s"] / rules["grid"]["dt_s"]))
    template = (TEMPLATE / "DENISE_marm_OBC.inp").read_text()
    spike = {k: float(_one(rf"\({k}\) = (-?\d+(?:\.\d+)?)", template, k))
             for k in ("FC_SPIKE_1", "FC_SPIKE_2", "ORDER_SPIKE")}
    impulse = np.zeros((1, ns), dtype="<f4"); impulse[0, 0] = 1.0
    shaped = filter_traces(binary, impulse, int(spike["ORDER_SPIKE"]), spike["FC_SPIKE_2"],
                           spike["FC_SPIKE_1"], rules, r / "filtered")
    for fc in rules["stages_hz"]:
        source = filter_traces(binary, shaped, rules["filter_order"], fc, 0.0, rules, r / "filtered")
        path = r / f"stage-source-{fc}.dat"
        path.write_text("".join(f"{float(v):.9e}\n" for v in source[0]))
        back = np.array([float(v) for v in path.read_text().splitlines()], dtype="<f4")
        if back.tobytes() != source.tobytes():
            raise ValueError("stage source ASCII round trip")
    train, control = rules["training_x_m"], rules["control_x_m"]
    jobs = {"bank": write_case(r / "bank", rules, mode=0, model=models / "truth",
                               shots_x=train + control, backend="cuda"),
            "bank-x": write_case(r / "bank-x", rules, mode=0, model=models / "crosstalk",
                                 shots_x=train, backend="cuda")}
    for arm in ARMS:
        jobs[f"arm-{arm}"] = write_case(r / f"arm-{arm}", rules, mode=1, model=models / "start-b",
                                        shots_x=train, backend="cuda", arm=arm)
    # CPU cross-check of arm D over the first four steps (criteria "runs").
    jobs["cpu-four-D"] = write_case(r / "cpu-four-D", rules, mode=1, model=models / "start-b",
                                    shots_x=train, backend="cpu", arm="D",
                                    stages=rules["stages_hz"][:1], iterations=4)
    # Calibration (S-2/S-3): two iterations of arm D at stage 1, and the
    # evaluation forwards at the start model and at the true model.
    fc1 = rules["stages_hz"][0]
    jobs["cal-D"] = write_case(r / "cal-D", rules, mode=1, model=models / "start-b",
                               shots_x=train, backend="cuda", arm="D",
                               stages=(fc1,), iterations=2)
    for name, model in (("eval-start-stage1", models / "start-b"),
                        ("eval-truth-stage1", models / "truth")):
        jobs[name] = write_case(r / name, rules, mode=0, model=model, shots_x=train + control,
                                backend="cuda", stages=(fc1,),
                                stage_source=r / f"stage-source-{fc1}.dat")
    for name in jobs:
        jobs[name]["input_sha256"] = bindings(r / name)
    save(r / "jobs.json", jobs)
    save(r / "preparation.json", dict(
        criteria_sha256=sha(CRITERIA), harness_sha256=sha(__file__),
        template_sha256={str(p.relative_to(W)): sha(p) for p in (
            TEMPLATE / "DENISE_marm_OBC.inp", TEMPLATE / "FWI_workflow_marmousi.inp",
            TEMPLATE / "source/source_OBC_VSP.dat", TEMPLATE / "receiver/receiver_OBC.dat")},
        models={str(p.relative_to(r)): sha(p) for p in sorted(models.glob("*/*"))},
        stage_sources={str(fc): sha(r / f"stage-source-{fc}.dat") for fc in rules["stages_hz"]},
        spike=spike, samples=ns))
    print("prepared", r, "- no solver launched", flush=True)


def bindings(case):
    files = [case / "denise.inp", case / "workflow.inp", case / "source.dat",
             case / "receivers.dat", *sorted((case / "start").glob("model.*")),
             *sorted(case.glob("observed_*.su.shot*")), *sorted((case / "wavelet").glob("external*"))]
    return {str(p.relative_to(case)): sha(p) for p in files}


def su(path, ns):
    raw = Path(path).read_bytes()
    if struct.unpack_from("<H", raw, 114)[0] != ns:
        raise ValueError(f"{path}: unexpected sample count")
    rec = 240 + 4 * ns
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, rec)[:, 240:].copy().view("<f4")


def observe():
    """Copy the observation banks into the inversion cases (training shots)."""
    rules = load_rules(); r = root(); jobs = json.loads((r / "jobs.json").read_text())
    shots = rules["training_x_m"] + rules["control_x_m"]
    for name, job in jobs.items():
        if job["mode"] != 1:
            continue
        bank = r / ("bank-x" if job["arm"] == "X" else "bank")
        if not eval_done(bank):
            print(f"{name}: {bank.name} has no complete run yet, skipped", flush=True)
            continue
        source_shots = rules["training_x_m"] if job["arm"] == "X" else shots
        for local, x in enumerate(job["shots_x"], 1):
            k = source_shots.index(x) + 1
            for comp in ("x", "y"):
                shutil.copyfile(bank / "su" / f"synthetic_{comp}.su.shot{k}",
                                r / name / f"observed_{comp}.su.shot{local}")
        job["input_sha256"] = bindings(r / name)
    save(r / "jobs.json", jobs)


# --------------------------------------------------------------------------
# Runs under an explicit budget (Owner release).

def _descendants(pid):
    found, pending = {pid}, [pid]
    while pending:
        p = pending.pop()
        try:
            children = [int(v) for v in Path(f"/proc/{p}/task/{p}/children").read_text().split()]
        except OSError:
            continue
        for child in children:
            if child not in found:
                found.add(child); pending.append(child)
    return found


def _archive_lifecycle(case):
    try:
        report = json.loads((case / "jacobian/gradient.active_fwi.json").read_text())
    except (OSError, json.JSONDecodeError):
        return
    m = re.search(r"_stage_(\d+)_it_(\d+)$", report.get("persisted_prefix", ""))
    if m:
        out = case / "lifecycle" / f"stage{m[1]}-iter{m[2]}.json"
        out.parent.mkdir(exist_ok=True)
        if not out.exists():
            out.write_text(json.dumps(report, indent=2))


def run(name, wall_seconds, rss_gib, release, segments):
    r = root(); jobs = json.loads((r / "jobs.json").read_text()); job = jobs[name]; case = r / name
    if (case / "run.json").exists() or (case / "stdout.log").exists():
        raise SystemExit(f"{name}: existing run is preserved, not repeated")
    if bindings(case) != job["input_sha256"]:
        raise SystemExit(f"{name}: input drift")
    if job["mode"] == 1 and len(list(case.glob("observed_*.su.shot*"))) != 2 * len(job["shots_x"]):
        raise SystemExit(f"{name}: observations missing (run observe after the banks)")
    binary = W / "bin" / ("denise_cuda" if job["backend"] == "cuda" else "denise")
    layout = job["layout"]
    command = ["mpiexec", "--oversubscribe", "-np", str(layout[0] * layout[1]), str(binary),
               "denise.inp", "workflow.inp"]
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", DENISE_PSV_EXACT_SEGMENTS=str(segments),
               DENISE_PSV_BACKEND="cuda" if job["backend"] == "cuda" else "cpu")
    for key in ("DENISE_PSV_EXACT_VISCO_GRADIENT", "DENISE_PSV_EXACT_DISTRIBUTED_GRADIENT_ONLY",
                "DENISE_PSV_EXACT_FULL_STORAGE_REFERENCE", "DENISE_CUDA_PSV_TEST_USE_RAW_MODELED_OBSERVED"):
        env.pop(key, None)
    info = dict(case=name, binary=str(binary), binary_sha256=sha(binary), command=command,
                harness_sha256=sha(__file__), criteria_sha256=sha(CRITERIA),
                input_sha256=job["input_sha256"], wall_budget_seconds=wall_seconds,
                rss_budget_gib=rss_gib, owner_release=release, segments=segments,
                segments_note="checkpoint segments change memory only; the segmented "
                              "gradient is byte-identical to full storage "
                              "(tests/physics/test_visco_psv_segmented_gradient.py)")
    started = time.monotonic(); peak = 0; reason = None; events = []; rows = 0
    gpu_peak = None; last_gpu = 0.0
    with (case / "stdout.log").open("w") as out, (case / "stderr.log").open("w") as err:
        process = subprocess.Popen(command, cwd=case, env=env, stdout=out, stderr=err,
                                   start_new_session=True)
        while process.poll() is None:
            _archive_lifecycle(case); rss = 0
            for pid in _descendants(process.pid):
                try:
                    rss += int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
                except (OSError, IndexError):
                    pass
            peak = max(peak, rss)
            try:
                now = len((case / "misfit.log").read_text().splitlines())
            except FileNotFoundError:
                now = 0
            if now > rows:
                rows = now; events.append(dict(rows=now, seconds=time.monotonic() - started))
            if job["backend"] == "cuda" and time.monotonic() - last_gpu > 2.0:
                try:
                    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                        "--format=csv,noheader,nounits"], text=True,
                                       capture_output=True, timeout=2)
                    gpu_peak = max(gpu_peak or 0, int(q.stdout.split()[0]))
                except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
                    pass
                last_gpu = time.monotonic()
            if rss >= rss_gib * 1024 ** 3:
                reason = f"host RSS budget {rss_gib} GiB"
            if time.monotonic() - started >= wall_seconds:
                reason = f"wall budget {wall_seconds} s"
            if reason:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=10)
                break
            time.sleep(0.2)
    _archive_lifecycle(case)
    info.update(returncode=process.returncode, runtime_seconds=time.monotonic() - started,
                peak_host_rss_bytes=peak, gpu_device_peak_mib=gpu_peak,
                gpu_note="whole-device nvidia-smi total, reported only", stop_reason=reason,
                misfit_row_events=events)
    save(case / "run.json", info)
    print(name, info["returncode"], round(info["runtime_seconds"], 1), "s", reason or "", flush=True)


def run_status(case, rules, *, iterations=None, stages=None):
    """complete | error_exit | external_stop | harness_abort | not_run.

    Criteria rev. 2-5: every status other than complete is an abort.
    harness_abort: the solver was started (stdout.log) but the harness ended
    without writing run.json.  Rev. 5 (S-1): complete = final model of the last
    stage and all iteration rows present and no limit stop; the return code
    does not decide completeness and is reported separately (run_report)."""
    try:
        info = json.loads((case / "run.json").read_text())
    except FileNotFoundError:
        return "harness_abort" if (case / "stdout.log").exists() else "not_run"
    if info.get("stop_reason"):
        return "external_stop"
    n_stages = stages or len(rules["stages_hz"]); n_it = iterations or rules["iterations"]
    last = case / "model" / f"inverted_stage_{n_stages}_it_{n_it}.vs"
    rows = (case / "misfit.log").read_text().splitlines() if (case / "misfit.log").exists() else []
    if last.exists() and len(rows) == n_stages * n_it:
        return "complete"
    return "error_exit"


def run_report(case):
    """Return code and, where recognisable, its cause (criteria rev. 5)."""
    try:
        info = json.loads((case / "run.json").read_text())
    except FileNotFoundError:
        return dict(returncode=None, cause="no run.json")
    code, cause = info.get("returncode"), None
    if info.get("stop_reason"):
        cause = info["stop_reason"]
    elif code not in (0, None):
        logs = {}
        for name in ("stderr.log", "stdout.log"):
            try:
                logs[name] = (case / name).read_text(errors="replace")[-20000:]
            except FileNotFoundError:
                logs[name] = ""
        cause = failure_cause(logs["stdout.log"], logs["stderr.log"])
    return dict(returncode=code, cause=cause)


_CAUSE_WORDS = re.compile(r"\b(error|Error|ERROR|abort|aborted|Abort|exited|Killed|"
                          r"Segmentation fault|signal \d+)\b")


def failure_cause(stdout, stderr):
    """Cause of a non-zero exit (P-2b.1): the DENISE run-time error message
    (the line after its banner), else the first matching stderr line, else
    the last matching stdout line; the first CUDA failure is appended, since
    later CUDA lines are consequential errors of the clean-up."""
    out = [line.strip() for line in stdout.splitlines()]
    err_lines = [line.strip() for line in stderr.splitlines()]
    message = None
    banners = [i for i, line in enumerate(out) if "R U N - T I M E" in line]
    if banners:
        following = [line for line in out[banners[-1] + 1:] if line]
        message = following[0] if following else None
    if message is None:
        hits = [line for line in err_lines if _CAUSE_WORDS.search(line)]
        message = hits[0] if hits else None
    if message is None:
        hits = [line for line in out if _CAUSE_WORDS.search(line)]
        message = hits[-1] if hits else None
    cuda = [line for line in err_lines + out if "CUDA" in line and "failure" in line]
    if cuda and (message is None or cuda[0] not in message):
        message = f"{message} (first CUDA failure: {cuda[0]})" if message else cuda[0]
    return message or "not recognisable from the logs"


def last_model(case, rules):
    """Last persisted model (stage, iteration) or None."""
    best = None
    for p in (case / "model").glob("inverted_stage_*_it_*.vs"):
        m = re.search(r"_stage_(\d+)_it_(\d+)\.vs$", p.name)
        key = (int(m[1]), int(m[2]))
        if all((case / "model" / f"inverted_stage_{key[0]}_it_{key[1]}.{f}").exists() for f in FIELDS):
            best = max(best, key) if best else key
    return best


# --------------------------------------------------------------------------
# External objectives (E-7/R4 operator as in P-1) and assessment.

def evalcases():
    """Forward cases: each arm's stage-start and stage-end models at the stage frequency."""
    rules = load_rules(); r = root(); jobs = json.loads((r / "jobs.json").read_text())
    shots = rules["training_x_m"] + rules["control_x_m"]
    for arm in ("A", "B", "C", "D"):
        case = r / f"arm-{arm}"; end = last_model(case, rules)
        if end is None:
            continue
        for stage, fc in enumerate(rules["stages_hz"], 1):
            for label, key in (("start", (stage - 1, rules["iterations"])), ("end", (stage, rules["iterations"]))):
                if key[0] > end[0] or (key[0] == end[0] and key[1] > end[1]):
                    continue
                model = export_model(case, key, rules)
                name = eval_name(arm, stage, label)
                if not (r / name).exists():
                    jobs[name] = write_case(r / name, rules, mode=0, model=model, shots_x=shots,
                                            backend="cuda", stages=(fc,),
                                            stage_source=r / f"stage-source-{fc}.dat")
                    jobs[name]["input_sha256"] = bindings(r / name)
    save(r / "jobs.json", jobs)


def eval_name(arm, stage, label):
    # The start of stage 1 is the common start model B for every arm.
    return "eval-start-stage1" if (stage, label) == (1, "start") else f"eval-{arm}-stage{stage}-{label}"


def eval_done(case):
    try:
        info = json.loads((case / "run.json").read_text())
    except FileNotFoundError:
        return False
    return info.get("returncode") == 0 and not info.get("stop_reason")


def export_model(case, key, rules):
    r = root()
    if key[0] == 0:
        return r / "models" / "start-b"
    out = r / "evaluation-models" / f"{case.name}-stage{key[0]}-it{key[1]}"
    out.mkdir(parents=True, exist_ok=True)
    for field in FIELDS:
        shutil.copyfile(case / "model" / f"inverted_stage_{key[0]}_it_{key[1]}.{field}",
                        out / f"model.{field}")
    return out


def external_objective(case, fc, rules, r):
    ns = int(round(rules["grid"]["time_s"] / rules["grid"]["dt_s"]))
    shots = rules["training_x_m"] + rules["control_x_m"]; per = {}
    for k, x in enumerate(shots, 1):
        total = 0.0
        for comp in ("x", "y"):
            synthetic = su(case / "su" / f"synthetic_{comp}.su.shot{k}", ns)
            observed = filter_traces(r / "production-filter",
                                     su(r / "bank" / "su" / f"synthetic_{comp}.su.shot{k}", ns),
                                     rules["filter_order"], fc, 0.0, rules, r / "filtered")
            residual = (synthetic - observed).astype("<f4").astype(np.float64)
            total += 0.5 * float(np.sum(residual[:, 1:-1] ** 2))
        per[str(x)] = total
    return dict(training=sum(per[str(x)] for x in rules["training_x_m"]),
                control=sum(per[str(x)] for x in rules["control_x_m"]), per_shot=per)


def load_models(directory, rules):
    return {f: read_model(Path(directory) / f"model.{f}", rules) for f in ("vp", "vs")}


def check_run_identity(r):
    """Script review H-a: all solver runs used one binary per backend, the
    current criteria file and harness, and one segment count."""
    seen = {}
    for path in sorted(r.glob("*/run.json")):
        info = json.loads(path.read_text())
        for key in ("binary_sha256", "criteria_sha256", "harness_sha256", "segments"):
            label = key if key != "binary_sha256" else f"{key}:{Path(info['binary']).name}"
            seen.setdefault(label, {}).setdefault(str(info.get(key)), []).append(path.parent.name)
    problems = {k: v for k, v in seen.items() if len(v) > 1}
    if seen.get("criteria_sha256") and set(seen["criteria_sha256"]) != {sha(CRITERIA)}:
        problems["criteria_sha256 (current file)"] = seen["criteria_sha256"]
    if problems:
        raise SystemExit("runs are not comparable: " + json.dumps(problems, indent=2))
    return {k: next(iter(v)) for k, v in seen.items()}


def assess_command():
    rules = load_rules(); r = root(); arms = {}
    identity = check_run_identity(r)
    truth = load_models(r / "models" / "truth", rules)
    start = load_models(r / "models" / "start-b", rules)
    for arm in ARMS:
        case = r / f"arm-{arm}"; status = run_status(case, rules); end = last_model(case, rules)
        entry = dict(status=status, last_persisted=end, run=run_report(case))
        if end:
            final = load_models(export_model(case, end, rules), rules)
            entry.update(errors=dict(start=model_errors(start, truth, rules),
                                     final=model_errors(final, truth, rules)),
                         update_share=update_energy_share(start["vs"], final["vs"], rules),
                         relative_change_rms=relative_change_rms(start, final, rules))
            reports = [json.loads(p.read_text()) for p in sorted((case / "lifecycle").glob("*.json"))]
            if reports:
                first = [rep.get("p2_first_trial_accepted", rep.get("alphas_attempted") == 1)
                         for rep in reports]
                entry["first_trial_share"] = sum(map(bool, first)) / len(first)
            objectives = {}
            for stage, fc in enumerate(rules["stages_hz"], 1):
                row = {}
                for label in ("start", "end"):
                    ev = r / eval_name(arm, stage, label)
                    if eval_done(ev):
                        row[label] = external_objective(ev, fc, rules, r)
                if row:
                    objectives[str(stage)] = row
            entry["objectives"] = objectives
            complete_rows = [s for s, v in objectives.items() if set(v) == {"start", "end"}]
            if arm != "X" and status == "complete" and len(complete_rows) != len(rules["stages_hz"]):
                raise SystemExit(f"arm {arm}: external objectives missing; run the evaluation "
                                 "forwards first (no assessment from incomplete inputs)")
        arms[arm] = entry
    result = assess(rules, arms)
    save(r / "criteria-results.json", dict(criteria_sha256=sha(CRITERIA),
                                           harness_sha256=sha(__file__), run_identity=identity,
                                           arms=arms, results=result))
    print(json.dumps({k: v.get("verdict", v) if isinstance(v, dict) else v
                      for k, v in result.items() if k not in ("R8",)}, indent=2))


def calibration_summary(rules, *, t1, t2, trials2, forward7, j_start, j_truth,
                        peak_rss_bytes):
    """Pure part of the calibration (tested on synthetic numbers)."""
    shots = len(rules["training_x_m"]); total = shots + len(rules["control_x_m"])
    f5 = forward7 * shots / total
    gradient = max(0.0, (t2 - t1) - trials2 * f5)
    max_trials = rules["stepmax"] + 1      # driver allows STEPMAX + 1 trials (S-2)
    iterations = len(rules["stages_hz"]) * rules["iterations"]
    worst = t1 + (iterations - 1) * (gradient + max_trials * f5)
    ratio = j_truth / j_start
    return dict(
        truth_check=dict(objective_start=j_start, objective_truth=j_truth, ratio=ratio,
                         limit=CAL_TRUTH_RATIO_MAX, passed=ratio <= CAL_TRUTH_RATIO_MAX),
        timing=dict(first_row_seconds=t1, second_iteration_seconds=t2 - t1,
                    trials_second_iteration=trials2, forward_7_shots_seconds=forward7,
                    forward_training_shots_seconds_estimate=f5,
                    gradient_seconds_estimate=gradient, max_trials=max_trials,
                    arm_expected_seconds=t1 + (iterations - 1) * (t2 - t1),
                    arm_worst_case_seconds=worst),
        proposal=dict(reserve=BUDGET_RESERVE, arm_wall_seconds=BUDGET_RESERVE * worst,
                      arm_rss_gib=BUDGET_RESERVE * peak_rss_bytes / 1024 ** 3,
                      note="proposal only; the Owner releases the budget"))


def calibration():
    """S-2/S-3: harness check at the true model and budget proposal (no criteria)."""
    rules = load_rules(); r = root(); identity = check_run_identity(r)
    for name in ("cal-D", "eval-start-stage1", "eval-truth-stage1"):
        if not eval_done(r / name):
            raise SystemExit(f"{name}: no complete run")
    fc1 = rules["stages_hz"][0]
    start = external_objective(r / "eval-start-stage1", fc1, rules, r)
    truth = external_objective(r / "eval-truth-stage1", fc1, rules, r)
    cal = json.loads((r / "cal-D" / "run.json").read_text())
    events = cal["misfit_row_events"]
    if [e["rows"] for e in events] != [1, 2]:
        raise SystemExit(f"cal-D: unexpected misfit rows {events}")
    lifecycle = json.loads((r / "cal-D" / "lifecycle" / "stage1-iter2.json").read_text())
    result = calibration_summary(
        rules, t1=events[0]["seconds"], t2=events[1]["seconds"],
        trials2=lifecycle["alphas_attempted"],
        forward7=json.loads((r / "eval-start-stage1" / "run.json").read_text())["runtime_seconds"],
        j_start=start["training"] + start["control"], j_truth=truth["training"] + truth["control"],
        peak_rss_bytes=cal["peak_host_rss_bytes"])
    result.update(run_identity=identity,
                  memory=dict(cal_peak_host_rss_bytes=cal["peak_host_rss_bytes"],
                              cal_gpu_device_peak_mib=cal.get("gpu_device_peak_mib")))
    save(r / "calibration.json", result)
    print(json.dumps(result, indent=2))
    if not result["truth_check"]["passed"]:
        raise SystemExit("STOP: external objective at the true model is not near 0; "
                         "do not start the arms")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build-filter")
    p = sub.add_parser("prepare"); p.add_argument("--models", required=True,
                                                  help="output directory of psv_p2_b3s2_prepare.py")
    p = sub.add_parser("run"); p.add_argument("case")
    p.add_argument("--wall-seconds", type=float, required=True)
    p.add_argument("--rss-gib", type=float, required=True)
    p.add_argument("--owner-release", required=True, help="reference to the Owner release")
    p.add_argument("--segments", type=int, default=8, help="DENISE_PSV_EXACT_SEGMENTS")
    for name in ("observe", "evalcases", "calibration", "assess"):
        sub.add_parser(name)
    a = parser.parse_args()
    if a.command == "build-filter":
        build_filter()
    elif a.command == "prepare":
        prepare(a.models)
    elif a.command == "run":
        run(a.case, a.wall_seconds, a.rss_gib, a.owner_release, a.segments)
    elif a.command == "observe":
        observe()
    elif a.command == "evalcases":
        evalcases()
    elif a.command == "calibration":
        calibration()
    else:
        assess_command()


if __name__ == "__main__":
    main()
