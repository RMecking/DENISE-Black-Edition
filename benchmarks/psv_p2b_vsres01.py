"""Control case PSV-VS-RES-01 of PSV-P-2b (claim B; spec benchmarks/psv_p2b_vsres01.json).

Commands (set DENISE_P2_B3S2_ROOT to a directory outside the repository):
    prepare       models, decks and jobs.json; no solver is launched
    rewrite-gradients  rev 2: gradient decks with OPT_DIAG_OUT = 1 (no solver)
    add-inversion-r3   rev 3: the inversion case with STEPMAX 12 (no solver)
    add-inversion-blind  rev 4: blind inversion on the -vs bank (no solver)
    assess-blind       rev 4: K1-K3 of the blind inversion against the -vs truth
    observe       copy the bank data into the gradient and inversion cases
    run CASE      one run under an explicit budget (Owner release), as in B3-S2
    sensitivity   S1-S4 from the banks and gradients (fixed thresholds)
    assess        K1-K3 from the inversion (fixed thresholds)

The decks come from the P-2 deck writer with the D-R1 settings of
benchmarks/psv_p2b_criteria.json (through psv_p2b_b3s2r1); only the
acquisition, grid, stages and models are those of this case.
"""
import argparse
import json
import math
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import psv_p2_b3s2 as base  # noqa: E402
import psv_p2b_b3s2r1 as r1  # noqa: E402

SPEC = base.W / "benchmarks" / "psv_p2b_vsres01.json"
BANKS = ("bank-background", "bank-vs-plus", "bank-vs-minus", "bank-vp-plus")
GRADIENTS = {"grad-vs-plus": "bank-vs-plus", "grad-vs-minus": "bank-vs-minus",
             "grad-vp-plus": "bank-vp-plus"}
# rev 3: the assessed inversion (STEPMAX 12); the first one ("inversion",
# STEPMAX 6) stays in the root as the missed run of rev 1/2.
INVERSION = ("inversion-r3", "bank-vs-plus")
# rev 4: blind run with the -5 % anomaly (case, bank, truth model, sign)
BLIND = ("inversion-r4-minus", "bank-vs-minus", "vs-minus", -1.0)
# rev 2 (Owner release 2026-11-28): the gradient decks write the raw gradient
# as the P-2 diagnostic file (OPT_DIAG_OUT = 1); the harness drops the
# variable that writes jacobian/gradient.raw.*, and the diagnostic only writes
# output.  The file is the unchanged raw gradient (tests of P-2).
GRADIENT_RECORDS = {"OPT_DIAG_OUT": 1}
GRADIENT_FILE = "gradient_p2_stage_1_it_1.grad.{field}"
# frozen thresholds (spec "sensitivity" and "criteria")
S1_MIN, S2_MAX, S3_MIN, S4_MAX = 0.3, 0.10, 1.0e-4, 0.8
K1_MIN, K2_DISTANCE_M, K2_RANGE, K3_MAX = 0.30, 50.0, (0.30, 1.30), 0.25


def spec():
    return json.loads(SPEC.read_text(encoding="utf-8"))


def rules(s=None):
    """Rules in the form the P-2 deck writer and metrics expect."""
    s = s or spec(); c = json.loads(r1.CRITERIA.read_text(encoding="utf-8"))
    g, p, inv, acq = s["grid"], s["physics"], s["inversion"], s["acquisition"]
    return dict(grid=dict(g, nt=int(round(g["time_s"] / g["dt_s"]))), limits=inv["limits"],
                stages_hz=tuple(inv["stages_hz"]), iterations=inv["iterations_per_stage"],
                filter_order=inv["filter_order"], eps_scale=inv["eps_scale"],
                stepmax=inv["stepmax"], scalefac=inv["scalefac"], pro=inv["pro"],
                fl=p["fl_hz"], fw=p["fw"], damping=p["damping"], fpml=p["fpml"],
                training_x_m=tuple(acq["sources_x_m"]), control_x_m=(),
                source_depth_m=acq["source_depth_m"], receiver_depth_m=acq["receiver_depth_m"],
                settings=c["settings"])


def receiver_positions(s):
    first, last, step = s["acquisition"]["receivers_x_m"]
    n = int(round((last - first) / step)) + 1
    return [first + step * k for k in range(n)]


@contextmanager
def acquisition(s):
    """Source and receiver files of this case in the P-2 deck writer."""
    saved = base.shot_table, base.receivers_text
    depth = s["acquisition"]["source_depth_m"]
    base.shot_table = lambda _rules: {x: f"{x:.2f} \t   0.00 \t  {depth:.2f} \t   0.00 \t  10.00 "
                                         f"\t   1.00 \t   0.00 \t 1" for x in
                                      s["acquisition"]["sources_x_m"]}
    base.receivers_text = lambda _rules: "".join(
        f"{x} {s['acquisition']['receiver_depth_m']:.1f}\n" for x in receiver_positions(s))
    try:
        yield
    finally:
        base.shot_table, base.receivers_text = saved


# --------------------------------------------------------------------------
# Geometry and models ([column, row] arrays, x = gi * DH, z = gj * DH).

def coordinates(s):
    g = s["grid"]; dh = g["dh_m"]
    x = (np.arange(g["nx"]) + 1.0)[:, None] * dh
    z = (np.arange(g["ny"]) + 1.0)[None, :] * dh
    return np.broadcast_to(x, (g["nx"], g["ny"])), np.broadcast_to(z, (g["nx"], g["ny"]))


def gaussian(s):
    x, z = coordinates(s); (cx, cz), sigma = s["anomaly"]["centre_m"], s["anomaly"]["sigma_m"]
    return np.exp(-((x - cx) ** 2 + (z - cz) ** 2) / (2.0 * sigma * sigma))


def mask(s):
    g = s["grid"]; fw = s["physics"]["fw"]; x, z = coordinates(s)
    m = np.zeros((g["nx"], g["ny"]), dtype=bool); m[fw:g["nx"] - fw, fw:g["ny"] - fw] = True
    acq = s["acquisition"]
    near = np.abs(z - acq["receiver_depth_m"]) <= 50.0
    for sx in acq["sources_x_m"]:
        near |= np.hypot(x - sx, z - acq["source_depth_m"]) <= 100.0
    return m & ~near


def region(s):
    x, z = coordinates(s); cx, cz = s["anomaly"]["centre_m"]
    return mask(s) & (np.hypot(x - cx, z - cz) <= 2.0 * s["anomaly"]["sigma_m"])


def models(s):
    g, b, a = s["grid"], s["background"], s["anomaly"]["amplitude"]
    shape = (g["nx"], g["ny"]); G = gaussian(s)
    bg = {"vp": np.full(shape, b["vp"]), "vs": np.full(shape, b["vs"]),
          "rho": np.full(shape, b["rho"]), "qp": np.full(shape, s["physics"]["q"]),
          "qs": np.full(shape, s["physics"]["q"])}
    out = {"background": bg}
    for name, field, sign in (("vs-plus", "vs", 1.0), ("vs-minus", "vs", -1.0),
                              ("vp-plus", "vp", 1.0)):
        m = {k: v.copy() for k, v in bg.items()}
        m[field] = bg[field] * (1.0 + sign * a * G)
        out[name] = m
    return {k: {f: v.astype("<f4") for f, v in m.items()} for k, m in out.items()}


def write_models(directory, s):
    for name, fields in models(s).items():
        (directory / name).mkdir(parents=True)
        for f, v in fields.items():
            np.ascontiguousarray(v).tofile(directory / name / f"model.{f}")   # depth fastest


# --------------------------------------------------------------------------
# Frozen evaluators (pure; tested on synthetic arrays).

def _cos(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return None if na == 0.0 or nb == 0.0 else float(np.dot(a, b) / (na * nb))


def sensitivity_metrics(s, start, truths, gradients, data):
    """truths/gradients: {"vs-plus", "vs-minus", "vp-plus"}; data: + "background"."""
    m, reg = mask(s), region(s)

    def stack(g):
        return np.concatenate([g["vp"][m], g["vs"][m]])
    out = {}
    for name in ("vs-plus", "vs-minus"):
        out[f"S1 {name}"] = _cos(-gradients[name]["vs"][reg],
                                 (truths[name]["vs"] - start["vs"])[reg])
    plus, minus = stack(gradients["vs-plus"]), stack(gradients["vs-minus"])
    diff = float(np.linalg.norm(plus - minus))
    out["S2"] = None if diff == 0.0 else float(np.linalg.norm(plus + minus)) / diff
    bg = data["background"]; nbg = float(np.linalg.norm(bg))
    for name in ("vs-plus", "vs-minus"):
        out[f"S3 {name}"] = None if nbg == 0.0 else float(np.linalg.norm(data[name] - bg)) / nbg
    c = _cos(plus, stack(gradients["vp-plus"]))
    out["S4"] = None if c is None else abs(c)
    verdicts = {
        "S1": all(out[f"S1 {n}"] is not None and out[f"S1 {n}"] > S1_MIN for n in ("vs-plus", "vs-minus")),
        "S2": out["S2"] is not None and out["S2"] < S2_MAX,
        "S3": all(out[f"S3 {n}"] is not None and out[f"S3 {n}"] >= S3_MIN for n in ("vs-plus", "vs-minus")),
        "S4": out["S4"] is not None and out["S4"] < S4_MAX}
    return dict(values=out, met=verdicts, all_met=all(verdicts.values()),
                thresholds=dict(S1=S1_MIN, S2=S2_MAX, S3=S3_MIN, S4=S4_MAX))


def k_criteria(s, start, final, truth, sign=1.0):
    """sign: sign of the true anomaly (rev 4). K2 takes the extreme of
    sign * (vs_final - vs_start) and its value relative to the peak size;
    for sign = +1 this is the rule of rev 1-3 unchanged."""
    m, reg = mask(s), region(s); x, z = coordinates(s)
    e0 = float(np.linalg.norm((start["vs"] - truth["vs"])[reg]))
    e1 = float(np.linalg.norm((final["vs"] - truth["vs"])[reg]))
    k1 = (e0 - e1) / e0
    change = np.where(m, sign * (final["vs"] - start["vs"]), -np.inf)
    i, j = np.unravel_index(int(np.argmax(change)), change.shape)
    cx, cz = s["anomaly"]["centre_m"]
    distance = float(math.hypot(x[i, j] - cx, z[i, j] - cz))
    peak = s["anomaly"]["amplitude"] * s["background"]["vs"]
    amplitude = float(change[i, j]) / peak
    rms = {f: float(np.sqrt(np.mean(((final[f] - start[f]) / start[f])[m] ** 2))) for f in ("vp", "vs")}
    ratio = None if rms["vs"] == 0.0 else rms["vp"] / rms["vs"]
    return dict(
        K1=dict(met=k1 >= K1_MIN, reduction=k1, threshold=K1_MIN),
        K2=dict(met=distance <= K2_DISTANCE_M and K2_RANGE[0] <= amplitude <= K2_RANGE[1],
                cell=[int(i) + 1, int(j) + 1], distance_m=distance, amplitude_ratio=amplitude,
                thresholds=dict(distance_m=K2_DISTANCE_M, amplitude=list(K2_RANGE))),
        K3=dict(met=ratio is not None and ratio < K3_MAX, ratio_vp_over_vs=ratio,
                threshold=K3_MAX, rms=rms))


# --------------------------------------------------------------------------
# Commands.

def prepare():
    r1.install(); s = spec(); rr = rules(s); r = base.root()
    if (r / "models").exists():
        raise FileExistsError(r / "models")
    write_models(r / "models", s)
    jobs = {}
    with acquisition(s):
        shots = rr["training_x_m"]
        for bank in BANKS:
            jobs[bank] = base.write_case(r / bank, rr, mode=0, model=r / "models" / bank[5:],
                                         shots_x=shots, backend="cuda")
        for name, bank in GRADIENTS.items():
            jobs[name] = write_gradient_case(r, name, bank, rr, shots)
        name, bank = INVERSION
        jobs[name] = base.write_case(r / name, rr, mode=1, model=r / "models" / "background",
                                     shots_x=shots, backend="cuda", arm="D")
        jobs[name]["bank"] = bank
    for name in jobs:
        jobs[name]["input_sha256"] = base.bindings(r / name)
    base.save(r / "jobs.json", jobs)
    base.save(r / "preparation.json", dict(
        spec_sha256=base.sha(SPEC), criteria_sha256=base.sha(r1.CRITERIA),
        harness_sha256=base.sha(__file__), r1_harness_sha256=base.sha(r1.__file__),
        p2_harness_sha256=base.sha(base.__file__),
        models={str(p.relative_to(r)): base.sha(p) for p in sorted((r / "models").glob("*/*"))}))
    print("prepared", r, "- no solver launched", flush=True)


def write_gradient_case(r, name, bank, rr, shots):
    job = base.write_case(r / name, rr, mode=1, model=r / "models" / "background",
                          shots_x=shots, backend="cuda", arm="D",
                          stages=rr["stages_hz"][:1], iterations=1)
    path = r / name / "denise.inp"
    path.write_text(base.replace_parameters(path.read_text(), GRADIENT_RECORDS))
    job["bank"] = bank
    return job


def rewrite_gradients():
    """rev 2: keep the first gradient cases as <name>-r0 (evidence) and write
    the gradient decks again with GRADIENT_RECORDS; nothing else changes."""
    r1.install(); s = spec(); rr = rules(s); r = base.root()
    jobs = json.loads((r / "jobs.json").read_text())
    with acquisition(s):
        for name, bank in GRADIENTS.items():
            old = r / f"{name}-r0"
            if old.exists():
                raise FileExistsError(old)
            if (r / name).exists():
                (r / name).rename(old)
                jobs[f"{name}-r0"] = jobs.pop(name)
            jobs[name] = write_gradient_case(r, name, bank, rr, rr["training_x_m"])
            jobs[name]["input_sha256"] = base.bindings(r / name)
    base.save(r / "jobs.json", jobs)
    prep = json.loads((r / "preparation.json").read_text())
    prep.setdefault("revisions", []).append(dict(
        rev=2, change="gradient decks with OPT_DIAG_OUT = 1; first gradient cases kept as *-r0",
        spec_sha256=base.sha(SPEC), harness_sha256=base.sha(__file__)))
    base.save(r / "preparation.json", prep)
    print("gradient decks rewritten - no solver launched", flush=True)


def add_inversion_r3():
    """rev 3: write the new inversion case next to the first one (no solver)."""
    r1.install(); s = spec(); rr = rules(s); r = base.root()
    jobs = json.loads((r / "jobs.json").read_text())
    name, bank = INVERSION
    if (r / name).exists() or name in jobs:
        raise FileExistsError(r / name)
    with acquisition(s):
        jobs[name] = base.write_case(r / name, rr, mode=1, model=r / "models" / "background",
                                     shots_x=rr["training_x_m"], backend="cuda", arm="D")
    jobs[name]["bank"] = bank
    jobs[name]["input_sha256"] = base.bindings(r / name)
    base.save(r / "jobs.json", jobs)
    prep = json.loads((r / "preparation.json").read_text())
    prep.setdefault("revisions", []).append(dict(
        rev=3, change=f"new inversion case {name} with STEPMAX {rr['stepmax']}",
        spec_sha256=base.sha(SPEC), criteria_sha256=base.sha(r1.CRITERIA),
        harness_sha256=base.sha(__file__)))
    base.save(r / "preparation.json", prep)
    print(f"{name} written - no solver launched", flush=True)


def add_inversion_blind():
    """rev 4: the blind inversion case (data of the -vs bank); no solver."""
    r1.install(); s = spec(); rr = rules(s); r = base.root()
    jobs = json.loads((r / "jobs.json").read_text())
    name, bank = BLIND[:2]
    if (r / name).exists() or name in jobs:
        raise FileExistsError(r / name)
    with acquisition(s):
        jobs[name] = base.write_case(r / name, rr, mode=1, model=r / "models" / "background",
                                     shots_x=rr["training_x_m"], backend="cuda", arm="D")
    jobs[name]["bank"] = bank
    jobs[name]["input_sha256"] = base.bindings(r / name)
    base.save(r / "jobs.json", jobs)
    prep = json.loads((r / "preparation.json").read_text())
    prep.setdefault("revisions", []).append(dict(
        rev=4, change=f"blind inversion case {name} on {bank}",
        spec_sha256=base.sha(SPEC), criteria_sha256=base.sha(r1.CRITERIA),
        harness_sha256=base.sha(__file__)))
    base.save(r / "preparation.json", prep)
    print(f"{name} written - no solver launched", flush=True)


def observe():
    r = base.root(); jobs = json.loads((r / "jobs.json").read_text())
    for name, job in jobs.items():
        if job["mode"] != 1:
            continue
        bank = r / job["bank"]
        if not base.eval_done(bank):
            print(f"{name}: {bank.name} has no complete run yet, skipped", flush=True)
            continue
        for k in range(1, len(job["shots_x"]) + 1):
            for comp in ("x", "y"):
                shutil.copyfile(bank / "su" / f"synthetic_{comp}.su.shot{k}",
                                r / name / f"observed_{comp}.su.shot{k}")
        job["input_sha256"] = base.bindings(r / name)
    base.save(r / "jobs.json", jobs)


def run(name, wall_seconds, rss_gib, release, segments):
    r1.install(); r1.run(name, wall_seconds, rss_gib, release, segments)
    path = base.root() / name / "run.json"
    if path.exists():
        info = json.loads(path.read_text())
        info.update(vsres01_harness_sha256=base.sha(__file__), spec_sha256=base.sha(SPEC))
        base.save(path, info)


def _bank_data(case, s, rr):
    ns = rr["grid"]["nt"]
    return np.concatenate([base.su(case / "su" / f"synthetic_{c}.su.shot{k}", ns).ravel()
                           for k in range(1, len(s["acquisition"]["sources_x_m"]) + 1)
                           for c in ("x", "y")]).astype(np.float64)


def _read(path, rr):
    return base.read_model(path, rr)


def sensitivity():
    s = spec(); rr = rules(s); r = base.root()
    for name in list(BANKS) + list(GRADIENTS):
        if not base.eval_done(r / name):
            raise SystemExit(f"{name}: no complete run")
    ms = {k: {f: v.astype(np.float64) for f, v in m.items()} for k, m in models(s).items()}
    grads = {g[5:]: {f: _read(r / g / "jacobian" / GRADIENT_FILE.format(field=f), rr)
                     for f in ("vp", "vs")} for g in GRADIENTS}
    data = {b[5:]: _bank_data(r / b, s, rr) for b in BANKS}
    result = sensitivity_metrics(s, ms["background"], ms, grads, data)
    result.update(spec_sha256=base.sha(SPEC), harness_sha256=base.sha(__file__))
    base.save(r / "sensitivity.json", result)
    print(json.dumps(result, indent=2))


def assess(case_name=None, truth_name="vs-plus", sign=1.0, out="criteria-results.json"):
    s = spec(); rr = rules(s); r = base.root(); case = r / (case_name or INVERSION[0])
    status = base.run_status(case, rr)
    ms = {k: {f: v.astype(np.float64) for f, v in m.items()} for k, m in models(s).items()}
    result = dict(status=status, run=base.run_report(case), spec_sha256=base.sha(SPEC),
                  harness_sha256=base.sha(__file__))
    if status == "complete":
        n, it = len(rr["stages_hz"]), rr["iterations"]
        final = {f: _read(case / "model" / f"inverted_stage_{n}_it_{it}.{f}", rr) for f in ("vp", "vs")}
        result["criteria"] = k_criteria(s, ms["background"], final, ms[truth_name], sign)
    else:
        result["criteria"] = {k: dict(met=False, reason=f"inversion {status} (E-15)") for k in ("K1", "K2", "K3")}
    result.update(case=case.name, truth=truth_name, sign=sign)
    base.save(r / out, result)
    print(json.dumps(result, indent=2))


def assess_blind():
    name, _, truth, sign = BLIND
    assess(name, truth, sign, "criteria-results-blind.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "rewrite-gradients", "add-inversion-r3", "add-inversion-blind",
                 "observe", "sensitivity", "assess", "assess-blind"):
        sub.add_parser(name)
    p = sub.add_parser("run"); p.add_argument("case")
    p.add_argument("--wall-seconds", type=float, required=True)
    p.add_argument("--rss-gib", type=float, required=True)
    p.add_argument("--owner-release", required=True)
    p.add_argument("--segments", type=int, default=8)
    a = parser.parse_args()
    if a.command == "run":
        run(a.case, a.wall_seconds, a.rss_gib, a.owner_release, a.segments)
    else:
        dict(prepare=prepare, observe=observe, sensitivity=sensitivity, assess=assess,
             **{"rewrite-gradients": rewrite_gradients,
                "add-inversion-r3": add_inversion_r3, "add-inversion-blind": add_inversion_blind,
                "assess-blind": assess_blind})[a.command]()


if __name__ == "__main__":
    main()
