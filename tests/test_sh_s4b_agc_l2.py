"""SH-S4b: fixed observed AGC. See docs/sh_s4b_agc_l2.md."""
import math
import os
from pathlib import Path
import struct
import subprocess

import pytest

from tests import test_sh_objective_only_01 as oo
from tests import test_sh_s4_robust_misfits as s4
from tests.test_sh_objective_only_01 import probe_binary
from tests.test_sh_s4_robust_misfits import s4_case, s4_k8_case

pytestmark = pytest.mark.integration
SMALL = {8: 4.1277845852824384093, 16: 3.1282663215391996444}


@pytest.mark.parametrize("norm", [8, 16])
def test_receiver(repository_root, tmp_path, mpiexec, norm):
    exe = tmp_path / "agc"
    subprocess.run(["mpicc", "-O2", "-I", repository_root / "src/SH",
                    repository_root / "tests/utilities/sh_s4b_agc.c", "-lm", "-o", exe],
                   check=True)

    def evaluate(step=0, ranks=1, empty=0):
        raw = subprocess.check_output([mpiexec, "--oversubscribe", "-n", str(ranks),
                                       exe, str(norm), str(step), str(empty)], text=True,
                                      timeout=60)
        rows = sorted(list(map(float, ln.split())) for ln in raw.splitlines())
        assert [r[0] for r in rows] == list(range(4))
        return math.fsum(r[1] for r in rows), [r[2:] for r in rows]

    j, bar = evaluate()
    assert math.isclose(j, SMALL[norm], rel_tol=1e-13)
    parallel, bars = evaluate(ranks=5)  # includes rank without receivers
    assert bars == bar and math.isclose(parallel, SMALL[norm], rel_tol=1e-13)
    for i, trace in enumerate(bar):
        for n, actual in enumerate(trace):
            local = (2.5 if n <= 2 else 4.5) if i == 0 else 1
            numerator = ([0, 0.5, -1, 0, 2, 1][n] if i == 0 else -int(i == 1 and n > 0))
            expected = numerator / (local + 19/144)**(norm/16)
            assert math.isclose(actual, expected, rel_tol=1e-13)
    assert evaluate(empty=1) == (0, [[0]*6]*4)
    assert bar[2:] == [[0]*6]*2 and bar[0][3] == 0
    assert all(trace[0] == 0 for trace in bar)
    h = 2**-10
    fd = (evaluate(h)[0] - evaluate(-h)[0]) / (2*h)
    dot = math.fsum(v*(i+n+1) for i, trace in enumerate(bar) for n, v in enumerate(trace))
    assert math.isclose(fd, dot, rel_tol=1e-8)
    print("AGC receiver", norm, j, dot, fd)


@pytest.mark.parametrize("norm", [8, 16])
def test_fixed_source(s4_case, norm):
    """Reuse the actual STF3 signal for every perturbed model, never re-fit."""
    case = s4_case
    root = case["root"]
    ops = s4.MODES["combined"]
    tag = f"agc{norm}"
    workflow = s4._workflow(case, tag, [s4._row(lnorm=norm, inv_stf=3, **ops)])
    j, grad, run = s4._fwi(case, tag, workflow, want_gradient=True, ranks=2)
    assert "D_forward" not in run.stdout
    assert "AGC half_samples 333 floor 1.000000e-03" in run.stdout
    raw = (root / f"model/{tag}_stage_1_it_1.stf").read_bytes()
    nw = len(raw)//4
    signal = list(struct.unpack(f"={nw}f", raw))
    assert any(signal)
    s4._signal_file(root / f"source/{tag}_shot_1.dat", signal + [0.0]*(s4.NS-nw))
    replace = {"(QUELLART) = 1\n": "(QUELLART) = 3\n",
               "(SIGNAL_FILE) = source/signal.dat\n": f"(SIGNAL_FILE) = source/{tag}\n"}
    known = s4._workflow(case, tag+"_known", [s4._row(lnorm=norm, **ops)])
    base = {s: s4._read_model(root / f"model/start.{s}") for s in grad}

    def value(model):
        parameter = root / "known.inp"
        s4._parameter(parameter, mode=1, model=model, itermax=0, nprocx=2, replace=replace)
        path = oo._objective_path(case)
        path.unlink(missing_ok=True)
        s4._ok(s4._run(case, parameter, known, 2))
        return oo._table(case, nshots=1)[0]["sum"]

    assert math.isclose(value("model/start"), j, rel_tol=1e-6)
    from tests.test_sh_s3_stf import _q_only_direction
    # (recorded steps, graded steps). Qs alone is graded at max dQ 6.4 only
    # (S-2 direction 0.8, S-3 direction 0.32) and recorded below: with the
    # fixed STF3 signal the Qs derivative is about 3e-3 of J, so the binary32
    # noise of the forward (about 1e-5 of J) gives a predicted 1-sigma FD
    # error of 0.36 % at 0.8 but 0.72 % at 0.4 (Owner decisions 2026-12-14,
    # following the S-3 Q steps of 2026-11-23). See docs/sh_s4b_agc_l2.md.
    steps = {"vs": ((0.2, 0.1), (0.2, 0.1)), "rho": ((0.2, 0.1), (0.2, 0.1)),
             "qs": ((0.8, 0.4, 0.2, 0.1), (0.8,)),
             "qs_s3": ((0.32, 0.16, 0.08, 0.04), (0.32,))}
    failures = []
    for label, direction in [*s4._direction().items(), ("qs_s3", _q_only_direction()["qs"])]:
        field = label.split("_")[0]
        ad = math.fsum(g*d for g, d in zip(grad[field], direction))
        assert ad != 0
        recorded, graded = steps[label]
        values = {}
        for x in sorted({round(s*m*h, 6) for h in recorded for m in (1, 2) for s in (1, -1)}):
            for name, b0 in base.items():
                y = [b + x*d for b, d in zip(b0, direction)] if name == field else b0
                s4._write_model(root / f"model/probe.{name}", y)
            values[x] = value("model/probe")
        for h in recorded:
            v = {m: values[round(m*h, 6)] for m in (1, -1, 2, -2)}
            fd = (8*(v[1]-v[-1]) - (v[2]-v[-2])) / (12*h)
            error = abs(fd-ad)/abs(ad)
            # Falsification: the Q gradient scaled by 1.05 must fail at the graded steps.
            blunt = abs(fd-1.05*ad)/abs(1.05*ad)
            print("AGC FD", norm, label, h, ad, fd, error, "x1.05", blunt)
            if h in graded and error > 5e-3:
                failures.append((label, h, error))
            if h in graded and field == "qs" and blunt <= 5e-3:
                failures.append((label, h, "x1.05 not detected", blunt))
    assert not failures, failures


@pytest.mark.parametrize("first,second,inv_stf",
                         [(2, 8, 0), (8, 2, 0), (5, 8, 0), (8, 5, 0), (2, 16, 3)])
def test_mixed_stages(s4_case, first, second, inv_stf):
    """L2/NCC and AGC stages in one run with different filters: stage 1 is
    the one-stage run, stage 2 starts at the ITERMAX 0 value of its own row
    on the stage-1 model, and only the AGC stage reports an AGC window."""
    case = s4_case
    root = case["root"]
    ops = s4.MODES["combined"]
    rows = [s4._row(lnorm=first, inv_stf=inv_stf, **ops),
            s4._row(lnorm=second, inv_stf=inv_stf, **dict(ops, fc_high=18.0))]
    tag = f"mixed{first}{second}_{inv_stf}"
    _, _, run = s4._fwi(case, tag, s4._workflow(case, tag, rows), ranks=2)
    misfit = s4._misfit_rows(case)
    assert [int(r[-1]) for r in misfit] == [1, 2], misfit
    agc = [ln.strip() for ln in run.stdout.splitlines() if "AGC half_samples" in ln]
    stage, norm, half = (1, first, 333) if first in (8, 16) else (2, second, 222)  # round(2/fc/DT)
    assert len(set(agc)) == 1 and agc[0].startswith(
        f"Exact SH misfit: stage {stage} LNORM {norm} AGC half_samples {half} "), agc
    fields = ("vs", "rho", "qs")
    two = {s: (root / f"model/{tag}_stage_1_it_1.{s}").read_bytes() for s in fields}
    _, _, _ = s4._fwi(case, tag + "_one", s4._workflow(case, tag + "_one", rows[:1]), ranks=2)
    one = s4._misfit_rows(case)
    assert one[0] == misfit[0]
    assert all((root / f"model/{tag}_one_stage_1_it_1.{s}").read_bytes() == two[s] for s in fields)
    parameter = root / f"{tag}_reload.inp"
    s4._parameter(parameter, mode=1, model=f"model/{tag}_stage_1_it_1", itermax=0, nprocx=2)
    oo._objective_path(case).unlink(missing_ok=True)
    s4._ok(s4._run(case, parameter, s4._workflow(case, tag + "_reload", rows[1:]), 2))
    table = oo._table(case, nshots=1)
    assert len(table) == 1 and table[0]["lnorm"] == second and table[0]["fc"] == (0.0, 18.0)
    print("AGC mixed", first, second, misfit[1][4], table[0]["sum"])
    assert math.isclose(float(misfit[1][4]), table[0]["sum"], rel_tol=1e-6)


@pytest.mark.parametrize("norm", [8, 16])
def test_cache_bitwise(s4_k8_case, monkeypatch, norm):
    """The diagonal is computed once per shot and stage and reused by gradient,
    line-search trials and later iterations; outputs are bytewise those of the
    recomputing path (DENISE_SH_AGC_CACHE=0). Two shot groups, two AGC stages
    with different filters and windows (the stage change must recompute)."""
    case = s4_k8_case
    rows = [s4._row(lnorm=norm, inv_stf=3, time_filt=1, fc_high=10.0, order=4, timewin=1,
                    gamma=2000.0, twm=0.01, twp=0.02, mute=1, offsetc=65.0),
            s4._row(lnorm=norm, inv_stf=0, time_filt=1, fc_high=16.0, order=4)]
    tag = f"cache{norm}c"
    run = s4._k8_fwi(case, tag, rows, groups=2)
    s4._ok(run)
    got = s4.k8_outputs(case, tag)          # log/misfit is shared: read before the second run
    agc = sorted({ln.strip() for ln in run.stdout.splitlines() if "AGC half_samples" in ln})
    assert [ln.split()[4] for ln in agc] == ["1", "2"], agc
    monkeypatch.setenv("DENISE_SH_AGC_CACHE", "0")
    ref_tag = f"cache{norm}n"
    ref_run = s4._k8_fwi(case, ref_tag, rows, groups=2)
    s4._ok(ref_run)
    ref = s4.k8_outputs(case, ref_tag)
    misfit = [ln.split() for ln in got["misfit"].decode().splitlines() if ln.strip()]
    assert [int(r[-1]) for r in misfit] == [1, 1, 2, 2], misfit
    assert sorted(got) == sorted(ref) and len(ref) > 3, sorted(set(got) ^ set(ref))
    assert [k for k in ref if ref[k] != got[k]] == []
    assert s4.k8_lines(run.stdout) == s4.k8_lines(ref_run.stdout)
    print("AGC cache", norm, [r[4] for r in misfit])


@pytest.mark.parametrize("norm", [8, 16])
def test_paths(s4_k8_case, probe_binary, norm):
    case = s4_k8_case
    rows = [s4._row(lnorm=norm, inv_stf=3, **oo.COMBINED)]
    s4._ok(oo._run(case, "value", rows, 0))
    table = oo._table(case)[0]
    s4._ok(oo._run(case, "groups", rows, 0, ranks=2))
    assert oo._table(case)[0] == table
    run = oo._run(case, "gradient", rows, 2, binary=probe_binary)
    s4._ok(run)
    assert table["sum"] == float(oo.PROBE.findall(run.stdout)[0])
    records = s4._misfit_rows(case)
    assert len(records) == 2 and float(records[0][0]) > 0
    assert records[0][6] == records[1][4]
    print("AGC paths", norm, table["sum"], records[0][6], records[1][4])


@pytest.mark.parametrize("norm", [8, 16])
def test_records(s4_case, norm):
    case = s4_case
    path = case["root"] / "records.inp"
    for half, floor, opts, reason in [
            ("0.005", "0.025", {}, "AGC half_samples 10 floor 2.500000e-02"),
            ("0", "0", {}, "AGC_HALF_WINDOW > 0"),
            ("-1", "0", {}, "must be finite"),
            ("1", "nan", {}, "must be finite"),
            ("bad", "0", {}, "record 178"),
            ("1", "bad", {}, "record 179"),
            ("1", "0", dict(inv_stf=1), "AGC requires INV_STF"),
            ("1", "0", dict(normalize=1), "NORMALIZE")]:
        s4._parameter(path, mode=1, model="model/start", itermax=0)
        with path.open("a") as fp:
            fp.write(f"AGC_HALF_WINDOW ={half}\nAGC_FLOOR_REL ={floor}\n")
        workflow = s4._workflow(case, "records", [s4._row(lnorm=norm, **opts)])
        run = s4._run(case, path, workflow)
        if half == "0.005":
            s4._ok(run)
        else:
            assert run.returncode or "MPI_ABORT" in run.stdout
        assert reason in run.stdout, run.stdout[-1500:]


@pytest.mark.parametrize("norm", [8, 16])
def test_unfiltered_override(s4_case, norm):
    """Independent sliding windows on SU records, including the last sample."""
    case = s4_case
    root = case["root"]
    path = root / "offline.inp"
    s4._parameter(path, mode=0, model="model/start", seis_vy="su/check_y.su")
    s4._ok(s4._run(case, path, s4._workflow(case, "start", [s4._row(lnorm=2)])))
    syn, obs = [s4.read_su_float_samples(root / f"su/{name}_y.su.shot1", s4.NTR, s4.NS)
                for name in ("check", "observed")]
    traces = [range(i+1, i+s4.NS) for i in range(0, len(obs), s4.NS)]
    assert all(any(obs[n] for n in t) for t in traces)
    eps2 = 0.025**2 * math.fsum(obs[n]**2 for t in traces for n in t) / sum(map(len, traces))

    def term(t, n):
        window = obs[max(t.start, n-10):min(t.stop, n+11)]
        g2 = eps2 + math.fsum(x*x for x in window)/len(window)
        return 0.5*(syn[n]-obs[n])**2 / g2**(norm/16)

    ref = math.fsum(term(t, n) for t in traces for n in t)
    s4._parameter(path, mode=1, model="model/start", itermax=0)
    with path.open("a") as fp:
        fp.write("AGC_HALF_WINDOW =0.005\nAGC_FLOOR_REL =0.025\n")
    s4._ok(s4._run(case, path, s4._workflow(case, "override", [s4._row(lnorm=norm)])))
    value = oo._table(case, nshots=1)[0]["sum"]
    print("AGC offline", norm, ref, value)
    assert math.isclose(value, ref, rel_tol=1e-5)


@pytest.mark.skipif(not os.getenv("DENISE_S4B_BASE_BINARY"), reason="requires S4b base binary")
@pytest.mark.parametrize("norm", [2, 5])
@pytest.mark.parametrize("groups", [1, 2])
def test_base(s4_k8_case, norm, groups):
    case = s4_k8_case
    rows = [s4._row(lnorm=norm, inv_stf=3, **oo.COMBINED)]
    snapshots = []
    for label, binary in [("before", Path(os.environ["DENISE_S4B_BASE_BINARY"])),
                        ("after", case["binary"])]:
        tag = f"{label}_{norm}_{groups}"
        run = s4._k8_fwi(case, tag, rows, groups=groups, binary=binary)
        s4._ok(run)
        run = s4.without_bound_count(run)
        files = s4.k8_outputs(case, tag)
        assert any(k.endswith(".stf") for k in files)
        (case["root"] / f"{tag}.stdout").write_text(run.stdout)
        # K-8 shot roots can print their STF lines in either order, and the
        # interleaved MPI output can carry a leading blank on either line.
        lines = [ln.strip() for ln in run.stdout.splitlines() if ln.strip().startswith("Exact SH")]
        snapshots.append((files, s4.k8_lines(run.stdout), sorted(lines)))
        s4._ok(oo._run(case, tag, rows, 0, ranks=groups, binary=binary))
        files["objective"] = oo._objective_path(case).read_bytes()
    assert snapshots[0][:2] == snapshots[1][:2]
    assert snapshots[0][2] == snapshots[1][2], [
        pair for pair in zip(snapshots[0][2], snapshots[1][2]) if pair[0] != pair[1]][:2]
    print("AGC base", norm, groups, len(files))
