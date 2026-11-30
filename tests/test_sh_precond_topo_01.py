"""SH-PRECOND-TOPO-01: receiver-sum term (A), receiver taper (B) and
topography taper (C) in the exact viscoelastic SH FWI
(docs/sh_precond_topo_01_contract.md).  Driver level on the 32x32
SH-LBFGS-01 fixture (DH 10 m, CPML width 6 on all sides, receivers in row
J = 16, source at (16, 16)):

P1  switches off: records 138-145 with odd parameters change no output and
    print nothing new;
P2  .rterm, .taper, .update_mask and .precond equal the independent formulas
    of the contract on every decomposition; B and C fix no cell;
P3  the raw gradient and the forward energy are bitwise unchanged;
P4  two stages of L-BFGS with all switches: fixed cells stay at the start
    model, J decreases, the share line is printed and in range;
P5  configuration aborts before the first iteration with the named reason
    (including the clipped depth gain of records 144-145);
P6  the forward-modelling path ignores records 138-145;
P7  (optional, DENISE_TOPO_BASE_BINARY) with the switches off every output
    is bitwise equal to the base binary;
P8  sloping topography with the source in the first free cell of its column,
    column tops across a vertical subdomain boundary, OPT_PRECOND 2 and 0.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import struct

import pytest

from tests.test_sh_lbfgs_01 import (  # noqa: F401  (driver_case is used by name)
    DRIVER_CELLS, DRIVER_FW, DRIVER_N, MODEL_SUFFIXES, SCALED_EPS, _files, _grids,
    _lbfgs_log, _read_native, _run_denise, _to_grid, _workflow_row, _write_parameter,
    _write_workflow, driver_case, ref32)
from tests.test_sh_mask_01 import (
    _effective_mask, _file_mask, _misfit, _ok, _patch, _switches, _taper_reference,
    _write_mask_files)
from tests.utilities import sh_precond_topo_01_reference as ref

N = DRIVER_N
DH = 10.0
RECEIVERS = [(10, 16), (12, 16), (14, 16), (18, 16), (20, 16), (22, 16)]
GRAD_SUFFIXES = ("grad_vs", "grad_rho", "grad_qs")
STEP_SUFFIXES = ("step_vs", "step_rho", "step_qs")
TRAILING = (("STF_LENGTH", -1.0), ("SH_EXACT_SEGMENTS", 0), ("OPT_BOUNDS", 0),
            ("OPT_LS_FAIL_NEXT_STAGE", 0), ("OPT_PRECOND_REC_TERM", 0),
            ("SWS_TAPER_GRAD_RECEIVERS", 0), ("RECTAPER_RADIUS", 0.0),
            ("RECTAPER_FLOOR", 0.0), ("SWS_TAPER_GRAD_TOPO", 0), ("TOPOTAPER_LENGTH", 0.0),
            ("TOPOTAPER_EXP", 0.0), ("TOPOTAPER_CLIP", 0.0))
SHARE_LINE = re.compile(r"Exact SH receiver/topography taper: stage (\d+) iteration (\d+) "
                        r"rec_taper_share (\S+) topo_taper_share (\S+)")
NEW_TEXT = ("Exact SH receiver term", "Exact SH receiver/topography taper")
A = {"OPT_PRECOND_REC_TERM": 1}
B = {"SWS_TAPER_GRAD_RECEIVERS": 1, "RECTAPER_RADIUS": 25.0, "RECTAPER_FLOOR": 0.2}
C = {"SWS_TAPER_GRAD_TOPO": 1, "TOPOTAPER_LENGTH": 45.0, "RECTAPER_FLOOR": 0.2}
GAIN = {"TOPOTAPER_EXP": 2.0, "TOPOTAPER_CLIP": 95.0}


def _append_records(parameter: Path, values: dict) -> None:
    """Records 134-145 after the 133 records of _write_parameter."""
    assert set(values) <= {name for name, _ in TRAILING}
    text = "".join(f"({name}) = {values.get(name, default)}\n" for name, default in TRAILING)
    parameter.write_text(parameter.read_text(encoding="ascii") + text, encoding="ascii",
                         newline="\n")


def _fwi(case: dict, name: str, *, records: dict | None = None, legacy: dict | None = None,
         itermax: int = 1, nprocx: int = 1, nprocy: int = 1, scaling: int = 1,
         precond: int = 2, lbfgs: int = 0, workflow: Path | None = None,
         binary: Path | None = None):
    output = f"model/{name}"
    parameter = case["root"] / f"{name}.inp"
    _write_parameter(parameter, records=133, mode=1, model_prefix="model/start",
                     grad_method=0, inv_mod_out=1, inv_model_file=output, itermax=itermax,
                     nprocx=nprocx, nprocy=nprocy, eps_scale=SCALED_EPS, scaling=scaling,
                     diag=1, precond=precond, lbfgs=lbfgs)
    if legacy:
        _patch(parameter, legacy)
    if records is not None:
        _append_records(parameter, records)
    misfit = case["root"] / "log/misfit"
    if misfit.exists():
        misfit.unlink()
    if workflow is None:
        workflow = case["root"] / "wf_topo_one.inp"
        _write_workflow(workflow, [_workflow_row(pro=0.0)])
    run = _run_denise(binary or case["binary"], case["mpiexec"], case["root"], parameter,
                      workflow, ranks=nprocx * nprocy)
    return run, output


def _ref_grids(*, a=False, b=False, c=False, gain=False, file_mask=None, source_radius=None):
    """Independent T, effective mask and R (indexed [J-1][I-1])."""
    t_src = _taper_reference(source_radius, 0) if source_radius is not None else None
    mask = _effective_mask(file_mask, t_src)
    mask_before_source = _effective_mask(file_mask, None)
    factors = [t_src if t_src is not None else [[1.0] * N for _ in range(N)]]
    if b:
        factors.append(ref.global_field(N, N, lambda x, y: ref.receiver_taper(
            x, y, RECEIVERS, DH, B["RECTAPER_RADIUS"], B["RECTAPER_FLOOR"])))
    if c:
        factors.append(ref.topo_taper(mask_before_source, DH, C["TOPOTAPER_LENGTH"],
                                      C["RECTAPER_FLOOR"]))
    taper = ref.total_taper(*factors)
    if gain:
        g = ref.topo_gain(mask_before_source, DH, C["TOPOTAPER_LENGTH"], GAIN["TOPOTAPER_EXP"],
                          GAIN["TOPOTAPER_CLIP"])
        taper = [[ref.gain_product(t, x) for t, x in zip(tr, gr)] for tr, gr in zip(taper, g)]
    rterm = ref.global_field(N, N, lambda x, y: ref.receiver_sum(x, y, RECEIVERS)) if a else None
    return taper, mask, rterm


def _metric_reference(energy, rterm, taper, mask, eps=0.005):
    """D = T * P with P = 1/(sqrt(E) R + eps W_max) on free cells (SH-PRECOND-01 2.3);
    eps is the float32 record value."""
    eps = ref.f32(eps)
    w = [[math.sqrt(energy[j][i]) * rterm[j][i] for i in range(N)] for j in range(N)]
    w_max = max(w[j][i] for j in range(N) for i in range(N) if mask[j][i] == 1.0)
    return [[ref.f32(taper[j][i] * ref.f32(1.0 / (w[j][i] + eps * w_max)))
             if mask[j][i] == 1.0 else 0.0 for i in range(N)] for j in range(N)]


def _ulp_close(got: float, want: float, ulps: int = 4) -> bool:
    a = struct.unpack("=i", struct.pack("=f", got))[0]
    b = struct.unpack("=i", struct.pack("=f", want))[0]
    return abs(a - b) <= ulps


def _model_outputs(root: Path, output: str) -> dict:
    name = Path(output).name
    return {p.name.replace(name, "X"): p.read_bytes()
            for p in sorted((root / "model").glob(f"{name}_*"))}


# P1 --------------------------------------------------------------------------

@pytest.mark.integration
def test_p1_switches_off_change_nothing(driver_case: dict) -> None:
    root = driver_case["root"]
    plain, out_a = _fwi(driver_case, "p1_plain", itermax=2, lbfgs=1)
    _ok(plain)
    odd, out_b = _fwi(driver_case, "p1_odd", itermax=2, lbfgs=1,
                      records={"RECTAPER_RADIUS": -1.0, "RECTAPER_FLOOR": 7.0,
                               "TOPOTAPER_LENGTH": float("nan"), "TOPOTAPER_CLIP": -5.0})
    _ok(odd)
    assert not any(t in plain.stdout + odd.stdout for t in NEW_TEXT)
    a, b = _model_outputs(root, out_a), _model_outputs(root, out_b)
    assert a and a.keys() == b.keys() and not any("rterm" in k for k in a)
    for key in a:
        assert a[key] == b[key], key


# P2 --------------------------------------------------------------------------

VARIANTS = {
    "a": dict(records=A),
    "b": dict(records=B),
    "c_deck": dict(records=C, mask=True),
    "abc_source_deck": dict(records={**A, **B, **C}, mask=True, radius=55.0),
    "c_gain_deck": dict(records={**C, **GAIN}, mask=True),
    "abc_gain_source_deck": dict(records={**A, **B, **C, **GAIN}, mask=True, radius=55.0),
}


@pytest.mark.integration
@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("procs", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_p2_fields_match_the_contract(driver_case: dict, variant: str, procs) -> None:
    root = driver_case["root"]
    v = VARIANTS[variant]
    file_mask = _file_mask() if v.get("mask") else None
    legacy = _switches(driver_case,
                       mask=_write_mask_files(root, "p2", _file_mask()) if file_mask else None,
                       radius=v.get("radius"))
    run, out = _fwi(driver_case, f"p2_{variant}_{procs[0]}x{procs[1]}", nprocx=procs[0],
                    nprocy=procs[1], records=v["records"], legacy=legacy or None)
    _ok(run)
    recs = v["records"]
    taper, mask, rterm = _ref_grids(a="OPT_PRECOND_REC_TERM" in recs,
                                    b="SWS_TAPER_GRAD_RECEIVERS" in recs,
                                    c="SWS_TAPER_GRAD_TOPO" in recs,
                                    gain="TOPOTAPER_EXP" in recs, file_mask=file_mask,
                                    source_radius=v.get("radius"))
    if "TOPOTAPER_EXP" in recs:
        assert "TOPOTAPER_EXP 2.000000e+00 TOPOTAPER_CLIP 9.500000e+01" in run.stdout
    if rterm is not None:
        assert f"Exact SH receiver term: OPT_PRECOND_REC_TERM 1 receivers {len(RECEIVERS)}" \
            in run.stdout
        got = _grids(driver_case, out, 1, ("rterm",))[0]
        assert [[struct.pack("=f", x) for x in r] for r in got] == \
            [[struct.pack("=f", x) for x in r] for r in rterm]
    else:
        assert not _files(driver_case, out, 1, ["rterm"])["rterm"].exists()
        rterm_line = [[math.asinh((22 - (i + 1)) / (j + 1)) - math.asinh((10 - (i + 1)) / (j + 1))
                       for i in range(N)] for j in range(N)]
        rterm = [[ref.f32(x) for x in r] for r in rterm_line]
    tapered = any(k in recs for k in ("SWS_TAPER_GRAD_RECEIVERS", "SWS_TAPER_GRAD_TOPO"))
    if tapered or file_mask is not None or v.get("radius") is not None:
        got_mask = _grids(driver_case, out, 1, ("update_mask",))[0]
        assert got_mask == mask                   # B and C fix no cell
    else:                                         # A alone: no mask diagnostics (SH-MASK-01)
        assert not _files(driver_case, out, 1, ["update_mask"])["update_mask"].exists()
    if tapered or v.get("radius") is not None:
        got = _grids(driver_case, out, 1, ("taper",))[0]
        floor = ref.f32(0.2)
        for j in range(N):
            for i in range(N):
                w = taper[j][i]
                if w in (0.0, 1.0, floor):
                    assert got[j][i] == w, (i, j, got[j][i], w)
                else:
                    assert abs(got[j][i] - w) <= 3.0e-7 * w, (i, j, got[j][i], w)
        if "TOPOTAPER_EXP" in recs:                   # the gain is applied and clipped
            assert max(max(r) for r in got) == pytest.approx(
                (GAIN["TOPOTAPER_CLIP"] / C["TOPOTAPER_LENGTH"]) ** 2, rel=1e-6)
        assert min(got[j][i] for j in range(N) for i in range(N) if mask[j][i] == 1.0) > 0.0
    else:
        taper = [[1.0] * N for _ in range(N)]
    energy = _grids(driver_case, out, 1, ("energy",))[0]
    want = _metric_reference(energy, rterm, taper, mask)
    got = _grids(driver_case, out, 1, ("precond",))[0]
    for j in range(N):
        for i in range(N):
            assert _ulp_close(got[j][i], want[j][i]), (i, j, got[j][i], want[j][i])


# P3 --------------------------------------------------------------------------

@pytest.mark.integration
def test_p3_raw_gradient_and_energy_unchanged(driver_case: dict) -> None:
    root = driver_case["root"]
    legacy = _switches(driver_case, mask=_write_mask_files(root, "p3", _file_mask()))
    off, oout = _fwi(driver_case, "p3_off", legacy=legacy)
    _ok(off)
    j_off = _misfit(driver_case)[0][4]
    on, nout = _fwi(driver_case, "p3_on", legacy=legacy, records={**A, **B, **C})
    _ok(on)
    suffixes = GRAD_SUFFIXES + ("energy",)
    a, b = _files(driver_case, oout, 1, suffixes), _files(driver_case, nout, 1, suffixes)
    for s in suffixes:
        assert a[s].read_bytes() == b[s].read_bytes(), s
    assert _misfit(driver_case)[0][4] == j_off
    for s in ("step_vs", "precond"):
        assert _files(driver_case, oout, 1, [s])[s].read_bytes() != \
            _files(driver_case, nout, 1, [s])[s].read_bytes(), s


# P4 --------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("records,shares", [({**A, **B, **C}, (True, True)),
                                            (B, (True, False)), ({**A, **C}, (False, True)),
                                            ({**A, **B, **C, **GAIN}, (True, True))])
def test_p4_two_stages_lbfgs(driver_case: dict, records: dict, shares) -> None:
    root = driver_case["root"]
    legacy = _switches(driver_case, mask=_write_mask_files(root, "p4", _file_mask()),
                       radius=55.0)
    wf = root / "wf_topo_two.inp"
    _write_workflow(wf, [_workflow_row(pro=0.0), _workflow_row(pro=0.0)])
    tag = "".join(k[0] for k in sorted(records))
    run, out = _fwi(driver_case, f"p4_{tag}_{len(records)}", itermax=2, lbfgs=1,
                    workflow=wf, legacy=legacy, records=records)
    _ok(run)
    _, mask, _ = _ref_grids(file_mask=_file_mask(), source_radius=55.0)
    start = [_to_grid(_read_native(driver_case["start"].with_suffix(f".{s}")))
             for s in MODEL_SUFFIXES]
    changed = 0
    for stage in (1, 2):
        for it in (1, 2):
            models = _grids(driver_case, out, it, MODEL_SUFFIXES, stage)
            for c in range(3):
                for j in range(N):
                    for i in range(N):
                        if mask[j][i] == 0.0:
                            assert struct.pack("=f", models[c][j][i]) == \
                                struct.pack("=f", start[c][j][i]), (stage, it, c, i, j)
                        elif models[c][j][i] != start[c][j][i]:
                            changed += 1
    assert changed > 0
    lines = SHARE_LINE.findall(run.stdout)
    assert [(int(s), int(k)) for s, k, _, _ in lines] == [(1, 1), (1, 2), (2, 1), (2, 2)]
    for _, _, rec_share, topo_share in lines:
        for on, value in zip(shares, (float(rec_share), float(topo_share))):
            assert (0.0 <= value <= 1.0) if on else value == -1.0
    for r in _misfit(driver_case):
        assert float(r[5]) < float(r[4])
    assert "lbfgs" in [l["action"] for l in _lbfgs_log(run)]


# P5 --------------------------------------------------------------------------

ABORTS = {
    "rec_term_2": ({"OPT_PRECOND_REC_TERM": 2}, {}, "OPT_PRECOND_REC_TERM=2"),
    "rec_term_without_precond": (A, dict(precond=0),
                                 "OPT_PRECOND_REC_TERM = 1 requires OPT_PRECOND = 2"),
    "receivers_2": ({**B, "SWS_TAPER_GRAD_RECEIVERS": 2}, {}, "SWS_TAPER_GRAD_RECEIVERS=2"),
    "topo_2": ({**C, "SWS_TAPER_GRAD_TOPO": 2}, {}, "SWS_TAPER_GRAD_TOPO=2"),
    "receivers_without_scaling": (B, dict(scaling=0, precond=0),
                                  "SWS_TAPER_GRAD_RECEIVERS and SWS_TAPER_GRAD_TOPO require"),
    "topo_without_scaling": (C, dict(scaling=0, precond=0),
                             "SWS_TAPER_GRAD_RECEIVERS and SWS_TAPER_GRAD_TOPO require"),
    "radius_below_dh": ({**B, "RECTAPER_RADIUS": 9.5}, {}, "RECTAPER_RADIUS must be finite"),
    "radius_nan": ({**B, "RECTAPER_RADIUS": "nan"}, {}, "RECTAPER_RADIUS must be finite"),
    "length_below_dh": ({**C, "TOPOTAPER_LENGTH": 9.5}, {}, "TOPOTAPER_LENGTH must be finite"),
    "floor_zero_b": ({**B, "RECTAPER_FLOOR": 0.0}, {}, "RECTAPER_FLOOR must be finite"),
    "floor_one_c": ({**C, "RECTAPER_FLOOR": 1.0}, {}, "RECTAPER_FLOOR must be finite"),
    "floor_negative": ({**B, "RECTAPER_FLOOR": -0.5}, {}, "RECTAPER_FLOOR must be finite"),
    "gain_without_topo": ({**B, **GAIN}, {},
                          "TOPOTAPER_EXP != 0 requires SWS_TAPER_GRAD_TOPO = 1"),
    "gain_negative": ({**C, **GAIN, "TOPOTAPER_EXP": -1.0}, {},
                      "TOPOTAPER_EXP must be finite and > 0"),
    "gain_nan": ({**C, **GAIN, "TOPOTAPER_EXP": "nan"}, {}, "TOPOTAPER_EXP must be finite"),
    "clip_below_length": ({**C, **GAIN, "TOPOTAPER_CLIP": 44.0}, {},
                          "TOPOTAPER_CLIP must be finite and >= TOPOTAPER_LENGTH"),
    "clip_nan": ({**C, **GAIN, "TOPOTAPER_CLIP": "nan"}, {},
                 "TOPOTAPER_CLIP must be finite and >= TOPOTAPER_LENGTH"),
}


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(ABORTS))
@pytest.mark.parametrize("ranks", [1, 2])
def test_p5_configuration_aborts_before_first_iteration(driver_case: dict, name: str,
                                                        ranks: int) -> None:
    records, kwargs, reason = ABORTS[name]
    run, out = _fwi(driver_case, f"p5_{name}_{ranks}", nprocx=ranks, records=records, **kwargs)
    assert run.returncode != 0 or "MPI_ABORT was invoked" in run.stdout, run.stdout[-3000:]
    assert reason in run.stdout, run.stdout[-3000:]
    assert "TDFWI ITERATION" not in run.stdout
    assert not (driver_case["root"] / "log/misfit").exists()
    assert not list((driver_case["root"] / "model").glob(f"{Path(out).name}_*"))


@pytest.mark.integration
def test_p5_receiver_records_require_one_receiver_file(driver_case: dict) -> None:
    root = driver_case["root"]
    for k in range(1, 2):
        (root / f"receiver/line_shot_{k}.dat").write_text(
            (root / "receiver/line.dat").read_text(encoding="ascii"), encoding="ascii")
    run, out = _fwi(driver_case, "p5_readrec2", records=B, legacy={"READREC": 2})
    assert "require one receiver file for all shots (READREC = 1)" in run.stdout, \
        run.stdout[-3000:]
    assert "TDFWI ITERATION" not in run.stdout


# P6 --------------------------------------------------------------------------

@pytest.mark.integration
def test_p6_forward_path_ignores_the_records(driver_case: dict) -> None:
    root = driver_case["root"]
    outputs = []
    for name, records in (("plain", None),
                          ("set", {**A, **B, **C, **GAIN, "RECTAPER_FLOOR": 7.0})):
        parameter = root / f"p6_{name}.inp"
        _write_parameter(parameter, records=133)          # MODE 0 forward, records to 133
        _patch(parameter, {"SEIS_FILE_VY": f"su/p6_{name}_y.su"})
        if records is not None:
            _append_records(parameter, records)
        run = _run_denise(driver_case["binary"], driver_case["mpiexec"], root, parameter,
                          driver_case["workflows"]["one"])
        assert run.returncode == 0, run.stdout[-3000:]
        assert not any(t in run.stdout for t in NEW_TEXT)
        files = sorted((p.name.replace(f"p6_{name}", "X"), p.read_bytes())
                       for p in (root / "su").glob(f"p6_{name}_*") if p.is_file())
        assert files
        outputs.append(files)
    assert outputs[0] == outputs[1]


# P7 --------------------------------------------------------------------------

BASE_BINARY = os.environ.get("DENISE_TOPO_BASE_BINARY")


@pytest.mark.integration
@pytest.mark.skipif(not BASE_BINARY, reason="DENISE_TOPO_BASE_BINARY not set")
@pytest.mark.parametrize("config", ["sd_scaled", "precond_lbfgs_mask_taper", "rms_precond"])
@pytest.mark.parametrize("procs", [(1, 1), (2, 2)])
def test_p7_switches_off_bitwise_equal_to_base(driver_case: dict, config: str, procs) -> None:
    root = driver_case["root"]
    kwargs = {"sd_scaled": dict(scaling=1, precond=0),
              "precond_lbfgs_mask_taper": dict(
                  scaling=1, precond=2, lbfgs=1,
                  legacy=_switches(driver_case, mask=_write_mask_files(root, "p7", _file_mask()),
                                   radius=55.0)),
              "rms_precond": dict(scaling=2, precond=2)}[config]
    tag = f"{config}_{procs[0]}x{procs[1]}"
    base, bout = _fwi(driver_case, f"p7_base_{tag}", itermax=2, nprocx=procs[0],
                      nprocy=procs[1], binary=Path(BASE_BINARY), **kwargs)
    _ok(base)
    base_log = _misfit(driver_case)
    cand, cout = _fwi(driver_case, f"p7_cand_{tag}", itermax=2, nprocx=procs[0],
                      nprocy=procs[1], records={}, **kwargs)
    _ok(cand)
    assert [r[:-1] for r in _misfit(driver_case)] == [r[:-1] for r in base_log]
    a, b = _model_outputs(root, bout), _model_outputs(root, cout)
    assert a and a.keys() == b.keys()
    for key in a:
        assert a[key] == b[key], key


# P8 --------------------------------------------------------------------------

def _sloping_deck() -> list[list[float]]:
    """[J-1][I-1]: fixed deck J <= d(I), not flat.  d(16) = 15, so the source
    cell (16, 16) is the first free cell of its column; d = 18 for I >= 23, so
    with NPROCY 2 (rows 1-16 | 17-32) some column tops lie in the lower part."""
    def deck(i: int) -> int:
        return 18 if i >= 23 else 15 - abs(i - 16) // 2
    return [[0.0 if j <= deck(i) else 1.0 for i in range(1, N + 1)] for j in range(1, N + 1)]


@pytest.mark.integration
@pytest.mark.parametrize("precond", [2, 0])
@pytest.mark.parametrize("procs", [(1, 1), (1, 2), (2, 2)])
def test_p8_sloping_topography_source_at_the_top(driver_case: dict, precond: int,
                                                 procs) -> None:
    """Review W1/H1/H2: J_top comes from the mask before the source taper
    fixes the source cell (contract section 5), with a non-flat topography,
    column tops on both sides of a vertical subdomain boundary, and B/C with
    and without the preconditioner (T is then the whole metric)."""
    root = driver_case["root"]
    deck = _sloping_deck()
    legacy = _switches(driver_case, mask=_write_mask_files(root, "p8", deck), radius=55.0)
    tag = f"{precond}_{procs[0]}x{procs[1]}"
    run, out = _fwi(driver_case, f"p8_{tag}", nprocx=procs[0], nprocy=procs[1],
                    precond=precond, legacy=legacy, records={**B, **C, **GAIN})
    _ok(run)
    taper, mask, _ = _ref_grids(b=True, c=True, gain=True, file_mask=deck, source_radius=55.0)
    before = _effective_mask(deck, None)
    tops = ref.column_tops(before)
    assert tops[16 - 1] == 16 and mask[16 - 1][16 - 1] == 0.0      # the source cell
    assert {t for t in tops if t is not None} & set(range(17, 33))   # tops below row 16
    assert _grids(driver_case, out, 1, ("update_mask",))[0] == mask
    got = _grids(driver_case, out, 1, ("taper",))[0]
    floor = ref.f32(0.2)
    for j in range(N):
        for i in range(N):
            w = taper[j][i]
            if w in (0.0, 1.0, floor):
                assert got[j][i] == w, (i, j, got[j][i], w)
            else:
                assert abs(got[j][i] - w) <= 3.0e-7 * w, (i, j, got[j][i], w)
    if precond == 0:
        # T is the whole metric: the fallback step is a constant multiple of T * g.
        assert not _files(driver_case, out, 1, ["precond"])["precond"].exists()
        grad, step = _grids(driver_case, out, 1, ("grad_vs", "step_vs"))
        tg = [[got[j][i] * grad[j][i] for i in range(N)] for j in range(N)]
        scale = max(abs(v) for r in tg for v in r)
        ratios = [step[j][i] / tg[j][i] for j in range(N) for i in range(N)
                  if mask[j][i] == 1.0 and abs(tg[j][i]) > 1.0e-3 * scale]
        assert len(ratios) > 50
        assert max(ratios) - min(ratios) <= 1.0e-5 * max(abs(r) for r in ratios)
        assert all(step[j][i] == 0.0 for j in range(N) for i in range(N) if mask[j][i] == 0.0)
    for r in _misfit(driver_case):
        assert float(r[5]) < float(r[4])
