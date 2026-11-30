"""SH-PRECOND-TOPO-01 unit level: the public API of
src/SH/visco_sh_exact_precond_topo.c through a small mpicc harness
(tests/utilities/sh_precond_topo_01_harness.c) against the independent
reference tests/utilities/sh_precond_topo_01_reference.py (contract sections
3-6).

These tests need no DENISE binary and no MPI launcher (the harness is one MPI
process), so they run in the non-physics selection of the hosted CI.  The
driver-level tests stay in tests/test_sh_precond_topo_01.py (integration).

  U1  contract identity, API in header, Makefile and records in read_par
  U2  receiver-sum term (A) on several decompositions; flat receivers at the
      surface; rejections with nothing written
  U3  receiver taper (B): floor at the receiver, sin^2 ramp, minimum over
      receivers, never 0; rejections with nothing written
  U4  topography taper (C): column tops of the mask, floor at the top, cells
      above the top, columns without a free cell; rejections
  U5  total taper: exact float minimum; rejections leave the taper untouched
  U6  depth gain of C: 1 down to L, clipped power law below, constant from the
      clip depth on; rejections with nothing written
  U7  product of the taper with the gain: float32 of the double product
"""
from __future__ import annotations

import hashlib
import math
import random
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from tests.utilities import sh_precond_topo_01_reference as ref

CONTRACT_PATH = "docs/sh_precond_topo_01_contract.md"
CONTRACT_SHA256 = "671ed532f92984bd466831dde9bfc068c63a11647dba8d1fdef3fd7636acade4"
NXG, NYG = 12, 9                       # non-square, so a transposed index is caught
DECOMPOSITIONS = [(1, 1), (2, 1), (1, 3), (3, 3), (4, 3)]
OUT_SENTINEL = -12345.5
SIN2_RELATIVE_TOLERANCE = 1.0e-6       # inside the ramp only; floor and 1 are exact
BAD_ARGUMENTS = -1
RECEIVERS = [(2, 3), (4, 3), (6, 4), (7, 6), (9, 6), (11, 7)]   # a sloping line


@pytest.fixture(scope="module")
def harness(tmp_path_factory: pytest.TempPathFactory, repository_root: Path) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler, "mpicc is required for the SH-PRECOND-TOPO-01 unit harness"
    output = tmp_path_factory.mktemp("sh_precond_topo_01_unit") / "harness"
    command = [compiler, "-std=c99", "-O2", "-fcommon", "-I", str(repository_root / "include"),
               str(repository_root / "tests/utilities/sh_precond_topo_01_harness.c"),
               str(repository_root / "src/SH/visco_sh_exact_precond_topo.c"),
               "-o", str(output), "-lm"]
    run = subprocess.run(command, cwd=repository_root, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert run.returncode == 0, run.stdout
    return output


def _call(harness: Path, workdir: Path, *, op: int, nx: int, ny: int, pos_x: int = 0,
          pos_y: int = 0, nxg: int = NXG, receivers=(), fault: int = 0, dh: float = 1.0,
          parameter: float = 1.0, floor: float = 0.5, exponent: float = 0.0,
          clip: float = 0.0, fields=()) -> tuple[int, bool, list[list[list[float]]]]:
    workdir.mkdir(parents=True, exist_ok=True)
    payload = struct.pack("=8i", op, nx, ny, pos_x, pos_y, nxg, len(receivers), fault)
    payload += struct.pack("=5f", dh, parameter, floor, exponent, clip)
    for rx, ry in receivers:
        payload += struct.pack("=2i", rx, ry)
    for local in fields:
        assert len(local) == ny and all(len(row) == nx for row in local)
        payload += struct.pack(f"={nx * ny}f", *(v for row in local for v in row))
    case, result = workdir / "case.bin", workdir / "result.bin"
    case.write_bytes(payload)
    run = subprocess.run([str(harness), str(case), str(result)], text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    assert run.returncode == 0, run.stdout
    raw = result.read_bytes()
    status, halo, nfields = struct.unpack("=3i", raw[:12])
    count = nx * ny
    assert len(raw) == 12 + 4 * nfields * count
    values = struct.unpack(f"={nfields * count}f", raw[12:])
    out = [[list(values[k * count + j * nx:k * count + (j + 1) * nx]) for j in range(ny)]
           for k in range(nfields)]
    return status, bool(halo), out


def _cut(global_field, nx, ny, px, py):
    """Local [j][i] block of a global field indexed [J-1][I-1]."""
    return [row[px * nx:(px + 1) * nx] for row in global_field[py * ny:(py + 1) * ny]]


def _bits(values) -> list[int]:
    return [struct.unpack("=I", struct.pack("=f", v))[0] for row in values for v in row]


def _close(got, want, floor_values=()) -> None:
    for j, (grow, wrow) in enumerate(zip(got, want)):
        for i, (g, w) in enumerate(zip(grow, wrow)):
            if w == 1.0 or w in floor_values:
                assert g == w, (i, j, g, w)
            else:
                assert abs(g - w) <= SIN2_RELATIVE_TOLERANCE * w, (i, j, g, w)


# ----------------------------------------------------------------------------- U1

def test_u1_contract_identity(repository_root: Path) -> None:
    digest = hashlib.sha256((repository_root / CONTRACT_PATH).read_bytes()).hexdigest()
    assert digest == CONTRACT_SHA256


def test_u1_api_declared_and_records_read(repository_root: Path) -> None:
    header = re.sub(r"\s+", " ", (repository_root / "include/fd.h").read_text(encoding="utf-8"))
    for pattern in (r"int visco_sh_exact_build_receiver_sum_term\(",
                    r"int visco_sh_exact_build_receiver_taper\(",
                    r"int visco_sh_exact_build_topo_taper\(",
                    r"int visco_sh_exact_taper_minimum\(",
                    r"int visco_sh_exact_build_topo_gain\(",
                    r"int visco_sh_exact_apply_topo_gain\("):
        assert re.search(pattern, header), pattern
    assert "visco_sh_exact_precond_topo.c" in \
        (repository_root / "src/Makefile").read_text(encoding="utf-8")
    read_par = re.sub(r"\s+", " ", (repository_root / "src/read_par.c").read_text(encoding="utf-8"))
    for record, fmt, name in ((138, "i", "OPT_PRECOND_REC_TERM"),
                              (139, "i", "SWS_TAPER_GRAD_RECEIVERS"),
                              (140, "f", "RECTAPER_RADIUS"), (141, "f", "RECTAPER_FLOOR"),
                              (142, "i", "SWS_TAPER_GRAD_TOPO"),
                              (143, "f", "TOPOTAPER_LENGTH"), (144, "f", "TOPOTAPER_EXP"),
                              (145, "f", "TOPOTAPER_CLIP")):
        assert re.search(rf'case {record} : fscanf\(fp_in,"%s =%{fmt}",s,&{name}\);', read_par), \
            name
    globvar = (repository_root / "include/globvar.h").read_text(encoding="utf-8")
    assert "int OPT_PRECOND_REC_TERM = 0, SWS_TAPER_GRAD_RECEIVERS = 0, SWS_TAPER_GRAD_TOPO = 0;" \
        in globvar
    assert "float RECTAPER_RADIUS = 0.0f, RECTAPER_FLOOR = 0.0f, TOPOTAPER_LENGTH = 0.0f;" \
        in globvar
    assert "float TOPOTAPER_EXP = 0.0f, TOPOTAPER_CLIP = 0.0f;" in globvar


# ----------------------------------------------------------------------------- U2

@pytest.mark.parametrize("nprocx,nprocy", DECOMPOSITIONS)
@pytest.mark.parametrize("receivers", ["sloping", "outside_and_gap"])
def test_u2_receiver_sum_matches_the_reference(harness: Path, tmp_path: Path, receivers: str,
                                              nprocx: int, nprocy: int) -> None:
    recs = RECEIVERS if receivers == "sloping" else [(1, 1), (2, 1), (10, 2), (15, -1)]
    want = ref.global_field(NXG, NYG, lambda x, y: ref.receiver_sum(x, y, recs))
    nx, ny = NXG // nprocx, NYG // nprocy
    for py in range(nprocy):
        for px in range(nprocx):
            status, halo, (got,) = _call(harness, tmp_path / f"r{px}{py}", op=1, nx=nx, ny=ny,
                                         pos_x=px, pos_y=py, receivers=recs)
            assert status == 0 and halo
            assert _bits(got) == _bits(_cut(want, nx, ny, px, py)), (px, py)


def test_u2_receiver_sum_is_symmetric_above_and_below_a_receiver(harness: Path,
                                                                 tmp_path: Path) -> None:
    """Cells above the receivers count by distance, as below (contract section 3)."""
    status, _, (got,) = _call(harness, tmp_path, op=1, nx=NXG, ny=NYG, receivers=[(6, 5)])
    assert status == 0
    assert got[5 - 1 - 2][6 - 1] == got[5 - 1 + 2][6 - 1]
    assert got[4][5] == ref.f32(1.0)                         # the receiver cell itself
    assert got[4][5] == max(v for row in got for v in row)


@pytest.mark.parametrize("change", ["no_receiver", "null_term", "null_row", "null_recpos",
                                    "negative_pos"])
def test_u2_receiver_sum_rejections_write_nothing(harness: Path, tmp_path: Path,
                                                  change: str) -> None:
    kwargs = dict(op=1, nx=4, ny=3, pos_x=1, pos_y=1, receivers=RECEIVERS)
    kwargs.update({"no_receiver": dict(receivers=[]), "null_term": dict(fault=1),
                   "null_row": dict(fault=2), "null_recpos": dict(fault=3),
                   "negative_pos": dict(pos_y=-1)}[change])
    status, halo, (got,) = _call(harness, tmp_path, **kwargs)
    assert status == BAD_ARGUMENTS and halo
    assert all(v == OUT_SENTINEL for row in got for v in row)


# ----------------------------------------------------------------------------- U3

TAPER_CASES = {
    # name: (dh, radius, floor, receivers)
    "sloping_dh10": (10.0, 25.0, 0.2, RECEIVERS),
    "radius_equals_dh": (10.0, 10.0, 0.05, RECEIVERS),
    "dh_0p1_dense": (0.1, 0.45, 0.3, [(x, 4) for x in range(2, 12, 2)]),
    "outside_grid": (10.0, 40.0, 0.5, [(-2, 5), (14, 3)]),
}


@pytest.mark.parametrize("nprocx,nprocy", DECOMPOSITIONS)
@pytest.mark.parametrize("name", sorted(TAPER_CASES))
def test_u3_receiver_taper_matches_the_reference(harness: Path, tmp_path: Path, name: str,
                                                 nprocx: int, nprocy: int) -> None:
    dh, radius, floor, recs = TAPER_CASES[name]
    want = ref.global_field(NXG, NYG,
                            lambda x, y: ref.receiver_taper(x, y, recs, dh, radius, floor))
    flat = [v for row in want for v in row]
    assert min(flat) > 0.0                                   # B fixes no cell
    if name != "outside_grid":
        assert ref.f32(floor) in flat                        # floor at a receiver cell
    if name != "radius_equals_dh":
        assert any(ref.f32(floor) < v < 1.0 for v in flat)   # the ramp is exercised
    nx, ny = NXG // nprocx, NYG // nprocy
    for py in range(nprocy):
        for px in range(nprocx):
            status, halo, (got,) = _call(harness, tmp_path / f"r{px}{py}", op=2, nx=nx, ny=ny,
                                         pos_x=px, pos_y=py, receivers=recs, dh=dh,
                                         parameter=radius, floor=floor)
            assert status == 0 and halo
            _close(got, _cut(want, nx, ny, px, py), (ref.f32(floor),))


TAPER_REJECTIONS = {
    "radius_below_dh": dict(parameter=9.99),
    "inf_radius": dict(parameter=math.inf),
    "nan_radius": dict(parameter=math.nan),
    "zero_dh": dict(dh=0.0),
    "nan_dh": dict(dh=math.nan),
    "floor_zero": dict(floor=0.0),
    "floor_one": dict(floor=1.0),
    "floor_negative": dict(floor=-0.1),
    "floor_nan": dict(floor=math.nan),
    "no_receiver": dict(receivers=[]),
    "null_taper": dict(fault=1),
    "null_row": dict(fault=2),
    "null_recpos": dict(fault=3),
}


@pytest.mark.parametrize("name", sorted(TAPER_REJECTIONS))
def test_u3_receiver_taper_rejections_write_nothing(harness: Path, tmp_path: Path,
                                                    name: str) -> None:
    args = dict(dh=10.0, parameter=30.0, floor=0.2, receivers=RECEIVERS)
    args.update(TAPER_REJECTIONS[name])
    status, halo, (got,) = _call(harness, tmp_path, op=2, nx=6, ny=3, pos_x=1, pos_y=2, **args)
    assert status == BAD_ARGUMENTS and halo
    assert all(v == OUT_SENTINEL for row in got for v in row)


# ----------------------------------------------------------------------------- U4

def _topo_mask(seed: int) -> list[list[float]]:
    """[J-1][I-1]: CPML columns 1 and NXG fixed, a sloping fixed 'deck' on top,
    an extra fixed cell below the top in one column (does not move the top)."""
    rng = random.Random(seed)
    mask = [[1.0] * NXG for _ in range(NYG)]
    for x in range(NXG):
        deck = 0 if x in (0, NXG - 1) else min(NYG, rng.randint(0, 4) + x // 4)
        for y in range(NYG):
            if x in (0, NXG - 1) or y < deck:
                mask[y][x] = 0.0
    mask[min(NYG - 1, 6)][5] = 0.0
    return mask


@pytest.mark.parametrize("nprocx", [1, 2, 3, 4])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_u4_topo_taper_matches_the_reference(harness: Path, tmp_path: Path, seed: int,
                                             nprocx: int) -> None:
    mask = _topo_mask(seed)
    dh, length, floor = 10.0, 35.0, 0.1
    want = ref.topo_taper(mask, dh, length, floor)
    tops = ref.column_tops(mask)
    assert tops[0] is None and tops[-1] is None              # columns without a free cell
    assert len({t for t in tops if t is not None}) > 1       # the top varies
    nx = NXG // nprocx
    for px in range(nprocx):
        local_mask = _cut(mask, nx, NYG, px, 0)
        status, halo, (got, mask_after) = _call(harness, tmp_path / f"r{px}", op=3, nx=nx,
                                                ny=NYG, pos_x=px, dh=dh, parameter=length,
                                                floor=floor, fields=[local_mask])
        assert status == 0 and halo
        assert _bits(mask_after) == _bits(local_mask)         # C fixes no cell
        _close(got, _cut(want, nx, NYG, px, 0), (ref.f32(floor),))
    for x, top in enumerate(tops):
        if top is not None:
            assert want[top - 1][x] == ref.f32(floor)
            assert all(want[y][x] == ref.f32(floor) for y in range(top - 1))


def test_u4_topo_taper_without_mask_file_starts_at_the_first_free_row(harness: Path,
                                                                      tmp_path: Path) -> None:
    mask = [[1.0] * NXG for _ in range(NYG)]
    status, _, (got, _) = _call(harness, tmp_path, op=3, nx=NXG, ny=NYG, dh=1.0, parameter=4.0,
                                floor=0.25, fields=[mask])
    assert status == 0
    column = [got[y][3] for y in range(NYG)]
    assert column[0] == ref.f32(0.25) and column[4:] == [1.0] * (NYG - 4)
    assert column[0] < column[1] < column[2] < column[3] < 1.0


TOPO_REJECTIONS = {
    "length_below_dh": dict(parameter=9.99),
    "inf_length": dict(parameter=math.inf),
    "floor_zero": dict(floor=0.0),
    "floor_one": dict(floor=1.0),
    "negative_dh": dict(dh=-10.0),
    "nxg_small": dict(nxg=5),
    "null_taper": dict(fault=1),
    "null_row": dict(fault=2),
    "null_mask": dict(fault=3),
}


@pytest.mark.parametrize("name", sorted(TOPO_REJECTIONS))
def test_u4_topo_taper_rejections_write_nothing(harness: Path, tmp_path: Path,
                                                name: str) -> None:
    args = dict(dh=10.0, parameter=30.0, floor=0.2)
    args.update(TOPO_REJECTIONS[name])
    mask = _cut(_topo_mask(1), 6, NYG, 0, 0)
    status, halo, (got, _) = _call(harness, tmp_path, op=3, nx=6, ny=NYG, fields=[mask], **args)
    assert status == BAD_ARGUMENTS and halo
    assert all(v == OUT_SENTINEL for row in got for v in row)


# ----------------------------------------------------------------------------- U5

@pytest.mark.parametrize("seed", [1, 2])
def test_u5_total_taper_is_the_float_minimum(harness: Path, tmp_path: Path, seed: int) -> None:
    rng = random.Random(seed)
    nx, ny = 7, 5
    a = [[ref.f32(rng.choice([0.0, 1.0, rng.random(), 1.0e-7])) for _ in range(nx)]
         for _ in range(ny)]
    b = [[ref.f32(rng.choice([1.0, rng.random(), 0.25])) for _ in range(nx)] for _ in range(ny)]
    want = ref.total_taper(a, b)
    assert want != a and want != b
    status, halo, (got,) = _call(harness, tmp_path, op=4, nx=nx, ny=ny, fields=[a, b])
    assert status == 0 and halo
    assert _bits(got) == _bits(want)


@pytest.mark.parametrize("fault", [1, 2, 3])
def test_u5_minimum_rejections_leave_the_taper_untouched(harness: Path, tmp_path: Path,
                                                         fault: int) -> None:
    nx, ny = 7, 5
    a = [[0.5] * nx for _ in range(ny)]
    b = [[0.25] * nx for _ in range(ny)]
    status, halo, (got,) = _call(harness, tmp_path, op=4, nx=nx, ny=ny, fault=fault,
                                 fields=[a, b])
    assert status == BAD_ARGUMENTS and halo
    assert _bits(got) == _bits(a)


# ----------------------------------------------------------------------------- U6

GAIN_CASES = {
    # name: (dh, length, exponent, clip)
    "square_clip": (10.0, 20.0, 2.0, 50.0),
    "linear_no_clip_inside": (10.0, 15.0, 1.0, 500.0),
    "clip_equals_length": (10.0, 20.0, 3.0, 20.0),
    "fractional": (1.0, 2.0, 0.5, 6.5),
}


@pytest.mark.parametrize("nprocx", [1, 2, 3, 4])
@pytest.mark.parametrize("name", sorted(GAIN_CASES))
def test_u6_topo_gain_matches_the_reference(harness: Path, tmp_path: Path, name: str,
                                            nprocx: int) -> None:
    dh, length, exponent, clip = GAIN_CASES[name]
    mask = _topo_mask(2)
    want = ref.topo_gain(mask, dh, length, exponent, clip)
    flat = [v for row in want for v in row]
    assert min(flat) == 1.0                                  # G never damps
    if name != "clip_equals_length":
        assert max(flat) > 1.0
    nx = NXG // nprocx
    for px in range(nprocx):
        local_mask = _cut(mask, nx, NYG, px, 0)
        status, halo, (got, mask_after) = _call(harness, tmp_path / f"r{px}", op=5, nx=nx,
                                                ny=NYG, pos_x=px, dh=dh, parameter=length,
                                                exponent=exponent, clip=clip,
                                                fields=[local_mask])
        assert status == 0 and halo
        assert _bits(mask_after) == _bits(local_mask)
        _close(got, _cut(want, nx, NYG, px, 0))


def test_u6_gain_is_continuous_at_l_and_constant_below_the_clip(harness: Path,
                                                                tmp_path: Path) -> None:
    mask = [[1.0] * NXG for _ in range(NYG)]
    status, _, (got, _) = _call(harness, tmp_path, op=5, nx=NXG, ny=NYG, dh=1.0, parameter=2.0,
                                exponent=2.0, clip=5.0, fields=[mask])
    assert status == 0
    column = [got[y][4] for y in range(NYG)]                 # z = 0, 1, ..., 8
    assert column[:3] == [1.0, 1.0, 1.0]                     # z <= L
    assert column[3] == ref.f32(2.25) and column[4] == ref.f32(4.0)
    assert column[5:] == [ref.f32(6.25)] * (NYG - 5)         # clipped at z = 5


GAIN_REJECTIONS = {
    "exponent_zero": dict(exponent=0.0),
    "exponent_negative": dict(exponent=-1.0),
    "exponent_nan": dict(exponent=math.nan),
    "clip_below_length": dict(clip=29.0),
    "clip_inf": dict(clip=math.inf),
    "length_below_dh": dict(parameter=9.0, clip=50.0),
    "null_gain": dict(fault=1),
    "null_row": dict(fault=2),
    "null_mask": dict(fault=3),
}


@pytest.mark.parametrize("name", sorted(GAIN_REJECTIONS))
def test_u6_topo_gain_rejections_write_nothing(harness: Path, tmp_path: Path,
                                               name: str) -> None:
    args = dict(dh=10.0, parameter=30.0, exponent=2.0, clip=60.0)
    args.update(GAIN_REJECTIONS[name])
    mask = _cut(_topo_mask(1), 6, NYG, 0, 0)
    status, halo, (got, _) = _call(harness, tmp_path, op=5, nx=6, ny=NYG, fields=[mask], **args)
    assert status == BAD_ARGUMENTS and halo
    assert all(v == OUT_SENTINEL for row in got for v in row)


# ----------------------------------------------------------------------------- U7

@pytest.mark.parametrize("seed", [1, 2])
def test_u7_gain_product_is_the_float32_double_product(harness: Path, tmp_path: Path,
                                                       seed: int) -> None:
    rng = random.Random(seed)
    nx, ny = 7, 5
    taper = [[ref.f32(rng.choice([0.0, 1.0, rng.random(), 0.2])) for _ in range(nx)]
             for _ in range(ny)]
    gain = [[ref.f32(rng.choice([1.0, 1.0 + 30.0 * rng.random()])) for _ in range(nx)]
            for _ in range(ny)]
    want = [[ref.gain_product(taper[j][i], gain[j][i]) for i in range(nx)] for j in range(ny)]
    assert want != taper
    status, halo, (got,) = _call(harness, tmp_path, op=6, nx=nx, ny=ny, fields=[taper, gain])
    assert status == 0 and halo
    assert _bits(got) == _bits(want)


@pytest.mark.parametrize("fault", [1, 2, 3])
def test_u7_gain_product_rejections_leave_the_taper_untouched(harness: Path, tmp_path: Path,
                                                              fault: int) -> None:
    nx, ny = 7, 5
    taper = [[0.5] * nx for _ in range(ny)]
    gain = [[3.0] * nx for _ in range(ny)]
    status, halo, (got,) = _call(harness, tmp_path, op=6, nx=nx, ny=ny, fault=fault,
                                 fields=[taper, gain])
    assert status == BAD_ARGUMENTS and halo
    assert _bits(got) == _bits(taper)
