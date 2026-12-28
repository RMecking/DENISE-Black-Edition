"""Reading the source file (src/sources.c) and the signal file (src/rd_sour.c, src/wavelet.c), all paths.

A source that is announced in the first line but missing or empty must stop the
program; before, the source above it was used again without a message.  So must a
line with fewer than eight numbers; before, six or seven gave a run without a source
and traces of zeros.  So must a signal file with fewer values than time steps; before, the program read beyond them.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tests.cases import homogeneous_psv, homogeneous_sh
from tests.utilities.psv_topo_c1_case import run

pytestmark = pytest.mark.integration

CASES = {"psv": (homogeneous_psv, homogeneous_psv.HomogeneousPSVConfig(nx=60, ny=60, time_s=0.06, source_x_m=300.0,
                                                                     source_y_m=300.0, receivers_m=((350.0, 300.0),))),
         "sh": (homogeneous_sh, homogeneous_sh.HomogeneousSHConfig(nx=60, ny=60, time_s=0.06, source_x_m=300.0,
                                                                 source_y_m=300.0, receiver_x_m=(350.0,), receiver_y_m=300.0))}
ONE, TWO = "300 0 300 0 10 1 0 1", "250 0 300 0 10 2 0 1"
MISSING = "{} sources announced, but the line of source {} is missing or empty"
COLUMNS = "only {} of 8 numbers could be read in the line of source {}"
NUMBER = "the first line must be the number of sources, at least 1"
BROKEN = {"one_line_too_few": (f"3\n{ONE}\n{TWO}\n", MISSING.format(3, 3)),
          "no_source_at_all": ("2\n", MISSING.format(2, 1)),
          "empty_line_between": (f"2\n\n{ONE}\n{TWO}\n", MISSING.format(2, 1)),
          "blanks_only": (f"2\n{ONE}\n   \t\r\n{TWO}\n", MISSING.format(2, 2)),
          "zero_sources": (f"0\n{ONE}\n", NUMBER),
          "negative_number": (f"-1\n{ONE}\n", NUMBER),
          "no_number": (f"sources\n{ONE}\n", NUMBER),
          "empty_file": ("", NUMBER),
          "no_amplitude": (f"2\n{ONE}\n250 0 300 0 10\n", COLUMNS.format(5, 2)),
          "no_azimuth": (f"2\n250 0 300 0 10 2\n{ONE}\n", COLUMNS.format(6, 1)),
          "no_source_type": (f"2\n{ONE}\n250 0 300 0 10 2 0\n", COLUMNS.format(7, 2)),
          "decimal_comma": (f"2\n{ONE}\n250 0 300 0 10 2,0 0 1\n", COLUMNS.format(6, 2)),
          "fortran_exponent": (f"2\n{ONE}\n250 0 300 0 10 2.0D+00 0 1\n", COLUMNS.format(6, 2))}
VALID = {"more_lines_than_announced": f"2\n{ONE}\n{TWO}\n{ONE}\n", "empty_lines_at_the_end": f"2\n{ONE}\n{TWO}\n\n  \n",
         "no_newline_at_the_end": f"2\n{ONE}\n{TWO}", "windows_line_ends": f"2\r\n{ONE}\r\n{TWO}\r\n",
         "comment_after_the_number": f"2 sources\n{ONE} first\n{TWO} second\n"}


def _run(denise_binary: Path, mpiexec: str, root: Path, path: str, text: str, ranks: int = 1):
    module, config = CASES[path]
    module.generate_case(root, config=replace(config), nprocx=ranks)
    (root / "source.dat").write_bytes(text.encode("ascii"))
    return run(denise_binary, mpiexec, root, timeout=60, ranks=ranks)


def _traces(root: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (root / "su").iterdir() if "_v" in p.name}


@pytest.mark.parametrize("path, ranks, name", [("psv", 1, name) for name in BROKEN] + [
    ("sh", 1, "one_line_too_few"), ("sh", 1, "empty_line_between"), ("sh", 1, "no_source_type"), ("psv", 2, "one_line_too_few")])
def test_broken_source_file_stops_the_program(denise_binary: Path, mpiexec: str, tmp_path: Path, path: str, ranks: int,
                                              name: str) -> None:
    text, message = BROKEN[name]
    result = _run(denise_binary, mpiexec, tmp_path, path, text, ranks)
    assert result.returncode != 0 and message in result.stdout, result.stdout[-2000:]
    assert not _traces(tmp_path)


@pytest.mark.parametrize("path", CASES)
def test_valid_source_files_give_the_same_traces(denise_binary: Path, mpiexec: str, tmp_path: Path, path: str) -> None:
    result = _run(denise_binary, mpiexec, tmp_path / "plain", path, f"2\n{ONE}\n{TWO}\n")
    assert result.returncode == 0, result.stdout[-2000:]
    expected = _traces(tmp_path / "plain")
    shots = {name.rsplit("shot", 1)[1] for name in expected}
    assert shots == {"1", "2"} and len(set(expected.values())) == len(expected)
    for name, text in VALID.items():
        result = _run(denise_binary, mpiexec, tmp_path / name, path, text)
        assert result.returncode == 0, (name, result.stdout[-2000:])
        assert _traces(tmp_path / name) == expected, name


SHORT = "Signal file wavelet/source_shot_2.dat holds {} values, the run needs one for each of its NT = {} time steps"
TEXT = "after {} values there is something other than a number"


def _signal_run(denise_binary: Path, mpiexec: str, root: Path, path: str, second: bytes, ranks: int = 1):
    """Two shots with a signal file each (QUELLART 3); ``second`` is the file of the second shot."""
    module, config = CASES[path]
    module.generate_case(root, config=replace(config), nprocx=ranks)
    (root / "source.dat").write_text(f"2\n{ONE}\n{TWO}\n", encoding="ascii")
    deck = (root / "denise.inp").read_text(encoding="ascii")
    assert deck.count("QUELLART =1\n") == 1
    (root / "denise.inp").write_text(deck.replace("QUELLART =1\n", "QUELLART =3\n"), encoding="ascii")
    (root / "wavelet/source_shot_1.dat").write_bytes(_values(path, 0.5))
    (root / "wavelet/source_shot_2.dat").write_bytes(second)
    return run(denise_binary, mpiexec, root, timeout=60, ranks=ranks)


def _values(path: str, factor: float = 1.0, extra: int = 0) -> bytes:
    """One value per time step, the last one not zero."""
    count = CASES[path][1].samples_per_trace + extra
    return "".join(f"{factor * (1 + k % 7) * (-1) ** (k // 20):.9e}\n" for k in range(count)).encode("ascii")


@pytest.mark.parametrize("path, ranks, name", [("psv", 1, name) for name in ("one_short", "empty", "text", "fortran_exponent")] + [
    ("sh", 1, "one_short"), ("sh", 1, "text"), ("psv", 2, "one_short")])
def test_broken_signal_file_stops_the_program(denise_binary: Path, mpiexec: str, tmp_path: Path, path: str, ranks: int,
                                              name: str) -> None:
    steps = CASES[path][1].samples_per_trace
    second, message = {"one_short": (_values(path, extra=-1), SHORT.format(steps - 1, steps)),
                       "empty": (b"", SHORT.format(0, steps)),
                       "text": (b"# signal\n" + _values(path), TEXT.format(0)),
                       "fortran_exponent": (_values(path).replace(b"e", b"D"), TEXT.format(1))}[name]
    result = _signal_run(denise_binary, mpiexec, tmp_path, path, second, ranks)
    assert result.returncode != 0 and message in result.stdout, result.stdout[-2000:]
    assert {name.rsplit("shot", 1)[1] for name in _traces(tmp_path)} <= {"1"}


@pytest.mark.parametrize("path", CASES)
def test_valid_signal_files_give_the_same_traces(denise_binary: Path, mpiexec: str, tmp_path: Path, path: str) -> None:
    result = _signal_run(denise_binary, mpiexec, tmp_path / "plain", path, _values(path))
    assert result.returncode == 0, result.stdout[-2000:]
    expected = _traces(tmp_path / "plain")
    assert {name.rsplit("shot", 1)[1] for name in expected} == {"1", "2"} and len(set(expected.values())) == len(expected)
    for name, second in {"no_newline_at_the_end": _values(path).rstrip(b"\n"), "more_values": _values(path, extra=3),
                         "windows_line_ends": _values(path).replace(b"\n", b"\r\n")}.items():
        result = _signal_run(denise_binary, mpiexec, tmp_path / name, path, second)
        assert result.returncode == 0, (name, result.stdout[-2000:])
        assert _traces(tmp_path / name) == expected, name
