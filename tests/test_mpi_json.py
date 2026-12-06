import pytest

from tests.utilities.mpi_json import read_json_records


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ('{"rank": 0}\n', [{"rank": 0}]),
        (' **Message from matcopy_SH (written by PE 3):{"rank": 1}', [{"rank": 1}]),
        ('{"rank": 2} log between records {"rank": 3}', [{"rank": 2}, {"rank": 3}]),
        ("rank 3 { diagnostic without JSON", []),
        ("", []),
    ],
    ids=("line_start", "rank_prefix", "two_records", "stray_brace", "empty"),
)
def test_read_json_records(output, expected):
    assert read_json_records(output) == expected


def test_read_json_records_rejects_an_interrupted_record():
    with pytest.raises(ValueError, match="Malformed JSON record on output line 2"):
        read_json_records('{"ok": true}\n{"rank": MPI log text {"nested": 2}}')
