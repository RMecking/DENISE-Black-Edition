"""Decode intact JSON object records in interleaved MPI output."""

import json


def read_json_records(output: str) -> list[dict]:
    """Collect all records in order, even after text on the same line."""
    decoder = json.JSONDecoder()
    records = []
    for line_number, line in enumerate(output.splitlines(), start=1):
        offset = 0
        while (start := line.find("{", offset)) != -1:
            try:
                record, offset = decoder.raw_decode(line, start)
            except json.JSONDecodeError as error:
                # A quoted member starts a record. Report an interrupted record
                # rather than returning an intact nested object from its tail.
                if line[start + 1:].lstrip().startswith('"'):
                    raise ValueError(f"Malformed JSON record on output line {line_number}: {line}") from error
                offset = start + 1
            else:
                records.append(record)
    return records
