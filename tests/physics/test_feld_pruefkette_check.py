"""FELD-PRUEFKETTE-01: the whole chain on the synthetic example, check run with ``denise`` included
(docs/feld_pruefkette_01_contract.md, sections 6 and 7: P1, P2, F10)."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from tests.utilities import feld_pruefkette_case as case
from tools.denise_tomo import eikonal
from tools.denise_tomo.cli import main

pytestmark = pytest.mark.integration
REVERSED = 24                                    # receiver 125 of the first check shot, 50 m from it


def test_whole_chain_with_check_run(tmp_path, denise_binary, mpiexec, monkeypatch):
    if shutil.which(os.environ.get("CC") or "gcc"):
        monkeypatch.setenv("DENISE_TOMO_KERNEL", str(tmp_path / "_eikonal.so"))
        monkeypatch.setattr(eikonal, "_LIB", None)
        eikonal.build_kernel()
    root = tmp_path
    case.write_grid_files(root)
    case.write_exchange(root / "exchange", case.picks())
    cfg = case.configs(root)
    for command, name in (("export", "export"), ("build", "tomo"), ("invert", "tomo")):
        assert main([command, str(cfg[name])]) == 0
    for suffix in ("rho", "qs"):
        shutil.copyfile(root / f"model/build.{suffix}", root / f"model/tomo.{suffix}")

    def forward(name, model):
        deck = case.write_check_deck(root, name, model)
        r = subprocess.run([mpiexec, "--oversubscribe", "-n", "1", str(denise_binary), deck, "wf.inp"], cwd=root, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        assert r.returncode == 0, r.stdout[-3000:]

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda a: forward(*a), (("true", "model/true"), ("start", "model/tomo"))))

    # P2: the true model on both sides
    check = json.loads(cfg["check"].read_text(encoding="utf-8"))
    same = json.loads(json.dumps(check))
    same["output_dir"], same["check"]["synthetic"] = "check_same", same["check"]["observed"]
    assert main(["check", str(case.write_json(root / "check_same.json", same))]) == 0
    with open(root / "check_same/check_traces.csv", newline="", encoding="ascii") as stream:
        traces = list(csv.DictReader(stream))
    assert len(traces) == 100
    assert all(float(t["M1_ms"]) == 0.0 and float(t["M2_deg"]) == 0.0 for t in traces)

    # P1: one observed trace with reversed sign
    path = root / "su/true_y.su.shot1"
    blob = bytearray(path.read_bytes())
    size = len(blob) // case.NSTATION
    data = np.frombuffer(blob, "<f4", count=(size - 240) // 4, offset=REVERSED * size + 240)
    data *= -1.0
    path.write_bytes(blob)
    assert main(["check", str(cfg["check"])]) == 0
    report = json.loads(cfg["report"].read_text(encoding="utf-8"))
    report["check"] = {"output_dir": "check", "sources": "source/src_check.dat", **{k: check["check"][k] for k in ("observed", "synthetic")}}
    assert main(["report", str(case.write_json(root / "report.json", report))]) == 0
    result = json.loads((root / "report/pruefbericht.json").read_text(encoding="utf-8"))
    flagged = [(t["ffid"], t["src"], t["rec"], t["file"], t["trace"]) for t in result["check"]["reversed"]]
    print((root / "report/pruefbericht.md").read_text(encoding="utf-8"))
    assert flagged == [(1002, 105, 125, "1002.sgy", 29)]
    assert result["start_model"]["control"]["independent"] is True
    # reported, not limited: both wave fields get weaker with the offset, and nothing arrives before the picks
    used = [c for c in result["check"]["classes"] if c["n"]]
    assert used[0]["observed_db"] == used[0]["synthetic_db"] == 0.0 and used[-1]["observed_db"] < -3.0 and used[-1]["synthetic_db"] < -3.0
    assert all(c["noise_percent"] < 5.0 for c in used)
