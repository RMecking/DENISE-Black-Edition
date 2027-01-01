"""Command line: ``python -m tools.denise_tomo {mask,build,select,invert,check,kernel,report,export} [config.json]``."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from tools.denise_case.model_io import read_grid

from . import eikonal
from .core import _path, build, invert, load_config, select, write_invert_outputs
from .mask import check_mask, mask_from_threshold, write_mask


def _mask(cfg, base):
    m = cfg["mask_build"]
    g = cfg["grid"]
    nx, ny, dh = int(g["nx"]), int(g["ny"]), float(g["dh"])
    v = read_grid(_path(base, m["velocity"]), nx, ny)
    soil = mask_from_threshold(v, float(m["threshold"]))
    errors = check_mask(soil, dh=dh, fw=cfg.get("fw"), fdorder=cfg.get("fdorder"))
    ident = write_mask(_path(base, m["out"]), soil, overwrite=bool(cfg.get("overwrite", False)))
    return {"command": "mask", "written": {"path": m["out"], "sha256": ident.sha256},
            "soil_nodes": int(soil.sum()), "violations": errors}


def _field_check(args, log) -> int:
    """``report`` and ``export`` (docs/feld_pruefkette_01_contract.md): a violation is a message, not a traceback."""
    from .exchange import export
    from .report import report
    try:
        cfg, base = load_config(args.config)
        result = report(cfg, base, progress=log) if args.command == "report" else export(cfg, base)
    except KeyError as error:
        log(f"FEHLER: Angabe {error} fehlt in der Aufrufdatei")
        return 2
    except (ValueError, OSError) as error:
        log(f"FEHLER: {error}")
        return 2
    print(json.dumps(result, indent=1, ensure_ascii=True))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.denise_tomo",
                                     description="Start model from first arrivals (S6-STARTMODELL-01).")
    parser.add_argument("command", choices=("mask", "build", "select", "invert", "check", "kernel", "report", "export"))
    parser.add_argument("config", nargs="?")
    args = parser.parse_args(argv)
    if args.command == "kernel":
        print(eikonal.build_kernel())
        return 0
    if not args.config:
        parser.error("a config file is required")
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731
    if args.command in ("report", "export"):
        return _field_check(args, log)
    cfg, base = load_config(args.config)
    if args.command == "mask":
        result = _mask(cfg, base)
    elif args.command == "build":
        result = build(cfg, base)
    elif args.command == "select":
        result = select(cfg, base, progress=log)
    elif args.command == "invert":
        result = write_invert_outputs(invert(cfg, base, progress=log), cfg, base)
    else:
        from .check import check
        result = check(cfg, base, progress=log)
    print(json.dumps(result, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))
    if args.command == "mask" and result["violations"]:
        return 2
    return 0
