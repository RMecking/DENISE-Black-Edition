"""Input deck, soil mask and models for the SH-TOPO-FS-01 tests
(docs/sh_topo_fs_01_contract.md).

read_par.c reads records by position (non-comment lines).  ``write_deck``
writes records 1..145 (the exact visco-SH set), the optional records 146..199
with their defaults and records 200 (SH_TOPO_FS) and 201 (SH_TOPO_FS_FILE).
Arrays are x-major (``a[i, j]``, i = x index), the layout of the model files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.utilities.psv_p3_records import records_text

RECORDS = (
    ('MODE', '0'),
    ('PHYSICS', '5'),
    ('NPROCX', '1'),
    ('NPROCY', '1'),
    ('FD_ORDER', '4'),
    ('MAX_RELATIVE_ERROR', '0'),
    ('NX', '100'),
    ('NY', '100'),
    ('DH', '1.0'),
    ('TIME', '0.3'),
    ('DT', '0.0005'),
    ('QUELLART', '1'),
    ('SIGNAL_FILE', 'source/unused'),
    ('TS', '0.02'),
    ('SRCREC', '1'),
    ('SOURCE_FILE', 'source/src.dat'),
    ('RUN_MULTIPLE_SHOTS', '1'),
    ('FC_SPIKE_1', '0.0'),
    ('FC_SPIKE_2', '50.0'),
    ('ORDER_SPIKE', '5'),
    ('WRITE_STF', '0'),
    ('READMOD', '1'),
    ('MFILE', 'model/m'),
    ('WRITEMOD', '0'),
    ('L', '2'),
    ('FL', '5.0 30.0'),
    ('TAU', '1.0'),
    ('FREE_SURF', '0'),
    ('FW', '10'),
    ('DAMPING', '2000.0'),
    ('FPML', '15.0'),
    ('NPOWER', '2.0'),
    ('K_MAX_PML', '1.0'),
    ('BOUNDARY', '0'),
    ('SNAP', '0'),
    ('SNAP_SHOT', '1'),
    ('TSNAP1', '0.0'),
    ('TSNAP2', '0.0'),
    ('TSNAPINC', '0.0'),
    ('IDX', '1'),
    ('IDY', '1'),
    ('SNAP_FORMAT', '3'),
    ('SNAP_FILE', 'snap/unused'),
    ('SEISMO', '1'),
    ('READREC', '1'),
    ('REC_FILE', 'receiver/rec'),
    ('REFREC', '0.0, 0.0'),
    ('N_STREAMER', '0'),
    ('REC_INCR_X', '80'),
    ('REC_INCR_Y', '0'),
    ('NDT', '1'),
    ('SEIS_FORMAT', '1'),
    ('SEIS_FILE_VX', 'su/unused_x.su'),
    ('SEIS_FILE_VY', 'su/run_y.su'),
    ('SEIS_FILE_CURL', 'su/unused_curl.su'),
    ('SEIS_FILE_DIV', 'su/unused_div.su'),
    ('SEIS_FILE_P', 'su/unused_p.su'),
    ('LOG_FILE', 'log/run'),
    ('LOG', '1'),
    ('ITERMAX', '0'),
    ('JACOBIAN', 'jacobian/unused'),
    ('DATA_DIR', 'su/observed'),
    ('TAPER', '0'),
    ('TAPERLENGTH', '1'),
    ('GRADT', '1, 1, 1, 1'),
    ('INVMAT1', '1'),
    ('GRAD_FORM', '2'),
    ('QUELLTYPB', '2'),
    ('TESTSHOTS', '1, 44, 1'),
    ('SWS_TAPER_GRAD_VERT', '0'),
    ('SWS_TAPER_GRAD_HOR', '0'),
    ('EXP_TAPER_GRAD_HOR', '1.0'),
    ('SWS_TAPER_GRAD_SOURCES', '0'),
    ('SWS_TAPER_CIRCULAR_PER_SHOT', '0'),
    ('SRTSHAPE', '3'),
    ('SRTRADIUS', '5.0'),
    ('FILTSIZE', '2'),
    ('SWS_TAPER_FILE', '0'),
    ('TFILE', 'taper/unused'),
    ('INV_MOD_OUT', '1'),
    ('INV_MODELFILE', 'model/inv'),
    ('VPUPPERLIM', '5000.0'),
    ('VPLOWERLIM', '0.0'),
    ('VSUPPERLIM', '5000.0'),
    ('VSLOWERLIM', '10.0'),
    ('RHOUPPERLIM', '2500.0'),
    ('RHOLOWERLIM', '1000.0'),
    ('QSUPPERLIM', '20000.0'),
    ('QSLOWERLIM', '8.0'),
    ('GRAD_METHOD', '0'),
    ('PCG_BETA', '1'),
    ('NLBFGS', '1'),
    ('MODEL_FILTER', '0'),
    ('FILT_SIZE', '1'),
    ('DTINV', '1'),
    ('EPS_SCALE', '6.964023e-03'),
    ('STEPMAX', '6'),
    ('SCALEFAC', '2.0'),
    ('TRKILL', '0'),
    ('TRKILL_FILE', 'tracekill/unused'),
    ('PICKS_FILE', 'picks/shot'),
    ('MISFIT_LOG_FILE', 'log/misfit'),
    ('MIN_ITER', '2'),
    ('GRAD_FILTER', '0'),
    ('FILT_SIZE_GRAD', '1'),
    ('TIMELAPSE', '0'),
    ('DATA_DIR_T0', 'su/unused_t0'),
    ('RTMOD', '0'),
    ('GRAVITY', '0'),
    ('NGRAVB', '500'),
    ('NZGRAV', '200000'),
    ('GRAV_TYPE', '1'),
    ('BACK_DENSITY', '2'),
    ('DFILE', 'gravity/unused.rho'),
    ('RTM_SHOT', '0'),
    ('Q_PARAMETERIZATION_MODE', '1'),
    ('Q_APPROX_FMIN', '5.0'),
    ('Q_APPROX_FMAX', '120.0'),
    ('Q_APPROX_DF', '1.0'),
    ('MIGRATION_SOURCE_PREFIX', 'mig/unused_source'),
    ('MIGRATION_DATA_PREFIX', 'mig/unused_data'),
    ('MIGRATION_IMAGE_PREFIX', 'mig/unused_image'),
    ('OPT_STEP_SCALING', '1'),
    ('OPT_WEIGHT_PRIMARY', '1.0'),
    ('OPT_WEIGHT_RHO', '0.0'),
    ('OPT_WEIGHT_Q', '0.0'),
    ('OPT_DIAG_OUT', '1'),
    ('OPT_PRECOND', '0'),
    ('OPT_PRECOND_EPS', '0.005'),
    ('OPT_ALPHA_ADAPT', '0'),
    ('OPT_ALPHA_ADAPT_FACTOR', '2.0'),
    ('OPT_LBFGS', '0'),
    ('OPT_LBFGS_M', '5'),
    ('STF_LENGTH', '-1.0'),
    ('SH_EXACT_SEGMENTS', '0'),
    ('OPT_BOUNDS', '0'),
    ('OPT_LS_FAIL_NEXT_STAGE', '0'),
    ('OPT_PRECOND_REC_TERM', '0'),
    ('SWS_TAPER_GRAD_RECEIVERS', '0'),
    ('RECTAPER_RADIUS', '1.0'),
    ('RECTAPER_FLOOR', '0.1'),
    ('SWS_TAPER_GRAD_TOPO', '0'),
    ('TOPOTAPER_LENGTH', '1.5'),
    ('TOPOTAPER_EXP', '0'),
    ('TOPOTAPER_CLIP', '0'),
)
NAMES = tuple(name for name, _ in RECORDS)
assert len(RECORDS) == 145

WORKFLOW_HEADER = (
    "PRO TIME_FILT FC_low FC_high ORDER TIME_WIN GAMMA TWIN- TWIN+ INV_VP_ITER "
    "INV_VS_ITER INV_RHO_ITER INV_QS_ITER SPATFILTER WD_DAMP WD_DAMP1 EPRECOND "
    "LNORM ROWI STF_INV OFFSETC_STF EPS_STF NORMALIZE OFFSET_MUTE OFFSETC "
    "SCALERHO SCALEQS ENV GAMMA_GRAV N_ORDER")


def write_deck(path: Path, *, topo: int | None = 0, topo_file: str = "mask/soil.bin",
               **values) -> None:
    """Records 1..145 with ``values`` (by name), 146..199 defaults, then
    200/201 unless ``topo`` is None (deck without the new records)."""
    unknown = set(values) - set(NAMES)
    if unknown:
        raise KeyError(sorted(unknown))
    # read_par.c starts a record only after a newline: the first line is a header
    lines = ["# SH-TOPO-FS-01 test deck (tests/utilities/sh_topo_fs_case.py)\n"]
    lines += [f"({name}) = {values.get(name, default)}\n" for name, default in RECORDS]
    if topo is not None:
        lines.append(records_text(146))
        lines.extend(f"# record {n} (other package, default 0)\nRESERVED_{n} =0\n"
                     for n in range(175, 200))
        lines.append(f"# record 200\nSH_TOPO_FS ={topo}\n# record 201\nSH_TOPO_FS_FILE ={topo_file}\n")
    path.write_text("".join(lines), encoding="ascii", newline="\n")


def write_workflow(path: Path, rows) -> None:
    path.write_text(WORKFLOW_HEADER + "\n" + "\n".join(rows) + "\n", encoding="ascii")


def workflow_row(fc_high: float = 15.0, lnorm: int = 2, inv_rho: int = 0, inv_qs: int = 0) -> str:
    """One stage: low-pass ``fc_high``, Vs/rho/Qs inverted from iteration 0
    (99 switches a class off), no window, no source estimation."""
    values = [0.01, 1, 0, fc_high, 4, 0, 1, 0, 0, 0, 0, inv_rho, inv_qs, 0, 0.5, 0.5, 0,
              lnorm, 0, 0, 0, 0.1, 0, 0, 10, 1, 1, 0, 0, 0]
    return " ".join(str(v) for v in values)


def top_rows(nx: int, shape: str, fw: int, h: int, ny: int) -> np.ndarray:
    """First soil row t(i) (1-based) of a synthetic surface, clipped to the
    contract range and flat over the outer columns."""
    i = np.arange(1, nx + 1, dtype=float)
    c = 0.5 * (nx + 1)
    if shape == "flat":
        t = np.full(nx, fw + h + 6.0)
    elif shape in ("s45", "s30"):
        slope = 1.0 if shape == "s45" else np.tan(np.radians(30.0))
        t = np.clip(0.5 * ny + (i - c) * slope, fw + h + 6, ny - fw - h - 6)
    elif shape == "hillstep":
        # hill with 45/30 degree flanks, a vertical step of 6 rows, a ridge
        # of exactly h soil nodes and a notch of exactly 2h - 1 air nodes
        t = 0.55 * ny - 0.25 * ny * np.exp(-((i - c) / (0.12 * nx)) ** 2)
        t = np.where(i > c + 0.22 * nx, t + 6.0, t)
        t = np.rint(t)
        r = int(c - 0.32 * nx)
        t[r:r + h] -= 5                       # ridge: h columns, 5 rows high
        n = int(c + 0.33 * nx)
        t[n:n + 2 * h - 1] += 5               # notch: 2h - 1 columns, 5 rows deep
    else:
        raise ValueError(shape)
    t = np.clip(np.rint(t), fw + h + 1, ny - fw - h)
    t[:h + 1] = t[h + 1]
    t[-h - 1:] = t[-h - 2]
    return t.astype(int)


def soil_mask(top: np.ndarray, ny: int) -> np.ndarray:
    j = np.arange(1, ny + 1)[None, :]
    return (j >= top[:, None]).astype("<f4")


def write_model(prefix: Path, vs: np.ndarray, rho: np.ndarray, qs: np.ndarray) -> None:
    for suffix, a in (("vs", vs), ("rho", rho), ("qs", qs)):
        np.asarray(a, dtype="<f4").tofile(Path(f"{prefix}.{suffix}"))


def read_field(path: Path, nx: int, ny: int) -> np.ndarray:
    a = np.fromfile(path, dtype="<f4")
    assert a.size == nx * ny, path
    return a.reshape(nx, ny)


def su_data(path: Path) -> np.ndarray:
    """Trace samples of an SU file (headers dropped), float32 [trace, sample]."""
    raw = Path(path).read_bytes()
    ns = int.from_bytes(raw[114:116], "little")
    n = len(raw) // (240 + 4 * ns)
    return np.frombuffer(raw, np.uint8).reshape(n, 240 + 4 * ns)[:, 240:].copy().view("<f4").reshape(n, ns)
