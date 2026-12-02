"""Optional input records 116..170 for PSV-P-3 test decks.

read_par.c reads optional records by line number (non-comment lines) and
skips unknown numbers, so a deck that sets record 170 (FREE_SURF_EXACT)
needs every line from 116 on.  Known records get the program defaults,
records of other packages get placeholder lines.
"""

from __future__ import annotations

KNOWN = {
    116: ("Q_PARAMETERIZATION_MODE", 0), 117: ("Q_APPROX_FMIN", 1.0),
    118: ("Q_APPROX_FMAX", 10.0), 119: ("Q_APPROX_DF", 0.25),
    120: ("MIGRATION_SOURCE_PREFIX", "unused_a"), 121: ("MIGRATION_DATA_PREFIX", "unused_b"),
    122: ("MIGRATION_IMAGE_PREFIX", "unused_c"), 123: ("OPT_STEP_SCALING", 0),
    124: ("OPT_WEIGHT_PRIMARY", 1.0), 125: ("OPT_WEIGHT_RHO", 1.0),
    126: ("OPT_WEIGHT_Q", 1.0), 127: ("OPT_DIAG_OUT", 0), 128: ("OPT_PRECOND", 0),
    129: ("OPT_PRECOND_EPS", 0.005), 130: ("OPT_ALPHA_ADAPT", 0),
    131: ("OPT_ALPHA_ADAPT_FACTOR", 2.0), 132: ("OPT_LBFGS", 0), 133: ("OPT_LBFGS_M", 5),
    134: ("STF_LENGTH", -1.0), 135: ("SH_EXACT_SEGMENTS", 0), 136: ("OPT_BOUNDS", 0),
    137: ("OPT_LS_FAIL_NEXT_STAGE", 0),
    150: ("RTM_ILLUM", 0), 151: ("RTM_ILLUM_EPS", 0.0), 152: ("RTM_IMAGE_IMPEDANCE", 0),
    153: ("RTM_IMAGE_LAPLACE", 0),
    170: ("FREE_SURF_EXACT", 0),
}
LAST = 170


def records_text(start: int = 116, **overrides) -> str:
    """Lines ``start``..170; ``overrides`` by record name."""
    names = {name for name, _ in KNOWN.values()}
    unknown = set(overrides) - names
    if unknown:
        raise KeyError(sorted(unknown))
    lines = []
    for number in range(start, LAST + 1):
        if number in KNOWN:
            name, value = KNOWN[number]
            lines.append(f"# record {number}\n{name} ={overrides.get(name, value)}\n")
        else:
            lines.append(f"# record {number} (other package, placeholder)\nRESERVED_{number} =0\n")
    return "".join(lines)
