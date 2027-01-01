"""Every setting of a run: key in the call file, unit, default of the core, explanation (contract section 4)."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path

from tools.denise_tomo import eikonal
from tools.denise_tomo.core import DEFAULT_CLASSES, MAX_GAIN_PATIENCE, MAX_STEP_HALVINGS, ONSET_RULES

SOLVERS = {"eikonal": "from the wave front (eikonal equation)", "graph": "along shortest paths in the grid (graph)"}
STOP_RULES = ("A run stops by itself when the residual falls by less than 5 %, when it is below the mean pick uncertainty, when the "
              "model changes by less than 1 %, when the residual grows, or after the maximum number of iterations.")


@dataclass(frozen=True)
class Setting:
    key: str                   # path in the call file
    label: str
    default: object            # of the core; None = not set
    help: str
    group: str                 # "picks" or "inversion"
    kind: str = "number"       # number, integer, choice, pair, numbers
    unit: str = ""
    factor: float = 1.0        # shown value = factor * value in the call file
    low: float | None = None
    high: float | None = None
    above: bool = False        # the lower limit itself is not allowed
    optional: bool = False     # may be empty
    mode: str | None = None    # acts only in this mode
    choices: tuple = ()        # (value, text)


MODES = (("absolute", "absolute (picks against travel times)"), ("relative", "relative (picks against computed traces)"))
RULES = tuple(zip(ONSET_RULES, ("envelope", "first break")))
OPEN = 1e9                     # the core's "no upper limit"

SETTINGS = (
    Setting("inversion.min_offset_m", "Offset from", 0.55, "Nearer picks are not used. Measured is the straight distance in the "
            "grid, including the difference in height.", "picks", unit="m", low=0.0),
    Setting("inversion.max_offset_m", "Offset to", None, "Picks farther away are not used.", "picks", unit="m", low=0.0, above=True,
            optional=True),
    Setting("inversion.exclude_shots", "Exclude shots", [], "Numbers of the shots that are not used, separated by commas. The "
            "number is the line in the source file.", "picks", kind="numbers", low=1),
    Setting("inversion.exclude_receivers", "Exclude receivers", [], "Numbers of the receivers that are not used, separated by "
            "commas. The number is the line in the receiver file.", "picks", kind="numbers", low=1),
    Setting("inversion.max_abs_residual_ms", "Maximum residual", 60.0, "Outlier limit: picks that differ more from the start model "
            "are not used. With a rough start model a narrow limit also removes good picks.", "picks", unit="ms", low=0.0, above=True),
    Setting("inversion.sigma_ms", "Uncertainty if not given", 1.0, "Only for picks without an uncertainty of their own in the file. "
            "A smaller uncertainty means more weight.", "picks", unit="ms", low=0.0, above=True),
    Setting("inversion.bias_offset_max_m", "Near traces up to", 5.0, "The common time shift is estimated from these near traces. If "
            "there are none: from all picks in the absolute mode; in the relative mode the run stops.",
            "picks", unit="m", low=0.0, above=True),
    Setting("inversion.constant_c_ms", "Fixed time shift", None, "Empty: it is estimated from the near traces. 0: the time zero of "
            "the picks is right. Only in the absolute mode.", "picks", unit="ms", optional=True, mode="absolute"),
    Setting("onsets.rule", "Onset in computed traces", "envelope", "Best is the rule with which the field data were picked. “First "
            "break” starts at the threshold and looks in a fixed window (30 ms back, 40 ms ahead) for the first value above 2 %. Only "
            "in the relative mode.", "picks", kind="choice", choices=RULES, mode="relative"),
    Setting("onsets.threshold", "Threshold for it", 0.1, "Share of the largest amplitude of the trace. A high threshold misses weak "
            "first arrivals and takes a later one. Only in the relative mode.", "picks", unit="%", factor=100.0, low=0.0, high=1.0,
            above=True, mode="relative"),
    Setting("inversion.mode", "Mode", "relative", "Absolute compares the picks directly with travel times. Relative needs traces "
            "that denise computed in the start model.", "inversion", kind="choice", choices=MODES),
    Setting("inversion.cell_m", "Cell size", 1.0, "Cell of the grid on which the model is changed. Larger is coarser and more "
            "stable.", "inversion", unit="m", low=0.0, above=True),
    Setting("inversion.smoothing", "Smoothing horizontal / vertical", [[30.0, 30.0]], "The larger, the smoother is the change in "
            "this direction.", "inversion", kind="pair", unit="m", low=0.0),
    Setting("inversion.damping_ratio", "Damping", 0.1, "Keeps the model near the start model. It is multiplied by the larger "
            "smoothing length.", "inversion", low=0.0),
    Setting("inversion.min_hits", "Minimum rays per cell", 10, "Cells with fewer rays keep the start model.", "inversion",
            kind="integer", low=1),
    Setting("inversion.max_passes", "Maximum iterations", 5, "The run can stop earlier.", "inversion", kind="integer", low=1),
    Setting("inversion.max_change_per_pass", "Maximum change per iteration", 0.15, "Limit per cell. It applies to the slowness "
            "(1/velocity) relative to the start model, so not exactly to the velocity.", "inversion", unit="%", factor=100.0,
            low=0.0, above=True),
    Setting("inversion.vmin_m_s", "Minimum velocity", 0.0, "Smaller values are set to it.", "inversion", unit="m/s", low=0.0),
    Setting("inversion.vmax_m_s", "Maximum velocity", OPEN, "Larger values are set to it. 1000000000 means: no limit.", "inversion",
            unit="m/s", low=0.0, above=True),
    Setting("inversion.step_halvings", "Halve the step up to (times)", 0, "If an iteration would increase the residual, it is repeated "
            "with half the step, at most this often. 0: the run then stops.", "inversion", kind="integer", low=0,
            high=MAX_STEP_HALVINGS),
    Setting("inversion.gain_patience", "Patience (iterations)", 1, "So many iterations in a row may gain less than 5 % before the run "
            "stops for this reason.", "inversion", kind="integer", low=1, high=MAX_GAIN_PATIENCE),
)
BY_KEY = {s.key: s for s in SETTINGS}
# written into every call file and shown by ``method``, but not editable
FIXED = {"inversion.order": 2, "inversion.solver": "eikonal", "inversion.backend": "auto", "inversion.surface_skin": True,
         "offset_classes_m": list(DEFAULT_CLASSES)}
# all other keys that ``invert`` reads
OTHER_KEYS = ("grid.nx", "grid.ny", "grid.dh", "wave", "mask", "fw", "fdorder", "sources", "receivers", "picks.format",
              "picks.prefix", "picks.path", "picks.mapping", "picks.shot_column", "picks.receiver_column", "model.velocity_in",
              "model.velocity_out", "output_dir", "overwrite", "onsets.synthetic", "dispersion.pick_frequency_hz",
              "dispersion.reference_frequency_hz", "dispersion.q")
ALLOWED = {"inversion.order": (1, 2), "inversion.solver": tuple(SOLVERS), "inversion.backend": ("auto", "c", "numpy"),
           "inversion.surface_skin": (True, False)}
OTHER_BLOCKS = ("build", "check", "mask_build")      # for other commands
LABELS = {"model.velocity_in": "Start model", "onsets.synthetic": "Computed traces", **{s.key: s.label for s in SETTINGS}}


def kernel(cfg: dict) -> str:
    """Which kernel computes the travel times of this run. The library is not loaded: a loaded file cannot be replaced."""
    if get(cfg, "inversion.solver") != "eikonal":
        return ""
    wanted, built = get(cfg, "inversion.backend"), eikonal._library_path().exists()
    if wanted != "numpy" and built:
        return "Kernel: C (fast)."
    if wanted == "c":
        return "Kernel: the call file asks for the C kernel, but it is not built. The run will stop with an error."
    why = "the call file asks for it" if wanted == "numpy" else \
        "the C kernel is not built; “python -m tools.denise_tomo kernel” builds it if a C compiler is installed"
    return f"Kernel: NumPy (slow), because {why}. A long line with many shots can take many hours."


def method(cfg: dict) -> str:
    """What the run calculates, including the entries that have no field."""
    fixed = {key.split(".")[-1]: get(cfg, key) for key in FIXED}
    text = (f"Travel times {SOLVERS.get(fixed['solver'], fixed['solver'])}, rays from them, then a least-squares fit with damping and "
            f"smoothing. Fixed: order {fixed['order']}, kernel {fixed['backend']}, surface skin "
            f"{'on' if fixed['surface_skin'] else 'off'}.")
    d = cfg.get("dispersion") or {}
    if d.get("pick_frequency_hz") is not None and get(cfg, "inversion.mode") != "absolute":
        text += " The frequency conversion of the call file acts only in the absolute mode, so not here."
    elif d.get("pick_frequency_hz") is not None:
        text += (f" The final model is converted from {number(d['pick_frequency_hz'])} Hz to "
                 f"{number(d['reference_frequency_hz'])} Hz.")
    return text


def limits(s: Setting) -> str:
    """What the field accepts and its default, for the line beside it."""
    low, high = (None if v is None else number(s.factor * v) for v in (s.low, s.high))
    if s.kind == "choice":
        return f"Default: {show(s.key, s.default)}"
    if s.kind == "numbers":
        allowed = "numbers such as 7, 12, or empty"
    else:
        what = {"integer": "whole number", "pair": "two numbers"}.get(s.kind, "number")
        edge = "" if low is None else f" above {low}" if s.above else f", {low} or more" if high is None else f" from {low}"
        top = "" if high is None else f", at most {high}" if s.above else f" to {high}"
        allowed = what + edge + top + (", or empty" if s.optional else "")
    return f"{allowed[0].upper()}{allowed[1:]}. Default: {show(s.key, s.default)}"


def get(cfg: dict, key: str, default=None):
    for part in key.split("."):
        if not isinstance(cfg, dict) or part not in cfg:
            return default
        cfg = cfg[part]
    return cfg


def put(cfg: dict, key: str, value) -> None:
    *path, last = key.split(".")
    for part in path:
        cfg = cfg.setdefault(part, {})
    cfg[last] = value


def complete(cfg: dict) -> dict:
    """Copy of a call file in which every setting stands explicitly."""
    for block in {key.split(".")[0] for key in [*BY_KEY, *FIXED, *OTHER_KEYS] if "." in key}:
        if cfg.get(block) is not None and not isinstance(cfg[block], dict):
            raise ValueError(f"Entry {block}: a block in braces is expected")
    out = copy.deepcopy(cfg)
    for key, default in [(s.key, s.default) for s in SETTINGS] + list(FIXED.items()):
        value = get(out, key)
        put(out, key, copy.deepcopy(default) if value is None else value)
    return out


def flat(cfg: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in cfg.items():
        if isinstance(value, dict):
            out.update(flat(value, f"{prefix}{key}."))
        else:
            out[prefix + key] = value
    return out


def unknown_keys(cfg: dict) -> list[str]:
    """Keys that no command of the core reads in this place: most likely a typing error."""
    known = set(BY_KEY) | set(FIXED) | set(OTHER_KEYS)
    return sorted(k for k in flat(cfg) if k not in known and k.split(".")[0] not in OTHER_BLOCKS)


def differences(a: dict, b: dict) -> list[tuple[str, object, object]]:
    """All entries in which two call files differ, by key."""
    a, b = flat(a), flat(b)
    missing = object()
    out = []
    for key in sorted(a.keys() | b.keys()):
        va, vb = a.get(key, missing), b.get(key, missing)
        if va is missing or vb is missing or json.dumps(va) != json.dumps(vb) and va != vb:
            out.append((key, None if va is missing else va, None if vb is missing else vb))
    return out


def number(value: float) -> str:
    return f"{value:.10g}"


def show(key: str, value) -> str:
    """Value as the window writes it, with its unit."""
    s = BY_KEY.get(key)
    if value is None or value == []:
        return "empty"
    if s is None:
        return str(value)
    if s.kind == "choice":
        return dict(s.choices).get(value, str(value))
    if s.kind == "pair":
        return "; ".join(f"{number(x)} / {number(z)}" for x, z in value) + f" {s.unit}"
    if s.kind == "numbers":
        return ", ".join(str(v) for v in value)
    return f"{number(s.factor * value)} {s.unit}".strip()


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def malformed(cfg: dict) -> list[tuple[str, str]]:
    """Entries of the wrong type, which no field could show, as in ``faults``; values outside their limits are found there."""
    out = []
    for s in SETTINGS:
        value = get(cfg, s.key)
        if s.kind == "pair":
            if not isinstance(value, list) or not value or not all(isinstance(p, list) and len(p) == 2 and all(map(_is_number, p))
                                                                   for p in value):
                out.append((s.key, "a list of pairs of numbers is expected, for example [[30, 30]]"))
        elif s.kind == "numbers":
            if value is not None and not isinstance(value, list):
                out.append((s.key, "a list is expected, for example [7, 12]"))
        elif s.kind == "choice":
            if value is not None and not isinstance(value, str):
                out.append((s.key, f"a text is expected, not {value!r}"))
        elif value is not None and not _is_number(value):
            out.append((s.key, f"a number is expected, not {value!r}"))
    for key, allowed in ALLOWED.items():
        value = get(cfg, key)
        if value is not None and not any(type(value) is type(a) and value == a for a in allowed):
            out.append((key, f"{value!r} is unknown"))
    classes = get(cfg, "offset_classes_m")
    if classes is not None and not (isinstance(classes, list) and len(classes) > 1 and all(map(_is_number, classes))):
        out.append(("offset_classes_m", "a list of numbers is expected"))
    if get(cfg, "dispersion.pick_frequency_hz") is not None:
        for key in ("dispersion.pick_frequency_hz", "dispersion.reference_frequency_hz"):
            value = get(cfg, key)
            if not _is_number(value) or not 0 < value < math.inf:
                out.append((key, f"a number above 0 is expected, not {value!r}"))
    return out


def faults(cfg: dict, n_shots: int | None = None, n_receivers: int | None = None) -> list[tuple[str, str]]:
    """What is wrong with the settings: key and text for the user."""
    out = malformed(cfg)
    if out:
        return out
    bad = set()

    def add(key: str, text: str) -> None:
        bad.add(key)
        if (key, text) not in out:
            out.append((key, text))

    for s in SETTINGS:
        value = get(cfg, s.key)
        if value is None or value == []:
            if not s.optional and s.kind != "numbers":
                add(s.key, "a value is needed")
            continue
        if s.kind == "choice":
            if value not in dict(s.choices):
                add(s.key, f"{value!r} is unknown")
            continue
        numbers = value if s.kind == "numbers" else [v for pair in value for v in pair] if s.kind == "pair" else [value]
        whole = s.kind in ("integer", "numbers")
        for v in numbers:
            if isinstance(v, bool) or not isinstance(v, int if whole else (int, float)) or not math.isfinite(v):
                add(s.key, f"{v!r} is not a {'whole ' if whole else ''}number")
            elif s.low is not None and (v <= s.low if s.above else v < s.low):
                add(s.key, f"must be {'above' if s.above else 'at least'} {number(s.factor * s.low)} {s.unit}".rstrip())
            elif s.high is not None and v > s.high:
                add(s.key, f"must be at most {number(s.factor * s.high)} {s.unit}".rstrip())
        count = {"inversion.exclude_shots": n_shots, "inversion.exclude_receivers": n_receivers}.get(s.key)
        if s.kind == "numbers" and s.key not in bad:
            if len(set(numbers)) != len(numbers):
                add(s.key, "a number appears twice")
            if count is not None and any(v > count for v in numbers):
                add(s.key, f"there are only the numbers 1 to {count}")
    iv = cfg["inversion"]

    def fine(*names: str) -> bool:
        return not any(f"inversion.{n}" in bad for n in names)

    if fine("max_offset_m", "min_offset_m") and iv["max_offset_m"] is not None and not iv["max_offset_m"] > iv["min_offset_m"]:
        add("inversion.max_offset_m", "must be larger than “Offset from”")
    if fine("vmax_m_s", "vmin_m_s") and not iv["vmax_m_s"] > iv["vmin_m_s"]:
        add("inversion.vmax_m_s", "must be larger than “Minimum velocity”")
    if fine("smoothing") and len(iv["smoothing"]) != 1:
        add("inversion.smoothing", "exactly one pair per run")
    elif fine("smoothing") and not max(iv["smoothing"][0]) > 0:
        add("inversion.smoothing", "one of the two lengths must be above 0")
    if iv["mode"] == "relative" and iv["constant_c_ms"] is not None:
        add("inversion.constant_c_ms", "only possible in the absolute mode, please clear it")
    return out


def sentence(fault: tuple[str, str]) -> str:
    key, text = fault
    return f"{LABELS[key]} ({key}): {text}" if key in LABELS else f"{key}: {text}"


def problems(cfg: dict, n_shots: int | None = None, n_receivers: int | None = None) -> list[str]:
    return [sentence(f) for f in faults(cfg, n_shots, n_receivers)]


def read_call(path: Path) -> dict:
    """A call file; a key that stands twice is refused, because JSON would keep only one of the two."""
    def once(pairs):
        keys = [k for k, _ in pairs]
        for k in keys:
            if keys.count(k) > 1:
                raise ValueError(f"{path.name}: entry {k} appears twice")
        return dict(pairs)

    try:
        cfg = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=once)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path.name}: cannot be read, line {error.lineno}: {error.msg}") from error
    if not isinstance(cfg, dict):
        raise ValueError(f"{path.name}: not a JSON object")
    return cfg
