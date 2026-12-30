"""PSV-P-2: L-BFGS unit of the exact visco-PSV FWI (contract section 3.4).

The production unit ``src/PSV/visco_psv_exact_lbfgs.c`` is driven through a
C harness.  The reference below is independent of it: it builds the BFGS
operator from the recursive update formula
``H <- (I - rho s y^T) H (I - rho y s^T) + rho s s^T`` instead of the two-loop
recursion, in double precision with numpy.
"""
from __future__ import annotations
from pathlib import Path
import shutil
import struct
import subprocess
import numpy as np
import pytest

MAGIC = 0x50324C42
STEP_TOLERANCE = 1.0e-6      # relative to the field maximum
SCALAR_TOLERANCE = 1.0e-7
NY, NX = 6, 8
SD_EMPTY, SD_FALLBACK, LBFGS = 0, 2, 3
NONE, STORED, SKIPPED = 0, 1, 2
SCALE = np.array([3000.0, 1500.0])


def f32(values):
    return np.asarray(values, dtype=np.float32).astype(np.float64)


class Reference:
    """Contract 3.4 with the recursive (matrix-free dense) BFGS formula."""

    def __init__(self, memory, mask):
        self.memory, self.mask = memory, mask.astype(bool)
        self.ready = False
        self.smooth = None       # P6-C1-GLAETTUNG-01: S on a field [class, ., .]

    def _h0(self, vector, metric):
        """Initial metric without gamma: D, or D^(1/2) S D^(1/2)."""
        if self.smooth is None:
            return metric * vector
        return np.sqrt(metric) * self.smooth(np.sqrt(metric) * vector)

    def begin(self, base, local=False):
        count = self.mask.sum()
        self.sigma = np.array([np.sqrt((base[c][self.mask] ** 2).sum() / count)
                               for c in range(2)])
        # P-2b: x = m / m_s per cell (m_s = base at the stage start) or m / sigma_c
        self.scale = (base.astype(np.float64).copy() if local
                      else np.broadcast_to(self.sigma[:, None, None], base.shape).copy())
        self.pairs, self.previous, self.ready = [], None, True

    def _apply(self, vector, count, gamma, metric):
        if count == 0:
            return gamma * self._h0(vector, metric)
        s, y, rho = self.pairs[count - 1]
        inner = vector - rho * y * (s * vector).sum()
        outer = self._apply(inner, count - 1, gamma, metric)
        return outer - rho * s * (y * outer).sum() + rho * s * (s * vector).sum()

    def step(self, base, gradient, raw, precond, model_max, fallback,
             blocked=None, raw_pairs=False):
        mask = self.mask[None, :, :]
        sigma = self.scale
        # P-2b.3: Z removes the blocked entries before and after H
        free = mask if blocked is None else mask * (1.0 - blocked)
        pair_gradient = raw if raw_pairs else gradient
        report = dict(action=SD_EMPTY, pair=NONE, pairs_used=0, curvature=0.0,
                      gamma=0.0, descent=0.0, raw_descent=0.0, kappa=0.0,
                      blocked_entries=0)
        if self.previous is not None:
            s = f32((base - self.previous[0]) / sigma) * mask
            y = f32(sigma * (pair_gradient - self.previous[1])) * mask
            ss, yy, sy = (s * s).sum(), (y * y).sum(), (s * y).sum()
            if ss > 0 and yy > 0:
                report["curvature"] = sy / np.sqrt(ss * yy)
            if ss > 0 and yy > 0 and sy > 1e-8 * np.sqrt(ss * yy):
                self.pairs.append((s, y, 1.0 / sy))
                self.pairs = self.pairs[-self.memory:]
                report["pair"] = STORED
            else:
                report["pair"] = SKIPPED
        out = fallback
        if self.pairs:
            metric = (np.ones_like(base[0]) if precond is None else precond) * self.mask
            metric = np.broadcast_to(metric, base.shape)
            free_set = np.broadcast_to(free, base.shape).astype(bool)
            gx = sigma * gradient * free
            s, y, _ = self.pairs[-1]
            gamma = (s * y).sum() / (y * self._h0(y, metric)).sum()
            d = self._apply(gx, len(self.pairs), gamma, metric) * free
            norm = metric if self.smooth is None else np.ones_like(metric)
            gd, gdg = (gx * d).sum(), (norm * gx * gx).sum()
            ddd = (d[free_set] ** 2 / norm[free_set]).sum()
            raw_descent = (raw * sigma * d * free).sum()
            report.update(pairs_used=len(self.pairs), gamma=gamma,
                          descent=gd / np.sqrt(gdg * ddd), raw_descent=raw_descent,
                          blocked_entries=int(np.broadcast_to(mask, base.shape).sum()
                                              - free_set.sum()))
            if gd > 1e-8 * np.sqrt(gdg * ddd) and raw_descent > 0:
                ratio = max(np.abs(sigma[c] * d[c])[free_set[c]].max() / model_max[c]
                            for c in range(2))
                report.update(action=LBFGS, kappa=1.0 / ratio)
                out = f32(sigma * report["kappa"] * d * free)
            else:
                report["action"] = SD_FALLBACK
                self.pairs = []
        self.previous = (base.copy(), pair_gradient.copy())
        return out, report


@pytest.fixture(scope="module")
def harness(tmp_path_factory, repository_root: Path) -> Path:
    compiler = shutil.which("mpicc")
    assert compiler, "mpicc is required for the PSV-P-2 L-BFGS harness"
    output = tmp_path_factory.mktemp("psv_p2_lbfgs") / "harness"
    run = subprocess.run(
        [compiler, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
         "-I", str(repository_root / "include"),
         str(repository_root / "tests/utilities/psv_p2_lbfgs_harness.c"),
         str(repository_root / "src/PSV/visco_psv_exact_lbfgs.c"),
         "-o", str(output), "-lm"],
        cwd=repository_root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert run.returncode == 0, run.stdout
    return output


def launch(harness: Path, directory: Path, mask, calls, *, memory=3, ranks=1):
    """calls: dicts with base, gradient, raw, step_in, model_max, optional
    precond and flags (begin, no_step, zero_memory)."""
    directory.mkdir(parents=True, exist_ok=True)
    payload = bytearray(struct.pack("=5i", MAGIC, NX, NY, memory, len(calls)))
    payload += np.asarray(mask, dtype="=f4").tobytes()
    for call in calls:
        flags = (1 if call.get("begin") else 0) | (2 if call.get("no_step") else 0) \
            | (4 if call.get("precond") is not None else 0) \
            | (8 if call.get("zero_memory") else 0) | (16 if call.get("local") else 0) \
            | (32 if call.get("blocked") is not None else 0) \
            | (64 if call.get("raw_pairs") else 0) \
            | (128 if call.get("dense") is not None else 0)
        payload += struct.pack("=i2d", flags, *call["model_max"])
        for name in ("base", "gradient", "raw", "step_in"):
            payload += np.asarray(call[name], dtype="=f4").tobytes()
        if call.get("precond") is not None:
            payload += np.asarray(call["precond"], dtype="=f4").tobytes()
        if call.get("blocked") is not None:
            payload += np.asarray(call["blocked"], dtype="=f4").tobytes()
        if call.get("dense") is not None:
            payload += np.asarray(call["dense"], dtype="=f8").tobytes()
    case = directory / "case.bin"
    case.write_bytes(payload)
    launcher = shutil.which("mpiexec") or shutil.which("mpirun")
    assert launcher, "an MPI launcher is required"
    run = subprocess.run([launcher, "--oversubscribe", "-n", str(ranks), str(harness),
                          str(case), str(directory / "out")], text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    assert run.returncode == 0, run.stdout
    nx = NX // ranks
    record = struct.Struct(f"=5i7dq{2 * NY * nx}f")
    results = []
    per_rank = [(directory / f"out.{rank}").read_bytes() for rank in range(ranks)]
    assert all(len(data) == record.size * len(calls) for data in per_rank)
    for index in range(len(calls)):
        slabs, heads = [], []
        for data in per_rank:
            values = record.unpack_from(data, index * record.size)
            heads.append(values[:13])
            slabs.append(np.array(values[13:], dtype=np.float64).reshape(2, NY, nx))
        assert all(head == heads[0] for head in heads), "reports differ between ranks"
        head = heads[0]
        results.append(dict(
            begin_status=head[0], step_status=head[1], action=head[2], pair=head[3],
            pairs_used=head[4], curvature=head[5], gamma=head[6], descent=head[7],
            raw_descent=head[8], kappa=head[9], sigma=head[10:12],
            blocked_entries=head[12],
            step=np.concatenate(slabs, axis=2)))
    return results


def frame_mask():
    mask = np.ones((NY, NX))
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0.0
    return mask


def problem(seed=7):
    """Convex quadratic in scaled variables: gradient = A (m/scale) / scale."""
    rng = np.random.default_rng(seed)
    n = 2 * NY * NX
    basis = rng.normal(size=(n, 6))
    matrix = np.diag(rng.uniform(1.0, 3.0, n)) + 0.05 * basis @ basis.T
    scale = SCALE[:, None, None]

    def gradient(model):
        return f32((matrix @ (model / scale).ravel()).reshape(2, NY, NX) / scale)

    def model(index):
        local = np.random.default_rng(100 + index)
        return f32(scale * (2.0 + 0.3 * index + 0.2 * local.uniform(size=(2, NY, NX))))

    return rng, gradient, model


def make_call(rng, base, gradient, *, raw=None, precond=None, **flags):
    mask = frame_mask().astype(bool)
    return dict(base=base, gradient=gradient, raw=gradient if raw is None else raw,
                step_in=f32(rng.normal(size=(2, NY, NX))), precond=precond,
                model_max=[float(np.abs(base[c])[mask].max()) for c in range(2)], **flags)


def check(results, calls, mask, memory):
    reference = Reference(memory, mask)
    actions = []
    if calls[0].get("dense") is not None:
        dense = calls[0]["dense"]
        reference.smooth = lambda v: np.array([(dense[c] @ v[c].ravel()).reshape(NY, NX) for c in range(2)])
    for got, call in zip(results, calls):
        if call.get("begin"):
            assert got["begin_status"] == 0
            reference.begin(call["base"], local=bool(call.get("local")))
        want_step, want = reference.step(call["base"], call["gradient"], call["raw"],
                                         call.get("precond"), call["model_max"],
                                         call["step_in"], blocked=call.get("blocked"),
                                         raw_pairs=bool(call.get("raw_pairs")))
        assert got["step_status"] == 0
        for key in ("action", "pair", "pairs_used", "blocked_entries"):
            assert got[key] == want[key], (key, got[key], want[key])
        for key in ("curvature", "gamma", "descent", "raw_descent", "kappa"):
            assert got[key] == pytest.approx(want[key], rel=SCALAR_TOLERANCE, abs=1e-300), key
        assert got["sigma"] == pytest.approx(tuple(reference.sigma), rel=SCALAR_TOLERANCE)
        if want["action"] == LBFGS:
            for c in range(2):
                scale = np.abs(want_step[c]).max()
                assert np.abs(got["step"][c] - want_step[c]).max() <= STEP_TOLERANCE * scale
                assert np.all(got["step"][c][mask == 0] == 0.0)
                if call.get("blocked") is not None:
                    assert np.all(got["step"][c][call["blocked"][c] != 0] == 0.0)
            ratio = max(np.abs(got["step"][c]).max() / call["model_max"][c] for c in range(2))
            assert ratio == pytest.approx(1.0, rel=1e-6)
            assert (call["raw"] * got["step"] * mask).sum() > 0.0
        else:
            # fallback direction untouched, bit for bit
            assert np.array_equal(got["step"], call["step_in"])
        actions.append((want["action"], want["pair"], want["pairs_used"]))
    return actions


def sequence(precondition, local=False):
    rng, gradient, model = problem()
    mask = frame_mask()
    precond = f32(rng.uniform(0.5, 2.0, size=(NY, NX))) if precondition else None
    calls = [make_call(rng, model(k), gradient(model(k)), precond=precond, begin=(k == 0),
                       local=local and k == 0)
             for k in range(6)]
    return mask, calls


@pytest.mark.parametrize("precondition", [False, True])
def test_direction_matches_recursive_bfgs_reference(harness, tmp_path, precondition):
    mask, calls = sequence(precondition)
    results = launch(harness, tmp_path / "case", mask, calls, memory=3)
    actions = check(results, calls, mask, 3)
    # positive control: pairs are stored and the ring buffer overflows
    assert actions == [(SD_EMPTY, NONE, 0), (LBFGS, STORED, 1), (LBFGS, STORED, 2),
                       (LBFGS, STORED, 3), (LBFGS, STORED, 3), (LBFGS, STORED, 3)]


@pytest.mark.parametrize("precondition", [False, True])
def test_local_scaling_matches_recursive_bfgs_reference(harness, tmp_path, precondition):
    """P-2b.1, OPT_STEP_SCALING = 3: variables x = m / m_s per cell."""
    mask, calls = sequence(precondition, local=True)
    results = launch(harness, tmp_path / "case", mask, calls, memory=3)
    actions = check(results, calls, mask, 3)
    assert actions == [(SD_EMPTY, NONE, 0), (LBFGS, STORED, 1), (LBFGS, STORED, 2),
                       (LBFGS, STORED, 3), (LBFGS, STORED, 3), (LBFGS, STORED, 3)]
    # the local scaling changes the direction against the class scaling
    plain = launch(harness, tmp_path / "plain", mask, sequence(precondition)[1], memory=3)
    assert not np.array_equal(plain[2]["step"], results[2]["step"])


@pytest.mark.parametrize("ranks", [2, 4])
def test_local_scaling_is_decomposition_independent(harness, tmp_path, ranks):
    mask, calls = sequence(True, local=True)
    single = launch(harness, tmp_path / "one", mask, calls, memory=3)
    multi = launch(harness, tmp_path / "many", mask, calls, memory=3, ranks=ranks)
    check(multi, calls, mask, 3)
    for a, b in zip(single, multi):
        for c in range(2):
            scale = np.abs(a["step"][c]).max()
            assert np.abs(a["step"][c] - b["step"][c]).max() <= STEP_TOLERANCE * scale


@pytest.mark.parametrize("ranks", [2, 4])
def test_direction_is_decomposition_independent(harness, tmp_path, ranks):
    mask, calls = sequence(True)
    single = launch(harness, tmp_path / "one", mask, calls, memory=3)
    multi = launch(harness, tmp_path / "many", mask, calls, memory=3, ranks=ranks)
    check(multi, calls, mask, 3)
    for a, b in zip(single, multi):
        assert (a["action"], a["pair"], a["pairs_used"]) == (b["action"], b["pair"], b["pairs_used"])
        for c in range(2):
            scale = np.abs(a["step"][c]).max()
            assert np.abs(a["step"][c] - b["step"][c]).max() <= STEP_TOLERANCE * scale


def test_guards_skip_clear_and_restart(harness, tmp_path):
    rng, gradient, model = problem()
    mask = frame_mask()
    m = [model(k) for k in range(6)]
    g = [gradient(x) for x in m]
    calls = [
        make_call(rng, m[0], g[0], begin=True),
        make_call(rng, m[1], g[1]),
        # negative curvature: gradient moves against the model change
        make_call(rng, m[2], f32(g[1] - (g[2] - g[1]))),
        # s == 0: same model again
        make_call(rng, m[2], g[2]),
        make_call(rng, m[3], g[3]),
        # tapered field opposes the raw gradient: raw descent guard
        make_call(rng, m[4], g[4], raw=-g[4]),
        make_call(rng, m[5], g[5]),
        # new stage: memory and previous record cleared
        make_call(rng, m[0], g[0], begin=True),
    ]
    results = launch(harness, tmp_path / "case", mask, calls, memory=5)
    actions = check(results, calls, mask, 5)
    assert actions == [
        (SD_EMPTY, NONE, 0), (LBFGS, STORED, 1), (LBFGS, SKIPPED, 1),
        (LBFGS, SKIPPED, 1), (LBFGS, STORED, 2), (SD_FALLBACK, STORED, 3),
        (LBFGS, STORED, 1), (SD_EMPTY, NONE, 0)]
    assert results[2]["curvature"] < 0.0
    assert results[5]["raw_descent"] < 0.0 and results[5]["descent"] > 0.0


def test_unmasked_values_have_no_influence(harness, tmp_path):
    mask, calls = sequence(True)
    reference = launch(harness, tmp_path / "clean", mask, calls)
    dirty = []
    for call in calls:
        changed = dict(call)
        for name in ("base", "gradient", "raw"):
            field = call[name].copy()
            field[:, 0, :] = np.nan
            changed[name] = field
        precond = call["precond"].copy(); precond[0, :] = -1.0
        changed["precond"] = precond
        dirty.append(changed)
    results = launch(harness, tmp_path / "dirty", mask, dirty)
    for a, b in zip(reference, results):
        assert b["step_status"] == 0 and a["action"] == b["action"]
        inside = np.broadcast_to(mask.astype(bool), a["step"].shape)
        if b["action"] == LBFGS:
            assert np.array_equal(a["step"][inside], b["step"][inside])
        assert a["kappa"] == b["kappa"] and a["gamma"] == b["gamma"]


@pytest.mark.parametrize("ranks", [1, 2])
def test_invalid_input_is_rejected_collectively(harness, tmp_path, ranks):
    rng, gradient, model = problem()
    mask = frame_mask()
    good = make_call(rng, model(0), gradient(model(0)), begin=True)
    second = make_call(rng, model(1), gradient(model(1)))

    def variant(call, name, row, column, value):
        changed = dict(call); field = np.array(call[name], dtype=np.float64).copy()
        if field.ndim == 3:
            field[0, row, column] = value
        else:
            field[row, column] = value
        changed[name] = field
        return changed

    # step before any stage start
    results = launch(harness, tmp_path / "a", mask, [dict(second)], ranks=ranks)
    assert results[0]["step_status"] == -41
    assert np.array_equal(results[0]["step"], second["step_in"])
    # memory outside 1..20
    results = launch(harness, tmp_path / "b", mask, [dict(good, zero_memory=True, no_step=True)],
                     ranks=ranks)
    assert results[0]["begin_status"] == -41
    # non-positive masked base value at stage start (fault on the last rank)
    results = launch(harness, tmp_path / "c", mask,
                     [dict(variant(good, "base", 2, NX - 2, 0.0), no_step=True)], ranks=ranks)
    assert results[0]["begin_status"] == -44
    # mask value that is neither 0 nor 1
    bad_mask = mask.copy(); bad_mask[2, 2] = 0.5
    results = launch(harness, tmp_path / "d", bad_mask, [dict(good, no_step=True)], ranks=ranks)
    assert results[0]["begin_status"] == -44
    # non-finite masked gradient, raw gradient and non-positive preconditioner
    precond = f32(np.ones((NY, NX)))
    for index, (name, value) in enumerate((("gradient", np.nan), ("raw", np.inf),
                                           ("precond", 0.0))):
        base_call = dict(second, precond=precond)
        faulty = variant(base_call, name, 3, NX - 2, value)
        results = launch(harness, tmp_path / f"e{index}", mask,
                         [dict(good, precond=precond), faulty, base_call], ranks=ranks)
        assert results[1]["step_status"] == -44
        assert np.array_equal(results[1]["step"], faulty["step_in"])
        # state unchanged: the following valid call behaves as without the fault
        clean = launch(harness, tmp_path / f"f{index}", mask,
                       [dict(good, precond=precond), base_call], ranks=ranks)
        assert results[2]["action"] == clean[1]["action"] == LBFGS
        assert np.array_equal(results[2]["step"], clean[1]["step"])


# ---------------------------------------------------------------- P-2b.3
def bounded_sequence(raw_pairs=True, seed=11):
    """Six iterations with a changing blocked set: cells are blocked, released
    and blocked again; the pair gradient is the raw gradient (D2)."""
    rng, gradient, model = problem()
    mask = frame_mask()
    local = np.random.default_rng(seed)
    calls = []
    for k in range(6):
        base = model(k)
        g = gradient(base)
        raw = f32(g * (1.0 + 0.2 * local.uniform(size=g.shape)))  # raw != G
        blocked = (local.uniform(size=g.shape) < 0.25).astype(np.float64) * mask
        if k == 3:
            blocked[:] = 0.0                                   # all released
        calls.append(make_call(rng, base, g, raw=raw, begin=(k == 0),
                               blocked=f32(blocked), raw_pairs=raw_pairs))
    return mask, calls


@pytest.mark.parametrize("raw_pairs", [True, False])
def test_blocked_entries_match_projected_reference(harness, tmp_path, raw_pairs):
    """q and r vanish on blocked entries (d = Z H Z g); a released cell takes
    part again; with raw_pairs the pairs use the raw gradient."""
    mask, calls = bounded_sequence(raw_pairs)
    results = launch(harness, tmp_path, mask, calls)
    actions = check(results, calls, mask, memory=3)
    assert any(a[0] == LBFGS for a in actions)
    assert any(r["blocked_entries"] > 0 for r in results)
    assert results[3]["blocked_entries"] == 0


def test_raw_pairs_change_the_memory(harness, tmp_path):
    """The raw-gradient pairs differ from the G pairs (the flag is active)."""
    mask, raw_calls = bounded_sequence(True)
    _, g_calls = bounded_sequence(False)
    a = launch(harness, tmp_path / "raw", mask, raw_calls)
    b = launch(harness, tmp_path / "g", mask, g_calls)
    assert any(x["curvature"] != y["curvature"] for x, y in zip(a, b))


def test_no_blocked_cells_equal_the_p2_rule(harness, tmp_path):
    """blocked all zero and raw_pairs off: bit for bit the P-2 direction."""
    mask, calls = sequence(False)
    zero = [dict(c, blocked=np.zeros_like(c["base"])) for c in calls]
    a = launch(harness, tmp_path / "plain", mask, calls)
    b = launch(harness, tmp_path / "zero", mask, zero)
    for x, y in zip(a, b):
        assert x["step"].tobytes() == y["step"].tobytes()
        assert (x["action"], x["pair"], x["kappa"]) == (y["action"], y["pair"], y["kappa"])


@pytest.mark.parametrize("ranks", [2, 4])
def test_blocked_entries_are_decomposition_independent(harness, tmp_path, ranks):
    mask, calls = bounded_sequence(True)
    one = launch(harness, tmp_path / "one", mask, calls)
    many = launch(harness, tmp_path / "many", mask, calls, ranks=ranks)
    check(many, calls, mask, 3)
    for x, y in zip(one, many):
        assert (x["action"], x["pair"], x["pairs_used"], x["blocked_entries"]) == \
               (y["action"], y["pair"], y["pairs_used"], y["blocked_entries"])
        for c in range(2):
            scale = np.abs(x["step"][c]).max()
            assert np.abs(x["step"][c] - y["step"][c]).max() <= STEP_TOLERANCE * scale


# ---------------------------------------------------------------- P6-C1-GLAETTUNG-01
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("local", [False, True])
def test_dense_symmetric_operator_in_the_initial_metric(harness, tmp_path, bounded, local):
    """P6 (docs/p6_c1_glaettung_01_contract.md): H0 = D^(1/2) S D^(1/2) with a
    different dense S for each class, also with blocked cells and raw pairs."""
    mask, calls = bounded_sequence() if bounded else sequence(True)
    rng = np.random.default_rng(3)
    dense = []
    for _ in range(2):
        factor = np.abs(rng.normal(size=(NY * NX, NY * NX))) * mask.ravel()[None, :] * mask.ravel()[:, None]
        factor /= np.maximum(factor.sum(axis=1), 1e-300)[:, None]
        dense.append(factor.T @ factor + 0.05 * np.diag(mask.ravel()))
    precond = f32(rng.uniform(0.2, 2.0, size=(NY, NX)))
    calls = [dict(call, dense=np.array(dense), precond=precond, local=local and k == 0) for k, call in enumerate(calls)]
    results = launch(harness, tmp_path / "case", mask, calls, memory=3)
    actions = check(results, calls, mask, 3)
    assert sum(a[0] == LBFGS for a in actions) >= 4
    assert not bounded or any(r["blocked_entries"] > 0 for r in results)
    # the operator changes the direction
    plain = launch(harness, tmp_path / "plain", mask, [{k: v for k, v in c.items() if k != "dense"} for c in calls], memory=3)
    assert not np.array_equal(plain[-1]["step"], results[-1]["step"])
