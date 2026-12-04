# PSV-P-3b: data selection in the exact viscoelastic P/SV FWI

Contract of package P-3b.  Owner decision 2026-12-03 on the worker proposal
("as recommended").  Base `modernization` at `1299ee5e`.

## Capability

The exact viscoelastic P/SV FWI (FD4, L=1, `INVMAT1`=1, `GRAD_FORM`=2, CPML,
with or without the P-3 free surface, CPU serial and MPI, single-GPU CUDA,
sequential multi-shot, frequency stages) accepts a data selection per
stage:

- `TIMEWIN` 0/1 with `GAMMA`, `TWIN-`, `TWIN+` (workflow columns) and the
  pick files `PICKS_FILE<shot>.dat`;
- `OFFSET_MUTE` 0/1/2 with `OFFSETC` (workflow columns);
- `TRKILL` 0/1 with `TRKILL_FILE` (parameter records, all stages);
- a fixed amplitude weight, optional records 171-174.

With all four switches at 0 every output is byte-identical to the base (CPU
and CUDA).  The historical (non-exact) paths and the SH path are unchanged.

## Objective

For every stage

```
Phi(m) = 1/2 sum_shot sum_{c = vx, vy} sum_trace sum_k ( W (s - B d) )^2,
W(trace, k) = a(trace) * w_T(trace, k) * m(trace) * m_k(k)
```

- **B**, the stage filter, is unchanged: it acts on the source signal and the
  observed data, not on the synthetics.
- **m_k** removes physical sample 1, which the exact transpose never
  injects.  With `TIME_FILT`=1 it also removes sample NT, as before.
- **w_T** is the time window.  It has the SH-S2 form:
  - t_k = k DT, and p is the pick of the receiver (one value per global
    receiver, the same for vx and vy);
  - between t_lo = p - `TWIN-` and t_hi = p + `TWIN+` the weight is 1;
  - after t_hi it is exp(-`GAMMA` (t - t_hi)^2), before t_lo
    exp(-`GAMMA` (t - t_lo)^2).
- **m** is the 0/1 trace mask, the same for vx and vy:
  - `OFFSET_MUTE` 1 removes traces with offset >= `OFFSETC`, mode 2 those
    with offset <= `OFFSETC`.  The offset between receiver and source is
    computed in binary32, as in the historical `calc_res`.
  - `TRKILL`=1 removes the traces marked 1 in `TRKILL_FILE`.  The file is
    NSRC rows of NTR integers, each 0 or 1.
- **a** is the fixed amplitude weight of the trace, set by record 171:
  - 0: a = 1;
  - 1 (G1): a = 1 / max(n, eps * n_max).  n is the norm of
    w_T m_k B d over vx and vy of the trace together, n_max the largest
    such norm of a kept trace of the shot, and eps is record 172;
  - 2 (G2): a = (max(offset, x_ref) / x_ref)^p, with p from record 173 and
    x_ref from record 174.

a depends only on the observed data and the geometry, never on the model.
It is computed once per stage and shot, at the first evaluation of the
shot in the stage, and reused for every later iteration and line-search
trial of that stage (also the mask and the picks).  Each stage start
discards them, so G1 follows the filter and window of each stage.  The data
operator is linear and diagonal, so the adjoint source is W^2 r with
r = s - B d, and the gradient stays exact.  Forward, adjoint, raw gradient,
free surface, line search, projection and L-BFGS are unchanged.

Every rank evaluates the weights of all global traces of a shot from the
global observed traces it holds.  The weights therefore do not depend on
the domain decomposition, and no communication is needed.

### Deliberate deviations from the historical path (genealogy, not oracle)

| Item | Historical `calc_res` | Here |
|---|---|---|
| Window in the adjoint | w r (inconsistent with its J) | W^2 r (exact gradient) |
| `TWIN-` | read, no effect | flat window from p - `TWIN-` (SH-S2) |
| `TIMEWIN` 2-5 | constant, STA/LTA, surface-wave damping | rejected |
| Sample 1 | in J | weight 0 (never injected) |
| `NORMALIZE` | model-dependent normalisation | rejected; use record 171 = 1 |

A single unfiltered exact shot with `TIMEWIN`, `OFFSET_MUTE` or `TRKILL`
used the historical residual before.  It now uses this objective, and, as
with a filter or several shots, it is always part of J: `TESTSHOTS` does
not remove it, so J and the adjoint source always cover the same shots.

The selection exists only for `PHYSICS`=1.  The acoustic FWI shares
`calc_res_PSV` and keeps its historical residual.

## Interface

| Record | Name | Default | Valid |
|---|---|---|---|
| 171 | `DATA_WEIGHT` | 0 | 0, 1, 2; not 0 only in the exact visco-PSV FWI |
| 172 | `DATA_WEIGHT_EPS` | 0.01 | 0 < eps <= 1 (G1) |
| 173 | `DATA_WEIGHT_POWER` | 0 | abs(p) <= 4 (G2) |
| 174 | `DATA_WEIGHT_REF` | 0 | > 0 (G2), metres |

Record 175 is reserved.  The parameter reader reads records by line
number, so a deck that sets 171-174 needs placeholder lines up to 170.

Windows on surface waves are run as a chain of runs, each with its own
pick files, the final model of one run being the start model of the next.
There is no per-stage pick record (option W1).

**Rejected at the start of a stage (every rank):**
- `NORMALIZE` != 0;
- `TIMEWIN` outside {0, 1}, `OFFSET_MUTE` outside {0, 1, 2}, `TRKILL`
  outside {0, 1};
- with `TIMEWIN`=1: negative or non-finite `GAMMA`, `TWIN-` or `TWIN+`;
- with an offset mute: `OFFSETC` <= 0;
- records 171-174 out of range, or present without a token followed by
  ` =` and a number (read at start; any non-blank line in a record
  position is present, even a single character).  A deck that ends before
  a record, that is only white space follows, keeps that record's default;
- with `TIMEWIN`=1 and `READREC` != 2: a missing pick file, or one with
  fewer finite values than receivers;
- `TRKILL_FILE` missing or short, or holding values other than 0/1;
- a stage whose masks remove every trace of every shot;
- with `READREC`=2 (receivers per shot): `OFFSET_MUTE` != 0 or `TRKILL`=1.
  The kill file has no format for varying receiver counts, and the stage
  could not count the kept traces before the evaluation.

With `READREC`=2 the pick files are checked when a shot is first
evaluated.  A shot without kept traces contributes nothing.  With G1 a shot
whose selected observed data are all zero is rejected.  A weight whose
binary32 adjoint source W^2 r is not finite, or whose binary64 objective
contribution is not finite, for example G2 with p = 4 and a tiny x_ref,
stops the run when the residual is formed.  J, its partial sums and the
reduction stay binary64.

**Log:** each stage with a selection prints one stdout line
`Exact PSV data selection: stage <n> ...` with all effective values and the
number of kept traces.

## Code

- `src/PSV/visco_psv_exact_data_selection.c` holds the checks, the pick and
  kill readers, the weights and the weighted residual.
- `calc_res_PSV` calls the weighted residual when the exact path has a
  selection.
- `FWI_PSV.c` holds the stage guard and the stage check.
- Records are in `read_par.c` and `globvar.h`; `check_mode_phys.c`
  enforces the envelope of record 171.
- The CUDA path consumes the same adjoint source (`sectionvx/vydiff`).  It
  has no new kernel.

## Evidence

`tests/physics/test_psv_p3b_data_selection.py`, on a free-surface case
with two shots and seven receivers in rows 1 and 2:

- **Objective:** the production objective equals an offline
  J_ref = 1/2 sum (W (s - d))^2 from MODE=0 seismograms, with the
  test's own weight formulas.  Relative tolerance 2e-6, for the time
  window, offset mute, trace kill, G1 and G2 separately.
- **Gradient:** the raw gradient agrees with central differences of the
  production objective for each operator alone and for a filtered
  combination (window, near-offset mute, kill, G1), in surface and
  interior directions.  The P-3 tolerance applies: 2 % relative, same sign.
- **Decomposition:** the combination is byte-identical on 1x1 and 2x2
  ranks.
- **Validation:** twelve invalid configurations fail closed with their
  named message, and the stage line names the effective values.
- **Shot set:** an unfiltered single shot gives the same J and raw gradient
  whether `TESTSHOTS` includes it or not.
- **Acoustic FWI:** with `TIMEWIN`=1 it runs with its historical residual and
  never prints the selection line (on the development machine its outputs
  were also byte-identical to the base).
- **Optional records:** a deck that ends after record 170, 171, 172 or 173
  (LF, CRLF, without a final newline, or with trailing white space) starts
  and gives the forward seismograms of the full deck; a present last line
  `DATA_WEIGHT =G1`, `=` or `1` is rejected.

`tests/physics/test_psv_p3b_data_selection_cuda.py` (optional
prerequisite) shows CPU against CUDA, byte-identical with the combination.

The objective check sees the window, mask and weight terms of J; the
gradient check sees the adjoint source W^2 r.  Together they show, on the
program, that J and the adjoint use the same weights.

No new physical reference case is part of this package: no operator,
boundary or material changes.

## Known limits

- The window is one per receiver for both components.  Separate windows for
  vx and vy are not supported.
- `TRKILL` acts per trace for both components and for all stages.
- G1 with a very small eps amplifies weak, noisy traces.
- `TIMEWIN`=1 with `READREC`=2 is checked only at evaluation;
  `OFFSET_MUTE` and `TRKILL` are not available with `READREC`=2.
- `NORMALIZE` != 0 is rejected only when the new data operator is in use
  (a selection, a filter or several shots).  An unfiltered single exact
  shot without selection keeps its historical behaviour, as in the base.
- The new path does not call the historical `calc_energy` (the PSV path
  never reads its result; with `TRKILL` it leaks memory).
- Records 171-174 are read by position with the historical conversion: the
  name is not compared with the expected key and only a numeric prefix is
  required, so `MISNAMED =1.5` in position 171 gives `DATA_WEIGHT`=1.
- After record 170 leading white space of a line is skipped and the first
  visible character of the line is consumed by the comment check, so an
  indented line whose name is a single character (for example ` X =0` in
  position 171-174) is rejected with the message
  `record 17x ... is not a number (check the value; a line after record 170
  must not be indented with a one-character name)`; the names of records
  171-174 are not affected.
