# SH-SCHRANKEN-01: selectable projected Vs bounds in the exact visco-SH FWI

Status: stages 2 (implementation and local tests) and 3 (ladder case) done.
Sections 1-8 and the reference of the small case (section 7) were written
before the production code. Added later: the example of the output line in
section 6 (adapted to the code), the norm check in G9, the sentences on a
negative `ITERMAX` and on the misfit log, the graphics card result (section 8)
and the result of the ladder case (section 9). Base
`972b40bf3afc88be4bf9e74b6edd7dbfb93aa31a`.
Owner decisions S1-S6 and E1-E5, both 2026-12-27.
Implementation `src/SH/visco_sh_exact_bounds.c` and
`src/SH/step_length_est_sh_visc_exact_bounds.c`, interface
`include/visco_sh_exact_bounds.h`. Tests `tests/test_sh_schranken_01_unit.py`
and `tests/test_sh_schranken_01.py`. The decision rules (projection, blocking,
Armijo condition, names of the stage ends) are the pure functions of
`src/PSV/visco_psv_exact_bounds.c` and `src/PSV/visco_psv_exact_linesearch.c`;
each rule exists once.

## 1. What changes and what does not

Record 136 `OPT_BOUNDS` becomes valid in the exact visco-SH FWI.

| `OPT_BOUNDS` | treatment of `VSLOWERLIM`, `VSUPPERLIM` |
| --- | --- |
| **0** (default) | cell reset: a trial value outside the bounds is replaced by the old value of the cell; line search `step_length_est_sh_visc_exact.c`. Unchanged, bitwise |
| 1 | projection: a trial value outside the bounds is set onto the bound; cells at a bound that want to leave are taken out of the direction; projected line search with an Armijo condition on the executed step |

Unchanged in both modes: objective, raw gradient, forward and adjoint
recurrences, material preparation, checkpoints, source estimation, data
operators, update mask, tapers, preconditioner, smoothing operator, class
scales, L-BFGS pairs and gamma, the PRO rule, and the treatment of density
and Q. `visco_sh_exact_trial_state.c` and `step_length_est_sh_visc_exact.c`
are not touched.

## 2. Controls and conditions

`OPT_BOUNDS` is 0 or 1. With `OPT_BOUNDS` = 1 and `ITERMAX` > 0 the run stops
before the first iteration, with a message, unless

1. `INVMAT1` = 1 (the bounds are bounds of Vs);
2. `OPT_STEP_SCALING` is 1 or 2 (only then an update mask exists);
3. density and Q are inactive in every stage: `OPT_WEIGHT_RHO` = 0 or
   `INV_RHO_ITER` > `ITERMAX`, and `OPT_WEIGHT_Q` = 0 or `INV_QS_ITER` >
   `ITERMAX`;
4. `VSLOWERLIM` and `VSUPPERLIM` are finite, > 0 and lower < upper;
5. every free cell of the start model lies in [lower, upper]. The message
   gives the number of cells outside and the first one (global indices, value)
   and points to the mask file. Fixed cells and air are not checked.

With `ITERMAX` = 0 no step is made; `OPT_BOUNDS` = 1 is then accepted and has
no effect, conditions 1-5 are not checked. A negative `ITERMAX` still does
nothing, in both modes.

Record 137 `OPT_LS_FAIL_NEXT_STAGE` is 0 or 1; 1 requires `OPT_BOUNDS` = 1
(as on the exact visco-PSV path).

All other options of the exact visco-SH path can be combined with both modes.

## 3. Cells

- **free**: update mask 1 and not an air node of `SH_TOPO_FS`. Built once,
  after the mask file and all tapers.
- **fixed**: every other cell. Fixed cells are never projected, blocked,
  counted or checked; a trial keeps their old value bitwise.
- **blocked** in an iteration: free, and either value <= lower with raw
  gradient > 0 or value >= upper with raw gradient < 0. The step is
  subtractive, so the gradient would push the cell out. Determined anew in
  each iteration.
- **movable**: free, not blocked, raw gradient not 0.

## 4. Direction

If no cell is blocked, the direction is the one of the old mode, bitwise.
Otherwise:

*Without L-BFGS, and as the fallback of L-BFGS.*
1. copy of the raw gradient with 0 in blocked cells (the raw gradient itself
   stays complete for the L-BFGS memory and the diagnostics);
2. preconditioner, tapers, smoothing and class scaling as before;
3. 0 in blocked cells again;
4. scaling so that the norm over the cells of the update mask minus the
   blocked cells equals the norm that step 2 produced over the cells of the
   update mask. The norm is the RMS for `OPT_STEP_SCALING` 1 and the maximum
   for 2.

Steps 1 and 3 together keep the operator symmetric.

*L-BFGS.* The request gets an optional field `blocked` (NULL: old behaviour).
The entry set E, the update mask, the pairs and gamma stay complete. In the
two-loop recursion q is 0 on blocked entries at the start and r is 0 on
blocked entries at the end. The descent sums and kappa run over E without the
blocked entries. A change of the blocked set does not clear the memory. This
extends `docs/sh_lbfgs_01_contract.md` only for `OPT_BOUNDS` = 1.

If no cell is movable, no direction is built; the stage ends as `STATIONARY`
(subcase `all_blocked`).

## 5. Trial and line search

**Trial.** m(alpha) = base - alpha * step in binary32 as before. In free cells
with alpha * step != 0 a value below or above the bounds is set to the bound
(counted as clamped). Free cells with step 0 and fixed cells keep the base
value. Density and Q have step 0.

**Executed step** s = m(alpha) - base, formed from the stored binary32
numbers; g.s is the global sum of raw gradient times s in double.

A trial is *moving* if s != 0 and *descending* if in addition g.s < 0. Only
descending trials are evaluated (forward runs). A trial is *acceptable* if

    J(m(alpha)) <= J0 + 1e-4 * g.s .

**Shrink.** Start at the initial alpha of the old mode. While the trial is not
acceptable, divide alpha by `SCALEFAC`. At most `STEPMAX` + 1 trials are
evaluated. Trials that are not moving or not descending cost no forward run
and do not count towards this limit; a trial that is not moving ends the
search, because smaller alphas do not move either.

**Grow.** From the first acceptable trial (alpha_2, J_2) as in the old mode:
alpha_3 = alpha_2 (1 + 1/`SCALEFAC`), then alpha += alpha / `SCALEFAC`, at
most `STEPMAX` + 1 trials, until J_3 > J_2 (bracketed). In addition growing
ends when a trial equals the previous evaluated trial in every cell, or when
it is not descending.

**Parabola.** If alpha_3 exists, the point of `calc_opt_step` for (0, J0),
(alpha_2, J_2), (alpha_3, J_3) is computed and, if it is not one of the three
points, evaluated like every other trial.

**Result.** The acceptable evaluated trial with the smallest J; for equal J
the later one. A zero step cannot be the result. The driver rebuilds exactly
this model with the same projection.

A failed evaluation or a non-finite objective ends the run as in the old
mode.

## 6. Stage end and output

| state | subcase | meaning |
| --- | --- | --- |
| `STATIONARY` | `all_blocked`, `no_step` | no free cell can move |
| `LINESEARCH_FAILED` | `no_descent`, `armijo` | moving trials, none acceptable |

With record 137 = 0 both end the run with an error that names the state. With
1 the stage ends, its last accepted model is written as the stage model
`<INV_MODELFILE>_stage_<n>.{vs,rho,qs}` (for both values of `INV_MOD_OUT`) and
the run continues with the next stage; no row is added to the misfit log. At
the end of the run one summary line per stage is printed. If a stage ended in
`LINESEARCH_FAILED`, the run then ends with an error; `STATIONARY` is not an
error.

The iteration counter of the driver does not count an iteration without an
accepted step (as on the PSV path). If stage 1 ends in its first iteration,
the next stage therefore opens the misfit log anew.

With `OPT_BOUNDS` = 1 each iteration prints one line

    Exact SH bounds: stage 1 iteration 3 alpha 1.0e-02 clamped 4 blocked 7
      at_lower 3 at_upper 5 free 2304 changed 2290 trials 4 forwards 3
      parabola 1 g.s -1.2e-07 J0 3.4e-05 J 3.1e-05 state RUNNING

(one line in the log; at_lower and at_upper count the free cells of the
accepted model, blocked the cells of the direction, clamped the cells set in
the accepted trial, changed the cells that moved; parabola 1: the accepted
trial is the point of the parabola; J0 and J before and after the step).
With `OPT_DIAG_OUT` = 1 the field `blocked` is written
like the other diagnostic fields.

With `OPT_BOUNDS` = 0 the only new output is, for `OPT_DIAG_OUT` = 1 and
`INVMAT1` = 1, one line per iteration with the number of cells that were
reset at the lower and upper bound.

## 7. Small case with a known result

Frozen before the production code. No wave propagation; the program parts
free cells, blocking, direction, L-BFGS, line search, trial state and
projection are the real ones, only the objective is replaced.

- Grid 10 x 8. The outer ring is fixed at 40 m/s, below the lower bound. The
  8 x 6 inner cells are free; columns and rows below count the inner cells
  from 1.
- Bounds 200 and 400 m/s, start 300 m/s.
- J = 1/2 sum a_i (m_i - c_i)^2 + 1/4 sum (m_i - m_j)^2, the second sum over
  all inner neighbour pairs, each pair once. With k = 1..48 in reading order,
  a_k repeats 1, 4, 16.
- c = 460 in columns 2-4 of rows 2-3; 150 in columns 5-7 of rows 4-5;
  otherwise 230 + 140 (k - 1)/47.
- `OPT_STEP_SCALING` 1, L-BFGS with 5 pairs, `EPS_SCALE` 0.02, `STEPMAX` 8,
  `SCALEFAC` 2, 60 iterations.

Reference: `tests/utilities/sh_schranken_01_reference.py`, exact rational
arithmetic, KKT conditions checked exactly. SHA-256 (LF)
`0f64555471818373d0a872783f8b9f988afc1c5d3c27fe2a608dc641787d0678`.
Solution: lower bound in the inner cells (column, row) (5,4), (6,4), (6,5),
(7,5); upper bound in (3,2), (4,2), (2,3), (3,3), (4,3); J = 204993.471357.
No inner cell is closer than 15.7 m/s to a bound and no gradient at a bound
is smaller than 15.4, so the active set is unambiguous.

Passed if all hold for the last accepted model. An earlier named stage end is
allowed, since the search has a smallest step (`STEPMAX`).

| measure | limit |
| --- | --- |
| largest distance to the solution | <= 0.2 m/s |
| cells at the bounds | exactly those of the solution |
| gradient there | points outwards |
| fixed ring | bitwise |
| J | falls in every accepted iteration |

The old mode runs along as a report only. Two variants (without L-BFGS; with
smoothing) check bounds, ring and falling J only.

## 8. Checks

| no. | check | limit |
| --- | --- | --- |
| G1 | `OPT_BOUNDS` 0 against the base: plain; mask, taper and preconditioner; L-BFGS with smoothing; two processes | all output files identical; existing SH tests pass |
| G2 | projection: inside, on the bound, outside, fixed cell | exact |
| G3 | reported step against the model difference; J of the accepted trial against J at the start of the next iteration | exact; <= 1e-6 relative |
| G4 | L-BFGS direction with blocked cells against an independent reference: pairs from the executed step, unusable pairs skipped, memory kept when the blocked set changes | <= 1e-6 |
| G5 | cell at a bound: outward step 0, inward step possible | exact |
| G6 | small case | section 7 |
| G7 | mode 1 against mode 0 without contact to the bounds, when the log shows that no cell was clamped or blocked and the parabola point was the best | bitwise |
| G8 | every rejected combination of section 2 | error with the right message, no model written |
| G9 | 1x1 against 2x1 and 1x2: direction; shot groups against one group; with smoothing and blocked cells: step 0 in every blocked cell, norm of section 4 | <= 1e-6 of the largest step; bitwise; exact, <= 1e-6 relative |
| G10 | air layer of 40 m/s, with mask file and with `SH_TOPO_FS` without mask file | fixed cells bitwise after every iteration |
| G11 | density and Q | bitwise equal to the start |
| G12 | J along the executed step against differences | inside, two-sided <= 5e-3; at the bound, one-sided <= 1e-2 |
| G13 | symmetry of preconditioner and smoothing with blocked cells | <= 1e-5 relative |
| G14 | all cells blocked; no acceptable trial; each with record 137 = 0 and 1 | state, model and exit code of section 6 |
| G15 | seven faults put into copies: fixed cells projected; sign of the blocking rule; blocking only before the smoothing; descent from the planned step; pairs from the planned step; norm counts blocked cells; parabola point accepted without a check | each is found |

`OPT_BOUNDS` = 1 can also be used with `DENISE_SH_BACKEND=cuda`
(`docs/sh_cuda_01_contract.md`). The bounds, the direction and the line search
are CPU code in both cases; no CUDA file is changed. Comparison on the case of
section 9, 3 iterations, one CPU process against the graphics card, limits J
<= 1e-4 and raw Vs gradient <= 1e-3 relative: J of every iteration, the raw
gradient of iteration 1, the models and the cell counts are identical.

## 9. Ladder case

Pilot case B1 with its frozen inputs: 328 x 116 nodes, 11 shots, noise-free
data of the same discretisation. `VSUPPERLIM` is 450 m/s, the true maximum.
Density and Q are switched off; they equal the truth. L-BFGS and
preconditioner are on, smoothing is off. 60 iterations on 4 processes, old
mode against new mode. Measures, limits and reading were fixed before the runs.

| measure | old | new | reading |
| --- | --- | --- | --- |
| cells reset (old) or set onto the bound (new), sum over all iterations | 247601 | 11509 | bounds active in both (>= 100) |
| J after 60 iterations | 0.3458 | 0.2901 | ratio 0.84: benefit (<= 0.90) |
| rms error of Vs in the evaluation area, relative to the start | 0.501 | 0.501 | not worse (<= old + 0.02) |
| the same in the 3936 cells with true Vs 450 m/s and a lower start | 0.637 | 0.649 | not worse (<= old + 0.02) |
| forward runs per iteration | 4.60 | 4.85 | report only |

In every iteration of the new mode the free cells lie inside the bounds, all
other cells are bitwise unchanged, the model is bitwise the projected step,
and J falls.

Result: passed, with a benefit in the data misfit only. The model is not
better than with the old mode. The new mode has the lower J in every iteration
from 31 on and reaches the final J of the old mode in iteration 55.

The runs of this section and the graphics card comparison of section 8 used
the source tree `c01e959c`. Later changes of the program concern only a
negative `ITERMAX` and the wording of two messages; the new mode is bitwise
the same before and after them.

**Known limit: isolated slow cells.** Without smoothing, single cells that
have reached the upper bound can leave it again and move down over many
iterations, while the cells directly above and below stay fast. Counted below
8 m depth, cells below 445 m/s that are at least 3 m/s slower than both
vertical neighbours:

| iteration | 32 | 33 | 40 | 50 | 60 | lowest Vs at 60 |
| --- | --- | --- | --- | --- | --- | --- |
| new mode | 0 | 9 | 25 | 59 | 68 | 430.4 m/s |
| old mode | 0 | 0 | 0 | 0 | 2 | 442.0 m/s |

The number grows from iteration 33 to 56 and then stays at 68 or 69; whether
it grows again after iteration 60 is not known. All 68 cells had been at the
bound before (449.9 m/s or more). They do not
change the error in the cells with true Vs 450 m/s: it stays 0.649 if they
are filled with the slower vertical neighbour.

Cause, taken from the stored fields without a new run: an independent L-BFGS
computation reproduces every step of iterations 2 to 60 to 5e-8 of its
maximum, so this is a property of the method of section 4, not of the
implementation. The gradient releases the cells (it points inward in all 68),
and 78 % of their later way down runs along their own gradient. But the
gradient is smooth from cell to cell. The jump between neighbouring cells
comes from the model changes stored in the L-BFGS memory. They differ from
cell to cell, probably because the cells reach the bound in different
iterations. In iterations 31 to 60 the part of the step that is left without
the memory (gamma times metric times gradient, with gamma and kappa of the
executed step) is 1 to 16 % of the executed step, summed over these cells.

Not tested: smoothing (it acts on the initial metric, not on the stored
pairs), and other ways to treat the memory at the bound. After long stages
with L-BFGS and without smoothing, look at the model near the bound before
interpreting single cells there.

The case does not cover noisy data, a bound that differs from the true
maximum, or field data.
