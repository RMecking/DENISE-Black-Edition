# PSV-P-2c: adaptive initial step and named stage ends of the exact visco-PSV line search

Status: implementation of the PSV-P-2c task packet (2026-11-29), with the Owner
decisions of 2026-11-29 on the interface proposal.
Base: `modernization` `84c189f1`. This document extends `docs/psv_p2b.md`
(section 3, projected line search). Everything in P-2b stays in force:
projection, Armijo condition (c₁ = 10⁻⁴), vp/vs condition, curvature pairs
and memory of L-BFGS, κ rule, taper and preconditioner. Forward operator,
adjoint, raw gradient and objective are not touched.

**Capability.** With `OPT_BOUNDS` = 1 the line search of the exact visco-PSV
FWI can start each iteration at a step derived from the last accepted one
instead of always at `EPS_SCALE`. Every stage ends in a named state that is
written to stdout and to the lifecycle report. On request, a failed line
search ends only the stage and the run goes on with the next stage.

## 1. Interface (Owner decision 2026-11-29)

| Record | Name | Values | Meaning |
| --- | --- | --- | --- |
| 130 | `OPT_ALPHA_ADAPT` | **0**, 1 | 1: adaptive initial step (section 2), meaning of the SH path |
| 131 | `OPT_ALPHA_ADAPT_FACTOR` | finite, ≥ 1 (default 2.0) | growth factor c of section 2 |
| 137 | `OPT_LS_FAIL_NEXT_STAGE` | **0**, 1 | 1: `STATIONARY` and `LINESEARCH_FAILED` end the stage, not the run (section 3) |

- Records 130 and 131 keep the meaning of `docs/sh_precond_01_contract.md`
  (2.5); no new records are introduced for the rule. Record 137 is new and
  optional like 134 to 136: if it is absent, `OPT_LS_FAIL_NEXT_STAGE` is 0.
- **Rejections before the first iteration** (exact visco-PSV path):
  `OPT_ALPHA_ADAPT` not in {0, 1}; `OPT_LS_FAIL_NEXT_STAGE` not in {0, 1};
  either of them = 1 without `OPT_BOUNDS` = 1; with `OPT_ALPHA_ADAPT` = 1 a
  factor that is not finite or < 1, or an `EPS_SCALE` that is not finite or
  ≤ 0. The factor is checked only with `OPT_ALPHA_ADAPT` = 1, so decks with
  the switch off are unaffected.
- The exact visco-SH FWI accepts record 137 = 1 only together with
  `OPT_BOUNDS` = 1 (`docs/sh_schranken_01_contract.md`; before SH-SCHRANKEN-01
  it rejected both); it keeps its own use of 130/131.
- `STEPMAX` keeps its meaning: at most `STEPMAX` halvings from the initial
  step of the iteration (`STEPMAX` + 1 trials; 8 trials for `STEPMAX` ≤ 0).
- **P-2c active** means `OPT_ALPHA_ADAPT` = 1 or `OPT_LS_FAIL_NEXT_STAGE` = 1.

## 2. Initial step (records 130/131)

With α_prev the accepted step of the previous iteration of the same stage:

- `OPT_ALPHA_ADAPT` = 0: α₀ = `EPS_SCALE` (0.01 for `EPS_SCALE` ≤ 0), the P-2b
  value, bit for bit.
- `OPT_ALPHA_ADAPT` = 1: α₀ = `EPS_SCALE` in the first iteration of every
  stage (Owner decision: the stage start does not inherit the last step of
  the previous stage; filter, objective and the scaling m_s change with the
  stage), and otherwise α₀ = min(`EPS_SCALE`, FP32(c · α_prev)).

The production code calls the unchanged pure SH function
`visco_sh_exact_initial_alpha` (`src/SH/visco_sh_exact_precond.c`) through
`visco_psv_exact_ls_initial_alpha` (`src/PSV/visco_psv_exact_linesearch.c`).
α_prev passes through FP32, the type of the SH interface; with `SCALEFAC` = 2
the accepted steps are `EPS_SCALE`/2ᵏ and exact in FP32.

**Why the rule fits the PSV path.** α is the largest change relative to the
class maximum of the normalised direction. The direction is normalised anew
in every iteration (over the free cells under bounds, by the κ rule with
L-BFGS), so α means the same from one iteration to the next.

**What the rule does and does not do.** `EPS_SCALE` is the upper limit; there
is no enlargement within an iteration (Owner decision). A larger step than
before arises only from a larger `EPS_SCALE` in the deck.

- **Tail property, per iteration only (review M2, 2026-11-30).** With
  `SCALEFAC` = 2 and factor 2 the adaptive trials of an iteration are the
  members j₀ … j₀ + `STEPMAX` of the halving sequence `EPS_SCALE`/2ʲ; the
  search with the switch off tries the members 0 … `STEPMAX`. Compared in
  the same model with the same direction:
  - if the full search accepts a member j* ≥ j₀, the adaptive search accepts
    the same α with fewer trial forwards;
  - if j* < j₀, the adaptive search accepts a smaller α, or it fails
    (`LINESEARCH_FAILED`): Armijo need not hold for smaller α, and under the
    projection small trials can be "no step" or "no descent", although the
    full search would have accepted a larger α;
  - conversely the adaptive search can succeed where the full search fails
    (j* > `STEPMAX`); this is the intended use, together with fewer trial
    forwards when `EPS_SCALE` is set high.

  Over a whole run there is no ordering of the accepted α: once the models
  differ, either run can take the larger step in a given iteration (ladder
  run L1: after the first difference 15 smaller and 3 larger α than the
  switch-off reference, on different models).
- **Only for `SCALEFAC` = 2 and factor 2 (review N1).** The tail property
  and the FP32 exactness of α_prev hold only for `SCALEFAC` = 2 and factor
  2. Other values of `SCALEFAC` are not rejected; the rule stays defined
  (min(`EPS_SCALE`, FP32(c · α_prev))), but its start values are then in
  general not members of the halving sequence.

## 3. Named stage ends

States (`include/visco_psv_exact_linesearch.h`):

| State | Meaning |
| --- | --- |
| `MAX_ITERATIONS` | the last iteration (`ITERMAX`) of the stage was accepted |
| `STATIONARY` | stationary under the bounds: no valid trial changes the model (`no_step`), or every cell with a non-zero direction is blocked (`all_blocked`) |
| `LINESEARCH_FAILED` | `no_descent` (g·p ≤ 0, or g_rawᵀs ≥ 0 for every trial that changes the model), `armijo` (no trial satisfied Armijo), `vpvs` (every trial violates the vp/vs condition), `no_valid_trial` (every trial invalid for another reason) |
| `NUMERICAL_ERROR` | `nonfinite`: non-finite or zero raw gradient, masked direction or model maximum, joint ratio, or a NaN g·p |
| `CONVERGED` | the `PRO` rule ended the stage (section 3a, PSV-PRO-01) |

- **`CONVERGED` (PSV-PRO-01, 2026-12-16).** Until PSV-PRO-01 the exact path
  did not evaluate `PRO` and every stage ran to `ITERMAX` (Owner decision
  2026-11-29, point B). Section 3a gives the rule that now produces
  `CONVERGED`.
- **Subcases keep the P-2b messages.** The order of the P-2b stop messages is
  kept: every trial vp/vs-invalid first, then the bounds reason. The three
  P-2b stop messages and the base message are unchanged in wording.
- **Behaviour.**
  - `OPT_LS_FAIL_NEXT_STAGE` = 0 (default): `STATIONARY`, `LINESEARCH_FAILED`
    and `NUMERICAL_ERROR` abort the run with the P-2b message, as at the base.
    With P-2c active the state is named before the abort.
  - `OPT_LS_FAIL_NEXT_STAGE` = 1: `STATIONARY` and `LINESEARCH_FAILED` end
    the stage. The model is restored to the last accepted model (no model
    file and no misfit row are written for the failed iteration) and the
    next stage starts from it. `NUMERICAL_ERROR` still aborts.
  - **Stage that fails in iteration 1 (review N5).** It has no model file
    of its own; "the last accepted model" is then the final model of the
    previous stage, or the start model if it is stage 1.
  - **Known behaviour (review N3).** The global iteration counter of the
    driver (`iter_true`) does not count a failed iteration. If stage 1
    fails in iteration 1, the next stage opens `misfit.log` anew ("w") and
    repeats the first-iteration block of the driver; the model is then the
    start model, so this has no effect on the numbers.
  - With P-2c active, the run ends with one summary line per stage. If a
    stage ended in `LINESEARCH_FAILED`, the run then ends with an error
    ("… stages ended in LINESEARCH_FAILED …; every model is written, but
    the run is not successful"), so a script never reads it as a success.
    `STATIONARY` is not a failure.
- **Not named.** Solver or device failures inside the forward or adjoint
  (for example a CUDA error) and consensus failures end the run through
  their own messages; they are not given a state.
- **Non-finite trial objective (limit, review M1; Owner decision
  2026-11-30 "Nachtrag so").** A trial whose objective is not finite is not
  accepted, as in P-2b, and the search halves α. If every trial ends that
  way, the stage end is `LINESEARCH_FAILED` / `armijo`, not
  `NUMERICAL_ERROR`; with record 137 = 1 the next stage then runs and the
  run ends with an error. This deviates from the task packet, which assigns
  non-finite values to `NUMERICAL_ERROR`; the code is not changed and the
  deviation is a stated limit of this package.

## 3a. Stage end by stagnation (`PRO`, PSV-PRO-01)

Owner decisions of 2026-12-16 (task packet points 1–3, E1–E4).

- **Rule.** After each accepted iteration k of a stage the exact path records
  J(k) and ends the stage if
  - `PRO` > 0 in this stage,
  - k > `MIN_ITER` and k ≥ 3,
  - J(k) and J(k−2) are recorded and finite, and J(k−2) ≠ 0, and
  - (J(k−2) − J(k)) / |J(k−2)| ≤ `PRO`.

  The model of iteration k stays accepted and written, its `misfit.log` row
  is written, and the next stage starts with iteration 1 and empty optimizer
  memory (L-BFGS pairs, initial-step history, bound residence). The state is
  `CONVERGED`; it is not a failure. Function
  `visco_psv_exact_pro_stagnated` (`src/PSV/visco_psv_exact_linesearch.c`).
- **Which J (E1).** J(k) is the objective over all shots of the model with
  which iteration k starts, the same number as column 5 of `misfit.log` and
  `base_objective` of the lifecycle report, as in the exact SH path. It does
  not depend on `TESTSHOT_*`, except in the single-shot, unfiltered,
  base-compatible case (one shot, `TIME_FILT` off, no data selection,
  `INV_STF` = 0), where the historical `TESTSHOT` selection still applies
  (`src/PSV/grad_obj_psv.c`). The rule therefore sees the step of iteration
  k one iteration later; a stage ends at most one iteration later than with
  the accepted trial objective.
- **Signed decrease (E2).** Any increase of J over two iterations ends the
  stage. The exact SH path and the historical PSV path use the absolute
  value; the shared helper `fwi_misfit_should_stop` is unchanged.
- **Switch (E3).** `PRO` ≤ 0 switches the rule off. There is no new input
  record; `PRO` is read per stage from the workflow file as before,
  `MIN_ITER` from the parameter file. The gradient-only branch is never
  subject to the rule.
- **At least three iterations.** The rule never acts before iteration 3,
  whatever `MIN_ITER` is. With `MIN_ITER` = m ≥ 3 the earliest end is after
  iteration m + 1. With `MIN_ITER` ≥ `ITERMAX` the rule never acts.
- **Order.** A failed line search ends the iteration before the rule and
  records no J(k). If the rule acts in iteration `ITERMAX`, the state is
  `CONVERGED`, not `MAX_ITERATIONS`. Every stage still ends at `ITERMAX` at
  the latest.
- **Source estimation (P-3c).** With `INV_STF` ≠ 0, J(k) contains the
  signal estimated in iteration k, as in the SH path.
- **Note for decks.** A deck with `PRO` > 0, `ITERMAX` ≥ 3 and `MIN_ITER` <
  `ITERMAX` in the exact path now ends stages early where J stagnates. Set
  `PRO` = 0 (or `MIN_ITER` ≥ `ITERMAX`) for a fixed number of iterations per
  stage. No deck or test in the repository is affected: every exact PSV case
  with `ITERMAX` ≥ 3 sets `PRO` = 0.

## 4. Output (with P-2c active, or with `PRO` > 0 for the stage lines)

- **PSV-PRO-01 (E4).** The stage-end line and the end-of-run summary below
  are also printed when `PRO` > 0 in the stage (summary: in some stage),
  with P-2c off, for every stage that ends regularly. `MAX_ITERATIONS` is
  then named as well. With P-2c off a failed line search still ends the
  whole run with the P-2b error, as before, and no `LINESEARCH_FAILED`
  stage line is printed (only record 137 = 1 turns it into a stage end).
  With `PRO` > 0
  the path also prints, per accepted iteration, `Exact PSV PRO rule: stage
  s iteration k J J(k) relative_decrease d PRO p MIN_ITER m stop 0|1`
  (`relative_decrease none` while the rule cannot be evaluated), and the
  lifecycle report has the key `pro_rule` (`pro`, `min_iter`, `objective`,
  `recorded`, `relative_decrease` or null, `converged`).

- stdout, per iteration: `Exact PSV line search: stage s iteration k
  alpha_start α₀ trials n trial_forwards f vpvs_rejected v`.
- stdout, at a stage end: `Exact PSV stage end: stage s iteration k state S
  subcase U`; at the end of the run: `Exact PSV stage summary: stage s state
  S subcase U` for every stage.
- lifecycle report, key `p2c`: `alpha_start`, `accepted_alpha`, `trials`,
  `trial_forwards`, `vpvs_rejected_trials`, `clamped_values` of the accepted
  trial, `max_relative_change` (largest |m_new − m|/|m| of a cell, vp and
  vs, executed step), `lbfgs_pairs_stored`, `lbfgs_pairs_skipped` and
  `lbfgs_fallbacks` (counts in the stage so far), and `stage_end` (state and
  subcase, or null).
- In an iteration that ends the stage without acceptance the report has
  `accepted_alpha` and `accepted_objective` null, `persisted_prefix` empty,
  `p2_first_trial_accepted` false.
- A stop in the direction builder (`all_blocked`, `no_descent` from g·p ≤ 0,
  `nonfinite`) and a zero or non-finite raw gradient abort before the
  lifecycle report of that iteration is written, unless record 137 = 1 lets
  the stage end. The state is then named on stdout only; the lifecycle file
  is that of the last accepted iteration. A failed line search (trials
  evaluated) is named in both, also when it aborts.
- **Identity.** With `OPT_ALPHA_ADAPT` = 0, `OPT_LS_FAIL_NEXT_STAGE` = 0
  and `PRO` ≤ 0 in every stage (PSV-PRO-01) nothing of the above is printed
  or written, and every output is
  byte-identical to the base `84c189f1` on CPU and CUDA: model and jacobian
  files, `misfit.log`, the lifecycle report and stdout, except for the
  wall-clock timings of the checkpoint report and of the program end, which
  differ between any two runs.

## 5. Evidence

- Rules: `tests/test_psv_p2c_linesearch_rules.py` drives
  `src/PSV/visco_psv_exact_linesearch.c` (with the unchanged SH rule linked
  in) through a C harness without wave propagation; expected values are
  written from this document.
- Driver: `tests/physics/test_psv_p2c_linesearch.py` (initial step against
  the rule, relation to the switch-off run, diagnostics against the written
  models, L-BFGS counts, `MAX_ITERATIONS`, `LINESEARCH_FAILED` with and
  without record 137, rejections including the SH path, MPI 2×1 and 1×2 and
  CUDA bitwise against CPU, identity with base binaries named by
  `DENISE_P2C_BASE_BINARY` and `DENISE_P2C_BASE_CUDA_BINARY`).
- Record 137 = 1 after accepted iterations
  (`test_record_137_continues_from_the_last_accepted_written_model`): stage
  1 fails after two accepted iterations; stage 2 starts from the written
  model of the last accepted iteration and is bitwise equal to a one-stage
  run started from that file (models, misfit rows, stage end); the run ends
  with an error. On this small deck stage 2 also fails later (each stage
  stalls after two accepted iterations); a continuation into a stage that
  reaches `MAX_ITERATIONS` is not shown in a full run.
- Not covered by a driver test: `STATIONARY`, `no_descent` and
  `NUMERICAL_ERROR` in a full run (the rules are covered by the harness, the
  P-2b stop paths by the P-2b tests). `armijo` occurs in the record-137
  tests.
- Gradient and J/Jᵀ are not affected: no operator, objective or gradient
  code is changed; the change acts between the direction and the stored
  model, and the identity test shows the unchanged path byte for byte.
