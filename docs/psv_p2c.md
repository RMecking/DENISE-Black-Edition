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
- The exact visco-SH FWI rejects record 137 ≠ 0 (as it rejects record 136);
  it keeps its own use of 130/131.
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
is no enlargement within an iteration (Owner decision). With `SCALEFAC` = 2
and factor 2 the trials of an adaptive iteration are a tail of the halving
sequence `EPS_SCALE`/2ᵏ. The adaptive run therefore accepts either the same
α as with the switch off, with fewer trial forwards, or a smaller one, when a
larger α of the full sequence would also have satisfied Armijo. Its use is
(i) fewer trial forwards when `EPS_SCALE` is set high and (ii) that
`STEPMAX` halvings reach smaller steps late in a stage. A larger step than
before arises only from a larger `EPS_SCALE` in the deck.

## 3. Named stage ends

States (`include/visco_psv_exact_linesearch.h`):

| State | Meaning |
| --- | --- |
| `MAX_ITERATIONS` | the last iteration (`ITERMAX`) of the stage was accepted |
| `STATIONARY` | stationary under the bounds: no valid trial changes the model (`no_step`), or every cell with a non-zero direction is blocked (`all_blocked`) |
| `LINESEARCH_FAILED` | `no_descent` (g·p ≤ 0, or g_rawᵀs ≥ 0 for every trial that changes the model), `armijo` (no trial satisfied Armijo), `vpvs` (every trial violates the vp/vs condition), `no_valid_trial` (every trial invalid for another reason) |
| `NUMERICAL_ERROR` | `nonfinite`: non-finite or zero raw gradient, masked direction or model maximum, joint ratio, or a NaN g·p |
| `CONVERGED` | reserved; not produced (below) |

- **`CONVERGED` is not produced.** The exact path does not evaluate `PRO`;
  every stage runs to `ITERMAX`. Making `PRO` effective would change
  existing decks and is a separate decision (Owner decision 2026-11-29,
  point B).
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
  - With P-2c active, the run ends with one summary line per stage. If a
    stage ended in `LINESEARCH_FAILED`, the run then ends with an error
    ("… stages ended in LINESEARCH_FAILED …; every model is written, but
    the run is not successful"), so a script never reads it as a success.
    `STATIONARY` is not a failure.
- **Not named.** Solver or device failures inside the forward or adjoint
  (for example a CUDA error) and consensus failures end the run through
  their own messages; they are not given a state.

## 4. Output (only with P-2c active; Owner decision 2026-11-29, point A)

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
- **Identity.** With `OPT_ALPHA_ADAPT` = 0 and `OPT_LS_FAIL_NEXT_STAGE` = 0
  nothing of the above is printed or written, and every output is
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
- Not covered by a driver test: `STATIONARY`, `no_descent`, `armijo` and
  `NUMERICAL_ERROR` in a full run (the rules are covered by the harness, the
  P-2b stop paths by the P-2b tests); continuation from a stage that ended
  in `LINESEARCH_FAILED` into a stage that then succeeds.
- Gradient and J/Jᵀ are not affected: no operator, objective or gradient
  code is changed; the change acts between the direction and the stored
  model, and the identity test shows the unchanged path byte for byte.
