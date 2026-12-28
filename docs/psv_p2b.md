# PSV-P-2b: joint scaling and bound handling of the exact visco-PSV FWI

Status: implementation of stage 1 of the P-2b task packet (2026-11-26),
with the corrections of the review of 2026-11-27.
Base: `modernization` `c76ce8ba`. This document supersedes the parameter
section (4) and parts of the rejection section (5) of
`docs/psv_p2_search_direction.md`. Everything else in that contract stays
in force: operators 3.1 to 3.4, the mask, the raw gradient and the identity
default.

**Capability.** The exact FD4, L=1 visco-PSV FWI for vp and vs can run with
source taper, illumination preconditioner, joint scaling, L-BFGS and a bound
treatment. With the bound treatment, single cells at a model bound no longer
end the run.

## 1. Interface (Owner decision D5)

| Record | Name | Values | Meaning |
| --- | --- | --- | --- |
| 74 | `SWS_TAPER_CIRCULAR_PER_SHOT` | 0, 1 | 1: source taper of P-2 3.1, per shot before the sum |
| 75 | `SRTSHAPE` | 3 | sin² taper of P-2 3.1 (on the exact path only 3) |
| 76 | `SRTRADIUS` | ≥ `DH` | taper radius R in metres |
| 77 | `FILTSIZE` | ≥ 0 | legacy meaning: cells within ±FILTSIZE of the source are set to 0 |
| 123 | `OPT_STEP_SCALING` | 0, 2, **3**, 4 | 3: joint scaling (section 2); 4: per-class scaling (`docs/psv_opt_werkzeuge_01.md`) |
| 136 | `OPT_BOUNDS` | **0**, 1 | 1: projected line search and L-BFGS with active bounds (sections 3, 4) |

- **Removed records.** The parked candidate's records 136/137
  (`OPT_TAPER_SRC`, `OPT_TAPER_SRC_RADIUS`) are gone; record 136 is now
  `OPT_BOUNDS`. It is optional like 134/135: if the record is absent,
  `OPT_BOUNDS` is 0.
- **Equivalence with the candidate.** With 74 = 1, 75 = 3, 76 = R and
  77 = 0, the taper equals that of the candidate bit for bit. The source
  cell is `iround(srcpos/DH)` in both programs.
- **Documentation sentence.** On the exact path the source taper shapes the
  field from which the search direction, the preconditioned direction and
  the L-BFGS start metric are built. The gradient is not modified: the
  curvature pairs, the descent test g_rawᵀs < 0 and the Armijo condition
  all use the raw gradient. On the legacy path, record 74 keeps its old
  meaning (it modifies the per-shot gradient); there `SRTSHAPE` must be 1
  or 2.
- **Rejections on the exact path.** They are collective, before the first
  iteration:
  - `SWS_TAPER_GRAD_VERT`, `SWS_TAPER_GRAD_HOR`, `SWS_TAPER_GRAD_SOURCES`
    or `SWS_TAPER_FILE` non-zero ("not implemented on the exact path");
  - 74 not in {0, 1};
  - 74 = 1 with `SRTSHAPE` ≠ 3, `SRTRADIUS` < `DH` or `FILTSIZE` < 0;
  - `OPT_STEP_SCALING` not in {0, 2, 3, 4} (4: per-class scaling,
    `docs/psv_opt_werkzeuge_01.md`);
  - `OPT_BOUNDS` not in {0, 1};
  - 74, `OPT_PRECOND`, `OPT_LBFGS`, `OPT_DIAG_OUT` or `OPT_BOUNDS` on while
    `OPT_STEP_SCALING` is not 2, 3 or 4.

  The tested combinations of P-2 apply unchanged, with 74 in place of
  `OPT_TAPER_SRC`.
- **Rejections on other paths.** The exact visco-SH FWI rejects 74 and
  `OPT_STEP_SCALING` = 3. It accepts `OPT_BOUNDS` = 1 for Vs alone, under the
  conditions of `docs/sh_schranken_01_contract.md` (until SH-SCHRANKEN-01 it
  rejected `OPT_BOUNDS` ≠ 0). The
  legacy per-shot taper (74 outside the exact visco-PSV path) rejects
  `SRTSHAPE` = 3; its message names the two paths where sin² exists.
- **Same records, different taper rules (SH and PSV).** The exact visco-SH
  FWI also uses `SRTSHAPE` = 3, `SRTRADIUS` and `FILTSIZE`, with the same
  formula T = sin²(πr/2R), T = 0 within ±`FILTSIZE` and the same source
  cell. It switches the taper with record 73, takes the minimum over the
  shots, keeps cells with T = 0 fixed (a mask) and applies T as a metric
  factor. The PSV path switches it with record 74, applies it per shot
  before the sum, and T = 0 only sets the direction field to zero; there
  is no mask, and with L-BFGS H can still move a source cell. Each path
  rejects the other's switch, but the same parameter file does not mean
  the same in both.

## 2. Joint scaling (`OPT_STEP_SCALING = 3`, P-2b.1)

Two things are kept separate.

- **Parameter scaling.** The variables are x = m / m_s per cell. m_s is the
  model at the start of the stage and stays fixed within the stage. The
  fallback direction is u_c = M · m_s,c² · (P · q_c), where q is the
  tapered sum (or the raw sum without the taper) and P is the
  preconditioner (or 1). In L-BFGS the entry scale is m_s instead of the
  class RMS σ_c.
- **Step limitation.** There is one common factor over both classes, chosen
  so that max_c max|u_c| / modelmax_c = 1; this is the κ rule of L-BFGS.
  With α = `EPS_SCALE`, at most this fraction of the class maximum changes
  in the class with the largest change. This is **not** a strict cell-wise
  bound on the relative change.

`OPT_STEP_SCALING = 2` (maximum per class) is unchanged.

## 3. Projected line search (`OPT_BOUNDS = 1`, P-2b.2)

The trial is m_trial = Π(m_k − α·p_k), where Π clamps vp and vs cell by cell
to [`VPLOWERLIM`, `VPUPPERLIM`] and [`VSLOWERLIM`, `VSUPPERLIM`]. The
executed step is s = m_trial − m_k, computed from the FP32 trial model that
is evaluated and, on acceptance, stored.

- **Further checks.** After the projection, the remaining checks of the
  base apply unchanged: finiteness, the rho bounds, Q > 0 and the Q bounds.
  A violation still makes the trial invalid.
- **vp/vs condition (H-1, Owner decision 2026-11-27, threshold 2/√3 ≈ 1.155).**
  After the projection, every cell of the trial must satisfy vp > 0,
  vs > 0 and vp/vs > 2/√3 (strict), that is K = ρ(vp² − 4/3·vs²) > 0. A
  violation in one cell on one rank makes the trial invalid on all ranks
  (collective decision over the shot communicator): no forward run, α is
  halved, as for the rho and Q checks. Objective, projection, pair formation
  and optimizer are unchanged; nothing is projected onto the coupled set.
  The condition is checked on the FP32 values that would be stored,
  converted to double and compared as 3·vp² > 4·vs²; the squares of FP32
  values are exact in double, so the comparison has no rounding. The
  threshold is held once, in `include/visco_psv_exact_bounds.h`, as the
  square of the ratio (4/3).
- **Start model (Owner decision 2026-11-28).** With `OPT_BOUNDS` = 1 the
  start model is checked before stage 1 with the same rule and on the same
  cells as the trials: all cells of every rank, the CPML frame included.
  The decision is collective. A violation rejects the run before stage 1;
  the message gives the number of violating cells, how many of them have
  vs = 0, and the first violating cell (global index (gj − 1)·NXG + (gi − 1)
  with gi, gj, vp and vs). With `OPT_BOUNDS` = 0 nothing is checked.
- **Known limits.**
  - Models with vs = 0 (water, acoustic cells) cannot be inverted with
    `OPT_BOUNDS` = 1; they are rejected before stage 1. How such models are
    treated is decided when a PSV inversion with water is due.
  - Lower bounds of 0 in a deck (`VPLOWERLIM`, `VSLOWERLIM`) are not
    changed by the code. A trial projected onto vp = 0 or vs = 0 is invalid.
    Meaningful lower bounds belong in the criteria file of the respective
    run.
- **Acceptance.** A trial is accepted if g_rawᵀs < 0 and
  J(m_trial) ≤ J(m_k) + c₁ · g_rawᵀs, with c₁ = 10⁻⁴ (constant).
- **Initial step.** Here every iteration starts at α = `EPS_SCALE` and the
  search only halves. `docs/psv_p2c.md` (PSV-P-2c) adds the adaptive
  initial step (records 130/131) and named stage ends (record 137).
- **Trials without a forward run.** A trial that changes nothing (s = 0) is
  not a step. A trial with g_rawᵀs ≥ 0 (or not finite) does not descend.
  Neither is evaluated; the search halves α and continues.
- **Stops.** The three reasons are reported separately:
  - "stationary under the bounds": every valid trial had s = 0;
  - "no descent direction": g_rawᵀs ≥ 0 for every valid trial with s ≠ 0;
  - "no trial satisfied the Armijo condition".

  If every trial violates the vp/vs condition, the run stops with its own
  message ("every trial violates the vp/vs condition") and the number of
  trials. If no trial is valid for other reasons, the base message is kept.
- **Report.** The lifecycle JSON gets `p2b_projected_line_search` with
  `armijo_c1` and, per trial, the global g_rawᵀs, the number of changed
  cells, the number of clamped values and `vpvs_violation`, and the number
  of trials rejected by the vp/vs condition (`vpvs_rejected_trials`).
  g_raw is the raw gradient of the active classes; the sums are reduced
  over the shot communicator.
- **Unit.** The rules (projection, trial outcome, Armijo, stop reason,
  blocked cell, vp/vs condition) are pure functions in `src/PSV/visco_psv_exact_bounds.c`.
  `tests/test_psv_p2b_bounds_rules.py` drives them through a C harness
  without wave propagation.

## 4. Active bounds in the direction (`OPT_BOUNDS = 1`, P-2b.3)

- **Blocked cells.** A cell is blocked for a class (vp or vs) if its base
  value lies at the lower bound (m ≤ low) with g_raw > 0, or at the upper
  bound (m ≥ high) with g_raw < 0. The step is −α·p with p along the
  gradient, so these are the cells the step would push out of the box. The
  set is recomputed in every iteration from the base model and the raw
  gradient. A cell whose gradient turns inward is free again.
- **Fallback direction.** The blocked cells are set to zero in the field the
  direction is built from (after the preconditioner); the class maximum
  and the joint ratio of section 2 are taken over that field. A class in
  which every cell with a non-zero field is blocked gets no step. If no
  class has a step, the run stops with "stationary under the bounds". This
  holds with and without L-BFGS.
- **Two fields.** The blocking rule uses the sign of the raw gradient; the
  direction is built from the tapered and preconditioned field. In the
  taper zones the two signs can differ. A free cell at a bound can then
  point outward; the projection gives s = 0 there (it counts as clamped),
  so the blocked count underestimates the cells that actually stay put.
- **Normalisation over the free cells.** The class maximum and the joint
  factor are taken after the blocked cells are removed. If the former
  maximum sat in a blocked cell, the step of the free cells is larger at
  the same `EPS_SCALE`; this matters when runs are compared.
- **L-BFGS (`OPT_LBFGS = 1`).** With Z the projection onto the free
  entries, the direction is d = Z·H·Z·g_x: q = 0 on blocked entries
  before the two-loop recursion, r = 0 after it. The descent tests and
  κ use the free entries only. The unit takes the blocked fields as
  `blocked[]` in its request; NULL keeps the P-2 behaviour.
- **Curvature pairs.** They are formed in the scaled space from the
  executed step and the raw gradient (`raw_pairs`):
  - s_k = S⁻¹(m_{k+1} − m_k), m_{k+1} being the stored projected trial;
  - y_k = S(g_raw,k+1 − g_raw,k).

  The taper and the preconditioner act only on the input of the recursion
  and on the start metric H₀ = γ·P, not on y_k. Pairs with too little
  positive curvature are discarded.
- **Memory (D2 (ii)).** Pairs are kept when the set of blocked cells
  changes. The memory is cleared only by the descent-guard fallback; the
  fallback direction is then the one above. The number of fallbacks in the
  stage and the number of blocked entries are reported (stdout line
  "Exact PSV L-BFGS bounds", lifecycle `p2b_lbfgs_bounds`). The blocked
  entries are counted in the recursion only, so the line shows 0 in an
  iteration without pairs; the diagnostics of section 5 count the cells.
- **MPI and CUDA.** The projected search without L-BFGS is byte-identical
  on every layout (cell-local operations and maxima). With L-BFGS the
  tests allow 1e-6 of the field maximum between layouts, a margin for a
  changed summation order of the inner products. Measured on the test
  grid (3 iterations, 2×1 and 1×2 against 1×1, and CUDA against CPU) the
  difference is 0; bitwise equality is not guaranteed on larger grids. The
  margin is not widened.

## 5. Diagnostics (D3)

With `OPT_BOUNDS = 1` and `OPT_DIAG_OUT = 1`, each iteration reports on
stdout ("Exact PSV bounds", "Exact PSV update energy", "Exact PSV vp/vs
check" with the number of trials rejected by the vp/vs condition) and in the
lifecycle report (`p2b_diagnostics`):

- per class and bound: the number of cells at the bound and of blocked
  cells, and the first blocked cell as the global index
  (gj − 1)·NXG + (gi − 1), or −1;
- the longest residence of a cell at a bound: consecutive iterations of
  the stage in which the base value of the cell lay at a bound;
- the update energy ‖s‖² = Σ (Δvp² + Δvs²) of the executed step and its
  shares in the source zone and the receiver zone. A zone holds the cells
  at a distance below `SRTRADIUS` from a source (`srcpos`) or from a
  receiver grid point (`recpos`·DH); with `SRTRADIUS` = 0 both are empty.

With `OPT_BOUNDS = 0` none of this is computed and every output of the
program stays byte-identical. There is no receiver taper.
