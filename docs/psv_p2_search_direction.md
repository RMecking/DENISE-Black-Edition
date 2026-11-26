# PSV-P-2 contract: search direction of the exact visco-PSV FWI

> P-2b (`docs/psv_p2b.md`) replaces the parameter section 4 and the taper
> rejections of section 5: the source taper is selected with the legacy
> records 74-77 (`SWS_TAPER_CIRCULAR_PER_SHOT`, `SRTSHAPE = 3`, `SRTRADIUS`,
> `FILTSIZE`); record 136 is `OPT_BOUNDS`.

Status: frozen before production code (2026-11-25). Base
`b687c9106020d898179d311292a9b3bd11b6e1b5`. Owner decisions of 2026-11-25
(thirteen items, section 7). Capability: source taper, illumination
preconditioner, update mask with maximum scaling and L-BFGS become selectable
in `denise` and `denise_cuda` for the exact FD4, L=1 visco-PSV FWI of
`docs/psv_multishot_01.md`. Demonstration: B3-S (diagnosis) and B3-S2
(qualification), criteria in `benchmarks/psv_p2_criteria.json`.

## 1. What changes and what does not

Only the construction of the search direction `p` between the summed gradient
and the unchanged line search changes. Unchanged: forward and adjoint
recurrences, CPML, material maps, objective J (E-7/E-14), residuals, the raw
per-shot and summed gradients, the FP32 shot summation, the trial `m - alpha*p`
with whole-trial rejection outside the bounds, the acceptance rule (first
alpha with J strictly below the base J, start `EPS_SCALE`, division by
`SCALEFAC`), model persistence and the lifecycle report.

**The operators below change the search direction, not the objective. The raw
exact gradient stays in its own fields, bitwise equal to the run with all
switches off, and remains the quantity tested against central differences.**

**Identity default.** With `OPT_STEP_SCALING = OPT_PRECOND = OPT_LBFGS =
OPT_TAPER_SRC = OPT_DIAG_OUT = 0` every output (models, J, alpha, logs,
reports) is bitwise identical to the base, on CPU and CUDA. The deliberate
exceptions are the new rejections of section 5 that also apply with all
switches off: `SWS_TAPER_*` non-zero, `OPT_STEP_SCALING` not in {0, 2},
`OPT_PRECOND` not in {0, 2}, `OPT_LBFGS`/`OPT_TAPER_SRC`/`OPT_DIAG_OUT` not
in {0, 1}, `OPT_WEIGHT_*` != 1, `OPT_ALPHA_ADAPT` != 0, `OPT_PRECOND_EPS`
outside (0, 1], `OPT_LBFGS_M` outside 1..20 and `OPT_TAPER_SRC_RADIUS` < `DH`.
Input files with such values ran in the base and are now rejected.

## 2. Notation

Classes c in {vp, vs, rho, qp, qs}. Arrays are local `[j][i]`, own cells only.
`g_{c,s}` is the FP32 physical gradient of shot s exactly as it is added to
the raw sum today; `g_c` the raw sum. `m_c` is the base model. Global grid
indices `(I, J)`, cell distance in metres uses `DH`.

- **Mask** `M`: 0 in the `FW` CPML cells at all four sides, 1 elsewhere
  (exactly 0.0f/1.0f).
- **Active set**: with any switch of this contract on, exactly {vp, vs} in
  every iteration (section 5).

## 3. Operators

### 3.1 Source taper (`OPT_TAPER_SRC = 1`, radius `R = OPT_TAPER_SRC_RADIUS`)

For shot s with source grid indices `(I_s, J_s)` as used by the forward
injection, `r = DH * sqrt((I-I_s)^2 + (J-J_s)^2)` and

    T_s = 0                       r = 0
    T_s = sin^2(pi r / (2 R))     0 < r < R
    T_s = 1                       r >= R

evaluated in double. The tapered sum is `G_c = sum_s (float)(T_s * g_{c,s})`,
accumulated in FP32 in ascending shot order starting from +0.0f, in fields
separate from the raw sum, by one host routine shared by CPU and CUDA. With
the taper off, `G_c = g_c` (the same values). The taper zone is
`Z = {cells with r < R for some shot}`.

### 3.2 Update mask and maximum scaling (`OPT_STEP_SCALING = 2`)

For a field `q_c` (3.3): `N_c = max_{M=1} |q_c|`, `r_c = max_{M=1} |m_c|`
(global, `MPI_MAX`), and

    p_c = (float)( M * q_c * r_c / N_c )     for active c, else 0.0f.

`N_c` must be finite and > 0 for every active class, otherwise the run aborts
collectively. `alpha` keeps its meaning: the largest masked change of each
active class is `alpha * r_c`. `OPT_STEP_SCALING = 0` is the base formula
(whole grid, no mask) and admits no other switch.

### 3.3 Illumination preconditioner (`OPT_PRECOND = 2`, `eps = OPT_PRECOND_EPS`)

- **Source energy.** During the gradient forward run of every shot (not in
  trial forwards, not in checkpoint replay), after each of the NT velocity
  updates, per own cell in double:
  `t = (double)vx*vx + (double)vy*vy; E_s += t;` with `E_s` zeroed at the
  start of shot s; after the shot, `E += E_s` in ascending shot order, `E`
  zeroed before each gradient evaluation. Squares of FP32 values are exact in
  double, so the result does not depend on FMA contraction; with this fixed
  order CPU and CUDA agree bitwise by construction.
- **Receiver term.** With the global receiver grid positions `(I_k, J_k)`,
  `k = 1..ntr_glob` in file order,
  `Rcv = sum_k 1 / sqrt((I-I_k)^2 + (J-J_k)^2 + 1)` in double, ascending k.
  It is the discrete form of the line integral used by legacy `EPRECOND = 3`,
  valid for buried receivers and softened by one grid step.
- `W = sqrt(E) * Rcv`; `W_max = max of W over cells with M = 1 outside Z`.
- `P = (float)(1 / (W + eps * W_max))` where M = 1, `P = 0.0f` elsewhere.
  Abort collectively if `W_max` is not finite and > 0 or P would overflow.
  Hence `0 < P <= 1/(eps*W_max)` on masked cells.
- `q_c = (float)((double)P * G_c)`. With the preconditioner off, `q_c = G_c`.

The preconditioned, scaled field `p` of 3.2 is the **fallback direction**.

### 3.4 L-BFGS (`OPT_LBFGS = 1`, memory `OPT_LBFGS_M`)

The algorithm is that of `docs/sh_lbfgs_01_contract.md`, section 3.3, with
these substitutions; the SH unit itself is not modified or linked.

- Classes: the active set {vp, vs}; entry set = masked cells x active classes;
  all weights 1.
- `sigma_c` = masked RMS of the base model at stage start, frozen per stage.
- Gradient entering pairs and the two-loop recursion: the tapered sum `G_c`
  (equal to the raw sum when the taper is off). Initial metric `D = P`
  (`D = 1` without preconditioner).
- **Review point.** With the taper on, `G` is not the gradient of J (each
  shot is weighted by its own taper). The curvature pairs then form a
  quasi-Newton approximation for the tapered field, not for the Hessian of J.
  The safeguard is the descent test on the raw gradient below.
- Guards as SH: pair stored only if `s.y > 1e-8 |s||y|`; memory cleared at
  every stage start and on a change of the active set.
- Descent guard: the direction is used only if the SH descent test passes
  and `sum_{M=1} g_c * d_c > 0` with the **raw** gradient `g`. If either
  fails, the memory is cleared and the fallback direction is used unchanged
  (action `sd_fallback`).
- Output scaling: one common factor,
  `kappa = 1 / max_c ( max_{M=1} |sigma_c d_c| / r_c )`,
  `p_c = (float)(M * sigma_c * kappa * d_c)`. The largest relative class
  change is `alpha`; the ratio between classes is the one L-BFGS chose.
- Sums are `MPI_SUM` reductions over `SHOT_COMM` in double.
- No L-BFGS state is persisted. A run restarted at a stage boundary from the
  persisted model is bitwise identical to the continuous run.

### 3.5 Descent and reporting

In every iteration the driver computes `gp = sum_c sum_cells g_c * p_c` with
the raw gradient (double, global). `gp > 0` is required (descent for the trial
`m - alpha*p`); otherwise the run aborts collectively before any trial. The
lifecycle report gains `gp`, the L-BFGS action, pair state, curvature and
`1/kappa`, and whether the first trial was accepted (cap `EPS_SCALE` binding).
With `OPT_DIAG_OUT = 1` the raw gradient, `G`, `E`, `P` and `p` are written
per iteration.

## 4. Parameters (`denise.inp`, positional records)

Records 123-133 keep their names and defaults. New optional records, assigned
directly after the last record of the base current at Content Lock
(136 and 137; 135 is `SH_EXACT_SEGMENTS` of SH-K-5):

| Name | Default | Meaning |
| --- | --- | --- |
| `OPT_TAPER_SRC` | 0 | 1: source taper of 3.1 |
| `OPT_TAPER_SRC_RADIUS` | 200.0 | R in metres |

The SH driver does not read the two new records; this is a documented
limitation, not a qualified SH setting.

## 5. Rejections (collective, before the first iteration, no model output)

In the exact visco-PSV FWI the rules of this section are checked for the
workflow rows of all stages, read silently, before stage 1 starts (Rev. 6/7);
a P-2 rejection in a later stage therefore also precedes every iteration and
every model output. Known limit (Owner variant A): the P-1 rules
(`EPRECOND`, data-operator and filter checks) stay per stage as in the base,
so a P-1 workflow error that occurs only in a later stage is still reported
after the earlier stages have run.

- as before: `GRAD_METHOD != 1`, `EPRECOND != 0` and the P-1 list;
- new, also with all `OPT_*` off: any of `SWS_TAPER_GRAD_VERT`,
  `SWS_TAPER_GRAD_HOR`, `SWS_TAPER_GRAD_SOURCES`,
  `SWS_TAPER_CIRCULAR_PER_SHOT`, `SWS_TAPER_FILE` non-zero (previously
  silently ignored);
- `OPT_STEP_SCALING` not in {0, 2}; `OPT_PRECOND` not in {0, 2};
  `OPT_LBFGS`, `OPT_TAPER_SRC`, `OPT_DIAG_OUT` not in {0, 1};
  `OPT_WEIGHT_*` != 1; `OPT_ALPHA_ADAPT` != 0;
- `OPT_PRECOND`, `OPT_LBFGS` or `OPT_TAPER_SRC` on with
  `OPT_STEP_SCALING != 2`;
- `OPT_PRECOND_EPS` not finite or outside (0, 1]; `OPT_LBFGS_M` outside
  1..20; `OPT_TAPER_SRC_RADIUS` not finite or < `DH`;
- with `OPT_STEP_SCALING = 2`: any stage in which vp and vs are not both
  active from its first iteration, or in which rho or Q becomes active;
- `OPT_PRECOND = 2` with `READREC = 2` (receivers varying per shot);
- `OPT_PRECOND = 2` without `OPT_TAPER_SRC = 1` (the reference maximum of
  decision 6 needs a taper zone);
- `OPT_LBFGS = 1` unless either both `OPT_TAPER_SRC = 0` and
  `OPT_PRECOND = 0`, or both `OPT_TAPER_SRC = 1` and `OPT_PRECOND = 2`
  (only the tested combinations).

## 6. Evidence required (details and thresholds in the criteria file)

Unit references independent of the implementation (Python, double) for 3.1 to
3.4; identity default; raw gradient bitwise unchanged with all switches on and
still passing the central-difference test, plus one gradient test at
Vs/Vp = 0.25; `gp > 0` and strictly decreasing J per accepted step; energy
free of trial and replay contributions; CPU/CUDA bitwise at equal
decomposition; MPI decompositions bitwise for taper, mask, P and the fallback
direction, 1e-6 relative for L-BFGS; dense-BFGS reference and every guard
triggered; stage restart bitwise; every rejection of section 5; a table
"setting -> qualified by test / rejected". No physical reference case is
required: operator, boundary, material and objective are unchanged.

## 7. Owner decisions (2026-11-25)

1 B3-S2 is the qualification case and a ladder step; B3-S is diagnosis, K4
reported with its unchanged 2 % threshold. 2 Grid 10 m, Vs floor 420 m/s
("derived from Marmousi2, with Vs floor"). 3 Start model B. 4 Acquisition,
duration, Q and density as B3-S; inversion lower Vs bound 350 m/s. 5 Round
ramp, 200 m, per shot before summation; receiver taper only after a comparison
measurement. 6 Source energy times receiver term, eps 0.005, reference maximum
outside CPML and taper zone. 7 Maximum per class with mask. 8 Memory 5, vp and
vs jointly, rho and Q fixed, everything else rejected, guards as SH.
9 Step rule unchanged. 10 `OPT_*` for PSV, new `OPT_TAPER_*`, `SWS_TAPER_*`
rejected. 11 Thresholds of the criteria file. 12 MPI tolerance 1e-6 for
L-BFGS. 13 Implementation, local tests and independent review released;
benchmark runs and publication are separate Owner releases.

Design choice made by NUMERICS within decisions 5 and 8, open to review:
L-BFGS works on the per-shot tapered sum (3.4) and is guarded by the raw
gradient; the alternative (raw gradient with a union taper in the metric)
would use a different taper than the steepest-descent arm.

## 8. Revision log

- Rev. 1 (2026-11-25): initial frozen contract (commit `fcb89ad`).
- Rev. 2 (2026-11-25), before any production code: section 3.4 states
  explicitly that the tapered sum is not a gradient of J and that the
  memory-clearing descent guard tests the raw gradient. No formula,
  parameter or threshold is changed.
- Rev. 3 (2026-11-25), implementation notes, no formula or threshold changed:
  `OPT_DIAG_OUT = 1` also requires `OPT_STEP_SCALING = 2` (one more
  rejection); the active set is fixed to {vp, vs} by section 5, so a change
  of the active set cannot occur and the driver aborts on any other set;
  the L-BFGS unit is `src/PSV/visco_psv_exact_lbfgs.c` with the report line
  `Exact PSV L-BFGS: stage .. iteration .. action ..` on stdout; diagnostics
  are `<JACOBIAN>_p2_stage_<s>_it_<k>.{grad,tapered,step}.{vp,vs}` and
  `.{energy,precond}.all`.
- Rev. 4 (2026-11-25): base moved to `b24161a1` (SH-K-5 merged, record 135
  `SH_EXACT_SEGMENTS`); records 136 and 137 confirmed. No other change.
- Rev. 5 (2026-11-25), after the independent diff review, no formula or
  threshold changed: section 3.3 states the summation order of `E` (per shot,
  then over shots), which the CUDA backend already used and the CPU now uses
  as well (review finding M1); section 1 lists all rejections that also
  apply with every switch off (finding N2).
- Rev. 6 (2026-11-25, superseded by Rev. 7 for the stage check), Owner
  decisions on review findings M2 and N1: only
  the tested combinations are admitted (`OPT_PRECOND = 2` needs
  `OPT_TAPER_SRC = 1`; `OPT_LBFGS = 1` with neither or both of taper and
  preconditioner); all workflow rows are checked before stage 1, which also
  moves the existing P-1 workflow rejections before stage 1. No formula or
  threshold changed. Criteria file rev. 2 (M3, H5) in
  `benchmarks/psv_p2_criteria.json`.
- Rev. 7 (2026-11-25), Owner decision on the N1 variant: only the rules of
  section 5 are checked before stage 1 (variant A); the P-1 rules stay per
  stage, which keeps the frozen P-1 second-stage guard test unchanged. The
  remaining limit is stated in section 5. Criteria file rev. 3 (R7, PRO = 0).
