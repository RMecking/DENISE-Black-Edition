# PSV-OPT-WERKZEUGE-01: optimizer tools of the exact visco-PSV FWI

Status: stage 2 (implementation), local branch `claude/psv-opt-werkzeuge-01`
on `modernization` a3d1a36b.  Owner acceptance of the stage-1 proposal on
2026-12-11 ("Ja alle umsetzen"): all four tools W1-W4, with the interface
change below.  No run of stage 3 is part of this document.

## 1. Principle

All four tools act between the summed raw gradient and the line search of the
exact visco-PSV path (docs/psv_p2_search_direction.md, docs/psv_p2b.md,
docs/psv_p2c.md).  W1 and W2 are positive diagonal weights of the search
metric, W4 is a step limit, W3 changes the choice of the step length.  The
objective, the raw gradient (`gradient.raw.*`, `*.grad.*`), the forward and
adjoint kernels, the SH path and the legacy paths are not changed.  With every
new record at 0 and `OPT_STEP_SCALING` != 4 the program is byte-identical to
the base (section 7).

With L-BFGS (`OPT_LBFGS = 1`) the weights enter the initial metric
H0 = gamma * P * W; the pairs stay as in P-2/P-2b (raw or tapered gradient).

## 2. Interface (records)

| Record | Name | PSV meaning | Values |
|---|---|---|---|
| 123 | `OPT_STEP_SCALING` | new value 4 = W4 | 0, 2, 3, **4** |
| 138 | `OPT_PRECOND_REC_TERM` | W2: receiver term of `OPT_PRECOND = 2` | 0 = receiver sum (P-2), 1 = receiver sum (SH meaning, identical to 0 on PSV), **2 = receiver-line term** |
| 139-140 | `SWS_TAPER_GRAD_RECEIVERS`, `RECTAPER_RADIUS` | not qualified on PSV | must be 0 |
| 141 | `RECTAPER_FLOOR` | W1: floor f of the zone below the top of the solid (SH meaning) | 0 < f < 1 with record 142 = 1, else 0 |
| 142 | `SWS_TAPER_GRAD_TOPO` | W1 switch | 0, 1 |
| 143 | `TOPOTAPER_LENGTH` | W1: zone length L (m) | >= DH with record 142 = 1, else 0 |
| 144 | `TOPOTAPER_EXP` | W1: exponent p of the depth gain | >= 0 (0 = no gain) with record 142 = 1, else 0 |
| 145 | `TOPOTAPER_CLIP` | W1: clip depth of the gain (m) | >= L for p > 0; 0 for p = 0 |
| 199 | `OPT_LS_PARABOLA` | W3 switch | 0, 1 |

Records 196-198 are not used (198 stays reserved for FWI-OBJECTIVE-ONLY-01);
a deck that sets 199 needs lines up to 198.  Records 141 and 143-145 have the
meaning of SH-PRECOND-TOPO-01 (docs/sh_precond_topo_01_contract.md 5/5a); on
PSV they are rejected while record 142 is 0, and the clip must be 0 when the
exponent is 0 (an unused value is not silently ignored).

For the exact P/SV FWI this document takes precedence over the frozen
SH-PRECOND-TOPO-01 contract: its sentence that the exact P/SV FWI rejects
records 138-145 describes the state before PSV-OPT-WERKZEUGE-01 and is left
unchanged because that file is frozen.

Value 2 of record 138 is new; on SH the receiver-line term is value 0
(SH-PRECOND-01), the receiver sum value 1.  On PSV value 0 keeps the P-2 term,
so the line term needs its own value.

Further rules (collective configuration aborts before stage 1):

* W1 requires `OPT_STEP_SCALING` = 2, 3 or 4.
* Record 138 != 0 requires `OPT_PRECOND = 2`; value 2 requires at least two
  distinct receiver columns.
* W3 requires `OPT_BOUNDS = 1` (projected line search).
* `OPT_STEP_SCALING = 4`, record 138 != 0, record 142 = 1 and record 199 = 1
  are rejected on the CUDA backend (`DENISE_PSV_BACKEND=cuda`): the CUDA code
  is not changed and the tools are not qualified there.

Limit of the parser (independent audit 16): `read_par.c` reads record 199
for every physics, but only the exact P/SV FWI checks and uses it.  On the
SH path (and on the historical P/SV and acoustic paths) a deck with record
199 = 1 runs without a message; it does not enable W3 and does not change the
line searches those paths already have.  The rules
above therefore hold only where the exact P/SV FWI is active; no global
contract for record 199 is claimed.

## 3. W1: depth weight below the top of the solid

For every column the top is the first row with update mask 1 (below the fluid
rows with record 184, below the CPML frame without free surface, row 1 with a
free surface).  With z = DH * max(0, J - J_top):

    T(z) = f + (1 - f) sin^2(pi z / (2 L))  for z < L,   1 for z >= L
    G(z) = 1 for z <= L,   (min(z, clip) / L)^p below;   G = 1 for p = 0
    W    = (float)((double)(float)T * (double)(float)G)

as the SH taper and gain.  The zone directly below the top of the solid is
damped (W(0) = f > 0), not masked; the legacy B3 arm (`taper_grad.c` mode 2)
sets it to 0 and multiplies by z^2 without normalisation, which is why the
legacy record `SWS_TAPER_GRAD_HOR` stays rejected.  The field is built once
per run (column tops collective over `SHOT_COMM`).

Steepest descent: q_c <- (float)((double)W * (double)q_c) after the
preconditioner and before the bound projection and the scaling.  L-BFGS: the
metric is (float)((double)P * (double)W), or W without preconditioner.

Diagnostics (`OPT_DIAG_OUT = 1`): `*_p2_stage_S_it_K.topo.all`; one log line
`Exact PSV depth weight: ...`.

## 4. W2: receiver-line term

With record 138 = 2 the receiver term of the illumination preconditioner
(docs/psv_p2_search_direction.md 3.3) is

    R(I, J) = (float)(asinh((x_max - I) / J) - asinh((x_min - I) / J))

in global grid cells, x_min/x_max the smallest and largest receiver column
(SH-PRECOND-01 mode 2, the structure of legacy `EPRECOND = 3`).  It replaces
the receiver sum in W = sqrt(E) R; everything else of P is unchanged
(after the sum over shots, epsilon times W_max outside the source-taper
zone).  Log line `Exact PSV receiver term: OPT_PRECOND_REC_TERM 2 (line) ...`.

## 5. W3: parabolic line search

Record 199 = 1 replaces the stop at the first accepted trial of the projected
line search (P-2b) by the rules below; trial construction, projection, vp/vs
check, descent check and the Armijo acceptance of every trial are unchanged.
Let J0 be the base objective and s = `SCALEFAC` (> 1, else 2).

* BACKTRACK (start): not accepted -> next alpha = alpha / s (the P-2b rule).
  Accepted as the first trial -> ENLARGE, next alpha = alpha * s.  Accepted
  after a rejected trial with an objective -> vertex of the parabola through
  (0, J0), (alpha, J), (previous alpha, previous J) -> PARABOLA; else end.
* ENLARGE: accepted and J below the best accepted J -> next alpha = alpha * s.
  Otherwise, if this trial has an objective: vertex through (trial before the
  best, or (0, J0)), best trial, this trial -> PARABOLA; else end.
* PARABOLA: the vertex trial runs, then the search ends.

The vertex is used only if the parabola is convex, the vertex lies strictly
inside the bracket and differs from its three abscissae by more than
1e-6 * the middle abscissa; it is rounded to binary32 like every other trial
step.  The objective is not bitwise across decompositions in y (order of the
residual sum, already on the base); the rounding makes an equal vertex step
there very likely, but does not guarantee it.  Bitwise equality of W3 across
decompositions is an observation on the tested cases (section 7), not a
property of the rule.  The number of trials stays bounded by
`STEPMAX` + 1.  The step taken is the accepted trial with the smallest
objective (the first on ties); its model is rebuilt from the base with the
same rule.  If no trial is accepted, the P-2b/P-2c failure handling applies.
`OPT_ALPHA_ADAPT` keeps its meaning (the start is at most `EPS_SCALE`).

Lifecycle report: `"w3_parabola": {"trials", "selected_trial",
"vertex_trial", "enlargement_factor"}`; every trial keeps its own
`"accepted"` flag.  `"vertex_trial"` is 0 if no vertex trial ran, also when
the trial budget ended the search before it.  Log line `Exact PSV parabolic line search: ...`.

## 6. W4: per-class step scaling

`OPT_STEP_SCALING = 4` is the local parameter scaling of value 3
(u_c = M m_s,c^2 (P q_c), m_s the model at the stage start) with one factor
per class: u_c / r_c with r_c = max |u_c| / modelmax_c, so that each class
reaches 1 (legacy `calc_mat_change_test_PSV` scales each class by itself).
A class whose field is zero everywhere keeps its zero direction.  Lifecycle
report `"w4_class_ratio"`.

With L-BFGS the quasi-Newton direction r of P-2 is scaled per class,
step_c = sigma_c kappa_c r_c with kappa_c = 1 / max |sigma_c r_c| / modelmax_c;
the direction is used only if sum_c kappa_c * (raw_c . sigma_c r_c) > 0,
otherwise the descent-guard fallback of P-2b applies (memory cleared).
Lifecycle report `"w4_lbfgs_kappa"`, log line `Exact PSV L-BFGS per-class
scaling: ...`.

## 7. Evidence (stage 2)

Tests: `tests/test_psv_opt_werkzeuge_01_rules.py` (pure helpers through a C
harness: W1 weight, W2 term, parabola on analytic quadratics, W3 rules) and
`tests/physics/test_psv_opt_werkzeuge_01.py` (driver level on the P-2
experiment):

* "aus": every new record at 0 is byte-identical to the deck without the
  records (lifecycle, misfit, model, raw gradient, all diagnostic fields), and
  against the base binary on the active P-2 path (optional, with
  `DENISE_OPT_BASE_BINARY`);
* raw gradient and `*.grad.*` unchanged with every tool;
* W1 weight field against the closed form; direction against the closed form
  (steepest descent) and against the independent recursive-BFGS reference
  (L-BFGS);
* W2 preconditioner against the closed form; record 138 = 1 byte-identical to 0;
* W4 direction against the closed form; per-class L-BFGS against the reference;
* W3 trial sequence replayed independently, selected trial and persisted model;
* all tools together: 1x1 against 2x1, 1x2 and 2x2 byte-identical;
* W3 report when the trial budget ends before the vertex trial;
* rejections of every inadmissible setting, including each tool on the CUDA
  backend.

Changed existing tests (interface change accepted by the Owner):
`tests/physics/test_sh_precond_topo_01_psv_guard.py` (139-140 still rejected,
141/143-145 rejected without record 142) and the `OPT_STEP_SCALING` rows of
the rejection table in `tests/physics/test_psv_p2_search_direction.py`.
