# P6-C1-GLAETTUNG-01: smoothing of the search direction over topography

Status: integrated on 2026-12-30 (PR #211) with a limited claim (end of section 8). Independent review of commit
`2445ec41` on 2026-12-30: passed with two conditions on the text, no fault found that must
be fixed before a lock; afterwards only texts were changed. Base
`0dbe51893894e17bbeaae2f32965d275ede93fb8`.
Sections 1-6 were written before the first line of program code. Later additions
are marked as such.
Owner decisions of 2026-12-29 (E1-E7): smoothing acts on the search direction only;
Vp and Vs have a width of their own; `FC_END` is the reference frequency also without a
filter; edge treatment as on the exact SH path; only the topography path; ladder case
and limits of section 6; this package before parallel shots.

The operator S is that of `sh_spatfilter_01_contract.md` ("SH contract"), section 3. The
search direction is that of `psv_p2_search_direction.md`, `psv_p2b.md` and
`psv_opt_werkzeuge_01.md`. The forward run, its adjoint, the objective and the raw
gradient do not change.

## 1. Scope

With `PSV_TOPO_C1 = 1` and `MODE = 1` the workflow columns 14-16 (`SPATFILTER`,
`WD_DAMP`, `WD_DAMP1`) become valid per stage: 0 (off), 3 (one width per class) or 4
(width per cell). No new input record. With `SPATFILTER` 0 in every stage every output
is bitwise that of the base, and `WD_DAMP`/`WD_DAMP1` are not validated.

Not included: illumination preconditioner (`OPT_PRECOND` stays 0), a smoothing term in
the objective, a change of the depth weight, smoothing along the terrain instead of the
grid axes, CUDA, attenuation, density, the exact P/SV path over a level surface (it
behaves as before, whatever these columns hold).

## 2. Configuration (per stage, checked for all stages before stage 1)

- `SPATFILTER` in {0, 3, 4}.
- With 3 or 4: `WD_DAMP` finite and > 0; with 4 also `WD_DAMP1` finite and > 0;
  `FC_END` finite and > 0, also with `TIME_FILT` 0, where it only sets the width;
  `OPT_STEP_SCALING` != 0 (the direction builder must be active).
- Each violation aborts with a message that names the stage and the condition.
- `EPRECOND` stays 0.

## 3. The operator

M is the set of free cells of the topography path: not above the surface, not in the
sponge. For the class c in {Vp, Vs}: `S_c = K_c^T K_c`, K_c the Gaussian over M,
normalised per row, of the SH contract. Fixed cells do not enter and are exactly 0 in the
result. Widths of S_c in cells, frozen per stage, from the model at its start, v_c the
velocity of the class itself:

- `SPATFILTER` 3: `sigma_x = sigma_z = WD_DAMP * mean_M(v_c) / FC_END / 4 / DH`;
- `SPATFILTER` 4: `sigma_x = WD_DAMP * v_c / FC_END / 4 / DH`,
  `sigma_z = WD_DAMP1 * v_c / FC_END / 4 / DH` per cell, each at least 1.5 cells.

At the edge of M S has no unit gain (SH contract, sections 3 and 6); this stays so.

## 4. Where it acts

Notation as in the P-2 contracts: x = m / scale the scaled variable of the direction
(`OPT_STEP_SCALING` 3 and 4: the model at the start of the stage; 2: a constant per
class), D the diagonal weight (depth weight of record 142, or 1), Z the projection that
removes the cells blocked by their bounds, G the (tapered) gradient.

- Without L-BFGS, and as fallback:
  `u = scale * Z D^(1/2) S D^(1/2) Z (scale * G)` in place of
  `u = scale * Z D Z (scale * G)`. The step scaling that follows does not change.
- L-BFGS: the initial metric `H0 = gamma D` becomes `gamma D^(1/2) S D^(1/2)`, also in the
  product `y.H0 y` of gamma. Pairs, memory rules and Z before and after H do not change.
- Descent test of L-BFGS: the test with D and its inverse is replaced by the Euclidean
  `g.d > 1e-8 sqrt(g.g * d.d)` over the free entries, and the reported `descent` is
  `g.d / sqrt(g.g * d.d)`, as on the SH path. The test with the raw gradient stays.
- Log at the start of each smoothed stage: mode, widths, reference frequency and mean
  velocity per class.

## 5. Checks

Limits fixed before any program output. Case: valley "V" of the gradient contract
(161 x 81 cells, two shots), unless stated otherwise.

| No. | Check | Limit |
| --- | --- | --- |
| P1 | `SPATFILTER` 0 against the base program, three iterations: models, J, steps, diagnostic fields, for steepest descent and L-BFGS with bounds and depth weight; `SPATFILTER` 0 with other values of `WD_DAMP`/`WD_DAMP1` | bitwise |
| P2 | J and raw gradient of iteration 1 with `SPATFILTER` 3 and 4 against 0 | bitwise |
| P3 | S against an independent sum over the cells in Python on the mask of the valley, modes 3 and 4; step of iteration 1 of the program against the formula of section 4 with its own widths, `OPT_STEP_SCALING` 2, 3, 4, with and without depth weight | max abs difference <= 1e-5 x max abs reference |
| P4 | `<u, S v>` = `<S u, v>`; `<u, S u>` | relative <= 1e-5; >= 0 |
| P5 | fixed cells after three iterations with smoothing; other model values above the surface change nothing below it | bitwise |
| P6 | L-BFGS with S against an independent recursion with `H0 = D^(1/2) S D^(1/2)`: unit with a dense S per class, blocked cells and bound pairs; program over several iterations | unit: step <= 1e-6 x max abs, scalars <= 1e-6 relative; program: step <= 1e-4 x max abs |
| P7 | every inadmissible value of section 2, in the second stage, aborts before the first time step with its message | exact text |
| P8 | faults put in on purpose are found by P2-P7: K instead of K^T K; axes exchanged; mask forgotten; widths of Vp and Vs exchanged; weight D instead of D^(1/2) on one side; blocked cells not removed after S | every one |

The program part of P6 has the wider limit because its input fields are read from
FP32 files. The existing tests of gradient, adjoint, search direction and SH smoothing
run unchanged; only the two expected messages on `EPRECOND` and `SPATFILTER` in
`test_psv_topo_c1_gradient.py` change with section 2. There is no physical reference
case: wave equation, boundary and material do not change.

## 6. Ladder case

Case, start model, data, stages and settings are those of arm S in section 8 of
`p6_c1_datenweg_01_contract.md` (10 Hz, 18 Hz, no filter). Only the smoothing is new. Arm
S without smoothing is not computed again; P1 and its first iterations show that the
new program gives the same.

- **Main arm G:** `SPATFILTER` 3, `WD_DAMP` 0.5, reference frequency 20 Hz in the last
  stage. The value 0.5 comes from the SH ladder case and was not chosen on this case.
- **Side arm H:** the same with `WD_DAMP` 0.25. It only shows how much the result
  depends on the width; arm G alone decides on the benefit.

"Area" is that of M there: abs(x) <= 30 m, 1 to 15 m below the surface, 5285 cells.

| No. | Condition for arm G | Arm S, no smoothing | Limit |
| --- | --- | ---: | ---: |
| F1-F3 | as in section 8 there | met | as there |
| N1 | root mean square of the change of the Vs error between neighbouring cells, both directions together, pairs with both cells in the area | 3.79 m/s | <= 1.89 m/s |
| N2 | M(Vs) | 0.0394 | <= 0.0276 |
| N3 | M(Vp) | 0.0807 | <= 0.089 |
| N4 | mean Vs above 300 m/s within 2 m of the centre of the inclusion (true 53.8 m/s) | 51.4 m/s | >= 43 m/s |
| N5 | centre of the inclusion as there (true 0; 13 m) | 0.0; 12.9 m | at most 1 m off |

The benefit counts as shown only if N1-N5 are all met. The package does not depend on
it. Reported without a limit: J at the end, error by depth, number of iterations, arm H.
The run itself needs its own release.

Known before this case, and the reason for it: smoothing the end models of arms S and E
afterwards lowers M(Vs) to 0.009 and 0.010 (width 1.6 m). That uses the true model to
choose the width and says nothing about the fit to the data. The inclusion is a smooth
Gaussian; this favours smoothing.

**Check before the ladder case (reported, no limit).** J of the end model of arm S after
smoothing it like this, against J of that model itself, by forward runs.

## 7. Implementation and results of the checks

Written after the outputs, 2026-12-29. No limit was changed.

The operator is `src/SH/visco_sh_exact_spatfilter.c`, called unchanged, once per class. It
enters `src/PSV/visco_psv_exact_direction.c` (steepest descent, fallback) and, through
`metric_apply` of the request, `src/PSV/visco_psv_exact_lbfgs.c`. The rules of section 2 are
in `src/PSV/psv_topo_c1_fwi.c`. A later change of the SH file affects both paths.

Tests: `tests/physics/test_psv_topo_c1_smooth.py`, for the unit part of P6
`test_dense_symmetric_operator_in_the_initial_metric` in `tests/test_psv_p2_lbfgs.py`. The
reference (`tests/utilities/psv_topo_c1_smooth_case.py`) is written from this contract and
sums over all neighbours of a cell; the program filters in two passes.

| No. | Result |
| --- | --- |
| P1 | bitwise in six settings of three iterations each (steepest descent; L-BFGS with bounds and depth weight; source taper; `OPT_STEP_SCALING` 2 and 4; depth weight alone): models, diagnostic fields, report, J of every gradient and trial run. The base program is a build of `cbd04e40`, whose sources are those of the base |
| P2 | bitwise in seven settings |
| P3 | operator 3e-15 (mode 3) and 3e-8 (mode 4); step of the program at most 1.5e-7 (limit 1e-5) in seven settings; also with stages of different modes |
| P4 | at most 2e-14 (limit 1e-5); never negative |
| P5 | bitwise, modes 3 and 4, with and without L-BFGS and bounds |
| P6 | unit: within the limits; program: at most 1.3e-7 over five iterations (limit 1e-4), with 2300 to 3200 blocked cells per class |
| P7 | eleven cases, each with its message |
| P8 | every one found, by 4 to 10 tests each; eight faults, the six of section 5 (the weight on one side in the step and in L-BFGS separately) and gamma without S |

The exact P/SV path over a level surface uses the two changed files as well. Its 139 tests
of search direction, bounds, line search and tools were run with the base and with this
program: 9765 files, all results bitwise equal; run times, the checksum of the program and
messages of the MPI launcher after wanted aborts differ.

The checks found one fault in the program, now corrected: messages longer than
73 characters were cut off (P7). Added after the first outputs, no limit concerned: the
test with several stages (P3).

**Check before the ladder case.** Forward runs of the end models of section 8 of
`p6_c1_datenweg_01_contract.md`, change against the start model smoothed below the
surface with a Gaussian of the width given. The last two rows were added after the other
values were known; all without a limit.

| Model | Width | J 10 Hz | J 18 Hz | J no filter | M(Vs) | M(Vp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| start | - | 3.7e-6 | 6.9e-5 | 3.6e-4 | 1 | 1 |
| arm S | 0 | 2.7e-9 | 1.1e-8 | 6.6e-8 | 0.039 | 0.081 |
| arm S | 0.8 m | 5.9e-9 | 1.1e-7 | 8.6e-7 | 0.014 | 0.044 |
| arm S | 1.6 m | 1.3e-8 | 3.1e-7 | 2.5e-6 | 0.009 | 0.019 |
| arm E | 0 | 1.2e-8 | 2.2e-8 | 4.5e-8 | 0.077 | 0.152 |
| arm E | 1.6 m | 2.0e-8 | 2.9e-7 | 2.2e-6 | 0.010 | 0.089 |
| true model | 0.8 m | 3.6e-11 | 1.2e-9 | 6.6e-9 | 0.0002 | 0.0001 |
| true model | 1.6 m | 4.4e-10 | 1.4e-8 | 7.1e-8 | 0.003 | 0.001 |

- Smoothing an end model afterwards brings it closer to the true model and fits the data
  worse: 37 times J for arm S without a filter, from 0.02 % to 0.7 % of J of the start.
- This is not the price of a smooth model as such: the true model smoothed with the same
  width fits as well as arm S does. The rough parts of the end models therefore
  compensate for other errors of the same models. Which ones was not examined.
- Whether an inversion with a smoothed search direction finds a model that is smooth and
  fits is open; that is the question of the ladder case.

## 8. Result of the ladder case

Written after the outputs, 2026-12-30. Case, arms, measures and limits are those of
section 6; none was changed. Program: commit `aeb9b4363ac80d7859e77a95b8008ca1aa671458`,
built on a second computer, bitwise the program that was tested. One process per arm, both
side by side, 6.9 hours.

Before the arms: arm S without smoothing, first two iterations with the new program on that
computer: J, steps and models bitwise those of the earlier run. The input files of G and H
differ from those of arm S in the workflow file alone.

| | Limit | S, no smoothing | **G, `WD_DAMP` 0.5** | H, `WD_DAMP` 0.25 |
| --- | --- | ---: | ---: | ---: |
| F1, end | regular | met | met: 40, 40, 40 iterations | met: 40, 40, 40 iterations |
| F2, J end / start per stage | < 1 | met | met: 0.00081, 0.262, 0.378 | met: 0.00067, 0.266, 0.331 |
| F3, largest share of the limit | 1 | 0.08 | met: 0.08 | met: 0.08 |
| N1, roughness of the Vs error, m/s | 1.89 | 3.79 | **2.04, missed** | 2.26 |
| N2, M(Vs) | 0.0276 | 0.0394 | **0.0288, missed** | 0.0299 |
| N3, M(Vp) | 0.089 | 0.0807 | 0.0396, met | 0.0432 |
| N4, mean Vs above 300 in the centre, m/s (true 53.8) | >= 43 | 51.4 | 57.3, met | 54.4 |
| N5, centre, distance from the true one, m | 1 | 0.1 | 0.04, met | 0.07 |
| RMS error of Vs in the area, m/s | none | 7.0 | 6.0 | 6.1 |
| J without a filter at the end | none | 6.6e-8 | 8.9e-8 | 5.3e-8 |
| iterations | none | 98 | 120 | 120 |

**The function is shown (F1 to F3); the benefit is not shown by the limits fixed
before**, because N1 and N2 are missed. The roughness fell by 46 % (50 % were asked for) and
M(Vs) by 27 % (30 %). M(Vp) fell by half.

Looked at afterwards, no measure:

| | S | G | H |
| --- | ---: | ---: | ---: |
| after 98 iterations: roughness / M(Vs) / M(Vp) | 3.79 / 0.039 / 0.081 | 1.99 / 0.029 / 0.034 | 2.09 / 0.027 / 0.040 |
| largest change of Vs between neighbouring cells, m/s | 26 | 12 | 13 |
| RMS error of Vs, 0 to 1 m below the surface, m/s | 22.9 | 20.2 | 19.9 |
| 1 to 3 m | 15.0 | 12.1 | 12.4 |
| 3 to 15 m: roughness / M(Vs) | 2.56 / 0.0154 | 1.17 / 0.0137 | 1.35 / 0.0141 |
| 15 to 25 m | 3.6 | 5.3 | 4.4 |
| 25 to 35 m | 10.3 | 13.3 | 11.9 |

- 58 % of the square error of Vs in G and H in the area (1 to 15 m) still comes from 1 to 3 m
  below the surface; the uppermost metre is not part of the area (area named after the merge).
  The uppermost metre stays about 19 m/s too slow and the layer below too fast by about
  10 m/s. The depth taper of the gradient holds the uppermost metre, and S passes a uniform
  field there with a gain of only about 0.7 to 0.9 (section 3; added after the review).
  Whether either is the cause was not examined; the case does not separate them.
- The third stage of G ended at the largest number of iterations; J still fell by 1.6 %
  over the last two. M(Vs) was between 0.028 and 0.029 from iteration 98 on.
- The width matters little here: G is smoother, H fits the data better, the errors are alike.
- The outcome does not hang on the last iteration (added after the review): G and H meet all
  five limits together in none of their 120 iterations. The roughness of G was 1.78 m/s after
  the first stage, below the limit, and rose afterwards.

**What the case does not show.**

- Anything about `SPATFILTER` 4: G and H both use `SPATFILTER` 3.
- That smoothing helps by the measures fixed before. G alone decides, and it misses two of
  five limits.
- That smoothing improves the model everywhere: below 15 m the error of Vs is larger with
  smoothing, more so with the larger width.
- A better fit: G ends with a larger J than arm S, after more iterations.
- Sharp boundaries: the inclusion is smooth, which favours smoothing.
- Field data, a wrong source signal, noise on the traces used, attenuation.

**Claim** (added after the review). N1 and N2 miss their limits. The package therefore claims
only: `SPATFILTER` 3 and 4 are selectable per stage with `PSV_TOPO_C1 = 1`, are implemented as
in sections 2 to 4 and pass P1 to P8; with `SPATFILTER` 0 every output is that of the base. In
the ladder case `SPATFILTER` 3 runs through all stages (F1 to F3) and meets N3 to N5; its
benefit is not shown. `SPATFILTER` 4 has no ladder result; for it only the checks of section 5
apply.

Known and left as it is: a width that is far too large, from a very small `FC_END`, is
rejected only at the start of the stage concerned, with a message that does not name the
reason; and the general input log says "Gradients are smoothed" also on this path, where only
the search direction is.
