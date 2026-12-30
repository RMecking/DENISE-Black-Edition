# P6-C1-GRADIENT-01: exact gradient of the elastic P/SV run over smooth topography

Status: stage 3, candidate. Base `cdc4956e650b8e3000f21dfae5c90353a9dd88fe`.
Sections 1-7 were written before the first line of program code and before any
program output; later additions are marked as such. The history cannot show
this order: contract and program entered the repository in one commit.
Owner decisions of 2026-12-24: the curvilinear grid of
`docs/p6_c1_vorwaerts_01_contract.md` (below: "forward contract") gets its own
discrete adjoint, for this operator only; scope, objective and limits as below.

## 1. Scope

With `PSV_TOPO_C1 = 1` the program now also accepts `MODE = 1`: objective,
gradient for Vp, Vs and rho on the Cartesian model grid, and the existing
optimization loop of the exact P/SV path (L-BFGS, bounds, line search, stage
control) for Vp and Vs. Elastic, FP64, serial per shot, CPU, FD4, buried
explosive sources, receivers in the ground, sponge, fixed terrain.

Forward operator, free surface, sponge and material map are those of the
forward contract, unchanged. `MODE = 0` and every run with `PSV_TOPO_C1 = 0`
stay bitwise those of the base.

Not in this package: inversion for rho, Q, a gradient with respect to the
terrain or the source signal, data filters, windows, weights or
normalization, surface sources or receivers, domain decomposition, shot
groups, CUDA, field data. The package does not close P-6. Since
P6-C1-OBERFLAECHE-01 receivers may lie on the surface, in the gradient as well:
`p6_c1_oberflaeche_01_contract.md`; so may force sources:
`p6_c1_oberflaeche_02_contract.md`. Since P6-C1-DATENWEG-01 the data can be filtered
and selected: `p6_c1_datenweg_01_contract.md`. Since P6-C1-GLAETTUNG-01 the search
direction can be smoothed: `p6_c1_glaettung_01_contract.md`.

No new input records. Record 202 keeps its number and range; 203-206 apply
unchanged.

## 2. Objective

`J = 1/2 sum r^2`, `r = d - d_obs`, over all shots, receivers, vx and vy and
the samples 2..NT. No factor DT; sample 1 is excluded, as on the existing
exact P/SV path. `d` are the unrounded FP64 samples of the forward run, `d_obs`
the FP32 samples of the SU files `<DATA_DIR>_x.su.shot<k>`,
`<DATA_DIR>_y.su.shot<k>`. The gradient is `dJ/d(cell value)` in the units of J per m/s and
per kg/m3, without area or time factors. Gradient runs and trial steps of the
line search use the same function.

## 3. Discrete chain

Notation of the forward contract; `W_v` = H for vx, Hh for vy; `W_s` = H for
sxx, syy, Hh for sxy; `J_g` the Jacobian of the grid at the field position.

Forward, step n: `v += b K s`; `s += C E v`; source on sxx, syy; sponge S on all
fields; `d_n = P v`. `b = DT/(rho_avg J_g)`; C holds `c11 = DT pi`,
`c12 = DT (pi - 2 mu)`, `c66 = DT mu_h`; `pi = rho Vp^2`, `mu = rho Vs^2`, `mu_h`
the harmonic mean of the four neighbours.

Transposed, n = NT..1, adjoint fields v*, s* zero at the end:

1. `v* += P^T r_n`
2. sponge (diagonal)
3. source: no model dependence
4. `G11 += sxx* exx + syy* eyy`, `G12 += sxx* eyy + syy* exx`, `G66 += sxy* gxy`;
   then `v* += E^T C s*`
5. `Gbx += vx* kx`, `Gby += vy* ky`; then `s* += K^T b v*`

with the force `k = K s` and the strain `e = E v` of forward step n.

On this grid `K^T = -J_g W_s E W_v^-1` and `E^T = -W_v K (J_g W_s)^-1` hold up to
rounding, including the surface, the lower edge and the truncated sides. With
`v^ = b v*/W_v` and `s^ = -C s*/(J_g W_s)` the reverse step is therefore

`v^ += b P^T r_n / W_v`; sponge; `v^ += b K s^`; `s^ += C E v^`

that is the unchanged forward kernels in the forward order. The sponge may be
exchanged with C because sxx and syy share their node.

From the coefficients to the model, at the nodes:

- `g_pi = DT (G11 + G12)`
- `g_mu = -2 DT G12 + sum over the c66 nodes using mu_k of G66 DT mu_h^2/(4 mu_k^2)`
- `g_r = - sum Gbx bx/(2 rho_x) - sum Gby by/(2 rho_y)` over the averages using rho_k
- `g_Vp = 2 rho Vp g_pi`, `g_Vs = 2 rho Vs g_mu`, `g_rho = Vp^2 g_pi + Vs^2 g_mu + g_r`

Where an average uses the same neighbour twice (surface row, lower edge, last
column), the transpose adds twice to it. Finally the transpose of the material map R: the
node value goes with the weights `1 - b` and `b` to the two model rows of the
same column. Cells above the surface are never reached: their gradient is
exactly zero. The weights depend on the terrain only, so the chain is smooth
in the model.

## 4. Storage

The reverse run needs exx, eyy, gxy, kx, ky of every step: five FP64 values per
grid node and step. NT is divided into about sqrt(NT) segments. The first
forward run keeps the five fields at the start of each segment and records
the last segment; the others are repeated from their checkpoint and recorded.
Each repetition must end bitwise at the next checkpoint, otherwise the
program aborts. Nothing is integrated backwards through the sponge.

- `DENISE_PSV_EXACT_SEGMENTS` (existing variable) overrides the number of
  segments, limited to 1..NT.
- Checkpoints plus records of one segment may take at most 8 GB
  (8e9 bytes) per process. More aborts before the first time step and names
  the need.

## 5. Connection to the optimization loop

- Fixed cells: cells above the surface and cells inside the sponge (sides and
  bottom, distance of the cell node to the edge smaller than the sponge
  width). They keep their start value bitwise, take no part in bounds, trial
  checks and in the maxima of the step scaling. The raw gradient output is
  not masked.
- The gradient of rho is computed and written; rho itself stays fixed.
- With L = 0 there are no Q fields. The report `<JACOBIAN>.active_fwi.json`
  keeps its layout and holds 0 for qp and qs; no Q model files are written.
- Time step rule: a start model above the admissible DT aborts as in the
  forward run. A trial model above it, or one without Vp > Vs > 0, is an
  invalid trial; the line search shortens the step.
- The rule "level surface one S wavelength before the sponge" is evaluated
  with the largest Vs of the start model during the whole run: the terrain is
  fixed, so a faster model must not end an inversion.
- All shots enter J and the gradient in every iteration.
- `DENISE_PSV_EXACT_VISCO_GRADIENT=1` writes the shot sum of the raw gradient to
  `<JACOBIAN>.raw.{vp,vs,rho}`, `DENISE_PSV_EXACT_DISTRIBUTED_GRADIENT_ONLY=1` ends
  an iteration after it, both as on the existing path.
- The report of section 5 of the forward contract is written to
  `<JACOBIAN>.topo_c1.shot<k>` by each gradient run, without energy lines.
- The residual traces of the existing path are not written.

Requirements with `PSV_TOPO_C1 = 1` and `MODE = 1`, in addition to section 2 of
the forward contract; each violation aborts with a message before the first
time step, none is ignored:

| Group | Required |
| --- | --- |
| data and objective | INV_STF 0, DATA_WEIGHT 0, NORMALIZE 0, N_ORDER 0, LNORM 2, GRAD_FORM 2, TIMELAPSE 0, GRAVITY 0, ROWI 0; TIME_FILT, TIMEWIN, OFFSET_MUTE, TRKILL and QUELLTYPB within the ranges of `p6_c1_datenweg_01_contract.md` (before that package 0, QUELLTYPB 1) |
| optimization | GRAD_METHOD 1, EPRECOND 0, MODEL_FILTER 0, GRAD_FILTER 0, SPATFILTER 0, 3 or 4 (`p6_c1_glaettung_01_contract.md`; before that package 0), OPT_PRECOND 0, INV_RHO_ITER and INV_QS_ITER above ITERMAX |
| computation | L 0, DTINV 1, NDT 1, NCOLORS 1 (one process), RUN_MULTIPLE_SHOTS 1 with more than one source, CPU backend |
| output | WRITE_STF 0, RTM_SHOT 0 (neither the source signal nor an image per shot is written), IDX 1 and IDY 1 (they would thin out the result models) |

Workflow parameters are checked for all stages before stage 1.

Added after the first program outputs, no limit concerned: GRAD_FILTER 0 in the
table, the sentence on the residual traces. Added after the independent review
of the first committed state: the row "output".

## 6. Test cases (fixed)

Common: 161 x 81 nodes, DH 0.5 m, DT 2.0e-4 s, 600 steps, Ricker 60 Hz,
strip 24 m, sponge 6 m with rate 700 1/s. Positions x as in the input files;
the depth z of a cell counts from the first model row. Model: Vp 520, Vs 300 m/s, rho 1800
kg/m3; from z = 10 m on Vp and Vs times 1.35, rho times 1.1; every cell and
class times `1 + 0.05 u`, u uniform in [-1, 1] (numpy `default_rng(20261224)`,
drawn as one array of shape (class Vp, Vs, rho; column; row)).

| | V: valley | S: one-sided ramp | E: flat |
| --- | --- | --- | --- |
| depth of the surface below the highest point | `6 exp(-(x-40)^2/72)` m | `3 (1 + tanh((x-40)/5))` m | 0 |
| largest slope | 31.2 degrees | 31.0 degrees | 0 |
| shots, foot / normal depth in m | 27 / 2.0; 43 / 1.5 | 30 / 2.0; 42 / 1.5 | as V |
| receivers, feet in m | 22, 31, 36, 40, 46, 55 | 22, 33, 37, 40, 44, 52 | as V |
| receivers, normal depths in m | 1.0 and 3.0 in turn | 1.0 and 3.0 in turn | as V |

Observed data: the same model with `1 + 0.03 u` (`default_rng(99)`) instead,
plus an inclusion `exp(-((x-40)^2 + (z-14)^2)/18)` times 0.2 for Vp and Vs and
0.1 for rho; traces rounded to FP32. A case is valid only if the residual
norm is at least 10 % of the norm of the observed data.

Perturbations: `dm = h m p`, p uniform in [0, 1] per cell and class
(`default_rng(seed)`, seeds 1, 2, 3, drawn as above), set to zero outside the region and class.
Cells above the surface belong to no region.

| Region | Cells |
| --- | --- |
| all | every cell |
| surface | the first cell of each column at or below the surface |
| strip | z < 24 m |
| edge | z within 1 m of 24 m |
| below | z > 24 m |
| near | within 1 m of a source or receiver |
| sponge | fixed cells of section 5 in the sponge |

Each region with each class alone; in addition region "all" with the three
classes together: 22 directions per seed and case.

Case V with receivers at the sponge (added after the independent review): the
receivers of V are replaced by (6.51, 4.0), (74.49, 4.0) and (30.3, 34.49) m,
0.01 m inside the admissible range, so that each interpolation reaches a node
in the sponge. Only this case notices if sponge and residual are exchanged in
the reverse run. Seed 1, directions "all" with the three classes together and
"sponge" with Vp and Vs. Checked as P3 (whole chain) and P9, limits unchanged.

## 7. Checks and limits (fixed before program outputs)

| No. | Check | Limit |
| --- | --- | --- |
| P1 | switch off against the base, whole existing selection | bitwise |
| P2 | MODE 0 with the switch against the base: SU and report files, cases V, S, E and two layers | bitwise |
| P3 | dot products: material map with averages; one time step; whole chain model to data | relative 1e-10 |
| P4 | gradient against central differences of J | order 1.9-2.1; best agreement 1e-6 (measure: section 8) |
| P5 | linearized data against central differences of the data, L2 over all traces | as P4, without the rounding term of section 8 |
| P6 | every region and class of section 6 alone | as P3 and P4 |
| P7 | cases V and S with two shots | as P3 and P4 |
| P8 | gradient above the surface; model above the surface and in the sponge after three iterations | exactly zero; bitwise unchanged |
| P9 | program against the independent Python reference, case V: J, and gradient as L2 per class | relative 1e-9 |
| P10 | every rejection of section 5 and the storage limit; 1, 7, the default and NT segments | abort with message; J and gradient bitwise equal |
| P11 | whole program run over FP32 files, case V | relative 1e-4 |
| P12 | J of the trial function at the unchanged model against J of the gradient run | bitwise |

Step widths: order from h = 8e-3, 4e-3, 2e-3, 1e-3, one value per halving; best
agreement over these and 1e-4, 1e-5. A pair counts for the order only if the
smaller error exceeds 1e-9. If no pair counts in a direction, only the best
agreement decides and the report names the direction.

P11: h = 1e-3 and 5e-4, region "all" with all classes, seed 1. The perturbation
is the difference of the stored FP32 models, the gradient the FP32 output file;
the ratio of `J(m+) - J(m-)` to `g . (m+ - m-)` is extrapolated
(`(4 q(h/2) - q(h))/3`) and compared with 1.

P3-P10 compare unrounded values read out by the test harness, which calls the
functions of the program with FP64 models. P9: the reference builds K^T and
E^T from the transposes of the single matrices and does not use the
identities of section 3; it shares the SBP table and the source signal rule
with the program. No new physical reference case is needed: the forward
operator does not change and was compared with SPECFEM2D in the forward
contract.

Limits are not changed after outputs. Section 8 corrects the measure of P4.

## 8. Correction of the measure of P4 (after the independent review)

Owner decision of 2026-12-24. Written after the outputs of the first committed
state were known and before any run with the new measure.

**Defect.** Section 7 does not say what the "best agreement" of P4 refers to.
The test divided the error of the central quotient `Q(h) = (J(m + h m p) -
J(m - h m p)) / 2h` by the derivative `g . m p` itself. If the contributions
of the cells cancel, this derivative is close to zero, while the rounding error
of `Q` stays that of `J`. In one of 198 directions (case V, seed 3, sponge, Vp;
derivative 8.3e-12, sum of the absolute contributions 1.0e-7) the result
therefore depends on the compiler: 8.7e-7 with -O2 and 1.03e-6, above the
limit, with -O3 -march=native. The absolute error, 7e-18, is as small as in the
other directions.

**Old measure.** `min over h of |Q(h) - g . m p| / |g . m p| <= 1e-6`.

**New measure.** For at least one of the six step widths

    |Q(h) - g . m p| <= 1e-6 |g . m p| + 10 eps |J(m)| / h,   eps = 2^-52.

The limit 1e-6 and the order criterion with its floor stay as they are; P5
keeps its measure, because the linearized data do not cancel.

**Reason for the rounding term.** `J` is summed over NT = 600 samples per
receiver. An addition changes the partial sum `s` by at most `eps s / 2`. For
errors of random sign in the 12 traces of two shots the sum has a standard
error of about `1.2 eps J`, the quotient of two such sums about
`1 eps J / h`; the bound for errors of one sign is about `300 eps J / h`. The
rounding of the time steps comes on top. The factor 10 lies between both and
is not fitted to measured values.

**Why this does not soften the other directions.** At h = 1e-5 the term is
`2.2e-10 J`. It exceeds `1e-6 |g . m p|` only if the derivative is below
`2.2e-4 J`; the larger the derivative, the smaller its share. Section 9 names
the number of directions concerned and shows that all others also meet the old
measure.

## 9. Result and verified range

The values of this section were obtained with the first boundary table of the
forward operator. Since P6-C1-RANDOPERATOR-01 the program uses another one; the
tests of this package were repeated with it, cases and limits unchanged
(forward contract, section 11, N9). P2 compares with the base before that
exchange and is evidence for that state only.

All checks of section 7 are met, P4 with the measure of section 8.

| No. | Result |
| --- | --- |
| P1 | all numerical results of the existing selection (without CUDA) bitwise equal. 14 cases of `test_legacy_elastic_input_preflight.py` failed on both sides while many tests ran at once; repeated alone all 133 cases passed on both sides with bitwise equal files; the cause was not proven |
| P2 | 24 of 24 files bitwise equal |
| P3 | one time step and material map at most 5e-14, whole chain at most 8e-13; receivers at the sponge at most 3e-16 |
| P4 | orders 1.997-2.025; error at most 0.23 of the admissible error |
| P5 | orders 1.997-2.000; best agreement at most 7.1e-9 |
| P6, P7 | contained in P3-P5: 198 directions, two shots |
| P8 | exactly zero; bitwise unchanged with five settings of direction, bounds, tapers and step scaling |
| P9 | J 2e-14, gradient at most 8e-14; receivers at the sponge at most 4e-14 |
| P10 | 35 rejections; J and gradient bitwise equal |
| P11 | 2e-9 |
| P12 | bitwise |

P1 was run with the first committed state. The later correction changes one of
339 object files, by the rejections in the row "output" of section 5; all other
checks were repeated with it.

**Measure of P4.** With -O2 all 198 directions also meet the old measure
(largest value 8.7e-7), with -O3 -march=native all but the one named in
section 8 (1.03e-6; 0.14 of the admissible error). The rounding term exceeds
`1e-6 |g . m p|` in 2 of 198 directions: V, seed 3, sponge, Vp and S, seed 2,
sponge, Vs. In the first of them the admissible error is 6e-17, that is 6e-10 of
the sum of the absolute contributions.

**Faults put in on purpose** (in copies, not part of the tests): weight of the
surface row at the receivers left out; last column of the density not counted
twice; shear modulus at the surface not counted twice; force product at the
wrong place in the step; sponge and residual exchanged. Each is found by at
least one of P3, P4 and the case with receivers at the sponge, the last one only
by this case.

**Verified range.** Models of 161 x 81 nodes, slopes up to 31 degrees, two
shots with six receivers, 600 steps, observed data from the same operator. The
checks show that the gradient fits the forward run. An inversion under
topography is the subject of section 10. Run time and storage at the size of a
field profile are not shown; physical correctness of the forward run is the
subject of the forward contract. Known behaviour:

- A start model outside the bounds aborts only after the first gradient run
  ("no strictly descending valid Trial"), as on the existing path.
- The rule for the level surface uses the lowest source frequency of all shots
  with MODE = 1, that of the single shot with MODE = 0. Since P6-C1-DATENWEG-01
  `FC_END` of every filtered stage counts as well with MODE = 1. An inversion can
  therefore reject a terrain that a forward run accepts.
- A gradient run takes about 3.2 times as long as a forward run (small model,
  one core).

## 10. Ladder case: inclusion under a valley

This case was computed with the first boundary table of the forward operator
(forward contract, section 11) and not repeated with the present one. With the
present table the check described under "Grid" gives 0.88 % at DH 0.4 m.

Added on 2026-12-25, after the run. Case, settings, measures and limits were
written down before the first run and not changed afterwards, except for the
grid, which was changed before any inversion (see "Grid"). Program: commit
`462442a33a1d2d96eea9f11bddfce72bd404fb9d`.

**Case.** x counts from the centre of the valley, z from the level surface down.

| | |
| --- | --- |
| terrain | `6 exp(-x^2/72)` m, slope up to 31 degrees |
| start model | Vp 520, Vs 300 m/s, rho 1800 kg/m3 |
| true model | start model times `1 + a exp(-(x^2 + (z-13)^2)/18)`, a = 0.2 for Vs, 0.1 for Vp, 0 for rho |
| grid | 625 x 273 nodes, DH 0.25 m, DT 1.25e-4 s, 3200 steps, strip 24 m, sponge 28 m with rate 698.4 1/s |
| shots | 9 explosions, feet from -40 to 40 m every 10 m, normal depth 2 m, Ricker 20 Hz |
| receivers | 41, feet from -40 to 40 m every 2 m, normal depth 1 m, vx and vy |
| observed data | same program, true model, half DH and half DT |
| inversion | Vp and Vs, one stage, ITERMAX 40, PRO 0.01 from iteration 10 on, L-BFGS with 5 pairs, OPT_STEP_SCALING 3, OPT_BOUNDS 1 with Vs 200-450 and Vp 400-650 m/s, OPT_ALPHA_ADAPT 1 with factor 2, EPS_SCALE 0.05, STEPMAX 10, OPT_LS_FAIL_NEXT_STAGE 1, SWS_TAPER_GRAD_TOPO 1 with length 3 m and floor 0.01, no source taper, no preconditioner |

Arm T knows the terrain. The control arm K inverts the same data with a level
surface, the same feet and the same normal depths; it has no limits.

**Measures.** Box: |x| <= 8 m, 7 m <= z <= 19 m. L1: J of the final model
divided by J of the start model. L2: RMS error of Vs in the box, final model
divided by start model. L3: distance from the true centre to the centroid of
those cells of the box whose change of Vs exceeds half of the largest change in
the box, weighted with the change.

| | Limit for T | T | K |
| --- | --- | --- | --- |
| L1 | 0.10 | 0.059 | 0.489 |
| L2 | 0.70 | 0.514 | 1.111 |
| L3 | 2 m | 1.54 m | 5.85 m, without meaning: largest increase 0.4 m/s |
| L2 for Vp | none | 0.892 | 1.039 |
| L3 for Vp | none | 4.90 m | 2.92 m, without meaning: largest increase 1.5 m/s |
| end | | 40 of 40 iterations | PRO criterion after 20 iterations |

Arm T meets all three limits. Arm K does not show the inclusion; it gets false
changes of Vs between -98 and +119 m/s within the uppermost 6 m. Its step search
was restricted from iteration 18 on, because one cell next to the middle source
had reached the lower limit of Vp/Vs, 2/sqrt(3); 0.489 is therefore not
necessarily the best value without terrain.

**Grid.** The case was first set up with DH 0.4 m. A check before the inversion
requires that J of the true model is at most 5 % of J of the start model; it
gave 18.9 %, and no inversion was run. Cause: the forward operator has a
spurious oscillation of vy at the free surface, in uniform ground from about
`0.0169 Vp / DH` on (forward contract, end of section 9), here 22 Hz, inside the
band of the source. DH 0.25 m was chosen after trial forward runs with the
middle shot, for which the check gave 0.3 %. The oscillation then starts at
35 Hz, still within the spectrum of the source, and the check with all shots
gives 0.28 %. The gradient is that of the discrete operator, this oscillation
included.

**What the case does not show.**

- L3 rests on 33 of 3185 cells. The largest change in the box, +73 m/s, is
  probably an imprint of the middle source 2 m below the bottom of the valley
  and raises the threshold.
- The inclusion is too weak: +29 instead of +51 m/s on average for |x| <= 2 m,
  11 m <= z <= 15 m; its part below 16 m is missing. Vp is hardly recovered.
- In the inclusion Vs differs between neighbouring cells by up to 8 m/s (true
  model: 3 m/s); the cause was not examined.
- The data are synthetic, without noise and attenuation, from the same program
  with the correct source signal; sources and receivers are buried. Nothing
  follows for field data or a poorer start model.
