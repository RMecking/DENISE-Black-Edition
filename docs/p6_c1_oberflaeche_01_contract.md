# P6-C1-OBERFLAECHE-01: receivers at the terrain surface on the curvilinear grid

Status: stage 2a (receivers), candidate, checks of section 5 done, reviewed
independently; the small corrections made after the review are marked. Base
`4dcfeb98f820b84503e3fd3d3701256bc2d330dc`.
Sections 1-6 were written before the first line of program code and before any
program output; later additions are marked as such.
Owner decisions of 2026-12-26: the operator family of `PSV_TOPO_C1 = 1` is
extended by receivers at the surface, for this package only; a surface receiver
records the particle velocity along the fixed axes; one new input record; the
limits of section 5. A surface force source is a later stage with its own
decision and is not part of this text.

The operator, its table, the time step rule, the source and the gradient are
those of `p6_c1_vorwaerts_01_contract.md` ("forward contract") and
`p6_c1_gradient_01_contract.md` ("gradient contract"). They do not change.

## 1. Scope

With `PSV_TOPO_C1 = 1` receivers may lie anywhere from the surface downwards,
in the forward run (MODE 0) and in the inversion (MODE 1). Before, a normal
depth of at least 1 DH was required. Explosive sources keep that requirement.

Not in this package stage: force sources, sources at the surface, components
along the slope, a choice of components in the objective (vx and vy both enter,
as before), attenuation, several processes, CUDA, field data.

With record 202 = 0 every output is bitwise that of the base. With record 202 =
1, record 207 = 0 or absent and all receivers at least 1 DH deep, every output
file is bitwise that of the base, too; one line of the printed messages now
names the records 202-207 instead of 202-206 (added after the review). A receiver
file that cannot be read to its end is the exception, see section 2.

## 2. Record

| Record | Name | Meaning | Default |
| ---: | --- | --- | --- |
| 207 | `PSV_TOPO_DEPTH` | 0: the y column of the source and receiver files is the position y, as everywhere in the program. 1: it is the vertical depth below the surface at the x of the same line, in m, positive downwards; 0 means on the surface | 0 |

With 1 the program converts once, when it reads the files:
`y = DH + s(x) + depth`, `s` as in section 3 of the forward contract, `x` of a
receiver after the shift REFRECX (sources have no shift; clarified after the
review). Everything behind it (SU headers, report file, source taper, splitting)
sees y as before. The report file holds y and says so.

The position of a source is kept in float32. With 1 it is rounded downwards into
the ground, never towards the surface, so that a source given exactly 1 DH deep
on level ground is accepted (added after the review). With 0 the y of the file
is used as it is; a source exactly 1 DH deep can then be rejected because of the
rounding and should be placed a little deeper. On a slope the normal depth
counts, which is smaller than the vertical one.

Aborts with a message: a value other than 0 or 1; 1 without `PSV_TOPO_C1 = 1`;
1 together with a shift REFRECY other than 0; a negative depth.

With record 202 = 1 the receiver file must be readable to its end, with either
value of record 207: every line holds x and y; other text, such as a comment,
aborts with a message (added after the second review). In the base the program
went on with the receivers above it. Blank lines are allowed.

## 3. A receiver at the surface

**Nodes.** Row 0 of vx and row 0 of vy both lie exactly on the surface: vy at
`x = i DH`, vx half a cell to the right. The components are those of the fixed
axes: vx positive to the right, vy positive **downwards**, both in the units of
all other traces of the program. A geophone that counts upwards as positive
corresponds to -vy.

**Sampling.** The rule of the forward contract is kept without change: bilinear
in grid coordinates. At the surface only the two neighbours along row 0 remain,
with weights `1 - a` and `a`. Between two nodes this damps a wave of wavenumber
k along the surface by at most `(k DH)^2 / 8` on level ground: 2.2 % at 15
points per wavelength, 0.35 % at 2.5 times that wavelength; nothing on a node.
On a slope the nodes are farther apart along the surface and the value grows by
`1 + s'^2`, at 31 degrees to 3.0 % and 0.48 % (level ground and slope told apart
after the review). vx and vy have their nodes at different places, so at least
one of them is interpolated.

**On the surface.** A receiver whose y differs from the surface by at most
1e-3 DH is placed exactly on it (`eta = 0`). The tolerance absorbs the digits of
the input files and the float32 value of DH. A receiver further above aborts.

**Between 0 and 1 DH.** Allowed for receivers. The first row of vy below the
surface lies at DH/2; the interpolation uses the actual distances.

**Residuals.** The reverse run feeds the residual with the transpose of the
sampling, including the weights `H` and `Hh` of the rows, as for buried
receivers (gradient contract, section 3). No term is added at the surface row.

The operator is of second order at the surface (forward contract, section 4).
How exact surface traces are is the subject of A5.

## 4. Cases

**V, S, E at the surface.** The cases of section 6 of the gradient contract with
all receivers on the surface. Feet in m, partly on nodes of vy, partly on nodes
of vx (36.25, 37.25), partly between:

| Case | Feet |
| --- | --- |
| V, E | 22, 31.13, 36.25, 40, 46.4, 55 |
| S | 22, 33.13, 37.25, 40, 44.4, 52 |

Model, sources, observed data (computed anew for these receivers),
perturbations, regions and step widths are unchanged. "near" counts from the
surface receivers.

**K4 at the surface.** The case of section 6 of the forward contract (buried
explosion, Gaussian valley and flat control) with 14 more receivers on the
surface at the same feet, -24 to 30 m. The frozen SPECFEM2D runs of section 10
there already contain these 14 stations; their checksums are unchanged and no
oracle run is needed. Program runs with 30 and with 15 points per Rayleigh
wavelength at 50 Hz (DH 0.18389854 m and 0.3678 m), at the time steps of
section 11 there. Fixed calibration `A = -DT/(2 DH^2)`, `tau` as there; no fit.

**Small domain.** The frozen test of section 10 of the forward contract gets
three more receivers on the surface, feet -18, 0 and 12 m. Reference: the same
oracle run (valley, 0.5 m elements), stored in
`tests/fixtures/psv_topo_c1_specfem2d_surface.txt` in the same format.

## 5. Checks and limits (fixed before program outputs)

| No. | Check | Limit |
| --- | --- | --- |
| A1 | record 202 off against the base: whole existing selection, all output files of the physics suites that run the program | bitwise |
| A2 | record 202 on, buried sources and receivers: traces, reports, J and gradients written by the two existing C1 test files, base against candidate; K4 with its 28 buried receivers next to the 14 new ones | bitwise |
| A3 | dot product of sampling and residual injection, random fields and residuals, V, S and E at the surface; whole chain model to data in every direction of A4 | relative 1e-10 |
| A3b | J and gradient of V and S at the surface against the independent adjoint in Python, L2 per class | relative 1e-9 |
| A4 | gradient against central differences, V and S at the surface, seeds 1, 2, 3, 22 directions each; J as in section 8 of the gradient contract, data as P5 there | order 1.9-2.1; 1e-6 with the measures named |
| A5 | K4 at the surface against SPECFEM2D, 30 and 15 points, valley and flat control | those of K4: travel time 2 % of the period, amplitude 5 %, relative L2 10 %, slope of the delay 0.5 %, scattered field 15 % |
| A5b | small domain, three surface receivers, each trace | travel time 2 %, amplitude 5 %, relative L2 10 % |
| A6 | inadmissible input: receiver above the surface, in the side sponge and in the bottom sponge; source closer than 1 DH to the surface, also with record 207 = 1; negative depth; record 207 with a value of 2, without record 202, with REFRECY | abort with message, no traces |
| A7 | one receiver file per shot (READREC 2) against one common file with the same content, MODE 1: J and raw gradient. In addition files with different receivers for the two shots: J against the sum of the two single shots computed by the harness | bitwise; relative 1e-8 |
| A8 | record 207 = 1 against the same points given as y: traces of a forward run with buried and surface receivers, relative L2; SU headers | 1e-5; bitwise |
| A8b | the same for an inversion: J and raw gradient | relative 1e-4 |

A measure of A5 whose oracle uncertainty (1 m against 0.5 m elements) exceeds
1/5 of its limit is reported without a verdict, as in K4.

**Reasons for the limits.** A3: double precision; the terms at row 0 are a
small part of the sum, a wider limit would let an error there pass. A5: the
ground motion at the surface is the same wave as in 0.5 m depth, therefore the
same limits. A7: the program prints J with eleven digits; the harness reads the
receiver positions with more digits than the deck holds. A8: the source position
is stored in float32, an error of about 1e-7 of a wavelength; the residual of A8b is about a
tenth of the data, which magnifies this difference.

Hosted CI runs A3, A3b for V, eight directions of A4 (case V, seed 1: "all" and
"surface" with each class, "near" with Vs, "all" with the three classes
together), A5b, A6, A7, A8, A8b. A5, the remaining directions of A4 and case S
of A3b run locally (`extended` or outside the repository).

Limits are not changed after outputs. If a check fails, work stops and the
result is reported.

**Added after the review** of the first committed state, before the outputs of
the corrected program. The review found no wrong result, but no check that would
notice an error between 0 and 1 DH: A8 compares the program with itself and
tests the conversion only, not the sampling.

| No. | Check | Limit |
| --- | --- | --- |
| A3c | receivers at vertical depths 0, 0.1, 0.25, 0.49, 0.51 and 0.75 DH at three places of the valley of K3, one on the level part and two on the slopes: unrounded traces against the independent forward run in Python; case V with six receivers at these depths: dot product of sampling and injection | that of K3, 1e-9; that of A3, 1e-10 |
| A8c | A8 with REFRECX = 7.3 m: traces; SU headers without swdep, which holds the angle seen from the shifted reference point (headers added after the second review) | 1e-5; bitwise |
| A6b | admissible input with record 207 = 1: a blank last line in the receiver file; a source exactly 1 DH deep on level ground at four places where rounding to float32 goes against it. A depth of 0.99 DH there still aborts | same traces, bitwise; runs; abort |

**Added after the second review**, which looked at these corrections only, before
the outputs of the program changed for it:

| No. | Check | Limit |
| --- | --- | --- |
| A6c | a comment line between the receivers, and a last line with one number only, record 207 = 0 and 1 | abort with message, no traces |

All of them run in Hosted CI.

## 6. Statement on correctness

A3 and A4 show that sampling and injection fit together, not that the traces are
right. That is the task of A5, the one independent physical reference of this
stage. The gradient of the operator itself was checked before.

## 7. Results (2026-12-26, laptop, one core per run)

All checks of section 5 are met. After the corrections that followed each of the
two reviews, the checks that Hosted CI runs, A2 and the four K4 runs were
repeated with the corrected program; the directions of A4 and case S of A3b that
CI leaves out were repeated after the first review. The file comparison of A1 was
made before the corrections only; with record 207 = 0 or absent the two changed
reading routines store the same numbers as before, and the check of the receiver
file added last is reached with record 202 = 1 only.

| No. | Result |
| --- | --- |
| A1 | whole selection without CUDA: 3433 tests passed, 572 skipped (CUDA or old programs needed), 2 expected failures. 37502 output files of old and new program: all numerical results bitwise equal; 2107 files differ only in run times, commit identification, MPI messages, the order of lines of several processes, or are compiled test programs. 14 cases of `test_legacy_elastic_input_preflight.py` failed while many tests ran at once and passed when repeated alone, as in the gradient contract, section 9; their test program is bitwise the same from both states |
| A2 | 97 tests of the two C1 files that write files: 1399 of 1399 files bitwise equal; compiled test programs are not compared, the frozen SPECFEM2D test is left out because its deck now has three more receivers. K4: the traces of the 28 buried receivers are bitwise equal in all four runs, and all 42 traces and the reports are bitwise equal before and after the corrections |
| A3 | sampling and injection at most 4e-16, one time step 5e-14, material map 4e-14; whole chain at most 1e-14 |
| A3b | J 1e-14, gradient at most 5e-14 |
| A3c | traces at most 4.0e-11; sampling and injection 4e-16 |
| A4 | 132 directions. J: orders 1.986-2.011, error at most 0.016 of the admissible error. Data: orders 1.997-2.000, best agreement at most 5.8e-9 |
| A5 | table below |
| A5b | travel time at most 0.07 % of the period, amplitude 2.4 %, relative L2 3.5 % |
| A6 | 10 new rejections and the earlier ones: abort with the message, no traces |
| A7 | bitwise; with different receivers J 2e-10 (gradient, reported only: 2.3e-8) |
| A6b | bitwise; the four sources exactly 1 DH deep run, 0.99 DH aborts |
| A6c | abort with the message, no traces |
| A8 | traces at most 3.2e-7 (2.1e-9 before the source was rounded downwards); headers bitwise |
| A8b | J 1.1e-7, gradient at most 5.5e-6 |
| A8c | traces at most 2.6e-7; headers bitwise |

**A5.** Worst value of the 14 surface receivers and both components, fixed
calibration, in percent. "Oracle" is the difference between 1 m and 0.5 m
elements, the larger one of valley and flat control; it stays below 1/5 of the
limit everywhere.

| Measure | Limit | 30 points, valley | flat | 15 points, valley | flat | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| travel time, % of the period | 2 | 0.012 | 0.007 | 0.056 | 0.037 | 0.009 |
| amplitude | 5 | 0.16 | 0.10 | 0.59 | 0.38 | 0.054 |
| relative L2 | 10 | 0.19 | 0.11 | 0.73 | 0.44 | 0.085 |
| slope of the delay | 0.5 | 0.009 | 0.010 | 0.020 | 0.026 | 0.002 |
| scattered field | 15 | 0.46 | - | 1.30 | - | 0.47 |

At 30 points the travel time and the scattered field are at the level of the
oracle uncertainty. The buried receivers of the same runs reproduce the values
of section 11 of the forward contract (amplitude 0.32 % and 1.5 %). The surface
receivers do better than those in 0.5 m depth. Likely reason: no interpolation
in depth is needed on the surface; this was not examined separately.

**Faults put in on purpose** (in copies, not part of the tests). Each is found:

| Fault | Found by |
| --- | --- |
| weight of row 0 of vx, or of vy, wrong in the injection | A3, A3b, A3c, A4 |
| surface receiver half a cell too deep | A3b, A3c, A5b, A8 |
| vx sampled half a cell beside the receiver | A3b, A3c |
| depth converted without the first row DH | A6b, A8, A8b |
| surface tolerance ten times as large | A6 |
| receiver file of shot 1 used for every shot | A7 |
| receivers down to 0.5 DH placed on the surface | A3c only |
| distance of the first half row of vy taken as a full one | A3c only |
| depth converted at x before the shift REFRECX | A8c only |
| source depth rounded to the nearest float32 | A6b only |
| blank last line converted a second time | A6b only |
| depth for the SU headers converted at x before the shift REFRECX | A8c only |
| receiver file not read to its end, without a message | A6c only |

The last seven were added with the corrections. The first three of them were put
in by the first review and the sixth by the second one; the checks of that time
did not find them.

The limits of A5b are too wide to notice a shift of half a cell along x
(0.09 m there); this is the task of A3b
and A3c.

**Verified range.** Uniform ground (A5), the Gaussian valley and level ground,
slopes up to 31 degrees, 15 and 30 points per Rayleigh wavelength at 50 Hz,
Ricker 20 Hz, buried explosions. Not shown:

- surface traces in layered ground, on a hill, or with fewer than 15 points per
  wavelength;
- receivers between 0 and 1 DH against SPECFEM2D (A3c compares them with the
  independent forward run in Python);
- an inversion with surface receivers: J and gradient are checked, the ladder
  case is a later stage (computed since then, see section 8 of
  `p6_c1_oberflaeche_02_contract.md`). Close to a surface receiver the gradient can be large;
  the existing tapers were not tried for this;
- surface force sources, field data.
