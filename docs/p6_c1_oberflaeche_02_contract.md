# P6-C1-OBERFLAECHE-01, stage 2b: force source at the terrain surface

Status: candidate, checks of section 5 done, reviewed twice independently; the
small corrections made after the reviews are marked. Base
`d76024a8f356beced0cb16d60886a5e257213d8e`. Sections 8 (ladder case of stage 3)
and 9 (several shots with their own signals) were added after the merge of this stage;
the reviews do not cover them.
Sections 1-6 were written before the first line of program code and before any
program output; later additions are marked as such.
Owner decisions of 2026-12-26 and 2026-12-27: the operator family of
`PSV_TOPO_C1 = 1` is extended by a force at the surface, for this package only;
the direction of the force is given in the source file in fixed axes; the
amplitude is a force in N per metre, not the rule of the Cartesian path; the
reference case of section 4 with two new SPECFEM2D runs; the checks and limits
of section 5.

The operator, its table, the time step rule, the receivers and the gradient are
those of `p6_c1_vorwaerts_01_contract.md` ("forward contract"),
`p6_c1_gradient_01_contract.md` ("gradient contract") and
`p6_c1_oberflaeche_01_contract.md` ("receiver contract"). They do not change.

## 1. Scope

With `PSV_TOPO_C1 = 1` a source may be a point force **on** the surface, in the
forward run (MODE 0) and in the inversion (MODE 1). Explosions keep their rule:
normal depth of at least 1 DH.

Not in this package stage: a buried force, an explosion at the surface, a force
spread over a base plate, the coupling of a vibrator, sweeps and correlation,
source estimation, attenuation, several processes, CUDA, field data.

No new record. With record 202 = 0, and with record 202 = 1 and explosions only,
every output is bitwise that of the base. Exception (after the review): with
record 202 = 1 a source type with a fraction now aborts, see section 2.

## 2. Input

Source file as before, one line per source: x, z, y, time shift, frequency,
amplitude, angle, type.

| Column | Force source |
| --- | --- |
| y | on the surface: with record 207 = 1 the depth 0, else `DH + s(x)`; a distance of at most 1e-3 DH from the surface counts as on it, as for receivers |
| amplitude | force in **N per metre** across the plane, times the signal |
| angle | used by type 4 only, in degrees against the vertical |
| time shift | as before for the built-in signals that use it. With a signal from a file (QUELLART 3) it has no effect, on this path as on all others (added after the review) |
| type | 2 horizontal, positive to the right; 3 vertical, positive **downwards**; 4 inclined: `Fx = -sin(angle)`, `Fy = cos(angle)`, so 0 points down and 90 to the left, the rule of the Cartesian path |

The traces are then particle velocities in m/s. On the Cartesian path the signal
is added to the velocity itself; this corresponds to a force
`s rho DH^2 / DT`, which grows with density, cell size and time step and would
change with the model during an inversion. That path stays as it is.

Aborts with a message: a force that is not on the surface (buried or above); a
force in the sponge; a source type other than 1 to 4. This includes types with a
fraction such as 2.7 (after the review); the base cut the fraction off, so 1.5
ran as an explosion, and the first version of this stage ran 2.7 as type 2.

The report file has two more lines for each force, after its `source` line:
`# force k type fx fy` and `force` with the number of the source, its type and the
direction (fx to the right, fy downwards, length 1). Runs without forces do not
have them (text added after the review).

## 3. The force as a boundary condition

**Where it enters.** The free surface is imposed weakly: the terms `H^-1 B^T` and
`Hh^-1 B` in `Dm` and `Dhm` push the traction at the surface towards zero. With a
load they push it towards the given traction. A point force F at x has the
traction `F w_i / DH` at the surface nodes, `w` the weights of the two neighbours
as for a receiver. One velocity step then receives in row 0

    vx += DT w Fx / (rho H[0] DH^2),   vy += DT w Fy / (rho Hh[0] DH^2),

`w` taken from the nodes of vx and of vy. The slope of the ground does not
appear: the force per metre of the plane is F, whatever the slope. `J = 1` in
row 0.

**Time.** Velocities belong to `t = n DT`; the step from n-1 to n is centred at
`(n - 1/2) DT`. The force of this step is `(s[n] + s[n-1])/2`, `s[0] = 0`. The
force follows the signal itself; for an explosion the rate of the signal is used,
as before. Order of a step: velocity, force, stress, explosions, sponge,
recording.

**Energy.** With `E[n]` of the report (forward contract, section 5, per DH^2, state
after step n, before the force of step n+1) and without sponge

    E[n+1] - E[n] = DT/DH^2 F[n+1/2] . (v[n] + v[n+1])/2,

`v` the velocity sampled at the force like a receiver there. This is exact in the
discrete scheme. (Index of the right side corrected before the first program
output; the first text had it one step too early.)

**Gradient.** The force does not depend on the model; the velocity it causes
depends on the density. The gradient contract forms the density part from the
product of the reverse velocity and the recorded acceleration term
(`kx`, `ky`, divided by density in the step). The load is added to this record in
the nodes of row 0 that carry the force. Vp and Vs receive no new term. The
reverse run does not change.

## 4. Cases

**R: ramp against SPECFEM2D.** x counts from the middle of the ramp, depth of the
surface `s = 3 m (1 + tanh(x / 5 m))`: high on the left, 6 m lower on the right,
largest slope 31 degrees.

| | |
| --- | --- |
| Ground | homogeneous, Vp 520, Vs 300 m/s, rho 1800 kg/m3, elastic |
| Source | vertical force downwards, 1 N/m, at x = -25 m on the surface (slope there below 0.01 degrees); Ricker 20 Hz of `src/wavelet.c` |
| Receivers, on the surface, vx and vy | -60, -50, -40 (level, left); -15 (foot of the ramp); -6, -3, 0, 3, 6 (slope); 15, 25, 35, 45 m (level, right) |
| Program | grid and sponge of K4 (forward contract, section 6) with 30 and with 15 points per Rayleigh wavelength at 50 Hz (DH 0.18389854 and 0.3678 m), largest admissible DT |
| Oracle | SPECFEM2D 8.1.0 set up as in section 10 of the forward contract: x -165..135 m, depth 130 m, elements of 1 m and of 0.5 m; source type 1 (force) with factor 1, angle 0, which points downwards there (corrected, see below) |

Check of the oracle **before any program output**: at the three receivers on the
left (15, 25, 35 m from the force) the Rayleigh packet must agree with Lamb's
closed solution, which knows no ramp: positive correlation and amplitude within
3 %. A tighter value is not possible, because weak reflections of the ramp are in
the window. This fixes direction and size of the force in the oracle
independently of this program.

*Correction of 2026-12-27, before any program output of case R.* The first text
said that angle 0 points upwards in SPECFEM2D and that downwards is 180 degrees.
This is its rule for moving sources. For fixed sources
(`setup_sources_receivers.F90`, lines 1021 and 1022 of version 8.1.0) the force is
`(sin, -cos)` with z upwards, so angle 0 points downwards. The first two oracle
runs used 180 degrees and failed the check above: the sign was reversed in all
six traces, size and time agreed. By decision of the Owner both runs are repeated
with angle 0; case, meshes, measures and limits are unchanged, and the first runs
are kept.

**L: Lamb's problem.** Level ground of the same material, DH 0.3678 m, receivers
on the surface at 15, 30, 45, 60, 75 and 90 m. Reference: closed solution for a
line force on a half-space, folded with the derivative of the Ricker signal; the
integral is taken along a path in the upper half of the complex time plane, where
the integrand is smooth, and must not depend on the path (1e-9). Once with a
vertical force (type 3), once with an inclined one (type 4, 30 degrees).

**V, S, E with forces.** Cases of section 6 of the gradient contract with the
surface receivers of section 4 of the receiver contract. Sources at their feet
(V, E: 27 and 43 m; S: 30 and 42 m) on the surface instead of buried: shot 1
vertical (type 3), shot 2 inclined (type 4, 35 degrees); amplitude 1 N/m. Model,
perturbations, regions and step widths unchanged; observed data computed anew.
One more region, "source": in the columns within 1.5 cells of a force the first two
cells at or below the surface. "near" counts from the surface sources and
receivers.

**Exchange of source and receiver.** Cases S and E, density times 1.5 for x > 40 m, points A at
36.2 m and B at 44.4 m on the surface (slopes of S there 19 and 17 degrees),
between the nodes.

## 5. Checks and limits (fixed before program outputs)

| No. | Check | Limit |
| --- | --- | --- |
| B1 | case R at both resolutions, each trace, no fit (factor 1, `tau = 0` apart from the difference of the oracle time axes): polarity, that is the correlation of largest magnitude within half a period is positive; travel time; amplitude; relative L2 in the Rayleigh packet and over the whole trace to 0.45 s | positive; 2 % of the period; 5 %; 10 %; 10 % |
| B2 | case L, each trace: Rayleigh packet as in B1; P wave alone from 60 m on, relative L2 | as B1; 10 % |
| B3 | exchange: component a at B from a force along b at A against component b at A from a force along a at B, for yy, xy, yx and xx, relative L2 | 1e-10 |
| B4a | energy after the end of the signal, largest admissible DT, 20 transit times: growth from sample to sample | 1e-10 |
| B4b | energy against work of the force, no sponge, valley, inclined force on the slope: largest difference over largest energy | 1e-10 |
| B4c | same grid, DT, DT/2, DT/4, window before the return from the sponge: order of convergence of the traces | 1.9-2.1 |
| B5 | dot product of the whole chain, model to data, in every direction of B6 | relative 1e-10 |
| B5b | traces, J and gradient against the independent forward run and adjoint in Python, in which the force enters as the load of the boundary condition; valley, types 2, 3 and 4 | relative 1e-9 |
| B6 | gradient against central differences, V and S with forces, seeds 1, 2, 3; the 22 directions and "source" with each class; measures as A4 | order 1.9-2.1; 1e-6 with the measures named |
| B7 | gradient above the surface | exactly 0 |
| B8 | whole program, MODE 1: J and raw gradient against the harness; three iterations | relative 1e-6; J decreases, fixed cells unchanged |
| B9 | inadmissible input of section 2 | abort with message, no traces |
| B10 | explosions only: outputs of the C1 tests, base against candidate; object files outside of the C1 module | bitwise |

Windows. Rayleigh packet: centre `1.5/fc + arc length / 275.9 m/s`, half width
`1.5/fc`, cosine, as in K4. P wave in L: centre `1.5/fc + distance / Vp`, half
width `1/fc`, cosine.

A measure of B1 whose oracle uncertainty (1 m against 0.5 m elements) exceeds 1/5
of its limit is reported without a verdict, as in K4.

**Reasons.** B1 and B2 test direction, size and time of the force, B1 also after
the way over a slope. B3 is exact in the discrete scheme, with sponge; it fails if
the force depends on the density or on the slope. B4c: a force placed half a time
step wrong shifts an arrival by 0.2 % of the period, which B1 and B2 would not
notice; the order drops to 1.

**Added after the review** of the first committed state, before the outputs of the
corrected program. The review found no wrong result, but showed with faults put in
on purpose that no check would notice a mistake with several sources in one run,
with a time shift or with a signal from a file. All forces of B2 to B8 are single,
unshifted and use the built-in signal.

| No. | Check | Limit |
| --- | --- | --- |
| B11 | whole program, `RUN_MULTIPLE_SHOTS = 0`: explosion, vertical and inclined force in one run, each with its own position, frequency and amplitude, two of them shifted in time, against the sum of the three single runs; relative L2 of each component. Each source must contribute at least 10 % | 1e-6 |
| B12 | inclined force with a time shift of 50 steps against the traces without shift, moved by 50 samples | 1e-6 |
| B13 | inclined force with the Ricker signal read from a file (QUELLART 3) against the built-in signal | 1e-6 |

All three are exact in the scheme; the limit covers traces, signal file and time
shift in single precision. Hosted CI runs them. The reviewer's own runs of such
cases had given 1e-7 or less before this limit was written down.

Faults to be put in on purpose, in copies: weight of the boundary row left out;
force missing in the density part; force shifted by half a step; sign reversed;
angle counted the other way.

Hosted CI runs B2, B3, B4, B5 and B6 for V, seed 1, in part of the directions,
B5b, B7, B8 and B9. B1 and the remaining directions run locally (`extended` or
outside the repository).

Limits are not changed after outputs. If a check fails, work stops and the
result is reported.

## 6. Statement on correctness

B3 to B8 show that the parts of the program fit together, not that the force is
right. That is the task of B1, the independent physical reference of this stage,
and of B2.

## 7. Results (2026-12-27, laptop, at most four processes)

After the review and its corrections all C1 tests, the long tests with forces, the
file comparison of B10 and the faults were repeated, with the same results. The two
program runs of B1 were repeated as well; traces and report files are bitwise those
of the first runs, so the table below holds unchanged.

| No. | Result |
| --- | --- |
| B1 | table below |
| B2 | 15 points per wavelength, both forces, 24 traces: correlation at least 0.99997, travel time at most 0.07 % of the period, amplitude -0.4 to -1.2 %, relative L2 at most 1.3 %; P wave at most 0.34 % |
| B3 | S and E, all four combinations: at most 1.8e-15 |
| B4a | no growth: from sample to sample the energy falls by at least 7.8e-4 of its value, in the end to 3e-17 of its largest value |
| B4b | 9.9e-16 |
| B4c | orders 1.998-2.015 |
| B5 | 150 directions (V and S, seeds 1, 2, 3, 25 each): at most 7.5e-15 (V) and 1.7e-13 (S); numbers added after the review |
| B6 | the same directions. J: orders 1.985-2.002, error at most 0.16 of the admissible error. Data: orders 1.998-2.000, best agreement at most 6.5e-9 |
| B5b | traces, types 2, 3 and 4: at most 1.8e-10; J 2e-16, gradient at most 2.2e-15 |
| B7 | exactly 0 |
| B8 | J 4.3e-10, gradient at most 2.5e-8; J falls from 8.14e-13 over 4.53e-13 and 3.14e-13 to 2.30e-13 |
| B9 | abort with the message, no traces; also for type 2.7 (after the review). This holds for the first shot: a forward run with several shots stops at the shot with the wrong source, and the finished traces of the shots before it stay, as in the base. The inversion checks the source types of all shots before it starts (after the second review) |
| B10 | 122 tests of the two C1 files that existed before: 1725 output files bitwise equal. The only other one is the input of the rejection test for the source type, which now uses type 5 because type 2 has become admissible. Not compared: compiled test programs and the source list of the gradient test program, which has six columns now. Of 345 object files only the two of the C1 module differ |
| B11 | at most 3.4e-8; each source contributes at least 14 % (added after the review, like B12 and B13) |
| B12 | at most 6.1e-8 |
| B13 | at most 2.9e-7 |

**B1.** Check of the oracle with angle 0: correlation at least 0.99997, amplitude
within 0.32 %, so direction and size of the force are right there. The traces of
both runs are bitwise the negative of those of the first two runs: the sign was
the only fault. Program against SPECFEM2D (elements of 0.5 m), worst value of
the 13 receivers and both components, factor 1 and no time shift, in percent.
"Oracle" is the difference between elements of 1 m and of 0.5 m; it stays below
1/5 of the limit everywhere.

| Measure | Limit | 30 points | 15 points | Oracle |
| --- | ---: | ---: | ---: | ---: |
| polarity | positive | positive | positive | - |
| travel time, % of the period | 2 | 0.007 | 0.042 | 0.009 |
| amplitude | 5 | 0.33 | 1.31 | 0.051 |
| relative L2, Rayleigh packet | 10 | 0.33 | 1.30 | 0.073 |
| relative L2, whole trace to 0.45 s | 10 | 0.33 | 1.30 | 0.090 |

With 15 points the program is too low in all 26 traces, by 0.8 to 1.3 %. With 30
points the deviation is about a quarter, as expected for an error of second order.
Level ground (B2) shows the same size, so the ramp adds nothing visible. Travel
times at 30 points are at the level of the oracle uncertainty.

**B2 with half the cell size** (30 points per wavelength, for information): the
amplitude is mostly 0.2 to 0.45 % low and the relative L2 0.17 to 0.52 %. The
remaining difference is an effect of the grid, not a wrong weight of the force.

**Corrected test.** `force_just_below` puts a force 1 mm below the surface. The
program aborted as it should, but the test expected the depth with too many
digits: the source file is read in single precision (0.000999928 m). Only the
expected text was shortened.

**Faults put in on purpose** (in copies, not part of the tests). Each is found:

| Fault | Found by |
| --- | --- |
| weight of the boundary row left out | B2, B3, B4b, B5b |
| force missing in the density part | B5b (gradient), B5 and B6 (one common test) |
| force half a step late | B4b, B4c, B5b |
| sign reversed | B2, B4b, B5b |
| angle counted the other way | B2 and B5b with type 4 |
| horizontal force at the nodes beside the right ones | B2 with type 4, B3, B4b, B5b |
| rate of the signal instead of the signal | B2, B4b, B4c, B5b, B11 |
| horizontal force always with the signal of the first source (from the review) | B11 |
| only the first source of a run acts as a force (from the review) | B11 |
| time shift ignored for forces (from the review) | B12 |
| signal from a file is zero for forces (from the review) | B13 |

B2 does not notice the half step, as expected in section 5. None of the checks
B2 to B10 notices the last four; before B11 to B13 they went unnoticed.

**Force on a slope (independent review, 2026-12-27).** The reviewer put the force
on a long straight slope and compared with a closed solution for the rotated
half-space, computed with a wavenumber integral that uses no code of this package.
Vp 560, Vs 320 m/s, Ricker 20 Hz, six receivers 10, 20 and 30 m up and down the
slope, no fit, worst value in percent:

| Slope | Force | Points per wavelength | Travel time | Amplitude | Relative L2 |
| --- | --- | ---: | ---: | ---: | ---: |
| 20 degrees | vertical | 15 | 0.021 | -1.41 | 1.39 |
| 20 degrees | type 4, 35 degrees | 15 | 0.023 | -1.32 | 1.32 |
| 30 degrees | vertical | 15 | 0.033 | -1.48 | 1.43 |
| 30 degrees | horizontal | 15 | 0.055 | -1.73 | 2.17 |
| 30 degrees | vertical | 30 | 0.007 | -0.45 | 0.44 |
| 30 degrees | horizontal | 30 | 0.011 | -0.37 | 0.46 |

The size is that of level ground and falls to about a quarter with half the cell
size. A wrong factor of the slope would be 15 % at 30 degrees. The runs belong to
the review, not to the tests of the repository; they are reported without a limit.

**Verified range.** Uniform ground, elastic; level ground, the Gaussian valley, the
ramp and straight slopes, slopes up to 31 degrees. Against SPECFEM2D and in B2 the
force stands on level ground; a force **on** a slope is checked by B3, B4b, B5b,
B5/B6 and, on straight slopes, by the closed solution above.
15 and 30 points per Rayleigh wavelength at 50 Hz, Ricker 20 Hz. Not shown:

- a force on a slope against another program, and curved ground directly below the
  force against an independent physical reference;
- layered ground, a hill, fewer than 15 points per wavelength;
- receivers closer to the force than 10 m (B1) and 15 m (B2);
- an inversion with forces: B8 runs three iterations and shows that J decreases,
  the ladder case is a later stage (computed since then, see section 8). Close to a
  force the gradient can be large; the existing tapers were not tried for this;
- a signal from a file or a time shift in an inversion with several shots: runs of the
  second review agreed within 1e-7 with the built-in signal and with the Python
  reference, but no test of the repository would notice a mistake there (tests added
  since then, see section 9);
- a vibrator with base plate, sweep and correlation, source estimation, field data.

Hosted CI runs 20 tests more than before, together about 1.9 minutes on one core.

## 8. Ladder case: inclusion under a valley, measured at the surface

Added on 2026-12-27, after the run (stage 3). Case, settings, measures and limits
were written down before the first program output and not changed afterwards. By
decision of the Owner, receivers closer than 6 m to the source are left out, and
there is no second arm without terrain: section 10 of the gradient contract shows
that such an arm fails. Program: commit
`f6abf2b80556d092108cb8ee5db5df9a243e06b4`.

**Case.** Terrain, start model, true model, settings of the inversion and measures
L1 to L3 are those of section 10 of the gradient contract. Different are:

| | |
| --- | --- |
| grid | 391 x 171 nodes, DH 0.4 m, DT 2.0e-4 s, 2000 steps; strip and sponge as there |
| shots | 9 vertical forces (type 3) of 1000 N/m **on the surface**, x from -40 to 40 m every 10 m, Ricker 20 Hz |
| receivers | on the surface, x from -40 to 40 m every 2 m, vx and vy; per shot only those with a horizontal distance of at least 6 m, which leaves 36 to 38; one receiver file per shot (READREC 2) |
| positions | record 207 = 1, depth 0 |
| observed data | same program, true model, half DH and half DT, no factor |

For comparison the same case at the same DH with the sources and receivers of the
gradient contract in the ground (explosions 2 m, receivers 1 m deep), computed on
2026-12-26 with the present boundary table. The remark in section 10 there, that
the case was not repeated with this table, describes the state before that run.

**Checks before the inversion.** J of the true model is 0.074 % of J of the start
model (limit 5 %; in the ground 0.88 %). J and the gradients of both models are
bitwise equal on the two computers used.

**Result.**

| | Limit | On the surface | In the ground |
| --- | --- | ---: | ---: |
| L1 | 0.10 | 0.00073 | 0.032 |
| L2 | 0.70 | 0.105 | 0.420 |
| L3 | 2 m | 0.08 m | 0.60 m |
| L2 for Vp | none | 0.301 | 0.812 |
| L3 for Vp | none | 0.50 m | 1.52 m |
| mean increase of Vs, abs(x) <= 2 m, 11 to 15 m (true 51.3 m/s) | none | 49.3 m/s | 35.5 m/s |
| the same, 16 to 19 m (true 19.7 m/s) | none | 15.4 m/s | 0.8 m/s |
| end | | 40 of 40 iterations | 40 of 40 iterations |

All three limits are met. L3 rests on 232 of 1230 cells; 0.08 m is less than a cell
and not a resolution. At the end J is 0.99 of the J of the true model, which is the
difference between the two grids: more iterations would only fit this difference.
The density is unchanged, no trial step was rejected because of Vp/Vs, and the
result is symmetric to 0.03 m/s.

**What the case does not show.**

- Why it is better than the case in the ground: kind of source, its position and
  the receivers left out changed together. It does not follow that a measurement
  at the surface is better in general.
- The start model is the true one except for the inclusion. The data are synthetic,
  without noise and attenuation, from the same program with the correct source
  signal, in uniform ground. Nothing follows for field data or a poorer start
  model.
- Receivers closer than 6 m to a force.
- The lowest part of the inclusion stays too weak: +1 instead of +7 m/s at 19 m.
  Below it Vs is up to 6.5 m/s too low, at about 23 m.
- Below the middle of the valley the error of Vs changes between neighbouring
  cells by up to 8.5 m/s; no smoothing was used.
- The grid has 13.8 points per Rayleigh wavelength at 50 Hz, section 7 tested 15
  and 30.

## 9. Several shots, each with its own signal

Added on 2026-12-27, after the merge of section 8. Checks and limits were written
down before the first program output. The computation on this path is unchanged.

Valley of the gradient contract, receivers on the surface; shot 1 an explosion 2 m
deep, shot 2 an inclined force on the surface, each with its own frequency,
amplitude and time shift; the shifts are 15.65 and 52.35 time steps. B14 takes the
built-in Ricker signal with the time shifts of the source file; B15 reads the same
signals from one file per shot (QUELLART 3), with no shift in the source file.
Reference is the independent run in Python and its adjoint.

| Check | Limit | B14 | B15 |
| --- | --- | ---: | ---: |
| traces of a forward run with both shots, largest relative L2 | 1e-6 | 5.2e-8 | 1.8e-7 |
| J | 1e-6 | 7.2e-8 | 7.3e-8 |
| gradient for Vp, Vs and density, largest relative L2 | 1e-6 | 5.2e-7 | 5.3e-7 |
| share of each shot in J | at least 0.1 | 0.35 | 0.35 |
| two iterations: J decreases, and J of the second equals J of a trial model of the first | 1e-6 | met | met |

The first version of B15 missed the limit (2.2e-6). The test had computed the signal
of the files with DT in double precision, the program and the reference use single
precision; the test was corrected, the limit was not changed. An independent review
then found that both shifts were whole numbers of time steps, so that rounding them
went unnoticed. The shifts were changed and the table measured again.

Mistakes put in on purpose, all reported: signal of shot 1 for all shots (in the
inversion, only in the trial models, only in the forward run); time shift left out,
with the wrong sign, rounded to whole time steps, or taken from shot 1; frequency
taken from shot 1.

Not covered: a time shift with the other built-in signals (QUELLART 2, 4, 6, 7) in an
inversion.

**Source file.** `src/sources.c` now stops the program on every path if a source
announced in the first line is missing or its line is empty, or if the first line is
not a number of at least 1. Before, the source above was used again without a
message. It also stops if fewer than eight numbers can be read in the line of a
source, for example because of a decimal comma. Before, six or seven numbers
gave a run without a source and traces of zeros, except on the few paths that check
the source type themselves, such as this one.

**Signal file (QUELLART 3).** The program now stops on every path if the file of a
shot holds fewer values than the run has time steps, or anything other than
numbers. Before, it read beyond the values or went on with zeros, mostly without a
message and with wrong traces. A last line without a line end now counts.

Valid source and signal files gave the same traces bit for bit as the program before
these changes (comparison runs on 2026-12-27 and 2026-12-28).
`tests/physics/test_source_file.py` checks that different ways of writing the same
file give the same traces.
