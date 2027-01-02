# P6-C1-DATENWEG-01: frequency stages, data selection and choice of the component over topography

Status: integrated on 2026-12-29 (PR #209). Independent review of the ladder case (section 8, commit `78618a79`)
on 2026-12-29: passed with conditions on the text; the text was corrected afterwards.
Independent review of commit `86ff0120` (stage 2) on 2026-12-28:
passed with conditions, no fault found in the program that must be fixed before a lock;
afterwards only texts were changed. Section 9 was added later and reviewed
independently (commit `3c1fdb18`, both 2027-01-01): runs and outcomes confirmed, passed with
corrections of the text, made afterwards. Section 10 was added and reviewed independently
(commit `29ea16a0`) on 2027-01-02: values confirmed, passed with corrections of the text, made
afterwards. Base
`3c02f0d64d75d6cde206ec5ce82e694a98081034`.
Sections 1-5 were written before the first line of program code. Section 5 was
changed once after that, still before any program output: `FC_END` of two members
from 45 and 40 Hz to 50 Hz, because the rule for the level surface rejects this
terrain below about 47 Hz; the comparison of the raw gradients in P2b, `READREC` 2
in P5 and the level surface in P9 were added. No limit was changed. Later additions
are marked as such.
Owner decisions of 2026-12-28: scope, component choice through `QUELLTYPB`, the
differences of section 3, the lowest filter frequency in the rule for the level
surface, the checks and limits of section 5.

The operator, its table, time step rule, sponge, sources, receivers and the
adjoint are those of `p6_c1_vorwaerts_01_contract.md` ("forward contract"),
`p6_c1_gradient_01_contract.md` ("gradient contract") and
`p6_c1_oberflaeche_01_contract.md` / `p6_c1_oberflaeche_02_contract.md`. They do
not change. The existing path over a level surface is `psv_p3b_data_selection.md`
("flat path").

## 1. Scope

With `PSV_TOPO_C1 = 1` and `MODE = 1` the program now also accepts

- a frequency filter per stage (`TIME_FILT` 1, `ORDER`, `FC_START`, `FC_END`), so
  that an inversion can go from low to high frequencies;
- a time window around the first arrival per stage (`TIMEWIN` 1, `GAMMA`, `TWIN-`,
  `TWIN+`, pick files);
- an offset mute per stage (`OFFSET_MUTE` 1 or 2, `OFFSETC`);
- removed traces (`TRKILL` 1, one file for all stages);
- one component alone (`QUELLTYPB` 2: vertical, 3: horizontal; 1: both).

No new input record. The forward run (`MODE = 0`) and the flat path do not change.
With none of these settings active every output is bitwise that of the base.

Two functions of `src/PSV/visco_psv_exact_data_selection.c`, the one that reads the pick
files and the one with the formula of the time window, are now used by both paths. For
this they were renamed and declared in `include/fd.h`; no line that computes was
changed. A later change there affects both paths.

Not in this package: source estimation (`INV_STF`), amplitude weights (records
171-174), `NORMALIZE`, `TIMEWIN` 2-5, pressure (`QUELLTYPB` 4-7), other misfits,
smoothing and preconditioning of the gradient (`SPATFILTER`, `EPRECOND`,
`OPT_PRECOND`), attenuation, several processes, CUDA, field data. (`SPATFILTER` 3 and 4
came later: `p6_c1_glaettung_01_contract.md`.)

## 2. Objective and adjoint source

    J = 1/2 sum e m chi w^2 (s - B d)^2,      q = e m chi w^2 (s - B d)

over shots, components, receivers and samples n = 1..NT; `s` the FP64 samples of
the run, `d` the FP32 samples of the SU files. `q` takes the place of the residual
in the reverse run of the gradient contract; nothing else changes there, so the
gradient stays that of the discrete `J`.

| Factor | Meaning |
| --- | --- |
| B | filter of the stage, `apply_tdfilt`: causal Butterworth low pass at `FC_END`, for `FC_START` > 0 followed by a high pass at `FC_START`, both of order `ORDER`, from rest. It acts on the source signal and on `d`. Neither depends on the model, so no transpose of B is needed |
| chi | 0 for n = 1; with `TIME_FILT` 1 also 0 for n = NT, because the filter leaves the last sample of a trace unfiltered. Else 1 |
| w | 1 for `p - TWIN- <= t <= p + TWIN+`, `t = n DT`, `p` the pick; outside `exp(-GAMMA a^2)`, `a` the distance in time to the window |
| m | 0 for a muted or removed trace, else 1 |
| e | 0 for the component that is not chosen, else 1 |

The unfiltered last sample of the source signal reaches only sample NT of the
traces, which chi removes.

Gradient runs and trial steps of the line search use the same `J`.

Files as on the flat path: `PICKS_FILE<shot>.dat` with one time in s per receiver;
`TRKILL_FILE` with one line per shot and one number per receiver, 1 removes the
trace (both components), 0 keeps it. Picks, mutes and removed traces belong to the
receiver, not to the component. `TRKILL_FILE` and the pick files hold for all
stages; filter, window lengths and offset mute are chosen per stage, the component
for the whole run.

## 3. Differences from the flat path

| Point | Flat path | Here |
| --- | --- | --- |
| adjoint source | rounded to FP32 | FP64 |
| source signal | FP32 | with `TIME_FILT` 1 the filtered FP32 signal; without a filter the FP64 Ricker as before |
| distance for the mute | receivers rounded to nodes | exact receiver position, source position as stored (FP32). **Straight distance between source and receiver, height difference included.** Over relief this is not the horizontal distance and may differ from an offset taken from field geometry |
| distance equal to `OFFSETC` | FP32 comparison | within 1e-3 DH counts as equal, and equal is muted in both modes: 1 removes `>= OFFSETC`, 2 removes `<= OFFSETC` |
| muted or removed trace | multiplied by 0 | skipped; it may hold unusable values (NaN) but must exist with its header |
| checks | per stage, at its start | settings of all stages, pick files, `TRKILL_FILE` and the number of traces left are checked before stage 1 |
| `TRKILL_FILE` | line breaks and surplus values are ignored | every line must hold as many values as the shot has receivers, and there is one line per shot |
| one receiver file per shot (`READREC` 2) | rejected with mute and `TRKILL` | allowed |
| file of the component that is not chosen | - | not read, may be missing |
| level surface before the sponge | - | the rule of the forward contract (one S wavelength) uses the lowest of the source frequencies and of `FC_END` of all filtered stages |

The program prints one line per stage with the settings and the number of receivers
left, if a setting of this package is active. Section 7 adds a hint
about the sponge. There is no other additional output.

## 4. Rejections

Each aborts with a message before the first time step: `TIME_FILT` other than 0
and 1; with a filter `ORDER` below 1 or not `0 <= FC_START < FC_END < 0.5/DT`;
`TIMEWIN` other than 0 and 1; with a window negative or non-finite `GAMMA`, `TWIN-`,
`TWIN+`; `OFFSET_MUTE` other than 0, 1, 2; with a mute `OFFSETC` not above 0;
`TRKILL` other than 0 and 1; `QUELLTYPB` other than 1, 2, 3; `DATA_WEIGHT` other than
0; a missing, short or unreadable pick file or `TRKILL_FILE`; a stage without any
trace. All other requirements of section 5 of the gradient contract stay.

## 5. Checks and limits (fixed before program outputs)

**Cases.** Model, target model, grid and valley V of the gradient contract, section
6 (161 x 81 nodes, DH 0.5 m, DT 2e-4 s, 600 steps), with the six receivers on the
surface of the receiver contract. Shot 1: explosion, foot 27 m, normal depth 2 m,
amplitude 2e-3. Shot 2: vertical force on the surface at 43 m, 1.7 N/m. Both
Ricker 60 Hz.

| Member | Settings |
| --- | --- |
| filter | `TIME_FILT` 1, `ORDER` 4, 15 to 50 Hz |
| window | `TIMEWIN` 1, `GAMMA` 4000 1/s2, `TWIN-` 4 ms, `TWIN+` 25 ms, picks 15 ms + distance / 520 m/s |
| far | `OFFSET_MUTE` 1, `OFFSETC` 13.2 m |
| near | `OFFSET_MUTE` 2, `OFFSETC` 3.6 m |
| kill | receiver 3 of shot 1 and receiver 2 of shot 2 removed |
| vy, vx | `QUELLTYPB` 2, 3 |
| all_y | filter, window, near, kill, vy |
| all_x | low pass 50 Hz of order 3, window, far, kill, vx |

3.6 m lies between the horizontal (3.40 m) and the straight distance (3.89 m) of one
receiver, so a mute by the horizontal distance is noticed. (Corrected after the
outputs: the first version claimed the same of 13.2 m; there no receiver lies in
between, so only the near mute notices it.) Below about 47 Hz
the rule for the level surface would reject this terrain; a stage with `FC_END`
30 Hz is therefore the test of that rule (P9).

| No. | Check | Limit |
| --- | --- | --- |
| P1 | nothing of this package active, against the base: whole existing test selection; all output files of forward runs and inversions over topography | bitwise |
| P2a | J against an own evaluation from the unrounded traces, every member. The filtered data are taken from `apply_tdfilt`, called separately; the filter itself is checked by P2b and P8 | relative 1e-10 |
| P2b | whole program over files: J against an own evaluation from the written traces of an unfiltered forward run, with an own filter and own weights; `E = 1/2 sum (W B d)^2`. All_y and all_x also: the raw gradient of the program against that of the test harness, per class | `2e-6 sqrt(J E)`; 1e-6 |
| P3 | dot product of the whole chain model to data with `q` of section 2, every member; gradient of all_y and all_x against the independent Python adjoint | relative 1e-10; 1e-9 |
| P4 | gradient against central differences of J: every member, Vp, Vs, density over all cells, alone and together | order 1.9 to 2.1; measure of section 8 of the gradient contract |
| P5 | two shots against the sum of the single shots, all_y; from the files with `READREC` 2 and fewer receivers in shot 2 | J bitwise; unrounded gradient bitwise; from the files relative 2e-7 |
| P6 | removed trace, muted trace, component that is not chosen: contribution to J and q; content of the removed trace replaced, also by NaN | exactly 0; J and gradient bitwise unchanged |
| P7 | two stages with different settings; an error in stage 2 stops before stage 1; stage 2 against a run of its own from the model written after stage 1 | as described; bitwise |
| P8 | same trace through `apply_tdfilt` and through the path; against an own filter in Python, relative to the largest value of the filtered trace, without the last sample | bitwise; 1e-6 |
| P9 | every rejection of section 4 and the rule for the level surface | abort with message, no time step |
| P10 | mistakes put in on purpose, list below | each is reported by the check named |
| P11 | J of the trial function at the unchanged model against J of the gradient run, every member | bitwise |
| P12 | sponge at a low frequency: shot at x = -40 m of the ladder case below, low pass 10 Hz of order 4, against the same model with 80 m more to both sides and to the bottom; L2 over all traces, and over the vertical traces more than 5 m from the source | 5 % each |

P2b uses that filter and wave propagation may be exchanged: a trace filtered
afterwards equals the trace of the filtered source signal, except for the last
sample. The limit is the effect of a relative trace error of 1e-6.

P3: the adjoint in Python takes the filtered source signal and the filtered data as
the program forms them (FP32), else 1e-9 could not be reached; weights and `q` are
its own.

**P12 is no reason to stop.** The gradient is exact for the discrete operator with
any sponge. The sponge was laid out for a source of 20 Hz; at 10 Hz it is about one
Rayleigh wavelength wide. If P12 is missed, this contract states that the sponge
has to be laid out for the lowest stage.

Grid of P12: 431 x 171 nodes, DH 0.4 m, DT 2e-4 s, 3000 steps, terrain, true model,
strip and sponge of section 10 of the gradient contract, vertical force on the
surface, Ricker 20 Hz, 41 receivers on the surface from -40 to 40 m.

**P10, mistakes and the check that has to report them**

| Mistake | Reported by |
| --- | --- |
| filter on the data only, not on the source signal | P2b (P3 and P4 cannot: the gradient still belongs to J) |
| last sample counted; window shifted by one sample; `TWIN-` and `TWIN+` exchanged | P2a |
| window missing in q, or entering q only once | P3 and P4 |
| removed trace stays in the gradient; mute 1 and 2 exchanged | P4 or P6 |
| wrong component | P2a or P6 |
| selection missing in the trial steps | P11 |
| stage 2 uses the settings of stage 1 | P7 |
| mute by the horizontal distance | P2a |

No new physical reference case: the forward operator does not change. Limits are
not changed after outputs. A missed limit other than P12 stops the package.

## 6. Results of stage 2 (written after the outputs)

| No. | Result |
| --- | --- |
| P1 | whole selection of the hosted CI without CUDA: 4199 tests, none failed (3625 passed, 572 skipped because they need CUDA or old programs, 2 expected failures); 56 of them are new, 5 old rejections of settings that are now allowed were removed. 11 runs over topography (6 forward, 5 inversions; 235 files) and the 49 tests of the data selection over a level surface (2403 files), old against new program: all numerical results bitwise equal; run times, the path of the program and messages of the MPI launcher after wanted aborts differ. Six existing object files changed, all of the P/SV path |
| P2a | at most 6e-16 |
| P2b | at most 0.29 of the limit; raw gradient at most 3.5e-8 |
| P3 | whole chain at most 7e-15; J and gradient against the independent adjoint at most 5e-14 |
| P4 | 36 directions (nine members, seed 1): orders 1.991 to 2.000; error at most 0.009 of the admissible error |
| P5 | bitwise; from the files 3.7e-8 |
| P6 | exactly zero; bitwise unchanged with NaN and with values 1000 times as large |
| P7 | J of both stages and the final models bitwise equal to runs of their own |
| P8 | bitwise; at most 1.0e-7 |
| P9 | 24 rejections, all in the second stage or for the whole run, none after a time step |
| P10 | all reported, see below |
| P11 | bitwise |
| P12 | **missed**: 6.7 % over all traces, 8.6 % over the vertical traces; unfiltered 2.0 % and 2.5 % |

**P12: the sponge has to be laid out for the lowest frequency stage.** Measured
afterwards, no criterion: the same shot with a wider sponge outside of the same inner
model, damping rate inversely proportional to the width.

| Width of the sponge | unfiltered | low pass 15 Hz | low pass 10 Hz |
| --- | --- | --- | --- |
| 28 m | 2.0 / 2.5 % | 4.3 / 5.5 % | 6.7 / 8.6 % |
| 42 m | 0.8 / 1.0 % | 2.0 / 2.4 % | 3.9 / 4.6 % |
| 56 m | 0.4 / 0.5 % | 1.1 / 1.2 % | 2.5 / 2.8 % |

First value: all traces, second: vertical traces more than 5 m from the source. The
gradient is exact with any width; the error matters for observed data that were not
computed with the same sponge.

**Single regions (beyond P4).** The extended test also takes the 22 directions of the
gradient contract for all_y and all_x, seeds 1 and 2. In all 88 the chain agrees to
1.2e-14 and the error is at most 0.07 of the admissible error of section 8 there. The
order criterion fails in 14 of them: twelve in the sponge and two below the strip,
seen in Vs. There the derivative is below 1e-5 J; at the step widths concerned the
error of the quotient is as small as the rounding term `10 eps J / h` (in one case
1.1 times the term), so the quotient of two such errors is no order. Owner
decision on both extended tests: section 7.

**P10.** Sixteen mistakes in copies of the program were all reported: the twelve of section 5,
two of them in two versions, and besides them the rule for the level surface without the filter
frequency and the receiver count of shot 1 used for shot 2. The wrong component was
reported by P2b, not by P2a or P6: the file is chosen in the inversion driver, which
those two do not pass. Two mistakes had to be built a second time because the first
version stopped the run for another reason than intended.

## 7. Additions after the outputs of section 6

Owner decision of 2026-12-28, taken after the outputs of section 6 were known and
written down before the runs of this section. Sections 2 to 4 (objective, adjoint
source, rejections) and all limits stay as they are.

**Rule for the sponge.** The sponge (record 205) should be at least two Rayleigh
wavelengths wide at the lowest frequency of the inversion, that is the lowest of the
source frequencies and of `FC_END` of all filtered stages. The 28 m of the earlier
ladder cases follow this rule at 20 Hz; at 10 Hz it asks for about 55 m.

**P12b (added after the result of P12).** P12 stays missed. The same shot, reference
model and measures as P12, but with the sponge the rule asks for: 56 m, rate 349.2
1/s (half of 698.4, as the width is doubled), model 28 m larger to both sides and to
the bottom (571 x 241 nodes), so that the inner model is the same. Limit as for P12:
5 % each. The measurement in section 6 has already shown 2.5 % and 2.8 %; P12b keeps
this as a test and is no independent confirmation.

**Order criterion of P4 in single regions (changed after the result).** The extended
test demanded the order 1.9 to 2.1 in all 22 directions of the gradient contract.
From now on it demands it in the directions over all cells, as P4 of section 5 does.
In all 22 directions it still demands the dot product of P3 (1e-10) and the measure
of section 8 of the gradient contract. Reason: 14 of 88 directions failed (all_y,
seeds 1 and 2: sponge with Vp, Vs and density; all_x, seeds 1 and 2: the same and
below the strip with Vs). Their derivative is below 1e-5 J, and at the step widths
concerned the error is of the size of the rounding term `10 eps J / h`, once 1.1
times as large. It is the mechanism of section 8 of the gradient contract; there only
the measure of the best agreement was corrected, the order criterion with its fixed
floor 1e-9 stayed. Adding the rounding term to that floor was considered and not
done: with one direction at 1.1 times the term, any factor would now be fitted to
measured values. The independent review is asked to measure these sizes itself.

**Hint at the start.** An inversion with at least one filtered stage prints one line
before stage 1 if the sponge is narrower than the rule asks for. It does not stop.
The Rayleigh velocity is `Vs (0.862 + 1.14 nu) / (1 + nu)`, `nu` Poisson's ratio, of
the start model in the first cell at or below the surface; the largest value of all
columns counts. Forward runs and inversions without a filter print nothing new.

**P13.** The line appears with a filtered stage and a narrow sponge, with the width and
frequency computed independently (to the printed digits); it does not appear with a
wide sponge, nor without a filter; J and the raw gradient are bitwise those of the
program without the line.

**Results of this section.**

| No. | Result |
| --- | --- |
| P12b | 2.5 % over all traces, 2.8 % over the vertical traces (P12 with 28 m stays missed) |
| extended P3 and P4 | 88 directions: dot product and measure of section 8 as in section 6; order in the 16 directions over all cells 1.997 to 2.003 |
| P13 | met; ten inversions with and without the line, 259 files: all bitwise equal, the line is the only new text |
| P1 | repeated with the hint: the 11 runs over topography bitwise as the base |

The new test file (62 tests, 5 of them extended) and the existing tests of the
topography path and of the source files (172 tests, not extended) pass with this
state. The whole selection was repeated on 2026-12-28 with the hint and with
`modernization` `f771e351` merged in: 4261 tests, 3687 passed, 572 skipped, 2 expected
failures, none failed.

## 8. Ladder case: wrong start model, frequency stages against one stage

Written before any output of this case. The width of the sponge, the grid and the
budget were changed after the result of P12 and before this case was computed; reading 5
below was added at the same time. Owner decision: sponge 56 m.

**Question.** Does the inversion with frequency stages, offset mute, removed traces and
the vertical component alone run as it should, and do the stages help if the start
model is 10 % too slow everywhere?

**Case.** Terrain, true model, positions and settings of the inversion are those of
section 8 of the surface-force contract (`p6_c1_oberflaeche_02_contract.md`). Different
are:

| | |
| --- | --- |
| grid | 571 x 241 nodes, DH 0.4 m, DT 2.0e-4 s, 3000 steps; strip 24 m, sponge 56 m with rate 349.2 1/s |
| start model | Vp 468, Vs 270 m/s, no inclusion; density correct (1800 kg/m3) |
| true model | as there: Vp 520, Vs 300 m/s, inclusion with +10 % Vp and +20 % Vs |
| receivers | the same 41 on the surface for all shots, x from -40 to 40 m every 2 m |
| component | vertical alone (`QUELLTYPB` 2); no file of the horizontal component is given |
| offset mute | `OFFSET_MUTE` 2, `OFFSETC` 5 m in every stage; removes 41 traces, those closer than 6 m horizontally |
| `TRKILL` | per shot s = 1..9 the receivers 1 + (7 s mod 41) and 1 + ((7 s + 20) mod 41); their data are replaced by uniform noise of ten times the largest value of the shot outside the offset mute ("outside the offset mute" added after the review; computed like this from the start). 312 of 369 traces are left |
| observed data | same program, true model, half DH and half DT, every second sample |
| arm S (stages) | low pass 10 Hz, low pass 18 Hz (both `ORDER` 4), no filter; at most 40 iterations each |
| arm E (one stage) | no filter, at most 120 iterations, same start |
| end of a stage, both arms | `PRO` 0.01 with `MIN_ITER` 5: J has fallen by at most 1 % over two iterations, from iteration 6 on |

**Check before the inversion.** J of the true model is at most 5 % of J of the start
model in each of the three stages, else stop and report.

**Function (required).**

| No. | Condition |
| --- | --- |
| F1 | both arms end regularly; every stage ends by stagnation or at the largest number of iterations. A failed step search counts as missed |
| F2 | in every stage J at the end is smaller than at the start |
| F3 | J of the start and of the end model of every stage agrees with an evaluation of its own from written traces of forward runs, with an own filter and own weights: `2e-6 sqrt(J E)` (P2b) |

**Benefit of the stages (reported, the package does not depend on it).** M is the mean
square error of Vs of the last model divided by that of the start model, for
abs(x) <= 30 m and 1 to 15 m below the surface (5285 cells). The benefit counts as
shown if M(S) <= 0.5 and M(S) <= 0.7 M(E).

| No. | Outcome | Reading |
| --- | --- | --- |
| 1 | both limits met | the stages help in this case |
| 2 | M(S) and M(E) <= 0.5, but M(S) > 0.7 M(E) | function shown, stages were not needed here |
| 3 | M(S) and M(E) > 0.5 | start model too far away or settings unsuitable; no statement on the stages |
| 4 | M(E) <= 0.5 < M(S) | one stage is better; reported as such |
| 5 | M(S) <= 0.5 < M(E), but M(S) > 0.7 M(E) | the lead is too small: benefit not shown |

Reported without a limit: error of Vp, position of the inclusion, J without a filter,
change of Vs between neighbouring cells.

**Rules.** No setting, measure or limit is changed after the first output (only the time
limit was, see the end of this paragraph). Program:
commit `cbd04e40112d9b758de77b70903603027e45f857`, CPU, one process per arm. At most 16
core hours in all and 7.5 hours per arm; an arm that is not finished by then is stopped,
its last model is evaluated, and F1 is missed. (Raised to 26 core hours and 12 hours per
arm by the Owner after the start of the arms, when only J and the run times of the first
two iterations were known: two arms side by side run slower than estimated.) Nothing
follows for field data: same program for the data, correct source signal, no
attenuation.

**Results (written after the outputs, 2026-12-29).**

Check before the inversion: J of the true model is 8e-6 %, 2e-5 % and 1e-4 % of J of the
start model at 10 Hz, 18 Hz and without a filter. For 10 Hz the program rejects a
gradient run of the *true* model: its largest Vs, 360 m/s, asks for 36 m of level
surface before the sponge, and the slope there is 1.2e-3 instead of 1e-3. This value
therefore comes from a forward run with the evaluation of F3; for the five other values
both ways agree within 0.08 of the limit. The arms are not affected, their start model
has 270 m/s.

| | Limit | Arm S (three stages) | Arm E (one stage) |
| --- | --- | ---: | ---: |
| F1, end | regular | met: 40 (largest number), 40 (largest number), 18 iterations (stagnation) | met: 110 iterations (stagnation) |
| F2, J end / start per stage | < 1 | met: 0.00061, 0.235, 0.338 | met: 0.00012 |
| F3, largest share of the limit | 1 | met: 0.08 | met: below 0.001 |
| M for Vs | 0.5 for S | **0.039** | 0.077 |
| M(S) / M(E) | 0.7 | **0.51** | |
| RMS error of Vs in the same area (start 35.4 m/s) | none | 7.0 m/s | 9.9 m/s |
| M for Vp | none | 0.081 | 0.152 |
| centre of the inclusion (true 0; 13 m) | none | 0.0; 12.9 m | 0.0; 12.3 m |
| J without a filter at the end | none | 6.6e-8 | 4.5e-8 |
| largest change of Vs between neighbouring cells | none | 26 m/s | 33 m/s |

F1 to F3 are met. By the limits fixed before, outcome 1 applies: **the stages help in
this case.** The arms took 8.4 and 9.0 hours.

The longer time limit mattered: after the first limit of 7.5 hours each arm had done 87
iterations and was not finished, so F1 would have been missed in both. M would have been
0.037 and 0.080, the same outcome for the benefit.

Looked at afterwards, no measure: after equal numbers of iterations M of arm S was
smaller throughout (10: 0.05 against 0.24; 40: 0.037 against 0.098; 98: 0.039 against
0.078).

**What the case does not show.**

- That an inversion without stages fails: arm E finds the inclusion too, with twice the
  mean square error.
- A benefit of the second and third stage for Vs. M was 0.037 after the 10 Hz stage,
  0.034 at the lowest in between and 0.039 at the end; the gain comes from the first
  stage. M for Vp fell further, from 0.095 to 0.083 and 0.081.
- How finished inversions compare. J without a filter ended at 168 times (S) and 115
  times (E) J of the true model, and the last step still lowered it by 9 % and 3 %: the
  rule for the end looks at J before that step. The comparison holds for this rule.
- That the first stage is available in the field. The 10 Hz low pass leaves 2 % of the
  energy of the traces used; that is enough here because they carry no noise (with noise:
  section 9).
- That a smaller J means a better model: arm E has the smaller J and the larger error.
- Stages changed after stagnation: the first two ended at the largest number of
  iterations.
- Correct values near the surface: the depth taper holds the uppermost metre near the
  start model, on average 20 to 22 m/s too slow; from 1 to 3 m Vs is too fast by 9 to
  14 m/s, in both arms (a weaker taper at the surface about halves both errors in arm S:
  section 9 of `p6_c1_glaettung_01_contract.md`). Below 25 m the error grows, more so in
  arm E.
- A smooth model: neighbouring cells differ strongly; no smoothing was used.
- The effect of the wider sponge: no arm with 28 m was computed.
- Field data, a wrong source signal, noise on the traces that are used, attenuation.

## 9. Addendum: noise on the traces used, and stages cut at 6 Hz (P6-C1-TIEFBAND-01)

Written after the outputs, 2027-01-01. No program code changes, and the results of section 8
stay as they are. Program: commit `07a868777d7be991cdb9da386d7411e35ec2a23e`. Terrain,
models, grid, positions, offset mute and removed traces are those of section 8 (312 of 369
traces). Two clarifications on this section stand at the end of section 10.

**Question.** Does the inversion with stages hold against noise as strong as the signal in
the lowest band, and does it help to cut the band below 6 Hz, where land data often carry
mostly noise? Whether *missing* low frequencies harm cannot be answered here: only 0.06 % of the
energy of the traces lies below 6 Hz, 2.6 % after the 10 Hz low pass.

**Settings.** Those of arm U in section 9 of `p6_c1_glaettung_01_contract.md` (`SPATFILTER` 3,
`RECTAPER_FLOOR` 0.1, `TOPOTAPER_LENGTH` 3 m, `PRO` 0.01, `MIN_ITER` 5, at most 40 iterations
per stage), except that the last stage has a filter too: `FC_END` 10, 18 and 60 Hz, `ORDER`
4, `WD_DAMP` 0.5, 0.5 and 1.5. The last value keeps the width of the smoothing of arm U,
which had 20 Hz as reference frequency there.

| Arm | Data | `FC_START` | Start |
| --- | --- | --- | --- |
| A | clean | 0 | stage 3 only, from the model of arm U after stage 2 (its stages 1 and 2 are the same) |
| K | clean | 0 | as in section 8; per stage as many iterations as D (stage 1 is that of arm U up to there) |
| C | noise | 0 | as in section 8 |
| D | noise | 6 Hz in every stage | as in section 8 |

**Noise.** Added to the SU files outside the program, the same realisation in C and D, one
random sequence, one factor for all shots and traces. Two parts with equal energy between 6
and 10 Hz (mean over the traces, in the window below), both Gaussian, already running before
t = 0 and cut off there:

- independent for every shot and trace, equally strong everywhere, amplitude spectrum
  `(f/2)^2 / (1 + (f/2)^2) / sqrt(1 + (f/5)^2)` (f in Hz, largest at 4 Hz);
- coherent: for every shot one random series through the whole record, amplitude spectrum
  Gaussian around 8 Hz with a standard deviation of 2 Hz, delayed from trace to trace at 200
  m/s, slower than the surface wave; direction by chance (6 shots one way, 3 the other),
  strength 2^u with u uniform from -1 to 1, scaled to RMS 1 over the shots (0.42 to 1.39).

The factor gives a median signal-to-noise ratio of 0 dB over the 312 traces between 6 and 10
Hz, in the window from 0.05 s + distance / 520 m/s to 0.30 s + distance / 250 m/s (0.6 s at
most). One trace in ten lies below -6 dB, one in ten above +8 dB; the median is about +5 dB up
to 20 m and -3 dB beyond 40 m.

| Stage | C, median in dB | D, median in dB | J of the noise / J(start, clean), C | the same, D |
| --- | ---: | ---: | ---: | ---: |
| 10 Hz | -2.7 | 0.0 | 2.90 | 1.41 |
| 18 Hz | +6.7 | +8.8 | 0.21 | 0.12 |
| 60 Hz | +11.9 | +13.6 | 0.050 | 0.033 |

J of the noise alone is called the noise floor below. It can be computed here because the
noise is known.

**Checks before the arms.** (1) J of the true model differs from the noise floor by at most
0.0006 % of the clean J of the start model, in every stage of C and D (limit 5 %). (2) A new
start from the model of arm U after stage 2 repeats the first two iterations of its stage 3
bitwise (J, steps, models); A and K rest on this. (3) Error of the traces from the 56 m
sponge, measured as in P12 for the vertical traces more than 5 m from the source: 1.6, 0.6
and 0.3 % for the three stages from 6 Hz on, 2.8, 0.9 and 0.5 % without the lower corner.

**Reading, fixed before the arms.** M(Vs) and M(Vp) as in section 8. One arm: M(Vs) <= 0.10
holds, up to 0.5 clearly weakened, above failed. Two arms: a ratio of M(Vs) up to 1.5 is no
clear difference; above 1.5 the arm counts as worse if at least two of five guard measures
agree, else the comparison is not clear. Guard measures and the difference that counts: size
of the mean error of Vs from 0 to 1 m (3 m/s) and from 1 to 3 m (2 m/s), error of the
contrast in the centre (4 m/s), RMS error from 15 to 25 m (1 m/s), error of the horizontal
component, which is not inverted, against clean data (factor 2).

| abs(x) <= 30 m | A | K | C | D |
| --- | ---: | ---: | ---: | ---: |
| iterations per stage | 40, 34, 40 | 10, 7, 6 | 8, 7, 6 | 10, 7, 6 |
| **M(Vs)** | **0.013** | **0.023** | **0.051** | **0.061** |
| M(Vp) | 0.026 | 0.114 | 0.149 | 0.129 |
| roughness of the Vs error (N1), m/s | 1.46 | 1.58 | 1.81 | 1.84 |
| mean error of Vs, 0 to 1 m, m/s | -12.4 | -17.4 | -17.1 | -17.2 |
| mean error of Vs, 1 to 3 m, m/s | +5.9 | +3.0 | +3.7 | +2.8 |
| mean Vs above 300 in the centre, m/s (true 53.8) | 56.0 | 54.7 | 49.1 | 47.6 |
| RMS error of Vs, 15 to 25 m, m/s (start 30.1) | 4.0 | 5.2 | 18.4 | 22.4 |
| distance of the inclusion from its true centre, m | 0.0 | 0.2 | 0.6 | 0.7 |
| horizontal component (312 traces, up to 60 Hz), J against clean data / J(start) | 0.0018 | 0.0061 | 0.0094 | 0.0097 |
| J at the end of the stages / noise floor | | | 0.990, 0.998, 1.016 | 0.980, 0.994, 1.033 |

F1 to F3 of section 8 are met in all arms and stages (F3: at most 0.03 of the limit). The
new parts of the four arms took 2.7 hours, up to three side by side (6.8 hours in sum).

| Comparison | Ratio of M(Vs) | Guard measures that agree | Outcome |
| --- | ---: | --- | --- |
| D against C | 1.20 | 15 to 25 m | no clear difference |
| D against K | 2.70 | centre; 15 to 25 m | D worse |
| D against A | 4.73 | 0 to 1 m; centre; 15 to 25 m; horizontal component | D worse |
| C against K | 2.25 | 15 to 25 m | not clear |
| C against A | 3.93 | 0 to 1 m; 15 to 25 m; horizontal component | C worse |

The first three comparisons were fixed before. C against K was meant as an addition only,
because K has the iterations of D; C against A was added afterwards. From 1 to 3 m the
measure points the other way in D against A and C against A (A worse by 3.1 and 2.2 m/s).
Reported without a limit: D against K gives 9.7 after stage 1 and 3.2 after stage 2, D
against C 1.29 and 1.06. The filter in the last stage changes little: M(Vs) is 0.0129 in A
and 0.0126 in arm U.

**Result.**

- The inversion holds against this noise by the limit fixed before, with and without the
  band below 6 Hz. The inclusion is found.
- Cutting the band below 6 Hz makes no clear difference here. It halves the noise energy in
  the first stage, but the changes the noise makes to Vs are nearly the same in C and D
  (correlation of C - K and D - K from 1 to 25 m: 0.97).
- From 15 to 25 m single features of Vs cannot be trusted with this noise (a judgement, no
  limit was fixed for it). The RMS error is still smaller than that of the start model (18 and
  22 against 30 m/s), but there are patches with errors of up to 47 (C) and 57 m/s (D), larger
  than the error of the start model in 9 and 15 % of the cells. The largest lies below the
  inclusion and is too slow.

**Looked at afterwards: when the deep error arises.** Values after each iteration of the
first stage:

| Iteration | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C: J / noise floor | 1.008 | 1.001 | 0.997 | 0.993 | 0.990 | | |
| C: M(Vs) | 0.172 | 0.095 | 0.096 | 0.121 | 0.194 | | |
| C: RMS error of Vs, 15 to 25 m, m/s | 15.2 | 14.0 | 13.4 | 16.2 | 21.5 | | |
| D: J / noise floor | 1.015 | 1.005 | 0.997 | 0.988 | 0.984 | 0.982 | 0.980 |
| D: M(Vs) | 0.173 | 0.089 | 0.087 | 0.106 | 0.162 | 0.257 | 0.251 |
| D: RMS error of Vs, 15 to 25 m, m/s | 15.9 | 15.2 | 13.8 | 15.7 | 20.7 | 26.4 | 25.1 |
| K: M(Vs) | 0.165 | 0.098 | 0.053 | 0.038 | 0.028 | 0.031 | 0.026 |
| K: RMS error of Vs, 15 to 25 m, m/s | 14.7 | 15.5 | 12.1 | 6.0 | 6.0 | 5.4 | 4.9 |

In this stage the error of Vs rises again at about the iteration where J falls below the noise
floor; without noise it goes on falling, with small ups and downs. J against the *clean* data,
divided by its value at the start, rises as well, from 0.016 to 0.034 (C) and from 0.013 to 0.032 (D) between iteration 6
and the end of the stage: the inversion fits noise. M(Vp) still falls meanwhile. The rule for
the end stops two (C) and four (D) iterations later. In the second stage J falls below the
floor too, without a clear rise of the error. The stages up to 18 and 60 Hz repair Vs well down
to about 10 m, partly from 10 to 15 m (RMS 12.5 to 8.4 m/s in C, 15.4 to 10.4 m/s in D; K 3.0)
and hardly below.

**Two more arms, CR and DR.** Rule fixed after the result above and before their new outputs:
a stage ends after the first iteration with J below its noise floor, else by the old rule. It
took effect in the first stage only (iteration 6 in both); the later stages did not reach the
floor. The first stage of CR and DR is therefore that of C and D up to iteration 6, no new
run, and the deep error after it (13.4 and 13.8 m/s) was known when the rule was fixed; new
are the later stages. The deep error counts as lowered if the RMS error of Vs from 15 to 25 m
falls by at least 1 m/s in both arms.

| | C | CR | D | DR |
| --- | ---: | ---: | ---: | ---: |
| iterations per stage | 8, 7, 6 | 6, 6, 7 | 10, 7, 6 | 6, 7, 9 |
| M(Vs) | 0.051 | 0.044 | 0.061 | 0.039 |
| RMS error of Vs, 10 to 15 m, m/s | 8.4 | 6.3 | 10.4 | 5.9 |
| **RMS error of Vs, 15 to 25 m, m/s** | **18.4** | **12.5** | **22.4** | **12.8** |
| largest error of Vs, 15 to 25 m, m/s (start 32) | 47 | 29 | 57 | 29 |
| RMS error of Vs, 25 to 35 m, m/s (start 30) | 18.9 | 24.5 | 19.7 | 26.7 |
| **M(Vp)** | **0.149** | **0.278** | **0.129** | **0.287** |

- The error from 15 to 25 m is lowered (by 5.9 and 9.6 m/s). M(Vs) shows no clear difference
  for C (ratio 1.15), and the comparison is not clear for D (1.56 with one guard measure). DR
  against CR: no clear difference (0.89). Both stay worse than K (1.96 and 1.74; other
  numbers of iterations).
- The price is Vp, and Vs below 25 m: M(Vp) is about twice as large. It falls late in the
  first stage, from 0.32 and 0.34 after iteration 6 to 0.18 and 0.14 at the end, and the later
  stages do not make up for that. From 25 to 35 m Vs stays closer to the start model, and its
  error is larger by 5.6 and 7.0 m/s.
- So this is a trade and not a new default.

**What the arms do not show.**

- How the results vary with the noise: one random sequence, one strength, one colour.
- Whether the inversion holds without smoothing of the search direction: only `SPATFILTER` 3
  was used.
- The end of A: its last stage stopped at 40 iterations with J still falling (3.7 % over two
  iterations).
- That low frequencies are dispensable. With a start model further away, or more energy
  below 6 Hz, the answer can differ.
- A rule for field data. There the noise floor is unknown and would have to be estimated,
  for instance from the time before the first arrivals; correct source signal, no
  attenuation and the same program for the data are assumed here as before.

## 10. Addendum: cover layer over rock below a hill, start 20 % too slow, with and without the band below 6 Hz (P6-C1-TOMOSTART-01)

Written after the outputs, 2027-01-02. No program code changes, and the results of sections 8
and 9 stay as they are. Program: commit `c17054ef5b3b99204c8568170e9114d9b412fccb`. Case,
runs, measures, limits and the table of outcomes were fixed before the first output. Changed
later, each by an Owner decision and before any model of an inversion was compared with the
truth:

- after the checks with PSV data, before the first SH output: the first stage of L (see the
  checks below), the time limit of L, and the threshold for the SH first arrivals (3 % in
  place of 10 % of the largest amplitude of the envelope);
- after the tomography, before the inversions: the cut of Vs at 550 m/s in the SH start;
- during the inversions: the runs with 0.24 ms in place of the first L and T. An addendum
  written after the start of the runs had said that T is not replaced.

**Question.** Does the inversion below a hill find the ground if there is no usable signal
below 6 Hz, and can a Vs start model from SH first arrivals of the same line stand in for the
missing band? Section 9 could not answer this: cutting below 6 Hz took almost nothing from its
stages, and its start was too close to the truth.

**Answer.** The case does not decide it. Down to 25 m, where the measure ends, the run without
the band below 6 Hz finds the ground from the simple start too. By the table fixed beforehand
this outcome means: case too easy, no statement about missing low frequencies. Below 25 m the
run that has the band is clearly closer to the truth (looked at afterwards).

**Case.**

| | |
| --- | --- |
| terrain | `4 (1 + cos(pi x/35))` m for abs(x) < 35 m, else level: hill of 8 m, slope up to 19.8 degrees |
| cover layer | thickness `8 + 8/(1 + exp(-(x - 12)/3))` m below the terrain (8 m left, 16 m right); Vs `230 (1 - 0.1 sin(2 pi x/120))` m/s, Vp 2.1 Vs |
| rock | Vs 480 m/s at its top, rising by 0.5 m/s per m to at most 500 m/s; Vp 1.85 Vs; sharp boundary |
| density | 1900 kg/m3, known |
| grid | 739 x 276 nodes, DH 0.8 m; strip 32 m; sponge 160 m with rate 122.24 1/s |
| sources | 9 vertical forces on the surface, x from -60 to 60 m every 15 m; sum of two Ricker signals (8 and 20 Hz) with equally high spectra, read from a file, known |
| control shots | x = -37.5 and 22.5 m, in no inversion |
| receivers | 61 on the surface, x from -60 to 60 m every 2 m; vertical component alone; traces up to 5 m from the source are not used (508 of 549 left) |
| observed data | clean; same program, true model, half DH, half of 0.3 ms; resampled for the runs with 0.24 ms, as is the source signal |
| bounds | Vp 300 to 1000, Vs 120 to 550 m/s |
| inversion | settings of arm U in section 9 of `p6_c1_glaettung_01_contract.md`; `WD_DAMP` 0.5 in all stages; at most 40 iterations per stage, `PRO` 0.01, `MIN_ITER` 5 |

**Start models.** Simple start: the same in every column, 20 % too slow, boundary at 12 m
depth everywhere and blurred over about 8 m. SH start: Vs from `tools/denise_tomo` (relative
way, smoothing 30/30, five passes, started from the simple Vs) on 544 first arrivals of clean
SH data computed with `SH_TOPO_FS` 1 and a high pass at 6 Hz. After a constant delay of 25.0 ms
of the picking rule is taken off, the picks meet the eikonal times of the true model with a
median difference of 1.45 ms. Vp stays simple and is raised to at least 1.6 Vs (40 % of the
cells down to 25 m for abs(x) <= 45 m). Vs is cut at the bound of 550 m/s (69 cells).

| Run | Start | Stages | DT |
| --- | --- | --- | --- |
| L | simple | 0 to 5, 0 to 10, 0 to 16 Hz | 0.24 ms |
| H | simple | 6 to 10, 6 to 16 Hz | 0.3 ms |
| T | SH start | 6 to 10, 6 to 16 Hz | 0.24 ms |

`ORDER` is 4, but 8 in the first stage of L, which also uses only pairs up to 90 m (462
traces). L against H compares two whole strategies: L has one stage and up to 40 iterations
more, and a smoothing twice as wide in its first stage. H has another time step than L and T;
its influence was not measured. (H and T in the smoothing contract are other runs.)

The low band is weak here too: 0.29 % of the energy of the traces lies below 6 Hz, 0.06 % below
5 Hz. It is usable because the data are clean, and the first stage of L isolates it: 46 % of the
energy of that stage lies below 5 Hz and 16 % above 6 Hz (with `ORDER` 4: 15 and 61 %).

**Checks before the inversions.** A pair is a source and a receiver at least 6 m apart (504
pairs). Its error is the phase difference between the start model and the data at the named
frequency, continued from the near to the far receivers and given as a time. Beyond half a
period the inversion may fit the wrong cycle.

| Check | Result | Limit | |
| --- | ---: | ---: | --- |
| J of the true model / J of the simple start, largest of all stages | 0.03 % | 5 % | met |
| energy below 5 Hz after the filter 6 to 10 Hz | 0.09 % | 2 % | met |
| simple start: pairs beyond half a period at 5 Hz | 5.4 % | at most 2 % | missed |
| simple start: pairs beyond half a period at 8 Hz | 37.3 % | at least 20 % | met |
| error of the sponge, stage up to 5 Hz | 1.88 % | 5 % | met |
| SH first arrivals against eikonal times, median | 1.45 ms | 3 ms | met |
| SH start: pairs beyond half a period at 8 Hz | 12.5 % | at most 5 % | missed |
| estimated run time of L | 20.1 h | 16 h | missed |

After the miss at 5 Hz the first stage of L got `ORDER` 8 and the limit of 90 m. With both the
share is 0.0 % and the error of the sponge 2.76 %; as they were chosen after the outputs, this
is no independent confirmation. T was computed in spite of its miss, without improving the
start model, and the time limit was raised to 21 h (Owner decisions of 2027-01-01).

**Time step.** L and T were first started with 0.3 ms, which the start models allow. There the
program later rejected trial models because of the time step rule (see below). They were
replaced by runs with 0.24 ms that are otherwise the same, before any model was compared with
the truth. In the runs of the table no trial was rejected for this reason. The first runs are
reported further below.

**Measure and reading, fixed before the first output.** RMS error of Vs for abs(x) <= 45 m,
separately for 1 to 10 m and 10 to 25 m below the terrain, model and truth smoothed vertically
with a Gaussian of 3 m standard deviation (the value at the surface is continued upwards),
divided by the error of the simple start (81.9 and 107.4 m/s). One run: up to 0.32 in both
depths finds the ground, up to 0.71 in both partly, else failed. Two runs: a ratio below 1.22
in both depths is no clear difference; from 1.22 on the run counts as worse if at least two of
six guard measures agree. Guard measures and the difference that counts: size of the mean error
8 m/s, line of 350 m/s 1.5 m, cells worse than in the simple start 5 percentage points, control
shots and horizontal component a factor of 1.5, Vp a factor of 1.22. T must also end at no more
than 0.8 times the error of its own start, in both depths. If the last stage of H ends at the
largest number of iterations, a lead of L counts as not clear. (It did end there; this changes
nothing, as the ratio is below 1.22.)

| | simple start | SH start | L | H | T |
| --- | ---: | ---: | ---: | ---: | ---: |
| iterations per stage | | | 40, 40, 40 | 40, 40 | 40, 40 |
| gradients / trial models | | | 120 / 228 | 80 / 141 | 80 / 157 |
| **Vs error, 1 to 10 m** | 1 | 0.196 | **0.125** | **0.144** | **0.141** |
| **Vs error, 10 to 25 m** | 1 | 0.529 | **0.198** | **0.212** | **0.231** |
| outcome | | | finds | finds | finds |
| mean error of Vs, 1 to 10 m, m/s | -61.0 | +0.1 | -6.8 | -7.7 | -6.4 |
| depth of the line Vs = 350 m/s, RMS error, m | 5.12 | 1.43 | 1.07 | 1.15 | 1.27 |
| cells worse than in the simple start, 1 to 25 m | | 12.1 % | 4.8 % | 5.5 % | 6.0 % |
| control shots, 6 to 16 Hz, J / J(simple start) | 1 | 0.148 | 0.0017 | 0.0028 | 0.0022 |
| horizontal component, 6 to 16 Hz, J / J(simple start) | 1 | 0.222 | 0.0070 | 0.0104 | 0.0088 |
| RMS error of Vp, 1 to 25 m, m/s | 184.8 | 132.6 | 56.2 | 69.5 | 71.7 |
| RMS error of Vs, 10 to 25 m, x < 0 / x > 24 m, m/s | 128 / 61 | 45 / 62 | 15 / 26 | 16 / 29 | 17 / 34 |
| pairs beyond half a period at 8 Hz | 37.3 % | 12.5 % | 0 % | 0 % | 0 % |

The rows from the mean error to Vp are the six guard measures.

| Comparison | Ratio, 1 to 10 m | Ratio, 10 to 25 m | Outcome |
| --- | ---: | ---: | --- |
| H against L | 1.15 | 1.07 | no clear difference |
| T against L | 1.12 | 1.16 | no clear difference |
| T against H | 0.98 | 1.09 | no clear difference |
| T against its own start (limit 0.8) | 0.72 | 0.44 | met |
| after the stage up to 10 Hz, without a limit: T against H | 0.81 | 1.04 | H worse |
| the same, H against L | 1.18 | 0.95 | no clear difference |
| the same, T against L | 0.96 | 1.00 | no clear difference |

F1 to F3 of section 8 are met in L, H and T (F3: at most 0.001 of the limit). The independent
review computed the two Vs errors of all runs again from the model files with its own code:
agreement within 0.003. With another treatment of the surface in the smoothing they change by
up to 0.013. All three runs still find the ground; T against L then is not clear (1.24 from 1
to 10 m, one guard measure) in place of no clear difference.

**Looked at afterwards: below 25 m.** The measure ends at 25 m, and no limit was fixed below.
RMS error for abs(x) <= 45 m, smoothed as above:

| m/s | simple start | SH start | L | H | T |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vs, 25 to 35 m | 94 | 92 | 26 | 35 | 33 |
| Vs, 35 to 50 m | 100 | 100 | 20 | 52 | 60 |
| Vp, 25 to 35 m | 188 | 188 | 36 | 137 | 142 |
| Vp, 35 to 50 m | 199 | 199 | 50 | 200 | 197 |

From 35 to 50 m Vs stays too slow by 50 (H) and 58 m/s (T) on average, in L by 6, and Vp stays
at the start model in H and T. The additional iterations of L are not the reason: after 40
iterations each the error of Vs there is 43, 66 and 66 m/s (L, H, T), after 80 it is 29, 52 and
60. From 25 to 35 m L is behind after 80 iterations (46, 35 and 33). Whether the band below 6 Hz
or the wider smoothing of the first stage of L is the reason was not separated.

**Result.**

- Down to 25 m the inversion finds the cover layer and the rock below the hill in all three
  runs, with clean data and a known source signal. The control shots and the horizontal
  component, which are not inverted, fit as well. Under the thick cover layer (x > 24 m) 0.43 to
  0.56 of the start error is left from 10 to 25 m, left of the centre 0.12 to 0.13.
- Down to 25 m the band below 6 Hz was not needed here, from a start that is 20 % too slow. By
  the table fixed beforehand the case therefore makes no statement about missing low
  frequencies, and none about a start model that replaces them.
- Below 25 m the run with the band is clearly closer to the truth. This is no result of a
  measure fixed before, and the reason is open.
- After the first stage the SH start is narrowly ahead of the simple one, from 1 to 10 m only
  (1.24 against the limit of 1.22; the two guard measures from traces agree, none from the
  model; with the other treatment of the surface 1.17). At the end there is no clear difference.
- All stages ended at 40 iterations, none by stagnation. In the last stage J was still falling,
  by 7.4 (L), 11.4 (H) and 3.7 % (T) over two iterations. "No clear difference" does not mean
  equally good.

**Looked at afterwards: why the case was too easy.** The share of pairs beyond half a period at
8 Hz, the check before the inversions, did not predict how hard the case is. It depends strongly
on the frequency:

| Pairs beyond half a period | 5 Hz | 6 Hz | 7 Hz | 8 Hz | 10 Hz |
| --- | ---: | ---: | ---: | ---: | ---: |
| simple start | 5.4 % | 1.4 % | 18.7 % | 37.3 % | 57.7 % |
| SH start | 0.0 % | 2.8 % | 9.7 % | 12.5 % | 18.5 % |

Why H finds the ground was not tested. Two presumptions:

- It finds its way from the lower edge of its band, where few pairs are beyond half a period.
  Against this speaks that only 6 % of the energy of its first stage lies between 6 and 7 Hz,
  and 81 % above 8 Hz.
- The pairs that are within half a period even at 8 Hz lead the way, mostly the near ones (33 m
  apart on average, the others 69 m). They carry 69 % of J of the simple start in this stage.

The shares at 6 Hz are uncertain by about 4 % of the pairs: the end models of L, H and T, which
fit the data, show 3.8 to 4.0 % there and 0 % at 5 and 7 Hz. All these pairs belong to one shot,
probably because the continued phase slips by one period. Before the next case the start error
should be looked at over the whole band, with the weight of the pairs in J.

**Looked at afterwards: sharpness.** The measure smooths with 3 m. Without smoothing 0.45 to
0.48 of the error of the simple start is left from 1 to 10 m and 0.41 to 0.42 from 10 to 25 m;
the true model blurred by the same 3 m would have 0.50 and 0.32. The boundary of the rock is
found, but not as a sharp one. The SH start has 0.51 and 0.64 by this count, so T improves on
its own start by only about 6 % from 1 to 10 m, and by 35 % from 10 to 25 m.

**Time step rule in an inversion.** The admissible DT, `min(0.45 DH/Vp_max, 1.8/Omega)`
(`Omega` is the norm bound of the curvilinear operator), depends on the model. It falls mainly
with rising Vp, and contrasts between cells lower it a little more. A trial model that breaks the
rule is rejected without a forward run and without a message. It shows only in the line `Exact
PSV line search`, as `trials` larger than `trial_forwards` plus `vpvs_rejected`; that line is
written only with `OPT_ALPHA_ADAPT` 1 or `OPT_LS_FAIL_NEXT_STAGE` 1, and the surplus also counts
trials that change nothing at the bounds or do not descend. The step then shrinks, and the stage
can end as `CONVERGED` although it was only held up. Of eleven test models built within the
bounds used here the worst has an admissible DT of 0.280 ms (0.35 DH/Vp at the upper bound of
Vp); the smallest value of an accepted model is 0.292 ms in L and in T and 0.360 ms in H.

| Run with 0.3 ms | Course | Vs error, 1 to 10 / 10 to 25 m | The run with 0.24 ms after the same stage |
| --- | --- | ---: | ---: |
| start of T | 19 of 35 trials rejected, first stage `CONVERGED` after 13 iterations, no step in the second | 0.190 / 0.512 | 0.212 / 0.316 |
| start of L | rejections from iteration 29 on, 4 in all; stopped by hand at the time limit, 39 iterations of the first stage | 0.223 / 0.359 | 0.244 / 0.350 |

Taken at its word, the first of these would have read as "the SH start is not improved by the
inversion" (0.97 times its own start in both depths). Both first runs miss F1.

**What the runs do not show.**

- Whether the inversion works without low frequencies in general. That needs a case in which H
  fails.
- Why L is ahead below 25 m. That needs runs with the same smoothing.
- Anything for PSV data without SH shots, as far as T is concerned.
- The influence of noise, of an unknown source signal, of attenuation, or of data that do not
  come from the same program.
- A rule for field data.

**Two clarifications on section 9.**

- D against K (ratio 2.70) is the joint effect of the noise and of the lower corner at 6 Hz. An
  arm with the corner and without noise was not computed. C against K (noise alone, 2.25, with
  fewer iterations in the first stage) and D against C (the corner with noise, 1.20) suggest
  that most of it comes from the noise.
- "No clear difference" between C and D means that the difference stays below the limit fixed
  beforehand. It does not show that both are equally good; with the earlier end of the first
  stage the order is even reversed (DR against CR 0.89).
