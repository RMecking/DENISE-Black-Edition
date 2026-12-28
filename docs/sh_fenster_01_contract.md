# SH-FENSTER-01: separate time windows at one receiver in the exact visco-SH FWI

Status: implementation, local tests and ladder case B1 done. Sections 1-8 were
written before the production code. Changed afterwards: the line on the content
of record 208 in section 1, the limit of G4, the check G4s and the note on the
process count in section 7, the results in section 8. Base `27fd3c1bf4c7e3019110563c81e1a79e92c4d441` (merge of pull request 204),
branch `claude/sh-fenster-01`. Owner decisions E1-E7 of 2026-12-28.
Record 208 was reserved for this package by the project coordination on
2026-12-28.
Implementation `src/SH/visco_sh_exact_windows.c`, misfit
`exact_sh_ncc_windows_shot` in `src/SH/exact_sh_misfit.h`. Tests
`tests/test_sh_fenster_01_unit.py` and `tests/test_sh_fenster_01.py`.

Before a content lock: independent review of the diff and the complete
Hosted-CI selection run locally on the final merge tree.

## 1. What changes and what does not

Today a stage has one time window per trace (`TIMEWIN` 1), and it has to
contain the pick. A strong early phase and a weak late phase of one receiver
then share one normalization, and the late phase has almost no influence on
the normalized cross-correlation (`LNORM` 5).

With a window table a stage has up to six windows per receiver. Every window
has its own normalization, weight, offset range, pick files and kill list.

| record 208 `SH_WINDOWS_FILE` | effect |
| --- | --- |
| absent, empty or `-` (default) | unchanged, bitwise |
| name of a table file | stages with rows in the table use their windows; stages without rows are unchanged |

The line of record 208 holds the file name and nothing else, also no comment.

Unchanged in both cases: forward and adjoint recurrences, material, boundary,
the reverse sweep, line search, L-BFGS, preconditioner, bounds, masks, the
filter `TIME_FILT`, the file `<MISFIT_LOG_FILE>.objective`. No CUDA file
changes: the windows act on the host between forward and reverse sweep. A
physical reference case is not needed, because no operator, boundary or
material treatment changes. PSV is not affected.

## 2. The table

ASCII. A `#` starts a comment, empty lines are ignored, CR/LF line ends are
accepted. Every other line has exactly ten entries:

```
# stage window  from_s   to_s  flank  offset_min offset_max  weight  picks  kill
  1     1      -0.005   0.150  100000     0          80        1.0     -      -
  1     2       0.150   0.305  100000     3          40        1.0     -      kill_late.dat
```

- **stage, window**: integers. The windows of a stage are numbered 1..n
  without gaps, n <= 6, each number once, in any order of the lines.
- **from, to**: signed seconds relative to the pick, from < to.
- **flank**: as `GAMMA`, > 0. Outside the full part the weight is
  `exp(-flank d^2)` with the distance d (s) to the full part.
- **offset_min, offset_max**: metres; a trace belongs to the window if
  offset_min <= offset < offset_max. The offset is the binary32 offset of
  `OFFSET_MUTE`. 0 <= offset_min < offset_max.
- **weight**: finite, >= 0. Weight 0 is an observation window (section 4).
- **picks**: `-` takes `PICKS_FILE`; otherwise a file name stem. The file
  `<stem><shot>.dat` holds one time per receiver, as for `TIMEWIN` 1.
- **kill**: `-` for none; otherwise a file in the format of `TRKILL_FILE` on
  the exact visco-PSV path: one row per shot, one number 0 or 1 per receiver
  of this shot, 1 removes the trace from this window. The file must hold
  exactly these numbers.

All numbers are read as binary32.

## 3. Weights and traces of a window

For a trace with pick p the full part of window w is
`[p + from_w, p + to_w]`; sample k lies at `t_k = k DT`. The weight is 1 in the
full part and the flank outside, computed by the same function as for
`TIMEWIN` 1. With `TIME_FILT` 1 the last sample has weight 0, as before.

A trace is *active* in a window of a shot if

1. its offset lies in the range of the window,
2. the kill file does not remove it,
3. `OFFSET_MUTE` of the stage does not remove it,
4. at least one evaluated sample lies in the full part. Evaluated samples are
   k = 2..NT, with `TIME_FILT` 1 k = 2..NT-1.

An inactive trace has weight 0 on all samples. Condition 4 is new compared
with `TIMEWIN` 1. Without it a trace whose window lies behind the end of the
record would enter with the flank alone, and the normalization would raise the
last few samples to the weight of a complete phase. A full part that is cut by
the end of the record is kept and counted in the output.

Pick and kill files are read once, before the first iteration.

## 4. Objective and gradient

With a_w = W_w s, b_w = W_w d (synthetic and observed data after the stage
filter) over the samples k = 2..NT:

    J = sum_w lambda_w sum_shots sum_traces (1 - a_w.b_w / (n_w |b_w|)),
    n_w = sqrt(a_w.a_w + eps_w^2),
    eps_w = floor * mean over the traces of this shot with |b_w| > 0 of |b_w|.

The floor is record 177 (0: 1e-3). Every window has its own eps_w per shot, so
J is the weighted sum of the objectives of runs with one window each. There is
no scaling with the number of traces.

The receiver source of the reverse sweep is the sum of
`lambda_w W_w (-b_w/(n_w |b_w|) + (a_w.b_w) a_w/(n_w^3 |b_w|))` over the
windows. One forward and one reverse sweep per shot, as before. eps_w depends
only on observed data, so the gradient is the exact derivative of J.

**Weight 0.** The window is evaluated and reported. It adds nothing to J or to
the receiver source, not even a rounding error (for the number of processes see
the note on G2 and G6 in section 7).

**Source signal.** With `INV_STF` 3 the signal is estimated with the weights
of window 1 only, `OFFSETC_STF` acts in addition as before.

## 5. Conditions

All conditions are checked before the first iteration. A violation stops the
run with a message; no model and no report file is written.

1. The table can be read and follows section 2.
2. Every stage of the table exists in the workflow file.
3. A stage with rows has `LNORM` 5, `TIMEWIN` 0 and `INV_STF` 0 or 3;
   `NKK_SCOPE` (record 176) is 0.
4. At least one window of the stage has weight > 0; with `INV_STF` 3 window 1
   has weight > 0.
5. All pick and kill files of the stage can be read and are complete.
6. The full parts of two windows with weight > 0 do not overlap on any trace
   that is active in both: max(from) < min(to) is an overlap, a common end
   point is not. Flanks may overlap. Observation windows may overlap
   everything.
7. No window is without an active trace in all shots. A shot without an active
   trace in a window is allowed and counted in the output; with `INV_STF` 3
   every shot needs an active trace in window 1, with `OFFSETC_STF` > 0 one
   with offset < `OFFSETC_STF`.
8. Record 208 is set only in the exact visco-SH FWI (`PHYSICS` 5, `MODE` 1,
   `L` > 0).

`TIME_FILT`, `OFFSET_MUTE`, `ITERMAX` 0, `READREC` 2, shot groups, several
processes, `INVMAT1` 1 and 3, the CUDA backend and all optimization options
can be combined with the table.

## 6. Reports

Both files are written by the first process when the table is set. They are
created before the first iteration.

`<MISFIT_LOG_FILE>.windows`, one row per iteration and window:

```
# DENISE SH windows, format 1
# stage iteration window weight misfit weighted_misfit share traces negative
```

`misfit` is the sum of 1 - c over shots and traces, `weighted_misfit` is
weight times misfit, `share` is its part of J, `traces` counts the traces with
observed energy in the window, `negative` those with c < 0. The row belongs to
the model at the start of the iteration. With `ITERMAX` 0 the iteration is 0.

`<MISFIT_LOG_FILE>.window_traces`, one row per shot, window and trace with
observed energy in the window:

```
# DENISE SH window traces, format 1
# stage iteration shot window trace offset_m correlation energy_share
```

It is written at the first iteration of every stage and with `ITERMAX` 0.
`trace` is the number of the receiver in the receiver file (after removal of
duplicates), `correlation` is c including eps_w, `energy_share` is |b_w|^2
divided by the energy of the filtered observed trace over the evaluated
samples.

A negative correlation is only reported (E6).

At the start of a stage one line per window goes to the standard output:

```
Exact SH windows: stage 1 window 2 from 1.500000e-01 to 3.050000e-01 flank 1.000000e+05 offset 3 .. 40 weight 1 traces 480 shots_without_trace 8 cut_at_record_end 12 outside_record 0
```

`outside_record` counts the traces that fail only condition 4 of section 3.

## 7. Checks

The limits were fixed by the Owner before the code (E7 and the check list of
the proposal). One limit was changed afterwards, see below the table.

| No. | check | limit |
| --- | --- | --- |
| G1 | without a table against the base: `LNORM` 2, 5, 8, with and without `TIMEWIN`, with `INV_STF` 3, two processes | all output files byte-identical; all existing SH tests pass |
| G2 | one window in the table against `TIMEWIN` 1 with the same numbers | bitwise |
| G3 | J with two and with three windows against the sum of the single runs, weights not 1 | <= 1e-12 relative |
| G4 | raw gradient of these runs against the weighted sum of the single gradients | <= 5e-6 relative (first 1e-6) |
| G4s | receiver source of several windows against the weighted sum of the single sources, in double precision | <= 1e-13 relative |
| G5 | gradient against central differences, Vs, two windows | <= 5e-3 |
| G6 | an observation window with weight 0 added | J, gradient and model bitwise |
| G7 | source signal with window 1 against a run with window 1 only | bitwise |
| G8 | own picks, offset limits, kill file, empty shot, window beyond the record end, against an independent Python calculation | <= 1e-6 |
| G9 | report: sum against J; every trace against Python; number of negative correlations | <= 1e-12; <= 1e-6; exact |
| G10 | two processes against one; two shot groups against one | J <= 1e-6; groups bitwise |
| G11 | every forbidden input of section 5 | stop with the right message, no model written |
| G12 | seven built-in faults in copies | every one is found |

**Change of G4.** The first limit was 1e-6. With three windows and no
`TIME_FILT` the density gradient differed by 1.7e-6; the other three cases
passed. The cause is the binary32 arithmetic of the wavefields, not the sum
over the windows: with one window, where nothing is added, a change of its
weight alone gives up to 2.7e-6 in the density gradient. The Owner set the
limit to 5e-6 on 2026-12-28, after this result. G4s tests the sum itself,
before the binary32 wavefields; it was a unit test before and became a check of
this list with the change. With aggressive compiler options and other weights up
to 4.0e-6 was seen: a value just above the limit is not by itself a defect.

**G2 and G6, number of processes.** Bitwise equality was tested at program
level with one process and for the receiver source and J with one to four
processes. It is not guaranteed for more processes or another MPI library: the
order in which MPI adds the parts of a sum can depend on the length and the
position in the array. Then the last bits can differ.

The seven faults: the weight is forgotten; eps from all windows together; the
receiver source is overwritten instead of added; the second window takes the
picks of the first; the source signal from all windows; killed traces are
counted; an observation window acts on the gradient.

Norms: G4 is the maximum norm of the difference divided by the maximum norm of
the reference, for each parameter class. G8 is absolute for the correlation
(at most 1 in magnitude) and the energy share, relative for J.

Additional time on the hosted runners: at most 3 minutes. What exceeds this is
run locally.

## 8. Ladder case B1

Fixed before the run, computed on 2026-12-28 on Rechner 4 with the
sources of this package.

Grid 328 x 116, spacing 0.25 m, 11 shots, 61 receivers, known source signal, noise-free
data of the same program, full band, only Vs updated, L-BFGS, `OPT_BOUNDS` 1
with 100 to 600 m/s, two stages with 30 iterations each, one GPU. Stage 1 is
the same in both arms: one window from -20 to +100 ms after the pick. Stage 2:
arm E one window from -20 to +250 ms, arm Z two windows from -20 to +100 ms
and from +100 to +250 ms with weights 1 and 1, both for all offsets. The late
window holds only 0.2 % of the energy of a trace between 3 and 30 m (median),
but 18 % from 31 to 40 m and 87 % beyond 40 m.

| measure after 60 iterations | E | Z | limit | result |
| --- | --- | --- | --- | --- |
| M1 stage 1 of both arms byte-identical; report against Python; J falls in every iteration | | | identical; 1e-3 | met: 360 files; 1.2e-6; yes |
| M2 mean 1 - c, late window, 3 to 30 m | 0.0235 | 0.0103 | Z <= 1.05 E, benefit <= 0.80 E | 0.44: benefit |
| M3 mean 1 - c, early window, all offsets | 0.00008 | 0.00034 | Z <= E + 0.01 | not worse |
| M4 Vs error in the evaluation area, start = 1 | 0.545 | 0.562 | Z <= E + 0.02, benefit <= E - 0.02 | not worse, no benefit |

GPU against CPU, arm Z with three iterations per stage: J and models of all
iterations and the Vs gradient of the first iteration of both stages are
bitwise equal.

**The evaluation was changed after its first result.** The rule for M1 compared
all files named after stage 1 and first reported a fault of the program,
because 15 files existed in arm E only. They are helper files (`*.denise.*`,
`*_source_signal.*`) that the calculations after the inversions wrote next to
the model of stage 1 that they had read. The second evaluation leaves them out
and compares the remaining 360 files; everything else is unchanged. An
independent review confirmed this from time stamps, checksums and the source.

What this shows: with a window of their own the weak late waves between 3 and
30 m are fitted better, here by a factor of 2.3. The fit of the early waves is
4 times worse than in E, on a very low level. It does not show a better model:
the Vs error of Z is 0.017 higher, close to the limit of 0.02. As soon as the early
waves fit, the late window holds nearly the whole objective (96 to 99.8 % in
stage 2), because every trace of a window counts the same whatever its energy.
The choice of the weights is therefore part of every application. The case has
no noise and says nothing about field data.
