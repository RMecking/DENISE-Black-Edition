# SH-QUELLSIGNAL-01: equal trace weights and a lower offset limit in the source estimation of the exact visco-SH FWI

Status: implementation and local tests done; ladder case B1 computed on
2026-12-30 and **missed on clean data (M3)**, with a benefit on disturbed data
(section 7). Accepted by the owner on 2026-12-30 with the limited claim at the
end of section 7. Base `f4878556a02f8ec3f32d29e699b74b73b7aedc05` (merge of pull request
210), branch `claude/sh-quellsignal-01`. Owner decisions E1-E5 of 2026-12-30.
The definition, the forbidden input, the checks and their limits, and the
ladder case were fixed in the package proposal before the code was written;
this document was written after the code. Changed after the first test run: the
steps of G7 (section 6). Added after an independent review of the diff: the stop
at anything that follows a value (section 4), the check at the upper offset
limit and the noise estimate of G7 (section 6).

Extends `docs/sh_s3_stf_contract.md`, `INV_STF` 3. Implementation
`src/SH/visco_sh_exact_stf_shot.c`; the estimator
`src/SH/visco_sh_exact_stf.c` is unchanged. Tests
`tests/test_sh_quellsignal_01.py`.

Before a content lock: independent review of the diff and the complete
Hosted-CI selection run locally on the final merge tree.

## 1. What changes and what does not

`INV_STF` 3 estimates the source signal of every shot once per stage with the
weights of the objective. Strong traces therefore dominate the estimate, and
only traces beyond `OFFSETC_STF` can be left out. In land data the traces next
to the source are often much stronger than the model predicts.

| record | name | value | effect |
| --- | --- | --- | --- |
| 209 | `STF_TRACE_NORM` | 0 (default, also if absent) | weights of the objective, as before |
| | | 1 | every trace counts the same (section 2) |
| 210 | `STF_OFFSET_MIN` | 0 (default, also if absent) | no lower limit, as before |
| | | > 0, in m | traces with a smaller offset do not enter the estimate |

What this package claims: a source estimate made up to now with separate scripts
is a selectable and reproducible part of the program. Whether it improves the Vs
model is a separate question (section 7).

Both records hold for all stages with `INV_STF` 3. They change the estimated
signal only: the objective keeps every trace and its weights. With both records
0 or absent every output is bitwise as before. Forward and adjoint
calculations, boundaries, material and the CUDA code are unchanged.

## 2. Definition

Per shot, with the notation of the S-3 contract: g_i the trace of receiver i
for a unit impulse, d_i the recorded trace, both after the stage filter; W_i the
weights of the objective (with a window table those of window 1); norms over the
samples k = 2..NT of the objective.

**Traces.** Trace i is used if `STF_OFFSET_MIN` <= offset, offset < `OFFSETC_STF`
(if > 0), |W_i d_i| > 0 and |W_i g_i| > 0. The offset is the binary32 value of
the S-3 contract. At least 4 traces per shot are needed.

**Signal with `STF_TRACE_NORM` 1.** u minimises

    1/2 sum_i | W_i (g_i * u) / |W_i g_i|  -  W_i d_i / |W_i d_i| |^2  +  eps/2 |u|^2

on the support of the S-3 contract. eps is `EPS_STF` times the mean diagonal of
the normal matrix of this problem. Then v = c u with

    c = median over the used traces of |W_i d_i| / |W_i (g_i * u)|.

c is positive, so the sign of the signal comes from u. With an even number of
traces the median is the mean of the two middle values.

**Signal with `STF_TRACE_NORM` 0.** The estimate of the S-3 contract with the
lower limit in addition.

The signal is fixed until the stage ends, so the existing adjoint is the exact
gradient, as in the S-3 contract.

**Why both traces are normalised.** Division by |W_i d_i| alone gives a nearly
empty recorded trace a very large weight. With the division of both traces it
counts like any other one.

**Example.** Four traces with two samples of the objective, a signal of one
sample, no window, eps = 0:

| trace | g_i | d_i |
| --- | --- | --- |
| 1 | (1, 0) | (4, 0) |
| 2 | (1, 1) | (1, 1) |
| 3, nearly empty | (1, 0) | (0, 0.01) |
| 4 | (1, 0) | (2, 0) |

- `STF_TRACE_NORM` 1: the four terms are (u-1)^2, (u-1)^2, u^2 + 1 and (u-1)^2,
  so u = 3/4. The ratios |d_i| / |g_i u| are 16/3, 4/3, 1/75 and 8/3, their median
  is c = 2, and v = 3/2.
- `STF_TRACE_NORM` 0 (weights of the objective): v = 8/5; the strong traces decide.
- Division by |d_i| alone: v = 1.75e-4; the nearly empty trace decides.

`test_definition_by_hand` holds these numbers, for the same function that G2
compares with the program.

**Limits of the definition.** The computed trace is normalised for an impulse,
not for the unknown signal. In the true model with clean data the estimate
therefore differs slightly from the true signal (G6: 1.4 %). A trace that holds
only noise also counts like any other one. The amplitude is right on average
over the traces, not per trace; `STF_TRACE_NORM` 1 is therefore restricted to
`LNORM` 5, which does not depend on it.

## 3. Report

For every shot at the first evaluation of a stage, in addition to the lines of
the S-3 contract and only if one of the records is set:

    Exact SH STF: stage <n> shot <s> STF_TRACE_NORM <0|1> STF_OFFSET_MIN <m> weakest trace <i> strength/median <x> amplitude factor <c>

The strength of a trace is |W_i d_i| / |W_i g_i|; x is the smallest one divided
by the median of the used traces, i its receiver number. The line
`... eps <eps> traces <used> of <total>` counts the used traces of section 2. The
printed term E belongs to u, D to v.

## 4. Forbidden input

The program stops before the first iteration if

- `STF_TRACE_NORM` is not 0 or 1, or `STF_OFFSET_MIN` is negative or not finite;
- anything but blanks follows one of the two values on its line, for example 0.5
  for `STF_TRACE_NORM`, a decimal comma, a unit or a comment;
- one of the records is set and no stage has `INV_STF` 3, or a stage has
  `INV_STF` 1;
- `STF_OFFSET_MIN` >= `OFFSETC_STF` > 0 in a stage with `INV_STF` 3;
- `STF_TRACE_NORM` is 1 and a stage with `INV_STF` 3 has another `LNORM` than 5;
- one of the records is set outside the exact visco-SH FWI (`PHYSICS` 5,
  `MODE` 1, L > 0), P/SV included;
- with a window table: a shot has fewer than 4 traces of window 1 in the offset
  range.

Fewer than 4 used traces without a window table, or because recorded traces are
empty, are found at the first evaluation of the stage. The program then stops
with the shot number, in a later stage after the results of the stages before.

## 5. Use

Records 209 and 210 are lines 209 and 210 of the input file, so records 1-208
have to be present (`SH_WINDOWS_FILE = -` for record 208 if it is not used).

    STF_TRACE_NORM = 1
    STF_OFFSET_MIN = 2.0

in the workflow `INV_STF` 3, `OFFSETC_STF` as upper limit, `EPS_STF` 1e-3 and
`LNORM` 5. `STF_LENGTH` (record 134) should not be longer than the part of the
record in which the signal is visible; the trigger should lie at time 0 of the
record (S-3 contract, section 3, "Start of the estimated signal"). Both limits refer to the straight distance
between source and receiver including the difference in height, as in the S-3
contract and in the window table. The lower limit depends on the source and
the receivers of the survey; there is no automatic choice, and a value that
worked for one profile is no default for another one. Every stage estimates the
signal again, so a change of frequency band or offset range belongs into a new
stage.

Use the two records if the traces next to the source are disturbed or much
stronger than the rest. If they are good, leave the records at 0: in the ladder
case with clean data (section 7) both records together made Vs worse, and each
record alone made the shape of the signal at the start model worse. A likely
reason, not tested, is that near traces depend least on errors of the start
model.

## 6. Checks

Limits fixed before the first run. Fixture of SH-FENSTER-01 (32 x 32 nodes, five
shots, six receivers) with strong near traces, one reversed and one nearly empty
trace per shot.

| no. | check | limit | result 2026-12-30 |
| --- | --- | --- | --- |
| G1 | records absent against the previous program: ten workflows (`LNORM` 2, 5, 8, 16; `INV_STF` 0, 1, 3; filter, window), each with one process, two processes and two shot groups; both records 0 against absent (three workflows) | all output files equal | equal |
| G2 | signal against an independent dense solution, six cases | 1e-4 | 3e-7 |
| G3 | recorded traces multiplied by 0.01 to 100: shape of the signal | 1e-5 | 4.4e-8 |
| G4 | traces below the limit changed; a trace exactly at the lower limit counts, one exactly at the upper limit does not | signal bitwise equal; number of traces | equal; met |
| G5 | empty trace against the same trace in a kill list; nearly empty trace against the dense solution | bitwise; 1e-4 | equal; 3e-8 |
| G6 | true model, clean data: shape error; amplitude | 0.02; 0.95 to 1.05 | 0.014; 0.999 |
| G7 | gradient (Vs) against central differences of J with the fixed signal; J against the run with this signal as known source | 5e-3; 1e-6 | 1.2e-3; met |
| G8 | two stages: signal fixed in a stage, new in the next one, equal to a run that starts there | bitwise; 1e-6 | equal; 0 |
| G9 | two processes: J and signal; two shot groups | 1e-6; bitwise | 0; equal |
| G10 | window table: signal depends on window 1 only | bitwise | equal |
| G11 | 29 forbidden inputs, one of them for P/SV, two of them also with two processes | stop with the right message, no model of an iteration | met |
| G12 | seven faults in copies of the program | each found | found |

G12 is part of the Hosted-CI selection (about half a minute on two cores of a
laptop); the other checks are integration tests and run locally.

**G7, changed steps.** The first run used the steps 0.2 and 0.1 of
SH-FENSTER-01. The case without filter and window missed the limit at step 0.1.
The test now uses the steps 0.4 and 0.2 of SH-S3 with the same limit, and a
second direction along the gradient; the owner confirmed these steps on
2026-12-30. A step is a factor of the direction: with
the first direction 0.1 changes Vs by up to 4 m/s, with the second one by up to
0.4 m/s. Relative errors of the case without filter and window:

| step | first direction | expected from noise alone | second direction |
| --- | --- | --- | --- |
| 0.1 (first run only) | 1.7e-2 | 1.0e-2 | 3.0e-4 |
| 0.2 | 1.2e-3 | 5.2e-3 | 1.6e-4 |
| 0.4 | 9.2e-4 | 2.6e-3 | 2.9e-5 |
| 0.8 (not in the test) | 1.1e-2 | 1.3e-3 | 4.1e-5 |

The noise is the binary32 noise of J (3.5e-9 to 3.7e-9 relative, measured twice);
the slope along the first direction is only 3.4e-6 of J. The previous program
with the same signal as known source gives the same error at step 0.1. At step
0.2 the expected noise still equals the limit, so the result of this case along
the first direction is no evidence for an accuracy of 5e-3. That evidence comes
from the other three cases: the second direction, whose slope is 70 times
larger, and both directions with filter and window (errors at most 1.6e-4).

**Faults of G12:** division by the recorded strength only; strength without the
time window; lower limit also in the objective; no amplitude factor; "at" and
"below" exchanged at the lower limit; the same at the upper limit; weights of
the previous stage used again.

## 7. Ladder case B1

The arms, measures and limits were fixed before the run.

Grid 328 x 116, spacing 0.25 m, 11 shots, 61 receivers at 1 m, only Vs updated,
`LNORM` 5, L-BFGS, `OPT_BOUNDS` 1 with 100 to 600 m/s, full band, one window
from -20 to +250 ms after the pick, two stages with 30 iterations each.

| arm | source signal |
| --- | --- |
| W | known |
| H | `INV_STF` 3, offsets below 10 m, as before |
| N | `INV_STF` 3, 2 to 10 m, `STF_TRACE_NORM` 1 |

`EPS_STF` 1e-3 and `STF_LENGTH` 0.25 s in H and N. Every arm with clean and with
disturbed data: noise, ringing on the two nearest traces, one reversed and one
six times too strong trace per shot, traces below 2 m four times stronger, one
nearly empty trace (0.2 %) per shot between 2 and 10 m.

| measure after 60 iterations | not worse | benefit |
| --- | --- | --- |
| M1 J falls in every iteration of a stage; signals against Python | has to hold; 1e-3 | |
| M2 Vs error, disturbed data (start = 1) | N <= H + 0.02 | N <= H - 0.03 |
| M3 Vs error, clean data | N <= H + 0.02 | |
| M4 misfit of the two control shots with known signal, disturbed data | N <= 1.10 H | N <= 0.80 H |
| M5 shape and time error of the signals; distance to W | reported only | |

If an arm ends early, its last accepted model counts. The disturbances resemble
the data for which the method was made; a benefit is evidence for such data
only.

**Result (2026-12-30, one GPU, "Rechner 4").** All six runs did 60 iterations.

| Vs error (start = 1) | W | H | N |
| --- | --- | --- | --- |
| disturbed data | 0.566 | 0.886 | 0.652 |
| clean data | 0.543 | 0.570 | 0.652 |

| measure | value | verdict |
| --- | --- | --- |
| M1 | J falls in every iteration; signals 4.7e-8; trace counts equal | met |
| M2 | N - H = -0.234 | benefit |
| M3 | N - H = +0.082 | **worse** |
| M4 | N / H = 0.29 (0.0068 against 0.0234; W 0.0003) | benefit |

By the rule fixed before the run (one measure worse) the case is **missed**.
Nothing was tuned afterwards. The new estimate gives the same Vs error with
clean and with disturbed data; it does not reach the known signal.

**Limited claim, accepted by the owner on 2026-12-30.** The estimate with equal
weights and a lower offset limit is selectable in the program. On B1 it improves
Vs clearly if the near traces are disturbed. With clean data it is worse than
the previous estimate. The default stays off.

M5, median over the shots: shape error of the signal H 0.80 / 0.43 and N 0.37 /
0.31 (disturbed data, stage 1 / 2), H 0.12 / 0.08 and N 0.38 / 0.20 (clean
data). The amplitude of H with disturbed data is 4.8 / 2.9 times the true one,
that of N 1.2 / 1.1 times. Time errors are 0.4 to 1.4 ms.

Added after the result, no measure: shape error of the signal at the start
model with only one of the two records.

| | clean data | disturbed data |
| --- | --- | --- |
| both 0 (H) | 0.12 | 0.80 |
| `STF_OFFSET_MIN` 2 only | 0.26 | 0.54 |
| `STF_TRACE_NORM` 1 only | 0.53 | 0.52 |
| both (N) | 0.38 | 0.37 |

GPU against CPU with arm N, 3 + 3 iterations: J, raw Vs gradient and signals
equal.

## 8. Not included

P/SV, `INV_STF` 1 with equal weights, a new estimate within a stage, time shifts
between shots, an automatic choice of the limits.
