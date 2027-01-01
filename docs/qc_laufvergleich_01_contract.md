# QC-LAUFVERGLEICH-01: read-only comparison of two existing SH-FWI runs

Status: stage 3. Sections 1-9 were written before the first line of code and
before any output; section 10 lists later changes. Base
`f4878556a02f8ec3f32d29e699b74b73b7aedc05`. Owner decisions of 2026-12-30: L1-L9
of the task packet and Q1-Q5 of the stage 1 proposal.

## 1. Scope

    python -m tools.denise_compare vergleich.json

compares two existing runs of the exact visco-SH FWI (`PHYSICS` 5, `LNORM` 2 or
5, with or without a window table) against the same observations and writes a
report with a fixed structure. Every setting stands in the call file.

Workflow only. No solver is started, nothing in a run folder is written, no
deck, record, objective or existing command of `denise` changes. The same
package repairs two faults of `tools/denise_case` (section 8).

What a run leaves behind, and what follows from it:

- The FWI stores **no synthetic seismograms**, and neither does an evaluation
  with `ITERMAX` 0. They come from a separate forward run (`MODE` 0) at the
  final model. Without it there is no judgement on the data.
- That stored traces belong to a model is read from the deck of the forward run
  (`MFILE`). This is an assignment, not a proof, and the report says so.
- Trace, receiver and shot numbers and the start time are 0 in the SU headers
  of the program. Shots and receivers are identified by coordinates only.
- Sample n (from 1) lies at n·`NDT`·`DT`.
- At a stage end by the `PRO` rule or by `ITERMAX` the program names the model
  it writes: `Model at the stage end: stage <n> iteration <k> file <name>`. A
  stage that ends without an accepted step writes `_stage_<n>` without this line
  if record 137 is 1, also when it is the last stage; with 0 the run stops and
  writes no stage model. Programs before
  this line existed write no model for the iteration in which a stage ends by the
  `PRO` rule with `INV_MOD_OUT` 1, and none at all for a stage that ends with
  `ITERMAX` and `INV_MOD_OUT` 0. The tool counts log rows and models and reports
  a missing one.
- `MISFIT_LOG_FILE` holds J before the iteration in column 5 and J of the
  accepted step in column 7. J of different stages is never compared.

## 2. Call file

JSON, UTF-8. Unknown or missing keys stop the call (exit code 2, no report).
Paths are relative to the folder of the call file; paths inside `runs` and
paths inside a deck are relative to the `folder` of the run, which is the
folder in which `denise` was started.

| Key | Content |
| --- | --- |
| `format` | 1 |
| `title`, `output` | text; output folder |
| `observed` | `traces` (prefix as `DATA_DIR`), `sources`, `receivers`, `picks` (prefix as `PICKS_FILE`) |
| `runs.A`, `runs.B` | `name`, `folder`, `fwi` (deck or null), `stdout` (file or null), `workflow` (file or null), `model` (prefix or null = last complete state), `forward` (deck of the forward run or null), `evaluation` (deck of the `ITERMAX` 0 run or null) |
| `start_model`, `true_model`, `area_mask` | prefix, prefix, file (one byte per grid point, model order); each may be null |
| `windows` | list of `name`, `from_s`, `to_s`, relative to the pick |
| `flank_per_s2` | decay of the window flanks |
| `offset_classes_m` | increasing edges; a class is [lower, upper) |
| `filter` | null, or `low_hz` (0 = none), `high_hz` (0 = none), `order` |
| `max_lag_s` | search range of the time shift |
| `min_snr` | null, or `ratio` and `noise_s` (two times relative to the pick) |
| `roles` | `inversion`, `source`, `development`, `final`: shot lists such as `1-11, 14`; every shot has at most one role |
| `shot_labels` | null, or an object run number: field number |
| `decision` | null, or `measure`, `min_relative`, `min_absolute`, `min_shot_share`, `min_shots`, `model_min_absolute` |
| `examples` | `shots`, `offsets_m` |

`runs.X.fwi` may be null if only a model and its forward run exist, for example
for the start model. Then `model` is mandatory.

The output folder must lie outside every run folder and outside the folder of
the observations. If it exists it may hold only files of this tool.

## 3. Identity

Each line is one row of the report with the values of A and B. A violated
mandatory line makes the judgement on the data "nicht auswertbar".

| Line | Rule |
| --- | --- |
| model of the forward run | `MFILE` names the compared model or a copy with identical bytes |
| kind of the forward run | `MODE` 0, `PHYSICS` 5, `SEISMO` 1 |
| grid and time step | `NX`, `NY`, `DH`, `DT`, `TIME`, `NDT` equal in the forward run, the FWI and between A and B |
| time axis | sample count and interval of every synthetic and observed trace equal; equal start time (`delrt`); interval agrees with `NDT`·`DT` to 1 µs |
| sources | every source of the forward run is found once in the observed source list (1 mm), header coordinates agree |
| receivers | per shot exactly the receivers of the observed list, each once (1 mm), for A, B and the observations |
| values | all samples finite |
| shots | A and B hold the same shots |

A shot of the call that no forward run contains is reported as "Synthetik
fehlt" and enters nothing. If only one run holds a shot or a trace, the
comparison is invalid.

Reported without invalidating: different source signals (then the report says
that whole workflows are compared, not the models alone), other differences of
the decks, a compared model that is not the last state of the run.

Source signals are compared by the files `<MFILE>_source_signal.*` of the
forward run if they exist for every shot, otherwise by `QUELLART`, the source
file and `SIGNAL_FILE`. If neither is conclusive the line reads "unbekannt".

## 4. Measures

The same steps act on the observed trace d and the synthetic trace u: filter
(if given; causal Butterworth, low pass then high pass, modelled on the stage
filter of the program but not the same code), then the window. No
normalization, no shift, no change of sign.

Window weight w = 1 on [pick + from, pick + to], exp(−`flank_per_s2`·distance²)
outside, as in the program. Samples n = 2..NS count, with a filter n = 2..NS−1,
as in the objective.

| Measure | Definition |
| --- | --- |
| `relative_error` | ‖wu − wd‖ / ‖wd‖ |
| `correlation` c | (wu·wd) / (‖wu‖ ‖wd‖); `one_minus_c` = 1 − c |
| `rms_ratio` | ‖wu‖ / ‖wd‖ |
| `best_correlation`, `lag_ms` | largest c(τ) of w(t)u(t+τ) with w(t)d(t), τ a multiple of the sample interval, \|τ\| ≤ `max_lag_s`; positive = synthetic later |
| `energy_share` | ‖wd‖² / ‖d‖² |

- The window of d stays, the window of u moves with τ. At equal values the
  smallest \|τ\| counts.
- `lag_at_edge`: the best τ lies at the end of the range; the lag is marked and
  left out of the medians.
- `polarity_suspect`: the largest −c(τ) exceeds the best c(τ) by more than 0.1.
  Reported, never corrected.
- `weak_synthetic`: ‖wu‖ < 10 ε with ε = floor · mean ‖wd‖ over the traces of
  the shot, floor = `NKK_FLOOR` or 0.001. There c and the correlation of
  `LNORM` 5, which has ε in the denominator, differ.
- A synthetic trace without energy has c = 0.

Traces that do not count are listed with reason and number: outside all offset
classes, window without samples in the record, no observed energy, signal to
noise below `min_snr` (RMS of d in the full part of the window over the RMS of
d in `noise_s`; no noise samples counts as not decidable and is excluded). All
reasons depend on d only, so A and B always use the same traces.

## 5. Aggregation and decision

1. Per shot, offset class, side and window: median over the receivers.
2. Per shot: difference B − A.
3. Over the shots: median, quartiles, number of shots per sign, all values.

A cell is an offset class times a window, both sides together. With M_A, M_B
the medians over the shots and D the median of the differences of the measure
of the call (`one_minus_c` or `relative_error`; smaller is better), B is
**clearly better** in a cell if

- D ≤ −`min_absolute`, and
- −D ≥ `min_relative` · M_A, and
- at least `min_shot_share` of the shots have a difference below 0.

A correspondingly with exchanged roles. A cell with fewer than `min_shots`
shots does not count.

| Cells | Conclusion on the data |
| --- | --- |
| only B clearly better somewhere | "B" |
| only A | "A" |
| neither | "nicht unterscheidbar" |
| both, in different cells | "gegenläufig" |
| no `decision` | "keine Rangfolge" |
| identity violated, traces missing, no cell counts | "nicht auswertbar" with the reason |

The shots that decide are those with the role `final`; without such shots
`development`; without those `inversion`, and then the report says that the
data show the fit, not a prediction. Shots with the role `source` never decide.

The model is judged separately and only with a true model: E = RMS(Vs − true) /
RMS(start − true) over the area mask (without mask the whole grid; without
start model the denominator is 1 m/s). The smaller E wins if the difference is
at least `model_min_absolute`; otherwise "nicht unterscheidbar".

"Vergleich ohne Wellenformen" is the headline if the synthetics of one or both
runs are missing. Models, history and the values of the program are shown then;
window reports of the program do not replace the traces.

## 6. State of a run

- **vollständig**: the standard output is there and ends with the closing line
  of the program, and the model of the last accepted iteration exists.
- **unvollständig**: the closing line is missing, or the model of the last
  accepted iteration is missing, or stages announced in the standard output never began.
- **unbekannt**: no standard output was given and nothing else is missing.

An incomplete run can be compared; the last complete state is named at the top
of the report.

## 7. Output

`bericht.html` (one printable file, four views: Urteil, Eingang, Wellenformen,
Verlauf und Modell), `spuren.csv`, `schuesse.csv`, `ergebnis.json`. No time of
day, no absolute path. `ergebnis.json` holds the SHA-256 of every file read.
Colour maps use the PNG writer of `tools/denise_case`; lines, axes and text are
inline SVG. No new dependency. Older result files in the output folder are
removed before the comparison starts, so a stopped call leaves no old report.

Exit code 0: report with a judgement on the data (or "keine Rangfolge"); 1:
report written, data "nicht auswertbar"; 2: call unusable, no report.

## 8. Repairs in `tools/denise_case`

| Fault | Repair |
| --- | --- |
| F1: `qc-data` writes every run to `qc/data`, `report` reads it for any run | results per run under `qc/runs/<run>/`; the record holds the run name and the SHA-256 of the trace files and figures and is checked before anything is shown; older results without this proof are named as unconfirmed and not shown |
| F1, same kind | the shared `qc/validation.json` no longer stands in for the validation of a run without saying so |
| F1, same kind | `report-rtm` reads the checked record of `true_forward`; the protected baseline includes the new folder |
| F2: completeness counts traces per shot | each shot and component must hold exactly the expected receivers, each once |
| F2, same kind | a receiver identity taken from the order in the file is not complete |

## 9. Checks and limits

| No. | Check | Limit |
| --- | --- | --- |
| V1 | forward run of B entered for A | "nicht auswertbar", names the wrong model |
| V2 | receivers [1, 1] instead of [1, 2] | "nicht auswertbar", names shot and coordinate |
| V3a | other sample interval, count or start time | "nicht auswertbar", names the shot |
| V3b | traces shifted by 5 samples | lag within 0.5 samples, sign included |
| V3c | huge first sample without a filter; huge last sample with a filter | all measures unchanged |
| V4 | one trace with reversed sign | exactly this trace is reported |
| V5 | run stopped after stage 1; one model fewer than log rows | "unvollständig", last complete state named |
| V6a | measures against an independent script that reads the raw files only | ≤ 1e-9 |
| V6b | correlation against `.window_traces` of the program (B1, no filter) | ≤ 1e-3 |
| V7 | the same call twice | all files byte-identical |
| V8 | no synthetics; for one run only; single shots missing | headline and judgement as in section 5, no crash, exit code 1 |
| V9 | F1 and F2, runs in both orders | both faults are found |
| V10 | run folders before and after | same file list and checksums; output inside a run folder is refused |
| V11a | start model against a final model; a run against itself | the final model wins on data and model; "nicht unterscheidbar" with all differences exactly 0 |
| V11b | ladder case B1, arms E and Z (stage 3) | judgements equal to those of the independent script with the same rule |
| V12 | public files | no field data, no private paths |

Known limit of V1: renamed trace files with a fitting deck cannot be detected,
because the program stores no checksum when it computes them.

## 10. Later changes

Made while the tool was written, before its first output on any data:

- section 2: key `workflow`, so that differences of the stage file can be shown;
- section 3: a copy of the model with identical bytes counts as the same model;
- section 6: stages that never began are taken from the standard output;
- section 7: older result files are removed before the comparison starts.

Made after the first output, display only (no measure, rule or limit):

- the report lists the cells with a clear difference together with the share of
  the observed energy in that window, because a window with a clear difference
  may hold almost none of it.
- every example trace is also shown per window with an amplitude axis of its own,
  the same for the observation, A and B.

Made in stage 3 after two independent reviews, with the ladder case already
computed. No measure and no limit changes. The rule refuses minima of 0 and
compares the share of shots with an allowance of 1e-9 for rounding, so that 14
of 25 shots reach a share of 0.56. `spuren.csv` and `schuesse.csv` of the ladder
case stay byte-identical. Where a line differs from sections 1-9, the line here holds.

- Section 3, source signals: `QUELLART` 3 reads `<SIGNAL_FILE>_shot_<n>.dat`
  per shot, 6 uses `FC_SPIKE_1`, `FC_SPIKE_2` and `ORDER_SPIKE`, 7 uses `TS`,
  `FC_SPIKE_1` and `FC_SPIKE_2` and reads no file. The parameters are always
  compared. The stored signals are named after the model only, so they are used
  only if the two forward runs have different model names. If they agree and the
  parameters do not, the line reads "unbekannt".
- Section 3, values: a synthetic shot in which every sample is 0 makes the
  judgement on the data "nicht auswertbar".
- Section 3, receivers: the program writes the grid point of a receiver into the
  trace header. The observed list must name these places; the message says so.
- Section 3, reported without invalidating, now on the first page: differences of
  the two forward decks other than model and output names; physics records
  (`FD_ORDER`, relaxation, free surface, absorbing frame, reference point) in
  which a forward run differs from its own FWI. Records of the source signal
  are left out if the line on the signals reads "ja". An optional record that is absent
  counts as 0 or "-".
- Section 4: if at least a tenth of the traces that decide is
  `polarity_suspect` or `weak_synthetic`, the first page says so. This is a
  display threshold and does not enter the conclusion.
- Section 5: the first page names the cells that do not count, the condition that
  was missing in a cell without a clear result, and a role that was skipped
  because none of its shots is usable. It names control shots that stand in the
  source file of the FWI, another `DATA_DIR` and another `LNORM` than 2 and 5.
- Section 2: a `decision` without a minimum difference is an unusable call:
  `min_relative` or `min_absolute`, and `model_min_absolute`, must be above 0.
  The output folder must also lie outside the folder of the picks.
- Section 5: if the FWI used another `LNORM` than the one the deciding measure
  belongs to (`one_minus_c`: 5, `relative_error`: 2), the first page says so.
  `LNORM` stands in the table of the stages.
- Section 5: a model that holds values that are not finite is not judged.
- Section 6: the closing line counts only after the last start of a stage. With
  `LOG` other than 1 the program writes that line elsewhere; then the state is
  "unbekannt". A model file of the iteration in which a stage ended by the `PRO`
  rule with `INV_MOD_OUT` 1 comes from an earlier run and is no state of this one,
  unless the screen output names this file as the model of the stage end
  (section 1).
- Section 7: `ergebnis.json` holds all settings of the call and, among the files
  read, the call file, the window and stage tables, the signal files and the source
  file of the FWI. The report prints the checksum of the call file. It cannot show
  that the settings were fixed before the result; for that the checksum has to be
  written down before the first call.
- Section 7: a filter corner at or above half the sampling rate is an unusable
  call. A damaged `.windows` or `.objective` file is named and left out. A fault
  of the tool itself ends with exit code 2 and without a report.
- Section 8: the record of `qc-data` also holds the checksums of the case file
  and of the source and receiver lists. Known limit: if the header holds a
  receiver number, that number is the identity; two traces with different numbers
  and the same coordinates are not reported.
- Section 8: a new `qc-data` in a case that serves as a frozen baseline adds files
  under `qc/runs`, and `verify-baseline` reports this. That is intended.
- Section 3, kind of the forward run: `READMOD` must be 1; with 0 the program does
  not read the model that `MFILE` names. The physics records above include the
  conversion of Q (`Q_PARAMETERIZATION_MODE`, `Q_APPROX_*`).
- Section 6: a stage model `_stage_<n>` is no state of this run either if the stage
  ended by the `PRO` rule with `INV_MOD_OUT` 1; the program does not write it then.
  This holds for programs with and without the line of section 1.
- Section 7: an old result file that cannot be removed, for example because
  another program holds it open, is named and ends the call with exit code 2.
- Section 4, note on `weak_synthetic`: ε is formed from all traces of the shot with
  observed energy in the window, in the program only from the traces active in the
  window. This concerns the flag alone.

Made in QC-LAUFVERGLEICH-02, after a first use on long records. No measure, no
rule and no limit changes; the values agree with the version before within
1e-9 (relative above 1).

- Section 4: the correlation over all shifts is computed as a direct sum per
  shift instead of a table of all shifted windows. The definition is the same.
- Section 4, new notice `weak_observed`: the observed amplitude ‖wd‖ of a trace
  is below a tenth of the median of its neighbours, up to four counting traces
  on each side in the receiver list, at least three together. It depends on d
  only. The report lists these traces by receiver, `spuren.csv` holds them in
  the last column `schwache_messspur`. They count like all others; to exclude
  weak traces, `min_snr` has to be set before the comparison. Known limit: of six
  or more weak traces side by side, at the end of the line four or more, only
  those at the edge of the group are named, because the others have weak
  neighbours themselves.
- Section 7: the number of grid points on a bound no longer includes those beyond
  it. `ergebnis.json` holds the latter as `below_lower` and `above_upper`. These
  are mostly locked points, for example in the air. With `OPT_BOUNDS` 0 the program
  sets no value onto a bound but keeps the old value of the grid point; no point on
  a bound then does not mean that the bound had no effect.
- Section 7: a line with more than four samples per pixel is drawn with the
  smallest and largest value per pixel column. This concerns the picture alone.
- Section 7: a sentence on a median difference names the median of the
  differences per shot and the medians of both runs, because these can point in
  opposite directions.
