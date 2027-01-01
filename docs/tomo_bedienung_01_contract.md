# TOMO-BEDIENUNG-01: a small window for the first-arrival tomography

Status: stage 3. Sections 1-8 were written before the first line of code and
before any output; section 9 lists later changes, section 10 an extension. Base
`c17054ef5b3b99204c8568170e9114d9b412fccb`. Owner decisions of 2027-01-01: T1-T9
of the task packet and K1-K7 of the stage 1 proposal.

## 1. Scope

    python -m tools.denise_tomo_gui [project folder]

opens a window in which a run of `tools/denise_tomo` is set up, checked,
started, aborted, stored and compared with a second run. Workflow only: the
window calls the same command line with the same call file. `denise`, its
kernels and its decks are not touched.

Not in scope: another tomography method; picking or changing pick times; free
drawing in the model; starting `denise`; crooked lines; the results of `check`.
Grid, mask and point files were out of scope at first; section 10 adds them.

The calculation core gets three additions (section 2). Everything else of
`docs/s6_startmodell_01_contract.md` and `docs/feld_pruefkette_01_contract.md`
stays as it is.

**Dependencies.** The window needs PySide6 (used under its GPL-2.0-only
option, modules QtCore, QtGui and QtWidgets only) and the figures need
matplotlib. Both are optional: the command line, the run management and the
preparation of the figure data work with NumPy and SciPy alone. Neither is
shipped with the repository.

## 2. Additions to the core

Without the new keys every output file of `build`, `invert` and `check` is
byte-identical to the base.

- `inversion.max_offset_m`: upper offset limit in m. A pick is used if
  `min_offset_m < offset <= max_offset_m`; the offset is the one the core has
  always used, the straight distance in the grid. Missing or `null`: no limit. Anything but a finite
  number above `min_offset_m` is refused.
- `inversion.exclude_shots`, `inversion.exclude_receivers`: lists of 1-based
  numbers in the source and receiver file. Missing, `null` or `[]`: none. A
  number outside the file, a number given twice or a non-integer is refused.

The three keys act in `invert`, in `check` and in the estimate of `build`, so
that all of them see the same picks. If a selection leaves no pick, `invert`
stops with a message. With any of the keys in use the report of `invert` names
them (`selection` in `report.json`, one line in `report.md`).

- New command `select`: the beginning of `invert` up to the choice of the
  picks, with the same code, and nothing else. It writes to `output_dir`
  - `auswahl.csv`, one line per pick: shot, receiver, offset, pick time, the
    reference time (travel time or onset plus constant), the uncertainty used,
    the residual against the start model, and the reason (`verwendet` or why not);
  - `auswahl.json`: number of picks per reason, the constant, the inputs.

  It refuses to replace these files unless `overwrite` is true.

Every rejected pick has exactly one reason, the first that applies in this
order: `offset_zu_klein`, `offset_zu_gross`, `schuss_ausgeschlossen`,
`station_ausgeschlossen`, `kein_einsatz` (relative mode: no onset in the
computed trace), `rest_zu_gross`. The constant is estimated from the picks that
pass the first five, as before.

## 3. Project folder

    projekt.json               inputs with checksums, start models
    eingaben/                  copies; never changed afterwards
      austausch/ or tabellen/, gitter/ picks/ startmodelle/NN_name/ spuren/NN/
    laeufe/NNN_name/
      aufruf.json              the call file, also usable on the command line
      lauf.json                state, times, parent run, program state, checksums
      meldungen.txt            messages of the calculation
      ergebnis/                what the core writes

Paths in the files are relative to the folder of the file, so a project can be
moved or copied. Only one window may hold a project at a time.

**Entrances.** (a) An exchange folder, format version 4, plus a grid folder: a
folder with `gitter.json`, which holds the block `start_model` of
`docs/feld_pruefkette_01_contract.md` (grid, mask, fw, fdorder, sources,
receivers, u_shift_m, y_datum_m, velocity; optional `air`). (b) An existing
call file of `invert`. Unknown keys in it are named, not dropped silently.
Section 10 adds (c) two CSV files, and makes the grid folder of (a) optional.

**Call file.** It holds every setting of section 4 explicitly, defaults
included. Nothing in it depends on the number or the name of the run.

**States.** `vorbereitet`, `laeuft`, `fertig`, `abgebrochen`, `unterbrochen`,
`fehlgeschlagen`. Only a prepared run can be edited. `fertig` is set only after
the calculation ended with code 0, all expected files exist and their checksums
are stored. A run that is still `laeuft` when a project is opened becomes
`unterbrochen`. The calculation ends by itself when the window dies. Results
of any other state are neither shown as a result nor compared nor exported.

An existing run folder is never written by a new run. Before a start the
inputs are compared with their stored checksums.

**Relative mode.** The computed traces belong to one start model. The project
stores them with that model. A run in the relative mode starts only if its
start model has traces of its own. The project cannot verify that the traces
were computed in that model; this stays a statement of the user.

## 4. Settings

One table in the code (`settings.py`) holds key, unit, default, explanation and
the modes in which a setting acts. A test reads the defaults that the core
really uses and compares them with the table. The stop rules (5 %, mean
uncertainty, 1 %, growing residual) are shown, not editable, and so are the
fixed numbers of the onset rule `first_break` (30 ms back, 40 ms ahead, 2 %).

## 5. Figures

Travel-time curves with used and rejected picks; residuals at the start and at
the end; reciprocal pairs; residual per station; start, end and difference with
the terrain; ray coverage; depth profiles; rms and largest model change per
pass; the end models of two runs and their difference.

Soil without rays is hatched, and it is exactly the soil outside
`supported.bin`. The window states that depth and number of rays show no layer
boundary, and it claims none.

Reciprocal pairs come from the point files: a source and a receiver belong to
one place if they are at most `2 dh` apart.

## 6. Acceptance case

The synthetic line of `tests/utilities/feld_pruefkette_case.py` (300 x 120 nodes
of 0.5 m, 13 shots, 51 stations, 650 picks, known model), absolute mode. A
small case with artificial traces covers the relative mode. The case tests the
operation. The distance to the true model is reported, it is no criterion.

## 7. Checks and limits

Fixed by the Owner (K7) before any output.

| No. | Check | Limit |
| --- | --- | --- |
| B1 | run from the window against the command line, same call file, two copies of the project | all result files with equal checksums |
| B2 | copy a run and change one setting | exactly 1 difference in the call file; old run unchanged (checksums) |
| B3 | start into an existing folder | refused, folder unchanged |
| B4 | abort during the first travel times, within a pass, while writing; death of the window | calculation ended within 5 s; `abgebrochen` or `unterbrochen`; export and comparison refused |
| B5 | six faults of the exchange folder: checksum, missing table, unit, version, pair given twice, station off the grid | 6 of 6 with a message naming the file; no crash, no run folder |
| B6 | offset range and exclusions against an independent count | difference 0 per reason; the sum is the number of all picks |
| B7 | comparison of two runs, every setting changed once | every change found, no false one |
| B8 | run management and figure data without a display | part of the tests |
| B9 | core without the window | all existing tests pass, their files unchanged |
| B10 | without the new keys: absolute, relative, fixed constant, halving, patience | all outputs byte-identical to the base |
| B11 | trace with known envelope: weak onset (5 % of the peak), 30 ms later the strong one; rule `envelope`, thresholds 3 % and 10 % | both onsets within 2 samples of the values calculated beforehand; 10 % at least 15 ms later than 3 % |
| B12 | shown against used value, every setting; unknown key in an opened call file | all equal; the unknown key is named |
| B13 | relative mode, start model changed afterwards | start refused with the reason |
| B14 | area without rays in the figure | exactly the soil outside `supported.bin` |

**Calculation for B11** (before any output). Trace
`0.05 g(t - t1) + g(t - t1 - 30 ms)` with `g(t) = exp(-t^2 / (2 s^2)) cos(2 pi 150 Hz t)`
and `s = 5 ms`. Its envelope is close to the sum of the two bell curves. The
weak one reaches 3 % at `t1 - s sqrt(2 ln(5/3)) = t1 - 5.05 ms`, the strong one
10 % at `t1 + 30 ms - s sqrt(2 ln 10) = t1 + 19.27 ms`.

B10 is run once against the sources of the base; a comparison with the base is
not part of the repository. The drawn figures and the window are tested on a
machine with matplotlib and PySide6; on GitHub these tests are skipped and say
so (K6).

## 8. Limits of the claim

Operation and run management only. No statement on the quality of the
tomography, on field data or on a layer boundary. A small residual does not
prove a right model. Without a C compiler the NumPy kernel is used; results of
the two kernels may differ in the last digits, so B1 compares runs with the
same kernel.

The entrance with CSV files is checked with synthetic files only, not with files
that another program wrote. Units are not checked (see the note in section 9,
entry 10). The depth that the window
takes on its own (10.2) is rather shallow: in the acceptance case rays of the
first iterations reach the lowest row of the grid, and a deeper grid gave a
smaller final residual. Where that happens, a greater depth should be entered.

## 9. Changes after the first output

No limit of section 7 was changed.

1. **Wording of the hatched area.** The first figure of the ray coverage showed
   soil without hatching about 10 m below the deepest ray. Cause: `supported.bin`
   is the union over all accepted passes, the ray length is the one of the last pass, and
   in a slower start model the first rays run deeper. "Soil without rays" in
   sections 5 and 7 (B14) therefore reads: soil that had fewer than `min_hits`
   rays in every accepted pass and keeps the start model. The hatched nodes are
   the same. If the last pass was rejected, the figures of the rays say so.
   The figures say so and also draw the depth of the last pass as a dashed line
   (`penetration_depth.csv`).
2. **Start model built in the window.** Its name holds the values that `build`
   really used, also when they were estimated.
3. **Test data.** The tests of the exchange folder use formula times instead of
   the travel times of the line, because without a C compiler these take about
   100 s. The acceptance case itself keeps them.
4. **Velocity limits.** The core cuts the whole soil at `vmin_m_s` and
   `vmax_m_s`, also where there are no rays. The window therefore refuses a run
   whose start model lies outside these limits. The core is unchanged.
5. **After an internal review of the code**: a built start model goes to the
   run for which it was ordered; the window asks before it leaves a running
   calculation for another project; solver, order, backend, surface skin and a
   frequency conversion of an opened call file are shown; what was typed last is
   stored before closing; a file error at the end of a run, a run folder that
   cannot be read and a malformed smoothing have a message of their own; B6 also
   has a case with known travel times.
6. **After a second internal review, of these corrections and of the whole change.** An
   opened call file with a wrong type or a value outside its limits is refused
   before a project is made; its picks are read at that moment too, and the
   window names what was checked for each entrance. A frequency conversion is
   announced only in the absolute mode, where the core applies it. If
   `lauf.json` cannot be written at the end of a run, the window waits and tries
   again instead of losing the result; a project is released in every case when
   it is closed. Both smoothing lengths keep their full precision. Computed
   traces must have one trace per receiver. A failed copy leaves no rest in the
   inputs. The export refuses `eingaben/` and `laeufe/`. A run that ends just
   before the click on "Abort" counts as finished.
7. **After the Owner's own trial.** She asked for an interface in English and
   for limits and faults at the field instead of in a message box.
   - All labels, explanations, messages, figures and the names of the exported
     files are English. The keys and states in `projekt.json` and `lauf.json`,
     the folder names of section 3 and the keywords of the exchange format stay
     as they are, so older projects stay readable. The reader of the exchange
     folder keeps its published German messages; `messages.py` translates them
     for the window, and a test goes through all of them.
   - Every field shows beside it what it accepts and its default. A wrong entry
     stays in its field with the reason below it. It is not stored, and neither
     is an entry that does not fit together with it. "Start" and "Calculate
     selection" are off until nothing is wrong; the reason stands above them.
   - The dialog for a new project says what each folder must hold and names a
     fault in place. Message boxes remain for questions and for the end of a
     calculation that failed.

8. **Grid from the stations and CSV files** (section 10), by Owner decision
   after her trial. The dialog shows only the entries of the chosen entrance and
   draws the grid before the project is made. The limits of section 7 stay.
9. **Time shift of the first run.** With a grid made from the stations the run
   `default` starts with the fixed time shift 0, as its start model does,
   because the time zero is stated. Before, the field was empty and the shift
   was estimated from the near traces. If shots stand beside the line, their
   waves run farther than the grid knows; the estimate takes this for a time
   shift and the velocities become too high, although the residual is small.
   With a prepared grid folder the field stays empty as before. The window says
   when shots stand beside the line, for every project made from an exchange
   folder or from CSV files. Also with the shift 0 velocities near the surface
   can then be wrong. The core is unchanged.
10. **Notes on units and on the kernel.** If a start model was estimated from the
   picks and its velocity at the surface lies outside 30 to 5000 m/s (S waves)
   or 80 to 9000 m/s (P waves), the window asks to check the units. It is a
   note only and finds gross errors such as times in seconds, not for example
   feet instead of metres. Above the start button stands which kernel
   computes the travel times and that the NumPy kernel is slow.

## 10. Grid and CSV entrance

Owner decision of 2027-01-01, after her trial: the window builds the grid from
the stations, and two CSV files are a further entrance. This section was
written before the code and made more precise before the first output. A try-out outside the package had shown before that
grid, mask and points of the acceptance case can be derived from its stations
(15 of 300 columns differed by one node); G1 was fixed with that knowledge.

### 10.1 CSV entrance

Two files, joined by `FFID` and `CHANNEL`:

- picks: `FFID`, `CHANNEL`, `PICK_TIME_MS`, optional `UNCERTAINTY_MS`;
- geometry, one line per trace: `FFID`, `CHANNEL`, `SRC_X`, `SRC_Y`, `SRC_ELEV`,
  `REC_X`, `REC_Y`, `REC_ELEV`, optional `SRC_DEPTH`, `SRC_STATION`, `REC_STATION`.

Other columns are ignored. Upper and lower case make no difference. Comma,
semicolon or tab; with semicolon or tab also a decimal comma. Coordinates in m.
Whole numbers may be written as `1001.0`.

The user states the wave type, the picked phase and the time zero; nothing is
preset for the first two. Each of these is refused with file and line:
a missing column, a value that is no number, a pick without a trace or with more
than one, a second pick for a trace, a second pick for the same pair of source
and receiver, one station number at two places, one FFID with two sources.
Only traces with a pick are used: auxiliary channels and dead stations often
carry no or false coordinates. Incomplete coordinates of a trace with a pick
are refused. Picks at or before the time zero are left out and
counted, as in the exchange folder. Without station numbers the places are
numbered along the line, and the window shows no station.

The reference line is the straight line of best fit (largest spread) through
all places, directed towards growing x, or growing y if the line runs closer to
the y axis. Its zero is the first place.

### 10.2 Grid from the stations

Input: grid spacing `dh`, depth below the lowest station, edge beyond the outer
stations, width of the absorbing frame and order of the later `denise` run.
Spacing, depth and edge may stay empty; then the window takes and shows

- `dh`: the largest of 1, 2, 5 times a power of ten that is at most a fifth of
  the median distance of neighbouring receivers;
- depth: a quarter of the largest offset plus the frame (`FW + FDORDER / 2`
  nodes); at least the frame plus ten nodes;
- edge: the frame, which is also the least value.

Rules, `h = FDORDER / 2`:

1. `x = u + u_shift_m`. The first place lies on a node.
2. Terrain: straight between the places, constant outside; the highest counts
   where several have the same `u`. Sources at depth count with their surface
   elevation. The first soil node is the node nearest to the terrain.
3. If the rules 2 and 3 of `docs/sh_topo_fs_01_contract.md` need it, short air runs are
   filled and short soil runs are removed. The number of changed columns is
   shown.
4. Above the highest terrain lie `FW + h` air nodes.
5. A place stands on the node nearest to its depth below the first soil node of
   its column; without a depth that is the first soil node itself. The point
   files are sorted along the line. Delay, frequency and amplitude in the source
   file are placeholders: the tomography uses the positions only.

Refused: two sources or two receivers that are not farther apart along the line
than `dh` (they would share a node or could be mixed up), a place more than `2 dh` from its node, a mask
that still breaks a rule, more than 5 million nodes, and a crooked line: if
among the picks beyond the median offset more than 5 % have a distance along the
line that differs by more than 1 % from the true offset. Nearer picks are left
out of this rule, because a shot line beside the receivers changes them even if
the line is straight; their number is shown. Shots that stand far
beside a straight line are refused by the same rule.

The first start model is the gradient that `build` would estimate from the picks
with `constant_c_ms` = 0, because the time zero is stated. If the estimate fails, it is a constant velocity, the median of offset through
time, and its name says so. Air nodes hold a fixed value (`vs` 40 m/s, `vp`
100 m/s), which has no effect on the travel times.

The result is stored as `eingaben/gitter/` with its own `gitter.json` and can
serve as a grid folder for another project. The exchange folder passes the same
checks against it as against a prepared one.

### 10.3 Checks and limits

| No. | Check | Limit |
| --- | --- | --- |
| G1 | grid of the acceptance case from its stations, against the prepared grid folder (same `dh`) | every source and receiver on the same terrain node, `x` up to the constant shift; terrain differs by at most 1 node per column |
| G2 | the same survey as CSV files and as exchange folder | equal picks and equal grid files; `u` equal to 0.05 m |
| G3 | every refusal of 10.1 and 10.2 | message with the reason; no project folder left |
| G4 | rough terrain and every order from 2 to 12 | the mask passes all rules or is refused; never an unchecked one |
| G5 | acceptance case from the CSV files only, estimated start model, settings of section 6 | finished; final rms at most 1.5 times that of the prepared grid folder with its own start model |
| G6 | a grid folder made by the window, used for a second project | accepted, equal files |
