# FELD-PRUEFKETTE-01: exchange folder and check report for land lines

Status: stage 4 (review); section 8 lists what changed after it. Owner decisions of
2026-12-26: K1-K8 of the task packet and the six points of the stage 1
proposal, limits included. Base `b3bbffc90c3860c8aea0c588759c1bb1fdd80108`.
This contract was written before the first line of code and before any output.

## 1. Scope

Two commands are added to `python -m tools.denise_tomo`:

| Command | Purpose |
| --- | --- |
| `report` | read an exchange folder, check it, write a check report |
| `export` | write the picks of an exchange folder, with and without the control group, for `build`, `invert` and `check` |

Workflow only: no kernel, no record, no deck and no existing command changes.
The travel-time solver (`docs/s6_startmodell_01_contract.md`, section 4) is
used as it is. Nothing is corrected: the report shows, the user decides.

## 2. Exchange folder, format version 4

Four CSV tables (comma, decimal point, UTF-8, header line) and a description.
Extra columns are ignored; a column or a field of
the description that occurs twice stops the import.

| File | Columns |
| --- | --- |
| `picks.csv` | `FFID, CHANNEL, SRC_STATION, REC_STATION, OFFSET_M, PICK_TIME_MS`, optional `UNC_MS` |
| `stationen.csv` | `ART` (`Quelle` or `Empfänger`), `STATION, U_M, HOEHE_M, X_M, Y_M`, optional `TIEFE_M` |
| `spuren.csv` | `FFID, CHANNEL, SRC_STATION, REC_STATION, DATEI, SPUR` (`SPUR` 1-based in the file) |
| `dateien.csv` | `DATEI, SHA256` |

`austausch.json`, all fields mandatory unless noted:

| Field | Rule |
| --- | --- |
| `format_version` | 4 |
| `pruefsummen` | SHA-256 of the four tables |
| `linie` | `u0_x_m, u0_y_m, richtung_x, richtung_y`; `richtung_plus`, `richtung_minus` (names, optional) |
| `wellenart` | `SH`, `PSV-P` or `PSV-S` |
| `zeitnullpunkt_ms` | finite number: time of the shot on the time axis of the picks |
| `pick_phase` | `einsatzbeginn`, `maximum`, `minimum` or `nulldurchgang` |
| `komponente` | `vertikal`, `inline`, `quer` or `divergenz` |
| `einheiten` | `{"laenge": "m", "zeit": "ms"}`; any other unit stops the import |
| `hoehenbezug` | text; a text that begins with `unbekannt` gives a warning |
| `statik` | text: `keine` or a description of what was applied |
| `ausgeschlossen` | object `reason: count` |
| `unc_art` | `gemessen` or `vereinbart`; mandatory if any `UNC_MS` is filled |
| `herkunft` | object; `seissorc_export` (true/false) optional, missing means false |

## 3. Import checks

A violation stops the command with a non-zero exit code. The message names the
file and, for a table, the line. No report is written, and with `overwrite` an
older report in the output directory is removed first, so a stopped run never
leaves a report behind. A call that cannot be used at all (unreadable, no
`overwrite`, `compare` equal to the output directory) changes nothing. `export`
removes its older files first in the same way.

1. Every mandatory item of section 2 is present and valid.
2. The four checksums agree.
3. `picks.csv`: keys are integers, `(FFID, CHANNEL)` and
   `(SRC_STATION, REC_STATION)` occur once, times are finite.
4. Every pick hits exactly one line of `spuren.csv` by `(FFID, CHANNEL)`, with
   the same stations. `(DATEI, SPUR)` occurs once, `SPUR` is at least 1,
   `DATEI` is in `dateien.csv`, and an `FFID` has one source station.
5. Every station of a pick is in `stationen.csv`; `(ART, STATION)` occurs once.
6. `OFFSET_M` agrees with the coordinates within 0.5 m and `U_M` with the
   projection on `linie` within 0.5 m.

Picks at or before `zeitnullpunkt_ms` are left out and counted (format draft,
version 3). The original files are not opened; `dateien.csv` states them.

## 4. Control group

`control: {first_station, period, start, length}`: a station belongs to a
block if `(station - first_station) mod period` lies in
`start .. start + length - 1`. A pick is a control pick if its source or its
receiver lies in a block. Both directions of a pair are therefore in the same
group. `kontrolle.csv` is written and hashed before the start model is opened.

The report calls the control group independent only if it is not empty and
`start_model.built_from` names the complete `picks_ohne_kontrolle.csv` that
`export` writes from this folder. A file with rows or times that `export`
would not write stops the report. This proves what the named file holds, not
that the model was built from it. Otherwise the report says "nicht
unabhängig". The report names the rule and the checksum of `kontrolle.csv`.

## 5. Report

`pruefbericht.md`, `pruefbericht.json`, `kontrolle.csv`, `picks_geprueft.csv`,
`geometrie.csv`, `gegenrichtungen.csv`, `pickgruppen.csv`, `spruenge.csv`,
with a start model `startmodell_reste.csv` and `stationen_reste.csv`, with an
earlier report `aenderung.csv`. Date, run time and Git state go to `lauf.json`
only; every other file is a function of the inputs.

1. **Statements and counts.** Section 2, warnings, exclusions.
2. **Geometry**, per station: distance from the line, height, slope to the
   neighbouring station of the same kind.
3. **Reciprocity.** For stations a, b with picks both ways: time towards +u
   minus time towards -u. Classes of `reciprocity.class_m`, lower edge
   included, by `OFFSET_M`. Warning if |median| > `reciprocity.warn_ms`. The
   same station number need not be the same place: the largest distance between
   source and receiver of one number is named, with a warning above
   `reciprocity.max_distance_m` (default 5 m).
4. **Pick groups.** On each side of a shot, for neighbouring channels c, c+1:
   the time step minus the offset step times the median slope of the steps
   whose lower channel is among the five picked channels before c, c itself or
   the five after it. A jump is a deviation above `groups.jump_ms`. A group
   lies between two successive jumps of opposite sign that enclose 2 to 20
   channels and whose sizes differ by at most half of the larger one. Other
   jumps are listed as single jumps. If several such pairs of jumps follow each
   other, an even number of jumps is paired off in channel order and the groups
   are marked `benachbart`, since the channels between them may be the shifted
   ones; with an odd number every reading is listed and marked `mehrdeutig`. Not found: smaller
   shifts, groups at the end of a side or beside a channel without a pick,
   whole shots.
5. **Start model.** Pick minus `zeitnullpunkt_ms` minus travel time through the
   start model, by offset class (lower edge included), both directions
   together and apart, control group and rest apart. Warning if |median| >
   `warn_median_ms`. Per station: median residual as source and as receiver
   after the median of offset class and direction is taken off, which
   separates what stays with a station from what depends on the direction.
6. **Change** against an earlier report: every pick that was added, removed or
   altered, with both times.
7. **Check run** (optional; `check: {output_dir, observed, synthetic}`, the two
   file patterns of `check`): classes of `check`, and every trace whose best
   rotation is beyond 135 degrees as a possible reversed polarity. Decay with
   the offset: unfiltered rms in the window of `check` around the pick, median
   per class in dB against the first class, observed and computed. Noise: rms
   before that window over the rms inside it, observed traces. Both are
   reported, not limited.

Every row about picks in `pickgruppen.csv`, `spruenge.csv`,
`gegenrichtungen.csv` and `startmodell_reste.csv` names the original file and
the trace.

The files `sources` and `receivers` of `start_model` are those of `build` and
`invert`. Each station of the folder must match exactly one point of its file:
`x = U_M + u_shift_m` within half a node, `y = y_datum_m - HOEHE_M` (plus
`TIEFE_M`) within `y_tolerance_m` (default two nodes). Vs and density are
called assumptions unless they are the inverted quantity. A check run with some
of the shots names its own `check.sources`; `export` then writes the picks of
these shots as well (`picks_pruefrechnung.csv`). The report checks that `check`
used the named geometry files; it cannot check which pick and wave files
`check` read.

## 6. Synthetic example (SH, `docs/sh_topo_fs_01_contract.md`)

300 x 120 nodes of 0.5 m; the ground falls by 4 m; 5 m of 250 m/s over 500 m/s
with 5 m/s more per metre; 51 stations every 2.5 m, up to 4 m off the line, 13
of them shots; picks are travel times through the true model on a 0.25 m grid
plus 0.5 ms noise with a fixed seed, with t0 = 20 ms. The start model comes from
`build` and `invert` without the control group. Check run: `denise`, 25 Hz,
0.25 ms, 0.5 s, 2 shots in both models. The picks come from the solver that
the tool uses: the example tests the data path, not the solver.

Added after the first output, no limit changed: the check run uses
`onsets.rule = first_break`. The default rule (10 % of the envelope maximum)
marks the strong later arrival here: with the true model on both sides it gave
class medians of the time residual down to -22 ms, `first_break` at most 3 ms.
The time residual is reported, not limited.

Built-in faults, each in a run of its own: 5 channels of one shot 12 ms late
(jump limit 5 ms); 8 ms on all picks towards +u from 50 m on; one trace with
reversed sign.

## 7. Limits (fixed before any output)

| Check | Limit |
| --- | --- |
| F1 | two runs: every file except `lauf.json` byte-identical |
| F2 | each violation of section 3: non-zero exit, file and line named, no report |
| F3 | exactly the 5 shifted channels reported, no other |
| F4 | `aenderung.csv` holds exactly the altered rows; other checksum; after the correction the first report byte for byte |
| F5 | reciprocity median at most 1 ms in every class; with the 8 ms fault 8 +- 1 ms in exactly the affected classes, at most 1 ms in the others |
| F8 | with a missing start model `kontrolle.csv` exists and no report |
| F9 | existing tests unchanged and passed; `build` and `invert` outputs byte-identical to the base |
| F10 | new tests of the normal selection at most 60 s |
| P1 | check run: exactly the reversed trace is flagged |
| P2 | true model on both sides: rotation 0 degrees and lag 0 ms on every trace |

F6 and F7 concern line 301 and belong to stage 3.

## 8. Changes after the independent review (stage 4)

The review of the first candidate ended with "pass with limits". No limit of
section 7 was changed. Changed after it, and after outputs were known: doubled
columns, doubled fields of the description and an `FFID` with two sources stop
the import (sections 2 and 3); what counts as an independent control group
(section 4); distance of source and receiver of one number, pairing of
successive groups, decay and noise of the check run, original file in every
table (section 5). The jump rule itself is the same: a side with one group or
none gives the same result as before.

The runs of stage 3 on line 301, the blind test included, were made with the
state before these changes. Two of them (the unchanged folder and the altered
one) were repeated with commit `b59c5f8a`: F6, the F7 comparison with the
unchanged picks and the reported group came out the same.
