# S6-STARTMODELL-01: start model from first arrivals (travel-time tomography as preprocessing)

Status: stage 2 (implementation and reference). Owner decisions of 2026-12-18
(E1-E9 of the stage 1 proposal): eikonal solver, rays, relative measure as
default with an absolute mode, phase check and start report as proposed, a
stand-alone helper program, SciPy as a new dependency, references R1 and R2
with the proposed limits, a `build` command that creates a start model
`v0 + g * depth below the terrain` with `v0` and `g` estimated from the picks.
Base `4dc0af2a327142ffc8ae934dcf5c089ee3e2443f`. This contract was written
before the first line of code and before any candidate output.

## 1. Scope

`python -m tools.denise_tomo <command> <config.json>` is a preprocessing tool
that runs before the FWI. It reads and writes files in the formats of the
program and never changes `denise`, its kernels, its records or a deck.

| Command | Purpose |
| --- | --- |
| `mask` | write a soil mask from a velocity threshold and check it |
| `build` | create a start model `v = v0 + g * d`, `d` = depth below the terrain |
| `invert` | correct a start model with first-arrival travel times |
| `check` | phase check and start report from a forward run of `denise` |

Valid for SH (Vs) and PSV (Vp; Vs only with S picks). The tool updates exactly
one velocity file; every other model file is copied byte for byte or left
alone. No input records are used.

## 2. Grid and files

- Model files: FP32, global grid `NX x NY`, x outer, y inner (the layout of
  `tools/denise_case/model_io.py`). In memory `[y, x]`, row 0 shallow.
- Node `(j, i)` (0-based) lies at `x = (i + 1) DH`, `y = (j + 1) DH`, the
  `iround(coordinate / DH)` one-based mapping of the program.
- Sources and receivers: the program's `SOURCE_FILE` (8 columns, x in column
  1, y in column 3) and `REC_FILE` (x, y). Their coordinates are used exactly,
  not rounded; the node the program would use must be a soil node.
- Soil mask: the file of `SH_TOPO_FS_FILE` (`docs/sh_topo_fs_01_contract.md`,
  section 3). Without a mask every node is soil. The tool checks the height
  function, rule 4 always and rules 1-2 when `FW` and `FDORDER` are given.
  `mask` only writes a mask on request; a mask is never derived silently.
- Seismograms (`check` and FD onsets): SU files as `denise` writes them;
  sample `k` (0-based) lies at `t = (k + 1) dt`.

## 3. Picks

Two formats; times in seconds after the shot instant.

1. DENISE: `<prefix><shot>.dat`, one time per receiver in receiver order (as
   `src/time_window.c` reads it). A value that is not finite or `<= 0` means
   "no pick".
2. SeisSorc pick CSV (columns `FFID`, `CHANNEL`, ..., `PICK_TIME_MS`,
   `UNCERTAINTY_MS`). A missing pick is a missing row. Shot and receiver come
   from two integer columns named in the config (default `SRC_ID`,
   `REC_ID`, 1-based ordinals of the DENISE files) or from a mapping table.
   `UNCERTAINTY_MS`, if present, becomes the weight `1 / sigma`.

## 4. Travel-time solver

Factored eikonal equation `|grad T| = s` with `T = T0 tau`,
`T0 = s_src |x - x_src|`, `s_src` the slowness at the source node.
Fast sweeping (four alternating sweep orders) on the propagation domain: the
soil nodes plus, by default (`surface_skin = true`), one layer of air nodes
next to the soil (4-neighbour dilation) with the mean slowness of their soil
neighbours. In the FWI the staircase surface lies half a node above the first
soil node (`docs/sh_topo_fs_01_contract.md`, section 4); without this layer the
surface nodes see only one-sided updates and slopes other than 0 and 45 degrees
accumulate a staircase error. Further air nodes do not take part; the model is
changed on soil nodes only. Boundary nodes of the domain (an axis neighbour
outside it) also use the same update in the frame rotated by 45 degrees
(diagonal neighbours, spacing `sqrt(2) DH`, first order) and an unfactored
first-order update from the 8 triangles of axis and adjacent diagonal
neighbours; the smallest valid candidate is taken. Each sweep visits anti-diagonals and updates the nodes of
one anti-diagonal from the values at its start. Upwind updates per dimension from the neighbour with the
smaller `T`; one-sided differences of first order
(`tau_x = sigma (tau - tau_a) / h`) or of second order
(`sigma (3 tau - 4 tau_a + tau_aa) / (2 h)`, used only if `tau_aa` is a soil
node with `T_aa <= T_a`). The quadratic for `tau` is solved; the 2-D root is
accepted only if both upwind conditions hold, otherwise the 1-D roots are used.
First order is iterated to convergence, then second order. Convergence: the
largest change of `tau` in a full set of four sweeps is below `1e-12`, or that
change has not reached a new minimum for 5 sets (the second-order stage can
settle into a small limit cycle when an upwind choice flips), or 200 sets;
sets and last change are reported. Nodes within `r0 = 2 DH` of the exact
source position are fixed at the straight-path value
`tau = (s_src + s) / (2 s_src)` (trapezoidal slowness; 1 in a homogeneous
neighbourhood).

Receiver times: `tau` interpolated bilinearly over the nodes of the
propagation domain in the receiver's cell (soil nodes, and skin nodes when
`surface_skin = true`; weights renormalised), times `T0` at the exact receiver
position. Rays (section 5) may likewise pass through skin nodes; the model is
still changed on soil nodes only.

Two implementations of the same discrete scheme and order: a C kernel (built
on request with a C compiler) and a NumPy kernel; their results are bitwise
equal per source (NumPy `batch = 1`). With the default `batch = 16` the NumPy
kernel tests convergence for the whole batch, and tau differs from the C
kernel by at most about 3e-12 (independent review, 19.12.). The
tool uses the C kernel when it is built, else NumPy; the report says which.
A graph solver (Dijkstra, 16 neighbours, as in the exploratory script) is
available for comparison only (`solver = "graph"`).

## 5. Inversion

Unknowns: relative slowness change `x_k` on a coarse grid of nodes spaced
`cell_m`, interpolated bilinearly to the fine grid:
`s_new = s_start (1 + x(p))`. Only coarse nodes hit by at least `min_hits`
rays are free; all others are 0, so the model keeps its start values where no
data support it.

Rays: from each receiver along `-grad T` (step `DH / 2`), bilinear gradient
over the nodes of the propagation domain (section 4); if a step would leave
that domain, the ray moves to the domain neighbour (8 neighbours) with the
smallest `T`; inside `r0` a straight
segment to the source. `G_ik = sum over segments of dl s_start(p) phi_k(p)`.

Each outer pass solves with LSQR (SciPy, `atol = btol = 1e-10`)

    [ W G      ]       [ W r                  ]
    [ lx Dxx   ] dx =  [ -lx Dxx x_tot        ]
    [ lz Dzz   ]       [ -lz Dzz x_tot        ]
    [ mu I     ]       [ -mu x_tot            ]

with `W = 1 / sigma` (sigma in ms, default 1 ms), residual `r` in ms,
`Dxx`, `Dzz` second differences over free and fixed coarse nodes. Then
`x_tot += dx`, each increment clipped to `max_change_per_pass` (default 0.15)
and the velocity to `[vmin, vmax]`; times and rays are recomputed.

Measures:

- relative (default): `d = pick - onset_FD - c`, `onset_FD` = first time
  the envelope (Hilbert magnitude) of the unfiltered synthetic of the start
  model reaches 10 % of its trace maximum; `c` = median of `pick - onset_FD`
  over offsets `min_offset < offset <= bias_offset_max` (defaults 0.55 m
  and 5 m). The residual of pass
  `n` is `d - (T_n - T_start)`.
- absolute: `d = pick - T_start`, one free unregularised constant shift.

Selection: live pick, offset `> min_offset` (default 0.55 m),
`|d| < max_abs_residual` (default 60 ms).

Stop rule: after a pass, stop when the rms residual fell by less than 5 %, or
is below the mean pick uncertainty, or the largest model change of the pass is
below 1 %, or `max_passes` (default 5) is reached. The reason is reported.

A list of `(lx, lz)` gives one result per pair and an L-curve table; the user
chooses.

`build`: `v = min(v0 + g d, vmax)`, `d` = depth below the first soil node of
the column. `v0` and `g` are given or estimated from the picks: least squares
(soft-L1 loss) of the analytic times of a linear gradient
`t = arcosh(1 + g^2 r^2 / (2 v_s v_r)) / g + c` over all selected picks, with
source and receiver depths below the terrain; the eikonal rms of the result is
reported. Density and Q: constants or ratios given in the config; air nodes
get the air values of the config.

Outputs: the model file, coverage (ray length and hits on the fine grid),
depth of penetration per column (deepest coarse node with `min_hits`),
per-trace residual table (CSV), report (Markdown and JSON) with residuals per
offset class before and after, inputs with sha256.

## 6. Check (report only)

From observed and synthetic SU files of a `denise` forward run with the
corrected model, the picks, the start frequency `f` and the deck's filter and
window settings: causal Butterworth low pass (`ORDER`, default 6) at `f` on
data and synthetic; per shot a causal-support Wiener filter from synthetic to
data (lags `-0.05 .. 0.2 s`, offsets below `offsetc_stf`, eps `1e-3` of the
mean diagonal); window 1 on `[pick - TWLENGTH_MINUS, pick + TWLENGTH_PLUS]`,
`exp(-GAMMA dt^2)` outside. `T = 1 / f`. Per trace:

| Measure | Definition |
| --- | --- |
| M1 | lag of the local maximum of the normalised cross-correlation reached uphill from lag 0, within `+-T/2`; positive = data later |
| M2 | phase rotation (5 degree steps) of the synthetic with the largest correlation at lag 0 |
| M3 | correlation at lag 0 |
| M4 | `(pick - onset_FD - c) - M1` |

`c` is the constant of section 5 (median over offsets `min_offset < offset <= bias_offset_max`). Without
such traces `invert` stops, while `check` sets `c = 0`, warns and writes the number
of traces behind `c` into its report.

Same phase: `|M2| <= 45 deg` and `|M4| <= T/8`. Per offset class (default
edges 0.55, 10, 25, 40, 80 m): kinematics met if at least 90 % of the traces
have `|pick - onset_FD - c| <= T/4` and `|median| <= T/8`; phase met if at
least 80 % have the same phase. The tool writes nothing into a deck and
changes no setting; the user decides on offsets and frequencies.

## 7. References (fixed before candidate outputs)

R1, solver against analytic solutions (second-order solver, C and NumPy):

| Case | Set-up | Limit |
| --- | --- | --- |
| R1a | `v(z) = 200 m/s + 10 1/s z`, 100 m x 40 m, flat top, sources at the top and at depth; `t = arcosh(1 + g^2 r^2 / (2 v_s v_r)) / g` | relative error <= 0.3 % at distances >= 1 m on the 0.1 m grid; observed order >= 1.5 from 0.2 / 0.1 / 0.05 m |
| R1b | 200 m/s over 600 m/s, interface at 5 m, source and receivers at the top; minimum of direct wave and head wave | relative error <= 0.5 % |
| R1c | homogeneous 300 m/s below an inclined plane (0, 15, 30, 45 degrees) as a staircase mask, source and receivers on the plane; `t = distance / v` | relative error <= 1 % at distances >= 2 m |

The graph solver is run on R1 and only reported.

R2, synthetic case with the wave computation of the program: hill, about
60 m x 25 m on the 0.1 m grid; true Vs with a gradient 200 -> 450 m/s below the
terrain and a fast layer (+30 %) at 2-6 m depth below the crest, 20 m wide;
start = true without the layer and 10 % slower in the upper 8 m; picks = FD
onsets (section 5) of `denise` MODE 0 runs of the true model with
`SH_TOPO_FS = 1`, Ricker 25 Hz, 12 shots, receivers every 0.5 m. PSV: the
same with `Vp = 2 Vs` and a flat free surface (`FREE_SURF`). The picks never
come from the tomography solver.

| Measure | Limit |
| --- | --- |
| S1 | rms of `pick - onset_FD` recomputed with `denise` in the corrected model <= 40 % of the start value |
| S2 | rms of the relative model error on covered nodes <= 50 % of the start value |
| S3 | change outside the covered area <= 0.5 % in every node |
| S4 | air, density and Q byte-identical |
| S5 | ray residual against FD residual: reported only |

If a limit is missed it is reported; a change of a limit afterwards is a new
Owner decision, not tuning.

## 8. Not included

No reflection tomography, no picker, no change of FWI kernels or decks, no
coupling into the FWI loop, no Q, no anisotropy, no Vs for PSV without S
picks, no correction of frequency-independent phase rotations, no layered
model in `build`.

## 9. Notes added during stage 2 (notes 1-3 before any R2 output, note 4 after the first R2 run)

1. R1a: the analytic time holds only where the circular ray stays inside the
   40 m model; points whose ray would leave it through the bottom are not
   evaluated (an error of the evaluation, found from an h-independent error of
   0.35 %; the limits are unchanged).
2. R1c: with soil-only propagation the solver missed the 1 % limit at 15 and 30
   degrees (1.05 % and 1.87 %, growing absolute error along the slope). The
   surface skin and the rotated frame of section 4 were added to the solver;
   the limit is unchanged. The values without the skin are reported.
3. R2 settings, fixed before any R2 output (`tests/utilities/s6_r2_case.py`):
   grid 660 x 305 (SH, hill 4 m high, mask with `FW = 30`, `FD_ORDER = 4`)
   and 660 x 280 (PSV, flat, `FREE_SURF = 1`), `DH = 0.1 m`; 12 shots two
   nodes and 118 receivers one node below the surface; relative mode, cells of
   1 m, `min_hits = 10`, smoothing list (10, 10), (30, 30), (100, 100). S1-S4
   are evaluated for every setting; the setting that counts for the limits is
   (30, 30).
4. FD onsets: the first R2 run showed onsets at `t = dt` on far traces of
   the start and corrected models. The envelope was computed with a circular
   FFT Hilbert transform, so energy near the end of a trace leaked to
   `t = 0`. The envelope is now computed on the trace padded with zeros to at
   least twice its length; the definition of the onset (section 5) and every
   limit are unchanged, and R2 was run again from the same `denise` runs of the
   true and start models.

5. Absolute solver error (section 10, after the Owner decision and before
   the second R2 run): R1c at 30 degrees gave 0.48 ms against the new limit of
   0.25 ms, and the error did not shrink with `h`. Boundary nodes of the
   domain now also use an unfactored first-order update from the 8 triangles
   (axis neighbour and adjacent diagonal neighbour, `T` linear between them),
   in both kernels and bitwise equal. R1c at 30 degrees: 0.24 ms at
   `h = 0.1 m`. The error still does not converge with `h` (0.22 / 0.24 /
   0.29 ms at 0.2 / 0.1 / 0.05 m); this is reported, and the limit is
   unchanged.
6. Mask rule 3: the shared mask test (F6) found that the tool did not check
   the distance of a vertical face from the left and right edge, which the
   program checks in its row scan. The tool now checks it.

## 10. Second reference run (Owner decisions 18.12., fixed before its outputs)

**Picks ("first break").** On the unfiltered trace `u` of the true model:

1. `k10` is the 10 % envelope onset of section 5.
2. The search starts at `ks = max(0, k10 - round(0.030 / dt))`.
3. `A = max |u|` over `ks .. k10 + round(0.040 / dt)`.
4. The pick is at the first `k >= ks` with `|u_k| >= 0.02 A`; its time is `t = (k + 1) dt`.

The tool's FD onset (section 5) is unchanged.

**Components.** SH uses the velocity trace. PSV uses the divergence trace
(`SEISMO = 3`, `SEIS_FILE_DIV`) for the picks and for the FD onsets.

**Noise variant.** Every pick gets Gaussian noise with `sigma = 1.5 ms`
(NumPy `default_rng(20261218)`), and the inversion uses `sigma_ms = 1.5`. It
is run for the evaluated smoothing (30, 30) only. It is reported only. Its
S1/A1 is also given against the noise-free picks.

**Arm R (relative).** The start model and the limits are those of section 7,
with one change to S1:

- S1 = `rms(pick - onset_FD - c)` in the corrected model divided by the same
  quantity in the start model;
- `c` = median of `pick - onset_FD` at offsets `<= 5 m`, taken in each model
  separately;
- the value without `c` is reported as well.

**Arm A (absolute, F1).**

- Start: the `build` model. It uses the picks, `rho` and Q as in the true
  model, and the air values of the R2 case.
- `invert`: `mode = absolute`, the same cells and smoothing list.
- F4 conversion: `pick_frequency_hz = 25` (the Ricker frequency) and
  `reference_frequency_hz = 5` (`FL[1]` of the deck).

| Measure | Definition | Limit |
| --- | --- | --- |
| A0 | `v0`, `g` of `build` against a least-squares line through the true model, soil depth `<= 15 m` | reported |
| A1 | `rms(pick - onset_FD - c)` in the result divided by the same in the `build` model | `<= 0.40` |
| A2 | rms relative model error on covered nodes, result divided by the `build` model | `<= 0.50` |
| A3 | change outside the covered area against the `build` model | `<= 0.5 %` |
| A4 | air, density and Q byte-identical to the `build` model | exact |
| A5 | the inverted shift minus the median of `pick - T_eik(true model)` (order 2, skin) | `<= 2.5 ms` |

**R1 addition.** The absolute solver error at `h = 0.1 m` in R1a, R1b and R1c
is `<= 0.25 ms`.

**Check (F3).** The test uses a grid of rotations `{-90, -45, 0, 30, 60}`
degrees and shifts `{-5, 0, 3, 8}` ms on far traces, with near traces
unchanged.

- For pure shifts: M1 is within one decimated sample of the shift, and
  `|M4| <= T/16`.
- For pure rotations with `|phi| <= 60`: M2 is within 5 degrees of `phi`.
- At +-90 degrees, and for combined cases, results are reported only. M2 at
  lag 0 also contains `360 f tau`.

**Masks (F6).** The masks of `tests/test_sh_topo_fs_01.py` go to the C check
and to the tool. Both must give the same verdict and the same rule.

## 11. FD onsets with the pick rule (Owner decision E11, 18.12.)

The second reference run (section 10) compared first-break picks with FD
onsets taken at 10 % of the envelope. With the true model this left a rest
of 2.4 ms (SH) and 12.9 ms (PSV). The rest came from the two rules, not from
the model. This was seen after the outputs of that run. The Owner then decided
that FD onsets use the rule the picks were made with.

- `onsets.rule`: `envelope` (default, as before) or `first_break` (the rule
  of section 10, started from the envelope onset). `check` takes the same key.
- `onsets.threshold` (default 0.1): share of the largest envelope value at
  which the onset is taken. A weak first arrival below this share, for example
  a refraction from bedrock ahead of a strong later wave, is missed. Check the
  onsets on far traces and lower the threshold if needed. `check` takes the
  same key.
- The reference run is repeated with `first_break` for the FD onsets, both in
  the relative-mode data and in S1/A1. Arm A inverts eikonal times, so its
  models are unchanged; only its S1/A1 values change.
- Limits, picks, noise, models and smoothing stay as in section 10. The
  results of the section-10 run stay in the record.

Owner decisions E12 and E13 (19.12.). Correction after the independent
review: the section-11 run had already finished when the Owner gave E12 and
E13, but its results had not been read or reported yet; E12 and E13 were
proposed with the section-10 results. Their content: PSV is recorded as a limited claim of this package; the tool
is shown for SH start models, and PSV (picks at 30-40 m offset, fast top
layer) needs a separate investigation. S2/A2 for SH stay "narrowly missed";
the limits are not changed.

The Owner confirmed on 19.12. the two clarifications of section 10: the M1
tolerance of the `check` test is one decimated sample (not 0.5 ms), and S1 is
measured with the constant `c` removed, with the value without `c` reported
as well.

Owner decision 19.12. on the wording of S2 (after the independent review):
in the section-11 run S2 for SH, arm R, is recorded as "narrowly met, not
robust" (0.487 against 0.50; 0.536 with noise, report only). The section-10
value (0.513, narrowly missed) stays in the record. A2 for SH, arm A, stays
missed (0.584).

## 12. Fixed constant (TOMO-FIXC-01, Owner decisions 21.12.)

A slow cover layer and a constant time shift are hard to tell apart. The
Owner decided that the constant can be prescribed. Sections 1-11, their limits
and their references are unchanged, and so are all results without the option.

- `inversion.constant_c_ms`: the constant in ms. Missing or `null` means
  "estimate", as before. **Zero is a prescribed constant of 0 ms.** Anything
  but a finite number is refused.
- Absolute mode: `c` is the prescribed value and the free shift is no unknown
  of the system; the total shift equals the prescribed value.
- Relative mode (also the default when `mode` is missing): the option is
  refused. Its `c` ties the picks to the FD onsets and is another quantity.
- `build` holds the shift at the same value and fits `v0` and `g` only.
- Report: `constant_c_source` is `fixed` or `estimated`. With a fixed constant
  `near_offset_check` gives the median start residual in the smallest occupied
  offset class; beyond 10 ms the report shows a warning, not an error. The
  median is taken before the `max_abs_residual` selection, so that a wrong
  constant cannot hide itself by dropping the near picks. If no pick
  is left, `invert` stops. The median contains the error of the start model as
  well, so the warning neither proves nor excludes a wrong constant: in K3
  below it appears with the true 8 ms (+11.1 ms) and not with 13 ms (+6.1 ms).
- With the constant estimated in absolute mode, `constant_c_ms` is only the
  start value. `report.md` says so and gives the total shift per smoothing
  (`absolute_total_shift_ms` in `report.json`).

**Reference K3** (`tests/utilities/s6_fixc_case.py`, fixed before its run):
600 m/s, 15 m thick, over 1500 m/s; picks from the closed formula, 8 ms
constant, 0.5 ms noise; both arms start from `v = 900 m/s + 4 1/s d`.
Criterion: the error of the cover base in arm X (fixed 8 ms) is at most half
of that in arm F (estimated), and arm F puts more than half of the cover delay
(22.9 ms) into the constant.

| Arm | Constant (ms) | Base (m), true 15 | Error (m) | rms start / end (ms) |
| --- | --- | --- | --- | --- |
| F, estimated | 25.5 (17.5 too much) | 10.0 | 5.0 | 28.2 / 4.0 |
| X, fixed 8 | 8.0 | 7.5 | 7.5 | 28.1 / 14.4 |
| X3, fixed 3 (report only) | 3.0 | 7.5 | 7.5 | 28.6 / 16.3 |
| X13, fixed 13 (report only) | 13.0 | 10.0 | 5.0 | 27.8 / 11.1 |

**K3 is missed in both parts.** The case and the criterion were not changed.
The fixed constant alone does not find the cover from this start: the
inversion stops after a rejected pass far above the noise.

Report only, estimated gradient of `build` in the same case (true surface
velocity 600 m/s): 1427 m/s with the constant estimated (50.0 ms), 770 m/s with
the constant fixed at 8 ms.

Diagnosis after the miss (exploratory, no criterion): each arm started from
its own `build` model. With the constant fixed at 8 ms in `build` and `invert`
the rms falls from 8.4 to 0.52 ms and the base lies at 17.5 m (error 2.5 m).
With the constant estimated the total shift is 50.0 ms and no cover is found.
The option should therefore be used in `build` and `invert` together; this is
an observation in one case, not a passed reference.

**Acceptance with a limited claim (Owner, 22.12.):** the constant can be
prescribed, and without the option the results are bitwise unchanged. It is
**not** claimed that the option alone recovers a cover layer better: the
evidence fixed for that in advance, K3, is missed. The benefit depends on the
start model.

## 13. Step halving and the constant of `check` (TOMO-SCHRITT-01, Owner decisions 23.12.)

Without the two options every output file is byte-identical to before.
Sections 1-12, their limits and their references are unchanged.

**`inversion.step_halvings`**, an integer from 0 to 4. Missing, `null` or 0:
a pass that makes the rms residual grow is rejected and the inversion stops,
as in section 5. With `n > 0`:

- The pass computes its increment as in section 5, clipping included. If the
  rms does not fall, the same increment is tried again with the factors 1/2,
  1/4, ... `2^-n`. Rays and solution of the system are kept; a free shift is
  scaled by the same factor. The first trial with a smaller rms is taken.
- The next pass starts again with the full increment. If no trial helps, the
  pass is rejected and the inversion stops as before.
- After a pass with a factor below 1 the two stop rules "rms fell by less than
  5 %" and "largest model change below 1 %" do not count: a short step gains
  little by itself. After a full step they count unchanged; "below the mean
  pick uncertainty" and `max_passes` count for every pass.
- Report, only with the option: `step_halvings`, and per pass `step_factor`,
  `trials` and `rejected_rms_ms`. For a rejected pass `rms_ms`, `median_ms`,
  `max_change` and `step_factor` are those of the last, shortest trial.

The rms of the data decides, not the regularised objective, so a smaller step
need not help.

**`check.constant_c_ms`**: the constant of `check` in ms; missing or `null`
means the median of the near traces, as before; 0 is a prescribed constant.
`inversion.constant_c_ms` is not used here: it refers to the travel times of
the solver, the constant of `check` to the FD onsets.

**Reference** (limits fixed by the Owner before any output): case K3 of section
12, unchanged, constant fixed at 8 ms, `step_halvings = 4` (arm XH; FH is the
same with the constant estimated, report only). v is the mean over the
supported nodes of the cover, true 600 m/s, 925 m/s in the start model.

| Arm | Base (m), true 15 | rms end (ms) | v in 0-15 m (m/s) | Steps |
| --- | --- | --- | --- | --- |
| X, without | 7.5 | 14.4 | 996 | 1, 1 (rejected) |
| **XH, with** | **15.0** | **10.6** | **756** | 1, 1/2, 1/2, 1/2, 1 |
| F, without | 10.0 | 4.0 | 1020 | 1, 1, 1 (rejected) |
| FH, with | 10.0 | 4.0 | 1020 | 1, 1, 1/16 (rejected) |

| Limit for XH | Result |
| --- | --- |
| S3a: base error <= 2.5 m | 0.0 m, met |
| S3b: rms at the end <= 7.2 ms | 10.6 ms, **missed** |
| S4: v in the cover <= 843 m/s | 756 m/s, met |

XH stops after a full step that gains 3.7 %, still far above the noise of
0.5 ms. In arm FH no trial helps and the model is that of F. The numbers of the
four arms are held by a test (`test_k3_keeps_the_reported_numbers`), which is no
passed K3: the criterion of section 12 compares X with F and was not changed.
With the rule its first part would read 0.0 m against 5.0 m; its second part
stays missed (17.5 ms of the delay in the constant instead of more than 22.9 ms).

Control case, private evidence because the model files are not in the
repository: first-arrival tomography of Marmousi-II (100 shots, 40000 picks,
8 ms noise, smoothing (600, 300)). Limit S5: the relative rms error of Vp with
the rule is at most 1.02 times that without. 0-1 km below the sea floor:
10.81 % without, 10.49 % with; whole model: 12.76 % and 12.66 %; met.

**Acceptance with a limited claim (Owner, 23.12.):** a pass that makes the
residual grow can be repeated with a shorter step, and without the options all
output files are byte-identical. In the synthetic case K3 with the correct
constant prescribed, the inversion then finds the cover base and lowers the
velocity in the cover. Its residual stays far above the noise: S3b is missed.
**No** benefit is claimed for an estimated constant or for field data.

**Exploratory, no criterion** (independent review, after the results above): arm
XH with the 5 % rule switched off and otherwise unchanged ends at an rms of
0.53 ms, with the cover base at 17.5 m (error 2.5 m) and 693 m/s in the cover.
The large final rms of XH thus comes from that stop rule. This does not meet
S3b afterwards, and the rule is not changed here; a change needs an Owner
decision with limits fixed in advance.

## 14. Patience of the 5 % rule (TOMO-ABBRUCH-01, Owner decision 24.12.)

Without the option, and with the value 1, every output file is byte-identical
to before, with one exception: the report of a rejected zero step with
`step_halvings` > 0 (below); the model is the same. Sections 1-13, their limits
and their references are otherwise unchanged.

**`inversion.gain_patience`**, an integer from 1 to 5. Missing, `null` or 1:
the first full pass that lowers the rms by less than 5 % ends the smoothing, as
in section 5. With `n > 1`:

- The smoothing ends for this reason only after `n` full passes in a row with a
  gain below 5 %. A pass that gains 5 % or more starts the count again.
- A shortened pass (section 13) below 5 % neither counts nor starts the count
  again; one that gains 5 % or more starts it again.
- Each smoothing starts its own count at zero.
- All other stop rules are unchanged, `max_passes` = 5 included. **The option
  only helps if `max_passes` leaves room:** in K3 the drop comes in pass 6.
- Report, only with `n > 1`: `gain_patience`, and per pass `low_gain_passes`,
  the count after that pass; a rejected pass leaves the count as it was.

A zero step (no model change and no shift) is tried once instead of being
"halved": the trials would be identical. The model is the same; the report of
such a rejected pass shows one trial with the factor 1, not the last, shortest
trial of section 13. This holds with `step_halvings` > 0, with and without
`gain_patience`.

The value 2 is the smallest that changes anything. That it suffices in K3 was
known from the exploration at the end of section 13, before this option.

**Reference cases** (limits fixed by the Owner before any output of the
option). K3 is that of section 12 and only a repetition, because its result was
known. K4 is new, `tests/utilities/s6_fixc_case.py`: 450 m/s, 10 m thick, over
1800 m/s; constant 5 ms, prescribed; noise 1.0 ms; 23 shots, 229 receivers,
offsets 8-240 m; grid 2 m, cells 4 m; `max_passes` 20; start model as in K3.
All arms have `step_halvings = 4`; XH is without patience, XP has
`gain_patience = 2`, XP3 has 3 (report only). v is the mean over the supported
nodes of the cover. Model error: rms of (v - true)/true over the nodes that
rays support in XH.

| Case, arm | Base (m) | v in the cover (m/s) | rms end (ms) | Model error | Passes |
| --- | --- | --- | --- | --- | --- |
| K3, true | 15.0 | 600 | noise 0.5 | | |
| K3 XH | 15.0 | 756 | 10.57 | 23.2 % | 5 |
| **K3 XP** | **17.5** | **693** | **0.53** | **19.4 %** | 10 |
| K4, true | 10.0 | 450 | noise 1.0 | | |
| K4 XH | 12.0 | 776 | 15.22 | 55.0 % | 6 |
| **K4 XP** | **14.0** | **561** | **1.12** | **32.9 %** | 13 |
| K4 XP3 | 14.0 | 561 | 1.12 | 32.9 % | 14 |

| Limit for XP | K3 | K4 |
| --- | --- | --- |
| Base error (A3 <= 2.5 m, A4a <= 2 m) | 2.5 m, met without margin | 4.0 m, **missed** |
| v in the cover (A3 <= 843, A4b <= 683 m/s) | 693, met | 561, met |
| rms at the end (A3 <= 7.2 ms, A4c <= 2.0 ms) | 0.53, met | 1.12, met |
| rms not below 0.9 times the noise (A5a) | 0.53 >= 0.45, met | 1.12 >= 0.9, met |
| Model error at most 1.02 times that of XH (A5b) | 0.84, met | 0.60, met |

**K4 is missed in the base of the cover.** XH ends at the 5 % rule in both
cases, so both test the option. In both the base error is larger with patience
than without (K3 0.0 to 2.5 m, K4 2.0 to 4.0 m), although rms, cover velocity
and model error improve. The velocity at the surface is right (K4: 452 m/s), but
the smoothing turns the step into a gradual increase from about 10 to 18 m
depth, and the threshold (v1 + v2)/2 is crossed too deep. This was seen after
the runs and is no criterion. The case and its limits were not changed.

S3b of section 13 stays missed for the option tested there. That K3 meets the
same limit with patience is a repetition of a known result, no new evidence.

Control case, private evidence as in section 13: Marmousi-II with
`step_halvings = 4` and at most 12 passes with patience. The runs without it
ended before their limit of 8: with (600, 300) the run of section 13, with
(200, 100) a further private run of that package, not reported there. Limit A6:
the relative rms error of Vp with patience 2 is at most 1.02 times that without.

| Smoothing | Vp error 0-1 km (%) | whole model (%) | Ratio | rms end (ms) |
| --- | --- | --- | --- | --- |
| (600, 300) | 10.49 to 10.49 | 12.66 to 12.66 | 1.000, 1.000 | 9.36 to 9.36 |
| (200, 100) | 10.34 to 10.37 | 12.61 to 12.63 | 1.003, 1.001 | 8.89 to 8.63 |

Met in both. With (600, 300) the option changes nothing: the pass that ended the
run by the 5 % rule now ends it by the 1 % rule. With (200, 100) one more pass
follows; it lowers the rms towards the noise of 8 ms and does not improve Vp.

The numbers are held by `test_k3_keeps_the_reported_numbers` (arm XP) and
`test_k4_keeps_the_reported_numbers`; neither is a passed K3 or K4. The K4 test
runs only with `DENISE_TOMO_K4=1` set, to keep the hosted run short.

**Acceptance with a limited claim (Owner, 24.12.):** the 5 % rule can wait for
several flat passes. Without the option all output files are byte-identical,
with one exception: the report of a rejected zero step with `step_halvings` > 0
names one trial only; the model is the same. In two synthetic cover-layer cases
with the correct constant prescribed, the residual then falls close to the noise
and the velocity in the cover improves. The base of the cover is **not** found
reliably: K4 misses its limit A4a. **No** benefit is claimed for an estimated
constant or for field data.
