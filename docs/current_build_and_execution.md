# Current DENISE build and execution workflow

This document records the pre-modernization workflow. It does not replace the
existing Makefiles or change any numerical implementation.

## Toolchain and build

The supported workflow is a Unix-like environment with GNU Make, a C compiler
wrapped by MPI, an MPI implementation, FFTW 3 development files, and the C++
runtime requested by the existing link flags. The M0 baseline was built on
Ubuntu 22.04 under WSL 2 with GCC 11.4.0 and Open MPI 4.1.2.

On Debian/Ubuntu the required system packages are:

```bash
sudo apt install build-essential openmpi-bin libopenmpi-dev libfftw3-dev
```

Build from the repository root:

```bash
make -C libcseife
make -C src denise
```

The first command produces `libcseife/libcseife.a`; the second produces
`bin/denise`. `make -C src snapmerge` additionally produces `bin/snapmerge`.

The active `src/Makefile` configuration is:

```text
CC=mpicc
CFLAGS=-O3 -w -fno-stack-protector -D_FORTIFY_SOURCE=0 -fcommon
IFLAGS=-I./../libcseife -I./../include
SFLAGS=-L./../libcseife
LFLAGS=-lm -lcseife -lfftw3 -lstdc++
```

The Makefile selects `model_ainos_visc.c`, `model_ainos.c`,
`model_acoustic.c`, `zinc_vti.c`, and `zinc_tti.c` as compiled-in model
generators. No solver kernel uses these generators when `READMOD=1`.

## Running DENISE

DENISE is launched from the directory relative to which paths in the main
parameter file should resolve:

```bash
mpirun -np <ranks> /path/to/bin/denise DENISE.inp FWI_workflow.inp
```

`denise.c` reads both `argv[1]` and `argv[2]` without checking `argc`, so two
arguments must be supplied even for `MODE=0`, where the workflow file is not
used. The MPI rank count must agree with `NPROCX * NPROCY`. The shipped
Marmousi example is normally run from `par/`:

```bash
cd par
mpirun -np 15 ../bin/denise DENISE_marm_OBC.inp FWI_workflow_marmousi.inp
```

`MODE` selects the operation: 0 forward modelling, 1 FWI, 2 RTM, and 3 the
FD-based gradient path. `PHYSICS` selects 1 isotropic P/SV, 2 acoustic, 3 VTI,
4 TTI, or 5 isotropic SH. Thus the M0 case uses `MODE=0` and `PHYSICS=5`.

To evaluate only the objective of a given model on the viscoelastic SH path
(`MODE=1`, `PHYSICS=5`, `L > 0`), set `ITERMAX = 0` in an FWI parameter file.
The program then writes one value per shot and their sum for every workflow
stage to `<MISFIT_LOG_FILE>.objective`, without gradient, line search or model
update; see `docs/sh_objective_only_01_contract.md`.

### P/SV over topography: frequency stages and sponge width

With `PSV_TOPO_C1 = 1` (elastic, one process) forward runs and FWI follow a smooth
surface; see `docs/p6_c1_vorwaerts_01_contract.md`. In FWI each workflow stage may
have its own filter (`TIME_FILT` 1), time window (`TIMEWIN` 1) and offset mute;
`TRKILL` 1 removes traces and `QUELLTYPB` 2 or 3 uses the vertical or the horizontal
component alone; see `docs/p6_c1_datenweg_01_contract.md`. The offset of the mute is
the straight distance between source and receiver, height difference included.

Choose the sponge (record 205) for the lowest frequency stage: at least two Rayleigh
wavelengths. An FWI with at least one filtered stage prints a warning if it is
narrower, and goes on; without a filter, and in forward runs, there is no warning. The
warning takes the Rayleigh velocity from the uppermost cells of the start model. Over
a slow top layer on fast ground, low frequencies run faster and their waves are longer
than that: choose the sponge wider than the warning asks for.

Double the width, halve the rate (record 206), and enlarge the model so that the
sponge does not cover the part of interest. Measured with one shot, Rayleigh velocity
about 275 m/s, error of the traces against a much larger model. For 28 m at 10 Hz a
limit of 5 % had been set beforehand, and it was missed; the other values were measured
without a limit set beforehand:

| Width of the sponge | unfiltered (20 Hz source) | low pass 15 Hz | low pass 10 Hz |
| --- | --- | --- | --- |
| 28 m | 2.0 / 2.5 % | 4.3 / 5.5 % | 6.7 / 8.6 % |
| 42 m | 0.8 / 1.0 % | 2.0 / 2.4 % | 3.9 / 4.6 % |
| 56 m | 0.4 / 0.5 % | 1.1 / 1.2 % | 2.5 / 2.8 % |

First value: all traces; second: vertical traces more than 5 m from the source.

With noisy data a low stage can fit the noise. In one synthetic case with noise as strong as
the signal between 6 and 10 Hz the inversion still found the inclusion, but from 15 to 25 m Vs
showed false patches with errors of up to 57 m/s. They grew after J of the 10 Hz stage had
fallen below the J of the noise alone; the rule for the end (`PRO`) stopped later than that.
Ending the first stage there lowered the error of Vs from 15 to 25 m, raised it from 25 to 35 m
and about doubled the mean square error of Vp (1 to 15 m). Cutting the stages at 6 Hz
(`FC_START`) made no clear difference. One random sequence, no rule for field data: section 9
of `docs/p6_c1_datenweg_01_contract.md`.

### P/SV over topography: time step in an inversion

Choose `DT` for the velocity bounds of the inversion, not only for the start model. The program
stops if the start model breaks the time step rule of the curvilinear grid. During the inversion
it rejects such a trial model without a forward run and without a message; the step shrinks, and
the stage can end as `CONVERGED` although it was only held up.

There is no fixed factor, as the limit depends on the slope and on the strip too. To find it,
start one forward run on your terrain with uniform ground and Vp at its upper bound, read
`admissible DT` in the log and take 10 % less. Do not use the earlier line `stability limit for
timestep DT`: it does not know the curved grid. Example with DH 0.8 m, a strip of 32 m, Vp 1000
and Vs 300 m/s: 0.43 DH/Vp for a level surface, 0.36 for a hill with slopes up to 20 degrees, 0.26
with slopes up to 28 degrees.

To check a run, set `OPT_ALPHA_ADAPT` 1 or `OPT_LS_FAIL_NEXT_STAGE` 1. The log then has a line
`Exact PSV line search` for every iteration. More `trials` than `trial_forwards` and
`vpvs_rejected` together point to this rule, but trials that change nothing at the bounds or do
not descend count there as well. If every trial is rejected, the stage ends with
`LINESEARCH_FAILED`, `no_valid_trial`; without `OPT_LS_FAIL_NEXT_STAGE` 1 the program stops
there. In one synthetic case 0.3 ms was allowed by the start models and blocked two of three
runs; with 0.24 ms nothing was rejected. Section 10 of
`docs/p6_c1_datenweg_01_contract.md`.

### P/SV over topography: smoothing of the search direction

Each workflow stage may smooth the search direction with a Gaussian (columns
`SPATFILTER`, `WD_DAMP`, `WD_DAMP1`). The objective and the gradient do not change; see
`docs/p6_c1_glaettung_01_contract.md`.

- `SPATFILTER` 0: off. 3: one width for the whole model. 4: width per cell,
  horizontally with `WD_DAMP`, vertically with `WD_DAMP1`, at least 1.5 cells.
- Width in metres: `WD_DAMP` x velocity / upper frequency / 4, for Vp with Vp and for Vs
  with Vs. Example: Vs 300 m/s, 20 Hz, `WD_DAMP` 0.5 give 1.9 m.
- The upper frequency is the column `FC_high` (`FC_END`). A stage without a filter
  (`TIME_FILT` 0) needs it too; there it only sets the width.
- `OPT_STEP_SCALING` must not be 0. The log names the widths of each stage.
- Computed for one synthetic case with `SPATFILTER` 3, `WD_DAMP` 0.5 and 0.25: the roughness
  of the Vs error fell by 46 and 40 %, the mean square error of Vp by about half, that of Vs by
  about a quarter. Two of five limits set beforehand were narrowly missed, so the benefit
  counts as not shown, and below 15 m Vs became worse. See section 8 of the contract.
- `SPATFILTER` 4 has not been used in an inversion of that size; for it there are only the
  small checks of the contract.
- The depth weight (`SWS_TAPER_GRAD_TOPO` 1, `TOPOTAPER_LENGTH` 3 m) holds the model at the
  surface. In the same case `RECTAPER_FLOOR` 0.1 in place of 0.01 lowered the mean error of
  Vs in the uppermost metre and from 1 to 3 m by 46 and 54 % without smoothing, and by 36
  and 38 % with `SPATFILTER` 3, `WD_DAMP` 0.5. With smoothing it gave the smallest mean
  square errors of Vs and Vp (1 to 15 m) of five runs, but a poorer fit to the data and
  larger errors of Vs below 15 m than without. One synthetic case without noise, no rule
  for field data: section 9 of the contract.

## Inputs and outputs

The main input file is parsed positionally by `read_par.c`: the order of its
115 non-comment records is part of the current input contract. Comment lines
between parameter groups should be preserved. Important paths are:

- `MFILE`: model basename. With `READMOD=1`, elastic SH reads native 32-bit
  floats from `<MFILE>.vs` and `<MFILE>.rho`; elastic P/SV reads its velocity
  and density components in the corresponding physics reader. Grid samples
  are stored with x as the outer loop and y as the inner loop.
- `SOURCE_FILE`: text source geometry. The first line is the source count;
  subsequent records contain x, z, y, time shift, frequency, amplitude,
  azimuth, and source type. Source type 1 is the SH out-of-plane point force.
  All eight numbers are needed; write decimals with a point, not a comma. A
  missing, empty or incomplete record stops the program; records beyond the
  count are ignored.
- `SIGNAL_FILE`: basename of the source signals for `QUELLART=3`; DENISE appends
  `_shot_<N>.dat`. One number per time step, nothing else. Fewer values than time
  steps stop the program; values beyond them are ignored.
- `REC_FILE`: receiver basename when `READREC=1`; DENISE appends `.dat`. Each
  text line contains x and y in metres, adjusted by `REFREC` and rounded to the
  FD grid.
- `SEIS_FILE_*`: output basenames. `SEIS_FORMAT=1` writes SU traces (240-byte
  trace header followed by float samples), 2 writes receiver-major ASCII, and
  3 writes receiver-major native float binary. Multiple-shot forward outputs
  receive a `.shotN` suffix.
- `SNAP_FILE` and `SNAP_FORMAT`: snapshot basename and ASCII/binary format.
  Model and snapshot files are native float binaries when format 3 is chosen.

The full FWI configuration is split between the main DENISE input and the
workflow file (for example `par/FWI_workflow_marmousi.inp`). Logs are written
to `LOG_FILE.<rank>` unless rank zero is configured to print to stdout.
