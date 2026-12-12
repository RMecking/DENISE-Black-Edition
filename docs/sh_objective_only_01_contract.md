# FWI-OBJECTIVE-ONLY-01 contract: objective of a fixed model on the exact viscoelastic SH path

Status: interface and behaviour contract of package FWI-OBJECTIVE-ONLY-01.
- Owner decision of 2026-12-12: the mode is selected with `ITERMAX = 0`; there is no new parameter record.
- Base: `modernization` at `a3d1a36b`.

## 1. Capability

With `ITERMAX = 0`, the exact viscoelastic SH FWI (MODE 1, PHYSICS 5, L > 0) evaluates the objective of the loaded model and stops. "Zero iterations" means: no gradient, no line search, no model update.

- **Purpose:** control shots and stored models. Before, such a value needed an FWI run with one iteration. The FWI writes its log row only after the line search, so a failed line search lost a value that was already computed.
- **Stages:** every stage of the workflow file is evaluated at the same loaded model, for example 20 Hz and 30 Hz in one run.
- **Shots:** all shots of the deck (`SOURCE_FILE`, `TESTSHOTS`), as in the FWI.
- **Where it runs:** `denise` with one or several processes and with SH-K8 shot groups, and `denise_cuda` with `DENISE_SH_BACKEND=cuda` within the limits of SH-CUDA-01 (one process, one device).

`ITERMAX = 0` on this path did nothing before: the program loaded the model and ended without a value. `ITERMAX >= 1` is unchanged, and so are all other physics and modes. A negative `ITERMAX` still does nothing.

## 2. What is evaluated

Each stage uses the settings of the FWI at the start of its first iteration:
- stage filter, time window, offset mute and the weights of SH-S2;
- source handling, including the estimation of SH-S3 (`INV_STF` 1 and 3);
- the misfit of SH-S4 (`LNORM` 2 or 5, records 176 and 177).

The evaluation is the one of the line search trials (`src/SH/obj_sh_visc_exact.c`). Forward kernels, data operators, misfits and CUDA code are unchanged. The result equals the objective of the first FWI gradient evaluation at that model, which is the fifth column of the FWI misfit log.

With `INV_STF` 1 or 3 and `LNORM` 2, the value is the objective of the estimation, D(v) + eps/2 |v|^2, as in the FWI.

## 3. Output

File `<MISFIT_LOG_FILE>.objective`, text:

```
# DENISE SH objective only, format 1
# stage fc_low_Hz fc_high_Hz lnorm shot objective
1 0 20 2 1 0.0231
1 0 20 2 2 0.0208
1 0 20 2 sum 0.0439
```

- One row per shot (number in source-file order) and one `sum` row per stage. The numbers above only show the format.
- Values have 17 significant digits, so they read back as the same double. The sum is formed in shot order, as in the FWI.
- `fc_low_Hz` and `fc_high_Hz` are 0 when the stage uses no filter (`TIME_FILT` 0).
- With `RUN_MULTIPLE_SHOTS = 0` there is one shot row.
- The file is created anew after the configuration checks and the model input, before the first shot. A deck that is rejected earlier leaves an older file in place.
- Each finished stage is appended, so finished stages survive a later abort. If a shot fails, no row of its stage is written.
- **A value that is not finite stops the run**, as in the FWI. The message names the stage and the first such shot.
- The misfit log of the FWI (`MISFIT_LOG_FILE`) is neither opened nor changed.

**Other files.** No gradient, step, model or source-signal file of an iteration is written. As in every run, the model reader writes its copies `<MFILE>.denise.mu` and `<MFILE>.denise.rho`, and the program writes its log. With `SNAP` > 0 the forward runs write snapshots, as in the FWI.

## 4. Limits

- **The configuration checks before the first stage stay in force**, also those for switches that only matter for a gradient (for example tapers, or `GRAD_METHOD`). Checks inside an iteration do not apply: a stage without an active parameter class (`INV_*_ITER`) is evaluated here, but stops the FWI.
- **The memory plan of the gradient history is still checked**, although no history is stored. On the CPU, a deck that does not fit stops with the known message; set record 135 `SH_EXACT_SEGMENTS` to -1 then. On the GPU, the history is still allocated.
- An output file that cannot be written stops the run before the first shot.
- A typing error `ITERMAX = 0` evaluates instead of inverting. The log line `Exact SH objective only: ITERMAX 0, ...` names the mode.

## 5. Evidence

Tests in `tests/test_sh_objective_only_01.py` (32x32 cells, five shots). Only the wiring test runs in the hosted CI; N1 to N6 are integration tests and run locally, G1 needs a CUDA device.

| | Check | Limit |
| --- | --- | --- |
| N1 | Sum and shot rows against the first FWI objective and its shot values, taken with all digits from a program copy with `tests/utilities/sh_objective_only_probe.c`. Cases: L2; correlation per trace and per shot; filter, window and mute; `INV_STF` 1 and 3; per-shot receivers; `INVMAT1` 3; FD order 8 with free surface; a single source with `RUN_MULTIPLE_SHOTS` 0. Shot values are not compared for `INV_STF` 1 or 3 with `LNORM` 2, where the FWI takes them from the source estimation | bitwise (CPU) |
| N2 | Sum of the shot rows; shot groups against one group for the same domain decomposition | bitwise |
| N3 | New and changed files of a run | only those of section 3 |
| N4 | FWI outputs against the base program (optional, `DENISE_OO_BASE_BINARY`) | bytewise |
| N5 | Deck whose line search fails in the FWI | value present and equal to N1 |
| N6 | Rejections; a non-finite sample in the observed data; `ITERMAX` 1 writes no objective file | - |
| G1 | CUDA against CPU (optional, `DENISE_OO_CUDA_BINARY`) | 1e-3 relative, as SH-CUDA-01 on small cases |

Dot-product and gradient tests do not apply: the forward and the adjoint operator are unchanged.
