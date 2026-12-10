# SH-CUDA-01 contract: exact viscoelastic SH FWI on one CUDA device

**Status:** criteria contract of roadmap package SH-CUDA-01.

**Owner decisions:**
- 2026-12-09: the proposal was accepted.
- 2026-12-09, addendum: J limit per checkpoint (see §3).

**Base:** `modernization` at `b0d0f0d5`.

## 1. Capability

The exact viscoelastic SH FWI (`FWI_SH_visc.c`, MODE 1, PHYSICS 5, L ≥ 1) runs the per-shot forward run, reverse run and material-gradient sums on one CUDA device. The viscoelastic SH forward (MODE 0, L ≥ 1) uses the same kernels.

Stays on the CPU:
- data operators and objectives (S-2, S-4);
- source-signal estimation (S-3) and tapers;
- preconditioners, L-BFGS and the line search.

Data move between host and device once per shot, not once per time step.

**Selection** uses the environment variable `DENISE_SH_BACKEND`. There is no new parameter record.

| Value | Effect |
|---|---|
| `cpu` or unset | CPU path, unchanged; every output is bytewise that of the base |
| `cuda` | CUDA path; only in the `denise_cuda` program (`make denise_cuda`) |
| anything else | stop before the first iteration |

- The plain `denise` stops on `cuda` with a message. It never falls back to the CPU.
- The selection hooks in `include/fd.h` are weak symbols, like the SH-K8 shot-group hooks. Standalone unit harnesses that link single SH files without `src/SH/sh_backend.c` stay on the CPU path.
- Before iteration 1, the line `Exact SH history CUDA: …` names:
  - the device, its total and free memory;
  - the memory plan: segments, segment lengths, checkpoints;
  - the need and the reserve.

**Rejected before the first iteration:**
- more than one process (NPROCX·NPROCY > 1, shot groups G > 1), or not exactly one visible device;
- elastic SH (L = 0), MODE 2/3 (SH-RTM, FD gradient) and snapshots (`SNAP` > 0);
- `BOUNDARY` ≠ 0, overlapping CPML frames, `SEISMO` ≠ 1;
- FD orders other than 4 and 8;
- the CPU check mode `DENISE_SH_EXACT_SEGMENTS_VERIFY`;
- a memory plan that does not fit.

All FD orders share one kernel template. An order is released only after its own small CPU-against-GPU check.

## 2. Memory plan

The forward history is kept on the device. It consists of checkpoints (one full wave state each) and per-step records (qsum, strain_x, strain_y).

| Plan | Layout | When |
|---|---|---|
| Full storage | records of all steps | record 135 `SH_EXACT_SEGMENTS` = 0, only if it fits |
| A, one level | K-5 segments: S − 1 checkpoints plus the records of one segment | record 135 > 0 (that S), or automatic |
| B, two levels | outer checkpoints, inner checkpoints within one outer segment, plus the records of one inner segment | automatic when A does not fit |

**Plan A, automatic count:** S = round(√(NT · record / checkpoint)), as K-5.
- The device segments all have ⌈NT/S⌉ steps, except possibly the last one.
- These boundaries can differ from the CPU partition of K-5. Outputs do not depend on the partition.
- The K-5 log lines `Exact SH replay …` and `Exact SH history: SH_EXACT_SEGMENTS …` describe the CPU mechanism and are not printed on the CUDA path.

**Plan B, counts:**
- The outer count gives the smallest history; on ties, fewer outer checkpoints.
- The inner count follows the one-level rule within one outer segment.
- Plan B costs one more forward replay per shot than plan A.

**Automatic choice:**
- A if A plus a reserve of max(10 % of the device memory, 0.5 GiB) fits into the free memory; otherwise B.
- If B does not fit either, the run stops before iteration 1.
- `DENISE_SH_CUDA_LEVELS=1|2` forces A or B (tests only, with record 135 = −1).

**Replay is exact.** Full storage, A and B give bytewise equal outputs.

## 3. Scientific contract

**Kernels.**
- The GPU follows the CPU operation order cell by cell:
  - forward in binary32 (`update_v_PML_SH`, `surface_elastic_SH_*`, `update_s_visc_PML_SH`, `seismo_ssg`, energy);
  - reverse with the double cell arithmetic of the K-7 step (`visco_sh_full_state_adjoint_step.c`).
- The float scatter of the two spatial transposes becomes a gather. It adds the same contributions to each target cell in the CPU order (source cells row by row, column by column), then `+0.0f`.
- Material sums run per cell over time in double.
- The gradient tail (`visco_sh_temporal_native_gradient_accumulate`, `visco_sh_distributed_material_gradient_vjp`) is the CPU code; it is shared by both paths.

**Build.** `--fmad=false` for the SH kernels, independent of `CUDA_PSV_FMAD`. IEEE division and square root, no flush-to-zero.

**Criteria** (relative L2 error over all traces or cells, GPU against the CPU with 4 processes on the same case; all values finite):

| Quantity | Limit |
|---|---|
| Traces | 1e-4 |
| J | 1e-3 at the internal checkpoints H1 and H3; 1e-4 at ladder step L1 |
| Raw gradient per class (Vs, ρ, Q) | 1e-3 |
| Full storage vs A vs B, repetition | bitwise |

- The L1 limit for J holds only if the B2 part of the CPU pre-study shows a J spread below 1e-5 there. Otherwise there is a new stop and report.
- Bitwise equality GPU = CPU is a diagnostic only, not a criterion.

**CPU pre-study.** The rounding spread of FP32 with against without FMA on the CPU was measured before any GPU output:
- small case (2026-12-09): traces 4.6e-7 / 3.9e-7 (FD4 / FD8); J 5.8e-6 / 1.19e-5; gradients ≤ 2.3e-5;
- B2 single shot (2026-12-10, Rechner 4, training shot 9, V3 start model, 4 ranks): traces 6.6e-7; J equal in all 7 logged digits (below about 3e-7); gradients ≤ 3.7e-7. The condition for the L1 J limit 1e-4 holds.

**CPU path.** Two internal refactors only:
- the gradient tail moved into a shared function;
- the plan coefficients became readable.

Every CPU output stays bytewise that of the base.

**Errors.**
- Every value check of the CPU reverse step is evaluated on the device and collected per shot as a flag. A set flag stops the shot with an error, as on the CPU.
- The CPU stability probe (`vz[NY/2][NX/2]` at the start of each step) is recorded per step and checked after the forward run.

## 4. Evidence

**Internal checkpoints:**
- **H1** (small, laptop GPU): CPU against GPU, FD4 and FD8, with free surface; central-difference gradient checks through the existing driver tests on the CUDA backend.

**Forward/adjoint consistency (J/JT).** No dot-product test runs on the GPU pair itself. Owner decision 2026-12-10 (review requirement A-2): consistency is covered indirectly, by two pieces of evidence:
- The GPU forward and reverse steps reproduce the CPU K-7 pair. In every case compared they were bitwise equal: H1, H3, the independent review, test G1, and L1 with traces bitwise and gradients within 2e-7. The building blocks of that CPU pair have their own VJP and dot-product tests (`tests/test_m63c_full_state_step_vjp.py`, `test_m63c_local_gsls_vjp.py`, `test_m63c_stress_cpml_vjp.py`, `test_m63c_material_gradient_assembly.py` and the other `test_m63c_*` VJP tests).
- The GPU gradient passes the central-difference checks of the driver tests on the CUDA backend. S-2 passed 7 of 7, with the largest deviation 3.3e-4 as recomputed by the review, and S-4 passed D1.

A separate GPU dot-product harness would need a test entry point into the device functions, which is a production change. Such a change gets its own package and review.
- **H2:** full storage, A and B bitwise equal; repetition bitwise equal; three mutation probes detected.
- **H3:** small multi-shot FWI (S-2/S-4 decks, L-BFGS, stages), CPU against GPU.
- **H4:** viscoelastic rheology reference (`tests/physics/test_sh_viscoelastic_rheology.py`) on the CUDA backend.
- **H5:** full local CI selection with the CPU build, bytewise unchanged.

**Durable tests:**
- `tests/test_sh_cuda_01_wiring.py` (no GPU, no compiled DENISE):
  - the SH kernel is compiled with `--fmad=false` and without fast math;
  - both `denise` and `denise_cuda` link the SH backend;
  - the router below sends exactly the released configurations to CUDA.
- `tests/physics/test_sh_cuda_01_backend.py`:
  - without a GPU (hosted CI): the plain `denise` stops on `cuda`; an unknown value stops; `cpu` is bytewise equal to unset;
  - with `denise_cuda` and exactly one visible device (optional prerequisite, skipped otherwise; `DENISE_CUDA_ARCHS` selects the architecture, default 86):
    - GPU against CPU with one process on the 32 × 32 driver case, FD4 with free surface and FD8 with CPML, within the limits of section 3 (bitwise equality is printed as a diagnosis);
    - full storage = plan A (automatic and 7 segments) = plan B = repetition, bytewise;
    - two processes are rejected.

**Running the SH driver tests on the GPU.** `tests/utilities/sh_cuda_route.sh` is a drop-in DENISE executable for the test suite. It runs every invocation that the CUDA preflight releases on `denise_cuda` with `DENISE_SH_BACKEND=cuda` and everything else on the CPU `denise`, and logs each decision:

```
ROUTE_CPU=$PWD/bin/denise ROUTE_CUDA=$PWD/bin/denise_cuda ROUTE_LOG=/tmp/route.log \
  python3 -m pytest tests/test_sh_s2_data_operators.py --denise-bin tests/utilities/sh_cuda_route.sh
```

Tests that check CPU K-5 log lines (section 3) or call the plain `denise` with `cuda` on purpose fail under the router by design.

**Ladder** (needs Owner permits):
- **L1:** B2, V3 start model, training shot 9, one gradient evaluation, GPU against CPU (4 ranks). Passed on 2026-12-10 (Rechner 4): traces bitwise equal, J equal in all 7 logged digits, gradients Vs/ρ/Q 1.9e-7 / 1.2e-8 / 1.3e-7.
- **L2:** end-to-end time per shot-iteration in L3 ≤ 198 s, which is at least 5× faster than 987.6 s.
- **L3:** V3 rerun on the GPU (16 shots × 8 iterations) against the stored CPU V3 results.

## 5. Not touched

- PSV kernel, M9, the legacy SH path and K-5/K-7 CPU semantics.
- No new parameter records.
