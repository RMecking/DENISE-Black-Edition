# K-8 contract: shot groups in the exact viscoelastic SH FWI

Status: interface and behaviour contract of roadmap package K-8.
- Owner decisions of 2026-12-03, fixed before candidate output:
  1. **Summation:** fixed shot order. The source energy E is formed per shot and then added in shot order.
  2. **Rejections:** as proposed. Rejected: more groups than shots; G > 1 with `RUN_MULTIPLE_SHOTS = 0`; insufficient node memory. Still allowed: uneven shot counts per group and `READREC = 2`.
  3. **Ladder case:** B2 with 12 shots, G = 1 against G = 3.
- Base: `modernization` at `1299ee5e`, merged with `modernization` at `fab9fa69` before the lock.
- No new parameter records.
- **Integrated with a limited claim (Owner decision 2026-12-04, after the ladder result in section 7b):**
  - **Claimed:** shot groups are selectable, and every G is bitwise equal to G = 1 on one compute node. Ladder criterion L1 passed.
  - **Not claimed:** a speed-up on the 8-core test workstation. L2 was missed with 1.125 and stays missed; it is reported as measured, not reworked.

## 1. Capability

The exact viscoelastic SH FWI (`FWI_SH_visc.c`, MODE 1, PHYSICS 5) runs with **G = NCOLORS ≥ 1 shot groups**. Before K-8 it required NCOLORS = 1.

- **Groups:** started with np = G · NPROCX · NPROCY processes, as Köhn's shot parallelism of the legacy code (`src/denise.c`). Group `COLOR` holds the processes `COLOR · NPROCX·NPROCY … (COLOR+1) · NPROCX·NPROCY − 1`.
  - `SHOT_COMM` connects the processes of one group.
  - `DOMAIN_COMM` connects the processes of one subdomain across the groups; its rank equals `COLOR`.
- **Selection in the program:** the process count alone selects it. With `np = G · NPROCX · NPROCY`, every stage and iteration distributes the shots over G groups.
- **Benchmark-ladder case:** B2 with 12 shots (x 4–120 m, V2-ABC settings, stage 1, 2 iterations), G = 1 with 4 processes against G = 3 with 12 processes.

## 2. Design

- **Model space is redundant.** Every group holds the full model and performs all model-space work on its group communicator, identically in every group:
  - material preparation, masks, tapers, preconditioner;
  - step scaling, L-BFGS, line-search control, model update;
  - the reductions of these steps.

  Only the shots are distributed. Every group therefore holds bitwise the same model, gradient, step and optimizer state at all times.
- **Scope of the bitwise claim (review note H1).** The model-space reductions run on each group's own communicator (`MPI_Allreduce` with `MPI_SUM` when NPROCX · NPROCY > 1). The groups stay bitwise identical only when the MPI library uses the same reduction algorithm in every group communicator.
  - **Shown:** this holds on one compute node, where Open MPI chooses the algorithm from communicator size and message length.
  - **Not shown:** several nodes with topology-aware collectives (for example HCOLL or `han`), where a group spanning two nodes may sum differently.
  - **No runtime check:** nothing detects such a divergence; a guard is a follow-up package before any multi-node use.
- **Shot assignment.** Shot `ishot` (1-based, source-file order) is computed by group `(ishot − 1) mod G` in round `(ishot − 1) div G`. In the last round, groups without a shot stay idle.
- **Round exchange.** After each round, the processes of one subdomain gather over `DOMAIN_COMM` (`MPI_Allgather`):
  - each group's header: status, shot objective, S-3 D-values;
  - the group's packed owned fields: raw gradients Vs/ρ/Q and, with `OPT_PRECOND ≠ 0`, the shot's source energy.
  - The trial objective of the line search gathers only the header.
- **Fixed shot order.** Every process adds the gathered contributions in shot order 1, 2, 3, …, starting from zero, in the same precision and order for every G.
  - **Objective:** in double precision.
  - **Fields:** in float, cell by cell.

  Hence objective, raw gradient and energy are **bitwise independent of G**, and so is every quantity derived from them.
- **Errors.** A non-zero status of any shot reaches every process through the header and ends the evaluation with that status on every process.
- **Communicators.** The exact path uses `denise_sh_group_comm()` (`include/fd.h`): `SHOT_COMM`, which is congruent to `MPI_COMM_WORLD` with one group. This covers:
  - all collectives of the exact path;
  - the halo exchanges `exchange_v_SH.c` and `exchange_s_SH.c`, whose neighbour ranks `INDEX[]` are group ranks (`initproc.c`) as in the PSV exchanges;
  - `matcopy_SH.c` and `matcopy_SH_adjoint.c`. `matcopy_SH_adjoint.c` is a guarded file of an earlier lock (review note H4); its only change is the communicator.

  The configuration checks, the stage controls and the node memory check stay on `MPI_COMM_WORLD`.
- **Legacy SH paths with G > 1 (review note H2): not supported.** The group communicator in the shared halo exchanges and `matcopy_SH.c` lets the legacy SH forward (MODE 0) and the other legacy SH paths run with G > 1, where the base hung. They run redundantly:
  - every group computes all shots;
  - there is no speed-up;
  - several groups write the same files at the same time, with the same content.

  Their results equal G = 1, but this is not shot parallelism, and these paths remain unsupported with G > 1. The legacy elastic SH paths (`L = 0`, among them `FWI_SH.c`) are refused with G > 1 by a message (`check_mode_phys.c`). Before, they hung, because `matcopy_elastic_SH.c` uses `MPI_COMM_WORLD`.
- **Unit harnesses.** The group functions are linked weakly. Standalone unit harnesses that link single SH files without the driver have no groups and fall back to one group on `MPI_COMM_WORLD`. The program links them (`src/Makefile`). The driver rejects G > 1 if the functions are missing.

## 3. Scientific contract

- **Unchanged.** Discrete equations, parameterisation, sources, receivers, boundaries, update ordering and precision are unchanged.
- **G-independence (bitwise, no tolerance).** For every G, all outputs are bytewise equal to G = 1 at the same decomposition (NPROCX × NPROCY): models, gradient, step, energy, preconditioner, taper and mask files, `.stf` files, the misfit log, and the log lines of MYID 0. A difference is a defect.
- **G = 1 against the base.**
  - **`OPT_PRECOND = 0`:** bitwise equal.
  - **`OPT_PRECOND ≠ 0`, one shot:** bitwise equal.
  - **`OPT_PRECOND ≠ 0`, several shots (Owner decision 1):** the base accumulated the source energy E of all shots in one running sum over shots and time steps. K-8 forms E per shot and adds the shots in shot order. E therefore differs from the base once, in the last bits. The objective and the raw gradient of the first iteration stay bitwise equal. The preconditioned step, and through it the following iterates, differ, and the difference grows over the iterations.
  - Measured in K6 (NPROCX 1, 2 stages × 2 iterations, against the base binary):
    - E in iteration 1: at most 1.25 · 10⁻⁶ relative;
    - models after 4 iterations: at most 2.52 · 10⁻⁶ relative (ρ);
    - later raw gradients: up to 6.4 · 10⁻⁴ relative to max|g| (grad ρ, stage 2 iteration 2);
    - steps: up to 1.0 · 10⁻⁴;
    - last J: 2.859684 · 10⁻³ against 2.859644 · 10⁻³ (1.4 · 10⁻⁵ relative).
  - These are measured and reported values (evidence K6), not an acceptance tolerance.
- **Restart.** The exact path has no restart from a run checkpoint. Its two restart forms keep the bitwise G-independence:
  - the K-5 checkpoint/replay of the forward history (`SH_EXACT_SEGMENTS > 0`);
  - a reload of a stage from a written model.

## 4. Feature coverage

Every feature selectable on the exact SH path at the base remains selectable with G > 1:
- S-2 data operators: time filter, time window with per-shot picks, offset mute;
- S-3 source estimation: `INV_STF` 1 and 3;
- `OPT_STEP_SCALING` 1 and 2;
- `OPT_PRECOND` 1 and 2, with the receiver term (A), the receiver taper (B), the topography taper (C) and its depth gain;
- `OPT_ALPHA_ADAPT`;
- L-BFGS;
- update mask file and source taper;
- K-5 segmented history;
- `INVMAT1` 1 and 3;
- `READREC` 1 and 2;
- FD order, mechanisms, free surface;
- several stages and reload.

The base's own rules apply unchanged, for example:
- L-BFGS requires `OPT_STEP_SCALING = 1`;
- `OPT_PRECOND = 2`, A and B require one receiver file for all shots.

**S-3 state.** It lives on the root of the group that computes the shot (`MYID_SHOT = 0`). The `.stf` output gathers the rows of all group roots over `DOMAIN_COMM` to MYID 0. MYID 0 takes the row of shot s from group (s − 1) mod G and writes the file as before.

## 5. Rejections (collective, before iteration 1, no model output)

- G > number of shots, or G > 1 with `RUN_MULTIPLE_SHOTS = 0`. The run stops with: `<G> shot groups (NCOLORS = np / (NPROCX*NPROCY)) for <n> shot(s); at most one group per shot (RUN_MULTIPLE_SHOTS=<r>).`
- Inconsistent group communicators (the `DOMAIN_COMM` rank differs from the group index), or the shot-group functions are not linked.
- **Insufficient node memory.** The K-5 node check sums, over all processes of a node and therefore over all groups on it:
  - each process's forward history;
  - with G > 1, its round buffers of (G + 1) · 4 · NX · NY floats (at most four packed fields; NX, NY local).

  The run stops with the record-135 message if the sum exceeds the node's physical memory.

## 6. Outputs and diagnostics

- **Written by group 0 only:** models and diagnostic fields. Their per-rank part files are named by subdomain position only, so other groups would collide.
- **Written by MYID 0, as before:** the misfit log and the `.stf` files.
- **Shot-group line.** With G > 1, MYID 0 prints `Exact SH shot groups: groups <G> processes_per_group <NPROCX·NPROCY> shots <n> rounds <ceil(n/G)> round_buffer_GiB_per_process <x>`. The `Exact SH history` line reports the node sum including the round buffers.
- **Per-shot STF lines.** `Exact SH STF: stage … shot … eps …` comes from the root of the computing group. With G > 1 the order of these lines between groups is not deterministic; their content is.
- **Legacy model echo.** `<MFILE>.denise.mu/.rho` from `readmod_visc_SH.c` is written by every group with identical content, as in the legacy shot-parallel code. This file is unchanged and not an inversion output.
- **No seismograms.** The exact FWI writes none, so there is nothing per shot to keep apart.

## 7. Evidence (integration gate; criteria fixed before candidate output)

**(a) Local, `tests/test_sh_k8_shot_parallel.py`.** The case is 32×32 with five shots and observed data from a MODE-0 run. At most four processes are used.

| Id | Check | Criterion |
| --- | --- | --- |
| K1 | All modules on: S-2 filter/window/mute, `INV_STF` 1, L-BFGS, `OPT_PRECOND` 2 + A + B + C + gain, mask, source taper; 2 stages × 2 iterations. Runs: G = 1, 2, 3, 4 (NPROCX 1) and G = 1, 2 (NPROCX 2). | bytewise equal to G = 1 |
| K2 | `SH_EXACT_SEGMENTS = 3` with G = 2 against full storage with G = 1; reload of stage 2 with G = 2 against G = 1. | bytewise |
| K3 | Three variants: (i) `READREC = 2` (different receivers per shot, `OPT_PRECOND` 1, C + gain), G = 1 against G = 2. (ii) `INVMAT1 = 3` with `OPT_STEP_SCALING 2` and `OPT_ALPHA_ADAPT`, G = 1 against G = 2. (iii) `INV_STF = 3`, FD order 8, two mechanisms, free surface, G = 1 against G = 3. | bytewise |
| K4 | Rejections of section 5 (G > shots; G > 1 with `RUN_MULTIPLE_SHOTS = 0`; history beyond node memory with G = 2). | abort before iteration 1, no output |
| K5 | The shot-group line, and the node sum including the round buffers. | exact values |
| K6 | Optional, `DENISE_K8_BASE_BINARY`; G = 1 against the base binary. | see below |

K6 in detail:
- **`OPT_PRECOND = 0`:** bytewise equal.
- **`OPT_PRECOND = 2`:** the raw gradient of iteration 1 and J of the first row are bytewise equal; later differences are measured and printed.

**Also local:**
- **Mutation probes.** Each mutant is built from a copy and must make K1/K2 fail. The probes cover a swapped shot assignment (gradient and objective path), an omitted group contribution, and a reversed round order.
- **Base comparisons.** The SH suites with their optional base comparisons, including SH-PRECOND-TOPO-01 P7.
- **Full local CI.** The complete Hosted CI selection, non-physics and physics, runs locally in a copy with `.git` before the lock.

**(b) Benchmark ladder** (separate Owner run permit). B2 with 12 shots, G = 1 (4 processes) against G = 3 (12 processes):
- **L1:** all outputs bitwise equal.
- **L2:** speed-up per iteration ≥ 2.0.
- **Cap:** 13 h wall, 90 CPU-h, 2.5 GiB per process.

**Ladder result (8-core workstation with 2 hardware threads per core, 30 GiB, one node):**
- **First block:** G = 3 reached its frozen 18 000 s timeout in iteration 2, so the block stopped and G = 1 did not run. Iteration 1 of G = 3 was complete.
- **Second block (Owner decision):** G = 1 alone, with the unchanged parameter file and the same binary, inputs and observed data (all hash-checked). It was stopped after iteration 1 and compared with iteration 1 of the G = 3 run.
- **L1: passed.** 15 files (the 14 iteration-1 model, gradient, step, energy, preconditioner, taper and mask files, and the misfit log) are bytewise equal, with equal file lists.
- **L2: missed, 1.125.** Iteration 1 took 13 466 s with G = 1 (4 processes) and 11 970 s with G = 3 (12 processes on 8 cores). By part: gradient 1.06, line search and update 1.20. The likely cause, not examined, is that the workstation's memory bandwidth is nearly saturated by 4 processes.
- **Memory:** at most 2.05 GiB per process; 24.4 GiB on the node with G = 3.
- **Consequence:** no speed-up claim for this workstation. The speed-up on a compute node with more cores and memory channels is not measured.
- **Runtime guard:** a check of the group-wise bitwise equality (note H1) is needed only before multi-node use.

K-8 is a workflow package (shot loop and I/O). It changes no operator, boundary or material treatment, so there is no physical reference case.
