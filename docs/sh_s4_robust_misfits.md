# S-4 contract: robust objectives in the exact viscoelastic SH FWI

Status: interface and behaviour contract of roadmap package S-4 (`docs/roadmap.md`, strand SH).
- Owner decisions F1–F6: 2026-12-05, fixed before the first candidate output.
- Base: `modernization` at `8c022c3b`.
- Scope of this package: the normalized cross-correlation per trace (A1) and per shot (A2). The envelope objective and AGC on data and synthetics are follow-up packages (F1, F2); records 178–180 stay free for them.

## 1. Capability

The exact viscoelastic SH FWI (MODE 1, PHYSICS 5, L > 0, physical Q) accepts `LNORM` 5 in the workflow column `LNORM`, per stage, in addition to `LNORM` 2.

| Control | Values | Meaning |
| --- | --- | --- |
| workflow `LNORM` (per stage) | 2 | L2, as at the base |
| | 5 | normalized cross-correlation (NCC) |
| record 176 `NKK_SCOPE` (per run) | 0 (default) | NCC per trace (A1) |
| | 1 | NCC per shot (A2) |
| record 177 `NKK_FLOOR` (per run) | 0 (default) | built-in relative floor 1e-3 |
| | > 0 | own relative floor |

- Records 176 and 177 are read with a checked return value, as records 171–174.
- Record 175 is not used. `read_par` counts records by position, so a parameter file that sets 176/177 needs a placeholder line 175 (and all lines before it).
- Records 176/177 must be 0 outside the exact visco-SH FWI (`check_mode_phys`).
- With `LNORM` 2 in every stage, every output (models, gradients, steps, misfit log, `.stf` files and log lines) is bitwise equal to the base, also with several shot groups (K-8). The new log line (section 5) is printed only if a stage uses `LNORM` 5.

## 2. Objective

Notation per shot, as SH-S2: B the stage filter (on the source signal and on the observed traces), W the fixed diagonal SH-S2 weights (time window, offset mute, last sample 0 under `TIME_FILT` 1). For trace i, s_i = F(m; B w) and d_i = B d at the receiver; a_i = W s_i and b_i = W d_i over the samples k = 2..NT (the same samples as the L2 objective).

**Order of operators (F3):** stage filter B → weights W → normalization. The normalization acts on the weighted trace a = W s, not on the full trace, so that arrivals outside the window do not set the scale. The model mask of S-M acts in model space and is not affected.

**Per trace (`NKK_SCOPE` 0):**

J = Σ_shots Σ_i [ 1 − a_i·b_i / (n_a,i ‖b_i‖) ],  n_a,i = √(a_i·a_i + ε²),  ε = `floor` · mean_i ‖b_i‖.

**Per shot (`NKK_SCOPE` 1):** the same with one unit per shot: a and b are the whole weighted shot sections (all traces of the shot over all subdomains), and ε = `floor` · ‖b‖.

- **Identity.** ½‖a/‖a‖ − b/‖b‖‖² = 1 − a·b/(‖a‖‖b‖): trace normalization followed by L2 is the NCC. The package therefore has one objective per scope, not two.
- **Bounds.** Each unit contributes a value in [0, 2]; one outlier trace cannot dominate the per-trace objective.
- **Traces with ‖b_i‖ = 0** (completely muted or dead observed traces) are left out in both scopes: they enter neither the objective, nor the sums of the per-shot unit, nor the mean of the floor, nor the adjoint source. The selection depends on the observed data only.
- **Floor.** ε is formed from the observed data, per shot and stage, and is independent of the model, so the gradient stays exact. The mean in the per-trace floor runs over the traces of the shot with ‖b_i‖ > 0. For the per-shot unit the "mean over units" is ‖b‖ of the single unit; this is how F3 ("ε = `NKK_FLOOR` · mean ‖b‖ over the traces of the shot") is read for the per-shot scope (interpretation, recorded here and in the report).
- **Scaling.** Without the floor, J is invariant to any positive factor on the synthetic or the observed traces of a unit. The floor breaks this slightly: ε scales with the observed data but acts in the synthetic norm n_a, so each unit carries the extra term ≈ c_u ε² / (2 ‖a‖²), with c_u = a·b/(‖a‖‖b‖).
  - A global factor c on the observed data changes ε by c and therefore J by this term only. With a negligible floor (ε² below the double rounding of a·a), J and the gradient are unchanged in both scopes, bitwise for c a power of two.
  - Per-receiver factors change the per-trace J only through ε (the mean ‖b_i‖); the per-shot J changes, because the amplitudes between traces are kept.
  - **Size of the floor term.** With `NKK_FLOOR` 1e-3 and ‖a_i‖ near mean ‖b_i‖, the term is about 5e-7 per unit. It matters only near convergence, where 1 − c_u is of the same size. On the 32x32 test fixture (start model close to the true model, J ≈ 2.7e-5 for four kept traces) a global data factor 2 moves J by about 24 %. At a perfect fit (a = b) the floor gives a small gradient towards larger synthetic amplitude, of relative size ε²/‖b‖². The floor is the Owner's choice (F3); the report gives the numbers.

**Adjoint source** (∂J/∂s, then the unchanged exact adjoint of the forward):

∂J/∂s_i = W [ −b_i / (n_a ‖b‖) + (a·b) a_i / (n_a³ ‖b‖) ],

with the a·b, n_a, ‖b‖ of the unit that holds trace i. The reverse sweep, raw gradient assembly, line search, L-BFGS, model mask, preconditioner and shot groups are unchanged; only the receiver cotangent changes.

**MPI.** Per shot, one `MPI_Allreduce` of three doubles on the shot-group communicator (K-8): per trace the sum of ‖b_i‖ and the number of traces with ‖b_i‖ > 0; per shot a·b, a·a and b·b. The per-shot value is added once, on rank 0 of the group, so the group sum is exact. The shot objectives are added in shot order as before, so the result does not depend on the number of groups G (bitwise). Different domain decompositions change the rounding of the sums only.

### Deliberate deviations from legacy (genealogy, not oracle)

Legacy `calc_res.c` (`LNORM` 5, `GRAD_FORM` 2) forms J = −Σ_i s_i·d_i / (‖s_i‖‖d_i‖ + `EPS_LNORM`) over all samples of the unweighted traces.

| Item | Legacy | Here |
| --- | --- | --- |
| Value | −Σ c_i (between −N and N) | Σ (1 − c_i) (between 0 and 2N); same minimizer |
| Floor | additive `EPS_LNORM` in the denominator | ε² inside the synthetic norm, relative to the observed amplitude (scale-free) |
| Samples, weights | all samples, window after the correlation | k = 2..NT, SH-S2 weights inside the correlation (F3) |
| Scope | per trace only | per trace or per shot (record 176) |
| `NORMALIZE` (max-abs normalization) | allowed | rejected: not continuously differentiable where the maximum moves to another sample |

## 3. Interplay with SH-S3 (`INV_STF`, F4)

| `INV_STF` | with `LNORM` 5 | Reason |
| --- | --- | --- |
| 0 | allowed | known signal form, unknown strength: the main case |
| 3 | allowed | The signal v is estimated once per stage and shot with the weighted L2 estimator of SH-S3 and then kept fixed. The forward uses B v; the shot objective is the NCC of that forward. With v fixed, the gradient is exact; the amplitude of v does not matter. |
| 1 | rejected | Variable projection needs ∂D/∂v = 0 for the same objective; with NCC that term would be missing and the gradient would not be exact. |

With `INV_STF` 3 and `LNORM` 5:
- the `.stf` output and the line `Exact SH STF: stage … shot … D … E …` report the L2 estimation terms, not the objective;
- the per-shot cross-check line `Exact SH STF: shot … D_forward … D_estimator …` (an L2 identity) is not printed.

## 4. L-BFGS and stage changes

`visco_sh_exact_lbfgs_begin_stage` freezes the class scales and clears the memory at every stage, so a change of objective between stages is clean. Line search, trial objective and objective/gradient use the same objective within a stage (the four callers of SH-S2 read the same switch). The misfit log shows the value of the chosen objective; its size is not comparable between L2 and NCC stages. The stage criterion (`PRO`) is relative and not affected.

## 5. Validation (collective, before the first iteration) and log

The driver aborts collectively before model output if:
- a stage has `LNORM` ∉ {2, 5} (`LNORM` 1, 3, 4, 6, 7, 8 are rejected: `ENV`/`LNORM` 6 waits for the envelope package);
- a stage has `LNORM` 5 together with `INV_STF` 1, or with `NORMALIZE` ≠ 0;
- `NKK_SCOPE` ∉ {0, 1}, or `NKK_FLOOR` < 0 or not finite;
- record 176 or 177 is not a number (`read_par`);
- record 176 or 177 is not 0 outside the exact visco-SH FWI (`check_mode_phys`).

The wrappers and shot functions repeat these checks (fail closed).

If any stage uses `LNORM` 5, MYID 0 prints per stage:

`Exact SH misfit: stage <n> LNORM <l> (<L2|normalized cross-correlation>) scope <trace|shot> floor <effective relative floor>`

## 6. Code

| File | Change |
| --- | --- |
| `src/SH/exact_sh_misfit.h` (new) | NCC objective and adjoint source of one shot (`exact_sh_ncc_shot`), configuration check, effective floor |
| `src/SH/obj_sh_visc_exact_shot.c`, `src/SH/grad_obj_sh_visc_exact_shot.c` | `LNORM` 5 branch; the L2 code is unchanged |
| `src/SH/obj_sh_visc_exact.c`, `src/SH/grad_obj_sh_visc_exact.c` | preflight, scope and floor into the shot request, `INV_STF` 3 with NCC |
| `src/SH/FWI_SH_visc.c` | per-stage validation, record checks, stage log line |
| `include/fd.h` | `ncc_scope`, `ncc_floor` in both shot requests |
| `include/globvar.h`, `src/read_par.c`, `src/check_mode_phys.c` | records 176/177 |

## 7. Evidence (integration gate, `AGENTS.md`)

`tests/test_sh_s4_robust_misfits.py`, with the criteria fixed before the first candidate output:

- **U1** objective against an independent formula (both scopes, with and without weights, dead and muted traces, 1/2/3 ranks), relative 1e-13;
- **U2** adjoint source against fourth-order central differences in data space with exactly representable steps, relative 1e-8;
- **U3** six mutation probes of the header, each detected by U1 or U2;
- **D1** directional derivative of the raw gradient (Vs, ρ, Q together) against fourth-order central differences of J, both scopes, alone and with filter, window and mute, 1 and 2 ranks, and `INV_STF` 3 against the same objective with the fixed signal as source file; tolerance 5e-3 as SH-S2;
- **D2** logged J against an independent offline reference (1e-5 without, 1e-4 with filter);
- **D3** with `NKK_FLOOR` 1e-9, a global factor 2 on the data leaves J and gradient bitwise unchanged (both scopes), and per-receiver gains leave the per-trace J unchanged and change the per-shot J; the shift with the default floor is printed (report only);
- **D4** multi-stage run L2 → NCC → NCC with `INV_STF` 3 and L-BFGS: stage lines, accepted descending steps, path equality of objective and objective/gradient;
- **D5** G = 1 against G = 2, 3 bitwise with NCC on (K-8 fixture, all modules, per-shot scope also with two subdomains per group);
- **D6** rejections before the first iteration;
- **D7** (optional, `DENISE_S4_BASE_BINARY`) `LNORM` 2 everywhere bitwise equal to the base binary, on the SH-S2 fixture (two subdomains) and on the K-8 fixture with G = 2.

No independent physical reference case: the package changes the objective, not an operator, boundary or material treatment. The benchmark-ladder case B1 (F6: per-receiver gains 10^U[−0.3, 0.3] plus a global factor 2, four arms, criteria K1–K4) needs a separate run permit of the Owner.
