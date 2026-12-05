# PSV-P-3c: source signal estimation in the exact viscoelastic P/SV FWI

Contract of package P-3c.  Owner decisions 2026-12-05: the worker proposal
("as proposed") and the explosion support (sample 1 fixed to 0).  Base
`modernization` at `8c022c3b`.

## Capability

The exact viscoelastic P/SV FWI (FD4, L=1, `INVMAT1`=1, `GRAD_FORM`=2, CPML,
with or without the P-3 free surface, CPU serial and MPI, single-GPU CUDA,
sequential multi-shot, frequency stages, P-3b data selection) accepts the
workflow control `INV_STF` per stage:

| `INV_STF` | Meaning |
|---|---|
| 0 | known source signal, as at the base |
| 1 | variable projection: the signal of every shot is re-estimated at every objective evaluation, line-search trials included |
| 3 | fixed per stage: the signal of every shot is estimated at the first evaluation of the stage and then held; with `OFFSETC_STF` > 0 the estimation uses only receivers with offset < `OFFSETC_STF` |

With `INV_STF` = 0 in every stage every output is byte-identical to the base
(CPU and CUDA).  The SH path, the M9 operators and the historical (non-exact)
PSV path are unchanged.  The SH estimator `src/SH/visco_sh_exact_stf.c` is
reused without modification.

**`INV_STF` = 3 with `OFFSETC_STF` is built and tested, but not qualified for
land data.**  Near offsets of land data are dominated by surface waves; with
a wrong shallow model the signal takes up part of the model error.  The main
route is `INV_STF` = 1.

## Objective

Per shot s, with the P-3b weight W = a · w_T · m · m_k (one weight per
receiver and sample, the same for vx and vy) and the stage filter B:

```
Phi_s(m) = min_v 1/2 sum_{c = vx, vy} sum_i sum_k ( W_i(k) ( (g^c_i * v)(k) - (B d^c_i)(k) ) )^2
           + 1/2 eps_s |v|^2
```

- **One signal** v for both components: a source has one time function.
  The estimator gets the vx and vy traces as 2 · ntr traces.  A_s, the
  normal matrix, sums over both components; G1 (record 171 = 1) acts on
  both together, as in P-3b.
- v is the signal **before** the stage filter.  The forward source is B v.
- g^c_i is the receiver trace of the impulse forward with source
  B e_first, with the free surface if it is on.  The discrete forward is
  linear and time-invariant from sample `first` on, and so is B except
  at sample 1 (see the high-pass limit below); then g * v equals the
  forward of B v on samples 1..NT-1 (binary32 rounding).  Sample 1 has
  weight 0 in W, and sample NT under `TIME_FILT`=1 as well.
- **High-pass limit (forces).**  With a high-pass in the stage filter
  (`FC_low` > 0) the legacy filter (`seife_hpb`) subtracts the first
  sample from the whole trace before filtering, so B is not shift-invariant
  at sample 1: B e_1 is not a shifted copy of B e_j.  For the forces
  (support from sample 1) g * v then equals the forward of B v only
  approximately; the error is of order v(1) tan(pi FC DT)^ORDER.  In the
  review probe (20 Hz low-pass, 5 Hz high-pass, DT 0.4 ms) the runtime
  check stayed at 6e-8 to 4e-7; it can grow with FC DT.  The explosion is
  not affected (v(1) = 0, and B e_2 starts with 0).  The runtime check
  warns above 1e-3 of Phi_s (see the log).
- `INV_STF` = 1: Phi_s as written (variable projection).  `INV_STF` = 3:
  v is the minimiser at the first evaluation of the stage; Phi_s keeps
  every trace and the weights W of the objective (the offset restriction
  only acts on the estimation).

### Support

N_w = `round(STF_LENGTH / DT)`, clipped to 1..NT (`STF_LENGTH` is record
134, as in S-3; negative means 0.5 · `TIME`).

| Source type | Injection | Unknowns | Basis |
|---|---|---|---|
| 1 explosion | centred time derivative (`psource`): (s[n+1] - s[n-1]) / DT | samples 2..N_w, v(1) = 0 | B e_2 |
| 2, 3, 4 forces | the sample itself (`update_v_PML_PSV`) | samples 1..N_w | B e_1 |

The explosion injects the centred difference of the signal.  Sample 1 would
need a sample 0 that the program does not compute, so F(B e_1) is not a
shifted copy of F(B e_j).  With sample 1 fixed to 0 the convolution model is
exact (Owner decision 2026-12-05).  The `.stf` file keeps N_w samples per
shot; for an explosion the first is 0.

The other source types (moment tensor 5 and higher) are rejected.  On CUDA
only type 1 is accepted, as the CUDA path already admits only explosions.
`QUELLART`, `SIGNAL_FILE` and the `SOURCE_FILE` columns delay, frequency and
amplitude do not enter the estimated source; a delay must fit into
`STF_LENGTH`.  The source azimuth (type 4) and the type do.

### Regularisation, estimator and gradient

As in S-3 (`docs/sh_s3_stf_contract.md`, section 2):

- eps_s = `EPS_STF` · trace(A_s) / n, n the number of unknowns (N_w - 1 for
  the explosion, N_w for the forces), A_s with the estimation weights.  It
  is frozen at the first evaluation of each shot in each stage and is part
  of Phi.
- PCG in double precision, true relative residual <= 1e-11, else the
  evaluation fails collectively.  The estimation runs on rank 0 of the
  shot group from the gathered global traces and is broadcast, so the
  signal does not depend on the domain decomposition.
- The gradient is the existing exact adjoint gradient with the source B v
  held fixed (variable projection; for `INV_STF` = 3, v is fixed anyway).
  No new adjoint.  The gradient is exact although trace(A_s), and thus the
  value eps_s would have, depends on the model: eps_s is frozen per shot
  and stage at the first evaluation, so within a stage it is a constant,
  and the term 1/2 |v|^2 d(eps_s)/dm does not exist.  At the minimiser
  the derivative of the shot objective with respect to v vanishes, so v
  may be held fixed (up to the PCG residual, <= 1e-11 relative).

**Choice of `EPS_STF` (finding, 2026-12-05).**  The explosion injects a
time derivative, so its basis traces carry more energy at high frequencies
than those of a force.  Unfiltered, trace(A) is then dominated by
frequencies above the signal band, and eps_s damps the signal band.  At the
true model with same-solver data and no filter (test A3) the relative error
of the recovered explosion signal grows with `EPS_STF`:

| `EPS_STF` | 1e-3 | 1e-4 | 3e-5 | 1e-5 |
|---|---|---|---|---|
| rel. L2 error | 1.7e-2 | 1.9e-3 | 5.9e-4 | 2.0e-4 |

The force (type 3) reaches 1e-4 with `EPS_STF` = 1e-3, and so does the
explosion with a 20 Hz stage filter (2e-4).  Unfiltered explosion stages
need an `EPS_STF` about 100 times smaller than filtered stages or forces:
with `EPS_STF` = 1e-3 the estimated signal of an unfiltered explosion
stage is biased by about 2 %, mostly as a smaller amplitude in its band.
The bias is a property of the damping, (A + eps I)^-1 A v_true - v_true
= -eps (A + eps I)^-1 v_true, not a program error (independent review
2026-12-05).  A stage with `INV_STF` != 0, `TIME_FILT` = 0, an explosion
and `EPS_STF` > 1e-4 prints a warning; eps_s is not scaled by band.

### Cost

- Gradient evaluation: one additional forward per shot (the impulse
  forward, receiver traces only), then the forward of B v with the
  trajectory for the adjoint.  This forward also gives the runtime check
  D_forward against D_estimator.
- Line-search trial: the impulse forward replaces the forward with the
  configured source; Phi_s follows from g * v.
- On CUDA the impulse forward runs as a trial forward, so the CUDA exact
  FWI report counts one extra trial forward per shot and gradient
  evaluation.

## Interface

No new records.  Used: `INV_STF`, `EPS_STF`, `OFFSETC_STF` (workflow
columns) and `STF_LENGTH` (record 134).  Records 181-183 stay free.

**Rejected at the start of a stage (every rank):**
- `INV_STF` outside {0, 1, 3};
- with `INV_STF` != 0: `EPS_STF` <= 0 or not finite, `OFFSETC_STF` < 0 or
  not finite, `OFFSETC_STF` != 0 with `INV_STF` = 1, `NORMALIZE` != 0,
  N_w < 1;
- an explosion with N_w < 2 (no unknown left);
- a source type outside 1-4; on CUDA (`DENISE_PSV_BACKEND`=cuda) a type
  other than 1.

At the first evaluation of a shot: if the weights (`OFFSETC_STF`,
`OFFSET_MUTE`, `TRKILL`, `TIMEWIN`) leave nothing for the estimation, eps_s
is 0 and the run stops collectively with "no trace (or no weight) left for
the source estimation".

**Log (MYID 0, stdout):**
- per stage: `Exact PSV STF: stage <n> INV_STF <v> STF_LENGTH <s> N_w <n>
  EPS_STF <e> OFFSETC_STF <o> (QUELLART <q> not used for the source)`;
- per shot at its first evaluation in a stage: `Exact PSV STF: stage <n>
  shot <s> eps <eps_s> receivers <used> of <total> support <first>..<N_w>`;
- per shot and gradient evaluation: `Exact PSV STF: shot <s> D_forward <D>
  D_estimator <D> rel <r>` (runtime check of g * v) and `Exact PSV STF:
  stage <n> it <k> shot <s> D <D> E <eps term> eps <eps_s> max|v| <..> |v|
  <..> pcg_it <i> relres <r>` (`pcg_it 0` for a held signal);
- warnings (no abort): `Exact PSV STF: WARNING shot <s> runtime check
  |D_forward - D_estimator| / Phi_s <r> > 1e-3 ...` when the difference
  exceeds 1e-3 of the shot objective Phi_s = D + E (not of D alone: at a
  near-perfect fit, as at the true model, D is binary32 rounding noise and
  the logged `rel` reaches a few 1e-3 there), and `Exact PSV STF:
  WARNING stage <n> is unfiltered (TIME_FILT 0) with an explosion and
  EPS_STF <e> > 1e-4 ...` at the start of such a stage.  With `INV_STF` = 0
  neither is printed.

**Output:** after every gradient evaluation MYID 0 writes
`<INV_MODELFILE>_stage_<s>_it_<k>.stf`: little-endian binary32, one row of
N_w samples per shot, the signal before the stage filter.

## Code

- `src/PSV/visco_psv_exact_stf.c`: stage checks and state, impulse
  forward, gather, estimation with the SH estimator, broadcast, source B v,
  runtime check, output.
- `src/PSV/visco_psv_exact_data_selection.c`: new
  `visco_psv_exact_selection_operator` gives B d and W of all global
  traces of a shot (the P-3b weights, unchanged).
- `grad_obj_psv.c`, `obj_psv.c`: on the exact path with `INV_STF` != 0 the
  signal comes from the estimation; the legacy `stf_psv` and the rule
  "source filter only with `INV_STF` = 0" are bypassed there.
- `calc_res_PSV.c`: the weighted residual of P-3b is used whenever the
  estimation is on.
- `FWI_PSV.c`: `INV_STF` is no longer rejected on the exact path; stage
  start and output.
- `psv_cuda_dispatch.c`: host-side configuration only; the device gets the
  finished signal.  No kernel changes.

## Evidence

`tests/physics/test_psv_p3c_stf.py`, on the P-3b free-surface case (two
shots, seven receivers, source azimuth 20° for the forces); three cases:
plain (`INV_STF` = 1), combined (`INV_STF` = 1 with time window, near-offset
mute, trace kill, G1 and a 20 Hz filter) and fixed_offset (`INV_STF` = 3,
`OFFSETC_STF` = 130 m):

- **A1 objective:** Phi against an offline dense least-squares solution
  from the impulse traces and the observed data; relative 2e-6 unfiltered,
  1e-4 filtered; eps_s and v agree; every runtime check D_forward against
  D_estimator <= 1e-4; the first `.stf` sample of an explosion is 0.
- **A2 gradient:** the directional derivative against central differences
  of the offline Phi (eps_s frozen; for `INV_STF` = 3 also v), steps 0.02,
  0.01, 0.005, asserted at 0.01 and 0.005: 2 % relative, same sign.
- **A3 recovery:** at the true model with same-solver data from a known
  signal (two shifted Ricker wavelets, `STF_LENGTH` 0.2 s), B v = B w_true
  within relative L2 error 1e-3, for the explosion and the vertical force
  unfiltered and the explosion in the combined case.  The unfiltered
  explosion runs with `EPS_STF` = 1e-5 (Owner decision 2026-12-05, see
  "Choice of `EPS_STF`"); the others with 1e-3.
- **A4:** with `INV_STF` = 0 the outputs are byte-identical to the base for
  the P-3b cases, 2x2 ranks, a two-stage FWI and a moment-tensor run, and
  on CUDA (checked on the development machine with base and candidate
  binaries; not part of the test file).
- **A5:** 1x1 and 2x2 ranks give byte-identical signals, objective and
  gradients.
- **A6:** a two-stage FWI (12 and 20 Hz, two iterations) runs with
  `INV_STF` = 1 and with `INV_STF` = 3 and `OFFSETC_STF`; every relres
  <= 1e-11, runtime checks <= 1e-4, `INV_STF` = 3 keeps the signal within a
  stage.
- **Validation:** eight invalid configurations fail closed with their
  named message.

`tests/physics/test_psv_p3c_stf_cuda.py` (optional prerequisite): CPU
against CUDA on the combined case, byte-identical signal, objective and raw
gradients; CUDA rejects a force with `INV_STF` != 0.

No new physical reference case: P-3c changes neither operator, boundary
nor material.  The ladder case PSV-FS-LAND-01-STF (arms A known signal, B
wrong fixed signal, C estimated; criteria L1-L4 fixed in the proposal of
2026-12-05) is reported separately.

## Known limits

- `INV_STF` = 3 with `OFFSETC_STF` is not qualified for land data.
- Unfiltered explosion stages need a small `EPS_STF` (finding above).
- Forces in stages with a high-pass: the convolution model is approximate
  at sample 1 (high-pass limit above).
- The runtime check only warns; it does not stop the run.
- One signal per shot for both components; source types 1-4 only, on CUDA
  type 1 only.
- With `INV_STF` != 0 every exact evaluation uses the P-3b data operator,
  also an unfiltered single shot without selection.
- The `.stf` output exists only for gradient evaluations; the signal at the
  model accepted last in a stage is not written (as S-3).
- A restart in the middle of a stage freezes eps_s at the restart model (as
  S-3).
