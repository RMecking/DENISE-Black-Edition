# PSV-P-4: FD order 8 in the exact viscoelastic P/SV path

Contract of the P-4 package (task packet of 2026-12-06, owner decisions on
proposal PSV-P4-VORSCHLAG-20261206).

## Capability

The exact viscoelastic P/SV FWI (L=1, `INVMAT1`=1, `GRAD_FORM`=2, CPML,
CPU with MPI and single-GPU CUDA) accepts `FD_ORDER`=8 (record 5) in
addition to 4.  No new input record is introduced.  Only Holberg
coefficients with `MAX_RELATIVE_ERROR`=1 (0.1 %, record 6) are claimed;
Taylor coefficients run and are reported, not claimed.  FD4 results are
byte-identical to the base 7256809 on CPU (serial and MPI) and CUDA.

Behaviour change for existing decks: an FWI deck with `FD_ORDER`=8 inside
this envelope now takes the exact path automatically, and with `FREE_SURF`=1
also the exact free surface.  Results of such FD8 decks therefore differ
from those of earlier versions.  There is no switch back to the former FD8
path.

## Derivative building block

Staggered first differences of half order H = `FD_ORDER`/2 (2 or 4):

```
forward  D+ u[i] = sum_{k=1..H} hc_k (u[i+k]   - u[i-k+1])
backward D- u[i] = sum_{k=1..H} hc_k (u[i+k-1] - u[i-k])
```

summed left to right (`s = hc_1 (..); s += hc_2 (..); ...`), which is the
legacy expression of `update_v_PML_PSV` / `update_s_visc_PML_PSV`, so the
FD4 instance is bit for bit the former code (no FMA: CPU without `-march`,
CUDA with `--fmad=false`).  The halo is nd = H+1 cells; arrays span
-nd+1..N+nd.  The transposes (CPU `add_*` helpers, CUDA gather kernels) are
the same sums with the roles of the two cells exchanged, in double.

Memory-variable constant: the legacy FD8 branch writes `2.0*d` (double),
FD4 `2.0f*d` (float).  CUDA mirrors the branch that the CPU runs.

## Recording hooks and the FD8 bulk path

The exact path records the post-CPML operands through the hooks
`visco_psv_exact_velocity` / `visco_psv_exact_strain`; P-4 adds them to the
case-8 loops.  The FD8/L=1 bulk fast path of `update_s_visc_PML_PSV` has no
hook; it is switched off while the hooks record or compare (mode 0).  It is
bitwise the case-8 loop in the default build without FMA, so the unrecorded
checkpoint pass (bulk path) and the recording replay (loop) produce the same
states.

## Free surface with FD8

Record 170 (`FREE_SURF_EXACT`=1) accepts `FD_ORDER`=8 (owner option (c):
full FD8 surface, no reduced-order rows).  The PSV-P-3 construction is kept
and widened to H=4 ghost rows above the surface row j=1:

```
stress mirrors   syy[1-m] = -syy[1+m],  sxy[1-m] = -sxy[m]   m=1..4,  syy[1]=0
vx ghosts        vx[1-m]  = vx[1+m] + (2m) DH W               m=1..3
vy ghosts        vy[1-m]  = vy[m]   - (2m-1) DH ey / S        m=1..4
S = hc_1 + 3 hc_2 + 5 hc_3 + 7 hc_4   (float, summed in this order)
```

W and ey are the P-3 surface-row terms (traction-free syy at j=1 with the
corrected x-operands, now 4-term sums).  The vy ghosts are linear in depth;
FD8 divides them by S, so the FD8 backward difference at j=1 returns exactly
ey.  FD4 does not divide: the P-3 expression is unchanged and its difference
at j=1 returns (hc_1 + 3 hc_2) ey (0.99896 ey with Holberg).  The
transpose (`surface_reverse_ghosts_fd8`, CUDA `adjoint_surface_ghosts_fd8` /
`adjoint_surface_mirrors_fd8`) folds the ghost cotangents back onto rows
1..4 and the W / ey terms in the reverse order of the forward.  NY >= 5 per
subdomain is required with FD8.  The M9 Born operator is not affected.

## MPI

The forward halo exchange is the legacy `FDORDER`-generic one.  The exact
transposes of the stress/velocity halo copies already loop over
fdo = H+1; only the size of the distributed adjoint exchange buffers is
now (2 fdo - 1) lines (FD4: 5, unchanged; FD8: 9).

## CUDA

Single-GPU CUDA runs FD8 with the same envelope as FD4 (L=1, 1x1, explosive
source, CPML).  Stencils are templated on H; halo, pitch and up/download
offsets follow fdorder/2.  The default build (`--fmad=false`) is byte-identical
to the CPU for FD4 and FD8.

## Stability and dispersion

`checkfd_ssg_visc` is order-aware: DT is rejected above
DH / (sqrt(2) gamma cmax), gamma = sum |hc_k| (FD4 1.1846, FD8 1.3459 for
Holberg 0.1 %), so FD8 allows 0.88 of the FD4 time step.  Points per
wavelength (warning): FD4 8.32, FD8 3.69 at the shortest wavelength.

## Evidence

Local, WSL, candidate of stage 2 (base 7256809):

| Check | Result |
|---|---|
| FD4 byte-identical to base, CPU (13 cases: gradient with/without surface, 1x1/2x2, full storage, dot, STF, two-stage FWI) | PASS |
| FD4 byte-identical to base, CUDA (4 cases) | PASS |
| FD4 runtime, median of 5 (400x200, 2000 steps, gradient): CPU / CUDA ratio | 1.021 / 1.000 (limit 1.03) |
| FD8 segmented replay = full storage (bytes) | PASS |
| FD8 dot test, no surface, 1x1 / 2x2 | 1.8e-7 / 1.8e-7 (limit 1e-4) |
| FD8 dot test, free surface, 1x1 / 2x2 | 3.4e-8 / 3.4e-8 |
| FD8 central differences, no surface, 6 directions | max 0.58 % (limit 2 %), signs equal |
| FD8 central differences, free surface, 7 directions | max 0.21 %, signs equal |
| FD8 2x2 gradient = 1x1 (bytes), with and without surface | PASS |
| FD8 CFL: DT between FD8 and FD4 limit rejected with FD8, accepted with FD4 | PASS |
| FD8 CPU = CUDA (forward and gradient bytes), with and without surface | PASS |

Tests: `tests/physics/test_psv_p4_fd8_exact.py`,
`test_psv_p4_fd8_surface.py`, `test_psv_p4_fd8_cuda.py`.  The CUDA harness
fail-closed checks for an unsupported order now use `FDORDER`=6 instead of
8, since 8 is admitted.

### Dispersion reference PSV-P4-REF-DISPERSION (limited claim)

The case carries the `extended` marker and is therefore outside the
mandatory CI selection (`-m 'not extended'`).  Criterion (i) is known to be
missed for FD4 at G=4 and G=6 (measurement method, limited claim, see
below); the test is neither skipped nor marked XFAIL.

Frozen case `tests/physics/test_psv_p4_dispersion_reference.py`, run on
2026-12-06 with the stage-2 candidate (16 runs).  err = c_meas/c_phys - 1:

| Run | P | S |
|---|---|---|
| FD8, G=4 | -0.018 % | -0.015 % |
| FD8, G=6 | +0.016 % | +0.017 % |
| FD4, G=4 | -0.53 % | -0.58 % |

* (ii) FD8 G=4 <= 0.1 % and FD4 G=4 >= 10x FD8 (30x / 38x): met.
* (iii) FD8 G=6 <= 0.2 %: met.
* (i) measured/predicted: met in all FD8 runs (max 2.5e-4, bound 5e-4) and
  for FD4 at G=8 and 12; **missed for FD4 at G=4 (+1.19 % / +1.14 %, bound
  0.34 %) and G=6 (-0.096 % / -0.066 %, bound 0.05 %)**.  The test reports
  FAIL; test, oracle and bounds are unchanged.

The FD4 kernel is byte-identical to the base.  Applying the frozen `measure()`
to synthetic Ricker pulses propagated with the oracle's own discrete
dispersion relation (no DENISE) reproduces the same four misses at the same
size (G=4 +1.14 %, G=6 -0.068 %) and passes every other case, so the misses
are a property of the measurement for strongly dispersed pulses, not of the
kernels.  Owner decision 2026-12-06: limited claim, no oracle change, no
re-run; the evidence goes to the independent review.

The B3-S2 ladder run is outstanding; it needs the owner's run release.
