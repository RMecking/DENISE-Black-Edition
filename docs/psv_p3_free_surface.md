# PSV-P-3: flat free surface in the exact viscoelastic P/SV path

Contract of the P-3 package, step 1 (free surface with a known source
signal).  Source-signal estimation is a separate later step.

## Capability

The exact viscoelastic P/SV FWI (FD4, L=1, `INVMAT1`=1, `GRAD_FORM`=2,
CPML, CPU with MPI and single-GPU CUDA, sequential multi-shot, frequency
stages, P-2b/P-2c optimizer options) accepts `FREE_SURF`=1.  No new input
record is introduced.  The historical (non-exact) paths keep Koehn's
surface routines `surface_elastic_PML_PSV` / `surface_visc_PML_PSV`
unchanged and byte-identical.

Selection (owner decision 2026-12-02, option C): the exact surface is
always used by the forward of the exact FWI (`MODE`=1, lower-case modes 0
and 2, CPU and CUDA) and by its checkpoint replay.  Forward modelling
(`MODE`=0) is selected by the optional input record 170:

| Record 170 `FREE_SURF_EXACT` | `MODE`=0 with `FREE_SURF`=1 |
|---|---|
| 0 (default, also when absent) | historical routines `surface_visc_PML_PSV` / `surface_elastic_PML_PSV`, byte-identical to before |
| 1 | exact surface; requires `PHYSICS`=1, `MODE` 0 or 1, `FREE_SURF`=1, L=1, FD4 or FD8 (FD8 since PSV-P-4, see `docs/psv_p4_fd8.md`), `INVMAT1`=1, `BOUNDARY`=0, CPML (`FW`>0), otherwise rejected at start |

Records 138-169 belong to other packages; a deck that sets record 170 needs
placeholder lines up to 169 (the parameter reader skips unknown lines).
Every run with `FREE_SURF`=1 on the P/SV path writes one stdout line naming
the surface in use.  Synthetic data for an inversion with a free surface
must be generated with record 170 = 1, otherwise data and inversion use
different surface operators.  The viscoelastic historical routine has the
TS/FL normalisation limit described below.  CUDA has no historical surface:
CUDA forward modelling with `FREE_SURF`=1 requires record 170 = 1.  Changing
the default to the exact surface (option B) is possible later and needs its
own owner decision.

## Geometry and closure (M9d3 extended by a3)

The surface carries the sxx/syy/vx row j=1 of the top ranks; the normal
traction node is at y=DH/2 of the one-based grid.  Ghost rows j=0,-1 are
algebraic, regenerated before every use, never checkpoint state:

```
stress, after the source:   syy[1] = 0,  syy[1-m] = -syy[1+m],  sxy[1-m] = -sxy[m]   (m=1,2)
velocity, before stress:    vx[0]  = vx[2] + 2 DH W,   W = sum_r w_r Qyx[1+r],  w = (35,-35,21,-5)/16
                            vy[0]  = vy[1] - DH ey,    vy[-1] = vy[2] - 3 DH ey
```

Qxx (row 1) and Qyx (rows 1..4) are the x-CPML corrected operands that the
subsequent stress update computes; they are evaluated with identical float
arithmetic without advancing the CPML memories, so every memory advances
once per step.

a3 elimination of the vertical strain rate from syy_new[1] = 0 with the
GSLS memory (L=1; f, g, d, e are the prepared coefficients, b = bjm, c =
cjm, h = DT/2):

```
F' = f - h b d,   G' = g - h b e,   ey = -ex + (2 F' ex - h (1 + b c) q_old) / G'
```

The FD4 vertical derivative of vy at j=1 then equals (hc_1 + 3 hc_2) ey.
This is exactly ey only for Taylor coefficients (9/8 - 3/24 = 1); with
Holberg coefficients (`MAX_RELATIVE_ERROR`=1) hc_1 + 3 hc_2 = 0.99896.  FD4
does not divide by this sum (FD8 does, see `docs/psv_p4_fd8.md`).  The
surface row is advanced by the unchanged volume formulas; sxx, p and q keep
running (q is not reset).  Without attenuation the closure is the M9
plane-stress closure; for Qp = Qs and q = 0 it equals Koehn's relaxation
treatment.  G' > 0 always.

Rejected: a source in the surface row j=1 (any source type); top ranks with
fewer than four owned rows; on one vertical rank, bottom CPML within the
four surface rows (`FW` >= `NY`-3); everything the exact path rejected
before.  Topography is not supported.  Receivers in row j=1 (vx on the
surface, vy half a cell below) are supported.

Grid rule (warning only): fewer than 15 points per Rayleigh wavelength
(0.87 Vs_min) at the highest frequency in use (stage `FC` with `TIME_FILT`,
else 2/TS) writes a warning to the log; 20 are recommended.

## Timestep order

Forward step t: velocity update (top y-CPML off), velocity exchange,
velocity ghosts, stress/GSLS update (top y-CPML off), source, syy
projection and stress mirrors, stress exchange, receiver sampling.

Reverse step t (FP64): receiver injection; stress-mirror transpose (before
the stress-exchange transpose, which clears top ghost rows); stress-exchange
transpose; projection transpose (syy[1] cotangent consumed); ghost
transpose (from the y operands of rows 1-2, where no y-CPML is active:
mirror adds into vx[2], vy[1], vy[2]; Qyx rows 1-4 and Qxx row 1 cotangents;
q_old cotangent -h(1+bc)/G'; native f, g, d, e cotangents with
N = G'(ex+ey) from the recorded operands); stress/GSLS transpose with those
extra x-operand cotangents ahead of the x-CPML transpose; ghost-row scatter
discarded; velocity-exchange and velocity transposes.  The top y-CPML is
off in every transpose.  The native-to-physical (Vp, Vs, rho, Qp, Qs) map is
unchanged.

## Checkpoint, MPI, CUDA

No new persistent state: syy[1]=0, q[1] is part of the existing P/Q fields,
ghosts are regenerated.  MPI: surface work on `POS[2]`=0 ranks only,
column-local after the x exchange.  CUDA: kernels `surface_ghosts_fd4`,
`surface_stress_fd4` and the transposes `adjoint_surface_mirrors`,
`adjoint_surface_ghosts`, `adjoint_surface_post` mirror the CPU arithmetic;
with the default no-FMA build CPU and CUDA are byte-identical.

## Evidence (task packet, items 0-7)

0. Stage-0 FP64 reference `tests/utilities/psv_p3_free_surface_reference.py`
   with gates `tests/test_psv_p3_free_surface_reference.py` (frozen first).
1. Program dot test (`DENISE_PSV_EXACT_DOT_TEST=1`, FP32 tangent through the
   production kernels vs. the segmented reverse): `test_psv_p3_free_surface_dot.py`.
2. Gradient vs. central differences, all five classes, rows 1-4 and interior,
   Qp != Qs, 1x1 and 2x2 (byte-identical): `test_psv_p3_free_surface_gradient.py`.
3. Regression against the base binary: `test_psv_p3_free_surface_regression.py`
   (optional prerequisite `DENISE_P3_BASE_BINARY`) and the P-2c identity tests.
4. CPU vs. CUDA: `test_psv_p3_free_surface_cuda.py`.
5. Undamped limit vs. the M9 forward operator: `test_psv_p3_free_surface_m9_limit.py`.
6. Physical reference PSV-P3-REF-RAYLEIGH: `test_psv_p3_rayleigh_reference.py`.
7. Ladder case PSV-FS-LAND-01 (owner-approved run; claim P-3-A only).

## Known limits

* Material validity: the program checks vp > 0, vs > 0 and vp/vs > 2/sqrt(3)
  (positive compressional modulus) for start models and trial steps
  (`OPT_BOUNDS`).  It does not check that the Qp/Qs combination is a
  passive isotropic GSLS material (bulk relaxation strength
  M tau_p - 4/3 mu tau_s >= 0).  Statements about the surface closure are
  limited to that passive range; the stability scan of the review covered
  it.
* The historical viscoelastic surface (`surface_visc_PML_PSV`) normalises
  its moduli with the source frequency (ws = 2 pi / TS) while the volume
  kernel uses FL.  With source frequency != FL this inconsistency does not
  vanish under grid refinement (about -0.16 % Rayleigh speed at Q=20 and
  fc = 2 FL).  It is a known limit of the historical path, left unchanged.
* Surface closure accuracy: the Rayleigh speed error is about +0.23 % at 20
  and +0.06 % at 40 points per Rayleigh wavelength (Vp/Vs = sqrt 3).
* CUDA under WSL: of eight GPU ladder runs with the unchanged CUDA code
  (worker runs 1-3 and one diagnostic run, four runs of the independent
  review) two aborted with `cudaErrorUnknown` at the adjoint
  segment synchronisation (`psv_fd4_l1.cu`, later messages are follow-up
  errors); the cause is not established.  Runs that complete are
  byte-identical to the CPU.  A `compute-sanitizer --tool memcheck` run of
  the same ladder inversion on native Linux (merge state 243c4cd, RTX 5070
  Ti, no-FMA build, 2 stages x 10 iterations, all 20 accepted) reported
  0 errors, and its final model is byte-identical to the CPU run.  No
  invalid device memory access was found; the WSL aborts remain
  unexplained.
* The ladder-case data generation (`MODE`=0, unfiltered, highest frequency
  2/TS = 10 Hz) was just below the grid rule (14.9 points per Rayleigh
  wavelength); the inversion used at most 8 Hz (18.6 points).
* The program dot test sees errors in the corner of free surface and side
  CPML only weakly (little energy reaches it); the code there is checked
  against the stage-0 reference and the review.
* Source-signal estimation, data selection (offset/time windows, trace
  weighting), FD8, fluid layers and topography are not part of P-3 step 1.
