# A-1 elastic P/SV RTM: illumination compensation and impedance image

A-1 adds optional image conditioning to the M9 elastic P/SV migration
(`PHYSICS=1`, `MODE=2`). The raw images of M9c/M9d2/M9d3/M9e4 remain the
canonical output and are unchanged. The Owner fixed the scientific choices on
30.11.2026 before implementation (Q1a, kappa = 0.1 of the median, I1 + I2, records 150-153,
rejection outside M9 `MODE=2`, CUDA in scope, R-1 and B4 criteria).

## Operator boundary

J, J^T, the background trajectory, checkpoint/replay, MPI halo graphs and the
free-surface closure are not changed. Conditioning reads the operator only
through one additive, read-only background accessor:

```c
typedef int (*denise_elastic_psv_born_background_visitor)(
    void *user, int timestep, const float *four_strains);
int denise_elastic_psv_born_visit_background(context, visit, user);
int denise_elastic_psv_born_mpi_visit_background(context, visit, user); /* collective */
int denise_cuda_m9_illumination(context, double *w, size_t cells);      /* CUDA */
```

The visitor hands out the retained operand slot `[VXX,VYX,VXY,VYY][ny][nx]`
(owned compact tiles on MPI) for `t = 0..NT-1` in chronological order. FULL
storage reads the retained trajectory; segmented storage replays each segment
exactly once from its checkpoint, i.e. `NT` replayed forward steps per shot.
The existing `copy_strain()` would replay a whole segment for every timestep.
The walk updates the replay-step diagnostic like any other replaying
operation; the migration drivers capture their diagnostics before the walk,
so the reported values still describe J^T. A later viscoelastic Born path
needs to provide the same accessor to reuse the conditioning unchanged.

## Definitions

Source-side illumination (Q1a), summed over all shots in ascending order:

```text
W(x) = sum_s W_s(x),  W_s(x) = sum_t ((VXX^2 + VYX^2) + VXY^2) + VYY^2
```

Operands are widened to FP64 before squaring; the expression order above is
used on CPU (`src/PSV/elastic_psv_illumination_accumulate.h`) and in the CUDA
kernel (`__dmul_rn`/`__dadd_rn`, `src/CUDA/m9_elastic_illumination.cuh`).
The four operands are the velocity-gradient (strain-rate) increments that
multiply delta-lambda and delta-mu in the Born source; W is therefore a
source-side energy of exactly the field that the lambda/mu images see.

Stabilisation and compensation:

```text
eps      = kappa * median(W over all NX*NY cells)
I_illum  = I_raw / (W + eps)         for I = lambda and mu
```

`kappa` is record 151 read as FP32 (0.1 means 0.100000001490116...). For an
even cell count the median is the mean of the two central sorted values. The
Owner replaced the originally fixed mean by the median on 30.11.2026 after the
reflector case R-1: the mean is dominated by the cells next to the sources and
made eps exceed W below about 184 m there; the median does not. If more than
half of the cells are unilluminated (median 0) the run fails closed.
`P = diag(1/(W+eps))` is symmetric and positive definite for `eps > 0` and
can serve as a diagonal preconditioner for A-2; A-1 does not use it as such.

Impedance image (I1), fixed density, `Ip = rho Vp`, `Is = rho Vs`,
`lambda = (Ip^2 - 2 Is^2)/rho`, `mu = Is^2/rho`:

```text
g_Ip = 2 Vp g_lambda,   g_Is = 2 Vs (g_mu - 2 g_lambda)
Vp = sqrt((lambda+2mu)/rho), Vs = sqrt(mu/rho) from the FP32 background in FP64
```

At fixed density this is the A2.5 velocity transform divided by rho. It is a
change of parameterisation only and does **not** suppress the low-wavenumber
backscattering artefacts by itself: the impedance kernel of the literature
(no forward scattering) needs a density sensitivity that M9 does not have.
Fluid cells (`mu = 0`) give `g_Is = 0` without division.

Laplacian (I2), an image-domain approximation of the inverse-scattering
imaging condition that attenuates long wavelengths:

```text
L[a](j,i) = -((a(j,i+1)-a) + (a(j,i-1)-a) + (a(j+1,i)-a) + (a(j-1,i)-a)) / DH^2
L[a] = 0 on the outer frame (first/last row and column)
```

It weights the image by about `k^2`, amplifies high-wavenumber noise and can
spread the strong water-bottom/first-solid row; it does not recover missing
bandwidth.

## Records and reader

Records are positional, like every earlier package. `read_par.c` reads
`case 150` to `case 153`; records 138-145 belong to SH-PRECOND-TOPO-01 and are
read by that package, records 146-149 are free and fall through the `default`
branch. A file with fewer than 150
records leaves every A-1 switch at 0. Decks that use A-1 carry placeholder
lines up to 149.

| Record | Name | Values |
|---|---|---|
| 150 | `RTM_ILLUM` | 0 off, 1 Q1a |
| 151 | `RTM_ILLUM_EPS` | kappa > 0 and finite with 150 = 1; must be 0 otherwise |
| 152 | `RTM_IMAGE_IMPEDANCE` | 0 off, 1 I1 |
| 153 | `RTM_IMAGE_LAPLACE` | 0 off, 1 I2 |
| 154-159 | reserved | A-2 |

`check_mode_phys()` rejects any nonzero value outside `PHYSICS=1, MODE=2`.
The MODE=2 adapters reject invalid values before reading inputs.

## Products

Native-endian FP64, row-major `[y][x]`, prefix `MIGRATION_IMAGE_PREFIX`:

| Switches | Files in addition to `image_lambda_raw`, `image_mu_raw` |
|---|---|
| 150 | `illumination`, `image_lambda_illum`, `image_mu_illum` |
| 152 | `image_ip_<t>`, `image_is_<t>`, `<t>` = `illum` with 150, else `raw` |
| 153 | `<p>_lap` for every product `p` above except `illumination`; with neither 150 nor 152: `image_lambda_raw_lap`, `image_mu_raw_lap` |

All files of one run are written as temporaries first and renamed after all
writes succeed (raw pair first). A failed run removes the temporaries and the
final names of the raw pair and of every enabled product. Products are formed
on the writing root from the gathered global arrays, so serial, MPI and CUDA
share one implementation (`src/PSV/elastic_psv_image_conditioning.c`).

## Envelope and backends

Supported wherever the M9 `MODE=2` path is supported: CPU serial, MPI equal
tiles (`NCOLORS=1`), FULL and segmented storage, free surface, restricted
fluid (`mu = 0`), and the single-rank CUDA backend. With MPI the illumination
tile has the same per-cell operation order as the serial walk and is
bitwise equal to it; products derived from raw images inherit the accepted
`<= 1e-12` relative decomposition difference of the raw images. On CUDA the
illumination is bitwise equal to the definition applied to the CUDA operands;
CUDA against CPU differs only through the background rounding of the two
backends (gate: relative L2 `<= 1e-5` for W).

Cost per shot: FULL storage adds one pass over the retained trajectory;
segmented storage adds `NT` replayed forward steps. Memory: one FP64 field per
shot plus the global map (MPI: owned tiles; root holds the global map and,
with 152, the global background).

## Invariants and verification

With all four records 0 or absent, every output file and the raw images are
bytewise equal to the BASE binaries on CPU serial, MPI 2x1 and 2x2, free
surface and CUDA. With switches on, the raw images are bytewise equal to the
switches-off run. `tests/physics/test_abb_a1_rtm.py` checks the functions
against independent NumPy evaluations of the definitions, the visitor
against `copy_strain()` for FULL and several replay schedules, J and J^T
after a walk, the illuminated drivers, every product combination of the
executable, failure cleanup, rejections, MPI against serial, free surface and
the CUDA kernel against its own operands (FMA and no-FMA builds).
J/J^T dot products and gradient checks are unaffected because the operator
is unchanged.

The physical reference cases and the B4 criteria were fixed by the Owner
before any output. R-1 (`tests/utilities/abb_a1_reflector_case.py`, two
steps, sources inside the absorbing zone) missed its location and amplitude
criteria and stays missed. R-2 (`tests/utilities/abb_a1_r2_case.py`, two thin
layers and a point scatterer, sources and receivers below the absorbing zone)
is the replacement case. Results are reported separately and do not change
this contract.
