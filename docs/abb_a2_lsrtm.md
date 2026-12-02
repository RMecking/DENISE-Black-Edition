# A-2 elastic P/SV LSRTM on the M9 Born operator

A-2 adds least-squares reverse-time migration (LSRTM) to the M9 elastic P/SV
migration (`PHYSICS=1`, `MODE=2`) and an optional reflection-data residual
for both RTM and LSRTM. The Owner fixed every scientific choice on
01.12.2026 before implementation (CGLS, `d - F(m0)`, receiver taper 60 m with
floor 0 for B4, common A-1 map as default preconditioner, separate lambda/mu
maps optional, records 154-159, CPU serial/MPI and CUDA with full storage).

## Problem

```text
min_y 1/2 || J M y - d_refl ||^2,      delta m = M y
M_lambda = T (W_lambda + eps_lambda)^(-1/2),  M_mu = T (W_mu + eps_mu)^(-1/2)
M_mu = 0 where the background mu is 0 (fluid)
d_refl = d - F(m0)  (RTM_DATA_RESIDUAL = 1)   or   d  (= 0)
```

J is the unchanged M9 Born operator over all shots, F(m0) the background
receiver data that `prepare` already computes. No damping term: the fixed
iteration count regularises. W is either the A-1 map
`W = sum_s sum_t (VXX^2 + VYX^2 + VXY^2 + VYY^2)` for both classes
(`LSRTM_PRECOND = 1`) or separate maps (`= 2`)

```text
W_lambda = sum_s sum_t 2 (VXX + VYY)^2
W_mu     = sum_s sum_t (4 VXX^2 + 4 VYY^2) + (VXY + VYX)^2
```

the squared derivatives of the stresses with respect to lambda and mu (shear
term cell-centred, an approximation of the harmonic-corner shear stress).
`eps = kappa * median(W)` per map, kappa from record 159 (FP32). Without a
preconditioner (`= 0`) M = T. The receiver taper

```text
T_k = f + (1 - f) sin^2(pi r / (2 R))   for r < R,  1 otherwise
T   = min_k T_k,   r = DH * cell distance to receiver k
```

is built once from the common receiver geometry. With f = 0 the receiver
cells are locked (delta m = 0 there).

## Top mute (records 160-163)

Fixed by the Owner on 01.12.2026 after measuring on B4 that `d - F(m0)`
removes the direct wave only in the first second. Per local trace r of shot s
the first arrival is picked once on the background data F(m0) of `prepare`:

```text
t_k  = (k + 1) DT,   e_k = |F_vx(t_k)| + |F_vy(t_k)|
t1_r = first t_k with e_k >= a * max_k e_k
W(t) = 0                                   t < t1 + Delta
W(t) = sin^2(pi (t - t1 - Delta) / (2 L))   t1 + Delta <= t < t1 + Delta + L
W(t) = 1                                   otherwise          (same W for vx, vy)
```

With the mute the problem is `min_y 1/2 || W (J M y - d_refl) ||^2`: CGLS
works with `W J M` and its exact transpose `M J^T W` (W is diagonal and
non-negative), the first pass is `J^T (W^2 d_refl)` (also for plain RTM),
and the true residual is `1/2 ||W (d_refl - J delta m)||^2`. W comes from
F(m0) and does not depend on the image, so the problem stays linear. Owner
values for B4: a = 1 %, Delta = 0.20 s, L = 0.10 s. Picks are stored per
shot and trace (small); the weights are recomputed when applied. DT enters
as the program's FP32 value.

## Algorithm

CGLS (Hestenes-Stiefel form) with a fixed number of iterations:

```text
r = d_refl, s = M J^T r, p = s, gamma = ||s||^2
for k = 1..N:
    q = J M p;  alpha = gamma / ||q||^2
    y += alpha p;  r -= alpha q
    s = M J^T r;  beta = ||s||^2 / gamma;  p = s + beta p
```

The first pass `J^T d_refl` is the raw image; with switches 154 = 155 = 0 it
is byte-identical to the M9c/M9d2 migration image, and the first iterate is
proportional to it (with the common map: to the A-1 compensated image).
Inner products are FP64; residuals are stored as FP32 per shot (J and J^T
take FP32 data). The loss of adjointness is monitored at no extra cost:
`<J M p, r>` and `<p, M J^T r>` are both available in each iteration and their
relative difference is reported. If the recursive residual increases, the
loop stops and the run fails without publishing. After the loop one extra J
pass gives the true residual `1/2 ||d_refl - J delta m||^2`.

Every iteration visits all shots twice (J, then J^T), preparing each shot's
background anew; the backgrounds of all shots are not kept. Memory: the
input data plus two FP32 residual fields of the same size.

## Interface and backends

`include/denise_elastic_psv_lsrtm.h` declares one generic driver over a
backend table (`open/prepare`, `apply_j`, `apply_jt`, illumination walk,
global sums and median). Serial CPU (`denise_elastic_psv_lsrtm`), collective
MPI (`denise_elastic_psv_lsrtm_mpi`, owned tiles, `MPI_Allreduce` for every
inner product, the median on the gathered global map) and CUDA
(`denise_cuda_m9_lsrtm`, full-storage migration contexts because CUDA J
exists only with full storage) supply the backends. The operator is reached
only through its existing interface plus the A-1 background visitor; a later
viscoelastic Born path or RFWI (A-3) can provide the same table. CUDA adds a
second illumination kernel for the class maps with explicitly rounded FP64
operations in the CPU expression order.

## Records (positional, 0 = off)

| Record | Name | Meaning |
|---|---|---|
| 154 | `LSRTM_ITER` | 0 off, N = 1..1000 CGLS iterations |
| 155 | `RTM_DATA_RESIDUAL` | 0 data as read, 1 `d - F(m0)` (RTM and LSRTM) |
| 156 | `LSRTM_PRECOND` | 0 none, 1 common map, 2 lambda/mu maps; needs 154 > 0 |
| 157 | `LSRTM_RECTAPER_RADIUS` | R in metres, 0 off, else >= DH; needs 154 > 0 |
| 158 | `LSRTM_RECTAPER_FLOOR` | f in [0, 1); 0 unless 157 > 0 |
| 159 | `LSRTM_PRECOND_EPS` | kappa > 0 with 156 != 0, else 0 |
| 160 | `RTM_TOPMUTE` | 0 off, 1 top mute (RTM and LSRTM) |
| 161 | `RTM_TOPMUTE_THRESHOLD` | a in (0, 1) with 160 = 1, else 0 |
| 162 | `RTM_TOPMUTE_SHIFT` | Delta >= 0 s with 160 = 1, else 0 |
| 163 | `RTM_TOPMUTE_TAPER` | L >= 0 s with 160 = 1, else 0 |

Records 160-169 belong to the imaging strand; 164-169 are free. Decks keep
placeholder lines for 138-149 until the SH package is merged.

Nonzero values outside `PHYSICS=1, MODE=2` are rejected in
`check_mode_phys()`; invalid combinations fail before inputs are read. With
all ten records 0 or absent the program takes the unchanged A-1 path.

## Outputs

With 154 = N > 0, besides the raw pair and the A-1 products (built from
`J^T d_refl`): `lsrtm_lambda.bin`, `lsrtm_mu.bin` (final image),
`lsrtm_lambda.iter_k.bin`, `lsrtm_mu.iter_k.bin` (k = 1..N), all FP64 row-major
`[y][x]`, and `lsrtm_misfit.txt` with the program revision, the records, W min/median/max and eps,
`1/2 ||r_k||^2` and the adjointness per iteration and the true residual. All
files are written as temporaries and published together after every write
succeeded; failures remove them.

The program revision is `unknown` unless the build sets it with
`make DENISE_REVISION=<commit>` (`src/denise_revision.c`). The build never
queries git, so the same source gives the same binary on every build path and
a documentation-only commit does not change it. Evidence runs set the value
and record the binary hash next to the results.

## Verification

`tests/physics/test_abb_a2_lsrtm.py`: taper against its definition; raw image
byte-identical to the migration for every preconditioner; `J^T(d - F)`
byte-identical to the operator API; first iterate proportional to the raw and
to the A-1 compensated image; class maps byte-identical to the definition on
`copy_strain`; dot product of `J M` against `M J^T` with taper and residual
(frozen J^T bound 6e-5) and the driver's own adjointness monitor, also with
the top mute against W from its definition; the mute raw image against
`J^T(W^2 (d - F))`; iterates, residuals and true residual against a NumPy
CGLS written from the definition (mute, taper, d - F; 1e-6); an
inverse-crime solver test (monotone residual, >= 99 % reduction, model error
decreasing); taper and fluid lock cells; MODE=2 byte-identical to the
library, invalid records, rejection outside MODE=2, MPI against serial and
CUDA against CPU. Reference cases R-2 and B4 are fixed by the Owner and
reported separately.
