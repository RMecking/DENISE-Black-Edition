# SH-SPATFILTER-01: Gaussian smoothing of the search direction in the exact visco-SH FWI

Status: stages 2 (implementation and local tests) and 3 (ladder B2) done;
stage 3 is formally not passed (K3 missed), so the package carries a limited
claim (section 7, end). Sections 1-5 were written
before the production code; one check was corrected afterwards: the driver
part of P4 (section 5), after a measurement showed that the first proposal
already fails without the filter. The checks P3e and P4 and the measure K3
(section 7) were fixed by the Owner on 2026-12-17 (task packet, addendum 2),
P4 in its corrected form. After the independent review of 2026-12-18 the
air nodes of `SH_TOPO_FS` are taken out of M also without a mask file, as
section 3 requires (note B1), and checks were added (section 5, end). Base
`7a10ee05ea5dbd8eef06f21a281787bf982ab9fa` (first written on `d07964ad`,
stages 2 and 3 run on `43e65e1d`; no file of the package changed between
the two bases).
Owner decisions E1-E6 of 2026-12-16 and 2026-12-17 (task packet
SH-SPATFILTER-01, proposal of stage 1). Implementation
`src/SH/visco_sh_exact_spatfilter.c`. Tests:
`tests/test_sh_spatfilter_01_unit.py` (operator and L-BFGS metric, harnesses
`tests/utilities/sh_spatfilter_01_harness.c` and
`tests/utilities/sh_spatfilter_01_lbfgs_harness.c`, independent reference
`tests/utilities/sh_spatfilter_01_reference.py`) and
`tests/test_sh_spatfilter_01.py` (driver, integration).

## 1. What changes and what does not

The workflow columns 14-16 (`SPATFILTER`, `WD_DAMP`, `WD_DAMP1`) become valid
in the exact visco-SH FWI for `SPATFILTER` 0, 3 and 4. A value 3 or 4 inserts
a symmetric positive semidefinite smoothing operator S into the initial
inverse-Hessian metric of the search direction:

    H0 = D^(1/2) S D^(1/2)

where D is the existing diagonal metric (class weight times the
SH-PRECOND-01 preconditioner and the tapers, or the tapers alone, or 1).
H0 replaces D in the steepest-descent fallback direction and in the L-BFGS
initial metric (`gamma * D` becomes `gamma * H0`, and `gamma = s.y / y.H0 y`).

Unchanged: objective, raw gradient, forward and adjoint recurrences,
checkpoint/replay, source estimation, line search and trial construction,
update mask, the L-BFGS pair rules, the class scaling of SH-OPT-SCALE-01 and
the normalisation `kappa`. The filter acts on the direction only.

With `SPATFILTER` 0 in every stage all outputs (models, objective and step
logs, diagnostics) are bitwise those of the base, on CPU and CUDA, and
`WD_DAMP`/`WD_DAMP1` are not validated. `SPATFILTER` 1 and 2 are rejected as
before. The legacy paths and their `SPATFILTER` meaning are untouched.

## 2. Configuration (per workflow stage)

- `SPATFILTER` in {0, 3, 4}; anything else stops with a message naming the
  stage and the value.
- With 3 or 4: `WD_DAMP > 0` and finite; with 4 also `WD_DAMP1 > 0` and
  finite; `FC_high` of the stage (`FC_END`) > 0 and finite; and
  `OPT_STEP_SCALING` != 0 (the filter acts on the class-scaled direction of
  SH-OPT-SCALE-01). Otherwise stop before the first iteration.
- No new records.

## 3. The operator

Notation: global cells `c = (I, J)`, 1-based, `DH` the grid spacing. The cell
set M is the update mask (value 1) of the exact path: CPML, mask file,
source taper zeros and, with `SH_TOPO_FS` 1, every air node are outside M.
With `SH_TOPO_FS` 1 the filter takes M as the update mask with every air node
of the soil mask set to 0. This holds with and without a mask file
(`SWS_TAPER_FILE` 0 leaves air cells in the update mask itself; review note
B1 of 2026-12-18).

Known limit (review note N1, unchanged from the base, not changed by this
package): with `SH_TOPO_FS` 1 and no mask file the update mask itself still
holds air cells. The class scaling of SH-OPT-SCALE-01 and kappa of the L-BFGS
step normalise over the cells of the update mask and therefore count air
cells. This sets only the size of the step, not its direction; the step in
air stays exactly 0. With a mask file that is 0 in air (as in the ladder case
B2-T) the limit does not arise.

Kernel K (row-normalised over M), for c in M and c' in M:

    K(c, c') = g_c(c' - c) / N(c),   N(c) = sum_{c'' in M} g_c(c'' - c)
    g_c(dx, dz) = exp(-dx^2 / (2 sx(c)^2)) * exp(-dz^2 / (2 sz(c)^2))
                  for |dx| <= Rx(c), |dz| <= Rz(c), else 0

with `sx = sigma_x / sqrt(2)`, `sz = sigma_z / sqrt(2)` in cells and the
truncation `Rx = ceil(3 sigma_x)`, `Rz = ceil(3 sigma_z)` (3 sigma of the
target width, E2). K(c, c') = 0 if c or c' is outside M. Then

    S = K^T K

S is symmetric positive semidefinite, (S v)(c) = 0 for c outside M, and
values outside M do not enter. Far from the edge of M and for constant width
S is a Gaussian of standard deviation sigma per axis (up to the truncation).
At the edge of M S is not a smoothing with unit gain: `S 1 = K^T 1` differs
from 1 (section 6, report R1).

Widths (frozen per stage, from the stage's start model, E4):

- `SPATFILTER` 3: `sigma_x = sigma_z = WD_DAMP * Cbar / FC_END / 4 / DH`
  (cells), with Cbar the mean of Vs over M of the stage start model (E3).
- `SPATFILTER` 4: `sigma_x(c) = WD_DAMP * Vs(c) / FC_END / 4 / DH`,
  `sigma_z(c) = WD_DAMP1 * Vs(c) / FC_END / 4 / DH`, each at least 1.5 cells.

Vs is the primary parameter for `INVMAT1` 1 and `sqrt(mu / rho)` for
`INVMAT1` 3. The same S acts on every class (Vs, rho, Qs).

Arithmetic: all filter sums in double on the global grid; the field is
gathered from all subdomains of the shot group, filtered identically on every
rank and the own part is taken back. The result does not depend on
`NPROCX x NPROCY`. For `SPATFILTER` 3 the implementation may use the
separable form `K v = (G * (m v)) / N` with the 1D Gaussians; for 4 the
per-row kernel. Only results count, not the method.

Log per stage (rank 0): SPATFILTER, sigma in cells and metres, Cbar; for 4
the smallest and largest sigma_x and sigma_z.

## 4. Where H0 enters

- **Fallback** (`OPT_PRECOND` 0 or > 0, with or without tapers): the
  preconditioned gradient `P g` becomes `P^(1/2) S (P^(1/2) g)` per class,
  then the unchanged SH-OPT-SCALE-01 scaled step (P = 1 without
  preconditioner and tapers).
- **L-BFGS**: with D = w_c P per class, the products `D q` (initial metric)
  and `y.D y` (gamma) become `D^(1/2) S D^(1/2) q` and `y.(D^(1/2) S D^(1/2) y)`
  over the entry set E.
- **Descent test (E5)**: with `SPATFILTER` != 0 the test
  `g.d > 1e-8 sqrt(g.D g * d.D^-1 d)` is replaced by the Euclidean
  `g.d > 1e-8 sqrt(g.g * d.d)`, and the reported `descent` is
  `g.d / sqrt(g.g * d.d)`. With `SPATFILTER` 0 the test is unchanged.

## 5. Checks (fixed before the production code; P4 corrected, see below)

| No. | Check | Limit |
|---|---|---|
| P1 | `SPATFILTER` 0 against the base binary, CPU (and CUDA, one case): models, objective and step logs, diagnostics | bitwise |
| P2 | raw gradient of iteration 1, filter 3 against 0 (diagnostic `grad_*`) | bitwise |
| P3a | symmetry `<u, S v>` = `<S u, v>` (random u, v) | relative <= 1e-5 |
| P3b | `<u, S u>` | >= 0 |
| P3c | outside M: `(S v)(c)` exactly 0; changing v outside M changes nothing | exact |
| P3d | second-moment width of the impulse response far from the edge, mode 3 | sigma +- 2 % |
| P3e | S v against the independent double reference (dense K) | max abs difference <= 1e-5 x max abs reference |
| P4 | filter output on 1 x 1 against 2 x 2 processes, same input; driver after one iteration | filter bitwise; driver models <= 4 ulp, step spread (max abs difference / max abs step) not larger than with `SPATFILTER` 0 |
| P5 | steps CPU against CUDA, one small case | tolerance of SH-CUDA-01 |
| P6 | E5: an L-BFGS direction that passes the Euclidean test is used; one that fails falls back | as contract section 4 |

P3 runs for `SPATFILTER` 3 and 4 on masks with topography (steps, a notch
and an interior hole) and with 1 x 1 and 2 x 2 processes. The tolerance of
P3e is relative to the largest reference value of the field, not per cell,
because the impulse response tends to 0 at its tails (refinement of the
packet's "cell values relative <= 1e-5", proposed to the coordination
on 2026-12-17). P4 tests the filter on identical input; the base
gradient itself already depends on the decomposition at the ulp level.
Correction of the first proposal "driver steps <= 4 ulp" (2026-12-17,
before any ladder run, reported to the coordination): on the 32 x 32 driver
case with `SPATFILTER` 0 the raw gradient differs between 1 x 1 and 2 x 2 by
up to 6367 ulp and the step by up to 437 ulp, in cells near zero; relative
to the field maximum both are about 1e-7. A per-cell ulp limit on steps
therefore fails without the filter. The driver check compares models in ulp
and steps relative to their maximum against the same case without filter.

Checks added after the independent review of 2026-12-18 (notes B1-B3, B5
and the open point on shot groups). They add coverage; the checks above and
their limits are unchanged.

| No. | Check | Limit |
|---|---|---|
| P6 (dense S) | unit: L-BFGS with a dense symmetric PSD S, class weights 1 / 0.7 / 1.3, two cells outside E, against an independent two-loop with `H0 = D^(1/2) S D^(1/2)` | step `<= 1e-6` x max abs, gamma, kappa, descent `<= 2e-6` relative (SH-LBFGS-01 O3) |
| T1 | driver: `SH_TOPO_FS` 1 without mask file, `SPATFILTER` 3, fallback and L-BFGS step, `OPT_PRECOND` 0 and 2 | step on air nodes exactly 0, air model values unchanged, Cbar = mean Vs over the soil cells of the update mask (`<= 1e-6` relative) |
| G1 | driver: parallel shot groups (SH-K8), modes 3 and 4 in two stages, 2 groups against 1 group | bitwise |
| C1 | the abort message names the violated condition | exact text |

The J/JT, gradient and existing SH optimizer tests run unchanged. No physical
reference case: operator, boundary and material do not change (task packet
section 4).

## 6. Reports (no limit)

- **R1 edge gain**: `S 1` at the surface for a flat surface and a slope, mode
  3 with the B2 width, first and second soil row, and at an inner corner.
  Estimate before the code (1D, row-normalised K): about 0.7-0.8 in the top
  row for sigma of 3 to 24 cells, about 1.07 a few cells below.
  Measured on the B2 grid (mode 3, sigma 24.5 cells): 0.706 in the top row,
  1.05-1.11 at 20-40 cells depth, minimum about 0.5 in CPML and bottom
  corners. **Owner decision 2026-12-18: the edge behaviour stays as it is**
  (no edge normalisation of S) for the B2 run.
- **R2**: run time of one application of S on the B2 grid, modes 3 and 4.

## 7. Ladder B2 (stage 3)

As arm T of B2-T with `SPATFILTER` 3, `WD_DAMP` 0.5 in every stage; limits
K1-K4 of the task packet section 5 and addendum 2. K2 is the G3 distance of
the frozen `eval_b2t.py`.

**K3, roughness** (fixed by the Owner on 2026-12-17, before any smoothed run):

- `dm = Vs_end - Vs_start`, Vs only, in m/s.
- Cells: the set `solid` of the frozen `eval_b2t.py` (the K1 cells: inside the
  CPML, `deck.mask` excluded; 525600 cells).
- Forward differences `dx dm = (dm(I+1, J) - dm(I, J)) / DH` and
  `dz dm = (dm(I, J+1) - dm(I, J)) / DH` in (m/s)/m. A cell counts where it
  and both forward neighbours lie in `solid` (523853 cells).
- K3 = mean over these cells of `(dx dm)^2 + (dz dm)^2`, in ((m/s)/m)^2.
- Report only: the same mean without the top 1 m (10 rows) below the surface
  of each column (`soil.bin`), 512100 cells.

Value of arm T, read from the existing end model (B2-T, segment 3 iteration
16, `inv/t3_stage_1_it_16.vs`, sha256 `25139661...0482e`; start model
`model/start.vs`, sha256 `80eca6da...ba29`), computed on 2026-12-17:

| | K3 | without the top 1 m |
|---|---|---|
| arm T | 395.137 | 362.581 |
| limit of the smoothed run (at least 30 % below arm T) | <= 0.7 x 395.137 = 276.596 | report only |

For orientation only (no limit): V3D 466.96 / 430.19, arm L 662.52 / 479.32.

**Result of stage 3** (released by the Owner on 2026-12-18; run on Rechner 4
with the CUDA build of this candidate, `SPATFILTER` 3, `WD_DAMP` 0.5,
`FC_high` 20 Hz, 32 iterations in three segments 8 / 8 / 16 as arm T; end
model `inv/t3_stage_1_it_16.vs`; limits unchanged):

| Criterion | Limit | Result | |
|---|---|---|---|
| K1 solid model error change vs start | <= -23.2 % | -26.0 % | met |
| K2 G3 distance | <= 1.5 m | 0.95 m | met |
| K3 roughness | <= 276.596 | 287.242 (27.3 % below arm T) | missed |
| K4 controls 47 / 65 / 30, each | <= -90 % | -98.3 / -98.8 / -99.6 % | met |

Report only: K3 without the top 1 m 279.522; G2 -51.0 %.

**Claim.** Stage 3 is formally not passed, because K3 misses its limit
(27.3 % instead of at least 30 % below arm T). The package therefore claims
only: `SPATFILTER` 3 and 4 are implemented as in sections 1-4 and pass the
checks of section 5; on B2, `SPATFILTER` 3 reduces the roughness of the
update by 27 % against arm T while K1, K2 and K4 hold. `SPATFILTER` 4 has no
ladder result; for it only the checks of section 5 apply. Later B2 blocks
with these options (switching the smoothing off, a frequency ladder with
modes 3 and 4, and runs with weaker or no preconditioning) are exploratory.
They are not part of this claim, and they changed no limit.

## 8. Not included

`GRAD_FILTER`, `MODEL_FILTER`, `SPATFILTER` 1 and 2, regularisation in the
objective, PSV, Q inversion, multi-GPU. The legacy DENISE paths stay
unchanged.
