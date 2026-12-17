# SH-TOPO-FS-01: traction-free surface along a staircase topography in the exact visco-SH path

Status: candidate (stage 3a CPU, stage 3b CUDA), limited claim (section 5,
check 6; section 6, item 3). Owner decisions of 2026-12-16: variant A
(staircase image method from a 0/1 soil mask), physical reference and limits as
proposed in stage 1, ladder case B2-T, CUDA as sub-stage 3b. Base
`fc27aa68cafb7c0cbed051ce68e584f619b0913a`. This contract was written before
the first line of code and before any candidate output.

## 1. Scope

With `SH_TOPO_FS = 1` the exact viscoelastic SH path (PHYSICS 5, L >= 1) imposes
`n_x sxz + n_y syz = 0` on a staircase surface given by a soil mask, in the
forward run (MODE 0), in every forward run of the exact FWI (gradient forward,
K-5 replay, source estimation, line-search trials) and, as its exact
transpose, in the K-7 reverse step. With `SH_TOPO_FS = 0` (default) every
output is bitwise that of the base. The air layer path stays as it is.

## 2. Records

| Record | Name | Meaning | Default |
| ---: | --- | --- | --- |
| 200 | `SH_TOPO_FS` | 0 off; 1 staircase free surface from the soil mask | 0 |
| 201 | `SH_TOPO_FS_FILE` | path of the soil mask (float32, 1 = soil, 0 = air) | – |

The deck reader is positional; a deck that sets record 200 needs lines up to
199.

Requirements with `SH_TOPO_FS = 1` (checked before the first time step, abort
with the violated condition): PHYSICS 5, L >= 1, MODE 0 or 1, FREE_SURF 0,
FDORDER 4 or 8, BOUNDARY 0, FW > 0, NPROCX = NPROCY = 1 (one subdomain per
shot; K-8 shot groups are allowed). With `DENISE_SH_BACKEND=cuda` (stage 3b)
`denise_cuda` applies the same maps on the device: the forward maps after the
`FREE_SURF` positions of the step, the transposes as per-target gathers in the
fold order of the CPU, so CPU and CUDA agree bitwise.

## 3. Soil mask

Float32 in native byte order, the global grid `NX x NY`, x outer, y inner (the
layout of the model files), size checked exactly, every value exactly 0 or 1.
Grid indices are 1-based, `j` grows downwards. The mask must be a height
function: in every column `i` the soil starts at row `t(i)` and every row
below is soil. Conditions (each violation is reported with its node):

1. `FW + h + 1 <= t(i) <= NY - FW - h`, with `h = FDORDER / 2`: no soil and no
   mirror node in the top CPML, soil well above the bottom CPML.
2. In every row, every run of air nodes between two soil runs is at least
   `2h - 1` nodes wide, and every soil run that ends at a vertical face is at
   least `h` nodes wide.
3. Every mirror node and every mirror source lies in `1..NX`.
4. Every source and every receiver lies on a soil node.
5. With the update mask of SH-MASK-01 (record 78 = 1), the update mask is 0 on
   every air node.

The mask is never derived from the model; air nodes keep their model values,
which must still pass the unchanged material checks, but no longer act.

## 4. Discrete surface

Fields as in the base: `vz(i, j)` on nodes, `sxz` at `(i + 1/2, j)`, `syz` at
`(i, j + 1/2)`. A stress location between a soil and an air node is a
**surface location**: horizontal faces on `syz`, vertical faces on `sxz`.

**Stress map S** (after the stress update, where `FREE_SURF` acts):

- every surface location is set to 0;
- odd mirrors: for a horizontal face in column `i` (`syz[t-1][i]`),
  `syz[t-1-k][i] = -syz[t-1+k][i]`, `k = 1..h-1`; for a vertical face with soil
  on the left at `sxz[j][I]`, `sxz[j][I+k] = -sxz[j][I-k]`, with soil on the
  right `sxz[j][I-k] = -sxz[j][I+k]`, `k = 1..h-1`;
- every other stress location with an air node on both sides is set to 0.

**Velocity map V** (after the velocity exchange, where `FREE_SURF` acts):

- even mirror candidates of an air node `a`: from the horizontal face of its
  column, `vz(i, t-k) <- vz(i, t-1+k)`; from a vertical face with soil on the
  left `vz(I+k, j) <- vz(I+1-k, j)`, on the right `vz(I+1-k, j) <- vz(I+k, j)`;
  `k = 1..h` (as `FREE_SURF`, which also writes the h-th row);
- **corner rule:** if `a` has candidates from more than one face, the
  candidates with the smallest `k` are used, with equal weights if several
  share it (weights 1, 1/2 or 1/3). Such nodes are the inner corners of every
  step of a staircase slope; on a 45 degree staircase every mirror node is a
  tie;
- every air node without a candidate is set to 0.

Stress mirrors never conflict (the two arrays are separate and condition 2
keeps the mirrors of different vertical faces apart); only `vz` mirrors can.
All mirror sources are soil values, so V and S are single-pass linear maps.
Their transposes `V^T`, `S^T` add each mirror cotangent, times its weight and
sign, to its source and then set the mirror cotangent, the surface cotangents
and all other air cotangents to 0, at the positions of the `FREE_SURF`
transposes in the K-7 reverse step.

**Consequences.** Air cells have exactly zero material gradient. Soil cells at
the surface receive the cotangents folded back through the mirrors. For a
flat mask with `t(i) = j0` the maps are those of `FREE_SURF` shifted by
`j0 - 1` rows (V writes h rows, S h-1 rows, the same operations in the same
order), so the soil part is bitwise that of `FREE_SURF` on the model without
the air rows.

The corner rule does not keep the semi-discrete operator skew (a tie node
feeds one value to an x and a y stencil); stability is therefore checked by a
long run, not assumed.

## 5. Checks (fixed before candidate outputs)

1. Regression: `SH_TOPO_FS = 0` bitwise to the base (the CI selection,
   including the K-5, K-7 and CUDA reference tests).
2. Flat mask against `FREE_SURF` after the row shift, FD4 and FD8: MODE 0
   seismograms bitwise; MODE 1 objective bitwise and gradient on soil cells
   bitwise, on air cells exactly 0.
3. Dot product `<V x, y> = <x, V^T y>` and `<S x, y> = <x, S^T y>` on random
   fields for a mask with slopes, steps, corners, ridges and notches, FD4 and
   FD8, relative error <= 1e-6. On the program (J/JT): the directional
   derivative of the objective along a random direction over the soil
   (fourth-order central differences) equals `<g, p>` within 5e-3 relative,
   FD4 and FD8.
4. Gradient against central differences (fourth order) for Vs, rho and Qs
   cells in the first and second soil row, at horizontal and vertical steps
   and at corners, relative error <= 1e-2.
5. Stability: 45 degree and 30 degree staircases, no source after the first
   period, 200000 steps; the field energy may not grow.
6. Physical reference of stage 1, section 7 (synthetic, outside CI): line
   source in a homogeneous half-space (Vs 300 m/s, rho 1800, Qs 1e4, L 4) under
   an inclined plane (0, 15, 30, 45 degrees), DH 0.1 m, Ricker frequencies with
   10, 15, 20, 30 points per wavelength at 2.5 f_peak (120, 80, 60, 40 Hz),
   receivers parallel to the plane at 1 m and 5 m; reference: direct wave plus
   image source with the same sign, 2D Green's function, scale and shift from
   the full-space FD run. Limits for >= 15 points per wavelength and slopes up
   to 45 degrees: travel time of the reflected wave within 2 % of the period,
   amplitude within 5 %, trace misfit <= 10 %; 10 points per wavelength are
   only reported. Addition 2: grid refinement at 30 degrees (DH and DH/2),
   order reported.
   Outcome (Owner decision E2, 2026-12-16): the limits are missed at 15
   points per wavelength for slopes of 15 to 45 degrees and at 20 points per
   wavelength for 30 and 45 degrees, almost only on the 1 m line. They hold
   at 30 points per wavelength for every slope and for a flat surface
   (0 degrees) at every sampling with limits. The claim is limited to at
   least 30 points per wavelength at the surface, and to a flat surface at
   any of these samplings. The limits are unchanged; no rework is part of
   this package.

## 6. Corrections after stage 3a evidence

These notes correct statements of sections 4 and 5 that rest on base
properties found during stage 3a; item 3 also records an Owner decision. They
do not change any limit.

1. **Bottom CPML (check 2).** `PML_pro_SH` computes the bottom CPML profile
   from absolute depths (`(NYG - 1) DH`), so two grids of different height
   round its coefficients differently. The bitwise claims of check 2 hold while
   no energy reaches the bottom CPML within `TIME`; afterwards the difference
   is about one ulp (4.5e-8 relative). The flat-mask tests keep the bottom out
   of reach.
2. **Grid row 1 (section 4, consequences).** `matcopy_SH` fills the material
   halo periodically (row `NY + 1` is a copy of row 1, row 0 of row `NY`).
   The stress locations at the bottom edge, in the bottom CPML, therefore
   depend on the material of grid row 1, and the exact gradient there is not
   zero (observed below 3e-25 against 1e-3 in the soil). This is a base
   property; every other air cell has exactly zero gradient.
3. **Qs cells of check 4 (Owner decision E1, 2026-12-16).** For weak Qs cells the
   change of J from a single-cell Qs step is about 1e-6 of J, some ten float
   ulp. The central differences then scatter without converging as the step
   changes (step study 1.25 to 10). Vs and rho pass at all cells; Qs passes
   at most cells, but not at the weakest ones. As further evidence, the
   directional derivative along a random direction in one parameter, limited
   to the first two soil rows, is tested against `<g, p>` with the limit of
   check 3.
   The Owner accepted this reading: check 4 for Qs at the weakest cells is
   recorded as limited by FP32 resolution, and the per-parameter directional
   derivative over the first two soil rows is the evidence for Qs at the
   surface. The limit 1e-2 of check 4 is unchanged for every cell and
   parameter. Test G runs one case per FD order, cell and parameter (48
   cases; the exact-zero air gradient is a separate test). By Owner decision
   (way A, 2026-12-16) exactly the four combinations that are red on the
   candidate carry a strict expected-failure marker that names E1 and
   accepts only the tolerance miss (`CellToleranceExceeded`): Qs at
   `flat_row1`, `flat_row2` and `step_convex_corner` for FD4 (relative error
   5.0e-2, 2.6e-2, 1.8e-2) and Qs at `step_convex_corner` for FD8 (1.1e-2).
   If one of them passes, the strict marker reports it. All other cases,
   Vs and rho at every cell and the other Qs cells, are checked unmarked.
   The SH-TOPO-FS-01 tests carry the `integration` marker outside
   `tests/physics` and are therefore not part of the hosted CI selection;
   they run in the full local selection.
4. **Linking (no change of the maps).** The forward hooks are weak symbols
   with checked wrappers (`include/fd.h`), as the SH-CUDA-01 hooks: unit
   harnesses that link `src/SH/sh_visc.c` without `src/SH/sh_topo_fs.c` keep
   the step unchanged; the reverse-step transposes are weak on GNU compilers
   (`visco_sh_full_state_adjoint_step.c`). The program always links both
   (`src/Makefile`).
5. **Instability probe.** The base probe in `sh_visc.c` reads `vz` at the
   grid centre. With topography that node may be an air node that the
   velocity map zeroes, so the probe does not fire there. Check 5 rests on its own test.
6. **Stability test setup (check 5, Owner decision 2026-12-17).** Test I
   carries the `extended` marker and did not run before the lock of
   2026-12-16; the stage 3 report stated otherwise. Run after the merge, it
   failed its own bound `last block <= 1e-3 x first block` in three of six
   cases (s45 FD4 3.0e-3, s45 FD8, hillstep FD8); the no-growth assertion
   held in every case and no run grew. Diagnosis: at 30 Hz on the 1 m grid
   the s45 staircase, a regular sequence of 2 x 2 steps, keeps a single slow
   mode near 40.8 Hz along the slope (about 7 points per wavelength, decay
   about 0.83 per block), a staircase effect far below the claim of at least
   30 points per wavelength. The same case decays to 5.4e-9 at 10 Hz, a flat
   mask to 4.7e-9 at 30 Hz. The hillstep mask with `ny = 120` breaks rule 2
   for h = 4 (air run 5 < 7 at row 65); with `ny = 90` it holds for h = 2 and
   h = 4. The test setup was therefore changed after it had failed; the
   change was decided by the Owner from the diagnosis, not tuned to pass.
   The slopes s45 and s30 are now excited at 10 Hz (CPML frequency 10 Hz)
   and hillstep uses `ny = 90` at 30 Hz. The bound
   1e-3, the no-growth assertion and the 200000 steps are unchanged; no
   production code changes. The 40.8 Hz mode is a known limit of the
   staircase at coarse sampling.

## 7. Not included

No smooth or curved surface (staircase only), no PSV topography, no Q
inversion, no MPI decomposition of one shot, no
change to B2 or earlier criteria, no Vs = 0 in the air.
