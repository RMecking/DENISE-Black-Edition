# P6-C1-VORWAERTS-01: elastic P/SV forward modelling over smooth topography on a curvilinear grid

Status: stage 3, candidate. Base `6dceea8b3e4f97092402690699e2f18e6c0f8c2b`.
Sections 1-7 were written before the first line of program code and before any
program output; later additions are marked as such.
Owner decisions of 2026-12-21/22: new operator family for this package only,
double precision, scope as below, source convention of the program kept,
limits of section 7, truncated sides with a sponge, fixed calibration.

## 1. Scope

With `PSV_TOPO_C1 = 1` a forward run (MODE 0) of the isotropic elastic P/SV
problem uses a terrain-following grid with a traction-free surface along a
smooth height profile. Serial per shot, CPU, double precision. With
`PSV_TOPO_C1 = 0` (default) every output is bitwise that of the base.

Not in this package: any gradient, FWI or RTM on this operator, Q, CPML, FD8,
domain decomposition, CUDA, water, surface sources or receivers,
slope-parallel components, steps or vertical walls, field data. J/JT and
gradient checks do not apply because no gradient is offered; they become
mandatory in the program as soon as one is. The package does not close P-6.

## 2. Records

| Record | Name | Meaning | Default |
| ---: | --- | --- | --- |
| 202 | `PSV_TOPO_C1` | 0 off; 1 forward run on the curvilinear grid | 0 |
| 203 | `PSV_TOPO_FILE` | height profile, section 3 | – |
| 204 | `PSV_TOPO_STRIP` | strip depth `eta_d` in m; 0: max(24 m, 4 x largest depth of the surface below its highest point) | 0 |
| 205 | `PSV_TOPO_SPONGE_W` | sponge width in m (left, right, bottom), > 0 | 0 |
| 206 | `PSV_TOPO_SPONGE_RATE` | largest damping rate in 1/s, at the outermost nodes, > 0 | 0 |

The deck reader is positional; a deck that sets record 202 needs lines up to
201.

Requirements with `PSV_TOPO_C1 = 1`, each violation aborts with a message:
PHYSICS 1, MODE 0, L 0, FDORDER 4 with MAXRELERROR 0, NPROCX = NPROCY = 1,
INVMAT1 1, READMOD 1, FW 0, BOUNDARY 0, FREE_SURF 0, FREE_SURF_EXACT 0,
FLUID_CONTACT 0, SH_TOPO_FS 0, SNAP 0, SEISMO 1, N_STREAMER 0, CPU backend,
explosive sources (type 1).

## 3. Coordinates and height profile

- Node `(i, j)` lies at `x = i DH`, `y = j DH`, `y` downwards, as everywhere
  in the program. The highest point of the surface lies in model row 1.
- `PSV_TOPO_FILE`: ASCII, two columns `x [m]`, `h [m]`, `h` positive upwards,
  `#` starts a comment line, `x` strictly increasing, at least 3 points,
  covering `DH .. NX DH` and beyond the last half node or ending there.
  Natural cubic spline; no smoothing; no extrapolation beyond the profile
  except the last half cell.
- Depth of the surface below row 1: `s(x) = h_max - h(x) >= 0`, `h_max` the
  maximum of the spline over the profile points, nodes and half nodes. Its
  position is `y = DH + s(x)`.
- Sources and receivers are given in the usual files as positions `(x, y)` in
  this system. They are **not** rounded to nodes: receivers are interpolated
  bilinearly in grid coordinates from the staggered vx and vy nodes to the
  given point, sources are distributed with the bilinear weights over the
  four surrounding stress nodes. SU headers keep the rounded node positions;
  the exact ones are in the report file.

Aborts: minimum Jacobian below 0.25; normal depth of a source or receiver
below 1 DH; source or receiver inside the sponge; `|s'| > 1e-3` in the
sponge or less than one S wavelength (largest Vs over the lowest source
frequency) before it; strip reaching into the bottom sponge; two receivers on
the same node (dropped by the common receiver reader). Warning: radius of
curvature below 6 DH.

## 4. Grid and operator

- `x = xi`, `y - DH = eta + s(xi) w(eta)`, `w = (1 - q)^2 (1 + 2q)`,
  `q = eta/eta_d < 1`, else 0. `J = 1 + s w'`, `g = -s' w`. Below the strip
  the grid is Cartesian and coincides with the model grid.
- Rows: `sxx, syy, vx` at `eta_j = j DH`, `j = 0..N`, `N = NY - 1`; `vy, sxy`
  at `0, DH/2, 3DH/2, .., N DH`. Columns: `sxx, syy, vy` at nodes, `vx, sxy`
  half a cell to the right.
- In `x`: Taylor FD4 (9/8, -1/24) and cubic interpolation (-1/16, 9/16),
  truncated at the sides (fields outside are 0).
- In `eta`: diagonal-norm SBP pair with these interior stencils, boundary
  blocks 4 x 6; coefficients in `src/PSV/psv_topo_c1_sbp.c`. `Dm = D - H^-1 B^T`,
  `Dhm = Dh - Hh^-1 B` contain the weak traction-free condition at the surface
  and at the lower edge.
- Momentum: `rho J vx' = Dx(J sxx) + Dm(sxy + Px(g Ph sxx))`,
  `rho J vy' = Dx(J sxy) + Dhm(syy + Px(g P sxy))`.
- Strain, the weighted adjoint of the momentum operator:
  `exx = Dx vx + P(g Px Dh vx)/J`, `eyy = D vy/J`,
  `gxy = Dx vy + (Dh vx + Ph(g Px D vy))/J`.
- Order of a step: velocity, stress, source, sponge, recording. Sample `n`
  belongs to `t = n DT`.

**Material (R).** Vp, Vs and rho at the nodes of the curvilinear grid by linear
interpolation in the model column at the physical depth. If the upper of the
two model rows lies above the surface, only the lower one is used; values
above the surface are never used. Then the averages of the program: rho
arithmetic, mu harmonic over the four neighbours (two at the surface row).

**Source.** Convention of `psource.c`: `(s[n+1] - s[n-1])/DT` is added to sxx
and syy per step, here divided by `J` and the SBP weight of the node, so the
moment does not depend on the position. On a node of a Cartesian interior
this is exactly the existing injection. Ricker signals (QUELLART 1) are
formed in double precision. The program output equals the response to the
moment `M = -2 DH^2 s(t)/DT` (positive tension).

**Sponge.** After each step every field is multiplied by
`exp(-RATE DT (qx^2 + qy^2))`, `q` the distance into the sponge over its
width, evaluated at the physical position of the field node.

**Time step.** `DT <= min(0.45 DH/Vp_max, 1.8/Omega)`,
`Omega = sqrt(|A|_1 |A|_inf)` of the energy-scaled operator with the actual
material, from exact row and column sums. A larger DT aborts and names the
limit.

## 5. Report file

`<SEIS_FILE_VX>.topo_c1.shot<k>`: grid, strip, h_max, largest slope,
smallest radius of curvature, J_min, Omega, admissible DT, sponge; requested
and used positions with normal depth of sources and receivers; the computed
surface; the discrete energy during the run.

## 6. Reference case K4: Gaussian valley against SPECFEM2D

- Half-space Vp 520, Vs 300 m/s, rho 1800 kg/m3, elastic. Valley
  `s = 6 m exp(-x^2/(2 (6 m)^2))`, strip 24 m; flat control with the same
  source and receiver feet.
- Explosive source, Ricker 20 Hz, foot 30 m left of the valley, normal depth
  1 m. Receivers at normal depths 0.5 and 3.5 m, 14 feet from -24 to +30 m,
  vx and vy.
- Grid: 30 points per Rayleigh wavelength at 50 Hz. Sponge as in variant R2 of
  stage 2: width 2 Rayleigh wavelengths at 20 Hz, rate 0.09/(DT of the
  prototype at 30 ppw), beginning so far out that no reflection arrives
  before 0.45 s.
- Oracle: SPECFEM2D v8.1.0, NGLL 5, x -165..135 m, depth 130 m, elements of
  0.5 m; its uncertainty from elements of 1 m on the same domain.
- Fixed calibration, no fit: `A = -DT/(2 DH^2)`, `tau` = difference of the
  oracle time steps (66.38 us). A free fit is only reported; it must agree
  within 0.5 % in `A` and 1/10 oracle step in `tau`, otherwise stop.

| Measure | Window | Limit |
| --- | --- | --- |
| travel time | Rayleigh packet | 2 % of the period |
| peak amplitude, absolute | Rayleigh packet | 5 % |
| relative L2 error | Rayleigh packet | 10 % |
| slope of the delay | flat side, feet <= -12 m | 0.5 % |
| scattered field (valley minus flat) | P onset to 0.45 s, cosine flanks, traces with at least 5 % | 15 % |

A measure whose oracle uncertainty exceeds 1/5 of its limit is reported
without a verdict.

## 7. Checks, fixed before program outputs

| No. | Check | Limit |
| --- | --- | --- |
| K1 | switch off against the base, whole existing selection | bitwise |
| K2 | flat surface against the existing FD4 kernel, points without boundary influence | relative 1e-6 for one step, 1e-5 for several steps before boundary contact |
| K3 | program against the Python prototype on the Gaussian valley, same grid, DT, source, sponge | relative L2 per trace 1e-9 |
| K4 | section 6 | section 6 |
| K5 | flat control; mirrored hill `s -> -s` | flat as K4; hill is a stress test, passed if every measure stays below twice the K4 limit |
| K6 | DT above the rule; DT at the rule after the end of the source, with sponge, 20 transit times | abort; energy does not increase (relative 1e-10) |
| K7 | inadmissible input and combinations | abort with message |
| K8 | two layers (Vs 300/500 m/s, horizontal interface at 8 m depth, inside the strip) below the valley against SPECFEM2D | as K4, L2 10 % |

The program writes seismograms in float32, which cannot resolve the limit of
K3 (one unit in the last place in one sample already exceeds it). K3 therefore
compares the unrounded samples of the shot driver, read out by the test
harness, with the unchanged limit; the program output must agree with
them to one unit in the last place. This comparison was set after a first run in float32 had shown
single last-place differences.

Details of K5 and K8, fixed before any of their outputs: the hill uses the
same feet and the flat oracle of K4. In K8 the lower layer has Vp 866.667,
Vs 500 m/s, rho 2000 kg/m3; the interface lies 8 m below the flat surface
level (between two model rows); valley and flat control are both layered.
Hill and layers run at the admissible DT of the rule; grid spacing, domain,
sponge, receivers, windows and measures are those of K4. Oracle meshes follow
the interface; "1 m" and "0.5 m" refer to the lower layer, the upper one has 4
and 8 elements over its height.

No statement on heterogeneous models before K8. Limits are not changed after
outputs.

## 8. Results (2026-12-22, one laptop CPU core per run)

| No. | Result |
| --- | --- |
| K1 | existing selection without failure; all physics suites that run the program, base against candidate: 40383 output files, differences only in run times, paths, hashes, order of MPI messages and compiled test helpers |
| K2 | one step at most 1.3e-7; run at most 2.2e-6 |
| K3 | at most about 3e-11 (homogeneous and layered model) |
| K6 | DT above the rule aborts; energy decreases throughout 20 transit times; without sponge drift 1.3e-15 over 20000 steps at the rule |
| K7 | 34 cases abort with a message |

Worst values against SPECFEM2D with the fixed calibration; in brackets the
oracle uncertainty (1 m against 0.5 m elements):

| Measure | K4 valley | K5 hill | K8 layered valley |
| --- | --- | --- | --- |
| travel time, % of the period | 0.054 (0.008) | 0.038 (0.008) | 0.20 (0.005) |
| amplitude, % | 0.37 (0.011) | 0.42 (0.039) | 1.66 (0.16) |
| relative L2, % | 0.49 (0.073) | 0.44 (0.095) | 2.65 (0.13) |
| slope of the delay, % | 0.035 (0.002) | 0.038 (0.002) | 0.054 (0.001) |
| scattered field, % | 1.43 (1.16) | 4.11 (1.31) | 5.01 (0.60) |

All limits of section 6 and 7 are met. A free fit of amplitude and time
agrees with the fixed calibration within 0.11 % and 0.03 us. Two receivers of
the K2 run were moved off the symmetry axes of the source after a first run:
there the trace is so small that the float32 rounding of the existing kernel
dominates (up to 2.5e-5). The scripts and data of K4, K5 and K8 are not part
of the repository.
