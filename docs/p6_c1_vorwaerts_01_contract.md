# P6-C1-VORWAERTS-01: elastic P/SV forward modelling over smooth topography on a curvilinear grid

Status: stage 3, candidate, revised after the independent review. Base `6dceea8b3e4f97092402690699e2f18e6c0f8c2b`.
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
Since P6-C1-GRADIENT-01 the exact gradient of this operator exists for
MODE 1; scope, additional requirements and checks: `p6_c1_gradient_01_contract.md`.
Since P6-C1-OBERFLAECHE-01 receivers may lie on the surface, and record 207
gives depths below it: `p6_c1_oberflaeche_01_contract.md`.

## 2. Records

| Record | Name | Meaning | Default |
| ---: | --- | --- | --- |
| 202 | `PSV_TOPO_C1` | 0 off; 1 curvilinear grid (MODE 0: forward run; MODE 1: `p6_c1_gradient_01_contract.md`) | 0 |
| 203 | `PSV_TOPO_FILE` | height profile, section 3 | – |
| 204 | `PSV_TOPO_STRIP` | strip depth `eta_d` in m; 0: max(24 m, 4 x largest depth of the surface below its highest point) | 0 |
| 205 | `PSV_TOPO_SPONGE_W` | sponge width in m (left, right, bottom), > 0 | 0 |
| 206 | `PSV_TOPO_SPONGE_RATE` | largest damping rate in 1/s, at the outermost nodes, > 0 | 0 |
| 207 | `PSV_TOPO_DEPTH` | y column of the source and receiver files: 0 position y; 1 vertical depth below the surface (`p6_c1_oberflaeche_01_contract.md`) | 0 |

The deck reader is positional; a deck that sets record 202 needs lines up to
201.

Requirements with `PSV_TOPO_C1 = 1`, each violation aborts with a message:
PHYSICS 1, MODE 0 (or 1, see section 1), L 0, FDORDER 4 with MAXRELERROR 0, NPROCX = NPROCY = 1,
INVMAT1 1, READMOD 1, FW 0, BOUNDARY 0, FREE_SURF 0, FREE_SURF_EXACT 0,
FLUID_CONTACT 0, SH_TOPO_FS 0, SNAP 0, SEISMO 1, N_STREAMER 0, CPU backend,
explosive sources (type 1); since `p6_c1_oberflaeche_02_contract.md` also forces
(types 2 to 4) on the surface.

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

Aborts: minimum Jacobian below 0.25; normal depth of a source below 1 DH; a
receiver above the surface (before P6-C1-OBERFLAECHE-01: normal depth below
1 DH); source or receiver inside the sponge; `|s'| > 1e-3` in the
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
  blocks 4 x 6; coefficients in `src/PSV/psv_topo_c1_sbp.c` (exchanged in
  section 11, sha256 of the file
  `87fd2806c93b616d200db65546029f37daf14db96bb86dcf43a27032358f2fe7`; before:
  `8886af85c998b7eed45c29e0d41e0f55ba58c6c4b88dd5c62537b81f5e39df2a`, called
  "first table" below). `Dm = D - H^-1 B^T`,
  `Dhm = Dh - Hh^-1 B` contain the weak traction-free condition at the surface
  and at the lower edge.
- Momentum: `rho J vx' = Dx(J sxx) + Dm(sxy + Px(g Ph sxx))`,
  `rho J vy' = Dx(J sxy) + Dhm(syy + Px(g P sxy))`.
- Strain, the weighted adjoint of the momentum operator:
  `exx = Dx vx + P(g Px Dh vx)/J`, `eyy = D vy/J`,
  `gxy = Dx vy + (Dh vx + Ph(g Px D vy))/J`.
- Accuracy of the table (tests, section 9): inside, D is exact to degree 4 and
  P to degree 3; in the boundary rows D and Dh are exact for parabolas, P and
  Ph only for straight lines. The local error at the surface and at the lower
  edge is therefore of order DH^2, by design. (Added after the review.)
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
  oracle time steps (66.38 us; the rule holds, not the number: sample `k` of
  an oracle run belongs to `t = k DT_oracle`, and the comparison uses the axis
  of the 1 m run, so `tau = DT(1 m) - DT(0.5 m)`; 33.21 us in K8). A free fit is only reported; it must agree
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
sponge, receivers, windows and measures are those of K4. The owner confirmed
Vp and rho of the lower layer after the review. Oracle meshes follow
the interface; "1 m" and "0.5 m" refer to the lower layer, the upper one has 4
and 8 elements over its height.

No statement on heterogeneous models before K8. Limits are not changed after
outputs.

## 8. Results (2026-12-22, one laptop CPU core per run)

All values of this section belong to the first boundary table; section 11 has
those of the present one.

| No. | Result |
| --- | --- |
| K1 | existing selection without failure; all physics suites that run the program, base against candidate: 40383 output files, differences only in run times, paths, hashes, order of MPI messages and compiled test helpers |
| K2 | one step at most 1.3e-7; run at most 2.2e-6 |
| K3 | at most about 3e-11 (homogeneous and layered model) |
| K6 | DT above the rule aborts; energy decreases throughout 20 transit times; without sponge drift 1.3e-15 over 20000 steps at the rule |
| K7 | 34 cases abort with a message; after the review 39, and the curvature warning is tested |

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
dominates (up to 2.5e-5).

In K8 the relative L2 error is 2.65 % with the valley and 0.36 % for the flat
control with the same two layers. The likely cause is that the interface lies
in the deformed strip, where the material interpolation smears it over about
one cell. This is an unverified conjecture; no run was made to test it.

## 9. Tested range (added after the review)

The program accepts more than was compared with SPECFEM2D. Inputs of the right
column run through the same code, but the accuracy there has not been measured.

| Quantity | compared with SPECFEM2D (K4, K5, K8) | accepted by the program |
| --- | --- | --- |
| relief | 6 m, Gaussian, sigma 6 m, valley and hill | any smooth profile |
| largest slope | about 31 degrees | no limit |
| smallest Jacobian | 0.625 | from 0.25 |
| radius of curvature | at least 6 DH | below 6 DH only a warning |
| resolution | 30 points per Rayleigh wavelength at 50 Hz; since section 11 also 15 points, but only the homogeneous valley K4 with its flat control | any; see the warning below |
| source signal | Ricker 20 Hz | signals of the source options |
| material | homogeneous (Vp 520, Vs 300 m/s); two layers with one horizontal interface at 8 m, Vs 300/500 m/s | any elastic model with Vp > Vs > 0 |
| normal depth | source 1 m; receivers 0.5 and 3.5 m (at least 2.7 DH); receivers on the surface: `p6_c1_oberflaeche_01_contract.md` | source from 1 DH, receivers from 0 |

K8 supports one horizontal interface with this contrast, not strongly
heterogeneous models. K3 compares the program with the equations of section 4
and shares the SBP table with it; the table itself is checked separately
against its accuracy conditions.

**Warning: spurious oscillation at the free surface** (added on 2026-12-25).
This is a finding about the first boundary table. The present table (section
11) was chosen to remove the oscillation; what was checked for it and what was
not is stated there. The first boundary block has an artificial
resonance of vy at the free surface. In uniform ground its lowest frequency is
about `0.0169 Vp / DH`. This value belongs to long horizontal wavelengths; at
shorter ones the frequency is higher, by a factor of 1.5 at 30 DH and 2.5 at
15 DH (computed for level uniform ground with Vp/Vs 1.73). If the lowest
frequency lies in, near or below the used band, a control run with a finer grid
and a look at the late part of vy are needed. The formula is a warning
threshold, not a pass criterion, and the program does not check it.

In layered ground the smallest Vp of the uppermost four cells (down to a depth
of 4 DH) is to be used. This rule comes from the operator table only, not from
program runs: in 357 vertical columns with one cover layer (ratio of the two Vp
from 1/8 to 8) the lowest frequency was at most 2 % below the value found in
this way; with a thin fast cover layer it can be well above it.

Example: Vp 520 m/s, DH 0.4 m, Ricker signal of 20 Hz, one shot, 41 receivers.
In the last quarter of the traces (0.3-0.4 s) vy rings near 23 Hz (22 Hz by the
formula) and reaches up to 2.7 % of the peak of its trace with a valley and up
to 8.7 % on level ground; with DH 0.2 m it is at most 1.6 % and 0.9 %. For this
reason the case in section 10 of `p6_c1_gradient_01_contract.md` uses a finer
grid.

K4, K5 and K8 of section 8 remain valid for their parameters, because they were
compared with SPECFEM2D. By the formula the resonance starts at about 48 Hz
there.

## 10. Oracle runs and frozen reference (added after the review)

SPECFEM2D 8.1.0, spectral elements with NGLL 5, 9-node quadrilaterals, P-SV,
elastic, Newmark scheme, CPML of 12 m at both sides and at the bottom
(K_MIN = K_MAX = 1), free surface on top, x -165..135 m, depth 130 m below
the flat level. The structured mesh follows the surface, given every 0.05 m,
and in K8 the interface. Source: moment tensor Mxx = Mzz = 1, Mxz = 0 with the
Ricker signal of `src/wavelet.c`, sampled at `n DT`, as external source file;
output is velocity, z upwards (vy = -vz). `x = 0` is the centre of the valley,
the source foot is -30 m. The comparison data stay outside the repository;
the sums identify them.

| Run | elements (x, z) | DT in s | steps | sha256 of the traces |
| --- | --- | --- | ---: | --- |
| valley, 1 m | 300 x 130 | 0.0001328 | 3766 | `50f7347edd4ede18f90f462505eeb7e2f8cce00f416864bce548bb3a18c81e20` |
| valley, 0.5 m | 600 x 260 | 6.642e-05 | 7528 | `0a3e6478114848cd2bdf49d63d0b0c8cdcf7b61dba6b58291a7427482282ac14` |
| flat, 1 m | 300 x 130 | 0.0001328 | 3766 | `3bec5814ee07b467e599cc3c87eb13221611ddfc7d63622e002b472759032b76` |
| flat, 0.5 m | 600 x 260 | 6.642e-05 | 7528 | `5a8d949862c19a4d9061b0ac6a5deb43d4bb0fd12ea4435fe7009b9ed96a675d` |
| hill, 1 m | 300 x 130 | 0.0001328 | 3766 | `ab468880620fc3ab2a884b3f9eb961dcd734042a472705f8de3680a84dc19fd5` |
| hill, 0.5 m | 600 x 260 | 6.642e-05 | 7528 | `855fbc063d75687e4259b4dfed01de5adaa1f130966a0f07172715d3dc88f262` |
| layered valley, 1 m | 300 x 122 + 4 | 6.642e-05 | 7528 | `590fa87cbc007bb11d7a51f0ec643db28f0b69ddb55e825d6c9bafae72d94e75` |
| layered valley, 0.5 m | 600 x 244 + 8 | 3.321e-05 | 15056 | `9a765997c1d3404b9638cf0b3b01725a4eafb5281c2562dfcef355456a749a62` |
| layered flat, 1 m | 300 x 122 + 4 | 6.642e-05 | 7528 | `e6545c4dbd1361fb67203951a025a83ee5b17508863d80023aebd84261b31b94` |
| layered flat, 0.5 m | 600 x 244 + 8 | 3.321e-05 | 15056 | `eebebde0f466ecf933c0fff3c0d7c9be65be12226012f9cbaeff5e350b39521b` |

Program runs (grid 1947 x 975, DH 0.18389854 m):

| Run | first table (section 8), sha256 of the traces | present table (section 11) |
| --- | --- | --- |
| valley | `1d3e2a0cb60dd0112fe3a39ab4293a11a0f05ed49bff992093d822cb8d8b98bd` | `5d91e86da079dee0e1e62d98957544718a84702f60ec1bea5b38f0f636c17a45` |
| flat | `72e3a9dda0774d0196110ca62f1bf1a7906041726c9bbe2f44715168ad8b65f4` | `f0e9ccc2066eb0e394c64e6cc9ebf7e2bbfc14861989c7f1fa4934b3824b0cde` |
| hill | `bedb9dff7263722497bfee9970c4c896cb75db3cce0990ff3514acb640171ee0` | `31c56d91f1b937b93c0d20c6f0cdc4a9b99caf5317701444910e47d03633cef1` |
| layered valley | `63ac6448b2cbe5300b32d109c12f35d1f6e0f63bc1cf99ffde9e4e687dcf77de` | `da7a21d3fcb3eb4e57815821e346dddfd900b9f11dbf2ea09206b6f50f84ba17` |
| layered flat | `35ee08e2bb632ea15fd4110ee0eac7df92dcf94cfd9ce6fcfc8384a05b034916` | `1072c21e6a0574e2776e5bef02728922a4c0976dedb466f4e7fb056716e605d0` |

The runs of section 8 used the program state of this package; a repetition with
the first committed state (tree `ea833bdb`) was bitwise equal.

**Frozen reference in the repository.**
`tests/fixtures/psv_topo_c1_specfem2d_valley.txt` holds eight traces of the
valley run with 0.5 m elements (feet -18, 0 and 12 m at normal depth 0.5 m,
foot 6 m at 3.5 m; vx and vy), every 2 ms up to 0.33 s. The test
`test_k4_frozen_specfem2d_valley` runs the program on a smaller domain and
compares without a fit. Fixed before its first program output:

- DH 0.1838 m, DT 1.28e-4 s (1.16e-4 s since section 11), 747 x 290 nodes,
  x from -68.5 m, sponge 27.6 m with the rate of K4, strip 24 m, source,
  material and profile of K4;
- program samples interpolated linearly to the reference times, multiplied by
  `A = -DT/(2 DH^2)`; `tau = 0`, because the reference already carries its own
  time `k DT_oracle`;
- travel time, peak amplitude and relative L2 error in the Rayleigh window of
  K4 with the limits of section 6 (2 %, 5 %, 10 %) for every trace.

It is a short regression and physics check, not a replacement of K4: no flat
control, hence neither slope nor scattered field.

Result with the first table: travel time at most 0.06 % of the period, amplitude
at most 3.1 %, relative L2 at most 4.2 % (vx, foot 12 m); with the present one
0.07 %, 3.1 % and 4.3 %. The same eight traces of the K4 run,
with the same measure, stay below 0.4 %: the larger error comes from the
smaller domain, not from the operator; the nearer sponge is the probable
cause, which was not tested separately. An amplitude
wrong by 6 %, a relief 10 % too flat and one table entry changed by 7e-12
each make the new tests fail.

## 11. New boundary table (P6-C1-RANDOPERATOR-01)

Owner decisions of 2026-12-24 and 2026-12-25. The 58 numbers of the boundary
block (section 4) are exchanged in order to remove the spurious oscillation
described in section 9. Nothing else in the operator changes: same stencils
inside, same size of the block, same weak surface condition, same rule for the
time step, same source and receiver convention. Runs without `PSV_TOPO_C1` are
not affected.

The choice of the table is exploratory. It was found by a search over the free
parameters of the accuracy conditions with measures of the operator (lowest
spurious frequency, admissible time step, error of plane waves and of the
Rayleigh speed) and was then compared, still outside the repository, with
SPECFEM2D and with fine grids in a few runs. Those results were known when this
section was written. The table is not adjusted to any result below.

**Checks, fixed before the program runs of this package with the new table.**
Limits of sections 6 and 7 and of the gradient contract are unchanged. "Old
table" means the table of the first version of this operator.

| No. | Check | Limit |
| --- | --- | --- |
| N1 | switch off against the base, whole existing selection, all output files of the physics suites | bitwise |
| N2 | accuracy conditions, SBP equations of both pairs, positive weights (existing test) | 1e-13 |
| N3 | eigenfrequencies of a closed column of 48 cells, Vp/Vs 1.45, 1.73, 2.5, 4, slope 0, 15, 31, 45 degrees, seven horizontal wavenumbers from 0 to 1/DH: no oscillation with more than 70 % of the kinetic energy in the uppermost and lowest six rows; the physical Rayleigh wave is recognized by its exact frequency (4 % + 0.02) and exempted | none below omega DH/Vs = 1.0 |
| S1 | the same with one cover layer, seven soils, ten thicknesses, against an independent spectral-element solution: share of kinetic energy that exact oscillations within +-10 % of the frequency cannot represent | none with a share above 0.5 below omega DH/Vs_min = 1.0 |
| S2 | as S1 up to omega DH/Vs_min = 0.385 (15 points per Rayleigh wavelength), layer thicknesses up to 15.5 cells | share at most 0.1 |
| N4 | level ground, Vp 520, Vs 300 m/s, Ricker 20 Hz, DH 0.4 m: rms of vy after 0.28 s over five receivers | not above the value of the old table with DH 0.25 m, no margin |
| S3 | cover layer of 3 m (Vp 277, Vs 160 m/s), Ricker 10 Hz, DH 0.4 m against a third of it: rms of vy from 0.4 to 0.6 s | ratio 0.9 to 1.1 |
| S4 | as S3, worst trace | relative L2 at most 10 % |
| N5 | K2, K3, K6, K7; in addition the long run of K6 with the valley of K4 as close to the side sponge as the program admits | unchanged |
| N6 | K4, K5, K8 at 30 points and the frozen SPECFEM2D test, at the admissible time step | unchanged |
| N7 | K4 with flat control at 15 points per Rayleigh wavelength (DH 0.3678 m) | those of K4 |
| N8 | objective of the true model over that of the start model for the ladder case of the gradient contract with DH 0.4 m | reported |
| N9 | whole gradient test file including the long tests | unchanged |
| N10 | admissible time step reported by the program, new over old table: valley of K4 at DH 0.368 m, smallest Jacobian 0.25, level ground | at least 90 % |
| N11 | all rejections and the curvature warning | abort with message as before |

The frozen SPECFEM2D test of section 10 runs with DT 1.16e-4 s instead of
1.28e-4 s, because the admissible time step in the valley becomes smaller (Owner
decision). Its reference, windows and limits do not change.

**Results (2026-12-25, one laptop CPU core per run).** All limits are met.

| No. | Present table | First table, same case |
| --- | --- | --- |
| N1 | all numerical results bitwise equal; see below | |
| N2 | largest residual 1.2e-14; SBP equations 6e-17; smallest weight 0.336 | 7.4e-15; 1.1e-16; 0.148 |
| N3 | lowest oscillation at the edges omega DH/Vs = 1.55 | 0.154 |
| S1 | 0 of 15237 oscillations | 2647 of 17960 |
| S2 | share at most 0.076 | 1.0 |
| N4 | 9.626e-11 at DH 0.4 m | 9.644e-11 at 0.25 m (reference), 4.92e-10 at 0.4 m |
| S3 | ratio 0.997 | 1.195 |
| S4 | 4.3 % | 9.4 % |
| N5 | K2 run at most 2.2e-6, K3 at most about 3e-11; energy decreases throughout in both long runs | the same |
| N8 | 0.88 % (observed data computed with the first table: 0.87 %) | 18.9 % |
| N9 | all 55 cases; orders 1.989-2.009, error at most 0.29 of the admissible error; J 2e-14, gradient 7e-14 against the independent reference | section 9 of the gradient contract |
| N10 | 2.347e-4 against 2.567e-4 s in the valley (91.4 %), 100 % in the two other cases | |
| N11 | 39 forward and 35 gradient rejections, curvature warning | the same |

N1: full local selection without CUDA, 3401 cases passed at once. 14 of the 133
cases of `test_legacy_elastic_input_preflight.py` failed while other tests ran;
repeated alone, all 133 passed with both tables and their 500 files were bitwise
equal. While other tests ran, this file was run with the present table only; the
small program it builds does not contain the table. In P1 of the gradient
contract 14 cases of this file failed on both sides; the cause is not proven.
The physics tests that start the program (without the two C1 test files, whose
results change) wrote 37502 files with each table. 35306 are bitwise equal; the
others differ only in run times, checksum and commit of the program, paths and
messages of MPI processes, or are four compiled test helpers.

N2: that Dh and Ph satisfy the SBP equations follows from their construction;
the accuracy conditions of the rows of D, Dh, P and Ph are properties of the
numbers. N9: a factor of 1.001 on one number of a boundary row below the
surface row, applied in the reverse run only (Dm row 1, D row 3, Ph row 2, each
in a copy), violates P3 in all 22 directions.

N6 and N7, worst values against SPECFEM2D with the fixed calibration, in
brackets the first table:

| Measure | K4, 30 points | K5, 30 points | K8, 30 points | K4, 15 points |
| --- | --- | --- | --- | --- |
| travel time, % of the period | 0.024 (0.054) | 0.021 (0.038) | 0.20 (0.20) | 0.11 (0.46) |
| amplitude, % | 0.32 (0.37) | 0.20 (0.42) | 2.07 (1.66) | 1.5 (4.7) |
| relative L2, % | 0.30 (0.49) | 0.23 (0.44) | 2.59 (2.65) | 1.8 (9.0) |
| slope of the delay, % | 0.035 (0.035) | 0.015 (0.038) | 0.053 (0.054) | 0.16 (0.32) |
| scattered field, % | 1.35 (1.43) | 1.34 (4.11) | 5.01 (5.01) | 3.0 (63.6) |

Time steps: 1.179e-4 s (valley, flat), 1.181e-4 s (hill), 7.832e-5 s (layers),
2.347e-4 s (15 points, both tables). A free fit of amplitude and time agrees
with the fixed calibration within 0.03 % and 1.0 us at 30 points and within
0.06 % and 6.9 us at 15 points. These times come from a search in steps of
0.05 us. The evaluation itself searches in steps of 3.3 us (1.7 us in K8), which
gives 0.02 us and 6.66 us; the 0.03 us of section 8 have the same coarse steps
and say nothing about the accuracy.

The rule of section 6, 1/10 oracle step, does not say which of the two oracle
runs is meant. At 30 points it is met with both. At 15 points 6.9 us is below
1/10 step of the 1 m run, whose axis the comparison uses (13.3 us), and just
above 1/10 step of the 0.5 m run (6.64 us). For this case it had been written
down beforehand that the free fit is only reported.

**What is not shown.**

- 15 points per Rayleigh wavelength were compared with SPECFEM2D only for the
  homogeneous valley and its flat control, not for the hill and not for layers.
  The layered case at 15 points (S3, S4) is level and was compared with a finer
  grid of the same program. Thin layers under curved ground were not examined.
  Nothing follows for land models in general; for other source signals than the
  Ricker signal the band in use and the shortest local wavelength count.
- S1 and S2 refer to one layer over a half-space and to columns of 40 cells. The
  worst soil is a fast crust (Vs ratio 4): between 0.385 and 1.0 its share
  reaches 0.32. With the narrower window +-5 % (reported only) the share reaches
  0.69 above the band with 40 cells (two oscillations above 0.5) and 0.11 within
  it with 80 cells. With 200 cells the same two cases give 0.10 and 0.06; the
  probable reason is that the exact frequencies of a short column lie further
  apart than the window is wide. Long columns were computed for these two cases
  only.
- S1 and S2 look for artificial oscillations only. How exact the physical ones
  are in thin layers is not measured by them, because the window admits
  frequency errors up to 10 %.
- The inversion of section 10 of the gradient contract was not repeated.
