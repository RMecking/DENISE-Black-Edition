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

## 2. Records

| Record | Name | Meaning | Default |
| ---: | --- | --- | --- |
| 202 | `PSV_TOPO_C1` | 0 off; 1 curvilinear grid (MODE 0: forward run; MODE 1: `p6_c1_gradient_01_contract.md`) | 0 |
| 203 | `PSV_TOPO_FILE` | height profile, section 3 | – |
| 204 | `PSV_TOPO_STRIP` | strip depth `eta_d` in m; 0: max(24 m, 4 x largest depth of the surface below its highest point) | 0 |
| 205 | `PSV_TOPO_SPONGE_W` | sponge width in m (left, right, bottom), > 0 | 0 |
| 206 | `PSV_TOPO_SPONGE_RATE` | largest damping rate in 1/s, at the outermost nodes, > 0 | 0 |

The deck reader is positional; a deck that sets record 202 needs lines up to
201.

Requirements with `PSV_TOPO_C1 = 1`, each violation aborts with a message:
PHYSICS 1, MODE 0 (or 1, see section 1), L 0, FDORDER 4 with MAXRELERROR 0, NPROCX = NPROCY = 1,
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
| resolution | 30 points per Rayleigh wavelength at 50 Hz | any; see the warning below |
| source signal | Ricker 20 Hz | signals of the source options |
| material | homogeneous (Vp 520, Vs 300 m/s); two layers with one horizontal interface at 8 m, Vs 300/500 m/s | any elastic model with Vp > Vs > 0 |
| normal depth | source 1 m; receivers 0.5 and 3.5 m (at least 2.7 DH) | from 1 DH |

K8 supports one horizontal interface with this contrast, not strongly
heterogeneous models. K3 compares the program with the equations of section 4
and shares the SBP table with it; the table itself is checked separately
against its accuracy conditions.

**Warning: spurious oscillation at the free surface** (added on 2026-12-25,
operator unchanged). The boundary block of section 4 has an artificial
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

K4, K5 and K8 remain valid for their parameters, because they were compared
with SPECFEM2D. By the formula the resonance starts at about 48 Hz there.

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

Program runs of section 8 (grid 1947 x 975, DH 0.18389854 m):

| Run | sha256 of the traces |
| --- | --- |
| valley | `1d3e2a0cb60dd0112fe3a39ab4293a11a0f05ed49bff992093d822cb8d8b98bd` |
| flat | `72e3a9dda0774d0196110ca62f1bf1a7906041726c9bbe2f44715168ad8b65f4` |
| hill | `bedb9dff7263722497bfee9970c4c896cb75db3cce0990ff3514acb640171ee0` |
| layered valley | `63ac6448b2cbe5300b32d109c12f35d1f6e0f63bc1cf99ffde9e4e687dcf77de` |
| layered flat | `35ee08e2bb632ea15fd4110ee0eac7df92dcf94cfd9ce6fcfc8384a05b034916` |

The runs used the program state of this package; a repetition with the first
committed state (tree `ea833bdb`) was bitwise equal.

**Frozen reference in the repository.**
`tests/fixtures/psv_topo_c1_specfem2d_valley.txt` holds eight traces of the
valley run with 0.5 m elements (feet -18, 0 and 12 m at normal depth 0.5 m,
foot 6 m at 3.5 m; vx and vy), every 2 ms up to 0.33 s. The test
`test_k4_frozen_specfem2d_valley` runs the program on a smaller domain and
compares without a fit. Fixed before its first program output:

- DH 0.1838 m, DT 1.28e-4 s, 747 x 290 nodes, x from -68.5 m, sponge 27.6 m
  with the rate of K4, strip 24 m, source, material and profile of K4;
- program samples interpolated linearly to the reference times, multiplied by
  `A = -DT/(2 DH^2)`; `tau = 0`, because the reference already carries its own
  time `k DT_oracle`;
- travel time, peak amplitude and relative L2 error in the Rayleigh window of
  K4 with the limits of section 6 (2 %, 5 %, 10 %) for every trace.

It is a short regression and physics check, not a replacement of K4: no flat
control, hence neither slope nor scattered field.

Result: travel time at most 0.06 % of the period, amplitude at most 3.1 %,
relative L2 at most 4.2 % (vx, foot 12 m). The same eight traces of the K4 run,
with the same measure, stay below 0.4 %: the larger error comes from the
smaller domain, not from the operator; the nearer sponge is the probable
cause, which was not tested separately. An amplitude
wrong by 6 %, a relief 10 % too flat and one table entry changed by 7e-12
each make the new tests fail.
