# P6-C1-GRADIENT-01: exact gradient of the elastic P/SV run over smooth topography

Status: stage 2, candidate. Base `cdc4956e650b8e3000f21dfae5c90353a9dd88fe`.
Sections 1-7 were written before the first line of program code and before any
program output; later additions are marked as such.
Owner decisions of 2026-12-24: the curvilinear grid of
`docs/p6_c1_vorwaerts_01_contract.md` (below: "forward contract") gets its own
discrete adjoint, for this operator only; scope, objective and limits as below.

## 1. Scope

With `PSV_TOPO_C1 = 1` the program now also accepts `MODE = 1`: objective,
gradient for Vp, Vs and rho on the Cartesian model grid, and the existing
optimization loop of the exact P/SV path (L-BFGS, bounds, line search, stage
control) for Vp and Vs. Elastic, FP64, serial per shot, CPU, FD4, buried
explosive sources, receivers in the ground, sponge, fixed terrain.

Forward operator, free surface, sponge and material map are those of the
forward contract, unchanged. `MODE = 0` and every run with `PSV_TOPO_C1 = 0`
stay bitwise those of the base.

Not in this package: inversion for rho, Q, a gradient with respect to the
terrain or the source signal, data filters, windows, weights or
normalization, surface sources or receivers, domain decomposition, shot
groups, CUDA, field data. The package does not close P-6.

No new input records. Record 202 keeps its number and range; 203-206 apply
unchanged.

## 2. Objective

`J = 1/2 sum r^2`, `r = d - d_obs`, over all shots, receivers, vx and vy and
the samples 2..NT. No factor DT; sample 1 is excluded, as on the existing
exact P/SV path. `d` are the unrounded FP64 samples of the forward run, `d_obs`
the FP32 samples of the SU files `<DATA_DIR>_x.su.shot<k>`,
`<DATA_DIR>_y.su.shot<k>`. The gradient is `dJ/d(cell value)` in the units of J per m/s and
per kg/m3, without area or time factors. Gradient runs and trial steps of the
line search use the same function.

## 3. Discrete chain

Notation of the forward contract; `W_v` = H for vx, Hh for vy; `W_s` = H for
sxx, syy, Hh for sxy; `J_g` the Jacobian of the grid at the field position.

Forward, step n: `v += b K s`; `s += C E v`; source on sxx, syy; sponge S on all
fields; `d_n = P v`. `b = DT/(rho_avg J_g)`; C holds `c11 = DT pi`,
`c12 = DT (pi - 2 mu)`, `c66 = DT mu_h`; `pi = rho Vp^2`, `mu = rho Vs^2`, `mu_h`
the harmonic mean of the four neighbours.

Transposed, n = NT..1, adjoint fields v*, s* zero at the end:

1. `v* += P^T r_n`
2. sponge (diagonal)
3. source: no model dependence
4. `G11 += sxx* exx + syy* eyy`, `G12 += sxx* eyy + syy* exx`, `G66 += sxy* gxy`;
   then `v* += E^T C s*`
5. `Gbx += vx* kx`, `Gby += vy* ky`; then `s* += K^T b v*`

with the force `k = K s` and the strain `e = E v` of forward step n.

On this grid `K^T = -J_g W_s E W_v^-1` and `E^T = -W_v K (J_g W_s)^-1` hold up to
rounding, including the surface, the lower edge and the truncated sides. With
`v^ = b v*/W_v` and `s^ = -C s*/(J_g W_s)` the reverse step is therefore

`v^ += b P^T r_n / W_v`; sponge; `v^ += b K s^`; `s^ += C E v^`

that is the unchanged forward kernels in the forward order. The sponge may be
exchanged with C because sxx and syy share their node.

From the coefficients to the model, at the nodes:

- `g_pi = DT (G11 + G12)`
- `g_mu = -2 DT G12 + sum over the c66 nodes using mu_k of G66 DT mu_h^2/(4 mu_k^2)`
- `g_r = - sum Gbx bx/(2 rho_x) - sum Gby by/(2 rho_y)` over the averages using rho_k
- `g_Vp = 2 rho Vp g_pi`, `g_Vs = 2 rho Vs g_mu`, `g_rho = Vp^2 g_pi + Vs^2 g_mu + g_r`

Where an average uses the same neighbour twice (surface row, lower edge, last
column), the transpose adds twice to it. Finally the transpose of the material map R: the
node value goes with the weights `1 - b` and `b` to the two model rows of the
same column. Cells above the surface are never reached: their gradient is
exactly zero. The weights depend on the terrain only, so the chain is smooth
in the model.

## 4. Storage

The reverse run needs exx, eyy, gxy, kx, ky of every step: five FP64 values per
grid node and step. NT is divided into about sqrt(NT) segments. The first
forward run keeps the five fields at the start of each segment and records
the last segment; the others are repeated from their checkpoint and recorded.
Each repetition must end bitwise at the next checkpoint, otherwise the
program aborts. Nothing is integrated backwards through the sponge.

- `DENISE_PSV_EXACT_SEGMENTS` (existing variable) overrides the number of
  segments, limited to 1..NT.
- Checkpoints plus records of one segment may take at most 8 GB
  (8e9 bytes) per process. More aborts before the first time step and names
  the need.

## 5. Connection to the optimization loop

- Fixed cells: cells above the surface and cells inside the sponge (sides and
  bottom, distance of the cell node to the edge smaller than the sponge
  width). They keep their start value bitwise, take no part in bounds, trial
  checks and in the maxima of the step scaling. The raw gradient output is
  not masked.
- The gradient of rho is computed and written; rho itself stays fixed.
- With L = 0 there are no Q fields. The report `<JACOBIAN>.active_fwi.json`
  keeps its layout and holds 0 for qp and qs; no Q model files are written.
- Time step rule: a start model above the admissible DT aborts as in the
  forward run. A trial model above it, or one without Vp > Vs > 0, is an
  invalid trial; the line search shortens the step.
- The rule "level surface one S wavelength before the sponge" is evaluated
  with the largest Vs of the start model during the whole run: the terrain is
  fixed, so a faster model must not end an inversion.
- All shots enter J and the gradient in every iteration.
- `DENISE_PSV_EXACT_VISCO_GRADIENT=1` writes the shot sum of the raw gradient to
  `<JACOBIAN>.raw.{vp,vs,rho}`, `DENISE_PSV_EXACT_DISTRIBUTED_GRADIENT_ONLY=1` ends
  an iteration after it, both as on the existing path.
- The report of section 5 of the forward contract is written to
  `<JACOBIAN>.topo_c1.shot<k>` by each gradient run, without energy lines.
- The residual traces of the existing path are not written.

Requirements with `PSV_TOPO_C1 = 1` and `MODE = 1`, in addition to section 2 of
the forward contract; each violation aborts with a message before the first
time step, none is ignored:

| Group | Required |
| --- | --- |
| data and objective | TIME_FILT 0, INV_STF 0, TIMEWIN 0, OFFSET_MUTE 0, TRKILL 0, DATA_WEIGHT 0, NORMALIZE 0, N_ORDER 0, LNORM 2, GRAD_FORM 2, QUELLTYPB 1, TIMELAPSE 0, GRAVITY 0, ROWI 0 |
| optimization | GRAD_METHOD 1, EPRECOND 0, MODEL_FILTER 0, GRAD_FILTER 0, SPATFILTER 0, OPT_PRECOND 0, INV_RHO_ITER and INV_QS_ITER above ITERMAX |
| computation | L 0, DTINV 1, NDT 1, NCOLORS 1 (one process), RUN_MULTIPLE_SHOTS 1 with more than one source, CPU backend |

Workflow parameters are checked for all stages before stage 1.

Added after the first program outputs, no limit concerned: GRAD_FILTER 0 in the
table, the sentence on the residual traces.

## 6. Test cases (fixed)

Common: 161 x 81 nodes, DH 0.5 m, DT 2.0e-4 s, 600 steps, Ricker 60 Hz,
strip 24 m, sponge 6 m with rate 700 1/s. Positions x as in the input files;
the depth z of a cell counts from the first model row. Model: Vp 520, Vs 300 m/s, rho 1800
kg/m3; from z = 10 m on Vp and Vs times 1.35, rho times 1.1; every cell and
class times `1 + 0.05 u`, u uniform in [-1, 1] (numpy `default_rng(20261224)`,
drawn as one array of shape (class Vp, Vs, rho; column; row)).

| | V: valley | S: one-sided ramp | E: flat |
| --- | --- | --- | --- |
| depth of the surface below the highest point | `6 exp(-(x-40)^2/72)` m | `3 (1 + tanh((x-40)/5))` m | 0 |
| largest slope | 31.2 degrees | 31.0 degrees | 0 |
| shots, foot / normal depth in m | 27 / 2.0; 43 / 1.5 | 30 / 2.0; 42 / 1.5 | as V |
| receivers, feet in m | 22, 31, 36, 40, 46, 55 | 22, 33, 37, 40, 44, 52 | as V |
| receivers, normal depths in m | 1.0 and 3.0 in turn | 1.0 and 3.0 in turn | as V |

Observed data: the same model with `1 + 0.03 u` (`default_rng(99)`) instead,
plus an inclusion `exp(-((x-40)^2 + (z-14)^2)/18)` times 0.2 for Vp and Vs and
0.1 for rho; traces rounded to FP32. A case is valid only if the residual
norm is at least 10 % of the norm of the observed data.

Perturbations: `dm = h m p`, p uniform in [0, 1] per cell and class
(`default_rng(seed)`, seeds 1, 2, 3, drawn as above), set to zero outside the region and class.
Cells above the surface belong to no region.

| Region | Cells |
| --- | --- |
| all | every cell |
| surface | the first cell of each column at or below the surface |
| strip | z < 24 m |
| edge | z within 1 m of 24 m |
| below | z > 24 m |
| near | within 1 m of a source or receiver |
| sponge | fixed cells of section 5 in the sponge |

Each region with each class alone; in addition region "all" with the three
classes together: 22 directions per seed and case.

## 7. Checks and limits (fixed before program outputs)

| No. | Check | Limit |
| --- | --- | --- |
| P1 | switch off against the base, whole existing selection | bitwise |
| P2 | MODE 0 with the switch against the base: SU and report files, cases V, S, E and two layers | bitwise |
| P3 | dot products: material map with averages; one time step; whole chain model to data | relative 1e-10 |
| P4 | gradient against central differences of J | order 1.9-2.1; best agreement 1e-6 |
| P5 | linearized data against central differences of the data, L2 over all traces | as P4 |
| P6 | every region and class of section 6 alone | as P3 and P4 |
| P7 | cases V and S with two shots | as P3 and P4 |
| P8 | gradient above the surface; model above the surface and in the sponge after three iterations | exactly zero; bitwise unchanged |
| P9 | program against the independent Python reference, case V: J, and gradient as L2 per class | relative 1e-9 |
| P10 | every rejection of section 5 and the storage limit; 1, 7, the default and NT segments | abort with message; J and gradient bitwise equal |
| P11 | whole program run over FP32 files, case V | relative 1e-4 |
| P12 | J of the trial function at the unchanged model against J of the gradient run | bitwise |

Step widths: order from h = 8e-3, 4e-3, 2e-3, 1e-3, one value per halving; best
agreement over these and 1e-4, 1e-5. A pair counts for the order only if the
smaller error exceeds 1e-9. If no pair counts in a direction, only the best
agreement decides and the report names the direction.

P11: h = 1e-3 and 5e-4, region "all" with all classes, seed 1. The perturbation
is the difference of the stored FP32 models, the gradient the FP32 output file;
the ratio of `J(m+) - J(m-)` to `g . (m+ - m-)` is extrapolated
(`(4 q(h/2) - q(h))/3`) and compared with 1.

P3-P10 compare unrounded values read out by the test harness, which calls the
functions of the program with FP64 models. P9: the reference builds K^T and
E^T from the transposes of the single matrices and does not use the
identities of section 3; it shares the SBP table and the source signal rule
with the program. No new physical reference case is needed: the forward
operator does not change and was compared with SPECFEM2D in the forward
contract.

Limits are not changed after outputs.
