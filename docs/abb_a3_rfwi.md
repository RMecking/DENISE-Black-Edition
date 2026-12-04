# A-3 elastic reflection FWI (RFWI) v1 on the M9 Born operator

A-3 updates the smooth background velocity of the M9 elastic P/SV migration
(`PHYSICS=1`, `MODE=2`) from the kinematics of reflections. The reflections
are explained by an image found with the A-2 LSRTM. The Owner confirmed
interface Revision 2 on 03.12.2026 before implementation: form B with frozen
weights, alternating cycles with a continued image, records 164-168, three
parameter modes, and the gate list below. Version 1 runs on the CPU, serially.

## Claim (limited)

The Owner decided on 04.12.2026 to integrate stage 1 with a limited claim.

**Claimed:**

- RFWI form B (alternating image and background) is selectable in `MODE=2`
  through records 164-168; CPU, serial.
- The gradient with respect to the background at a fixed image is exact:
  central differences and the dot-product test pass (see Verification).
- The functional never rises over a run.
- With records 164-168 off or absent the program is bit-identical to the
  state before A-3.
- The reference case (Fresnel-zone sensitivity of a single reflection) meets
  all three criteria fixed before the outputs.

**Not claimed:**

- A sufficient correction of the background. In R-3 (lens -10 %, two
  reflectors, 12 shots, mode 0, 8 cycles) the RMS traveltime error of the
  reflector at 400 m fell from 5.36 ms to 4.48 ms (-17 %). Criterion R3-b
  (at most 2.68 ms) is missed and stays missed. R3-c (improvement at least
  three times the drift of the null control) passed narrowly; it holds for
  this end point and this control only. The null-control drift bound passed.
  The cause of the slow progress has not been investigated.
- MPI, CUDA, the free surface, FD8 and the B4 workflow.

## Problem (form B)

```text
E(z, y) = 1/2 || W (J(m(z)) M y - d_R) ||^2
d_R = d - F(m_start)                         (record 155 = 1)
W   top mute picked on F(m_start)            (records 160-163)
M   A-2 preconditioner incl. receiver taper  (records 156-159), built on m_start
V   = V_start + M_w S z                      (velocity update)
```

J(m) is the unchanged M9 Born operator in the background m(z), y the image
coefficients and b = M y the physical image. d_R, W, the mute picks, the
taper and M (with its epsilon) are built once on m_start before the first
cycle and then frozen, so E is smooth in z. S is a separable Gaussian
(sigma = record 165, truncated at floor(3 sigma / DH) cells, renormalised per
output cell near the edges; S^T is built explicitly). M_w keeps cells with
`mu_start = 0` (water) unchanged.

## Parameter modes (record 166)

The velocities map to the Lame parameters with fixed density:

```text
lambda = lambda_0 + rho ((Vp^2 - Vp0^2) - 2 (Vs^2 - Vs0^2))
mu     = mu_0     + rho (Vs^2 - Vs0^2)
```

which keeps z = 0 bit-identical to the start model.

| Mode | Name | z | Velocities |
|---|---|---|---|
| 0 | Vp with fixed Vp/Vs | one field u | Vp = Vp0 + M_w S u, Vs = Vs0 + M_w S u / kappa, kappa = Vp0/Vs0 per cell |
| 1 | Vp free, Vs fixed | one field | Vp = Vp0 + M_w S u, Vs = Vs0 |
| 2 | Vp and Vs independent | two fields | Vp = Vp0 + M_w S u, Vs = Vs0 + M_w S v |

Chain rule: `g_Vp = 2 rho Vp g_lambda`, `g_Vs = 2 rho Vs (g_mu - 2 g_lambda)`;
mode 0 uses `g_Vp + g_Vs / kappa`. Mode 2 is built and tested. There is no
claim to an independent Vs reconstruction.

## Gradient at a fixed image

With y (and so b) fixed, the paths from z to E are the background run s0,
the Born source B(s0; b, m) and the scattered run s1, all through m. Per shot:

- s0 and s1 forward, with their post-CPML strains stored;
- a backward with the source `P^T W^T r` (the residual);
- a-tilde backward with the source `B^T(.; b) a`, in the same reverse loop.

```text
dE/dm = K(a, s1) + K(a-tilde, s0) + H(a, s0; b)
```

K is the correlation kernel of `apply_jt`. H is the derivative of the
harmonic shear corner `h = 4 / sum 1/mu` with respect to the background mu:
`H_j = C_j (h^3 / (8 mu_j^2) * sum_k dmu_k / mu_k^2 - h^2 dmu_j / (2 mu_j^3))`,
with C the correlation of the corner strain of the image source. Fluid and
mixed corners are fixed at 0 and give no H. P s0 does not enter E, so the
FWI term K(a, s0) is **not** part of the gradient. It equals `J^T W^T r` and
is used only for the normal-equation residual
`rho = ||M J^T W^T r|| / ||M J^T W^T W d_R||_(z=0)` (reported, never added).
rho is computed in step 2 at the model and image of that step; after an
accepted step it is not the residual of the model/image pair written for the
same cycle.
J and J^T are unchanged; `apply_j_retain` is a copy of `apply_j` that keeps
the s1 strains.

Version 1 supports the interior FD4 operator. The free-surface terms of H
(derivatives of the surface coefficients) are not implemented; FREE_SURF=1
is rejected. FD8 is rejected.

## Cycle

1. **Image.** Cycle 1: the A-2 LSRTM from y = 0 with record-154 CGLS steps.
   Later cycles: the image of step 4 of the previous cycle.
2. **Gradient** at fixed y as above; p = -g_z.
3. **Step.** The first trial alpha gives the largest relative velocity change
   `max |V(z + alpha p) - V(z)| / V_start` of record 167, relative to the
   start model V_start (not to the current model); at most 4 halvings
   (5 trials). Armijo at fixed y:
   `E(z + alpha p, y) <= E(z, y) + 1e-4 alpha g^T p`. A trial fails if a solid
   cell (`mu_start > 0`) has Vs <= 0, Vp^2 <= 4/3 Vs^2 or violates the CFL
   bound `DT vmax sqrt(2) (29/12) / DH < 2`; water is not checked.
4. **Check.** At the accepted z, CGLS continues from y with record-168 steps.
   The new image is kept if the recomputed E does not rise; otherwise it is
   discarded and the background step is kept.

Stops: the cycle count (record 164) is reached; no step after 5 trials; two
failed checks in a row. E therefore never rises over a run.

## Records (positional, 0 = off)

| Record | Name | Meaning |
|---|---|---|
| 164 | `RFWI_ITER` | 0 off, N = 1..1000 cycles |
| 165 | `RFWI_SMOOTH` | sigma of S in m, > 0 |
| 166 | `RFWI_PARAM` | 0 Vp with fixed Vp/Vs, 1 Vp only, 2 Vp and Vs |
| 167 | `RFWI_STEP` | first trial step as largest velocity change relative to V_start, (0, 0.2] |
| 168 | `RFWI_CGLS` | CGLS steps per cycle for the image continuation, 1..1000 |

Record 169 stays free (reserved in the imaging strand). The neighbouring
records belong to other packages: 170 P-3 (`FREE_SURF_EXACT`), 171-174 P-3b
(`DATA_WEIGHT`, `_EPS`, `_POWER`, `_REF`). A value in records
164-168 that is not a number stops the program when the file is read, with
the record number and name. The read loop is the one all records use: it
counts a line as a record unless the line starts with `#` right after the
newline, and it counts the final newline of the file as one more record. Values are read
exactly as for the other records; only a present record without a number is
rejected. In 164-168 the program treats two cases as an absent record
(default 0): the end of the file, and a counted line whose first token starts
with `#` or `=` and holds no number (a comment, or a line without a name,
after a blank line or indentation).
Known limits, unchanged from the other records and from earlier versions:

- a value is read up to the first character that is not part of a number
  (`2x` reads as 2);
- a line holding only `=` counts as an absent record, in column 1 as well as
  indented; so does an indented `=` followed by text that is not a number
  (`  =abc`). In column 1 the comment check drops the `=`, and `=abc` reads
  as the name `abc` without a number, which is rejected;
- a counted comment with `=number` (`#x =5` after a blank line or
  indentation) sets the value, as at every other position;
- a line whose first character is dropped by the comment check and whose
  name then starts with `#` (`[#166] =2` reads as 2, `[#166] =abc` counts as
  a comment and stays absent);
- positions 164-169 need placeholder lines; a blank line there is not a
  placeholder. Before A-3 the loop counted blank lines differently for LF
  and CRLF files (in LF the comment check takes the newline of a blank line,
  so the next line joins the blank line's position; in CRLF it takes the
  carriage return, so the next line counts on its own). On 164-168 the A-3
  scan skips blank lines and reads the next line, so LF and CRLF files now
  give the same positions there. A deck with blank lines on 164-168 and
  records from 169 on can therefore be read with those later records one or
  more lines away from where the state before A-3 read them. Decks that fill
  164-169 with placeholder lines or with comments starting in column 1 are
  read as before.

Nonzero values outside
`PHYSICS=1, MODE=2` are rejected in `check_mode_phys()`. With any of 164-168
set the program also rejects: 164 < 1, invalid 165-168, record 154 < 1,
record 155 != 1, the A-1 records 150-153, FREE_SURF=1, more than one MPI rank
and the CUDA build. With all five records 0 or absent the program takes the
unchanged A-2 path.

## Outputs

Prefix `MIGRATION_IMAGE_PREFIX` (FP64, row-major `[y][x]`):

- per cycle N: `rfwi_vp.iter_N.bin`, `rfwi_vs.iter_N.bin` (background after
  the cycle), `rfwi_lambda.iter_N.bin`, `rfwi_mu.iter_N.bin` (image b = M y
  after the cycle), `rfwi_grad_z.iter_N.bin` (params x cells, the gradient
  used in the cycle), `rfwi_gterm_as1/ats0/h.iter_N.bin` (the three terms in
  the mode's parameter, before S^T);
- at the end `rfwi_vp.bin`, `rfwi_vs.bin`, the background of the last cycle
  (written as temporaries per cycle and published after the run succeeded);
- `rfwi_cycles.txt`: program revision, records, one line per cycle (E before
  and after the image step, after the background step and after the check,
  image accepted, N_eff, rho (at step 2, see above), the norms of the three terms and of g_z, alpha,
  trials, largest relative change, step accepted, check passed, accepted
  steps so far; in a cycle without an accepted step no check runs, the
  check flag is 0 and E_d = E_c) and a closing line with E_initial and the
  stop reason. A
  failed run leaves `rfwi_cycles.failed.txt` and the per-cycle files of the
  completed cycles.

The A-2 `lsrtm_*` files and the raw image pair are not written in an RFWI run.

## Backend

`include/denise_elastic_psv_rfwi.h` declares the driver over a backend that
extends the A-2 backend table with `set_model`, `apply_j_retain` and
`gradient`. Only the serial CPU backend exists in v1. The serial Born
context chooses full storage or replay segments as in A-2; the gradient code
supports both.

## Verification

`tests/physics/test_abb_a3_rfwi.py`:

- `apply_j_retain` byte-identical to `apply_j`; the J^T term byte-identical to
  `apply_jt`;
- gate (i): the library gradient in m against central differences of E
  (evaluated only through the unchanged J), M9b1 tolerance 4e-3; leaving out
  `K(a-tilde, s0)` or H visibly fails the check;
- gate (ii): dot-product test of the linearised z -> P s1 path against
  (a, a-tilde, H); S against S^T including edges;
- gate (i) in z: the partial gradient against central differences for modes
  0, 1, 2 on a Born case with a known image (data F(m_start) + J(m_lens) b),
  with a quadratic-convergence check and the gate at eps = 1e-3;
- gate (iii): chain rule of the modes against exact differences of z -> (lambda, mu);
- cycle 1 (a) equals the A-2 LSRTM; logged cycles never raise E;
- option rejections; non-numeric values in records 164-168 rejected when the
  file is read; the program byte-identical to the library for modes 0
  and 2; records 164-168 = 0 byte-identical to absent records; invalid
  records, A-1, FREE_SURF, MPI and other modes rejected.

Gate (iv) (records off byte-identical to `7892174c`, and after the merge of
P-3b and K-8 to `32d1f890`; regression A-1/A-2), the reference case and R-3
are reported in the A-3 report.
