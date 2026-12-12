# SH-PRECOND-TOPO-01: receiver-sum term, receiver taper and topography taper in the exact visco-SH FWI

Status: candidate. Interface decided by the Owner on 2026-11-30 (variant (b)
for the receiver term, a receiver taper that only damps, a depth taper below
the first free mask cell, one shared floor, an optional clipped depth gain).
Base `8c4a9563821ad07b7d81f6d9639322eacf420ade`. Implementation
`src/SH/visco_sh_exact_precond_topo.c`. Tests:
`tests/test_sh_precond_topo_01_unit.py` (unit),
`tests/test_sh_precond_topo_01.py` (driver, integration) and
`tests/physics/test_sh_precond_topo_01_psv_guard.py` (exact PSV path).

## 1. What changes and what does not

Three independent, optional switches of the exact SH optimizer boundary:

- **A** replaces the receiver term R of the illumination preconditioner
  (SH-PRECOND-01, `OPT_PRECOND = 2`) by a sum over the actual receivers;
- **B** adds a taper around every receiver;
- **C** adds a depth taper below the topography, optionally with a clipped
  depth gain (the role of the legacy `SWS_TAPER_GRAD_HOR` with
  `EXP_TAPER_GRAD_HOR`, counted from the topography instead of the model top).

B and C are factors of the diagonal search-direction metric, combined with the
source taper of SH-MASK-01. Unchanged: forward and adjoint recurrences,
checkpoint/replay, the raw gradient, the objective, the source estimation, the
line search, the L-BFGS algorithm and its descent test, and the update mask
(B and C fix no cell).

With records 138, 139, 142 and 144 at 0 every output is bytewise identical to
the base, and records 140, 141, 143 and 145 are not validated.

## 2. Records (new, optional, read in order; 0 if absent)

| Record | Name | Type | Exact SH meaning |
| ---: | --- | --- | --- |
| 138 | `OPT_PRECOND_REC_TERM` | int | 0: R of SH-PRECOND-01 (depth from the model top); 1: R of section 3 |
| 139 | `SWS_TAPER_GRAD_RECEIVERS` | int | 0 or 1: receiver taper (section 4) |
| 140 | `RECTAPER_RADIUS` | float | receiver taper radius in metres |
| 141 | `RECTAPER_FLOOR` | float | floor f of the receiver and the topography taper |
| 142 | `SWS_TAPER_GRAD_TOPO` | int | 0 or 1: topography taper (section 5) |
| 143 | `TOPOTAPER_LENGTH` | float | topography taper length in metres |
| 144 | `TOPOTAPER_EXP` | float | 0: no depth gain; > 0: exponent p of the depth gain (section 5a) |
| 145 | `TOPOTAPER_CLIP` | float | clip depth of the gain in metres below the topography |

Other paths: the exact visco-PSV FWI rejects records 139 and 140 that are not
0; since PSV-OPT-WERKZEUGE-01 it uses records 138 and 141-145 with its own
rules (`docs/psv_opt_werkzeuge_01.md`). The legacy paths ignore them. The legacy records
`SWS_TAPER_GRAD_VERT`, `SWS_TAPER_GRAD_HOR`, `SRTSHAPE` and `FILTSIZE` keep
their meaning.

## 3. A: receiver-sum term

For receiver k with grid cell `(I_k, J_k)` from the receiver file
(`acq.recpos`, as the seismogram sampling) and global cell `(I, J)`:

    R(I, J) = sum_k 1 / sqrt((I - I_k)^2 + (J - J_k)^2 + 1)

The sum is in grid units over all receivers in file order. It is evaluated in
double and stored as float, and it is built once. This is the receiver term of
the exact visco-PSV path. R replaces the receiver-line term of SH-PRECOND-01
section 2.2 in `W = sqrt(E) * R` and `P = 1 / (W + eps * W_max)`; everything
else in SH-PRECOND-01 is unchanged.

R measures distance from the actual receivers, so cells above the receivers,
cells outside the spread, gaps and several receiver groups need no extra
rule. The `+ 1` bounds R by the cell size. A constant factor of R changes P
by the inverse factor; the RMS class scaling removes that factor from the
fallback direction.

## 4. B: receiver taper

With radius `R_r` (record 140), floor `f` (record 141) and
`r = DH * sqrt((I - I_k)^2 + (J - J_k)^2)`:

    T_k = f + (1 - f) * sin^2(pi r / (2 R_r))    r < R_r
    T_k = 1                                      r >= R_r
    T_rec = min_k T_k

T_rec is evaluated in double and stored as float. It is built once over all
receivers, not per shot: the SH search direction comes from the summed
gradient, and the source taper is built over all sources in the same way. The
receiver cell itself gets `T = f > 0`, so it stays free.

## 5. C: topography taper

`J_top(I)` is the smallest global row with update mask 1 in column `I`. The
mask is taken after the CPML mask and the mask file (SH-MASK-01 section 3)
and before the source taper fixes its cells. With length `L` (record 143),
floor `f` (record 141) and `z = DH * max(0, J - J_top(I))`:

    T_topo = f + (1 - f) * sin^2(pi z / (2 L))    z < L
    T_topo = 1                                    z >= L

T_topo is evaluated in double and stored as float. In a column without a free
cell, `T_topo = 1`. Cells above `J_top` are fixed, so their value (f) does not
enter a step. Without a mask file, `J_top` is the first row below the top
CPML layer, or row 1 with a free surface.

## 5a. Depth gain of C

With exponent `p = TOPOTAPER_EXP > 0` (record 144), clip depth
`z_clip = TOPOTAPER_CLIP >= L` (record 145) and z, L as in section 5:

    G = 1                                 z <= L
    G = (min(z, z_clip) / L)^p            z > L

G is evaluated in double and stored as float; it is 1 in a column without a
free cell. G starts continuously at 1 and stays constant below `z_clip`. A
constant factor of G is removed by the RMS class scaling, so only its shape
over depth matters. G is a separate factor, not part of the minimum of
section 6, because a factor above 1 would be lost in the minimum.

## 6. Total taper and metric

    T = min(T_src, T_rec, T_topo) * G

The minimum is taken over the factors that are switched on, as exact float
comparisons, with `T_src = 1` when the source taper is off. With the depth
gain, the minimum is then multiplied by G (product in double, stored as
float); without it, `G = 1` and no product is formed. T then plays the role
of the source taper of SH-MASK-01 section 4:

- metric `D = T * P` (`P = 1` without a preconditioner);
- fallback direction from the SH-OPT-SCALE-01 scaling of `D * g`;
- L-BFGS initial metric `w * D`.

Only `T_src = 0` fixes cells; `T_rec` and `T_topo` are at least `f > 0`.
`D * g` stays a descent direction of the unchanged objective (D is diagonal
and non-negative).

## 7. Rejections (collective, before iteration 1, no model output)

On the exact SH path the run is rejected before iteration 1 when:

- a switch (138, 139, 142) is outside {0, 1};
- `OPT_PRECOND_REC_TERM = 1` and `OPT_PRECOND != 2`;
- 138 = 1 or 139 = 1 and `READREC != 1`;
- 139 = 1 or 142 = 1 and `OPT_STEP_SCALING = 0`;
- 139 = 1 and `RECTAPER_RADIUS` is not finite or `< DH`;
- 142 = 1 and `TOPOTAPER_LENGTH` is not finite or `< DH`;
- 139 = 1 or 142 = 1 and `RECTAPER_FLOOR` is not finite or not in the open
  interval (0, 1);
- `TOPOTAPER_EXP != 0` and 142 != 1;
- `TOPOTAPER_EXP != 0` and it is not finite or not > 0;
- `TOPOTAPER_EXP != 0` and `TOPOTAPER_CLIP` is not finite or
  `< TOPOTAPER_LENGTH`;
- 139 = 1 and there is no receiver.

A also keeps the existing rejection of SH-PRECOND-01 mode 2 (at least two
distinct receiver columns), although the sum of section 3 would not need it.

**Limit (not a rejection).** `TOPOTAPER_EXP` has no upper bound. For extreme
values, `(z_clip / L)^p` or the metric `T * P` can exceed the binary32 range.
Such a configuration is accepted at the start. The run then stops safely after
the first gradient with "Exact SH optimizer-boundary construction failed."; it
does not produce a wrong result.

## 8. Diagnostics (only with a switch on)

- A: setup line `Exact SH receiver term: OPT_PRECOND_REC_TERM 1 receivers n`.
  With `OPT_DIAG_OUT = 1` the field `.rterm` is written once, at the first
  iteration of the run.
- B or C: setup line `Exact SH receiver/topography taper: ...` with the
  records 139-145. Per iteration, after the SH-MASK-01 line:

      Exact SH receiver/topography taper: stage s iteration k rec_taper_share .. topo_taper_share ..

  Each share is the L2 share of the primary-class change on cells with
  `T_rec < 1` or `T_topo < 1`, computed as `taper_share` of SH-MASK-01; it is
  -1 for a switch that is off. With `OPT_DIAG_OUT = 1`, `.taper` holds the
  total taper T of section 6 (with the depth gain, the product with G) and
  `.precond` the metric `D = T * P`. The `taper_share` of SH-MASK-01 then
  counts the cells with this T below 1; with the depth gain T can exceed 1,
  so `topo_taper_share` is the share to read for C.

## 9. MPI decompositions

R, T_rec, T_topo, G and T are built from global indices (T_topo and G each
with one `MPI_Allreduce` for the argument check and one over the column tops), so they are bitwise equal for every
decomposition. Other outputs inherit the decomposition spread of the base
(SH-MASK-01 section 7).
