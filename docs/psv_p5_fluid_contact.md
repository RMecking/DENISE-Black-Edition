# PSV-P-5: flat fluid/solid contact (seafloor)

Contract of the P-5 package (task packet of 2026-12-07, owner decisions on
proposal PSV-P5-VORSCHLAG-20261207, option (b) "zero shear corner").

## Capability

Record 184 `FLUID_CONTACT` (optional, default 0) switches on a water layer
above a flat seafloor in the viscoelastic P/SV modelling (`PHYSICS`=1,
`L`=1, `INVMAT1`=1, `READMOD`=1, `FD_ORDER` 4 or 8, `MODE` 0 or 1, CPU).
A deck that sets record 184 needs lines 175-183 (read_par.c reads optional
records by line number; 178-183 are skipped).

With `FLUID_CONTACT`=1 a cell is fluid exactly when its Vs is 0.  Without
the record (or with 0) nothing changes: all outputs are byte-identical to
the base b1e7481c on CPU (serial and MPI, FD4 and FD8, with and without free
surface, forward, gradient, dot test, FWI) and CUDA.

## Discretization

No new stencil.  With mu = 0 in the water the corner modulus of the shear
stress (`av_mue.c`: zero if any of the four cells has mu = 0) vanishes on
the vy/sxy row between the last water row J-1 and the first solid row J.
There sxy = 0 (no shear traction), vy is continuous (face density from the
arithmetic mean of the two cells) and vx may slip.  This is the zero corner
of the legacy code; the package makes it an admitted, checked configuration
and carries it through the exact path.

Water is lossless: its Qp and Qs files hold 0, which gives tau = 0 in the
water cells (the memory variables stay 0 there).  The solid keeps its Q.

## Admissibility (checked before time stepping)

* record 184 is 0 or 1; 1 needs the envelope above and, with `FREE_SURF`=1
  in `MODE`=0, the exact free surface (record 170 = 1);
* `DENISE_PSV_BACKEND`=cuda with record 184 = 1 is refused (CUDA follow-up);
* water cells: vp > 0, rho > 0, Qp = Qs = 0;
* the seafloor is flat: every column has the same first solid row; no fluid
  cell below a solid cell; an all-fluid model (no seafloor) is accepted;
* receivers lie in solid rows (row >= seafloor row);
* without record 184, a model with Vs = 0 is refused in the exact path
  (exact FWI with `OPT_BOUNDS`=0, or `MODE`=0 with record 170 = 1), where
  the gradient mapping of Vs = 0 is undefined.  With `OPT_BOUNDS`=1 the P-2b
  start-model check keeps its own message.

The log names the contact, the seafloor row (global, first solid row), the
number of fluid cells and the FD order.

## Exact gradient and inversion (stage 3)

* Corner term of the physical mapping: dH/dM = H^2/(4 M^2) is skipped
  where H = 0 (corner touching water).  Its value there is 0 for the solid
  cells, and the fluid cell has dM/dvs = 0; solid-only corners are
  unchanged (byte-identical without contact).
* The Qp/Qs gradient of fluid cells is 0 (Q fixed, tau = 0); the raw vs
  gradient in the water is exactly 0; vp and rho in the water keep their
  true derivative.
* The exact FWI keeps the five parameters of the fluid rows fixed: update
  mask (`p2_mask`), trial checks, projection and the `OPT_BOUNDS` start
  check skip them; the direction scaling of `OPT_STEP_SCALING` 0/1 uses
  solid-cell maxima.  An all-fluid model is refused in `MODE`=1.

## Evidence (stages 2 and 3)

* `tests/physics/test_psv_p5_fluid_gradient.py`: central differences for
  directions above, at and below the seafloor (FD4, FD8, FD4 with free
  surface) <= 2 % with equal sign; dot test 1x1/2x2 <= 1e-4; 2x2 gradient
  byte-identical to 1x1 with the subdomain boundary at the contact; two
  FWI iterations (plain and projected with a vp bound above the water
  velocity) leave every water cell unchanged.

* `tests/physics/test_psv_p5_fluid_contact.py`: rejections; homogeneous
  water against an independent acoustic pressure-velocity calculation
  (relative difference <= 1e-5); water over solid with 1x1 and 2x2 domains
  byte-identical, subdomain boundary at and next to the contact rows.
* `tests/physics/test_psv_p5_scholte_reference.py`: physical reference
  PSV-P5-REF-SCHOLTE (frozen before contact output), run on owner release.
