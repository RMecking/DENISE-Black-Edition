# B4-W data window, control shots and QC gathers for the M9 RTM/LSRTM

B4-W extends the A-2 top mute (`docs/abb_a2_lsrtm.md`, records 160-163) of the
M9 elastic P/SV migration (`PHYSICS=1`, `MODE=2`) to a time-offset window,
adds held-out control shots to the LSRTM and writes QC gathers. The Owner
fixed the windows of the B4 study before any candidate image (08.12.2026).
The operator, the boundaries and the material treatment are unchanged; the
window is a fixed diagonal data weight like the mute, so the problem stays
linear.

## Window

For a trace with signed offset `h = DH (i_r - i_s)` (grid positions) and the
first-arrival pick of the A-2 mute (from F(m0), threshold record 161):

```text
W(t, h)   = W_top(t; pick + shift(h), L) * W_off(|h|)
shift(h)  = min(Delta + s * max(|h| - h_k, 0), shift_max)     (shift_max = 0: no cap)
W_top     = 0 before pick + shift, sin^2 ramp over L, then 1  (L = record 163)
W_off     = 1 on [h_min, h_max]; cos^2 ramps of length L_h outside
            (L_h = 0: hard band [h_min, h_max)); h_max = 0: no upper limit
```

`Delta` is record 162. With `RTM_WINDOW = 0` the weight is exactly the A-2
mute (same arithmetic; bitwise equal results). The window acts wherever the
mute acts: on the start residual (`r0 = W d_refl`, pass 0 = `J^T W^2 d_refl`),
on every `J` and `J^T` step and on the true residual. The objective is
`min_y 1/2 || W (J M y - d_refl) ||^2`.

The hard band with `L_h = 0` lets offset classes partition the data: the RTM
images (`LSRTM_ITER = 0`) of the classes `[0, 1)`, `[1, 2)`, `[2, 4)`,
`[4, 8)` km add up to the image of the whole range.

## Control shots

With `LSRTM_CONTROL_STRIDE = k >= 2` shot `n` (1-based) is a control shot
if `n mod k = k / 2` (k = 10: shots 5, 15, ..., 95). A control shot is held
out of `J^T` (image and gradient), of the step length and of the
illumination maps. Its windowed residual `r_c = W d_refl - W J dm_k` is
carried along with the same step lengths, so it shows whether the image also
explains shots it never saw. Needs `LSRTM_ITER > 0`.

## QC gathers

With `RTM_QC_STRIDE = k >= 1` the program writes, for every shot `n` with
`n mod k = 0`, the weight, F(m0) and `J dm` of the final image as float32
`[t][r]` files next to the images:

```text
<prefix>.lsrtm_qc.shot_<n>.weight.bin           (W, equal for vx and vy)
<prefix>.lsrtm_qc.shot_<n>.background.{vx,vy}.bin
<prefix>.lsrtm_qc.shot_<n>.born.{vx,vy}.bin
```

The observed data are the prepared input files, so the residual and the
windowed residual follow from these files. One extra F(m0) per QC shot is
kept in memory; MPI gathers the traces on rank 0. Needs `LSRTM_ITER > 0`.

## Records

| Record | Name | Meaning |
|---|---|---|
| 187 | `RTM_WINDOW` | 0 off (plain A-2 mute), 1 window; needs `RTM_TOPMUTE = 1` |
| 188 | `RTM_OFFSET_MIN` | h_min in m, >= 0 |
| 189 | `RTM_OFFSET_MAX` | h_max in m, 0 (no limit) or > h_min |
| 190 | `RTM_OFFSET_TAPER` | L_h in m, >= 0 |
| 191 | `RTM_SHIFT_SLOPE` | s in s/m, >= 0 |
| 192 | `RTM_SHIFT_KNEE` | h_k in m, >= 0 |
| 193 | `RTM_SHIFT_MAX` | cap in s, 0 (none) or >= record 162 |
| 194 | `LSRTM_CONTROL_STRIDE` | 0 off, k >= 2 |
| 195 | `RTM_QC_STRIDE` | 0 off, k >= 1 |

Records 188-193 must be 0 without the window. All nine must be 0 outside
`PHYSICS=1, MODE=2`; A-3 RFWI rejects them. They are optional: a parameter
file that sets them needs lines up to record 186. The misfit file
`lsrtm_misfit.txt` records the settings and, with control shots, the lines
`c<k> <1/2 ||r_c||^2>` and the true control residual.

The B4 study windows (Owner, 08.12.2026):

```text
A: RTM_OFFSET_MAX = 2000, RTM_OFFSET_TAPER = 500, mute 0.01 / 0.2 s / 0.1 s
B: RTM_SHIFT_SLOPE = 0.0005, RTM_SHIFT_KNEE = 1000, RTM_SHIFT_MAX = 1.5,
   mute 0.01 / 0.2 s / 0.2 s
```

## Evidence

`tests/physics/test_abb_b4w_window.py`: the weight against its definition
and known band values (1 / 0.5 / 0); QC background and Born gathers against
the M9 operator API; a neutral window bitwise equal to the plain mute; the
offset-class partition of the RTM image; dot product of `W J M` against
`M J^T W` and the in-loop adjoint check; control shots excluded from the
illumination; iterates, misfits and the control misfit against CGLS written
from the definition (FP64, 1e-6); invalid options and records fail closed;
MODE=2 serial against the library (bitwise), MPI 2x1 and 2x2 against serial,
CUDA against CPU (optional prerequisite). The A-2 and A-3 tests carry the
extended option and result structures.
