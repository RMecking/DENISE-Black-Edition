# SH-S4b · Fixed observed AGC for exact viscoelastic SH

Owner choice 2026-12-13, implementation base a3e04d52. Workflow LNORM 8
and 16 extend the S-4 menu for MODE 1, PHYSICS 5, L > 0. No other path
changes. B2 with an AGC block and CUDA parity remain separate checks.

## Stage definition

Apply the SH-S2 stage filter B to the source and observed data. For
s = F(m; Bu), a = Ws, b = W(Bd), use samples 2..NT with positive W
(time window, offset mute, last sample excluded with TIME_FILT 1).
Leave out traces with identically zero b, including from the sample count.
An empty shot contributes zero value and zero cotangent.

* Record 178 AGC_HALF_WINDOW in seconds. Zero or absent selects
  2/(FC_low + FC_high) seconds and requires TIME_FILT 1 for AGC.
  Round seconds/DT to nearest (ties up), clamp to [1, NT−1].
* Record 179 AGC_FLOOR_REL. Zero or absent selects 0.001.
  Both positional records must be finite and nonnegative, zero outside
  exact visco-SH FWI. Supply all preceding records including placeholder
  175 and S-4 controls 176/177. Record 180 stays free.
* ε = effective relative floor × sqrt(Σ b² / count), over all kept samples
  in this shot across its subdomains. Reduce energy and count on the K-8
  group communicator, including ranks with no receivers.
* g² = mean(b²) + ε². The mean is per trace over valid samples within
  ±half_samples of the center, clipped at both ends. Include individual
  zero values on live traces. Direct double sums avoid prefix cancellation.
* p = 1 for 8 and 2 for 16. J = ½ Σ (a−b)²/g^p. The receiver cotangent
  is W(a−b)/g^p since W and g are fixed. A common amplitude factor c
  scales J by |c| for 8 and leaves it invariant for 16 (c nonzero).
  Soft tapering can be partly cancelled by the local normalization.
* g depends only on observed data, W, the half window and the floor. The
  program computes it once per shot, stage and code path (checked by sizes,
  window, floor and a fingerprint of the samples it reads, agreed on all
  ranks of the group) and reuses it. The gradient path and the path for
  line-search trials and ITERMAX 0 each keep their own copy, so g is
  computed twice per shot and stage and the memory is two times
  8 x receivers x NT bytes per shot of the process (B2: about 2.5 GB for
  16 shots), released at program end. Results are bitwise those of
  recomputing every call. DENISE_SH_AGC_CACHE=0 recomputes; set it on all
  ranks or on none, since a mixed setting can hang the collective check.
  Added 2026-12-15 after the B2 check run: the direct window sums cost
  about 50 s per shot and call at 240 receivers, 40000 samples and half
  window 4000.
* NORMALIZE must be zero. INV_STF 0 uses the supplied source. With 3,
  SH-S3 still estimates the signal by weighted L2 once per stage and shot.
  Its diagnostics describe the estimator. Gradient, line-search trials
  and ITERMAX 0 all evaluate AGC with the fixed signal. Reject 1 because
  stationarity of the L2 estimator does not imply stationarity for AGC.

| Item | Legacy calc_res.c | Exact SH-S4b |
| --- | --- | --- |
| Weight in value and derivative | 1/g | 8 preserves this power, 16 uses 1/g² |
| Window | square root of sum | RMS keeps constant amplitude at clipped edges |
| Low energy | absolute cutoff | smooth relative floor, dead traces omitted |
| Time window | separate treatment of reversed residual | W inside value and scale, W transpose in cotangent |

## Checks fixed before candidate output

Independent small example, half-width one, floor ratio 1/4. After the
ignored first sample, W=(½,1,0,1,1), d=(2,2,9,0,3), s=(4,1,9,2,4).
Second trace has W=d=1 and s=0. Dead and fully muted traces add nothing.
Energy 19 over 9 samples gives ε²=19/144. Local means on the first
trace are 5/2,5/2,9/2,9/2. Thus twice J is
2/(5/2+19/144)^(p/2) + 5/(9/2+19/144)^(p/2) + 5/(1+19/144)^(p/2).
Decimal evaluation outside DENISE gives 4.1277845852824384093 (8)
and 3.1282663215391996444 (16). Relative limits 1e-13 for values,
1e-8 for receiver directional differences. Compare unfiltered SU data
with an independent 10-sample half-window and floor ratio 0.025 at 1e-5 relative.

Use the S-2 small fixture and fourth-order central differences for each
raw Vs, density and Qs derivative with fixed stage source, filter, window
and mute (relative limit 5e-3), Vs and density at steps 0.2 and 0.1 of the
S-2 direction; Qs steps see below. Check the same objective at full precision
for ITERMAX 0 and initial gradient, and accepted trial against next gradient
at logged precision. Compare 2 and 5 bytewise with the base including K-8.
No new physical wave oracle since propagation, material and boundary stay fixed.

## Checks fixed after candidate output

The Qs steps below were fixed on 2026-12-14, after the candidate outputs
of the first gradient check, by Owner decision (the first check at steps
0.2 and 0.1 failed while the same check of the base binary with LNORM 2
failed alike). The limit 5e-3 is unchanged.

* Reason: the stage signal fitted to the start model leaves a residual
  nearly orthogonal to the trace change of a smooth Q perturbation, so
  the Qs derivative is about 3e-3 of J, while the binary32 noise of the
  forward is about 1e-5 of J in every operator setup. The predicted
  1-sigma error of the fourth-order difference is 0.36 % at step 0.8 and
  0.72 % at 0.4; smaller steps resolve noise, not the derivative. This
  follows the S-3 Q steps (Owner decision 2026-11-23).
* Qs alone is graded at step 0.8 of the S-2 direction and 0.32 of the S-3
  Q-only direction (both max ΔQ 6.4 at Q 80). Steps down to a quarter of
  these are recorded, not graded. At the graded step the Q gradient scaled
  by 1.05 must fail the same limit.
* Mixed stages (2 then 8, 8 then 2, 5 then 8, 8 then 5, and 2 then 16
  with INV_STF 3; different filters): stage 1 is
  bytewise the one-stage run; the first J of stage 2 equals the ITERMAX 0
  value of stage 2 alone on the stage-1 model (1e-6 relative, logged
  precision), and only the AGC stage reports an AGC window.

The unchanged S-4 rejection check for LNORM 8 still passes, because the
new message keeps the old text; it now exercises the rule that LNORM 8
needs TIME_FILT 1 or a half window.
