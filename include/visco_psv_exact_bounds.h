/* PSV-P-2b: decision rules of the bound treatment (docs/psv_p2b.md 3, 4).
 * Pure functions without DENISE globals or wave propagation; used by the
 * exact visco-PSV line search and by the optimizer harness of the tests. */
#ifndef VISCO_PSV_EXACT_BOUNDS_H
#define VISCO_PSV_EXACT_BOUNDS_H

#define VISCO_PSV_EXACT_BOUNDS_C1 1.0e-4      /* Armijo constant (D1) */

/* H-1 (Owner decision 2026-11-27): a projected trial is admissible only if
 * every cell has vp > 0, vs > 0 and vp/vs > 2/sqrt(3) (about 1.155), that is
 * K = rho (vp^2 - 4/3 vs^2) > 0.  The bound is held as the square of the
 * ratio, (vp/vs)^2 > NUM/DEN = 4/3, and evaluated as DEN vp^2 > NUM vs^2 in
 * double from the stored FP32 values; this is exact (no rounding).  This is
 * the only place of the threshold. */
#define VISCO_PSV_EXACT_BOUNDS_VPVS_SQ_NUM 4.0
#define VISCO_PSV_EXACT_BOUNDS_VPVS_SQ_DEN 3.0

enum { VISCO_PSV_EXACT_BOUNDS_NO_STEP = 0,        /* s = 0: not evaluated */
       VISCO_PSV_EXACT_BOUNDS_NOT_DESCENDING = 1, /* g_raw.s >= 0 */
       VISCO_PSV_EXACT_BOUNDS_EVALUATE = 2 };
enum { VISCO_PSV_EXACT_BOUNDS_FAIL_INVALID = 0,   /* no valid trial at all */
       VISCO_PSV_EXACT_BOUNDS_FAIL_STATIONARY = 1,
       VISCO_PSV_EXACT_BOUNDS_FAIL_NO_DESCENT = 2,
       VISCO_PSV_EXACT_BOUNDS_FAIL_ARMIJO = 3 };

/* Clamp value to [low, high]; counts a clamp in *clamped when non-NULL. */
double visco_psv_exact_bounds_project(double value, float low, float high,
                                      long *clamped);
/* Outcome of a valid projected trial from its global changed-cell count and
 * global g_raw.s. */
int visco_psv_exact_bounds_trial(long changed, double gts);
/* Armijo condition J <= J0 + c1 * g_raw.s on the executed step. */
int visco_psv_exact_bounds_accept(double objective, double base_objective,
                                  double gts);
/* Reason of a failed projected line search from the trial counts. */
int visco_psv_exact_bounds_failure(int valid_trials, int moved_trials,
                                   int descending_trials);
/* 1 if the cell is blocked for this iteration: at the lower bound with a
 * raw gradient that drives it further down (g > 0, the step is -alpha*p
 * with p along g), or at the upper bound with g < 0. */
int visco_psv_exact_bounds_blocked(float value, float low, float high,
                                   float gradient);
/* H-1: 1 if the FP32 cell values satisfy vp > 0, vs > 0 and
 * vp/vs > 2/sqrt(3) (strict); NaN and infinity are not admissible. */
int visco_psv_exact_bounds_admissible(float vp, float vs);

#endif
