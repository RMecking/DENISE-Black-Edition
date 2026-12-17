/* PSV-P-2c: initial step and named stage ends of the exact visco-PSV line
 * search (docs/psv_p2c.md).  Pure functions without DENISE globals or wave
 * propagation; used by the exact visco-PSV FWI and by the rule harness of
 * the tests. */
#ifndef VISCO_PSV_EXACT_LINESEARCH_H
#define VISCO_PSV_EXACT_LINESEARCH_H

#include "fwi_misfit_history.h"

/* Stage-end states (docs/psv_p2c.md 3).  CONVERGED: the stage ended by the
 * PRO rule (PSV-PRO-01, visco_psv_exact_pro_stagnated below). */
enum { VISCO_PSV_EXACT_STAGE_RUNNING = 0,
       VISCO_PSV_EXACT_STAGE_CONVERGED = 1,
       VISCO_PSV_EXACT_STAGE_MAX_ITERATIONS = 2,
       VISCO_PSV_EXACT_STAGE_STATIONARY = 3,
       VISCO_PSV_EXACT_STAGE_LINESEARCH_FAILED = 4,
       VISCO_PSV_EXACT_STAGE_NUMERICAL_ERROR = 5 };

/* Subcases; the stop messages of P-2b stay attached to them. */
enum { VISCO_PSV_EXACT_STOP_NONE = 0,
       VISCO_PSV_EXACT_STOP_NO_DESCENT = 1,     /* g.p <= 0, or g_raw.s >= 0 */
       VISCO_PSV_EXACT_STOP_ARMIJO = 2,         /* no trial satisfied Armijo */
       VISCO_PSV_EXACT_STOP_VPVS = 3,           /* every trial violates H-1 */
       VISCO_PSV_EXACT_STOP_NO_VALID_TRIAL = 4, /* every trial invalid otherwise */
       VISCO_PSV_EXACT_STOP_NO_STEP = 5,        /* no valid trial changes the model */
       VISCO_PSV_EXACT_STOP_ALL_BLOCKED = 6,    /* every non-zero direction cell blocked */
       VISCO_PSV_EXACT_STOP_NONFINITE = 7 };    /* non-finite or zero where > 0 needed */

const char *visco_psv_exact_stage_state_name(int state);
const char *visco_psv_exact_stop_name(int subcase);

/* Initial alpha of an iteration (docs/psv_p2c.md 2).  adaptive == 0 gives
 * the P-2b value (double)EPS_SCALE, or 0.01 for EPS_SCALE <= 0, bitwise.
 * adaptive == 1 gives (double) of the SH rule visco_sh_exact_initial_alpha
 * (docs/sh_precond_01_contract.md 2.5): EPS_SCALE in the first iteration of
 * a stage, else min(EPS_SCALE, factor * previous accepted alpha). */
double visco_psv_exact_ls_initial_alpha(float eps_scale, int adaptive,
                                        float factor, int iteration,
                                        double previous_alpha);

/* State of a failed projected line search from its trial counts (the
 * order of the P-2b messages: vp/vs first, then the bounds reason). */
int visco_psv_exact_ls_failure_state(int vpvs_trials, int trial_count,
                                     int valid_trials, int moved_trials,
                                     int descending_trials, int *subcase);

/* 1 if the stage ends and the run goes on with the next stage (record 137
 * OPT_LS_FAIL_NEXT_STAGE = 1 and state STATIONARY or LINESEARCH_FAILED);
 * 0 if the run aborts. */
int visco_psv_exact_stage_continues(int state, int fail_next_stage);

/* 1 if the state is a failure for the run (never reported as success). */
int visco_psv_exact_stage_is_failure(int state);

/* PSV-PRO-01 (docs/psv_p2c.md 3a): stage end by stagnation.  history holds
 * J(k), the full objective over all shots of the model with which iteration
 * k starts, recorded after each accepted step of the stage.  Returns 1 if
 * the stage ends after iteration k:
 *   pro > 0, k > min_iter, k >= 3, J(k) and J(k-2) recorded and finite,
 *   J(k-2) != 0, and the signed relative decrease
 *   (J(k-2) - J(k)) / |J(k-2)| <= pro (an increase ends the stage).
 * pro <= 0 (or NaN) switches the rule off.  relative_decrease (if not NULL)
 * receives the decrease when it was evaluated, else NaN. */
int visco_psv_exact_pro_stagnated(const struct fwi_misfit_history *history,
                                  int iteration, int min_iter, float pro,
                                  double *relative_decrease);

#endif
