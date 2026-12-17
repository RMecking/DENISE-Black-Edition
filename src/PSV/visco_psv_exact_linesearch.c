/* PSV-P-2c: decision rules of the initial step and of the named stage ends
 * (docs/psv_p2c.md).  Pure functions; no MPI, no err(). */
#include <math.h>
#include "visco_psv_exact_bounds.h"
#include "visco_psv_exact_linesearch.h"

/* SH-PRECOND-01 2.5, src/SH/visco_sh_exact_precond.c (unchanged). */
float visco_sh_exact_initial_alpha(float eps_scale, int adaptive,
        float factor, int iteration, float previous_alpha);

const char *visco_psv_exact_stage_state_name(int state){
    switch(state){
    case VISCO_PSV_EXACT_STAGE_RUNNING: return "RUNNING";
    case VISCO_PSV_EXACT_STAGE_CONVERGED: return "CONVERGED";
    case VISCO_PSV_EXACT_STAGE_MAX_ITERATIONS: return "MAX_ITERATIONS";
    case VISCO_PSV_EXACT_STAGE_STATIONARY: return "STATIONARY";
    case VISCO_PSV_EXACT_STAGE_LINESEARCH_FAILED: return "LINESEARCH_FAILED";
    case VISCO_PSV_EXACT_STAGE_NUMERICAL_ERROR: return "NUMERICAL_ERROR";
    default: return "UNKNOWN";
    }
}

const char *visco_psv_exact_stop_name(int subcase){
    switch(subcase){
    case VISCO_PSV_EXACT_STOP_NONE: return "none";
    case VISCO_PSV_EXACT_STOP_NO_DESCENT: return "no_descent";
    case VISCO_PSV_EXACT_STOP_ARMIJO: return "armijo";
    case VISCO_PSV_EXACT_STOP_VPVS: return "vpvs";
    case VISCO_PSV_EXACT_STOP_NO_VALID_TRIAL: return "no_valid_trial";
    case VISCO_PSV_EXACT_STOP_NO_STEP: return "no_step";
    case VISCO_PSV_EXACT_STOP_ALL_BLOCKED: return "all_blocked";
    case VISCO_PSV_EXACT_STOP_NONFINITE: return "nonfinite";
    default: return "unknown";
    }
}

double visco_psv_exact_ls_initial_alpha(float eps_scale,int adaptive,
                                        float factor,int iteration,
                                        double previous_alpha){
    if(adaptive==0) return eps_scale>0.0?(double)eps_scale:0.01;
    /* accepted alphas are eps_scale / scalefac^k, held exactly in FP32 for
     * the qualified SCALEFAC = 2; the cast is the SH interface type */
    return (double)visco_sh_exact_initial_alpha(eps_scale,adaptive,factor,
                                                iteration,(float)previous_alpha);
}

int visco_psv_exact_ls_failure_state(int vpvs_trials,int trial_count,
                                     int valid_trials,int moved_trials,
                                     int descending_trials,int *subcase){
    int sub;
    if(trial_count>0 && vpvs_trials==trial_count)
        sub=VISCO_PSV_EXACT_STOP_VPVS;
    else switch(visco_psv_exact_bounds_failure(valid_trials,moved_trials,
                                               descending_trials)){
    case VISCO_PSV_EXACT_BOUNDS_FAIL_STATIONARY:
        if(subcase) *subcase=VISCO_PSV_EXACT_STOP_NO_STEP;
        return VISCO_PSV_EXACT_STAGE_STATIONARY;
    case VISCO_PSV_EXACT_BOUNDS_FAIL_NO_DESCENT:
        sub=VISCO_PSV_EXACT_STOP_NO_DESCENT; break;
    case VISCO_PSV_EXACT_BOUNDS_FAIL_ARMIJO:
        sub=VISCO_PSV_EXACT_STOP_ARMIJO; break;
    default:
        sub=VISCO_PSV_EXACT_STOP_NO_VALID_TRIAL; break;
    }
    if(subcase) *subcase=sub;
    return VISCO_PSV_EXACT_STAGE_LINESEARCH_FAILED;
}

int visco_psv_exact_stage_continues(int state,int fail_next_stage){
    return fail_next_stage==1 &&
           (state==VISCO_PSV_EXACT_STAGE_STATIONARY ||
            state==VISCO_PSV_EXACT_STAGE_LINESEARCH_FAILED);
}

int visco_psv_exact_stage_is_failure(int state){
    return state==VISCO_PSV_EXACT_STAGE_LINESEARCH_FAILED ||
           state==VISCO_PSV_EXACT_STAGE_NUMERICAL_ERROR;
}

/* PSV-PRO-01 (docs/psv_p2c.md 3a). */
int visco_psv_exact_pro_stagnated(const struct fwi_misfit_history *history,
                                  int iteration,int min_iter,float pro,
                                  double *relative_decrease){
    int current,previous;
    double old,now,decrease;
    if(relative_decrease) *relative_decrease=NAN;
    if(!history || !(pro>0.0f)) return 0;          /* rule off */
    if(iteration<=min_iter || iteration<3) return 0;
    current=iteration%FWI_MISFIT_SLOTS;
    previous=(iteration-2)%FWI_MISFIT_SLOTS;
    if(history->iteration[current]!=iteration ||
       history->iteration[previous]!=iteration-2) return 0;
    old=history->value[previous];
    now=history->value[current];
    if(!isfinite(old) || old==0.0 || !isfinite(now)) return 0;
    decrease=(old-now)/fabs(old);
    if(relative_decrease) *relative_decrease=decrease;
    return decrease<=(double)pro;
}
