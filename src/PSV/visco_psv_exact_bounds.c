/* PSV-P-2b: decision rules of the bound treatment (docs/psv_p2b.md 3, 4). */
#include <math.h>
#include "visco_psv_exact_bounds.h"

double visco_psv_exact_bounds_project(double value,float low,float high,
                                      long *clamped){
    if(value<(double)low){ if(clamped) (*clamped)++; return (double)low; }
    if(value>(double)high){ if(clamped) (*clamped)++; return (double)high; }
    return value;
}

int visco_psv_exact_bounds_trial(long changed,double gts){
    if(changed<=0) return VISCO_PSV_EXACT_BOUNDS_NO_STEP;
    if(!(gts<0.0) || !isfinite(gts)) return VISCO_PSV_EXACT_BOUNDS_NOT_DESCENDING;
    return VISCO_PSV_EXACT_BOUNDS_EVALUATE;
}

int visco_psv_exact_bounds_accept(double objective,double base_objective,
                                  double gts){
    return isfinite(objective) &&
           objective<=base_objective+VISCO_PSV_EXACT_BOUNDS_C1*gts;
}

int visco_psv_exact_bounds_failure(int valid_trials,int moved_trials,
                                   int descending_trials){
    if(valid_trials==0) return VISCO_PSV_EXACT_BOUNDS_FAIL_INVALID;
    if(moved_trials==0) return VISCO_PSV_EXACT_BOUNDS_FAIL_STATIONARY;
    if(descending_trials==0) return VISCO_PSV_EXACT_BOUNDS_FAIL_NO_DESCENT;
    return VISCO_PSV_EXACT_BOUNDS_FAIL_ARMIJO;
}

int visco_psv_exact_bounds_blocked(float value,float low,float high,
                                   float gradient){
    return (value<=low && gradient>0.0f) || (value>=high && gradient<0.0f);
}
