/* SH-SCHRANKEN-01 (docs/sh_schranken_01_contract.md 5): projected line
 * search of the exact visco-SH FWI, OPT_BOUNDS = 1.  Same sequence of step
 * lengths as step_length_est_sh_visc_exact (shrink, grow, parabola); the
 * decision is the Armijo condition on the executed step, and only an
 * evaluated trial can be selected. */
#include "fd.h"
#include "visco_psv_exact_bounds.h"
#include "visco_psv_exact_linesearch.h"
#include "visco_sh_exact_bounds.h"

#include <float.h>
#include <math.h>
#include <string.h>

struct search_state {
    const struct visco_sh_exact_bounds_search_request *request;
    struct visco_sh_exact_bounds_search_result best;
    int found;
    int trials, forwards, moving, descending;
};

static int search_agree(int local_failure) {
    int any_failure = 1;

    if (MPI_Allreduce(&local_failure, &any_failure, 1, MPI_INT, MPI_MAX,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    return any_failure ? -1 : 0;
}

static int search_preflight(
        const struct visco_sh_exact_bounds_search_request *request,
        const struct visco_sh_exact_bounds_search_result *result) {
    const struct visco_sh_exact_line_search_request *ls;
    double value[3], low[3], high[3];
    int bad, k, retries[2], retries_max[2];

    bad = (request == NULL) || (result == NULL) || (request->bounds == NULL) ||
          (request->gradient == NULL);
    if (!bad) {
        ls = &request->line_search;
        bad = !isfinite(ls->base_objective) || !isfinite(ls->initial_alpha) ||
              !isfinite(ls->scale_factor) || !(ls->initial_alpha > 0.0f) ||
              !(ls->scale_factor > 1.0f) || (ls->max_retries < 0) ||
              (ls->trial_objective.project_trial !=
               visco_sh_exact_bounds_project_trial) ||
              (ls->trial_objective.project_context != request->bounds);
    }
    if ((k = search_agree(bad)) != 0) return k;
    ls = &request->line_search;
    value[0] = ls->base_objective;
    value[1] = (double)ls->initial_alpha;
    value[2] = (double)ls->scale_factor;
    retries[0] = ls->max_retries;
    retries[1] = -ls->max_retries;
    if ((MPI_Allreduce(value, low, 3, MPI_DOUBLE, MPI_MIN,
                       denise_sh_group_comm()) != MPI_SUCCESS) ||
            (MPI_Allreduce(value, high, 3, MPI_DOUBLE, MPI_MAX,
                           denise_sh_group_comm()) != MPI_SUCCESS) ||
            (MPI_Allreduce(retries, retries_max, 2, MPI_INT, MPI_MAX,
                           denise_sh_group_comm()) != MPI_SUCCESS)) return -2;
    for (k = 0; k < 3; ++k)
        if (low[k] != high[k]) return -1;
    return (retries_max[0] == -retries_max[1]) ? 0 : -1;
}

/* Builds the projected trial of alpha and measures its executed step. */
static int search_build(struct search_state *s, float alpha,
                        struct visco_sh_exact_bounds_step *step) {
    struct visco_sh_exact_trial_state_request trial =
            s->request->line_search.trial_objective.trial_state;
    int status;

    trial.alpha = alpha;
    status = visco_sh_exact_build_trial_parameter_state(&trial);
    if (status == 0)
        status = visco_sh_exact_bounds_project_trial(s->request->bounds, &trial);
    if ((status = search_agree(status != 0)) != 0) return status;
    status = visco_sh_exact_bounds_executed_step(s->request->bounds, &trial,
                                                 s->request->gradient, step);
    if (status != 0) return status;
    return search_agree(!isfinite(step->gts));
}

/* Objective of the trial; keeps it if it is acceptable and not worse than
 * the best trial so far. */
static int search_evaluate(struct search_state *s, float alpha,
                           const struct visco_sh_exact_bounds_step *step,
                           double *objective, int *acceptable) {
    struct visco_sh_exact_trial_objective_request trial =
            s->request->line_search.trial_objective;
    struct visco_sh_exact_trial_objective_result value;
    double low, high;
    int status;

    trial.trial_state.alpha = alpha;
    value.objective = 0.0;
    status = visco_sh_exact_trial_objective(&trial, &value);
    if (search_agree((status != 0) || !isfinite(value.objective)) != 0)
        return (status == -2) ? -2 : -1;
    if (MPI_Allreduce(&value.objective, &low, 1, MPI_DOUBLE, MPI_MIN,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    if (MPI_Allreduce(&value.objective, &high, 1, MPI_DOUBLE, MPI_MAX,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    if (low != high) return -1;
    s->forwards++;
    visco_sh_exact_bounds_remember(s->request->bounds,
                                   trial.trial_state.trial_primary);
    *objective = low;
    *acceptable = visco_psv_exact_bounds_accept(low,
            s->request->line_search.base_objective, step->gts);
    if (*acceptable && (!s->found || (low <= s->best.objective))) {
        s->found = 1;
        s->best.alpha = alpha;
        s->best.objective = low;
        s->best.step = *step;
    }
    return 0;
}

static int search_same_alpha(float left, float right) {
    float scale = fmaxf(1.0f, fmaxf(fabsf(left), fabsf(right)));
    return fabsf(left - right) <= (4.0f * FLT_EPSILON * scale);
}

int step_length_est_sh_visc_exact_bounds(
        const struct visco_sh_exact_bounds_search_request *request,
        struct visco_sh_exact_bounds_search_result *result) {
    const struct visco_sh_exact_line_search_request *ls;
    struct visco_sh_exact_bounds_step step;
    struct search_state s;
    double objectives[4];
    float alphas[4], candidate, selected, limits[2], limits_max[2];
    int status, outcome, acceptable, retries, have_third = 0;

    if ((status = search_preflight(request, result)) != 0) return status;
    ls = &request->line_search;
    memset(&s, 0, sizeof(s));
    s.request = request;
    objectives[1] = ls->base_objective;
    alphas[1] = 0.0f;

    /* Shrink until the first acceptable trial. */
    candidate = ls->initial_alpha;
    retries = 0;
    for (;;) {
        if ((status = search_build(&s, candidate, &step)) != 0) return status;
        s.trials++;
        outcome = visco_psv_exact_bounds_trial(step.changed, step.gts);
        if (outcome == VISCO_PSV_EXACT_BOUNDS_NO_STEP) break;
        s.moving++;
        if (outcome == VISCO_PSV_EXACT_BOUNDS_EVALUATE) {
            s.descending++;
            status = search_evaluate(&s, candidate, &step, &objectives[2],
                                     &acceptable);
            if (status != 0) return status;
            if (acceptable) break;
            if (retries >= ls->max_retries) break;
            retries++;
        }
        candidate /= ls->scale_factor;
        if (!isfinite(candidate) || !(candidate > 0.0f)) break;
    }
    if (!s.found) {
        s.best.state = visco_psv_exact_ls_failure_state(0, s.trials, s.trials,
                s.moving, s.descending, &s.best.subcase);
        s.best.objective = ls->base_objective;
        s.best.trials = s.trials;
        s.best.forwards = s.forwards;
        *result = s.best;
        return 0;
    }
    alphas[2] = candidate;

    /* Grow until the objective exceeds the first acceptable one. */
    candidate = alphas[2] + (alphas[2] / ls->scale_factor);
    retries = 0;
    for (;;) {
        if ((status = search_build(&s, candidate, &step)) != 0) return status;
        s.trials++;
        if (step.repeated || (visco_psv_exact_bounds_trial(step.changed,
                step.gts) != VISCO_PSV_EXACT_BOUNDS_EVALUATE)) break;
        status = search_evaluate(&s, candidate, &step, &objectives[3],
                                 &acceptable);
        if (status != 0) return status;
        alphas[3] = candidate;
        have_third = 1;
        if (objectives[2] < objectives[3]) {
            s.best.bracketed = 1;
            break;
        }
        if (retries >= ls->max_retries) break;
        candidate += candidate / ls->scale_factor;
        if (!isfinite(candidate) || !(candidate > alphas[3])) break;
        retries++;
    }

    /* Parabola through the base and two evaluated trials; the point is only
     * a further trial. */
    if (have_third) {
        selected = calc_opt_step(objectives, alphas, 1);
        if (!isfinite(selected) || !(selected > 0.0f)) selected = 0.0f;
        limits[0] = selected;
        limits[1] = -selected;
        if (MPI_Allreduce(limits, limits_max, 2, MPI_FLOAT, MPI_MAX,
                          denise_sh_group_comm()) != MPI_SUCCESS) return -2;
        if (limits_max[0] != -limits_max[1]) return -1;
        if (!search_same_alpha(selected, alphas[1]) &&
                !search_same_alpha(selected, alphas[2]) &&
                !search_same_alpha(selected, alphas[3])) {
            if ((status = search_build(&s, selected, &step)) != 0) return status;
            s.trials++;
            if (visco_psv_exact_bounds_trial(step.changed, step.gts) ==
                    VISCO_PSV_EXACT_BOUNDS_EVALUATE) {
                double value;
                status = search_evaluate(&s, selected, &step, &value,
                                         &acceptable);
                if (status != 0) return status;
                s.best.parabola_selected = (s.best.alpha == selected);
            }
        }
    }

    s.best.state = VISCO_PSV_EXACT_STAGE_RUNNING;
    s.best.subcase = VISCO_PSV_EXACT_STOP_NONE;
    s.best.trials = s.trials;
    s.best.forwards = s.forwards;
    *result = s.best;
    return 0;
}
