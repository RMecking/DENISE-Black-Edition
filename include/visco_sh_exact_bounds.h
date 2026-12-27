/* SH-SCHRANKEN-01 (docs/sh_schranken_01_contract.md): projected Vs bounds of
 * the exact visco-SH FWI, record 136 OPT_BOUNDS = 1.  Include after fd.h.
 * The decision rules are the pure functions of visco_psv_exact_bounds.c. */
#ifndef VISCO_SH_EXACT_BOUNDS_H
#define VISCO_SH_EXACT_BOUNDS_H

/* Zero-initialise before visco_sh_exact_bounds_init.  Fields are 1-based
 * [j][i], owned by the unit. */
struct visco_sh_exact_bounds {
   int nx, ny;
   float lower, upper;
   float **free_cells;    /* 1 free, 0 fixed or air */
   float **blocked;       /* 1 blocked in this iteration */
   float **grad_masked;   /* raw gradient, 0 in blocked cells */
   float **previous;      /* last evaluated trial of the line search */
};

/* Global counts of one iteration (sums over the shot group). */
struct visco_sh_exact_bounds_counts {
   long free_cells, blocked, movable;
};

/* The executed step s = trial - base (global over the shot group). */
struct visco_sh_exact_bounds_step {
   double gts;            /* raw gradient . s */
   long changed;          /* cells with s != 0 */
   long clamped;          /* free cells set to a bound */
   int repeated;          /* trial equals the previous evaluated trial */
};

/* First free cell outside the bounds (global indices), count 0: none. */
struct visco_sh_exact_bounds_outside {
   long count;
   int i, j;
   float value;
};

/* All functions return 0 on success and are collective over the shot group
 * unless they are marked local. */
int visco_sh_exact_bounds_init(struct visco_sh_exact_bounds *b, int nx, int ny,
        float lower, float upper, float **update_mask,
        int (*is_air)(int i, int j));
void visco_sh_exact_bounds_free(struct visco_sh_exact_bounds *b);   /* local */

int visco_sh_exact_bounds_check_start(const struct visco_sh_exact_bounds *b,
        float **base, int pos_x, int pos_y, int nxg,
        struct visco_sh_exact_bounds_outside *outside);

/* Blocked cells of this iteration and the gradient without them. */
int visco_sh_exact_bounds_block(struct visco_sh_exact_bounds *b, float **base,
        float **gradient, struct visco_sh_exact_bounds_counts *counts);

/* Free cells of a model at (or outside) the lower and the upper bound. */
int visco_sh_exact_bounds_count_at(const struct visco_sh_exact_bounds *b,
        float **model, long at[2]);

/* Contract 4, steps 3 and 4: 0 in blocked cells, then the norm over the
 * update mask minus the blocked cells is set to the norm before. */
int visco_sh_exact_bounds_finish_step(const struct visco_sh_exact_bounds *b,
        float **step, float **update_mask, int scaling_mode);

/* Projection of the trial Vs; local.  Signature of
 * visco_sh_exact_trial_objective_request.project_trial. */
int visco_sh_exact_bounds_project_trial(void *context,
        const struct visco_sh_exact_trial_state_request *trial);

int visco_sh_exact_bounds_executed_step(const struct visco_sh_exact_bounds *b,
        const struct visco_sh_exact_trial_state_request *trial,
        float **gradient, struct visco_sh_exact_bounds_step *step);
void visco_sh_exact_bounds_remember(struct visco_sh_exact_bounds *b,
        float **trial_primary);                                     /* local */

/* Cells the old mode resets for this step length (counts below, above). */
int visco_sh_exact_bounds_count_resets(
        const struct visco_sh_exact_trial_state_request *trial,
        long resets[2]);

/* Projected line search (contract 5). */
struct visco_sh_exact_bounds_search_request {
   struct visco_sh_exact_line_search_request line_search;
   struct visco_sh_exact_bounds *bounds;
   float **gradient;      /* raw gradient of the primary class */
};

/* state VISCO_PSV_EXACT_STAGE_RUNNING: an acceptable trial was found. */
struct visco_sh_exact_bounds_search_result {
   int state, subcase;
   float alpha;
   double objective;
   struct visco_sh_exact_bounds_step step;
   int trials, forwards, bracketed;
   int parabola_selected;
};

/* 0: result valid (also for STATIONARY and LINESEARCH_FAILED); -1 invalid
 * request or failed evaluation, -2 MPI failure. */
int step_length_est_sh_visc_exact_bounds(
        const struct visco_sh_exact_bounds_search_request *request,
        struct visco_sh_exact_bounds_search_result *result);

#endif
